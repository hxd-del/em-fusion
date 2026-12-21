"""
trainer.py
----------
PyTorch Lightning 训练模块（LightningModule）。

默认两阶段（v3 起不再进入 Phase 3 全量解冻）：
  Phase 1 (Epoch 0-3):  MatBERT 全冻结，收敛投影 / 融合 / 预测头
  Phase 2 (Epoch 3+):   只解冻 MatBERT 后 4 层；对齐损失仅当 align_beta>0

set_training_phase(3) 仍可手动调用，默认 PHASE_SCHEDULE 不会走到。

使用：
    trainer = pl.Trainer(max_epochs=50, ...)
    pl_model = EMFusionLightningModule(model, config, full_config=full_config)
    trainer.fit(pl_model, train_loader, val_loader)
"""

from __future__ import annotations

import datetime
import os
import shutil
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from .losses import EMFusionLoss
from .epoch_log import collect_epoch_row, write_epoch_artifacts, write_metrics_csv
from ..models.em_fusion import EMFusionModel


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _flatten_config(d: dict, prefix: str = "") -> dict:
    """递归展平嵌套字典，使用 '.' 连接键名。"""
    result = {}
    for k, v in d.items():
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            result.update(_flatten_config(v, full_key))
        else:
            result[full_key] = v
    return result


def _build_hparams(training_cfg: dict, full_config: dict | None = None) -> dict:
    """
    构建用于 save_hyperparameters 的扁平参数字典。

    包含：训练参数 + 模型配置 + 数据配置 + 运行标识 + 辅助信息。
    """
    hparams = {}

    # ── 运行标识 ──
    if full_config:
        hparams["_run_name"] = full_config.get("run_name", "unknown")
        hparams["_config_file"] = full_config.get("_config_file", "unknown")
        hparams["_seed"] = full_config.get("seed", "?")
        hparams["_description"] = _describe_run(full_config)
        hparams["_timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 展平 model / data 配置
        for section in ["model", "data"]:
            if section in full_config:
                hparams.update(_flatten_config(full_config[section], section))

        # 模型实际状态（运行时检测）
        text_only = full_config.get("model", {}).get("text_only", False)
        if text_only:
            hparams["_model_mode"] = "text_only"
        elif full_config.get("model", {}).get("use_text_branch", True) is False:
            hparams["_model_mode"] = "geo_only"
        else:
            hparams["_model_mode"] = "multimodal"
        hparams["_energy_block_loaded"] = "unknown"  # 由 LightningModule 补充
        val_sets = full_config.get("data", {}).get("val_sets", [])
        if isinstance(val_sets, list) and val_sets:
            hparams["_val_sets"] = [s.get("name", f"val_{i}") for i, s in enumerate(val_sets)]

    # ── 训练参数（展平）──
    hparams.update(_flatten_config(training_cfg, "training"))

    # ── 对齐损失（独立标记，方便快速识别）──
    hparams["_align_enabled"] = training_cfg.get("align_beta", 0.0) > 0

    return hparams


def _describe_run(full_config: dict) -> str:
    """生成运行描述字符串。"""
    model = full_config.get("model", {})
    parts = []
    if model.get("text_only", False):
        parts.append("Text-Only")
    elif model.get("use_text_branch", True) is False:
        parts.append("Geo-Only")
    else:
        parts.append("Multimodal")
    frozen = model.get("freeze_equiformer", True)
    if frozen == "partial":
        parts.append("partial_EQ")
    elif frozen is False:
        parts.append("finetune_EQ")
    else:
        parts.append("frozen_EQ")
    if model.get("freeze_energy_block", True) is False:
        parts.append("train_Eeq")
    if model.get("use_invariant_head", True) is False:
        parts.append("affine_head")
    parts.append(f"dim{model.get('fused_dim', 256)}")
    data = full_config.get("data", {})
    if "train_parquet" in data:
        import os
        parts.append(os.path.splitext(os.path.basename(data["train_parquet"]))[0])
    return "|".join(parts)

def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean()


def compute_ewt(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.1,
) -> torch.Tensor:
    """Energy within Threshold：误差在 threshold eV 内的样本比例"""
    return ((pred - target).abs() < threshold).float().mean()


def keep_only_best_checkpoint(ckpt_dir: str | Path, best_path: str | None) -> Path | None:
    """只保留一份 best.ckpt，删除 last 与其它 epoch 文件/空目录。"""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return None

    best_src = Path(best_path).resolve() if best_path else None
    dest = ckpt_dir / "best.ckpt"

    if best_src is not None and best_src.is_file():
        if best_src.resolve() != dest.resolve():
            if dest.exists():
                dest.unlink()
            shutil.move(str(best_src), str(dest))
        keep = dest.resolve()
    elif dest.is_file():
        keep = dest.resolve()
    else:
        keep = None

    for ckpt in ckpt_dir.rglob("*.ckpt"):
        if keep is not None and ckpt.resolve() == keep:
            continue
        try:
            ckpt.unlink()
            print(f"[Trainer] 删除多余 checkpoint: {ckpt}")
        except OSError as exc:
            print(f"[Trainer] 无法删除 {ckpt}: {exc}")

    for path in sorted(ckpt_dir.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass

    return dest if dest.is_file() else None


def prune_lightning_log_to_best(log_dir: str | Path, monitor_key: str = "val/mae_mean") -> None:
    """把 TensorBoard 事件收成只含 monitor 最优那一轮；hparams.yaml / metrics.csv / SVG 不动。"""
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    event_files = list(log_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return

    ea = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not tags:
        return

    key = monitor_key if monitor_key in tags else ("val/mae" if "val/mae" in tags else None)
    if key is None:
        return

    best_step = None
    best_val = float("inf")
    for ev in ea.Scalars(key):
        if ev.value < best_val:
            best_val = ev.value
            best_step = ev.step
    if best_step is None:
        return

    kept: dict[str, tuple[int, float]] = {}
    for tag in tags:
        match = None
        for ev in ea.Scalars(tag):
            if ev.step == best_step:
                match = ev
                break
        if match is None:
            # 个别 tag 步数对不齐时，取同一 epoch 最近的点
            nearest = min(ea.Scalars(tag), key=lambda e: abs(e.step - best_step))
            match = nearest
        kept[tag] = (match.step, float(match.value))

    for f in event_files:
        try:
            f.unlink()
        except OSError as exc:
            print(f"[Trainer] 无法删除 {f}: {exc}")
            return

    writer = SummaryWriter(log_dir=str(log_dir))
    for tag, (step, value) in kept.items():
        writer.add_scalar(tag, value, global_step=step)
    writer.flush()
    writer.close()
    print(
        f"[Trainer] lightning_logs 已只保留最优一轮 "
        f"({key}={best_val:.4f}, step={best_step}): {log_dir}"
    )


# ---------------------------------------------------------------------------
# Lightning 模块
# ---------------------------------------------------------------------------

class EMFusionLightningModule(pl.LightningModule):
    """
    EM-Fusion PyTorch Lightning 训练模块。

    参数
    ----
    model  : EMFusionModel 实例
    config : 配置字典（见 em_fusion_full.yaml）
    """

    # 默认只走 Phase 1→2。Phase 3（unfreeze_all）由 v56 证实会把 Δ_text 撑爆。
    PHASE_SCHEDULE = {
        1: {"epoch_start": 0, "epoch_end": 3},
        2: {"epoch_start": 3, "epoch_end": 10**9},
    }

    def __init__(
        self,
        model: EMFusionModel,
        config: dict,
        full_config: dict | None = None,
        val_set_names: list[str] | None = None,
    ):
        """
        参数
        ----
        model         : EMFusionModel 实例
        config        : 训练参数字典（config['training'] 的子集或全量）
        full_config   : 完整配置字典（含 model/data/run 信息，用于丰富 hparams 日志）
        val_set_names : 多个验证集名称列表（与验证 DataLoader 顺序一一对应）
        """
        super().__init__()
        self.model = model
        self.config = config
        self.current_phase = 1
        self._geo_only = not model.use_text_branch
        self._text_only = getattr(model, "text_only", False)
        self.val_set_names = val_set_names or []

        # 单模态模式下不存在跨模态对齐；对齐只跟 align_beta>0，不再被 phase 强行打开
        self._align_supported = not (self._geo_only or self._text_only)

        # Huber 的 δ 以模型的 res_std 为单位（详见 losses.HuberLoss）
        norm_scale = float(getattr(model, "res_std", torch.tensor(1.0)))
        geo_aux_lambda = float(config.get("geo_aux_lambda", 0.0))
        # Geo-Only / Text-Only / v1 融合路径没有独立残差头，强制 λ=0
        if not getattr(model, "use_residual_fusion", False):
            geo_aux_lambda = 0.0
        self.criterion = EMFusionLoss(
            delta=config.get("huber_delta", 1.0),
            beta=config.get("align_beta", 0.1),
            temperature=config.get("temperature", 0.07),
            use_align=self._align_supported and float(config.get("align_beta", 0.0)) > 0,
            norm_scale=norm_scale,
            geo_aux_lambda=geo_aux_lambda,
        )

        # 从头训练时 MatBERT 没有预训练权重，不再按 Phase 1 冻住。
        self._scratch = not getattr(model, "load_pretrained", True)
        if self._align_supported and not self._scratch:
            self.model.set_training_phase(1)

        # 构建丰富的 hparams 用于日志识别
        hparams = _build_hparams(config, full_config)
        # 补充运行时检测的信息
        if not self._text_only:
            hparams["_energy_block_loaded"] = getattr(model.geo_branch, "_has_energy_block", False)
        else:
            hparams["_energy_block_loaded"] = False
        hparams["_param_count"] = model.count_parameters()
        self.save_hyperparameters(hparams)
        # 只把 monitor 刷新时的验证指标写入 hparams，避免末轮冒充 best
        self._best_monitor = float("inf")
        self._best_snapshot: dict | None = None
        self._epoch_history: list[dict] = []

    # ------------------------------------------------------------------
    # 阶段切换（在 on_train_epoch_start 中调用）
    # ------------------------------------------------------------------

    def _update_phase(self, epoch: int, force: bool = False):
        """
        按 epoch 同步训练相位与对齐损失开关。

        force=True 用于 fit 开始时的一次性同步：从 checkpoint 中途 resume 时
        current_phase 仍是初始值 1，若只在「相位发生变化」时才应用，
        解冻状态与 use_align 就可能与实际 epoch 不一致。
        """
        if not self._align_supported or getattr(self, "_scratch", False):
            return  # Geo-Only / Text-Only，或从头训练时不切换冻结阶段

        new_phase = 2
        for phase, sched in self.PHASE_SCHEDULE.items():
            if sched["epoch_start"] <= epoch < sched["epoch_end"]:
                new_phase = phase
                break

        if force or new_phase != self.current_phase:
            self.current_phase = new_phase
            self.model.set_training_phase(new_phase)
            # 对齐只跟 β，不跟 phase：v2/v3 默认 align_beta=0
            self.criterion.use_align = self._align_supported and self.criterion.beta > 0
            print(
                f"[Trainer] Phase {new_phase} (epoch {epoch}), "
                f"use_align={self.criterion.use_align}"
            )

    def on_fit_start(self):
        self._update_phase(self.current_epoch, force=True)

    def on_train_epoch_start(self):
        self._update_phase(self.current_epoch)

    def on_train_end(self):
        """训练结束后把 **best ckpt 那一轮** 的验证指标写入 hparams.yaml。"""
        import yaml
        def get_snap(k, default=None):
            if not self._best_snapshot:
                return default
            return self._best_snapshot.get(k, default)

        ckpt_cb = getattr(self.trainer, "checkpoint_callback", None)
        ckpt_score = None
        ckpt_epoch = get_snap("epoch")
        if ckpt_cb is not None and getattr(ckpt_cb, "best_model_score", None) is not None:
            ckpt_score = float(ckpt_cb.best_model_score)
        best_path = str(ckpt_cb.best_model_path) if ckpt_cb else None
        if self.trainer.is_global_zero and ckpt_cb is not None:
            out_dir = getattr(ckpt_cb, "dirpath", None)
            if out_dir:
                kept = keep_only_best_checkpoint(out_dir, best_path)
                if kept is not None:
                    best_path = str(kept)

        results = {
            "_result_best_epoch": ckpt_epoch,
            "_result_last_epoch": self.current_epoch,
            "_result_best_val_mae": get_snap("val/mae"),
            "_result_best_val_mae_mean": get_snap("val/mae_mean"),
            "_result_best_val_mae_geo_mean": get_snap("val/mae_geo_mean"),
            "_result_best_val_ewt_0.1": get_snap("val/ewt_0.1"),
            "_result_best_val_ewt_0.5": get_snap("val/ewt_0.5"),
            "_result_best_train_mae": get_snap("train/mae_epoch"),
            "_result_best_checkpoint": best_path,
            "_result_ckpt_mae_mean": ckpt_score if ckpt_score is not None else get_snap("val/mae_mean"),
        }

        for name in self.val_set_names:
            results[f"_result_{name}_mae"] = get_snap(f"val/{name}/mae")
            results[f"_result_{name}_mae_geo"] = get_snap(f"val/{name}/mae_geo")
            results[f"_result_{name}_ewt_0.1"] = get_snap(f"val/{name}/ewt_0.1")
            results[f"_result_{name}_ewt_0.5"] = get_snap(f"val/{name}/ewt_0.5")

        # 写入日志目录下的 hparams.yaml（仅 rank 0）
        if not self.trainer.is_global_zero:
            return
        log_dir = None
        if self.logger and hasattr(self.logger, "log_dir"):
            log_dir = self.logger.log_dir
        else:
            log_dir = self.trainer.default_root_dir

        hparams_path = os.path.join(log_dir, "hparams.yaml")
        if os.path.exists(hparams_path):
            with open(hparams_path, "r") as f:
                existing = yaml.safe_load(f) or {}
            existing.update(results)
            with open(hparams_path, "w") as f:
                yaml.dump(existing, f, default_flow_style=False, allow_unicode=True)
            print(f"\n[Trainer] 训练结果已追加到: {hparams_path}")

        write_epoch_artifacts(
            log_dir,
            self._epoch_history,
            self.val_set_names,
            best_epoch=ckpt_epoch,
        )
        print(f"[Trainer] 已写入 {os.path.join(log_dir, 'metrics.csv')} / loss.svg / mae.svg")

    def on_train_epoch_end(self):
        """每个 epoch 结束打印简洁汇总（含多个验证集各自结果）。"""
        logs = self.trainer.callback_metrics
        def get(k):
            v = logs.get(k)
            return f"{v:.4f}" if v is not None else "----"

        header = f"Epoch {self.current_epoch:2d}/{self.trainer.max_epochs}"
        line1 = f"  train | loss: {get('train/loss_epoch')}  mae: {get('train/mae_epoch')}  mae_geo: {get('train/mae_geo_epoch')}  ewt@0.1: {get('train/ewt_0.1_epoch')}  ewt@0.5: {get('train/ewt_0.5_epoch')}"
        if not self._geo_only:
            line1 += f"  gate_α: {get('train/gate_alpha_epoch')}"

        lines = [header, line1]
        if self.val_set_names:
            for name in self.val_set_names:
                line = (f"  {name:14s} | loss: {get(f'val/{name}/loss')}  "
                        f"mae: {get(f'val/{name}/mae')}  "
                        f"mae_geo: {get(f'val/{name}/mae_geo')}  "
                        f"ewt@0.1: {get(f'val/{name}/ewt_0.1')}  "
                        f"ewt@0.5: {get(f'val/{name}/ewt_0.5')}")
                if not self._geo_only:
                    line += f"  gate_α: {get(f'val/{name}/gate_alpha')}"
                lines.append(line)
            lines.append(f"  {'mae_mean':14s} | {get('val/mae_mean')}  mae_geo_mean: {get('val/mae_geo_mean')}")
        else:
            line2 = f"  val   | loss: {get('val/loss')}  mae: {get('val/mae')}  ewt@0.1: {get('val/ewt_0.1')}  ewt@0.5: {get('val/ewt_0.5')}"
            if not self._geo_only:
                line2 += f"  gate_α: {get('val/gate_alpha')}"
            lines.append(line2)

        print(f"\n{'='*70}\n" + "\n".join(lines) + f"\n{'='*70}")
        self._record_epoch_row()

    def on_validation_epoch_end(self):
        """四个验证集 MAE 的宏平均，作为选模型和早停指标。"""
        if not self.val_set_names:
            self._record_epoch_row()
            return
        self._log_val_macro("val/mae_mean", [f"val/{n}/mae" for n in self.val_set_names])
        self._log_val_macro("val/mae_geo_mean", [f"val/{n}/mae_geo" for n in self.val_set_names])
        mean = self.trainer.callback_metrics.get("val/mae_mean")
        if mean is not None:
            self._maybe_snapshot_best(float(mean.detach().cpu() if torch.is_tensor(mean) else mean))
        self._record_epoch_row()

    def _record_epoch_row(self) -> None:
        """把当前 epoch 的 train/val 指标记进 history，rank 0 同步写 CSV。"""
        if getattr(self.trainer, "sanity_checking", False):
            return
        row = collect_epoch_row(
            int(self.current_epoch),
            self.trainer.callback_metrics,
            self.val_set_names,
        )
        if self._epoch_history and self._epoch_history[-1].get("epoch") == row["epoch"]:
            self._epoch_history[-1] = row
        else:
            self._epoch_history.append(row)
        if not self.trainer.is_global_zero:
            return
        log_dir = None
        if self.logger and hasattr(self.logger, "log_dir"):
            log_dir = self.logger.log_dir
        if log_dir:
            write_metrics_csv(
                os.path.join(log_dir, "metrics.csv"),
                self._epoch_history,
                self.val_set_names,
            )

    def _log_val_macro(self, log_key: str, metric_keys: list[str]) -> None:
        vals = []
        for key in metric_keys:
            v = self.trainer.callback_metrics.get(key)
            if v is None:
                continue
            if not torch.is_tensor(v):
                v = torch.tensor(float(v), device=self.device)
            vals.append(v.detach().float())
        if not vals:
            return
        mean = torch.stack(vals).mean()
        self.log(log_key, mean, prog_bar=log_key == "val/mae_mean", sync_dist=True)

    def _maybe_snapshot_best(self, score: float) -> None:
        """monitor 创新低时冻结当时的验证指标，供 on_train_end 写入 hparams。"""
        if getattr(self.trainer, "sanity_checking", False):
            return
        if score >= self._best_monitor:
            return
        self._best_monitor = score
        snap: dict = {"epoch": int(self.current_epoch), "val/mae_mean": score}
        logs = self.trainer.callback_metrics
        keys = [
            "val/mae", "val/mae_geo", "val/mae_geo_mean",
            "val/ewt_0.1", "val/ewt_0.5", "train/mae_epoch",
        ]
        for name in self.val_set_names:
            keys += [
                f"val/{name}/mae", f"val/{name}/mae_geo",
                f"val/{name}/ewt_0.1", f"val/{name}/ewt_0.5",
            ]
        for k in keys:
            v = logs.get(k)
            if v is None:
                continue
            snap[k] = float(v.detach().cpu() if torch.is_tensor(v) else v)
        self._best_snapshot = snap

    # ------------------------------------------------------------------
    # 前向步骤（训练/验证共用）
    # ------------------------------------------------------------------

    def _shared_step(self, batch: dict, stage: str, dataloader_idx: int = 0) -> dict:
        graph = batch["graph"]
        input_ids = batch["text_input_ids"]
        attention_mask = batch["text_attention_mask"]
        true_energy = batch["energy"]
        cached_feat = batch.get("cached_text_feat", None)

        # 前向
        out = self.model(
            graph_batch=graph,
            input_ids=input_ids,
            attention_mask=attention_mask,
            cached_text_feat=cached_feat,
            text_complete=batch.get("text_complete", None),
        )

        # 损失
        loss_dict = self.criterion(
            pred_energy=out["energy"],
            true_energy=true_energy,
            geo_feat=out["geo_feat"],
            text_feat=out["text_feat"],
            pred_energy_geo=out.get("energy_geo"),
        )

        # 指标
        mae = compute_mae(out["energy"], true_energy)
        ewt_01 = compute_ewt(out["energy"], true_energy, 0.1)
        ewt_05 = compute_ewt(out["energy"], true_energy, 0.5)
        mae_geo = None
        if out.get("energy_geo") is not None:
            mae_geo = compute_mae(out["energy_geo"], true_energy)

        bs = true_energy.size(0)
        is_val = (stage != "train")
        on_step = (stage == "train")

        def _log(key: str, value, prog_bar: bool = False):
            self.log(key, value, on_step=on_step, on_epoch=True, prog_bar=prog_bar,
                     sync_dist=is_val, batch_size=bs, add_dataloader_idx=False)

        # ── 训练阶段：固定 train/ 前缀 ──
        if stage == "train":
            _log("train/loss", loss_dict["total"], prog_bar=True)
            _log("train/mae", mae, prog_bar=True)
            _log("train/huber_loss", loss_dict["huber"])
            _log("train/huber_geo", loss_dict["huber_geo"])
            _log("train/ewt_0.1", ewt_01)
            _log("train/ewt_0.5", ewt_05)
            if mae_geo is not None:
                _log("train/mae_geo", mae_geo)
            if not self._geo_only:
                _log("train/align_loss", loss_dict["align"])
                _log("train/gate_alpha", out["gate_alpha"].mean())
            if "text_delta" in out:
                _log("train/text_delta_abs", out["text_delta"].abs().mean())
            if "text_keep" in out:
                _log("train/text_keep", out["text_keep"].mean())
            return {"loss": loss_dict["total"], "mae": mae}

        # ── 验证/测试阶段：按验证集名分集记录 + 主验证集沿用 val/ 前缀 ──
        val_name = self._get_val_name(dataloader_idx)
        named_prefix = f"{stage}/{val_name}" if val_name else stage

        _log(f"{named_prefix}/loss", loss_dict["total"])
        _log(f"{named_prefix}/mae", mae)
        _log(f"{named_prefix}/ewt_0.1", ewt_01)
        _log(f"{named_prefix}/ewt_0.5", ewt_05)
        if mae_geo is not None:
            _log(f"{named_prefix}/mae_geo", mae_geo)
        if not self._geo_only:
            _log(f"{named_prefix}/gate_alpha", out["gate_alpha"].mean())
        if "text_delta" in out:
            _log(f"{named_prefix}/text_delta_abs", out["text_delta"].abs().mean())

        # 主验证集（dataloader_idx==0）同时记录到 val/ 前缀，保持 checkpoint 监控兼容
        if dataloader_idx == 0:
            _log("val/loss", loss_dict["total"], prog_bar=True)
            _log("val/mae", mae, prog_bar=True)
            _log("val/ewt_0.1", ewt_01)
            _log("val/ewt_0.5", ewt_05)
            if mae_geo is not None:
                _log("val/mae_geo", mae_geo)
            if not self._geo_only:
                _log("val/gate_alpha", out["gate_alpha"].mean())

        return {"loss": loss_dict["total"], "mae": mae}

    def _get_val_name(self, dataloader_idx: int) -> str | None:
        """由验证 DataLoader 索引得到验证集名称。"""
        if not self.val_set_names:
            return None
        if dataloader_idx < len(self.val_set_names):
            return self.val_set_names[dataloader_idx]
        return f"val_{dataloader_idx}"

    def training_step(self, batch: dict, batch_idx: int):
        return self._shared_step(batch, "train")["loss"]

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        self._shared_step(batch, "val", dataloader_idx=dataloader_idx)

    def test_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        self._shared_step(batch, "test", dataloader_idx=dataloader_idx)

    # ------------------------------------------------------------------
    # 优化器（分层学习率）
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        cfg = self.config
        is_text_only = getattr(self.model, "text_only", False)

        param_groups = []
        weight_decay = cfg.get("weight_decay", 1e-2)
        # 缺省与 weight_decay 相同，旧配置的 backbone 衰减不变。
        wd_equiformer = cfg.get("wd_equiformer", weight_decay)

        # EquiformerV2 Backbone（text_only 模式不加载）
        if not is_text_only:
            param_groups += [
                {
                    "params": self.model.geo_branch.backbone.parameters(),
                    "lr": cfg.get("lr_equiformer", 1e-4),
                    "weight_decay": wd_equiformer,
                    "name": "equiformer_backbone",
                },
            ]
            proj_params = [
                p for p in self.model.geo_branch.output_proj.parameters() if p.requires_grad
            ]
            if proj_params:
                param_groups.append({
                    "params": proj_params,
                    "lr": cfg.get("lr_fusion", 1e-4),
                    "weight_decay": weight_decay,
                    "name": "equiformer_proj",
                })
            # multi 池化的注意力权重原先不在优化器里，一直停在随机初始化。
            attn_score = getattr(self.model.geo_branch, "attn_score", None)
            if attn_score is not None:
                attn_params = [p for p in attn_score.parameters() if p.requires_grad]
                if attn_params:
                    param_groups.append({
                        "params": attn_params,
                        "lr": cfg.get("lr_fusion", 1e-4),
                        "weight_decay": weight_decay,
                        "name": "equiformer_attn_pool",
                    })
            energy_block = getattr(self.model.geo_branch, "energy_block", None)
            if energy_block is not None:
                eb_params = [p for p in energy_block.parameters() if p.requires_grad]
                if eb_params:
                    param_groups.append({
                        "params": eb_params,
                        "lr": cfg.get("lr_energy_block", 1e-4),
                        "weight_decay": cfg.get("wd_energy_block", 0.0),
                        "name": "energy_block",
                    })

        if not self._geo_only or is_text_only:
            param_groups += [
                # MatBERT BERT 主体
                {
                    "params": self.model.text_branch.bert.parameters(),
                    "lr": cfg.get("lr_matbert", 5e-6),
                    "weight_decay": weight_decay,
                    "name": "matbert",
                },
                # MatBERT 投影头
                {
                    "params": self.model.text_branch.projection.parameters(),
                    "lr": cfg.get("lr_fusion", 1e-4),
                    "weight_decay": weight_decay,
                    "name": "matbert_proj",
                },
            ]

            # 融合模块（text_only 模式不加载）
            if not is_text_only:
                param_groups.append({
                    "params": self.model.fusion.parameters(),
                    "lr": cfg.get("lr_fusion", 1e-4),
                    "weight_decay": weight_decay,
                    "name": "fusion",
                })

        # 预测头 + 文本残差头；仿射标定不加 weight decay。
        # 关掉不变头时 pred_head 已冻结，不要放进优化器。
        head_params = [p for p in self.model.pred_head.parameters() if p.requires_grad]
        if getattr(self.model, "delta_head", None) is not None:
            head_params += [p for p in self.model.delta_head.parameters() if p.requires_grad]
        if head_params:
            param_groups.append({
                "params": head_params,
                "lr": cfg.get("lr_fusion", 1e-4),
                "weight_decay": weight_decay,
                "name": "pred_head",
            })
        affine_params = [
            p for p in (self.model.e_scale, self.model.e_shift) if p.requires_grad
        ]
        if affine_params:
            param_groups.append({
                "params": affine_params,
                "lr": cfg.get("lr_fusion", 1e-4),
                "weight_decay": 0.0,
                "name": "energy_affine",
            })

        optimizer = optim.AdamW(param_groups)

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cfg.get("max_epochs", 30),
            eta_min=cfg.get("lr_min", 1e-6),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
