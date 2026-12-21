"""
finetune_mxene.py
-----------------
EM-Fusion 在自建 HER_MXene 数据集上的微调入口（自包含，不改动 em_fusion 包源码）。

与 scripts/finetune.py 的区别：
  - MxeneDataset 子类：适配 HER_MXene.lmdb 的 PyG 2.x Data 格式（字段在 _store），
    而 em_dataset.EMFusionDataset 只适配 OC20 旧版 PyG（字段在 __dict__）。
  - freeze_geo_features：只冻结几何特征提取器（backbone + 读出 + energy_block），
    保留 pred_head / 仿射 / 融合 / MatBERT 可训练（下游新目标需要重训回归头）。
  - load_full_checkpoint：整包载入时跳过 e_scale/e_shift/res_std，保留 MXene 标定，
    避免被起点 checkpoint 的 OC20 仿射值覆盖。

使用：
    python scripts/finetune_mxene.py --config configs/her_mxene_finetune.yaml
"""

from __future__ import annotations

import argparse
import os
import pickle
import warnings
from pathlib import Path

# transformers 旧 PyTorch pytree API；与训练无关，屏蔽刷屏
warnings.filterwarnings(
    "ignore", message=r".*_register_pytree_node.*deprecated.*", category=FutureWarning
)

import yaml
import torch
import torch._dynamo  # noqa: F401
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from em_fusion.models.em_fusion import EMFusionModel
from em_fusion.training.trainer import (
    EMFusionLightningModule,
    keep_only_best_checkpoint,
    prune_lightning_log_to_best,
)
from em_fusion.dataset.em_dataset import EMFusionDataset, collate_fn, lmdb_worker_init


# ---------------------------------------------------------------------------
# PyG 2.x 记录归一化
# ---------------------------------------------------------------------------

def _normalize_record(d):
    """把 LMDB 里 pickle 出的对象统一成字段 dict。

    - 新版 PyG 2.x Data：字段在 `_store` 里（__dict__ 只有 _store/_edge_attr_cls/_tensor_attr_cls）
    - 旧版 PyG Data：字段直接在 __dict__ 里
    """
    if isinstance(d, dict):
        return d
    dd = getattr(d, "__dict__", None)
    if dd is None:
        raise TypeError(f"无法解析的 LMDB 记录类型: {type(d)}")
    store = dd.get("_store")
    if store is not None and hasattr(store, "keys"):
        return {k: store[k] for k in list(store.keys())}
    return dict(dd)


class MxeneDataset(EMFusionDataset):
    """HER_MXene 数据集：几何存 PyG 2.x Data，覆写两条记录读取路径以兼容。"""

    def _record_dict(self, idx: int) -> dict:
        with self._ensure_env().begin() as txn:
            raw = txn.get(str(idx).encode())
            if raw is None:
                raise IndexError(f"样本索引 {idx} 不存在于 {self.lmdb_path}")
            d = pickle.loads(raw)
        return _normalize_record(d)

    def _build_sid_to_idx(self) -> dict:
        cache = self.sid_map_cache or (str(self.lmdb_path) + ".sid2idx.pkl")
        if os.path.exists(cache):
            try:
                with open(cache, "rb") as f:
                    m = pickle.load(f)
                if isinstance(m, dict) and len(m) == self._lmdb_length():
                    print(f"[MxeneDataset] 加载 sid→idx 缓存 ({len(m):,} 条)")
                    return m
            except Exception as e:  # noqa: BLE001
                print(f"[MxeneDataset] 缓存加载失败，重新扫描: {e}")

        print("[MxeneDataset] 扫描 LMDB 构建 sid→idx 映射（一次性）...")
        m: dict = {}
        with self._ensure_env().begin() as txn:
            with txn.cursor() as cur:
                for key, value in cur:
                    if key in (b"length", b"metadata"):
                        continue
                    try:
                        idx = int(key.decode())
                    except (ValueError, UnicodeDecodeError):
                        continue
                    dd = _normalize_record(pickle.loads(value))
                    m[int(dd.get("sid", idx))] = idx

        with open(cache, "wb") as f:
            pickle.dump(m, f)
        print(f"[MxeneDataset] sid→idx 映射完成 ({len(m):,} 条) → {cache}")
        return m


# ---------------------------------------------------------------------------
# 模型构建 / 冻结 / 载入
# ---------------------------------------------------------------------------

def build_model(model_cfg: dict) -> EMFusionModel:
    """按 model 段构造 EMFusionModel（架构需与 finetune_checkpoint 产出时一致）。"""
    return EMFusionModel(
        fused_dim=model_cfg.get("fused_dim", 256),
        matbert_name=model_cfg.get("matbert_name", "matBert/matbert-base-uncased"),
        num_attn_heads=model_cfg.get("num_attn_heads", 8),
        dropout=model_cfg.get("dropout", 0.1),
        eq_checkpoint=model_cfg.get("eq_checkpoint", "checkpoints/eq2_31M_ec4_allmd.pt"),
        freeze_equiformer=model_cfg.get("freeze_equiformer", True),
        use_text_branch=model_cfg.get("use_text_branch", True),
        text_only=model_cfg.get("text_only", False),
        ebase_calib=model_cfg.get("ebase_calib", None),
        use_ebase=model_cfg.get("use_ebase", True),
        geo_pool_mode=model_cfg.get("geo_pool_mode", "multi"),
        geo_max_degree=model_cfg.get("geo_max_degree", 2),
        num_unfrozen_blocks=model_cfg.get("num_unfrozen_blocks", 2),
        fusion_type=model_cfg.get("fusion_type", "xattn"),
        use_gate=model_cfg.get("use_gate", True),
        use_film=model_cfg.get("use_film", True),
        use_token_fusion=model_cfg.get("use_token_fusion", True),
        align_dim=model_cfg.get("align_dim", 128),
        use_residual_fusion=model_cfg.get("use_residual_fusion", True),
        text_dropout=model_cfg.get("text_dropout", 0.3),
        freeze_energy_block=model_cfg.get("freeze_energy_block", True),
        use_invariant_head=model_cfg.get("use_invariant_head", True),
        load_pretrained=model_cfg.get("load_pretrained", True),
        align_checkpoint=model_cfg.get("align_checkpoint"),
    )


def load_full_checkpoint(
    model: EMFusionModel,
    ckpt_path: str,
    skip_keys: tuple = ("model.e_scale", "model.e_shift", "model.res_std"),
) -> None:
    """整包载入 model.* 权重，但跳过 e_scale/e_shift/res_std，保留 MXene 标定。"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    prefix = "model."
    mapped: dict = {}
    skipped: list = []
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        if k in skip_keys:
            skipped.append(k)
            continue
        mapped[k[len(prefix):]] = v
    if not mapped:
        raise RuntimeError(f"checkpoint 无 {prefix} 前缀权重: {ckpt_path}")
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    print(f"[finetune_mxene] 已载入完整权重 {len(mapped)} 个张量 ← {ckpt_path}")
    if skipped:
        print(f"[finetune_mxene] ⏭ 跳过标定键（保留 MXene 标定）: {skipped}")
    if missing:
        print(f"[finetune_mxene] ⚠️ missing（保持当前初始化）: {missing}")
    if unexpected:
        print(f"[finetune_mxene] ⚠️ unexpected（已忽略）: {unexpected}")


def freeze_geo_features(model: EMFusionModel) -> None:
    """冻结几何特征提取器（backbone + 读出 + energy_block），保留 pred_head/仿射/融合/文本可训练。"""
    for param in model.geo_branch.parameters():
        param.requires_grad = False
    model.freeze_geo_trunk = True
    if not getattr(model, "use_ebase", True):
        model.e_scale.requires_grad = False  # 无 E_base 锚点时 e_scale 不参与前向
    print("[finetune_mxene] 几何特征提取器已冻结：反传只到 pred_head / fusion / delta_head / MatBERT")


# ---------------------------------------------------------------------------
# 训练基础设施
# ---------------------------------------------------------------------------

class MinEpochEarlyStopping(EarlyStopping):
    """patience 计数在 min_epochs 之前不生效，避免早期抖动过早掐死模型。"""

    def __init__(self, min_epochs: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.min_epochs = int(min_epochs)

    def _run_early_stopping_check(self, trainer):
        super()._run_early_stopping_check(trainer)
        if trainer.current_epoch < self.min_epochs:
            self.wait_count = 0
            trainer.should_stop = False


def _setup_acceleration(config: dict) -> None:
    if config["training"].get("precision", "32") in ("bf16-mixed", "16-mixed"):
        torch.set_float32_matmul_precision("high")  # TF32 加速
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True


def _dataloader_kwargs(num_workers: int, *, persistent: bool) -> dict:
    """Linux + LMDB + CUDA：worker 必须 forkserver/spawn，不能继承父进程的 lmdb.Environment。"""
    kwargs: dict = {
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": True,
        "worker_init_fn": lmdb_worker_init,
    }
    if num_workers > 0:
        kwargs.update(
            prefetch_factor=2,
            persistent_workers=persistent,
            multiprocessing_context="forkserver",
        )
    return kwargs


def build_dataloaders(config: dict):
    data_cfg = config["data"]
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass

    mask_ads = bool(data_cfg.get("mask_adsorbate", False))
    matbert_name = config["model"]["matbert_name"]
    max_len = data_cfg.get("max_text_len", 256)
    cache_dir = data_cfg.get("text_cache_dir", None)

    train_dataset = MxeneDataset(
        lmdb_path=data_cfg["train_lmdb"],
        text_parquet=data_cfg["train_text_parquet"],
        tokenizer_name=matbert_name,
        max_text_len=max_len,
        text_cache_dir=cache_dir,
        mask_adsorbate=mask_ads,
    )

    val_sets = data_cfg.get("val_sets", [])
    if not val_sets:
        raise ValueError("配置缺少 data.val_sets（至少需要一个验证集）")

    num_workers = int(data_cfg.get("num_workers", 8))
    val_workers = min(num_workers, 4)

    val_loaders, val_names = [], []
    for vs in val_sets:
        name = vs.get("name", f"val_{len(val_names)}")
        ds = MxeneDataset(
            lmdb_path=vs["lmdb"],
            text_parquet=vs.get("text_parquet"),
            tokenizer_name=matbert_name,
            max_text_len=max_len,
            text_cache_dir=cache_dir,
            mask_adsorbate=mask_ads,
        )
        val_names.append(name)
        val_loaders.append(DataLoader(
            ds,
            batch_size=config["training"]["batch_size"] * 2,
            shuffle=False,
            **_dataloader_kwargs(val_workers, persistent=False),
        ))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        **_dataloader_kwargs(num_workers, persistent=True),
    )
    return train_loader, val_loaders, val_names


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_config(config: dict, config_path: str = "") -> None:
    print(f"[finetune_mxene] config: {config_path or config.get('run_name', 'unknown')}")
    pl.seed_everything(config.get("seed", 42))
    _setup_acceleration(config)

    model_cfg = config["model"]
    model = build_model(model_cfg)

    finetune_ckpt = model_cfg.get("finetune_checkpoint")
    if finetune_ckpt:
        load_full_checkpoint(model, finetune_ckpt)
    else:
        print("[finetune_mxene] 未设置 finetune_checkpoint：使用构造时的初始化（从头训练）")

    if model_cfg.get("freeze_geo_features", False):
        freeze_geo_features(model)

    print("\n[finetune_mxene] 模型参数：")
    for k, v in model.count_parameters().items():
        print(f"  {k:20s}: {v:>12,}")

    config["_config_file"] = config_path
    train_loader, val_loaders, val_names = build_dataloaders(config)
    pl_model = EMFusionLightningModule(
        model, config["training"], full_config=config, val_set_names=val_names,
    )
    val_desc = " | ".join(f"{n}: {len(l.dataset):,}" for n, l in zip(val_names, val_loaders))
    print(f"\n[finetune_mxene] Train: {len(train_loader.dataset):,} | Val: {val_desc}")

    monitor = "val/mae_mean" if len(val_names) > 1 else "val/mae"
    ckpt_dir = config.get("output_dir", "./checkpoints/her_mxene_finetune")
    checkpoint_cb = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="em_fusion-epoch{epoch:02d}",
        monitor=monitor,
        mode="min",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    min_epochs = int(config["training"].get("min_epochs", 0))
    early_stop = MinEpochEarlyStopping(
        monitor=monitor,
        patience=config["training"].get("early_stop_patience", 10),
        mode="min",
        min_epochs=min_epochs,
    )

    trainer = pl.Trainer(
        max_epochs=config["training"].get("max_epochs", 30),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=config["training"].get("num_gpus", 1),
        strategy="ddp_find_unused_parameters_true"
            if config["training"].get("num_gpus", 1) > 1 else "auto",
        callbacks=[checkpoint_cb, lr_monitor, early_stop],
        logger=True,
        gradient_clip_val=config["training"].get("grad_clip", 1.0),
        accumulate_grad_batches=config["training"].get("grad_accum", 1),
        log_every_n_steps=10,
        val_check_interval=1.0,
        precision=config["training"].get("precision", "bf16-mixed"),
    )

    if config["training"].get("compile_model", False):
        torch._dynamo.config.suppress_errors = True
        pl_model.model = torch.compile(pl_model.model, mode="reduce-overhead")

    print(
        f"\n[finetune_mxene] 开始微调：max_epochs={config['training'].get('max_epochs', 30)} "
        f"(min_epochs={min_epochs}, patience={config['training'].get('early_stop_patience', 10)})"
    )
    trainer.fit(pl_model, train_loader, val_loaders)

    if trainer.is_global_zero:
        kept = keep_only_best_checkpoint(ckpt_dir, checkpoint_cb.best_model_path)
        log_dir = getattr(trainer.logger, "log_dir", None)
        if log_dir:
            experiment = getattr(trainer.logger, "experiment", None)
            if experiment is not None and hasattr(experiment, "flush"):
                experiment.flush()
            if experiment is not None and hasattr(experiment, "close"):
                experiment.close()
            if hasattr(trainer.logger, "finalize"):
                trainer.logger.finalize("success")
            prune_lightning_log_to_best(log_dir, monitor if len(val_names) > 1 else "val/mae")
        print(f"\n[finetune_mxene] 完成！best checkpoint: {kept or checkpoint_cb.best_model_path}")


def main(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run_config(config, config_path=config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EM-Fusion MXene 微调（PyG 2.x 数据适配 + 冻结几何特征）")
    parser.add_argument("--config", type=str, default="configs/her_mxene_finetune.yaml")
    args = parser.parse_args()
    main(args.config)
