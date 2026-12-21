"""
finetune.py
-----------
EM-Fusion 微调专用入口。

只做一件事：从完整 checkpoint（model.finetune_checkpoint）载入全部权重，
冻结几何主干（freeze_geo_trunk），在目标子集上微调 fusion / delta_head / MatBERT 顶 4 层。

与 scripts/train.py 的区别：
  - 不处理 backbone_init / align_checkpoint / geo_ft 等其它路径，只走「整包载入 + 冻结几何 + 微调」。
  - 载入前核对 checkpoint 的 model.* 键与模型结构，打印 missing / unexpected 但不中止。
  - 不依赖 train.py（自包含），只复用 em_fusion 包。

使用：
    python scripts/finetune.py --config configs/finetune_metal_lowidx_v2.yaml
"""

from __future__ import annotations

import argparse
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
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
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


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _setup_acceleration(config: dict) -> None:
    if config["training"].get("precision", "32") in ("bf16-mixed", "16-mixed"):
        torch.set_float32_matmul_precision("high")   # TF32 加速
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True


def build_model(model_cfg: dict) -> EMFusionModel:
    """按 model 段构造 EMFusionModel（架构需与 finetune_checkpoint 产出时完全一致）。"""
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
    )


def load_full_checkpoint(model: EMFusionModel, ckpt_path: str) -> None:
    """载入完整 checkpoint 的 model.* 权重；打印 missing / unexpected 但不中止。"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    prefix = "model."
    mapped = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    if not mapped:
        raise RuntimeError(f"checkpoint 无 {prefix} 前缀权重: {ckpt_path}")
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    print(f"[finetune] 已载入完整权重 {len(mapped)} 个张量 ← {ckpt_path}")
    if missing:
        print(f"[finetune] ⚠️ missing（保持当前初始化）: {missing}")
    if unexpected:
        print(f"[finetune] ⚠️ unexpected（已忽略）: {unexpected}")


def freeze_geometry(model: EMFusionModel) -> None:
    """冻结几何主干：backbone / 读出 / PredHead / 仿射 a,b；前向里 F_geo、E_base detach。"""
    for module in (model.geo_branch, model.pred_head):
        for param in module.parameters():
            param.requires_grad = False
    model.e_scale.requires_grad = False
    model.e_shift.requires_grad = False
    model.freeze_geo_trunk = True
    print("[finetune] 几何主干已冻结：反传只到 fusion / delta_head / MatBERT")


def unfreeze_all_params(model: EMFusionModel) -> None:
    """全参数解冻：几何 backbone / energy_block / 读出 / MatBERT 全量 / 融合 / 头 / 仿射 全部反传。"""
    for param in model.parameters():
        param.requires_grad = True
    model.freeze_geo_trunk = False   # 前向不再 detach F_geo / E_base

    # 关掉 trainer 的 Phase 1→2 冻结调度：把 load_pretrained 置 False，让 EMFusionLightningModule
    # 的 _scratch=True，从而跳过 set_training_phase。几何结构已在构造时按 eq2_31M 正确建立
    # （归一化常量正确），这里只影响 trainer 的调度分支，不影响已载入的权重。
    model.load_pretrained = False
    print("[finetune] 全参数解冻：几何 + energy_block + MatBERT 全量参与反传")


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

    train_dataset = EMFusionDataset(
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
        ds = EMFusionDataset(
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


def main(config_path: str) -> None:
    config = load_config(config_path)
    print(f"[finetune] config: {config_path}")
    pl.seed_everything(config.get("seed", 42))
    _setup_acceleration(config)

    model_cfg = config["model"]
    model = build_model(model_cfg)

    finetune_ckpt = model_cfg.get("finetune_checkpoint")
    if not finetune_ckpt:
        raise ValueError("微调脚本要求 model.finetune_checkpoint 指定起点权重")
    load_full_checkpoint(model, finetune_ckpt)

    if model_cfg.get("full_finetune", False):
        unfreeze_all_params(model)
    elif model_cfg.get("freeze_geo_trunk", False):
        freeze_geometry(model)

    param_info = model.count_parameters()
    print("\n[finetune] 模型参数：")
    for k, v in param_info.items():
        print(f"  {k:20s}: {v:>12,}")

    config["_config_file"] = config_path
    train_loader, val_loaders, val_names = build_dataloaders(config)
    pl_model = EMFusionLightningModule(
        model, config["training"], full_config=config, val_set_names=val_names,
    )
    val_desc = " | ".join(f"{n}: {len(l.dataset):,}" for n, l in zip(val_names, val_loaders))
    print(f"\n[finetune] Train: {len(train_loader.dataset):,} | Val: {val_desc}")

    monitor = "val/mae_mean" if len(val_names) > 1 else "val/mae"
    ckpt_dir = config.get("output_dir", "./checkpoints/finetune")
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
        logger=True,   # 微调默认走 TensorBoard（config 里 use_wandb=false）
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
        f"\n[finetune] 开始微调：max_epochs={config['training'].get('max_epochs', 30)} "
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
        print(f"\n[finetune] 完成！best checkpoint: {kept or checkpoint_cb.best_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EM-Fusion 微调（加载完整 checkpoint + 冻结几何 + 子集微调）"
    )
    parser.add_argument(
        "--config", type=str, default="configs/finetune_metal_lowidx_v2.yaml"
    )
    args = parser.parse_args()
    main(args.config)
