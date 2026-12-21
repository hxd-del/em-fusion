"""
train.py
-----------------
EM-Fusion 训练入口 —— CatBERT 三段范式文本（parquet）+ OC20 LMDB 几何。

文本分支输入由 data.train_100k.parquet 提供（CatBERT 三段范式：
    吸附质 [SEP] 体相化学式+米勒指数 [SEP] [吸附原子+结合原子+位型] [近邻表面原子]），
通过 sid 与 LMDB 中的几何数据关联。

使用方式：
    python scripts/train.py --config configs/em_fusion.yaml
"""

import argparse
import warnings
from pathlib import Path

# transformers 旧 PyTorch pytree API；与训练无关，屏蔽刷屏
warnings.filterwarnings(
    "ignore",
    message=r".*_register_pytree_node.*deprecated.*",
    category=FutureWarning,
)

import yaml
import torch
import torch._dynamo  # noqa: F401   # 供 compile 分支设置 suppress_errors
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
    """patience 计数在 min_epochs 之前不生效，避免四套均值抖动过早掐死几何头。"""

    def __init__(self, min_epochs: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.min_epochs = int(min_epochs)

    def _run_early_stopping_check(self, trainer):
        super()._run_early_stopping_check(trainer)
        if trainer.current_epoch < self.min_epochs:
            self.wait_count = 0
            trainer.should_stop = False


def _setup_acceleration(config: dict):
    """A800 加速设置。"""
    if config["training"].get("precision", "32") in ("bf16-mixed", "16-mixed"):
        torch.set_float32_matmul_precision("high")   # TF32 加速
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_module_prefix(module, sd: dict, prefix: str, label: str) -> int:
    mapped = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    if not mapped:
        raise RuntimeError(f"checkpoint 中没有 {prefix} 参数")
    missing, unexpected = module.load_state_dict(mapped, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"{label} 权重不匹配 missing={missing} unexpected={unexpected}")
    return len(mapped)


def load_backbone_init(model, ckpt_path: str) -> None:
    """载入已训过的 Equiformer backbone 和仿射系数 a、b。

    不变预测头仍在损失里时，一并载入 PredHead 和不变读出。
    否则这两部分保持当前初始化（G2 不使用 PredHead）。
    energy_block 始终不覆盖，沿用本次模型自己的预训练初始化。
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    n_backbone = _load_module_prefix(
        model.geo_branch.backbone, sd, "model.geo_branch.backbone.", "backbone"
    )
    loaded_affine = []
    for name in ("e_scale", "e_shift"):
        key = f"model.{name}"
        if key not in sd:
            continue
        param = getattr(model, name)
        with torch.no_grad():
            param.copy_(sd[key].to(dtype=param.dtype))
        loaded_affine.append(f"{name}={float(param.detach()):.4f}")
    parts = [f"backbone {n_backbone} 个张量"]
    if loaded_affine:
        parts.append("仿射 " + ", ".join(loaded_affine))
    if getattr(model, "use_invariant_head", False):
        n_head = _load_module_prefix(model.pred_head, sd, "model.pred_head.", "PredHead")
        parts.append(f"PredHead {n_head} 个张量")
        for name in ("output_proj", "token_proj", "attn_score"):
            module = getattr(model.geo_branch, name, None)
            if module is None:
                continue
            n = _load_module_prefix(
                module, sd, f"model.geo_branch.{name}.", name
            )
            parts.append(f"{name} {n} 个张量")
    print(f"[train] 已从 {ckpt_path} 载入 " + "；".join(parts))
    print("[train] energy_block 仍用当前初始化，不从该 checkpoint 覆盖")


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


def build_dataloaders(config: dict) -> tuple:
    data_cfg = config["data"]
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass

    mask_ads = bool(data_cfg.get("mask_adsorbate", False))
    train_dataset = EMFusionDataset(
        lmdb_path=data_cfg["train_lmdb"],
        text_parquet=data_cfg.get("train_text_parquet", None),
        tokenizer_name=config["model"]["matbert_name"],
        max_text_len=data_cfg.get("max_text_len", 256),
        text_cache_dir=data_cfg.get("text_cache_dir", None),
        mask_adsorbate=mask_ads,
    )

    # 多个验证集：data.val_sets 列表（每项含 name / lmdb / text_parquet）
    val_sets = data_cfg.get("val_sets", [])
    if not val_sets:
        raise ValueError(
            "配置缺少 data.val_sets（至少需要一个验证集，每项含 name / lmdb / text_parquet）"
        )

    num_workers = int(data_cfg.get("num_workers", 8))
    # 4 个 val loader × 2 rank 若各开 8 worker 会常驻几十个进程，训练中闲置也占 RSS。
    val_workers = min(num_workers, 4)

    val_loaders = []
    val_set_names = []
    for vs in val_sets:
        name = vs.get("name", f"val_{len(val_set_names)}")
        ds = EMFusionDataset(
            lmdb_path=vs["lmdb"],
            text_parquet=vs.get("text_parquet"),
            tokenizer_name=config["model"]["matbert_name"],
            max_text_len=data_cfg.get("max_text_len", 256),
            text_cache_dir=data_cfg.get("text_cache_dir", None),
            mask_adsorbate=mask_ads,
        )
        val_set_names.append(name)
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

    return train_loader, val_loaders, val_set_names


def main(config_path: str):
    config = load_config(config_path)
    print(f"Config loaded: {config_path}")
    pl.seed_everything(config.get("seed", 42))

    _setup_acceleration(config)

    model_cfg = config["model"]
    use_text = model_cfg.get("use_text_branch", True)
    text_only = model_cfg.get("text_only", False)

    model = EMFusionModel(
        fused_dim=model_cfg.get("fused_dim", 256),
        matbert_name=model_cfg.get("matbert_name", "matBert/matbert-base-uncased"),
        num_attn_heads=model_cfg.get("num_attn_heads", 8),
        dropout=model_cfg.get("dropout", 0.1),
        eq_checkpoint=model_cfg.get("eq_checkpoint", "checkpoints/eq2_31M_ec4_allmd.pt"),
        freeze_equiformer=model_cfg.get("freeze_equiformer", True),
        use_text_branch=use_text,
        text_only=text_only,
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
    backbone_init = model_cfg.get("backbone_init")
    if backbone_init:
        load_backbone_init(model, backbone_init)
    if model_cfg.get("freeze_geo_trunk", False):
        for module in (model.geo_branch, model.pred_head):
            for param in module.parameters():
                param.requires_grad = False
        model.e_scale.requires_grad = False
        model.e_shift.requires_grad = False
        model.freeze_geo_trunk = True
        print("[train] 几何主干已冻结：backbone、PredHead、读出和 a、b 不更新")

    param_info = model.count_parameters()
    print("\nModel parameters:")
    for k, v in param_info.items():
        print(f"  {k:20s}: {v:>12,}")

    config["_config_file"] = config_path
    train_loader, val_loaders, val_set_names = build_dataloaders(config)
    pl_model = EMFusionLightningModule(
        model, config["training"], full_config=config, val_set_names=val_set_names,
    )
    val_desc = " | ".join(f"{n}: {len(l.dataset):,}" for n, l in zip(val_set_names, val_loaders))
    print(f"\nTrain: {len(train_loader.dataset):,} | Val: {val_desc}")

    monitor_metric = "val/mae_mean" if len(val_set_names) > 1 else "val/mae"
    ckpt_dir = config.get("output_dir", "./checkpoints/em_fusion")
    # 文件名不能带 monitor 里的 '/'（val/mae_mean），否则每个 epoch 建新目录，
    # save_top_k 删不掉旧文件夹。
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="em_fusion-epoch{epoch:02d}",
        monitor=monitor_metric,
        mode="min",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    min_epochs = int(config["training"].get("min_epochs", 0))
    early_stop = MinEpochEarlyStopping(
        monitor=monitor_metric,
        patience=config["training"].get("early_stop_patience", 10),
        mode="min",
        min_epochs=min_epochs,
    )

    use_wandb = config.get("use_wandb", False)
    if use_wandb:
        try:
            from pytorch_lightning.loggers import WandbLogger
            logger = WandbLogger(
                project=config.get("wandb_project", "em-fusion-oc20"),
                name=config.get("run_name", "em_fusion_v1"),
            )
        except ImportError:
            print("wandb not installed, using TensorBoard")
            logger = True
    else:
        logger = True

    trainer = pl.Trainer(
        max_epochs=config["training"].get("max_epochs", 30),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=config["training"].get("num_gpus", 1),
        strategy="ddp_find_unused_parameters_true"
            if config["training"].get("num_gpus", 1) > 1 else "auto",
        callbacks=[checkpoint_callback, lr_monitor, early_stop],
        logger=logger,
        gradient_clip_val=config["training"].get("grad_clip", 1.0),
        accumulate_grad_batches=config["training"].get("grad_accum", 1),
        log_every_n_steps=10,
        val_check_interval=1.0,
        precision=config["training"].get("precision", "bf16-mixed"),
    )

    compile_model = config["training"].get("compile_model", False)
    if compile_model:
        print("[train.py] Enabling torch.compile (suppress_errors=True)")
        torch._dynamo.config.suppress_errors = True
        pl_model.model = torch.compile(pl_model.model, mode="reduce-overhead")

    print(
        f"\nStarting training: {config['training'].get('max_epochs', 30)} epochs "
        f"(min_epochs={min_epochs}, patience={config['training'].get('early_stop_patience', 10)})"
    )
    trainer.fit(pl_model, train_loader, val_loaders)
    if trainer.is_global_zero:
        kept = keep_only_best_checkpoint(ckpt_dir, checkpoint_callback.best_model_path)
        log_dir = getattr(trainer.logger, "log_dir", None)
        if log_dir:
            experiment = getattr(trainer.logger, "experiment", None)
            if experiment is not None and hasattr(experiment, "flush"):
                experiment.flush()
            if experiment is not None and hasattr(experiment, "close"):
                experiment.close()
            if hasattr(trainer.logger, "finalize"):
                trainer.logger.finalize("success")
            prune_lightning_log_to_best(
                log_dir,
                monitor_metric if len(val_set_names) > 1 else "val/mae",
            )
        print(f"\nTraining done! Best checkpoint: {kept or checkpoint_callback.best_model_path}")
    else:
        print(f"\nTraining done! Best checkpoint: {checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EM-Fusion OC20 Training (CatBERT text + LMDB)")
    parser.add_argument("--config", type=str, default="configs/em_fusion.yaml")
    args = parser.parse_args()
    main(args.config)
