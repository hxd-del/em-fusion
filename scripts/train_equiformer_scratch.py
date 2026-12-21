#!/usr/bin/env python3
"""随机初始化的完整 EquiformerV2，用初始结构预测 y_relaxed。

不读取任何 checkpoint 权重。能量由 backbone + EqV2ScalarHead 给出。

    CUDA_VISIBLE_DEVICES=3,4 python scripts/train_equiformer_scratch.py \\
        --config configs/equiformer_scratch_is2re.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fairchem.core.models.equiformer_v2.equiformer_v2 import EquiformerV2Backbone
from fairchem.core.models.equiformer_v2.heads.scalar import EqV2ScalarHead
from em_fusion.dataset.em_dataset import lmdb_worker_init
from em_fusion.dataset.geometry_lmdb import (
    GeometryEnergyDataset,
    collate_graphs,
    resolve_path,
)


class MinEpochEarlyStopping(EarlyStopping):
    def __init__(self, min_epochs: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.min_epochs = int(min_epochs)

    def _run_early_stopping_check(self, trainer):
        super()._run_early_stopping_check(trainer)
        if trainer.current_epoch < self.min_epochs:
            self.wait_count = 0
            trainer.should_stop = False


class EquiformerEnergyModel(nn.Module):
    """backbone + 标量能量头。输出对图求和方法的能量，单位 eV。"""

    def __init__(self, model_cfg: dict):
        super().__init__()
        self.backbone = EquiformerV2Backbone(**model_cfg)
        self.head = EqV2ScalarHead(self.backbone, output_name="energy", reduce="sum")

    def forward(self, data) -> torch.Tensor:
        embedding = self.backbone(data)
        return self.head(data, embedding)["energy"]


class LitEquiformerIS2RE(pl.LightningModule):
    def __init__(self, model: EquiformerEnergyModel, train_cfg: dict, val_names: list[str]):
        super().__init__()
        self.model = model
        self.train_cfg = train_cfg
        self.val_names = val_names
        self.loss_fn = nn.L1Loss()
        self.save_hyperparameters(ignore=["model"])

    def forward(self, data):
        return self.model(data)

    def _step(self, batch, stage: str, dataloader_idx: int = 0):
        graph = batch["graph"].to(self.device)
        target = batch["y_relaxed"].to(device=self.device, dtype=torch.float32)
        pred = self.model(graph).view(-1)
        loss = self.loss_fn(pred, target)
        mae = (pred - target).abs().mean()
        if stage == "train":
            self.log(
                "train/loss",
                loss,
                prog_bar=True,
                sync_dist=True,
                on_step=True,
                on_epoch=True,
            )
            self.log(
                "train/mae",
                mae,
                prog_bar=True,
                sync_dist=True,
                on_step=True,
                on_epoch=True,
            )
            return loss
        name = self.val_names[dataloader_idx]
        self.log(f"val/{name}/mae", mae, sync_dist=True, add_dataloader_idx=False)
        return mae

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        self._step(batch, "val", dataloader_idx)

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        metrics = self.trainer.callback_metrics
        per_val = {}
        for name in self.val_names:
            metric = metrics.get(f"val/{name}/mae")
            if metric is not None:
                per_val[name] = metric.detach().float()
        if not per_val:
            return
        mean = torch.stack(list(per_val.values())).mean()
        self.log("val/mae_mean", mean, prog_bar=True, sync_dist=True)

        if not self.trainer.is_global_zero:
            return
        train_loss = metrics.get("train/loss_epoch", metrics.get("train/loss"))
        train_mae = metrics.get("train/mae_epoch", metrics.get("train/mae"))
        parts = [f"epoch {self.current_epoch}"]
        if train_loss is not None:
            parts.append(f"train_loss={float(train_loss):.6f}")
        if train_mae is not None:
            parts.append(f"train_mae={float(train_mae):.6f}")
        for name in self.val_names:
            if name in per_val:
                parts.append(f"{name}={float(per_val[name]):.6f}")
        parts.append(f"val_mae_mean={float(mean):.6f}")
        print(f"[train_equiformer_scratch] {' | '.join(parts)}", flush=True)

    def configure_optimizers(self):
        cfg = self.train_cfg
        optimizer = optim.AdamW(
            self.parameters(),
            lr=float(cfg.get("lr", 1e-4)),
            weight_decay=float(cfg.get("weight_decay", 1e-2)),
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=int(cfg.get("max_epochs", 50)),
            eta_min=float(cfg.get("lr_min", 1e-6)),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def _loader_kwargs(num_workers: int, *, persistent: bool) -> dict:
    kwargs = {
        "num_workers": num_workers,
        "collate_fn": collate_graphs,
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


def main():
    parser = argparse.ArgumentParser(description="随机初始化 EquiformerV2 预测 y_relaxed")
    parser.add_argument("--config", default="configs/equiformer_scratch_is2re.yaml")
    args = parser.parse_args()

    with open(resolve_path(args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    pl.seed_everything(int(config.get("seed", 42)))
    if config["training"].get("precision") == "bf16-mixed":
        torch.set_float32_matmul_precision("high")

    data_cfg = config["data"]
    train_cfg = config["training"]
    train_lmdb = data_cfg["train_lmdb"]
    print("[train_equiformer_scratch] 随机初始化完整 EquiformerV2，不加载任何权重")
    print(f"[train_equiformer_scratch] train_lmdb={train_lmdb}")
    model = EquiformerEnergyModel(config["model"])
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[train_equiformer_scratch] 参数量 {n_param:,}")

    num_workers = int(data_cfg.get("num_workers", 4))
    batch_size = int(train_cfg["batch_size"])
    train_loader = DataLoader(
        GeometryEnergyDataset(train_lmdb),
        batch_size=batch_size,
        shuffle=True,
        **_loader_kwargs(num_workers, persistent=True),
    )
    val_names = []
    val_loaders = []
    for spec in data_cfg["val_sets"]:
        val_names.append(spec["name"])
        val_loaders.append(
            DataLoader(
                GeometryEnergyDataset(spec["lmdb"]),
                batch_size=batch_size * 2,
                shuffle=False,
                **_loader_kwargs(min(num_workers, 4), persistent=False),
            )
        )
    print(
        f"[train_equiformer_scratch] 训练 {len(train_loader.dataset):,} | "
        + " | ".join(f"{n} {len(l.dataset):,}" for n, l in zip(val_names, val_loaders))
    )

    lit = LitEquiformerIS2RE(model, train_cfg, val_names)
    out_dir = resolve_path(config.get("output_dir", "checkpoints/equiformer_scratch_is2re_460k"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="equiformer-epoch{epoch:02d}",
        monitor="val/mae_mean",
        mode="min",
        save_top_k=1,
        auto_insert_metric_name=False,
    )
    early = MinEpochEarlyStopping(
        min_epochs=int(train_cfg.get("min_epochs", 0)),
        monitor="val/mae_mean",
        mode="min",
        patience=int(train_cfg.get("early_stop_patience", 10)),
    )
    n_gpu = int(train_cfg.get("num_gpus", 1))
    trainer = pl.Trainer(
        max_epochs=int(train_cfg.get("max_epochs", 50)),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=n_gpu,
        strategy="ddp" if n_gpu > 1 else "auto",
        precision=train_cfg.get("precision", "bf16-mixed"),
        gradient_clip_val=float(train_cfg.get("grad_clip", 1.0)),
        accumulate_grad_batches=int(train_cfg.get("grad_accum", 1)),
        callbacks=[ckpt, early],
        log_every_n_steps=10,
    )
    trainer.fit(lit, train_loader, val_loaders)
    print(f"[train_equiformer_scratch] best: {ckpt.best_model_path}")


if __name__ == "__main__":
    main()
