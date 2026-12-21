#!/usr/bin/env python3
"""CatBERTa 微调：预训练 roberta-base，文本预测 y_relaxed。

不加载论文放出的已微调权重。训练集是 460k 文本。

CUDA_VISIBLE_DEVICES=0,1 python others/CatBERTa/train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaModel, RobertaTokenizerFast, get_scheduler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from em_fusion.dataset.geometry_lmdb import resolve_path
from others.CatBERTa.model import PoolerRegressor, grouped_llrd


class TextEnergyDataset(Dataset):
    def __init__(self, parquet_path: str):
        frame = pd.read_parquet(resolve_path(parquet_path), columns=["string", "y_relaxed"])
        self.texts = frame["string"].astype(str).tolist()
        self.targets = frame["y_relaxed"].astype("float32").tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict:
        return {"text": self.texts[index], "target": self.targets[index]}


class LitCatBERTa(pl.LightningModule):
    def __init__(self, model: nn.Module, train_cfg: dict, val_names: list[str]):
        super().__init__()
        self.model = model
        self.train_cfg = train_cfg
        self.val_names = val_names
        self.loss_fn = nn.L1Loss()
        self.save_hyperparameters(ignore=["model"])

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids, attention_mask)

    def _step(self, batch, stage: str, dataloader_idx: int = 0):
        pred = self(batch["input_ids"], batch["attention_mask"])
        target = batch["target"]
        loss = self.loss_fn(pred, target)
        mae = (pred - target).abs().mean()
        if stage == "train":
            self.log("train/loss", loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)
            self.log("train/mae", mae, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)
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
        values = []
        for name in self.val_names:
            metric = metrics.get(f"val/{name}/mae")
            if metric is not None:
                values.append(metric.detach().float())
        if not values:
            return
        mean = torch.stack(values).mean()
        self.log("val/mae_mean", mean, prog_bar=True, sync_dist=True)
        if not self.trainer.is_global_zero:
            return
        parts = [f"epoch {self.current_epoch}"]
        train_mae = metrics.get("train/mae_epoch", metrics.get("train/mae"))
        if train_mae is not None:
            parts.append(f"train_mae={float(train_mae):.6f}")
        for name in self.val_names:
            metric = metrics.get(f"val/{name}/mae")
            if metric is not None:
                parts.append(f"{name}={float(metric):.6f}")
        parts.append(f"val_mae_mean={float(mean):.6f}")
        print("[CatBERTa] " + " | ".join(parts), flush=True)

    def configure_optimizers(self):
        cfg = self.train_cfg
        init_lr = float(cfg.get("lr", 1e-6))
        optimizer = optim.AdamW(
            grouped_llrd(self.model, init_lr, float(cfg.get("weight_decay", 0.01))),
            lr=init_lr,
        )
        total_steps = int(self.trainer.estimated_stepping_batches)
        scheduler = get_scheduler(
            cfg.get("scheduler", "linear"),
            optimizer=optimizer,
            num_warmup_steps=int(cfg.get("warmup_steps", 0)),
            num_training_steps=max(total_steps, 1),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def _collate(tokenizer, max_length: int):
    def collate(batch: list[dict]) -> dict:
        encoded = tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "target": torch.tensor([item["target"] for item in batch], dtype=torch.float32),
        }

    return collate


def _loader_kwargs(num_workers: int, *, persistent: bool, collate) -> dict:
    kwargs = {"num_workers": num_workers, "collate_fn": collate, "pin_memory": True}
    if num_workers > 0:
        kwargs.update(prefetch_factor=2, persistent_workers=persistent)
    return kwargs


def main() -> None:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    pl.seed_everything(int(config.get("seed", 42)))
    if config["training"].get("precision") == "bf16-mixed":
        torch.set_float32_matmul_precision("high")

    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    backbone_name = model_cfg.get("backbone", "roberta-base")
    print(f"[CatBERTa] 加载预训练骨干 {backbone_name}，不加载已微调的能量权重")
    backbone = RobertaModel.from_pretrained(backbone_name)
    model = PoolerRegressor(backbone)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[CatBERTa] 参数量 {n_param:,}")

    max_length = int(model_cfg.get("max_length", 512))
    tokenizer = RobertaTokenizerFast.from_pretrained(model_cfg.get("tokenizer", backbone_name))
    collate = _collate(tokenizer, max_length)
    num_workers = int(data_cfg.get("num_workers", 4))
    batch_size = int(train_cfg["batch_size"])
    train_loader = DataLoader(
        TextEnergyDataset(data_cfg["train_parquet"]),
        batch_size=batch_size,
        shuffle=True,
        **_loader_kwargs(num_workers, persistent=True, collate=collate),
    )
    val_names = []
    val_loaders = []
    for spec in data_cfg["val_sets"]:
        val_names.append(spec["name"])
        val_loaders.append(
            DataLoader(
                TextEnergyDataset(spec["parquet"]),
                batch_size=batch_size * 2,
                shuffle=False,
                **_loader_kwargs(min(num_workers, 4), persistent=False, collate=collate),
            )
        )
    print(
        f"[CatBERTa] 训练 {len(train_loader.dataset):,} | "
        + " | ".join(f"{name} {len(loader.dataset):,}" for name, loader in zip(val_names, val_loaders))
    )

    lit = LitCatBERTa(model, train_cfg, val_names)
    out_dir = resolve_path(config.get("output_dir", "checkpoints/others/CatBERTa"))
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="catberta-epoch{epoch:02d}",
        monitor="val/mae_mean",
        mode="min",
        save_top_k=1,
        auto_insert_metric_name=False,
    )
    early = EarlyStopping(
        monitor="val/mae_mean",
        mode="min",
        patience=int(train_cfg.get("early_stop_patience", 20)),
    )
    n_gpu = int(train_cfg.get("num_gpus", 1))
    trainer = pl.Trainer(
        max_epochs=int(train_cfg.get("max_epochs", 60)),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=n_gpu,
        strategy="ddp" if n_gpu > 1 else "auto",
        precision=train_cfg.get("precision", "bf16-mixed"),
        accumulate_grad_batches=int(train_cfg.get("grad_accum", 1)),
        callbacks=[checkpoint, early],
        log_every_n_steps=10,
    )
    trainer.fit(lit, train_loader, val_loaders)
    print(f"[CatBERTa] best: {checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
