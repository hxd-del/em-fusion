"""五个几何 GNN 的 IS2RE 训练循环。随机初始化，不加载任何权重。"""

from __future__ import annotations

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


def build_model(model_cfg: dict) -> nn.Module:
    """按 config.model.name 构造 fairchem 模型。不读取 checkpoint。"""
    cfg = dict(model_cfg)
    name = cfg.pop("name")
    if name == "schnet":
        from fairchem.core.models.schnet import SchNetWrap

        return SchNetWrap(**cfg)
    if name == "dimenetplusplus":
        from fairchem.core.models.dimenet_plus_plus import DimeNetPlusPlusWrap

        return DimeNetPlusPlusWrap(**cfg)
    if name == "painn":
        from fairchem.core.models.painn.painn import PaiNN

        return PaiNN(**cfg)
    if name == "gemnet_t":
        from fairchem.core.models.gemnet.gemnet import GemNetT

        return GemNetT(**cfg)
    if name == "gemnet_oc":
        from fairchem.core.models.gemnet_oc.gemnet_oc import GemNetOC

        return GemNetOC(**cfg)
    raise ValueError(f"未知模型: {name}")


class LitGNNIS2RE(pl.LightningModule):
    def __init__(self, model: nn.Module, train_cfg: dict, val_names: list[str], model_name: str):
        super().__init__()
        self.model = model
        self.train_cfg = train_cfg
        self.val_names = val_names
        self.model_name = model_name
        self.loss_fn = nn.L1Loss()
        self.save_hyperparameters(ignore=["model"])

    def forward(self, data):
        energy = self.model(data)["energy"]
        return energy.view(-1)

    def _step(self, batch, stage: str, dataloader_idx: int = 0):
        graph = batch["graph"].to(self.device)
        target = batch["y_relaxed"].to(device=self.device, dtype=torch.float32)
        pred = self(graph)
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
        print(f"[{self.model_name}] {' | '.join(parts)}", flush=True)

    def configure_optimizers(self):
        cfg = self.train_cfg
        optimizer = optim.AdamW(
            self.parameters(),
            lr=float(cfg.get("lr", 1e-4)),
            weight_decay=float(cfg.get("weight_decay", 1e-2)),
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=int(cfg.get("max_epochs", 30)),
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


def main(config_path: str | Path) -> None:
    config_path = Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    pl.seed_everything(int(config.get("seed", 42)))
    if config["training"].get("precision") == "bf16-mixed":
        torch.set_float32_matmul_precision("high")

    data_cfg = config["data"]
    train_cfg = config["training"]
    model_name = config["model"]["name"]
    print(f"[{model_name}] 随机初始化，不加载任何权重")
    print(f"[{model_name}] train_lmdb={data_cfg['train_lmdb']}")
    model = build_model(config["model"])
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] 参数量 {n_param:,}")

    num_workers = int(data_cfg.get("num_workers", 4))
    batch_size = int(train_cfg["batch_size"])
    train_loader = DataLoader(
        GeometryEnergyDataset(data_cfg["train_lmdb"]),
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
        f"[{model_name}] 训练 {len(train_loader.dataset):,} | "
        + " | ".join(f"{n} {len(l.dataset):,}" for n, l in zip(val_names, val_loaders))
    )

    lit = LitGNNIS2RE(model, train_cfg, val_names, model_name)
    out_dir = resolve_path(config.get("output_dir", f"checkpoints/others/{model_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ModelCheckpoint(
        dirpath=str(out_dir),
        filename=model_name + "-epoch{epoch:02d}",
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
        max_epochs=int(train_cfg.get("max_epochs", 30)),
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
    print(f"[{model_name}] best: {ckpt.best_model_path}")
