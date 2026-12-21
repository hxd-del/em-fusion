#!/usr/bin/env python3
"""用 eq2_31M_ec4_allmd.pt 的 Equiformer 能量头，在验证集和测试集上计算 MAE / R^2。

预测值是 energy_block 反归一化后的 E_eq，不使用 PredHead、仿射标定或文本分支。
测试集 LMDB 没有能量标签时，该集合的 MAE / R^2 留空。

    CUDA_VISIBLE_DEVICES=3 python scripts/infer_equiformer_energy.py \\
        --config configs/equiformer_energy_infer.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from em_fusion.dataset.em_dataset import lmdb_worker_init
from em_fusion.dataset.geometry_lmdb import (
    GeometryEnergyDataset,
    collate_graphs,
    resolve_path,
)
from em_fusion.models.equiformer_branch import EquiformerBranch


def regression_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[int, float, float]:
    mask = torch.isfinite(pred) & torch.isfinite(target)
    n = int(mask.sum())
    if n == 0:
        return 0, math.nan, math.nan
    p = pred[mask].double()
    t = target[mask].double()
    mae = float((p - t).abs().mean())
    ss_res = float(torch.sum((t - p) ** 2))
    ss_tot = float(torch.sum((t - t.mean()) ** 2))
    r2 = math.nan if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return n, mae, r2


def fmt(value: float) -> str:
    if math.isnan(value):
        return ""
    return f"{value:.6f}"


def evaluate_split(model, device, spec: dict, batch_size: int, num_workers: int) -> dict:
    dataset = GeometryEnergyDataset(spec["lmdb"])
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "collate_fn": collate_graphs,
        "pin_memory": device.type == "cuda",
        "num_workers": num_workers,
        "worker_init_fn": lmdb_worker_init,
    }
    if num_workers > 0:
        loader_kwargs.update(
            prefetch_factor=2,
            persistent_workers=False,
            multiprocessing_context="forkserver",
        )
    loader = DataLoader(dataset, **loader_kwargs)

    preds = []
    y_relaxed = []
    y_init = []
    for batch in tqdm(loader, desc=spec["name"], leave=False):
        graph = batch["graph"].to(device)
        with torch.inference_mode():
            _, energy = model(graph)
        preds.append(energy.detach().double().cpu())
        y_relaxed.append(batch["y_relaxed"])
        y_init.append(batch["y_init"])

    pred = torch.cat(preds) if preds else torch.empty(0, dtype=torch.float64)
    relaxed = torch.cat(y_relaxed) if y_relaxed else torch.empty(0, dtype=torch.float64)
    init = torch.cat(y_init) if y_init else torch.empty(0, dtype=torch.float64)
    n_relaxed, mae_relaxed, r2_relaxed = regression_metrics(pred, relaxed)
    n_init, mae_init, r2_init = regression_metrics(pred, init)
    return {
        "split": spec.get("split", ""),
        "name": spec["name"],
        "n": len(dataset),
        "n_y_relaxed": n_relaxed,
        "mae_y_relaxed": mae_relaxed,
        "r2_y_relaxed": r2_relaxed,
        "n_y_init": n_init,
        "mae_y_init": mae_init,
        "r2_y_init": r2_init,
    }


def main():
    parser = argparse.ArgumentParser(description="Equiformer eq2 能量头推理")
    parser.add_argument(
        "--config",
        default="configs/equiformer_energy_infer.yaml",
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device_name = config.get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    ckpt = str(resolve_path(config["eq_checkpoint"]))
    model = EquiformerBranch(checkpoint_path=ckpt, freeze_backbone=True)
    model.eval()
    model.to(device)

    rows = []
    for spec in config["sets"]:
        row = evaluate_split(
            model,
            device,
            spec,
            batch_size=int(config.get("batch_size", 8)),
            num_workers=int(config.get("num_workers", 4)),
        )
        rows.append(row)
        relaxed = (
            f"y_relaxed MAE {row['mae_y_relaxed']:.4f}  R2 {row['r2_y_relaxed']:.4f}"
            if row["n_y_relaxed"]
            else "y_relaxed 无标签"
        )
        init = (
            f"y_init MAE {row['mae_y_init']:.4f}  R2 {row['r2_y_init']:.4f}"
            if row["n_y_init"]
            else "y_init 无标签"
        )
        print(f"{row['name']:16s}  n={row['n']:<6d}  {relaxed}  |  {init}")

    out = resolve_path(config.get("output_csv", "results/equiformer_eq2_energy_metrics.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "name",
        "n",
        "n_y_relaxed",
        "mae_y_relaxed",
        "r2_y_relaxed",
        "n_y_init",
        "mae_y_init",
        "r2_y_init",
    ]
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row[k]) if isinstance(row[k], float) else row[k] for k in fields})
    print(f"指标已写入 {out}")


if __name__ == "__main__":
    main()
