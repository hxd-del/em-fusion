"""
diagnose_ebase.py
-----------------
量化冻结 EquiformerV2 的基线能量 E_base 到底在预测什么。

背景：
    eq2_31M_ec4_allmd.pt 是 S2EF checkpoint，其 energy_block 预测的是
    「给定结构的能量」。EM-Fusion 把它作用在 IS2RE 的**初始结构**上，
    因此 E_base 近似 E(initial) ≈ y_init，而回归目标是 y_relaxed。
    两者之间相差一整个弛豫过程，残差头需要承担这个系统偏移。

本脚本输出：
    - MAE(E_base, y_init)     —— E_base 是否真在预测初始结构能量
    - MAE(E_base, y_relaxed)  —— 直接用 E_base 当预测的误差（残差头的起点）
    - 最优仿射拟合 y_relaxed ≈ a·E_base + b 的 a / b / R² / 残差 std
    - 残差 (y_relaxed - E_base) 的 mean / std —— 供 e_shift / res_std 初始化

结果写入 JSON，由 EMFusionModel 在构建时读取做仿射标定。

使用方式：
    python scripts/diagnose_ebase.py \
        --lmdb data/100k/train/data.lmdb \
        --num-samples 2000
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import lmdb
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from em_fusion.dataset.em_dataset import parse_graph
from em_fusion.models.equiformer_branch import EquiformerBranch


def _collate(graphs: list):
    """按 fairchem 约定组 batch（与 em_dataset.collate_fn 中图部分一致）。"""
    from torch_geometric.data import Batch as PyGBatch

    batch = PyGBatch.from_data_list(graphs)
    batch.natoms = torch.tensor([g.natoms for g in graphs], dtype=torch.long)
    batch.cell = torch.stack([g.cell for g in graphs], dim=0)
    return batch


def iter_samples(lmdb_path: Path, num_samples: int):
    """均匀抽样遍历 LMDB，产出 (graph, y_init, y_relaxed)。"""
    env = lmdb.open(
        str(lmdb_path),
        subdir=lmdb_path.is_dir(),
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
    )

    with env.begin() as txn:
        raw_len = txn.get(b"length")
        total = int(pickle.loads(raw_len)) if raw_len is not None else None
        if total is None:
            total = sum(1 for k, _ in txn.cursor() if k not in (b"length", b"metadata"))

        # 均匀跨步抽样，避免只看 LMDB 开头（可能按体系聚集）
        step = max(1, total // num_samples)
        taken = 0
        for idx in range(0, total, step):
            if taken >= num_samples:
                break
            raw = txn.get(str(idx).encode())
            if raw is None:
                continue
            rec = pickle.loads(raw)
            rec = dict(rec.__dict__) if not isinstance(rec, dict) else rec

            if "y_relaxed" not in rec:
                continue

            graph = parse_graph(rec)
            y_init = rec.get("y_init")
            yield graph, (float(y_init) if y_init is not None else None), float(rec["y_relaxed"])
            taken += 1

    env.close()


def affine_fit(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    """最小二乘拟合 y ≈ a·x + b，返回 (a, b, R²)。"""
    x = x.double()
    y = y.double()
    x_mean, y_mean = x.mean(), y.mean()
    var_x = ((x - x_mean) ** 2).sum()
    if var_x.abs() < 1e-12:
        return 0.0, float(y_mean), 0.0
    a = ((x - x_mean) * (y - y_mean)).sum() / var_x
    b = y_mean - a * x_mean
    resid = y - (a * x + b)
    ss_tot = ((y - y_mean) ** 2).sum()
    r2 = 1.0 - (resid ** 2).sum() / ss_tot if ss_tot.abs() > 1e-12 else 0.0
    return float(a), float(b), float(r2)


def main():
    parser = argparse.ArgumentParser(description="诊断 E_base 与 y_relaxed / y_init 的关系")
    parser.add_argument("--lmdb", type=str, default="data/100k/train/data.lmdb")
    parser.add_argument("--eq-checkpoint", type=str, default="checkpoints/eq2_31M_ec4_allmd.pt")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="checkpoints/ebase_calibration.json")
    args = parser.parse_args()

    lmdb_path = Path(args.lmdb)
    if not lmdb_path.exists():
        raise FileNotFoundError(f"LMDB 不存在: {lmdb_path}")

    device = torch.device(args.device)
    branch = EquiformerBranch(
        checkpoint_path=args.eq_checkpoint,
        output_dim=256,
        freeze_backbone=True,
    ).to(device).eval()

    if not branch._has_energy_block:
        raise RuntimeError(
            "checkpoint 中没有 energy_block，无法诊断 E_base。"
            "请确认使用的是带能量头的 EquiformerV2 权重。"
        )

    e_base_all, y_init_all, y_relaxed_all = [], [], []
    buf_graphs, buf_yi, buf_yr = [], [], []
    has_y_init = True

    def flush():
        if not buf_graphs:
            return
        batch = _collate(buf_graphs).to(device)
        with torch.no_grad():
            _, e_base = branch(batch)
        e_base_all.append(e_base.float().cpu())
        y_relaxed_all.extend(buf_yr)
        if has_y_init:
            y_init_all.extend(buf_yi)
        buf_graphs.clear()
        buf_yi.clear()
        buf_yr.clear()

    print(f"[diagnose] 抽样 {args.num_samples} 条，batch_size={args.batch_size}, device={device}")
    for i, (graph, y_init, y_relaxed) in enumerate(iter_samples(lmdb_path, args.num_samples)):
        if y_init is None:
            has_y_init = False
        buf_graphs.append(graph)
        buf_yi.append(y_init if y_init is not None else 0.0)
        buf_yr.append(y_relaxed)
        if len(buf_graphs) >= args.batch_size:
            flush()
            if (i + 1) % (args.batch_size * 20) == 0:
                print(f"  已处理 {i + 1} 条...")
    flush()

    e_base = torch.cat(e_base_all)
    y_relaxed = torch.tensor(y_relaxed_all, dtype=torch.float32)
    n = e_base.numel()

    residual = y_relaxed - e_base          # 残差头需要学的量
    res_mean = float(residual.mean())
    res_std = float(residual.std())

    a, b, r2 = affine_fit(e_base, y_relaxed)
    resid_affine = y_relaxed - (a * e_base + b)
    resid_affine_std = float(resid_affine.std())

    print("\n" + "=" * 68)
    print(f"样本数: {n}")
    print("-" * 68)
    print(f"E_base       : mean={e_base.mean():+.3f}  std={e_base.std():.3f} eV")
    print(f"y_relaxed    : mean={y_relaxed.mean():+.3f}  std={y_relaxed.std():.3f} eV")

    result = {
        "num_samples": n,
        "lmdb": str(lmdb_path),
        "eq_checkpoint": args.eq_checkpoint,
        "e_base_mean": float(e_base.mean()),
        "e_base_std": float(e_base.std()),
        "y_relaxed_mean": float(y_relaxed.mean()),
        "y_relaxed_std": float(y_relaxed.std()),
        # 供 EMFusionModel 使用
        "e_shift_init": res_mean,
        "res_std": res_std,
        "affine_a": a,
        "affine_b": b,
        "affine_r2": r2,
        "affine_residual_std": resid_affine_std,
        "mae_ebase_vs_y_relaxed": float(residual.abs().mean()),
        # EMFusionModel 直接消费的推荐标定：用仿射拟合值而非 a=1，
        # 否则 E_base 会被以约 1/a 的倍率过度放大进预测。
        "recommended_e_scale": a,
        "recommended_e_shift": b,
        "recommended_res_std": resid_affine_std,
    }

    if has_y_init and y_init_all:
        y_init = torch.tensor(y_init_all, dtype=torch.float32)
        mae_init = float((e_base - y_init).abs().mean())
        print(f"y_init       : mean={y_init.mean():+.3f}  std={y_init.std():.3f} eV")
        print("-" * 68)
        print(f"MAE(E_base, y_init)    = {mae_init:.4f} eV   <- E_base 是否在预测初始结构能量")
        result["mae_ebase_vs_y_init"] = mae_init
        result["y_init_mean"] = float(y_init.mean())
        result["y_init_std"] = float(y_init.std())
        relax = y_relaxed - y_init
        result["relaxation_mean"] = float(relax.mean())
        result["relaxation_std"] = float(relax.std())
        print(f"弛豫量 y_relaxed-y_init: mean={relax.mean():+.3f}  std={relax.std():.3f} eV")
    else:
        print("-" * 68)
        print("LMDB 中无 y_init，跳过初始能量对照")

    print(f"MAE(E_base, y_relaxed) = {residual.abs().mean():.4f} eV   <- 残差头的起点误差")
    print("-" * 68)
    print("残差 (y_relaxed - E_base)：")
    print(f"  mean = {res_mean:+.4f} eV   -> e_shift 初始化值")
    print(f"  std  = {res_std:.4f} eV   -> res_std（残差标准化尺度）")
    print("-" * 68)
    print(f"仿射拟合 y_relaxed ≈ {a:.4f}·E_base + {b:+.4f}")
    print(f"  R²        = {r2:.4f}")
    print(f"  残差 std  = {resid_affine_std:.4f} eV")
    var_reduction = 1.0 - resid_affine_std / max(float(y_relaxed.std()), 1e-12)
    print(f"  相对「直接预测均值」的 std 降幅 = {var_reduction * 100:.1f}%")
    if r2 < 0.3:
        print("  [判读] anchor 较弱：E_base 主要解释初始结构能量而非目标。")
        print("         必须用仿射标定（a≠1）并做 w/o E_base 消融对照。")
    else:
        print("  [判读] E_base 携带较强信号，仿射标定可保留 anchor 的物理先验。")
    print(f"\n推荐标定: e_scale={a:.4f}  e_shift={b:+.4f}  res_std={resid_affine_std:.4f}")
    print("=" * 68)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n标定参数已写入: {out_path}")
    print("在 configs 中通过 model.ebase_calib 指向该文件即可自动加载。")


if __name__ == "__main__":
    main()
