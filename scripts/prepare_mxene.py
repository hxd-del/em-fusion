"""
prepare_mxene.py
----------------
为 HER_MXene 自建数据生成 5 折交叉验证划分 + 能量标定文件。

划分方案（与论文约定一致）：
  - 按 slab 化学式分组（同一 slab 的不同构型不跨折，即「基底不跨折」）
  - 对 slab 组做「含 O / 不含 O」分层 5 折（每类内部随机打散后轮流分配，保证各折两类比例接近）
  - 每折写出 train.parquet / val.parquet（sid / string / y_relaxed 三列）

标定：计算全量 y_relaxed 的均值/标准差，写 her_mxene_calibration.json，
  供 use_ebase: false 时初始化 e_shift / res_std。

使用：
    python scripts/prepare_mxene.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ELEMENT_RE = re.compile(r"[A-Z][a-z]?")


def segment(text: str, i: int) -> str:
    """按字面 '[SEP]' 切段（注意：不能用 pandas 的 .str.split，它会把参数当正则）。"""
    parts = [p.strip() for p in str(text).split("[SEP]")]
    return parts[i] if i < len(parts) else ""


def slab_formula(seg2: str) -> str:
    """第 2 段形如 'CrNS2Zr (0 0 1)'，取空格前第一个 token 作为化学式。"""
    return seg2.split()[0] if seg2 else ""


def has_oxygen(formula: str) -> bool:
    """按元素 token 判断化学式是否含 O（避免把 Mo/Co 里的 'o' 误判为氧）。"""
    return "O" in ELEMENT_RE.findall(formula)


def assign_folds(formulas: np.ndarray, group_has_O: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """对 slab 组做含 O / 不含 O 分层 5 折：每类内部随机打散后轮流分配。"""
    rng = np.random.default_rng(seed)
    fold_of_formula = np.zeros(len(formulas), dtype=int)
    for cls in (False, True):
        idx = np.where(group_has_O == cls)[0]
        perm = rng.permutation(idx)
        fold_of_formula[perm] = (np.arange(len(idx)) % n_folds) + 1
    return fold_of_formula


def main() -> None:
    parquet = "data/HER_MXene.parquet"
    folds_dir = Path("data/her_mxene/folds")
    calib_path = Path("checkpoints/her_mxene_calibration.json")
    n_folds = 5
    seed = 42

    df = pd.read_parquet(parquet)
    df["seg2"] = df["string"].map(lambda s: segment(s, 1))
    df["formula"] = df["seg2"].map(slab_formula)
    df["has_O"] = df["formula"].map(has_oxygen)

    # 按 slab 分组；同 slab 的样本绑在同一折（基底不跨折）
    formulas = df["formula"].unique()
    group_has_O = np.array([has_oxygen(f) for f in formulas], dtype=bool)
    fold_of_formula = assign_folds(formulas, group_has_O, n_folds, seed)
    formula_to_fold = dict(zip(formulas, fold_of_formula))
    df["fold"] = df["formula"].map(formula_to_fold).astype(int)

    print(f"[prepare_mxene] {parquet}: {len(df):,} 行 | slab 组 {len(formulas):,} "
          f"(含O {int(group_has_O.sum())} / 不含O {int((~group_has_O).sum())})")

    meta = {"n_samples": int(len(df)), "n_folds": n_folds, "seed": seed, "folds": {}}
    for k in range(1, n_folds + 1):
        val_df = df[df["fold"] == k]
        train_df = df[df["fold"] != k]
        fold_dir = folds_dir / f"fold{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        cols = ["sid", "string", "y_relaxed"]
        train_df[cols].to_parquet(fold_dir / "train.parquet", index=False)
        val_df[cols].to_parquet(fold_dir / "val.parquet", index=False)
        meta["folds"][str(k)] = {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "val_has_O": int(val_df["has_O"].sum()),
        }
        print(f"  fold{k}: train={len(train_df):3d}  val={len(val_df):3d}  val含O={int(val_df['has_O'].sum())}")

    # 校验：同一 slab 不跨折
    max_folds_per_slab = int(df.groupby("formula")["fold"].nunique().max())
    assert max_folds_per_slab == 1, f"存在同一 slab 跨折: {max_folds_per_slab}"
    print(f"[prepare_mxene] 校验通过：同一 slab 均不跨折（max folds/slab = {max_folds_per_slab}）")

    meta_path = folds_dir / "folds_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare_mxene] 已写 {meta_path}")

    # 标定：全量 y_relaxed 均值/标准差
    y = df["y_relaxed"].to_numpy(dtype=float)
    calib = {
        "num_samples": int(len(y)),
        "y_relaxed_mean": float(y.mean()),
        "y_relaxed_std": float(y.std()),
    }
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare_mxene] 已写标定 {calib_path}: mean={calib['y_relaxed_mean']:.4f} "
          f"std={calib['y_relaxed_std']:.4f}")


if __name__ == "__main__":
    main()
