
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ELEMENT_RE = re.compile(r"[A-Z][a-z]?")


def segment(text: str, i: int) -> str:
    parts = [p.strip() for p in str(text).split("[SEP]")]
    return parts[i] if i < len(parts) else ""


def slab_formula(seg2: str) -> str:
    return seg2.split()[0] if seg2 else ""


def has_oxygen(formula: str) -> bool:
    return "O" in ELEMENT_RE.findall(formula)


def assign_folds(formulas: np.ndarray, group_has_O: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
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

    max_folds_per_slab = int(df.groupby("formula")["fold"].nunique().max())
    assert max_folds_per_slab == 1, f"存在同一 slab 跨折: {max_folds_per_slab}"
    print(f"[prepare_mxene] 校验通过：同一 slab 均不跨折（max folds/slab = {max_folds_per_slab}）")

    meta_path = folds_dir / "folds_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare_mxene] 已写 {meta_path}")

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
