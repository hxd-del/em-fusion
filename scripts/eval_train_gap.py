# -*- coding: utf-8 -*-
"""
eval_train_gap.py
-----------------
过拟合核查：对每折 best.ckpt，在其「该折训练集」与「该折验证集」上分别推理，
比较 train MAE 与 val(out-of-fold) MAE。这是回应「199 条 + 全量微调是否过拟合」
最直接的证据。

用法（在训练环境、项目根目录下）：
    python scripts/eval_train_gap.py --config configs/her_mxene_finetune_full.yaml
    python scripts/eval_train_gap.py --config configs/her_mxene_finetune.yaml
    python scripts/eval_train_gap.py --config configs/her_mxene_scratch.yaml

输出：
    {output_dir}/overfit_train_val_gap.json   （逐折 train/val MAE、gap、ratio）
控制台打印 5 折均值 ± 标准差。

判读参考：
    val/train MAE ratio  < 1.5  → 仅轻微过拟合（小数据下属正常）
                          1.5–2.5 → 中等
                          > 3    → 严重过拟合
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from eval_mxene_cv import load_model, evaluate, compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="HER_MXene 微调过拟合核查（train vs val MAE）")
    parser.add_argument("--config", type=str, default="configs/her_mxene_finetune_full.yaml")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    base_output = Path(config.get("output_dir", "./checkpoints/her_mxene_finetune"))
    lmdb = config["data"]["train_lmdb"]
    matbert = config["model"]["matbert_name"]
    max_len = config["data"].get("max_text_len", 64)
    batch_size = config["training"].get("batch_size", 16) * 2
    mask_ads = bool(config["data"].get("mask_adsorbate", False))

    rows = []
    for fold in range(1, args.folds + 1):
        ckpt = base_output / f"fold{fold}" / "best.ckpt"
        if not ckpt.exists():
            print(f"[gap] 跳过 fold{fold}：{ckpt} 不存在")
            continue

        model = load_model(config, str(ckpt))

        # 训练集（该折 best.ckpt 见过这些样本）
        tr_parquet = f"data/her_mxene/folds/fold{fold}/train.parquet"
        p_tr, t_tr, _ = evaluate(model, lmdb, tr_parquet, matbert, max_len, batch_size, mask_ads)
        m_tr = compute_metrics(p_tr, t_tr)

        # 验证集（out-of-fold，模型没见过）
        va_parquet = f"data/her_mxene/folds/fold{fold}/val.parquet"
        p_va, t_va, _ = evaluate(model, lmdb, va_parquet, matbert, max_len, batch_size, mask_ads)
        m_va = compute_metrics(p_va, t_va)

        gap = m_va["mae"] - m_tr["mae"]
        ratio = m_va["mae"] / m_tr["mae"] if m_tr["mae"] > 0 else float("nan")
        rows.append(dict(
            fold=fold,
            n_train=m_tr["n"], n_val=m_va["n"],
            train_mae=m_tr["mae"], val_mae=m_va["mae"],
            gap=gap, ratio=ratio,
            train_r2=m_tr["r2"], val_r2=m_va["r2"],
        ))
        print(f"fold{fold}: train MAE={m_tr['mae']:.4f} (n={m_tr['n']}) | "
              f"val MAE={m_va['mae']:.4f} (n={m_va['n']}) | "
              f"gap={gap:+.4f} | ratio={ratio:.2f}")

    if not rows:
        print("[gap] 无有效折。请先运行 scripts/run_mxene_cv.py。")
        return

    tr = np.array([r["train_mae"] for r in rows])
    va = np.array([r["val_mae"] for r in rows])
    ratio = va / tr

    print("\n===== 5 折汇总 =====")
    print(f"train MAE: {tr.mean():.4f} ± {tr.std():.4f}")
    print(f"val   MAE: {va.mean():.4f} ± {va.std():.4f}")
    print(f"gap      : {(va - tr).mean():+.4f}   ratio: {ratio.mean():.2f}x")

    out = base_output / "overfit_train_val_gap.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "config": args.config,
            "rows": rows,
            "mean": {
                "train_mae": float(tr.mean()), "train_std": float(tr.std()),
                "val_mae": float(va.mean()), "val_std": float(va.std()),
                "gap": float((va - tr).mean()),
                "ratio": float(ratio.mean()),
            },
        }, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 -> {out}")


if __name__ == "__main__":
    main()
