"""
eval_mxene_cv.py
----------------
聚合 5 折交叉验证指标：对每折加载 best.ckpt，在对应 val 集上推理，
计算 MAE / RMSE / R² / EwT@0.1 / EwT@0.5，输出均值 ± 标准差。

同时保存每折的逐条预测结果（sid, pred, true, error, abs_error）：
    {output_dir}/fold{k}/predictions.csv      每折单独一份
    {output_dir}/predictions_all_folds.csv    五折合并（含 fold 列）
    {output_dir}/metrics_summary.json         每折指标 + 均值±标准差

先跑完 scripts/run_mxene_cv.py。

使用：
    python scripts/eval_mxene_cv.py
    python scripts/eval_mxene_cv.py --no-save-pred   # 不写逐条预测
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from finetune_mxene import build_model, MxeneDataset
from em_fusion.dataset.em_dataset import collate_fn


def load_model(config: dict, ckpt_path: str):
    """构造模型并整包载入 best.ckpt（含训练好的 e_shift 与 res_std）。"""
    model = build_model(config["model"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    prefix = "model."
    mapped = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    model.load_state_dict(mapped, strict=False)
    model.eval()
    return model


def evaluate(model, lmdb: str, parquet: str, matbert_name: str, max_len: int,
             batch_size: int, mask_ads: bool):
    ds = MxeneDataset(
        lmdb_path=lmdb,
        text_parquet=parquet,
        tokenizer_name=matbert_name,
        max_text_len=max_len,
        mask_adsorbate=mask_ads,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                graph_batch=batch["graph"],
                input_ids=batch["text_input_ids"],
                attention_mask=batch["text_attention_mask"],
                text_complete=batch.get("text_complete", None),
            )
            preds.append(out["energy"].cpu().numpy())
            trues.append(batch["energy"].cpu().numpy())
    pred = np.concatenate(preds)
    true = np.concatenate(trues)
    # DataLoader 必须 shuffle=False，预测顺序才与 ds.sids 一致
    sids = list(ds.sids)
    if len(sids) != len(pred):
        raise RuntimeError(
            f"sid 数({len(sids)})与预测数({len(pred)})不一致：DataLoader 需 shuffle=False"
        )
    return pred, true, sids


def save_fold_predictions(fold: int, sids: list, pred: np.ndarray, true: np.ndarray,
                          out_path: Path) -> pd.DataFrame:
    """保存单折逐条预测：sid / pred / true / error / abs_error。"""
    df = pd.DataFrame({
        "sid": [int(s) for s in sids],
        "pred": pred.astype(float),
        "true": true.astype(float),
        "error": (pred - true).astype(float),
        "abs_error": np.abs(pred - true).astype(float),
    }).sort_values("sid").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[eval] 逐条预测 -> {out_path}  ({len(df)} 条)")
    return df.assign(fold=fold)


def compute_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    err = pred - true
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    ss_res = float((err ** 2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    ewt01 = float((np.abs(err) < 0.1).mean())
    ewt05 = float((np.abs(err) < 0.5).mean())
    return {"n": int(len(true)), "mae": mae, "rmse": rmse, "r2": r2,
            "ewt@0.1": ewt01, "ewt@0.5": ewt05}


def main() -> None:
    parser = argparse.ArgumentParser(description="HER_MXene 5 折指标聚合")
    parser.add_argument("--config", type=str, default="configs/her_mxene_finetune.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-save-pred", action="store_true",
                        help="不保存逐条预测 CSV（默认保存）")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    base_output = Path(config.get("output_dir", "./checkpoints/her_mxene_finetune"))
    lmdb = config["data"]["train_lmdb"]
    matbert = config["model"]["matbert_name"]
    max_len = config["data"].get("max_text_len", 64)
    batch_size = config["training"].get("batch_size", 16) * 2
    mask_ads = bool(config["data"].get("mask_adsorbate", False))

    all_metrics = []
    all_pred_dfs = []
    for fold in range(1, args.folds + 1):
        ckpt = base_output / f"fold{fold}" / "best.ckpt"
        if not ckpt.exists():
            print(f"[eval] 跳过 fold{fold}：{ckpt} 不存在")
            continue
        model = load_model(config, str(ckpt))
        parquet = f"data/her_mxene/folds/fold{fold}/val.parquet"
        pred, true, sids = evaluate(model, lmdb, parquet, matbert, max_len, batch_size, mask_ads)
        m = compute_metrics(pred, true)
        m["fold"] = fold
        all_metrics.append(m)
        print(f"fold{fold}: MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}  "
              f"EwT@0.1={m['ewt@0.1']:.3f}  EwT@0.5={m['ewt@0.5']:.3f}")

        # ---- 保存逐条预测 ----
        if not args.no_save_pred:
            fold_df = save_fold_predictions(
                fold, sids, pred, true,
                base_output / f"fold{fold}" / "predictions.csv",
            )
            all_pred_dfs.append(fold_df)

    if not all_metrics:
        print("[eval] 无有效折。请先运行 scripts/run_mxene_cv.py。")
        return

    keys = ["mae", "rmse", "r2", "ewt@0.1", "ewt@0.5"]
    print("\n===== 5 折均值 ± 标准差 =====")
    mean_std = {}
    for k in keys:
        vals = [m[k] for m in all_metrics]
        mean_std[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        print(f"{k:10s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    if args.no_save_pred:
        return

    # ---- 五折合并 CSV ----
    if all_pred_dfs:
        merged = pd.concat(all_pred_dfs, ignore_index=True)
        merged = merged[["fold", "sid", "pred", "true", "error", "abs_error"]]
        merged_path = base_output / "predictions_all_folds.csv"
        merged.to_csv(merged_path, index=False)
        print(f"\n[eval] 五折合并预测 -> {merged_path}  ({len(merged)} 条)")

    # ---- 指标汇总 JSON ----
    summary = {
        "n_folds": len(all_metrics),
        "n_samples_total": int(sum(m["n"] for m in all_metrics)),
        "folds": all_metrics,
        "mean_std": mean_std,
    }
    summary_path = base_output / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"[eval] 指标汇总     -> {summary_path}")


if __name__ == "__main__":
    main()
