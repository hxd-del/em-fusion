"""emfusion-mxene 命令行入口。"""

from __future__ import annotations

import argparse
import sys

from em_fusion.inference import constants as C


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo-id", type=str, default=None, help="HuggingFace repo（<user>/<repo>）")
    p.add_argument("--cache-dir", type=str, default=None, help="本地缓存目录")
    p.add_argument("--device", type=str, default=None, help="cuda 或 cpu（默认自动）")


def cmd_predict(args) -> int:
    from em_fusion.inference.predict import MXenePredictor

    pred = MXenePredictor(repo_id=args.repo_id, cache_dir=args.cache_dir, device=args.device)

    if args.parquet and args.lmdb:
        df = pred.predict(args.parquet, args.lmdb)
        mode = f"集成预测（5 折平均）: {args.parquet}"
    elif args.parquet or args.lmdb:
        print("[em-fusion] --parquet 与 --lmdb 需同时提供；否则对内置 199 条做 out-of-fold。", file=sys.stderr)
        return 2
    else:
        df = pred.predict_bundled()
        mode = "out-of-fold（内置 199 条）"

    out = args.out or ("mxene_predictions.csv" if args.parquet else "mxene_out_of_fold.csv")
    df.to_csv(out, index=False)
    print(f"[em-fusion] {mode} 完成：{len(df)} 条 → {out}")

    if df["true"].notna().all():
        m = MXenePredictor.metrics(df)
        print("  指标: " + "  ".join(
            f"{k}={m[k]:.4f}" for k in ("mae", "rmse", "r2", "ewt@0.1", "ewt@0.5")
        ))
    return 0


def cmd_download(args) -> int:
    from em_fusion.inference.download import ensure_assets

    ensure_assets(repo_id=args.repo_id, cache_dir=args.cache_dir, force=True)
    return 0


def cmd_doctor(args) -> int:
    print("[em-fusion] 环境自检")
    # 1) fairchem 可导入？
    try:
        import fairchem.core  # noqa: F401

        print("  fairchem-core : OK")
    except Exception as e:  # noqa: BLE001
        print(f"  fairchem-core : 缺失/不可导入（{type(e).__name__}: {e}）")
    # 2) 设备
    try:
        import torch

        print(f"  torch          : {torch.__version__}")
        print(f"  device         : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    except Exception as e:  # noqa: BLE001
        print(f"  torch          : 缺失/不可导入（{type(e).__name__}: {e}）")
    # 3) 资产
    from pathlib import Path

    cache = Path(args.cache_dir or C.DEFAULT_CACHE_DIR)
    try:
        from em_fusion.inference.download import missing_assets

        missing = missing_assets(cache)
    except Exception as e:  # noqa: BLE001
        print(f"  资产           : 无法检查（{type(e).__name__}: {e}）")
        return 0

    if missing:
        print(f"  资产           : 缺 {len(missing)}/{len(C.ASSET_FILES)} 个（运行 `emfusion-mxene download` 拉取）")
        for rel in missing:
            print(f"      - {rel}")
    else:
        print(f"  资产           : 就位（{len(C.ASSET_FILES)} 个）→ {cache}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="emfusion-mxene", description="EM-Fusion MXene 推理")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pred = sub.add_parser("predict", help="推理（默认 out-of-fold，或给 --parquet/--lmdb 做集成）")
    p_pred.add_argument("--parquet", type=str, default=None, help="文本 parquet（sid/string[/y_relaxed]）")
    p_pred.add_argument("--lmdb", type=str, default=None, help="几何 LMDB")
    p_pred.add_argument("--out", type=str, default=None, help="输出 CSV")
    _add_common(p_pred)
    p_pred.set_defaults(func=cmd_predict)

    p_dl = sub.add_parser("download", help="强制下载全部资产")
    _add_common(p_dl)
    p_dl.set_defaults(func=cmd_download)

    p_doc = sub.add_parser("doctor", help="环境自检")
    _add_common(p_doc)
    p_doc.set_defaults(func=cmd_doctor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
