"""
在训练服务器上，把 5 折全量微调 checkpoint 精简为「仅模型权重 + hyper_parameters」，
并汇总数据文件，供上传到 HuggingFace Hub（配合 pip 包按需下载）。

精简项：
  - 丢弃 optimizer_states / lr_schedulers / callbacks / loops 等训练状态（约省一半体积）
  - 可选丢弃 model.geo_branch.energy_block.*（use_ebase=false 时前向不经过，包内也不重建）

用法（equiformer_v3 环境）：
    python scripts/prepare_release.py \
        --ckpt-root checkpoints/her_mxene_finetune_full \
        --data-root data \
        --out release_em_fusion_mxene
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

DEFAULT_REPO_ID = "haoxiaodong/em-fusion-mxene"
DROP_PREFIXES = ("model.geo_branch.energy_block.",)


def strip_checkpoint(src: Path, dst: Path, drop_energy_block: bool = True) -> int:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {}) or {}
    sd = ckpt.get("state_dict", ckpt)

    model_sd = {k: v for k, v in sd.items() if k.startswith("model.")}
    if drop_energy_block:
        before = len(model_sd)
        model_sd = {k: v for k, v in model_sd.items()
                    if not any(k.startswith(p) for p in DROP_PREFIXES)}
        print(f"  丢弃 energy_block 键 {before - len(model_sd)} 个")

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model_sd, "hyper_parameters": hp}, dst)
    return len(model_sd)


def main() -> None:
    p = argparse.ArgumentParser(description="精简 MXene 5 折 checkpoint 并汇总资产")
    p.add_argument("--ckpt-root", type=str, default="checkpoints/her_mxene_finetune_full")
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--out", type=str, default="release_em_fusion_mxene")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--matbert-dir", type=str, default="matBert/matbert-base-uncased",
                   help="MatBERT 目录（含 config.json / vocab.txt）")
    p.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    p.add_argument("--keep-energy-block", action="store_true",
                   help="保留 energy_block 键（默认丢弃）")
    args = p.parse_args()

    root = Path(args.ckpt_root)
    out = Path(args.out)

    # 1) 精简 checkpoint
    for fold in range(1, args.folds + 1):
        src = root / f"fold{fold}" / "best.ckpt"
        if not src.exists():
            print(f"[skip] 找不到 {src}，跳过 fold{fold}")
            continue
        dst = out / "checkpoints" / f"fold{fold}" / "best.ckpt"
        n = strip_checkpoint(src, dst, drop_energy_block=not args.keep_energy_block)
        size_mb = dst.stat().st_size / 1e6
        print(f"fold{fold}: {src} -> {dst}  ({n} 个张量, {size_mb:.0f} MB)")

    # 2) 数据（兼容 data/her_mxene/... 与 data/... 两种目录布局）
    data = Path(args.data_root)
    her = data / "her_mxene"
    (out / "data").mkdir(parents=True, exist_ok=True)
    lmdb_src = her / "HER_MXene.lmdb" if (her / "HER_MXene.lmdb").exists() else data / "HER_MXene.lmdb"
    shutil.copy2(lmdb_src, out / "data" / "HER_MXene.lmdb")
    shutil.copy2(data / "HER_MXene.parquet", out / "data" / "HER_MXene.parquet")
    for fold in range(1, args.folds + 1):
        src_val = None
        for cand in (her / "folds" / f"fold{fold}" / "val.parquet",
                     data / "folds" / f"fold{fold}" / "val.parquet"):
            if cand.exists():
                src_val = cand
                break
        if src_val is None:
            print(f"[skip] 找不到 fold{fold} val.parquet")
            continue
        dst_val = out / "data" / "folds" / f"fold{fold}" / "val.parquet"
        dst_val.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_val, dst_val)
    print(f"数据已复制到 {out / 'data'}")

    # 3) MatBERT tokenizer/config（推理只需这两个小文件）
    mb = Path(args.matbert_dir)
    (out / "matbert").mkdir(parents=True, exist_ok=True)
    shutil.copy2(mb / "config.json", out / "matbert" / "config.json")
    shutil.copy2(mb / "vocab.txt", out / "matbert" / "vocab.txt")
    print(f"MatBERT tokenizer/config 已复制到 {out / 'matbert'}")

    # 4) 上传提示
    print("\n" + "=" * 60)
    print(f"发布目录已生成：{out.resolve()}")
    print("上传到 HuggingFace Hub（在装了 huggingface_hub 且在 `huggingface-cli login` 之后的机器上）：")
    print(f"  python -c \"from huggingface_hub import HfApi; "
          f"HfApi().upload_folder(folder_path=r'{out.resolve()}', "
          f"repo_id='{args.repo_id}', repo_type='model')\"")
    print("=" * 60)


if __name__ == "__main__":
    main()
