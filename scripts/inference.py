#!/usr/bin/env python3
"""
inference.py
------------
使用已训练的 EM-Fusion Lightning checkpoint 进行推理。

支持两种模式：
    --mode eval    在指定 parquet 上计算 MAE / RMSE / EwT@0.1 / EwT@0.5
    --mode single  对 parquet 前 N 条样本逐条推理，打印预测能量与真实能量

脚本会自动从 checkpoint 的 hyper_parameters 读取训练时的架构配置
（fused_dim / use_text_branch / text_only 等），重建与训练一致的模型，
因此无需手工指定架构参数，避免权重键不匹配。

用法（equiformer_v3 conda 环境）：
    conda activate equiformer_v3
    python scripts/inference.py \
        --ckpt checkpoints/geo_only_baseline/em_fusion-epoch=35-maeval/mae=0.3725.ckpt \
        --data data/oc20/OC20_IS2EF/co_1_4000.parquet \
        --mode eval

    python scripts/inference.py \
        --ckpt checkpoints/geo_only_baseline/em_fusion-epoch=35-maeval/mae=0.3725.ckpt \
        --data data/oc20/OC20_IS2EF/co_1_4000.parquet \
        --mode single --num-samples 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from em_fusion.models.em_fusion import EMFusionModel
from em_fusion.dataset.parquet.oc20_dataset import OC20Dataset, collate_fn


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _resolve_path(p):
    """把相对路径解析到项目根目录（避免依赖当前工作目录）。"""
    if p is None:
        return p
    p = str(p)
    if Path(p).exists():
        return p
    alt = PROJECT_ROOT / p
    if alt.exists():
        return str(alt)
    return p  # 保持原样，让后续加载时报错并给出路径信息


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------

def load_model_from_ckpt(ckpt_path: str, device: torch.device):
    """
    从 PyTorch Lightning checkpoint 重建模型并加载权重。

    返回 (model, matbert_name)。
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    state_dict = ckpt["state_dict"]

    print(f"[inference] checkpoint: {ckpt_path}")
    print(f"  epoch      : {ckpt.get('epoch')}")
    print(f"  mode       : {hp.get('_model_mode', '?')}")
    print(f"  description: {hp.get('_description', '?')}")

    # ── 从 hparams 读取架构配置（缺失时用训练默认值）──
    fused_dim = int(hp.get("model.fused_dim", 256))
    matbert_name = hp.get("model.matbert_name", "matBert/matbert-base-uncased")
    num_attn_heads = int(hp.get("model.num_attn_heads", 8))
    dropout = float(hp.get("model.dropout", 0.1))
    eq_checkpoint = hp.get("model.eq_checkpoint", "checkpoints/eq2_31M_ec4_allmd.pt")
    freeze_equiformer = bool(hp.get("model.freeze_equiformer", True))

    # ── 推导训练模式（优先用 _model_mode，旧 checkpoint 则按字段判断）──
    mode = hp.get("_model_mode", None)
    use_text = hp.get("model.use_text_branch", True)
    text_only = hp.get("model.text_only", False)

    if mode == "geo_only":
        use_text, text_only = False, False
    elif mode == "text_only":
        use_text, text_only = False, True
    elif mode == "multimodal":
        use_text, text_only = True, False
    else:
        use_text = bool(use_text)
        text_only = bool(text_only)

    matbert_name = _resolve_path(matbert_name)
    eq_checkpoint = _resolve_path(eq_checkpoint)

    print(f"  重建架构  : fused_dim={fused_dim}, use_text_branch={use_text}, "
          f"text_only={text_only}, freeze_equiformer={freeze_equiformer}")
    print(f"  matbert    : {matbert_name}")
    print(f"  eq ckpt    : {eq_checkpoint}")

    model = EMFusionModel(
        fused_dim=fused_dim,
        matbert_name=matbert_name,
        num_attn_heads=num_attn_heads,
        dropout=dropout,
        eq_checkpoint=eq_checkpoint,
        freeze_equiformer=freeze_equiformer,
        use_text_branch=use_text,
        text_only=text_only,
    )

    # ── 提取 model.* 权重（去掉前缀）──
    trained_sd = {}
    for key, value in state_dict.items():
        if key.startswith("model."):
            trained_sd[key[len("model."):]] = value

    missing, unexpected = model.load_state_dict(trained_sd, strict=True)
    if missing:
        print(f"  ⚠️ 缺失键 {len(missing)}: {missing[:5]}")
    if unexpected:
        print(f"  ⚠️ 多余键 {len(unexpected)}: {unexpected[:5]}")

    model.to(device)
    model.eval()
    print("  ✅ 模型加载完成")
    return model, matbert_name


# ---------------------------------------------------------------------------
# 数据 / 推理
# ---------------------------------------------------------------------------

def build_dataloader(parquet_path, matbert_name, max_text_len, batch_size, num_workers):
    dataset = OC20Dataset(
        parquet_path=parquet_path,
        tokenizer_name=matbert_name,
        max_text_len=max_text_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return loader, dataset


@torch.no_grad()
def predict_batch(model: EMFusionModel, batch: dict, device: torch.device):
    """对一批样本做前向，返回 (pred_cpu, target_cpu)。"""
    if getattr(model, "text_only", False):
        out = model(
            graph_batch=None,
            input_ids=batch["text_input_ids"].to(device),
            attention_mask=batch["text_attention_mask"].to(device),
        )
    else:
        out = model(
            graph_batch=batch["graph"].to(device),
            input_ids=batch["text_input_ids"].to(device),
            attention_mask=batch["text_attention_mask"].to(device),
        )
    return out["energy"].detach(), batch["energy"].to(device)


def run_eval(model, dataloader, device):
    all_preds, all_targets = [], []
    for batch in tqdm(dataloader, desc="评估"):
        pred, target = predict_batch(model, batch, device)
        all_preds.append(pred)
        all_targets.append(target)

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    _print_metrics(preds, targets)


def run_single(model, dataset, num_samples, device):
    n = min(num_samples, len(dataset))
    print(f"\n逐条推理前 {n} 条样本：")
    for i in range(n):
        batch = collate_fn([dataset[i]])
        pred, target = predict_batch(model, batch, device)
        p, t = pred[0].item(), target[0].item()
        print(f"  [{i}] pred={p:+.4f} eV  target={t:+.4f} eV  |err|={abs(p - t):.4f} eV")


def _print_metrics(preds: torch.Tensor, targets: torch.Tensor):
    abs_err = (preds - targets).abs()
    mae = float(abs_err.mean())
    rmse = float((abs_err ** 2).mean() ** 0.5)
    ewt_01 = float((abs_err < 0.1).float().mean())
    ewt_05 = float((abs_err < 0.5).float().mean())
    max_err = float(abs_err.max())

    print(f"\n{'─' * 50}")
    print(f"  样本数  : {len(preds):,}")
    print(f"  MAE     : {mae:.6f} eV")
    print(f"  RMSE    : {rmse:.6f} eV")
    print(f"  EwT@0.1 : {ewt_01:.4f}  ({ewt_01 * 100:.1f}%)")
    print(f"  EwT@0.5 : {ewt_05:.4f}  ({ewt_05 * 100:.1f}%)")
    print(f"  Max Err : {max_err:.6f} eV")
    print(f"{'─' * 50}")


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EM-Fusion checkpoint 推理")
    parser.add_argument(
        "--ckpt", type=str,
        default="checkpoints/geo_only_baseline/em_fusion-epoch=35-maeval/mae=0.3725.ckpt",
        help="已训练的 Lightning checkpoint 路径",
    )
    parser.add_argument(
        "--data", type=str,
        default="data/oc20/OC20_S2EF/co_1_4000.parquet",
        help="推理数据 parquet 路径",
    )
    parser.add_argument(
        "--mode", type=str, choices=["eval", "single"], default="eval",
        help="eval=全量评估指标; single=逐条推理",
    )
    parser.add_argument("--num-samples", type=int, default=5, help="single 模式打印条数")
    parser.add_argument("--batch-size", type=int, default=8, help="评估 batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--max-text-len", type=int, default=256, help="文本 token 最大长度")
    parser.add_argument("--device", type=str, default=None, help="cuda 或 cpu（默认自动）")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"设备: {device}")

    args.ckpt = _resolve_path(args.ckpt)
    args.data = _resolve_path(args.data)

    model, matbert_name = load_model_from_ckpt(args.ckpt, device)
    dataloader, dataset = build_dataloader(
        args.data, matbert_name, args.max_text_len, args.batch_size, args.num_workers,
    )
    print(f"推理样本数: {len(dataset):,}")

    if args.mode == "eval":
        run_eval(model, dataloader, device)
    else:
        run_single(model, dataset, args.num_samples, device)


if __name__ == "__main__":
    main()
