"""
infer_oc20dense.py
------------------
对 oc20dense 子集（如 oc20dense40k）用 EM-Fusion checkpoint 做推理，
按样本把 loss / mae 写到 CSV。

数据格式（与训练 data/460k/data.lmdb 不同）：
  - 文本 parquet：列 sid / string / y_relaxed（无 text_complete，按 "[] []" 推断）
  - 几何 LMDB：键为 str(sid)（不是索引），记录是 PyG 2.x Data 对象（pos/cell/atomic_numbers/tags/fixed/...）

模型重建：从 checkpoint 的 hyper_parameters 读全部 model.* / data.* 配置，
重建与训练完全一致的架构（含 use_ebase / use_residual_fusion / geo_pool_mode 等），
再用 strict load 载入 model.* 权重。因此不依赖 config yaml，也不会因默认值不符而键不匹配。

用法（equiformer_v3 conda 环境）：
    CUDA_VISIBLE_DEVICES=4 python scripts/infer_oc20dense.py \
        --ckpt checkpoints/finetune_metal_lowidx_v2_full/best.ckpt \
        --lmdb data/oc20dense/oc20dense40k.lmdb \
        --parquet data/oc20dense40k.parquet \
        --out results/oc20dense40k_predictions.csv \
        --batch-size 2

    CUDA_VISIBLE_DEVICES=4 python scripts/infer_oc20dense.py \
        --ckpt checkpoints/finetune_metal_lowidx_v2_full/best.ckpt \
        --lmdb data/oc20dense/oc20dense5k.lmdb \
        --parquet data/oc20dense5k.parquet \
        --out results/oc20dense5k_predictions.csv \
        --batch-size 2
"""

from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore", message=r".*_register_pytree_node.*deprecated.*", category=FutureWarning
)

import torch
import torch.nn.functional as F
import lmdb
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from em_fusion.models.em_fusion import EMFusionModel
from em_fusion.dataset.em_dataset import parse_graph, mask_adsorbate_segment, collate_fn


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------

class DenseDataset(Dataset):
    """oc20dense 子集：parquet 文本 + sid 键控 LMDB 几何。"""

    def __init__(
        self,
        parquet_path: str,
        lmdb_path: str,
        tokenizer,
        max_text_len: int,
        mask_adsorbate: bool = False,
    ):
        df = pd.read_parquet(parquet_path)
        self.sids = [int(s) for s in df["sid"].tolist()]
        self.strings = df["string"].astype(str).tolist()
        self.targets = df["y_relaxed"].astype(float).tolist()
        # 无 text_complete 列时按 "[吸附段] [近邻段]" 是否都空推断
        self.text_complete = [0.0 if "[] []" in s else 1.0 for s in self.strings]

        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.mask_adsorbate = mask_adsorbate
        self.env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False,
                             readahead=False, meminit=False, max_readers=1)

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, idx):
        sid = self.sids[idx]
        with self.env.begin() as txn:
            rec = pickle.loads(txn.get(str(sid).encode()))

        # PyG 2.x Data -> dict，交给 parse_graph 统一做 cell squeeze / tags 默认
        rec_dict = {
            "pos": rec.pos,
            "cell": rec.cell,
            "atomic_numbers": rec.atomic_numbers,
            "natoms": rec.natoms,
            "tags": rec.tags,
            "fixed": rec.fixed,
        }
        graph = parse_graph(rec_dict)

        text = self.strings[idx]
        if self.mask_adsorbate:
            text = mask_adsorbate_segment(text)
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_text_len,
            padding=False, return_tensors="pt",
        )

        return {
            "sid": self.sids[idx],
            "graph": graph,
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "energy": torch.tensor(self.targets[idx], dtype=torch.float32),
            "text_complete": torch.tensor(self.text_complete[idx], dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# 模型重建
# ---------------------------------------------------------------------------

def build_model_from_hparams(hp: dict) -> EMFusionModel:
    """从 checkpoint hyper_parameters（扁平 model.* 键）重建模型。"""
    m = lambda k, d=None: hp.get(f"model.{k}", d)  # noqa: E731
    model = EMFusionModel(
        fused_dim=int(m("fused_dim", 256)),
        matbert_name=m("matbert_name", "matBert/matbert-base-uncased"),
        num_attn_heads=int(m("num_attn_heads", 8)),
        dropout=float(m("dropout", 0.1)),
        eq_checkpoint=m("eq_checkpoint", "checkpoints/eq2_31M_ec4_allmd.pt"),
        freeze_equiformer=bool(m("freeze_equiformer", True)),
        use_text_branch=bool(m("use_text_branch", True)),
        text_only=bool(m("text_only", False)),
        ebase_calib=m("ebase_calib", None),
        use_ebase=bool(m("use_ebase", True)),
        geo_pool_mode=m("geo_pool_mode", "multi"),
        geo_max_degree=int(m("geo_max_degree", 2)),
        num_unfrozen_blocks=int(m("num_unfrozen_blocks", 2)),
        fusion_type=m("fusion_type", "xattn"),
        use_gate=bool(m("use_gate", True)),
        use_film=bool(m("use_film", True)),
        use_token_fusion=bool(m("use_token_fusion", True)),
        align_dim=int(m("align_dim", 128)),
        use_residual_fusion=bool(m("use_residual_fusion", True)),
        text_dropout=float(m("text_dropout", 0.3)),
        freeze_energy_block=bool(m("freeze_energy_block", True)),
        use_invariant_head=bool(m("use_invariant_head", True)),
        load_pretrained=bool(m("load_pretrained", True)),
        align_checkpoint=m("align_checkpoint", None),
    )
    return model


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    state_dict = ckpt["state_dict"]

    print(f"[infer] checkpoint: {ckpt_path}")
    print(f"  run_name: {hp.get('_run_name', '?')} | mode: {hp.get('_model_mode', '?')}")
    print(f"  desc: {hp.get('_description', '?')}")

    model = build_model_from_hparams(hp)

    # 只取 model.* 权重（去掉 Lightning 前缀）
    trained_sd = {k[len("model."):]: v for k, v in state_dict.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(trained_sd, strict=True)
    print(f"  state_dict: 载入 {len(trained_sd)} 个张量 | missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"  ⚠️ missing: {missing[:5]}")
    if unexpected:
        print(f"  ⚠️ unexpected: {unexpected[:5]}")

    model.to(device)
    model.eval()
    return model, hp


# ---------------------------------------------------------------------------
# 推理
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(model, dataloader, device):
    res_std = model.res_std.detach()  # 训练 Huber 的 norm_scale
    rows = {"sid": [], "pred": [], "target": [], "error": [], "mae": [], "loss": []}
    for batch in tqdm(dataloader, desc="推理"):
        out = model(
            graph_batch=batch["graph"].to(device),
            input_ids=batch["text_input_ids"].to(device),
            attention_mask=batch["text_attention_mask"].to(device),
            text_complete=batch["text_complete"].to(device),
        )
        pred = out["energy"].detach()
        target = batch["energy"].to(device)

        error = pred - target
        mae = error.abs()
        # 训练 Huber（smooth-L1，delta=1，norm_scale=res_std）
        loss = res_std * F.smooth_l1_loss(pred / res_std, target / res_std, beta=1.0, reduction="none")

        # 恢复每个样本的 sid：由 dataloader 的 collate 无法直接拿到，逐 batch 反查
        n = target.size(0)
        rows["pred"].extend(pred.cpu().tolist())
        rows["target"].extend(target.cpu().tolist())
        rows["error"].extend(error.cpu().tolist())
        rows["mae"].extend(mae.cpu().tolist())
        rows["loss"].extend(loss.cpu().tolist())
        # sid 需要在 batch 里携带（见 collate 扩展）
        rows["sid"].extend(batch["sid"].tolist() if "sid" in batch else [None] * n)
    return rows


# 扩展 collate：额外保留每个样本的 sid
def collate_with_sid(batch):
    out = collate_fn(batch)
    out["sid"] = torch.tensor([int(b["sid"]) for b in batch], dtype=torch.long)
    return out


def main():
    parser = argparse.ArgumentParser(description="oc20dense 子集推理 + 按样本写 CSV")
    parser.add_argument("--ckpt", type=str, default="checkpoints/finetune_metal_lowidx_v2_full/best.ckpt")
    parser.add_argument("--lmdb", type=str, default="data/oc20dense/oc20dense40k.lmdb")
    parser.add_argument("--parquet", type=str, default="data/oc20dense40k.parquet")
    parser.add_argument("--out", type=str, default="results/oc20dense40k_predictions.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0, help="推理默认单进程，避免 LMDB fork 问题")
    parser.add_argument("--device", type=str, default=None, help="cuda 或 cpu（默认自动）")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[infer] 设备: {device}")

    model, hp = load_model(args.ckpt, device)

    # 训练期文本口径（max_text_len / mask_adsorbate）从 hparams 读，保持与训练一致
    max_text_len = int(hp.get("data.max_text_len", 64))
    mask_adsorbate = bool(hp.get("data.mask_adsorbate", False))
    tokenizer = model.text_branch.tokenizer
    print(f"[infer] 文本口径: max_text_len={max_text_len}, mask_adsorbate={mask_adsorbate}")

    dataset = DenseDataset(args.parquet, args.lmdb, tokenizer, max_text_len, mask_adsorbate)
    print(f"[infer] 样本数: {len(dataset):,}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_with_sid)

    rows = run_inference(model, loader, device)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    mae_mean = df["mae"].mean()
    loss_mean = df["loss"].mean()
    print(f"\n[infer] 完成：{len(df):,} 条 → {args.out}")
    print(f"  平均 MAE  : {mae_mean:.6f} eV")
    print(f"  平均 loss : {loss_mean:.6f} eV")


if __name__ == "__main__":
    main()
