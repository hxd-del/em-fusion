#!/usr/bin/env python3
"""冻结 Equiformer 与 MatBERT，把同一样本的几何向量和文本向量拉到共享空间。

python scripts/train_align.py --config configs/align_geo_text.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import yaml
from torch import optim
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from em_fusion.dataset.em_dataset import EMFusionDataset, collate_fn
from em_fusion.dataset.geometry_lmdb import resolve_path
from em_fusion.models.align_space import AlignSpace, FrozenAlignEncoders, l2_normalize


def system_key(text: str) -> str:
    parts = [piece.strip() for piece in str(text).split("[SEP]")]
    adsorbate = parts[0] if parts else ""
    bulk = parts[1] if len(parts) > 1 else ""
    formula = bulk.split("(")[0].strip()
    return f"{adsorbate}||{formula}"


def word_jaccard(left: str, right: str) -> float:
    a = set(left.split())
    b = set(right.split())
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


class SystemBatchSampler:
    """每个 batch 里同一吸附质+体相最多 max_per_system 条。"""

    def __init__(self, keys: list[str], batch_size: int, max_per_system: int, seed: int):
        self.keys = keys
        self.batch_size = batch_size
        self.max_per_system = max_per_system
        self.seed = seed
        self.groups: dict[str, list[int]] = defaultdict(list)
        for index, key in enumerate(keys):
            self.groups[key].append(index)

    def __iter__(self):
        rng = random.Random(self.seed)
        pools = {key: values[:] for key, values in self.groups.items()}
        for values in pools.values():
            rng.shuffle(values)
        order = list(pools)
        rng.shuffle(order)
        while any(pools.values()):
            batch: list[int] = []
            counts: dict[str, int] = defaultdict(int)
            rng.shuffle(order)
            progressed = True
            while len(batch) < self.batch_size and progressed:
                progressed = False
                for key in order:
                    while (
                        counts[key] < self.max_per_system
                        and pools[key]
                        and len(batch) < self.batch_size
                    ):
                        batch.append(pools[key].pop())
                        counts[key] += 1
                        progressed = True
                    if len(batch) >= self.batch_size:
                        break
            if not batch:
                break
            yield batch

    def __len__(self) -> int:
        return max(sum(len(v) for v in self.groups.values()) // self.batch_size, 1)


def nt_xent(
    z_geo: torch.Tensor,
    z_text: torch.Tensor,
    temperature: float,
    pair_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    geo, text = l2_normalize(z_geo, z_text)
    logits = geo @ text.T / temperature
    if pair_weight is not None:
        logits = logits * pair_weight
    labels = torch.arange(geo.size(0), device=geo.device)
    loss = 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )
    return loss, geo @ text.T


def hard_negative_weight(texts: list[str], device: torch.device) -> torch.Tensor:
    size = len(texts)
    weight = torch.ones(size, size, device=device)
    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            overlap = word_jaccard(texts[i], texts[j])
            weight[i, j] = 1.0 - 0.5 * overlap
    return weight


def similarity_gap(sim: torch.Tensor) -> tuple[float, float, float]:
    diagonal = sim.diag().mean()
    off = (sim.sum() - sim.diag().sum()) / max(sim.numel() - sim.size(0), 1)
    return float(diagonal), float(off), float(diagonal - off)


def retrieval_scores(sim: torch.Tensor) -> dict[str, float]:
    size = sim.size(0)
    target = torch.arange(size, device=sim.device)
    k = min(5, size)

    def direction(scores: torch.Tensor) -> tuple[float, float]:
        top1 = scores.argmax(dim=-1).eq(target).float().mean()
        topk = scores.topk(k, dim=-1).indices.eq(target[:, None]).any(dim=-1).float().mean()
        return float(top1), float(topk)

    geo_to_text = direction(sim)
    text_to_geo = direction(sim.T)
    return {
        "geo_to_text_top1": geo_to_text[0],
        "geo_to_text_top5": geo_to_text[1],
        "text_to_geo_top1": text_to_geo[0],
        "text_to_geo_top5": text_to_geo[1],
    }


def save_heatmap(sim: torch.Tensor, path: Path, title: str) -> None:
    diagonal, off, gap = similarity_gap(sim)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(sim.detach().cpu().numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="equal")
    axis.set_xlabel("text embedding")
    axis.set_ylabel("geometry embedding")
    axis.set_title(
        f"{title}\ndiagonal {diagonal:.3f}   off-diagonal {off:.3f}   gap {gap:.3f}"
    )
    figure.colorbar(image, ax=axis, label="cosine similarity")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def move_batch(batch: dict, device: torch.device) -> dict:
    batch["graph"] = batch["graph"].to(device)
    batch["text_input_ids"] = batch["text_input_ids"].to(device)
    batch["text_attention_mask"] = batch["text_attention_mask"].to(device)
    return batch


def encode_chunk(dataset, chunk: list[int], encoders: FrozenAlignEncoders, device: torch.device):
    batch = move_batch(collate_fn([dataset[i] for i in chunk]), device)
    return encoders(batch["graph"], batch["text_input_ids"], batch["text_attention_mask"])


def encode_dataset(
    dataset,
    encoders_list: list[FrozenAlignEncoders],
    micro_batch: int,
    desc: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按样本顺序把冻结编码器的输出落到 CPU。几何 (N, 4, G)，文本 (N, 768)。"""
    indices = list(range(len(dataset)))
    chunks = [indices[start : start + micro_batch] for start in range(0, len(indices), micro_batch)]
    groups_out = []
    cls_out = []
    cursor = 0
    progress = tqdm(total=len(chunks), desc=desc, dynamic_ncols=True)
    while cursor < len(chunks):
        width = min(len(encoders_list), len(chunks) - cursor)
        encoded = []
        for offset in range(width):
            worker = encoders_list[offset]
            worker_device = next(worker.parameters()).device
            encoded.append(encode_chunk(dataset, chunks[cursor + offset], worker, worker_device))
        for groups, cls_token in encoded:
            groups_out.append(groups.detach().float().cpu())
            cls_out.append(cls_token.detach().float().cpu())
        cursor += width
        progress.update(width)
    progress.close()
    return torch.cat(groups_out, dim=0), torch.cat(cls_out, dim=0)


def load_or_encode(
    name: str,
    dataset,
    encoders_list,
    micro_batch: int,
    cache_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    path = cache_dir / f"{name}.pt"
    if path.is_file():
        cached = torch.load(path, map_location="cpu", weights_only=False)
        if cached["groups"].shape[0] == len(dataset):
            print(f"[align] 读取缓存 {path}", flush=True)
            return cached["groups"].float(), cached["cls"].float()
    print(f"[align] 编码 {name}（{len(dataset):,} 条），只做这一次", flush=True)
    groups, cls_token = encode_dataset(dataset, encoders_list, micro_batch, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"groups": groups.half(), "cls": cls_token.half()}, path)
    print(f"[align] 已写入 {path}", flush=True)
    return groups, cls_token


def embed_cached(
    groups: torch.Tensor,
    cls_token: torch.Tensor,
    space: AlignSpace,
    device: torch.device,
    count: int,
) -> torch.Tensor:
    was_training = space.training
    space.eval()
    with torch.no_grad():
        z_geo, z_text = space(groups[:count].to(device), cls_token[:count].to(device))
        geo, text = l2_normalize(z_geo, z_text)
        sim = geo @ text.T
    if was_training:
        space.train()
    return sim


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/align_geo_text.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    seed = int(config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    n_gpu = int(train_cfg.get("num_gpus", 1))
    if torch.cuda.is_available():
        n_gpu = min(n_gpu, torch.cuda.device_count())
        devices = [torch.device(f"cuda:{index}") for index in range(n_gpu)]
    else:
        devices = [torch.device("cpu")]
    device = devices[0]
    print(f"[align] 使用 {devices}", flush=True)

    train_set = EMFusionDataset(
        lmdb_path=data_cfg["train_lmdb"],
        text_parquet=data_cfg["train_text_parquet"],
        tokenizer_name=data_cfg["matbert_name"],
        max_text_len=int(data_cfg.get("max_text_len", 64)),
        mask_adsorbate=False,
    )
    val_set = EMFusionDataset(
        lmdb_path=data_cfg["val_lmdb"],
        text_parquet=data_cfg["val_parquet"],
        tokenizer_name=data_cfg["matbert_name"],
        max_text_len=int(data_cfg.get("max_text_len", 64)),
        mask_adsorbate=False,
    )
    keys = [system_key(train_set.text_by_sid[sid]) for sid in train_set.sids]
    sampler = SystemBatchSampler(
        keys,
        batch_size=int(train_cfg["contrastive_batch"]),
        max_per_system=int(train_cfg.get("max_per_system", 2)),
        seed=seed,
    )

    encoders = FrozenAlignEncoders(
        eq_checkpoint=model_cfg["eq_checkpoint"],
        matbert_name=data_cfg["matbert_name"],
    ).to(device)
    encoders_list = [encoders]
    for extra in devices[1:]:
        replica = FrozenAlignEncoders(
            eq_checkpoint=model_cfg["eq_checkpoint"],
            matbert_name=data_cfg["matbert_name"],
        ).to(extra)
        replica.load_state_dict(encoders.state_dict())
        encoders_list.append(replica)
    space = AlignSpace(
        group_dim=encoders.geo.node_feat_dim,
        output_dim=int(model_cfg.get("output_dim", 256)),
        hidden_dim=int(model_cfg.get("hidden_dim", 512)),
    ).to(device)
    optimizer = optim.AdamW(
        space.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )
    temperature = float(train_cfg.get("temperature", 0.07))
    micro = int(train_cfg.get("micro_batch", 16))
    downweight = bool(train_cfg.get("downweight_hard_negatives", False))
    plot_n = int(train_cfg.get("plot_samples", 32))
    retrieval_n = int(train_cfg.get("retrieval_samples", 512))

    result_dir = resolve_path("results")
    result_dir.mkdir(parents=True, exist_ok=True)
    out_dir = resolve_path(config.get("output_dir", "checkpoints/align_geo_text"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "features"

    train_groups, train_cls = load_or_encode("train", train_set, encoders_list, micro, cache_dir)
    val_groups, val_cls = load_or_encode("val_id", val_set, encoders_list, micro, cache_dir)
    del encoders, encoders_list
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[align] 编码器已释放，之后只训练投影", flush=True)

    before = embed_cached(val_groups, val_cls, space, device, plot_n)
    save_heatmap(before, result_dir / "align_sim_before.png", "before alignment")
    print("[align] 已写入 results/align_sim_before.png", flush=True)

    space.train()
    for epoch in range(int(train_cfg.get("max_epochs", 15))):
        sampler.seed = seed + epoch
        total = 0.0
        steps = 0
        gap_sum = 0.0
        progress = tqdm(
            sampler,
            total=len(sampler),
            desc=f"epoch {epoch + 1}/{int(train_cfg.get('max_epochs', 15))}",
            dynamic_ncols=True,
        )
        for indices in progress:
            optimizer.zero_grad(set_to_none=True)
            picked = torch.tensor(indices, dtype=torch.long)
            z_geo, z_text = space(train_groups[picked].to(device), train_cls[picked].to(device))
            texts = [train_set.text_by_sid[train_set.sids[i]] for i in indices]
            weight = hard_negative_weight(texts, device) if downweight else None
            loss, sim = nt_xent(z_geo, z_text, temperature, weight)
            loss.backward()
            optimizer.step()
            _, _, gap = similarity_gap(sim.detach())
            total += float(loss.detach())
            gap_sum += gap
            steps += 1
            progress.set_postfix(loss=f"{total / steps:.4f}", gap=f"{gap_sum / steps:.4f}")
        retrieval = retrieval_scores(
            embed_cached(val_groups, val_cls, space, device, retrieval_n)
        )
        print(
            f"[align] epoch {epoch} loss={total / max(steps, 1):.4f} "
            f"diag_gap={gap_sum / max(steps, 1):.4f} "
            f"g2t@1={retrieval['geo_to_text_top1']:.3f} "
            f"t2g@1={retrieval['text_to_geo_top1']:.3f}",
            flush=True,
        )

    space.eval()
    after = embed_cached(val_groups, val_cls, space, device, plot_n)
    save_heatmap(after, result_dir / "align_sim_after.png", "after alignment")
    report = retrieval_scores(embed_cached(val_groups, val_cls, space, device, retrieval_n))
    diagonal, off, gap = similarity_gap(after)
    report.update({"plot_diag": diagonal, "plot_off": off, "plot_gap": gap, "plot_samples": plot_n})
    (result_dir / "align_retrieval.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save(space.state_dict(), out_dir / "projectors.pt")
    print(f"[align] projectors: {out_dir / 'projectors.pt'}")
    print(f"[align] retrieval: {report}")


if __name__ == "__main__":
    main()
