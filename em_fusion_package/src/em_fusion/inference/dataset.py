"""HER_MXene 推理数据集：parquet 文本 + sid 键控 LMDB 几何。

LMDB 记录为 PyG 2.x Data（字段在 _store，属性访问可用），键为 str(sid)。
"""

from __future__ import annotations

import pickle

import lmdb
import pandas as pd
import torch
from torch.utils.data import Dataset

from em_fusion.dataset.em_dataset import parse_graph, mask_adsorbate_segment


class DenseDataset(Dataset):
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
        # y_relaxed 列可选：无标签（纯预测）时填 NaN
        if "y_relaxed" in df.columns:
            self.targets = df["y_relaxed"].astype(float).tolist()
        else:
            self.targets = [float("nan")] * len(df)
        # 无 text_complete 列时按 "[吸附段] [近邻段]" 是否都空推断
        self.text_complete = [0.0 if "[] []" in s else 1.0 for s in self.strings]

        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.mask_adsorbate = mask_adsorbate
        self.env = lmdb.open(
            lmdb_path, readonly=True, lock=False, subdir=False,
            readahead=False, meminit=False, max_readers=1,
        )

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, idx):
        sid = self.sids[idx]
        with self.env.begin() as txn:
            rec = pickle.loads(txn.get(str(sid).encode()))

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
            "sid": sid,
            "graph": graph,
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "energy": torch.tensor(self.targets[idx], dtype=torch.float32),
            "text_complete": torch.tensor(self.text_complete[idx], dtype=torch.float32),
        }


def collate_with_sid(batch: list[dict]) -> dict:
    """沿用 em_dataset.collate_fn，并额外携带逐样本 sid。"""
    from em_fusion.dataset.em_dataset import collate_fn

    out = collate_fn(batch)
    out["sid"] = torch.tensor([int(b["sid"]) for b in batch], dtype=torch.long)
    return out
