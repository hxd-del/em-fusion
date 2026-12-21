
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import lmdb
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from transformers import AutoTokenizer


def parse_graph(rec: dict) -> Data:
    pos = torch.as_tensor(rec["pos"], dtype=torch.float32)
    atomic_numbers = torch.as_tensor(rec["atomic_numbers"], dtype=torch.long)
    n_atoms = int(atomic_numbers.size(0))

    cell = rec.get("cell")
    if cell is not None:
        cell = torch.as_tensor(cell, dtype=torch.float32)
        if cell.dim() == 3:
            cell = cell.squeeze(0)
        if cell.dim() == 1:
            cell = torch.diag(cell)
    else:
        max_extent = pos.max(dim=0).values - pos.min(dim=0).values + 6.0
        cell = torch.diag(max_extent).float()

    natoms = rec.get("natoms")
    if isinstance(natoms, torch.Tensor):
        natoms = int(natoms.flatten()[0]) if natoms.numel() > 0 else n_atoms
    elif natoms is None:
        natoms = n_atoms
    else:
        natoms = int(natoms)

    tags = rec.get("tags")
    tags = (
        torch.ones(n_atoms, dtype=torch.long)
        if tags is None
        else torch.as_tensor(tags, dtype=torch.long).view(-1)
    )

    fixed = rec.get("fixed")
    fixed = (
        torch.zeros(n_atoms, dtype=torch.long)
        if fixed is None
        else torch.as_tensor(fixed, dtype=torch.long).view(-1)
    )

    return Data(
        pos=pos,
        atomic_numbers=atomic_numbers,
        cell=cell,
        natoms=natoms,
        tags=tags,
        fixed=fixed,
    )


def mask_adsorbate_segment(text: str) -> str:
    parts = [p.strip() for p in str(text).split("[SEP]")]
    if not parts:
        return text
    parts[0] = "[UNK]"
    return " [SEP] ".join(parts)


class EMFusionDataset(Dataset):

    def __init__(
        self,
        lmdb_path: str,
        text_parquet: str,
        tokenizer_name: str = "matBert/matbert-base-uncased",
        max_text_len: int = 256,
        text_cache_dir: str | None = None,
        sid_map_cache: str | None = None,
        mask_adsorbate: bool = False,
    ):
        self.lmdb_path = Path(lmdb_path)
        self.max_text_len = max_text_len
        self.text_cache_dir = Path(text_cache_dir) if text_cache_dir else None
        self.sid_map_cache = sid_map_cache
        self.mask_adsorbate = mask_adsorbate
        self.env = None

        if not self.lmdb_path.exists():
            raise FileNotFoundError(
                f"LMDB 不存在: {self.lmdb_path}。若为 .filepart 文件，说明数据仍在下载，"
                f"请等待下载完成后重命名为 {self.lmdb_path.name}。"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        if not text_parquet:
            raise ValueError("EMFusionDataset 必须提供 text_parquet（CatBERT 文本 parquet）")

        df = pd.read_parquet(text_parquet)
        self.sids = [int(s) for s in df["sid"].tolist()]
        self.text_by_sid = dict(zip(self.sids, df["string"].astype(str).tolist()))
        self.parquet_y = dict(zip(self.sids, df["y_relaxed"].astype(float).tolist()))

        if "text_complete" in df.columns:
            flags = df["text_complete"].astype(float).tolist()
        else:
            flags = [0.0 if "[] []" in s else 1.0 for s in df["string"].astype(str)]
        self.text_complete_by_sid = dict(zip(self.sids, flags))
        self.length = len(self.sids)
        self.sid_to_idx: dict[int, int] = {}

        self.sid_to_idx = self._build_sid_to_idx()

        missing = [s for s in self.sids if s not in self.sid_to_idx]
        if missing:
            print(f"[EMFusionDataset] ⚠️ {len(missing)} 个 sid 在 LMDB 中不存在，已跳过")
            self.sids = [s for s in self.sids if s in self.sid_to_idx]
            self.length = len(self.sids)

        print(
            f"[EMFusionDataset] 文本: {Path(text_parquet).name} "
            f"({len(df):,} 行) | LMDB: {len(self.sid_to_idx):,} 条 | 有效样本: {self.length:,}"
            f"{' | 段1吸附质已替换为 [UNK]' if self.mask_adsorbate else ''}"
        )

        self._close_env()

    def _open_env(self):
        return lmdb.open(
            str(self.lmdb_path),
            subdir=self.lmdb_path.is_dir(),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
        )

    def _ensure_env(self):
        if getattr(self, "env", None) is None:
            self.env = self._open_env()
        return self.env

    def _close_env(self):
        env = getattr(self, "env", None)
        if env is not None:
            env.close()
            self.env = None


    def __len__(self) -> int:
        return self.length


    def __getstate__(self):
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.env = None


    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid = self.sids[idx]
        lmdb_idx = self.sid_to_idx[sid]
        rec = self._record_dict(lmdb_idx)
        text = self.text_by_sid[sid]
        if self.mask_adsorbate:
            text = mask_adsorbate_segment(text)

        graph = self._parse_graph(rec)

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_text_len,
            padding=False,
            return_tensors="pt",
        )

        energy = float(rec.get("y_relaxed", self.parquet_y.get(sid, 0.0)))

        result = {
            "graph": graph,
            "text": text,
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "energy": torch.tensor(energy, dtype=torch.float32),
            "text_complete": torch.tensor(
                self.text_complete_by_sid.get(sid, 1.0), dtype=torch.float32
            ),
        }

        if self.text_cache_dir is not None:
            cache_file = self.text_cache_dir / f"{idx}.pt"
            if cache_file.exists():
                try:
                    result["cached_text_feat"] = torch.load(cache_file, weights_only=True)
                except TypeError:
                    result["cached_text_feat"] = torch.load(cache_file)

        return result


    def _lmdb_length(self) -> int:
        with self._ensure_env().begin() as txn:
            raw = txn.get(b"length")
            if raw is not None:
                return int(pickle.loads(raw))
            n = 0
            with txn.cursor() as cur:
                for k, _ in cur:
                    if k in (b"length", b"metadata"):
                        continue
                    n += 1
            return n

    def _record_dict(self, idx: int) -> dict:
        with self._ensure_env().begin() as txn:
            raw = txn.get(str(idx).encode())
            if raw is None:
                raise IndexError(f"样本索引 {idx} 不存在于 {self.lmdb_path}")
            d = pickle.loads(raw)

        if isinstance(d, dict):
            return d
        if hasattr(d, "__dict__"):
            return dict(d.__dict__)
        raise TypeError(f"无法解析的 LMDB 记录类型: {type(d)}")

    def _build_sid_to_idx(self) -> dict[int, int]:
        cache = self.sid_map_cache or (str(self.lmdb_path) + ".sid2idx.pkl")

        if os.path.exists(cache):
            try:
                with open(cache, "rb") as f:
                    m = pickle.load(f)
                if isinstance(m, dict) and len(m) == self._lmdb_length():
                    print(f"[EMFusionDataset] 加载 sid→idx 缓存 ({len(m):,} 条)")
                    return m
            except Exception as e:
                print(f"[EMFusionDataset] 缓存加载失败，重新扫描: {e}")

        print("[EMFusionDataset] 扫描 LMDB 构建 sid→idx 映射（一次性，结果已缓存）...")
        m: dict[int, int] = {}
        with self._ensure_env().begin() as txn:
            with txn.cursor() as cur:
                for key, value in cur:
                    if key in (b"length", b"metadata"):
                        continue
                    try:
                        idx = int(key.decode())
                    except (ValueError, UnicodeDecodeError):
                        continue
                    d = pickle.loads(value)
                    dd = d.__dict__ if (not isinstance(d, dict) and hasattr(d, "__dict__")) else d
                    m[int(dd.get("sid", idx))] = idx

        with open(cache, "wb") as f:
            pickle.dump(m, f)
        print(f"[EMFusionDataset] sid→idx 映射完成 ({len(m):,} 条) → {cache}")
        return m

    def _parse_graph(self, rec: dict) -> Data:
        return parse_graph(rec)


def collate_fn(batch: list[dict]) -> dict:
    from torch_geometric.data import Batch as PyGBatch
    import torch.nn.utils.rnn as rnn_utils

    graphs = [item["graph"] for item in batch]
    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    energies = torch.stack([item["energy"] for item in batch])

    graph_batch = PyGBatch.from_data_list(graphs)

    graph_batch.natoms = torch.tensor([g.natoms for g in graphs], dtype=torch.long)
    graph_batch.cell = torch.stack([g.cell for g in graphs], dim=0)

    input_ids_padded = rnn_utils.pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_mask_padded = rnn_utils.pad_sequence(attention_masks, batch_first=True, padding_value=0)

    result = {
        "graph": graph_batch,
        "text_input_ids": input_ids_padded,
        "text_attention_mask": attention_mask_padded,
        "energy": energies,
        "text_complete": torch.stack(
            [item["text_complete"] for item in batch]
        ).unsqueeze(-1),
    }

    if "cached_text_feat" in batch[0]:
        result["cached_text_feat"] = torch.stack([item["cached_text_feat"] for item in batch])

    return result


def lmdb_worker_init(_worker_id: int) -> None:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    dataset = info.dataset
    if hasattr(dataset, "_ensure_env"):
        dataset._ensure_env()
