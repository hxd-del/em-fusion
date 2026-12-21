"""只读 OC20 LMDB 几何，用于 Equiformer 能量训练和推理。"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import lmdb
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch as PyGBatch

from em_fusion.dataset.em_dataset import parse_graph

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str) -> Path:
    p = Path(path)
    if p.is_absolute() and p.exists():
        return p
    if p.exists():
        return p.resolve()
    alt = PROJECT_ROOT / p
    if alt.exists():
        return alt
    return alt


class GeometryEnergyDataset(Dataset):
    """只读 LMDB 几何。有 y_relaxed / y_init 时一并返回，没有则为 NaN。"""

    def __init__(self, lmdb_path: str):
        self.lmdb_path = resolve_path(lmdb_path)
        if not self.lmdb_path.exists():
            raise FileNotFoundError(f"LMDB 不存在: {self.lmdb_path}")
        self.env = None
        self.indices = self._list_indices()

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
        if self.env is None:
            self.env = self._open_env()
        return self.env

    def _list_indices(self) -> list[int]:
        env = self._open_env()
        indices: list[int] = []
        with env.begin() as txn:
            with txn.cursor() as cur:
                for key, _ in cur:
                    if key in (b"length", b"metadata"):
                        continue
                    try:
                        indices.append(int(key.decode()))
                    except (ValueError, UnicodeDecodeError):
                        continue
        env.close()
        indices.sort()
        return indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.env = None

    def _record(self, idx: int) -> dict:
        with self._ensure_env().begin() as txn:
            raw = txn.get(str(idx).encode())
            if raw is None:
                raise IndexError(f"样本索引 {idx} 不存在于 {self.lmdb_path}")
            obj = pickle.loads(raw)
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, "__dict__"):
            return dict(obj.__dict__)
        raise TypeError(f"无法解析的 LMDB 记录类型: {type(obj)}")

    @staticmethod
    def _as_float(value) -> float:
        if value is None:
            return math.nan
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return math.nan
            return float(value.flatten()[0])
        try:
            return float(value)
        except (TypeError, ValueError):
            return math.nan

    def __getitem__(self, i: int) -> dict:
        rec = self._record(self.indices[i])
        return {
            "graph": parse_graph(rec),
            "y_relaxed": self._as_float(rec.get("y_relaxed")),
            "y_init": self._as_float(rec.get("y_init")),
        }


def collate_graphs(batch: list[dict]) -> dict:
    graphs = [item["graph"] for item in batch]
    graph_batch = PyGBatch.from_data_list(graphs)
    graph_batch.natoms = torch.tensor([g.natoms for g in graphs], dtype=torch.long)
    graph_batch.cell = torch.stack([g.cell for g in graphs], dim=0)
    return {
        "graph": graph_batch,
        "y_relaxed": torch.tensor([item["y_relaxed"] for item in batch], dtype=torch.float64),
        "y_init": torch.tensor([item["y_init"] for item in batch], dtype=torch.float64),
    }
