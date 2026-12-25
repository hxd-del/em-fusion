"""MXenePredictor：下载资产 → 载入 5 折模型 → 推理。"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=r".*not compiled with flash attention.*")

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable

from em_fusion.inference import constants as C
from em_fusion.inference.download import ensure_assets
from em_fusion.inference.model import load_checkpoint
from em_fusion.inference.dataset import DenseDataset, collate_with_sid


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


def _to_device(batch: dict, device: torch.device) -> dict:
    return {
        "graph": batch["graph"].to(device),
        "input_ids": batch["text_input_ids"].to(device),
        "attention_mask": batch["text_attention_mask"].to(device),
        "text_complete": batch["text_complete"].to(device),
        "sid": batch["sid"],
        "energy": batch["energy"],
    }


class MXenePredictor:
    def __init__(
        self,
        repo_id: str | None = None,
        cache_dir: str | Path | None = None,
        device: str | None = None,
    ):
        self.repo_id = repo_id or C.DEFAULT_REPO_ID
        self.cache_dir = Path(cache_dir or C.DEFAULT_CACHE_DIR)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._assets: dict | None = None
        self._models: dict[int, object] = {}
        self._tokenizer = None

    # -- 资产 / 模型（懒加载） ------------------------------------------------

    def assets(self) -> dict[str, str]:
        if self._assets is None:
            self._assets = ensure_assets(self.repo_id, self.cache_dir)
        return self._assets

    def matbert_dir(self) -> str:
        return str(Path(self.assets()[C.MATBERT_CONFIG]).parent)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.matbert_dir())
        return self._tokenizer

    def load_fold(self, fold: int):
        if fold not in self._models:
            ckpt = self.assets()[C.CHECKPOINT_FMT.format(fold=fold)]
            model, _hp = load_checkpoint(ckpt, self.device, self.matbert_dir())
            if self._tokenizer is None:
                self._tokenizer = model.text_branch.tokenizer
            self._models[fold] = model
        return self._models[fold]

    # -- 单模型推理 ----------------------------------------------------------

    @torch.no_grad()
    def _predict_with_model(self, model, lmdb: str, parquet: str, desc: str = "推理") -> pd.DataFrame:
        ds = DenseDataset(parquet, lmdb, self.tokenizer, C.MAX_TEXT_LEN, C.MASK_ADSORBATE)
        loader = DataLoader(
            ds, batch_size=C.BATCH_SIZE, shuffle=False,
            collate_fn=collate_with_sid, num_workers=0,
        )
        sids, preds, trues = [], [], []
        for batch in tqdm(loader, desc=desc, total=len(loader), unit="batch"):
            b = _to_device(batch, self.device)
            out = model(
                graph_batch=b["graph"],
                input_ids=b["input_ids"],
                attention_mask=b["attention_mask"],
                text_complete=b["text_complete"],
            )
            pred = out["energy"].detach().cpu().numpy()
            sids.extend(b["sid"].tolist())
            preds.extend(pred.tolist())
            trues.extend(b["energy"].cpu().numpy().tolist())
        return pd.DataFrame({"sid": sids, "pred": preds, "true": trues})

    # -- out-of-fold：复现论文 MAE（每个样本用其「留出折」的模型） ------------

    def predict_bundled(self) -> pd.DataFrame:
        """对内置 199 条做 out-of-fold 预测，返回 DataFrame(sid, pred, true, fold)。"""
        self.assets()
        lmdb = self.assets()[C.LMDB]
        frames = []
        for fold in range(1, C.N_FOLDS + 1):
            print(f"[em-fusion] out-of-fold fold {fold}/{C.N_FOLDS}：载入模型并推理 ...")
            model = self.load_fold(fold)
            val_parquet = self.assets()[C.FOLD_VAL_FMT.format(fold=fold)]
            df = self._predict_with_model(model, lmdb, val_parquet, desc=f"fold{fold} out-of-fold")
            df["fold"] = fold
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    # -- 集成：对任意数据，5 折模型取平均 ------------------------------------

    def predict(self, parquet: str, lmdb: str) -> pd.DataFrame:
        """对任意（同格式）数据做 5 折集成预测，返回 DataFrame(sid, pred, true)。"""
        self.assets()
        per_fold: list[np.ndarray] = []
        sids, trues = None, None
        for fold in range(1, C.N_FOLDS + 1):
            print(f"[em-fusion] 集成 fold {fold}/{C.N_FOLDS}：载入模型并推理 ...")
            model = self.load_fold(fold)
            df = self._predict_with_model(model, str(lmdb), str(parquet), desc=f"fold{fold} 集成")
            if sids is None:
                sids = df["sid"].tolist()
                trues = df["true"].tolist()
            per_fold.append(df["pred"].to_numpy())
        mean_pred = np.stack(per_fold, axis=0).mean(axis=0)
        return pd.DataFrame({"sid": sids, "pred": mean_pred.tolist(), "true": trues})

    # -- 指标 ----------------------------------------------------------------

    @staticmethod
    def metrics(df: pd.DataFrame) -> dict:
        return compute_metrics(df["pred"].to_numpy(dtype=float), df["true"].to_numpy(dtype=float))
