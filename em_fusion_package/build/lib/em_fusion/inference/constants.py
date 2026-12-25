"""推理包常量：HuggingFace repo id、本地缓存目录、资产清单与推理超参。"""

from __future__ import annotations

from pathlib import Path

# 用户在 HuggingFace 上创建的仓库（托管精简后的 5 折权重 + MXene 数据）。
# 改成你自己的 "<user>/<repo>"。
DEFAULT_REPO_ID = "your-username/em-fusion-mxene"

# MatBERT 的 tokenizer/config（LBNL MatBERT 无可靠 HF 镜像，随 HF repo 打包下发）。
# 推理只取 vocab.txt + config.json；BERT 权重来自 checkpoint（load_pretrained=False）。
MATBERT_CONFIG = "matbert/config.json"
MATBERT_VOCAB = "matbert/vocab.txt"

# 本地缓存根目录
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "em-fusion"

# 5 折交叉验证
N_FOLDS = 5

# HF 仓库内 / 本地缓存内同构的相对路径
LMDB = "data/HER_MXene.lmdb"
PARQUET = "data/HER_MXene.parquet"
CHECKPOINT_FMT = "checkpoints/fold{fold}/best.ckpt"
FOLD_VAL_FMT = "data/folds/fold{fold}/val.parquet"

# 全部资产（顺序无关，仅用于「逐个检查/下载」）
ASSET_FILES = (
    [LMDB, PARQUET, MATBERT_CONFIG, MATBERT_VOCAB]
    + [CHECKPOINT_FMT.format(fold=k) for k in range(1, N_FOLDS + 1)]
    + [FOLD_VAL_FMT.format(fold=k) for k in range(1, N_FOLDS + 1)]
)

# 推理超参（与训练口径一致：mask_adsorbate=true、max_text_len=64）
MAX_TEXT_LEN = 64
MASK_ADSORBATE = True
BATCH_SIZE = 16
