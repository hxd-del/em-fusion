# EM-Fusion MXene 推理包

## 安装

本包**只装代码、不装任何依赖**（`pyproject.toml` 中 `dependencies = []`），
运行环境全部由 `environment.yml` 提供，两者完全独立：

```bash
# 1) 环境：装全部依赖（Python 3.10 + CUDA 版 torch 2.4 + fairchem-core + torch-geometric 等）
conda env create -f environment.yml
conda activate em-fusion

# 2) 包本体：只装 em-fusion 代码，pip 不解析/不安装任何依赖
pip install em-fusion
```

## 使用

### 1. 配置 HuggingFace repo id

编辑 `src/em_fusion/inference/constants.py` 的 `DEFAULT_REPO_ID`（默认 `haoxiaodong/em-fusion-mxene`），
或在运行时传入 `repo_id`。

### 2. 命令行

```bash
# 环境自检：fairchem 是否可导入、设备、资产是否就位
emfusion-mxene doctor

# 下载全部资产（首次推理会自动下载，此命令为显式预下载）
emfusion-mxene download

# 对内置 199 条做 out-of-fold 推理（复现论文 MAE≈0.160 / R²≈0.915）
emfusion-mxene predict

# 对自定义数据做 5 折集成推理（parquet 需含 sid/string 列，可选 y_relaxed）
emfusion-mxene predict --parquet path/to/data.parquet --lmdb path/to/data.lmdb --out out.csv
```

### 3. Python API

```python
from em_fusion.inference import MXenePredictor

pred = MXenePredictor(repo_id="<user>/em-fusion-mxene")   # device 默认自动 cuda/cpu

df = pred.predict_bundled()          # out-of-fold，DataFrame(sid, pred, true, fold)
print(MXenePredictor.metrics(df))    # {'mae': ..., 'r2': ..., ...}

df2 = pred.predict("data.parquet", "data.lmdb")   # 任意数据，5 折集成
```

## 输入格式

- **文本 parquet**：列 `sid`(int)、`string`(CatBERT 三段文本)、可选 `y_relaxed`(float)。
- **几何 LMDB**：键为 `str(sid)`，值为 PyG 2.x `Data`，字段 `pos/cell/atomic_numbers/natoms/tags/fixed`（HER_MXene 每条约 21 原子）。

## 资产（下载自 HuggingFace）

```
<user>/em-fusion-mxene/
  checkpoints/fold{1..5}/best.ckpt    # 精简后的 5 折全量微调权重
  data/HER_MXene.lmdb
  data/HER_MXene.parquet
  data/folds/fold{1..5}/val.parquet
  matbert/config.json                 # MatBERT tokenizer/config（小文件）
  matbert/vocab.txt
```
