# EM-Fusion

面向 OC20 IS2RE 的催化剂吸附能预测多模态融合模型：**EquiformerV2 几何分支 + MatBERT 文本分支**，通过可对齐的跨模态融合模块联合建模结构信息与 CatBERT 三段范式文本描述。

## 目录结构

```
em-fusion/
├── em_fusion/              # 核心 Python 包
│   ├── dataset/            # OC20 LMDB 几何数据集、文本 parquet 对齐加载
│   ├── models/             # EquiformerV2 分支、MatBERT 分支、跨模态融合、对齐空间
│   └── training/           # 训练器、损失函数、epoch 日志
├── scripts/                # 训练 / 微调 / 推理 / 评测 / 数据处理脚本
├── configs/                # 实验配置（主实验 + ablations/）
├── others/                 # 对比基线相关代码（CatBERTa、DimeNet++、GemNet-OC、SchNet 等）
├── fairchem_core-1.10.0/   # 依赖的 FairChem Core 1.10.0 源码（EquiformerV2 实现）
└── matBert/                # MatBERT 分词器与配置（权重需自行下载，见下）
```

## 环境依赖

- Python 3.10+，PyTorch（CUDA）
- `fairchem-core`（本仓库自带 `fairchem_core-1.10.0` 源码）
- `transformers`、`pandas`、`pyarrow`、`lmdb`、`numpy`、`pyyaml`、`tqdm` 等

## 数据准备

训练/评测数据不随仓库分发，默认按以下布局放置（路径可在 `configs/*.yaml` 中修改）：

```
data/
├── 100k/train/data.lmdb          # OC20 训练集几何
├── train_100k_init.parquet       # 无泄漏文本描述（scripts/rebuild_text.py 生成）
├── val_id/data.lmdb              # IS2RE 四个标准验证集
├── val_ood_ads/data.lmdb
├── val_ood_cat/data.lmdb
└── val_ood_both/data.lmdb
```

## 模型权重

`matBert/matbert-base-cased` 与 `matBert/matbert-base-uncased` 中的 `pytorch_model.bin`（各约 418 MB）因超出 GitHub 文件大小限制未纳入版本控制。克隆后请从官方渠道下载对应权重并放到各自目录，目录中的 `config.json` 与 `vocab.txt` 已保留。

若配置中 `model.load_pretrained: false`，训练时不会读取预训练权重，仅使用本地分词器与配置。

## 快速开始

```bash
# 从头训练主模型
python scripts/train.py --config configs/em_fusion.yaml

# 文本-几何对齐训练
python scripts/train_align.py --config configs/align_geo_text.yaml

# 冻结几何主干，在子集上微调
python scripts/finetune.py --config configs/finetune_metal_lowidx_v2.yaml

# 推理
python scripts/inference.py --config configs/em_fusion.yaml
```

建议通过 `CUDA_VISIBLE_DEVICES` 指定 GPU；更多实验设置见 `configs/` 与各脚本顶部说明。

## 引用

如使用本项目，请同时引用 FairChem / EquiformerV2 与 MatBERT 相关工作。
