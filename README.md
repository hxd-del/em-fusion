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
