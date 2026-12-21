#!/usr/bin/env python3
"""随机初始化 GemNet-OC，初始结构预测 y_relaxed。

CUDA_VISIBLE_DEVICES=0,1,2,3 python others/gemnet_oc/train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from others.train_common import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parent / "config.yaml")
