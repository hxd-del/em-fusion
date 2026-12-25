"""冒烟测试：确认发行目录结构完整、顶层导入轻量、常量正确。

不依赖 fairchem（只在真正构建模型时才需要），故可在无 GPU 环境运行。
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

EXPECTED_FILES = [
    "em_fusion/__init__.py",
    "em_fusion/models/__init__.py",
    "em_fusion/models/em_fusion.py",
    "em_fusion/models/equiformer_branch.py",
    "em_fusion/models/matbert_branch.py",
    "em_fusion/models/cross_modal_fusion.py",
    "em_fusion/models/align_space.py",
    "em_fusion/dataset/__init__.py",
    "em_fusion/dataset/em_dataset.py",
    "em_fusion/inference/__init__.py",
    "em_fusion/inference/constants.py",
    "em_fusion/inference/download.py",
    "em_fusion/inference/model.py",
    "em_fusion/inference/dataset.py",
    "em_fusion/inference/predict.py",
    "em_fusion/inference/cli.py",
]


def test_structure_complete():
    missing = [f for f in EXPECTED_FILES if not (SRC / f).exists()]
    assert not missing, f"缺少文件: {missing}"


def test_top_level_import_is_light():
    import em_fusion  # noqa: F401  —— 不应触发 fairchem / transformers 导入

    assert em_fusion.__version__


def test_constants_asset_list():
    from em_fusion.inference import constants as C

    # 2 数据 + 2 MatBERT + 5 checkpoint + 5 折 val.parquet = 14
    assert len(C.ASSET_FILES) == 14
    assert C.N_FOLDS == 5
    assert C.CHECKPOINT_FMT.format(fold=1) == "checkpoints/fold1/best.ckpt"
    assert "matbert/config.json" in C.ASSET_FILES
