"""EM-Fusion 推理子包：资产下载 + 5 折模型载入 + 预测。

顶层保持轻量（不立即 import transformers/torch_geometric/huggingface_hub），
按需触发：from em_fusion.inference import MXenePredictor / ensure_assets。
"""

__all__ = ["MXenePredictor", "ensure_assets"]


def __getattr__(name: str):
    if name == "MXenePredictor":
        from em_fusion.inference.predict import MXenePredictor

        return MXenePredictor
    if name == "ensure_assets":
        from em_fusion.inference.download import ensure_assets

        return ensure_assets
    raise AttributeError(f"module 'em_fusion.inference' has no attribute {name!r}")
