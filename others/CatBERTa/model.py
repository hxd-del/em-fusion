"""CatBERTa：预训练 RoBERTa 的 pooler 输出接一个线性层，预测吸附能。"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import RobertaModel


class PoolerRegressor(nn.Module):
    """官方默认头。pooler 是 <s> 向量经过线性层和 tanh，再映射成一个标量。"""

    def __init__(self, backbone: RobertaModel):
        super().__init__()
        self.model = backbone
        hidden = backbone.embeddings.word_embeddings.embedding_dim
        self.regressor = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        ).pooler_output
        return self.regressor(pooled).squeeze(-1)


def grouped_llrd(model: nn.Module, init_lr: float, weight_decay: float = 0.01):
    """论文的分层学习率。底层 1e-6，中层 ×1.75，顶层 ×3.5，pooler 和回归头 ×3.6。"""
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    middle = ("layer.4", "layer.5", "layer.6", "layer.7")
    upper = ("layer.8", "layer.9", "layer.10", "layer.11")
    groups: dict[tuple[float, float], list] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        decay = 0.0 if any(piece in name for piece in no_decay) else weight_decay
        if name.startswith("regressor") or name.startswith("model.pooler"):
            lr = init_lr * 3.6
        elif name.startswith("model.embeddings") or name.startswith("model.encoder"):
            lr = init_lr
            if any(piece in name for piece in middle):
                lr = init_lr * 1.75
            if any(piece in name for piece in upper):
                lr = init_lr * 3.5
        else:
            lr = init_lr
        groups.setdefault((lr, decay), []).append(param)
    return [
        {"params": params, "lr": lr, "weight_decay": decay}
        for (lr, decay), params in groups.items()
    ]
