"""冻结编码器上的几何–文本共享空间。只训练两侧投影。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedProjector(nn.Module):
    """Linear → LayerNorm → GELU → Linear。"""

    def __init__(self, input_dim: int, output_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AlignSpace(nn.Module):
    """四组几何均值各自 LayerNorm 后拼接，再和 [CLS] 投到同一 256 维空间。"""

    def __init__(self, group_dim: int = 384, text_dim: int = 768, output_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.group_norms = nn.ModuleList(nn.LayerNorm(group_dim) for _ in range(4))
        self.geo_projector = SharedProjector(group_dim * 4, output_dim, hidden_dim)
        self.text_projector = SharedProjector(text_dim, output_dim, hidden_dim)

    def forward(self, groups: torch.Tensor, cls_token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """groups: (B, 4, G)，cls_token: (B, 768)。返回未归一化的 (z_geo, z_text)。"""
        parts = [norm(groups[:, i, :]) for i, norm in enumerate(self.group_norms)]
        z_geo = self.geo_projector(torch.cat(parts, dim=-1))
        z_text = self.text_projector(cls_token)
        return z_geo, z_text


class FrozenAlignEncoders(nn.Module):
    """预训练 Equiformer 与 MatBERT。前向不建梯度。"""

    def __init__(self, eq_checkpoint: str, matbert_name: str):
        super().__init__()
        from em_fusion.models.equiformer_branch import EquiformerBranch
        from em_fusion.models.matbert_branch import MatBERTBranch

        self.geo = EquiformerBranch(
            checkpoint_path=eq_checkpoint,
            freeze_backbone=True,
            pool_mode="multi",
            max_degree=2,
            freeze_energy_block=True,
            train_invariant_readout=False,
        )
        self.text = MatBERTBranch(model_name=matbert_name, load_pretrained=True)
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(
        self,
        graph,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        groups = self.geo.align_group_means(graph)
        hidden = self.text.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        return groups, hidden[:, 0, :]


def l2_normalize(z_geo: torch.Tensor, z_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return F.normalize(z_geo, dim=-1), F.normalize(z_text, dim=-1)
