
from __future__ import annotations

import numpy as np
import torch

from .base_layers import Dense


class AtomEmbedding(torch.nn.Module):

    def __init__(self, emb_size: int, num_elements: int) -> None:
        super().__init__()
        self.emb_size = emb_size

        self.embeddings = torch.nn.Embedding(num_elements, emb_size)
        torch.nn.init.uniform_(self.embeddings.weight, a=-np.sqrt(3), b=np.sqrt(3))

    def forward(self, Z) -> torch.Tensor:
        return self.embeddings(Z - 1)


class EdgeEmbedding(torch.nn.Module):

    def __init__(
        self,
        atom_features: int,
        edge_features: int,
        out_features: int,
        activation: str | None = None,
    ) -> None:
        super().__init__()
        in_features = 2 * atom_features + edge_features
        self.dense = Dense(in_features, out_features, activation=activation, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        edge_index,
    ) -> torch.Tensor:
        h_s = h[edge_index[0]]
        h_t = h[edge_index[1]]

        m_st = torch.cat([h_s, h_t, m], dim=-1)
        return self.dense(m_st)
