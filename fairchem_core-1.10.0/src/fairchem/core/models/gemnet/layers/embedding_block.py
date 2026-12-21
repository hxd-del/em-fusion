
from __future__ import annotations

import numpy as np
import torch

from .base_layers import Dense


class AtomEmbedding(torch.nn.Module):

    def __init__(self, emb_size, num_elements: int) -> None:
        super().__init__()
        self.emb_size = emb_size

        self.embeddings = torch.nn.Embedding(num_elements, emb_size)
        torch.nn.init.uniform_(self.embeddings.weight, a=-np.sqrt(3), b=np.sqrt(3))

    def forward(self, Z):
        return self.embeddings(Z - 1)


class EdgeEmbedding(torch.nn.Module):

    def __init__(
        self,
        atom_features,
        edge_features,
        out_features,
        activation=None,
    ) -> None:
        super().__init__()
        in_features = 2 * atom_features + edge_features
        self.dense = Dense(in_features, out_features, activation=activation, bias=False)

    def forward(
        self,
        h,
        m_rbf,
        idx_s,
        idx_t,
    ):
        h_s = h[idx_s]
        h_t = h[idx_t]

        m_st = torch.cat([h_s, h_t, m_rbf], dim=-1)
        return self.dense(m_st)
