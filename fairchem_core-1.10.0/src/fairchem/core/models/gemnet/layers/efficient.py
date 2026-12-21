
from __future__ import annotations

import torch

from fairchem.core.models.gemnet.initializers import he_orthogonal_init


class EfficientInteractionDownProjection(torch.nn.Module):

    def __init__(
        self,
        num_spherical: int,
        num_radial: int,
        emb_size_interm: int,
    ) -> None:
        super().__init__()

        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.emb_size_interm = emb_size_interm

        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.weight = torch.nn.Parameter(
            torch.empty((self.num_spherical, self.num_radial, self.emb_size_interm)),
            requires_grad=True,
        )
        he_orthogonal_init(self.weight)

    def forward(self, rbf, sph, id_ca, id_ragged_idx):
        num_edges = rbf.shape[1]

        rbf_W1 = torch.matmul(rbf, self.weight)
        rbf_W1 = rbf_W1.permute(1, 2, 0)

        if sph.shape[0] == 0:
            Kmax = 0
        else:
            Kmax = torch.max(
                torch.max(id_ragged_idx + 1),
                torch.tensor(0).to(id_ragged_idx.device),
            )

        sph2 = sph.new_zeros(num_edges, Kmax, self.num_spherical)
        sph2[id_ca, id_ragged_idx] = sph

        sph2 = torch.transpose(sph2, 1, 2)

        return rbf_W1, sph2


class EfficientInteractionBilinear(torch.nn.Module):

    def __init__(
        self,
        emb_size: int,
        emb_size_interm: int,
        units_out: int,
    ) -> None:
        super().__init__()
        self.emb_size = emb_size
        self.emb_size_interm = emb_size_interm
        self.units_out = units_out

        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.weight = torch.nn.Parameter(
            torch.empty(
                (self.emb_size, self.emb_size_interm, self.units_out),
                requires_grad=True,
            )
        )
        he_orthogonal_init(self.weight)

    def forward(
        self,
        basis,
        m,
        id_reduce,
        id_ragged_idx,
    ) -> torch.Tensor:
        (rbf_W1, sph) = basis
        nEdges = rbf_W1.shape[0]

        Kmax = torch.max(
            torch.max(id_ragged_idx) + 1,
            torch.tensor(0).to(id_ragged_idx.device),
        )
        m2 = m.new_zeros(nEdges, Kmax, self.emb_size)
        m2[id_reduce, id_ragged_idx] = m

        sum_k = torch.matmul(sph, m2)

        rbf_W1_sum_k = torch.matmul(rbf_W1, sum_k)

        m_ca = torch.matmul(rbf_W1_sum_k.permute(2, 0, 1), self.weight)
        return torch.sum(m_ca, dim=0)
