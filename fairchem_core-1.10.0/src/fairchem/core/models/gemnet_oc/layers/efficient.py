
from __future__ import annotations

import torch

from fairchem.core.models.gemnet_oc.initializers import he_orthogonal_init

from .base_layers import Dense


class BasisEmbedding(torch.nn.Module):

    weight: torch.nn.Parameter

    def __init__(
        self,
        num_radial: int,
        emb_size_interm: int,
        num_spherical: int | None = None,
    ) -> None:
        super().__init__()
        self.num_radial = num_radial
        self.num_spherical = num_spherical
        if num_spherical is None:
            self.weight = torch.nn.Parameter(
                torch.empty(emb_size_interm, num_radial),
                requires_grad=True,
            )
        else:
            self.weight = torch.nn.Parameter(
                torch.empty(num_radial, num_spherical, emb_size_interm),
                requires_grad=True,
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        he_orthogonal_init(self.weight)

    def forward(
        self,
        rad_basis,
        sph_basis=None,
        idx_rad_outer=None,
        idx_rad_inner=None,
        idx_sph_outer=None,
        idx_sph_inner=None,
        num_atoms=None,
    ):
        num_edges = rad_basis.shape[0]

        if self.num_spherical is not None:
            rad_W1 = rad_basis @ self.weight.reshape(self.weight.shape[0], -1)
            rad_W1 = rad_W1.reshape(num_edges, -1, sph_basis.shape[-1])
        else:
            rad_W1 = rad_basis @ self.weight.T

        if idx_rad_inner is not None:

            Kmax = 0 if idx_rad_outer.shape[0] == 0 else torch.max(idx_rad_inner) + 1

            rad_W1_padded = rad_W1.new_zeros([num_atoms, Kmax, *list(rad_W1.shape[1:])])
            rad_W1_padded[idx_rad_outer, idx_rad_inner] = rad_W1
            rad_W1_padded = torch.transpose(rad_W1_padded, 1, 2)
            rad_W1_padded = rad_W1_padded.reshape(num_atoms, rad_W1.shape[1], -1)
            rad_W1 = rad_W1_padded

        if idx_sph_inner is not None:
            Kmax = 0 if idx_sph_outer.shape[0] == 0 else torch.max(idx_sph_inner) + 1

            sph2 = sph_basis.new_zeros(num_edges, Kmax, sph_basis.shape[-1])
            sph2[idx_sph_outer, idx_sph_inner] = sph_basis
            sph2 = torch.transpose(sph2, 1, 2)

        if sph_basis is None:
            return rad_W1
        else:
            if idx_sph_inner is None:
                rad_W1 = rad_W1[idx_sph_outer]

                sph_W1 = rad_W1 @ sph_basis[:, :, None]
                return sph_W1.squeeze(-1)
            else:
                return rad_W1, sph2


class EfficientInteractionBilinear(torch.nn.Module):

    def __init__(
        self,
        emb_size_in: int,
        emb_size_interm: int,
        emb_size_out: int,
    ) -> None:
        super().__init__()
        self.emb_size_in = emb_size_in
        self.emb_size_interm = emb_size_interm
        self.emb_size_out = emb_size_out

        self.bilinear = Dense(
            self.emb_size_in * self.emb_size_interm,
            self.emb_size_out,
            bias=False,
            activation=None,
        )

    def forward(
        self,
        basis,
        m,
        idx_agg_outer,
        idx_agg_inner,
        idx_agg2_outer=None,
        idx_agg2_inner=None,
        agg2_out_size=None,
    ):
        (rad_W1, sph) = basis
        num_edges = sph.shape[0]

        Kmax = 0 if idx_agg_inner.shape[0] == 0 else torch.max(idx_agg_inner) + 1
        m_padded = m.new_zeros(num_edges, Kmax, self.emb_size_in)
        m_padded[idx_agg_outer, idx_agg_inner] = m

        sph_m = torch.matmul(sph, m_padded)

        if idx_agg2_outer is not None:
            Kmax2 = torch.max(idx_agg2_inner) + 1
            sph_m_padded = sph_m.new_zeros(
                agg2_out_size, Kmax2, sph_m.shape[1], sph_m.shape[2]
            )
            sph_m_padded[idx_agg2_outer, idx_agg2_inner] = sph_m
            sph_m_padded = sph_m_padded.reshape(agg2_out_size, -1, sph_m.shape[-1])

            rad_W1_sph_m = rad_W1 @ sph_m_padded
        else:
            rad_W1_sph_m = torch.matmul(rad_W1, sph_m)

        return self.bilinear(rad_W1_sph_m.reshape(-1, rad_W1_sph_m.shape[1:].numel()))
