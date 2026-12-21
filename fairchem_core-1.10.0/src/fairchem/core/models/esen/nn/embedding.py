
from __future__ import annotations

import copy

import torch

from .radial import PolynomialEnvelope, RadialMLP


class EdgeDegreeEmbedding(torch.nn.Module):

    def __init__(
        self,
        sphere_channels: int,
        lmax: int,
        mmax: int,
        max_num_elements: int,
        edge_channels_list,
        rescale_factor,
        cutoff,
        mappingReduced,
        out_mask,
        use_envelope,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced

        self.m_0_num_coefficients: int = self.mappingReduced.m_size[0]
        self.m_all_num_coefficents: int = len(self.mappingReduced.l_harmonic)

        self.max_num_elements = max_num_elements
        self.edge_channels_list = copy.deepcopy(edge_channels_list)

        self.edge_channels_list.append(self.m_0_num_coefficients * self.sphere_channels)
        self.rad_func = RadialMLP(self.edge_channels_list)

        self.rescale_factor = rescale_factor

        self.use_envelope = use_envelope
        if self.use_envelope:
            self.cutoff = cutoff
            self.envelope = PolynomialEnvelope(exponent=5)

        self.out_mask = out_mask

    def forward(
        self,
        x,
        x_edge,
        edge_distance,
        edge_index,
        wigner_inv,
        node_offset=0,
    ):
        x_edge_m_0 = self.rad_func(x_edge)
        x_edge_m_0 = x_edge_m_0.reshape(
            -1, self.m_0_num_coefficients, self.sphere_channels
        )
        x_edge_m_pad = torch.zeros(
            (
                x_edge_m_0.shape[0],
                (self.m_all_num_coefficents - self.m_0_num_coefficients),
                self.sphere_channels,
            ),
            device=x_edge_m_0.device,
            dtype=x_edge_m_0.dtype,
        )
        x_edge_embedding = torch.cat((x_edge_m_0, x_edge_m_pad), dim=1)

        x_edge_embedding = torch.einsum(
            "nac,ab->nbc", x_edge_embedding, self.mappingReduced.to_m
        )

        x_edge_embedding = torch.bmm(wigner_inv[:, :, self.out_mask], x_edge_embedding)

        if self.use_envelope:
            dist_scaled = edge_distance / self.cutoff
            env = self.envelope(dist_scaled)
            x_edge_embedding = x_edge_embedding * env.view(-1, 1, 1)
        else:
            x_edge_embedding = x_edge_embedding.to(x.dtype)

        x.index_add_(
            0, edge_index[1] - node_offset, x_edge_embedding / self.rescale_factor
        )
        return x
