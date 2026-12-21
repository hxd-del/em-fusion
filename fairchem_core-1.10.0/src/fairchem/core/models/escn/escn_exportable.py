
from __future__ import annotations

import contextlib
import logging
import os
import typing

import torch
import torch.nn as nn

if typing.TYPE_CHECKING:
    from torch_geometric.data.batch import Batch

from fairchem.core.common.registry import registry
from fairchem.core.models.base import GraphModelMixin
from fairchem.core.models.escn.so3_exportable import (
    CoefficientMapping,
    SO3_Grid,
    rotation_to_wigner,
)
from fairchem.core.models.scn.sampling import CalcSpherePoints
from fairchem.core.models.scn.smearing import (
    GaussianSmearing,
    LinearSigmoidSmearing,
    SigmoidSmearing,
    SiLUSmearing,
)

with contextlib.suppress(ImportError):
    from e3nn import o3


@registry.register_model("escn_export")
class eSCN(nn.Module, GraphModelMixin):

    def __init__(
        self,
        max_neighbors: int = 300,
        cutoff: float = 8.0,
        max_num_elements: int = 100,
        num_layers: int = 8,
        lmax: int = 4,
        mmax: int = 2,
        sphere_channels: int = 128,
        hidden_channels: int = 256,
        edge_channels: int = 128,
        num_sphere_samples: int = 128,
        distance_function: str = "gaussian",
        basis_width_scalar: float = 1.0,
        distance_resolution: float = 0.02,
        resolution: int | None = None,
        compile: bool = False,
        export: bool = False,
        rescale_grid: bool = False,
    ) -> None:
        super().__init__()

        import sys

        if "e3nn" not in sys.modules:
            logging.error("You need to install the e3nn library to use the SCN model")
            raise ImportError

        self.max_neighbors = max_neighbors
        self.cutoff = cutoff
        self.max_num_elements = max_num_elements
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.num_sphere_samples = num_sphere_samples
        self.sphere_channels = sphere_channels
        self.edge_channels = edge_channels
        self.distance_resolution = distance_resolution
        self.lmax = lmax
        self.mmax = mmax
        self.basis_width_scalar = basis_width_scalar
        self.distance_function = distance_function
        self.compile = compile
        self.export = export
        self.rescale_grid = rescale_grid

        self.act = nn.SiLU()

        self.sphere_embedding = nn.Embedding(
            self.max_num_elements, self.sphere_channels
        )

        assert self.distance_function in [
            "gaussian",
            "sigmoid",
            "linearsigmoid",
            "silu",
        ]
        self.num_gaussians = int(cutoff / self.distance_resolution)
        if self.distance_function == "gaussian":
            self.distance_expansion = GaussianSmearing(
                0.0,
                cutoff,
                self.num_gaussians,
                basis_width_scalar,
            )
        if self.distance_function == "sigmoid":
            self.distance_expansion = SigmoidSmearing(
                0.0,
                cutoff,
                self.num_gaussians,
                basis_width_scalar,
            )
        if self.distance_function == "linearsigmoid":
            self.distance_expansion = LinearSigmoidSmearing(
                0.0,
                cutoff,
                self.num_gaussians,
                basis_width_scalar,
            )
        if self.distance_function == "silu":
            self.distance_expansion = SiLUSmearing(
                0.0,
                cutoff,
                self.num_gaussians,
                basis_width_scalar,
            )

        self.SO3_grid = nn.ModuleDict()
        self.SO3_grid["lmax_lmax"] = SO3_Grid(
            self.lmax, self.lmax, resolution=resolution, rescale=self.rescale_grid
        )
        self.SO3_grid["lmax_mmax"] = SO3_Grid(
            self.lmax, self.mmax, resolution=resolution, rescale=self.rescale_grid
        )

        self.layer_blocks = nn.ModuleList()
        for i in range(self.num_layers):
            block = LayerBlock(
                i,
                self.sphere_channels,
                self.hidden_channels,
                self.edge_channels,
                self.lmax,
                self.mmax,
                self.distance_expansion,
                self.max_num_elements,
                self.SO3_grid,
                self.act,
            )
            self.layer_blocks.append(block)

        self.energy_block = EnergyBlock(
            self.sphere_channels, self.num_sphere_samples, self.act
        )
        self.force_block = ForceBlock(
            self.sphere_channels, self.num_sphere_samples, self.act
        )

        self.sphere_points = nn.Parameter(
            CalcSpherePoints(self.num_sphere_samples), requires_grad=False
        )

        self.sphharm_weights: nn.Parameter = nn.Parameter(
            o3.spherical_harmonics(
                torch.arange(0, self.lmax + 1).tolist(),
                self.sphere_points,
                False,
            ),
            requires_grad=False,
        )

        self.sph_feature_size = int((self.lmax + 1) ** 2)
        Jd_list = torch.load(os.path.join(os.path.dirname(__file__), "Jd.pt"))
        for l in range(self.lmax + 1):
            self.register_buffer(f"Jd_{l}", Jd_list[l])

        if self.compile:
            logging.info("Using the compiled escn forward function...")
            self.forward = torch.compile(
                options={"triton.cudagraphs": True}, fullgraph=True, dynamic=True
            )(self.forward)

        if not self.export:
            self._forward = self.forward
            self.forward = self.forward_trainable

    def forward_trainable(self, data: Batch) -> dict[str, torch.Tensor]:
        graph = self.generate_graph(
            data,
            max_neighbors=self.max_neighbors,
            otf_graph=True,
            use_pbc=True,
            use_pbc_single=True,
        )
        energy, forces = self._forward(
            data.pos,
            data.batch,
            data.natoms,
            data.atomic_numbers.long(),
            graph.edge_index,
            graph.edge_distance,
            graph.edge_distance_vec,
        )
        return {"energy": energy, "forces": forces}

    def forward(
        self,
        pos: torch.Tensor,
        batch_idx: torch.Tensor,
        natoms: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_distance_vec: torch.Tensor,
    ) -> list[torch.Tensor]:
        if not self.export and not self.compile:
            assert atomic_numbers.max().item() < self.max_num_elements
        num_atoms = len(atomic_numbers)


        edge_rot_mat = self._init_edge_rot_mat(edge_distance_vec)
        Jd_buffers = [
            getattr(self, f"Jd_{l}").type(edge_rot_mat.dtype)
            for l in range(self.lmax + 1)
        ]
        wigner = rotation_to_wigner(edge_rot_mat, 0, self.lmax, Jd_buffers).detach()


        x_message = torch.zeros(
            num_atoms,
            self.sph_feature_size,
            self.sphere_channels,
            device=pos.device,
            dtype=pos.dtype,
        )
        x_message[:, 0, :] = self.sphere_embedding(atomic_numbers)

        for i in range(self.num_layers):
            if i > 0:
                x_message_new = self.layer_blocks[i](
                    x_message,
                    atomic_numbers,
                    edge_distance,
                    edge_index,
                    wigner,
                )
                x_message = x_message + x_message_new
            else:
                x_message = self.layer_blocks[i](
                    x_message,
                    atomic_numbers,
                    edge_distance,
                    edge_index,
                    wigner,
                )

        x_pt = torch.einsum(
            "abc, pb->apc", x_message, self.sphharm_weights
        ).contiguous()

        node_energy = self.energy_block(x_pt)
        energy = torch.zeros(len(natoms), device=node_energy.device)
        energy.index_add_(0, batch_idx, node_energy.view(-1))
        energy = energy * 0.001

        forces = self.force_block(x_pt, self.sphere_points)

        return energy, forces

    def _init_edge_rot_mat(self, edge_distance_vec):
        edge_vec_0 = edge_distance_vec
        edge_vec_0_distance = torch.sqrt(torch.sum(edge_vec_0**2, dim=1))


        norm_x = edge_vec_0 / (edge_vec_0_distance.view(-1, 1))

        edge_vec_2 = torch.rand_like(edge_vec_0) - 0.5
        edge_vec_2 = edge_vec_2 / (
            torch.sqrt(torch.sum(edge_vec_2**2, dim=1)).view(-1, 1)
        )
        edge_vec_2b = edge_vec_2.clone()
        edge_vec_2b[:, 0] = -edge_vec_2[:, 1]
        edge_vec_2b[:, 1] = edge_vec_2[:, 0]
        edge_vec_2c = edge_vec_2.clone()
        edge_vec_2c[:, 1] = -edge_vec_2[:, 2]
        edge_vec_2c[:, 2] = edge_vec_2[:, 1]
        vec_dot_b = torch.abs(torch.sum(edge_vec_2b * norm_x, dim=1)).view(-1, 1)
        vec_dot_c = torch.abs(torch.sum(edge_vec_2c * norm_x, dim=1)).view(-1, 1)

        vec_dot = torch.abs(torch.sum(edge_vec_2 * norm_x, dim=1)).view(-1, 1)
        edge_vec_2 = torch.where(torch.gt(vec_dot, vec_dot_b), edge_vec_2b, edge_vec_2)
        vec_dot = torch.abs(torch.sum(edge_vec_2 * norm_x, dim=1)).view(-1, 1)
        edge_vec_2 = torch.where(torch.gt(vec_dot, vec_dot_c), edge_vec_2c, edge_vec_2)

        vec_dot = torch.abs(torch.sum(edge_vec_2 * norm_x, dim=1))
        assert torch.max(vec_dot) < 0.99

        norm_z = torch.cross(norm_x, edge_vec_2, dim=1)
        norm_z = norm_z / (torch.sqrt(torch.sum(norm_z**2, dim=1, keepdim=True)))
        norm_z = norm_z / (torch.sqrt(torch.sum(norm_z**2, dim=1)).view(-1, 1))
        norm_y = torch.cross(norm_x, norm_z, dim=1)
        norm_y = norm_y / (torch.sqrt(torch.sum(norm_y**2, dim=1, keepdim=True)))

        norm_x = norm_x.view(-1, 3, 1)
        norm_y = -norm_y.view(-1, 3, 1)
        norm_z = norm_z.view(-1, 3, 1)

        edge_rot_mat_inv = torch.cat([norm_z, norm_x, norm_y], dim=2)
        edge_rot_mat = torch.transpose(edge_rot_mat_inv, 1, 2)

        return edge_rot_mat.detach()

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LayerBlock(torch.nn.Module):

    def __init__(
        self,
        layer_idx: int,
        sphere_channels: int,
        hidden_channels: int,
        edge_channels: int,
        lmax: int,
        mmax: int,
        distance_expansion,
        max_num_elements: int,
        SO3_grid: SO3_Grid,
        act,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.act = act
        self.lmax = lmax
        self.mmax = mmax
        self.sphere_channels = sphere_channels
        self.SO3_grid = SO3_grid

        self.message_block = MessageBlock(
            self.layer_idx,
            self.sphere_channels,
            hidden_channels,
            edge_channels,
            self.lmax,
            self.mmax,
            distance_expansion,
            max_num_elements,
            self.SO3_grid,
            self.act,
        )

        self.fc1_sphere = nn.Linear(
            2 * self.sphere_channels, self.sphere_channels, bias=False
        )

        self.fc2_sphere = nn.Linear(
            self.sphere_channels, self.sphere_channels, bias=False
        )

        self.fc3_sphere = nn.Linear(
            self.sphere_channels, self.sphere_channels, bias=False
        )

    def forward(
        self,
        x: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
    ) -> torch.Tensor:
        x_message = self.message_block(
            x,
            atomic_numbers,
            edge_distance,
            edge_index,
            wigner,
        )

        to_grid_mat = self.SO3_grid["lmax_lmax"].to_grid_mat[
            :,
            :,
            self.SO3_grid["lmax_lmax"].mapping.coefficient_idx(self.lmax, self.lmax),
        ]
        x_grid_message = torch.einsum("bai,zic->zbac", to_grid_mat, x_message)

        x_grid = torch.einsum("bai,zic->zbac", to_grid_mat, x)
        x_grid = torch.cat([x_grid, x_grid_message], dim=3)

        x_grid = self.act(self.fc1_sphere(x_grid))
        x_grid = self.act(self.fc2_sphere(x_grid))
        x_grid = self.fc3_sphere(x_grid)

        from_grid_mat = self.SO3_grid["lmax_lmax"].from_grid_mat[
            :,
            :,
            self.SO3_grid["lmax_lmax"].mapping.coefficient_idx(self.lmax, self.lmax),
        ]
        return torch.einsum("bai,zbac->zic", from_grid_mat, x_grid)


class MessageBlock(torch.nn.Module):

    def __init__(
        self,
        layer_idx: int,
        sphere_channels: int,
        hidden_channels: int,
        edge_channels: int,
        lmax: int,
        mmax: int,
        distance_expansion,
        max_num_elements: int,
        SO3_grid: SO3_Grid,
        act,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.act = act
        self.hidden_channels = hidden_channels
        self.sphere_channels = sphere_channels
        self.SO3_grid = SO3_grid
        self.lmax = lmax
        self.mmax = mmax
        self.edge_channels = edge_channels
        self.out_mask = CoefficientMapping([self.lmax], [self.lmax]).coefficient_idx(
            self.lmax, self.mmax
        )

        self.edge_block = EdgeBlock(
            self.edge_channels,
            distance_expansion,
            max_num_elements,
            self.act,
        )

        self.so2_block_source = SO2Block(
            self.sphere_channels,
            self.hidden_channels,
            self.edge_channels,
            self.lmax,
            self.mmax,
            self.act,
        )
        self.so2_block_target = SO2Block(
            self.sphere_channels,
            self.hidden_channels,
            self.edge_channels,
            self.lmax,
            self.mmax,
            self.act,
        )

    def forward(
        self,
        x: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
    ) -> torch.Tensor:
        x_edge = self.edge_block(
            edge_distance,
            atomic_numbers[edge_index[0]],
            atomic_numbers[edge_index[1]],
        )

        x_source = x.clone()
        x_target = x.clone()
        x_source = x_source[edge_index[0, :]]
        x_target = x_target[edge_index[1, :]]

        x_source = torch.bmm(wigner[:, self.out_mask, :], x_source)
        x_target = torch.bmm(wigner[:, self.out_mask, :], x_target)

        x_source = self.so2_block_source(x_source, x_edge)
        x_target = self.so2_block_target(x_target, x_edge)

        x_target = x_source + x_target

        to_grid_mat = self.SO3_grid["lmax_mmax"].get_to_grid_mat()
        from_grid_mat = self.SO3_grid["lmax_mmax"].get_from_grid_mat()
        x_grid = torch.einsum("bai,zic->zbac", to_grid_mat, x_target)
        x_grid = self.act(x_grid)
        x_target = torch.einsum("bai,zbac->zic", from_grid_mat, x_grid)

        wigner_inv = torch.transpose(wigner, 1, 2).contiguous().detach()
        x_target = torch.bmm(wigner_inv[:, :, self.out_mask], x_target)

        new_embedding = torch.zeros(
            x.shape, dtype=x_target.dtype, device=x_target.device
        )
        new_embedding.index_add_(0, edge_index[1], x_target)

        return new_embedding


class SO2Block(torch.nn.Module):

    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        edge_channels: int,
        lmax: int,
        mmax: int,
        act,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.act = act
        self.mappingReduced = CoefficientMapping([self.lmax], [self.mmax])

        num_channels_m0 = (self.lmax + 1) * self.sphere_channels

        self.fc1_dist0 = nn.Linear(edge_channels, self.hidden_channels)
        self.fc1_m0 = nn.Linear(num_channels_m0, self.hidden_channels, bias=False)
        self.fc2_m0 = nn.Linear(self.hidden_channels, num_channels_m0, bias=False)

        self.so2_conv = nn.ModuleList()
        for m in range(1, self.mmax + 1):
            so2_conv = SO2Conv(
                m,
                self.sphere_channels,
                self.hidden_channels,
                edge_channels,
                self.lmax,
                self.mmax,
                self.act,
            )
            self.so2_conv.append(so2_conv)

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor,
    ):
        num_edges = len(x_edge)

        x = torch.einsum("nac,ba->nbc", x, self.mappingReduced.to_m)


        x_edge_0 = self.act(self.fc1_dist0(x_edge))

        x_0 = x[:, 0 : self.mappingReduced.m_size[0]].contiguous()
        x_0 = x_0.view(num_edges, -1)

        x_0 = self.fc1_m0(x_0)
        x_0 = x_0 * x_edge_0
        x_0 = self.fc2_m0(x_0)
        x_0 = x_0.view(num_edges, -1, self.sphere_channels)

        x[:, 0 : self.mappingReduced.m_size[0]] = x_0

        offset = self.mappingReduced.m_size[0]
        for m in range(1, self.mmax + 1):
            x_m = x[:, offset : offset + 2 * self.mappingReduced.m_size[m]].contiguous()
            x_m = x_m.view(num_edges, 2, -1)
            x_m = self.so2_conv[m - 1](x_m, x_edge)
            x_m = x_m.view(num_edges, -1, self.sphere_channels)
            x[:, offset : offset + 2 * self.mappingReduced.m_size[m]] = x_m

            offset = offset + 2 * self.mappingReduced.m_size[m]

        return torch.einsum("nac,ab->nbc", x, self.mappingReduced.to_m)


class SO2Conv(torch.nn.Module):

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        hidden_channels: int,
        edge_channels: int,
        lmax: int,
        mmax: int,
        act,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.sphere_channels = sphere_channels
        self.m = m
        self.act = act

        num_coefficents = 0
        if self.mmax >= m:
            num_coefficents = self.lmax - m + 1

        num_channels = num_coefficents * self.sphere_channels

        assert num_channels > 0

        self.fc1_dist = nn.Linear(edge_channels, 2 * self.hidden_channels)

        self.fc1_r = nn.Linear(num_channels, self.hidden_channels, bias=False)
        self.fc2_r = nn.Linear(self.hidden_channels, num_channels, bias=False)

        self.fc1_i = nn.Linear(num_channels, self.hidden_channels, bias=False)
        self.fc2_i = nn.Linear(self.hidden_channels, num_channels, bias=False)

    def forward(self, x_m, x_edge) -> torch.Tensor:
        x_edge = self.act(self.fc1_dist(x_edge))
        x_edge = x_edge.view(-1, 2, self.hidden_channels)

        x_r = self.fc1_r(x_m)
        x_r = x_r * x_edge[:, 0:1, :]
        x_r = self.fc2_r(x_r)

        x_i = self.fc1_i(x_m)
        x_i = x_i * x_edge[:, 1:2, :]
        x_i = self.fc2_i(x_i)

        x_m_r = x_r[:, 0] - x_i[:, 1]
        x_m_i = x_r[:, 1] + x_i[:, 0]

        return torch.stack((x_m_r, x_m_i), dim=1).contiguous()


class EdgeBlock(torch.nn.Module):

    def __init__(
        self,
        edge_channels,
        distance_expansion,
        max_num_elements,
        act,
    ) -> None:
        super().__init__()
        self.in_channels = distance_expansion.num_output
        self.distance_expansion = distance_expansion
        self.act = act
        self.edge_channels = edge_channels
        self.max_num_elements = max_num_elements

        self.fc1_dist = nn.Linear(self.in_channels, self.edge_channels)

        self.source_embedding = nn.Embedding(self.max_num_elements, self.edge_channels)
        self.target_embedding = nn.Embedding(self.max_num_elements, self.edge_channels)
        nn.init.uniform_(self.source_embedding.weight.data, -0.001, 0.001)
        nn.init.uniform_(self.target_embedding.weight.data, -0.001, 0.001)

        self.fc1_edge_attr = nn.Linear(
            self.edge_channels,
            self.edge_channels,
        )

    def forward(self, edge_distance, source_element, target_element):
        x_dist = self.distance_expansion(edge_distance)
        x_dist = self.fc1_dist(x_dist)

        source_embedding = self.source_embedding(source_element)
        target_embedding = self.target_embedding(target_element)

        x_edge = self.act(source_embedding + target_embedding + x_dist)
        return self.act(self.fc1_edge_attr(x_edge))


class EnergyBlock(torch.nn.Module):

    def __init__(
        self,
        num_channels: int,
        num_sphere_samples: int,
        act,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.num_sphere_samples = num_sphere_samples
        self.act = act

        self.fc1 = nn.Linear(self.num_channels, self.num_channels)
        self.fc2 = nn.Linear(self.num_channels, self.num_channels)
        self.fc3 = nn.Linear(self.num_channels, 1, bias=False)

    def forward(self, x_pt) -> torch.Tensor:
        x_pt = self.act(self.fc1(x_pt))
        x_pt = self.act(self.fc2(x_pt))
        x_pt = self.fc3(x_pt)
        x_pt = x_pt.view(-1, self.num_sphere_samples, 1)
        return torch.sum(x_pt, dim=1) / self.num_sphere_samples


class ForceBlock(torch.nn.Module):

    def __init__(
        self,
        num_channels: int,
        num_sphere_samples: int,
        act,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.num_sphere_samples = num_sphere_samples
        self.act = act

        self.fc1 = nn.Linear(self.num_channels, self.num_channels)
        self.fc2 = nn.Linear(self.num_channels, self.num_channels)
        self.fc3 = nn.Linear(self.num_channels, 1, bias=False)

    def forward(self, x_pt, sphere_points) -> torch.Tensor:
        x_pt = self.act(self.fc1(x_pt))
        x_pt = self.act(self.fc2(x_pt))
        x_pt = self.fc3(x_pt)
        x_pt = x_pt.view(-1, self.num_sphere_samples, 1)
        forces = x_pt * sphere_points.view(1, self.num_sphere_samples, 3)
        return torch.sum(forces, dim=1) / self.num_sphere_samples
