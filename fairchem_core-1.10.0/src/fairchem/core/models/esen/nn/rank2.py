
from __future__ import annotations

import torch
from e3nn import o3
from torch import nn
from torch_scatter import scatter

from fairchem.core.common.registry import registry
from fairchem.core.common.utils import cg_change_mat, irreps_sum
from fairchem.core.models.base import BackboneInterface, HeadInterface
from fairchem.core.models.equiformer_v2.layer_norm import get_normalization_layer


class Rank2Block(nn.Module):

    def __init__(
        self,
        emb_size: int,
        num_layers: int = 2,
        edge_level: bool = False,
        extensive: bool = False,
    ):
        super().__init__()

        self.edge_level = edge_level
        self.emb_size = emb_size
        self.extensive = extensive
        self.scalar_nonlinearity = nn.SiLU()
        self.r2tensor_MLP = nn.Sequential()
        for i in range(num_layers):
            if i < num_layers - 1:
                self.r2tensor_MLP.append(nn.Linear(emb_size, emb_size))
                self.r2tensor_MLP.append(self.scalar_nonlinearity)
            else:
                self.r2tensor_MLP.append(nn.Linear(emb_size, 1))

    def forward(self, edge_distance_vec, x_edge, edge_index, data):

        outer_product_edge = torch.bmm(
            edge_distance_vec.unsqueeze(2), edge_distance_vec.unsqueeze(1)
        )

        edge_outer = (
            x_edge[:, :, None] * outer_product_edge.view(-1, 9)[:, None, :]
        )

        if self.edge_level:
            edge_outer = edge_outer.transpose(1, 2)
            edge_outer = self.r2tensor_MLP(edge_outer)
            edge_outer = edge_outer.reshape(-1, 9)

            node_outer = scatter(edge_outer, edge_index, dim=0, reduce="mean")
        else:
            node_outer = scatter(edge_outer, edge_index, dim=0, reduce="mean")

            node_outer = node_outer.transpose(1, 2)
            node_outer = self.r2tensor_MLP(node_outer)
            node_outer = node_outer.reshape(-1, 9)

        if self.extensive:
            r2_tensor = scatter(node_outer, data.batch, dim=0, reduce="sum")
        else:
            r2_tensor = scatter(node_outer, data.batch, dim=0, reduce="mean")
        return r2_tensor


class Rank2DecompositionEdgeBlock(nn.Module):

    def __init__(
        self,
        emb_size: int,
        num_layers: int = 2,
        edge_level: bool = False,
        extensive: bool = False,
    ):
        super().__init__()
        self.emb_size = emb_size
        self.edge_level = edge_level
        self.extensive = extensive
        self.scalar_nonlinearity = nn.SiLU()
        self.scalar_MLP = nn.Sequential()
        self.irrep2_MLP = nn.Sequential()
        for i in range(num_layers):
            if i < num_layers - 1:
                self.scalar_MLP.append(nn.Linear(emb_size, emb_size))
                self.irrep2_MLP.append(nn.Linear(emb_size, emb_size))
                self.scalar_MLP.append(self.scalar_nonlinearity)
                self.irrep2_MLP.append(self.scalar_nonlinearity)
            else:
                self.scalar_MLP.append(nn.Linear(emb_size, 1))
                self.irrep2_MLP.append(nn.Linear(emb_size, 1))

        self.change_mat = torch.transpose(
            torch.tensor(
                [
                    [3 ** (-0.5), 0, 0, 0, 3 ** (-0.5), 0, 0, 0, 3 ** (-0.5)],
                    [0, 0, 0, 0, 0, 2 ** (-0.5), 0, -(2 ** (-0.5)), 0],
                    [0, 0, -(2 ** (-0.5)), 0, 0, 0, 2 ** (-0.5), 0, 0],
                    [0, 2 ** (-0.5), 0, -(2 ** (-0.5)), 0, 0, 0, 0, 0],
                    [0, 0, 0.5**0.5, 0, 0, 0, 0.5**0.5, 0, 0],
                    [0, 2 ** (-0.5), 0, 2 ** (-0.5), 0, 0, 0, 0, 0],
                    [
                        -(6 ** (-0.5)),
                        0,
                        0,
                        0,
                        2 * 6 ** (-0.5),
                        0,
                        0,
                        0,
                        -(6 ** (-0.5)),
                    ],
                    [0, 0, 0, 0, 0, 2 ** (-0.5), 0, 2 ** (-0.5), 0],
                    [-(2 ** (-0.5)), 0, 0, 0, 0, 0, 0, 0, 2 ** (-0.5)],
                ]
            ).detach(),
            0,
            1,
        )

    def forward(self, edge_distance_vec, x_edge, edge_index, data):
        sphere_irrep2 = o3.spherical_harmonics(
            2, edge_distance_vec, True
        ).detach()

        if self.edge_level:

            edge_scalar = x_edge
            edge_scalar = self.scalar_MLP(edge_scalar)

            edge_irrep2 = (
                sphere_irrep2[:, :, None] * x_edge[:, None, :]
            )
            edge_irrep2 = self.irrep2_MLP(edge_irrep2)

            node_scalar = scatter(
                edge_scalar, edge_index, dim=0, reduce="mean", dim_size=data.num_nodes
            )
            node_irrep2 = scatter(
                edge_irrep2, edge_index, dim=0, reduce="mean", dim_size=data.num_nodes
            )
        else:
            edge_irrep2 = (
                sphere_irrep2[:, :, None] * x_edge[:, None, :]
            )

            node_scalar = scatter(
                x_edge, edge_index, dim=0, reduce="mean", dim_size=data.num_nodes
            )
            node_irrep2 = scatter(
                edge_irrep2, edge_index, dim=0, reduce="mean", dim_size=data.num_nodes
            )

            for module in self.scalar_MLP:
                node_scalar = module(node_scalar)

            for module in self.irrep2_MLP:
                node_irrep2 = module(node_irrep2)

        scalar = scatter(
            node_scalar.view(-1),
            data.batch,
            dim=0,
            reduce="sum" if self.extensive else "mean",
        )

        irrep2 = scatter(
            node_irrep2.view(-1, 5),
            data.batch,
            dim=0,
            reduce="sum" if self.extensive else "mean",
        )


        return scalar.reshape(-1), irrep2


@registry.register_model("esen_rank2_head")
class Rank2SymmetricTensorHead(nn.Module, HeadInterface):

    def __init__(
        self,
        backbone: BackboneInterface,
        output_name: str = "stress",
        decompose: bool = False,
        edge_level_mlp: bool = False,
        num_mlp_layers: int = 2,
        use_source_target_embedding: bool = False,
        extensive: bool = False,
        avg_num_nodes: int = 1.0,
        default_norm_type: str = "layer_norm_sh",
    ):
        super().__init__()
        self.output_name = output_name
        self.decompose = decompose
        self.use_source_target_embedding = use_source_target_embedding
        self.avg_num_nodes = avg_num_nodes

        self.lmax = backbone.lmax
        self.sphharm_norm = get_normalization_layer(
            getattr(backbone, "norm_type", default_norm_type),
            lmax=backbone.lmax,
            num_channels=1,
        )

        if use_source_target_embedding:
            r2_tensor_sphere_channels = backbone.sphere_channels * 2
        else:
            r2_tensor_sphere_channels = backbone.sphere_channels

        self.xedge_layer_norm = nn.LayerNorm(r2_tensor_sphere_channels)

        if decompose:
            self.block = Rank2DecompositionEdgeBlock(
                emb_size=r2_tensor_sphere_channels,
                num_layers=num_mlp_layers,
                edge_level=edge_level_mlp,
                extensive=extensive,
            )
        else:
            self.block = Rank2Block(
                emb_size=r2_tensor_sphere_channels,
                num_layers=num_mlp_layers,
                edge_level=edge_level_mlp,
                extensive=extensive,
            )


    def forward(
        self, data: dict[str, torch.Tensor] | torch.Tensor, emb: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        node_emb = emb["node_embedding"]

        sphharm_weights_edge = o3.spherical_harmonics(
            torch.arange(0, self.lmax + 1).tolist(),
            emb["edge_distance_vec"],
            False,
        ).detach()

        sphharm_weights_edge = self.sphharm_norm(
            sphharm_weights_edge[:, :, None]
        ).squeeze()

        if self.use_source_target_embedding:
            x_source = node_emb[emb["edge_index"][0]]
            x_target = node_emb[emb["edge_index"][1]]
            x_edge = torch.cat((x_source, x_target), dim=2)
        else:
            x_edge = node_emb[emb["edge_index"][1]]

        x_edge = torch.einsum("abc, ab->ac", x_edge, sphharm_weights_edge)

        x_edge = self.xedge_layer_norm(x_edge)

        if self.decompose:
            tensor_0, tensor_2 = self.block(
                emb["edge_distance_vec"], x_edge, emb["edge_index"][1], data
            )

            if self.block.extensive:
                tensor_0 = tensor_0 / self.avg_num_nodes
                tensor_2 = tensor_2 / self.avg_num_nodes

            pred_irreps = torch.zeros(
                (tensor_0.shape[0], irreps_sum(2)), device=tensor_0.device
            )
            pred_irreps[:, 0 : irreps_sum(0)] = tensor_0.view(tensor_0.shape[0], -1)
            pred_irreps[:, irreps_sum(1) : irreps_sum(2)] = tensor_2.view(
                tensor_0.shape[0], -1
            )

            pred = torch.einsum(
                "ba, cb->ca",
                cg_change_mat(2, tensor_0.device),
                pred_irreps,
            )

            output = {
                f"{self.output_name}_isotropic": tensor_0.unsqueeze(1),
                f"{self.output_name}_anisotropic": tensor_2,
                self.output_name: pred,
            }
        else:
            out_tensor = self.block(
                emb["edge_distance_vec"], x_edge, emb["edge_index"][1], data
            )
            output = {self.output_name: out_tensor.reshape((-1, 3))}

        return output
