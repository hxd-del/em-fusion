
from __future__ import annotations

from typing import TYPE_CHECKING

import sympy as sym
import torch
from torch_geometric.nn.models.schnet import GaussianSmearing

from fairchem.core.common.typing import assert_is_instance

from .basis_utils import real_sph_harm

if TYPE_CHECKING:
    from .radial_basis import RadialBasis


class CircularBasisLayer(torch.nn.Module):

    def __init__(
        self,
        num_spherical: int,
        radial_basis: RadialBasis,
        cbf,
        efficient: bool = False,
    ) -> None:
        super().__init__()

        self.radial_basis = radial_basis
        self.efficient = efficient

        cbf_name = assert_is_instance(cbf["name"], str).lower()
        cbf_hparams = cbf.copy()
        del cbf_hparams["name"]

        if cbf_name == "gaussian":
            self.cosφ_basis = GaussianSmearing(
                start=-1, stop=1, num_gaussians=num_spherical, **cbf_hparams
            )
        elif cbf_name == "spherical_harmonics":
            Y_lm = real_sph_harm(num_spherical, use_theta=False, zero_m_only=True)
            sph_funcs = []

            z = sym.symbols("z")
            modules = {"sin": torch.sin, "cos": torch.cos, "sqrt": torch.sqrt}
            m_order = 0
            for l_degree in range(len(Y_lm)):
                if (
                    l_degree == 0
                ):
                    first_sph = sym.lambdify([z], Y_lm[l_degree][m_order], modules)
                    sph_funcs.append(lambda z: torch.zeros_like(z) + first_sph(z))
                else:
                    sph_funcs.append(
                        sym.lambdify([z], Y_lm[l_degree][m_order], modules)
                    )
            self.cosφ_basis = lambda cosφ: torch.stack(
                [f(cosφ) for f in sph_funcs], dim=1
            )
        else:
            raise ValueError(f"Unknown cosine basis function '{cbf_name}'.")

    def forward(self, D_ca, cosφ_cab, id3_ca):
        rbf = self.radial_basis(D_ca)
        cbf = self.cosφ_basis(cosφ_cab)

        if not self.efficient:
            rbf = rbf[id3_ca]
            out = (rbf[:, None, :] * cbf[:, :, None]).view(
                -1, rbf.shape[-1] * cbf.shape[-1]
            )
            return (out,)
        else:
            return (rbf[None, :, :], cbf)
