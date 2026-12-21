
import torch
import torch.nn as nn
import torch.nn.functional as F


class HuberLoss(nn.Module):

    def __init__(self, delta: float = 1.0, reduction: str = "mean", norm_scale: float = 1.0):
        super().__init__()
        self.delta = delta
        self.reduction = reduction
        self.norm_scale = max(float(norm_scale), 1e-6)
        self.huber = nn.HuberLoss(delta=delta, reduction=reduction)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        s = self.norm_scale
        return s * self.huber(pred / s, target / s)


class ModalAlignLoss(nn.Module):

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        F_geo: torch.Tensor,
        F_text: torch.Tensor,
    ) -> torch.Tensor:
        B = F_geo.size(0)

        geo_norm = F.normalize(F_geo, p=2, dim=-1)
        text_norm = F.normalize(F_text, p=2, dim=-1)

        logits = torch.matmul(geo_norm, text_norm.T) / self.temperature

        labels = torch.arange(B, device=F_geo.device)

        loss_geo2text = F.cross_entropy(logits, labels)
        loss_text2geo = F.cross_entropy(logits.T, labels)

        return 0.5 * (loss_geo2text + loss_text2geo)


class EMFusionLoss(nn.Module):

    def __init__(
        self,
        delta: float = 1.0,
        beta: float = 0.1,
        temperature: float = 0.07,
        use_align: bool = True,
        norm_scale: float = 1.0,
        geo_aux_lambda: float = 0.0,
    ):
        super().__init__()
        self.beta = beta
        self.use_align = use_align
        self.geo_aux_lambda = float(geo_aux_lambda)

        self.huber_loss = HuberLoss(delta=delta, norm_scale=norm_scale)
        self.align_loss = ModalAlignLoss(temperature=temperature)

    def forward(
        self,
        pred_energy: torch.Tensor,
        true_energy: torch.Tensor,
        geo_feat: torch.Tensor,
        text_feat: torch.Tensor,
        pred_energy_geo: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_huber = self.huber_loss(pred_energy, true_energy)

        if self.geo_aux_lambda > 0 and pred_energy_geo is not None:
            l_huber_geo = self.huber_loss(pred_energy_geo, true_energy)
        else:
            l_huber_geo = pred_energy.new_zeros(())

        if self.use_align and self.beta > 0:
            l_align = self.align_loss(geo_feat, text_feat)
        else:
            l_align = pred_energy.new_zeros(())

        total = l_huber + self.geo_aux_lambda * l_huber_geo + self.beta * l_align

        return {
            "total": total,
            "huber": l_huber.detach(),
            "huber_geo": l_huber_geo.detach(),
            "align": l_align.detach(),
        }
