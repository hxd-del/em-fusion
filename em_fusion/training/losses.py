"""
losses.py
---------
损失函数实现。

包含：
1. HuberLoss      - 主回归损失（鲁棒，δ 以 res_std 为单位）
2. ModalAlignLoss - 模态对齐对比损失（NT-Xent）
3. EMFusionLoss   - 组合损失：Huber(E,y) + λ Huber(E_geo,y) + β L_align

理论依据（多模态优于单模态）：
    L_align 损失促使几何与文本嵌入在同一样本内对齐，同时对不同样本保持区分度。
    这使得两个模态的特征不会分别坍缩到孤立子空间，从而保证融合有效。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Huber Loss（主损失）
# ---------------------------------------------------------------------------

class HuberLoss(nn.Module):
    """
    Huber Loss（平滑 L1 Loss），对异常值鲁棒。

    当 |e| <= delta·norm_scale: 二次（平滑，梯度随误差衰减）
    当 |e| >  delta·norm_scale: 线性（对离群样本鲁棒）

    norm_scale 的意义
    -----------------
    delta 直接取 eV 会与数据尺度耦合：原先 delta=0.1 eV 而残差 std 约 2.2 eV，
    等价于几乎所有样本都落在线性分支，delta 实际失效。
    这里把误差先除以 norm_scale（取残差 std）再算 Huber，delta 因而是
    「多少个残差标准差」的无量纲量，跨数据集可迁移。
    损失值再乘回 norm_scale，保持与 eV 同量级、便于跨配置比较。
    """

    def __init__(self, delta: float = 1.0, reduction: str = "mean", norm_scale: float = 1.0):
        super().__init__()
        self.delta = delta
        self.reduction = reduction
        self.norm_scale = max(float(norm_scale), 1e-6)
        self.huber = nn.HuberLoss(delta=delta, reduction=reduction)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        s = self.norm_scale
        return s * self.huber(pred / s, target / s)


# ---------------------------------------------------------------------------
# 模态对齐对比损失（NT-Xent）
# ---------------------------------------------------------------------------

class ModalAlignLoss(nn.Module):
    """
    双向对比对齐损失（InfoNCE / NT-Xent）。

    将同一样本的几何和文本特征视为正对，
    其余样本为负对，促使跨模态特征对齐。

    L_align = 0.5 * (L_geo→text + L_text→geo)

    参数
    ----
    temperature : 温度参数 τ（推荐 0.07）
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        F_geo: torch.Tensor,    # (B, D) L2 归一化前
        F_text: torch.Tensor,   # (B, D)
    ) -> torch.Tensor:
        """计算双向 InfoNCE 对比损失"""
        B = F_geo.size(0)

        # L2 归一化
        geo_norm = F.normalize(F_geo, p=2, dim=-1)    # (B, D)
        text_norm = F.normalize(F_text, p=2, dim=-1)  # (B, D)

        # 相似度矩阵
        logits = torch.matmul(geo_norm, text_norm.T) / self.temperature  # (B, B)

        # 标签：对角线元素为正对
        labels = torch.arange(B, device=F_geo.device)

        # 双向对比损失
        loss_geo2text = F.cross_entropy(logits, labels)
        loss_text2geo = F.cross_entropy(logits.T, labels)

        return 0.5 * (loss_geo2text + loss_text2geo)


# ---------------------------------------------------------------------------
# 组合损失
# ---------------------------------------------------------------------------

class EMFusionLoss(nn.Module):
    """
    EM-Fusion 总损失：

        L_total = L_Huber(E, y) + λ L_Huber(E_geo, y) + β L_align

    残差融合时几何头必须单独拟合 y，否则梯度只打在 E_geo+Δ 上，主干会被带浅。
    Geo-Only / Text-Only / v1 路径应取 λ=0。

    参数
    ----
    delta          : Huber Loss 的 δ（以 norm_scale 为单位，无量纲）
    beta           : 对比对齐损失权重
    temperature    : NT-Xent 温度
    use_align      : 是否使用对比对齐损失（仅当 beta>0 时生效）
    norm_scale     : 误差标准化尺度（eV），通常取模型的 res_std
    geo_aux_lambda : 几何辅助损失权重 λ
    """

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
        pred_energy: torch.Tensor,    # (B,) 预测吸附能
        true_energy: torch.Tensor,    # (B,) 真实吸附能
        geo_feat: torch.Tensor,       # (B, D) 几何特征（用于对齐损失）
        text_feat: torch.Tensor,      # (B, D) 文本特征
        pred_energy_geo: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        返回
        ----
        dict 包含：
            'total'     : 总损失
            'huber'     : 主回归损失 Huber(E, y)
            'huber_geo' : 几何辅助损失 Huber(E_geo, y)（λ=0 时为 0）
            'align'     : 对比对齐损失
        """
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
