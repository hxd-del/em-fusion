"""
em_fusion.py
------------
EM-Fusion 整体模型组合。

将 EquiformerBranch + MatBERTBranch + CrossModalFusion + PredictionHead
组合为完整的端到端多模态预测模型。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import json
from pathlib import Path

from .equiformer_branch import EquiformerBranch
from .matbert_branch import MatBERTBranch
from .cross_modal_fusion import CrossModalFusion


def load_energy_calibration(
    calib_path: str | None,
    use_ebase: bool = True,
) -> dict[str, float]:
    """
    解析 scripts/diagnose_ebase.py 产出的标定 JSON。

    为什么需要标定
    --------------
    eq2_31M_ec4_allmd.pt 是 S2EF checkpoint，其 energy_block 作用在 IS2RE 的
    初始结构上，预测的是 E(initial) ≈ y_init，而非回归目标 y_relaxed。
    实测（1024 样本）：
        MAE(E_base, y_init)    ≈ 0.29 eV   —— 确实在预测初始结构能量
        MAE(E_base, y_relaxed) ≈ 6.63 eV   —— 直接当锚点偏差巨大
        最优仿射 y_relaxed ≈ 0.147·E_base - 2.176（R² ≈ 0.12）
    因此必须用仿射系数而非 a=1，否则 E_base 会被过度放大约 1/a 倍。

    返回
    ----
    dict(e_scale, e_shift, res_std)：
        energy = e_scale · E_base + e_shift + res_std · pred_head(·)
    use_ebase=False 时退化为「直接回归」：以标签均值为偏置、标签 std 为尺度。
    """
    stats: dict[str, float] = {}
    if calib_path:
        p = Path(calib_path)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                stats = json.load(f)
        else:
            pass

    if not use_ebase:
        return {
            "e_scale": 0.0,
            "e_shift": float(stats.get("y_relaxed_mean", 0.0)),
            "res_std": float(stats.get("y_relaxed_std", 1.0)),
        }

    return {
        "e_scale": float(stats.get("recommended_e_scale", 1.0)),
        "e_shift": float(stats.get("recommended_e_shift", 0.0)),
        "res_std": float(stats.get("recommended_res_std", 1.0)),
    }


class PredictionHead(nn.Module):
    """
    MLP 预测头（残差模式）：D_f → 512 → 256 → 1

    输出为**标准化残差** ΔE_norm，由 EMFusionModel 按
        energy = e_scale·E_base + e_shift + res_std·ΔE_norm
    还原到 eV。标准化的作用是让预测头始终在 O(1) 尺度上学习，
    而不必自己吸收数 eV 的系统偏移（详见 load_energy_calibration）。

    最后一层零初始化 ⇒ 训练起点为 E_base 的最优仿射拟合。
    """

    def __init__(self, input_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class EMFusionModel(nn.Module):
    """
    EM-Fusion：EquiformerV2 + MatBERT 多模态融合模型。

    参数
    ----
    fused_dim        : 融合维度 D_f（两路投影目标维度）
    matbert_name     : HuggingFace MatBERT 模型标识（或本地路径）
    num_attn_heads   : 跨模态注意力头数
    dropout          : Dropout 概率
    eq_checkpoint    : EquiformerV2 预训练权重路径
    freeze_equiformer: 是否冻结 EquiformerV2 backbone
    ebase_calib      : E_base 标定 JSON 路径（scripts/diagnose_ebase.py 产出）
    use_ebase        : 是否使用 E_base 作为加性锚点（False 为 w/o E_base 消融）

    示例
    ----
    >>> model = EMFusionModel(eq_checkpoint="checkpoints/eq2_31M_ec4_allmd.pt")
    >>> out = model(graph_batch, input_ids, attention_mask)
    >>> print(out['energy'].shape)  # (B,)
    """

    def __init__(
        self,
        fused_dim: int = 256,
        matbert_name: str = "m3rg-iitd/matbert-base-uncased",
        num_attn_heads: int = 8,
        dropout: float = 0.1,
        eq_checkpoint: str = "checkpoints/eq2_31M_ec4_allmd.pt",
        freeze_equiformer: bool | str = True,
        use_text_branch: bool = True,
        text_only: bool = False,
        ebase_calib: str | None = None,
        use_ebase: bool = True,
        geo_pool_mode: str = "multi",
        geo_max_degree: int = 2,
        num_unfrozen_blocks: int = 2,
        fusion_type: str = "xattn",
        use_gate: bool = True,
        use_film: bool = True,
        use_token_fusion: bool = True,
        align_dim: int = 128,
        use_residual_fusion: bool = True,
        text_dropout: float = 0.3,
        freeze_energy_block: bool = True,
        use_invariant_head: bool = True,
        load_pretrained: bool = True,
        align_checkpoint: str | None = None,
    ):
        super().__init__()
        self.use_text_branch = use_text_branch
        self.text_only = text_only
        self.load_pretrained = bool(load_pretrained)
        self.align_encoders = None
        self.align_space = None
        if align_checkpoint:
            from .align_space import AlignSpace, FrozenAlignEncoders

            self.align_encoders = FrozenAlignEncoders(eq_checkpoint, matbert_name)
            self.align_space = AlignSpace(group_dim=self.align_encoders.geo.node_feat_dim)
            state = torch.load(align_checkpoint, map_location="cpu", weights_only=False)
            self.align_space.load_state_dict(state)
            for param in list(self.align_encoders.parameters()) + list(self.align_space.parameters()):
                param.requires_grad = False
            self.align_space.eval()
        self.use_token_fusion = use_token_fusion and fusion_type != "concat"
        self.use_ebase = use_ebase and not text_only
        self.use_residual_fusion = (
            use_residual_fusion and use_text_branch and not text_only
        )
        self.text_dropout = float(text_dropout) if self.use_residual_fusion else 0.0
        self.freeze_geo_trunk = False
        if text_only or (use_text_branch and not self.use_residual_fusion):
            self.use_invariant_head = True
        else:
            self.use_invariant_head = bool(use_invariant_head)

        if not text_only:
            self.geo_branch = EquiformerBranch(
                checkpoint_path=eq_checkpoint if self.load_pretrained else None,
                output_dim=fused_dim,
                freeze_backbone=freeze_equiformer,
                pool_mode=geo_pool_mode,
                max_degree=geo_max_degree,
                num_unfrozen_blocks=num_unfrozen_blocks,
                freeze_energy_block=freeze_energy_block,
                train_invariant_readout=self.use_invariant_head or use_text_branch,
            )
        else:
            self.geo_branch = None

        if use_text_branch or text_only:
            self.text_branch = MatBERTBranch(
                model_name=matbert_name,
                output_dim=fused_dim,
                dropout=dropout,
                load_pretrained=self.load_pretrained,
            )

            if not text_only:
                self.fusion = CrossModalFusion(
                    geo_dim=fused_dim,
                    text_dim=fused_dim,
                    fused_dim=fused_dim,
                    num_heads=num_attn_heads,
                    dropout=dropout,
                    fusion_type=fusion_type,
                    use_gate=use_gate,
                    use_film=use_film,
                    align_dim=align_dim,
                )
            else:
                self.fusion = None
                self.text_branch.unfreeze_all()
        else:
            self.text_branch = None
            self.fusion = None

        self.pred_head = PredictionHead(input_dim=fused_dim, dropout=dropout)
        if self.use_residual_fusion:
            self.delta_head = PredictionHead(input_dim=fused_dim, dropout=dropout)
        else:
            self.delta_head = None

        if not self.use_invariant_head:
            for p in self.pred_head.parameters():
                p.requires_grad = False

        calib = load_energy_calibration(ebase_calib, use_ebase=self.use_ebase)
        self.e_scale = nn.Parameter(torch.tensor(calib["e_scale"], dtype=torch.float32))
        self.e_shift = nn.Parameter(torch.tensor(calib["e_shift"], dtype=torch.float32))
        self.register_buffer("res_std", torch.tensor(calib["res_std"], dtype=torch.float32))


    def _combine_energy(
        self,
        residual_norm: torch.Tensor,
        E_base: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        由标准化残差与（可选的）基线能量组合出最终能量。

        预测头末层零初始化 ⇒ 训练起点为 e_scale·E_base + e_shift，
        即 E_base 的最优仿射拟合，严格优于原先直接用 E_base 作锚点。
        """
        energy = self.e_shift + self.res_std * residual_norm
        if self.use_ebase and E_base is not None:
            energy = energy + self.e_scale * E_base
        return energy

    def _invariant_residual(self, feat: torch.Tensor) -> torch.Tensor:
        """PredHead(F_geo)；关闭时残差为 0，能量只剩仿射项。"""
        if self.use_invariant_head:
            return self.pred_head(feat)
        return torch.zeros(feat.size(0), device=feat.device, dtype=feat.dtype)


    def set_training_phase(self, phase: int):
        """
        phase 1: 冻结 MatBERT 全部
        phase 2: 解冻 MatBERT 后 4 层
        phase 3: 全部解冻（v3 默认 schedule 不会进入；仅显式调用）

        Geo-Only 模式下此方法无效（无文本分支可操作）。
        """
        if not self.use_text_branch:
            return
        if phase == 1:
            self.text_branch.freeze_all()
        elif phase == 2:
            self.text_branch.unfreeze_top_layers(n=4)
        elif phase == 3:
            self.text_branch.unfreeze_all()
        else:
            raise ValueError(f"无效的训练阶段: {phase}，应为 1/2/3")


    def forward(
        self,
        graph_batch=None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        cached_text_feat: torch.Tensor | None = None,
        text_complete: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        输入
        ----
        graph_batch      : PyG 批次图（text_only 模式可为 None）
        input_ids        : (B, L) BERT 输入 tokens
        attention_mask   : (B, L) BERT 注意力掩码
        cached_text_feat : 可选，预计算好的文本特征

        输出
        ----
        dict 包含：
            'energy'    : (B,) 预测吸附能（eV）
            'geo_feat'  : (B, D_f) 几何特征（text_only 返回文本特征占位）
            'text_feat' : (B, D_f) 文本特征
            'gate_alpha': (B, 1) 几何模态门控权重（text_only 返回 0）
        """

        if self.text_only:
            if cached_text_feat is not None:
                F_text = cached_text_feat
            else:
                F_text = self.text_branch(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
            energy = self._combine_energy(self.pred_head(F_text), None)
            B = F_text.size(0)
            return {
                "energy": energy,
                "geo_feat": F_text,
                "text_feat": F_text,
                "gate_alpha": torch.zeros(B, 1, device=F_text.device),
            }

        want_tokens = self.use_text_branch and self.use_token_fusion
        if want_tokens:
            F_geo, E_base, geo_tokens = self.geo_branch(graph_batch, return_tokens=True)
        else:
            F_geo, E_base = self.geo_branch(graph_batch)
            geo_tokens = None
        if self.freeze_geo_trunk:
            F_geo = F_geo.detach()
            if E_base is not None:
                E_base = E_base.detach()
            if geo_tokens is not None:
                geo_tokens = geo_tokens.detach()

        if not self.use_text_branch:
            energy = self._combine_energy(self._invariant_residual(F_geo), E_base)
            B = F_geo.size(0)
            return {
                "energy": energy,
                "energy_geo": energy,
                "text_delta": torch.zeros(B, device=F_geo.device),
                "text_keep": torch.ones(B, device=F_geo.device),
                "geo_feat": F_geo,
                "text_feat": F_geo,
                "gate_alpha": torch.ones(B, 1, device=F_geo.device),
            }

        text_tokens = None
        if cached_text_feat is not None:
            F_text = cached_text_feat
        elif want_tokens:
            F_text, text_tokens = self.text_branch(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_sequence=True,
            )
        else:
            F_text = self.text_branch(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        query_geo, query_text = F_geo, F_text
        aligned_queries = False
        if self.align_space is not None and input_ids is not None:
            groups, cls_token = self.align_encoders(
                graph_batch, input_ids, attention_mask
            )
            query_geo, query_text = self.align_space(groups, cls_token)
            aligned_queries = True
        fusion_out = self.fusion(
            query_geo,
            query_text,
            geo_tokens=geo_tokens,
            text_tokens=text_tokens,
            text_mask=attention_mask if text_tokens is not None else None,
            text_complete=text_complete,
            aligned_graph_queries=aligned_queries,
        )
        F_final = fusion_out["fused"]

        energy_geo = self._combine_energy(self._invariant_residual(F_geo), E_base)
        B = F_geo.size(0)

        if self.use_residual_fusion:
            delta = self.delta_head(F_final)
            if self.training and self.text_dropout > 0:
                keep = (
                    torch.rand(B, device=F_geo.device, dtype=F_geo.dtype)
                    >= self.text_dropout
                ).to(F_geo.dtype)
            else:
                keep = torch.ones(B, device=F_geo.device, dtype=F_geo.dtype)
            text_delta = keep * self.res_std * delta
            energy = energy_geo + text_delta
        else:
            energy = self._combine_energy(self.pred_head(F_final), E_base)
            keep = torch.ones(B, device=F_geo.device, dtype=F_geo.dtype)
            text_delta = energy - energy_geo

        return {
            "energy": energy,
            "energy_geo": energy_geo,
            "text_delta": text_delta,
            "text_keep": keep,
            "geo_feat": fusion_out["geo_align"],
            "text_feat": fusion_out["text_align"],
            "gate_alpha": fusion_out["gate_alpha"],
            "attn_entropy_geo": fusion_out["attn_entropy_geo"],
            "attn_entropy_text": fusion_out["attn_entropy_text"],
        }

    def count_parameters(self) -> dict[str, int]:
        """统计各模块参数量"""
        def count(module):
            return sum(p.numel() for p in module.parameters())

        result = {}
        if not self.text_only:
            result.update({
                "eq_backbone": count(self.geo_branch.backbone),
                "eq_proj": count(self.geo_branch.output_proj),
                "eq_energy_block": count(self.geo_branch.energy_block) if self.geo_branch._has_energy_block else 0,
            })
        result["pred_head"] = count(self.pred_head)
        if getattr(self, "delta_head", None) is not None:
            result["delta_head"] = count(self.delta_head)
        if self.use_text_branch or self.text_only:
            result.update({
                "matbert": count(self.text_branch.bert),
                "matbert_proj": count(self.text_branch.projection),
            })
            if not self.text_only:
                result["fusion"] = count(self.fusion)
        result["total"] = count(self)
        return result