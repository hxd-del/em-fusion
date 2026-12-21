"""
cross_modal_fusion.py
---------------------
跨模态注意力融合模块（EM-Fusion 核心）。

设计：
1. 将几何特征 F_geo 与文本特征 F_text 投影到统一空间
2. 执行双向跨模态注意力（几何→文本 & 文本→几何）
3. 门控融合：可学习 α 控制每个模态贡献
4. 残差连接 + LayerNorm

替代 Naive Concat 的核心理由：
- 允许模态间动态交互，而非静态拼接
- 门控机制可自适应地抑制低质量模态输入（如文本描述不完整时）
- 跨注意力保持梯度流，避免梯度主导某一分支
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ---------------------------------------------------------------------------
# 多头注意力（标准实现，避免 torch MHA 的版本兼容问题）
# ---------------------------------------------------------------------------

class MultiHeadCrossAttention(nn.Module):
    """
    多头跨模态注意力（序列版）。

    Q 来自一个模态，K/V 来自另一个模态。支持 (B, L, D) 序列输入与
    key_padding_mask；同时兼容 (B, D) 单向量输入（自动升/降维）。

    为什么必须支持 L > 1
    -------------------
    若 K/V 序列长度为 1，softmax 在长度为 1 的维度上恒等于 1，与打分无关：
        ∂p/∂s = δ·p - p·p = 1 - 1 = 0
    此时 W_q / W_k 的梯度精确为零（可用 grad 检验），注意力退化为
    out = W_o·W_v·value 的线性映射。只有 L > 1 时注意力才真正起作用。
    """

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,                        # (B, Lq, D) 或 (B, D)
        key: torch.Tensor,                          # (B, Lk, D) 或 (B, D)
        value: torch.Tensor,                        # 同 key
        key_padding_mask: torch.Tensor | None = None,   # (B, Lk)，True/1 为有效位
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        返回
        ----
        out          : 与 query 同形状（(B, Lq, D) 或 (B, D)）
        attn_weights : (B, H, Lq, Lk) 注意力权重（可解释性 / 熵诊断）
        """
        squeeze_out = query.dim() == 2
        if squeeze_out:
            query = query.unsqueeze(1)
        if key.dim() == 2:
            key = key.unsqueeze(1)
        if value.dim() == 2:
            value = value.unsqueeze(1)

        B, Lq, _ = query.shape
        Lk = key.size(1)

        def split_heads(x, L):
            # (B, L, D) → (B, H, L, head_dim)
            return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.W_q(query), Lq)
        k = split_heads(self.W_k(key), Lk)
        v = split_heads(self.W_v(value), Lk)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale   # (B, H, Lq, Lk)

        if key_padding_mask is not None:
            # padding 位置置为 -inf，使其在 softmax 后权重为 0
            mask = key_padding_mask.to(torch.bool)[:, None, None, :]  # (B,1,1,Lk)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(self.attn_dropout(attn_weights), v)   # (B,H,Lq,hd)
        context = context.transpose(1, 2).contiguous().view(B, Lq, self.d_model)

        out = self.proj_dropout(self.W_o(context))
        if squeeze_out:
            out = out.squeeze(1)
        return out, attn_weights


def attention_entropy(
    attn_weights: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    注意力分布的平均熵（nats），用于诊断注意力是否退化。

    Lk = 1 时熵恒为 0（退化）；分布越均匀熵越大，上界 log(Lk)。
    """
    p = attn_weights.clamp_min(1e-12)
    ent = -(p * p.log()).sum(dim=-1)        # (B, H, Lq)
    if key_padding_mask is not None:
        valid = key_padding_mask.to(torch.bool).any(dim=-1)   # (B,)
        if valid.any():
            return ent[valid].mean()
    return ent.mean()


# ---------------------------------------------------------------------------
# 门控融合模块
# ---------------------------------------------------------------------------

class GatedFusion(nn.Module):
    """
    可学习门控融合：
        α = σ(MLP([F_geo ; F_text]))
        F_fused = α ⊙ F_geo + (1-α) ⊙ F_text

    语义约定（重要）
    ----------------
    传入的 F_geo 必须是**几何导出**向量、F_text 必须是**文本导出**向量，
    这样 α 才真正表示「几何权重」。注意双向跨注意力的输出是交叉的：
    geo→text 注意力的结果是文本信息的聚合，因此调用方需按模态归属传参，
    否则 gate_alpha 的可解释性会反向（详见 CrossModalFusion.forward）。

    逐通道门控
    ----------
    α 取 (B, D) 而非 (B, 1)：标量门控只给跨模态非加性交互留 1 个自由度，
    整个融合模块的表达力因此不超过 concat+MLP。逐通道门控把该自由度提到 D，
    使「不同特征维度分别偏向几何或文本」成为可能。
    可解释性分析改用 α 的通道均值。
    """

    def __init__(self, d_model: int, per_channel: bool = True, extra_dim: int = 1):
        super().__init__()
        self.per_channel = per_channel
        self.extra_dim = extra_dim
        gate_out = d_model if per_channel else 1
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2 + extra_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, gate_out),
            nn.Sigmoid(),
        )

    def forward(
        self,
        F_geo: torch.Tensor,                    # (B, D) 几何导出特征
        F_text: torch.Tensor,                   # (B, D) 文本导出特征
        extra: torch.Tensor | None = None,      # (B, extra_dim) 附加条件
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        返回
        ----
        F_fused : (B, D) 融合特征
        alpha   : (B, D) 或 (B, 1) 几何模态权重（1-alpha 为文本权重）

        extra 用于传入 text_complete 标志：约 20% 样本的位点段缺失，
        门控可据此对不完整文本自动降权。缺省按「完整」（全 1）处理。
        """
        feats = [F_geo, F_text]
        if self.extra_dim > 0:
            if extra is None:
                extra = F_geo.new_ones(F_geo.size(0), self.extra_dim)
            feats.append(extra.to(F_geo.dtype))
        alpha = self.gate_net(torch.cat(feats, dim=-1))     # (B, D) 或 (B, 1)
        F_fused = alpha * F_geo + (1.0 - alpha) * F_text
        return F_fused, alpha


# ---------------------------------------------------------------------------
# 主融合模块
# ---------------------------------------------------------------------------

class CrossModalFusion(nn.Module):
    """
    跨模态注意力融合模块。

    流程（fusion_type="xattn"）：
        1. 投影对齐            → geo_p, text_p (D_f)
        2. token 级双向跨注意力 → geo_ctx (几何 query 文本 token)
                                text_ctx (文本 query 几何 token)
        3. FiLM 乘性交互       → 文本调制几何，交互自由度 O(D)
        4. 逐通道门控           → F_fused
        5. FFN 残差精炼        → F_final

    参数
    ----
    geo_dim     : 几何特征输入维度
    text_dim    : 文本特征输入维度
    fused_dim   : 融合后输出维度 D_f
    num_heads   : 注意力头数
    dropout     : Dropout 概率
    fusion_type : "xattn"（默认）| "concat"（Concat-MLP 消融对照）
    use_gate    : 是否使用门控（False 则等权平均，w/o gate 消融）
    use_film    : 是否启用 FiLM 乘性交互

    关于表达力
    ----------
    仅「线性混合 + 标量门控」时，跨模态非加性交互只有 1 个自由度，
    整体表达力不超过 concat+MLP（后者首层 W1·g + W2·t 已覆盖任意线性混合）。
    因此这里同时引入两项：逐通道门控（O(D) 自由度）与 FiLM 调制
    γ(t)⊙g + β(t)（同为 O(D)），使融合具备真正的乘性交互能力。
    """

    def __init__(
        self,
        geo_dim: int = 256,
        text_dim: int = 256,
        fused_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        fusion_type: str = "xattn",
        use_gate: bool = True,
        use_film: bool = True,
        align_dim: int = 128,
    ):
        super().__init__()
        self.fused_dim = fused_dim
        self.fusion_type = fusion_type
        self.use_gate = use_gate
        self.use_film = use_film

        # 投影对齐
        self.geo_proj = nn.Sequential(
            nn.Linear(geo_dim, fused_dim),
            nn.LayerNorm(fused_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, fused_dim),
            nn.LayerNorm(fused_dim),
        )

        if fusion_type == "concat":
            # Concat-MLP 对照：数学上已覆盖「任意线性混合 + MLP」
            self.concat_mlp = nn.Sequential(
                nn.Linear(fused_dim * 2, fused_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fused_dim * 2, fused_dim),
            )
        else:
            # 双向跨模态注意力
            self.geo_to_text_attn = MultiHeadCrossAttention(fused_dim, num_heads, dropout)
            self.text_to_geo_attn = MultiHeadCrossAttention(fused_dim, num_heads, dropout)

            # 各支路注意力后残差归一化（标准 cross-attention block 结构）
            self.geo_norm = nn.LayerNorm(fused_dim)
            self.text_norm = nn.LayerNorm(fused_dim)

            if use_film:
                # 输出 γ 与 β；零初始化末层 ⇒ 初始 γ=1, β=0，即恒等调制
                self.film = nn.Sequential(
                    nn.Linear(fused_dim, fused_dim),
                    nn.SiLU(),
                    nn.Linear(fused_dim, fused_dim * 2),
                )
                nn.init.zeros_(self.film[-1].weight)
                nn.init.zeros_(self.film[-1].bias)

            if use_gate:
                self.gated_fusion = GatedFusion(fused_dim, per_channel=True)

        # FFN 精炼
        self.ffn = nn.Sequential(
            nn.Linear(fused_dim, fused_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim * 2, fused_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(fused_dim)

        # 对比对齐专用投影头（CLIP 式）
        #   直接在喂给融合的 geo_proj / text_proj 上做 NT-Xent 会推动
        #   I(g; t) 最大化，即两模态趋于冗余——这与融合需要「互补」相矛盾。
        #   改为在独立低维头上对齐，融合路径得以保留模态特有信息。
        self.geo_align_head = nn.Linear(fused_dim, align_dim)
        self.text_align_head = nn.Linear(fused_dim, align_dim)

    def forward(
        self,
        F_geo: torch.Tensor,                        # (B, geo_dim)
        F_text: torch.Tensor,                       # (B, text_dim)
        geo_tokens: torch.Tensor | None = None,     # (B, K, fused_dim)
        text_tokens: torch.Tensor | None = None,    # (B, L, text_dim)
        text_mask: torch.Tensor | None = None,      # (B, L)
        text_complete: torch.Tensor | None = None,  # (B, 1)
        aligned_graph_queries: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        输入
        ----
        F_geo / F_text : 图级 / 句级特征向量
        geo_tokens     : 几何 token 序列（tag 池化 + 注意力池化，K≈4）
        text_tokens    : 文本 token 序列（MatBERT token 级投影）
        text_mask      : 文本 padding 掩码（1 为有效）

        提供 token 序列时跨注意力在真实序列上竞争；缺省时退回单向量，
        此时注意力退化为线性映射（见 MultiHeadCrossAttention 文档）。

        输出
        ----
        dict 包含 fused / geo_proj / text_proj / gate_alpha /
                  attn_entropy_geo / attn_entropy_text
        """
        # 对齐后的图级查询已经在共享空间里，不再过随机的 geo_proj / text_proj。
        # token 级 key/value 仍走原来的投影。
        if aligned_graph_queries:
            geo_p = F_geo
            text_p = F_text
        else:
            geo_p = self.geo_proj(F_geo)
            text_p = self.text_proj(F_text)

        zero = torch.zeros((), device=geo_p.device, dtype=geo_p.dtype)

        if self.fusion_type == "concat":
            F_fused = self.concat_mlp(torch.cat([geo_p, text_p], dim=-1))
            alpha = torch.full_like(geo_p, 0.5)
            ent_geo = ent_text = zero
        else:
            # K/V 序列：有 token 用 token，否则退回单向量
            # 两侧 K/V 都过各自投影，与 query 保持同一表示空间
            text_kv = self.text_proj(text_tokens) if text_tokens is not None else text_p
            kv_mask = text_mask if text_tokens is not None else None
            geo_kv = self.geo_proj(geo_tokens) if geo_tokens is not None else geo_p

            # 几何 query 文本 token：注意力输出是文本信息的聚合，
            # 叠加本支路残差后 geo_ctx 才是「吸收文本后的几何表示」，
            # 门控 α 也才真正具有「几何权重」语义。
            geo_att, w_geo = self.geo_to_text_attn(
                query=geo_p, key=text_kv, value=text_kv, key_padding_mask=kv_mask
            )
            geo_ctx = self.geo_norm(geo_p + geo_att)

            text_att, w_text = self.text_to_geo_attn(
                query=text_p, key=geo_kv, value=geo_kv
            )
            text_ctx = self.text_norm(text_p + text_att)

            ent_geo = attention_entropy(w_geo, kv_mask)
            ent_text = attention_entropy(w_text)

            # FiLM：文本调制几何（乘性交互，O(D) 自由度）
            if self.use_film:
                gamma, beta = self.film(text_ctx).chunk(2, dim=-1)
                geo_ctx = (1.0 + gamma) * geo_ctx + beta

            if self.use_gate:
                F_fused, alpha = self.gated_fusion(geo_ctx, text_ctx, extra=text_complete)
            else:
                F_fused = 0.5 * (geo_ctx + text_ctx)
                alpha = torch.full_like(geo_ctx, 0.5)

        F_final = self.ffn_norm(F_fused + self.ffn(F_fused))

        return {
            "fused": F_final,
            "geo_proj": geo_p,
            "text_proj": text_p,
            # 对比损失使用独立投影头，避免对齐压力直接作用于融合输入
            "geo_align": self.geo_align_head(geo_p),
            "text_align": self.text_align_head(text_p),
            "gate_alpha": alpha,
            "attn_entropy_geo": ent_geo,
            "attn_entropy_text": ent_text,
        }
