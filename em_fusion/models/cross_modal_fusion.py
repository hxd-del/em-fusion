
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadCrossAttention(nn.Module):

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
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.W_q(query), Lq)
        k = split_heads(self.W_k(key), Lk)
        v = split_heads(self.W_v(value), Lk)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if key_padding_mask is not None:
            mask = key_padding_mask.to(torch.bool)[:, None, None, :]
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(self.attn_dropout(attn_weights), v)
        context = context.transpose(1, 2).contiguous().view(B, Lq, self.d_model)

        out = self.proj_dropout(self.W_o(context))
        if squeeze_out:
            out = out.squeeze(1)
        return out, attn_weights


def attention_entropy(
    attn_weights: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    p = attn_weights.clamp_min(1e-12)
    ent = -(p * p.log()).sum(dim=-1)
    if key_padding_mask is not None:
        valid = key_padding_mask.to(torch.bool).any(dim=-1)
        if valid.any():
            return ent[valid].mean()
    return ent.mean()


class GatedFusion(nn.Module):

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
        F_geo: torch.Tensor,
        F_text: torch.Tensor,
        extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats = [F_geo, F_text]
        if self.extra_dim > 0:
            if extra is None:
                extra = F_geo.new_ones(F_geo.size(0), self.extra_dim)
            feats.append(extra.to(F_geo.dtype))
        alpha = self.gate_net(torch.cat(feats, dim=-1))
        F_fused = alpha * F_geo + (1.0 - alpha) * F_text
        return F_fused, alpha


class CrossModalFusion(nn.Module):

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

        self.geo_proj = nn.Sequential(
            nn.Linear(geo_dim, fused_dim),
            nn.LayerNorm(fused_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, fused_dim),
            nn.LayerNorm(fused_dim),
        )

        if fusion_type == "concat":
            self.concat_mlp = nn.Sequential(
                nn.Linear(fused_dim * 2, fused_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fused_dim * 2, fused_dim),
            )
        else:
            self.geo_to_text_attn = MultiHeadCrossAttention(fused_dim, num_heads, dropout)
            self.text_to_geo_attn = MultiHeadCrossAttention(fused_dim, num_heads, dropout)

            self.geo_norm = nn.LayerNorm(fused_dim)
            self.text_norm = nn.LayerNorm(fused_dim)

            if use_film:
                self.film = nn.Sequential(
                    nn.Linear(fused_dim, fused_dim),
                    nn.SiLU(),
                    nn.Linear(fused_dim, fused_dim * 2),
                )
                nn.init.zeros_(self.film[-1].weight)
                nn.init.zeros_(self.film[-1].bias)

            if use_gate:
                self.gated_fusion = GatedFusion(fused_dim, per_channel=True)

        self.ffn = nn.Sequential(
            nn.Linear(fused_dim, fused_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim * 2, fused_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(fused_dim)

        self.geo_align_head = nn.Linear(fused_dim, align_dim)
        self.text_align_head = nn.Linear(fused_dim, align_dim)

    def forward(
        self,
        F_geo: torch.Tensor,
        F_text: torch.Tensor,
        geo_tokens: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        text_complete: torch.Tensor | None = None,
        aligned_graph_queries: bool = False,
    ) -> dict[str, torch.Tensor]:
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
            text_kv = self.text_proj(text_tokens) if text_tokens is not None else text_p
            kv_mask = text_mask if text_tokens is not None else None
            geo_kv = self.geo_proj(geo_tokens) if geo_tokens is not None else geo_p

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
            "geo_align": self.geo_align_head(geo_p),
            "text_align": self.text_align_head(text_p),
            "gate_alpha": alpha,
            "attn_entropy_geo": ent_geo,
            "attn_entropy_text": ent_text,
        }
