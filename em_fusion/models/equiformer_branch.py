"""
equiformer_branch.py
--------------------
EquiformerV2 几何编码分支（基于 fairchem-core v1.10 API）。

功能：
1. 使用 fairchem-core 官方 EquiformerV2Backbone 加载预训练权重
2. 接收 fairchem 格式的 PyG 批次图（pos, atomic_numbers, natoms, cell, batch）
3. 通过 EquiformerV2 Backbone 进行 SE(3)-等变消息传递
4. 提取最终层的 l=0 不变标量特征，做图级聚合
5. 输出固定维度的几何特征向量

依赖：
    pip install fairchem-core==1.10
    pip install torch-geometric e3nn==0.4.4
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool


# 与 checkpoints/eq2_31M_ec4_allmd.pt 的 model_attributes 相同，只用于不加载权重时建结构。
_SCRATCH_EQ_CONFIG = {
    "use_pbc": True,
    "regress_forces": False,
    "otf_graph": True,
    "max_neighbors": 20,
    "max_radius": 12.0,
    "max_num_elements": 90,
    "num_layers": 8,
    "sphere_channels": 128,
    "attn_hidden_channels": 64,
    "num_heads": 8,
    "attn_alpha_channels": 64,
    "attn_value_channels": 16,
    "ffn_hidden_channels": 128,
    "norm_type": "layer_norm_sh",
    "lmax_list": [4],
    "mmax_list": [2],
    "grid_resolution": 18,
    "num_sphere_samples": 128,
    "edge_channels": 128,
    "use_atom_edge_embedding": True,
    "distance_function": "gaussian",
    "num_distance_basis": 512,
    "attn_activation": "silu",
    "use_s2_act_attn": False,
    "ffn_activation": "silu",
    "use_gate_act": False,
    "use_grid_mlp": True,
    "alpha_drop": 0.1,
    "drop_path_rate": 0.1,
    "proj_drop": 0.0,
    "weight_init": "uniform",
    "avg_num_nodes": 77.81317,
}


class EquiformerBranch(nn.Module):
    """
    EquiformerV2 几何编码分支（基于 fairchem-core API + 预训练权重）。

    参数
    ----
    checkpoint_path : 预训练权重文件路径（eq2_31M_ec4_allmd.pt）
    output_dim      : 输出投影维度（对应 D_f，默认 256）
    freeze_backbone : 是否冻结 backbone；"partial" 表示只解冻最后若干 block
    pool_mode       : "multi" = tag 感知 + 注意力多路池化；"mean" = 原始全原子均值
    max_degree      : 纳入的最高球谐阶（取各阶通道范数，旋转不变）；0 表示只用 l=0
    num_unfrozen_blocks : freeze_backbone="partial" 时解冻的末端 block 数
    freeze_energy_block: True 时冻结 energy_block（默认，保持 S2EF 锚点）
    train_invariant_readout: False 时冻结不变池化读出（能量只走 energy_block）
    """

    def __init__(
        self,
        checkpoint_path: str | None,
        output_dim: int = 256,
        freeze_backbone: bool | str = True,
        pool_mode: str = "multi",
        max_degree: int = 2,
        num_unfrozen_blocks: int = 2,
        freeze_energy_block: bool = True,
        train_invariant_readout: bool = True,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.pool_mode = pool_mode
        self.max_degree = max_degree

        # ── 1. 结构来自 checkpoint；load_pretrained=False 时不读权重 ──
        self._energy_block_state = {}
        if checkpoint_path:
            print(f"[EquiformerBranch] 加载 checkpoint: {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model_cfg = ckpt["config"]["model_attributes"]
            state_dict = ckpt["state_dict"]
            ds_cfg = ckpt["config"].get("dataset", {})
            if ds_cfg.get("normalize_labels", False):
                self.target_mean = float(ds_cfg.get("target_mean") or 0.0)
                self.target_std = float(ds_cfg.get("target_std") or 1.0)
            else:
                self.target_mean, self.target_std = 0.0, 1.0
        else:
            print("[EquiformerBranch] 不加载权重，按 31M 结构随机初始化")
            model_cfg = _SCRATCH_EQ_CONFIG
            state_dict = None
            self.target_mean, self.target_std = 0.0, 1.0
        print(f"[EquiformerBranch] 结构: num_layers={model_cfg['num_layers']}, "
              f"sphere_channels={model_cfg['sphere_channels']}, "
              f"lmax_list={model_cfg['lmax_list']}")
        print(f"[EquiformerBranch] 标签归一化: mean={self.target_mean:.4f}, std={self.target_std:.4f}")

        # ── 2. 构建 EquiformerV2Backbone ─────────────────────────
        from fairchem.core.models.equiformer_v2.equiformer_v2 import (
            EquiformerV2Backbone,
        )
        self.backbone = EquiformerV2Backbone(
            use_pbc=model_cfg.get("use_pbc", True),
            regress_forces=model_cfg.get("regress_forces", False),
            otf_graph=model_cfg.get("otf_graph", True),
            max_neighbors=model_cfg.get("max_neighbors", 20),
            max_radius=model_cfg.get("max_radius", 12.0),
            max_num_elements=model_cfg.get("max_num_elements", 90),
            num_layers=model_cfg.get("num_layers", 8),
            sphere_channels=model_cfg.get("sphere_channels", 128),
            attn_hidden_channels=model_cfg.get("attn_hidden_channels", 64),
            num_heads=model_cfg.get("num_heads", 8),
            attn_alpha_channels=model_cfg.get("attn_alpha_channels", 64),
            attn_value_channels=model_cfg.get("attn_value_channels", 16),
            ffn_hidden_channels=model_cfg.get("ffn_hidden_channels", 128),
            norm_type=model_cfg.get("norm_type", "layer_norm_sh"),
            lmax_list=model_cfg.get("lmax_list", [4]),
            mmax_list=model_cfg.get("mmax_list", [2]),
            grid_resolution=model_cfg.get("grid_resolution", 18),
            num_sphere_samples=model_cfg.get("num_sphere_samples", 128),
            edge_channels=model_cfg.get("edge_channels", 128),
            use_atom_edge_embedding=model_cfg.get("use_atom_edge_embedding", True),
            distance_function=model_cfg.get("distance_function", "gaussian"),
            num_distance_basis=model_cfg.get("num_distance_basis", 512),
            attn_activation=model_cfg.get("attn_activation", "silu"),
            use_s2_act_attn=model_cfg.get("use_s2_act_attn", False),
            ffn_activation=model_cfg.get("ffn_activation", "silu"),
            use_gate_act=model_cfg.get("use_gate_act", False),
            use_grid_mlp=model_cfg.get("use_grid_mlp", True),
            alpha_drop=model_cfg.get("alpha_drop", 0.1),
            drop_path_rate=model_cfg.get("drop_path_rate", 0.1),
            proj_drop=model_cfg.get("proj_drop", 0.0),
            weight_init=model_cfg.get("weight_init", "uniform"),
        )

        # ── 3. 加载权重（处理 DataParallel 前缀 + 分离 backbone/head 键）───
        new_sd = {}
        for key, value in (state_dict or {}).items():
            # 移除 DataParallel 包装前缀 "module.module." → ""
            new_key = key.replace("module.module.", "")
            # 分离 energy_block（不在 backbone 中；本 checkpoint 无 energy_lin_ref）
            if "energy_block" in new_key:
                self._energy_block_state[new_key] = value
                continue
            # 跳过 force_block（不需要）
            if "force_block" in new_key:
                continue
            new_sd[new_key] = value

        if new_sd:
            missing, unexpected = self.backbone.load_state_dict(new_sd, strict=False)
            if missing:
                print(f"[EquiformerBranch] ⚠️ 缺失 {len(missing)} 个键（head 相关，预期行为）")
            if unexpected:
                print(f"[EquiformerBranch] ⚠️ 多余 {len(unexpected)} 个键")
        else:
            print("[EquiformerBranch] backbone 保持随机初始化")

        # ── 4. 冻结 backbone ─────────────────────────────────────
        self._apply_freeze(freeze_backbone, num_unfrozen_blocks)

        # backbone 输出的标量特征维度 = sphere_channels
        self.hidden_dim = model_cfg["sphere_channels"]  # 128

        # ── 5. 加载 checkpoint 的 energy_block（原版能量预测头）───
        self.freeze_energy_block = bool(freeze_energy_block)
        self._has_energy_block = len(self._energy_block_state) > 0
        if self._has_energy_block:
            from fairchem.core.models.equiformer_v2.transformer_block import (
                FeedForwardNetwork,
            )
            self.energy_block = FeedForwardNetwork(
                sphere_channels=model_cfg.get("sphere_channels", 128),
                hidden_channels=model_cfg.get("ffn_hidden_channels", 128),
                output_channels=1,
                lmax_list=model_cfg.get("lmax_list", [4]),
                mmax_list=model_cfg.get("mmax_list", [2]),
                SO3_grid=self.backbone.SO3_grid,
                activation=model_cfg.get("ffn_activation", "silu"),
                use_gate_act=model_cfg.get("use_gate_act", False),
                use_grid_mlp=model_cfg.get("use_grid_mlp", True),
                use_sep_s2_act=model_cfg.get("use_sep_s2_act", True),
            )
            # 加载 energy_block 权重（去掉 "energy_block." 前缀）
            energy_sd = {}
            for k, v in self._energy_block_state.items():
                clean_key = k.replace("energy_block.", "", 1)
                energy_sd[clean_key] = v
            missing_eb, unexpected_eb = self.energy_block.load_state_dict(energy_sd, strict=True)
            if missing_eb:
                print(f"[EquiformerBranch] ⚠️ energy_block 缺失键: {missing_eb}")
            if self.freeze_energy_block:
                for p in self.energy_block.parameters():
                    p.requires_grad = False
                print("[EquiformerBranch] ✅ 加载 energy_block 预训练权重（冻结）")
            else:
                print("[EquiformerBranch] ✅ 加载 energy_block 预训练权重（可训练）")
        elif not self.freeze_energy_block and checkpoint_path:
            print("[EquiformerBranch] ⚠️ checkpoint 无 energy_block，无法解冻")

        # 保存 avg_num_nodes（checkpoint 里为 None 时回退 fairchem 默认值 77.81317）
        self.avg_num_nodes = model_cfg.get("avg_num_nodes") or 77.81317

        # ── 6. 读出层 ────────────────────────────────────────────
        # 每个节点的不变特征 = l=0 标量 ⊕ 各 l>0 分量的通道范数
        #   ‖h_i^{(l)}‖_c = sqrt(Σ_m h[i, l²+m, c]²) 对旋转不变，
        #   因此可安全拼接而不破坏等变性，同时补回仅取 l=0 丢失的角度信息。
        self.node_feat_dim = self.hidden_dim * (1 + max(0, max_degree))

        if pool_mode == "multi":
            # 4 路池化各自成为一个 token：吸附质 / 表面 / 体相 / 注意力
            #   全原子均值会把吸附位点信号稀释到 n_ads/N ≈ 3-6%（N≈86），
            #   tag 分段池化让吸附质特征以独立通道进入融合。
            self.num_geo_tokens = 4
            self.attn_score = nn.Linear(self.node_feat_dim, 1)
        else:
            self.num_geo_tokens = 1
            self.attn_score = None

        # 每个 token 独立投影到 D_f（供 Stage 2 的 token 级跨注意力使用）
        self.token_proj = nn.Sequential(
            nn.Linear(self.node_feat_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )
        # 图级单向量：拼接所有 token 后投影
        self.output_proj = nn.Sequential(
            nn.Linear(self.node_feat_dim * self.num_geo_tokens, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )
        # 几何能量只走 energy_block 时，不变读出不进损失，冻住以免 DDP 报缺梯度。
        self.train_invariant_readout = bool(train_invariant_readout)
        if not self.train_invariant_readout:
            for mod in (self.output_proj, self.token_proj, self.attn_score):
                if mod is None:
                    continue
                for p in mod.parameters():
                    p.requires_grad = False
            print("[EquiformerBranch] 不变读出已冻结（能量只走 energy_block）")

        param_count = sum(p.numel() for p in self.backbone.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"[EquiformerBranch] 初始化完成 | backbone {param_count:,} | "
            f"可训练 {trainable:,} | pool={pool_mode} "
            f"max_degree={max_degree} node_feat={self.node_feat_dim}"
        )

    # ------------------------------------------------------------------
    # 冻结策略
    # ------------------------------------------------------------------

    def _apply_freeze(self, freeze_backbone: bool | str, num_unfrozen_blocks: int):
        """
        freeze_backbone:
            True      -> 全冻结
            False     -> 全解冻
            "partial" -> 只解冻最后 num_unfrozen_blocks 个 Transformer block
                         （读出层修好后再放开，避免一开始就破坏预训练表示）
        """
        if freeze_backbone is False:
            print("[EquiformerBranch] Backbone 全部可训练")
            return

        for param in self.backbone.parameters():
            param.requires_grad = False

        if freeze_backbone == "partial":
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is None:
                print("[EquiformerBranch] ⚠️ 未找到 backbone.blocks，退化为全冻结")
                return
            n = min(num_unfrozen_blocks, len(blocks))
            for blk in list(blocks)[-n:]:
                for param in blk.parameters():
                    param.requires_grad = True
            # 末端归一化层与最后 block 同步解冻，否则梯度被固定的 norm 截断
            for attr in ("norm", "final_norm"):
                mod = getattr(self.backbone, attr, None)
                if mod is not None:
                    for param in mod.parameters():
                        param.requires_grad = True
            print(
                f"[EquiformerBranch] Backbone 部分解冻：最后 {n}/{len(blocks)} 个 block"
            )
        else:
            print("[EquiformerBranch] Backbone 参数已冻结")

    # ------------------------------------------------------------------
    # 读出辅助
    # ------------------------------------------------------------------

    def _node_invariants(self, node_embedding) -> torch.Tensor:
        """
        从 SO3_Embedding 提取逐节点旋转不变特征。

        embedding 形状 (N, num_coefficients, sphere_channels)，
        系数按球谐阶排布：l 的分量位于 [l², l²+2l+1)。
        """
        emb = node_embedding.embedding
        feats = [emb[:, 0, :]]                       # l=0 标量
        num_coeff = emb.size(1)
        for l in range(1, self.max_degree + 1):
            start, count = l * l, 2 * l + 1
            if start + count > num_coeff:
                break                                # checkpoint 的 lmax 不足
            feats.append(emb[:, start:start + count, :].norm(dim=1))
        return torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]

    @staticmethod
    def _graph_softmax(score: torch.Tensor, batch: torch.Tensor, num_graphs: int):
        """按图分组的数值稳定 softmax。

        bf16-mixed 下 .exp() 常被 AMP 升到 float32，而 scatter/index_add 的
        缓冲若按 score.dtype（bf16）创建会 dtype 冲突。一律跟 source 对齐。
        """
        max_per_graph = torch.full(
            (num_graphs,), float("-inf"), device=score.device, dtype=score.dtype
        )
        max_per_graph.scatter_reduce_(0, batch, score, reduce="amax", include_self=True)
        exp = (score - max_per_graph[batch]).exp()
        denom = torch.zeros(num_graphs, device=exp.device, dtype=exp.dtype)
        denom.index_add_(0, batch, exp)
        return (exp / denom[batch].clamp(min=1e-12)).to(dtype=score.dtype)

    def _pool_tokens(
        self,
        node_feat: torch.Tensor,     # (N, F)
        batch: torch.Tensor,         # (N,)
        tags: torch.Tensor | None,   # (N,)
        num_graphs: int,
    ) -> torch.Tensor:
        """返回 (B, K, F)：K 个图级 token。"""
        if self.pool_mode != "multi":
            return global_mean_pool(node_feat, batch).unsqueeze(1)

        tokens = []

        # tag 分段均值：2=吸附质, 1=表面, 0=体相；缺失段返回 0 向量
        if tags is None:
            tags = torch.ones_like(batch)
        feat_dtype = node_feat.dtype
        for seg in (2, 1, 0):
            mask = (tags == seg).to(dtype=feat_dtype).unsqueeze(-1)   # (N,1)
            weighted = node_feat * mask
            summed = torch.zeros(
                num_graphs, node_feat.size(1), device=node_feat.device, dtype=weighted.dtype
            )
            summed.index_add_(0, batch, weighted)
            count = torch.zeros(
                num_graphs, 1, device=node_feat.device, dtype=mask.dtype
            )
            count.index_add_(0, batch, mask)
            tokens.append((summed / count.clamp(min=1.0)).to(dtype=feat_dtype))

        # 注意力池化：让模型自行决定哪些原子重要
        weight = self._graph_softmax(
            self.attn_score(node_feat).squeeze(-1), batch, num_graphs
        ).unsqueeze(-1).to(dtype=feat_dtype)
        contrib = node_feat * weight
        attn_pooled = torch.zeros(
            num_graphs, node_feat.size(1), device=node_feat.device, dtype=contrib.dtype
        )
        attn_pooled.index_add_(0, batch, contrib)
        tokens.append(attn_pooled.to(dtype=feat_dtype))

        return torch.stack(tokens, dim=1)     # (B, K, F)

    def align_group_means(self, data) -> torch.Tensor:
        """无参数的四组图向量，形状 (B, 4, node_feat_dim)。

        顺序：吸附质、表面、体相、全体均值。不含注意力池化和 output_proj。
        """
        node_feat = self._node_invariants(self.backbone(data)["node_embedding"])
        batch = data.batch
        tags = getattr(data, "tags", None)
        if tags is None:
            tags = torch.ones_like(batch)
        num_graphs = len(data.natoms)
        feat_dtype = node_feat.dtype
        groups = []
        for seg in (2, 1, 0):
            mask = (tags == seg).to(dtype=feat_dtype).unsqueeze(-1)
            summed = torch.zeros(
                num_graphs, node_feat.size(1), device=node_feat.device, dtype=feat_dtype
            )
            summed.index_add_(0, batch, node_feat * mask)
            count = torch.zeros(num_graphs, 1, device=node_feat.device, dtype=feat_dtype)
            count.index_add_(0, batch, mask)
            groups.append(summed / count.clamp(min=1.0))
        total = torch.zeros(
            num_graphs, node_feat.size(1), device=node_feat.device, dtype=feat_dtype
        )
        total.index_add_(0, batch, node_feat)
        total_count = torch.zeros(num_graphs, 1, device=node_feat.device, dtype=feat_dtype)
        total_count.index_add_(0, batch, torch.ones_like(node_feat[:, :1]))
        groups.append(total / total_count.clamp(min=1.0))
        return torch.stack(groups, dim=1)

    def forward(self, data, return_tokens: bool = False):
        """
        输入
        ----
        data : fairchem 格式的 PyG Batch
            - data.pos            : (N, 3)  原子坐标
            - data.atomic_numbers : (N,)    原子序数
            - data.natoms         : (B,)    每张图的原子数
            - data.batch          : (N,)    图-样本映射索引
            - data.cell           : (B,3,3) 晶胞向量（PBC）

        return_tokens : 是否额外返回 (B, K, D_f) 的几何 token 序列
                        （供 token 级跨模态注意力使用）

        输出
        ----
        F_geo     : (B, output_dim) 图级几何特征向量（用于跨模态融合）
        E_base    : (B,) 基础能量预测（来自原版 energy_block；无 energy_block 时为 None）
        tokens    : (B, K, output_dim)，仅当 return_tokens=True
        """
        # 前向传播 backbone → 获取节点嵌入
        backbone_out = self.backbone(data)
        node_embedding = backbone_out["node_embedding"]  # SO3_Embedding 对象

        # ── 基础能量预测（原版 energy_block：per-atom sum → /avg_num_nodes → 反归一化到 raw eV）──
        E_base = None
        if self._has_energy_block:
            node_energy = self.energy_block(node_embedding)           # SO3_Embedding → (N, 1)
            node_energy = node_energy.embedding.narrow(1, 0, 1)       # 取 l=0 标量 (N, 1)
            E_base = torch.zeros(len(data.natoms), device=node_energy.device, dtype=node_energy.dtype)
            E_base.index_add_(0, data.batch, node_energy.view(-1))    # per-atom sum
            E_base = E_base / self.avg_num_nodes                       # sum → per-structure
            # 反归一化回原始 eV，与数据集标签 y_relaxed（raw eV）对齐
            E_base = E_base * self.target_std + self.target_mean

        # ── 融合特征：逐节点不变量 → 多路池化 → 投影 ──
        node_feat = self._node_invariants(node_embedding)          # (N, node_feat_dim)
        num_graphs = len(data.natoms)
        tokens_raw = self._pool_tokens(
            node_feat, data.batch, getattr(data, "tags", None), num_graphs
        )                                                          # (B, K, node_feat_dim)

        # 图级单向量：拼接所有池化结果后投影
        F_geo = self.output_proj(tokens_raw.flatten(1))            # (B, output_dim)

        if return_tokens:
            return F_geo, E_base, self.token_proj(tokens_raw)      # (B, K, output_dim)
        return F_geo, E_base
