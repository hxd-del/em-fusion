"""从精简 checkpoint 重建 EM-Fusion 模型并载入权重（推理专用）。

关键设计：用 `load_pretrained=False` 构建模型，跳过 eq2_31M 骨架与 MatBERT
预训练权重的加载（它们都在 checkpoint 里），再 `strict=False` 载入，
`use_ebase=False` 下未被使用的 `geo_branch.energy_block.*` 键作为 unexpected 忽略。
MatBERT 的 tokenizer/config 用打包下发的本地目录（见 matbert_name 参数）。
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=r".*not compiled with flash attention.*")
warnings.filterwarnings(
    "ignore", message=r".*_register_pytree_node.*deprecated.*", category=FutureWarning
)

import torch

from em_fusion.models.em_fusion import EMFusionModel


def build_model_from_hparams(hp: dict, matbert_name: str) -> EMFusionModel:
    """从 checkpoint 的扁平 hyper_parameters（model.* 键）重建模型架构。"""
    m = lambda k, d=None: hp.get(f"model.{k}", d)  # noqa: E731
    return EMFusionModel(
        fused_dim=int(m("fused_dim", 256)),
        matbert_name=matbert_name,                       # 打包下发的 MatBERT 目录（tokenizer/config）
        num_attn_heads=int(m("num_attn_heads", 8)),
        dropout=float(m("dropout", 0.1)),
        eq_checkpoint=None,                              # 不读 eq2_31M 骨架
        freeze_equiformer=bool(m("freeze_equiformer", True)),
        use_text_branch=bool(m("use_text_branch", True)),
        text_only=bool(m("text_only", False)),
        ebase_calib=None,                                # e_shift/res_std 由 checkpoint 覆盖
        use_ebase=bool(m("use_ebase", True)),
        geo_pool_mode=m("geo_pool_mode", "multi"),
        geo_max_degree=int(m("geo_max_degree", 2)),
        num_unfrozen_blocks=int(m("num_unfrozen_blocks", 2)),
        fusion_type=m("fusion_type", "xattn"),
        use_gate=bool(m("use_gate", True)),
        use_film=bool(m("use_film", True)),
        use_token_fusion=bool(m("use_token_fusion", True)),
        align_dim=int(m("align_dim", 128)),
        use_residual_fusion=bool(m("use_residual_fusion", True)),
        text_dropout=float(m("text_dropout", 0.3)),
        freeze_energy_block=bool(m("freeze_energy_block", True)),
        use_invariant_head=bool(m("use_invariant_head", True)),
        load_pretrained=False,                           # 跳过 eq2/MatBERT 预训练权重
        align_checkpoint=None,
    )


def load_checkpoint(ckpt_path: str, device: torch.device, matbert_name: str) -> tuple[EMFusionModel, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {}) or {}
    state_dict = ckpt.get("state_dict", ckpt)

    model = build_model_from_hparams(hp, matbert_name)
    trained_sd = {k[len("model."):]: v for k, v in state_dict.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(trained_sd, strict=False)
    if missing:
        print(f"[em-fusion] ⚠️ 缺失键 {len(missing)}: {list(missing)[:5]}")
    if unexpected:
        print(f"[em-fusion] ℹ️ 忽略未使用键 {len(unexpected)}（含 energy_block 等）")

    model.to(device)
    model.eval()
    return model, hp
