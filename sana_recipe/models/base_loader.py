"""Loader for pretrained SANA-Video 2.0 5B 720p base transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

from sana_recipe.utils.paths import ensure_sana_on_path, resolve_paths


def load_sana_video2_base(
    ckpt_path: str | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    grad_checkpointing: bool = False,
    sana_repo: str | None = None,
) -> nn.Module:
    """Load SANA-Video 2.0 5B (24 GatedLinearAttention + 8 GatedSoftmaxAttention + AttnRes)."""
    ensure_sana_on_path(sana_repo)
    from diffusion.model.nets.sana_video2 import SanaVideo2_5B

    ckpt = ckpt_path or resolve_paths().base_ckpt
    model = SanaVideo2_5B(
        input_size=15,
        in_channels=128,
        caption_channels=2304,
        model_max_length=300,
        qk_norm=True,
        y_norm=True,
        y_norm_scale_factor=0.01,
        pred_sigma=False,
        ffn_type="SwiGLU",
        mlp_ratio=4.0,
        use_pe=True,
        pos_embed_type="wan_rope",
        linear_head_dim=128,
        softmax_head_dim=256,
        softmax_ratio=0.25,
        cross_norm=True,
        attn_res_block_size=8,
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[SanaBase] Loaded SanaVideo2_5B from {ckpt} | missing={missing} unexpected={unexpected}", flush=True)
    model.grad_checkpointing = grad_checkpointing
    # Official NVIDIA 720p requirement: keep attention softmax/linear accumulation in fp32
    for b in model.blocks:
        b.attn.fp32_attention = True
    return model.to(device=device, dtype=dtype)
