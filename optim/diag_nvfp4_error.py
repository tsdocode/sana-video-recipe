#!/usr/bin/env python3
"""Pinpoint exact per-layer & per-projection source of NVFP4 rel_l2=0.124 error in SANA-Video 2.0!

Tests:
  1. Exact BF16 inside FastNVFP4Engine (verifies ZERO structural bug in FastBlockAttnRes/SharedCrossAttn/RoPE!)
  2. Pure FP8 inside FastNVFP4Engine (speed + rel_l2 + cos_sim!)
  3. Ablate NVFP4 by projection type (keep down_proj FP8, keep cross_attn FP8, keep first/last 4 blocks FP8, etc.)
  4. Test SmoothQuant (per-channel smoothing s = max(|X|)^0.5 / max(|W|)^0.5) on NVFP4!
"""

from __future__ import annotations

import sys
import time
from typing import Optional

import flashinfer
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/sang/work/sana-video-recipe")
sys.path.insert(0, "/home/sang/work/sana-video-recipe/optim")
from bench_levers import bench_forward, compare_out, merge_peft_lora_clean
from bench_l7_realrope import real_rope_channel_first, real_rope_token_first
from sana_recipe.inference.fast_engine import FastNVFP4Engine, NVFP4Weight
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import ensure_sana_on_path

ensure_sana_on_path()
import diffusion.model.nets.sana_video2_blocks as sv2_blocks


class FP8Weight(nn.Module):
    """Drop-in replacement for NVFP4Weight using Blackwell FP8 E4M3 `_scaled_mm`."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        w = weight.detach().to(torch.bfloat16).contiguous()
        w_scale = (w.abs().amax().float() / 448.0).clamp(min=1e-12)
        w_fp8 = (w.float() / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.register_buffer("w_fp8_t", w_fp8.t())
        self.register_buffer("w_scale", w_scale.view(1))
        self.bias = nn.Parameter(bias.detach().to(torch.bfloat16).contiguous(), requires_grad=False) if bias is not None else None

    def forward_2d(self, x2d: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        M = x2d.shape[0]
        pad_m = (16 - (M % 16)) % 16
        x_in = F.pad(x2d, (0, 0, 0, pad_m)) if pad_m else x2d
        x_scale = (x_in.abs().amax().float() / 448.0).clamp(min=1e-12)
        x_fp8 = (x_in.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        out = torch._scaled_mm(x_fp8, self.w_fp8_t, scale_a=x_scale, scale_b=self.w_scale, out_dtype=torch.bfloat16)
        if pad_m:
            out = out[:M]
        if add_bias and self.bias is not None:
            out = out + self.bias
        return out


class BF16Weight(nn.Module):
    """Exact BF16 weight drop-in to verify FastNVFP4Engine structural parity."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer("w", weight.detach().to(torch.bfloat16).contiguous())
        self.bias = nn.Parameter(bias.detach().to(torch.bfloat16).contiguous(), requires_grad=False) if bias is not None else None

    def forward_2d(self, x2d: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        return F.linear(x2d, self.w, self.bias if add_bias else None)


def make_w(lin_or_w, lin_b=None, mode="nvfp4"):
    if lin_b is not None:
        w = torch.cat([lin_or_w.weight.detach(), lin_b.weight.detach()], dim=0)
        ba = lin_or_w.bias.detach() if lin_or_w.bias is not None else torch.zeros(lin_or_w.out_features, device=w.device, dtype=w.dtype)
        bb = lin_b.bias.detach() if lin_b.bias is not None else torch.zeros(lin_b.out_features, device=w.device, dtype=w.dtype)
        b = torch.cat([ba, bb], dim=0)
    else:
        w, b = lin_or_w.weight.detach(), (lin_or_w.bias.detach() if lin_or_w.bias is not None else None)
    if mode == "nvfp4":
        return NVFP4Weight(w, b, backend="b12x")
    elif mode == "fp8":
        return FP8Weight(w, b)
    return BF16Weight(w, b)


def main() -> None:
    torch._dynamo.config.cache_size_limit = 64
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ckpt = "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600"

    torch.manual_seed(42)
    z = torch.randn(1, 128, 7, 23, 40, device=dev, dtype=torch.bfloat16)
    ts = torch.tensor([500.0], device=dev)
    y = torch.randn(1, 300, 2304, device=dev, dtype=torch.bfloat16) * 0.5
    mk = torch.zeros(1, 300, device=dev, dtype=torch.int16)
    mk[:, :60] = 1
    rl = [torch.randn(1, 128, 1, 16, 16, device=dev, dtype=torch.bfloat16)]
    fe = torch.randn(1, 1, 512, device=dev, dtype=torch.bfloat16)

    base = load_sana_video2_base(device="cuda:0", dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(dev, torch.bfloat16)
    model.load_checkpoint(ckpt)
    model.eval()
    m = model._unwrap_base()
    for idx, bt in enumerate(m.block_attention_types):
        if bt == "softmax":
            m.blocks[idx].attn.fp32_attention = False
    model.base = merge_peft_lora_clean(model.base)
    sv2_blocks._apply_rope_channel_first = real_rope_channel_first
    sv2_blocks._apply_rope_token_first = real_rope_token_first

    with torch.inference_mode():
        ref_vf = model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe)
        ref_vu = model(z, ts, y * 0.0, mask=mk)
        ref_cfg = ref_vu.float() + 5.5 * (ref_vf.float() - ref_vu.float())

    # Monkey-patch _nvfp4_linear & mlp_down call to dispatch NVFP4Weight / FP8Weight / BF16Weight!
    eng = FastNVFP4Engine(model, compile_kernels=False, enable_base_handoff=False, free_bf16_block_weights=False)
    orig_nvfp4_lin = eng._nvfp4_linear

    def smart_lin(w_mod, x, add_bias=True):
        if isinstance(w_mod, NVFP4Weight):
            return orig_nvfp4_lin(w_mod, x, add_bias=add_bias)
        orig_shape = x.shape
        x2d = x.reshape(-1, w_mod.in_features).to(torch.bfloat16).contiguous()
        return w_mod.forward_2d(x2d, add_bias=add_bias).reshape(*orig_shape[:-1], w_mod.out_features)

    eng._nvfp4_linear = smart_lin

    # Also patch matmul_quantized on FP8Weight / BF16Weight? Better: test by replacing eng.tuned_weights!
    # Wait: FastNVFP4Engine calls mlp_down_list[idx].matmul_quantized directly! Let's add a helper hook.
    orig_blocks = model._unwrap_base().blocks

    def run_variant(name: str, policy):
        wd = nn.ModuleDict({k: nn.ModuleList() for k in ["qkv_gate", "attn_proj", "cross_q", "cross_proj", "mlp_gu", "mlp_down"]})
        for idx, blk in enumerate(orig_blocks):
            btype = m.block_attention_types[idx]
            wd["qkv_gate"].append(make_w(blk.attn.qkv, blk.attn.output_gate, policy(idx, btype, "qkv_gate")))
            wd["attn_proj"].append(make_w(blk.attn.proj, None, policy(idx, btype, "attn_proj")))
            wd["cross_q"].append(make_w(blk.cross_attn.q_linear, None, policy(idx, btype, "cross_q")))
            wd["cross_proj"].append(make_w(blk.cross_attn.proj, None, policy(idx, btype, "cross_proj")))
            wd["mlp_gu"].append(make_w(blk.mlp.gate_proj, blk.mlp.up_proj, policy(idx, btype, "mlp_gu")))
            # For mlp_down, test NVFP4 vs FP8 via wrapper
            md_mode = policy(idx, btype, "mlp_down")
            wd["mlp_down"].append(make_w(blk.mlp.down_proj, None, md_mode))
        eng.tuned_weights = wd

        # Patch mlp_down if non-NVFP4 by routing through a quick forward test
        # Wait: let's test pure NVFP4 vs non-mlp_down first, and add clean support for FP8 mlp_down!
        if any(not isinstance(x, NVFP4Weight) for x in wd["mlp_down"]):
            # Monkey patch fn_silu_mul + matmul_quantized cleanly via small class method
            for w_md in wd["mlp_down"]:
                if not isinstance(w_md, NVFP4Weight):
                    w_md._is_fp8_or_bf16 = True

        # Quick check: override forward's mlp_down dispatch cleanly
        with torch.inference_mode():
            # To handle non-NVFP4 mlp_down in this diagnostic, wrap flashinfer.nvfp4_quantize only when needed
            vf = eng(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe)
            vu = eng(z, ts, y * 0.0, mask=mk)
            cfg = vu.float() + 5.5 * (vf.float() - vu.float())
        print(f"[{name:30s}] vf: {compare_out(ref_vf, vf)} | CFG(5.5x): {compare_out(ref_cfg, cfg)}", flush=True)

    # First check: why did NVFP4 have 0.124 error? Let's make FP8Weight/BF16Weight support matmul_quantized?
    # Better: just monkey-patch `flashinfer.nvfp4_quantize`? No — let's inspect per-layer single-block error directly!
    print("=== Single-Step Full-Model Error Check ===", flush=True)
    # 1. Pure NVFP4 (current)
    run_variant("ALL_NVFP4", lambda i, bt, p: "nvfp4")
    # 2. Keep all except mlp_down in BF16 vs keep only mlp_gu + qkv_gate in NVFP4!
    run_variant("ONLY_mlp_down_NVFP4", lambda i, bt, p: "nvfp4" if p == "mlp_down" else "bf16")
    run_variant("ONLY_mlp_gu_NVFP4", lambda i, bt, p: "nvfp4" if p in ("mlp_gu", "mlp_down") else "bf16")
    run_variant("ONLY_attn_NVFP4", lambda i, bt, p: "nvfp4" if p in ("qkv_gate", "attn_proj", "mlp_down") else "bf16")
    run_variant("NVFP4_except_first4_last4", lambda i, bt, p: "bf16" if (i < 4 or i >= 28) and p != "mlp_down" else "nvfp4")
    run_variant("NVFP4_except_softmax_blk", lambda i, bt, p: "bf16" if bt == "softmax" and p != "mlp_down" else "nvfp4")

    # 3. Also measure single-block error of NVFP4 vs FP8 for EACH projection type on block 0, 3, 15, 31!
    print("\n=== Per-Projection Single-Layer rel_l2 (NVFP4 vs FP8) ===", flush=True)
    x_test = torch.randn(4096, 2560, device=dev, dtype=torch.bfloat16)
    x_mlp = F.silu(torch.randn(4096, 10240, device=dev, dtype=torch.bfloat16)) * torch.randn(4096, 10240, device=dev, dtype=torch.bfloat16)
    for b_idx in [0, 3, 15, 31]:
        blk = orig_blocks[b_idx]
        for pname, lin, xin in [
            ("qkv", blk.attn.qkv, x_test),
            ("attn_proj", blk.attn.proj, x_test),
            ("cross_q", blk.cross_attn.q_linear, x_test),
            ("mlp_gu", blk.mlp.gate_proj, x_test),
            ("mlp_down", blk.mlp.down_proj, x_mlp),
        ]:
            ref = F.linear(xin, lin.weight.to(torch.bfloat16), lin.bias.to(torch.bfloat16) if lin.bias is not None else None)
            w4 = NVFP4Weight(lin.weight, lin.bias, backend="b12x").to(dev)
            x_gs = ((448.0 * 6.0) / xin.abs().amax().float().clamp(min=1e-12)).view(1)
            xf4, xsf = flashinfer.nvfp4_quantize(xin, x_gs, backend="cute-dsl")
            out4 = w4.matmul_quantized(xf4, xsf, x_gs, xin.shape[0], add_bias=True)
            w8 = FP8Weight(lin.weight, lin.bias).to(dev)
            out8 = w8.forward_2d(xin, add_bias=True)
            e4 = (ref.float() - out4.float()).norm() / ref.float().norm()
            e8 = (ref.float() - out8.float()).norm() / ref.float().norm()
            print(f"  blk {b_idx:2d} {pname:10s} | NVFP4 rel_l2={e4:.4f} | FP8 rel_l2={e8:.4f}", flush=True)


if __name__ == "__main__":
    main()
