#!/usr/bin/env python3
"""L7 Kernel Polish: Pure-Real RoPE (zero Inductor complex graph breaks!) + Full Block Compile (BF16 vs FP8)."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/sang/work/sana-video-recipe")
sys.path.insert(0, "/home/sang/work/sana-video-recipe/optim")
from bench_levers import FP8DynamicLinear, apply_fp8_to_blocks, bench_forward, compare_out, merge_peft_lora_clean
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import ensure_sana_on_path

ensure_sana_on_path()
import diffusion.model.nets.sana_video2_blocks as sv2_blocks


def real_rope_channel_first(hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Zero-complex-op Float32 RoPE for (B, heads, dim, tokens) -> 100% TorchInductor fusible!"""
    # freqs: complex [1, 1, tokens, dim//2] -> cos/sin [1, 1, dim//2, tokens]
    x = hidden_states.float()
    B, H, D, N = x.shape
    x_even = x[:, :, 0::2, :]
    x_odd = x[:, :, 1::2, :]
    cos = freqs.real.float().transpose(-1, -2)  # [1, 1, D//2, N]
    sin = freqs.imag.float().transpose(-1, -2)
    out = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=3).reshape(B, H, D, N)
    return out.to(hidden_states.dtype)


def real_rope_token_first(hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Zero-complex-op Float32 RoPE for (B, tokens, heads, dim) -> 100% TorchInductor fusible!"""
    # freqs: complex [1, 1, tokens, dim//2] -> [1, tokens, 1, dim//2]
    x = hidden_states.float()
    B, N, H, D = x.shape
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = freqs.real.float().transpose(1, 2)  # [1, N, 1, D//2]
    sin = freqs.imag.float().transpose(1, 2)
    out = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1).reshape(B, N, H, D)
    return out.to(hidden_states.dtype)


def main() -> None:
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ckpt = "/mnt/share_sang/models/sana2_omniref_multi_s2_joint_720p/step_0600"

    torch.manual_seed(42)
    z = torch.randn(1, 128, 13, 23, 40, device=dev, dtype=torch.bfloat16)
    ts = torch.tensor([500.0], device=dev)
    y = torch.randn(1, 300, 2304, device=dev, dtype=torch.bfloat16) * 0.5
    mk = torch.zeros(1, 300, device=dev, dtype=torch.int16)
    mk[:, :60] = 1
    rl = [torch.randn(1, 128, 1, 16, 16, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    fe = torch.randn(1, 2, 512, device=dev, dtype=torch.bfloat16)

    # Reference output (L3 exact merged BF16 + BF16 softmax)
    base = load_sana_video2_base(device="cuda:0", dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(dev, torch.bfloat16)
    model.load_checkpoint(ckpt)
    model.eval()
    m_raw = model._unwrap_base()
    for idx, btype in enumerate(m_raw.block_attention_types):
        if btype == "softmax":
            m_raw.blocks[idx].attn.fp32_attention = False
    model.base = merge_peft_lora_clean(model.base)

    ms_ref, _, ref_out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=5)
    print(f"[Control L3 merged BF16] median={ms_ref:.1f} ms", flush=True)

    # Patch Real-RoPE (zero complex ops!)
    sv2_blocks._apply_rope_channel_first = real_rope_channel_first
    sv2_blocks._apply_rope_token_first = real_rope_token_first
    ms_rr, _, out_rr = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=6)
    print(f"[L7a Real-RoPE eager BF16] median={ms_rr:.1f} ms ({ms_ref/ms_rr:.2f}x vs L3) | {compare_out(ref_out, out_rr)}", flush=True)

    # Compile all blocks in BF16 first (check BF16 compiled ceiling!)
    m_u = model._unwrap_base()
    for i in range(len(m_u.blocks)):
        m_u.blocks[i].attn = torch.compile(m_u.blocks[i].attn, mode="default")
        m_u.blocks[i].mlp = torch.compile(m_u.blocks[i].mlp, mode="default")
        m_u.blocks[i].cross_attn = torch.compile(m_u.blocks[i].cross_attn, mode="default")
    ms_c_bf16, _, out_c_bf16 = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    print(f"[L7b Real-RoPE + FullCompile BF16] median={ms_c_bf16:.1f} ms ({ms_ref/ms_c_bf16:.2f}x vs L3 | {3092.2/ms_c_bf16:.2f}x vs L0) | {compare_out(ref_out, out_c_bf16)}", flush=True)

    # Now reload fresh & test L7c: Real-RoPE + Blackwell FP8 + FullCompile!
    del model, base
    torch.cuda.empty_cache()
    base2 = load_sana_video2_base(device="cuda:0", dtype=torch.bfloat16, grad_checkpointing=False)
    model2 = SanaVideo2OmniRef(base2).to(dev, torch.bfloat16)
    model2.load_checkpoint(ckpt)
    model2.eval()
    m_u2 = model2._unwrap_base()
    for idx, btype in enumerate(m_u2.block_attention_types):
        if btype == "softmax":
            m_u2.blocks[idx].attn.fp32_attention = False
    model2.base = merge_peft_lora_clean(model2.base)
    m_u2 = model2._unwrap_base()
    n_fp8 = apply_fp8_to_blocks(m_u2)
    for i in range(len(m_u2.blocks)):
        m_u2.blocks[i].attn = torch.compile(m_u2.blocks[i].attn, mode="default")
        m_u2.blocks[i].mlp = torch.compile(m_u2.blocks[i].mlp, mode="default")
        m_u2.blocks[i].cross_attn = torch.compile(m_u2.blocks[i].cross_attn, mode="default")
    ms_c_fp8, _, out_c_fp8 = bench_forward(lambda: model2(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms_c_fp8_vt, _, _ = bench_forward(lambda: model2(z, ts, y, mask=mk), warmup=2, runs=6)
    z49 = torch.randn(1, 128, 7, 23, 40, device=dev, dtype=torch.bfloat16)
    ms49_f, _, _ = bench_forward(lambda: model2(z49, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms49_t, _, _ = bench_forward(lambda: model2(z49, ts, y, mask=mk), warmup=2, runs=6)
    print(f"[L7c Real-RoPE + FP8 ({n_fp8}) + FullCompile] 97f v_f={ms_c_fp8:.1f} ms ({3092.2/ms_c_fp8:.2f}x vs L0) | 97f v_t={ms_c_fp8_vt:.1f} ms | 49f v_f={ms49_f:.1f} ms | 49f v_t={ms49_t:.1f} ms | {compare_out(ref_out, out_c_fp8)}", flush=True)


if __name__ == "__main__":
    main()
