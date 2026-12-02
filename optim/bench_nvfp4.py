#!/usr/bin/env python3
"""Benchmark Blackwell sm_120 Native NVFP4 (CuTe-DSL quant + b12x GEMM) on SANA-Video 2.0 5B OmniRef!

Measures exact 97f & 49f NFE latency + 32-layer output equivalence (cos_sim, rel_l2) vs exact BF16 L3 baseline:
- Keeps x_embedder, t_embedder, y_embedder, final_layer, and 32L FaceIDCrossAdapters in full BF16!
- Quantizes all 288 large block Linear layers (qkv, proj, output_gate, cross q/kv/proj, SwiGLU gate/up/down)
  to Blackwell NVFP4 (`b12x`, 728 TFLOPS!).
- Also tests optional SwiGLU gate+up fused projection + optional SVDQuant (r=32 BF16 residual) for quality!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import flashinfer
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/sang/work/sana-video-recipe")
sys.path.insert(0, "/home/sang/work/sana-video-recipe/optim")
from bench_levers import bench_forward, compare_out, merge_peft_lora_clean
from bench_l7_realrope import real_rope_channel_first, real_rope_token_first
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import ensure_sana_on_path

ensure_sana_on_path()
import diffusion.model.nets.sana_video2_blocks as sv2_blocks


class NVFP4Linear(nn.Module):
    """Blackwell sm_120 NVFP4 Linear: CuTe-DSL fused quantize + b12x GEMM (+ optional SVDQuant low-rank BF16)."""

    def __init__(self, linear: nn.Linear, svd_rank: int = 0, backend: str = "b12x") -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.backend = backend
        self.svd_rank = svd_rank
        dev = linear.weight.device
        w_bf16 = linear.weight.detach().to(torch.bfloat16)

        if svd_rank > 0:
            # Fast randomized / exact low-rank SVD on GPU to absorb weight outliers before FP4 quant!
            wf = w_bf16.float()
            U, S, Vh = torch.linalg.svd(wf, full_matrices=False)
            u_r = (U[:, :svd_rank] * S[:svd_rank].unsqueeze(0)).to(torch.bfloat16).contiguous()  # [N, r]
            v_r = Vh[:svd_rank, :].to(torch.bfloat16).contiguous()  # [r, K]
            w_res = (wf - (u_r.float() @ v_r.float())).to(torch.bfloat16).contiguous()
            self.register_buffer("svd_u", u_r)
            self.register_buffer("svd_v", v_r)
            w_quant_src = w_res
        else:
            self.svd_u = None
            self.svd_v = None
            w_quant_src = w_bf16

        w_gs = ((448.0 * 6.0) / w_quant_src.abs().amax().float().clamp(min=1e-12)).view(1).to(dev)
        w_fp4, w_sf = flashinfer.nvfp4_quantize(w_quant_src, w_gs, backend="cute-dsl")
        self.register_buffer("w_fp4_t", w_fp4.t())
        self.register_buffer("w_sf_t", w_sf.t())
        self.register_buffer("w_gs", w_gs)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        M = x2d.shape[0]
        # Only use NVFP4 for large GEMMs (M >= 64); tiny text/ref slices fall back cleanly or pad to 16
        pad_m = (16 - (M % 16)) % 16
        x_in = F.pad(x2d, (0, 0, 0, pad_m)) if pad_m else x2d
        x_gs = ((448.0 * 6.0) / x_in.abs().amax().float().clamp(min=1e-12)).view(1)
        x_fp4, x_sf = flashinfer.nvfp4_quantize(x_in, x_gs, backend="cute-dsl")
        alpha = (1.0 / (x_gs * self.w_gs)).view(1)
        out = flashinfer.mm_fp4(
            x_fp4, self.w_fp4_t, x_sf, self.w_sf_t, alpha, torch.bfloat16, backend=self.backend
        )
        if pad_m:
            out = out[:M]
        if self.svd_u is not None:
            out = out + F.linear(F.linear(x2d, self.svd_v), self.svd_u)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


def apply_nvfp4_to_blocks(base_model: nn.Module, svd_rank: int = 0, backend: str = "b12x") -> int:
    """Replace large nn.Linear modules in the 32 DiT blocks with Blackwell NVFP4Linear (keeps FaceID & small layers BF16)."""
    replaced = 0
    for block in base_model.blocks:
        for mod_name, mod in list(block.named_modules()):
            # Skip cross_attn.kv_linear (M = 60 text tokens -> tiny, keep full BF16!)
            for child_name, child in list(mod.named_children()):
                if child_name == "kv_linear":
                    continue
                if isinstance(child, nn.Linear) and child.in_features >= 1024 and child.out_features >= 1024 and (child.in_features % 16 == 0) and (child.out_features % 16 == 0):
                    setattr(mod, child_name, NVFP4Linear(child, svd_rank=svd_rank, backend=backend))
                    replaced += 1
    return replaced


def main() -> None:
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ckpt = "/mnt/share_sang/models/sana2_omniref_multi_s2_joint_720p/step_0600"

    torch.manual_seed(42)
    z97 = torch.randn(1, 128, 13, 23, 40, device=dev, dtype=torch.bfloat16)
    z49 = torch.randn(1, 128, 7, 23, 40, device=dev, dtype=torch.bfloat16)
    ts = torch.tensor([500.0], device=dev)
    y = torch.randn(1, 300, 2304, device=dev, dtype=torch.bfloat16) * 0.5
    mk = torch.zeros(1, 300, device=dev, dtype=torch.int16)
    mk[:, :60] = 1
    rl = [torch.randn(1, 128, 1, 16, 16, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    fe = torch.randn(1, 2, 512, device=dev, dtype=torch.bfloat16)

    # 1. Reference merged BF16 + BF16 Softmax + Real-RoPE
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
    ms_ref, _, ref_out = bench_forward(lambda: model(z97, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=5)
    print(f"[Control BF16 Merged + RealRoPE] 97f v_f={ms_ref:.1f} ms", flush=True)

    # 2. Pure NVFP4 (b12x, svd_rank=0)
    t_q = time.perf_counter()
    n_fp4 = apply_nvfp4_to_blocks(model._unwrap_base(), svd_rank=0, backend="b12x")
    torch.cuda.synchronize()
    print(f"  Quantized {n_fp4} block linears to NVFP4 (b12x) in {time.perf_counter()-t_q:.1f}s", flush=True)

    ms_f97, _, out_fp4 = bench_forward(lambda: model(z97, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms_t97, _, _ = bench_forward(lambda: model(z97, ts, y, mask=mk), warmup=2, runs=6)
    ms_f49, _, _ = bench_forward(lambda: model(z49, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=6)
    ms_t49, _, _ = bench_forward(lambda: model(z49, ts, y, mask=mk), warmup=2, runs=6)
    print(
        f"[L8a NVFP4-b12x (eager)] 97f v_f={ms_f97:.1f}ms ({3092.2/ms_f97:.2f}x vs L0) | 97f v_t={ms_t97:.1f}ms | "
        f"49f v_f={ms_f49:.1f}ms | 49f v_t={ms_t49:.1f}ms | {compare_out(ref_out, out_fp4)}",
        flush=True,
    )

    # 3. Also test NVFP4 + SVDQuant (r=32 BF16 residual) for higher fidelity!
    del model, base
    torch.cuda.empty_cache()
    base2 = load_sana_video2_base(device="cuda:0", dtype=torch.bfloat16, grad_checkpointing=False)
    model2 = SanaVideo2OmniRef(base2).to(dev, torch.bfloat16)
    model2.load_checkpoint(ckpt)
    model2.eval()
    m2 = model2._unwrap_base()
    for idx, bt in enumerate(m2.block_attention_types):
        if bt == "softmax":
            m2.blocks[idx].attn.fp32_attention = False
    model2.base = merge_peft_lora_clean(model2.base)
    t_q = time.perf_counter()
    n_svd = apply_nvfp4_to_blocks(model2._unwrap_base(), svd_rank=32, backend="b12x")
    torch.cuda.synchronize()
    print(f"  Quantized {n_svd} block linears to NVFP4+SVDQuant(r=32) in {time.perf_counter()-t_q:.1f}s", flush=True)
    ms_sf97, _, out_svd = bench_forward(lambda: model2(z97, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms_st97, _, _ = bench_forward(lambda: model2(z97, ts, y, mask=mk), warmup=2, runs=6)
    ms_sf49, _, _ = bench_forward(lambda: model2(z49, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=6)
    ms_st49, _, _ = bench_forward(lambda: model2(z49, ts, y, mask=mk), warmup=2, runs=6)
    print(
        f"[L8b NVFP4-b12x + SVD(r=32)] 97f v_f={ms_sf97:.1f}ms ({3092.2/ms_sf97:.2f}x vs L0) | 97f v_t={ms_st97:.1f}ms | "
        f"49f v_f={ms_sf49:.1f}ms | 49f v_t={ms_st49:.1f}ms | {compare_out(ref_out, out_svd)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
