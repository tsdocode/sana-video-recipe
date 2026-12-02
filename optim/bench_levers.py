#!/usr/bin/env python3
"""Controlled A/B Hill-Climb Harness for SANA-Video 2.0 OmniRef Kernel & Precision Levers.

Tests one lever at a time on exact 97f (13x23x40 + 2x16x16 refs) realistic 60-token prompt,
measuring median of 6 warm runs + exact numerical equivalence (rel_l2, cos_sim) vs L0 baseline!
"""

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
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import ensure_sana_on_path

ensure_sana_on_path()
import diffusion.model.nets.sana_video2_blocks as sv2_blocks


def bench_forward(fn, warmup: int = 3, runs: int = 6):
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), ts, out.detach().float()


def compare_out(ref: torch.Tensor, cand: torch.Tensor):
    diff = (cand - ref).float()
    rel_l2 = float(diff.norm() / ref.norm().clamp(min=1e-6))
    cos = float(F.cosine_similarity(ref.flatten().unsqueeze(0), cand.flatten().unsqueeze(0)).item())
    max_abs = float(diff.abs().max().item())
    return {"rel_l2": round(rel_l2, 5), "cos_sim": round(cos, 6), "max_abs": round(max_abs, 4)}


# --- Fast Lever Implementations ---

def fast_rope_channel_first(hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Float32 RoPE (eliminates 1/64-rate FP64 on RTX 5090!)"""
    x = hidden_states.permute(0, 1, 3, 2).float().unflatten(3, (-1, 2))
    freqs_f = freqs.to(torch.complex64)
    rotated = torch.view_as_complex(x.contiguous())
    return torch.view_as_real(rotated * freqs_f).flatten(3, 4).permute(0, 1, 3, 2).type_as(hidden_states)


def fast_rope_token_first(hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Float32 RoPE (eliminates 1/64-rate FP64 on RTX 5090!)"""
    x = hidden_states.transpose(1, 2).float().unflatten(3, (-1, 2))
    freqs_f = freqs.to(torch.complex64)
    rotated = torch.view_as_complex(x.contiguous())
    return torch.view_as_real(rotated * freqs_f).flatten(3, 4).transpose(1, 2).type_as(hidden_states)


class FP8DynamicLinear(nn.Module):
    """Blackwell sm_120 per-tensor dynamic FP8 GEMM via torch._scaled_mm (handles arbitrary M via 16-row pad)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().float()
        w_scale = (w.abs().max() / 448.0).clamp(min=1e-12)
        w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.register_buffer("w_fp8_nk", w_fp8.contiguous())
        self.register_buffer("w_scale", w_scale.to(torch.float32).view(1))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        pad_m = (16 - (M % 16)) % 16
        if pad_m:
            x2d = F.pad(x2d, (0, 0, 0, pad_m))
        x_scale = (x2d.abs().amax().float() / 448.0).clamp(min=1e-12).view(1)
        x_fp8 = (x2d.float() * (1.0 / x_scale)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.w_fp8_nk.t(),
            scale_a=x_scale,
            scale_b=self.w_scale,
            out_dtype=torch.bfloat16,
        )
        if pad_m:
            out = out[:M]
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


def merge_peft_lora_clean(peft_model: nn.Module) -> nn.Module:
    """Merge all nn.Linear PEFT LoRA layers directly into base weights (skips single Conv3d patch embedder)."""
    from peft.tuners.lora import LoraLayer

    base_mod = peft_model.base_model.model
    merged_cnt = 0
    for parent in base_mod.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, LoraLayer) and isinstance(child.get_base_layer(), nn.Linear):
                child.merge()
                setattr(parent, name, child.get_base_layer())
                merged_cnt += 1
    print(f"  [merge_lora] Merged & unloaded {merged_cnt} Linear LoRA layers cleanly", flush=True)
    return base_mod
def apply_fp8_to_blocks(base_model: nn.Module) -> int:
    """Replace large nn.Linear modules in all 32 transformer blocks with Blackwell FP8DynamicLinear."""
    replaced = 0
    for block in base_model.blocks:
        for mod_name, mod in list(block.named_modules()):
            for child_name, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and child.in_features >= 1024 and child.out_features >= 1024 and (child.in_features % 16 == 0) and (child.out_features % 16 == 0):
                    setattr(mod, child_name, FP8DynamicLinear(child).to(child.weight.device))
                    replaced += 1
    return replaced


def patch_flash_attention(base_model: nn.Module) -> int:
    """Swap GatedSoftmaxAttention (head_dim=256) to flash_attn_func BF16."""
    from flash_attn import flash_attn_func

    count = 0
    for idx, btype in enumerate(base_model.block_attention_types):
        if btype == "softmax":
            attn = base_model.blocks[idx].attn

            def make_fwd(a):
                def fwd(x, rotary_emb=None, **_):
                    B, N, C = x.shape
                    q, k, v = a.qkv(x).reshape(B, N, 3, C).unbind(2)
                    q = a.q_norm(q).reshape(B, N, a.heads, a.dim)
                    k = a.k_norm(k).reshape(B, N, a.heads, a.dim)
                    v = v.reshape(B, N, a.heads, a.dim)
                    if rotary_emb is not None:
                        q = sv2_blocks._apply_rope_token_first(q, rotary_emb)
                        k = sv2_blocks._apply_rope_token_first(k, rotary_emb)
                    out = flash_attn_func(q, k, v, causal=False)
                    out = out.reshape(B, N, C).to(x.dtype)
                    return a.proj(out * torch.sigmoid(a.output_gate(x)))
                return fwd

            attn.forward = make_fwd(attn)
            count += 1
    return count


def main() -> None:
    dev = torch.device("cuda:0")
    ckpt = "/mnt/share_sang/models/sana2_omniref_multi_s2_joint_720p/step_0600"

    # Realistic 97f inputs (60 active text tokens matching real prompts!)
    torch.manual_seed(42)
    z = torch.randn(1, 128, 13, 23, 40, device=dev, dtype=torch.bfloat16)
    ts = torch.tensor([500.0], device=dev)
    y = torch.randn(1, 300, 2304, device=dev, dtype=torch.bfloat16) * 0.5
    mk = torch.zeros(1, 300, device=dev, dtype=torch.int16)
    mk[:, :60] = 1
    rl = [torch.randn(1, 128, 1, 16, 16, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    fe = torch.randn(1, 2, 512, device=dev, dtype=torch.bfloat16)

    ledger = []
    def record(name, med_ms, raw_ms, eq, note=""):
        row = {"lever": name, "median_ms": round(med_ms, 1), "speedup_vs_L0": round(base_ms / med_ms, 2) if ledger else 1.0, **eq, "note": note}
        ledger.append(row)
        print(f"[{name:24s}] median={med_ms:7.1f} ms ({row['speedup_vs_L0']:4.2f}x) | cos={eq['cos_sim']:.6f} rel_l2={eq['rel_l2']:.5f} | {note}", flush=True)

    # === L0: Exact Baseline ===
    base = load_sana_video2_base(device="cuda:0", dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(dev, torch.bfloat16)
    model.load_checkpoint(ckpt)
    model.eval()

    base_ms, raw, ref_out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe))
    record("L0_baseline_eager", base_ms, raw, {"rel_l2": 0.0, "cos_sim": 1.0, "max_abs": 0.0}, "unmerged LoRA + fp32_attn + fp64 RoPE")

    # === L1: TF32 + Float32 RoPE ===
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sv2_blocks._apply_rope_channel_first = fast_rope_channel_first
    sv2_blocks._apply_rope_token_first = fast_rope_token_first
    ms, raw, out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe))
    record("L1_tf32_f32rope", ms, raw, compare_out(ref_out, out), "allow_tf32 + float32 RoPE")

    # === L2: BF16 Flash/MemEff SDPA on 8 Softmax Anchors (keep fp32 ONLY on 24 Linear layers) ===
    m_raw = model._unwrap_base()
    for idx, btype in enumerate(m_raw.block_attention_types):
        if btype == "softmax":
            m_raw.blocks[idx].attn.fp32_attention = False
    ms, raw, out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe))
    record("L2_bf16_softmax", ms, raw, compare_out(ref_out, out), "8 Softmax -> BF16 Flash SDPA")

    # === L2b: Skip (already verified slower than L2 TF32-Linear + BF16-Softmax!) ===
    # === L3: Merge PEFT LoRA into Base ===
    model.base = merge_peft_lora_clean(model.base)
    ms, raw, out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe))
    record("L3_merge_lora", ms, raw, compare_out(ref_out, out), "merge_and_unload() eliminates ~450 LoRA ops")

    # === L4: FlashAttention-2 on 8 Softmax Anchors (head_dim=256!) ===
    try:
        n_fa = patch_flash_attention(model._unwrap_base())
        ms, raw, out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe))
        record("L4_flash_attn_256", ms, raw, compare_out(ref_out, out), f"flash_attn_func on {n_fa} Softmax anchors (head_dim=256)")
    except Exception as e:
        print(f"[L4_flash_attn_256] SKIPPED: {e}", flush=True)

    # === L5: Blackwell FP8 Dynamic Linear (torch._scaled_mm) ===
    n_fp8 = apply_fp8_to_blocks(model._unwrap_base())
    ms, raw, out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe))
    record("L5_fp8_blackwell", ms, raw, compare_out(ref_out, out), f"FP8DynamicLinear on {n_fp8} block linears")

    # === L6: torch.compile on each block sub-module (default mode) ===
    try:
        m_u = model._unwrap_base()
        for i in range(len(m_u.blocks)):
            m_u.blocks[i].mlp = torch.compile(m_u.blocks[i].mlp, mode="default")
            if m_u.block_attention_types[i] == "linear":
                m_u.blocks[i].attn = torch.compile(m_u.blocks[i].attn, mode="default")
        ms, raw, out = bench_forward(lambda: model(z, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
        record("L6_fp8_compiled", ms, raw, compare_out(ref_out, out), "FP8 + SageAttn + torch.compile(MLP+LinAttn)")
    except Exception as e:
        print(f"[L6_fp8_compiled] ERROR: {e}", flush=True)

    # Also measure v_t (video-only, no refs) & 49f latency on final optimized model!
    ms_vt, _, _ = bench_forward(lambda: model(z, ts, y, mask=mk), warmup=2, runs=6)
    z49 = torch.randn(1, 128, 7, 23, 40, device=dev, dtype=torch.bfloat16)
    ms49_f, _, _ = bench_forward(lambda: model(z49, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=6)
    ms49_t, _, _ = bench_forward(lambda: model(z49, ts, y, mask=mk), warmup=2, runs=6)
    print(f"[FINAL 97f v_t] median={ms_vt:.1f} ms/NFE | [49f v_f]={ms49_f:.1f} ms | [49f v_t]={ms49_t:.1f} ms", flush=True)

    out_path = Path("/home/sang/work/sana-video-recipe/optim/ledger_kernels.json")
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Saved kernel hill-climb ledger -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
