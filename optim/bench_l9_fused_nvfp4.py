#!/usr/bin/env python3
"""L9 Blackwell NVFP4 Deep Fusion Benchmark for SANA-Video 2.0 5B OmniRef!

Step-by-step levers measured on 97f & 49f (median of 6 warm runs + exact 32L cos_sim vs BF16 L3):
  - L9a (Structural Fusions, Eager):
      1. Fused SwiGLU gate+up NVFP4Linear ([20480, 2560]) -> 1 quant + 1 GEMM
      2. Fused Attn qkv+output_gate NVFP4Linear ([10240, 2560]) -> 1 quant + 1 GEMM
      3. Shared CrossAttn + FaceID Q & Proj -> eliminates 64 full GEMMs + 32 q_norms + sm80 xformers!
      4. Fast BlockAttnRes -> caches completed-block logits + zero partial_block DtoD copy!
      5. Precomputed Real-RoPE cos/sin once per forward pass!
  - L9b (L9a + Safe @torch.compile on all non-NVFP4 elementwise/norm/RoPE/LinearAttn/AttnRes ops):
      Collapses ~3,600 unfused elementwise kernels into fused Triton kernels while keeping NVFP4 b12x GEMMs clean!
"""

from __future__ import annotations

import math
import sys
import time
from typing import List, Optional, Sequence, Tuple

import flashinfer
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/sang/work/sana-video-recipe")
sys.path.insert(0, "/home/sang/work/sana-video-recipe/optim")
from bench_levers import bench_forward, compare_out, merge_peft_lora_clean
from bench_l7_realrope import real_rope_channel_first, real_rope_token_first
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.models.omniref import build_omniref_rope
from sana_recipe.utils import ensure_sana_on_path

ensure_sana_on_path()
import diffusion.model.nets.sana_video2_blocks as sv2_blocks


# ---------------------------------------------------------------------------
# Blackwell sm_120 NVFP4 Linear (supports fused weights + optional pre-quantized x)
# ---------------------------------------------------------------------------
class NVFP4Weight(nn.Module):
    """Pre-quantized Blackwell NVFP4 weight matrix [N, K] + optional bias."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, backend: str = "b12x") -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.backend = backend
        dev = weight.device
        w_bf16 = weight.detach().to(torch.bfloat16).contiguous()
        w_gs = ((448.0 * 6.0) / w_bf16.abs().amax().float().clamp(min=1e-12)).view(1).to(dev)
        w_fp4, w_sf = flashinfer.nvfp4_quantize(w_bf16, w_gs, backend="cute-dsl")
        self.register_buffer("w_fp4_t", w_fp4.t())
        self.register_buffer("w_sf_t", w_sf.t())
        self.register_buffer("w_gs", w_gs)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def matmul_quantized(
        self, x_fp4: torch.Tensor, x_sf: torch.Tensor, x_gs: torch.Tensor, M: int, add_bias: bool = True
    ) -> torch.Tensor:
        alpha = (1.0 / (x_gs * self.w_gs)).view(1)
        out = flashinfer.mm_fp4(
            x_fp4, self.w_fp4_t, x_sf, self.w_sf_t, alpha, torch.bfloat16, backend=self.backend
        )
        if out.shape[0] != M:
            out = out[:M]
        if add_bias and self.bias is not None:
            out = out + self.bias
        return out

    def forward(self, x: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        pad_m = (16 - (M % 16)) % 16
        x_in = F.pad(x2d, (0, 0, 0, pad_m)) if pad_m else x2d
        x_gs = ((448.0 * 6.0) / x_in.abs().amax().float().clamp(min=1e-12)).view(1)
        x_fp4, x_sf = flashinfer.nvfp4_quantize(x_in, x_gs, backend="cute-dsl")
        out = self.matmul_quantized(x_fp4, x_sf, x_gs, M, add_bias=add_bias)
        return out.reshape(*orig_shape[:-1], self.out_features)


def fuse_two_linears_nvfp4(lin_a: nn.Linear, lin_b: nn.Linear, backend: str = "b12x") -> NVFP4Weight:
    w = torch.cat([lin_a.weight.detach(), lin_b.weight.detach()], dim=0)
    if lin_a.bias is not None or lin_b.bias is not None:
        ba = lin_a.bias.detach() if lin_a.bias is not None else torch.zeros(lin_a.out_features, device=w.device, dtype=w.dtype)
        bb = lin_b.bias.detach() if lin_b.bias is not None else torch.zeros(lin_b.out_features, device=w.device, dtype=w.dtype)
        b = torch.cat([ba, bb], dim=0)
    else:
        b = None
    return NVFP4Weight(w, b, backend=backend)


# ---------------------------------------------------------------------------
# Pure-PyTorch fusible helper kernels (compiled in L9b with @torch.compile!)
# ---------------------------------------------------------------------------
def _rms_norm_last(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def _rms_norm_dim_m2(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # o_norm in GatedLinearAttention: x is [B, H, D, N], norm over dim=-2 (D)
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-2, keepdim=True) + eps)).to(x.dtype)
    return normed * weight.view(1, 1, -1, 1)


def _modulate_vid_ref_fast(
    x: torch.Tensor,
    sv: torch.Tensor,
    scv: torch.Tensor,
    sr: Optional[torch.Tensor],
    scr: Optional[torch.Tensor],
    n_vid: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    # Fused LayerNorm (affine=False) + AdaLN modulation (no torch.cat!)
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    normed = ((xf - mean) * torch.rsqrt(var + eps)).to(x.dtype)
    if sr is None or n_vid == x.shape[1]:
        return normed * (1.0 + scv) + sv
    # Vectorized mask select along sequence dim (1 fused kernel instead of slice + 2x op + cat!)
    idx = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    is_vid = idx < n_vid
    scale = torch.where(is_vid, scv, scr)
    shift = torch.where(is_vid, sv, sr)
    return normed * (1.0 + scale) + shift


def _gate_vid_ref_fast(
    delta: torch.Tensor,
    gv: torch.Tensor,
    gr: Optional[torch.Tensor],
    n_vid: int,
) -> torch.Tensor:
    if gr is None or n_vid == delta.shape[1]:
        return gv * delta
    idx = torch.arange(delta.shape[1], device=delta.device).view(1, -1, 1)
    gate = torch.where(idx < n_vid, gv, gr)
    return gate * delta


def _bias_silu_mul_pad_amax(gu: torch.Tensor, bias_gu: Optional[torch.Tensor], pad_m: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if bias_gu is not None:
        gu = gu + bias_gu
    g, u = gu.chunk(2, dim=-1)
    h = F.silu(g) * u
    if pad_m:
        h = F.pad(h, (0, 0, 0, pad_m))
    gs = ((448.0 * 6.0) / h.abs().amax().float().clamp(min=1e-12)).view(1)
    return h, gs


def _pad_and_amax(x2d: torch.Tensor, pad_m: int) -> Tuple[torch.Tensor, torch.Tensor]:
    x_in = F.pad(x2d, (0, 0, 0, pad_m)) if pad_m else x2d
    gs = ((448.0 * 6.0) / x_in.abs().amax().float().clamp(min=1e-12)).view(1)
    return x_in, gs


def _linear_attn_core(
    qkv_gate: torch.Tensor,
    beta_raw: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    o_norm_w: torch.Tensor,
    cos_cf: torch.Tensor,
    sin_cf: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
    fp32_attn: bool,
) -> torch.Tensor:
    """Fused GatedLinearAttention body: q/k RMSNorm + RealRoPE + beta gate + KV matmul + o_norm + output_gate."""
    B, N, _ = qkv_gate.shape
    C = heads * head_dim
    q, k, v, gate = qkv_gate.split(C, dim=-1)

    q = _rms_norm_last(q, q_norm_w, eps).transpose(-1, -2).reshape(B, heads, head_dim, N)
    k = _rms_norm_last(k, k_norm_w, eps).transpose(-1, -2).reshape(B, heads, head_dim, N)
    v = v.transpose(-1, -2).reshape(B, heads, head_dim, N)

    # Real RoPE channel-first using precomputed cos_cf/sin_cf [1, 1, D//2, N]
    qf = q.float()
    q_e, q_o = qf[:, :, 0::2, :], qf[:, :, 1::2, :]
    q_rot = torch.stack([q_e * cos_cf - q_o * sin_cf, q_e * sin_cf + q_o * cos_cf], dim=3).reshape(B, heads, head_dim, N)

    kf = k.float()
    k_e, k_o = kf[:, :, 0::2, :], kf[:, :, 1::2, :]
    k_rot = torch.stack([k_e * cos_cf - k_o * sin_cf, k_e * sin_cf + k_o * cos_cf], dim=3).reshape(B, heads, head_dim, N)

    beta = torch.sigmoid(beta_raw).transpose(1, 2).unsqueeze(2).float()
    k_gated = k_rot * beta

    if fp32_attn:
        vf = v.float()
        kv = torch.matmul(vf, k_gated.transpose(-1, -2))
        out = torch.matmul(kv, q_rot).to(qkv_gate.dtype)
    else:
        kv = torch.matmul(v, k_gated.to(v.dtype).transpose(-1, -2))
        out = torch.matmul(kv, q_rot.to(v.dtype))

    out = _rms_norm_dim_m2(out, o_norm_w, eps)
    out = out.reshape(B, C, N).permute(0, 2, 1)
    return out * torch.sigmoid(gate)


def _softmax_attn_pre(
    qkv_gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_tf: torch.Tensor,
    sin_tf: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + RealRoPE (token-first) + layout transpose for Flash SDPA."""
    B, N, _ = qkv_gate.shape
    C = heads * head_dim
    q, k, v, gate = qkv_gate.split(C, dim=-1)

    q = _rms_norm_last(q, q_norm_w, eps).reshape(B, N, heads, head_dim)
    k = _rms_norm_last(k, k_norm_w, eps).reshape(B, N, heads, head_dim)
    v = v.reshape(B, N, heads, head_dim)

    qf = q.float()
    q_e, q_o = qf[..., 0::2], qf[..., 1::2]
    q_rot = torch.stack([q_e * cos_tf - q_o * sin_tf, q_e * sin_tf + q_o * cos_tf], dim=-1).reshape(B, N, heads, head_dim).to(q.dtype)

    kf = k.float()
    k_e, k_o = kf[..., 0::2], kf[..., 1::2]
    k_rot = torch.stack([k_e * cos_tf - k_o * sin_tf, k_e * sin_tf + k_o * cos_tf], dim=-1).reshape(B, N, heads, head_dim).to(k.dtype)

    return q_rot.transpose(1, 2), k_rot.transpose(1, 2), v.transpose(1, 2), gate


def _softmax_attn_post(sdpa_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    B, H, N, D = sdpa_out.shape
    return sdpa_out.transpose(1, 2).reshape(B, N, H * D) * torch.sigmoid(gate)


def _attn_res_attend_fast(
    values_stack: torch.Tensor,
    cached_logits: torch.Tensor,
    partial: Optional[torch.Tensor],
    query_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fast BlockAttnRes: uses precomputed logits for completed blocks + fused partial norm/dot/weighted-sum (zero copy!)."""
    if partial is None:
        if values_stack.shape[0] == 1:
            return values_stack[0]
        weights = F.softmax(cached_logits, dim=0)
        return (weights.unsqueeze(-1) * values_stack).sum(dim=0)

    # Compute key_norm(partial) + logit in one fused pass (no DtoD copy into buffer!)
    pf = partial.float()
    p_key = (pf * torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(partial.dtype)
    p_logit = (p_key * query_w).sum(dim=-1).unsqueeze(0)  # [1, B, N]
    all_logits = torch.cat([cached_logits, p_logit], dim=0)  # [K+1, B, N]
    weights = F.softmax(all_logits, dim=0)
    out = (weights[:-1].unsqueeze(-1) * values_stack).sum(dim=0) + weights[-1].unsqueeze(-1) * partial
    return out


# ---------------------------------------------------------------------------
# Fast NVFP4 Engine Wrapper for SanaVideo2OmniRef
# ---------------------------------------------------------------------------
class FastNVFP4OmniRef(nn.Module):
    """Fused Blackwell NVFP4 inference engine for SanaVideo2OmniRef (Single-Ref & Multi-Ref)."""

    def __init__(self, omniref: SanaVideo2OmniRef, compile_kernels: bool = False, backend: str = "b12x") -> None:
        super().__init__()
        self.omniref = omniref
        self.backend = backend
        m = omniref._unwrap_base()
        self.depth = m.depth
        self.attn_res_block_size = m.attn_res_block_size
        self.block_attention_types = list(m.block_attention_types)

        # Quantize & fuse every block's heavy linears into Blackwell NVFP4!
        self.qkv_gate_fp4 = nn.ModuleList()
        self.attn_proj_fp4 = nn.ModuleList()
        self.cross_q_fp4 = nn.ModuleList()
        self.cross_proj_fp4 = nn.ModuleList()
        self.mlp_gu_fp4 = nn.ModuleList()
        self.mlp_down_fp4 = nn.ModuleList()

        for idx in range(self.depth):
            blk = m.blocks[idx]
            self.qkv_gate_fp4.append(fuse_two_linears_nvfp4(blk.attn.qkv, blk.attn.output_gate, backend=backend))
            self.attn_proj_fp4.append(NVFP4Weight(blk.attn.proj.weight, blk.attn.proj.bias, backend=backend))
            self.cross_q_fp4.append(NVFP4Weight(blk.cross_attn.q_linear.weight, blk.cross_attn.q_linear.bias, backend=backend))
            self.cross_proj_fp4.append(NVFP4Weight(blk.cross_attn.proj.weight, blk.cross_attn.proj.bias, backend=backend))
            self.mlp_gu_fp4.append(fuse_two_linears_nvfp4(blk.mlp.gate_proj, blk.mlp.up_proj, backend=backend))
            self.mlp_down_fp4.append(NVFP4Weight(blk.mlp.down_proj.weight, blk.mlp.down_proj.bias, backend=backend))

        # Bind (optionally compiled) pure-PyTorch helper kernels
        if compile_kernels:
            self.fn_modulate = torch.compile(_modulate_vid_ref_fast, mode="default")
            self.fn_gate = torch.compile(_gate_vid_ref_fast, mode="default")
            self.fn_silu_mul = torch.compile(_bias_silu_mul_pad_amax, mode="default")
            self.fn_pad_amax = torch.compile(_pad_and_amax, mode="default")
            self.fn_lin_attn = torch.compile(_linear_attn_core, mode="default")
            self.fn_soft_pre = torch.compile(_softmax_attn_pre, mode="default")
            self.fn_soft_post = torch.compile(_softmax_attn_post, mode="default")
            self.fn_rms_last = torch.compile(_rms_norm_last, mode="default")
            self.fn_attn_res = torch.compile(_attn_res_attend_fast, mode="default")
        else:
            self.fn_modulate = _modulate_vid_ref_fast
            self.fn_gate = _gate_vid_ref_fast
            self.fn_silu_mul = _bias_silu_mul_pad_amax
            self.fn_pad_amax = _pad_and_amax
            self.fn_lin_attn = _linear_attn_core
            self.fn_soft_pre = _softmax_attn_pre
            self.fn_soft_post = _softmax_attn_post
            self.fn_rms_last = _rms_norm_last
            self.fn_attn_res = _attn_res_attend_fast

    def _nvfp4_linear(self, w: NVFP4Weight, x: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, w.in_features)
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        pad_m = (16 - (M % 16)) % 16
        x_in, x_gs = self.fn_pad_amax(x2d, pad_m)
        x_fp4, x_sf = flashinfer.nvfp4_quantize(x_in, x_gs, backend="cute-dsl")
        out = w.matmul_quantized(x_fp4, x_sf, x_gs, M, add_bias=add_bias)
        return out.reshape(*orig_shape[:-1], w.out_features)

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        y: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        ref_latents: Optional[List[torch.Tensor]] = None,
        face_embs: Optional[torch.Tensor] = None,
        id_scale: float = 1.0,
        ref_slot_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        om = self.omniref
        m = om._unwrap_base()
        dtype = torch.bfloat16
        x = x.to(dtype)
        B = x.shape[0]

        if y.ndim == 3:
            y = y.unsqueeze(1)
        if mask is not None and mask.ndim == 2:
            mask = mask[:, None, None, :]

        ts = timestep.float() / m.timestep_norm_scale_factor if m.timestep_norm_scale_factor != 1.0 else timestep.long().float()
        f, h, w = x.shape[-3] // m.patch_size[0], x.shape[-2] // m.patch_size[1], x.shape[-1] // m.patch_size[2]
        m.f, m.h, m.w = f, h, w

        vid_tokens = m.x_embedder(x)
        n_vid = vid_tokens.shape[1]

        ref_hw_list: List[Tuple[int, int]] = []
        has_refs = ref_latents is not None and len(ref_latents) > 0
        if has_refs:
            ref_parts = []
            slot_emb = om.ref_slot_embed.to(device=x.device, dtype=dtype)
            for k, r_lat in enumerate(ref_latents):
                r_lat = r_lat.to(device=x.device, dtype=dtype)
                if r_lat.ndim == 4:
                    r_lat = r_lat.unsqueeze(2)
                rh, rw = r_lat.shape[-2] // m.patch_size[1], r_lat.shape[-1] // m.patch_size[2]
                ref_hw_list.append((rh, rw))
                s_idx = ref_slot_ids[k] if ref_slot_ids is not None else k
                rt = m.x_embedder(r_lat) + slot_emb[min(s_idx, slot_emb.shape[0] - 1)].unsqueeze(0)
                ref_parts.append(rt)
            tokens = torch.cat([vid_tokens] + ref_parts, dim=1)
        else:
            tokens = vid_tokens

        id_tokens = None
        if face_embs is not None:
            if face_embs.ndim == 2:
                face_embs = face_embs.unsqueeze(1)
            id_tokens = om.face_id_projector(face_embs.to(device=x.device, dtype=dtype)).to(dtype)

        # Precompute Real-RoPE cos/sin ONCE per forward pass!
        rope_lin = build_omniref_rope(m.rope_linear, (f, h, w), ref_hw_list, x.device, t_gap=1)
        cos_cf = rope_lin.real.float().transpose(-1, -2).contiguous()  # [1, 1, D//2, N]
        sin_cf = rope_lin.imag.float().transpose(-1, -2).contiguous()

        rope_soft = build_omniref_rope(m.rope_softmax, (f, h, w), ref_hw_list, x.device, t_gap=1)
        cos_tf = rope_soft.real.float().transpose(1, 2).contiguous()  # [1, N, 1, D//2]
        sin_tf = rope_soft.imag.float().transpose(1, 2).contiguous()

        t_vid_emb = m.t_embedder(ts.flatten())
        t0_vid = m.t_block(t_vid_emb).unflatten(dim=0, sizes=ts.shape)
        t_vid_final = t_vid_emb.unflatten(dim=0, sizes=ts.shape)
        t0_ref = m.t_block(m.t_embedder(torch.zeros_like(ts.flatten()))).unflatten(dim=0, sizes=ts.shape) if has_refs else None

        y_cond, cond_mask = m._prepare_condition(y, mask)
        # Note: when use_xformers=True and B==1, y_cond is ALREADY masked-selected to [1, valid_len, C]!
        use_fast_sdpa_cross = (B == 1) and m.blocks[0].cross_attn.use_xformers

        # Fast BlockAttnRes state (precompute completed block logits once per 8 layers!)
        attn_res = m.attn_res
        q_attn_w = attn_res.attn_proj.weight.squeeze(0)
        q_mlp_w = attn_res.mlp_proj.weight.squeeze(0)
        q_fin_w = attn_res.final_proj.weight.squeeze(0)

        completed_vals = [tokens]
        k0 = attn_res.key_norm(tokens.unsqueeze(0)).squeeze(0)
        completed_logits_attn = [(k0 * q_attn_w).sum(dim=-1)]
        completed_logits_mlp = [(k0 * q_mlp_w).sum(dim=-1)]
        completed_logits_fin = [(k0 * q_fin_w).sum(dim=-1)]

        N = tokens.shape[1]
        C = tokens.shape[2]
        pad_m = (16 - ((B * N) % 16)) % 16

        vals_stack = torch.stack(completed_vals, dim=0)
        la_stack = torch.stack(completed_logits_attn, dim=0)
        lm_stack = torch.stack(completed_logits_mlp, dim=0)
        partial = None

        for start in range(0, self.depth, self.attn_res_block_size):
            end = min(start + self.attn_res_block_size, self.depth)
            for idx in range(start, end):
                blk = m.blocks[idx]
                btype = self.block_attention_types[idx]

                # 1. AttnRes attend (attn sublayer)
                hidden = self.fn_attn_res(vals_stack, la_stack, partial, q_attn_w)

                # 2. AdaLN modulate (vid + ref)
                sv, scv, gv, sv_m, scv_m, gv_m = blk._modulation(t0_vid, B)
                if t0_ref is not None and n_vid < N:
                    sr, scr, gr, sr_m, scr_m, gr_m = blk._modulation(t0_ref, B)
                else:
                    sr = scr = gr = sr_m = scr_m = gr_m = None

                attn_in = self.fn_modulate(hidden, sv, scv, sr, scr, n_vid)

                # 3. Fused QKV + OutputGate NVFP4 GEMM
                qkv_gate = self._nvfp4_linear(self.qkv_gate_fp4[idx], attn_in, add_bias=True)

                if btype == "linear":
                    beta_raw = blk.attn.beta_proj(attn_in)
                    attn_core = self.fn_lin_attn(
                        qkv_gate,
                        beta_raw,
                        blk.attn.q_norm.weight,
                        blk.attn.k_norm.weight,
                        blk.attn.o_norm.weight,
                        cos_cf,
                        sin_cf,
                        blk.attn.heads,
                        blk.attn.dim,
                        blk.attn.q_norm.eps,
                        getattr(blk.attn, "fp32_attention", True),
                    )
                else:
                    q_s, k_s, v_s, gate_s = self.fn_soft_pre(
                        qkv_gate,
                        blk.attn.q_norm.weight,
                        blk.attn.k_norm.weight,
                        cos_tf,
                        sin_tf,
                        blk.attn.heads,
                        blk.attn.dim,
                        blk.attn.q_norm.eps,
                    )
                    sdpa_s = F.scaled_dot_product_attention(q_s, k_s, v_s, dropout_p=0.0, is_causal=False)
                    attn_core = self.fn_soft_post(sdpa_s, gate_s)

                attn_out = self._nvfp4_linear(self.attn_proj_fp4[idx], attn_core, add_bias=True)
                attn_delta = self.fn_gate(attn_out, gv, gr, n_vid)

                # 4. Shared Cross-Attention + Stream B FaceID (1 Q GEMM + 1 Proj GEMM instead of 2!)
                h_post = hidden + attn_delta
                ca = blk.cross_attn
                q_c = self._nvfp4_linear(self.cross_q_fp4[idx], h_post, add_bias=True)
                q_c = self.fn_rms_last(q_c, ca.q_norm.weight, ca.q_norm.eps).view(B, N, ca.num_heads, ca.head_dim).transpose(1, 2)

                kv_c = ca.kv_linear(y_cond).view(B, -1, 2, C)
                k_c, v_c = kv_c.unbind(2)
                k_c = self.fn_rms_last(k_c, ca.k_norm.weight, ca.k_norm.eps).view(B, -1, ca.num_heads, ca.head_dim).transpose(1, 2)
                v_c = v_c.view(B, -1, ca.num_heads, ca.head_dim).transpose(1, 2)

                if use_fast_sdpa_cross:
                    c_out = F.scaled_dot_product_attention(q_c, k_c, v_c, dropout_p=0.0, is_causal=False)
                else:
                    c_out = F.scaled_dot_product_attention(q_c, k_c, v_c, dropout_p=0.0, is_causal=False)
                c_out = c_out.transpose(1, 2).reshape(B, N, C)

                if id_tokens is not None and id_scale != 0.0:
                    fa = om.face_adapters[idx]
                    k_id = self.fn_rms_last(fa.k_proj(id_tokens), fa.k_norm.weight, fa.k_norm.eps).view(B, -1, fa.num_heads, fa.head_dim).transpose(1, 2)
                    v_id = fa.v_proj(id_tokens).view(B, -1, fa.num_heads, fa.head_dim).transpose(1, 2)
                    id_out = F.scaled_dot_product_attention(q_c[:, :, :n_vid], k_id, v_id, dropout_p=0.0, is_causal=False)
                    id_out = id_out.transpose(1, 2).reshape(B, n_vid, C)
                    # Mathematically exact: W(c_out + id_scale*id_out) + b == (W*c_out + b) + id_scale*(W*id_out)!
                    c_out[:, :n_vid].add_(id_out, alpha=id_scale)

                cross_delta = self._nvfp4_linear(self.cross_proj_fp4[idx], c_out, add_bias=True)
                attn_d = attn_delta + cross_delta
                partial = attn_d if partial is None else (partial + attn_d)

                # 5. AttnRes attend (mlp sublayer)
                hidden_m = self.fn_attn_res(vals_stack, lm_stack, partial, q_mlp_w)

                # 6. Fused SwiGLU NVFP4 (gate_up -> bias+silu+mul+pad+amax -> down_proj)
                mlp_in = self.fn_modulate(hidden_m, sv_m, scv_m, sr_m, scr_m, n_vid)
                gu = self._nvfp4_linear(self.mlp_gu_fp4[idx], mlp_in, add_bias=False)
                gu2d = gu.reshape(-1, gu.shape[-1])
                h_act, h_gs = self.fn_silu_mul(gu2d, self.mlp_gu_fp4[idx].bias, pad_m)
                h_fp4, h_sf = flashinfer.nvfp4_quantize(h_act, h_gs, backend="cute-dsl")
                mlp_out = self.mlp_down_fp4[idx].matmul_quantized(h_fp4, h_sf, h_gs, B * N, add_bias=True).reshape(B, N, C)

                mlp_d = self.fn_gate(mlp_out, gv_m, gr_m, n_vid)
                partial = partial + mlp_d

            # Finalize AttnRes block once every 8 layers
            completed_vals.append(partial)
            kk = attn_res.key_norm(partial.unsqueeze(0)).squeeze(0)
            completed_logits_attn.append((kk * q_attn_w).sum(dim=-1))
            completed_logits_mlp.append((kk * q_mlp_w).sum(dim=-1))
            completed_logits_fin.append((kk * q_fin_w).sum(dim=-1))
            vals_stack = torch.stack(completed_vals, dim=0)
            la_stack = torch.stack(completed_logits_attn, dim=0)
            lm_stack = torch.stack(completed_logits_mlp, dim=0)
            partial = None

        lf_stack = torch.stack(completed_logits_fin, dim=0)
        out_tokens = self.fn_attn_res(vals_stack, lf_stack, None, q_fin_w)
        return m._unpatchify(m.final_layer(out_tokens[:, :n_vid], t_vid_final))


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

    # 1. Exact Reference BF16 Merged + BF16 Softmax + RealRoPE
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

    # 2. L9a: Fused NVFP4 (Eager)
    t0 = time.perf_counter()
    eng_eager = FastNVFP4OmniRef(model, compile_kernels=False, backend="b12x").to(dev)
    torch.cuda.synchronize()
    print(f"  Built FastNVFP4OmniRef (eager) in {time.perf_counter()-t0:.2f}s", flush=True)

    ms_f97, _, out_9a = bench_forward(lambda: eng_eager(z97, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms_t97, _, _ = bench_forward(lambda: eng_eager(z97, ts, y, mask=mk), warmup=2, runs=6)
    ms_f49, _, _ = bench_forward(lambda: eng_eager(z49, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=2, runs=6)
    ms_t49, _, _ = bench_forward(lambda: eng_eager(z49, ts, y, mask=mk), warmup=2, runs=6)
    print(
        f"[L9a Fused-NVFP4 Eager] 97f v_f={ms_f97:.1f}ms ({3092.2/ms_f97:.2f}x vs L0) | 97f v_t={ms_t97:.1f}ms | "
        f"49f v_f={ms_f49:.1f}ms | 49f v_t={ms_t49:.1f}ms | {compare_out(ref_out, out_9a)}",
        flush=True,
    )

    # 3. L9b: Fused NVFP4 + Compiled Pure-PyTorch Kernels
    t0 = time.perf_counter()
    eng_comp = FastNVFP4OmniRef(model, compile_kernels=True, backend="b12x").to(dev)
    torch.cuda.synchronize()
    # Warmup compile for 97f v_f, 97f v_t, 49f v_f, 49f v_t
    ms_f97c, _, out_9b = bench_forward(lambda: eng_comp(z97, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms_t97c, _, _ = bench_forward(lambda: eng_comp(z97, ts, y, mask=mk), warmup=3, runs=6)
    ms_f49c, _, _ = bench_forward(lambda: eng_comp(z49, ts, y, mask=mk, ref_latents=rl, face_embs=fe), warmup=3, runs=6)
    ms_t49c, _, _ = bench_forward(lambda: eng_comp(z49, ts, y, mask=mk), warmup=3, runs=6)
    print(
        f"[L9b Fused-NVFP4 + Compiled] 97f v_f={ms_f97c:.1f}ms ({3092.2/ms_f97c:.2f}x vs L0) | 97f v_t={ms_t97c:.1f}ms | "
        f"49f v_f={ms_f49c:.1f}ms | 49f v_t={ms_t49c:.1f}ms | {compare_out(ref_out, out_9b)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
