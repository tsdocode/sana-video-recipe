#!/usr/bin/env python3
"""True MIT Han Lab SVDQuant + SmoothQuant + Block-16 Hadamard (QuaRot) for Blackwell sm_120 NVFP4!

Measures exact 32-layer Dual-CFG parity (`rel_l2`, `cos_sim`) vs Exact BF16 E0 and 49f latency (ms/NFE):
  1. RTN NVFP4 all (baseline)
  2. SmoothQuant + H16 + SVDQuant(r=32) NVFP4 all
  3. SmoothQuant + H16 + SVDQuant(r=32) NVFP4-HQ (20 Linear blocks NVFP4-SVDQuant, Softmax+CrossAttn+b0,1,30,31 BF16!)
  4. SmoothQuant + H16 + SVDQuant(r=64) NVFP4-HQ
Target: Beat H1's quality bar (Dual-CFG rel_l2 <= 0.123, cos_sim >= 0.9924) with true Blackwell NVFP4 cudnn!
"""

from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import flashinfer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLLTX2Video
from insightface.app import FaceAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/sang/work/sana-video-recipe")
sys.path.insert(0, "/home/sang/work/sana-video-recipe/optim")
from bench_levers import compare_out
from sana_recipe.inference import fast_engine as fe_mod
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import (
    NEG_PROMPT,
    ReferencePreprocessor,
    encode_gemma_prompt,
    encode_ltx_vae,
    resolve_paths,
)


def make_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).contiguous()


def _prep_nvfp4_sq_h16(
    x2d: torch.Tensor, inv_s: Optional[torch.Tensor], h16: Optional[torch.Tensor], pad_m: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Returns (x_smooth for SVD branch, x_rot_pad for NVFP4 quant, x_gs scalar)
    x_sm = x2d * inv_s if inv_s is not None else x2d
    x_rot = (x_sm.reshape(-1, 16) @ h16).reshape(x2d.shape) if h16 is not None else x_sm
    x_in = F.pad(x_rot, (0, 0, 0, pad_m)) if pad_m else x_rot
    gs = ((448.0 * 6.0) / x_in.abs().amax().float().clamp(min=1e-12)).view(1)
    return x_sm, x_in, gs


class SVDQuantNVFP4W(nn.Module):
    """Blackwell sm_120 NVFP4 (cudnn 570 TFLOPS) + SmoothQuant + Block-16 Hadamard + Low-Rank BF16 SVDQuant."""

    def __init__(
        self,
        w_cpu: torch.Tensor,
        b_cpu: Optional[torch.Tensor],
        smooth_s: Optional[torch.Tensor],
        h16: Optional[torch.Tensor],
        svd_rank: int,
        dev: torch.device,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = w_cpu.shape
        wf = w_cpu.to(dev, torch.float32)

        # 1. SmoothQuant: migrate activation outliers into W BEFORE SVD!
        if smooth_s is not None:
            s = smooth_s.to(dev, torch.float32)
            wf = wf * s.unsqueeze(0)
            self.register_buffer("inv_s", (1.0 / s).to(torch.bfloat16).contiguous())
        else:
            self.inv_s = None

        # 2. Fast GPU randomized SVD to absorb heavy weight/migrated outliers into BF16 low-rank branch!
        if svd_rank > 0:
            # torch.svd_lowrank is ~30x faster than full torch.linalg.svd (0.02s/matrix!)
            U, S, V = torch.svd_lowrank(wf, q=svd_rank + 8, niter=4)
            u_r = (U[:, :svd_rank] * S[:svd_rank].unsqueeze(0)).to(torch.bfloat16).contiguous()  # [N, r]
            v_r = V[:, :svd_rank].t().to(torch.bfloat16).contiguous()  # [r, K]
            wf_res = wf - (u_r.float() @ v_r.float())
            self.register_buffer("svd_u", u_r)
            self.register_buffer("svd_v", v_r)
        else:
            self.svd_u = None
            self.svd_v = None
            wf_res = wf

        # 3. Block-16 Hadamard rotation on residual weight (exact match to NVFP4 sf_vec_size=16!)
        if h16 is not None:
            wf_res = (wf_res.reshape(-1, 16) @ h16).reshape(wf_res.shape)
            self.register_buffer("h16", h16.to(torch.bfloat16).contiguous())
        else:
            self.h16 = None

        w_bf16 = wf_res.to(torch.bfloat16).contiguous()
        w_gs = ((448.0 * 6.0) / w_bf16.abs().amax().float().clamp(min=1e-12)).view(1).to(dev)
        w_fp4, w_sf = flashinfer.nvfp4_quantize(w_bf16, w_gs, backend="cute-dsl")
        self.register_buffer("w_fp4_t", w_fp4.t())
        self.register_buffer("w_sf_t", w_sf.t())
        self.register_buffer("w_gs", w_gs)
        self.bias = nn.Parameter(b_cpu.to(dev, torch.bfloat16).contiguous(), requires_grad=False) if b_cpu is not None else None

    def forward_2d(self, x2d: torch.Tensor, add_bias: bool = True, prep_fn=None) -> torch.Tensor:
        M = x2d.shape[0]
        pad_m = (16 - (M % 16)) % 16
        fn = prep_fn if prep_fn is not None else _prep_nvfp4_sq_h16
        x_sm, x_in, x_gs = fn(x2d, self.inv_s, self.h16, pad_m)
        x_fp4, x_sf = flashinfer.nvfp4_quantize(x_in.contiguous(), x_gs, backend="cute-dsl")
        alpha = (1.0 / (x_gs * self.w_gs)).view(1)
        out = flashinfer.mm_fp4(x_fp4, self.w_fp4_t, x_sf, self.w_sf_t, alpha, torch.bfloat16, backend="cudnn")
        if pad_m:
            out = out[:M]
        if self.svd_u is not None:
            out = out + F.linear(F.linear(x_sm, self.svd_v), self.svd_u)
        if add_bias and self.bias is not None:
            out = out + self.bias
        return out


class BF16W(nn.Module):
    def __init__(self, w_cpu: torch.Tensor, b_cpu: Optional[torch.Tensor], dev: torch.device) -> None:
        super().__init__()
        self.out_features, self.in_features = w_cpu.shape
        self.register_buffer("w", w_cpu.to(dev, torch.bfloat16).contiguous())
        self.bias = nn.Parameter(b_cpu.to(dev, torch.bfloat16).contiguous(), requires_grad=False) if b_cpu is not None else None

    def forward_2d(self, x2d: torch.Tensor, add_bias: bool = True, prep_fn=None) -> torch.Tensor:
        return F.linear(x2d, self.w, self.bias if add_bias else None)


def main() -> None:
    paths = resolve_paths()
    dev = torch.device("cuda:0")
    ckpt = "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600"
    calib_path = f"{ckpt}/mxfp8_smoothquant_calib.pt"
    ref_path = "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0706_lPVGu3KskGE_segment_48_ref_face.png"
    prompt = (
        "A moody cinematic 35mm medium close-up of a young woman with long brown hair walking slowly along a "
        "rain-slicked neon city street at night, warm amber and emerald reflections glowing softly on her face. motion score: 20."
    )

    calib_act_max = torch.load(calib_path, map_location="cpu", weights_only=True)["act_max"]

    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to("cpu").eval()
    cy, cm = encode_gemma_prompt(tok, te, prompt, device="cpu")
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device="cpu")
    cy0, cm0 = cy.unsqueeze(0).to(dev, torch.bfloat16), cm.unsqueeze(0).to(dev, torch.int16)
    ny_g, nm_g = ny.unsqueeze(0).to(dev, torch.bfloat16), nm.unsqueeze(0).to(dev, torch.int16)
    del te, tok

    preproc = ReferencePreprocessor(device="cpu", load_face_parser=True)
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bgr = cv2.imread(ref_path)
    best = max(app.get(bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    ref_emb = best.normed_embedding.astype(np.float32)
    clean = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=512)
    ref_lat = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(clean, device=str(dev))).to(dev, torch.bfloat16)
    femb = torch.from_numpy(ref_emb).view(1, 1, 512).to(dev, torch.bfloat16)
    del preproc, vae
    torch.cuda.empty_cache()

    base = load_sana_video2_base(device=str(dev), dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(dev, torch.bfloat16)
    model.load_checkpoint(ckpt); model.eval()
    m_raw = model._unwrap_base()
    for idx, bt in enumerate(m_raw.block_attention_types):
        if bt == "softmax": m_raw.blocks[idx].attn.fp32_attention = False

    torch.manual_seed(42)
    z_eval = torch.randn(1, 128, 7, 23, 40, device=dev, dtype=torch.bfloat16)
    ts_eval = torch.tensor([450.0], device=dev)
    with torch.inference_mode():
        ref_vf = model(z_eval, ts_eval, cy0, mask=cm0, ref_latents=[ref_lat], face_embs=femb, id_scale=1.25).cpu()
        ref_vt = model(z_eval, ts_eval, cy0, mask=cm0).cpu()
        ref_vu = model(z_eval, ts_eval, ny_g, mask=nm_g).cpu()
        ref_dual = ref_vu.float() + 6.5 * (ref_vt.float() - ref_vu.float()) + 4.4 * (ref_vf.float() - ref_vt.float())

    model.base = fe_mod.merge_peft_lora_clean(model.base)
    mu = model._unwrap_base()
    orig_blocks_cpu = []
    for blk in mu.blocks:
        w1 = torch.cat([blk.attn.qkv.weight.detach(), blk.attn.output_gate.weight.detach()], dim=0).cpu()
        b1 = torch.cat([torch.zeros(blk.attn.qkv.out_features, device=dev, dtype=torch.bfloat16), blk.attn.output_gate.bias.detach()], dim=0).cpu()
        w2 = torch.cat([blk.mlp.gate_proj.weight.detach(), blk.mlp.up_proj.weight.detach()], dim=0).cpu()
        b2 = torch.cat([blk.mlp.gate_proj.bias.detach(), blk.mlp.up_proj.bias.detach()], dim=0).cpu()
        orig_blocks_cpu.append({
            "qkv_gate": (w1, b1),
            "attn_proj": (blk.attn.proj.weight.detach().cpu(), blk.attn.proj.bias.detach().cpu()),
            "cross_q": (blk.cross_attn.q_linear.weight.detach().cpu(), blk.cross_attn.q_linear.bias.detach().cpu()),
            "cross_proj": (blk.cross_attn.proj.weight.detach().cpu(), blk.cross_attn.proj.bias.detach().cpu()),
            "mlp_gu": (w2, b2),
            "mlp_down": (blk.mlp.down_proj.weight.detach().cpu(), blk.mlp.down_proj.bias.detach().cpu()),
        })
        blk.attn.qkv = blk.attn.output_gate = blk.attn.proj = nn.Identity()
        blk.cross_attn.q_linear = blk.cross_attn.proj = nn.Identity()
        blk.mlp.gate_proj = blk.mlp.up_proj = blk.mlp.down_proj = nn.Identity()
    torch.cuda.empty_cache()

    eng = fe_mod.FastNVFP4Engine.__new__(fe_mod.FastNVFP4Engine)
    nn.Module.__init__(eng)
    eng.omniref = model; eng.precision = "fp8"; eng.nvfp4_backend = "cudnn"; eng._offload_base = False
    eng.depth = mu.depth; eng.attn_res_block_size = mu.attn_res_block_size; eng.block_attention_types = list(mu.block_attention_types)
    eng.base_weights_fp8 = eng.base_beta_projs = eng.base_kv_linears = eng.base_x_embedder_proj = eng.tuned_weights_nvfp4 = None
    eng._rope_cache = {}
    eng.fn_modulate = torch.compile(fe_mod._modulate_vid_ref_fast, dynamic=True)
    eng.fn_gate = torch.compile(fe_mod._gate_vid_ref_fast, dynamic=True)
    eng.fn_lin_attn = torch.compile(fe_mod._linear_attn_core, dynamic=True)
    eng.fn_soft_pre = torch.compile(fe_mod._softmax_attn_pre, dynamic=True)
    eng.fn_soft_post = torch.compile(fe_mod._softmax_attn_post, dynamic=True)
    eng.fn_rms_last = torch.compile(fe_mod._rms_norm_last, dynamic=True)
    eng.fn_attn_res = torch.compile(fe_mod._attn_res_attend_fast, dynamic=True)
    eng.fn_silu_bf16 = torch.compile(fe_mod._bias_silu_mul_bf16, dynamic=True)
    eng.fn_silu_fp8 = lambda gu2d, b, pad_m: (eng.fn_silu_bf16(gu2d, b), None)
    fn_prep = torch.compile(_prep_nvfp4_sq_h16, dynamic=True)
    eng._fast_linear = lambda wm, x, add_bias=True: wm.forward_2d(
        x.reshape(-1, wm.in_features).to(torch.bfloat16).contiguous(), add_bias=add_bias, prep_fn=fn_prep
    ).reshape(*x.shape[:-1], wm.out_features)

    h16 = make_hadamard(16, dev, torch.float32)

    variants = [
        ("1. RTN_NVFP4_all",                   False, False, 0,  False, 0.50),
        ("2. SQ+H16+SVD32_NVFP4_all",          True,  True,  32, False, 0.70),
        ("3. SQ+H16_NVFP4_HQ (r=0)",           True,  True,  0,  True,  0.70),
        ("4. SQ+H16+SVD32_NVFP4_HQ (r=32)",    True,  True,  32, True,  0.70),
        ("5. SQ+H16+SVD64_NVFP4_HQ (r=64)",    True,  True,  64, True,  0.70),
    ]

    for vname, use_sq, use_h16, svd_r, is_hq, alpha in variants:
        t_build = time.perf_counter()
        bank = nn.ModuleDict({k: nn.ModuleList() for k in ("qkv_gate", "attn_proj", "cross_q", "cross_proj", "mlp_gu", "mlp_down")})
        for idx, d in enumerate(orig_blocks_cpu):
            bt = mu.block_attention_types[idx]
            sens_blk = is_hq and ((bt == "softmax") or (idx < 2) or (idx >= mu.depth - 2))
            for k, (w_cpu, b_cpu) in d.items():
                if sens_blk or (is_hq and k.startswith("cross")):
                    wm = BF16W(w_cpu, b_cpu, dev)
                else:
                    s_vec = None
                    if use_sq:
                        xmax = calib_act_max[f"b{idx}.{k}"].float().clamp(min=1e-4)
                        wmax = w_cpu.float().abs().amax(dim=0).clamp(min=1e-4)
                        s_vec = (xmax.pow(alpha) / wmax.pow(1.0 - alpha)).clamp(min=1e-2, max=1e2)
                    wm = SVDQuantNVFP4W(w_cpu, b_cpu, s_vec, h16 if use_h16 else None, svd_r, dev)
                if k == "mlp_down":
                    wm.matmul_fp8 = lambda xf, xs, M, add_bias=True, _wm=wm: _wm.forward_2d(xf, add_bias=add_bias, prep_fn=fn_prep)
                bank[k].append(wm)
        build_s = time.perf_counter() - t_build
        eng.tuned_weights_fp8 = bank
        with torch.inference_mode():
            vf = eng(z_eval, ts_eval, cy0, mask=cm0, ref_latents=[ref_lat], face_embs=femb, id_scale=1.25).cpu()
            vt = eng(z_eval, ts_eval, cy0, mask=cm0).cpu()
            vu = eng(z_eval, ts_eval, ny_g, mask=nm_g).cpu()
            dual = vu.float() + 6.5 * (vt.float() - vu.float()) + 4.4 * (vf.float() - vt.float())
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(3):
                _ = eng(z_eval, ts_eval, cy0, mask=cm0, ref_latents=[ref_lat], face_embs=femb, id_scale=1.25)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000 / 3
        vf_rel = compare_out(ref_vf, vf)["rel_l2"]
        print(f"{vname:34s} | build={build_s:4.1f}s | 49f={ms:.1f}ms | vf_rel={vf_rel:.4f} | DualCFG: {compare_out(ref_dual, dual)}", flush=True)
        del bank; eng.tuned_weights_fp8 = None; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
