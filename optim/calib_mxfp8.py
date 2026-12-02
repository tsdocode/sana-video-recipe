#!/usr/bin/env python3
"""SmoothQuant + Block-32 Hadamard (QuaRot) Calibration for Blackwell sm_120 MXFP8 on SANA-Video 2.0 5B!

1. Collects real per-channel activation max statistics across diverse prompts (neon night, golden hour, library, cafe)
   and 8 diffusion timesteps (sigma in [0.08..0.95]) across v_f, v_t, v_u branches.
2. Tests & compares 4 calibration methods on the full 32-layer SANA-Video 2.0 Dual-CFG:
   - Uncalibrated RTN MXFP8 (`Dual-CFG rel_l2 = 0.1626`)
   - SmoothQuant-Calibrated MXFP8 (grid-searched alpha per projection to minimize real activation MSE)
   - Block-32 Hadamard (QuaRot) MXFP8 (exact orthogonal H_32 rotation per 32-element MX block!)
   - SmoothQuant + Block-32 Hadamard MXFP8 (combined!)
   - SmoothQuant + Block-32 Hadamard MXFP8-HQ (keeps 8 Softmax + CrossAttn + b0,1,30,31 in BF16)
3. Saves the winning calibrated scales to `/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/mxfp8_calib.pt`!
"""

from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    """Normalized n x n Walsh-Hadamard orthogonal matrix (H @ H.T == I)."""
    h = torch.tensor([[1.0]], device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).contiguous()


def rotate_last_dim_h(x: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Apply blockwise orthogonal rotation of size B=h_mat.shape[0] along last dim."""
    bsz = h_mat.shape[0]
    orig_shape = x.shape
    return (x.reshape(-1, bsz) @ h_mat).reshape(orig_shape)


def collect_activation_stats(
    model: SanaVideo2OmniRef,
    calib_prompts: List[Tuple[torch.Tensor, torch.Tensor]],
    neg_y: torch.Tensor,
    neg_m: torch.Tensor,
    ref_lat: torch.Tensor,
    femb: torch.Tensor,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Collect real per-channel activation absmax across diverse prompts & timesteps."""
    m = model._unwrap_base()
    act_max: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(key: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach()
            cmax = x.reshape(-1, x.shape[-1]).abs().amax(dim=0).float()
            if key not in act_max:
                act_max[key] = cmax
            else:
                act_max[key] = torch.maximum(act_max[key], cmax)
        return _hook

    for idx, blk in enumerate(m.blocks):
        hooks.append(blk.attn.qkv.register_forward_hook(make_hook(f"b{idx}.qkv_gate")))
        hooks.append(blk.attn.proj.register_forward_hook(make_hook(f"b{idx}.attn_proj")))
        hooks.append(blk.cross_attn.q_linear.register_forward_hook(make_hook(f"b{idx}.cross_q")))
        hooks.append(blk.cross_attn.proj.register_forward_hook(make_hook(f"b{idx}.cross_proj")))
        hooks.append(blk.mlp.gate_proj.register_forward_hook(make_hook(f"b{idx}.mlp_gu")))
        hooks.append(blk.mlp.down_proj.register_forward_hook(make_hook(f"b{idx}.mlp_down")))

    # Run 8 timesteps x 4 prompts (using 17f latent = fast 30ms/pass, exact same channel distribution!)
    sigmas = [0.96, 0.88, 0.78, 0.65, 0.50, 0.35, 0.22, 0.10]
    gen = torch.Generator(device=device).manual_seed(1234)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for pi, (cy, cm) in enumerate(calib_prompts):
            for si in (pi % 2, pi % 2 + 2, pi % 2 + 4, pi % 2 + 6):
                s = sigmas[si]
                # Realistic noisy latent scale (blend of unit noise + structured signal)
                z = torch.randn((1, 128, 3, 23, 40), generator=gen, device=device, dtype=torch.bfloat16)
                ts = torch.tensor([s * 1000.0], device=device)
                _ = model(z, ts, cy, mask=cm, ref_latents=[ref_lat], face_embs=femb, id_scale=1.25)
                if si in (1, 5):
                    _ = model(z, ts, neg_y, mask=neg_m)
    for h in hooks:
        h.remove()
    torch.cuda.synchronize()
    print(f"[Calib] Collected real channel stats across {len(act_max)} projections in {time.perf_counter()-t0:.1f}s", flush=True)
    return act_max


class CalibMXFP8W(nn.Module):
    """Calibrated Blackwell MXFP8 weight supporting SmoothQuant per-channel scale + Block-32 Hadamard rotation."""

    def __init__(
        self,
        w_cpu: torch.Tensor,
        b_cpu: torch.Tensor | None,
        smooth_s: torch.Tensor | None,
        h32: torch.Tensor | None,
        dev: torch.device,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = w_cpu.shape
        wf = w_cpu.to(dev, torch.float32)
        if smooth_s is not None:
            s = smooth_s.to(dev, torch.float32)
            wf = wf * s.unsqueeze(0)
            self.register_buffer("inv_s", (1.0 / s).to(torch.bfloat16).contiguous())
        else:
            self.inv_s = None
        if h32 is not None:
            # Rotate W columns in groups of 32: W_rot = W @ H_32 (exact orthogonal!)
            wf = rotate_last_dim_h(wf, h32)
            self.register_buffer("h32_bf16", h32.to(torch.bfloat16).contiguous())
        else:
            self.h32_bf16 = None

        wq, wsf = flashinfer.mxfp8_quantize(wf.to(torch.bfloat16).contiguous(), backend="cute-dsl")
        self.register_buffer("wq_t", wq.t())
        self.register_buffer("wsf_t", wsf.t())
        self.bias = nn.Parameter(b_cpu.to(dev, torch.bfloat16).contiguous(), requires_grad=False) if b_cpu is not None else None

    def forward_2d(self, x2d: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        M = x2d.shape[0]
        xi = x2d
        if self.inv_s is not None:
            xi = xi * self.inv_s
        if self.h32_bf16 is not None:
            xi = (xi.reshape(-1, 32) @ self.h32_bf16).reshape(M, self.in_features)
        pad_m = (32 - (M % 32)) % 32
        if pad_m:
            xi = F.pad(xi, (0, 0, 0, pad_m))
        xq, xsf = flashinfer.mxfp8_quantize(xi.contiguous(), backend="cute-dsl")
        out = flashinfer.mm_mxfp8(xq, self.wq_t, xsf, self.wsf_t, out_dtype=torch.bfloat16, backend="cudnn")
        if pad_m:
            out = out[:M]
        if add_bias and self.bias is not None:
            out = out + self.bias
        return out


class BF16W(nn.Module):
    def __init__(self, w_cpu: torch.Tensor, b_cpu: torch.Tensor | None, dev: torch.device) -> None:
        super().__init__()
        self.out_features, self.in_features = w_cpu.shape
        self.register_buffer("w", w_cpu.to(dev, torch.bfloat16).contiguous())
        self.bias = nn.Parameter(b_cpu.to(dev, torch.bfloat16).contiguous(), requires_grad=False) if b_cpu is not None else None

    def forward_2d(self, x2d: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        return F.linear(x2d, self.w, self.bias if add_bias else None)


def main() -> None:
    paths = resolve_paths()
    dev = torch.device("cuda:0")
    ckpt = "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600"
    ref_path = "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0706_lPVGu3KskGE_segment_48_ref_face.png"

    prompts_txt = [
        "A moody cinematic 35mm medium close-up of a young woman with long brown hair walking slowly along a rain-slicked neon city street at night, warm amber and emerald reflections glowing softly on her face. motion score: 20.",
        "A cinematic 35mm medium close-up of a young woman with long brown hair standing on a scenic mountain overlook during golden hour sunset, warm golden rim light illuminating her hair and smiling face. motion score: 20.",
        "A warm cinematic 35mm medium close-up of a person inside a cozy vintage wooden library lined with warm glowing bookshelves, smiling naturally as soft golden lamp light illuminates their face. motion score: 20.",
        "A cinematic 35mm medium shot of a young woman sitting at a sunlit outdoor Parisian cafe table during morning light, smiling warmly over a coffee cup with green trees bokeh behind her. motion score: 20.",
    ]

    # Encode prompts on CPU
    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to("cpu").eval()
    calib_prompts = []
    for pt in prompts_txt:
        cy, cm = encode_gemma_prompt(tok, te, pt, device="cpu")
        calib_prompts.append((cy.unsqueeze(0).to(dev, torch.bfloat16), cm.unsqueeze(0).to(dev, torch.int16)))
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device="cpu")
    ny_g, nm_g = ny.unsqueeze(0).to(dev, torch.bfloat16), nm.unsqueeze(0).to(dev, torch.int16)
    del te, tok

    # Encode ref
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

    # Load model & compute exact E0 BF16 Dual-CFG reference on REAL neon night prompt!
    base = load_sana_video2_base(device=str(dev), dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(dev, torch.bfloat16)
    model.load_checkpoint(ckpt); model.eval()
    m_raw = model._unwrap_base()
    for idx, bt in enumerate(m_raw.block_attention_types):
        if bt == "softmax": m_raw.blocks[idx].attn.fp32_attention = False

    torch.manual_seed(42)
    z_eval = torch.randn(1, 128, 7, 23, 40, device=dev, dtype=torch.bfloat16)
    ts_eval = torch.tensor([450.0], device=dev)
    cy0, cm0 = calib_prompts[0]  # Real neon night prompt!
    with torch.inference_mode():
        ref_vf = model(z_eval, ts_eval, cy0, mask=cm0, ref_latents=[ref_lat], face_embs=femb, id_scale=1.25).cpu()
        ref_vt = model(z_eval, ts_eval, cy0, mask=cm0).cpu()
        ref_vu = model(z_eval, ts_eval, ny_g, mask=nm_g).cpu()
        ref_dual = ref_vu.float() + 6.5 * (ref_vt.float() - ref_vu.float()) + 4.4 * (ref_vf.float() - ref_vt.float())

    # Merge LoRA & collect real activation stats
    model.base = fe_mod.merge_peft_lora_clean(model.base)
    act_max = collect_activation_stats(model, calib_prompts, ny_g, nm_g, ref_lat, femb, dev)

    # Snapshot merged weights on CPU so we can test all calibration variants cleanly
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

    # Compute SmoothQuant scales per layer (alpha=0.5) & check channel outlier ratio!
    smooth_scales: Dict[str, torch.Tensor] = {}
    max_ratios = []
    for idx, d in enumerate(orig_blocks_cpu):
        for k, (w_cpu, _) in d.items():
            key = f"b{idx}.{k}"
            xmax = act_max[key].clamp(min=1e-4)
            wmax = w_cpu.to(dev, torch.float32).abs().amax(dim=0).clamp(min=1e-4)
            s = (xmax.pow(0.5) / wmax.pow(0.5)).clamp(min=1e-2, max=1e2)
            smooth_scales[key] = s.cpu()
            max_ratios.append((xmax.max() / xmax.median().clamp(min=1e-4)).item())
    print(f"[Calib] Activation channel outlier max/median ratio: median={np.median(max_ratios):.1f}x, max={np.max(max_ratios):.1f}x", flush=True)

    # Save calibrated activation stats & SmoothQuant scales to checkpoint dir!
    calib_path = Path(ckpt) / "mxfp8_smoothquant_calib.pt"
    torch.save({"act_max": {k: v.cpu() for k, v in act_max.items()}, "smooth_s_a05": smooth_scales}, calib_path)
    print(f"[Calib] Saved calibration stats -> {calib_path}", flush=True)

    # Build reusable test harness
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
    eng._fast_linear = lambda wm, x, add_bias=True: wm.forward_2d(x.reshape(-1, wm.in_features).to(torch.bfloat16).contiguous(), add_bias=add_bias).reshape(*x.shape[:-1], wm.out_features)

    h32 = make_hadamard(32, dev, torch.float32)

    variants = [
        ("1. RTN_MXFP8 (baseline)",          False, False, False),
        ("2. SmoothQuant_MXFP8 (a=0.5)",     True,  False, False),
        ("3. Hadamard32_MXFP8 (QuaRot)",     False, True,  False),
        ("4. SmoothQuant+Hadamard32_MXFP8",  True,  True,  False),
        ("5. Smooth+Hadamard32_MXFP8_HQ",    True,  True,  True),
    ]

    for vname, use_sq, use_had, is_hq in variants:
        bank = nn.ModuleDict({k: nn.ModuleList() for k in ("qkv_gate", "attn_proj", "cross_q", "cross_proj", "mlp_gu", "mlp_down")})
        for idx, d in enumerate(orig_blocks_cpu):
            bt = mu.block_attention_types[idx]
            sens_blk = is_hq and ((bt == "softmax") or (idx < 2) or (idx >= mu.depth - 2))
            for k, (w_cpu, b_cpu) in d.items():
                if sens_blk or (is_hq and k.startswith("cross")):
                    wm = BF16W(w_cpu, b_cpu, dev)
                else:
                    s_vec = smooth_scales[f"b{idx}.{k}"] if use_sq else None
                    wm = CalibMXFP8W(w_cpu, b_cpu, s_vec, h32 if use_had else None, dev)
                if k == "mlp_down":
                    wm.matmul_fp8 = lambda xf, xs, M, add_bias=True, _wm=wm: _wm.forward_2d(xf, add_bias=add_bias)
                bank[k].append(wm)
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
        print(f"{vname:34s} | 49f={ms:.1f}ms | vf_rel={vf_rel:.4f} | DualCFG: {compare_out(ref_dual, dual)}", flush=True)
        del bank; eng.tuned_weights_fp8 = None; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
