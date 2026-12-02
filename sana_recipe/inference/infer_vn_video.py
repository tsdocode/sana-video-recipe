#!/usr/bin/env python3
"""Inference CLI for Track 3: Vietnamese Video LoRA on SANA-Video 2.0 5B (supports VI & EN prompts, 16:9 & 9:16)."""

from __future__ import annotations

import argparse
import time

import torch
from diffusers import AutoencoderKLLTX2Video
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_recipe.models import SanaVideo2DomainLoRA, load_sana_video2_base
from sana_recipe.utils import (
    NEG_PROMPT,
    decode_ltx_vae,
    encode_gemma_prompt,
    get_shifted_sigmas,
    resolve_paths,
    save_mp4_faststart,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Vietnamese 720p videos with SANA-Video 2.0 VN LoRA.")
    p.add_argument("--lora-dir", type=str, default=None, help="Trained VN Video LoRA dir (omit for stock Base SANA-2.0)")
    p.add_argument("--prompt", type=str, required=True, help="Vietnamese or English prompt")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--aspect", choices=["16:9", "9:16"], default="16:9", help="16:9=1280x736, 9:16=736x1280")
    p.add_argument("--num-frames", type=int, default=97)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--flow-shift", type=float, default=10.0)
    p.add_argument("--cfg-scale", type=float, default=7.5)
    p.add_argument("--handoff-sigma", type=float, default=0.0, help="Optional Base Detail Handoff (e.g. 0.25)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    height, width = (736, 1280) if args.aspect == "16:9" else (1280, 736)
    paths = resolve_paths()
    device = "cuda:0"
    t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    prompt_str = args.prompt if "motion score:" in args.prompt else f"{args.prompt} motion score: 20."
    cond_y, cond_m = encode_gemma_prompt(tok, te, prompt_str, device=device)
    neg_y, neg_m = encode_gemma_prompt(tok, te, NEG_PROMPT, device=device)
    del te, tok
    torch.cuda.empty_cache()

    base = load_sana_video2_base(device=device, dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2DomainLoRA(base).to(device=device, dtype=torch.bfloat16)
    if args.lora_dir:
        model.load_checkpoint(args.lora_dir)
        print(f"[infer_vn_video] Loaded VN LoRA: {args.lora_dir}", flush=True)
    model.eval()

    lat_t, lat_h, lat_w = (args.num_frames - 1) // 8 + 1, height // 32, width // 32
    sigmas = get_shifted_sigmas(args.steps, args.flow_shift, torch.device(device))
    cy_g, cm_g = cond_y.unsqueeze(0).to(device, torch.bfloat16), cond_m.unsqueeze(0).to(device, torch.int16)
    ny_g, nm_g = neg_y.unsqueeze(0).to(device, torch.bfloat16), neg_m.unsqueeze(0).to(device, torch.int16)

    z = torch.randn((1, 128, lat_t, lat_h, lat_w), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(args.seed))
    prev_v = prev_dt = None
    with torch.inference_mode():
        for si in range(args.steps):
            sc, sn = sigmas[si], sigmas[si + 1]
            dt = sn - sc
            ts = (sc * 1000.0).view(1)
            z_bf = z.to(torch.bfloat16)
            use_base = args.lora_dir and args.handoff_sigma > 0.0 and float(sc.item()) <= args.handoff_sigma
            if use_base:
                with model.base.disable_adapter():
                    v_u = model(z_bf, ts, ny_g, mask=nm_g).float()
                    v_t = model(z_bf, ts, cy_g, mask=cm_g).float()
                prev_v = None
            else:
                v_u = model(z_bf, ts, ny_g, mask=nm_g).float()
                v_t = model(z_bf, ts, cy_g, mask=cm_g).float()
            v = v_u + args.cfg_scale * (v_t - v_u)
            if prev_v is not None:
                r = (dt / prev_dt).clamp(0.1, 2.5)
                v_step = (1.0 + 0.5 * r) * v - 0.5 * r * prev_v
            else:
                v_step = v
            z = z + dt * v_step
            prev_v, prev_dt = v, dt

    del model, base
    torch.cuda.empty_cache()
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    vid = decode_ltx_vae(vae, z.to(torch.bfloat16))
    save_mp4_faststart(vid, args.output, fps=args.fps)
    print(f"=== DONE in {time.perf_counter()-t0:.1f}s -> {args.output} ({vid.shape}) ===", flush=True)


if __name__ == "__main__":
    main()
