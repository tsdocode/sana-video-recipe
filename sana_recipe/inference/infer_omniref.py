#!/usr/bin/env python3
"""Inference CLI for Single-Ref & Multi-Ref SANA-Video 2.0 5B (OmniRef V6 Recipe).

Examples:
  # Single-Ref (person):
  python -m sana_recipe.inference.infer_omniref \
    --ckpt /path/to/omniref_v6/step_0600 \
    --refs alice.jpg --ref-types face \
    --prompt "A cinematic 35mm shot of a young woman sipping iced coffee at a Saigon street cafe at golden hour..." \
    --output out_single.mp4

  # Multi-Ref (2 people + prop):
  python -m sana_recipe.inference.infer_omniref \
    --ckpt /path/to/omniref_multi/step_1000 \
    --refs alice.jpg bob.jpg guitar.png --ref-types face face object \
    --prompt "A cinematic shot of a woman and a man sitting together in a cozy acoustic cafe playing a wooden guitar..." \
    --output out_multi.mp4
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video
from insightface.app import FaceAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import (
    NEG_PROMPT,
    ReferencePreprocessor,
    decode_ltx_vae,
    encode_gemma_prompt,
    encode_ltx_vae,
    get_shifted_sigmas,
    resolve_paths,
    save_mp4_faststart,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate 720p Single-Ref or Multi-Ref video with SANA-Video 2.0 OmniRef.")
    p.add_argument("--ckpt", type=str, required=True, help="Trained OmniRef checkpoint dir")
    p.add_argument("--base-ckpt", type=str, default=None, help="Optional custom/merged base SANA-2.0 ckpt")
    p.add_argument("--refs", type=str, nargs="+", required=True, help="1..8 reference image paths")
    p.add_argument("--ref-types", type=str, nargs="*", default=None, help="Type per ref: face | object | scene (default: face)")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--height", type=int, default=736)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--num-frames", type=int, default=97, help="Must satisfy (num_frames - 1) % 8 == 0")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--flow-shift", type=float, default=7.0, help="Matches training shift (7.0 gives 3x more face-lock steps than 12.0)")
    p.add_argument("--cfg-txt", type=float, default=6.5)
    p.add_argument("--cfg-ref", type=float, default=4.4)
    p.add_argument("--handoff-sigma", type=float, default=0.30, help="Base Detail Handoff for last 3-4 steps")
    p.add_argument("--id-scale", type=float, default=1.25)
    p.add_argument("--ref-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    paths = resolve_paths()
    device = "cuda:0"
    t0 = time.perf_counter()

    ref_types = args.ref_types if args.ref_types else ["face"] * len(args.refs)
    if len(ref_types) < len(args.refs):
        ref_types = ref_types + ["face"] * (len(args.refs) - len(ref_types))

    # 1) Encode prompt with Gemma-2-2B-IT (supports English AND Vietnamese!)
    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    prompt_str = args.prompt if "motion score:" in args.prompt else f"{args.prompt} motion score: 20."
    cond_y, cond_m = encode_gemma_prompt(tok, te, prompt_str, device=device)
    neg_y, neg_m = encode_gemma_prompt(tok, te, NEG_PROMPT, device=device)
    del te, tok
    torch.cuda.empty_cache()

    # 2) Preprocess & encode 1..K visual refs + extract ArcFace embeddings for all face refs
    preproc = ReferencePreprocessor(device=device, load_face_parser=("face" in ref_types))
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()

    ref_lats, face_embs = [], []
    for rp, rt in zip(args.refs, ref_types):
        bgr = cv2.imread(rp)
        assert bgr is not None, f"Could not read reference image: {rp}"
        if rt == "face":
            faces = app.get(bgr)
            if faces:
                best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                face_embs.append(best.normed_embedding.astype(np.float32))
                clean = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=args.ref_size)
            else:
                clean = preproc.process_face_bgr(bgr, face_bbox=None, out_size=args.ref_size)
        else:
            clean = preproc.process_object_or_scene_bgr(bgr, out_size=args.ref_size)
        ref_lats.append(encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(clean, device=device)).cpu())

    del preproc, app
    vae.to("cpu")
    torch.cuda.empty_cache()

    # 3) Load OmniRef model & sample with DPM-2M + Dual-CFG + Base Detail Handoff
    base = load_sana_video2_base(ckpt_path=args.base_ckpt, device=device, dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)
    model.load_checkpoint(args.ckpt)
    model.eval()

    lat_t, lat_h, lat_w = (args.num_frames - 1) // 8 + 1, args.height // 32, args.width // 32
    sigmas = get_shifted_sigmas(args.steps, args.flow_shift, torch.device(device))
    cy_g, cm_g = cond_y.unsqueeze(0).to(device, torch.bfloat16), cond_m.unsqueeze(0).to(device, torch.int16)
    ny_g, nm_g = neg_y.unsqueeze(0).to(device, torch.bfloat16), neg_m.unsqueeze(0).to(device, torch.int16)
    rl_g = [r.to(device) for r in ref_lats]
    femb_g = torch.from_numpy(np.stack(face_embs, axis=0)).unsqueeze(0).to(device, torch.bfloat16) if face_embs else None

    z = torch.randn((1, 128, lat_t, lat_h, lat_w), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(args.seed))
    prev_v = prev_dt = None
    with torch.inference_mode():
        for si in range(args.steps):
            sc, sn = sigmas[si], sigmas[si + 1]
            dt = sn - sc
            ts = (sc * 1000.0).view(1)
            z_bf = z.to(torch.bfloat16)
            if args.handoff_sigma > 0.0 and float(sc.item()) <= args.handoff_sigma:
                with model.base.disable_adapter():
                    v_u = model(z_bf, ts, ny_g, mask=nm_g).float()
                    v_t = model(z_bf, ts, cy_g, mask=cm_g).float()
                v = v_u + args.cfg_txt * (v_t - v_u)
                prev_v = None
            else:
                v_u = model(z_bf, ts, ny_g, mask=nm_g).float()
                v_t = model(z_bf, ts, cy_g, mask=cm_g).float()
                v_f = model(z_bf, ts, cy_g, mask=cm_g, ref_latents=rl_g, face_embs=femb_g, id_scale=args.id_scale).float()
                v = v_u + args.cfg_txt * (v_t - v_u) + args.cfg_ref * (v_f - v_t)

            if prev_v is not None:
                r = (dt / prev_dt).clamp(0.1, 2.5)
                v_step = (1.0 + 0.5 * r) * v - 0.5 * r * prev_v
            else:
                v_step = v
            z = z + dt * v_step
            prev_v, prev_dt = v, dt

    del model, base
    torch.cuda.empty_cache()
    vae.to(device)
    vid = decode_ltx_vae(vae, z.to(torch.bfloat16))
    save_mp4_faststart(vid, args.output, fps=args.fps)
    print(f"=== DONE in {time.perf_counter()-t0:.1f}s -> {args.output} ({vid.shape}) ===", flush=True)


if __name__ == "__main__":
    main()
