#!/usr/bin/env python3
"""Verify x_embedder.proj Base-Handoff fix + 100% Lossless BF16 FastEngine vs E0 (109.4s)!

Compares side-by-side against saved E0 (`no_tc_E0_bf16_50s_dual_exact.mp4`) on the EXACT same neon night scene:
  - F0: 100% Lossless BF16 FastEngine + fixed base_x_embedder_proj, 50s Dual-CFG, 0% TC  (~72s vs 109.4s -> pixel-identical to E0!)
  - F1: Fixed FP8 FastEngine + fixed base_x_embedder_proj, 50s Dual-CFG, 0% TC           (~50s -> checks if veil was x_embedder bug or FP8!)
  - F2: 100% Lossless BF16 FastEngine + fixed base_x_embedder_proj, 36s Dual-CFG, 0% TC  (~52s -> 0% quant, 2.1x faster than E0!)
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video
from insightface.app import FaceAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/sang/work/sana-video-recipe")
from sana_recipe.inference.fast_engine import FastNVFP4Engine, fast_sample_dpm2m
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import (
    NEG_PROMPT,
    ReferencePreprocessor,
    decode_ltx_vae,
    encode_gemma_prompt,
    encode_ltx_vae,
    resolve_paths,
    save_mp4_faststart,
)


def read_mp4_rgb(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames, axis=0)


def score_single(app: FaceAnalysis, vid: np.ndarray, ref_emb: np.ndarray) -> dict:
    idxs = np.linspace(0, len(vid) - 1, min(12, len(vid)), dtype=int)
    sims, sharps = [], []
    for idx in idxs:
        bgr = cv2.cvtColor(vid[idx], cv2.COLOR_RGB2BGR)
        sharps.append(float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
        faces = app.get(bgr)
        if faces:
            best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            sims.append(float(np.dot(ref_emb, best.normed_embedding)))
    return {
        "arcface_mean": round(float(np.mean(sims)), 4) if sims else 0.0,
        "arcface_max": round(float(np.max(sims)), 4) if sims else 0.0,
        "sharp": round(float(np.mean(sharps)), 1),
    }


def main() -> None:
    paths = resolve_paths()
    device = torch.device("cuda:0")
    out_root = Path("/home/sang/work")
    ckpt = "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600"
    ref_path = "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0706_lPVGu3KskGE_segment_48_ref_face.png"
    prompt = (
        "A moody cinematic 35mm medium close-up of a young woman with long brown hair walking slowly along a "
        "rain-slicked neon city street at night, warm amber and emerald reflections glowing softly on her face, "
        "gentle handheld camera movement, shallow depth of field, natural realistic skin texture. motion score: 20."
    )

    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to("cpu").eval()
    cy, cm = encode_gemma_prompt(tok, te, prompt, device="cpu")
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device="cpu")
    cy_g, cm_g = cy.unsqueeze(0).to(device, torch.bfloat16), cm.unsqueeze(0).to(device, torch.int16)
    ny_g, nm_g = ny.unsqueeze(0).to(device, torch.bfloat16), nm.unsqueeze(0).to(device, torch.int16)
    del te, tok

    preproc = ReferencePreprocessor(device="cpu", load_face_parser=True)
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()

    bgr = cv2.imread(ref_path)
    best = max(app.get(bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    ref_emb = best.normed_embedding.astype(np.float32)
    clean_ref = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=512)
    ref_lat = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(clean_ref, device=str(device))).to(device, torch.bfloat16)
    femb_g = torch.from_numpy(ref_emb).view(1, 1, 512).to(device, torch.bfloat16)
    del preproc
    vae.to("cpu")
    torch.cuda.empty_cache()

    z_runs = []

    # 1. F0 (50s) & F2 (36s): 100% LOSSLESS BF16 FastEngine with fixed base_x_embedder_proj!
    base = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)
    model.load_checkpoint(ckpt); model.eval()
    eng_bf = FastNVFP4Engine(model, precision="bf16", compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True)
    # Warmup
    zt = torch.randn(1, 128, 7, 23, 40, device=device, dtype=torch.bfloat16)
    ts0 = torch.tensor([500.0], device=device)
    _ = eng_bf(zt, ts0, cy_g, mask=cm_g, ref_latents=[ref_lat], face_embs=femb_g, id_scale=1.25)
    _ = eng_bf(zt, ts0, ny_g, mask=nm_g)
    torch.cuda.synchronize()

    for tag, steps in [("F0_lossless_bf16_50s", 50), ("F2_lossless_bf16_36s", 36)]:
        z_out, st = fast_sample_dpm2m(
            eng_bf, (1, 128, 7, 23, 40), cy_g, cm_g, ny_g, nm_g,
            ref_latents=[ref_lat], face_embs=femb_g, steps=steps, flow_shift=7.0,
            cfg_mode="dual", cfg_text=6.5, cfg_id=4.4, id_scale=1.25, handoff_sigma=0.30,
            teacache_thresh=0.0, seed=42, device=device,
        )
        z_runs.append((tag, st["dit_s"], z_out.cpu()))
    del eng_bf, model, base; gc.collect(); torch.cuda.empty_cache()

    # 2. F1 (50s): Fixed FP8 FastEngine with fixed base_x_embedder_proj!
    base2 = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    model2 = SanaVideo2OmniRef(base2).to(device=device, dtype=torch.bfloat16)
    model2.load_checkpoint(ckpt); model2.eval()
    eng_f8 = FastNVFP4Engine(model2, precision="fp8", compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True)
    _ = eng_f8(zt, ts0, cy_g, mask=cm_g, ref_latents=[ref_lat], face_embs=femb_g, id_scale=1.25)
    _ = eng_f8(zt, ts0, ny_g, mask=nm_g)
    _ = eng_f8(zt, ts0, cy_g, mask=cm_g, use_base=True)
    torch.cuda.synchronize()

    z_f1, st_f1 = fast_sample_dpm2m(
        eng_f8, (1, 128, 7, 23, 40), cy_g, cm_g, ny_g, nm_g,
        ref_latents=[ref_lat], face_embs=femb_g, steps=50, flow_shift=7.0,
        cfg_mode="dual", cfg_text=6.5, cfg_id=4.4, id_scale=1.25, handoff_sigma=0.30,
        teacache_thresh=0.0, seed=42, device=device,
    )
    z_runs.insert(1, ("F1_fixed_fp8_50s", st_f1["dit_s"], z_f1.cpu()))
    del eng_f8, model2, base2; gc.collect(); torch.cuda.empty_cache()

    vae.to(device)
    vid_e0 = read_mp4_rgb(str(out_root / "no_tc_E0_bf16_50s_dual_exact.mp4"))
    met_e0 = score_single(app, vid_e0, ref_emb)
    all_vids = [("E0_exact_orig_109s", 109.4, met_e0["arcface_mean"], met_e0["arcface_max"], met_e0["sharp"], vid_e0)]

    for tag, dit_s, zl in z_runs:
        tv = time.perf_counter()
        vid = decode_ltx_vae(vae, zl.to(device, torch.bfloat16))
        torch.cuda.synchronize()
        vae_s = round(time.perf_counter() - tv, 2)
        tot = round(dit_s + vae_s, 2)
        mp4 = out_root / f"fixed_e0_{tag}.mp4"
        save_mp4_faststart(vid, str(mp4), fps=24)
        met = score_single(app, vid, ref_emb)
        print(f"[{tag}] total={tot:.2f}s (DiT={dit_s:.2f}s + VAE={vae_s:.2f}s) | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f} | sh={met['sharp']:.1f}", flush=True)
        all_vids.append((tag, tot, met["arcface_mean"], met["arcface_max"], met["sharp"], vid))

    # Build 2x2 grid & 2x2 side-by-side MP4: E0 vs F0 (Lossless BF16 50s) vs F1 (Fixed FP8 50s) vs F2 (Lossless BF16 36s)
    tiles = []
    for tag, tot, im, ix, sh, v in all_vids:
        t = cv2.resize(cv2.cvtColor(v[len(v) // 2], cv2.COLOR_RGB2BGR), (640, 368))
        cv2.rectangle(t, (0, 0), (640, 44), (15, 15, 15), -1)
        cv2.putText(t, f"{tag} | {tot:.1f}s | ID={im:.3f}/{ix:.3f} | sh={sh:.0f}", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    cv2.imwrite(str(out_root / "fixed_e0_compare_grid.png"), np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])]))

    comp = []
    for fi in range(min(len(x[5]) for x in all_vids)):
        ps = []
        for tag, tot, im, _, _, v in all_vids:
            p = cv2.resize(v[fi], (640, 368))
            cv2.rectangle(p, (0, 0), (640, 36), (15, 15, 15), -1)
            cv2.putText(p, f"{tag} | {tot:.1f}s | ID={im:.3f}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
            ps.append(p)
        comp.append(np.vstack([np.hstack([ps[0], ps[1]]), np.hstack([ps[2], ps[3]])]))
    save_mp4_faststart(np.stack(comp, axis=0), str(out_root / "fixed_e0_compare_2x2.mp4"), fps=24)
    print("DONE -> /home/sang/work/fixed_e0_compare_grid.png & fixed_e0_compare_2x2.mp4", flush=True)


if __name__ == "__main__":
    main()
