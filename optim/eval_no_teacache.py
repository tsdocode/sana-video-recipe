#!/usr/bin/env python3
"""Controlled ZERO-TeaCache A/B test on the EXACT rainy neon night street prompt!

Compares apples-to-apples (same seed=42, same Woman 3 ref, 1280x736 x 49f @ 24fps, ZERO TeaCache, FULL 3-NFE Dual-CFG):
  - E0: Exact Lossless BF16 (merged LoRA + BF16 Softmax), 50 steps Dual-CFG  -> Gold reference!
  - E1: Fused Blackwell FP8, 50 steps Dual-CFG, TeaCache=OFF                 -> Tests pure FP8 vs BF16!
  - E2: Fused Blackwell FP8, 36 steps Dual-CFG, TeaCache=OFF                 -> ~34s (49f)!
  - E3: Hybrid NVFP4(cudnn)->FP8 (sigma<=0.88), 36 steps Dual-CFG, TC=OFF    -> ~27s (49f)!
"""

from __future__ import annotations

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
    get_shifted_sigmas,
    resolve_paths,
    save_mp4_faststart,
)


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
    diffs = [float(np.abs(vid[i + 1].astype(np.float32) - vid[i].astype(np.float32)).mean()) for i in range(len(vid) - 1)]
    return {
        "arcface_mean": round(float(np.mean(sims)), 4) if sims else 0.0,
        "arcface_max": round(float(np.max(sims)), 4) if sims else 0.0,
        "sharp": round(float(np.mean(sharps)), 1),
        "motion": round(float(np.mean(diffs)), 2) if diffs else 0.0,
    }


def main() -> None:
    paths = resolve_paths()
    device = torch.device("cuda:0")
    out_root = Path("/home/sang/work")
    ckpt = "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600"
    ref_path = "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0706_lPVGu3KskGE_segment_48_ref_face.png"

    # Same neon night rain scene anh tested, with clear subject description so it doesn't swap gender/ethnicity
    prompt = (
        "A moody cinematic 35mm medium close-up of a young woman with long brown hair walking slowly along a "
        "rain-slicked neon city street at night, warm amber and emerald reflections glowing softly on her face, "
        "gentle handheld camera movement, shallow depth of field, natural realistic skin texture. motion score: 20."
    )

    # 1. Encode prompt on CPU (saves VRAM!)
    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to("cpu").eval()
    cy, cm = encode_gemma_prompt(tok, te, prompt, device="cpu")
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device="cpu")
    cy_g, cm_g = cy.unsqueeze(0).to(device, torch.bfloat16), cm.unsqueeze(0).to(device, torch.int16)
    ny_g, nm_g = ny.unsqueeze(0).to(device, torch.bfloat16), nm.unsqueeze(0).to(device, torch.int16)
    del te, tok

    # 2. Preprocess ref & encode with LTX-2.3 VAE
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

    # 3. E0: Exact 100% Lossless BF16 (50 steps, full Dual 3-NFE, ZERO TeaCache, ZERO quant!)
    base = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)
    model.load_checkpoint(ckpt)
    model.eval()
    m_raw = model._unwrap_base()
    for idx, bt in enumerate(m_raw.block_attention_types):
        if bt == "softmax":
            m_raw.blocks[idx].attn.fp32_attention = False

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    sigmas = get_shifted_sigmas(50, 7.0, device)
    z = torch.randn((1, 128, 7, 23, 40), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(42))
    prev_v = prev_dt = None
    with torch.inference_mode():
        for si in range(50):
            sc, sn = sigmas[si], sigmas[si + 1]
            dt = sn - sc
            ts = (sc * 1000.0).view(1)
            z_bf = z.to(torch.bfloat16)
            if float(sc.item()) <= 0.30:
                with model.base.disable_adapter():
                    v_u = model(z_bf, ts, ny_g, mask=nm_g).float()
                    v_t = model(z_bf, ts, cy_g, mask=cm_g).float()
                v = v_u + 6.5 * (v_t - v_u)
                prev_v = None
            else:
                v_u = model(z_bf, ts, ny_g, mask=nm_g).float()
                v_t = model(z_bf, ts, cy_g, mask=cm_g).float()
                v_f = model(z_bf, ts, cy_g, mask=cm_g, ref_latents=[ref_lat], face_embs=femb_g, id_scale=1.25).float()
                v = v_u + 6.5 * (v_t - v_u) + 4.4 * (v_f - v_t)
            if prev_v is not None:
                r = (dt / prev_dt).clamp(0.1, 2.5)
                v_step = (1.0 + 0.5 * r) * v - 0.5 * r * prev_v
            else:
                v_step = v
            z = z + dt * v_step
            prev_v, prev_dt = v, dt
    torch.cuda.synchronize()
    dit_bf16 = round(time.perf_counter() - t0, 2)
    z_e0 = z.cpu()

    # 4. Now convert the SAME loaded model into FastNVFP4Engine (NVFP4 + FP8 + Base-FP8, ZERO TeaCache!)
    eng = FastNVFP4Engine(
        model, precision="nvfp4_fp8", compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True, nvfp4_backend="cudnn"
    )
    # Warmup 49f
    zt = torch.randn(1, 128, 7, 23, 40, device=device, dtype=torch.bfloat16)
    ts0 = torch.tensor([500.0], device=device)
    for sp in ("nvfp4", "fp8"):
        _ = eng(zt, ts0, cy_g, mask=cm_g, ref_latents=[ref_lat], face_embs=femb_g, id_scale=1.25, step_precision=sp)
        _ = eng(zt, ts0, ny_g, mask=nm_g, step_precision=sp)
    _ = eng(zt, ts0, cy_g, mask=cm_g, use_base=True, step_precision="fp8")
    torch.cuda.synchronize()

    fast_cfgs = [
        dict(tag="E1_fp8_50s_dual_noTC", steps=50, fp8_sigma=1.01),
        dict(tag="E2_fp8_36s_dual_noTC", steps=36, fp8_sigma=1.01),
        dict(tag="E3_nvfp4fp8_36s_dual_noTC", steps=36, fp8_sigma=0.88),
    ]
    z_list = [("E0_bf16_50s_dual_exact", dit_bf16, z_e0)]
    for cfg in fast_cfgs:
        z_out, stats = fast_sample_dpm2m(
            eng,
            lat_shape=(1, 128, 7, 23, 40),
            y_pos=cy_g,
            m_pos=cm_g,
            y_neg=ny_g,
            m_neg=nm_g,
            ref_latents=[ref_lat],
            face_embs=femb_g,
            steps=cfg["steps"],
            flow_shift=7.0,
            cfg_mode="dual",
            cfg_text=6.5,
            cfg_id=4.4,
            id_scale=1.25,
            handoff_sigma=0.30,
            fp8_polish_sigma=cfg["fp8_sigma"],
            teacache_thresh=0.0,  # ZERO TeaCache!
            seed=42,
            device=device,
        )
        z_list.append((cfg["tag"], stats["dit_s"], z_out.cpu()))

    del eng, model, base
    torch.cuda.empty_cache()
    vae.to(device)

    results, tiles, vids = [], [], []
    for tag, dit_s, zl in z_list:
        torch.cuda.synchronize()
        tv = time.perf_counter()
        vid = decode_ltx_vae(vae, zl.to(device, torch.bfloat16))
        torch.cuda.synchronize()
        vae_s = round(time.perf_counter() - tv, 2)
        total_s = round(dit_s + vae_s, 2)
        mp4 = out_root / f"no_tc_{tag}.mp4"
        save_mp4_faststart(vid, str(mp4), fps=24)
        met = score_single(app, vid, ref_emb)
        results.append({"tag": tag, "dit_s": dit_s, "vae_s": vae_s, "total_s": total_s, **met, "mp4": str(mp4)})
        print(f"[{tag}] total={total_s:.2f}s (DiT={dit_s:.2f}s + VAE={vae_s:.2f}s) | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f} | sh={met['sharp']:.1f} | mot={met['motion']:.2f}", flush=True)

        tile = cv2.resize(cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR), (640, 368))
        cv2.rectangle(tile, (0, 0), (640, 44), (15, 15, 15), -1)
        cv2.putText(tile, f"{tag} | {total_s:.1f}s | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f} | sh={met['sharp']:.0f}", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        tile[368 - 120 : 368 - 8, 8 : 120] = cv2.resize(clean_ref, (112, 112))
        cv2.rectangle(tile, (8, 368 - 120), (120, 368 - 8), (0, 255, 160), 2)
        tiles.append(tile)
        vids.append((tag, total_s, met["arcface_mean"], vid))

    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    cv2.imwrite(str(out_root / "no_tc_compare_grid.png"), grid)

    # 2x2 side-by-side comparison MP4 so anh sees motion & quality simultaneously!
    comp = []
    for fi in range(49):
        ps = []
        for tag, ts_s, idm, v in vids:
            p = cv2.resize(v[fi], (640, 368))
            cv2.rectangle(p, (0, 0), (640, 36), (15, 15, 15), -1)
            cv2.putText(p, f"{tag} | {ts_s:.1f}s | ID={idm:.3f}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
            ps.append(p)
        comp.append(np.vstack([np.hstack([ps[0], ps[1]]), np.hstack([ps[2], ps[3]])]))
    save_mp4_faststart(np.stack(comp, axis=0), str(out_root / "no_tc_compare_2x2.mp4"), fps=24)
    Path("/home/sang/work/sana-video-recipe/optim/eval_no_teacache_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("DONE -> /home/sang/work/no_tc_compare_grid.png & no_tc_compare_2x2.mp4", flush=True)


if __name__ == "__main__":
    main()
