#!/usr/bin/env python3
"""End-to-End 720p Video Quality & Speed Qualification for Blackwell sm_120 NVFP4 FastEngine!

Compares 4 NVFP4 recipes on Track 1 Single-Ref OmniRef V6 (`step_0600`) with an unseen held-out face:
  - A0: 97f, 50 steps, Dual 3-NFE, handoff=0.30, TeaCache=off   (~55s vs 252s BF16 baseline -> pure NVFP4 fidelity check!)
  - A1: 97f, 28 steps, 2-NFE CFG,  handoff=0.30, TeaCache=off   (~20s!)
  - A2: 97f, 24 steps, 2-NFE CFG,  handoff=0.30, TeaCache=0.10  (~13-15s -> MiniMax H3 speed!)
  - A3: 49f, 24 steps, 2-NFE CFG,  handoff=0.30, TeaCache=off   (~9-10s!)

Exports faststart MP4s directly to /home/sang/work/fast_nvfp4_*.mp4 + side-by-side comparison grid & video!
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
    resolve_paths,
    save_mp4_faststart,
)


def score_single_video(app: FaceAnalysis, vid: np.ndarray, ref_emb: np.ndarray) -> dict:
    idxs = np.linspace(0, len(vid) - 1, min(12, len(vid)), dtype=int)
    sims, sharps = [], []
    for idx in idxs:
        bgr = cv2.cvtColor(vid[idx], cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        faces = app.get(bgr)
        if faces:
            best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            sims.append(float(np.dot(ref_emb, best.normed_embedding)))
    diffs = [float(np.abs(vid[i + 1].astype(np.float32) - vid[i].astype(np.float32)).mean()) for i in range(len(vid) - 1)]
    return {
        "arcface_mean": round(float(np.mean(sims)), 4) if sims else 0.0,
        "arcface_max": round(float(np.max(sims)), 4) if sims else 0.0,
        "det_rate": round(len(sims) / len(idxs), 3),
        "sharp": round(float(np.mean(sharps)), 1),
        "motion": round(float(np.mean(diffs)), 2) if diffs else 0.0,
    }


def main() -> None:
    paths = resolve_paths()
    device = torch.device("cuda:0")
    ckpt = "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600"
    val_manifest = "/mnt/share_sang/datasets/heldout_val_benchmark/val_videos.jsonl"
    out_root = Path("/home/sang/work")

    # Pick held-out unseen subject (Woman 3, same unseen benchmark pool)
    val_recs = [json.loads(l) for l in open(val_manifest, encoding="utf-8") if l.strip()]
    seen, people = set(), []
    for r in sorted(val_recs, key=lambda x: (bool(x.get("is_cross_shot")), -abs(float(x.get("face_px", 0.0)) - 190.0)), reverse=True):
        if r["video_id"] in seen:
            continue
        seen.add(r["video_id"])
        people.append(r)
        if len(people) >= 4:
            break
    subj = people[3]
    ref_path = subj["ref_paths"][0]
    prompt = (
        "A cinematic 35mm medium close-up of a young woman with long brown hair sitting at a sunlit "
        "outdoor Parisian cafe table during golden hour, gently turning her head and smiling warmly "
        "over a ceramic coffee cup while warm dappled sunlight filters through green trees behind her. "
        "Natural realistic skin texture, shallow depth of field, gentle smooth camera push-in. motion score: 20."
    )
    print(f"Subject: {subj['video_id']} | ref={ref_path}", flush=True)

    # 1. Encode prompt once (Gemma-2-2B-IT)
    t_enc = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    cy, cm = encode_gemma_prompt(tok, te, prompt, device=str(device))
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device=str(device))
    cy_g, cm_g = cy.unsqueeze(0).to(device, torch.bfloat16), cm.unsqueeze(0).to(device, torch.int16)
    ny_g, nm_g = ny.unsqueeze(0).to(device, torch.bfloat16), nm.unsqueeze(0).to(device, torch.int16)
    del te, tok
    torch.cuda.empty_cache()
    print(f"Encoded prompt in {time.perf_counter()-t_enc:.2f}s", flush=True)

    # 2. Preprocess ref & extract ArcFace + VAE latent (keep VAE resident in VRAM! NVFP4 DiT only uses ~5.5 GB!)
    preproc = ReferencePreprocessor(device=str(device), load_face_parser=True)
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()

    bgr = cv2.imread(ref_path)
    assert bgr is not None, f"Missing ref: {ref_path}"
    faces = app.get(bgr)
    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    ref_emb = best.normed_embedding.astype(np.float32)
    clean_ref = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=512)
    ref_lat = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(clean_ref, device=str(device))).to(device, torch.bfloat16)
    femb_g = torch.from_numpy(ref_emb).view(1, 1, 512).to(device, torch.bfloat16)
    del preproc
    torch.cuda.empty_cache()

    # 3. Load OmniRef V6 & wrap in Blackwell sm_120 FastNVFP4Engine (with zero-cost Base Detail Handoff!)
    base = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)
    model.load_checkpoint(ckpt)
    model.eval()
    engine = FastNVFP4Engine(model, compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True)

    # 4. Warm up torch.compile graphs for 97f (t=13) & 49f (t=7), with & without refs (server steady state!)
    t_w = time.perf_counter()
    for lt in (13, 7):
        zt = torch.randn(1, 128, lt, 23, 40, device=device, dtype=torch.bfloat16)
        ts0 = torch.tensor([500.0], device=device)
        _ = engine(zt, ts0, cy_g, mask=cm_g, ref_latents=[ref_lat], face_embs=femb_g, id_scale=1.25)
        _ = engine(zt, ts0, ny_g, mask=nm_g)
        _ = engine(zt, ts0, cy_g, mask=cm_g, use_base=True)
    torch.cuda.synchronize()
    print(f"Warmed up compiled NVFP4 graphs (97f & 49f) in {time.perf_counter()-t_w:.1f}s | VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)

    configs = [
        dict(tag="A0_97f_50s_dual", num_frames=97, steps=50, cfg_mode="dual", teacache=0.0, handoff=0.30, cfg_2nfe=5.5),
        dict(tag="A1_97f_28s_2nfe", num_frames=97, steps=28, cfg_mode="2nfe", teacache=0.0, handoff=0.30, cfg_2nfe=5.5),
        dict(tag="A2_97f_24s_2nfe_tc10", num_frames=97, steps=24, cfg_mode="2nfe", teacache=0.10, handoff=0.30, cfg_2nfe=5.5),
        dict(tag="A3_49f_24s_2nfe", num_frames=49, steps=24, cfg_mode="2nfe", teacache=0.0, handoff=0.30, cfg_2nfe=5.5),
    ]

    results = []
    grid_tiles = []
    vids_97f = []

    for cfg in configs:
        lt = (cfg["num_frames"] - 1) // 8 + 1
        z_out, stats = fast_sample_dpm2m(
            engine,
            lat_shape=(1, 128, lt, 23, 40),
            y_pos=cy_g,
            m_pos=cm_g,
            y_neg=ny_g,
            m_neg=nm_g,
            ref_latents=[ref_lat],
            face_embs=femb_g,
            steps=cfg["steps"],
            flow_shift=7.0,
            cfg_mode=cfg["cfg_mode"],
            cfg_text=6.5,
            cfg_id=4.4,
            cfg_2nfe=cfg["cfg_2nfe"],
            id_scale=1.25,
            handoff_sigma=cfg["handoff"],
            teacache_thresh=cfg["teacache"],
            seed=42,
            device=device,
        )
        torch.cuda.synchronize()
        t_vae = time.perf_counter()
        vid = decode_ltx_vae(vae, z_out.to(torch.bfloat16))
        torch.cuda.synchronize()
        vae_s = round(time.perf_counter() - t_vae, 2)
        total_s = round(stats["dit_s"] + vae_s, 2)

        mp4_path = out_root / f"fast_nvfp4_{cfg['tag']}.mp4"
        save_mp4_faststart(vid, str(mp4_path), fps=24)
        metrics = score_single_video(app, vid, ref_emb)

        row = {
            "tag": cfg["tag"],
            "frames": cfg["num_frames"],
            "steps": cfg["steps"],
            "cfg_mode": cfg["cfg_mode"],
            "teacache": cfg["teacache"],
            "dit_s": stats["dit_s"],
            "vae_s": vae_s,
            "total_s": total_s,
            "nfe_exec": stats["nfe_executed"],
            "nfe_skip": stats["nfe_skipped"],
            "ms_per_nfe": stats["ms_per_exec_nfe"],
            **metrics,
            "mp4": str(mp4_path),
        }
        results.append(row)
        print(
            f"[{cfg['tag']}] total={total_s:.2f}s (DiT={stats['dit_s']:.2f}s + VAE={vae_s:.2f}s) | "
            f"NFE={stats['nfe_executed']}/{stats['nfe_total']} ({stats['ms_per_exec_nfe']:.1f}ms) | "
            f"ArcFace={metrics['arcface_mean']:.3f} (max={metrics['arcface_max']:.3f}) | "
            f"sharp={metrics['sharp']:.1f} | motion={metrics['motion']:.2f}",
            flush=True,
        )

        # Build labeled mid-frame tile for visual comparison grid
        mid_bgr = cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR)
        tile = cv2.resize(mid_bgr, (640, 368))
        cv2.rectangle(tile, (0, 0), (640, 44), (15, 15, 15), -1)
        lbl = f"{cfg['tag']} | {total_s:.1f}s | ID={metrics['arcface_mean']:.3f}/{metrics['arcface_max']:.3f} | sh={metrics['sharp']:.0f}"
        cv2.putText(tile, lbl, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        grid_tiles.append(tile)
        if cfg["num_frames"] == 97:
            vids_97f.append((cfg["tag"], total_s, metrics["arcface_mean"], vid))

    # Build 2x2 visual comparison grid + ref inset!
    ref_tile = cv2.resize(clean_ref, (140, 140))
    for tile in grid_tiles:
        tile[368 - 148 : 368 - 8, 8 : 148] = ref_tile
        cv2.rectangle(tile, (8, 368 - 148), (148, 368 - 8), (0, 255, 160), 2)
    grid = np.vstack([np.hstack([grid_tiles[0], grid_tiles[1]]), np.hstack([grid_tiles[2], grid_tiles[3]])])
    grid_path = out_root / "fast_nvfp4_compare_grid.png"
    cv2.imwrite(str(grid_path), grid)

    # Also build 3-way 97f side-by-side comparison MP4 (A0 55s vs A1 20s vs A2 14s)!
    if len(vids_97f) == 3:
        comp_frames = []
        for fi in range(97):
            panels = []
            for tag, ts_s, id_m, v in vids_97f:
                p = cv2.resize(v[fi], (640, 368))
                cv2.rectangle(p, (0, 0), (640, 40), (15, 15, 15), -1)
                cv2.putText(p, f"{tag} | {ts_s:.1f}s | ID={id_m:.3f}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
                panels.append(p)
            comp_frames.append(np.hstack(panels))
        save_mp4_faststart(np.stack(comp_frames, axis=0), str(out_root / "fast_nvfp4_97f_compare.mp4"), fps=24)

    out_json = Path("/home/sang/work/sana-video-recipe/optim/eval_fast_nvfp4_results.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved grid -> {grid_path} | json -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
