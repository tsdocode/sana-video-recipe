#!/usr/bin/env python3
"""Fixed-Mask Cinema Quality Qualification for Blackwell FP8 & Hybrid NVFP4(cudnn)->FP8!

Tests after fixing the unmasked 240-padding-token cross-attention bug:
  - D0: Ref 3 (Woman, golden hour), 97f | Fixed FP8, 36s Dual 3-NFE, TeaCache=off      (~60s vs 252s -> exact BF16 cinema check!)
  - D1: Ref 3 (Woman, golden hour), 97f | Fixed FP8, 28s Hybrid CFG, TeaCache=off      (~36s -> 7x faster!)
  - D2: Ref 3 (Woman, golden hour), 97f | Fixed NVFP4->FP8 (s=0.88), 28s Hybrid + TC 0.06 (~24s -> 10.5x faster!)
  - D3: Ref 2 (Man, warm library),  49f | Fixed NVFP4->FP8 (s=0.88), 24s Hybrid + TC 0.06 (~12s -> beats MiniMax H3 15s!)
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
    val_manifest = "/mnt/share_sang/datasets/heldout_val_benchmark/val_videos.jsonl"

    val_recs = [json.loads(l) for l in open(val_manifest, encoding="utf-8") if l.strip()]
    seen, people = set(), []
    for r in sorted(val_recs, key=lambda x: (bool(x.get("is_cross_shot")), -abs(float(x.get("face_px", 0.0)) - 190.0)), reverse=True):
        if r["video_id"] in seen:
            continue
        seen.add(r["video_id"])
        people.append(r)
        if len(people) >= 4:
            break

    # Exact same high-aesthetic cinema prompts as V6 showcase!
    p_woman = (
        "A cinematic 35mm medium close-up of a young woman with long brown hair standing on a scenic mountain "
        "overlook during golden hour sunset, warm golden rim light illuminating her hair and smiling face as "
        "soft sunlit hills stretch behind her. Natural realistic skin texture, shallow depth of field, "
        "gentle smooth camera push-in. motion score: 20."
    )
    p_man = (
        "A warm cinematic 35mm medium close-up of a man with short dark hair wearing a tailored dark suit jacket "
        "inside a cozy vintage wooden library lined with warm glowing bookshelves, smiling naturally and turning "
        "his head slightly as soft golden lamp light illuminates his face. Shallow depth of field, filmic bokeh. motion score: 20."
    )

    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    cy_w, cm_w = encode_gemma_prompt(tok, te, p_woman, device=str(device))
    cy_m, cm_m = encode_gemma_prompt(tok, te, p_man, device=str(device))
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device=str(device))
    prompts = {
        3: (cy_w.unsqueeze(0).to(device, torch.bfloat16), cm_w.unsqueeze(0).to(device, torch.int16)),
        2: (cy_m.unsqueeze(0).to(device, torch.bfloat16), cm_m.unsqueeze(0).to(device, torch.int16)),
    }
    ny_g, nm_g = ny.unsqueeze(0).to(device, torch.bfloat16), nm.unsqueeze(0).to(device, torch.int16)
    del te, tok
    torch.cuda.empty_cache()

    preproc = ReferencePreprocessor(device=str(device), load_face_parser=True)
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()

    ref_info = {}
    for pidx in (2, 3):
        bgr = cv2.imread(people[pidx]["ref_paths"][0])
        best = max(app.get(bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = best.normed_embedding.astype(np.float32)
        clean = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=512)
        rlat = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(clean, device=str(device))).to(device, torch.bfloat16)
        femb = torch.from_numpy(emb).view(1, 1, 512).to(device, torch.bfloat16)
        ref_info[pidx] = (emb, clean, rlat, femb)
    del preproc
    torch.cuda.empty_cache()

    base = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)
    model.load_checkpoint("/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600")
    model.eval()
    eng = FastNVFP4Engine(
        model, precision="nvfp4_fp8", compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True, nvfp4_backend="cudnn"
    )

    # Warmup 97f & 49f (with fixed cross_attn mask!)
    for lt in (13, 7):
        zt = torch.randn(1, 128, lt, 23, 40, device=device, dtype=torch.bfloat16)
        ts0 = torch.tensor([500.0], device=device)
        cy_g, cm_g = prompts[3]
        _, _, rlat3, femb3 = ref_info[3]
        for sp in ("nvfp4", "fp8"):
            _ = eng(zt, ts0, cy_g, mask=cm_g, ref_latents=[rlat3], face_embs=femb3, id_scale=1.25, step_precision=sp)
            _ = eng(zt, ts0, ny_g, mask=nm_g, step_precision=sp)
        _ = eng(zt, ts0, cy_g, mask=cm_g, use_base=True, step_precision="fp8")
    torch.cuda.synchronize()

    cfgs = [
        dict(tag="D0_fixed_fp8_97f_36s_dual", pidx=3, num_frames=97, steps=36, cfg_mode="dual", fp8_sigma=1.01, tc=0.0, cfg_2nfe=5.0),
        dict(tag="D1_fixed_fp8_97f_28s_hybrid", pidx=3, num_frames=97, steps=28, cfg_mode="hybrid", fp8_sigma=1.01, tc=0.0, cfg_2nfe=5.0),
        dict(tag="D2_fixed_nvfp4fp8_97f_28s_hyb_tc05", pidx=3, num_frames=97, steps=28, cfg_mode="hybrid", fp8_sigma=0.88, tc=0.05, cfg_2nfe=5.0),
        dict(tag="D3_fixed_nvfp4fp8_49f_24s_hyb_tc05", pidx=2, num_frames=49, steps=24, cfg_mode="hybrid", fp8_sigma=0.88, tc=0.05, cfg_2nfe=5.0),
    ]

    results, tiles = [], []
    for cfg in cfgs:
        emb, clean, rlat, femb = ref_info[cfg["pidx"]]
        cy_g, cm_g = prompts[cfg["pidx"]]
        lt = (cfg["num_frames"] - 1) // 8 + 1
        z_out, stats = fast_sample_dpm2m(
            eng,
            lat_shape=(1, 128, lt, 23, 40),
            y_pos=cy_g,
            m_pos=cm_g,
            y_neg=ny_g,
            m_neg=nm_g,
            ref_latents=[rlat],
            face_embs=femb,
            steps=cfg["steps"],
            flow_shift=7.0,
            cfg_mode=cfg["cfg_mode"],
            cfg_text=6.5,
            cfg_id=4.4,
            cfg_2nfe=cfg["cfg_2nfe"],
            id_scale=1.25,
            handoff_sigma=0.30,
            fp8_polish_sigma=cfg["fp8_sigma"],
            teacache_thresh=cfg["tc"],
            seed=42,
            device=device,
        )
        torch.cuda.synchronize()
        t_v = time.perf_counter()
        vid = decode_ltx_vae(vae, z_out.to(torch.bfloat16))
        torch.cuda.synchronize()
        vae_s = round(time.perf_counter() - t_v, 2)
        total_s = round(stats["dit_s"] + vae_s, 2)
        mp4 = out_root / f"fast_fixed_{cfg['tag']}.mp4"
        save_mp4_faststart(vid, str(mp4), fps=24)
        met = score_single(app, vid, emb)
        row = {"tag": cfg["tag"], "frames": cfg["num_frames"], "total_s": total_s, "dit_s": stats["dit_s"], "vae_s": vae_s,
               "nfe_exec": stats["nfe_executed"], "nfe_skip": stats["nfe_skipped"], "nfe_total": stats["nfe_total"],
               "ms_per_nfe": stats["ms_per_exec_nfe"], **met, "mp4": str(mp4)}
        results.append(row)
        print(f"[{cfg['tag']}] total={total_s:.2f}s (DiT={stats['dit_s']:.2f}s + VAE={vae_s:.2f}s) | NFE={stats['nfe_executed']}/{stats['nfe_total']} (skip={stats['nfe_skipped']}) | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f} | sh={met['sharp']:.1f}", flush=True)

        tile = cv2.resize(cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR), (640, 368))
        cv2.rectangle(tile, (0, 0), (640, 44), (15, 15, 15), -1)
        cv2.putText(tile, f"{cfg['tag']} | {total_s:.1f}s | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f}", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
        tile[368 - 128 : 368 - 8, 8 : 128] = cv2.resize(clean, (120, 120))
        cv2.rectangle(tile, (8, 368 - 128), (128, 368 - 8), (0, 255, 160), 2)
        tiles.append(tile)

    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    grid_path = out_root / "fast_fixed_quality_grid.png"
    cv2.imwrite(str(grid_path), grid)
    Path("/home/sang/work/sana-video-recipe/optim/eval_fixed_quality_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {grid_path}", flush=True)


if __name__ == "__main__":
    main()
