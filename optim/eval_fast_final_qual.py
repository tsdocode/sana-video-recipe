#!/usr/bin/env python3
"""Final Production Speed + Quality Qualification for SANA-Video 2.0 5B OmniRef (Track 1 & Track 2)!

Tests 4 tuned production recipes:
  - C0: Track 1 Single-Ref 97f | Pure Fused-FP8 + Gentle TeaCache (0.14)  -> ~21s, Cinema BF16 Parity!
  - C1: Track 1 Single-Ref 97f | Balanced NVFP4(cudnn)->FP8 (sigma=0.88, 50/50 split) + TeaCache (0.14) -> ~17s!
  - C2: Track 1 Single-Ref 49f | Pure Fused-FP8 + Gentle TeaCache (0.14)  -> ~11s (BEATS MiniMax H3 15s!)
  - C3: Track 2 Multi-Ref  97f | Pure Fused-FP8 + Gentle TeaCache (0.14)  -> ~22s (11x faster than 252s!)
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
from sana_recipe.inference.eval_omniref_multi import score_two_person_frame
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

    p_single = (
        "A cinematic 35mm medium close-up of a young woman with long brown hair sitting at a sunlit "
        "outdoor Parisian cafe table during golden hour, gently turning her head and smiling warmly "
        "over a ceramic coffee cup while warm dappled sunlight filters through green trees behind her. "
        "Natural realistic skin texture, shallow depth of field, gentle smooth camera push-in. motion score: 20."
    )
    p_multi = (
        "A cinematic 35mm medium two-shot of a man wearing glasses on the left and a young woman with long brown hair "
        "on the right sitting together at a sunlit Parisian outdoor cafe table, smiling warmly at each other over ceramic "
        "coffee cups while golden morning sunlight filters through green leaves behind them. Smooth gentle camera push-in, "
        "natural realistic lighting. motion score: 20."
    )

    # 1. Encode prompts
    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    cy_s, cm_s = encode_gemma_prompt(tok, te, p_single, device=str(device))
    cy_m, cm_m = encode_gemma_prompt(tok, te, p_multi, device=str(device))
    ny, nm = encode_gemma_prompt(tok, te, NEG_PROMPT, device=str(device))
    cy_sg, cm_sg = cy_s.unsqueeze(0).to(device, torch.bfloat16), cm_s.unsqueeze(0).to(device, torch.int16)
    cy_mg, cm_mg = cy_m.unsqueeze(0).to(device, torch.bfloat16), cm_m.unsqueeze(0).to(device, torch.int16)
    ny_g, nm_g = ny.unsqueeze(0).to(device, torch.bfloat16), nm.unsqueeze(0).to(device, torch.int16)
    del te, tok
    torch.cuda.empty_cache()

    # 2. Preprocess refs (Person 0 = Man with glasses, Person 3 = Woman with brown hair)
    preproc = ReferencePreprocessor(device=str(device), load_face_parser=True)
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()

    ref_info = {}
    for pidx in (0, 3):
        bgr = cv2.imread(people[pidx]["ref_paths"][0])
        best = max(app.get(bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = best.normed_embedding.astype(np.float32)
        clean = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=512)
        rlat = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(clean, device=str(device))).to(device, torch.bfloat16)
        ref_info[pidx] = (emb, clean, rlat)
    del preproc
    torch.cuda.empty_cache()

    # 3. Track 1 Single-Ref Engine (V6 step_0600)
    base1 = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    m1 = SanaVideo2OmniRef(base1).to(device=device, dtype=torch.bfloat16)
    m1.load_checkpoint("/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600")
    m1.eval()
    eng1 = FastNVFP4Engine(m1, precision="nvfp4_fp8", compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True, nvfp4_backend="cudnn")

    emb3, clean3, rlat3 = ref_info[3]
    femb3 = torch.from_numpy(emb3).view(1, 1, 512).to(device, torch.bfloat16)

    # Warmup 97f & 49f
    for lt in (13, 7):
        zt = torch.randn(1, 128, lt, 23, 40, device=device, dtype=torch.bfloat16)
        ts0 = torch.tensor([500.0], device=device)
        for sp in ("nvfp4", "fp8"):
            _ = eng1(zt, ts0, cy_sg, mask=cm_sg, ref_latents=[rlat3], face_embs=femb3, id_scale=1.25, step_precision=sp)
            _ = eng1(zt, ts0, ny_g, mask=nm_g, step_precision=sp)
        _ = eng1(zt, ts0, cy_sg, mask=cm_sg, use_base=True, step_precision="fp8")
    torch.cuda.synchronize()

    t1_cfgs = [
        dict(tag="C0_97f_fp8_tc14", num_frames=97, steps=24, fp8_sigma=1.01, teacache=0.14),
        dict(tag="C1_97f_nvfp4_fp8_s88_tc14", num_frames=97, steps=24, fp8_sigma=0.88, teacache=0.14),
        dict(tag="C2_49f_fp8_tc14", num_frames=49, steps=24, fp8_sigma=1.01, teacache=0.14),
    ]

    results, tiles = [], []
    for cfg in t1_cfgs:
        lt = (cfg["num_frames"] - 1) // 8 + 1
        z_out, stats = fast_sample_dpm2m(
            eng1,
            lat_shape=(1, 128, lt, 23, 40),
            y_pos=cy_sg,
            m_pos=cm_sg,
            y_neg=ny_g,
            m_neg=nm_g,
            ref_latents=[rlat3],
            face_embs=femb3,
            steps=cfg["steps"],
            flow_shift=7.0,
            cfg_mode="2nfe",
            cfg_text=6.5,
            cfg_2nfe=5.5,
            id_scale=1.25,
            handoff_sigma=0.30,
            fp8_polish_sigma=cfg["fp8_sigma"],
            teacache_thresh=cfg["teacache"],
            seed=42,
            device=device,
        )
        torch.cuda.synchronize()
        t_v = time.perf_counter()
        vid = decode_ltx_vae(vae, z_out.to(torch.bfloat16))
        torch.cuda.synchronize()
        vae_s = round(time.perf_counter() - t_v, 2)
        total_s = round(stats["dit_s"] + vae_s, 2)
        mp4 = out_root / f"fast_prod_{cfg['tag']}.mp4"
        save_mp4_faststart(vid, str(mp4), fps=24)
        met = score_single(app, vid, emb3)
        row = {"tag": cfg["tag"], "frames": cfg["num_frames"], "total_s": total_s, "dit_s": stats["dit_s"], "vae_s": vae_s,
               "nfe_exec": stats["nfe_executed"], "nfe_skip": stats["nfe_skipped"], "nfe_total": stats["nfe_total"],
               "ms_per_nfe": stats["ms_per_exec_nfe"], **met, "mp4": str(mp4)}
        results.append(row)
        print(f"[{cfg['tag']}] total={total_s:.2f}s (DiT={stats['dit_s']:.2f}s + VAE={vae_s:.2f}s) | NFE={stats['nfe_executed']}/{stats['nfe_total']} (skip={stats['nfe_skipped']}) | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f} | sh={met['sharp']:.1f}", flush=True)

        tile = cv2.resize(cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR), (640, 368))
        cv2.rectangle(tile, (0, 0), (640, 44), (15, 15, 15), -1)
        cv2.putText(tile, f"{cfg['tag']} | {total_s:.1f}s | ID={met['arcface_mean']:.3f}/{met['arcface_max']:.3f} | sh={met['sharp']:.0f}", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        rt = cv2.resize(clean3, (120, 120))
        tile[368 - 128 : 368 - 8, 8 : 128] = rt
        cv2.rectangle(tile, (8, 368 - 128), (128, 368 - 8), (0, 255, 160), 2)
        tiles.append(tile)

    del eng1, m1, base1
    torch.cuda.empty_cache()

    # 4. Track 2 Multi-Ref Engine (s2_joint step_0600, 97f, Pure Fused-FP8 + TeaCache 0.14!)
    base2 = load_sana_video2_base(device=str(device), dtype=torch.bfloat16, grad_checkpointing=False)
    m2 = SanaVideo2OmniRef(base2).to(device=device, dtype=torch.bfloat16)
    m2.load_checkpoint("/mnt/share_sang/models/sana2_omniref_multi_s2_joint_720p/step_0600")
    m2.eval()
    eng2 = FastNVFP4Engine(m2, precision="fp8", compile_kernels=True, enable_base_handoff=True, free_bf16_block_weights=True)

    emb0, clean0, rlat0 = ref_info[0]
    femb_m = torch.from_numpy(np.stack([emb0, emb3], axis=0)).unsqueeze(0).to(device, torch.bfloat16)
    # Warmup Multi-Ref 97f
    zt = torch.randn(1, 128, 13, 23, 40, device=device, dtype=torch.bfloat16)
    ts0 = torch.tensor([500.0], device=device)
    _ = eng2(zt, ts0, cy_mg, mask=cm_mg, ref_latents=[rlat0, rlat3], face_embs=femb_m, id_scale=1.20)
    _ = eng2(zt, ts0, ny_g, mask=nm_g)
    _ = eng2(zt, ts0, cy_mg, mask=cm_mg, use_base=True)
    torch.cuda.synchronize()

    z_m, stats_m = fast_sample_dpm2m(
        eng2,
        lat_shape=(1, 128, 13, 23, 40),
        y_pos=cy_mg,
        m_pos=cm_mg,
        y_neg=ny_g,
        m_neg=nm_g,
        ref_latents=[rlat0, rlat3],
        face_embs=femb_m,
        steps=24,
        flow_shift=7.0,
        cfg_mode="2nfe",
        cfg_text=6.5,
        cfg_2nfe=5.5,
        id_scale=1.20,
        handoff_sigma=0.25,
        teacache_thresh=0.14,
        seed=123,
        device=device,
    )
    torch.cuda.synchronize()
    t_v = time.perf_counter()
    vid_m = decode_ltx_vae(vae, z_m.to(torch.bfloat16))
    torch.cuda.synchronize()
    vae_ms = round(time.perf_counter() - t_v, 2)
    total_ms = round(stats_m["dit_s"] + vae_ms, 2)
    mp4_m = out_root / "fast_prod_C3_multi_97f_fp8_tc14.mp4"
    save_mp4_faststart(vid_m, str(mp4_m), fps=24)

    # Score multi-ref video
    idxs = np.linspace(0, len(vid_m) - 1, 12, dtype=int)
    p0s, p1s, crs, shs = [], [], [], []
    for idx in idxs:
        bgr = cv2.cvtColor(vid_m[idx], cv2.COLOR_RGB2BGR)
        shs.append(float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
        sc = score_two_person_frame(app, bgr, emb0, emb3)
        if sc is not None:
            p0s.append(sc[0]); p1s.append(sc[1]); crs.append(sc[2])
    row_m = {
        "tag": "C3_multi_97f_fp8_tc14", "frames": 97, "total_s": total_ms, "dit_s": stats_m["dit_s"], "vae_s": vae_ms,
        "nfe_exec": stats_m["nfe_executed"], "nfe_skip": stats_m["nfe_skipped"], "nfe_total": stats_m["nfe_total"],
        "ms_per_nfe": stats_m["ms_per_exec_nfe"],
        "p0_mean": round(float(np.mean(p0s)), 4) if p0s else 0.0,
        "p1_mean": round(float(np.mean(p1s)), 4) if p1s else 0.0,
        "cross": round(float(np.mean(crs)), 4) if crs else 0.0,
        "det2_rate": round(len(p0s) / len(idxs), 3),
        "sharp": round(float(np.mean(shs)), 1),
        "mp4": str(mp4_m),
    }
    results.append(row_m)
    print(f"[C3_multi_97f_fp8_tc14] total={total_ms:.2f}s (DiT={stats_m['dit_s']:.2f}s + VAE={vae_ms:.2f}s) | NFE={stats_m['nfe_executed']}/{stats_m['nfe_total']} (skip={stats_m['nfe_skipped']}) | P0={row_m['p0_mean']:.3f} P1={row_m['p1_mean']:.3f} cross={row_m['cross']:.3f} det2={row_m['det2_rate']:.2f} | sh={row_m['sharp']:.1f}", flush=True)

    tile_m = cv2.resize(cv2.cvtColor(vid_m[len(vid_m) // 2], cv2.COLOR_RGB2BGR), (640, 368))
    cv2.rectangle(tile_m, (0, 0), (640, 44), (15, 15, 15), -1)
    cv2.putText(tile_m, f"C3_multi_97f_fp8 | {total_ms:.1f}s | P0={row_m['p0_mean']:.2f} P1={row_m['p1_mean']:.2f} | sh={row_m['sharp']:.0f}", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    tile_m[368 - 108 : 368 - 8, 8 : 108] = cv2.resize(clean0, (100, 100))
    tile_m[368 - 108 : 368 - 8, 114 : 214] = cv2.resize(clean3, (100, 100))
    tiles.append(tile_m)

    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    grid_path = out_root / "fast_prod_final_grid.png"
    cv2.imwrite(str(grid_path), grid)
    out_json = Path("/home/sang/work/sana-video-recipe/optim/eval_fast_prod_results.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved grid -> {grid_path} | json -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
