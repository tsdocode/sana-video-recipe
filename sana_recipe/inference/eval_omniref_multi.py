#!/usr/bin/env python3
"""Held-Out Multi-Ref Benchmark for Track 2 (Unseen 2-Person Composition + Zero Face-Swapping).

Tests 4 brand-new 2-person cinema scenes combining pairs of our 4 unseen held-out validation identities:
  - Case 0: Held-out Man 0 (glasses) + Held-out Woman 3 (long brown hair) at a sunlit Parisian outdoor cafe
  - Case 1: Held-out Man 2 (short dark hair) + Held-out Woman 3 (long brown hair) in a warm vintage library
  - Case 2: Held-out Man 0 (glasses) + Held-out Man 2 (short dark hair) walking on a glowing evening street
  - Case 3: Held-out Man 1 (older man with glasses) + Held-out Woman 3 on a golden-hour mountain overlook

Metrics logged per video:
  - `arcface_p0`, `arcface_p1` (bipartite-matched to the 2 detected faces in each generated frame!)
  - `pair_min_arcface` (strictly min(p0, p1) -> catches single-face collapse or identity blending!)
  - `both_det_rate` (% frames where BOTH distinct people are clearly detected)
  - `sharpness`, `motion_mad`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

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

MULTI_EVAL_CASES = [
    (
        0,
        3,
        "A cinematic 35mm medium two-shot of a man wearing glasses on the left and a young woman with long brown hair on the right sitting together at a sunlit Parisian outdoor cafe table, smiling warmly at each other over ceramic coffee cups while golden morning sunlight filters through green leaves behind them. Smooth gentle camera push-in, natural realistic lighting.",
    ),
    (
        2,
        3,
        "A warm cinematic medium two-shot of a man with short dark hair on the left and a young woman with long brown hair on the right standing side by side inside a cozy vintage wooden library lined with old books, smiling and looking at an open book together as warm golden afternoon window light illuminates both of their faces.",
    ),
    (
        0,
        2,
        "A cinematic live-action medium two-shot of two men walking side by side down a softly lit European city street at twilight, the man wearing glasses on the left and the man with short dark hair on the right talking and smiling naturally as warm cafe bokeh glows behind them.",
    ),
    (
        1,
        3,
        "A cinematic medium two-shot of a middle-aged man wearing glasses on the left and a young woman with long brown hair on the right standing together on a scenic mountain overlook balcony during golden hour, smiling warmly as sunset rim light illuminates their faces and the sunlit valley stretches behind them.",
    ),
]


def score_two_person_frame(app: FaceAnalysis, bgr: np.ndarray, emb0: np.ndarray, emb1: np.ndarray):
    """Detect faces and compute optimal bipartite ArcFace match for (Person 0, Person 1)."""
    faces = sorted(app.get(bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    if len(faces) < 2:
        return None
    f0, f1 = faces[0].normed_embedding, faces[1].normed_embedding
    d00, d11 = float(np.dot(emb0, f0)), float(np.dot(emb1, f1))
    d01, d10 = float(np.dot(emb0, f1)), float(np.dot(emb1, f0))
    if (d00 + d11) >= (d01 + d10):
        return d00, d11, max(d01, d10)
    return d01, d10, max(d00, d11)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Track 2 Multi-Ref on 4 unseen 2-person cinema scenes.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--val-manifest", type=str, default="/mnt/share_sang/datasets/heldout_val_benchmark/val_videos.jsonl")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--height", type=int, default=736)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--num-frames", type=int, default=1)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--flow-shift", type=float, default=3.5)
    p.add_argument("--cfg-txt", type=float, default=6.5)
    p.add_argument("--cfg-ref", type=float, default=4.2)
    p.add_argument("--handoff-sigma", type=float, default=0.20)
    p.add_argument("--id-scale", type=float, default=1.20)
    p.add_argument("--ref-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-dir", type=str, default="/home/sang/work/tmp/multi_eval")
    args = p.parse_args()

    paths = resolve_paths()
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    val_recs = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    seen, people = set(), []
    for r in sorted(val_recs, key=lambda x: (bool(x.get("is_cross_shot")), -abs(float(x.get("face_px", 0.0)) - 190.0)), reverse=True):
        if r["video_id"] in seen:
            continue
        seen.add(r["video_id"])
        people.append(r)
        if len(people) >= 4:
            break

    print(
        f"[eval_multi] Tag={args.tag} | {args.width}x{args.height}x{args.num_frames} | "
        f"steps={args.steps} shift={args.flow_shift} cfg_txt={args.cfg_txt} cfg_ref={args.cfg_ref} handoff={args.handoff_sigma}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tok.padding_side = "right"
    te = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    neg_y, neg_m = encode_gemma_prompt(tok, te, NEG_PROMPT, device=device)
    prompt_embeds = [
        encode_gemma_prompt(tok, te, prompt + " motion score: 20.", device=device)
        for (_, _, prompt) in MULTI_EVAL_CASES
    ]
    del te, tok
    torch.cuda.empty_cache()

    preproc = ReferencePreprocessor(device=device, load_face_parser=True)
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    person_lats, person_wrefs, person_embs = [], [], []
    for p_rec in people:
        wb = preproc.process_face_bgr(cv2.imread(p_rec["ref_paths"][0]), face_bbox=None, out_size=args.ref_size)
        person_wrefs.append(wb)
        person_lats.append(encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(wb, device=device)).cpu())
        e = np.array(p_rec["arcface_emb"], dtype=np.float32)
        e /= np.linalg.norm(e) + 1e-8
        person_embs.append(e)
    del preproc
    vae.to("cpu")
    torch.cuda.empty_cache()

    base = load_sana_video2_base(device=device, dtype=torch.bfloat16, grad_checkpointing=False)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)
    model.load_checkpoint(args.ckpt)
    model.eval()

    lat_t, lat_h, lat_w = (args.num_frames - 1) // 8 + 1, args.height // 32, args.width // 32
    sigmas = get_shifted_sigmas(args.steps, args.flow_shift, torch.device(device))
    ny_g, nm_g = neg_y.unsqueeze(0).to(device, torch.bfloat16), neg_m.unsqueeze(0).to(device, torch.int16)

    gen_lats = []
    for ci, (i0, i1, _) in enumerate(MULTI_EVAL_CASES):
        t0 = time.perf_counter()
        cy_g = prompt_embeds[ci][0].unsqueeze(0).to(device, torch.bfloat16)
        cm_g = prompt_embeds[ci][1].unsqueeze(0).to(device, torch.int16)
        rl_g = [person_lats[i0].to(device), person_lats[i1].to(device)]
        femb_g = torch.from_numpy(np.stack([person_embs[i0], person_embs[i1]], axis=0)).unsqueeze(0).to(device, torch.bfloat16)

        z = torch.randn((1, 128, lat_t, lat_h, lat_w), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(args.seed + ci))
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
        gen_lats.append(z.to(torch.bfloat16).cpu())
        print(f"  [multi case {ci} ({i0}+{i1})] denoised in {time.perf_counter()-t0:.1f}s", flush=True)

    del model, base
    torch.cuda.empty_cache()
    vae.to(device)

    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    rows, summary = [], []
    for ci, ((i0, i1, prompt), zl) in enumerate(zip(MULTI_EVAL_CASES, gen_lats)):
        vid = decode_ltx_vae(vae, zl.to(device))
        if args.num_frames > 1:
            save_mp4_faststart(vid, out_dir / f"multi_case_{ci}.mp4", fps=args.fps)
        cv2.imwrite(str(out_dir / f"multi_case_{ci}_mid.png"), cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR))

        idxs = sorted(set(np.linspace(0, len(vid) - 1, min(16, len(vid))).round().astype(int).tolist()))
        s0_list, s1_list, cross_list, sh_list = [], [], [], []
        for idx in idxs:
            bgr = cv2.cvtColor(vid[idx], cv2.COLOR_RGB2BGR)
            sh_list.append(float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
            res = score_two_person_frame(app, bgr, person_embs[i0], person_embs[i1])
            if res is not None:
                s0_list.append(res[0])
                s1_list.append(res[1])
                cross_list.append(res[2])

        motion = float(np.mean(np.abs(vid[1:].astype(np.float32) - vid[:-1].astype(np.float32)))) if len(vid) > 1 else 0.0
        m0 = float(np.mean(s0_list)) if s0_list else -1.0
        m1 = float(np.mean(s1_list)) if s1_list else -1.0
        mmin = float(np.mean([min(a, b) for a, b in zip(s0_list, s1_list)])) if s0_list else -1.0
        mcross = float(np.mean(cross_list)) if cross_list else -1.0
        msh = float(np.mean(sh_list))
        det2 = len(s0_list) / len(idxs)
        print(
            f"  [SCORE multi {ci} ({i0}+{i1})] P0={m0:.4f} P1={m1:.4f} min={mmin:.4f} cross={mcross:.4f} "
            f"2face_det={det2*100:.0f}% sharp={msh:.1f} motion={motion:.2f}",
            flush=True,
        )
        summary.append(
            {
                "case": ci, "pair": [i0, i1], "p0_arcface": m0, "p1_arcface": m1,
                "pair_min_arcface": mmin, "cross_sim": mcross, "both_det_rate": det2,
                "sharpness": msh, "motion_mad": motion, "prompt": prompt,
            }
        )

        # Build visual row: [Ref A | Ref B | Frame 0 | Frame mid | Frame last]
        r0_t = cv2.resize(person_wrefs[i0], (220, 220))
        r1_t = cv2.resize(person_wrefs[i1], (220, 220))
        cv2.putText(r0_t, f"P{i0}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 255), 2)
        cv2.putText(r1_t, f"P{i1}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 0), 2)
        tiles = [r0_t, r1_t]
        for fi in ([0] if args.num_frames == 1 else [0, len(vid) // 2, len(vid) - 1]):
            fr = cv2.resize(cv2.cvtColor(vid[fi], cv2.COLOR_RGB2BGR), (390, 220))
            cv2.putText(fr, f"ID=({m0:.2f},{m1:.2f}) sh={msh:.0f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (50, 255, 50), 2)
            tiles.append(fr)
        rows.append(np.concatenate(tiles, axis=1))

    grid_path = out_dir / f"eval_{args.tag}_grid.png"
    cv2.imwrite(str(grid_path), np.concatenate(rows, axis=0))
    valid = [s for s in summary if s["pair_min_arcface"] > -0.5]
    ov_mean = float(np.mean([0.5 * (s["p0_arcface"] + s["p1_arcface"]) for s in valid])) if valid else -1.0
    ov_min = float(np.mean([s["pair_min_arcface"] for s in valid])) if valid else -1.0
    ov_sh = float(np.mean([s["sharpness"] for s in summary]))
    ov_mot = float(np.mean([s["motion_mad"] for s in summary]))
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "ckpt": args.ckpt, "overall_pair_mean_arcface": ov_mean, "overall_pair_min_arcface": ov_min, "overall_sharp": ov_sh, "overall_motion": ov_mot, "cases": summary}, f, indent=2)
    print(f"=== EVAL MULTI [{args.tag}] mean_pair_ID={ov_mean:.4f} | min_pair_ID={ov_min:.4f} | sharp={ov_sh:.1f} | motion={ov_mot:.2f} | grid={grid_path} ===", flush=True)


if __name__ == "__main__":
    main()
