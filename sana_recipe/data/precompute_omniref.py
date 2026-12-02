#!/usr/bin/env python3
"""Precompute 720p LTX-2.3 VAE latents, Gemma-2-2B-IT embeddings, SegFormer white-bg refs & ArcFace metadata.

Supports BOTH Track 1 (Single-Ref) and Track 2 (Multi-Ref: 1..4 people + objects + background scenes).

Manifest JSONL schema (1 JSON object per line):
{
  "id": "sample_0001",
  "prompt": "A cinematic shot of a man and a woman holding a red umbrella in Hanoi at dusk...",
  "video_path": "/path/to/clip.mp4",          # Optional (omit for image-only Stage-1 samples)
  "image_path": "/path/to/frame.jpg",         # Optional (auto-extracted from video mid-frame if omitted)
  "crop_bottom_ratio": 0.85,                  # Optional (e.g. 0.80 to strip hardcoded bottom subtitles)
  "refs": [
    {"path": "/path/to/person_a.jpg", "type": "face"},
    {"path": "/path/to/person_b.jpg", "type": "face"},
    {"path": "/path/to/umbrella.png", "type": "object"}
  ]
}
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video
from insightface.app import FaceAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_recipe.utils import (
    NEG_PROMPT,
    ReferencePreprocessor,
    encode_gemma_prompt,
    encode_ltx_vae,
    resolve_paths,
)


def center_crop_resize_rgb(rgb: np.ndarray, out_h: int, out_w: int, crop_bottom_ratio: float = 1.0) -> np.ndarray:
    if 0.5 <= crop_bottom_ratio < 1.0:
        rgb = rgb[: int(round(rgb.shape[0] * crop_bottom_ratio)), :]
    h, w = rgb.shape[:2]
    target_ar = out_w / out_h
    if (w / h) > target_ar:
        nw = int(round(h * target_ar))
        x0 = (w - nw) // 2
        rgb = rgb[:, x0 : x0 + nw]
    else:
        nh = int(round(w / target_ar))
        y0 = (h - nh) // 2
        rgb = rgb[y0 : y0 + nh, :]
    interp = cv2.INTER_AREA if rgb.shape[0] >= out_h else cv2.INTER_CUBIC
    return cv2.resize(rgb, (out_w, out_h), interpolation=interp)


def read_contiguous_clip(video_path: str, num_frames: int, out_h: int, out_w: int, crop_bottom_ratio: float = 1.0) -> Optional[np.ndarray]:
    """Read strict stride=1 contiguous clip from the middle of a video (zero temporal jumps)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < num_frames:
        cap.release()
        return None
    start = max(0, (total - num_frames) // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(num_frames):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(center_crop_resize_rgb(rgb, out_h, out_w, crop_bottom_ratio=crop_bottom_ratio))
    cap.release()
    return np.stack(frames, axis=0)  # [T, H, W, 3]


def match_target_faces(
    app: FaceAnalysis,
    bgr_frame: np.ndarray,
    ref_face_embs: List[np.ndarray],
    sim_thresh: float = 0.28,
) -> Tuple[List[Dict], np.ndarray]:
    """Match detected faces in target frame to ref_face_embs and build latent-space union face mask."""
    H, W = bgr_frame.shape[:2]
    faces = app.get(bgr_frame)
    matched: List[Dict] = []
    mask_2d = np.zeros((H // 32, W // 32), dtype=np.float32)

    used_det = set()
    for r_emb in ref_face_embs:
        best_i, best_sim = -1, -1.0
        for fi, f in enumerate(faces):
            if fi in used_det:
                continue
            sim = float(np.dot(r_emb, f.normed_embedding))
            if sim > best_sim:
                best_sim, best_i = sim, fi
        if best_i >= 0 and best_sim >= sim_thresh:
            used_det.add(best_i)
            f = faces[best_i]
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            kps = f.kps.astype(np.float32).copy()
            kps[:, 0] /= W
            kps[:, 1] /= H
            bbox_norm = np.array([x1 / W, y1 / H, x2 / W, y2 / H], dtype=np.float32)
            matched.append(
                {
                    "emb": torch.from_numpy(f.normed_embedding.astype(np.float32)),
                    "kps": torch.from_numpy(kps),
                    "bbox": torch.from_numpy(bbox_norm),
                    "sim": best_sim,
                }
            )
            # Mark head+neck bounding region on latent grid
            lx1 = max(0, int((x1 - 0.25 * (x2 - x1)) // 32))
            ly1 = max(0, int((y1 - 0.35 * (y2 - y1)) // 32))
            lx2 = min(W // 32, int((x2 + 0.25 * (x2 - x1)) // 32) + 1)
            ly2 = min(H // 32, int((y2 + 0.30 * (y2 - y1)) // 32) + 1)
            mask_2d[ly1:ly2, lx1:lx2] = 1.0

    return matched, mask_2d


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute Single-Ref & Multi-Ref 720p latents for SANA-Video 2.0.")
    p.add_argument("--manifest", type=str, required=True, help="JSONL manifest with refs + video_path/image_path")
    p.add_argument("--out-dir", type=str, required=True, help="Output latent cache directory")
    p.add_argument("--height", type=int, default=736)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--num-frames", type=int, default=49, help="Must satisfy (num_frames - 1) % 8 == 0")
    p.add_argument("--ref-size", type=int, default=512, help="512 -> 16x16 LTX-2.3 latent tokens per ref")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    paths = resolve_paths()
    out_dir = Path(args.out_dir)
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "refs").mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
    if args.limit > 0:
        records = records[: args.limit]
    print(f"[precompute_omniref] Processing {len(records)} records -> {out_dir}", flush=True)

    device = "cuda:0"
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tokenizer.padding_side = "right"
    text_encoder = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
    preproc = ReferencePreprocessor(device=device, load_face_parser=True)
    app = FaceAnalysis(name="buffalo_l", root=paths.insightface_root, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    special_path = out_dir / "_special_text.pt"
    if not special_path.exists():
        null_y, null_m = encode_gemma_prompt(tokenizer, text_encoder, "", device=device)
        neg_y, neg_m = encode_gemma_prompt(tokenizer, text_encoder, NEG_PROMPT, device=device)
        torch.save({"null_y": null_y, "null_mask": null_m, "neg_y": neg_y, "neg_mask": neg_m}, special_path)

    ok_cnt = 0
    t0 = time.perf_counter()
    for idx, rec in enumerate(records):
        sid = rec["id"]
        has_vid = bool(rec.get("video_path"))
        dst_main = (out_dir / "videos" / f"{sid}.pt") if has_vid else (out_dir / "images" / f"{sid}.pt")
        dst_ref = out_dir / "refs" / f"{sid}.pt"
        if dst_main.exists() and dst_ref.exists():
            ok_cnt += 1
            continue

        # 1) Encode all K visual refs + extract ArcFace embeddings for face refs
        ref_lats: List[torch.Tensor] = []
        ref_types: List[str] = []
        face_embs_np: List[np.ndarray] = []
        for r_item in rec.get("refs", []):
            r_path = r_item["path"] if isinstance(r_item, dict) else r_item
            r_type = r_item.get("type", "face") if isinstance(r_item, dict) else "face"
            bgr = cv2.imread(r_path)
            if bgr is None:
                continue
            if r_type == "face":
                faces = app.get(bgr)
                if faces:
                    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    face_embs_np.append(best.normed_embedding.astype(np.float32))
                    clean_bgr = preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=args.ref_size)
                else:
                    clean_bgr = preproc.process_face_bgr(bgr, face_bbox=None, out_size=args.ref_size)
            else:
                clean_bgr = preproc.process_object_or_scene_bgr(bgr, out_size=args.ref_size)
            rt = preproc.bgr_to_vae_tensor(clean_bgr, device=device)
            ref_lats.append(encode_ltx_vae(vae, rt)[0].cpu())
            ref_types.append(r_type)

        if not ref_lats:
            continue

        # 2) Encode video and/or still target
        crop_bot = float(rec.get("crop_bottom_ratio", 1.0))
        vid_lat = None
        img_rgb = None
        f0_bgr = None
        face_mask_vid = None
        target_faces_f0: List[Dict] = []

        if has_vid:
            clip = read_contiguous_clip(rec["video_path"], args.num_frames, args.height, args.width, crop_bottom_ratio=crop_bot)
            if clip is None:
                continue
            vid_t = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
            vid_lat = encode_ltx_vae(vae, vid_t)[0].cpu()
            img_rgb = clip[len(clip) // 2]
            f0_bgr = cv2.cvtColor(clip[0], cv2.COLOR_RGB2BGR)
            if face_embs_np:
                target_faces_f0, m0 = match_target_faces(app, f0_bgr, face_embs_np)
                _, m_mid = match_target_faces(app, cv2.cvtColor(clip[len(clip) // 2], cv2.COLOR_RGB2BGR), face_embs_np)
                _, m_end = match_target_faces(app, cv2.cvtColor(clip[-1], cv2.COLOR_RGB2BGR), face_embs_np)
                f_lat = vid_lat.shape[1]
                masks = []
                for li in range(f_lat):
                    frac = li / max(1, f_lat - 1)
                    if frac <= 0.5:
                        mf = np.maximum(m0, m_mid) if frac > 0.15 else m0
                    else:
                        mf = np.maximum(m_mid, m_end) if frac < 0.85 else m_end
                    masks.append(mf)
                face_mask_vid = torch.from_numpy(np.stack(masks, axis=0)).unsqueeze(0).to(torch.float16)
        else:
            bgr_img = cv2.imread(rec["image_path"])
            if bgr_img is None:
                continue
            img_rgb = center_crop_resize_rgb(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB), args.height, args.width, crop_bottom_ratio=crop_bot)

        img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
        img_lat = encode_ltx_vae(vae, img_t)[0].cpu()
        target_faces_img, m_img = match_target_faces(app, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), face_embs_np) if face_embs_np else ([], np.zeros((args.height // 32, args.width // 32), np.float32))
        face_mask_img = torch.from_numpy(m_img).unsqueeze(0).unsqueeze(0).to(torch.float16)

        prompt_str = rec["prompt"].strip()
        if "motion score:" not in prompt_str:
            prompt_str = prompt_str + " motion score: 20."
        y, mask = encode_gemma_prompt(tokenizer, text_encoder, prompt_str, device=device)

        payload = {
            "id": sid,
            "num_refs": len(ref_lats),
            "ref_types": ref_types,
            "img_latent": img_lat,
            "face_mask_img": face_mask_img,
            "target_faces_img": target_faces_img,
            "face_embs": torch.from_numpy(np.stack(face_embs_np, axis=0)) if face_embs_np else None,
            "y": y,
            "mask": mask,
        }
        if vid_lat is not None:
            payload["vid_latent"] = vid_lat
            payload["face_mask_vid"] = face_mask_vid
            payload["target_faces_f0"] = target_faces_f0

        torch.save(payload, dst_main)
        torch.save({"ref_lats": ref_lats, "ref_types": ref_types}, dst_ref)
        ok_cnt += 1
        if ok_cnt % 25 == 0 or idx == len(records) - 1:
            print(f"  [{ok_cnt}/{len(records)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    print(f"=== PRECOMPUTE OMNIREF DONE: {ok_cnt} samples -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
