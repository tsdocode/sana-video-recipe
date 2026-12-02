#!/usr/bin/env python3
"""Precompute curated Vietnamese Video clips (16:9 1280x736 or 9:16 736x1280) with Bilingual VI/EN Gemma embeddings.

Quality Gates built in:
1. Strict stride=1 contiguous clip sampling (49f or 97f @ 24fps).
2. Jump-cut / scene-transition detector (rejects clips with sudden frame MAD spikes).
3. Blur & static-frame filter (rejects blurry or frozen clips).
4. Optional bottom-crop ratio (e.g. 0.84) to remove hardcoded Vietnamese/TikTok subtitles.
5. Bilingual Gemma-2-2B-IT encoding: stores BOTH `y_vi/mask_vi` and `y_en/mask_en` so the
   fine-tuned model responds fluently to both Vietnamese and English prompts!

Manifest JSONL schema:
{
  "id": "vn_hanoi_0001",
  "video_path": "/path/to/hanoi_cafe.mp4",
  "caption_vi": "Cảnh quay điện ảnh 35mm một quán cà phê vỉa hè phố cổ Hà Nội buổi sáng nắng nhẹ...",
  "caption_en": "A cinematic 35mm shot of a sunlit Hanoi Old Quarter sidewalk coffee shop in the morning...",
  "crop_bottom_ratio": 0.88
}
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_recipe.utils import NEG_PROMPT, encode_gemma_prompt, encode_ltx_vae, resolve_paths


def crop_resize_rgb(rgb: np.ndarray, out_h: int, out_w: int, crop_bottom_ratio: float = 1.0) -> np.ndarray:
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


def extract_clean_vn_clip(
    video_path: str,
    num_frames: int,
    out_h: int,
    out_w: int,
    crop_bottom_ratio: float = 1.0,
    min_sharpness: float = 25.0,
    min_motion: float = 0.6,
    max_cut_ratio: float = 4.5,
) -> Tuple[Optional[np.ndarray], str]:
    """Extract contiguous stride=1 clip and verify zero scene cuts, crispness, and real motion."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < num_frames:
        cap.release()
        return None, "too_short"

    start = max(0, (total - num_frames) // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(num_frames):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            return None, "decode_error"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(crop_resize_rgb(rgb, out_h, out_w, crop_bottom_ratio=crop_bottom_ratio))
    cap.release()

    arr = np.stack(frames, axis=0)  # [T, H, W, 3]
    # 1) Sharpness check on 5 evenly spaced frames
    sharps = [
        float(cv2.Laplacian(cv2.cvtColor(arr[i], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        for i in np.linspace(0, len(arr) - 1, 5).round().astype(int)
    ]
    if float(np.mean(sharps)) < min_sharpness:
        return None, f"blurry({np.mean(sharps):.1f})"

    # 2) Motion & scene-cut check on downscaled frames
    small = np.stack([cv2.resize(f, (160, 90)) for f in arr], axis=0).astype(np.float32)
    mads = np.mean(np.abs(small[1:] - small[:-1]), axis=(1, 2, 3))
    med_mad = float(np.median(mads))
    max_mad = float(np.max(mads))
    if med_mad < min_motion:
        return None, f"static({med_mad:.2f})"
    if max_mad > max(22.0, med_mad * max_cut_ratio):
        return None, f"scene_cut({max_mad:.1f}/{med_mad:.1f})"

    return arr, f"ok(sharp={np.mean(sharps):.0f},mot={med_mad:.2f})"


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute Vietnamese Video clips with bilingual VI/EN Gemma embeddings.")
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--aspect", choices=["16:9", "9:16"], default="16:9", help="16:9=1280x736, 9:16=736x1280")
    p.add_argument("--num-frames", type=int, default=49, help="49 or 97 (must satisfy (T - 1) % 8 == 0)")
    p.add_argument("--min-sharpness", type=float, default=25.0)
    p.add_argument("--min-motion", type=float, default=0.6)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    out_h, out_w = (736, 1280) if args.aspect == "16:9" else (1280, 736)
    paths = resolve_paths()
    out_dir = Path(args.out_dir)
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
    if args.limit > 0:
        records = records[: args.limit]
    print(f"[precompute_vn] {len(records)} clips | {out_w}x{out_h}x{args.num_frames} ({args.aspect}) -> {out_dir}", flush=True)

    device = "cuda:0"
    vae = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(paths.gemma_dir)
    tokenizer.padding_side = "right"
    text_encoder = AutoModelForCausalLM.from_pretrained(paths.gemma_dir, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()

    special_path = out_dir / "_special_text.pt"
    if not special_path.exists():
        null_y, null_m = encode_gemma_prompt(tokenizer, text_encoder, "", device=device)
        neg_y, neg_m = encode_gemma_prompt(tokenizer, text_encoder, NEG_PROMPT, device=device)
        torch.save({"null_y": null_y, "null_mask": null_m, "neg_y": neg_y, "neg_mask": neg_m}, special_path)

    ok_cnt = skip_cnt = 0
    t0 = time.perf_counter()
    for idx, rec in enumerate(records):
        sid = rec["id"]
        dst = out_dir / "videos" / f"{sid}.pt"
        if dst.exists():
            ok_cnt += 1
            continue

        clip, status = extract_clean_vn_clip(
            rec["video_path"],
            num_frames=args.num_frames,
            out_h=out_h,
            out_w=out_w,
            crop_bottom_ratio=float(rec.get("crop_bottom_ratio", 1.0)),
            min_sharpness=args.min_sharpness,
            min_motion=args.min_motion,
        )
        if clip is None:
            skip_cnt += 1
            continue

        vid_t = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
        vid_lat = encode_ltx_vae(vae, vid_t)[0].cpu()
        mid_t = torch.from_numpy(clip[len(clip) // 2]).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
        img_lat = encode_ltx_vae(vae, mid_t)[0].cpu()

        cap_vi = (rec.get("caption_vi") or "").strip()
        cap_en = (rec.get("caption_en") or rec.get("prompt") or "").strip()
        if not cap_vi and not cap_en:
            skip_cnt += 1
            continue

        payload = {
            "id": sid,
            "aspect": args.aspect,
            "vid_latent": vid_lat,
            "img_latent": img_lat,
        }
        if cap_vi:
            p_vi = cap_vi if "motion score:" in cap_vi else f"{cap_vi} motion score: 20."
            payload["y_vi"], payload["mask_vi"] = encode_gemma_prompt(tokenizer, text_encoder, p_vi, device=device)
        if cap_en:
            p_en = cap_en if "motion score:" in cap_en else f"{cap_en} motion score: 20."
            payload["y_en"], payload["mask_en"] = encode_gemma_prompt(tokenizer, text_encoder, p_en, device=device)

        torch.save(payload, dst)
        ok_cnt += 1
        if ok_cnt % 25 == 0 or idx == len(records) - 1:
            print(f"  [ok={ok_cnt} skip={skip_cnt} / {len(records)}] last={status} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"=== PRECOMPUTE VN VIDEO DONE: ok={ok_cnt} skip={skip_cnt} -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
