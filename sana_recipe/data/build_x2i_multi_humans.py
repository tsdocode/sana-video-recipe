#!/usr/bin/env python3
"""Stream globally diverse 2-person cross-scene 720p pairs from yzwang/X2I-subject-driven (download_images_two.tar.gz).

Zero 40+ GB archive downloads:
- Streams `retrieval/download_images_two.tar.gz` directly via HTTPS in memory.
- Groups real-world photos per celebrity/public-figure pair folder ("Person A and Person B").
- For each pair with >= 2 distinct high-res photos:
    * Source photo: detects BOTH faces (det >= 0.78), isolates each head cleanly onto pure white
      512x512 via SegFormer (Ref A + Ref B).
    * Target photo (a DIFFERENT real-world photo of the same pair -> true cross-scene, cross-lighting!):
      verifies BOTH Person A and Person B appear with ArcFace cosine in [0.52, 0.94] (strictly
      distinct identities `cos(A, B) < 0.35`, zero face swapping!), crops a sharp 16:9 1280x736 frame
      covering both faces, pairs with the clean English spatial caption from `web-image-3.jsonl`
      (stripping `<img><|image_1|></img>` tags and replacing `MAN-1`/`WOMAN-1` placeholders cleanly),
      and caches LTX-2.3 VAE latents + Gemma-2-2B-IT embeddings + multi-face ArcFace metadata!
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video
from huggingface_hub import hf_hub_download, hf_hub_url
from insightface.app import FaceAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_recipe.utils import (
    NEG_PROMPT,
    ReferencePreprocessor,
    encode_gemma_prompt,
    encode_ltx_vae,
    resolve_paths,
)


def clean_x2i_caption(raw: str) -> str:
    txt = re.sub(r"<img><\|image_\d+\|></img>", "", raw or "")
    # Replace placeholder tags like MAN-1, WOMAN-2, PERSON-1, PLAYER-1 naturally
    txt = re.sub(r"\b(MAN|WOMAN|PERSON|PLAYER|BOY|GIRL|ACTOR|ACTRESS)-\d+\b", lambda m: f"the {m.group(1).lower()}", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ,.")
    if not txt:
        txt = "A sharp candid cinematic photograph of two people standing together in natural lighting"
    if "motion score:" not in txt:
        txt = txt + ". motion score: 20."
    return txt


def crop_16x9_covering_faces(bgr: np.ndarray, bboxes: List[np.ndarray], out_w: int = 1280, out_h: int = 736) -> np.ndarray:
    """Crop a 16:9 frame centered on the union of both faces while keeping headroom."""
    H, W = bgr.shape[:2]
    target_ar = out_w / out_h
    ux1 = min(float(b[0]) for b in bboxes)
    uy1 = min(float(b[1]) for b in bboxes)
    ux2 = max(float(b[2]) for b in bboxes)
    uy2 = max(float(b[3]) for b in bboxes)
    cx = 0.5 * (ux1 + ux2)
    cy = 0.45 * uy1 + 0.55 * uy2  # slightly bias upward for headroom

    if (W / H) >= target_ar:
        crop_h = H
        crop_w = int(round(crop_h * target_ar))
        x0 = int(round(cx - crop_w * 0.5))
        x0 = max(0, min(W - crop_w, x0))
        y0 = 0
    else:
        crop_w = W
        crop_h = int(round(crop_w / target_ar))
        y0 = int(round(cy - crop_h * 0.48))
        y0 = max(0, min(H - crop_h, y0))
        x0 = 0

    crop = bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    interp = cv2.INTER_AREA if crop.shape[0] >= out_h else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_w, out_h), interpolation=interp)


def main() -> None:
    p = argparse.ArgumentParser(description="Stream 2-person cross-scene 720p pairs from X2I download_images_two.tar.gz.")
    p.add_argument("--out-dir", type=str, required=True, help="Target omniref_multi_720p_cache directory")
    p.add_argument("--target-count", type=int, default=1000)
    p.add_argument("--min-sim", type=float, default=0.52)
    p.add_argument("--max-sim", type=float, default=0.94)
    p.add_argument("--ref-size", type=int, default=512)
    p.add_argument("--verify-grid", type=str, default="/home/sang/work/track2_x2i_multi_check.png")
    args = p.parse_args()

    paths = resolve_paths()
    out_dir = Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "refs").mkdir(parents=True, exist_ok=True)

    # 1) Load spatial captions keyed by output_image basename/relpath from web-image-3.jsonl
    print("[x2i_multi] Loading captions from web-image-3.jsonl...", flush=True)
    jpath = hf_hub_download("yzwang/X2I-subject-driven", "web-image-3.jsonl", repo_type="dataset")
    cap_by_out: Dict[str, str] = {}
    cap_by_folder: Dict[str, str] = {}
    with open(jpath, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out_img = d.get("output_image", "")
            ins = d.get("instruction", "")
            if out_img and ins:
                # e.g. "retrieval/download_images_two/Michael Douglas and Catherine Zeta-Jones/Bing_0008.webp"
                parts = out_img.split("/")
                if len(parts) >= 2:
                    key = f"{parts[-2]}/{parts[-1]}"
                    if key not in cap_by_out:
                        cap_by_out[key] = ins
                    if parts[-2] not in cap_by_folder:
                        cap_by_folder[parts[-2]] = ins
    print(f"[x2i_multi] Indexed {len(cap_by_out)} exact captions across {len(cap_by_folder)} pairs", flush=True)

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

    existing = sorted((out_dir / "images").glob("x2i_m_*.pt"))
    saved = len(existing)
    seen_pairs = set()
    for ep in existing:
        try:
            seen_pairs.add(torch.load(ep, map_location="cpu", weights_only=True).get("pair", ""))
        except Exception:
            pass
    if saved >= args.target_count:
        print(f"[x2i_multi] Already have {saved} >= {args.target_count} samples!", flush=True)
        return

    url = hf_hub_url("yzwang/X2I-subject-driven", "retrieval/download_images_two.tar.gz", repo_type="dataset")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"[x2i_multi] Streaming {url} (existing={saved}, target={args.target_count})...", flush=True)

    verify_rows = []
    cur_folder: Optional[str] = None
    folder_imgs: List[Tuple[str, np.ndarray, List]] = []  # (fname, bgr, top2_faces)
    folders_scanned = 0
    t0 = time.perf_counter()

    def process_folder(folder_name: str, items: List[Tuple[str, np.ndarray, List]]) -> bool:
        nonlocal saved
        if len(items) < 2:
            return False
        # Try finding a valid cross-scene pair (ref_item, tgt_item) where BOTH Person A and Person B match cleanly!
        # Sort by sharpness * min_face_det descending for best ref quality
        best_pair = None
        best_score = -1.0
        for i in range(len(items)):
            fn_r, bgr_r, faces_r = items[i]
            e_r0, e_r1 = faces_r[0].normed_embedding, faces_r[1].normed_embedding
            # Ensure the 2 people in ref are genuinely distinct people!
            if float(np.dot(e_r0, e_r1)) > 0.35:
                continue
            for j in range(len(items)):
                if i == j:
                    continue
                fn_t, bgr_t, faces_t = items[j]
                e_t0, e_t1 = faces_t[0].normed_embedding, faces_t[1].normed_embedding
                # Optimal bipartite matching between (r0, r1) and (t0, t1)
                s_dir = (float(np.dot(e_r0, e_t0)), float(np.dot(e_r1, e_t1)))
                s_swp = (float(np.dot(e_r0, e_t1)), float(np.dot(e_r1, e_t0)))
                if min(s_dir) >= min(s_swp):
                    s0, s1, tf0, tf1 = s_dir[0], s_dir[1], faces_t[0], faces_t[1]
                else:
                    s0, s1, tf0, tf1 = s_swp[0], s_swp[1], faces_t[1], faces_t[0]
                if not (args.min_sim <= s0 <= args.max_sim and args.min_sim <= s1 <= args.max_sim):
                    continue
                # Reject near-duplicate images (same photo resized)
                if s0 > 0.94 and s1 > 0.94:
                    continue
                score = min(s0, s1) + 0.25 * (s0 + s1)
                if score > best_score:
                    best_score = score
                    best_pair = (fn_r, bgr_r, faces_r[0], faces_r[1], fn_t, bgr_t, tf0, tf1, s0, s1)

        if best_pair is None:
            return False

        fn_r, bgr_r, rf0, rf1, fn_t, bgr_t, tf0, tf1, s0, s1 = best_pair
        # Crop crisp 1280x736 target frame covering BOTH faces, then re-detect on exact 1280x736 frame for exact kps/bbox!
        tgt_720 = crop_16x9_covering_faces(bgr_t, [tf0.bbox, tf1.bbox], out_w=1280, out_h=736)
        sh = float(cv2.Laplacian(cv2.cvtColor(tgt_720, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if sh < 28.0:
            return False

        det_720 = app.get(tgt_720)
        if len(det_720) < 2:
            return False
        # Match ref0 & ref1 onto exact 1280x736 target frame
        ref_embs = [rf0.normed_embedding.astype(np.float32), rf1.normed_embedding.astype(np.float32)]
        used = set()
        target_faces_img = []
        mask_2d = np.zeros((736 // 32, 1280 // 32), dtype=np.float32)
        for re_vec in ref_embs:
            bi, bs = -1, -1.0
            for fi, df in enumerate(det_720):
                if fi in used:
                    continue
                sim = float(np.dot(re_vec, df.normed_embedding))
                if sim > bs:
                    bs, bi = sim, fi
            if bi < 0 or bs < args.min_sim - 0.05:
                return False
            used.add(bi)
            df = det_720[bi]
            x1, y1, x2, y2 = [float(v) for v in df.bbox]
            if min(x2 - x1, y2 - y1) < 55:
                return False
            kps = df.kps.astype(np.float32).copy()
            kps[:, 0] /= 1280.0
            kps[:, 1] /= 736.0
            target_faces_img.append(
                {
                    "emb": torch.from_numpy(df.normed_embedding.astype(np.float32)),
                    "kps": torch.from_numpy(kps),
                    "bbox": torch.tensor([x1 / 1280.0, y1 / 736.0, x2 / 1280.0, y2 / 736.0], dtype=torch.float32),
                    "sim": bs,
                }
            )
            lx1 = max(0, int((x1 - 0.25 * (x2 - x1)) // 32))
            ly1 = max(0, int((y1 - 0.35 * (y2 - y1)) // 32))
            lx2 = min(1280 // 32, int((x2 + 0.25 * (x2 - x1)) // 32) + 1)
            ly2 = min(736 // 32, int((y2 + 0.30 * (y2 - y1)) // 32) + 1)
            mask_2d[ly1:ly2, lx1:lx2] = 1.0

        # SegFormer pure white-bg head crop for BOTH Ref A and Ref B!
        wb0 = preproc.process_face_bgr(bgr_r, face_bbox=rf0.bbox, out_size=args.ref_size, crop_scale=1.65)
        wb1 = preproc.process_face_bgr(bgr_r, face_bbox=rf1.bbox, out_size=args.ref_size, crop_scale=1.65)
        rl0 = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(wb0, device=device))[0].cpu()
        rl1 = encode_ltx_vae(vae, preproc.bgr_to_vae_tensor(wb1, device=device))[0].cpu()

        tgt_rgb = cv2.cvtColor(tgt_720, cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(tgt_rgb).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
        img_lat = encode_ltx_vae(vae, img_t)[0].cpu()

        raw_cap = cap_by_out.get(f"{folder_name}/{fn_t}") or cap_by_folder.get(folder_name, "")
        prompt_str = clean_x2i_caption(raw_cap)
        y, mask = encode_gemma_prompt(tokenizer, text_encoder, prompt_str, device=device)

        sid = f"x2i_m_{saved:04d}"
        torch.save(
            {
                "id": sid,
                "pair": folder_name,
                "num_refs": 2,
                "ref_types": ["face", "face"],
                "img_latent": img_lat,
                "face_mask_img": torch.from_numpy(mask_2d).unsqueeze(0).unsqueeze(0).to(torch.float16),
                "target_faces_img": target_faces_img,
                "face_embs": torch.from_numpy(np.stack(ref_embs, axis=0)),
                "y": y,
                "mask": mask,
            },
            out_dir / "images" / f"{sid}.pt",
        )
        torch.save({"ref_lats": [rl0, rl1], "ref_types": ["face", "face"]}, out_dir / "refs" / f"{sid}.pt")

        if len(verify_rows) < 8:
            row = np.concatenate([cv2.resize(wb0, (240, 240)), cv2.resize(wb1, (240, 240)), cv2.resize(tgt_720, (426, 240))], axis=1)
            cv2.putText(row, f"{sid} s=({s0:.2f},{s1:.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
            verify_rows.append(row)

        saved += 1
        if saved % 25 == 0 or saved == args.target_count:
            print(f"  [x2i_multi {saved:4d}/{args.target_count}] folders={folders_scanned} last='{folder_name}' sims=({s0:.2f},{s1:.2f}) ({time.perf_counter()-t0:.1f}s)", flush=True)
        return True

    with urllib.request.urlopen(req, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if saved >= args.target_count:
                    break
                if not member.isfile():
                    continue
                name = member.name
                if not name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                parts = name.split("/")
                if len(parts) < 2:
                    continue
                folder = parts[-2]
                fname = parts[-1]

                if cur_folder is not None and folder != cur_folder:
                    folders_scanned += 1
                    process_folder(cur_folder, folder_imgs)
                    folder_imgs = []
                    if saved >= args.target_count:
                        break
                cur_folder = folder

                if folder in seen_pairs:
                    continue
                if len(folder_imgs) >= 7:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read()
                if not raw:
                    continue
                try:
                    arr = np.frombuffer(raw, np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                except Exception:
                    continue
                if bgr is None or min(bgr.shape[:2]) < 420:
                    continue
                faces = [f for f in app.get(bgr) if float(f.det_score) >= 0.78 and min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= 64]
                if len(faces) != 2:
                    continue
                # Sort faces left-to-right for consistency
                faces.sort(key=lambda f: f.bbox[0])
                folder_imgs.append((fname, bgr, faces))

    if cur_folder and folder_imgs and saved < args.target_count:
        folders_scanned += 1
        process_folder(cur_folder, folder_imgs)

    if verify_rows and args.verify_grid:
        cv2.imwrite(args.verify_grid, np.concatenate(verify_rows, axis=0))
        print(f"[x2i_multi] Saved visual verification grid -> {args.verify_grid}", flush=True)
    print(f"=== X2I MULTI-HUMAN COMPLETE: saved={saved} from {folders_scanned} folders in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
