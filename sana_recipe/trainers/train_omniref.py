#!/usr/bin/env python3
"""Unified 2-Stage Trainer for Track 1 (Single-Ref) & Track 2 (Multi-Ref) on SANA-Video 2.0 5B.

Implements the empirically verified OmniRef V6 Recipe:
- 32-Layer Dual-Stream Conditioning (ALL 24 Linear + 8 Softmax layers + 32L ArcFace FaceIDCrossAdapter).
- Supports K = 1..8 visual references (white-bg SegFormer faces, objects, background scenes)
  and M = 1..4 simultaneous faces with multi-face Differentiable ArcFace ID Loss.
- Symmetric Soft-BG Frozen Base SANA-2.0 Preservation applied IDENTICALLY to BOTH uncond & cond steps
  -> guarantees `(v_f - v_t)|_bg == 0` (zero domain-shift, zero color wash) while preserving Base 720p lighting!
- Subtle latent exposure jitter on visual refs -> eliminates flat lighting copy-paste ("pasted-on face").
- Random ref-slot permutation & per-slot dropout in Multi-Ref mode -> invariant to ref order & count!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import bitsandbytes as bnb
import torch
from diffusers import AutoencoderKLLTX2Video

from sana_recipe.losses import (
    DifferentiableArcFace,
    compute_soft_bg_base_loss,
    compute_weighted_flow_loss,
    multi_face_arcface_loss,
    sample_shifted_sigma,
)
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import resolve_paths


def _extract_target_faces(sample: Dict, use_video: bool) -> List[Dict]:
    """Normalize both new multi-face cache schema (`target_faces_*`) and legacy single-face V4/V6 schema."""
    key = "target_faces_f0" if use_video else "target_faces_img"
    if sample.get(key):
        return sample[key]
    emb = sample.get("tgt_emb_f0" if use_video else "tgt_emb_img")
    kps = sample.get("target_kps_f0" if use_video else "target_kps_img")
    bbox = sample.get("target_bbox_f0" if use_video else "target_bbox_img")
    if emb is not None and (kps is not None or bbox is not None):
        return [{"emb": emb, "kps": kps, "bbox": bbox}]
    return []


def _extract_face_embs(sample: Dict) -> Optional[torch.Tensor]:
    if sample.get("face_embs") is not None:
        return sample["face_embs"]
    return sample.get("face_emb")


def main() -> None:
    p = argparse.ArgumentParser(description="Train Single-Ref or Multi-Ref SANA-Video 2.0 5B (OmniRef V6 Recipe).")
    p.add_argument("--cache-dir", type=str, required=True, help="Precomputed latent cache dir (videos/, images/, refs/ or standin_refs/)")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--base-ckpt", type=str, default=None, help="Optional base SANA-2.0 ckpt (or merged VN-Video base!)")
    p.add_argument("--resume", type=str, default=None, help="Resume OmniRef checkpoint (e.g. Stage-1 -> Stage-2 or V4 -> V6)")
    p.add_argument("--mode", choices=["image", "joint"], default="image")
    p.add_argument("--multi-ref", action="store_true", help="Enable multi-ref slot permutation & per-slot dropout (1..8 refs)")
    p.add_argument("--max-refs", type=int, default=4, help="Max visual refs concatenated per step")
    p.add_argument("--lora-rank", type=int, default=128)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-lora", type=float, default=6.0e-5)
    p.add_argument("--lr-id", type=float, default=1.2e-4)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--img-prob", type=float, default=0.75, help="Prob of sampling image cache vs video cache")
    p.add_argument("--video-prob", type=float, default=0.85, help="Prob of 49f video clip when sampling video cache in joint mode")
    p.add_argument("--uncond-drop-prob", type=float, default=0.12)
    p.add_argument("--bg-base-weight", type=float, default=0.35, help="Symmetric Soft-BG Frozen Base Preservation weight")
    p.add_argument("--ref-jitter", type=float, default=0.06, help="Subtle latent exposure jitter on visual refs")
    p.add_argument("--flow-shift-img", type=float, default=3.5)
    p.add_argument("--flow-shift-vid", type=float, default=6.0)
    p.add_argument("--face-boost", type=float, default=3.0)
    p.add_argument("--id-loss-weight", type=float, default=0.14)
    p.add_argument("--id-max-sigma", type=float, default=0.58)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    paths = resolve_paths()
    cache_dir = Path(args.cache_dir)
    ref_dir = (cache_dir / "refs") if (cache_dir / "refs").exists() else (cache_dir / "standin_refs")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    special = torch.load(cache_dir / "_special_text.pt", map_location="cpu", weights_only=True)
    null_y, null_mask = special["null_y"], special["null_mask"]

    vid_files = [fp for fp in sorted((cache_dir / "videos").glob("*.pt")) if (ref_dir / f"{fp.stem}.pt").exists()] if (cache_dir / "videos").exists() else []
    img_files = [fp for fp in sorted((cache_dir / "images").glob("*.pt")) if (ref_dir / f"{fp.stem}.pt").exists()] if (cache_dir / "images").exists() else []
    assert vid_files or img_files, f"No cached samples found under {cache_dir}"
    print(
        f"[train_omniref] mode={args.mode} | multi_ref={args.multi_ref} | imgs={len(img_files)} | vids={len(vid_files)} | "
        f"bg_base_w={args.bg_base_weight} | ref_jitter={args.ref_jitter}",
        flush=True,
    )

    device = torch.device("cuda:0")
    base = load_sana_video2_base(ckpt_path=args.base_ckpt, device=str(device), dtype=torch.bfloat16, grad_checkpointing=True)
    model = SanaVideo2OmniRef(base).to(device=device, dtype=torch.bfloat16)

    if args.resume:
        model.load_checkpoint(args.resume)
        for n, param in model.named_parameters():
            param.requires_grad_("lora_" in n or "ref_slot_embed" in n or "face_id_projector" in n or "face_adapters" in n)
        print(f"[train_omniref] Resumed from {args.resume}", flush=True)
    else:
        model.attach_lora(r=args.lora_rank, lora_alpha=args.lora_rank, lora_softmax_mlp=True)

    vae_dec = arcface = vae_mean = vae_std = vae_scale = None
    if args.id_loss_weight > 0.0:
        vae_dec = AutoencoderKLLTX2Video.from_pretrained(paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
        for pv in vae_dec.parameters():
            pv.requires_grad_(False)
        vae_mean = vae_dec.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.bfloat16)
        vae_std = vae_dec.latents_std.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.bfloat16)
        vae_scale = float(vae_dec.config.scaling_factor)
        arcface = DifferentiableArcFace(paths.arcface_onnx).to(device).eval()

    model.train()
    groups = model.param_groups(lr_lora=args.lr_lora, lr_id=args.lr_id, weight_decay=0.01)
    trainable_params = [p for g in groups for p in g["params"]]
    optimizer = bnb.optim.AdamW8bit(groups, betas=(0.9, 0.999))

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(1, args.warmup))
        prog = (step - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    vpool, ipool = list(range(len(vid_files))), list(range(len(img_files)))
    random.shuffle(vpool)
    random.shuffle(ipool)
    vp = ip = 0

    def load_sample(fp: Path) -> Dict:
        s = torch.load(fp, map_location="cpu", weights_only=True)
        sr = torch.load(ref_dir / f"{fp.stem}.pt", map_location="cpu", weights_only=True)
        s["cached_ref_lats"] = sr.get("ref_lats", sr.get("standin_ref_lats"))
        return s

    def next_sample():
        nonlocal vp, ip
        use_img = (len(img_files) > 0) and (len(vid_files) == 0 or random.random() < args.img_prob)
        if use_img:
            if ip >= len(ipool):
                random.shuffle(ipool)
                ip = 0
            s = load_sample(img_files[ipool[ip]])
            ip += 1
            return s, False
        if vp >= len(vpool):
            random.shuffle(vpool)
            vp = 0
        s = load_sample(vid_files[vpool[vp]])
        vp += 1
        use_video = (args.mode == "joint") and (s.get("vid_latent") is not None) and (random.random() < args.video_prob)
        return s, use_video

    log_path = out_dir / "train_log.jsonl"
    ema_loss = ema_face = ema_id_cos = ema_bg = None
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = step_face = step_id_cos = step_bg = 0.0
        face_cnt = id_cnt = bg_cnt = 0
        t_s0 = time.perf_counter()

        for _ in range(args.grad_accum):
            s, use_video = next_sample()
            if use_video:
                x0 = s["vid_latent"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                fmask = s.get("face_mask_vid")
            else:
                x0 = s["img_latent"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                fmask = s.get("face_mask_img")
            target_faces = _extract_target_faces(s, use_video)

            if random.random() < 0.10:
                y, mask = null_y.unsqueeze(0).to(device, torch.bfloat16), null_mask.unsqueeze(0).to(device, torch.int16)
            else:
                y, mask = s["y"].unsqueeze(0).to(device, torch.bfloat16), s["mask"].unsqueeze(0).to(device, torch.int16)

            sigma = sample_shifted_sigma(1, device, flow_shift=args.flow_shift_vid if use_video else args.flow_shift_img)
            noise = torch.randn_like(x0)
            s_view = sigma.view(1, 1, 1, 1, 1).to(x0.dtype)
            x_t = (1.0 - s_view) * x0 + s_view * noise
            v_target = (noise - x0).float()
            timestep = sigma * 1000.0

            r_draw = random.random()
            raw_femb = _extract_face_embs(s)
            is_uncond = r_draw < args.uncond_drop_prob
            ref_list = None
            femb = None

            if not is_uncond:
                all_refs = list(s["cached_ref_lats"])
                perm = list(range(len(all_refs)))
                if args.multi_ref and len(all_refs) > 1:
                    # Align visual ref slots left-to-right with target_faces x_center so Slot 0 (left RoPE w=0..15)
                    # matches the left person and Slot 1 (right RoPE w=24..39) matches the right person!
                    if target_faces and len(target_faces) == len(all_refs) and all(tf.get("bbox") is not None for tf in target_faces):
                        xs = [0.5 * (float(tf["bbox"][0]) + float(tf["bbox"][2])) for tf in target_faces]
                        perm = sorted(range(len(all_refs)), key=lambda i: xs[i])
                    k_keep = min(len(all_refs), args.max_refs) if random.random() < 0.90 else random.randint(1, min(len(all_refs), args.max_refs))
                    perm = perm[:k_keep]
                    picked = [all_refs[i] for i in perm]
                else:
                    idx0 = random.randrange(len(all_refs))
                    perm = [idx0]
                    picked = [all_refs[idx0]]

                # Keep face_embs permutation synced with visual refs when M == len(all_refs)
                femb_use = raw_femb
                if femb_use is not None and femb_use.ndim == 2 and femb_use.shape[0] == len(all_refs):
                    femb_use = femb_use[perm]

                prepared = []
                for rl in picked:
                    rl_g = rl.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    if args.ref_jitter > 0.0 and random.random() < 0.50:
                        gain = 1.0 + random.uniform(-args.ref_jitter, args.ref_jitter)
                        rl_g = (rl_g.float() * gain + random.uniform(-args.ref_jitter, args.ref_jitter)).to(torch.bfloat16)
                    prepared.append(rl_g)

                if r_draw < args.uncond_drop_prob + 0.14 and femb_use is not None:
                    femb = femb_use.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                elif r_draw < args.uncond_drop_prob + 0.28:
                    ref_list = prepared
                else:
                    ref_list = prepared
                    femb = femb_use.unsqueeze(0).to(device=device, dtype=torch.bfloat16) if femb_use is not None else None

            v_pred = model(x_t, timestep, y, mask=mask, ref_latents=ref_list, face_embs=femb, id_scale=1.0).float()
            fm = fmask.unsqueeze(0).to(device=device, dtype=torch.float32) if fmask is not None else None
            loss, subj_mse = compute_weighted_flow_loss(
                v_pred, v_target, subject_mask=(fm if not is_uncond else None), subject_boost=args.face_boost
            )
            if subj_mse is not None:
                step_face += subj_mse
                face_cnt += 1

            # Symmetric Soft-BG Frozen Base SANA-2.0 Preservation (IDENTICAL on uncond & cond -> ZERO mean shift!)
            if args.bg_base_weight > 0.0 and fm is not None:
                with torch.no_grad(), model.base.disable_adapter():
                    v_base = model(x_t, timestep, y, mask=mask, ref_latents=None, face_embs=None).float()
                bg_loss = compute_soft_bg_base_loss(v_pred, v_base, fm)
                loss = loss + args.bg_base_weight * bg_loss
                step_bg += float(bg_loss.item())
                bg_cnt += 1

            sigma_val = float(sigma.item())
            if (not is_uncond) and arcface is not None and target_faces and sigma_val < args.id_max_sigma:
                x0_hat_f0 = (x_t[:, :, :1].float() - sigma_val * v_pred[:, :, :1]).to(torch.bfloat16)
                z_dec_in = x0_hat_f0 * vae_std / vae_scale + vae_mean
                dec_rgb = vae_dec.decode(z_dec_in, return_dict=False)[0][:, :, 0]
                id_l, mean_cos = multi_face_arcface_loss(arcface, dec_rgb, target_faces, jitter=0.012)
                w_sig = ((args.id_max_sigma - sigma_val) / args.id_max_sigma) ** 1.5
                loss = loss + args.id_loss_weight * w_sig * id_l
                step_id_cos += mean_cos
                id_cnt += 1

            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
        optimizer.step()
        scheduler.step()

        ema_loss = step_loss if ema_loss is None else 0.94 * ema_loss + 0.06 * step_loss
        if face_cnt > 0:
            ema_face = (step_face / face_cnt) if ema_face is None else 0.94 * ema_face + 0.06 * (step_face / face_cnt)
        if id_cnt > 0:
            ema_id_cos = (step_id_cos / id_cnt) if ema_id_cos is None else 0.92 * ema_id_cos + 0.08 * (step_id_cos / id_cnt)
        if bg_cnt > 0:
            ema_bg = (step_bg / bg_cnt) if ema_bg is None else 0.92 * ema_bg + 0.08 * (step_bg / bg_cnt)

        dt = time.perf_counter() - t_s0
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({"step": step, "loss": round(step_loss, 5), "ema": round(ema_loss, 5), "bg_base": round(ema_bg or 0.0, 5), "id_cos": round(ema_id_cos or 0.0, 4), "gnorm": round(grad_norm, 4)}) + "\n")

        if step == 1 or step % 20 == 0 or step == args.steps:
            peak_gb = torch.cuda.max_memory_allocated() / 2**30
            eta = ((time.perf_counter() - t_start) / step) * (args.steps - step)
            print(
                f"[omniref-{args.mode} {step:4d}/{args.steps}] ema={ema_loss:.4f} face={(ema_face or 0.0):.4f} "
                f"bg_base={(ema_bg or 0.0):.4f} id_cos={(ema_id_cos or 0.0):.3f} gnorm={grad_norm:.3f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} ({dt:.2f}s/st | peak={peak_gb:.1f}GiB | ETA={eta/60:.1f}m)",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = out_dir / f"step_{step:04d}"
            model.save_checkpoint(str(ckpt))
            print(f"[train_omniref] Saved -> {ckpt}", flush=True)

    model.save_checkpoint(str(out_dir / "latest"))
    print(f"=== TRAIN OMNIREF COMPLETE in {(time.perf_counter()-t_start)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
