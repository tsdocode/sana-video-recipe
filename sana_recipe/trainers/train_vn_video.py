#!/usr/bin/env python3
"""Track 3 Trainer: Fine-Tune SANA-Video 2.0 5B on Vietnamese Cinema / Street / Short-Drama Videos.

Key design choices:
- Bilingual VI/EN Prompt Sampling: randomly draws Vietnamese (`y_vi`) or English (`y_en`) Gemma-2-2B-IT
  embeddings per sample + trains `y_proj` LoRA so SANA-Video 2.0 understands authentic Vietnamese terms
  (áo dài, phở, cà phê sữa đá, xe máy, phố cổ Hà Nội, hẻm Sài Gòn, đèn lồng Hội An...).
- Joint Still + Video Mixing: trains 75% on 49f/97f clips (`flow_shift_vid=6.0`) and 25% on mid-frames
  (`flow_shift_img=3.5`) for razor-sharp Vietnamese architectural details + smooth 24fps motion.
- Gentle Base Prior Anchor (`--prior-anchor-weight 0.08`): softly anchors LoRA updates to Frozen Base
  SANA-2.0 (`disable_adapter()`) to prevent catastrophic forgetting of general lighting & motion physics.
- Optional `--export-merged` saves a fused `.pth` base checkpoint ready to plug straight into
  Track 1 (Omni-Ref) or Track 2 (Multi-Ref)!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import bitsandbytes as bnb
import torch

from sana_recipe.losses import sample_shifted_sigma
from sana_recipe.models import SanaVideo2DomainLoRA, load_sana_video2_base


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune SANA-Video 2.0 5B LoRA on Vietnamese Videos.")
    p.add_argument("--cache-dir", type=str, required=True, help="Output dir from precompute_vn_video.py")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--base-ckpt", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--warmup", type=int, default=80)
    p.add_argument("--video-prob", type=float, default=0.75, help="Prob of full video vs still frame")
    p.add_argument("--vi-prompt-prob", type=float, default=0.60, help="Prob of Vietnamese vs English prompt when both exist")
    p.add_argument("--uncond-prob", type=float, default=0.10, help="CFG empty-prompt dropout")
    p.add_argument("--prior-anchor-weight", type=float, default=0.08, help="Gentle Base SANA-2.0 anchor to protect motion physics")
    p.add_argument("--flow-shift-img", type=float, default=3.5)
    p.add_argument("--flow-shift-vid", type=float, default=6.0)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--export-merged", type=str, default=None, help="Optional path to export merged base .pth for OmniRef stacking")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    special = torch.load(cache_dir / "_special_text.pt", map_location="cpu", weights_only=True)
    null_y, null_mask = special["null_y"], special["null_mask"]

    vid_files = sorted((cache_dir / "videos").glob("*.pt"))
    assert len(vid_files) >= 1, f"No cached VN videos found in {cache_dir / 'videos'}"
    print(f"[train_vn_video] clips={len(vid_files)} | r={args.lora_rank} | steps={args.steps} | vi_prob={args.vi_prompt_prob}", flush=True)

    device = torch.device("cuda:0")
    base = load_sana_video2_base(ckpt_path=args.base_ckpt, device=str(device), dtype=torch.bfloat16, grad_checkpointing=True)
    model = SanaVideo2DomainLoRA(base).to(device=device, dtype=torch.bfloat16)
    if args.resume:
        model.load_checkpoint(args.resume)
        for n, param in model.named_parameters():
            param.requires_grad_("lora_" in n)
        print(f"[train_vn_video] Resumed LoRA from {args.resume}", flush=True)
    else:
        model.attach_lora(r=args.lora_rank, lora_alpha=args.lora_rank, train_softmax_mlp=True, train_y_embedder=True)

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(1, args.warmup))
        prog = (step - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    pool = list(range(len(vid_files)))
    random.shuffle(pool)
    ptr = 0

    def next_clip():
        nonlocal ptr
        if ptr >= len(pool):
            random.shuffle(pool)
            ptr = 0
        fp = vid_files[pool[ptr]]
        ptr += 1
        return torch.load(fp, map_location="cpu", weights_only=True)

    log_path = out_dir / "train_log.jsonl"
    ema_loss = ema_anchor = None
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = step_anchor = 0.0
        t_s0 = time.perf_counter()

        for _ in range(args.grad_accum):
            s = next_clip()
            use_video = random.random() < args.video_prob
            x0 = (s["vid_latent"] if use_video else s["img_latent"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)

            if random.random() < args.uncond_prob:
                y, mask = null_y, null_mask
            elif "y_vi" in s and "y_en" in s:
                use_vi = random.random() < args.vi_prompt_prob
                y, mask = (s["y_vi"], s["mask_vi"]) if use_vi else (s["y_en"], s["mask_en"])
            elif "y_vi" in s:
                y, mask = s["y_vi"], s["mask_vi"]
            else:
                y, mask = s["y_en"], s["mask_en"]

            y = y.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            mask = mask.unsqueeze(0).to(device=device, dtype=torch.int16)

            sigma = sample_shifted_sigma(1, device, flow_shift=args.flow_shift_vid if use_video else args.flow_shift_img)
            noise = torch.randn_like(x0)
            s_view = sigma.view(1, 1, 1, 1, 1).to(x0.dtype)
            x_t = (1.0 - s_view) * x0 + s_view * noise
            v_target = (noise - x0).float()
            timestep = sigma * 1000.0

            v_pred = model(x_t, timestep, y, mask=mask).float()
            loss = (v_pred - v_target).pow(2).mean()

            if args.prior_anchor_weight > 0.0:
                with torch.no_grad(), model.base.disable_adapter():
                    v_base = model(x_t, timestep, y, mask=mask).float()
                anchor_l = (v_pred - v_base).pow(2).mean()
                loss = loss + args.prior_anchor_weight * anchor_l
                step_anchor += float(anchor_l.item()) / args.grad_accum

            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        optimizer.step()
        scheduler.step()

        ema_loss = step_loss if ema_loss is None else 0.94 * ema_loss + 0.06 * step_loss
        ema_anchor = step_anchor if ema_anchor is None else 0.94 * ema_anchor + 0.06 * step_anchor

        dt = time.perf_counter() - t_s0
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({"step": step, "loss": round(step_loss, 5), "ema": round(ema_loss, 5), "anchor": round(ema_anchor, 5), "gnorm": round(gnorm, 4)}) + "\n")

        if step == 1 or step % 20 == 0 or step == args.steps:
            peak_gb = torch.cuda.max_memory_allocated() / 2**30
            eta = ((time.perf_counter() - t_start) / step) * (args.steps - step)
            print(
                f"[vn-video {step:4d}/{args.steps}] ema={ema_loss:.4f} anchor={ema_anchor:.4f} gnorm={gnorm:.3f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} ({dt:.2f}s/st | peak={peak_gb:.1f}GiB | ETA={eta/60:.1f}m)",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = out_dir / f"step_{step:04d}"
            model.save_checkpoint(str(ckpt))
            print(f"[train_vn_video] Saved LoRA -> {ckpt}", flush=True)

    model.save_checkpoint(str(out_dir / "latest"))
    if args.export_merged:
        merged = model.merge_into_base()
        Path(args.export_merged).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": merged.state_dict()}, args.export_merged)
        print(f"[train_vn_video] Exported merged VN base checkpoint -> {args.export_merged}", flush=True)

    print(f"=== TRAIN VN VIDEO COMPLETE in {(time.perf_counter()-t_start)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
