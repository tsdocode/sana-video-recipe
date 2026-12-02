#!/usr/bin/env bash
set -euo pipefail
# Track 2: End-to-end Multiple-Ref (2-4 people + objects/props + scene) pipeline
# Usage: source configs/paths.env && bash scripts/run_omniref_multi.sh

CACHE_DIR="${CACHE_DIR:-./data/omniref_multi_720p_cache}"
SINGLE_CKPT="${SINGLE_CKPT:-./checkpoints/omniref_single_s2/latest}"
OUT_MULTI_S1="${OUT_MULTI_S1:-./checkpoints/omniref_multi_s1}"
OUT_MULTI_S2="${OUT_MULTI_S2:-./checkpoints/omniref_multi_s2}"
MANIFEST="${MANIFEST:-./data/multi_ref_manifest.jsonl}"

# 1. Precompute multi-ref 720p latents (supports 1..4 faces + objects/scenes per sample)
python -m sana_recipe.data.precompute_omniref \
  --manifest "${MANIFEST}" \
  --out-dir "${CACHE_DIR}" \
  --height 736 --width 1280 --num-frames 49 --ref-size 512

# 2. Multi-Ref Image Adaptation (warm-started from converged Single-Ref checkpoint)
python -m sana_recipe.trainers.train_omniref \
  --cache-dir "${CACHE_DIR}" \
  --resume "${SINGLE_CKPT}" \
  --out-dir "${OUT_MULTI_S1}" \
  --mode image \
  --multi-ref --max-refs 4 \
  --steps 1500 \
  --grad-accum 4 \
  --lr-lora 6.0e-5 --lr-id 1.2e-4 \
  --img-prob 0.70 \
  --bg-base-weight 0.35 \
  --ref-jitter 0.06 \
  --face-boost 3.0 \
  --id-loss-weight 0.14

# 3. Multi-Ref Joint 49f Video Adaptation
python -m sana_recipe.trainers.train_omniref \
  --cache-dir "${CACHE_DIR}" \
  --resume "${OUT_MULTI_S1}/latest" \
  --out-dir "${OUT_MULTI_S2}" \
  --mode joint \
  --multi-ref --max-refs 4 \
  --steps 1200 \
  --grad-accum 4 \
  --lr-lora 3.5e-5 --lr-id 8.0e-5 \
  --img-prob 0.35 --video-prob 0.85 \
  --bg-base-weight 0.30 \
  --ref-jitter 0.05 \
  --face-boost 3.5 \
  --id-loss-weight 0.14

# 4. Multi-Ref Inference example (2 people + prop)
# python -m sana_recipe.inference.infer_omniref \
#   --ckpt "${OUT_MULTI_S2}/latest" \
#   --refs alice.jpg bob.jpg coffee_cup.png --ref-types face face object \
#   --prompt "A cinematic 35mm medium two-shot of a woman and a man laughing together at a Hanoi cafe..." \
#   --output outputs/multi_ref_demo.mp4
