#!/usr/bin/env bash
set -euo pipefail
# Track 1: End-to-end Single-Ref (OmniRef V6) pipeline
# Usage: source configs/paths.env && bash scripts/run_omniref_single.sh

CACHE_DIR="${CACHE_DIR:-./data/omniref_720p_cache}"
OUT_S1="${OUT_S1:-./checkpoints/omniref_single_s1}"
OUT_S2="${OUT_S2:-./checkpoints/omniref_single_s2}"
MANIFEST="${MANIFEST:-./data/single_ref_manifest.jsonl}"

# 1. Precompute 720p latents + SegFormer white-bg head refs + ArcFace metadata
python -m sana_recipe.data.precompute_omniref \
  --manifest "${MANIFEST}" \
  --out-dir "${CACHE_DIR}" \
  --height 736 --width 1280 --num-frames 49 --ref-size 512

# 2. Stage-1: Cross-scene 3D relighting & identity lock (image mode)
python -m sana_recipe.trainers.train_omniref \
  --cache-dir "${CACHE_DIR}" \
  --out-dir "${OUT_S1}" \
  --mode image \
  --lora-rank 128 \
  --steps 1800 \
  --grad-accum 4 \
  --lr-lora 1.2e-4 --lr-id 3.0e-4 \
  --img-prob 0.78 \
  --bg-base-weight 0.40 \
  --ref-jitter 0.06 \
  --face-boost 3.0 \
  --id-loss-weight 0.14

# 3. Stage-2: Joint 49f cinema video adaptation
python -m sana_recipe.trainers.train_omniref \
  --cache-dir "${CACHE_DIR}" \
  --resume "${OUT_S1}/latest" \
  --out-dir "${OUT_S2}" \
  --mode joint \
  --steps 1000 \
  --grad-accum 4 \
  --lr-lora 3.5e-5 --lr-id 8.0e-5 \
  --img-prob 0.35 --video-prob 0.85 \
  --bg-base-weight 0.30 \
  --ref-jitter 0.05 \
  --face-boost 3.5 \
  --id-loss-weight 0.14

# 4. Inference example (1280x736 x 97f @ 24fps)
# python -m sana_recipe.inference.infer_omniref \
#   --ckpt "${OUT_S2}/latest" \
#   --refs /path/to/person.jpg --ref-types face \
#   --prompt "A cinematic 35mm shot of a man sitting at a sunlit sidewalk cafe, smiling naturally..." \
#   --output outputs/single_ref_demo.mp4
