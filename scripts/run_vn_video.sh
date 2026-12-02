#!/usr/bin/env bash
set -euo pipefail
# Track 3: End-to-end Vietnamese Cinema / Street / Short-Drama Video Fine-Tuning
# Usage: source configs/paths.env && bash scripts/run_vn_video.sh

CACHE_DIR="${CACHE_DIR:-./data/vn_video_720p_cache}"
OUT_DIR="${OUT_DIR:-./checkpoints/sana2_vn_video_lora}"
MERGED_BASE="${MERGED_BASE:-./checkpoints/sana2_vn_merged_base.pth}"
MANIFEST="${MANIFEST:-./data/vn_video_manifest.jsonl}"
ASPECT="${ASPECT:-16:9}"   # Set 9:16 for Vietnamese vertical short-drama (736x1280)

# 1. Precompute clean Vietnamese clips with scene-cut/blur filtering & bilingual VI/EN Gemma embeddings
python -m sana_recipe.data.precompute_vn_video \
  --manifest "${MANIFEST}" \
  --out-dir "${CACHE_DIR}" \
  --aspect "${ASPECT}" \
  --num-frames 49 \
  --min-sharpness 25.0 \
  --min-motion 0.6

# 2. Train Vietnamese Video LoRA + export merged VN base for optional Omni-Ref / Multi-Ref stacking!
python -m sana_recipe.trainers.train_vn_video \
  --cache-dir "${CACHE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --lora-rank 64 \
  --steps 2000 \
  --grad-accum 4 \
  --lr 8.0e-5 \
  --video-prob 0.75 \
  --vi-prompt-prob 0.60 \
  --prior-anchor-weight 0.08 \
  --export-merged "${MERGED_BASE}"

# 3. Inference with native Vietnamese prompt!
# python -m sana_recipe.inference.infer_vn_video \
#   --lora-dir "${OUT_DIR}/latest" \
#   --aspect "${ASPECT}" \
#   --prompt "Cảnh quay điện ảnh 35mm một cô gái Việt Nam mặc áo dài trắng đi bộ chậm rãi qua phố cổ Hội An lúc hoàng hôn, ánh nắng vàng chiếu qua đèn lồng lụa." \
#   --output outputs/vn_hoian_demo.mp4
