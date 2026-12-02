# sana-video-recipe

Production fine-tuning recipes, architecture wrappers, data pipelines, and empirical findings for **SANA-Video 2.0 5B (720p, `1280×736 @ 24fps`)** across three focused tracks:

1. **Track 1 — Omni-Ref (Single-Subject Identity-Locked Video):** Cast a reference person into brand-new 720p cinema scenes with natural 3D relighting and zero "pasted-on face" artifacts (our empirically proven **OmniRef V6** recipe).
2. **Track 2 — Multiple-Ref (Multi-Subject / Person + Object + Scene Composition):** Compose `1..4` simultaneous people + objects/props + background scenes using per-slot negative-time 3D RoPE (`t = -1..-K`), multi-face ArcFace cross-attention, and multi-face differentiable ArcFace ID loss.
3. **Track 3 — Vietnamese Video Adaptation (`16:9` & `9:16`):** Fine-tune SANA-Video 2.0 on Vietnamese cinema, streetscapes, culture, and vertical short dramas with **bilingual VI/EN Gemma-2-2B-IT conditioning** and clean LoRA merging into Track 1 & 2.

---

## Key Empirical Findings on SANA-Video 2.0 5B

> Full ablation numbers and architecture diagnostics live in [docs/SANA_VIDEO2_FINDINGS.md](docs/SANA_VIDEO2_FINDINGS.md).

- **All 32 layers must read ref tokens:** 75% of SANA-Video 2.0 (24/32 layers) is `GatedLinearAttention`. Restricting reference tokens to only the 8 Softmax anchor layers (Stand-In / Phantom style) weakens pure person-specific signal by **`11.4×`** (`0.0127` vs `0.1447`).
- **LoRA `r=128` on 32L Attention + 8 Softmax SwiGLU MLPs:** Freezing the video backbone or all MLPs caps unseen identity lock (`ArcFace < 0.16`).
- **Symmetric Soft-BG Base Preservation:** Applying soft dilated background regularization (`bg_base_weight = 0.30–0.40`) **identically** to both uncond (`12%`) and cond (`88%`) steps mathematically eliminates CFG domain-shift (`(v_f - v_t)|_bg = 0`) while preserving Stock Base SANA-2.0 lighting & sharpness.
- **Auto-tight white-bg SegFormer head crops + latent exposure jitter:** Breaks 2D copy-paste and flat webcam lighting transfer ("pasted-on face").
- **Aligned inference schedule (`flow_shift = 7.0`, `handoff_sigma = 0.30`):** Gives 3× more face-locking steps than `flow_shift = 12.0` while letting Frozen Base SANA-2.0 polish fine pores & bokeh in the final 3–4 steps.

---

## Repository Layout

```text
sana-video-recipe/
├── configs/
│   ├── paths.example.env            # Local model/repo paths template
│   ├── omniref_single.yaml          # Track 1: Single-Ref (OmniRef V6)
│   ├── omniref_multi.yaml           # Track 2: Multi-Ref (1..4 subjects/objects)
│   └── vn_video.yaml                # Track 3: Vietnamese Video (16:9 & 9:16)
├── docs/
│   ├── SANA_VIDEO2_FINDINGS.md      # Empirical laws & ablation table
│   ├── MULTI_REF_DESIGN.md          # Multi-subject slots, loss & curriculum
│   └── VIETNAMESE_VIDEO_DESIGN.md   # VN curation, bilingual VI/EN & VN+OmniRef stacking
├── sana_recipe/
│   ├── utils/                       # Paths, LTX-2.3 VAE, Gemma-2-2B-IT, SegFormer ref preprocessor
│   ├── models/                      # Base loader, 32L Dual-Stream SanaVideo2OmniRef, SanaVideo2DomainLoRA
│   ├── losses/                      # Differentiable single/multi-face ArcFace + Zero-Shift flow losses
│   ├── data/                        # Precompute scripts for Single/Multi-Ref & Vietnamese Videos
│   ├── trainers/                    # train_omniref.py (Track 1 & 2) + train_vn_video.py (Track 3)
│   └── inference/                   # infer_omniref.py + infer_vn_video.py
└── scripts/
    ├── run_omniref_single.sh
    ├── run_omniref_multi.sh
    └── run_vn_video.sh
```

---

## Quickstart

### 1. Environment & Paths
```bash
pip install -r requirements.txt
cp configs/paths.example.env configs/paths.env
# Edit configs/paths.env to point to your local Sana repo, SANA-Video 2.0 5B 720p, LTX-2.3 VAE, Gemma-2-2B-IT, and buffalo_l
source configs/paths.env
```

### 2. Track 1 — Finetune Omni-Ref (Single Reference)
```bash
# Precompute 720p latents + SegFormer white-bg head refs + ArcFace metadata
python -m sana_recipe.data.precompute_omniref \
  --manifest data/single_ref_manifest.jsonl \
  --out-dir data/omniref_720p_cache

# Stage-1 (image identity lock & 3D relighting) -> Stage-2 (joint 49f cinema video)
bash scripts/run_omniref_single.sh

# Inference (1280x736 x 97f @ 24fps)
python -m sana_recipe.inference.infer_omniref \
  --ckpt checkpoints/omniref_single_s2/latest \
  --refs person.jpg --ref-types face \
  --prompt "A cinematic 35mm shot of a man smiling at a sunlit outdoor cafe table..." \
  --output outputs/single_demo.mp4
```

### 3. Track 2 — Finetune Multiple-Ref (2–4 People + Objects)
See [docs/MULTI_REF_DESIGN.md](docs/MULTI_REF_DESIGN.md) and [scripts/run_omniref_multi.sh](scripts/run_omniref_multi.sh).
```bash
# Multi-Ref inference (2 people + prop)
python -m sana_recipe.inference.infer_omniref \
  --ckpt checkpoints/omniref_multi_s2/latest \
  --refs alice.jpg bob.jpg guitar.png --ref-types face face object \
  --prompt "A cinematic medium two-shot of a woman and a man playing an acoustic guitar in a warm cafe..." \
  --output outputs/multi_demo.mp4
```

### 4. Track 3 — Finetune Vietnamese Video (`16:9` Cinema or `9:16` Short Drama)
See [docs/VIETNAMESE_VIDEO_DESIGN.md](docs/VIETNAMESE_VIDEO_DESIGN.md) and [scripts/run_vn_video.sh](scripts/run_vn_video.sh).
```bash
# Precompute clean Vietnamese clips (scene-cut/blur filtered + bilingual VI/EN Gemma embeddings)
python -m sana_recipe.data.precompute_vn_video \
  --manifest data/vn_video_manifest.jsonl \
  --out-dir data/vn_video_720p_cache \
  --aspect 16:9 --num-frames 49

# Train Vietnamese Video LoRA & optionally export merged base for Omni-Ref stacking
python -m sana_recipe.trainers.train_vn_video \
  --cache-dir data/vn_video_720p_cache \
  --out-dir checkpoints/sana2_vn_video_lora \
  --export-merged checkpoints/sana2_vn_merged_base.pth

# Generate with native Vietnamese prompt
python -m sana_recipe.inference.infer_vn_video \
  --lora-dir checkpoints/sana2_vn_video_lora/latest \
  --prompt "Cảnh quay điện ảnh 35mm một quán cà phê vỉa hè phố cổ Hà Nội buổi sáng nắng nhẹ..." \
  --output outputs/vn_hanoi.mp4
```

### Composing Vietnamese Video + Omni-Ref / Multi-Ref
Train Track 3 first and export `--export-merged checkpoints/sana2_vn_merged_base.pth`, then pass `--base-ckpt checkpoints/sana2_vn_merged_base.pth` to `train_omniref.py` and `infer_omniref.py` to place any reference actor(s) & props inside authentic Vietnamese scenes.

---

## Fast Blackwell (`sm_120`) NVFP4 & FP8 Inference Engine

`sana_recipe/inference/fast_engine.py` accelerates SANA-Video 2.0 5B OmniRef by **`8× – 19×`** on RTX 5090 (`3,092 ms → 386 ms/NFE` in NVFP4 / `612 ms/NFE` in FP8) via fused SwiGLU `gate+up` & Attention `qkv+gate`, shared Cross-Attention/FaceID Q & Proj (`-64` GEMMs), cached BlockAttnRes, zero-latency Base Detail Handoff, safe `@torch.compile`, and TeaCache. See [optim/PLAN.md](optim/PLAN.md) for the full benchmark ledger.

| Preset (`--preset`) | Precision & Schedule | `1280×736 × 97f` | `1280×736 × 49f` | Speedup | Best For |
|---|---|---:|---:|---:|---|
| `bf16_ref` (Baseline) | Eager BF16, 50s Dual-CFG | `252.0 s` | `110.0 s` | `1.0×` | Exact reference |
| **`cinema`** | Fused **FP8 E4M3**, 28s Hybrid-CFG, no TeaCache | **`48.1 s`** | **`~23.0 s`** | **`5.2×`** | Zero-skip cinema parity |
| **`balanced`** *(default)* | Hybrid **NVFP4 (`cudnn`) → FP8** (`σ≤0.88`), 28s Hybrid-CFG, TeaCache `0.05` | **`24.3 s`** | **`~13.5 s`** | **`10.4×`** | **Indistinguishable from `cinema` (`48s`) at 2× speed!** |
| **`turbo`** | Hybrid **NVFP4 (`cudnn`) → FP8** (`σ≤0.88`), 24s Hybrid-CFG, TeaCache `0.05` | **`~20.5 s`** | **`11.9 s`** | **`12.3×`** | **Fastest cinema-grade 49f (`11.9s`, `ArcFace=0.588/0.615`!)** |

```bash
# Cinema preset (31.3s for 97f, 16s for 49f)
python -m sana_recipe.inference.infer_omniref --ckpt ... --refs face.jpg --preset cinema --prompt "..." --output out.mp4

# Turbo preset (13.3s for 97f, 7.4s for 49f — Hybrid Blackwell NVFP4 -> FP8 + TeaCache!)
python -m sana_recipe.inference.infer_omniref --ckpt ... --refs face.jpg --preset turbo --prompt "..." --output out_turbo.mp4
```
