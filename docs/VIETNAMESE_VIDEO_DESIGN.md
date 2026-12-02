# Track 3 Design — Vietnamese Video Fine-Tuning & Composable VN + OmniRef

Fine-tuning **SANA-Video 2.0 5B** to natively generate authentic Vietnamese people, streetscapes, cinema lighting, signage, props, and vertical short-drama formats — responsive to **both Vietnamese and English prompts**.

## 1. Why Stock SANA-Video 2.0 Needs Domain Fine-Tuning for Vietnam
- Stock SANA-Video 2.0 defaults to generic East Asian (Chinese/Japanese) or Western faces, architecture, and street signage even when prompted with `"Hanoi"` or `"Saigon"`.
- **Gemma-2-2B-IT** (SANA-Video 2.0's text encoder) **already has strong native Vietnamese language understanding**, but SANA's `y_proj` + DiT blocks were trained predominantly on English captions and non-Vietnamese video footage.

## 2. Vietnamese Video Recipe (`sana_recipe/models/vn_lora.py`, `train_vn_video.py`)
1. **Curated Data Pipeline (`precompute_vn_video.py`):**
   - **Automated Quality Gates:** Strict `stride=1` contiguous `49f`/`97f` clips, Laplacian sharpness filter (`>= 25`), motion floor (`>= 0.6`), hard scene-cut rejection (`max_mad / med_mad`), and optional bottom-crop (`0.84–0.88`) to remove TikTok/Vietnamese hardcoded subtitles.
   - **Dual Aspect Ratio Support:**
     - `16:9` (`1280×736`) for Vietnamese cinema, documentaries, commercials, streetscapes.
     - `9:16` (`736×1280`) for Vietnamese vertical short dramas, TikTok/Reels, mobile storytelling.
   - **Bilingual Captioning (`caption_vi` + `caption_en`):**
     - Store BOTH Vietnamese and English descriptions per clip (e.g. generated with Gemini 2.5 Flash / Qwen2.5-VL using a structured cinema-caption prompt covering subject, clothing, Vietnamese setting details, lighting, and camera movement).
     - Randomly sample `60%` Vietnamese / `40%` English per training step so the model responds equally well in both languages.
2. **Targeted LoRA Adaptation:**
   - LoRA `r=64` (for `1k–5k` clips) or `r=128` (for `10k+` clips) on:
     - All 32 Attention blocks (`qkv`, `proj`, `beta_proj`, `output_gate`, `q_linear`, `kv_linear`)
     - 8 Softmax-anchor SwiGLU MLPs
     - **`y_proj.fc1` & `y_proj.fc2`** (crucial for mapping Vietnamese tokens like *áo dài, nón lá, cà phê sữa đá, xe máy, hẻm Sài Gòn, phố cổ Hà Nội, đèn lồng Hội An* into visual features!)
   - **Gentle Base Prior Anchor (`prior_anchor_weight = 0.08`):** Keeps SANA-Video 2.0's smooth 24fps motion physics intact while shifting domain aesthetics to Vietnam.

## 3. Recommended Vietnamese Data Buckets (Target: 2,000–10,000 Clean Clips)
| Bucket | Share | Visual Focus |
|---|---:|---|
| Vietnamese People & Dialogue (Cinema / TV / Short Drama) | 35% | Authentic Vietnamese facial features, natural expressions, indoor/cafe/office lighting |
| Streetscapes & Daily Life (Hà Nội, Sài Gòn, Đà Nẵng, Hội An) | 30% | Motorbikes, plastic stools, sidewalk phở/cà phê, alleys (*hẻm*), Vietnamese shop signs, tropical rain & golden hour |
| Cultural & Landscapes (Áo dài, Hạ Long, Sa Pa, Mekong Delta) | 20% | Traditional attire, lanterns, boats, mountains, coastal roads |
| Clean Camera Motion & Close-ups | 15% | Smooth gimbal push-ins, tracking shots, hand/food close-ups (keeps motion fluid) |

## 4. Composing Track 3 (VN Video) + Track 1/2 (Omni-Ref / Multi-Ref)
Because `SanaVideo2DomainLoRA` supports clean `merge_into_base()` (`--export-merged checkpoints/sana2_vn_merged_base.pth`), you can build a **Vietnamese Reference-to-Video model** with zero architecture changes:
1. Train Track 3 Vietnamese Video LoRA → export merged `sana2_vn_merged_base.pth`.
2. Pass `--base-ckpt checkpoints/sana2_vn_merged_base.pth` into `sana_recipe/trainers/train_omniref.py` (Track 1 Single-Ref or Track 2 Multi-Ref)!
3. Result: Cast **any user's reference face(s) & props** directly into **authentic Vietnamese cinema scenes** with native Vietnamese prompt support!
