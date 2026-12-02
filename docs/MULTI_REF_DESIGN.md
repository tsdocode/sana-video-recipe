# Track 2 Design — Multiple-Reference Video Fine-Tuning (`OmniRef Multi`)

Extending our proven Single-Ref **OmniRef V6** recipe to **2–4 simultaneous references** (multiple people + objects/props + background scene) on SANA-Video 2.0 5B.

## 1. Architecture (Already Built in `sana_recipe/models/omniref.py`)
- **Stream A (Visual Reference Slots `K = 1..8`):**
  - Each reference image `k` is encoded by LTX-2.3 VAE (`512×512 -> 16×16 = 256` tokens) and tagged with:
    1. Distinct negative temporal 3D RoPE coordinate `t = -(k + 1)` (`t = -1, -2, -3, -4`) via `.conj()`.
    2. Learnable zero-init slot embedding `ref_slot_embed[k]`.
    3. Clean `t_ref = 0` AdaLN modulation.
  - Attended jointly across **all 32 layers** (24 Linear + 8 Softmax).
- **Stream B (Multi-Face ArcFace Cross-Attention `M = 1..4`):**
  - `FaceIDProjector` takes `[B, M, 512]` normalized embeddings for all `M` people in the scene, adds `face_slot_emb[m]`, and produces `M × 16` tokens (`[B, M*16, 1024]`) attended in all 32 `FaceIDCrossAdapter` layers.
- **Multi-Face Differentiable ArcFace Loss (`sana_recipe/losses/arcface.py`):**
  - During training, `precompute_omniref.py` matches every detected face in target frame `f0` / mid-frame to its corresponding reference person embedding.
  - `multi_face_arcface_loss` warps and aligns **each person's face independently** from the decoded predicted `x0_hat` and averages `(1 - cos_sim)` across all `M` people — preventing identity blending / face swapping between Person A and Person B!

## 2. Training Curriculum & Anti-Swap Tricks
1. **Warm-Start from Track 1 (Single-Ref):** Never train Multi-Ref from scratch. Start from a converged Single-Ref checkpoint (`--resume`) where single-person identity and 3D relighting are already solved.
2. **Random Slot Permutation & Per-Slot Dropout (`--multi-ref`):**
   - Randomly shuffle `refs` order every step so no slot specializes into "left person" or "right person".
   - Randomly drop a subset of refs (keep `1..min(K, max_refs)`) so the same checkpoint handles 1, 2, 3, or 4 refs seamlessly.
3. **Recommended Multi-Ref Data Mix:**
   - **45% Multi-Person (2–3 actors):** Cinema two-shots / dialogue scenes (e.g. `Omni-R2V multi_content`, curated film clips, or multi-character TV scenes) with SegFormer white-bg head crop per actor + spatial captioning (*"the man on the left wearing glasses speaks to the woman on the right..."*).
   - **30% Person + Object/Prop:** Person white-bg head ref + segmented object/product/outfit ref (e.g. `X2I-subject-driven` object + human pairs, `Subjects200K` objects).
   - **25% Single-Person Anchor:** Prevents single-person ArcFace regression.
4. **Symmetric Soft-BG Base Preservation (`bg_base_weight = 0.30–0.35`):**
   - `face_mask` is the **union** of all detected target subjects' masks, keeping the shared scene background sharp and grounded in Base SANA-2.0 lighting.
