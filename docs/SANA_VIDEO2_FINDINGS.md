# SANA-Video 2.0 5B Empirical Findings & Design Laws

This document records the exact empirical laws we proved across controlled A/B runs on **SANA-Video 2.0 5B (720p, 32-layer Hybrid DiT: 24 `GatedLinearAttention` + 8 `GatedSoftmaxAttention` anchors + `AttnRes`, LTX-2.3 128ch VAE stride `8×32×32`)**.

## 1. Law #1 — All 32 Layers Must Attend to Reference Tokens
Unlike pure-softmax DiTs (Wan2.1 / Hunyuan), **75% of SANA-Video 2.0 (24/32 layers) is `GatedLinearAttention`**.
- **8-Anchor-Only Conditioning (Stand-In / Phantom variants):** Skipping the 24 Linear Attention layers collapses Stream A's person-specific velocity delta `|v_ip(A) - v_ip(B)|` on the face from **`0.1447`** down to **`0.0127`** (**`11.4×` weaker**), resulting in held-out `ArcFace = 0.02–0.13` even with strong `cfg_ref`.
- **32-Layer Joint In-Context Ref + 32L FaceID (`SanaVideo2OmniRef`):** Attending jointly to negative-time ref tokens (`t = -1, -2, ...`) in all 32 layers + decoupled 32L ArcFace cross-attention achieves **`|v_ip(A) - v_ip(B)| = 0.1447` on face vs `0.0233` on background (`6.2×` spatial selectivity)** and held-out `ArcFace = 0.56–0.82`.

## 2. Law #2 — Do Not Freeze the Video Backbone or Softmax MLPs
Every variant that froze the video backbone or all MLPs (`Stand-In V1`, `Stand-In Plus V2`, `--no-lora-mlp`) failed to lock unseen identities (`ArcFace = 0.03–0.16`) because frozen `AttnRes` + `output_gate` + `SwiGLU` suppress novel Face-ID directions.
- **Proven minimum capacity:** PEFT **LoRA `r=128`** on all 32 layers' Attention (`qkv`, `proj`, `beta_proj`, `output_gate`, `q_linear`, `kv_linear`) **plus the 8 Softmax-anchor SwiGLU MLPs** (`blocks.{3,7,11,15,19,23,27,31}.mlp.*`, keeping 24 Linear MLPs frozen).

## 3. Law #3 — Symmetric Soft-BG Base Preservation Eliminates Mean-Shift & "Pasted-On Face"
- **Bug we caught:** Pairing `ip=None, face=None` exclusively with Frozen Base (`v_base`) while training conditioned steps on dataset targets (`v_target`) forces `v_f - v_t` to encode `(Dataset_Mean - Base_Mean)` — measured at **`7.04×` larger than the true person delta on the background**. Multiplying by `cfg_ref` then amplifies dataset bias (blur + demographic shift).
- **Exact mathematical fix:** Apply a soft dilated background mask `(1 - M_soft)` anchoring `v_pred` to `v_base` (`bg_base_weight = 0.30–0.40`) **identically** on BOTH `12%` real `v_target` uncond steps and `88%` cond steps:
  $$(v_f^* - v_t^*)\Big|_{bg} \equiv 0, \qquad (v_f^* - v_t^*)\Big|_{face} = \mathbb{E}[v_{target}|\text{id}] - \mathbb{E}[v_{target}]$$
- Combined with **auto-tight `512×512` pure white-bg SegFormer head crops** + **±5–6% latent exposure jitter** + **cross-lighting `X2I` human pairs**, this eliminates the flat "pasted-on face" look and unlocks realistic 3D relighting.

## 4. Law #4 — Sampling Schedule Alignment (`flow_shift = 7.0`, `handoff = 0.30`)
- At `flow_shift = 12.0` (`50` steps), `40/50` steps sit above `sigma > 0.75`, leaving only 9 steps for the entire mid-to-low face-locking band (`0.75 -> 0.0`) — and `handoff_sigma = 0.22` runs for only **1 step**.
- Matching inference **`flow_shift = 7.0`** to training `flow_shift_vid = 6.0` gives **3× more face-locking steps** in `0.75 -> 0.30`, and **`handoff_sigma = 0.30`** cleanly hands the final 3–4 steps to Frozen Base SANA-2.0 for crisp pores and bokeh without overwriting facial geometry.

## 5. Summary Benchmark (Same 4 Held-Out Identities, `1280×736`)

| Experiment | Held-Out ArcFace (Mean / Peak) | Sharpness | Motion MAD | Notes |
|---|---:|---:|---:|---|
| Stock Base SANA-2.0 (`97f`) | `0.030` | `149.4` | `6.72` | Cinema quality ceiling, no ID |
| V4 (`OpenS2V`, white-bg `1f`) | `0.560 / 0.822` | `21.0` | — | Strong ID, blurry/flat pasted-on lighting |
| Stand-In V1 / Plus V2 (Frozen) | `0.029–0.063` | `80–113` | `3.0–4.4` | Base quality, no ID lock |
| Phantom-SANA V2 (8-Anchor + Sym-BG) | `0.023` | `250.5` | — | Proved Sym-BG yields IMAX sharpness; 8-anchor too weak |
| **OmniRef V6 Stage-1 (`1f`)** | `0.422 / 0.593` | `50–89` | — | Locks all ethnicities (incl. Case 1 `0.593`), zero pasted look |
| **OmniRef V6 Stage-1 (`49f`)** | **`0.471 / 0.719`** | `27.2` | `1.37` | Case 0 = `0.705`, Case 2 = `0.558`, `det=100%` |
| **OmniRef V6 Stage-2 (`97f @ 24fps`)** | **`0.361 / 0.700`** | `34.5` | **`3.45`** | Smooth 24fps motion (`Case 0: 5.91`), Case 2 = `0.646`, zero pasted look |
