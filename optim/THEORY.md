# SANA-Video 2.0 5B OmniRef Inference — Theoretical Ceilings (`RTX 5090`, 400W Power Cap)

## 1. Measured Hardware Capabilities (2026-12-02, GPU 0)
- **GPU:** NVIDIA GeForce RTX 5090 (Blackwell `sm_120`, 32,607 MiB GDDR7, power limit `400.0 W`)
- **Software:** PyTorch `2.12.0+cu130`, CUDA `13.0`, Triton `3.7.0`, `flash_attn`, `sageattention`, `fla 0.6.0`
- **Measured GDDR7 copy bandwidth:** `897.8 GB/s`
- **Measured BF16 GEMM (`12288×2560×10240`, exact SwiGLU shape):** `109.7 TFLOPS` (under 400W cap)
- **Measured FP8 GEMM (`torch._scaled_mm`, same shape):** `177.6 TFLOPS` (`1.62×` over BF16)

## 2. Per-NFE Theoretical Compute & Memory Floors (`1280×736 × 97f @ 24fps`, 2 Refs)
- **Tokens per NFE:** `N_vid = 13 × 23 × 40 = 11,960` + `N_ref = 2 × 16 × 16 = 512` = **`12,472` tokens**
- **Active DiT parameters:** `~4.47B` (32 blocks: 24 `GatedLinearAttention` + 8 `GatedSoftmaxAttention`, `hidden=2560`, `SwiGLU 4×`)
- **GEMM FLOPs / NFE:** `2 × 4.47e9 × 12,472 ≈ 111.5 TFLOPs`
- **8-Anchor Softmax Attention FLOPs / NFE:** `4 × 8 × 12,472² × 2560 ≈ 12.7 TFLOPs`
- **Total Compute / NFE:** `~124.2 TFLOPs` (strongly **compute-bound**; weight read `9 GB / 898 GB/s = 10 ms` is `<1%` of runtime!)
- **Theoretical NFE Floors (under 400W power cap):**
  - **BF16 Roofline Floor:** `124.2 / 109.7 = 1.13 s/NFE` *(practical ~75% MFU ≈ `~1.3–1.5 s/NFE`)*
  - **FP8 Roofline Floor:** `124.2 / 177.6 = 0.70 s/NFE` *(practical ~75% MFU ≈ `~0.85–0.95 s/NFE`)*
- **At `49f` (`7 × 23 × 40 + 512 = 6,952` tokens, `~64.3 TFLOPs`):**
  - **BF16 Floor:** `~0.59 s/NFE` | **FP8 Floor:** `~0.36 s/NFE`

## 3. Baseline Bottleneck Profile (`3,110 ms/NFE` on 300 text tokens; `~1,680 ms/NFE` on real 60-token prompts)
Top CUDA bottlenecks caught by `torch.profiler`:
1. `fmha_cutlassF_f32_aligned` (8 Softmax layers forced to FP32 by `fp32_attention=True`): **`902 ms` (`28.4%`)**
2. `cutlass_80_simt_sgemm` (24 Linear Attention `v@k^T` forced to FP32 SIMT): **`238 ms` (`7.5%`)**
3. Unfused elementwise (`float64` RoPE + RMSNorm + AdaLN + SiLU + AttnRes): **`~650 ms` (`20.4%`)**
4. Unmerged PEFT LoRA + BF16 GEMMs: **`~1,155 ms` (`36.3%`)**

## 4. Target End-to-End Video Latency Budget (Goal: ~15–30s like MiniMax H3!)
- **Baseline (`97f` 4s 720p, 50 steps × 3 NFE):** **`252 s`**
- **Target Path:**
  - Kernel + Merge + Compile + FP8 + SageAttention: `~0.75–0.90 s/NFE` (`97f`) / `~0.40 s/NFE` (`49f`)
  - Algorithmic (2-NFE CFG + 25-step DPM-2M/UniPC + TeaCache ~1.6×): `~30–35` effective NFEs
  - **Projected `97f` (4s 720p): `~22–30 s`** (**`8–11×` speedup!**)
  - **Projected `49f` (2s 720p): `~12–16 s`** (**right at MiniMax H3's `15s`!**)
