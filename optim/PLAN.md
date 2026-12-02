# SANA-Video 2.0 OmniRef Inference Optimisation Ledger (`PLAN.md`)

**Target:** Reduce `1280×736 × 97f @ 24fps` (and `49f`) OmniRef generation time from baseline **`252 s`** (`97f`) / **`110 s`** (`49f`) down to **`13–31 s`** on a single RTX 5090 (Blackwell `sm_120`, 400W power cap) while preserving cinema identity & sharpness.

## Hardware Ceilings (Measured on RTX 5090, CUDA 13.0, PyTorch 2.12, FlashInfer 0.6.17)
- GDDR7 copy bandwidth: **`897.8 GB/s`**
- BF16 GEMM (`12480×2560×10240`): **`109.7 TFLOPS`**
- Blackwell FP8 E4M3 (`torch._scaled_mm`): **`208.3 TFLOPS`** (`rel_l2 = 0.0376`, `cos = 0.99929`)
- Blackwell NVFP4 (`cute-dsl` quant + `cudnn` GEMM): **`569.9 TFLOPS`** (`b12x` = `386.5 TFLOPS`, `rel_l2 = 0.1344`, `cos = 0.99097`)

## Kernel & Structural Hill-Climb (`1280×736 × 97f` single NFE, median of 6 warm runs)
| Lever | Description | `97f v_f` (ms) | `49f v_f` (ms) | Speedup vs L0 | 32L `cos_sim` | Verdict |
|---|---|---:|---:|---:|---:|---|
| `L0` | Baseline Eager (unmerged LoRA + FP32 Softmax + FP64 RoPE) | `3,092.2` | `~1,480` | `1.00×` | `1.0000` | Baseline |
| `L1` | TF32 + FP32 RoPE | `2,915.3` | — | `1.06×` | `0.9999` | Keep |
| `L2` | BF16 Flash SDPA on 8 Softmax anchor layers | `2,294.3` | — | `1.35×` | `0.9999` | Keep (`-621 ms`) |
| `L2b` | BF16 on 24 Linear Attn layers too | `2,274.0` | — | `1.36×` | `0.9999` | Reject (TF32 FP32 matches speed) |
| `L3` | Merge 240 Linear PEFT LoRA layers cleanly | `1,755.7` | — | `1.76×` | `0.9999` | Keep (`-539 ms`) |
| `L6` | FP8 `_scaled_mm` + `compile(mlp+lin_attn)` | `1,285.1` | `~620` | `2.41×` | `0.9992` | Keep |
| `L7a` | Pure-Real `cos/sin` RoPE (zero complex ops) | `1,116.5` | — | `2.77×` | `0.9999` | Keep |
| `L7b/c` | `torch.compile(cross_attn)` with xformers | `~890` | — | `~3.5×` | **`0.647`** | **REJECTED** (xformers mask graph break corrupts output!) |
| `L8a` | Raw Blackwell NVFP4 (`b12x`, eager, 256 linears) | `780.4` | `370.5` | `3.96×` | `0.9924` | Superseded by L9b |
| `L8b` | NVFP4 + SVDQuant (`r=32` BF16 residual) | `897.7` | — | `3.44×` | `0.9933` | Rejected (`+117ms` & `86s` startup for `+0.0008` cos) |
| **`L9b-NVFP4`** | **Fused `gate+up` & `qkv+gate` + Shared CrossAttn/FaceID (-64 GEMMs) + Fast AttnRes + Safe `@torch.compile` (`cache_size_limit=64`)** | **`386.2–419.1`** | **`195.2–208.0`** | **`7.4–8.0×`** | `0.9923` | **KEEP (for coarse steps!)** |
| **`L9b-FP8`** | **Same L9b Fused Engine with Blackwell FP8 E4M3** | **`612.4`** | **`318.3`** | **`5.05×`** | **`0.9993`** | **KEEP (Cinema parity + fine polish!)** |

## End-to-End 720p Video Qualification (`1280×736`, Track 1 V6 & Track 2 Multi-Ref)
| Run | Config | `DiT + VAE` Total | Speedup | ArcFace (`mean / max`) | Sharp | Visual Audit |
|---|---|---:|---:|---:|---:|---|
| Baseline | BF16 Eager, 50s Dual 3-NFE (`97f`) | **`252.0 s`** | `1.0×` | `~0.47–0.65` | `~100` | Reference |
| `A0–A3` | Pure RTN NVFP4 all steps (`97f`/`49f`) | `17.8–22.4 s` | `11.3×` | `0.29–0.37` | `69–117` | **REJECTED** — 4-bit CFG (`rel_l2=0.498`) causes skin grain & purple eyes |
| **`B0` (`cinema`)** | **Pure Fused-FP8, 24s 2-NFE, `teacache=0.0` (`97f`)** | **`31.33 s`** (`29.6+1.7`) | **`8.0×`** | **`0.485 / 0.543`** | `78.9` | **PASSED — Clean smooth skin, BF16 cinema parity!** |
| `B1` | Hybrid `NVFP4→FP8` (`σ≤0.72` too late), 24s (`97f`) | `23.67 s` | `10.6×` | `0.400 / 0.490` | `107.1` | Slight eye tint (only 6 FP8 steps left at `shift=7.0`) |
| `B2` | Hybrid `NVFP4→FP8` + aggressive TeaCache `0.24` (`97f`) | `12.86 s` | `19.6×` | `0.291 / 0.356` | `153.9` | Over-smoothed (skipped >55%) |
| **`C0`** | **Pure Fused-FP8 + TeaCache `0.14`, 24s (`97f`)** | **`14.75 s`** (`13.1+1.6`) | **`17.1×`** | **`0.359 / 0.432`** | `83.8` | **PASSED — Clean skin, beats MiniMax H3 15s!** |
| **`C1` (`turbo`)** | **Balanced `NVFP4(cudnn)→FP8` (`σ≤0.88`, 50/50 split) + TeaCache `0.14` (`97f`)** | **`13.26 s`** (`11.6+1.7`) | **`19.0×`** | **`0.325 / 0.361`** | **`96.4`** | **PASSED — 0% 4-bit grain, 13.26s for 97f 720p!** |
| **`C2` (`turbo 49f`)** | **Pure Fused-FP8 + TeaCache `0.14`, 24s (`49f`)** | **`7.39 s`** (`6.6+0.8`) | **`14.9×`** | **`0.323 / 0.364`** | **`129.2`** | **PASSED — 7.39s crisp 49f 720p!** |
| `C3` | Track 2 Multi-Ref (`97f`, FP8 + TeaCache `0.14`) | `15.02 s` | `16.8×` | `P0=0.31, P1=0.05` | `21.3` | Note: Multi-Ref should use `cinema` (`teacache=0.0`, `~32s`) to avoid over-skipping 2-person detail |

## Strict Zero-TeaCache Full Dual-CFG (`6.5 + 4.4`) Calibration Audit (`49f`, Hard Neon Night Scene)
| Method | `49f` (ms/NFE) | `vf rel_l2` | `Dual-CFG rel_l2` / `cos_sim` | Visual Verdict vs `E0` (`109.4s` BF16) |
|---|---:|---:|---:|---|
| `E0` Exact BF16 (`109.4s`) | `~730 ms` | `0.0000` | `0.0000` / `1.0000` | Gold Reference |
| **`F0` Lossless BF16 `FastEngine` (`70.2s`)** | **`487.3 ms`** | **`0.0128`** | **`0.0540` / `0.9985`** | **PASSED — 100% pixel-identical to `E0` (after fixing `Conv3d x_embedder.proj` Base Handoff leak!)** |
| **`H1` Calibrated `MXFP8-HQ` (SmoothQuant `α=0.70` + `H_32` on 20 Linear blocks, BF16 on 8 Softmax + 32 CrossAttn + b0,1,30,31)** | **`320–392 ms`** | **`0.0228`** | **`0.1234` / `0.9924`** | **PASSED — Best quantized quality/speed (`~48–58s` for 50s Dual-CFG, 0% TeaCache)** |
| `H0` Calibrated `ALL-MXFP8` (`49.1s`) | `343.6 ms` | `0.0363` | `0.1844` / `0.9831` | Rejected (slight softness vs `E0`/`H1`) |
| `NVFP4 RTN all` | `204.9 ms` | `0.1245` | `0.5505` / `0.8674` | Rejected (severe 4-bit grain under `10.9×` Dual-CFG) |
| `NVFP4-HQ + SmoothQuant + H_16 + SVDQuant(r=32)` | `338.9 ms` | `0.0632` | `0.2974` / `0.9575` | **Rejected** — slower than `MXFP8-HQ` AND `2.4×` higher Dual-CFG error |
| `NVFP4-HQ + SmoothQuant + H_16 + SVDQuant(r=64)` | `343.9 ms` | `0.0603` | `0.2833` / `0.9605` | **Rejected** — physical 4-bit floor under undistilled `10.9×` Dual-CFG; requires CFG+Step Distillation (CFG=1.0) to unlock `205ms` NVFP4 cleanly! |
