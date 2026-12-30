# Bellows T6: Single-Die Burn Training Scaling Limits (25M to 250M on Vega II)

**Date:** 2026-12-29
**Base commit:** `76c59a3` (T4 mixed-precision AMP-FP16 on `main`)
**Hardware:** Intel Mac Pro (`MacPro7,1`), single headless AMD Radeon Pro Vega II Duo die (`gfx906`, Metal wave64, 64 CUs, `32 GiB` HBM2, `3.50 GiB` `maxBufferLength`, `IORegistryEntryID = 0x0000000100000c47`, `DiscreteGpu(0)` in `bellows-train`)
**Safety guardrails:** All GPU runs serialized via `tools/bellows-gpu-run` (`--profile train --cool-to 62`, AppleSMC `1120 W` rail stop / `1228 W` SMC clamp, `82 C` thermal stop, `2.25 GiB` free-VRAM stop -> `~29.15 GiB` usable VRAM budget out of `31.41 GiB` idle free).

---

## 1. Executive Summary

Bellows T6 establishes the practical single-die training limits of `bellows-train` on one `32 GiB` Vega II die at **25M, 50M, 100M, and 250M parameters** across memory footprint, context length, throughput, power/thermals, and wall-clock time to target validation quality.

Key engineering findings and outcomes:

1. **Four scaling bottlenecks found and eliminated (T6b):**
   - **Apple `MPS_F16` `> 3072` output-width cliff (`-44%` TFLOP/s):** On `gfx906`, Apple `MPSMatrixMultiplication` drops from `20.3-22.7 TFLOP/s` to `12.1-12.8 TFLOP/s` whenever output columns `N > 3072` (`NT`/`NN`) or `TN` rows `rM > 3072` (hitting 250M `D=1024, F=4096` `fc1_fwd`, `fc2_dx`, `fc1_dw`, and `fc2_dw`). Disjoint `beta = 0.0` `2048`-wide output tiling via `MPSMatrixMultiplication` matrix origins recovers **`1.53x-1.59x`** (`19.3-20.4 TFLOP/s`) with `0.0` extra memory and `0.0` extra FP16 rounding.
   - **Batched Split-K cutoff on `768x768` and `1024x1024` `w_q/k/v/o` `dW`:** Extending T4's batched `MPS_F16` Split-K (`sk=4/8`) from `512x512` up to `d_in <= 1024 && d_out <= 1024` (while keeping rectangular MLP `dW` such as `512x2048` on `sk=1` + `swap_t`) accelerates `768x768` `dW` by **`3.43x`** (`6.76 -> 23.15 TFLOP/s`) and `1024x1024` `dW` by **`2.77x`** (`8.44 -> 23.40 TFLOP/s`).
   - **Batched strict-FP32 wave64 Metal optimizer (`--optim-backend metal`):** Replaces `N` per-tensor WGSL `AdamW` and `global_norm` launches (`134-326` tensors) with one `MTLCommandBuffer` per phase (`t6_optim_w64.metal`, 4/4 PSOs audited `th_max = 1024, th_width = 64`), mutating weights and moments **100% in-place** (`oop = 0`) when uniquely owned via `can_mut()` (with bit-exact alias-safe out-of-place fallback). Eliminates `~1.0 GiB` transient optimizer VRAM at 250M and speeds up `global_norm` by `3.8x-5.0x`.
   - **Memory-bounded gradient accumulation (`--grad-accum-steps K`):** Detaching scalar microbatch loss (`loss.clone().inner()`) before `.backward()` and draining completed microbatches (`device.sync()`) before microbatch `mb + 1` cuts 250M `8,192`-target VRAM from `18.37 GiB` (`B=8 x A=2` undrained) to **`11.65 GiB`** (`-6.71 GiB`) and **`8.72 GiB`** (`B=4 x A=4`, `-9.53 GiB`) at `< 0.3%` step-time overhead.
2. **End-to-end speedups vs unmodified T4 (`76c59a3`) at `T = 512` (AMP-FP16, `0` fallbacks, `0` overflows):**
   - **12.9M T4 headline (`B=64, T=128, D=512`):** `62.61 -> 58.20 ms/step` (**`1.076x`**, `140,766 targets/s`, `11.181 TFLOP/s`).
   - **25.7M (`B=16, T=512`):** `154.76 -> 150.44 ms/step` (**`1.029x`**, `54,454 targets/s`, `9.636 TFLOP/s`, `-100 MiB`).
   - **50.4M (`B=16, T=512`):** `250.90 -> 219.39 ms/step` (**`1.144x`**, `37,340 targets/s`, `12.378 TFLOP/s`, `-295 MiB`).
   - **100.0M (`B=16, T=512`):** `492.01 -> 433.88 ms/step` (**`1.134x`**, `18,881 targets/s`, `12.495 TFLOP/s`, `-442 MiB`).
   - **253.0M (`B=8, T=512`):** `745.23 -> 641.12 ms/step` (**`1.162x`**, `6,389 targets/s`, `10.461 TFLOP/s`, **`-1,023 MiB`**; also **`1.258x` faster and `-4.12 GiB` smaller** than 250M strict FP32 at `806.68 ms` / `+15,165 MiB`).
   - **253.0M (`B=16, T=512`):** `1,334.02 -> 1,063.17 ms/step` (**`1.255x`**, `7,705 targets/s`, **`12.616 TFLOP/s`**, `-976 MiB`).
   - **Peak end-to-end throughput (`T = 128, B = 64`):** **`14.499 TFLOP/s`** at 100M, **`14.344 TFLOP/s`** at 50M, and **`14.034 TFLOP/s`** at 250M (exceeding Vega II's `14.2 TFLOP/s` theoretical FP32 ceiling on a complete forward + backward + optimizer step).
3. **Practical memory and context-length limits (`29.15 GiB` usable ceiling):**
   - Across all 4 tiers, AMP-FP16 VRAM follows a universal linear law with `< 0.3%` error: **`~18.6 B/param` static base + `~78-80 B / (L * D)` per active token `M = B * T`**, with **zero `O(T^2)` attention VRAM growth** (FlashAttention-style `O(T)` Metal kernel + lazy `CausalRuntimeCache` mask).
   - Verified single-die ceilings (`free >= 2.25 GiB`):
     - **25M:** up to **`B = 160` at `T = 512`** (`25.69 GiB`, `minFree = 2.53 GiB`) and **`T = 32,768` at `B = 1`** (`10.85 GiB`, `3,639 targets/s`, `6.413 TFLOP/s`).
     - **50M:** up to **`B = 112` at `T = 512`** (`24.09 GiB`, `minFree = 4.06 GiB`; `B = 128` tripped the `2.25 GiB` guard at `2.02 GiB` free) and **`T = 16,384` at `B = 1`** (`7.80 GiB`).
     - **100M:** up to **`B = 56` at `T = 512`** (`24.44 GiB`, `minFree = 4.32 GiB`) and **`T = 16,384` at `B = 1`** (`14.92 GiB`, `2,614 targets/s`).
     - **250M:** up to **`B = 28` at `T = 512`** (`25.89 GiB`, `minFree = 3.08 GiB`), **`T = 8,192` at `B = 1`** (`16.81 GiB`), **`T = 12,288` at `B = 1`** (`22.89 GiB`, `minFree = 6.14 GiB`, `1,564 targets/s`, `7.085 TFLOP/s`), and `T = 4,096` with `B=1 x A=2` in only `11.70 GiB`.
4. **Time to target quality & power/Chinchilla planning:**
   - On TinyShakespeare (`B=16, T=256`, `4,096` targets/step, `64` frozen validation windows, `0` overflows across every run):
     - Sample efficiency improves monotonically from `0.89M` -> `25M` -> `50M` (`<= 2.75 bpb`: `1,150 -> 500 -> 400` steps, `4.71M -> 2.05M -> 1.64M` targets), while wall-clock time to `<= 2.75 bpb` scales with step cost (`24.6 s` at `0.89M`, `46.1 s` at `25M`, `49.1 s` at `50M`, `119.6 s` at `100M`, `362.6 s` at `250M`).
     - At 250M, a continuous 700-step (`7.6 min`) AMP-FP16 run held rock-steady at `602.47 ms/step` (`0.75%` drift, `0` overflows, `final_scale = 8192`), reaching `val_bpb = 2.6394` at `PG2R p90 = 405.1 W`, `PDTR max = 667.4 W`, and `T_max = 41.0 C`.
   - **Single-die Chinchilla (`20 * P` tokens) wall-time projections:** `2.3-2.6 h` (25M), `7.1-7.5 h` (50M), `28.4-29.4 h` (100M), and `182.4 h` / `7.6 days` (250M).
   - **AppleSMC multi-die warning for T7/T8:** One active Vega II die draws `~315 W` above idle (`PDTR ~ 656 W`). Two-die training (T7) projects `~960 W` DC (safe below `1,120 W` / `1,228 W`), whereas unthrottled four-die 250M training (T8) projects `~1,590 W` DC and **would latch MacPro7,1's `1,228 W` SMC clamp** unless paced or power-budgeted.

---

## 2. Canonical 4-Tier Model Family (`DH = 64`, `V = 256`, `F = 4 * D`)

All tiers use `d_head = 64` (matching T4's peak wave64 causal attention path), byte vocabulary `V = 256`, `linear_bias = true`, and standard Pre-LN GPT-2 residual init (`init_std = 0.02`, residual projections `0.02 / sqrt(2 * L)`). Learned positional embeddings add `T * D` parameters (`+0.26M..+0.52M` at `T = 512`).

| Tier | `L` | `D` | `H` | `F` | Param Tensors | Params (`T=256`) | Params (`T=512`) | Params (`T=8192`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.88M ref | 4 | 128 | 4 | 512 | 70 | 0.89M | 0.92M | 1.91M |
| **25M** | 8 | 512 | 8 | 2048 | 134 | 25.61M | 25.74M | 29.68M |
| **50M** | 7 | 768 | 12 | 3072 | 118 | 50.21M | 50.40M | 56.30M |
| **100M** | 14 | 768 | 12 | 3072 | 230 | 99.82M | 100.02M | 105.92M |
| **250M** | 20 | 1024 | 16 | 4096 | 326 | 252.71M | 252.98M | 260.84M |

---

## 3. T6a Hardware Forensics & T6b Scaling Optimizations

### 3.1 Standalone Metal Micro-Probes on `gfx906`

Profiling unmodified `76c59a3` (`runs/t6/t6a/`) exposed two Apple `MPS_F16` throughput cliffs at `D >= 768` / `F = 4096` plus Burn's per-tensor optimizer overhead:

1. **`MPS_F16` `> 3072` column/row cliff (NOT HBM2 stride aliasing):**
   - Padding row strides by `+64 B` had zero effect; the cliff triggers strictly on `N > 3072` (`NT`/`NN`) or `rM > 3072` (`TN`).
   - Disjoint `beta = 0.0` `2048`-wide tiling via `MPSMatrixMultiplication` `{left,right,result}MatrixOrigin` was numerically verified against single-call `MPS_F16` (`max_abs = 0.000000e+00`, zero extra rounding):
     - `fc1_fwd` (`NT 8192x4096x1024`): `5.381 ms (12.77 TF/s)` -> `tileN=2048` **`3.377 ms (20.35 TF/s, 1.59x)`** (`M=4096`: `2.831 -> 1.706 ms, 20.14 TF/s`).
     - `fc2_dx` (`NT 8192x4096x1024`): `5.388 ms (12.75 TF/s)` -> `tileN=2048` **`3.387 ms (20.29 TF/s, 1.59x)`**.
     - `fc1_dw / fc2_dw` (`TN 4096x1024x8192`): `5.445 ms (12.62 TF/s)` -> `tileM=2048` **`3.559 ms (19.31 TF/s, 1.53x)`** (`K=4096`: `2.834 -> 1.776 ms, 19.34 TF/s`).
   - K-splitting `fc2_fwd` (`8192x1024x4096`) only improved `13.1 -> 15.2 TF/s` while adding partial FP16 rounding and was intentionally skipped.
2. **Batched Split-K for `768x768` and `1024x1024` `dW`:**
   - T4 gated Batched Split-K at `mn <= 512*512`, leaving `768x768` at `6.76 TF/s` (`1.431 ms`) and `1024x1024` at `8.44 TF/s` (`2.035 ms`).
   - Extending Batched Split-K (`sk=8` for `M>=4096`, `sk=4` for `M>=2048`) to `d_in <= 1024 && d_out <= 1024` lifts `768x768` to **`23.15 TF/s` (`0.417 ms, 3.43x`)** and `1024x1024` to **`23.40 TF/s` (`0.734 ms, 2.77x`)**.
   - **Important regression caught by T6c traces:** Initially gating on `mn <= 1024*1024` accidentally routed 25M rectangular `fc1_dw`/`fc2_dw` (`512x2048` = `1024*1024`) into `sk=8`, regressing 25M `amp_linear_bwd` by `+42.69 ms` (`154.76 -> 193.38 ms`). Tightening the gate to `d_in > 1024 || d_out > 1024` immediately restored `25M` to `150.44 ms` (`1.029x` faster than `76c59a3`) and lifted the T4 headline `B=64, T=128, D=512` to `58.20 ms` (`1.076x` vs T4).
3. **Batched Metal Optimizer (`t6_optim_w64.metal`, `--optim-backend metal`):**
   - Four `MTLMathModeSafe` strict-FP32 wave64 kernels (`t6_sq_norm_partial_f32_w64`, `t6_sq_norm_finalize_f32_w64`, `t6_adamw_step_f32_w64`, `t6_grad_accum_add_f32_w64`), all audited at **`th_max = 1024, th_width = 64`**.
   - Swapping `*p` with a shared 4-byte dummy before invoking `Dispatch::bellows_adamw_multi` drops `Param`'s extra `Arc` reference so `burn-fusion` hands `w_inner`, `m1`, and `m2` as uniquely owned `TensorStatus::ReadWrite` (`can_mut() == true`), achieving **100% in-place updates (`oop = 0`)** on every step while preserving bit-exact out-of-place fallback if a model clone aliases the weights.
   - Note on remaining host overhead at 250M (`326` tensors): `metal_adamw` executes on GPU in `10.42 ms` (`~77%` of Vega II's `885 GB/s` HBM2 ceiling for `253M * 28 B`), while `adamw` phase wall time is `24.1 ms` due to a single `14.16 ms` CPU gap collecting `1,304` `CubeCL` resource handles (`client.get_resource`) and registering `2,282` `TensorIr`s in `burn-fusion` (`1.3%` of a `1,063 ms` step).
4. **Memory-bounded gradient accumulation (`--grad-accum-steps K`):**
   - Without detaching `loss.clone().inner()` and draining each microbatch (`device.sync()`), host CPU encodes all `K` microbatches before microbatch 0 finishes on GPU, pinning all `K` microbatches' activations in Metal CB completion handlers simultaneously (`250M B=4 A=4` hit `+18.25 GiB`).
   - Draining completed microbatches (`mb + 1 < K`) drops `250M B=8 A=2` from **`18.36 -> 11.65 GiB` (`-6.71 GiB`)** and `250M B=4 A=4` from **`18.25 -> 8.72 GiB` (`-9.53 GiB`)** at `< 0.3%` throughput cost (`1,264.7 -> 1,265.8 ms` and `1,489.4 -> 1,493.5 ms`).
5. **Additional T6 enablers:**
   - Lazy `OnceCell` causal mask in `CausalRuntimeCache` (avoids allocating `[T, T]` mask buffers when fused Metal attention is active).
   - Streaming `save_checkpoint` (`BufWriter` + incremental `Sha256`, avoiding host RAM doubling on 3 GB 250M checkpoints) and `--save-checkpoints all|final|none`.
   - Automatic `val_windows` clamping for `T >= 2048` on TinyShakespeare (`111,540` val bytes -> `54` windows at `T=2048`, `27` at `T=4096`, `13` at `T=8192`, `6` at `T=16384`, `3` at `T=32768`; preserves exact `64` windows for `T <= 1024`).
   - Scheduled LR (`--lr`, `--weight-decay`, `--lr-schedule constant|cosine`, `--lr-warmup-steps`, `--lr-min`) and time-to-target tracking (`--target-val-bpb`, `--stop-at-target`, `EvalPoint.elapsed_train_secs`).

### 3.2 Before (`76c59a3` T6a) vs After (`T6b`) at `T = 512` (AMP-FP16)

All runs below are corroborated on headless Vega II `0x0000000100000c47` (`+0.0 MiB` on inactive headless dies `0c41` and `0c46`), with `0` fallbacks, `0` overflows, and `100%` in-place Metal AdamW (`oop = 0`).

| Tier & Shape | T6a `76c59a3` (ms/step) | T6b + Metal Optim (ms/step) | Speedup | T6b `targets/s` | T6b `TFLOP/s` | T6a VRAM (MiB) | T6b VRAM (MiB) | Delta VRAM | `PG2R` p90 / `PDTR` max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.9M `B=64 T=128` (T4 ref) | 62.61 | **58.20** | **1.076x** | 140,766 | 11.181 | +1,684.3 | **+1,650.0** | -34.3 MiB | 335 W / 589.8 W |
| **25.7M `B=16 T=512`** | 154.76 | **150.44** | **1.029x** | 54,454 | 9.636 | +3,194.2 | **+3,094.4** | -99.8 MiB | 323.2 W / 562.5 W |
| **50.4M `B=16 T=512`** | 250.90 | **219.39** | **1.144x** | 37,340 | 12.378 | +4,663.0 | **+4,367.5** | -295.5 MiB | 363.2 W / 599.3 W |
| **100.0M `B=16 T=512`** | 492.01 | **433.88** | **1.134x** | 18,881 | 12.495 | +8,982.3 | **+8,540.8** | -441.5 MiB | 360.5 W / 596.1 W |
| **253.0M `B=8 T=512`** | 745.23 | **641.12** | **1.162x** | 6,389 | 10.461 | +11,967.4 | **+10,944.7** | **-1,022.7 MiB** | 366.0 W / 603.8 W |
| **253.0M `B=16 T=512`** | 1,334.02 | **1,063.17** | **1.255x** | 7,705 | **12.616** | +18,093.8 | **+17,117.5** | **-976.3 MiB** | 374.8 W / 608.0 W |
| 253.0M FP32 control `B=8 T=512` | - | 806.68 | 0.795x vs AMP | 5,078 | 8.314 | - | +15,165.1 | +4,220.4 MiB vs AMP | 396.1 W / 633.4 W |

Phase attribution on `253.0M B=16 T=512` (`1,334.02 -> 1,063.17 ms`, `-270.85 ms` total):
- `forward`: `414.29 -> 373.24 ms` (`-41.05 ms`, `amp_linear_fwd` `tileN=2048` = `-40.27 ms`).
- `backward`: `894.03 -> 667.93 ms` (`-226.10 ms`: `amp_linear_bwd` `-146.71 ms`, `amp_qkv_bwd` Split-K `-78.59 ms`).
- `global_norm_readback`: `27.74 -> 5.50 ms` (`-22.24 ms`, **`5.04x`** faster).
- `adamw`: `19.20 -> 24.10 ms` (`metal_adamw` GPU = `10.42 ms`, `-976 MiB` transient VRAM; `+14.16 ms` host CubeCL/fusion setup).

---

## 4. T6c Practical Memory & Context-Length Limits

### 4.1 Matched `8,192`-Token Context Scaling (`T = 128 .. 8,192`)

Holding total tokens per step constant at `M = B * T = 8,192` proves that **VRAM is flat across 64x context scaling** (changing only by `+89..+128 MiB` from learned `pos_emb` + AdamW moments), while throughput transitions smoothly from GEMM-dominated (`11.2-14.5 TFLOP/s` at `T = 128`) to `O(T^2)` FlashAttention-dominated (`6.5-7.9 TFLOP/s` at `T = 8,192`):

| Tier | `T=128 (B=64)` | `T=256 (B=32)` | `T=512 (B=16)` | `T=1024 (B=8)` | `T=2048 (B=4)` | `T=4096 (B=2)` | `T=8192 (B=1)` | VRAM `T=128 -> 8192` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **25M** `ms/step` | 115.90 | 132.16 | 150.44 | 186.69 | 260.96 | 405.94 | 694.68 | `3.02 -> 3.10 GiB` |
| **25M** `tok/s` (`TF/s`) | 70,684 (11.17) | 61,984 (10.19) | 54,454 (9.64) | 43,880 (8.87) | 31,392 (7.93) | 20,180 (7.13) | 11,793 (6.54) | `+88.7 MiB` |
| **50M** `ms/step` | 175.17 | - | 219.39 | 264.92 | 357.65 | 539.84 | 906.46 | `4.26 -> 4.38 GiB` |
| **50M** `tok/s` (`TF/s`) | 46,767 (14.34) | - | 37,340 (12.38) | 30,922 (11.27) | 22,905 (9.86) | 15,175 (8.54) | 9,037 (7.47) | `+123.1 MiB` |
| **100M** `ms/step` | 345.92 | 388.63 | 433.88 | 525.18 | 708.26 | 1,073.29 | 1,801.50 | `8.29 -> 8.41 GiB` |
| **100M** `tok/s` (`TF/s`) | 23,682 (**14.50**) | 21,079 (13.25) | 18,881 (12.50) | 15,598 (11.35) | 11,567 (9.95) | 7,633 (8.58) | 4,547 (7.52) | `+127.6 MiB` |
| **250M** `ms/step` | 900.67 | 979.10 | 1,063.17 | 1,234.17 | 1,577.91 | 2,269.66 | 3,649.50 | `16.71 -> 16.81 GiB` |
| **250M** `tok/s` (`TF/s`) | 9,095 (**14.03**) | 8,367 (13.17) | 7,705 (12.62) | 6,638 (11.70) | 5,192 (10.46) | 3,609 (9.09) | 2,245 (7.91) | `+100.0 MiB` |

### 4.2 Verified VRAM Ceilings, Ultra-Long Context (`12K-32K`), and Gradient Accumulation

Empirical linear VRAM scaling (`A = 1`, `T = 512`, `0` fallbacks, `0` overflows) fits every measured point within `< 0.3%` (`< 110 MiB`), obeying **`VRAM_MiB = base + slope * (B * T)`** with universal activation density **`78-80 bytes / (L * D * token)`**:

| Tier | Static Base (`~18.6 B/P`) | Activation Slope (`KiB/tok`) | Verified Max Batch @ `T=512` (`VRAM` / `minFree`) | Throughput @ Max Batch | Verified Max Context @ `B=1` (`VRAM` / `minFree`) | Throughput @ Max Context |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| **25M** | 514.8 MiB (0.50 GiB) | 322.5 KiB/tok (`80.6 B/(L*D)`) | `B = 160` (`25.69 GiB` / `2.53 GiB` free) | 62,294 tok/s (`11.02 TF/s`) | **`T = 32,768`** (`10.85 GiB` / `18.06 GiB` free) | 3,639 tok/s (`6.41 TF/s`) |
| **50M** | 984.2 MiB (0.96 GiB) | 422.9 KiB/tok (`80.6 B/(L*D)`) | `B = 112` (`24.09 GiB` / `4.06 GiB` free; `B=128` stopped @ `2.02 GiB`) | 39,232 tok/s (`13.01 TF/s`) | **`T = 16,384`** (`7.80 GiB`) | 5,214 tok/s (`7.07 TF/s`) |
| **100M** | 1,946.1 MiB (1.90 GiB) | 824.3 KiB/tok (`78.5 B/(L*D)`) | `B = 56` (`24.44 GiB` / `4.32 GiB` free) | 15,749 tok/s (`10.42 TF/s`) | **`T = 16,384`** (`14.92 GiB`) | 2,614 tok/s (`7.08 TF/s`) |
| **250M** | 4,717.0 MiB (4.61 GiB) | 1,556.9 KiB/tok (`77.8 B/(L*D)`) | `B = 28` (`25.89 GiB` / `3.08 GiB` free) | 6,423 tok/s (`10.52 TF/s`) | **`T = 12,288`** (`22.89 GiB` / `6.14 GiB` free) | 1,564 tok/s (`7.09 TF/s`) |

**Key operating-point observations:**
- **Throughput sweet spot vs max batch:** At 100M and 250M, pushing batch size past `M = 8,192` (`B = 16` @ `T = 512`) or `M = 24,576` (`B = 48` @ 100M) drops `TFLOP/s` (`250M`: `12.62 TF/s` at `B = 16` vs `9.83 TF/s` at `B = 24` and `10.52 TF/s` at `B = 28`; `100M`: `12.96 TF/s` at `B = 48` vs `10.42 TF/s` at `B = 56`). **`B = 16, T = 512` (`M = 8,192`) is the peak-efficiency operating point for 250M (`7,705 tok/s`, `16.72 GiB`).**
- **Gradient accumulation trades 16-29% speed for 32-49% lower VRAM at 250M (matched `8,192` targets/step):**
  - `250M B=16 A=1 T=512`: `1,063.17 ms/step` (`7,705 tok/s`, `12.62 TF/s`), **`16.72 GiB`** (`minFree = 12.45 GiB`).
  - `250M B=8 A=2 T=512`: `1,265.77 ms/step` (`6,472 tok/s`, `10.60 TF/s`), **`11.65 GiB`** (`minFree = 17.61 GiB`, `-5.07 GiB` vs `B=16`).
  - `250M B=4 A=4 T=512`: `1,493.52 ms/step` (`5,485 tok/s`, `8.98 TF/s`), **`8.72 GiB`** (`minFree = 20.60 GiB`, `-8.00 GiB` vs `B=16`).
  - `250M B=1 A=2 T=4096`: `2,541.98 ms/step` (`3,223 tok/s`, `8.12 TF/s`), **`11.70 GiB`** (`minFree = 17.56 GiB`, `-5.10 GiB` vs `B=2 A=1 T=4096`).
- **Allocator slab margin:** At `50M B=128 T=512` (`M = 65,536`), linear prediction was `28.0 GiB` while live peak crossed `29.39 GiB` (`free = 2.02 < 2.25 GiB`) because CubeCL's power-of-2 pool slabs add `~1.4 GiB` headroom near ceiling. Keep `~3 GiB` free margin below `31.41 GiB` for production training (`<= 26-27 GiB` target footprint).

---

## 5. T6d End-to-End Time to Target Quality

### 5.1 Matched TinyShakespeare Trajectories (`B = 16, T = 256`, `4,096` targets/step)

All five models were trained end-to-end with the identical T6 AMP-FP16 stack (`--precision amp-fp16 --emb-bwd-backend metal --optim-backend metal --consume-grads --flush-step --save-checkpoints none`), `64` frozen validation windows (`16,384` val targets; uniform `8.000 bpb`, unigram `4.829 bpb`), `20`-step linear warmup to width-scaled peak LR (`weight_decay = 0.05`, `grad_clip_norm = 1.0`), evaluated every `50` steps.

**All five runs completed with `0` dynamic loss-scaler overflows (`final_scale = 8192..65536`), zero thermal throttling (`T_max <= 41.0 C`), and `< 1%` step-time drift.**

| Model | Peak LR | Steady `ms/step` (`tok/s`) | VRAM Delta | `<= 3.50 bpb` (step / tok / time) | `<= 3.00 bpb` (step / tok / time) | `<= 2.75 bpb` (step / tok / time) | `<= 2.50 bpb` (step / tok / time) | Best `val_bpb` (@ step) | `PG2R` p90 / `PDTR` max |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |
| **0.89M ref** | `1e-3` | 20.34 ms (201,424) | +2.13 GiB | 300 / 1.23M / **7.28 s** | 750 / 3.07M / **16.45 s** | 1,150 / 4.71M / **24.59 s** | 1,800 / 7.37M / **37.81 s** | 2.4510 (@ 1,950) | 179.9 W / 520.9 W |
| **25.61M** | `6e-4` | 91.00 ms (45,010) | +2.88 GiB | 200 / 0.82M / **18.80 s** | 350 / 1.43M / **32.42 s** | 500 / 2.05M / **46.07 s** | 850 / 3.48M / **77.94 s** | **2.3789** (@ 1,000) | 309.1 W / 580.7 W |
| **50.21M** | `5e-4` | 120.18 ms (34,082) | +3.23 GiB | **150 / 0.61M** / 19.08 s | **300 / 1.23M** / 37.09 s | **400 / 1.64M** / 49.11 s | **750 / 3.07M** / 91.16 s | 2.4079 (@ 900) | 388.8 W / 653.7 W |
| **99.82M** | `4e-4` | 238.08 ms (17,204) | +5.09 GiB | 200 / 0.82M / 48.16 s | 350 / 1.43M / 83.87 s | 500 / 2.05M / 119.58 s | - (`2.5119` @ 800) | 2.5119 (@ 800) | 391.1 W / 653.2 W |
| **252.71M** | `3e-4` | 602.47 ms (6,799) | +10.69 GiB | 200 / 0.82M / 121.46 s | 400 / 1.64M / 241.92 s | 600 / 2.46M / 362.63 s | - (`2.6394` @ 700) | 2.6394 (@ 700) | 405.1 W / 667.4 W |

**Quality & scaling observations:**
1. **Byte-level induction plateau and batch-size lesson:** Initial `T = 512, B = 16` (`8,192` tok/step) cosine-250/300-step pilots stalled near `val_bpb = 3.43-3.48` because breaking out of TinyShakespeare's bigram/trigram plateau (`~3.55 -> 2.40 bpb`) requires `~200-350` optimizer steps before LR decays. Switching to `B = 16, T = 256` (`4,096` tok/step) with constant LR after 20-step warmup broke the plateau cleanly across all 5 models.
2. **Sample efficiency vs wall-clock crossover:** Scaling from `0.89M -> 25M -> 50M` cuts tokens to `<= 2.75 bpb` by **`2.88x`** (`4.71M -> 2.05M -> 1.64M` targets) and tokens to `<= 2.50 bpb` by **`2.40x`** (`7.37M -> 3.48M -> 3.07M` targets). However, on a 1.00 MB corpus (`1M` training bytes), `0.89M` still wins pure wall-clock time to `<= 2.50 bpb` (`37.8 s` vs `77.9 s` at 25M and `91.2 s` at 50M) because per-step FLOPs grow faster than sample efficiency on a small dataset. `25M` beats `0.89M` on final validation quality (`2.3789` vs `2.4510` bpb, where `0.89M` begins to flatten around step `1,800-2,000`).
3. **100M and 250M on TinyShakespeare:** Under width-scaled conservative LR (`4e-4` and `3e-4`), 100M and 250M still match or beat `0.89M` on sample efficiency by `2.0x-2.3x` (`<= 2.75 bpb` in `2.05M-2.46M` tokens vs `4.71M`), and neither had overfit yet by step 700-800 (`~2.9-3.3` epochs, `train_loss ~ 1.50-1.68` vs `val_nats ~ 1.74-1.83`). Notably, `250M` at `700` steps (`7.6 min`) produced valid Shakespeare character headings (`SICINIUS:`) from byte-level training with zero loss-scale backoffs.

### 5.2 Single-Die Chinchilla (`20 * P` Tokens) Compute & Power Budget (T7/T8 Planning)

Projecting our verified `T = 512` single-die steady throughput (`runs/t6/t6c/` & `runs/t6/t6c_limits/`) to Chinchilla-optimal pretraining corpora (`20 * P` tokens):

| Tier | Params `P` | Chinchilla Tokens (`20 * P`) | Steady `T=512` (`B=16`) | Wall Time (`B=16`) | Peak `T=512` (`B_opt`) | Wall Time (`B_opt`) | Single-Die `PDTR` p90 | Practical Verdict on 1 Vega II Die |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **25M** | 25.74M | 0.51B | 54,454 tok/s | **2.63 h** (`0.11 d`) | 62,294 tok/s (`B=160`) | **2.30 h** | 559.2 W | Fast interactive iteration (hours) |
| **50M** | 50.40M | 1.01B | 37,340 tok/s | **7.50 h** (`0.31 d`) | 39,232 tok/s (`B=112`) | **7.14 h** | 596.3 W | Comfortable overnight run |
| **100M** | 100.02M | 2.00B | 18,881 tok/s | **29.43 h** (`1.23 d`) | 19,578 tok/s (`B=48`) | **28.38 h** | 593.1 W | 1-day single-die or overnight 2-die (T7) |
| **250M** | 252.98M | 5.06B | 7,705 tok/s | **182.40 h** (`7.60 d`) | 7,705 tok/s (`B=16`) | **182.40 h** | 604.4 W | Multi-day single-die; primary target for 2-die XGMI (T7) |

**AppleSMC chassis power guardrail for T7 & T8:**
- Idle MacPro7,1 chassis draw is `~312-330 W` (`PG2R ~ 90 W`). One active Vega II die training 250M AMP-FP16 adds `~315 W` (`PG2R p90 = 405.1 W`, `PDTR p90 = 655.7 W`, `max = 667.4 W`, `T_max = 41.0 C`).
- **2-die XGMI hive (T7):** `330 + 2 * 315 = ~960 W` DC -> **safely inside** both the `1,120 W` guardrail and `1,228 W` SMC clock-clamp threshold.
- **4-die all-active (T8):** `330 + 4 * 315 = ~1,590 W` DC -> **exceeds `1,228 W` SMC clamp**. T8 must either pair 2-die hives sequentially, cap per-die duty cycle / step pacing, or use lower-power workload profiles under live AppleSMC monitoring.

---

## 6. Verification Record

All T6 changes are opt-in and preserve T0-T5/T4 defaults (`--precision fp32`, `--optim-backend stock`, `--grad-accum-steps 1`, `--save-checkpoints all`, `--lr-schedule constant`, `val_windows = 64` for `T <= 1024`):

- **Rust workspace & Cargo feature isolation:**
  - `cargo fmt --check`
  - `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`
  - `cargo test --workspace --locked --offline` (`29/29` `cpu_tests`, `4/4` `mps_linear_tests`, `5/5` `metal_tests`, all workspace crates pass)
  - All opt-in `bellows-train` feature arms (`fusion`, `autotune`, `fusion,autotune`, `mps-linear`, `fusion,mps-linear`, `fusion,autotune,mps-linear`, plus `metal` and `fusion,metal` clippy checks) pass `clippy -D warnings` and `29/29` `cpu_tests` (including `B=2 x 4` vs `B=8` gradient accumulation equivalence with active `GradScaler`, `LrSchedule`/`CheckpointPolicy` parsing, `target_val_bpb` + `stop_at_target` including immediate step-0 stop, Check 4 restart replay with cosine LR + warmup and `grad_accum_steps = 2`, and streaming checkpoint SHA-256 verification).
- **GPU correctness, PSO audits, Check 2/4 & Metal debug/shader validation on Vega II (`0x0000000100000c47`):**
  - **PSO audit:** all 4 T6 wave64 kernels (`t6_sq_norm_partial_f32_w64`, `t6_sq_norm_finalize_f32_w64`, `t6_adamw_step_f32_w64`, `t6_grad_accum_add_f32_w64`) audited `th_max = 1024, th_width = 64`.
  - **`gpu_t6_optim_grad_accum_and_mps_tiling_on_vega`** passed under BOTH `MTL_DEBUG_LAYER=1` (`fusion,autotune,mps-linear`) AND `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`fusion,mps-linear`, 0 API/shader warnings):
    - 5-step Metal vs Stock Burn AdamW on non-multiple-of-4 model (`V=257, D=66, F=134`) with `GradScaler = 1024`, clipping, and 2D/1D weight decay: `inpl = 190, oop = 0, fb = 0`, `max_w_diff = 1.192e-7`.
    - Alias safety (`can_mut() == false` cloned model): `oop > 0`, cloned weights bit-exact unmodified, stepped model matches stock `< 1e-5`.
    - Single-microbatch and multi-microbatch overflow skips (`+inf` in microbatch 0 + finite microbatches 1-2, and `+inf` + `-inf` -> `NaN` through `t6_grad_accum_add_f32_w64`): `skipped_overflow = true`, scale halved `1024 -> 512`, weights bit-exact unmodified.
    - Sub-4-element (`count = 1, 3`) non-16B-aligned sliced tensors (`aligned_vec = 0` scalar path): `metal_grad_accum`, `metal_global_norm`, and `metal_adamw` all match Flex CPU `< 1e-6` with `0` fallbacks.
    - GPU gradient accumulation (`B=2 x 3` vs `B=6`, `metal_grad_accum = 2, fb = 0`): `max_w_diff <= 3.39e-6`.
    - T6 MPS `> 3072` disjoint tiling (`64x1024x4096`, `64x4096x1024`, uneven remainder `64x512x3074`, and 2D `64x3074x3074` `dW`) and extended Batched Split-K (`4096x768x768 sk=8`, `2048x1024x1024 sk=4`): all `y/dx/dw/db rel_l2 <= 4.23e-4`, `t4_op_fallbacks = 0`, `async_errors = 0`.
  - **All 8/8 GPU regression tests** in `mps_linear_tests` passed under `MTL_DEBUG_LAYER=1` (`0` warnings).
  - **Check 2 (`check-reference`, Flex vs Vega)** with full strict-FP32 Metal stack including `--optim-backend metal` (`t6_adamw_step_f32_w64` directly exercised inside `isolated_adamw`) under `MTL_DEBUG_LAYER=1`: `isolated_adamw max_abs = 3.725e-9` (`rel_l2 = 8.586e-8`), `strict_e2e_elemwise = true`, `outliers = 0`, 5-step `max_loss_diff = 9.537e-7` (`autotune=OFF`), `passed = true`.
  - **Check 4 (`verify-restart`, step 500 -> 510 fresh-process replay)** on Vega II (`fusion,mps-linear`, `autotune=OFF`, `MTL_DEBUG_LAYER=1`, `0` warnings) with `--optim-backend metal --lr-schedule cosine --lr-warmup-steps 20`:
    - AMP-FP16 (`B=8, grad_accum=1`): `0.0` loss/grad-norm/probe-logits (`262,144` floats)/weight/Adam `m1`/`m2` diff (`passed = true`).
    - Strict-FP32 full Metal stack (`B=4, grad_accum=2`): `0.0` loss/grad-norm/probe-logits (`131,072` floats)/weight/Adam `m1`/`m2` diff (`passed = true`).
  - **250M (`2.8 GiB`) streaming checkpoint roundtrip on Vega II:** saved `252.58M`-parameter step-1 `final.ckpt` (`weights + m1 + m2`, streaming `BufWriter` + incremental `Sha256`) and resumed in a fresh OS process through `load_checkpoint` (full SHA-256 verification, exact `val_nats = 6.047355` match, clean step-2 update, `0` overflows).

---

## 7. Known Limits & Next Steps (T7 / T8)

1. **Host CPU gap before `metal_adamw` (`~14 ms` at 250M / `326` tensors):** Only `1.3%` of a `1,063 ms` step today, caused by per-tensor `CubeCL` handle lookup (`1,304` `get_resource` calls) and `burn-fusion` `CustomOpIr` registration. If future T7/T8 or deeper models (`> 500` tensors) make this noticeable, packing parameter views or batching handle resolution inside `burn-cubecl` can recover ~10 ms.
2. **Activation checkpointing (not implemented in T6):** Without activation checkpointing, single-die `250M` already fits up to `B = 28` at `T = 512` (`25.9 GiB`), `T = 12,288` at `B = 1` (`22.9 GiB`), and `8,192` targets/step in `8.72 GiB` via `B=4 x A=4`. Scaling past `~500M` parameters or `T > 16K` at `250M` on a single `32 GiB` die would motivate block-level activation recomputation.
3. **Recommended T7 next step:** Implement 2-die data-parallel AllReduce across one XGMI hive (`32.1-32.5 GB/s` intra-Duo Infinity Fabric, `~960 W` projected DC) targeting `100M` (`~15 h` Chinchilla) and `250M` (`~3.8 days` Chinchilla), verifying actual XGMI peer transfers and 2-die scaling efficiency before attempting power-budgeted 4-die T8.
