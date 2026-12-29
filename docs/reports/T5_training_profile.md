# Bellows T5 Report - FP32 Backward Profiling, Variance Diagnosis, and Optimization on Vega II

## Executive Verdicts

1. **T5a (Hardware Attribution): 99.84% of Wall Time Accounted For; T3 Interop Hypothesis Falsified at `B=64, D=512`.**
   - A zero-overhead Metal command-buffer timeline tracer in `patches/wgpu-hal-30.0.2` and `crates/bellows-metal` (`mach_absolute_time` + `GPUStartTime/GPUEndTime`, `+0.05 ms / +0.04%` steady-step overhead vs `+191.73 ms / +151.5%` for CubeCL's built-in profiler, `0` missing GPU timestamps across `2,704` CBs) accounts for `126.38 ms` of `126.58 ms` (`+0.20 ms` unexplained wall, `0.24 ms` GPU overlap) on unchanged MPS (`B=64, T=128, D=512, H=16, L=4`).
   - All **75 linear GEMM products** execute in exactly **50 Metal submissions** (`25 mps_fwd` + `25 mps_bwd_pair`), taking `56.92 ms` in boosted DPM (matching T2's isolated `57.30 ms`) or `61.69 ms` in lower DPM.
   - Contrary to T3's `10-13 ms` interop estimate, the host CPU stays far ahead of the GPU during forward+backward (`cpu_lead_ms` median `+28.0 ms`, p90 `+85.8 ms`), so all `100` empty `wgpu` signal CBs + `50` Metal transitions expose only `~0.60 ms` of GPU idle gap. The real remaining non-linear costs on unchanged MPS were:
     1. **4D causal self-attention (`wgpu` fwd + bwd):** `29.86 ms` (`12.54 fwd + 17.32 bwd`, `23.6%` of step, including `48` `CopyKernel` transpose copies for `HighlyPermuted` Q/K/V).
     2. **LayerNorm + linear bias + residual backward (`wgpu`):** `~15.2 ms`.
     3. **Post-readback `adamw` CPU-encode GPU idle bubble:** `5.83 ms` (`84%` of the entire `6.97 ms` GPU idle gap; actual `adamw` GPU work is `0.85 ms`).
     4. **Token embedding backward (`SelectAssignKernel | AddOp`):** `~4.54 ms` (8,192 tokens atomic-CAS colliding on ~65 ASCII byte rows).
     5. **LayerNorm + embedding forward (`~2.91 ms`), GELU fwd+bwd (`2.84 ms`), global norm GPU (`1.17 ms`), CrossEntropy (`0.34 ms`).**

2. **T5b (Variance Audit): Two Live Mechanisms Isolated (Vega II DPM Hysteresis `~6.0 ms` + CubeCL Autotune Choice Variance `+1.8-2.3 ms` / `+165.1 ms` Causal Cliff); Historical T3 `r1..r3` Delta Honestly Bounded.**
   - **Mechanism 1 (Hardware DPM power-state hysteresis, `~6.0 ms`):** Across 11 consecutive runs before a sustained WGSL load (`run_01..08`, `clean_01..02`, `t3bin_01`), Duo A rail `PG2R` capped at `292.9-294.9 W` (`PDTR 534-539 W`, `TG0D = 32 C`), causing identical non-autotuned Apple MPS GEMMs to take `61.69 ms` (`steady = 126.58-128.33 ms`). After a single sustained `stock` run (`50.6 s`), `PG2R` latched up `+42 W` to `336.4-338.3 W` (`PDTR 575-595 W`, identical `TG0D = 32 C`), dropping identical MPS GEMMs to `56.92-57.12 ms` and locking all 7 subsequent runs tightly at `120.56-121.21 ms` (reproducing T3's `121.12 ms` recheck).
   - **Mechanism 2 (CubeCL autotune selection variance):** Logging all 31 in-process autotune keys across 8 fresh processes (`run_01..08`) showed 17 varying keys; the two slowest runs (`run_01` `bwd=84.11 ms`, `run_05` `bwd=83.52 ms`) were the ONLY two runs selecting `plane*` instead of `unit*` on `ReduceDimAutotuneKey { axis_is_contiguous: true, vector_size: 16, vector_count: 32768 }` (`+1.8-2.3 ms` backward penalty). Causally forcing `autotune=OFF` (`--features fusion,mps-linear`) regressed step time by `+165.1 ms` (`120.75 -> 285.87 ms`, with `+150.5 ms` / `91.2%` in non-linear WGSL backward while MPS GEMMs stayed flat at `57.12 ms`), completely reversed by re-enabling `autotune=ON`.
   - **Historical T3 `130.16 ms` (`r1..r3`) vs `121.12 ms` (`r4`):** Historical `r1..r3` shared `fwd = 35.89 ms` with `r4` (`35.75 ms`, boosted DPM) and differed by `8.78 ms` solely in `bwd`. Because `r1..r3` ran without `cubecl.toml` decision logs, the exact historical key flips cannot be read retroactively and are reported honestly as partially unresolved, while candidate timing logs expose multi-millisecond backward-only cliffs (`0.32 vs 3.68 ms` per bias/LN non-contiguous reduction; `0.96 vs 8.90 ms` per attention matmul).

3. **T5c (Optimization & Closure): Repeatable `94.66 ms/step` (`6.874 TFLOP/s` Strict FP32, `-414 MiB` VRAM) - Beats Both `< 110 ms` Target and `< 100 ms` Stretch Goal.**
   - Added three independently toggleable, strictly FP32 (`MTLMathModeSafe`) wave64 Metal extensions on Option A (`--attn-backend metal`, `--bias-grad-backend metal`, `--emb-bwd-backend metal`, all defaulting to `stock` so T3 behavior and manual overrides are unchanged; all 20 PSOs audited `th_max = 512..1024`, `th_width = 64`).
   - Across 4 matched alternating fresh-process closure pairs at `B=64, T=128, D=512` (uninterrupted, uninstrumented, `--cool-to 62`, single Vega II die `0x0000000100000c47` corroborated):
     - **Unchanged MPS (`r1..r4`):** **`121.03 ms/step`** (`[120.48, 121.95, 120.94, 120.75] ms`, spread `1.47 ms`, `5.377 TFLOP/s`, `+2,705.0 MiB`).
     - **T5c Optimized (`r1..r4`):** **`94.66 ms/step`** (`[94.76, 94.79, 94.29, 94.79] ms`, spread **`0.49 ms`** = `3.0x` tighter run-to-run stability, **`6.874 TFLOP/s`** = `48.4%` of Vega II's `14.2 TFLOP/s` peak FP32 ceiling end-to-end, **`86,541 targets/s`**, **`+2,290.6 MiB`** = `-414.4 MiB` lower VRAM).
     - Speedups: **`1.28x` (`-26.37 ms`)** vs matched unchanged MPS, **`1.38x` (`-35.50 ms`)** vs T3 historical paired control (`130.16 ms`), and **`3.88x` (`-272.23 ms`)** vs stock WGSL control (`366.89 ms`).
     - Even a single optimization (`--attn-backend metal` alone: `100.11 ms`, `-20.44 ms`) or two optimizations (`attn + emb`: `96.39 ms`, `-24.16 ms`) clears `< 110 ms` and reaches `< 100 ms`.
   - **All 4 T0/T1/T3 correctness gates + adversarial GPU suites PASS 100%:** Check 1 causality (`0.0` leakage), Check 2 Flex vs Vega ref (`loss_diff = 4.77e-7`, `logits max_abs = 3.28e-7`, 5-step `w_rel = 9.52e-6`), Check 3 200-step overfit (`98.94%`), Check 4 1,000-step train (`val_bpb = 3.272340`, matching T0-T3 to all 6 decimal places) + fresh-process step-500 restart (`9/10` steps `0.0`, `max_loss_diff = 2.38e-7`), and 10-step cross-run determinism (`t5c_r1` vs `t5c_r4`: `max_loss_diff = 0.0`).

4. **T5d (Shape & Sequence Transfer + T4 Shortlist): Up to `1.92x` Speedup and `-2.90 GiB` VRAM Savings at `T=512`; Small-Shape Stock Path Preserved.**
   - Transfers cleanly across all large shapes: `B=32, D=512` (`67.65 -> 54.03 ms`, `1.25x` vs MPS, `3.90x` vs stock, `-288 MiB`), `B=64, D=128` (`40.81 -> 31.90 ms` with `mps-splitk`, `1.28x` vs MPS-SplitK, `1.64x` vs stock, `-228 MiB`), while `B=8, D=128` preserves stock WGSL (`20.46 ms` vs `31.68 ms` T5c / `34.49 ms` MPS).
   - Across the held-out fixed-target sequence control (`8,192` targets, `D=512, H=16, L=4`, `8x` score growth from `(128, 64)` to `(16, 512)`), T5c scales from **`1.20x` (`110.02 -> 91.44 ms`, `-89 MiB`)** at `T=64` to **`1.92x` (`211.52 -> 110.24 ms`, `-2,898.8 MiB`)** at `T=512`, holding VRAM flat at `~2.3 GiB` across all four sequence lengths.

---

## 1. T5a - Hardware Command-Buffer Timeline Attribution

### 1.1 Zero-Overhead Hardware Tracer Design and Overhead Validation
We instrumented `patches/wgpu-hal-30.0.2/src/metal/{mod.rs, command.rs}` and `crates/bellows-metal/src/metal_gemm.m` with opt-in `AtomicBool`-gated trace hooks (`--metal-trace <FILE> --metal-trace-steps <N>`) capturing host `mach_absolute_time` pre/post-commit timestamps (`bellows_metal_now_secs` / `PresentationTimer`), `wgpu` compute dispatch & blit counts, Metal GEMM/op descriptors, and hardware `MTLCommandBuffer.kernelStartTime/kernelEndTime/GPUStartTime/GPUEndTime` in completion handlers.

| Trace Capture (`B=64, T=128, D=512`) | Uninstr. Steady (`ms`) | Traced Steady (`ms`) | Tracing Overhead | Missing GPU TS | Wall Accounted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged MPS (lower DPM, `t5a/mps_b64_d512_trace.json`) | `126.54` | `126.58` | `+0.05 ms (+0.04%)` | `0 / 2,704` | `99.84%` (`+0.20 ms` unexpl.) |
| Unchanged MPS (boosted DPM, `t5b/level_balanced_after_stock_trace.json`) | `120.75` | `120.52` | `-0.22 ms (-0.18%)` | `0 / 1,328` | `99.64%` (`+0.43 ms` unexpl.) |
| `autotune=OFF` (`t5b/autotune_off_trace.json`) | `285.87` | `286.02` | `+0.16 ms (+0.05%)` | `0 / 2,704` | `99.93%` (`+0.20 ms` unexpl.) |
| T5c Optimized (`t5c/v2_all_trace.json`) | `94.58` | `94.52` | `-0.07 ms (-0.07%)` | `0 / 2,512` | `99.78%` (`+0.21 ms` unexpl.) |
| CubeCL built-in profiler (`CUBECL_PROFILE=1`, `t5a/cubecl_profile_bench.json`) | `126.54` | `318.27` | `+191.73 ms (+151.5%)` | n/a | distorts step `2.5x` |

### 1.2 Wall-Time Reconciliation and Per-Operator Breakdown (`B=64, T=128, D=512`)

| Command-Buffer / Stage Component | Unchanged MPS Lower DPM (`ms/step`) | Unchanged MPS Boosted DPM (`ms/step`) | T5c Optimized Boosted DPM (`ms/step`) | CBs / Step (Unchanged -> T5c) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `mps_fwd` (25 fwd linear GEMMs) | `19.84` | `18.61` | `18.67` | `25 -> 25` | 25 linear GEMM products |
| `mps_bwd_pair` / `mps_bwd_pair_bias` (50 bwd GEMMs [+ 25 bias]) | `41.85` | `38.31` | `40.61` | `25 -> 25` | 50 linear GEMM products (`+2.30 ms` for 25 fused bias grads) |
| **Linear GEMM Subtotal (75 products in 50 CBs)** | **`61.69`** | **`56.92`** | **`59.28`** | **`50 -> 50`** | Exact `75` products / `50` Metal CBs |
| `metal_attn_fwd` (4 layers) | `0.00` | `0.00` | `2.09` | `0 -> 4` | Replaces `12.54 ms` WGSL 4D attn fwd (`6.0x`) |
| `metal_attn_bwd` (4 layers) | `0.00` | `0.00` | `6.02` | `0 -> 4` | Replaces `17.32 ms` WGSL 4D attn bwd (`2.9x`) |
| `metal_emb_bwd` (`tok_emb` backward) | `0.00` | `0.00` | `0.63` | `0 -> 1` | Replaces `~4.54 ms` atomic-CAS `SelectAssignKernel` (`7.2x`) |
| `wgpu_work` (all WGSL compute + blits) | `57.96` | `56.80` | `19.87` | `188 -> 137` | WGSL dispatches drop `736 -> 553` (`-183` dispatches) |
| `wgpu_empty_signal` (`interop.queue.submit([])`) | `0.00` | `0.01` | `0.00` | `100 -> 118` | `0.00 ms` GPU work; hidden by CPU lead at `B=64` |
| GPU overlap (`gpu_sum - gpu_union`) | `-0.24` | `-0.29` | `-0.23` | - | Near-zero overlap on single command queue |
| **Total GPU Union (`gpu_union`)** | **`119.41`** | **`113.44`** | **`87.66`** | `338 -> 314` | `-25.78 ms` GPU union vs boosted unchanged MPS |
| GPU idle gap (`gpu_span - gpu_union`) | `6.97` | `6.66` | `6.65` | - | `5.83 ms` (`84%`) is post-readback `adamw` CPU encode bubble |
| Unexplained wall (`wall - gpu_span`) | `+0.20` | `+0.43` | `+0.21` | - | `99.64%-99.84%` of wall time accounted for |
| **Total Steady Step Wall** | **`126.58`** | **`120.52`** | **`94.52`** | - | Matches uninstrumented steady window within `0.2%` |

### 1.3 Key T5a Attribution Findings
- **4D Causal Self-Attention dominated non-linear time (`29.86 ms` = `23.6%` of step on unchanged MPS):** CubeCL's `HighlyPermuted` layout after `.reshape([B,T,H,DH]).swap_dims(1,2)` forced `48` `CopyKernel`/`CopyKernelPack` contiguous materializations per step (`fused_simple_unit` rejected with `Lhs needs to be contiguous, but can't when fusing`), 24 WGSL 4D matmuls, and `[64, 16, 128, 128]` score/softmax intermediates (`12.54 ms` fwd + `17.32 ms` bwd).
- **Metal interop boundary overhead is NOT `10-13 ms` at `B=64, D=512`:** Because `cpu_lead_ms = gpu_start - cpu_post_commit` has median `+28.0 ms` and p90 `+85.8 ms` during forward+backward, all `100` empty signal CBs and `50` MPS transitions incur only `~0.60 ms` total GPU idle gap (`0.002 ms` median gap per MPS transition). At tiny `B=8, D=128`, sub-millisecond GEMMs prevent CPU lead from hiding flush latency, explaining T3's `+13.9 ms` crossover exclusively on tiny shapes.
- **Post-readback `adamw` CPU-encode bubble (`5.83 ms`):** Once `[loss, sq_norm].to_data()` drains the GPU, the GPU sits idle for `5.83 ms` while the CPU builds 70 Burn `AdamW::step` fusion subgraphs and 20 uniform staging blits before `WgpuStream` flushes at `tasks_count == 32`. Actual `adamw` GPU execution is only `0.85 ms` (`global_norm` GPU execution is `1.17 ms`).
- **Token embedding backward atomic-CAS storm (`~4.54 ms`):** Burn's WGSL `SelectAssignKernel | AddOp` executes `8,192` float atomic-CAS additions into only ~65 active ASCII byte rows (`V=256`), independently corroborated by `CUBECL_PROFILE=1` (`SelectAssignKernel max = 4.496 ms`) and our T5a CB timeline (`seq=1318`: `5.99 ms` vs `1.45 ms` for the other `ln1` blocks).

---

## 2. T5b - Fresh-Process Variance Audit and Causal Reversal

### 2.1 Eight Fresh Processes + Controls (`B=64, T=128, D=512`, `0x0000000100000c47`)

| Run / Control (`runs/t5/t5b/`) | Steady (`ms`) | `fwd` med | `bwd` med | `norm` med | `adamw` med | `PG2R` p90 (`W`) | DPM / Autotune Observation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `run_01` (fresh 1/8) | `127.80` | `37.94` | **`84.11`** | `4.28` | `6.31` | `292.9` | Lower DPM; **`plane_vec`** on `vec=16, cnt=32768` (`+2.2 ms`) |
| `run_02` (fresh 2/8) | `126.58` | `37.86` | `81.79` | `3.98` | `6.27` | `293.4` | Lower DPM; `unit` |
| `run_03` (fresh 3/8) | `126.61` | `37.88` | `81.77` | `4.27` | `6.23` | `293.4` | Lower DPM; `unit_vec` |
| `run_04` (fresh 4/8) | `126.83` | `37.80` | `81.80` | `4.20` | `6.31` | `293.5` | Lower DPM; `unit` |
| `run_05` (fresh 5/8) | `128.33` | `37.90` | **`83.52`** | `4.11` | `6.29` | `293.2` | Lower DPM; **`plane`** on `vec=16, cnt=32768` (`+1.7 ms`) |
| `run_06` (fresh 6/8) | `126.62` | `37.98` | `82.22` | `4.19` | `6.36` | `293.4` | Lower DPM; `unit` |
| `run_07` (fresh 7/8) | `127.03` | `37.92` | `81.92` | `4.20` | `6.39` | `293.3` | Lower DPM; `unit` |
| `run_08` (fresh 8/8) | `127.26` | `38.19` | `82.42` | `4.29` | `6.34` | `293.3` | Lower DPM; `unit` |
| `clean_01` / `clean_02` (no `cubecl.toml`) | `126.79 / 126.85` | `37.93 / 37.84` | `81.85 / 82.14` | `4.27 / 4.26` | `6.34 / 6.37` | `293.5` | Lower DPM; confirms decision logging adds `0 ms` |
| `t3bin_01` (exact Dec 24 T3 binary) | `126.67` | `37.85` | `81.97` | `4.14` | `6.32` | `293.5` | Lower DPM; rules out code drift vs T3 binary |
| `stock_today` (50.6 s sustained WGSL) | `365.04` | `119.96` | `239.89` | `4.00` | `6.41` | ramp | Triggered persistent DPM boost on `0xc47` |
| `level_minimal` (`Minimal`) | `120.77` | `36.42` | `78.53` | `4.22` | `6.33` | `336.5` | Boosted DPM (`+42 W`); `unit` |
| `level_balanced_after_stock` (`Balanced`) | `120.75` | `36.32` | `78.15` | `4.08` | `6.36` | `336.4` | Boosted DPM; `mps_fwd+bwd = 56.92 ms` |
| `level_extensive` (`Extensive`) | `120.65` | `36.19` | `78.23` | `4.06` | `6.29` | `336.5` | Boosted DPM; `unit` |
| `level_full` (`Full`) | `120.56` | `36.15` | `78.28` | `3.96` | `6.38` | `336.6` | Boosted DPM |
| `boost_01..03` (3 fresh boosted runs) | `120.67 / 120.92 / 121.15` | `36.28-36.40` | `77.76-78.26` | `4.07-4.46` | `6.27-6.45` | `336.3` | Tight `0.48 ms` spread at constant boosted DPM |
| `fixed_samples` (`ADAPTIVE=0`) | `121.21` | `36.33` | `78.29` | `4.40` | `6.52` | `336.4` | Boosted DPM; same `~121 ms` cluster |
| **`autotune_off` (causal force OFF)** | **`285.87`** | **`48.42`** | **`229.34`** | **`5.46`** | `6.43` | `217.2` | **Boosted DPM (`MPS = 57.12 ms`), `wgpu_work` explodes `+165.0 ms`** |

### 2.2 Variance Diagnosis and Unresolved Historical Gap
1. **Vega II DPM hysteresis (`~6.0 ms`):** Hardware traces prove that identical, non-autotuned Apple MPS GEMMs ran `4.77 ms` slower (`61.69 vs 56.92 ms`) when `PG2R` sat at `293 W` vs `337 W`, at identical `TG0D = 32 C`, accounting for the `126.7 -> 120.7 ms` regime shift across identical binaries.
2. **CubeCL autotune variance and causal reversal:** Because CubeCL on `wgpu` uses host `TimingMethod::System` (`~180 us` host-sync noise floor), 17 of 31 autotune keys varied across fresh processes. Picking `plane*` instead of `unit*` on `ReduceDimAutotuneKey { axis_is_contiguous: true, vector_size: 16, vector_count: 32768 }` added `+1.8-2.3 ms` specifically to backward in `run_01` and `run_05`. Causally forcing `autotune=OFF` (`runs/t5/bins/bellows-train-noauto`, `--features fusion,mps-linear`) exploded backward `wgpu_work` from `37.6 ms` to `188.15 ms` (`+150.5 ms`, total step `285.87 ms`), directly exposing the non-contiguous reduction cliff (`3.68 ms` `unit` vs `0.32 ms` `plane` per call) and 4D attention cliff (`8.5 ms/layer` vs `4.3 ms/layer`); re-enabling `autotune=ON` fully reversed the `+165.1 ms` penalty back to `120.75 ms`.
3. **Unresolved historical detail:** Historical T3 `r1..r3` (`130.16 ms`, `fwd=35.89, bwd=87.33`) and `r4` (`121.12 ms`, `fwd=35.75, bwd=78.55`) both ran in the boosted DPM regime (`fwd ~ 35.8 ms`) and differed by `8.78 ms` solely in backward. Because `r1..r3` did not log `cubecl.toml` autotune choices, we cannot prove retroactively which exact historical key flipped in `r1..r3`, though the candidate logs show that flipping just 2-3 backward reduction or attention keys reproduces an `8-9 ms` backward-only jump. Importantly, our T5c optimizations replace 4D attention, bias gradients, and embedding backward with deterministic Metal kernels, cutting fresh-process spread `3.0x` (`1.47 -> 0.49 ms`).

---

## 3. T5c - Reversible Strict-FP32 Optimizations and Whole-Step Ranking

### 3.1 Implemented Reversible Kernels (`crates/bellows-metal/src/kernels/t5_ops_w64.metal`)
All 20 compute pipelines compile under `MTLMathModeSafe` (strict FP32 inputs/outputs/accumulators, zero F16 staging, zero float atomics) on `wgpu`'s shared `MTLCommandQueue` via `BellowsLinearBackend` (`crates/bellows-train/src/metal_linear.rs`), each defaulting to `stock` and independently reversible via CLI/env:

1. **`--attn-backend metal` (`BELLOWS_ATTN_BACKEND`):** Strict-FP32 wave64 fused causal self-attention (`DH in {16, 32, 64}`) operating directly on contiguous `[B, T, D]` Q/K/V/O tensors (zero transpose copies, zero `[B, H, T, T]` buffers, zero atomics). Forward (`BQ=64, BK=32`) uses `LPR=1` (`TG=64`, 0 shuffles) for `DH=16, 32` and `LPR=4` (`TG=256`) for `DH=64`, keeping scores and `m_i` in natural-log space (`LSE = m_i + log(l_i)` directly, zero log2/ln round-trip drift) while executing hardware `V_EXP_F32` (`fast::exp2`) on scaled differences `(score - m_new) * LOG2E`. Backward encodes `prep` (`D = dot(O, dO)`), `dkv`, and `dq` (`LPR=1/2/4`, bank-padded `DH+4` LDS) in ONE `MTLCommandBuffer`.
2. **`--emb-bwd-backend metal` (`BELLOWS_EMB_BWD_BACKEND`):** Deterministic zero-atomic wave-uniform `tok_emb` backward (`V <= 2048`, `i32` & `i64` indices), with `float4`-vectorized fast path (`D % 4 == 0`, 256 cols/TG = `4x` fewer index scans) and scalar fallback for odd `D`.
3. **`--bias-grad-backend metal` (`BELLOWS_BIAS_GRAD_BACKEND`):** Deterministic 2-stage coalesced column-sum linear bias gradient (`float4`-vectorized fast path + scalar fallback) fused into the SAME `mps_bwd_pair_bias` `MTLCommandBuffer` as `dX` and `dW` (`0` extra CBs), plus standalone `exec_bias_grad_raw` when `x` or `weight` is frozen.
4. **`--skip-empty-submits` (`BELLOWS_SKIP_EMPTY_SUBMITS`, ablation only, default `false`):** Omits the pre/post `interop.queue.submit([])` empty signal CBs around Metal dispatches to quantify queue-boundary overhead.

### 3.2 Whole-Step Ablation Ranking (`B=64, T=128, D=512`, Uninterrupted Uninstrumented)

| Rank | Configuration (`runs/t5/t5c/v2_*.json`) | Steady (`ms/step`) | Delta vs MPS | `fwd` med (`ms`) | `bwd` med (`ms`) | `0xc47` VRAM (`MiB`) | Achieved `TFLOP/s` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | Unchanged MPS (`--linear-backend mps`) | `120.55` | `0.00` | `36.28` | `77.85` | `+2,704.9` | `5.397` |
| **1** | **MPS + `--attn-backend metal`** | **`100.11`** | **`-20.44`** | **`26.30`** | **`67.49`** | **`+2,290.8` (`-414.1`)** | **`6.500`** |
| **2** | **MPS + `--emb-bwd-backend metal`** | **`116.99`** | **`-3.57`** | `36.20` | **`74.56`** | `+2,705.5` | `5.562` |
| **3** | **MPS + `--bias-grad-backend metal`** | **`118.86`** | **`-1.69`** | `36.12` | **`76.18`** | `+2,705.1` | `5.474` |
| 4 (No-op) | MPS + `--skip-empty-submits` (queue boundary) | `120.60` | `+0.04` | `36.17` | `78.26` | `+2,702.5` | `5.396` |
| Combo (2) | MPS + `attn + bias` | `98.08` | `-22.48` | `26.21` | `65.18` | `+2,290.4` | `6.634` |
| Combo (2) | MPS + `attn + emb` | `96.39` | `-24.16` | `26.34` | `63.83` | `+2,290.9` | `6.750` |
| **Combo (All 3)** | **MPS + `attn + bias + emb`** | **`94.58`** | **`-25.97`** | **`26.29`** | **`61.77`** | **`+2,290.6` (`-414.3`)** | **`6.880`** |

**Why other candidates were evaluated and deferred:**
- **LayerNorm (`~11-12 ms` remaining in `wgpu_work` across 9 forward + 9 backward LNs):** Highest remaining non-linear WGSL cost after T5c (`~1.15-1.46 ms` per LN backward block in `v2_all_trace.json`), but already well below our `100 ms` stretch goal; clean candidate for a follow-up fused Metal LN kernel if needed.
- **Post-readback `adamw` CPU-encode idle bubble (`5.83 ms`):** Host-side Burn fusion graph encoding across 70 parameters; a fused multi-tensor Metal AdamW kernel would recover ~5 ms without touching model math.
- **GELU (`2.84 ms` fwd+bwd) and Cross-Entropy (`0.34 ms` at `V=256`):** Small whole-step upside compared to attention (`-20.44 ms`) and embedding backward (`-3.57 ms`); Cross-Entropy is negligible for byte-level `V=256` (will grow proportionally at subword `V >= 32K`).
- **Queue boundaries (`--skip-empty-submits`):** Zero gain (`+0.04 ms`) at `B=64, D=512`; retained OFF by default to guarantee 100% `wgpu` `write_buffer` / `Device::sync()` fence soundness.

### 3.3 Matched Alternating Fresh-Process Closure Pairs (`B=64, T=128, D=512`, Uninstrumented)

| Arm (`runs/t5/closure/`) | Rounds (`ms/step`) | Mean (`ms`) | Spread (`ms`) | `fwd` / `bwd` med (`ms`) | `targets/s` | `TFLOP/s` | `0xc47` VRAM (`MiB`) | 10-Step `max_loss_diff` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_ctrl` (T5c binary, all OFF) | `[366.89]` | `366.89` | - | `120.40 / 241.96` | `22,328` | `1.774` | `+2,674.2` | ref |
| Unchanged `mps` (`r1..r4`) | `[120.48, 121.95, 120.94, 120.75]` | `121.03` | `1.47` | `36.14 / 78.46` | `67,687` | `5.377` | `+2,705.0` | `3.70e-6` vs stock |
| **T5c Optimized (`r1..r4`)** | **`[94.76, 94.79, 94.29, 94.79]`** | **`94.66`** | **`0.49`** | **`26.28 / 61.73`** | **`86,541`** | **`6.874`** | **`+2,290.6`** | **`7.00e-6` vs stock (`0.0` `r1` vs `r4`)** |

---

## 4. Correctness, PSO `th_max` Audit, and Adversarial Verification

### 4.1 `gfx906` PSO Occupancy Audit (`th_width = 64` on all 20 T5c pipelines)

| Pipeline Family | `DH=16` `th_max` | `DH=32` `th_max` | `DH=64` `th_max` | Status |
| --- | ---: | ---: | ---: | --- |
| `causal_attn_fwd_d*_w64_f32` | `768` (`LPR=1`) | `512` (`LPR=1`) | `768` (`LPR=4`) | PASS (`>= 512`, 0 spills) |
| `causal_attn_bwd_prep_d*_w64_f32` | `1024` | `1024` | `1024` | PASS |
| `causal_attn_bwd_dkv_d*_w64_f32` | `512` (`LPR=1`) | `512` (`LPR=2`) | `512` (`LPR=4`) | PASS (`>= 512`, 0 spills) |
| `causal_attn_bwd_dq_d*_w64_f32` | `768` (`LPR=1`) | `512` (`LPR=2`) | `512` (`LPR=4`) | PASS (`>= 512`, 0 spills) |
| `bias_grad_{partial,finalize}_{f4_,}w64_f32` | `1024` | `1024` | `1024` | PASS |
| `embedding_bwd_{i32,i64}_{f4_,}w64_f32` | `1024` | `1024` | `1024` | PASS |

### 4.2 T0/T1/T3 End-to-End Correctness Gates (`runs/t5/checks/`, All T5c Opts ON)

| Gate | Mode | Result | Verified Metrics |
| --- | --- | --- | --- |
| Check 1: Causality (`causality_t5c*.json`) | `mps` & `mps-splitk` + T5c | **PASS** | `suffix_k1/k8/k15 = 0.0`, `batch_isolation = 0.0`, `per_head = [0,0,0,0]`, `bwd_future_pos/tok = 0.0` |
| Check 2: Flex vs Vega Ref (`reference_t5c*.json`) | `mps` & `mps-splitk` + T5c | **PASS** | `loss_diff = 4.77e-7`, `logits max_abs = 3.28e-7 (rel_l2 = 3.14e-7)`, `worst_grad max_abs = 5.78e-6 (rel_l2 = 3.32e-5)`, `iso_adamw = 3.73e-9`, 5-step `max_loss_diff = 1.43e-6`, `final_w_global_rel_l2 = 9.52e-6` |
| Check 3: 200-step Overfit (`overfit_t5c/`) | `mps` + T5c | **PASS** | `5.516467 -> 0.058353` (`98.94%` reduction, target `>= 75%`, all finite) |
| Check 4: 1,000-step Train + Step-500 Replay (`train_t5c/`) | `mps` + T5c | **PASS** | `init_val = 7.973776 -> final_val = 3.272340 bpb` (`2.268213 nats`, `ppl = 9.662`, exact 6-decimal match to T0-T3); fresh-process replay `batch_ids_exact_match = true`, `9/10` steps exact `0.0`, `max_loss_abs_diff = 2.38e-7`, `grad_norm = 2.38e-7`, `probe_logits max_abs = 2.38e-6 (rel_l2 = 9.71e-8)`, `weights <= 1.26e-5`, `adam_m1 <= 8.50e-9`, `adam_m2 <= 2.33e-10` |
| Adversarial GPU Tests (`mps_linear_tests`, 5/5 tests) | `fusion,autotune,mps-linear` (`MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1`) & `mps-linear` | **PASS** | All 3 T3 tests + `gpu_t5_ops_pso_audit_causality_accuracy_and_fallbacks_on_vega` + `gpu_t5_adversarial_i64_extreme_logits_long_seq_and_frozen_qkv_on_vega` (`DH=16/32/64`, `T=1/13/71/128/256/513`, extreme logits `+-10/+-50`, causality `0.0`, `DH=24` fallback, frozen QKV & shared `Q==K==V`, transposed non-contiguous QKV, fused & standalone & unaligned-offset bias grad, `i32`/`i64` out-of-range & 32-bit-wrapping emb bwd, `0` Metal API/shader validation warnings, `0` async Metal errors); plus `--backend metal` T5c fallback Check 1 PASS |

- **Post-hardening release verification (`runs/t5/postfix/`):** Rebuilt `--release` after fixing `i64` embedding-index range checking, natural-log `LSE` precision, atomic/overflow hardening, and monotonic tracer completion draining: Check 1 with `MTL_DEBUG_LAYER=1` PASS (`0.0` leakage, 0 Metal warnings), Check 2 PASS (`loss_diff = 4.77e-7`, `logits max_abs = 2.98e-7`, `rel_l2 = 3.05e-7`, 5-step `w_rel = 9.59e-6`), and paired `B=64, T=128, D=512` release spot-check measured **`94.26 ms/step`** (`6.903 TFLOP/s`, `86,909 targets/s`, `+2,290.5 MiB`, `metal_attn_bwd = 5.83 ms`, traced `94.20 ms` with `0 / 2,512` missing TS and `0 / 634` phased missing TS) vs **`120.89 ms/step`** (`5.382 TFLOP/s`) for unchanged MPS.

---

## 5. T5d - Shape Transfer, Held-Out Sequence Control, Dispatch Boundaries, and T4 Shortlist

### 5.1 Four T3 Shapes (`L=4, T=128`, Single Die `0x0000000100000c47` Corroborated)

| Shape (`B, T, D, H`) | Mode (`runs/t5/t5d/`) | Steady (`ms`) | Speedup vs Stock / MPS | `fwd` / `bwd` med (`ms`) | `TFLOP/s` | `0xc47` VRAM (`MiB`) | Actual Dispatches / Step (`fwd/dx/dw/swp/sk | attn/bias/emb | fb`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `B=64, D=512, H=16` | `stock_ctrl` | `366.89` | `1.00x / -` | `120.40 / 241.96` | `1.774` | `+2,674.2` | `0/0/0/0/0 | 0/0/0 | 0` |
| `B=64, D=512, H=16` | `mps` (`r1..r4`) | `121.03` | `3.03x / 1.00x` | `36.14 / 78.46` | `5.377` | `+2,705.0` | `25/25/21/4/0 | 0/0/0 | 0` |
| `B=64, D=512, H=16` | **`t5c` (`r1..r4`)** | **`94.66`** | **`3.88x / 1.28x`** | **`26.28 / 61.73`** | **`6.874`** | **`+2,290.6`** | `25/25/21/4/0 | 4/25/1 | 0` |
| `B=64, D=512, H=16` | **`t5c-splitk`** | **`94.30`** | **`3.89x / 1.28x`** | **`26.35 / 61.86`** | **`6.900`** | **`+2,298.5`** | `25/25/20/4/1 | 4/25/1 | 0` |
| `B=32, D=512, H=16` | `stock` | `210.73` | `1.00x / -` | `70.26 / 129.57` | `1.544` | `+1,523.0` | `0/0/0/0/0 | 0/0/0 | 0` |
| `B=32, D=512, H=16` | `mps` | `67.65` | `3.11x / 1.00x` | `19.41 / 41.79` | `4.809` | `+1,455.1` | `25/25/21/4/0 | 0/0/0 | 0` |
| `B=32, D=512, H=16` | **`t5c`** | **`54.03`** | **`3.90x / 1.25x`** | **`13.96 / 33.51`** | **`6.022`** | **`+1,166.8`** | `25/25/21/4/0 | 4/25/1 | 0` |
| `B=64, D=128, H=4` | `stock` | `52.33` | `1.00x / -` | `14.91 / 32.06` | `0.893` | `+618.3` | `0/0/0/0/0 | 0/0/0 | 0` |
| `B=64, D=128, H=4` | `mps` | `46.84` | `1.12x / 1.00x` | `10.05 / 30.52` | `0.997` | `+627.6` | `25/25/25/0/0 | 0/0/0 | 0` |
| `B=64, D=128, H=4` | `mps-splitk` | `40.81` | `1.28x / 1.15x` | `10.01 / 24.32` | `1.145` | `+631.2` | `25/25/0/0/25 | 0/0/0 | 0` |
| `B=64, D=128, H=4` | **`t5c-splitk`** | **`31.90`** | **`1.64x / 1.28x`** | **`9.00 / 16.74`** | **`1.464`** | **`+402.9`** | `25/25/0/0/25 | 4/25/1 | 0` |
| `B=8, D=128, H=4` | **`stock` (winner)** | **`20.46`** | **`1.00x / 1.69x`** | **`4.92 / 8.43`** | **`0.285`** | `+132.1` | `0/0/0/0/0 | 0/0/0 | 0` |
| `B=8, D=128, H=4` | `stock + attn` | `21.64` | `0.95x / 1.59x` | `4.89 / 9.28` | `0.270` | `+108.1` | `0/0/0/0/0 | 4/0/0 | 0` |
| `B=8, D=128, H=4` | `mps` | `34.49` | `0.59x / 1.00x` | `9.88 / 16.42` | `0.169` | `+122.0` | `25/25/25/0/0 | 0/0/0 | 0` |
| `B=8, D=128, H=4` | `t5c` | `31.68` | `0.65x / 1.09x` | `9.01 / 13.90` | `0.184` | `+75.9` | `25/25/25/0/0 | 4/25/1 | 0` |
| `B=8, D=128, H=4` | `t5c + skip-empty` | `30.38` | `0.67x / 1.14x` | `7.96 / 13.19` | `0.192` | `+75.8` | `25/25/25/0/0 | 4/25/1 | 0` |

### 5.2 Held-Out Sequence Control Sweep (Fixed 8,192 Targets, `D=512, H=16, L=4, DH=32`)

Linear GEMM arithmetic is held fixed at `624.92 GFLOP/step` while attention score elements (`B * H * T^2`) grow **`8x`** from `8.39M` to `67.11M`. Actual per-step Metal dispatches stayed `25/25/21/4/0` (linear) and `4 attn_fwd / 4 attn_bwd / 25 bias_fused / 1 emb_bwd` (`0` fallbacks, `0` contiguous copies) across all four cells.

| `(B, T)` | Score Elems (`B*H*T^2`) | Total GFLOP/step | Unchanged `mps` (`ms` / `MiB`) | **T5c Optimized (`ms` / `MiB`)** | Speedup (`delta ms`) | VRAM Delta (`MiB`) | 10-Step `max_loss_diff` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(128, 64)` | `8.39M` (`1x`) | `637.80` | `110.02 ms` / `+2,379.1` | **`91.44 ms` / `+2,290.3`** | **`1.20x` (`-18.58 ms`)** | `-88.8` | `6.00e-7` |
| `(64, 128)` | `16.78M` (`2x`) | `650.69` | `120.48 ms` / `+2,705.0` | **`94.76 ms` / `+2,290.7`** | **`1.27x` (`-25.72 ms`)** | `-414.3` | `3.30e-6` |
| `(32, 256)` | `33.55M` (`4x`) | `676.46` | `138.10 ms` / `+3,460.6` | **`101.49 ms` / `+2,356.3`** | **`1.36x` (`-36.60 ms`)** | `-1,104.2` | `4.00e-7` |
| `(16, 512)` | `67.11M` (`8x`) | `728.00` | `211.52 ms` / `+5,255.9` | **`110.24 ms` / `+2,357.1`** | **`1.92x` (`-101.29 ms`)** | **`-2,898.8`** | `3.00e-7` |

Hardware trace verification at `(B=16, T=512)`:
- Unchanged `mps` (`seq_b16_t512_mps_trace.json`): `mps_fwd+bwd = 57.51 ms`, `wgpu_work = 147.14 ms` (`728` WGSL dispatches, `~125 ms` in 4D attention), `gap = 7.07 ms`, `unexplained = +0.28 ms`.
- T5c Optimized (`seq_b16_t512_t5c_trace.json`): `mps_fwd+bwd+bias = 59.49 ms`, `metal_attn_fwd = 5.97 ms`, `metal_attn_bwd = 17.31 ms` (`23.28 ms` total = **`~5.4x` faster attention at `T=512`**), `metal_emb_bwd = 0.61 ms`, `wgpu_work = 20.24 ms` (`552` dispatches, flat vs `19.87 ms` at `T=128`), `gap = 6.50 ms`, `unexplained = +0.28 ms`.

### 5.3 Recommended Dispatch Boundaries
1. **Tiny shapes (`D <= 128` and `M = B*T <= 2,048`, e.g. `B=8, T=128, D=128`):** Keep **all backends on `stock`** (`--linear-backend stock --attn-backend stock --bias-grad-backend stock --emb-bwd-backend stock`). Sub-millisecond kernels cannot hide `wgpu`-to-Metal CB boundary overhead (`20.46 ms` stock vs `21.64 ms` `stock+attn` vs `31.68 ms` T5c).
2. **Tall-K narrow width (`D <= 256` and `M >= 4,096`, e.g. `B=64, T=128, D=128`):** Use **`--linear-backend mps-splitk --attn-backend metal --bias-grad-backend metal --emb-bwd-backend metal`** (`31.90 ms` vs `52.33 ms` stock, `1.64x`, `-228 MiB`).
3. **Production width (`D >= 512`, `M >= 4,096`, `DH in {16, 32, 64}`):** Use **`--linear-backend mps` (or `mps-splitk`) + `--attn-backend metal --bias-grad-backend metal --emb-bwd-backend metal`** (`94.30-94.66 ms` at `B=64, T=128`, `54.03 ms` at `B=32, T=128`, `110.24 ms` at `B=16, T=512`).
4. **Unsupported head dims (`DH not in {16, 32, 64}`) or large vocab (`V > 2048`):** Automatic runtime fallback to stock WGSL with counter tracking (`t5_op_fallbacks`). Keep `--skip-empty-submits` OFF in production.

### 5.4 T4 Mixed-Precision Shortlist (Grounded in Measured Traffic & Activation Footprint)
At `B=64, T=128, D=512, H=16, F=2048, L=4, V=256` (post-T5c `94.66 ms/step`, `+2,290.6 MiB` VRAM, `1,026.0 MiB` saved FP32 activations across 4 layers + `49.4 MiB` per parameter/grad/m1/m2 copy):

| Operator Class | Post-T5c GPU Time (`ms/step`) | Min FP32 HBM Traffic (`MiB/step`) | Saved FP32 Activation Footprint (`MiB`) | T4 Mixed-Precision Recommendation & FP32 Sensitivity |
| --- | ---: | ---: | ---: | --- |
| **1. Linear GEMMs (`75` prods: `fc1/fc2/qkvo/lm`)** | **`56.9-57.3`** (`60%` of step!) | **`3,673.5`** (`3.59 GiB`) | `768.0` (`fc1+gelu = 512 MiB` = 50% of all activations!) | **#1 T4 TARGET (high compute & activation upside).** Vega II `V_PK_FMA_F16` offers `2x` peak (`28.3 TF/s`) and `2x` lower activation traffic. **CRITICAL T2 GUARDRAIL:** Per-GEMM F32->F16 casting (`MPS_F16_STAGED`, `w64_f16stg`) was *slower* than strict FP32 and failed central-FD checks (`1.45%-2.25%` error) in T2. T4 MUST keep activations/weights resident in native FP16 (no per-GEMM casts), use **strict FP32 accumulation** inside GEMMs, and pair with dynamic loss scaling + FP32 master weights. |
| **2. Fused Causal Self-Attention (`4` layers)** | `8.11` (`T=128`) -> `23.28` (`T=512`) | `780.0` (`T=128`) | `258.0` (`Q,K,V,O` + `2 MiB` `LSE`) | **#2 T4 TARGET (especially at `T >= 256`).** Store `Q, K, V, O` in FP16 (`-128 MiB` VRAM, `2x` HBM load speed, packed `half2` dot products), while keeping **QK^T dot accumulators, online softmax `m_i/l_i`, `LSE`, `D_buf`, and `dQ/dK/dV` accumulators strictly in FP32** (FP32-sensitive). |
| **3. GELU (`4` layers, `M x 2048`)** | `~2.84` | `1,280.0` | `256.0` (pre-GELU `h1`) | **#3 T4 TARGET (memory-bandwidth bound).** Store `h1` and `gelu(h1)` in FP16 (`-256 MiB` activations, `-640 MiB/step` HBM traffic), compute `erf`/tanh polynomial internally in FP32 to avoid half-precision tail underflow. |
| **4. LayerNorm (`9` LNs, `~11-12 ms` WGSL)** | `~11-12` | `720.0+` | `128.0` | **FP32-SENSITIVE (keep stats in FP32; optimize via kernel fusion first).** Variance, `rsqrt(var + eps)`, and `dgamma`/`dbeta` reductions overflow/underflow in FP16. Accept FP16 input/output only if fused into a single-pass Metal wave64 LN kernel with strict FP32 internal reduction (which also recovers `~8-9 ms` in pure FP32!). |
| **5. Residual stream adds & Linear bias grads** | `~2.3` (bias) | `584.0` (bias) | `128.0` | **FP32-SENSITIVE.** Keep bias gradient reduction accumulators and master residual sums in FP32 (reading FP16 `G` into FP32 accumulators is safe and halves bias-grad read traffic). |
| **6. Cross-Entropy Loss & Log-Softmax** | `0.34` | `24.0` | `8.0` | **MUST STAY FP32.** Negligible cost (`0.34 ms`), high log-sum-exp numerical sensitivity. |
| **7. Global Grad-Norm, Clip, Master Weights & AdamW** | `2.02` GPU (`+5.83` CPU bubble) | `~345` | `197.6` (`4x 49.4 MiB`) | **MUST STAY FP32.** Small gradient updates (`1e-5..1e-7`) vanish under FP16 rounding (`eps_f16 = 9.77e-4`), and AdamW second moments `v_t` underflow `1e-8` in FP16. Attack the `5.83 ms` CPU encode bubble via fused multi-tensor FP32 Metal AdamW, not lower precision. |

---

## 6. Reproducibility and Raw Artifacts

All raw artifacts live under git-ignored `runs/t5/`:
- Binaries: `runs/t5/bins/{bellows-train-baseline, bellows-train-t5a, bellows-train-noauto, bellows-train-t5c}`.
- T5a traces & CubeCL profile: `runs/t5/t5a/{mps_b64_d512_trace.json, cubecl_profile_bench.json, cubecl_profile.log}`.
- T5b variance sweep (21 runs + decision logs + power logs): `runs/t5/t5b/{run_01..08*, clean_01..02*, t3bin_01*, stock_today*, level_*, boost_01..03*, fixed_samples*, autotune_off*}`.
- T5c ablations & v2 trace: `runs/t5/t5c/{ablate_*, v2_*}`.
- Closure 4 matched pairs + stock control: `runs/t5/closure/{mps_r1..4*, t5c_r1..4*, stock_ctrl*}`.
- T5c correctness gates: `runs/t5/checks/{causality_t5c*.json, reference_t5c*.json, overfit_t5c/, train_t5c/}` and post-hardening verification `runs/t5/postfix/`.
- T5d shape & held-out sequence sweep: `runs/t5/t5d/{b64_d512_*, b32_d512_*, b64_d128_*, b8_d128_*, seq_b128_t64_*, seq_b32_t256_*, seq_b16_t512_*}`.

Example reproduction commands (strictly sequential via `tools/bellows-gpu-run`):
```sh
# Build release binary with Option A + T5c strict-FP32 Metal ops
cargo build --release -p bellows-train --locked --offline \
  --no-default-features --features fusion,autotune,mps-linear

# Headline B=64, T=128, D=512 benchmark (T5c optimized vs unchanged MPS)
tools/bellows-gpu-run run --profile train --cool-to 62 -- \
  ./target/release/bellows-train bench \
  --gpu-index 0 --batch-size 64 --d-model 512 --n-heads 16 --d-ff 2048 --n-layers 4 --seq-len 128 \
  --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-steps 12 \
  --consume-grads --flush-step --linear-backend mps \
  --attn-backend metal --bias-grad-backend metal --emb-bwd-backend metal \
  --out runs/t5/closure/t5c_repro.json

# Run GPU adversarial + 20-PSO th_max audit test suite
tools/bellows-gpu-run run --profile train --cool-to 62 -- \
  cargo test -p bellows-train --test mps_linear_tests --locked --offline \
  --no-default-features --features fusion,autotune,mps-linear -- --ignored --test-threads=1 --nocapture
```
