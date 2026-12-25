# Bellows T3 Report - Burn `#[backend_extension]` Strict-FP32 MPS Linear Interop (Option A) on Vega II

## Executive Verdicts

1. **Option A End-to-End Training Integration on Single-Die Vega II (`0x0000000100000c47`): VERIFIED CORRECT (4/4 T0/T1 Gates + Adversarial GPU Suite) AND `2.79x-3.05x` FASTER AT `D=512`.**
   - Keeping Burn `0.22.1`'s `wgpu` (`fusion+autotune`) runtime for its fast 4D causal attention and non-GEMM ops while accelerating all 75 linear GEMMs (`fwd_Y`, `bwd_dX`, `bwd_dW`) through a Burn `#[backend_extension]` (`BellowsLinearBackend`) and zero-copy `wgpu_hal::api::Metal` `id<MTLBuffer>` interop onto `wgpu`'s shared `MTLCommandQueue` delivers measured end-to-end training speedups with zero stock-control overhead and zero numerical regressions.
   - **Zero control contamination (`B=64, T=128, D=512`):**
     - Isolated control binary (`--no-default-features --features fusion,autotune`, zero `mps-linear` compiled): **`363.11 ms/step`** (`22,561 targets/s`, `1.792 TFLOP/s`, `+2,673.9 MiB` VRAM on `0xc47`, `+0.0 MiB` on inactive dies) - matching T1 (`363.4 ms`) and T2 (`363.64 ms`) within `0.15%`.
     - Extension binary toggled OFF (`--linear-backend stock`, 3 alternating rounds): **`363.30 ms/step`** (`[362.86, 363.23, 363.79] ms`, `22,549 targets/s`, `1.791 TFLOP/s`, `+2,674.1 MiB`) - `+0.05%` vs isolated control, `10`-step trace `max_loss_diff = 2.0e-7`.
   - **Measured paired alternating A/B results across all 4 shapes (`wgpu` `fusion+autotune`, `--consume-grads --flush-step`, single Vega II die `0x0000000100000c47` corroborated via `ioreg`):**
     - **`B=64, T=128, D=512` (`12.94M` params, `650.69 GFLOP/step`, headline target):**
       - Stock WGSL (`r1..r3` mean): **`363.30 ms/step`** (`22,549 targets/s`, `1.791 TFLOP/s`, `+2,674.1 MiB`).
       - Option A `--linear-backend mps` (`r1..r3` alternating mean): **`130.16 ms/step`** (`[128.65, 130.64, 131.17] ms`, **`2.79x` speedup**, `-233.14 ms/step`, `62,944 targets/s`, `5.000 TFLOP/s`, `+2,705.0 MiB` = `+30.9 MiB` / `+1.16%`).
       - Option A `--linear-backend mps` (`r4` recheck, plus earlier `pilot`/`diag` runs): **`121.12 ms/step`** (`bwd = 78.55 ms`, **`3.00x` speedup**, `-242.18 ms/step`, `67,637 targets/s`, `5.372 TFLOP/s`, `+2,704.9 MiB`). Overall `r1..r4` mean: **`127.90 ms/step`** (**`2.84x`**, `5.093 TFLOP/s`).
       - Option A `--linear-backend mps-splitk` (`r1`): **`130.29 ms/step`** (`4.994 TFLOP/s`, `+2,713.0 MiB`; 1 `w64_splitk_dw` call/step on `lm_dw [512, 256, K=8192]`), within run-to-run autotune noise of `mps`, matching T2's prediction (`-0.15 ms/step` at `D=512`).
     - **`B=32, T=128, D=512` (`12.94M` params, `325.34 GFLOP/step`):**
       - Stock WGSL (`r1..r2`): **`209.60 ms/step`** (`[203.91, 215.28] ms`, `19,557 targets/s`, `1.553 TFLOP/s`, `+1,522.9 MiB`).
       - Option A `--linear-backend mps` (`r1..r2`): **`68.63 ms/step`** (`[68.61, 68.65] ms`, **`3.05x` vs stock mean / `2.97x` vs `stock_r2`**, `59,680 targets/s`, `4.740 TFLOP/s`, **`+1,455.4 MiB` = `-67.5 MiB` LOWER VRAM than stock**).
     - **`B=64, T=128, D=128` (`875.5K` params, `46.71 GFLOP/step` - Milestone 2 Split-K win):**
       - Stock WGSL (`r1..r2`): **`49.73 ms/step`** (`[49.62, 49.83] ms`, `164,741 targets/s`, `0.939 TFLOP/s`, `+618.3 MiB`).
       - Option A `--linear-backend mps` (`r1..r2`): **`45.94 ms/step`** (`[45.90, 45.97] ms`, **`1.08x`**, `178,335 targets/s`, `1.017 TFLOP/s`, `+627.7 MiB`).
       - Option A `--linear-backend mps-splitk` (`r1..r2`): **`39.73 ms/step`** (`[39.73, 39.73] ms`, **`1.25x` vs stock and `1.16x` vs pure `mps`**, `206,210 targets/s`, `1.176 TFLOP/s`, `+631.1 MiB`), cutting backward from `29.90 ms` (`mps`) to **`23.81 ms`** (`-6.09 ms/step`) as all 25 `dW` GEMMs route to `w64_f32` Split-K (`0` fallbacks).
     - **`B=8, T=128, D=128` (`875.5K` params, `5.84 GFLOP/step` - small-shape crossover):**
       - Stock WGSL (`r1..r2`): **`19.44 ms/step`** (`[19.14, 19.74] ms`, `52,689 targets/s`, `0.300 TFLOP/s`, `+131.9 MiB`).
       - Option A `--linear-backend mps` (`r1..r2`): **`33.37 ms/step`** (`0.58x`, `+13.93 ms/step` slower), `--linear-backend mps-splitk` (`r1..r2`): **`32.98 ms/step`** (`0.59x`, `+13.54 ms/step` slower).
       - **Crossover physics:** At `B=8, D=128`, each linear GEMM is only `~33-134 MFLOP` (`<0.05 ms` compute). Flushing `wgpu`'s `WgpuStream` encoder and committing Metal CBs `50` times/step adds `~13.5 ms/step` of fixed command-buffer boundary overhead, erasing the sub-millisecond GEMM savings. Keep `--linear-backend stock` for tiny shapes (`D=128, B<=8`), `--linear-backend mps-splitk` for tall-K small-width shapes (`B=64, D=128`), and `--linear-backend mps` (or `mps-splitk`) for `D >= 512`.

2. **All 4 T0/T1 Correctness Gates (`mps` AND `mps-splitk`) + Adversarial GPU Suites: 100% PASS.**
   - **Adversarial & edge-case GPU suites (`mps_linear_tests`, 3/3 GPU tests):** PASSED on both `--no-default-features --features mps-linear` (`5.84s`) and `--no-default-features --features fusion,autotune,mps-linear` (`22.21s`), exercising 2D/3D/4D inputs, odd dims (`3x13x131->259`, `2x3x5x19->13`, `1x1x1`), `bias=Some/None`, `Mps` and `MpsSplitK`, transposed inputs/weights, true zero-copy 256-byte-aligned sliced offsets (`offset_start=256`, `contiguous_copies=0`), genuine non-16-byte-aligned raw `MTLBuffer` offsets (`36/12/20` bytes via `MetalExternalContext::exec_gemm_raw` verifying `MpsF32`/`MpsF32SwapT` accuracy and clean `W64F32` rejection), standalone `bellows_linear_x_backward` (frozen weight) and `bellows_linear_weight_backward` (frozen `x`), bias-only backward, self-multiply (`x @ x`), back-to-back MPS linears with immediate readback, zero-dimension (`[0, 16]`) and `F16` fallbacks, 48-iteration variable-shape pool + `memory_cleanup()` stress, 2-thread concurrency, `wgpu_metal_async_error_count(0) == 0`, and OFF->ON->OFF toggle counters.
   - **Check 1 (Causality, `mps` and `mps-splitk`, plus `--backend metal --linear-backend mps` fallback):** ALL PASS (`0.0` forward suffix/batch/head and backward leakage).
   - **Check 2 (Flex vs Vega ref, `mps` and `mps-splitk`):** PASS (`loss_diff = 4.77e-7`, logits `max_abs = 2.38e-7` / `2.98e-7`, `worst_grad max_abs = 5.84e-6` / `5.90e-6`, `isolated_adamw = 3.73e-9`, 5-step `max_loss_diff = 1.43e-6`, `final_w_global_rel_l2 = 9.59e-6` / `9.12e-6`).
   - **Check 3 (200-step overfit, `mps` and `mps-splitk`):** PASS (`5.516467 -> 0.059605` = `98.92%` on `mps`; `5.516467 -> 0.058948` = `98.93%` on `mps-splitk`, target `>= 75%`, all finite).
   - **Check 4 (1,000-step train + fresh-process step-500 restart, `mps` and `mps-splitk`):** PASS on both modes - final validation **`3.272340 bpb`** (`2.268213 nats/byte`, `ppl = 9.662`, matching T0/T1/T2 to all 6 decimal places); fresh-process step-500 reload and 10-step replay `batch_ids_exact_match = true`, `max_loss_abs_diff = 2.38e-7` (`mps`, 9/10 exact `0.0`) and **`0.0` (`mps-splitk`, 10/10 exact `0.0`)**, `grad_norm_diff = 1.19e-7`, `probe_logits max_abs = 2.86e-6 / 2.38e-6`, `weights <= 1.61e-5 / 4.92e-6`, `adam_m1 <= 5.59e-9 / 3.73e-9`, `adam_m2 <= 2.33e-10 / 1.16e-10`.

3. **Explicit Deferred Follow-Up Note - Revisit and Tune Option B Later:**
   - Option A is now our verified single-die production path, and exposes `~61-70 ms/step` of remaining non-linear WGSL ops + `~10-13 ms/step` of `wgpu`-to-Metal command-buffer boundary overhead at `B=64, D=512` (and `~13.5 ms/step` boundary overhead at `B=8, D=128`).
   - We explicitly record a follow-up plan (here and in `docs/architecture.md`) to revisit and tune **Option B** (pure native `cubecl-metal` zero-copy + batched MPS 4D attention + fixing `cubecl-metal`'s `plane_size = 64` backward reduction regression) at a later date once T4/T5 priorities are evaluated.

---

## 1. Architecture and Implementation (Option A)

### 1.1 Minimal `wgpu-hal 30.0.2` Patch (`patches/wgpu-hal-30.0.2/`)
- Upstream `wgpu-hal 30.0.2` already exposes `wgpu_hal::metal::Queue::as_raw()` and `Device::raw_device()` publicly, as well as `Texture::raw_handle()`, while `wgpu_hal::metal::Buffer::as_raw()` was `pub(crate)`.
- We vendored `wgpu-hal 30.0.2` via `[patch.crates-io]` with a single 5-line public accessor in `patches/wgpu-hal-30.0.2/src/metal/mod.rs` (`Buffer::raw_handle(&self) -> &ProtocolObject<dyn MTLBuffer>`), providing zero-UB raw `id<MTLBuffer>` access without altering any `wgpu` rendering, validation, or memory semantics.

### 1.2 Native External-Queue Metal Context (`crates/bellows-metal/`)
- `bellows_metal_create_external` (`src/metal_gemm.m` + `MetalExternalContext` in `src/lib.rs`) attaches to `wgpu`'s existing `id<MTLDevice>` and `id<MTLCommandQueue>` via `cubecl_wgpu::try_init_setup` (registered from `make_wgpu_device(index)` before Burn touches the adapter).
- Compiles only `gemm_w64.metal` in strict FP32 safe-math mode (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` on macOS 15+, `fastMathEnabled = NO` on earlier macOS) for `transpose_f32_2d` and optional `w64_f32` Split-K kernels.
- Caches `MPSMatrixMultiplication` instances by `(transLeft, transRight, M, N, K)` in a cap-256 table (cleared on overflow) and grows pooled `scratchCT` (`M*N*4`) and `scratchPartial` (`splitK*M*N*4`) buffers on demand in `StorageModePrivate` HBM2.
- `bellows_metal_exec_gemm_raw` and `bellows_metal_exec_gemm_pair_raw` encode single GEMMs (`fwd_Y`, standalone `dX` or `dW`) or combined `(dX, dW)` backward pairs into ONE `MTLCommandBuffer` on `wgpu`'s shared `MTLCommandQueue` using exact byte offsets (`a_offset`, `b_offset`, `c_offset`), validating device ownership, CubeCL slice and `MTLBuffer` bounds, checked `u32` dimensions, and 16-byte alignment before encoding.
- **Zero-stall buffer lifetime pinning & async error tracking:** CubeCL `ManagedResource<WgpuResource>` handles are moved into an Objective-C `[cb addCompletedHandler:...]` closure so CubeCL's memory pool cannot recycle input or output slices before Metal finishes executing the GEMM, without blocking the CPU thread. The completion handler also releases `lastSubmittedCb` on completion (avoiding HBM2 retention in the static registry) and records any non-`Completed` Metal GPU errors (`asyncErrorCount`).
- **Solving `wgpu-core`'s lazy `BufferInitTracker` zero-clear:** During adversarial testing, we discovered that `wgpu-core` marks freshly allocated `wgpu::Buffer` ranges `Uninitialized` and injects a `clear_buffer` blit right before the first WGSL pass reads them - which initially wiped MPS output slices back to zeros (`y_rel = 0.9955`) whenever an output slice was written directly by Metal before `wgpu` had ever written to it.
  - Fix: We attach a coalesced-interval Objective-C associated object (`BellowsInitRangeTracker`, auto-freed on `id<MTLBuffer>` dealloc) via `bellows_metal_buffer_range_is_init` / `bellows_metal_buffer_mark_range_init`. On the first write to a brand-new CubeCL pool slice (warmup only), we emit one `wgpu` `enc.clear_buffer(&buf_c, c_offset, Some(c_clear_len))` to mark that exact sub-range initialized in `wgpu-core` without touching neighboring pool slices; in steady state, the cache hits 100% and emits zero `clear_buffer` blits.
- **Non-recursive `SnatchLock` extraction:** `wgpu-core`'s `Buffer::as_hal()` acquires a per-device read lock that panics if held recursively. We extract each raw `id<MTLBuffer>` pointer in its own sequential scope while holding the `ManagedResource` pins alive.

### 1.3 Burn `0.22.1` `#[backend_extension]` and Fusion Hygiene (`crates/bellows-train/src/metal_linear.rs`)
- Cargo feature isolation is strictly preserved: `mps-linear = ["dep:cubecl-wgpu", "dep:wgpu-hal"]` is opt-in, and `fusion` (`burn-cubecl/fusion`, `dep:burn-fusion`, `dep:burn-ir`) and `autotune` (`burn-cubecl/autotune`) remain independently toggleable.
- Defined `#[backend_extension(Autodiff, Cube, Flex)] pub trait BellowsLinearBackend` with `bellows_linear_no_bias`, `bellows_linear_with_bias`, `bellows_linear_x_backward`, `bellows_linear_weight_backward`, and `bellows_linear_xw_backward` (combined single-CB `(dX, dW)` backward), plus a manual `#[cfg(feature = "fusion")] impl BellowsLinearBackend for burn_fusion::Fusion<B>`.
- **Bias-add decomposition in Fusion IR:** `bellows_linear_with_bias` emits an opaque custom op ONLY for the GEMM (`bellows_linear_no_bias`), then performs bias reshape + `float_add` directly in `burn-fusion` IR so bias addition continues to fuse cleanly with downstream GELU and residual adds.
- **Reversible runtime toggle and stock fallback:** `LinearAccelMode` (`Stock`, `Mps`, `MpsSplitK`) is controlled via `--linear-backend <stock|mps|mps-splitk>` or `BELLOWS_LINEAR_BACKEND`, defaulting to `Stock`. When `Stock`, `CausalLm::linear_forward` calls literal `linear.forward(input)`. Non-F32 dtypes, non-Metal devices, capturing graphs, or invalid/unregistered buffers fall back cleanly to stock `<CubeBackend as ModuleOps>::linear*` and increment `stock_fallbacks`.
- **Strategy routing (`select_dw_gemm_strategy`):**
  - `Mps` (Milestone 1): `MPS_F32` everywhere, except `TN && M < N && N >= 1024` (`fc1_dw` `[512, 2048, K]`) -> `MpsF32SwapT` (`C^T = MPS_F32(G^T X)` + `transpose_f32_2d`).
  - `MpsSplitK` (Milestone 2): Adds `w64_f32` Split-K (`sk=16` when `K >= 4096 && M >= 256`, else `sk=8`) on small-output tall-K `dW` (`K >= 1024`, `32 <= M <= 512`, `32 <= N <= 512`, `M * N <= 131,072 = 512 * 256`, 16-byte aligned offsets), covering `lm_dw` at `D=512` and all 25 `dW` GEMMs at `D=128`, while keeping wide-output `TN` shapes (`M < N && N >= 1024`, e.g. `64x2048`) on `MpsF32SwapT`.

---

## 2. Correctness and Adversarial Verification

All GPU checks ran strictly sequentially on headless Vega II `0x0000000100000c47` (`DiscreteGpu(0)`), with `runs/t3/bins/bellows-train-wgpu-fus-auto-mps` (`fusion,autotune,mps-linear`).

### 2.1 Unit & Adversarial GPU Tests
- `crates/bellows-metal/tests/metal_tests.rs`: `dw_strategy_routes_swap_t_and_splitk_as_qualified` (PASS, including wide-output `64x2048` / `16x4096` -> `MpsF32SwapT` and tiny `8x8` -> `MpsF32` boundaries) plus `bellows-metal`'s 2 ignored GPU tests (PASS in `0.62s`).
- `crates/bellows-train/tests/mps_linear_tests.rs`:
  - 3 CPU tests (`extension_matches_stock_linear_forward_and_backward_on_flex`, `extension_handles_frozen_parent_subsets_on_flex`, `linear_accel_mode_parsing_and_feature_guard`): PASS across all 6 `bellows-train` feature arms (`fusion`, `autotune`, `fusion,autotune`, `mps-linear`, `fusion,autotune,mps-linear`, `metal,fusion,autotune,mps-linear`).
  - 3 GPU adversarial & edge-case tests (`gpu_mps_linear_adversarial_shapes_offsets_fusion_and_fallback_on_vega`, `gpu_mps_linear_edge_cases_frozen_unaligned_and_pool_stress_on_vega`, `gpu_raw_unaligned_offsets_and_zero_dim_fallback_on_vega`):
    - ALL 3 PASSED on `--no-default-features --features mps-linear` (`5.84s`) and `--no-default-features --features fusion,autotune,mps-linear` (`22.21s`), with `wgpu_metal_async_error_count(0) == 0`.
    - Verified against `Flex` CPU reference (and FP64 reference for raw Metal offsets): 3D odd (`3x13x131->259`, bias=Some/None, `Mps` and `MpsSplitK`), 4D (`2x3x5x19->13`), tiny `1x1x1`, transposed `x` and `weight` (`contiguous_copies` incremented accurately), true zero-copy 256-byte-aligned sliced offset (`[1026, 64]` slice `[1..1025, 0..64]`, `contiguous_copies=0`), genuine non-16-byte-aligned raw `MTLBuffer` offsets (`36/12/20` bytes verifying `MpsF32`/`MpsF32SwapT` accuracy and clean `W64F32` rejection), broadcast/expanded input + fused GELU + residual backward chain, `MpsF32SwapT` trigger (`256x1024, K=64` and odd `257x1025`), `W64F32` Split-K trigger (`128x256, K=1024` and odd `129x256`), standalone `bellows_linear_x_backward` (frozen weight), standalone `bellows_linear_weight_backward` (frozen `x`), bias-only backward, self-multiply (`x @ x`), back-to-back MPS linears -> immediate `.to_data()`, zero-dim (`[0, 16]`) and `F16` fallbacks, 48-iteration varying-shape pool + `memory_cleanup()` stress, 2-thread concurrent execution, bare `from_data -> linear -> Device::sync()` ordering, and OFF->ON->OFF toggle counters (`0` fallbacks while ON).
- `--features metal,fusion,autotune,mps-linear` runtime fallback test (`check-causality --backend metal --gpu-index 0 --linear-backend mps`): PASS (`0.0` leakage, clean fallback on `CubeDevice::Metal`).

### 2.2 T0/T1 End-to-End Correctness Gates (`runs/t3/checks/`)

| Check | Mode | Result | Key Verified Metrics |
| --- | --- | --- | --- |
| Check 1: Causality (`causality_mps.json`) | `mps` | **PASS** | `suffix_k1/k8/k15 = 0.0`, `batch_isolation = 0.0`, `per_head = [0,0,0,0]`, `bwd_future_pos/tok = 0.0` |
| Check 1: Causality (`causality_mps_splitk.json`) | `mps-splitk` | **PASS** | `suffix_k1/k8/k15 = 0.0`, `batch_isolation = 0.0`, `per_head = [0,0,0,0]`, `bwd_future_pos/tok = 0.0` |
| Check 2: Flex vs Vega Ref (`reference_mps.json`) | `mps` | **PASS** | `loss_diff = 4.77e-7`, `logits max_abs = 2.38e-7 (rel_l2 = 3.17e-7)`, `worst_grad max_abs = 5.84e-6 (rel_l2 = 3.33e-5)`, `iso_adamw = 3.73e-9`, 5-step `max_loss_diff = 1.43e-6`, `final_w_global_rel_l2 = 9.59e-6` |
| Check 2: Flex vs Vega Ref (`reference_mps_splitk.json`) | `mps-splitk` | **PASS** | `loss_diff = 4.77e-7`, `logits max_abs = 2.98e-7 (rel_l2 = 3.11e-7)`, `worst_grad max_abs = 5.90e-6 (rel_l2 = 3.33e-5)`, `iso_adamw = 3.73e-9`, 5-step `max_loss_diff = 1.43e-6`, `final_w_global_rel_l2 = 9.12e-6` |
| Check 3: 200-step Overfit (`overfit_mps/`) | `mps` | **PASS** | `5.516467 -> 0.059605` (`98.92%` reduction, target `>= 75%`, all finite) |
| Check 3: 200-step Overfit (`overfit_mps_splitk/`) | `mps-splitk` | **PASS** | `5.516467 -> 0.058948` (`98.93%` reduction, target `>= 75%`, all finite) |
| Check 4: 1,000-step Train + Step-500 Replay (`train_mps/`) | `mps` | **PASS** | `init_val = 7.973776 bpb -> final_val = 3.272340 bpb` (`2.268213 nats`, `ppl = 9.662`, matches T0/T1/T2 to 6 decimals); fresh-process replay `batch_ids_exact_match = true`, `max_loss_abs_diff = 2.38e-7` (9/10 steps `0.0`), `grad_norm = 1.19e-7`, `probe_logits = 2.86e-6 (rel_l2 = 9.60e-8)`, `weights <= 1.61e-5`, `adam_m1 <= 5.59e-9`, `adam_m2 <= 2.33e-10` |
| Check 4: 1,000-step Train + Step-500 Replay (`train_mps_splitk/`) | `mps-splitk` | **PASS** | `init_val = 7.973776 bpb -> final_val = 3.272340 bpb` (`2.268213 nats`, `ppl = 9.662`); fresh-process replay `batch_ids_exact_match = true`, `max_loss_abs_diff = 0.0` (10/10 steps exact `0.0`), `grad_norm = 1.19e-7`, `probe_logits = 2.38e-6 (rel_l2 = 9.47e-8)`, `weights <= 4.92e-6`, `adam_m1 <= 3.73e-9`, `adam_m2 <= 1.16e-10` |

---

## 3. Paired Alternating A/B Training Benchmarks (`runs/t3/ab/`)

All runs used `wgpu` (`fusion+autotune`), `--consume-grads --flush-step`, `L=4, T=128`, strictly sequential on headless Vega II `0x0000000100000c47`, with `single_die_corroborated = true` and `+0.0 MiB` VRAM delta / `0%` util on all three inactive dies (`0xc3e`, `0xc41`, `0xc46`). VRAM deltas are reported in MiB (`bytes / 1024^2`), matching CLI output.

### 3.1 Summary Matrix Across All 4 Shapes

| Shape (`B, T, D, H, F`, params, GFLOP/step) | Mode (rounds) | Steady `ms/step` mean `[min..max]` | Speedup vs stock | `fwd` med (`ms`) | `bwd` med (`ms`) | `norm` med (`ms`) | `adamw` med (`ms`) | Throughput (`targets/s`) | Achieved `TFLOP/s` | `0xc47` VRAM delta (`MiB`) | Steady dispatches (`fwd/dx/dw/swp/sk`, `fb/cc`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B=64, D=512` (`12.94M`, `650.69 GF`) | `ctrl_isolated` (1) | `363.11` | `1.00x` | `119.18` | `238.41` | `4.05` | `6.21` | `22,561` | `1.792` | `+2,673.9` | `0/0/0/0/0`, `0/0` |
| `B=64, D=512` | `stock` (`r1..r3`) | `363.30` `[362.86..363.79]` | `1.00x` | `119.48` | `238.68` | `3.99` | `6.20` | `22,549` | `1.791` | `+2,674.1` | `0/0/0/0/0`, `0/0` |
| `B=64, D=512` | **`mps` (`r1..r3` paired)** | **`130.16`** `[128.65..131.17]` | **`2.79x`** | **`35.89`** | **`87.33`** | `4.04` | `6.07` | **`62,944`** | **`5.000`** | `+2,705.0` | `25/25/21/4/0` per step, `0/0` |
| `B=64, D=512` | **`mps` (`r4` recheck)** | **`121.12`** | **`3.00x`** | **`35.75`** | **`78.55`** | `3.85` | `6.07` | **`67,637`** | **`5.372`** | `+2,704.9` | `25/25/21/4/0` per step, `0/0` |
| `B=64, D=512` | `mps` (`r1..r4` all) | `127.90` `[121.12..131.17]` | `2.84x` | `35.86` | `85.13` | `4.00` | `6.07` | `64,118` | `5.093` | `+2,705.0` | `25/25/21/4/0` per step, `0/0` |
| `B=64, D=512` | `mps-splitk` (`r1`) | `130.29` | `2.79x` | `35.96` | `86.94` | `3.97` | `5.98` | `62,875` | `4.994` | `+2,713.0` | `25/25/20/4/1` per step, `0/0` |
| `B=32, D=512` (`12.94M`, `325.34 GF`) | `stock` (`r1..r2`) | `209.60` `[203.91..215.28]` | `1.00x` | `70.28` | `128.58` | `3.79` | `6.15` | `19,557` | `1.553` | `+1,522.9` | `0/0/0/0/0`, `0/0` |
| `B=32, D=512` | **`mps` (`r1..r2`)** | **`68.63`** `[68.61..68.65]` | **`3.05x`** (`2.97x` vs `r2`) | **`19.71`** | **`42.12`** | `3.72` | `6.09` | **`59,680`** | **`4.740`** | **`+1,455.4`** (`-67.5`) | `25/25/21/4/0` per step, `0/0` |
| `B=64, D=128` (`875.5K`, `46.71 GF`) | `stock` (`r1..r2`) | `49.73` `[49.62..49.83]` | `1.00x` | `13.71` | `31.55` | `3.64` | `5.56` | `164,741` | `0.939` | `+618.3` | `0/0/0/0/0`, `0/0` |
| `B=64, D=128` | `mps` (`r1..r2`) | `45.94` `[45.90..45.97]` | `1.08x` | `10.18` | `29.90` | `3.67` | `5.57` | `178,335` | `1.017` | `+627.7` | `25/25/25/0/0` per step, `0/0` |
| `B=64, D=128` | **`mps-splitk` (`r1..r2`)** | **`39.73`** `[39.73..39.73]` | **`1.25x`** (`1.16x` vs `mps`) | `10.23` | **`23.81`** | `3.60` | `5.59` | **`206,210`** | **`1.176`** | `+631.1` | `25/25/0/0/25` per step, `0/0` |
| `B=8, D=128` (`875.5K`, `5.84 GF`) | **`stock` (`r1..r2`)** | **`19.44`** `[19.14..19.74]` | `1.00x` | **`4.50`** | **`8.18`** | `3.70` | `5.75` | **`52,689`** | **`0.300`** | `+131.9` | `0/0/0/0/0`, `0/0` |
| `B=8, D=128` | `mps` (`r1..r2`) | `33.37` `[33.34..33.41]` | `0.58x` | `10.06` | `15.47` | `3.45` | `5.65` | `30,682` | `0.175` | `+121.6` | `25/25/25/0/0` per step, `0/0` |
| `B=8, D=128` | `mps-splitk` (`r1..r2`) | `32.98` `[32.88..33.07]` | `0.59x` | `10.10` | `14.86` | `3.56` | `5.68` | `31,054` | `0.177` | `+125.5` | `25/25/0/0/25` per step, `0/0` |

- Post-fix spot-check re-verification with the final formatted release binary confirmed zero regression: `B=64, D=512` `mps` measured **`119.14 ms/step`** (`3.05x` vs stock, `fwd=35.93`, `bwd=76.80 ms`, `68,757 targets/s`, `5.461 TFLOP/s`, `runs/t3/ab/b64_d512_mps_postfix.json`) and `B=64, D=128` `mps-splitk` measured **`40.70 ms/step`** (`1.22x` vs stock, `201,268 targets/s`, `1.148 TFLOP/s`, `runs/t3/ab/b64_d128_mps_splitk_postfix.json`).

### 3.2 Initial 10-Step Numerical Parity Across All 4 Shapes (Stock vs Extension)

| Comparison | Steps | `max_loss_abs_diff` | `max_pre_clip_grad_norm_diff` |
| --- | ---: | ---: | ---: |
| `B=64, D=512`: `stock_r1` vs `ctrl_isolated` | 10 | `2.00e-7` | `4.00e-6` |
| `B=64, D=512`: `stock_r1` vs `mps_r1` / `mps_r4` | 10 | `3.70e-6` | `1.37e-4` |
| `B=64, D=512`: `stock_r1` vs `mps_splitk_r1` | 10 | `4.00e-6` | `1.67e-4` |
| `B=32, D=512`: `stock_r1` vs `mps_r1` | 10 | `4.00e-7` | `5.70e-6` |
| `B=64, D=128`: `stock_r1` vs `mps_r1` / `mps_splitk_r1` | 10 | `3.00e-7` | `3.00e-7` |
| `B=8, D=128`: `stock_r1` vs `mps_r1` / `mps_splitk_r1` | 10 | `6.00e-7` | `2.00e-7` |

### 3.3 Quantitative Reconciliation, Variance Analysis, and Hygiene Findings

1. **Reconciliation Against T2's `86-95 ms/step` Projection (`B=64, D=512`):**
   - T2 measured 75 isolated linear GEMMs at `57.30 ms/step` (`fwd_Y = 18.59`, `bwd_dX = 19.05`, `bwd_dW = 19.66 ms`).
   - In integrated training (`r4 = 121.12 ms/step`, `phased = 124.94 ms/step`):
     - `forward = 35.75 ms` = `18.59 ms` linear MPS + `~17.2 ms` non-linear WGSL (4D attention `~5.5 ms`, embeddings, LayerNorm, GELU, bias add, softmax, cross-entropy, plus ~25 `wgpu`->Metal CB flushes at `~0.25 ms` each = `~6 ms`).
     - `backward = 78.55 ms` (or `85.44-88.72 ms` in `r1..r3`) = `38.71 ms` linear MPS + **`~39.8-50.0 ms` non-linear WGSL backward** (4D attention backward `~5.5+ ms`, 25x `linear_bias_backward` reductions, LayerNorm/GELU/softmax/CE backward, plus ~25 `wgpu`->Metal CB flushes = `~6 ms`).
     - `data_h2d + global_norm + adamw = 10.45 ms`.
   - Thus the `+26 to +35 ms/step` delta above T2's optimistic `~95 ms` floor decomposes cleanly into: (a) `~15-23 ms` of non-linear backward WGSL ops that were masked by stock WGSL's `334.8 ms` linear runtime, and (b) `~10-13 ms` of `wgpu`-to-Metal command-buffer boundary overhead (`50` flushes/step, independently corroborated by the `+13.9 ms/step` delta at `B=8, D=128`!).
2. **Bimodal `~8 ms` Backward Variance at `B=64, D=512`:**
   - Across all `B=64, D=512` `mps` runs, `forward` is rock-solid (`35.68-36.03 ms`, `<0.4 ms` spread), while `backward` clusters bimodally around `~77-79 ms` (`pilot = 76.46`, `diag = 78.25`, `r4 = 78.55 ms`, giving `118.4-121.1 ms/step`) or `~85-89 ms` (`r1 = 85.44`, `r2 = 87.83`, `r3 = 88.72`, `splitk_r1 = 86.94 ms`, giving `128.7-131.2 ms/step`). This is caused by CubeCL's per-process in-memory autotuner selecting different candidate kernels on the non-linear backward WGSL ops (4D attention backward or bias/LayerNorm reductions).
3. **T1 Hygiene (`--consume-grads --flush-step`) Remains Critical Under Option A:**
   - During diagnostics, running `B=64, D=512` `mps` *without* `--consume-grads --flush-step` regressed steady-state step time from `121-130 ms` to `167-170 ms` (`util = 49-50%`, `phased = 123.8 ms`), confirming T1's deterministic gradient removal and end-of-step flush remain mandatory on top of Option A.
4. **Why `interop.queue.submit([])` Was Retained:**
   - Ablating the post-GEMM `queue.submit([])` saved `0 ms` at `B=64, D=512` (`121.48 ms` vs `120.64 ms`) and did not flip the `B=8, D=128` crossover (`32.72 ms` vs `19.44 ms` stock). Retaining it unconditionally preserves 100% `wgpu` `write_buffer` and `Device::sync()` fence soundness even when a caller invokes `linear` directly without surrounding WGSL passes.

---

## 4. Remaining Bottlenecks (T5 Input) and Deferred Option B Follow-Up Plan

### 4.1 What Now Dominates the Step at `B=64, D=512` (`121-130 ms/step`)
- Linear GEMMs (`57.3 ms`) are now under half of the training step (`44-47%`, down from `92%` in stock WGSL!).
- The remaining **`~64-73 ms/step`** is:
  1. **`~34-44 ms` non-linear WGSL backward** (4D attention backward, 25x `linear_bias_backward` reductions over `8,192` rows, LayerNorm/GELU/softmax/CE backward) -> primary target for **T5** profiling/fusion.
  2. **`~11 ms` non-linear WGSL forward** (4D attention forward, LayerNorm, GELU, bias add, softmax, cross-entropy).
  3. **`~10-13 ms` `wgpu`->Metal CB flush & interop boundary overhead** (`50` flushes/step breaking `WgpuStream`'s 32-dispatch batching).
  4. **`~10.5 ms` `data_h2d` + `global_norm_readback` + `adamw`**.

### 4.2 Follow-Up Plan: Revisit and Tune Option B at a Later Date
- **Agreed decision:** Ship **Option A** (`wgpu` `fusion+autotune` + `BellowsLinearBackend` Metal/MPS interop) as our verified T3 milestone, and explicitly defer **Option B** (pure native `cubecl-metal` zero-copy integration) for a later tuning pass.
- **Why revisit Option B later:**
  - Option B eliminates the `wgpu` runtime layer and the `~10-13 ms/step` `wgpu`->Metal command-buffer boundary overhead (the exact cost that makes Option A lose on tiny `B=8, D=128` batches and caps `B=64, D=512` above `~120 ms/step`), and already showed faster `adamw` (`4.15 vs 6.07 ms`) and `global_norm_clip` (`3.10 vs 3.99 ms`) in T2 Phase 0.
- **Concrete engineering prerequisites to unlock Option B when revisited:**
  1. Replace `cubecl-metal`'s 4D causal attention matmuls (`d_head = 32 < plane_size = 64`, which regressed `7.4x` from `10.99` to `81.02 ms/step` in T2 Phase 0) with batched `MPSMatrixMultiplication` (`batchSize = B * n_heads`) or a wave64 flash-attention MSL kernel.
  2. Profile and fix `cubecl-metal`'s `plane_size = 64` non-GEMM backward reduction regression (`~+122 ms/step` in T2 Phase 0, likely inside `cubek-reduce` / MSL `simd_sum` assumptions when `plane_size = 64`).
  3. Gate or fix `cubek-matmul 0.3.1`'s hardcoded macOS `CubeDim(64, 8, 1) >= 512` panic so `--features metal` works cleanly with or without `autotune`.

---

## 5. Reproducibility and Raw Artifacts

Raw JSON outputs, checkpoints, and binaries live under git-ignored `runs/t3/`:
- Binaries:
  - `runs/t3/bins/bellows-train-wgpu-fus-auto-mps` (`--no-default-features --features fusion,autotune,mps-linear`)
  - `runs/t3/bins/bellows-train-wgpu-fus-auto-ctrl` (`--no-default-features --features fusion,autotune`)
- Correctness gates: `runs/t3/checks/{causality_mps.json, causality_mps_splitk.json, reference_mps.json, reference_mps_splitk.json, overfit_mps/overfit_one_batch.json, overfit_mps_splitk/overfit_one_batch.json, train_mps/run_summary.json, train_mps/restart_check.json, train_mps_splitk/run_summary.json, train_mps_splitk/restart_check.json}`.
- Paired A/B benchmarks (25 paired runs + 2 post-fix spot checks across 4 shapes): `runs/t3/ab/{b64_d512_*, b32_d512_*, b64_d128_*, b8_d128_*.json}`.

Example commands:
```sh
# Build Option A release binary
cargo build --release -p bellows-train --locked --offline \
  --no-default-features --features fusion,autotune,mps-linear

# Run headline B=64 D=512 benchmark (MPS ON vs stock OFF)
./target/release/bellows-train bench \
  --gpu-index 0 --batch-size 64 --d-model 512 --n-heads 16 --d-ff 2048 --n-layers 4 --seq-len 128 \
  --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-steps 12 \
  --consume-grads --flush-step --linear-backend mps \
  --out runs/t3/ab/b64_d512_mps.json

# Run GPU adversarial test suite (must run strictly sequentially on Vega II)
cargo test -p bellows-train --test mps_linear_tests --locked --offline \
  --no-default-features --features fusion,autotune,mps-linear -- --ignored --nocapture
```
