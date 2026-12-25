# Bellows T2 Report - Native Metal (`cubecl-metal`) Bring-Up and `gfx906` Forward/Backward GEMM Benchmark Matrix

## Executive Verdicts

1. **Phase 0 (T2a) - Patched `cubecl-metal 0.11.4` on Single-Die Vega II (`0x0000000100000c47`): CORRECTNESS PASS (4/4 Checks), END-TO-END TRAINING SLOWER THAN STOCK WGSL (`453.91 ms` vs `363.64 ms` at `B=64, D=512`).**
   - Applying the 3-fix local `cubecl-metal 0.11.4` patch (`patches/cubecl-metal-0.11.4/`, wired via `[patch.crates-io]` and activated only under opt-in `--features metal` via `cubecl/metal-native`) enabled native Metal execution on discrete AMD Radeon Pro Vega II Duo (`gfx906`, `IORegistryEntryID = 0x0000000100000c47`, `MetalDevice::DiscreteGpu(0)`):
     - Fix 1 (`runtime.rs`): Gated `register_wmma` behind `device.supportsFamily(MTLGPUFamily::Apple7)` (`cmma_count = 0` on Vega II; `MTLGPUFamily::Metal3` is supported natively on macOS 26.6.2).
     - Fix 2 (`runtime.rs` + `server.rs`): Probed live `pipeline.threadExecutionWidth()` (`plane_size_min = plane_size_max = 64`, `compilation_options.warp_size = 64`).
     - Fix 3 (`storage.rs` + `server.rs`): Allocated `MTLResourceOptions::StorageModePrivate` (32 GiB HBM2 VRAM) with `MTLBlitCommandEncoder` and a pooled `StorageModeShared` staging pool for `read()`/`write()` when `!device.hasUnifiedMemory()`.
   - **All four T0/T1 correctness gates PASSED on `metal,fusion,autotune` (`0x0000000100000c47`):**
     - Check 1 (Causality): `0.0` forward suffix/batch/head/backward leakage.
     - Check 2 (Flex vs Vega native Metal): bit-exact loss (`abs_diff = 0.0`), logits `max_abs = 2.38e-7`, worst grad `5.78e-6`, bit-exact isolated AdamW (`0.0`), 5-step `max_loss_diff = 1.43e-6`.
     - Check 3 (200-step single-batch overfit): `98.93%` reduction (`5.5165 -> 0.0591`).
     - Check 4 (1,000-step training + fresh-process step-500 restart): final validation **`3.272340 bpb`** (`2.268213 nats`, `ppl = 9.662`, matching T0/T1 to 6 decimal places), fresh-process replay `max_loss_abs_diff = 0.0` across all 10 replayed steps, `probe_logits = 2.86e-6`, `weights <= 1.37e-5`.
   - **Measured end-to-end training vs stock WGSL control (`B=64, T=128, D=512`, `12.94M` params, `650.69 GFLOP/step`):**
     - Isolated stock WGSL control (`--no-default-features --features fusion,autotune`, zero `cubecl-metal` linked): **`363.64 ms/step`** (`22,528 targets/s`, `1.789 TFLOP/s`, `+2,674.1 MB` HBM2 on `0xc47`, `+0.0 MB` on inactive dies) - matching T1 (`363.42 ms/step`, `1.790 TFLOP/s`) within `0.06%`.
     - Patched `cubecl-metal` (`--features metal,fusion,autotune`): **`453.91 ms/step`** (`18,048 targets/s`, `1.434 TFLOP/s`, `+2,730.5 MB` HBM2 on `0xc47`, `+0.0 MB` on inactive dies) - **`0.80x` (`+90.3 ms/step` slower)** even though `data_h2d` (`0.42 vs 0.55 ms`), `global_norm_clip` (`3.10 vs 4.19 ms`), `adamw` (`4.15 vs 6.35 ms`), AND every isolated linear GEMM (`233.58 vs 334.82 ms/step`, `1.43x` faster!) all sped up!
     - **Root causes isolated by reconciliation:**
       1. 4D causal attention matmuls (`[64, 16, 128, 32]`, `d_head = 32 < plane_size = 64`) collapsed `7.4x` on `cubecl-metal` (`10.99 ms/step -> 81.02 ms/step`, `+70.0 ms/step` regression, `0.22-0.24 TFLOP/s` on `QK^T`, `Attn*V`, `dQ`, `dAttn`).
       2. Non-GEMM backward ops (LayerNorm/softmax/bias-sum reductions on `plane_size = 64`) regressed by `~+120 ms/step` relative to `wgpu`.
       3. With `autotune = OFF` (`--features metal`), `cubek-matmul 0.3.1` panics at runtime (`Cube dim too big CubeDim(64, 8, 1)`) because `cubek-matmul/src/multi_level/components/global/shared.rs:14` hardcodes a macOS `cube_dim.num_elems() >= 512` rejection assuming Apple Silicon `plane_size = 32` (`8 * 32 = 256 < 512`, whereas `8 * 64 = 512`). Enabling `autotune` skips the rejected candidate cleanly.

2. **Phase 1 (T2b) - Standalone GEMM Benchmark Matrix (`bench-gemm`) on Single-Die Vega II (`0x0000000100000c47`): STRICT-FP32 `MPS_F32` (+ `MPS_F32_SWAP_T` ON `fc1_dw`) DELIVERS `10.91-10.93 TFLOP/s` (`5.84x-5.86x` FASTER THAN ACTUAL BURN WGSL LINEAR DISPATCH, PROJECTED `-277.5` TO `-277.7 ms/step`).**
   - Reconciling Burn's actual `CausalLm` dispatch uncovered a critical detail: at `B=64, T=128`, `burn-std`'s `MatmulTransformPolicy::BetterTiling` selects `MatmulTransformAction::Keep` (3D batched `[64, 128, K] @ [1, K, N]`) for `fwd_Y` and `bwd_dX`, and flattens `bwd_dW` to 2D `[K, 8192] @ [8192, N]`.
   - Accounting for actual 3D `fwd_Y` (`101.84 ms`) + 3D `bwd_dX` (`95.29 ms`) + 2D `bwd_dW` (`137.69 ms`) yields **`334.82 ms/step`** of linear GEMMs on stock Burn WGSL (`92.1%` of the `363.64 ms/step` training step; plus `10.99 ms/step` 4D attention matmuls = `345.81 ms/step` total matmuls, reconciling phased `forward + backward = 358.8 ms` to within `<4%`!). Naive 2D `[8192, K]` WGSL benchmarking alone takes `463.60 ms/step` and would have overstated savings by `+128.8 ms/step`.
   - **Key Discovery on `MPS_F32` `TN` Asymmetry (`p_fc1_dw`):** Direct `MPS_F32(X^T G)` on `p_fc1_dw` (`512x2048, K=8192`) ran at `3.796 ms` (`4.53 TFLOP/s`), whereas its transpose `p_fc2_dw` (`2048x512, K=8192`) ran at `1.571 ms` (`10.94 TFLOP/s`). Computing `C^T = MPS_F32(G^T X)` followed by our 20-line `transpose_f32_2d` (`mps_f32_swap_t`, `0.023 ms` transpose cost) dropped `p_fc1_dw` to **`1.568 ms` (`10.96 TFLOP/s`, `2.42x` faster than direct `mps_f32` and `1.19x` faster than custom Split-K `w64_f32_128x64_sk8` at `1.865 ms`)** with zero custom GEMM shaders!
   - **Decision-Rule Ranking (Strict FP32 Qualified Paths, `B=64, T=128, D=512`, `624.92 GFLOP/step`, 75 linear GEMM calls/step, vs actual Burn WGSL `334.82 ms/step`):**
     1. **Rank 1 - Full Hybrid Strict FP32 (`MPS_F32` + `MPS_F32_SWAP_T` on `fc1_dw` + `w64_f32_128x64_sk16` on `lm_dw`):** **`57.15 ms/step`** (`10.93 effective TFLOP/s`, `77.0%` of Vega II's `14.2 TFLOP/s` FP32 peak), **`-277.67 ms/step` projected savings (`5.86x` faster linear GEMMs)**, `vs_f64 rel_l2 <= 1.62e-6`, `vs_wgsl rel_l2 <= 1.88e-6`, 100% PASS on all FP64 central finite-difference checks (including full `K=8,192`), non-aligned tails (`1027x131x259`), padded strides (`+16`), and unscaled small gradients (`1.5e-4`).
     2. **Rank 2 (Recommended T3 Milestone 1) - Pure Apple `MPS_F32` + `MPS_F32_SWAP_T` (zero custom GEMM shaders, only 20-line `transpose_f32_2d`):** **`57.30 ms/step`** (`10.91 effective TFLOP/s`, `76.8%` of FP32 peak), **`-277.52 ms/step` projected savings (`5.84x` faster linear GEMMs)**, within **`0.15 ms/step` (`0.26%`)** of Rank 1 at `B=64, D=512`, 100% PASS on all numerical/tail/strided/FD checks.
     3. **Rank 3 - Direct Apple `MPS_F32` (no output transpose):** **`66.21 ms/step`** (`9.44 effective TFLOP/s`, **`-268.61 ms/step`**, `5.06x`), zero custom shaders at all, 100% PASS.
     4. **Rank 4 - Pure Hand-Tuned `gfx906` Wave64 Strict FP32 (`w64_f32_*` + Split-K):** **`85.25 ms/step`** (`7.33 effective TFLOP/s`), **`-249.57 ms/step` projected savings (`3.93x` faster)**. Still beats `MPS_F32`/`mps_f32_swap_t` on small-output tall-K `dW` shapes: **`1.52x`** on `p_lm_dw` (`0.285 vs 0.432 ms`), **`2.5-2.6x`** on `B=64, D=128` `dW` (`0.159-0.164 vs 0.402-0.411 ms`), and **`1.8-2.6x`** on `B=8, D=128` `dW`, while cutting `K=8,192` FP64 reduction drift `3.9x` via Split-K tree summation (`4.12e-7` vs `1.62e-6`).
     5. **Rank 5 - Patched `cubecl-metal` stock matmul (linear GEMMs only):** `233.58 ms/step` (`2.68 TFLOP/s`, `-101.24 ms/step` on linear GEMMs alone, **DISQUALIFIED as a standalone trainer replacement** because its 4D attention + backward reduction regressions cause a net **`+90.3 ms/step` end-to-end slowdown**).
   - **Reduced-Precision (F16-Staged) Paths - STRICTLY DOMINATED ON BOTH SPEED AND ACCURACY:**
     - Hand-tuned `w64_f16stg_pk_128x128` (`70.65 ms/step`, `8.85 TFLOP/s`), `bellows-llama` C7 `BK=64` (`183.24 ms/step`, `3.41 TFLOP/s`, includes `1.22-1.23 ms` transpose cost on `dW`), `bellows-llama` `NK=32` (`490+ ms/step`), and `MPS_F16_STAGED` (`206.09 ms/step`, `3.03 TFLOP/s`) are **ALL slower than strict-FP32 `MPS_F32` (`66.21 ms/step`) and `MPS_F32 + swap_t` (`57.30 ms/step`)**, exhibit `3.08e-4` to `9.12e-4` relative L2 error (`500x-1,500x` worse than strict FP32), and **FAIL central finite-difference gradient checks** (`dX_rel` up to `1.56e-2`, `dW_rel` up to `2.25e-2`).

3. **T3 Recommendation (Clear Go Decision):**
   - Implement a targeted Burn custom backend extension (`crates/bellows-metal` + `ModuleOps::{linear, linear_x_backward, linear_weight_backward}`) routing **strict FP32** `fwd_Y`, `bwd_dX`, and `bwd_dW` first to **Apple `MPS_F32` + `mps_f32_swap_t` (`transpose_f32_2d` when `layout == TN && M < N && N >= 1024`)** (`57.30 ms/step`, `99.7%` of Rank 1 gain with zero custom GEMM shaders), with optional Milestone 2 dispatch to `w64_f32_{128x64,64x64}_sk8/16` for small-output tall-K `dW` (`lm_dw` and `D=128` regimes).
   - Do **NOT** integrate `bellows-llama` F16-staged wave64 kernels into FP32 training, and do **NOT** switch the trainer wholesale to unextended `cubecl-metal`.
   - **Projected vs Measured Separation:** End-to-end training on `B=64, D=512` is **measured** at `363.64 ms/step` (stock WGSL), `453.91 ms/step` (patched `cubecl-metal` with `fusion+autotune`), and `480.49 ms/step` (patched `cubecl-metal` with `autotune` only). Replacing linear GEMMs (`334.82 -> 57.15-57.30 ms/step`) **projects** a `~86-95 ms/step` training step (`~3.8x-4.2x` wall-clock speedup, `~86k-95k targets/s`, `~6.8-7.6 TFLOP/s` end-to-end) subject to T3 integration overhead (buffer interoperability, fusion boundaries, and command-queue synchronization).

---

## 1. Hardware Identity, Feature Isolation, and Local `bellows-llama` Revision Audit

### 1.1 MacPro7,1 / Vega II Single-Die Hardware Mapping
- Host: Intel Mac Pro (`MacPro7,1`, Xeon W-3245), macOS `26.6.2`, 4x AMD Radeon Pro Vega II Duo (`amdgpu_gfx906`, 32 GiB HBM2 per die, `14.2 TFLOP/s` FP32 peak, `28.4 TFLOP/s` packed FP16 peak, `1,024 GB/s` HBM2 bandwidth, 64 KiB LDS/CU, `threadExecutionWidth = 64`).
- Empirical `MTLCopyAllDevices()` and `probe-device` enumeration verified before running any workload:
  - `MetalDevice::DiscreteGpu(0)` == `wgpu` `DiscreteGpu(0)` == **`0x0000000100000c47`** (headless compute die, `Metal3 = 1`, `Apple7 = 0`, `Mac2 = 1`, `hasUnifiedMemory = false`, `MPSSupportsMTLDevice = true`, `maxBufferLength = 3.50 GiB`, `recommendedMaxWorkingSetSize = 32.0 GiB`).
  - `MetalDevice::DiscreteGpu(1)` == `0x0000000100000c3e` (display-attached WindowServer die, untouched across all runs).
  - `MetalDevice::DiscreteGpu(2)` == `0x0000000100000c46`, `DiscreteGpu(3)` == `0x0000000100000c41` (untouched).
- Every GPU benchmark and correctness check ran strictly sequentially in isolated processes, with `bellows-hw` `ioreg` polling corroborating `+0.0 MB` VRAM delta and `0%` utilization on all three inactive dies.

### 1.2 Burn 0.22.1 Feature Wiring Note (`Device::metal` vs `cubecl/metal-native`)
- Auditing `burn-0.22.1`, `burn-dispatch-0.22.1`, `burn-tensor-0.22.1`, and `cubecl-0.11.4` revealed that Burn's built-in `burn/metal` feature enables `cubecl/metal -> cubecl/wgpu-msl` (`cubecl-wgpu` MSL), and `burn::tensor::Device::metal(...)` constructs `WgpuDevice::on(WgpuBackend::Metal)` rather than `cubecl-metal`.
- Native `cubecl-metal 0.11.4` is instead activated via `cubecl/metal-native` and constructed via `Device::new(CubeDevice::Metal(MetalDevice::DiscreteGpu(idx)))`.
- In `crates/bellows-train/Cargo.toml`, `--features metal` enables `["dep:burn-cubecl", "dep:cubecl", "cubecl/metal-native"]`, leaving `wgpu<wgsl>` completely untouched as the control arm even when `metal` is compiled in, and completely unlinked when `--features metal` is omitted.

### 1.3 Audit of Local `bellows-llama` Revision (`6edb92360`)
- Local `bellows-llama/` was imported from `malzzz/bellows-server` at commit `6edb92360` (superseding the reviewed `7d3f27c8c` with C1-C12, C7 `BK=64` XOR/L2 swizzle, and upstream U1-U4/U5a):
  - `kernel_mul_mm_f32_f32_w64` (`mul_mm_w64.metal:838`, `NK=32`): wave64, stages both `src0` and `src1` through `half` (`S0=half, S1=half`), requires K-contiguous inputs (`NT` layout; `NN` requires 1 transpose, `TN` requires 2 transposes), requires contiguous output `ldc == N`.
  - `kernel_mul_mm_f32_f32_bk64_w64` / `bk64m_w64` (`mul_mm_w64.metal:1208,1858-1871`, C7 `BK=64`): wave64, `64x64` / `128x64` tiles, XOR LDS swizzle, X-strip L2 swizzle, also stages both FP32 operands through `half` (`c7_f32_f8_to_h8`), requires `K % 64 == 0`, requires `NT` K-contiguous inputs and contiguous `ldc == N`.
  - `ggml_metal_op_out_prod` (`ggml-metal-ops.cpp:4518`, `mul_mm.metal:1622`):
    - `kernel_out_prod_small_f32` is strict FP32 with 4-way K-splitting, but only supports `min(M, N) <= 32` (LoRA ranks) - inapplicable to `D=128` or `D=512` linear layers.
    - Larger `out_prod` shapes dispatch `kernel_mul_mm_f32_f32_gb` (`mul_mm.metal:1280`), which uses `bfloat` staging on the 32-wide virtual simdgroup path without Split-K.
- **Audit conclusion:** `bellows-llama` contains no strict-FP32 wave64 GEMM for full transformer layers and no Split-K `dW` kernel for `K=8,192`. Both `NK=32` and C7 `BK=64` (with `acc_f32 = 1` and `acc_f32 = 0`, including timed `transpose_f32_2d` prep) were faithfully extracted into `crates/bellows-metal/src/kernels/bellows_llama_w64.metal` and benchmarked alongside newly written strict-FP32 and F16-staged wave64 MSL kernels (`gemm_w64.metal`).

---

## 2. Phase 0 (T2a): Patched `cubecl-metal` Correctness and End-to-End Training Results

### 2.1 Correctness Gate (`metal,fusion,autotune` on `DiscreteGpu(0)` = `0x0000000100000c47`)

| Gate | Result | Key Metrics (`metal,fusion,autotune`, `plane_size=64`, `cmma=0`, `StorageModePrivate` HBM2) |
| --- | --- | --- |
| Probe identity | **PASS** | `dispatch<autodiff<fusion<cubecl<metal>>>>`, `0x0000000100000c47`, `plane_size = 64..64`, `cmma_count = 0` |
| Check 1: Causality & alignment | **PASS** | `0.0` fwd suffix (`k in {1,8,15}`), `0.0` batch, `0.0` per-head (active flow `0.088-0.114`), `0.0` bwd leakage |
| Check 2: Flex vs Vega ref | **PASS** | loss `0.000e0`, logits `2.384e-7`, worst grad `5.782e-6`, isolated AdamW `0.000e0`, 5-step `max_loss_diff = 1.431e-6`, `global_w_rel_l2 = 9.692e-6` |
| Check 3: 200-step single-batch overfit | **PASS** | `5.516467 -> 0.059132` (`98.93%` reduction, target `>= 75%`, all finite) |
| Check 4: 1,000-step train + step-500 restart | **PASS** | Steady `27.06 ms/step` (`37,846 tok/s`, flat `26.64-27.85 ms` across blocks 1-18), final val **`3.272340 bpb`** (`2.268213 nats`, `ppl = 9.662`); fresh-process replay exact batch IDs, `max_loss_abs_diff = 0.0` (all 10 steps), `grad_norm = 1.19e-7`, `logits = 2.86e-6`, `w = 1.37e-5`, `m1 = 4.66e-9`, `m2 = 2.33e-10` |

### 2.2 Measured End-to-End Training Performance: Stock WGSL Control vs Patched `cubecl-metal`

All runs used T1's exact two-window protocol (`15` warmup, `>= 25` steady steps / `>= 6.0 s`, `2` phase-warmup + `12` phased steps, `--consume-grads --flush-step`) on `0x0000000100000c47` (`single_die_corroborated = true`, `+0.0 MB` on all three inactive dies):

| Shape | Arm | Steady `ms/step` | `targets/s` | Est. Matmul `TFLOP/s` | `data_h2d` | `forward` (med) | `backward` (med) | `norm_clip` (med) | `adamw` (med) | Util `mean / med / max` | VRAM `0xc47` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=64, D=512` | `wgpu` isolated (`fus+auto`, no `metal`) | **363.64** | **22,528** | **1.789** | 0.55 ms | **120.03 ms** | **238.74 ms** | 4.19 ms | 6.35 ms | `66.0 / 65 / 99%` | +2,674.1 MB |
| `B=64, D=512` | `wgpu` (`metal+fus+auto` bin) | **363.28** | **22,550** | **1.791** | 0.55 ms | **119.76 ms** | **238.17 ms** | 3.90 ms | 6.15 ms | `63.1 / 64 / 73%` | +2,673.9 MB |
| `B=64, D=512` | `metal` (`metal+fus+auto`) | 453.91 | 18,048 | 1.434 | **0.42 ms** | 126.38 ms | 323.20 ms | **3.10 ms** | **4.15 ms** | `80.5 / 81 / 91%` | +2,730.5 MB |
| `B=64, D=512` | `metal` (`metal+auto`, `fusion=OFF`) | 480.49 | 17,049 | 1.354 | **0.36 ms** | 132.45 ms | 338.38 ms | **2.78 ms** | 8.02 ms | `83.8 / 86 / 90%` | +2,663.9 MB |
| `B=32, D=512` | `metal` (`metal+fus+auto`) | 244.27 | 16,768 | 1.332 | 0.39 ms | 66.42 ms | 173.60 ms | 3.13 ms | 4.11 ms | `85.1 / 87 / 91%` | +1,546.7 MB |
| `B=64, D=128` | `metal` (`metal+fus+auto`) | 124.53 | 65,781 | 0.375 | 0.41 ms | 47.28 ms | 73.66 ms | 3.04 ms | 3.84 ms | `81.5 / 84 / 87%` | +609.8 MB |
| `B=8, D=128` | `metal` (`metal+fus+auto`) | 27.32 | 37,477 | 0.214 | 0.38 ms | 8.62 ms | 15.30 ms | 2.86 ms | 3.59 ms | `47.5 / 50 / 51%` | +121.3 MB |
| `B=64, D=512` | `metal` (`metal` only, `autotune=OFF`) | **PANIC** | - | - | - | - | - | - | - | - | - |

*Key Phase 0 observations:*
- Fix 3 HBM2 placement works as designed (`+2,730.5 MB` VRAM delta on `0xc47`, `+0.0 MB` on inactive dies), and native Metal sped up `data_h2d` (`1.31x`), `global_norm_clip` (`1.26-1.35x`), and `adamw` (`1.48-1.53x`).
- Comparing `metal,autotune` (`480.49 ms/step`, `fusion=OFF`) vs `metal,fusion,autotune` (`453.91 ms/step`, `fusion=ON`) confirms that `burn-fusion` helps native Metal (`-26.6 ms/step`, cutting `adamw` from `8.02` to `4.15 ms`), proving the `+122 ms` non-GEMM backward regression originates inside `cubecl-metal` / MSL on `plane_size = 64` rather than `burn-fusion`.
- Standalone `cubecl-metal` Fix 1/2/3 GPU tests (`crates/bellows-train/tests/metal_gpu_tests.rs`, 4/4 PASS on `0x0000000100000c47`) independently verified `StorageModePrivate` 0-byte, odd-byte `u8`, pitched 2D `u8` / 3D `f32`, chunked `>64 MiB` multi-descriptor readback, `memory_cleanup()` staging release, 50x 3-thread cross-stream producer/consumer/readback, 25x cross-thread dynamic indirect dispatch, oversized shared-memory `LaunchError::TooManyResources` reporting, and `expm1` extreme-input accuracy.
- However, `cubecl-metal` is `0.80x` slower end-to-end at `B=64, D=512` (`453.91 vs 363.64 ms`) and `0.41x` slower at `B=64, D=128` (`124.53 vs 50.65 ms` T1) despite showing higher `Device Utilization %` (`80.5%` vs `66.0%`), reaffirming T1's warning that utilization without TFLOP/s can mask slower kernels.
- Plain `--features metal` (`autotune=OFF`) panics inside `cubek-matmul 0.3.1` (`Cube dim too big CubeDim(64, 8, 1)`) due to `cubek-matmul`'s macOS `>= 512` threadgroup cap colliding with real `plane_size = 64`.

---

## 3. Phase 1 (T2b): Standalone GEMM Benchmark Matrix (`bench-gemm`, `0x0000000100000c47`)

### 3.1 Reconciling Burn's Actual `CausalLm` Matmul Dispatch (`B=64, T=128, D=512`)

Auditing `burn-backend/src/backend/ops/modules/linear.rs` and `burn-std/src/tensor/matmul.rs` showed that for `T=128` (a multiple of `ROW_TILE = 32`), `MatmulTransformPolicy::BetterTiling` selects `MatmulTransformAction::Keep`:
- `fwd_Y` and `bwd_dX` execute as **3D batched matmuls** `[64, 128, K] @ [1, K, N]` (NOT flattened 2D `[8192, K] @ [K, N]`).
- `bwd_dW` flattens to **2D** `[K, 8192] @ [8192, N]`.
- Causal self-attention executes **6 4D batched matmuls** per layer (`[64, 16, 128, 32]` / `[64, 16, 128, 128]`).

| Component (`B=64, T=128, D=512`) | Calls/step | GFLOP/step | Stock WGSL (`fus+auto`) | Patched `cubecl-metal` (`fus+auto`) | Delta (`metal - wgpu`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear `fwd_Y` (actual 3D `Keep`) | 25 | 208.31 | `101.84 ms` (`2.05 TF/s`) | **`69.51 ms`** (`3.00 TF/s`) | `-32.33 ms` |
| Linear `bwd_dX` (actual 3D `Keep`) | 25 | 208.31 | `95.29 ms` (`2.19 TF/s`) | **`87.95 ms`** (`2.37 TF/s`) | `-7.34 ms` |
| Linear `bwd_dW` (actual 2D flattened) | 25 | 208.31 | `137.69 ms` (`1.51 TF/s`) | **`76.12 ms`** (`2.74 TF/s`) | `-61.57 ms` |
| **Subtotal: Actual Linear GEMMs** | **75** | **624.92** | **`334.82 ms` (`1.87 TF/s`)** | **`233.58 ms` (`2.68 TF/s`)** | **`-101.24 ms`** |
| 4D Attention `fwd` (`QK^T`, `Attn*V`) | 8 | 8.59 | **`3.85 ms`** (`2.23 TF/s`) | `37.36 ms` (`0.23 TF/s`) | **`+33.51 ms` (9.7x slower)** |
| 4D Attention `bwd` (`dQ, dK, dA, dV`) | 16 | 17.18 | **`7.13 ms`** (`2.41 TF/s`) | `43.66 ms` (`0.39 TF/s`) | **`+36.53 ms` (6.1x slower)** |
| **Total Model Matmuls (reconciled)** | **99** | **650.69** | **`345.81 ms` (`1.88 TF/s`)** | **`314.60 ms` (`2.07 TF/s`)** | **`-31.21 ms`** |
| Measured End-to-End Phased `fwd + bwd` | - | - | `358.77 ms` (`120.0 + 238.7`) | `449.58 ms` (`126.4 + 323.2`) | `+90.81 ms` |
| Implied Non-Matmul Ops (`LN/GELU/softmax/CE`) | - | - | `~13.0 ms` | `~135.0 ms` | **`+122.0 ms`** |

*(For reference, naive flattened 2D `[8192, K]` timing on `wgpu` summed to `463.60 ms/step` vs actual 3D+2D `334.82 ms/step`. All T2 step-savings projections below use the reconciled actual `334.82 ms/step` baseline so savings are never overstated.)*

### 3.2 Primary `B=64, T=128, D=512` Per-Op Comparison (`ms/call`, Steady Batched, Single Die `0xc47`)

*(Native paths measure GPU hardware time `GPUEndTime - GPUStartTime` including all prep/transpose/cast/Split-K reduction dispatches in the same command buffer; Burn paths measure uninterrupted batched wall time between `device.sync()` barriers. `WGSL Actual` shows 3D `Keep` time for `fwd_Y`/`bwd_dX` and 2D time for `bwd_dW`; `WGSL 2D` is also shown in parentheses where different.)*

| Case (`M x N x K`, calls) | WGSL Actual (`2D`) | `cubecl-metal` Actual (`2D`) | `MPS_F32` (`swap_t` on `TN`) | Best `W64_F32` (Strict) | `Llama C7` (`F16`, +prep) | Best `W64_F16` (`F16`) | Best Strict Path & Speedup vs WGSL Actual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `p_fc1_fwd` (`8192x2048x512`, x4) | 7.454 (`12.67`) | 5.808 (`6.58`) | **1.376** (`12.48T`) | 2.500 (`6.87T`, `128x64`) | 3.923 (`0.02p`) | 1.965 | `mps_f32` **5.4x** (`-24.3 ms/step`) |
| `p_fc1_dx` (`8192x512x2048`, x4) | 8.591 (`13.40`) | 6.990 (`7.06`) | **1.864** (`9.22T`) | 2.834 (`6.06T`, `64x64`) | 4.304 (`0.00p`) | 2.264 | `mps_f32` **4.6x** (`-26.9 ms/step`) |
| `p_fc1_dw` (`512x2048x8192`, x4) | 9.357 | 3.254 | 3.796 (**1.568** `10.96T`) | 1.865 (`9.21T`, `128x64_sk8`) | 5.467 (`1.23p`) | 1.730 | `mps_f32_swap_t` **6.0x** (`-31.2 ms/step`) |
| `p_fc2_fwd` (`8192x512x2048`, x4) | 9.011 (`14.48`) | 5.138 (`5.31`) | **1.777** (`9.67T`) | 2.538 (`6.77T`, `64x64`) | 4.246 (`0.02p`) | 2.140 | `mps_f32` **5.1x** (`-28.9 ms/step`) |
| `p_fc2_dx` (`8192x2048x512`, x4) | 6.837 (`12.35`) | 6.841 (`7.91`) | **1.382** (`12.43T`) | 2.506 (`6.86T`, `128x64`) | 3.914 (`0.00p`) | 1.871 | `mps_f32` **4.9x** (`-21.8 ms/step`) |
| `p_fc2_dw` (`2048x512x8192`, x4) | 9.355 | 3.298 | **1.571** (`10.94T`) | 1.864 (`9.22T`, `128x64_sk8`) | 5.411 (`1.22p`) | 1.644 | `mps_f32` **6.0x** (`-31.1 ms/step`) |
| `p_qkvo_fwd` (`8192x512x512`, x16) | 2.160 (`3.55`) | 1.551 (`1.73`) | **0.355** (`12.10T`) | 0.603 (`7.12T`, `64x64`) | 1.081 (`0.01p`) | 0.521 | `mps_f32` **6.1x** (`-28.9 ms/step`) |
| `p_qkvo_dx` (`8192x512x512`, x16) | 2.041 (`3.37`) | 1.970 (`2.08`) | **0.366** (`11.73T`) | 0.642 (`6.69T`, `64x64`) | 1.067 (`0.00p`) | 0.516 | `mps_f32` **5.6x** (`-26.8 ms/step`) |
| `p_qkvo_dw` (`512x512x8192`, x16) | 3.700 | 2.936 | **0.417** (`10.29T`) | 0.500 (`8.60T`, `128x64_sk16`) | 2.282 (`0.22p`) | 0.429 | `mps_f32` **8.9x** (`-52.5 ms/step`) |
| `p_lm_fwd` (`8192x256x512`, x1) | 1.427 (`1.83`) | 0.906 (`1.08`) | **0.292** (`7.35T`) | 0.323 (`6.64T`, `64x64`) | 0.614 (`0.01p`) | 0.268 | `mps_f32` **4.9x** (`-1.1 ms/step`) |
| `p_lm_dx` (`8192x512x256`, x1) | 0.914 (`1.68`) | 1.099 (`1.23`) | **0.210** (`10.21T`) | 0.309 (`6.95T`, `64x64`) | 0.543 (`0.00p`) | 0.253 | `mps_f32` **4.4x** (`-0.7 ms/step`) |
| `p_lm_dw` (`512x256x8192`, x1) | 3.650 | 2.943 | 0.432 (0.501) | **0.285** (`7.53T`, `128x64_sk16`) | 2.121 (`0.15p`) | 0.229 | `w64_f32_128x64_sk16` **12.8x** (`-3.4 ms/step`) |

### 3.3 Ranked Step-Budget Savings (`B=64, T=128, D=512`, 75 Linear GEMM Calls, `624.92 GFLOP/step`)

Baseline = actual stock Burn WGSL (`fusion+autotune`) linear GEMM cost **`334.82 ms/step`** (`101.84 ms fwd + 95.29 ms dX + 137.69 ms dW`):

| Rank | Path | Precision Class | Qualified (FP64 + WGSL + FD + Edges) | `fwd_Y` | `bwd_dX` | `bwd_dW` | Total Linear `ms/step` | Effective `TFLOP/s` | Projected Saved vs WGSL Actual |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **Hybrid Strict FP32 (`MPS_F32` + `MPS_F32_SWAP_T` + `W64_F32` Split-K on `lm_dw`)** | `strict_fp32` | **YES** | 18.59 ms | 19.05 ms | **19.52 ms** | **57.15 ms** | **10.93** (`77.0%` peak) | **`-277.67 ms/step` (`5.86x`)** |
| **2** | **Pure Apple `MPS_F32` + `MPS_F32_SWAP_T` (zero custom GEMM shaders)** | `strict_fp32` | **YES** | 18.59 ms | 19.05 ms | 19.66 ms | **57.30 ms** | **10.91** (`76.8%` peak) | **`-277.52 ms/step` (`5.84x`)** |
| **3** | **Direct Apple `MPS_F32` (no output transpose)** | `strict_fp32` | **YES** | 18.59 ms | 19.05 ms | 28.58 ms | **66.21 ms** | **9.44** (`66.5%` peak) | **`-268.61 ms/step` (`5.06x`)** |
| **4** | **Pure Hand-Tuned `W64_F32` (+ Split-K)** | `strict_fp32` | **YES** | 30.12 ms | 31.94 ms | 23.19 ms | **85.25 ms** | **7.33** (`51.6%` peak) | **`-249.57 ms/step` (`3.93x`)** |
| 5 | Patched `cubecl-metal` (linear GEMMs only) | `strict_fp32` | Linear only (fails e2e) | 69.51 ms | 87.95 ms | 76.12 ms | 233.58 ms | 2.68 | `-101.24 ms` (net **`+90.3 ms` slower e2e**) |
| - | Control: Stock Burn WGSL (`fus+auto`, actual 3D+2D) | `strict_fp32` | Baseline | 101.84 ms | 95.29 ms | 137.69 ms | 334.82 ms | 1.87 | `0.00 ms` (`1.00x`) |
| DQ | Hand-Tuned `W64_F16STG_PK` (+ Split-K) | `f16_staged` | **NO** (fails strict FP32 & FD) | 25.02 ms | 25.04 ms | 20.59 ms | 70.65 ms | 8.85 | Slower than Ranks 1-3 |
| DQ | `bellows-llama` C7 `BK=64` (`acc_f32`, +transpose) | `f16_staged` | **NO** (fails FP32, tails, strides) | 50.59 ms | 50.50 ms | 82.15 ms | 183.24 ms | 3.41 | `3.21x` slower than Rank 1 |
| DQ | Apple `MPS_F16_STAGED` (+F32->F16 cast) | `f16_staged` | **NO** (fails FP32 & strides) | 36.34 ms | 106.32 ms | 63.42 ms | 206.09 ms | 3.03 | `3.61x` slower than Rank 1 |

*Why Rank 2 (`MPS_F32 + MPS_F32_SWAP_T`) is the clean T3 Milestone 1 target:* Computing `C^T = MPS_F32(G^T X)` plus our 20-line `transpose_f32_2d` (`0.023 ms`) completely eliminates Apple `MPS_F32`'s `M < N` `TN` asymmetry on `p_fc1_dw` (`3.796 ms -> 1.568 ms`, `2.42x` faster than direct `MPS_F32`, `1.19x` faster than `w64_f32_128x64_sk8` at `1.865 ms`), capturing **`99.7%` of Rank 1's speedup (`57.30` vs `57.15 ms/step`) with zero custom GEMM shaders**.

### 3.4 Split-K Scaling for `K=8,192` Weight Gradients (`dW = X^T G`, Strict FP32)

| Case (`M x N`, `K=8192`) | `w64_f32_128x64` (`sk=1`) | `sk=4` | `sk=8` | `sk=16` | `MPS_F32` | `MPS_F32_SWAP_T` | Split-K Speedup (`sk=1 -> best`) | `f64_rel_l2` (`sk=1 -> sk=16`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p_fc1_dw` (`512x2048`) | 2.406 ms (`7.14T`) | 1.902 ms | 1.865 ms (`9.21T`) | 1.892 ms | 3.796 ms | **1.568 ms (`10.96T`)** | `1.29x` (`swap_t` wins `1.19x`) | `1.62e-6 -> 4.13e-7` (`3.9x` lower) |
| `p_fc2_dw` (`2048x512`) | 2.404 ms (`7.15T`) | 1.903 ms | 1.864 ms (`9.22T`) | 1.892 ms | **1.571 ms (`10.94T`)** | 3.723 ms | `1.29x` | `1.62e-6 -> 4.12e-7` (`3.9x` lower) |
| `p_qkvo_dw` (`512x512`) | 1.790 ms (`2.40T`) | 0.614 ms | 0.541 ms | 0.500 ms (`8.60T`) | **0.417 ms (`10.29T`)** | 0.508 ms | **`3.58x`** | `1.62e-6 -> 4.12e-7` (`3.9x` lower) |
| `p_lm_dw` (`512x256`) | 1.757 ms (`1.22T`) | 0.472 ms | 0.303 ms | **0.285 ms (`7.53T`)** | 0.432 ms | 0.501 ms | **`6.16x`** (`1.52x` vs MPS) | `1.63e-6 -> 4.13e-7` (`3.9x` lower) |

Split-K simultaneously solves CU under-occupancy on small-output `dW` tiles (`6.16x` speedup on `p_lm_dw`, `3.58x` on `p_qkvo_dw`, `2.5-2.6x` faster than `MPS_F32` on `B=64, D=128` `dW`) AND cuts FP32 summation drift by `3.9x` across the 8,192-position reduction.

### 3.5 Small `D=128` Controls (`B=8` and `B=64`)

- **`B=8, T=128, D=128` (`M=1,024`, 75 linear GEMMs/step):**
  - Stock Burn WGSL (2D): `10.75 ms/step`
  - Patched `cubecl-metal` (2D): `12.49 ms/step`
  - `MPS_F32` (and `MPS_F32 + swap_t`): `2.56 ms/step` (`4.2x` faster)
  - Hand-tuned `W64_F32` (+ Split-K): `2.23 ms/step` (`4.8x` faster - beats `MPS_F32` on all four `dW` shapes: `fc1_dw` `0.033 vs 0.067 ms`, `fc2_dw` `0.037 vs 0.066 ms`, `qkvo_dw` `0.023 vs 0.054 ms`, `lm_dw` `0.026 vs 0.067 ms`)
  - Hybrid Strict FP32: **`1.67 ms/step`** (`6.4x` faster than WGSL)
- **`B=64, T=128, D=128` (`M=8,192`, MLP `fc1`/`fc2` `dW` with `K=8,192`):**
  - `c64_fc1_dw`: WGSL `3.633 ms` | `cubecl-metal` `2.937 ms` | `MPS_F32` `0.422 ms` (`swap_t` `0.411 ms`) | **`w64_f32_64x64_sk8` `0.159 ms`** (`22.8x` vs WGSL, `2.58x` vs MPS)
  - `c64_fc2_dw`: WGSL `3.627 ms` | `cubecl-metal` `2.964 ms` | `MPS_F32` `0.402 ms` | **`w64_f32_128x128_sk16` `0.164 ms`** (`22.1x` vs WGSL, `2.45x` vs MPS)

---

## 4. Numerical Verification, Finite-Difference Checks, and Edge-Case Failures

### 4.1 Worst-Case Accuracy Across All 37 Cases (FP64 CPU Reference + Direct Elementwise `vs_wgsl`)

| Variant | Precision Class | Worst `vs_f64 rel_l2` | Worst `vs_wgsl rel_l2` | Worst `vs_wgsl max_abs` | Non-Aligned Tails (`1027x131x259`) | Padded Strides (`+16`) | Unscaled `1.5e-4` Grad `dW` (`f64_rel`) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| Stock Burn WGSL (`fus+auto`) | `strict_fp32` | `1.63e-6` | `0.00e0` | `0.00e0` | PASS | PASS | `1.62e-6` |
| Patched `cubecl-metal` (`fus+auto`) | `strict_fp32` | `1.63e-6` | `<= 1.6e-6` | `<= 2.9e-5` | PASS | PASS | `1.62e-6` |
| `mps_f32` | `strict_fp32` | `1.62e-6` | `1.88e-6` | `3.19e-5` | PASS (`1.53e-7..5.75e-7`) | PASS (`2.11e-7..5.74e-7`) | `1.14e-6` |
| `mps_f32_swap_t` (`TN` cases) | `strict_fp32` | `1.62e-6` | `1.88e-6` | `3.48e-5` | PASS (`2.23e-7`) | PASS (`5.74e-7`) | `1.62e-6` |
| `w64_f32_{128x128,128x64,64x64}` (`sk=1`) | `strict_fp32` | `1.63e-6` | **`5.85e-7`** (`0.00e0` strided) | `2.50e-6` | PASS (`2.05e-7..5.71e-7`) | PASS (`0.00e0` vs WGSL) | `1.62e-6` |
| `w64_f32_*_sk{4,8,16,32}` | `strict_fp32` | **`3.05e-7..8.12e-7`** | `1.66e-6..1.70e-6` | `3.19e-5` | PASS (`2.23e-7`) | PASS (`2.11e-7`) | **`3.05e-7..8.11e-7`** |
| `mps_f16_staged` | `f16_staged` | `3.55e-4` | `3.55e-4` | `2.28e-3` | Degraded (`2.86e-4..3.12e-4`) | UNSUPPORTED | `3.55e-4` (`311x` worse) |
| `llama_w64_c7_bk64_acc_f32` | `f16_staged` | `3.08e-4` | `3.08e-4` | `2.41e-3` | **UNSUPPORTED (`K%64!=0`)** | **UNSUPPORTED (`ldc!=N`)** | `3.08e-4` |
| `llama_w64_c7_bk64_acc_f16` | `f16_staged` | `7.05e-4` | `7.05e-4` | `5.10e-3` | **UNSUPPORTED (`K%64!=0`)** | **UNSUPPORTED (`ldc!=N`)** | `7.05e-4` |
| `w64_f16stg_pk_128x128` | `f16_staged` | `9.12e-4` | `9.12e-4` | `6.82e-3` | Degraded (`8.80e-4..8.92e-4`) | Degraded (`8.87e-4..8.93e-4`) | `9.12e-4` (`1,586x` worse) |

In addition to the 37 matrix cases, `crates/bellows-metal/tests/metal_tests.rs` (`gpu_strict_fp32_edge_cases_and_splitk_on_vega`) verified 75 adversarial strict-FP32 GPU GEMMs (`1x1x1`, `3x5x7`, `K < split_k`, unaligned non-multiple-of-4 `lda/ldb/ldc` with sentinel-filled inputs and verified untouched `C` padding columns across `NN`/`NT`/`TN` and `MpsF32`, `MpsF32SwapT`, `W64F32_{128x128,128x64,64x64}`), all passing at `rel_l2 <= 1e-5` vs FP64.

### 4.2 Central FP64 Finite-Difference Gradient Verification (`L = <G, X W>`, `eps = 1e-3`)

| Shape (`M x K x N`) | `burn_wgpu` | `burn_metal` | `mps_f32` | `mps_f32_swap_t` | `w64_f32_128x128_sk8` | `w64_f32_64x64_sk16` | `w64_f16stg_pk_sk8` (`F16`) | `llama_w64_nk32_f16` (`F16`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c8_fc1` (`1024x128x512`) | dX `2.01e-6`, dW `3.60e-5` (PASS) | dX `1.51e-6`, dW `3.43e-6` (PASS) | dX `7.49e-7`, dW `2.88e-5` (PASS) | dX `7.49e-7`, dW `1.49e-5` (PASS) | dX `2.01e-6`, dW `2.62e-6` (PASS) | dX `2.01e-6`, dW `8.31e-6` (PASS) | dX `1.56e-2` (**FAIL**), dW `2.25e-2` (**FAIL**) | dX `2.78e-3`, dW `1.57e-2` (**FAIL**) |
| `e_tail` (`1027x131x259`) | dX `5.56e-7`, dW `2.92e-7` (PASS) | dX `4.70e-7`, dW `3.75e-7` (PASS) | dX `3.79e-7`, dW `6.37e-7` (PASS) | dX `3.79e-7`, dW `2.93e-7` (PASS) | dX `4.70e-7`, dW `3.26e-7` (PASS) | dX `4.70e-7`, dW `3.17e-7` (PASS) | dX `9.59e-4`, dW `1.02e-3` | dX `1.40e-3`, dW `5.92e-4` |
| `p_lm` (`8192x512x256`) | dX `6.46e-7`, dW `1.65e-6` (PASS) | dX `6.46e-7`, dW `1.65e-6` (PASS) | dX `9.73e-7`, dW `4.25e-6` (PASS) | dX `9.73e-7`, dW `5.83e-6` (PASS) | dX `6.46e-7`, dW `1.89e-6` (PASS) | dX `6.46e-7`, dW `1.41e-6` (PASS) | dX `6.37e-3` (**FAIL**), dW `1.60e-3` | dX `2.37e-3`, dW `1.25e-3` |
| `p_fc1` (`8192x512x2048`) | dX `1.81e-6`, dW `4.71e-6` (PASS) | dX `1.81e-6`, dW `4.71e-6` (PASS) | dX `2.09e-6`, dW `5.74e-5` (PASS) | dX `2.09e-6`, dW `2.82e-5` (PASS) | dX `1.81e-6`, dW `3.43e-6` (PASS) | dX `1.81e-6`, dW `1.64e-6` (PASS) | dX `7.58e-3` (**FAIL**), dW `1.45e-2` (**FAIL**) | dX `3.92e-3`, dW `2.02e-2` (**FAIL**) |

Every strict-FP32 path passed 100% of finite-difference checks well under `1e-4` relative error, with Split-K `w64_f32` achieving `1.4e-6` to `3.4e-6` on full `K=8,192` `dW` reductions (`17x-35x` tighter than `MPS_F32`'s `5.74e-5`!). Both F16-staged paths failed finite-difference verification (`1.45%-2.25%` gradient error).

---

## 5. Reproducibility Commands and Raw Run Artifacts

Raw JSON/CSV outputs and compiled release binaries are stored under git-ignored `runs/t2/`:
- Phase 0 probes, checks 1-4, and training benchmarks: `runs/t2/phase0/{probe_*,causality_*,reference_check_*,overfit_*,train_metal_fus_auto/*,bench_*.json}`
- Phase 1 GEMM benchmark matrices: `runs/t2/{burn_gemm_wgpu_fus_auto.json,burn_gemm_metal_fus_auto.json,burn_gemm_reconcile_wgpu.json,burn_gemm_reconcile_metal.json,native_gemm_bench.json,native_gemm_bench.csv}`

```sh
# Workspace formatting, clippy, and CPU test verification across all 6 feature arms
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo clippy -p bellows-train --all-targets --locked --offline --no-default-features --features fusion -- -D warnings
cargo clippy -p bellows-train --all-targets --locked --offline --no-default-features --features autotune -- -D warnings
cargo clippy -p bellows-train --all-targets --locked --offline --no-default-features --features fusion,autotune -- -D warnings
cargo clippy -p bellows-train --all-targets --locked --offline --no-default-features --features metal -- -D warnings
cargo clippy -p bellows-train --all-targets --locked --offline --no-default-features --features metal,fusion,autotune -- -D warnings
cargo test --workspace --locked --offline
cargo test -p bellows-train --locked --offline --no-default-features --features metal,fusion,autotune

# Phase 0: checks 1-4 + B=64, D=512 comparison (strictly sequential on 0x0000000100000c47)
./runs/t2/bins/bellows-train-metal-fus-auto check-causality --backend metal --gpu-index 0 --out runs/t2/phase0/causality_metal_fus_auto.json
./runs/t2/bins/bellows-train-metal-fus-auto check-reference --backend metal --gpu-index 0 --out runs/t2/phase0/reference_check_metal_fus_auto.json
./runs/t2/bins/bellows-train-metal-fus-auto check-overfit --backend metal --gpu-index 0 --steps 200 --out-dir runs/t2/phase0/overfit_metal_fus_auto
./runs/t2/bins/bellows-train-metal-fus-auto train --backend metal --gpu-index 0 --steps 1000 --eval-interval 100 --out-dir runs/t2/phase0/train_metal_fus_auto
./runs/t2/bins/bellows-train-metal-fus-auto verify-restart --backend metal --gpu-index 0 --out-dir runs/t2/phase0/train_metal_fus_auto
./runs/t2/bins/bellows-train-wgpu-fus-auto bench --backend wgpu --gpu-index 0 --batch-size 64 --d-model 512 --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-warmup-steps 2 --phase-steps 12 --consume-grads --flush-step --out runs/t2/phase0/bench_wgpu_isolated_fus_auto_B64_D512.json
./runs/t2/bins/bellows-train-metal-fus-auto bench --backend metal --gpu-index 0 --batch-size 64 --d-model 512 --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-warmup-steps 2 --phase-steps 12 --consume-grads --flush-step --out runs/t2/phase0/bench_metal_fus_auto_B64_D512.json

# Phase 1: full GEMM benchmark matrix + 3D/4D reconciliation (strictly sequential on 0x0000000100000c47)
./runs/t2/bins/bellows-train-metal-fus-auto bench-gemm --backend wgpu --gpu-index 0 --warmup-iters 5 --bench-iters 20 --dump-dir runs/t2/wgsl_outputs --out runs/t2/burn_gemm_wgpu_fus_auto.json
./runs/t2/bins/bellows-train-metal-fus-auto bench-gemm --backend metal --gpu-index 0 --warmup-iters 5 --bench-iters 20 --out runs/t2/burn_gemm_metal_fus_auto.json
./runs/t2/bins/bench-gemm-native --registry-id 0x0000000100000c47 --warmup-iters 5 --bench-iters 20 --wgsl-dir runs/t2/wgsl_outputs --out runs/t2/native_gemm_bench.json --csv runs/t2/native_gemm_bench.csv
```

---

## 6. Next Steps for Phase 2 (T3 Integration)

1. **Recommended T3 Integration Path (`wgpu` + Raw Metal Buffer Interop vs `cubecl-metal`):**
   - **Milestone 1 (Lowest Risk, `99.7%` of Peak Gain, Zero Custom GEMM Shaders):** Implement a Burn backend extension over `ModuleOps::{linear, linear_x_backward, linear_weight_backward}` dispatching strict-FP32 `MPSMatrixMultiplication` + 20-line `transpose_f32_2d` (`mps_f32_swap_t` when `layout == TN && M < N && N >= 1024`), achieving `57.30 ms/step` (`10.91 TFLOP/s`) on `B=64, D=512` linear GEMMs.
   - **Milestone 2 (Optional Small-Output `dW` Boost):** Add `w64_f32_{128x64,64x64}_sk8/16` dispatch for small-output tall-K `dW` (`lm_dw`, `D=128` regimes), gaining `-0.15 ms/step` at `B=64, D=512` and `2.2x-2.6x` on `D=128` `dW`.
   - **Runtime Host Choice:**
     - **Option A (Lowest Risk, Fast End-to-End):** Keep Burn's fast `wgpu` (`fusion+autotune`) runtime for non-GEMM ops and 4D attention (`~28 ms/step` total for non-linear ops + attention + norm + AdamW!), and dispatch `MPS_F32` / `transpose_f32_2d` directly via `wgpu`'s `as_hal::<wgpu_hal::api::Metal>()` raw `id<MTLBuffer>` handles.
     - **Option B (Cleanest Native Metal Zero-Copy Path):** Build the extension directly on patched `cubecl-metal` (where `MetalBufferHandle` is already a raw `id<MTLBuffer>` on `MetalStream.queue` with zero HAL indirection), **paired with**:
       1. Routing 4D batched attention matmuls (`[B*H, T, dh]`) to `MPSMatrixMultiplication` batched / `bellows-metal` (`81.02 ms -> ~3-5 ms`, saving `~76 ms/step`), and
       2. Diagnosing/fixing `cubecl-metal`'s `~122 ms` non-GEMM backward reduction regression (confirmed inside `cubecl-metal` / MSL on `plane_size = 64`, not `burn-fusion`).
2. **Scope Boundaries Remaining Open:**
   - All T2 native GEMM timings are isolated microbenchmarks; real T3 end-to-end training gains must be measured after integrating Burn tensor buffer ownership, command-buffer flushing, and fusion stream boundaries.
   - Multi-die (4x Vega II Duo) scaling and true mixed-precision (BF16/FP16 with dynamic loss scaling) remain deferred until single-die strict-FP32 T3 integration is verified through Checks 1-4.
