> Provenance: Migrated from the standalone `/Users/malzzz/bellows-train-t0` prototype run. Raw checkpoints and sweep JSON/CSV artifacts remain archived outside Git.

# Bellows T1 Report  -  Burn `fusion`, `autotune`, Workload Scaling, and Per-Phase Timing on Single-Die Vega II

## Executive Verdicts

1. **Correctness across all four 2x2 feature arms (`OFF`, `AUTO`, `FUS`, `FUS_AUTO`) on `DiscreteGpu(0)`: PASS (4/4 T0 Checks on EVERY arm + 9-Shape Parity).**
   - Stock Burn `0.22.1` + CubeCL `0.11.4` + wgpu `30.0.2` (stock WGSL path, native MSL OFF, zero Burn patches) passed **all four T0 correctness gates** on `DiscreteGpu(0)` (`AMD Radeon Pro Vega II Duo`, `IORegistryEntryID = 0x0000000100000c47`) for every arm (`autotune_only`, `fusion`, and `fusion+autotune`):
     1. **Check 1 (Causality & alignment)**: `0.0` forward suffix leakage (`k in {1, 8, 15}`), `0.0` batch cross-talk, `0.0` per-head leakage across all 4 heads (with active past-to-future flow `0.088-0.114`), and `0.0` backward gradient leakage into future `pos_emb`/`tok_emb` entries across all arms.
     2. **Check 2 (Flex vs Vega reference)**: All arms passed with logits `max_abs <= 2.98e-7`, loss `<= 9.54e-7`, worst grad `<= 6.02e-6`, isolated identical-grad AdamW `3.73e-9`, the exact same 2 step-1 near-zero-gradient elements matching exact FP64 analytical AdamW within `<= 5.87e-10` residual, and 5-step trajectory `max_loss_diff = 1.431e-6`, `global_w_rel_l2 <= 9.83e-6`.
     3. **Check 3 (200-step single-batch overfit)**: `98.89%` (`autotune_only`), `98.94%` (`fusion`), and `98.92%` (`fusion+autotune`) cross-entropy reduction (`5.5165 -> ~0.059`, target `>= 75%`).
     4. **Check 4 (1,000-step baseline + fresh-process step-500 restart & 10-step replay)**: All three new arms (`autotune_only`, `fusion` with hygiene, `fusion+autotune` with hygiene) passed fresh-process restart with exact batch ID match, `max_loss_abs_diff = 2.38e-7` (1 FP32 ULP), `probe_logits <= 3.34e-6`, `weights <= 1.69e-5`, `AdamW m1 <= 7.45e-9`, `m2 = 2.33e-10`, and final validation cross-entropy matching T0 to **6 decimal places (`3.272340 bpb`, `2.268213-2.268214 nats`, `ppl = 9.662`)**.
   - Across all 9 `(B, d_model)` sweep configurations (`B in {8, 32, 64} x d_model in {128, 256, 512}`), 10-step loss/grad-norm parity vs `fusion=OFF` remained within `<= 7.0e-7` (`fusion`) and `<= 4.3e-6` (`autotune_only` and `fusion+autotune`), all values finite, and single-die residency on `0x0000000100000c47` corroborated on **45/45** benchmark cells (`+0.0 MB` VRAM delta on all three inactive dies).

2. **Target Saturation Question (`>80%` single Vega II die on stock Burn+WGSL): NO (sustained).**
   - **No arm across all 45 benchmark cells sustained `>80%` mean or median `Device Utilization %`**, even at `B = 64, d_model = 512` (`12,938,496` params, `650.69 GFLOP/step`, `+2.67 GB` VRAM  -  `111x` more matmul compute per step than T0).
   - **Two `burn-fusion 0.22.1` operational hazards discovered & eliminated (zero Burn patches):**
     1. *`&Gradients` `HashMap::drop` cache-thrash*: Naive `fusion=ON` on the unmodified T0 loop regressed `0.44x-0.92x` (`85.93 ms` vs `38.09 ms` at `B=8, d=128`) with linear O(step) drift (`77.18 -> 95.44 ms/step` over 1,000 steps) because `Gradients::drop` emitted 70 `OperationIr::Drop` ops in randomized SipHash order into the open AdamW stream. Consuming gradients in deterministic order (`p.grad_remove(&mut grads)`) and/or issuing a non-blocking `device.flush()` completely eliminated the thrash and drift (**`29.44 ms/step` flat across 1,000 steps**  -  `1.32x` faster than T0).
     2. *`if clip_scale < 1.0` mid-run JIT graph split*: Branching on `clip_scale < 1.0` generated two distinct 70-tensor AdamW fusion graphs (clipped vs unclipped), triggering a one-time `~600-800 ms` GPU stall the first time clipping disengaged mid-run. Applying `g = g.mul_scalar(clip_scale)` unconditionally when `fusion` is enabled (bit-exact in IEEE-754 FP32 for `clip_scale = 1.0` and fused directly into AdamW with zero extra launches) eliminated the stall completely.
   - **Clean 2x2 Factorial Attribution (`fusion in {OFF, ON} x autotune in {OFF, ON}`):**
     - `fusion` alone (`FUS_HYG`, `autotune=OFF`) sped up **every single shape (`1.06x-1.30x`)**  -  halving `AdamW` (`12.7 -> 6.1 ms`) and cutting `~25 ms` of elementwise/LN/softmax/GELU overhead at `B=64, D=512` (`525.13 ms` vs `555.15 ms`, `1.239 TFLOP/s`).
     - `autotune` alone (`AUTO`, `fusion=OFF`) delivered the lion's share of compute speedup (`1.28x-3.27x`), fixing the un-autotuned backward kernel regression (`11.0x -> 2.49x` `bwd/fwd` at `B=64, D=128`: `205.05 -> 62.73 ms`; `555.15 -> 393.95 ms`, `1.652 TFLOP/s` at `B=64, D=512`).
     - Combining both (`FUS_AUTO`, still 100% stock Burn+WGSL, native MSL OFF) stacked **almost perfectly additively** across every shape: **`19.19 ms/step`** (`1.99x`, `53.4k targets/s`, `19.36 ms/step` over 1,000 steps) at T0 baseline `B=8, D=128`; **`50.65 ms/step`** (`4.05x`, `161.7k targets/s`) at `B=64, D=128`; and **`363.42 ms/step`** (`1.53x`, `22.5k targets/s`, **`1.790 TFLOP/s`**) at `B=64, D=512` (`-161.2 ms` from `autotune` + `-30.0 ms` from `fusion` ~ `-191.7 ms` total).
   - **Why `>80%` saturation is not reached**: At `B=64, D=512` (`FUS_AUTO`), `AdamW` (`6.35 ms`, `1.7%`) and `global_norm_clip` (`4.12 ms`, `1.1%`) are already `<3%` of step time while `forward` (`120.53 ms`, `32.6%`) + `backward` (`239.05 ms`, `64.6%`) dominate **`97.1%`** of step time (`bwd/fwd = 1.98x`). Yet sustained `Device Utilization %` plateaus at **`65.8%` mean / `66.0%` median (`p90 = 76%`, `max = 92%`)** (peaking at `75.4%` mean / `75.0%` median on `AUTO` at `D=512, B=32` and `73.8% / 75.0%` on `FUS_AUTO` at `D=256, B=64`) and achieved matmul throughput tops out at **`1.790 TFLOP/s` (`~12.6%` of Vega II's `~14.2 TFLOP/s` theoretical FP32 peak)**.
   - **Strategic conclusion**: Dispatch/optimizer overhead is solved (`<3%` at scale), and stock Burn+WGSL+`fusion`+`autotune` hits a compute-efficiency ceiling (`~1.79 TFLOP/s`, `~66-75%` sustained die utilization) inside CubeCL's WGSL->Naga->MSL GEMM/attention kernels. Further single-die gains now justify benchmarking **native MSL (with CMMA gated off)** or a standalone Metal/MPSGraph GEMM baseline before investing in a standalone `bellows-train` crate or multi-die scaling.

---

## 1. Experimental Setup & Cargo Feature Finding

- **Hardware & Isolation**: Same 2019 Intel Mac Pro (`Intel Xeon W-3245`), macOS `26.6.2`, `DiscreteGpu(0)` (`AMD Radeon Pro Vega II Duo`, `IORegistryEntryID = 0x0000000100000c47`). Zero concurrent Bellows/GPU jobs; every benchmark cell ran serialized in a fresh OS process to guarantee an uncontaminated idle VRAM baseline, fresh Burn memory pool, and fresh shader/fusion/autotune cache.
- **Locked Dependencies & Native MSL OFF**: Exact T0 locked crates (`burn 0.22.1`, `burn-cubecl 0.22.1`, `burn-fusion 0.22.1`, `burn-cubecl-fusion 0.22.1`, `cubecl-wgpu 0.11.4`, `wgpu 30.0.2`), zero Burn source patches, native MSL OFF (`wgpu<wgsl>` verified in `DeviceProbeInfo.backend_name` on every run).
- **Cargo Resolution Finding (`burn/fusion` vs `burn-cubecl/fusion`)**:
  - Enabling Burn's umbrella `burn/fusion` feature propagates through `burn-dispatch/fusion -> burn-remote?/fusion`. Cargo's lockfile resolver eagerly attempts to resolve optional `burn-remote v0.22.1` (absent from T0's `Cargo.lock`), which fails against the locked `futures-util v0.3.34` (`futures-macro = "=0.3.34"` unavailable in crates.io index; highest `0.3.31`).
  - Inspecting `burn-dispatch 0.22.1` and `burn-cubecl 0.22.1` confirmed `burn-dispatch` defines no `#[cfg(feature = "fusion")]` logic of its own and dispatches `DispatchDevice::Cube` directly to `burn_cubecl::Cube` (which wraps `burn_fusion::Fusion<CubeBackend>` under `burn-cubecl/fusion`, and switches `MatmulStrategy::default()` to `Autotune` under `burn-cubecl/autotune` even when `fusion` is OFF). Adding optional `burn-cubecl = { version = "=0.22.1", default-features = false, optional = true }` with `fusion = ["dep:burn-cubecl", "burn-cubecl/fusion"]` and `autotune = ["dep:burn-cubecl", "burn-cubecl/autotune"]` resolved **100% `--locked --offline`** with zero external crate version changes.
- **Workload Sweep Grid**: 4-layer pre-LN `CausalLm` (`seq_len = 128`, `vocab = 256`, FP32, bias ON, untied `lm_head`, `d_head = 32` fixed so `n_heads = d_model / 32`, `d_ff = 4 * d_model`):
  - `d_model = 128`: `n_heads = 4`, `d_ff = 512`, **`875,520` params** (`70` tensors)  -  exact T0 baseline.
  - `d_model = 256`: `n_heads = 8`, `d_ff = 1024`, **`3,323,648` params** (`70` tensors).
  - `d_model = 512`: `n_heads = 16`, `d_ff = 2048`, **`12,938,496` params** (`70` tensors).
  - Crossed with `B in {8, 32, 64}` (`targets/step in {1024, 4096, 8192}`, exact forward+backward matmul compute from `5.84 GFLOP/step` to `650.69 GFLOP/step`, formula `6 * B * T * (L * (4 D^2 + 2 D F + 2 T D) + D V)`).
- **Two-Window Measurement Protocol**:
  1. **Warmup**: `15` steps (compiling shaders, populating autotune/fusion caches, warming pool; steps `1..=10` recorded for numerical parity).
  2. **Uninterrupted steady-state window**: `>= 25` steps and `>= 6.0 s` (capped at `200` steps) with `device.sync()` only at start & end, zero extra syncs, zero I/O, and delayed-start `200 ms` `ioreg` polling (`100 ms` initial delay so post-sync `t = 0` idle gaps never bias mean utilization).
  3. **Phase-synced breakdown window**: `2` unmeasured phase-warmup steps (so sync-boundary fusion plans compile before timing) followed by `12` measured phased steps (`data_h2d`, `forward`, `backward`, `global_norm_clip`, `adamw`; under `fusion=ON`, `mul_scalar(clip_scale)` stays fused inside `adamw` matching real uninterrupted execution, and `consume_grads` / `flush_after_step` are honored).

---

## 2. Correctness Verification Across All 2x2 Arms (`DiscreteGpu(0)`)

All T0 baseline artifacts under `artifacts/baseline/`, `artifacts/overfit/`, `artifacts/reference_check.json`, `REPORT.md`, and `reference/burn-vega-check/` remain completely preserved and unmodified (SHA-256 verified). All T1 artifacts live under `artifacts/t1/`.

| Check | `autotune_only` (`fusion=OFF, auto=ON`) | `fusion` (`fusion=ON, auto=OFF`, hygiene) | `fusion+autotune` (`fusion=ON, auto=ON`, hygiene) |
| --- | --- | --- | --- |
| Backend runtime string | `dispatch<autodiff<cubecl<wgpu<wgsl>>>>` | `dispatch<autodiff<fusion<cubecl<wgpu<wgsl>>>>>` | `dispatch<autodiff<fusion<cubecl<wgpu<wgsl>>>>>` |
| Check 1: Causality (`DiscreteGpu(0)`) | **PASS** (`0.0` fwd/batch/head/bwd leakage) | **PASS** (`0.0` fwd/batch/head/bwd leakage) | **PASS** (`0.0` fwd/batch/head/bwd leakage) |
| Check 2: Flex vs Vega ref | **PASS** (logits `2.38e-7`, loss `9.54e-7`, grad `5.84e-6`, iso-AdamW `3.73e-9`, 5-step `1.43e-6`) | **PASS** (logits `2.98e-7`, loss `9.54e-7`, grad `6.02e-6`, iso-AdamW `3.73e-9`, 5-step `1.43e-6`) | **PASS** (logits `2.53e-7`, loss `4.77e-7`, grad `5.78e-6`, iso-AdamW `3.73e-9`, 5-step `1.43e-6`) |
| Check 3: Overfit 1 batch (200 steps) | **PASS** (`98.89%` reduction) | **PASS** (`98.94%` reduction) | **PASS** (`98.92%` reduction) |
| Check 4: 1,000-step train + fresh-process step-500 restart | **PASS** (`28.66 ms/step`, `35.7k tok/s`, val **`3.272340 bpb`**, exact batch IDs, `loss 2.38e-7`, `logits 2.86e-6`, `w 5.00e-6`, `m1 3.73e-9`, `m2 2.33e-10`) | **PASS** (`29.44 ms/step`, `34.8k tok/s`, val **`3.272340 bpb`**, exact batch IDs, `loss 2.38e-7`, `logits 3.34e-6`, `w 8.15e-6`, `m1 6.52e-9`, `m2 2.33e-10`) | **PASS** (`19.36 ms/step`, `52.9k tok/s`, val **`3.272340 bpb`**, exact batch IDs, `loss 2.38e-7`, `logits 2.86e-6`, `w 1.69e-5`, `m1 7.45e-9`, `m2 2.33e-10`) |
| 9-Shape 10-step parity vs `OFF` | **PASS** (`max |deltaloss| <= 4.30e-6`, `max |deltagnorm| <= 7.70e-6`) | **PASS** (`max |deltaloss| <= 7.00e-7`, `max |deltagnorm| <= 3.00e-5`) | **PASS** (`max |deltaloss| <= 4.30e-6`, `max |deltagnorm| <= 2.00e-5`) |

Artifacts:
- Probes: `artifacts/t1/checks/probe_{fusion_off,autotune_only,fusion_on,fusion_autotune}.json`
- Checks 1-3: `artifacts/t1/checks/{causality_wgpu0,reference_check,overfit}_{autotune_only,fusion,fusion_autotune}*`
- Check 4 (1,000-step + restart): `artifacts/t1/{autotune_only_baseline,fusion_hygiene_baseline,fusion_autotune_baseline}/{run_summary.json,restart_check.json}` (plus naive `fusion` diagnostic run preserved in `artifacts/t1/fusion_baseline/`).

---

## 3. Root-Cause Discoveries in `burn-fusion 0.22.1` (Zero Burn Patches Required)

### 3.1 `&Gradients` `HashMap::drop` Cache-Thrash & Linear Drift
Running the unmodified T0 training loop with `fusion=ON` caused a **2.18x slowdown** (`84.83 ms/step` vs T0's `38.83 ms/step`, utilization collapsing to `11-14%`) and a **monotonic O(step) drift** from `77.18 ms/step` (steps `101..=150`) to `95.44 ms/step` (steps `951..=1000`) while GPU VRAM remained flat (`303.5 MB`).

Tracing with `BURN_FUSION_LOG=full` ([fusion_diag_summary.json](artifacts/t1/checks/fusion_diag_summary.json)) proved the exact mechanism:
- `GlobalClipAdamW::step_with_loss` borrowed `grads: &Gradients` via `p.grad(grads)`, leaving all 70 gradient tensors inside `burn_autodiff::Gradients`'s `HashMap`.
- When `grads` dropped at the end of the step scope (with no `device.flush()` closing `AdamW`), `HashMap::drop` emitted 25-70 `OperationIr::Drop` ops in **randomized SipHash order** straight into the open `lm_head` AdamW fusion stream before step `k+1`'s `tok_emb`.
- Every uninterrupted step therefore presented a brand-new 108-op permutation to `burn-fusion`'s `ExecutionPlanIndex`, forcing a `~45-60 ms` CPU beam-search cache miss and appending another unmatchable plan to `ExecutionPlanStore` (linear O(step) scan growth).

### 3.2 `if clip_scale < 1.0` Mid-Run JIT Stall
In addition, branching `if clip_scale < 1.0 { g = g.mul_scalar(clip_scale); }` generated two distinct 70-tensor AdamW fusion graphs (clipped vs unclipped). Because early warmup steps always clip (`grad_norm > 1.0`), the first steady-state step where `grad_norm <= 1.0` triggered a one-time `~600-800 ms` beam-search + shader compile stall (`0%` GPU utilization for 2-3 consecutive `200 ms` polls). Applying `g = g.mul_scalar(clip_scale)` unconditionally under `cfg!(feature = "fusion")` (bit-exact IEEE-754 identity for `1.0_f32`, fused directly into AdamW with zero extra kernel launches) eliminated the stall completely while preserving T0's `fusion=OFF` branch untouched.

### 3.3 Controlled Remediation Ablation (`B=8, d_model=128`, 150 Steady Steps, Clip-Branch Fixed)

| Variant (`B=8, d_model=128`, `fusion=ON`, `autotune=OFF`, 150 steady steps) | Steady `ms/step` | `targets/s` | Selected Die Util (`mean / med / max`) | Artifact |
| --- | ---: | ---: | ---: | --- |
| T0 `fusion=OFF` baseline (`sweep_v2`) | `38.09 ms` | `26,887` | `39.8 / 40.0 / 44%` | [bench_fusion_off_B8_D128.json](artifacts/t1/sweep_v2/bench_fusion_off_B8_D128.json) |
| `fusion=ON` naive (`&Gradients`, no flush) | `76.76 ms` (`0.50x`) | `13,341` | `15.5 / 15.5 / 19%` | [ablation_v2_naive.json](artifacts/t1/checks/ablation_v2_naive.json) |
| `fusion=ON` + `--consume-grads` (`grad_remove` in deterministic order) | **`29.18 ms` (`1.31x`)** | **`35,095`** | `39.0 / 42.0 / 45%` | [ablation_v2_consume_only.json](artifacts/t1/checks/ablation_v2_consume_only.json) |
| `fusion=ON` + `--flush-step` (non-blocking `device.flush()` only) | **`29.31 ms` (`1.30x`)** | **`34,936`** | `38.7 / 40.0 / 43%` | [ablation_v2_flush_only.json](artifacts/t1/checks/ablation_v2_flush_only.json) |
| `fusion=ON` + `--consume-grads --flush-step` | **`29.16 ms` (`1.31x`)** | **`35,118`** | `39.6 / 40.0 / 45%` | [ablation_v2_consume_and_flush.json](artifacts/t1/checks/ablation_v2_consume_and_flush.json) |

Both remediations independently recover the full `~47.6 ms/step` regression, and combining both inside `train` eliminated all 1,000-step drift (`18` steady 50-step blocks flat at `29.15-29.75 ms/step`, mean **`29.44 ms/step`** for `fusion`; `19.18-19.90 ms/step`, mean **`19.36 ms/step`** for `fusion+autotune`).

---

## 4. Complete 2x2 Factorial + Naive Diagnostic Benchmark Sweep (`DiscreteGpu(0)`, Stock WGSL)

All **45 cells** (`4 clean 2x2 arms x 9 shapes` in `artifacts/t1/sweep_v2/` + `fusion_on_naive` diagnostic arm in `artifacts/t1/sweep/`) corroborated `single_die_corroborated = true` on `0x0000000100000c47` (`+0.0 MB` VRAM delta on all three inactive Vega II dies). Full machine-readable data in [artifacts/t1/t1_sweep_table.csv](artifacts/t1/t1_sweep_table.csv) and [artifacts/t1/t1_summary.json](artifacts/t1/t1_summary.json).

### 4.1 Steady-State Throughput, Achieved Matmul TFLOP/s, Utilization, and VRAM Delta

| Shape (`d_model`, `B`) | Params / GFLOP | Arm | Steady `ms/step` | Speedup vs `OFF` | `targets/s` | Matmul `TFLOP/s` | Util `mean / med / p90 / max` | VRAM `delta` (`0xc47`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `D=128, B=8` | 0.88M / 5.84 | `OFF` | 38.09 | 1.00x | 26,887 | 0.153 | `39.8 / 40.0 / 43 / 44%` | +102.8 MB |
| `D=128, B=8` | 0.88M / 5.84 | `AUTO` | 28.42 | 1.34x | 36,035 | 0.205 | `27.6 / 28.0 / 29 / 31%` | +133.1 MB |
| `D=128, B=8` | 0.88M / 5.84 | `FUS_NAIVE` | 85.93 | 0.44x | 11,916 | 0.068 | `13.8 / 15.0 / 17 / 19%` | +96.7 MB |
| `D=128, B=8` | 0.88M / 5.84 | `FUS_HYG` | 29.27 | 1.30x | 34,989 | 0.200 | `38.8 / 40.0 / 41 / 42%` | +100.8 MB |
| `D=128, B=8` | 0.88M / 5.84 | `FUS_AUTO` | **19.19** | **1.99x** | **53,366** | **0.304** | `26.3 / 25.0 / 27 / 41%` | +131.8 MB |
| `D=128, B=32` | 0.88M / 23.35 | `OFF` | 101.29 | 1.00x | 40,438 | 0.231 | `70.3 / 70.0 / 74 / 95%` | +340.3 MB |
| `D=128, B=32` | 0.88M / 23.35 | `AUTO` | 39.60 | 2.56x | 103,440 | 0.590 | `42.4 / 43.0 / 44 / 44%` | +371.4 MB |
| `D=128, B=32` | 0.88M / 23.35 | `FUS_NAIVE` | 152.00 | 0.67x | 26,948 | 0.154 | `43.0 / 45.0 / 55 / 99%` | +331.2 MB |
| `D=128, B=32` | 0.88M / 23.35 | `FUS_HYG` | 88.76 | 1.14x | 46,145 | 0.263 | `70.1 / 69.0 / 77 / 99%` | +322.1 MB |
| `D=128, B=32` | 0.88M / 23.35 | `FUS_AUTO` | **29.30** | **3.46x** | **139,807** | **0.797** | `41.2 / 42.0 / 44 / 44%` | +353.6 MB |
| `D=128, B=64` | 0.88M / 46.71 | `OFF` | 205.05 | 1.00x | 39,951 | 0.228 | `72.8 / 73.0 / 79 / 83%` | +603.4 MB |
| `D=128, B=64` | 0.88M / 46.71 | `AUTO` | 62.73 | 3.27x | 130,591 | 0.745 | `59.2 / 59.0 / 64 / 64%` | +634.8 MB |
| `D=128, B=64` | 0.88M / 46.71 | `FUS_NAIVE` | 237.43 | 0.86x | 34,503 | 0.197 | `59.8 / 59.0 / 66 / 93%` | +586.3 MB |
| `D=128, B=64` | 0.88M / 46.71 | `FUS_HYG` | 191.62 | 1.07x | 42,750 | 0.244 | `49.4 / 51.0 / 59 / 63%` | +586.2 MB |
| `D=128, B=64` | 0.88M / 46.71 | `FUS_AUTO` | **50.65** | **4.05x** | **161,747** | **0.922** | `60.1 / 60.0 / 64 / 67%` | +618.1 MB |
| `D=256, B=8` | 3.32M / 21.34 | `OFF` | 52.72 | 1.00x | 19,424 | 0.405 | `53.1 / 54.0 / 56 / 58%` | +223.6 MB |
| `D=256, B=8` | 3.32M / 21.34 | `AUTO` | 34.99 | 1.51x | 29,263 | 0.610 | `37.8 / 38.0 / 39 / 41%` | +254.6 MB |
| `D=256, B=8` | 3.32M / 21.34 | `FUS_NAIVE` | 100.60 | 0.52x | 10,178 | 0.212 | `22.0 / 24.0 / 30 / 32%` | +210.4 MB |
| `D=256, B=8` | 3.32M / 21.34 | `FUS_HYG` | 43.43 | 1.21x | 23,578 | 0.491 | `51.3 / 54.0 / 56 / 57%` | +228.4 MB |
| `D=256, B=8` | 3.32M / 21.34 | `FUS_AUTO` | **25.67** | **2.05x** | **39,891** | **0.831** | `36.8 / 38.0 / 39 / 40%` | +245.9 MB |
| `D=256, B=32` | 3.32M / 85.36 | `OFF` | 152.86 | 1.00x | 26,796 | 0.558 | `76.2 / 75.0 / 82 / 100%` | +661.7 MB |
| `D=256, B=32` | 3.32M / 85.36 | `AUTO` | 78.44 | 1.95x | 52,216 | 1.088 | `65.6 / 65.0 / 69 / 70%` | +693.1 MB |
| `D=256, B=32` | 3.32M / 85.36 | `FUS_NAIVE` | 206.51 | 0.74x | 19,835 | 0.413 | `49.7 / 57.0 / 66 / 67%` | +678.9 MB |
| `D=256, B=32` | 3.32M / 85.36 | `FUS_HYG` | 140.71 | 1.09x | 29,109 | 0.607 | `60.3 / 60.0 / 67 / 69%` | +678.9 MB |
| `D=256, B=32` | 3.32M / 85.36 | `FUS_AUTO` | **65.69** | **2.33x** | **62,355** | **1.300** | `63.0 / 66.0 / 74 / 75%` | +693.8 MB |
| `D=256, B=64` | 3.32M / 170.72 | `OFF` | 277.33 | 1.00x | 29,539 | 0.616 | `75.5 / 76.0 / 84 / 85%` | +1,204.8 MB |
| `D=256, B=64` | 3.32M / 170.72 | `AUTO` | 131.40 | 2.11x | 62,342 | 1.299 | `65.0 / 68.0 / 76 / 78%` | +1,236.1 MB |
| `D=256, B=64` | 3.32M / 170.72 | `FUS_NAIVE` | 339.99 | 0.82x | 24,095 | 0.502 | `54.6 / 59.0 / 76 / 93%` | +1,238.2 MB |
| `D=256, B=64` | 3.32M / 170.72 | `FUS_HYG` | 259.00 | 1.07x | 31,629 | 0.659 | `66.6 / 68.0 / 75 / 78%` | +1,237.9 MB |
| `D=256, B=64` | 3.32M / 170.72 | `FUS_AUTO` | **113.17** | **2.45x** | **72,386** | **1.509** | `73.8 / 75.0 / 78 / 79%` | +1,236.8 MB |
| `D=512, B=8` | 12.94M / 81.34 | `OFF` | 109.07 | 1.00x | 9,388 | 0.746 | `68.9 / 69.0 / 75 / 77%` | +566.4 MB |
| `D=512, B=8` | 12.94M / 81.34 | `AUTO` | 85.09 | 1.28x | 12,035 | 0.956 | `68.5 / 68.0 / 72 / 100%` | +597.7 MB |
| `D=512, B=8` | 12.94M / 81.34 | `FUS_NAIVE` | 147.66 | 0.74x | 6,935 | 0.551 | `47.6 / 47.0 / 58 / 64%` | +509.4 MB |
| `D=512, B=8` | 12.94M / 81.34 | `FUS_HYG` | 98.79 | 1.10x | 10,366 | 0.823 | `73.3 / 74.0 / 77 / 78%` | +575.5 MB |
| `D=512, B=8` | 12.94M / 81.34 | `FUS_AUTO` | **74.94** | **1.46x** | **13,664** | **1.085** | `64.0 / 68.0 / 72 / 75%` | +598.7 MB |
| `D=512, B=32` | 12.94M / 325.34 | `OFF` | 305.93 | 1.00x | 13,389 | 1.063 | `66.7 / 69.5 / 79 / 89%` | +1,490.4 MB |
| `D=512, B=32` | 12.94M / 325.34 | `AUTO` | 223.14 | 1.37x | 18,356 | 1.458 | `75.4 / 75.0 / 81 / 97%` | +1,521.8 MB |
| `D=512, B=32` | 12.94M / 325.34 | `FUS_NAIVE` | 378.40 | 0.81x | 10,824 | 0.860 | `57.1 / 60.0 / 74 / 92%` | +1,523.8 MB |
| `D=512, B=32` | 12.94M / 325.34 | `FUS_HYG` | 286.89 | 1.07x | 14,277 | 1.134 | `59.4 / 59.5 / 71 / 99%` | +1,523.6 MB |
| `D=512, B=32` | 12.94M / 325.34 | `FUS_AUTO` | **203.55** | **1.50x** | **20,122** | **1.598** | `71.0 / 72.0 / 75 / 80%` | +1,522.9 MB |
| `D=512, B=64` | 12.94M / 650.69 | `OFF` | 555.15 | 1.00x | 14,756 | 1.172 | `66.5 / 67.5 / 79 / 82%` | +2,641.4 MB |
| `D=512, B=64` | 12.94M / 650.69 | `AUTO` | 393.95 | 1.41x | 20,794 | 1.652 | `71.1 / 71.0 / 84 / 98%` | +2,672.8 MB |
| `D=512, B=64` | 12.94M / 650.69 | `FUS_NAIVE` | 605.23 | 0.92x | 13,535 | 1.075 | `56.9 / 60.0 / 72 / 99%` | +2,707.0 MB |
| `D=512, B=64` | 12.94M / 650.69 | `FUS_HYG` | 525.13 | 1.06x | 15,600 | 1.239 | `47.1 / 43.0 / 72 / 77%` | +2,706.8 MB |
| `D=512, B=64` | 12.94M / 650.69 | `FUS_AUTO` | **363.42** | **1.53x** | **22,541** | **1.790** | `65.8 / 66.0 / 76 / 92%` | +2,674.2 MB |

### 4.2 Per-Phase Median Timing Breakdown (`ms/step`, 2x2 Factorial Clean Arms)

*(2 unmeasured phase-warmup steps precede 12 measured phased steps so mean and median align tightly and `sync_overhead = mean_phased - steady` reflects true sync-barrier cost of `+2.5` to `+8.4 ms/step`. Under `FUS_HYG` and `FUS_AUTO`, `mul_scalar(clip_scale)` is fused directly inside `adamw`.)*

| Shape | Arm | `data_h2d` | `forward` | `backward` | `bwd / fwd` | `global_norm_clip` | `adamw` | Median Total (`sync_ovh`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D=128, B=8` | `OFF` | 0.35 ms | 4.93 ms | 19.66 ms | 3.99x | 5.84 ms | 11.89 ms | 42.69 ms (`+4.26 ms`) |
| `D=128, B=8` | `AUTO` | 0.36 ms | 4.18 ms | 8.73 ms | 2.09x | 5.57 ms | 12.30 ms | 31.08 ms (`+2.50 ms`) |
| `D=128, B=8` | `FUS_HYG` | 0.42 ms | 5.33 ms | 19.00 ms | 3.56x | 3.85 ms | **6.01 ms** | 34.58 ms (`+5.50 ms`) |
| `D=128, B=8` | `FUS_AUTO` | 0.41 ms | **4.48 ms** | **8.04 ms** | **1.79x** | **3.47 ms** | **5.66 ms** | **22.06 ms (`+2.86 ms`)** |
| `D=128, B=64` | `OFF` | 0.49 ms | 15.93 ms | 175.80 ms | **11.04x** | 4.16 ms | 12.03 ms | 208.61 ms (`+3.86 ms`) |
| `D=128, B=64` | `AUTO` | 0.49 ms | 14.46 ms | 36.05 ms | 2.49x | 3.70 ms | 12.04 ms | 66.84 ms (`+4.25 ms`) |
| `D=128, B=64` | `FUS_HYG` | 0.55 ms | 15.03 ms | 171.17 ms | **11.39x** | 4.05 ms | **5.80 ms** | 196.59 ms (`+5.00 ms`) |
| `D=128, B=64` | `FUS_AUTO` | 0.53 ms | **13.79 ms** | **32.18 ms** | **2.33x** | **3.67 ms** | **5.77 ms** | **56.06 ms (`+8.43 ms`)** |
| `D=256, B=64` | `OFF` | 0.49 ms | 41.67 ms | 224.07 ms | 5.38x | 3.85 ms | 11.48 ms | 281.61 ms (`+4.22 ms`) |
| `D=256, B=64` | `AUTO` | 0.50 ms | 37.43 ms | 81.99 ms | 2.19x | 3.54 ms | 11.85 ms | 135.31 ms (`+4.15 ms`) |
| `D=256, B=64` | `FUS_HYG` | 0.54 ms | 39.26 ms | 214.41 ms | 5.46x | 4.00 ms | **5.66 ms** | 264.01 ms (`+4.90 ms`) |
| `D=256, B=64` | `FUS_AUTO` | 0.54 ms | **35.31 ms** | **73.31 ms** | **2.08x** | **3.69 ms** | **5.68 ms** | **118.46 ms (`+5.64 ms`)** |
| `D=512, B=32` | `OFF` | 0.42 ms | 78.84 ms | 211.45 ms | 2.68x | 5.13 ms | 12.29 ms | 308.40 ms (`+2.49 ms`) |
| `D=512, B=32` | `AUTO` | 0.41 ms | 72.19 ms | 137.66 ms | 1.91x | 3.65 ms | 12.24 ms | 226.57 ms (`+3.65 ms`) |
| `D=512, B=32` | `FUS_HYG` | 0.47 ms | 76.37 ms | 202.99 ms | 2.66x | 5.45 ms | **6.13 ms** | 291.28 ms (`+4.35 ms`) |
| `D=512, B=32` | `FUS_AUTO` | 0.47 ms | **69.80 ms** | **128.48 ms** | **1.84x** | **3.96 ms** | **6.20 ms** | **208.87 ms (`+5.35 ms`)** |
| `D=512, B=64` | `OFF` | 0.48 ms | 135.98 ms | 405.70 ms | 2.98x | 5.11 ms | 12.66 ms | 560.10 ms (`+5.16 ms`) |
| `D=512, B=64` | `AUTO` | 0.47 ms | 125.03 ms | 256.39 ms | 2.05x | 3.82 ms | 12.78 ms | 398.31 ms (`+4.67 ms`) |
| `D=512, B=64` | `FUS_HYG` | 0.54 ms | 130.87 ms | 385.32 ms | 2.94x | 5.39 ms | **6.08 ms** | 528.76 ms (`+3.06 ms`) |
| `D=512, B=64` | `FUS_AUTO` | 0.53 ms | **120.53 ms** | **239.05 ms** | **1.98x** | **4.12 ms** | **6.35 ms** | **370.24 ms (`+7.02 ms`)** |

---

## 5. Key Engineering Insights

1. **`fusion` and `autotune` act orthogonally and stack additively across every workload size:**
   - At the T0 baseline (`D=128, B=8`, `38.09 ms`): `autotune` alone saves `-9.67 ms` (`28.42 ms`, fixing backward GEMMs), `fusion` alone saves `-8.82 ms` (`29.27 ms`, halving 70-tensor AdamW + norm), and combining both saves `-18.90 ms` (**`19.19 ms`**, `1.99x`).
   - At narrow width / large batch (`D=128, B=64`, `205.05 ms`): `92%` of the gain (`-142.32 ms`, `3.27x`) comes from `burn-cubecl/autotune` fixing the un-autotuned `11.0x` backward/forward anomaly (`175.8 -> 36.1 ms`), while `fusion` adds another `-12.08 ms` (`62.73 -> 50.65 ms`, **`4.05x`**).
   - At largest scale (`D=512, B=64`, `555.15 ms`): `autotune` saves **`-161.20 ms`** (`393.95 ms`, `1.652 TFLOP/s`), `fusion` saves **`-30.02 ms`** (`525.13 ms`, `1.239 TFLOP/s`  -  `-6.6 ms` AdamW, `-5.1 ms` fwd elementwise, `-20.4 ms` bwd elementwise), and `FUS_AUTO` saves **`-191.73 ms`** (`363.42 ms`, `1.790 TFLOP/s`)  -  within `0.5 ms` of exact linear additivity (`-161.20 + -30.02 = -191.22 ms`).
2. **Optimizer & global-norm dispatch overhead is completely solved at scale:**
   - With `fusion=OFF` (`OFF` and `AUTO`), `AdamW` sits flat at `11.5-12.8 ms` across `0.88M -> 12.94M` params (pure 70-tensor dispatch latency).
   - With `fusion=ON` (`FUS_HYG` and `FUS_AUTO`), `AdamW` drops in half to **`5.66-6.35 ms`** (`1.7%` of step time at `B=64, D=512`), and `global_norm_clip` sits at `3.47-4.12 ms` (`1.1%`).
3. **Why stock Burn+WGSL still cannot sustain `>80%` of one Vega II die:**
   - At `B=64, D=512` (`FUS_AUTO`), `forward` (`120.53 ms`, `32.6%`) + `backward` (`239.05 ms`, `64.6%`) account for **`97.1%` of step time**, leaving almost zero host/optimizer overhead left to remove.
   - Achieved matmul throughput caps at **`1.790 TFLOP/s` (`~12.6%` of Vega II's `~14.2 TFLOP/s` FP32 peak)** and sustained `Device Utilization %` caps at **`65.8%-75.4%` mean (`66.0%-75.0%` median)** across the largest workloads (`D=512, Bin{32,64}` and `D=256, B=64`).
   - Note the `ioreg` utilization pitfall: slower un-autotuned kernels can show *higher* `Device Utilization %` than faster autotuned kernels (`OFF` at `D=128, B=64`: `72.8%` util at `0.228 TFLOP/s` vs `FUS_AUTO`: `60.1%` util at `0.922 TFLOP/s`  -  **`4.05x` faster**!). Pairing `ioreg` utilization with achieved `TFLOP/s` is essential.

---

## 6. Reproducibility Commands

All commands run from `~/bellows-train-t0` with `--locked --offline`:

```sh
cargo fmt --check
cargo clippy --all-targets --locked --offline -- -D warnings
cargo clippy --all-targets --locked --offline --features fusion -- -D warnings
cargo clippy --all-targets --locked --offline --features autotune -- -D warnings
cargo clippy --all-targets --locked --offline --features fusion,autotune -- -D warnings
cargo test --locked --offline
cargo test --locked --offline --features fusion
cargo test --locked --offline --features autotune
cargo test --locked --offline --features fusion,autotune

# Release binaries (built into target/t1-bins/)
mkdir -p target/t1-bins
cargo build --release --locked --offline --features autotune && cp target/release/bellows-train-t0 target/t1-bins/bellows-t1-autotune-only
cargo build --release --locked --offline --features fusion && cp target/release/bellows-train-t0 target/t1-bins/bellows-t1-fusion-on
cargo build --release --locked --offline --features fusion,autotune && cp target/release/bellows-train-t0 target/t1-bins/bellows-t1-fusion-autotune
cargo build --release --locked --offline && cp target/release/bellows-train-t0 target/t1-bins/bellows-t1-fusion-off

# Correctness gate (Checks 1-4) across autotune_only, fusion, and fusion+autotune
./target/t1-bins/bellows-t1-fusion-autotune check-causality --backend wgpu --gpu-index 0 --out artifacts/t1/checks/causality_wgpu0_fusion_autotune.json
./target/t1-bins/bellows-t1-fusion-autotune check-reference --gpu-index 0 --init-ckpt artifacts/t1/checks/ref_check_init_fusion_autotune.ckpt --out artifacts/t1/checks/reference_check_fusion_autotune.json
./target/t1-bins/bellows-t1-fusion-autotune check-overfit --backend wgpu --gpu-index 0 --steps 200 --out-dir artifacts/t1/checks/overfit_fusion_autotune
./target/t1-bins/bellows-t1-fusion-autotune train --backend wgpu --gpu-index 0 --steps 1000 --eval-interval 100 --out-dir artifacts/t1/fusion_autotune_baseline
./target/t1-bins/bellows-t1-fusion-autotune verify-restart --backend wgpu --gpu-index 0 --out-dir artifacts/t1/fusion_autotune_baseline --out artifacts/t1/fusion_autotune_baseline/restart_check.json

# Controlled 2x2 sweep (example cell at B=64, D=512; repeated across D in {128, 256, 512}, B in {8, 32, 64})
./target/t1-bins/bellows-t1-fusion-off bench --backend wgpu --gpu-index 0 --batch-size 64 --d-model 512 --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-warmup-steps 2 --phase-steps 12 --out artifacts/t1/sweep_v2/bench_fusion_off_B64_D512.json
./target/t1-bins/bellows-t1-autotune-only bench --backend wgpu --gpu-index 0 --batch-size 64 --d-model 512 --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-warmup-steps 2 --phase-steps 12 --out artifacts/t1/sweep_v2/bench_autotune_only_B64_D512.json
./target/t1-bins/bellows-t1-fusion-on bench --backend wgpu --gpu-index 0 --batch-size 64 --d-model 512 --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-warmup-steps 2 --phase-steps 12 --consume-grads --flush-step --out artifacts/t1/sweep_v2/bench_fusion_on_hygiene_B64_D512.json
./target/t1-bins/bellows-t1-fusion-autotune bench --backend wgpu --gpu-index 0 --batch-size 64 --d-model 512 --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-warmup-steps 2 --phase-steps 12 --consume-grads --flush-step --out artifacts/t1/sweep_v2/bench_fusion_autotune_hygiene_B64_D512.json
```

---

## 7. What Remains Unknown & Recommended Next Step (T2)

- **Untested regimes**: Larger sequence lengths (`seq_len in {256, 512, 1024}`), deeper stacks (`n_layers >= 8`), and FP16/BF16 mixed precision (all intentionally outside T1's scope).
- **Driver/telemetry blind spots**: macOS `ioreg` returned `0` for `Core Clock(MHz)`, `Memory Clock(MHz)`, `Total Power(W)`, `Temperature(C)`, and `GPU Activity(%)` on Vega II under macOS 26.6.2 (only `Device Utilization %` and VRAM counters populate), and Metal GPU hardware timestamp profiling per WGSL kernel was not captured.
- **Recommended next experiment (T2)**: Since stock Burn+WGSL+`fusion`+`autotune` caps at `1.790 TFLOP/s` (`~12.6%` of Vega II FP32 peak, `~66-75%` sustained die utilization) with `97.1%` of step time inside `forward` + `backward` GEMMs/attention, run a focused single-die A/B comparing **stock WGSL vs native MSL (with CMMA gated off)** and/or a standalone Metal/MPSGraph GEMM microbenchmark on `0x0000000100000c47` for `[8192, 512]@[512, 2048]` FP32 matmuls to separate WGSL->Naga translation overhead from CubeCL tile scheduling before deciding whether to build a standalone `bellows-train` crate on Burn vs custom Metal/MPS kernels.
