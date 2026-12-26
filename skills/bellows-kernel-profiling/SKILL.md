---
name: bellows-kernel-profiling
description: Measurement, profiling, and bottleneck-isolation discipline for Metal wave64 and Burn kernels on MacPro7,1 / gfx906 using bellows-gpu-run, GPUEndTime - GPUStartTime, skeleton/delay-injection profiling, th_max PSO audits, and ABBA cooldown hygiene.
---

# Bellows Kernel Profiling Discipline (MacPro7,1 / gfx906)

Use this skill whenever benchmarking, diagnosing a kernel regression, isolating bottlenecks, or iterating inside a Ralph Loop on `bellows`.

## 1. Mandatory Sequential Execution & Guardrail Wrapper

- **NEVER run two GPU processes concurrently on MacPro7,1.**
- Wrap every GPU probe, micro-benchmark, test, or server run with `tools/bellows-gpu-run`:
  ```sh
  # Single-die bellows-llama run (auto-pins headless GPU 3 + host flock + AppleSMC guard)
  tools/bellows-gpu-run run --profile llama --cool-to 62 --power-log runs/prof/power.jsonl -- \
    bellows-llama/build/bin/llama-bench ...

  # Single-die bellows-train run (auto-pins headless DiscreteGpu(0) = 0x100000c47 via BELLOWS_TRAIN_GPU_INDEX)
  tools/bellows-gpu-run run --profile train --cool-to 62 -- \
    ./target/release/bellows-train bench ...

  # Standalone Metal micro-judge / kernel benchmark
  tools/bellows-gpu-run run --profile metal --cool-to 62 -- ...
  ```
- Inspect hardware state without perturbing Metal using `tools/bellows-gpu-run status` (pure IOKit read-only). Only call `tools/bellows-gpu-run map` when no GPU worker is active.
- **NEVER trust `Device Utilization %` alone:** T2 proved `cubecl-metal` ran at `80.5%` util while being `0.80x` slower than WGSL at `66.0%` util. Always pair utilization with achieved `TFLOP/s`, `GB/s`, or `tok/s`.

## 2. Hardware GPU Timing (`GPUEndTime - GPUStartTime`)

- Wall-clock timing around a single dispatch measures host Mach/Metal command-buffer submission jitter (`~50-250 us`), NOT kernel execution time.
- **Micro-kernel rule:** Enqueue `batch_reps` identical dispatches into ONE `MTLCommandBuffer`, commit + `waitUntilCompleted`, and measure:
  ```objc
  double gpu_ms_per_iter = ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0) / (double)batch_reps;
  ```
- Always separate **prep/aux GPU time** (transposes, casts, Split-K reductions, blockmap emission) from **core kernel GPU time**, and report **effective total GPU time** (prep + core) as the headline metric.
- Always warm up (`>= 3-5` unmeasured iterations) before timing so PSO compilation, HBM2 residency, and DPM clock ramp settle.
- For **A-B-A micro-judge timing**: bracket every candidate measurement `B` with baseline runs `A1 -> B -> A2` inside the same steady session and check baseline drift `|A2 - A1| / A1` (flag noisy runs if drift `> 3%`).

## 3. Skeleton & Delay-Injection Profiling (No `ncu` / `rocprof` on macOS Metal)

Because macOS Metal on `gfx906` does not expose hardware PC-sampling counters like `ncu` or `rocprof`, isolate bottlenecks causally with **roofline + skeleton + delay-injection probes**:

1. **Roofline first:** Compute exact `FLOPs`, `Bytes` (read + write), and arithmetic intensity `AI = FLOPs / Bytes` for the target shape. Compare against `skills/gfx906-metal-hardware/measured.md`:
   - Compute-bound ridge points on Vega II: `14.2 TF / 0.885 TB/s = 16.0 FLOP/B` (FP32), `28.3 TF / 0.885 TB/s = 32.0 FLOP/B` (packed FP16 `V_PK_FMA_F16`).
2. **Skeleton profiling (stage subtraction):** Create temporary diagnostic variants (never committed) that disable one stage at a time while preserving a live data dependency to global output so the Metal compiler cannot dead-code-eliminate (DCE) earlier work:
   - *Global-load skeleton:* Load `A`/`B` (or `Q`/`K`) and reduce a checksum directly to `dst` -> measures pure HBM2 load ceiling.
   - *LDS-stage skeleton:* Load + dequant + write LDS + barrier + read LDS (skip FMA loop) -> isolates dequant + LDS write/read + barrier cost.
   - *Compute-only skeleton:* Keep registers initialized once and run the full inner FMA loop without global reloads -> isolates ALU issue rate, VGPR spills, and LDS bank conflicts.
   - *Store/epilogue skeleton:* Measure mask/scale/writeback overhead separately.
   - Subtracting `GPUEndTime - GPUStartTime` deltas exposes the exact millisecond budget of every pipeline stage.
3. **Delay-injection & sensitivity probes:**
   - *ALU headroom probe:* Inject 2-4 extra independent `fma` ops per inner-loop iteration (folded into the live accumulator with a `0.0f` runtime uniform scale so the compiler keeps them). If runtime barely changes (`< 5%`), the kernel is **memory- or barrier-latency bound**, not ALU bound; if runtime grows proportionally, it is **ALU issue bound**.
   - *LDS bank-conflict probe:* Switch LDS stride between power-of-2 (`stride_u4 = 8`) and padded/XOR (`stride_u4 = 9` or XOR swizzle). A sharp drop in compute-only time proves bank conflicts.
   - *Occupancy / wave-fill probe:* Sweep grid size (`ntg < 64`, `ntg = 64..128`, `ntg >= 384`) and threadgroup size (`128` vs `256` threads) to catch tail-wave underfill across the 64 Vega CUs (as seen on TP4 C7 `128x64` without wave-fill gating).

## 4. `th_max` & Cold-Start PSO Audits

- Every Metal PSO exposes `pipeline.maxTotalThreadsPerThreadgroup` (`th_max`) and `pipeline.threadExecutionWidth` (`th_width`).
- On `gfx906` (`wave64`), **`th_max` is your direct compiler VGPR-pressure signal**:
  - `th_max == 1024`: <= ~32 VGPRs (highest occupancy).
  - `th_max == 768`: 12 waves/CU (e.g., C7 `TM16 XOR`).
  - `th_max == 512`: 8 waves/CU (normal sweet spot for heavy tiled GEMMs, <= 64 VGPRs).
  - `th_max <= 256`: **VGPR spill / occupancy cliff alert!** Audit register live ranges, unroll depth, and preloaded buffers (e.g., `c7_bpre=0` saved 8 dense C7 types from spilling; `MoE TM64` hit `th_max=256` and lost `-30%`).
- **How to audit:**
  - In `bellows-llama`: run with `-lv 5` and inspect `th_max = ... | th_width = 64` lines from `ggml-metal-device.m`. Audit BOTH decode (`B=1`), verify (`B=2..8`), and prefill (`B=64..512`) pipelines so verify-only compiler spills cannot slip through!
  - In standalone Metal / `bellows-metal`: print `pso.maxTotalThreadsPerThreadgroup` and `pso.threadExecutionWidth` in Stage 1 of the micro-judge; fail or warn if `th_width != 64` or `th_max < target_floor`.
- **Cold-start PSO hygiene:** Keep single-die vs multi-GPU peer pipelines in separate `dispatch_once` blocks so single-die runs never pay compilation time for unused peer/collective shaders.

## 5. ABBA Cooldown & End-to-End Benchmark Hygiene

- **Paired alternating `A-B-B-A` (or `OFF -> ON -> OFF -> ON`) on the SAME binary:**
  - Always toggle the optimization via `TOSH_*_DISABLE=1` (`bellows-llama`) or `--linear-backend stock` (`bellows-train`) on the identical Release binary.
  - Use `--cool-to 58`..`62` via `bellows-gpu-run` before every arm; log `power.jsonl` and inspect peak `PDTR`/`PSTR` and `TG*` temps. Never compare a cold 50 C arm against a heat-soaked 78 C arm.
  - Discard and quarantine any cell that trips the thermal (`>= 82 C`) or rail (`>= 1120 W`) guard - partial measurements never enter speedups.
- **Inference 3-cell gate (for `bellows-llama` changes):**
  1. Single-stream prefill + decode (`pp64..pp512`, `tg64`, `d=0` and `d=4K..64K`).
  2. Multi-slot @ depth (`-np 2..4 --kv-unified`).
  3. Speculative / MTP verify @ depth (`B=2..8`).
  - Also profile host-CPU overhead with macOS `sample <pid> 5` + `TOSH_MOE_PROFILE=1` + `TOSH_MGPU_TRACE=1` + `GGML_METAL_FUSION_DEBUG=1`.
- **Training two-window protocol (for `bellows-train` changes):**
  - `15` warmup steps (record steps `1..10` for parity), `>= 25` steady steps / `>= 6.0 s` with `device.sync()` ONLY at start & end + delayed `ioreg` polling, followed by `2` phase-warmup + `12` phased steps, always with `--consume-grads --flush-step` and `bellows-hw` single-die corroboration (`+0.0 MiB` on inactive dies).
