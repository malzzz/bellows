---
name: gfx906-metal-hardware
description: Authoritative hardware ceilings, MacPro7,1 4x Vega II Duo (gfx906, Metal wave64) topology, Metal/Burn runtime contracts, AppleSMC 1228 W safety limits, and explicitly rejected dead ends for bellows kernel engineering.
---

# gfx906 Metal Hardware Reference (MacPro7,1 / 4x Vega II Duo)

Use this skill before designing, modifying, or reviewing any Metal shader, C++/ObjC++ dispatch path, Burn/CubeCL kernel, or CPU host path in `bellows`. For compact verified tables, read [measured.md](measured.md).

## 1. Silicon & Memory Laws (Per Die, AMD Radeon Pro Vega II Duo / gfx906)

- **Compute & wave width:** 64 CUs/die, native `wave64` (`threadExecutionWidth == 64`), `MTLGPUFamily::Metal3 = 1`, `Mac2 = 1`, `Apple7 = 0`, `hasUnifiedMemory = false`, `MPSSupportsMTLDevice = true`, `maxBufferLength = 3.50 GiB`, `recommendedMaxWorkingSetSize = 32.0 GiB`.
- **Peak MAC ceilings:** `14.2 TFLOP/s` FP32, `28.3 TFLOP/s` packed FP16 (`V_PK_FMA_F16`, Metal's practical compute ceiling), `56.7 TOPS` Int8 `dp4a` (**ROCm only - NO Metal intrinsic**). **No MFMA / no `simdgroup_matrix`** on gfx906.
- **HBM2 bandwidth:** `880-892 GB/s` sustained (`1,024 GB/s` theoretical). Bandwidth is insensitive to `sclk` down to the `999 MHz` DPM floor (~83-115 W/die), whereas prefill/compute scales linearly with `sclk`.
- **LDS & bank conflicts:** 64 KiB LDS/CU, 32 banks x 4 bytes. Use bank-padded (`stride_u4 = 9`) or XOR-swizzled (`stride_u4 = 8`) `uint4` (`ds_read_b128`) LDS layouts; power-of-2 unswizzled `half2` strides collide across banks.
- **VGPR occupancy sweet spot:** Target `<= 64` VGPRs/thread (4 waves/SIMD, `th_max >= 512`). Do NOT starve VGPRs below ~64 solely to chase occupancy (halving VGPRs regressed MMVQ 20-36%), and watch for compiler spill cliffs (`th_max` dropping `768/512 -> 256`, e.g., `c7_bpre=0` on 8 heavy-register dense types, `MoE TM64` `th_max=256`).
- **Dispatch & cache law:** L1 cache is invalidated at the start of every kernel dispatch, and gfx906 has no kernarg preload (kernargs read from uncached host memory). Kernel fusion has disproportionate payoff at decode and small-batch verify.

## 2. MacPro7,1 Multi-Die & Host Topology

- **Two independent 2-die XGMI hives (`XGMI_HiveSize = 2`), NOT a 4-die ring under macOS:**
  - Intra-Duo Infinity Fabric (`MTL0<->MTL1`, `MTL2<->MTL3`): **`32.1-32.5 GB/s`** measured Metal AllReduce busbw (symmetric across both hives, zero PCIe crossing).
  - Cross-Duo PCIe Gen3 x16: **`5.48 GB/s`** alg/bus (`~11 GB/s` bidirectional). Always respect the `2 x 2` hierarchical topology `(0,1) <-> (2,3)`.
- **Device Index Trap (NEVER assume integer GPU indices match across stacks or unpinned defaults):**
  - `bellows-llama` (Metal): under `MTLCopyAllDevices()` (`GGML_METAL_DEVICES=4`, `GGML_METAL_DEVICE_INDEX`, `GGML_METAL_DEVICE_LIST`, `tools/bellows-gpu-run map`), live MacPro7,1 indices are `MTL0=0x0000000100000c47` (headless), `MTL1=0x0000000100000c3e` (DISPLAY), `MTL2=0x0000000100000c46` (headless), `MTL3=0x0000000100000c41` (headless); without any `GGML_METAL_DEVICE_*` env var, `MTLCreateSystemDefaultDevice()` binds logical `MTL0` to the display die (`0x0000000100000c3e`). Pin single-die runs to headless GPU 3 via `GGML_METAL_DEVICE_INDEX=3` (`0x0000000100000c41`); 4-die TP4 uses `GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`; TP2 bridged pairs use `GGML_METAL_DEVICE_LIST=2,3` or `0,1`. Confirm exact slots with `TOSH_LAB_REGISTRY=1`.
  - `bellows-train` (`wgpu` / `cubecl-metal`): `DiscreteGpu(0)` maps to headless die `0x0000000100000c47`, while the display WindowServer die is `0x0000000100000c3e`.
  - Always corroborate the active die via `IORegistryEntryID` (`bellows-hw` or `tools/bellows-gpu-run map`). Never enumerate Metal (`MTLCopyAllDevices()`) while GPU workers are active.
- **Host CPU & DRAM (`Xeon W-3245`, 16 cores, 176 GiB RAM):**
  - Only 4 of 6 DDR4 channels are populated (`Ch C/F` empty): real 96 GiB STREAM bandwidth is **`47.7 GB/s`** (`44.9-48.5 GB/s`).
  - **0 `zmm` rule:** Stay in 256-bit EVEX-VNNI / AVX2 (`ymm` only) on x86 quant/vec_dot kernels to prevent Cascade Lake License 2 AVX-512 downclocking.

## 3. Chassis SMC & Thermal Guardrails (Hard Safety Law)

- Sustaining **`> 1228 W` DC** on MacPro7,1 latches a **chassis SMC hive-wide 1000 MHz clock clamp** ~20 s later that persists across warm reboots until a cold power cycle.
- macOS `ioreg` `PerformanceStatistics` reports `0` for clocks, power, and temperature even at 99% load. Use read-only passwordless `AppleSMC` IOKit (`tools/bellows-gpu-run` or `bellows_hw::smc`) for live `PDTR`/`PSTR` chassis watts, `PG0R`/`PG2R` MPX watts, `TG0D/1D/3D/4D` & `TG2P/3P/4P/6P` temps (`TG2D` may read `-1`), and `F0Ac/1Ac/2Ac` fans.
- **Mandatory experimental stops (enforced automatically by `tools/bellows-gpu-run`):**
  - Chassis rail `PDTR` or `PSTR >= 1120 W` (or `<= 100 W` sensor fault).
  - Any monitored thermal sensor `>= 82 C`.
  - Any die `vramFreeBytes < 2.25 GiB`.
  - Release check before next run: all child processes exited, VRAM delta `< 0.35 GiB`, rail `< 500 W`.

## 4. Metal & Burn Runtime Contracts

- **`bellows-llama` (Metal):**
  - Keep standalone CMake build decoupled from Cargo (`build.rs` must NEVER invoke CMake).
  - Collective gates: TP4 element gate `327,680` elems (`1.25 MiB` F32 = `640 KiB` F16 wire, `TOSH_MGPU_PEER_MIN_ELEMS`) strictly decoupled from `TOSH_MGPU_ONESHOT_F32`; `LLM_ARCH_NEMOCHONK` defaults to FP32 one-shot AllReduce (`P0-3`, opt-out `TOSH_MGPU_ONESHOT_F32=0`).
  - KV cache: prefer `F16` KV over `Q8_0` KV whenever VRAM permits (`+18.8%..+39.2%` faster at depth).
  - Discrete GPU loading: `F_NOCACHE` independent-fd direct I/O keeps GPU-only shards at `0.0%` macOS UBC.
- **`bellows-train` & `bellows-metal` (Rust / Burn `=0.22.1` / CubeCL `=0.11.4` / wgpu `=30.0.2`):**
  - Feature isolation: `fusion`, `autotune`, `metal`, `mps-linear` are strictly opt-in through `burn-cubecl` (NEVER `burn/fusion`, which pulls `burn-remote` and breaks `--locked --offline`). Build A/B arms explicitly with `-p bellows-train --no-default-features --features ...`.
  - Discrete VRAM (`!hasUnifiedMemory`): allocate `MTLResourceOptions::StorageModePrivate` + pooled `StorageModeShared` blit staging; never map private buffers directly.
  - Option A (`wgpu` + raw `id<MTLBuffer>` interop via `patches/wgpu-hal-30.0.2`):
    - Solve `wgpu-core` lazy `BufferInitTracker` zero-clear using per-`MTLBuffer` `BellowsInitRangeTracker` (emit one `clear_buffer` on first write to a pool slice, zero overhead in steady state).
    - Extract each raw `MTLBuffer` in its own non-recursive scope (`SnatchLock` panics if held recursively).
    - Pin CubeCL `ManagedResource` handles in `[cb addCompletedHandler:...]` so the pool cannot recycle active slices without CPU stalls.
    - `MPS_F32` `TN` asymmetry (`M < N && N >= 1024`): compute `C^T = MPS_F32(G^T X)` + `transpose_f32_2d` (`mps_f32_swap_t`, `2.42x` faster on `fc1_dw`, `10.96 TFLOP/s`).
    - Small-output tall-K `dW` (`K >= 1024`, `M*N <= 131072`): strict-FP32 `w64_f32` Split-K (`sk=8/16`) beats `MPS_F32` `1.5x-2.6x` and cuts FP64 summation drift `3.9x`.
  - `burn-fusion` hygiene: ALWAYS pass `--consume-grads --flush-step` (avoids `&Gradients` `HashMap::drop` SipHash cache-thrash and O(step) drift) and apply `mul_scalar(clip_scale)` unconditionally under `fusion` (avoids mid-run JIT graph split).
  - `cubecl-metal` (`patches/cubecl-metal-0.11.4`, Option B deferred): `cubek-matmul 0.3.1` panics with `autotune=OFF` (`CubeDim(64, 8, 1) >= 512`); Option B also requires batched MPS 4D attention (`d_head=32 < plane_size=64`) and fixing `plane_size=64` non-GEMM backward reductions (`+122 ms/step`).

## 5. Do Not Re-Chase (Verified Rejected Dead Ends)

See [measured.md](measured.md) for the exact evidence behind every rejected path:
1. F16-staged GEMMs (`bellows-llama` C7/NK32, `MPS_F16_STAGED`, `w64_f16stg_pk`) for FP32 Burn training - slower than strict FP32 `MPS_F32` AND fail central FD gradient checks (`1.45%-2.25%` error).
2. Wholesale switch of `bellows-train` to unextended `cubecl-metal` - `+90.3 ms/step` slower end-to-end (`453.9` vs `363.6 ms`).
3. Raising GDN `l2q`/`l2k` fusion cap above `T <= 8` - recomputes L2 norm across `32x-128x` TGs/head inside `t` loop.
4. Shader-driven peer collectives on small-batch decode - One-Shot F16 beats peer by `+15%..+33%` at `pp16..32`.
5. Porting HIP `dp4a` / `Q8_1` activation quant / inline GCN DPP asm / `MMVQ_MAX_BATCH_SIZE=16` - unavailable in Metal or already reverted upstream.
6. Replacing `rs_replay` with snapshot ring (4x RAM) or `FP8` KV (halves decode throughput).
7. KDA chunk-64 WY (`1.19x-2.73x` slower without WMMA), Radiance 2-kernel GDN `A7` (`1.06x-2.06x` slower), unfused MoE `gate_up + act` without repacking (`-0.3%..-2.7%` 4096B aliasing), CPU unfused MoE `MUL + 7x ADD` (`312-824` extra barriers/step), cold PLE `O_DIRECT` (beaten by queue-depth parallelism + small cache).
