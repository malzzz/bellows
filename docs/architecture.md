# Bellows Architecture

`bellows` brings our `gfx906`-optimized C++/Metal inference runtime and our Rust training, hardware-telemetry, and future serving/control-plane tooling into one monorepo without coupling their build graphs prematurely.

## Design Principles

1. **Decoupled Build Systems (CMake vs Cargo):**
   - `bellows-llama/` remains a standalone CMake project (macOS Metal, Linux CUDA, Linux ROCm/HIP).
   - Rust crates live under `crates/` in a single root Cargo workspace (`Cargo.toml`, `resolver = "3"`, edition `2024`).
   - Rust `build.rs` scripts must NOT invoke a full `bellows-llama` CMake build by default. Cross-language bridges use narrow, explicit seams:
     - Process / HTTP / Unix socket boundary for serving orchestration.
     - Narrow versioned C ABI staticlib for optional zero-overhead telemetry hooks.
     - Explicit opt-in FFI features pointing at prebuilt artifacts when benchmarking or wrapping native Metal/MPS/`ggml-metal` kernels.

2. **Canonical Hardware Identity (`bellows-hw`):**
   - `wgpu` and Metal enumerate the four Vega II dies in different orders on `MacPro7,1` (in Metal `MTL0` is display-attached and `MTL3` is headless; in `wgpu` `DiscreteGpu(0)` resolves to headless `0x0000000100000c47` while display WindowServer sits on `0x0000000100000c3e`).
   - `crates/bellows-hw` owns canonical `IORegistryEntryID` discovery, `ioreg` per-die utilization/VRAM sampling, XGMI 2x2 hive topology discovery, summary statistics, and future passwordless `AppleSMC` 1228 W power/thermal monitoring.
   - `bellows-hw` has zero Burn or GPU SDK dependencies so any control, replay, or CLI crate can depend on it with sub-second compile times.

3. **Cargo Feature & Lockfile Isolation for Training (`bellows-train`):**
   - `crates/bellows-train` pins `burn = "=0.22.1"` and exposes opt-in `fusion`, `autotune`, `metal`, and `mps-linear` features routed through optional `burn-cubecl = "=0.22.1"` / `burn-fusion = "=0.22.1"` / `cubecl-wgpu = "=0.11.4"` / `wgpu-hal = "=30.0.2"` (avoiding umbrella `burn/fusion` pulling in `burn-remote`).
   - No sibling workspace crate may enable `bellows-train/fusion`, `bellows-train/autotune`, `bellows-train/metal`, or `bellows-train/mps-linear` by default, preventing Cargo feature unification from contaminating A/B control builds.
   - Local `[patch.crates-io]` patches are kept minimal and auditable under `patches/`:
     - `patches/cubecl-metal-0.11.4/`: 3-fix `gfx906` wave64 / `StorageModePrivate` native Metal patch (opt-in `--features metal`, T2 Phase 0).
     - `patches/wgpu-hal-30.0.2/`: 5-line public `Buffer::raw_handle(&self)` accessor on `wgpu_hal::metal::Buffer` (matching existing `Texture::raw_handle()`) enabling zero-copy `id<MTLBuffer>` interop for `--features mps-linear` (T3 Option A).
   - Prerelease spikes (for example, testing `cubecl 0.12-pre` native MSL) live under `experiments/`, which is excluded from the root Cargo workspace so `Cargo.lock` stays deterministic and offline-buildable.

4. **Burn-on-Vega Linear GEMM Interop (T3 Option A vs Future Option B):**
   - **Current production path (Option A, T3):** Retain Burn's `wgpu` (`fusion+autotune`) runtime for its fast 4D causal attention and non-GEMM ops, and accelerate linear GEMMs (`Y = XW`, `dX = G W^T`, `dW = X^T G`) via Burn `0.22.1` `#[backend_extension]` (`BellowsLinearBackend` with `Autodiff`, `Cube`, `Flex`, and `Fusion` support) using `wgpu_hal::api::Metal` zero-copy `id<MTLBuffer>` interop onto `wgpu`'s shared `MTLCommandQueue`.
   - Linear layers dispatch strict-FP32 `MPSMatrixMultiplication` (`mps_f32`), plus output-transposed `mps_f32_swap_t` (`C^T = MPS_F32(G^T X)` + `transpose_f32_2d`) on `TN && M < N && N >= 1024`, and optional wave64 Split-K (`w64_f32` via `--linear-backend mps-splitk`), with reversible runtime toggling (`--linear-backend stock|mps|mps-splitk` / `BELLOWS_LINEAR_BACKEND`) and stock WGSL fallback.
   - **Deferred follow-up (Option B, to revisit and tune at a later date):** Pure native `cubecl-metal` zero-copy integration (eliminating `wgpu` command-buffer flush/interop overhead on small shapes like `B=8, D=128`), which remains gated on adding batched MPS 4D attention matmuls (`d_head = 32 < plane_size = 64`) and fixing `cubecl-metal`'s `plane_size = 64` non-GEMM backward reduction regression measured in T2 Phase 0 (`+122 ms/step`).

5. **Durable Code vs Ephemeral Run Data:**
   - Source code, deterministic CPU tests, architecture docs, and concise experiment reports live in Git.
   - Local datasets (`data/`), training checkpoints, binary probes, and raw JSON/CSV benchmark dumps (`runs/`, `artifacts/`) stay git-ignored.

## Crate Map

### Active Now

- `bellows-llama/`: Production `gfx906` inference engine (C1-C12, C7 `BK=64`, TP2/TP4 collectives, speculative decoding, upstream U1-U4/U5a).
- `crates/bellows-hw/`: MacPro7,1 / Vega II hardware discovery, `ioreg` telemetry polling, XGMI hive parsing, and summary stats.
- `crates/bellows-metal/`: macOS-only native Metal / MPS / strict-FP32 wave64 Split-K GEMM bindings for T2 standalone GEMM benchmarking and T3 `wgpu`-Metal shared-queue zero-copy linear execution (`bellows_metal_create_external`, `bellows_metal_exec_gemm_raw`, `bellows_metal_exec_gemm_pair_raw`, per-`MTLBuffer` init-range tracking).
- `crates/bellows-train/`: Burn-based training library and CLI migrated from `bellows-train-t0` (Checks 1-4 correctness gate, FP64 CPU oracle, T1 fusion/autotune hygiene, T2 `bench-gemm` + `--features metal`, T3 `BellowsLinearBackend` `--features mps-linear`, two-window steady + per-phase benchmarker).

### Planned Future Crates (Create Only When Their Milestone Starts)

- `crates/bellows-lab/`: Pure-Rust offline replay, `MOETRC01` MoE route analysis, MILP placement optimizer (`4x DP1` / `2x TP2` / `1x TP4`), contiguous VRAM packing, and restore-policy evaluation.
- `crates/bellows-trace/`: Optional Rust staticlib behind a narrow C ABI writing lock-free SHM telemetry rings drained by a local daemon to zstd NVMe spools.
- `crates/bellows-ctl/`: Serving control plane managing `bellows-llama` replicas, `2x TP2` routing, prefix/session ownership, `/v1/systemone` decision routing, and `bellows-hw` thermal/power guardrails.
