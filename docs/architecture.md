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
   - `crates/bellows-train` pins `burn = "=0.22.1"` and exposes opt-in `fusion` and `autotune` features routed through optional `burn-cubecl = "=0.22.1"` (avoiding umbrella `burn/fusion` pulling in `burn-remote`).
   - No sibling workspace crate may enable `bellows-train/fusion` or `bellows-train/autotune` by default, preventing Cargo feature unification from contaminating A/B control builds.
   - Prerelease spikes (for example, testing `cubecl 0.12-pre` native MSL) live under `experiments/`, which is excluded from the root Cargo workspace so `Cargo.lock` stays deterministic and offline-buildable.

4. **Durable Code vs Ephemeral Run Data:**
   - Source code, deterministic CPU tests, architecture docs, and concise experiment reports live in Git.
   - Local datasets (`data/`), training checkpoints, binary probes, and raw JSON/CSV benchmark dumps (`runs/`, `artifacts/`) stay git-ignored.

## Crate Map

### Active Now

- `bellows-llama/`: Production `gfx906` inference engine (C1-C12, C7 `BK=64`, TP2/TP4 collectives, speculative decoding, upstream U1-U4/U5a).
- `crates/bellows-hw/`: MacPro7,1 / Vega II hardware discovery, `ioreg` telemetry polling, XGMI hive parsing, and summary stats.
- `crates/bellows-train/`: Burn-based training library and CLI migrated from `bellows-train-t0` (Checks 1-4 correctness gate, FP64 CPU oracle, T1 fusion/autotune hygiene, two-window steady + per-phase benchmarker).

### Planned Future Crates (Create Only When Their Milestone Starts)

- `crates/bellows-metal/`: macOS-only native Metal / MPS / `ggml-metal` FFI bindings for T2 GEMM benchmarking and T3 Burn custom backend extensions (keeping `bellows-train` portable to Linux/CUDA/ROCm).
- `crates/bellows-lab/`: Pure-Rust offline replay, `MOETRC01` MoE route analysis, MILP placement optimizer (`4x DP1` / `2x TP2` / `1x TP4`), contiguous VRAM packing, and restore-policy evaluation.
- `crates/bellows-trace/`: Optional Rust staticlib behind a narrow C ABI writing lock-free SHM telemetry rings drained by a local daemon to zstd NVMe spools.
- `crates/bellows-ctl/`: Serving control plane managing `bellows-llama` replicas, `2x TP2` routing, prefix/session ownership, `/v1/systemone` decision routing, and `bellows-hw` thermal/power guardrails.
