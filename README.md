# bellows

Unified inference, training, and hardware-telemetry monorepo targeting Intel Mac Pro (`MacPro7,1`, 4x AMD Radeon Pro Vega II Duo `gfx906`, Metal wave64) and Linux GPU servers.

## Repository Layout

| Path | Language / Build | Responsibility |
| --- | --- | --- |
| `bellows-llama/` | C++ / ObjC++ / Metal (CMake) | `gfx906`-optimized `llama.cpp` inference engine (imported from `malzzz/bellows-server` at `6edb92360`) |
| `crates/bellows-hw/` | Rust (Cargo) | Hardware discovery, `ioreg` per-die Vega II telemetry, XGMI hive topology, summary statistics (zero Burn deps) |
| `crates/bellows-train/` | Rust / Burn (Cargo) | Single-die Vega II causal LM trainer, correctness suite (Checks 1-4), and T1/T2 benchmark harness |
| `docs/` | Markdown | Cross-component architecture ([docs/architecture.md](docs/architecture.md)) and training reports (`docs/reports/`) |
| `experiments/` | Isolated (excluded from Cargo workspace) | Prerelease/spike crates that must not affect root `Cargo.lock` |

## Quickstart

### Rust Workspace (`bellows-hw`, `bellows-train`)

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline

# Feature-isolated builds for Burn fusion / autotune A/B benchmarking
cargo test -p bellows-train --locked --offline --features fusion
cargo test -p bellows-train --locked --offline --features autotune
cargo test -p bellows-train --locked --offline --features fusion,autotune

# Build optimized trainer CLI (fusion + autotune)
cargo build --release -p bellows-train --locked --offline --features fusion,autotune
./target/release/bellows-train probe-device --backend wgpu --gpu-index 0
```

### Inference Engine (`bellows-llama`)

`bellows-llama` keeps its own standalone CMake build:

```sh
cmake -S bellows-llama -B bellows-llama/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=Apple \
  -DGGML_ACCELERATE=ON \
  -DTOSH_ENABLE_DYNAMIC_MOE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_CXX_FLAGS="-DTOSH_VERSION=0.89.0"

cmake --build bellows-llama/build -j
```

See [bellows-llama/README.md](bellows-llama/README.md) and [bellows-llama/docs/optimization-matrix.md](bellows-llama/docs/optimization-matrix.md) for verified inference benchmarks across 18 dense and MoE models.

## Documentation

- [docs/architecture.md](docs/architecture.md) - Component boundaries, build decoupling, and workspace conventions
- [docs/reports/T0_single_die_vega_burn.md](docs/reports/T0_single_die_vega_burn.md) - T0 single-die Vega II causal transformer training proof
- [docs/reports/T1_burn_fusion_autotune.md](docs/reports/T1_burn_fusion_autotune.md) - T1 Burn `fusion` x `autotune` 2x2 factorial scaling report
- [bellows-llama/docs/optimization-roadmap.md](bellows-llama/docs/optimization-roadmap.md) - Inference optimization and control-plane roadmap
