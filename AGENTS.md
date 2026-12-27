# Instructions for bellows

`bellows` is the unified monorepo for our local inference, training, hardware telemetry, and future serving/control-plane stack targeting Intel Mac Pro (`MacPro7,1`, 4x AMD Radeon Pro Vega II Duo `gfx906`, Metal wave64) and Linux GPU servers.

If `AGENTS.local.md` exists at the repository root, read it. It holds local user instructions (git-ignored) and takes precedence over this file.

For C++/ObjC++/Metal/CMake inference work inside `bellows-llama/`, also read [bellows-llama/AGENTS.md](bellows-llama/AGENTS.md).

---

## Repository Layout

- `bellows-llama/`: C++/ObjC++/Metal inference engine (standalone CMake build, imported from `malzzz/bellows-server` at `6edb92360`).
- `crates/bellows-hw/`: Zero-Burn Rust crate for MacPro7,1 / Vega II hardware discovery, `ioreg` per-die telemetry, XGMI hive topology, and benchmark summary stats.
- `crates/bellows-train/`: Burn-based Rust training crate and CLI (`burn = "=0.22.1"`, opt-in `fusion` and `autotune` features via `burn-cubecl`).
- `docs/`: Cross-component architecture notes ([docs/architecture.md](docs/architecture.md)) and training reports (`docs/reports/`).
- `experiments/`: Excluded from the root Cargo workspace for isolated prerelease/spike crates so they never affect root `Cargo.lock`.
- `data/`, `runs/`, `artifacts/`: Git-ignored local datasets, checkpoints, and raw run outputs.

---

## Git and Workflow Rules

- Ask the user for confirmation before each of these actions: `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- Keep commits concise and focused on one logical change.
- Before committing, check `git status`, `git diff --check`, and remove any stray files (notes, debug scripts, logs, temporary outputs). Never commit checkpoints, datasets, or raw run artifacts under `data/`, `runs/`, or `artifacts/`.
- Use strictly ASCII characters in code, comments, and docs (avoid emdashes, unicode arrows, multiplication signs, or ellipses; use `-`, `->`, `x`, `...`).

---

## Hardware and Testing Rules (MacPro7,1 / 4x Vega II Duo)

- Run ALL GPU workloads (inference AND training) strictly sequentially. Never run two GPU processes concurrently.
- Be aware that backend integer GPU indices differ across stacks and modes:
  - In `bellows-llama` (Metal), `MTLCopyAllDevices()` (used by `GGML_METAL_DEVICES=4`, `GGML_METAL_DEVICE_INDEX`, `GGML_METAL_DEVICE_LIST`, and `tools/bellows-gpu-run map`) enumerates `MTL0=0x0000000100000c47` (headless), `MTL1=0x0000000100000c3e` (DISPLAY), `MTL2=0x0000000100000c46` (headless), `MTL3=0x0000000100000c41` (headless). When no `GGML_METAL_DEVICE_*` env var is set, `MTLCreateSystemDefaultDevice()` binds logical `MTL0` to the display die (`0x0000000100000c3e`). Always pin single-die runs via `tools/bellows-gpu-run` or `GGML_METAL_DEVICE_INDEX=3` (`0x0000000100000c41`), and corroborate with `TOSH_LAB_REGISTRY=1`.
  - In `bellows-train` (`wgpu`), `DiscreteGpu(0)` maps to headless die `0x0000000100000c47` while the display die is `0x0000000100000c3e`. Always corroborate the active die via `IORegistryEntryID` (`bellows-hw` or `tools/bellows-gpu-run map`).
- Sustained chassis power above `1228 W` DC on MacPro7,1 can latch a chassis SMC 1000 MHz clock clamp requiring a cold power cycle. Monitor multi-die runs carefully.
- Never run broad scans over `/Volumes/*` (external mounts can hang).

---

## Rust Workspace Rules

- Keep `bellows-llama` (CMake) and Cargo builds decoupled by default. Never invoke a full `bellows-llama` CMake build from a Rust `build.rs`.
- Protect Cargo feature isolation for A/B training benchmarks: keep `fusion` and `autotune` opt-in on `bellows-train` (routed through optional `burn-cubecl`, not umbrella `burn/fusion`), and build A/B arms explicitly with `-p bellows-train --no-default-features` plus the desired `--features`.
- Before committing Rust changes, run:
  ```sh
  cargo fmt --check
  cargo clippy --workspace --all-targets --locked --offline -- -D warnings
  cargo test --workspace --locked --offline
  ```
  When modifying `crates/bellows-train`, also verify `--features fusion`, `--features autotune`, and `--features fusion,autotune`.
