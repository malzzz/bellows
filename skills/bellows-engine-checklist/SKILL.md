---
name: bellows-engine-checklist
description: Mandatory integration, verification, and promotion checklist for moving standalone kernels into bellows-llama or bellows-train, covering TOSH_*_DISABLE toggles, MTL_DEBUG_LAYER=1, hits > 0 dispatch verification, mutation checks, llama-server top-K KL validation (kl_check.py), and INTAKE/PILOT/COMPARE schema handoffs (handoff_check.py).
---

# Bellows Engine Integration Checklist (`INTAKE -> PILOT -> COMPARE`)

Follow this checklist whenever promoting an optimized kernel (from a standalone Ralph Loop micro-judge or manual campaign) into `bellows-llama` or `bellows-train`. No candidate is accepted without passing every applicable gate below.

## 1. Stage 0 - Index & `INTAKE.json` (Offline Provenance & Contract Audit)

Before editing engine source code, verify the frozen judge record:
1. Run `tools/handoff/handoff_check.py index --ledger <ledger.csv> --solutions <candidates_dir>` to verify every candidate file SHA-256 matches a `status=pass` row in the append-only `ledger.csv`.
2. Audit the candidate contract offline:
   - **Alignment & bounds:** Non-multiple-of-tile tails (`M`, `N`, `K`, `n_kv`, `n_batch`), non-contiguous / padded strides (`nb[1..3]`, `lda/ldb/ldc`), 4B/16B buffer offset alignment, empty/zero-size dimensions, multi-stream / broadcast dimensions.
   - **Precision & selection contract:** Strict FP32 (`rel_l2 <= 1e-5` vs FP64 + central FD `< 1e-4`) for `bellows-train`; exact `test-backend-ops` tolerance (e.g., `NMSE <= 1e-6` + exact `-inf` mask preservation) for `bellows-llama`. For `LIGHTNING_INDEXER` promotion, require Judge v2 (`tools/ralph/judges/lightning_indexer_v2/`) and `handoff_check.py --require-v2` with zero non-tied top-2048 selection substitutions on deterministic strict fixtures and zero mask/parity violations; keep top-2048 attention selection checks strictly separate from vocabulary top-K KL.
   - **Wave64 & PSO safety:** `threadExecutionWidth == 64`, `th_max` verified with no silent VGPR spill cliff, LDS within 64 KiB/CU budget, zero `zmm` instructions in x86 CPU kernels.
3. Write `INTAKE.json` and validate:
   ```sh
   python3 tools/handoff/handoff_check.py intake --intake INTAKE.json --ledger ledger.csv
   ```

## 2. Stage 1 - `PILOT.json` (Default-Reversible Integration & Hard Correctness)

Wire the kernel into the engine behind a clean reversible toggle and verify all five pilot invariants:

1. **Mandatory Reversible Toggle (Same-Binary A/B):**
   - `bellows-llama`: expose `TOSH_<FEATURE>_DISABLE=1` (read once per context/graph or via existing `TOSH_ENV` pattern; verify `OFF` cleanly falls back to the exact prior path with `0` extra splits/allocs).
   - `bellows-train`: expose CLI/env mode toggle (e.g., `--linear-backend stock|<mode>` / `BELLOWS_*`), preserving Cargo feature isolation (`--no-default-features --features ...`, zero contamination on stock control).
2. **`MTL_DEBUG_LAYER=1` Zero-Warning Pass:**
   - Run targeted GPU tests under `tools/bellows-gpu-run run --profile llama -- env MTL_DEBUG_LAYER=1 ...` (including `{0,0,0}` indirect dispatches, non-aligned offsets, and tail tiles). Any Metal validation warning is a hard FAIL.
3. **`hits > 0` Dispatch Proof (No Silent Dead Code):**
   - Prove the new path actually executed on the target shapes:
     - `bellows-llama`: `GGML_METAL_FUSION_DEBUG=1`, `TOSH_MOE_PROFILE=1`, `TOSH_MGPU_TRACE=1`, or `-lv 5` pipeline load logs showing the exact pipeline name, `th_max`, and hit count `> 0` with `0` unexpected CPU fallbacks and `0` extra graph splits.
     - `bellows-train`: steady dispatch counters (`fwd/dx/dw/swp/sk`) matching expected layer count with `stock_fallbacks == 0` and `wgpu_metal_async_error_count == 0`.
4. **Targeted Regression Suites:**
   - `bellows-llama`: narrow explicit `test-backend-ops -o <OP> -p <PATTERN>` (always pass `-o` and `-p`), `test-metal-graph-optimize`, `test-llama-archs` (target arches, 1-die and 4-die if TP affected), `test-backend-allreduce` (if collectives touched), `test-moe-routing` (if MoE touched), `test-c`.
   - `bellows-train`: `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`, `cargo test --workspace --locked --offline`, plus `--features fusion`, `--features autotune`, `--features fusion,autotune` (and `--features mps-linear` / `metal` if touched), plus Checks 1-4 sequentially on `DiscreteGpu(0)`.
5. **Mutation Check (Kill-the-Mutant Proof):**
   - Temporarily inject at least one realistic fault in the new guard or kernel (e.g., break a bounds/alignment guard, flip an accumulator sign, disable a state reset, or skip a tail element) and confirm your new regression test **FAILS**. Revert the mutant and re-run green. Record the killed mutant description in `PILOT.json`.
6. Write `PILOT.json` and validate:
   ```sh
   python3 tools/handoff/handoff_check.py pilot --pilot PILOT.json --intake INTAKE.json
   ```

## 3. Stage 2 - `COMPARE.json` (Lossless KL Validation + Paired A/B + Safety)

1. **Automated Lossless Top-K KL Check (`bellows-llama`, `tools/kl/kl_check.py`):**
   - Start baseline `llama-server` (`TOSH_<FEATURE>_DISABLE=1`) under `tools/bellows-gpu-run` and record reference top-K (`K=20`) logprobs on deterministic prompt suites:
     ```sh
     python3 tools/kl/kl_check.py record \
       --base-url http://127.0.0.1:8080 --prompts prompts.json \
       --n-predict 64 --top-k 20 --out runs/kl/ref.json
     ```
   - Restart the **same binary** with the feature ENABLED (no `_DISABLE`), then run teacher-forced scoring (`score`, zero autoregressive drift via prefix-stepped `cache_prompt=true` `n_predict=1`), prefill/extend probing (`score --mode extend`), free-decode alignment (`align`), and cross-teacher-forcing (`xtf` - baseline scores candidate's free trace to audit any 1-ULP greedy tie-breaks via top-1 hit rate, mean NLL, and KL/TV):
     ```sh
     python3 tools/kl/kl_check.py score \
       --base-url http://127.0.0.1:8080 --ref runs/kl/ref.json \
       --out runs/kl/cand_score.json --max-mean-kl 0.005 --max-p99-kl 0.05 --max-tv 0.05
     ```
   - Inspect `mean_kl`, `p99_kl`, `max_kl`, `mean_tv`, `max_tv`, `top1_match_rate`, `mass_covered`, and first divergence position. Note that truncated top-K KL/TV lower bounds cannot certify full-distribution equality (label `truncated_lower_bound_only: true` in `COMPARE` v2 and pair with operator-specific checks such as top-2048 attention selection and held-out perplexity). Lossless kernel optimizations on the same precision should show `mean_kl < 1e-4..1e-3` and near-100% top-1 agreement (investigate any outlier token before accepting).
   - Complement with greedy `--temp 0` (`llama-completion -no-cnv < /dev/null`) and 3-chunk PPL sanity when altering accumulation precision.
2. **Paired Alternating A/B Benchmarks (Same Binary, Cooled, Guarded):**
   - Run `>= 2` alternating pairs (`OFF -> ON -> OFF -> ON`) through `tools/bellows-gpu-run --cool-to ... --power-log ...`.
   - Verify: zero AppleSMC guard trips (`max_power_w < 1120`, `max_temp_c < 82`), `0.00 MiB` unexpected VRAM delta, zero decode regressions when optimizing prefill (and vice versa), and real wins across the 3-cell gate (single stream, multi-slot @ depth, verify @ depth).
3. Write `COMPARE.json` and validate:
   ```sh
   python3 tools/handoff/handoff_check.py compare --compare COMPARE.json --pilot PILOT.json
   ```
4. **Documentation & Cleanliness Before Commit:**
   - Update `bellows-llama/docs/optimization-matrix.md` and `bellows-llama/README.md` (or `docs/reports/` for training).
   - Check `git status`, `git diff --check`, strictly ASCII characters, and zero stray files under tracked directories.
