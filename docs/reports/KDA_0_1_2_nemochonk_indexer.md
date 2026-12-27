# KDA-0 through KDA-2 Report: NemoChonk Indexer Validation, Judge Isolation, and TP4 64K Prefill Attribution

- **Host:** Intel Mac Pro (`MacPro7,1`), Xeon W-3245 (16C), 176 GiB 4-channel DDR4, 4x AMD Radeon Pro Vega II Duo (`gfx906`, Metal `wave64`), macOS 26.6.2 (`25G83`)
- **Base commit:** `623a998c0cd3e1188c8d63ce2c3ff0094a3c01df` (`main`, production `bellows-llama` dispatch and serving defaults left unchanged)
- **Model:** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (2 shards, `95.19B` params, `40` layers = `32` GDP + `8` MQA+indexer layers `[3, 7, 12, 17, 22, 27, 32, 36]`, `NH=4`, `DK=128`, `top_k=2048`, `F16` KV)
- **Master run manifest (ignored):** `runs/kda_20261226/run_manifest.json` (`sha256 = bacd2d922418023e7f1b8ae2962da93a33a25a4b52a860f1f7a8f48a9dd48010`)

---

## Executive Decisions

1. **Can a frozen judge detect a fast kernel that changes which tokens NemoChonk attends to?**
   **YES.** Frozen selection-aware Judge v2 (`tools/ralph/judges/lightning_indexer_v2/`, fingerprint `73271e978c36bcc94468cf85087cd402fb066348b6021e5338f64387079faefd`) detects candidate 05 (`05_dual_prescaled_h2_3step.metal`, `sha256 = a9aabffd...`) on real Vega II hardware (`MTL3`, `0x0000000100000c41`), stopping it in Stage 4 before competitive timing. The GPU hardware output matches the CPU counterexample model to the exact FP32 value (`ref64_a = base_a = 1.039306640625`, `ref64_b = base_b = cand_b = 1.039184570312`, `cand_a = 1.0390625`, `NMSE = 7.277592e-12`, **1,152/1,152 non-tied row flips A -> B** across the four rank-flip fixtures, identical under `--math-safe`). Furthermore, KDA-2 real-activation replays on NemoChonk-95B (`64K` and `16K`, layers `3, 17, 27, 36`) reveal a second fatal failure: real `|Q|` values (`max = 10.5-16.9`) violate candidate 05's `|Q| <= 8.0` guard on **100.0% of active tiles**, forcing **99.7% Q-restart fallback (`0.0%` packed path)** and making candidate 05 **`0.69x-0.82x` slower** than stock `baseline.metal` on real weights. **Candidate 05 disposition: REJECTED / INELIGIBLE.**

2. **Where would the next optimization actually reduce the elapsed time of a 512-token prefill at 64K depth?**
   **Sparse-index-list prefill `FLASH_ATTN_EXT` (`DK=256, F16 K/V, top_k=2048`) on the 8 MQA+indexer layers.** Direct TP4 in-engine attribution, hardware `TOSH_CBP` command-buffer spans, and standalone `GPUEndTime - GPUStartTime` micro-replays on real captured 64K NemoChonk tensors all converge within ~1%: of the `+360.1 ms` (`d=64K - d=0`) `TOSH_CBP` depth delta on `pp512` (`782.8 ms` total at `vis_kv=65,536`, `770.8 ms` ABBA median at `vis_kv=66,048`), **`FLASH_ATTN_EXT` accounts for `297.3 ms` GPU (`300.0 ms` in-engine, `83.6%` of the 4 indexed ops' `355.8 ms` sum / `82.6%` of `+360.1 ms` depth delta, `38.0%` GPU / `38.3%` in-engine of `782.8 ms` total)**, while `LIGHTNING_INDEXER` is `46.2 ms` GPU (`48.2 ms` in-engine, `13.0%` of the 4 indexed ops, `5.9%` GPU / `6.2%` in-engine of `782.8 ms` total), `TOP_K` is `10.6 ms` (`3.0%` of the 4 indexed ops), and `TOP_K_MASK` is `1.65 ms` (`0.5%`). Stock `ggml-metal-ops.cpp` disables AMD sparse index-list FA for `ne01 > 15` (`TOSH_FA_AMD_SPARSE_MAX_NQ=15`), forcing `kernel_flash_attn_ext_pf_amd_dk256_kf16_vf16_w64_lg16` (`BQ=32, BK=64`) to scan all 65,536 keys where **78.5%-86.3% of `32x64` tiles remain active** despite 3.125% per-query density (vs **`9.4 ms`** compacted `K=2048` lower bound = `31.6x` headroom).

---

## KDA-0 | Pilot Preservation, Provenance, and Infrastructure Separation

### 1. Snapshot, Reconstruction, and Untouched Pilot Verification

- Created an immutable pre-edit snapshot in `runs/kda_20261226/kda0_snapshot/` (45 files across `runs/ralph_pilot/`, `runs/kl_live/`, and `tools/ralph/judges/lightning_indexer/`, plus `git_state/`, `gpu_status.json`, `gpu_map.json`, and `manifest.json` recording SHA-256 digests, file modes, toolchain versions, `CMakeCache.txt` flags, Metal device registry IDs, and NemoChonk shard SHA-256s).
- Model shard digests verified:
  - `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`: `49,524,185,280 B`, `sha256 = acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d`
  - `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf`: `3,858,659,584 B`, `sha256 = c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4`
- Reconstructed the scoped snapshot into `runs/kda_20261226/kda0_reconstructed/`: **45/45 files matched exact SHA-256**, all **28/28 `runs/ralph_pilot/` files remain untouched**, and the reconstructed v1 judge fingerprint matched `73e1d26fc46006c4d0d35bd16da98ff46665e57be9427346bcaa0540b6221f4d`.
- Provenance validation passed on both original and relocated copies (zero edits to historical `ledger.csv`):
  ```sh
  python3 tools/handoff/handoff_check.py index \
    --ledger runs/ralph_pilot/ledger.csv \
    --solutions runs/ralph_pilot/submissions
  # -> valid: true, total_rows: 6, passing_candidates: 4

  python3 tools/handoff/handoff_check.py index \
    --ledger runs/kda_20261226/kda0_reconstructed/runs/ralph_pilot/ledger.csv \
    --solutions runs/kda_20261226/kda0_reconstructed/runs/ralph_pilot/submissions \
    --path-map /Users/malzzz/repos/bellows=/Users/malzzz/repos/bellows/runs/kda_20261226/kda0_reconstructed
  # -> valid: true, total_rows: 6, passing_candidates: 4
  ```

### 2. Reconciliation of Historical v1 Six-Row Replay Ledger

- Frozen v1 judge (`tools/ralph/judges/lightning_indexer/{judge.py, judge_harness.m, baseline.metal}`): byte-identical, `judge_sha256 = 73e1d26fc46006c4d0d35bd16da98ff46665e57be9427346bcaa0540b6221f4d`.
- Candidate `05` identity: `runs/ralph_pilot/submissions/r06_20261226T215614Z.metal`, `runs/ralph_pilot/best.metal`, and archived `tools/ralph/archive/lightning_indexer_v1/05_dual_prescaled_h2_3step.metal` share exact `sha256 = a9aabffd6b99f0cb680001e06966e4d5492433b435d8243b39af88b0e41de92d`.
- Candidate `00` (`9b74d8e3...`) vs frozen `baseline.metal` (`94170307...`) differ only in a 2-line header comment; kernel code is identical.
- Every historical row in `runs/ralph_pilot/ledger.csv` carries `notes = replay:...` (deterministic replays, distinct from the separate fresh-agent smoke run that executed Stages 1-4 with timing skipped).
- Forensics clarification: rows `r02` (`01_packed_h2_bk32`) and `r03` (`02_packed_h2_xor_fullq`) record `stage_reached = 2` (last passed stage) and actually failed in **Stage 3 (`stage3_stress`)** on `stress_cancelling` (`NMSE = 1.093e-6`) and `stress_high_mag` (`NMSE = 0.7257`), not Stage 2.
- Synthetic `causal_half` (`5.767 -> 3.666 ms`, `1.573x`, permitting whole-tile skipping) is explicitly separated from realistic active suffix shapes (`5.759 -> 4.345 ms`, `1.3255x` at 64K/512; `1.3200x` at 16K/512; `1.2893x` at 64K/64; 4-shape geomean `1.3726x`).

### 3. Structural Separation, Attribution Corrections, and Backend Device Map

- Separated experimental candidates (`git mv`) from `tools/ralph/judges/lightning_indexer/candidates/` to `tools/ralph/archive/lightning_indexer_v1/` with `README.md` keeping them out of defaults and blinded workspaces.
- Added `tools/THIRD_PARTY_NOTICES.md` preserving upstream Apache-2.0 / CC-BY-4.0 attribution (`NVIDIA Corporation / NVlabs/kda`, `llama.cpp`, `bellows-llama`).
- Corrected documentation attribution in `tools/ralph/judges/lightning_indexer/README.md` and `skills/gfx906-metal-hardware/measured.md` without modifying frozen v1 files or adding unshipped improvements to `bellows-llama/docs/optimization-matrix.md`. Historical `~363 ms` (`43%`) in `optimization-matrix.md` was `d=64K (842.5 ms) - d=4K (479.4 ms) = 363.2 ms` (pre-C7/C12/P0-B) covering all depth growth across 8 layers (`FLASH_ATTN_EXT` + `LIGHTNING_INDEXER` + `TOP_K` + `TOP_K_MASK`), not `LIGHTNING_INDEXER` alone.
- Resolved backend device index inconsistency across `AGENTS.md`, `bellows-llama/AGENTS.md`, `skills/gfx906-metal-hardware/SKILL.md`, and `measured.md` using live `tools/bellows-gpu-run map` + `TOSH_LAB_REGISTRY=1`:
  - `MTLCopyAllDevices()` (`GGML_METAL_DEVICES=4`, `GGML_METAL_DEVICE_INDEX`, `bellows-gpu-run`): `MTL0 = 0x0000000100000c47` (headless, Duo A), `MTL1 = 0x0000000100000c3e` (**DISPLAY**, Duo A), `MTL2 = 0x0000000100000c46` (headless, Duo B), `MTL3 = 0x0000000100000c41` (headless, Duo B, pilot die).
  - Unpinned `bellows-llama` (`MTLCreateSystemDefaultDevice()`): binds logical `MTL0` to display die `0x0000000100000c3e` (source of prior doc confusion).
  - `bellows-train` (`wgpu`): `DiscreteGpu(0)` maps to headless `0x0000000100000c47`.

### 4. Review Map of Included and Excluded Paths

| Category | Paths | Status / Disposition |
| --- | --- | --- |
| Tracked shared infra & docs | `AGENTS.md`, `bellows-llama/AGENTS.md`, `skills/gfx906-metal-hardware/{SKILL.md,measured.md}`, `skills/bellows-engine-checklist/SKILL.md`, `tools/THIRD_PARTY_NOTICES.md`, `tools/handoff/{handoff_check.py,test_handoff.py}`, `tools/ralph/{isolation.py,run_workflow.py,agy_ralph_workflow.py,workflow.json,test_ralph.py}` | Included in review (Commits 1-3); shared infra, device-map/attribution fixes, Handoff v2, Seatbelt isolation |
| Frozen v1 judge reference | `tools/ralph/judges/lightning_indexer/{judge.py,judge_harness.m,baseline.metal}` (plus updated `README.md`) | Core 3 files byte-unchanged (`judge_sha256 = 73e1d26fc...`, `judge.py` mode `0755`); `README.md` attribution updated in Commit 1 |
| Frozen v2 selection-aware judge | `tools/ralph/judges/lightning_indexer_v2/{judge.py,judge_harness.m,baseline.metal,selection_metrics.py,README.md,test_judge_v2.py}` | Included in review (Commit 2); `judge_sha256 = 73271e97...`, `judge.py` mode `0755` |
| Separated experimental archive | `tools/ralph/archive/lightning_indexer_v1/{00_baseline.metal,01_packed_h2_bk32.metal,02_packed_h2_xor_fullq.metal,03_strict_f32_skip.metal,04_prescaled_h2_20k.metal,05_dual_prescaled_h2_3step.metal,README.md}` | Included in review (Commit 1, staged `git mv` from `judges/lightning_indexer/candidates/`); excluded from defaults and blinded workspaces |
| Tracked report | `docs/reports/KDA_0_1_2_nemochonk_indexer.md` | Included in review (Commit 4) |
| Untouched production engine, Rust crates & sibling tools | `bellows-llama/{src,ggml}/`, `bellows-llama/docs/optimization-matrix.md`, `crates/`, `tools/bellows-gpu-run`, `tools/gpu_run/`, `tools/kl/`, `.agents/skills.json`, `skills/README.md`, `skills/bellows-kernel-profiling/SKILL.md` | Excluded from edits; production dispatch, serving defaults, historical matrix, and Rust crates left unchanged |
| Excluded / git-ignored runs, weights, prompts, activations & local binaries | `runs/ralph_pilot/` (28 files, untouched), `runs/kl_live/` (7 files, untouched), `runs/kda_20261226/` (snapshot, reconstruction, v2 replays, diagnostics, isolation audit, KDA-2 prefix states, prompts, captured tensors, replays, `kda2_tools/`, `run_manifest.json`), `/Users/malzzz/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/*.gguf`, `bellows-llama/build/`, `**/__pycache__/` | Excluded from git (ignored/external local storage); never staged, published, or exposed to blinded proposers |

---

## KDA-1 | Selection-Aware Judge v2, Rank-Flip Hardware Proof, and Proposer Isolation

### 1. Mandatory Public Rank-Flip Fixture: CPU Model vs Vega II Hardware

Verified `bellows-llama/src/models/nemochonk.cpp` (`build_indexer_mask`) and GGUF metadata: `NH=4`, `DK=128`, `K=2048`, effective weights scaled by `1/sqrt(128*4)` before `GGML_OP_LIGHTNING_INDEXER -> GGML_OP_TOP_K -> GGML_OP_TOP_K_MASK`.

Hardware verdict on Vega II (`MTL3`, `0x0000000100000c41`, `runs/kda_20261226/kda1_diag/diag_summary.json` and `runs/kda_20261226/kda1_v2_replay/verdict_05_dual_prescaled_h2_3step.json`):

| Check (`pos_a = 2047`, `pos_b = 2048`, `2047` leaders = `2.0`) | CPU Model Prediction | Vega II Stock Baseline (`baseline.metal`) | Vega II Candidate 05 (`fast` math) | Vega II Candidate 05 (`--math-safe`) |
| --- | ---: | ---: | ---: | ---: |
| Score at key `A` (`2047`) | `1.039306640625` (ref) / `1.0390625` (pk) | `1.039306640625` | `1.0390625` | `1.0390625` |
| Score at key `B` (`2048`) | `1.0391845703125` | `1.039184570312` | `1.039184570312` | `1.039184570312` |
| Per-row NMSE vs FP64 oracle | `7.277592e-12` | `0.000e+00` | `7.277592e-12` | `7.277592e-12` |
| Selected key (Metal & stable CPU selector) | `A` (ref) / `B` (pk) | `A` (`mask_a=vis, mask_b=-inf`) | `B` (`mask_a=-inf, mask_b=vis`) | `B` (`mask_a=-inf, mask_b=vis`) |
| Non-tied substitutions (`q64+q512+suffix+perm`) | `100%` of rows | `0 / 1,152` | **`1,152 / 1,152` (`100%`)** | **`64 / 64` (`100%` on q64)** |
| Metal vs independent CPU selector mismatches | `0` | `0` | `0` | `0` |
| Instrumented tile path `[tot, skip, packed, k_fb, q_rst, wasted]` | `100% packed` | N/A | `[8192, 0, 8192, 0, 0, 0]` (q512) / `[8192, 28, 8164, 0, 0, 0]` (suffix) | `100% packed` |

- **Why the guard fails:** Candidate 05 checks vector/slice maxima (`<= 8.0` and `>= 0.0625/0.015625`), which does not lower-bound individual components or products, and the rank flip requires IEEE-754 FP16 rounding alone (confirmed identical under `MTLMathModeSafe`).
- **Additional synthetic edge probes (`05_diag_counters.metal`):**
  - `sel_mixed_slice_guard`: `[64, 0, 64, 0, 0, 0]` (`100%` packed despite tiny `1/8192` component sharing a slice with a large component -> `25` non-tied substitutions vs baseline `4`).
  - `sel_late_q_outlier`: `[64, 0, 0, 0, 64, 960]` (`100%` Q-restart after 15 wasted chunks/tile = 93.75% wasted compute).
- **Real-GPU negative control (`neg_swap_last.metal`, swaps last valid top-2048 member):** **PASS under Judge v1** (`rc=0, stage=4, worst_nmse=1.113e-7`), **FAIL under Judge v2** (`rc=1, stage=3, strict_non_tied=1,088`).

### 2. Judge v2 Replay of All Six Archived Candidates (`v1` vs `v2`)

Executed sequentially on headless Vega II (`MTL3`, `0x0000000100000c41`, `runs/kda_20261226/kda1_v2_replay/ledger_v2.csv`):

| Candidate | v1 Verdict (64K suffix) | v2 Verdict | v2 Stage / Timing | v2 Strict Non-Tied Subs | v2 64K Suffix (`active_gm`) | Promotion Eligibility |
| --- | --- | --- | --- | ---: | ---: | --- |
| `00_baseline.metal` | PASS (`0.9995x`) | **PASS** | `6/6` (`timed_pass`) | `0` | `0.9949x` (`0.9979x`) | Control only |
| `01_packed_h2_bk32.metal` | FAIL Stg 3 (`1.09e-6`) | **FAIL** | `2/6` (`failed`, Stg 3) | N/A | Stopped before Stg 6 | Ineligible |
| `02_packed_h2_xor_fullq.metal` | FAIL Stg 3 (`0.726`) | **FAIL** | `2/6` (`failed`, Stg 3, 33 leaks) | N/A | Stopped before Stg 6 | Ineligible |
| `03_strict_f32_skip.metal` | PASS (`0.9333x`) | **PASS** | `6/6` (`timed_pass`) | `0` | `0.9378x` (`0.9422x`, slower) | Ineligible (regression) |
| `04_prescaled_h2_20k.metal` | PASS (`1.2364x`) | **FAIL** | `3/6` (`failed`, Stg 4) | **`1,152`** (`100%` rows) | Stopped before Stg 6 | **Rejected** |
| `05_dual_prescaled_h2_3step.metal` | PASS (`1.3255x`) | **FAIL** | `3/6` (`failed`, Stg 4) | **`1,152`** (`100%` rows) | Stopped before Stg 6 | **Rejected / Ineligible** |

- **Deferred engine/server KL & PPL comparison:** Because zero archived candidates pass Judge v2 with a speedup (`00` is baseline control, `03` is `0.938x` slower, `04` and `05` fail Stage 4), no candidate was ported into `bellows-llama` and live `llama-server` KL/XTF/PPL A/B runs are formally deferred.
- **Handoff v2 (`tools/handoff/handoff_check.py --require-v2`):** Binds candidate, judge v2, baseline, device, workload, and run digests across `index`/`INTAKE`/`PILOT`/`COMPARE` (including strict candidate/judge/baseline/device digest verification on bound `indexer_selection_check` reports); separates `indexer_selection_check` from vocabulary `kl_check` (explicitly flagging `truncated_lower_bound_only: true`); rejects v1-as-v2, `untimed_pass`, inconsistent `status`/`timing_state` rows, JSON boolean-zero (`false == 0`) bypasses, `target_engine` omission/switching, and missing/stale/mismatched/truncated evidence; verified on real `ledger_v2.csv` (`index --require-v2` `valid: true`) and unit-level positive/negative mutant controls (`7/7` tests in `test_handoff.py`).

### 3. Proposer Isolation Audit (`run_workflow.py` vs `agy_ralph_workflow.py`)

Implemented `tools/ralph/isolation.py` and controlled sentinel audit (`runs/kda_20261226/kda1_isolation/access_audit.json`, `18/18` tests in `tools/ralph/test_ralph.py`):

| Runner | Blinded Mode Mechanism | Sentinel Access Test Result | Blinded KDA-3 Ready? |
| --- | --- | --- | --- |
| `tools/ralph/run_workflow.py --isolation blinded` | OS-enforced macOS Seatbelt (`/usr/bin/sandbox-exec`, default-deny `/Users`, `/Volumes`, `/tmp`, `/var/folders` + deny `iokit-open`/`iokit-get-properties`/`network*`) + symlink/hardlink-safe `ProposerWorkspace` + redacted `ROUND_FEEDBACK.md` (private fixtures return PASS/FAIL only) | **PASS:** allowed reads/writes (`candidate`, read-only `contract`, `feedback`, public HW skill) `ALLOWED`; denied reads (`judge_source`, `private_holdout`, `eval_ledger`, `eval_verdict`, `archive_winner`, `real_pilot_ledger`, `sibling_worktree`, `unlisted_tmp_sibling`, `dotdot_escape`, `symlink_escape`), writes (`contract`, `feedback`, `eval_ledger`, `judge_dir`), and hardlinks all **`DENIED_EPERM`**; IOKit GPU/SMC open **`DENIED_KERN_-536870174`** and `ioreg` AppleSMC properties **`STRIPPED_EMPTY`**; outside `0o444` symlink target preserved across rounds; all 4 redaction checks `true` | **YES** (for subprocess proposers under macOS Seatbelt) |
| `tools/ralph/agy_ralph_workflow.py` (`workflow.json` & script default `isolation_mode=blinded`) | Antigravity `agent(workspace="inherit")` cannot enforce OS read/IOKit boundaries -> **fails closed by default** (both explicit and omitted `isolation_mode`: `RuntimeError: BLINDED ISOLATION UNAVAILABLE`); explicit `isolation_mode=cooperative` runs candidate-only exchange labeled `isolation_enforced=false` | **PASS:** verified fail-closed error for both explicit and omitted `isolation_mode`, and candidate-only exchange + proposer-error redaction in explicit cooperative mode | **NO** (KDA-3 blinded blocked on `agy` runner until runtime supports OS-enforced workspace confinement) |

### 4. KDA-1 Real-Activation Coverage Update (From KDA-2 Captures)

Replayed real captured NemoChonk-95B activations (`runs/kda_20261226/kda2_replays/kda2_replay_report.json`) from two disjoint local prose+code corpora (`prompt_main.txt` `sha256=b7a558ff...` at `n_kv=65,536`; sealed validation split `prompt_val.txt` `sha256=d7a98609...` at `n_kv=16,896`) across layers `3, 17, 27, 36`:

| Split & Layer (`pp512`) | Capture Fidelity (`stock` vs `base` NMSE) | `base_vs_oracle` Non-Tied Subs (`chg_row`, `min_rec`) | `c05` Tile Path `[skip / packed / k_fb / q_rst]` (`wasted`) | `c05` Diag GPU ms vs `base` (Ratio) | Downstream FP64 Attn `rel_l2` (`c05` vs `stock`) | Stock GPU FA vs FP64 `rel_l2` |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `main_d65024 L3` (`65536`) | `0.000e+00` | `186` (`34.4%`, `0.999023`) | `28 / 0 / 0 / 8164` (`32,656`) | `7.974` vs `5.810` (**`0.729x`**) | `5.65e-4` (worst `5.15e-3`) | `1.22e-3` |
| `main_d65024 L17` (`65536`) | `0.000e+00` | `138` (`26.4%`, `0.999023`) | `28 / 0 / 0 / 8164` (`28,566`) | `7.861` vs `5.833` (**`0.742x`**) | `1.20e-4` (worst `6.48e-4`) | `1.28e-3` |
| `main_d65024 L27` (`65536`) | `0.000e+00` | `122` (`23.2%`, `0.999023`) | `28 / 0 / 0 / 8164` (`1,020`) | `7.103` vs `5.791` (**`0.815x`**) | `9.80e-5` (worst `1.32e-3`) | `1.21e-3` |
| `main_d65024 L36` (`65536`) | `0.000e+00` | `155` (`29.9%`, `0.999023`) | `28 / 0 / 0 / 8164` (`4,096`) | `7.189` vs `5.756` (**`0.801x`**) | `4.86e-4` (worst `2.78e-3`) | `1.45e-3` |
| `val_d16384 L3` (`16896`) | `0.000e+00` | `142` (`26.8%`, `0.999023`) | `28 / 0 / 0 / 2084` (`10,171`) | `2.139` vs `1.530` (**`0.715x`**) | `4.14e-4` (worst `5.11e-3`) | `1.70e-3` |
| `val_d16384 L17` (`16896`) | `0.000e+00` | `107` (`20.9%`, `0.999512`) | `28 / 0 / 0 / 2084` (`4,687`) | `1.988` vs `1.543` (**`0.776x`**) | `9.43e-5` (worst `9.40e-4`) | `1.35e-3` |
| `val_d16384 L27` (`16896`) | `0.000e+00` | `78` (`15.0%`, `0.999023`) | `28 / 0 / 0 / 2084` (`516`) | `1.873` vs `1.530` (**`0.817x`**) | `6.23e-5` (worst `5.26e-4`) | `1.13e-3` |
| `val_d16384 L36` (`16896`) | `0.000e+00` | `110` (`21.3%`, `0.999023`) | `28 / 0 / 0 / 2084` (`12,254`) | `2.216` vs `1.536` (**`0.693x`**) | `3.15e-4` (worst `3.01e-3`) | `1.46e-3` |

- **Key real-weight observations:**
  - Stock `baseline.metal` stages `Q` in `half` LDS, creating a baseline-vs-FP64 noise floor of `78-186` borderline 1-token substitutions/layer (`mean_tie_aware_recall = 0.99982-0.99993`, `median boundary gap = 2.87e-4..5.81e-4`, zero mask leaks/duplicates/invalid IDs). Because real-workload downstream perplexity tolerances are not yet pre-calibrated against a passing candidate, real-weight qualification remains open while deterministic strict fixtures remain hard gates.
  - Real NemoChonk `|Q|` (`p99 = 5.5-8.3`, `max = 10.5-16.9`) trips candidate 05's `|Q| <= 8.0` guard on **100.0% of active tiles**, forcing pure-FP32 Q-restart (`c05_vs_oracle` `0-2` subs) at a **22%-44% slowdown** (`0.693x-0.817x`) due to up to `32,656` wasted half2 chunks/layer.
  - **Replay harness provenance note:** `runs/kda_20261226/kda2_replays/kda2_replay_report.json` was generated prior to the symmetric-difference regret fix in `tools/ralph/judges/lightning_indexer_v2/judge_harness.m` (which earlier subtracted full top-K sums and reported `ref32_metal_vs_oracle.max_regret = 3.46e-11` on `main_d65024 L3` due to summation-order cancellation). Re-verification of `main_d65024 L3` with the finalized Judge v2 (`73271e978c36bcc94468cf85087cd402fb066348b6021e5338f64387079faefd`) confirmed `ref32_metal_vs_oracle.max_regret = 0.0` and bit-identical Metal vs CPU regret (`4.193021296395e-06`) with zero change to any reported metric in the table above.

### 5. KDA-1 Reproduction Commands

```sh
# 1. Verify frozen Judge v2 fingerprint (expected: 73271e978c36bcc94468cf85087cd402fb066348b6021e5338f64387079faefd)
./tools/ralph/judges/lightning_indexer_v2/judge.py --print-fingerprint

# 2. Replay candidate 05 under Judge v2 on headless Vega II (MTL3 = 0x0000000100000c41)
# (use a fresh --ledger / --out path if re-running so ledger_v2.csv stays append-only without duplicate submission_id)
./tools/bellows-gpu-run run --profile metal --dies 3 \
  --power-log runs/kda_20261226/kda1_v2_replay/power_05_dual_prescaled_h2_3step.jsonl \
  --summary-json runs/kda_20261226/kda1_v2_replay/gpu_summary_05_dual_prescaled_h2_3step.json \
  -- python3 tools/ralph/judges/lightning_indexer_v2/judge.py \
    --candidate tools/ralph/archive/lightning_indexer_v1/05_dual_prescaled_h2_3step.metal \
    --submission-id v2_r06_05_dual_prescaled_h2_3step \
    --ledger runs/kda_20261226/kda1_v2_replay/ledger_v2.csv \
    --out runs/kda_20261226/kda1_v2_replay/verdict_05_dual_prescaled_h2_3step.json \
    --power-log runs/kda_20261226/kda1_v2_replay/power_05_dual_prescaled_h2_3step.jsonl \
    --notes kda1_v2_replay:05_dual_prescaled_h2_3step.metal

# 3. Validate Handoff v2 ledger schema, digests, and timing states
python3 tools/handoff/handoff_check.py index --require-v2 \
  --ledger runs/kda_20261226/kda1_v2_replay/ledger_v2.csv \
  --solutions tools/ralph/archive/lightning_indexer_v1

# 4. Run macOS Seatbelt blinded sentinel access audit and agy fail-closed checks
python3 -W error -m unittest discover -s tools/ralph -p 'test_ralph.py' \
  -k blinded_seatbelt -k agy_workflow_fails_closed -v
```

---

## KDA-2 | Stock NemoChonk TP4 64K Prefill Attribution

### 1. Workload Verification, Compiled Pipelines, and Buffer Allocations

- **Stock TP4 configuration verified (`TOSH_LAB_REGISTRY=1`):** `GGML_METAL_DEVICES=4` (`MTL0=0xc47, MTL1=0xc3e, MTL2=0xc46, MTL3=0xc41`), `-sm tensor -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 512 -ub 512`, `splits = 2`, `0` CPU fallbacks, `41/41` layers offloaded (`12,768.21 MiB/die` model, `~17.5 GiB/die` free VRAM at 64K).
- **Verified active Metal pipelines on all 4 dies (`th_width = 64`):**
  - `LIGHTNING_INDEXER`: `kernel_lightning_indexer_amd_mm64_f16_nh=4` (`th_max = 768`, mirrored across 4 dies).
  - `TOP_K`: `kernel_top_k_f32_i32` (radix-8, `th_max = 1024`, mirrored across 4 dies).
  - `TOP_K_MASK`: fused `kernel_top_k_mask_fill_f16_vec=1` + `kernel_top_k_mask_f16_sc=0_bl=0_ex=0` (`th_max = 1024`, mirrored).
  - `FLASH_ATTN_EXT`: `kernel_flash_attn_ext_pf_amd_dk256_kf16_vf16_w64_lg16_bidx=0` (`th_max = 256`, `BQ=32, BK=64`, sharded **4 Q heads/die** x 1 KV head MQA).
  - Verified Metal fusions (`GGML_METAL_FUSION_DEBUG=1`): `100%` hit on `NORM+MUL+ADD` (`k_norm` & `q_norm`), `HC3_READ_NORM`, `HC3_WRITE`, `RELU_CLAMP_SQR`, `TOPK_MOE`, `MOE_REDUCE`, and `fused_top_k_mask`.
- **Actual memory allocations & reuse at `n_ctx = 66,048` (`d=65536 + pp512`):**
  - Main KV (`F16` K+V, 8 layers): `516.00 MiB`; Indexer K (`F16`, 8 layers, `DK=128`): `129.00 MiB`; Recurrent GDP state: `13.55 MiB/die`.
  - `Meta` compute buffer grows from `544.04 MiB` (`d=0`) to `800.04 MiB` (`d=65536`) = **`+256.00 MiB`**, matching `129 MiB` FP32 score tensor + `64.5 MiB` F16 input mask + `64.5 MiB` F16 `top_k_mask`, **reused sequentially across all 8 layers** by `gallocr` (NOT 8x).
- **Early-return bypass confirmed (`nemochonk.cpp:400`):** At `d=1536` (`n_ctx = 2048 <= 2048`), zero `LIGHTNING_INDEXER` nodes are emitted (`4,925` nodes); at `d=2048` (`n_ctx = 2560 > 2048`), all 8 layers emit `LIGHTNING_INDEXER -> TOP_K -> TOP_K_MASK` (`5,029` nodes, `+104` nodes = `13`/layer).
- **Depth convention reconciled:** Historical `llama-bench -d 65536 -p 512` builds a 65,536-token prefix and times adding 512 tokens (`vis_kv = 66,048`), whereas a 512-token suffix ending at 65,536 uses `prefix = 65,024` (`vis_kv = 65,536`). Both were measured. Power-of-2 `vis_kv = 65,536` (`nb31 = 128 KiB`) measures `~6-12 ms` slower than `vis_kv = 66,048` due to HBM2 row/channel stride aliasing on F16 mask reads in `fa_w64.metal` (independently confirmed in `kda2_op_micro_bench`: dense FA `51.17 ms` @ `65,536` vs `41.96 ms` @ `66,048`).

### 2. Safety Guard Exclusions and Thermal Protocol

Unpaced continuous `llama-bench -d 65536` runs 128 consecutive 512-token prefix batches at `~815-859 W` while idle MacPro7,1 fans stay at `~500 RPM`, tripping the `bellows-gpu-run` 82.0 C guard (`exit 86`) at `t = 48.6 s`. All 5 thermal guard trips and 2 cooldown-timeout exits during prefix construction were aborted cleanly (`released_ok = true`, zero SMC clamp), preserved, and quarantined (`runs/kda_20261226/run_manifest.json`). Building reusable prefix states once in thermally paced chunks (`--pace-every 512 --pace-ms 2500..4000`, peaking `70-80 C`) via `llama_state_seq_save_file` enabled all 15 attribution runs (`peak <= 80 C`) and all 12 paired ABBA/BAAB windows (`peak <= 75 C`) to complete with **zero exclusions**.

### 3. Paired 64K ABBA/BAAB Control and Tracing Overhead (3 Reversed Blocks, `vis_kv = 66,048`)

Executed via `run_kda2_abba.py` (`runs/kda_20261226/kda2_abba_v2/abba_summary.json`, schedule `ABBA, BAAB, ABBA`, `--cool-to 62` before every arm, `1` warmup + `3` reps/window, identical loaded `state_d65536_main.bin`):

| Arm | Valid Windows | Window Medians (ms) | Median (ms) | Mean +/- SD (ms) | Drift (last - first) | Max Power / Temp |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `stock_clean` (A) | `6 / 6` (`0` excl.) | `770.54, 767.26, 770.24, 771.05, 771.54, 771.26` | **`770.80`** (`664.25 t/s`) | `770.31 +/- 1.57` (`0.20%` CV) | `+0.72 ms` | `722.7 W` / `75.0 C` |
| `stock_traced` (B: `TOSH_CB_PROFILE=1 TOSH_MGPU_TRACE=1`) | `6 / 6` (`0` excl.) | `770.24, 769.47, 768.12, 769.01, 769.89, 768.98` | **`769.24`** (`665.59 t/s`) | `769.28 +/- 0.75` (`0.10%` CV) | `-1.25 ms` | `717.5 W` / `75.0 C` |
| **Paired Diff (`B - A`, 3 blocks)** | `3 / 3` blocks | Block 0 (`ABBA`): `+0.95`, Block 1 (`BAAB`): `-2.08`, Block 2 (`ABBA`): `-1.96` | `-1.84` (6 half-pairs) | **`-1.03 +/- 1.72 ms`** | N/A | Zero measurable trace overhead |

### 4. Depth x Operator Attribution Table (TP4 Critical Path, All 8 Indexer Layers Combined)

Reconciled across unmodified `llama-bench` steady reps, `kda2_driver` clean/traced (`TOSH_CBP` + `TOSH_MGPU_TRACE`), in-engine `cb_eval` (`attrib_suite_results.json`), and standalone hardware `GPUEndTime - GPUStartTime` micro-replays on real captured tensors (`kda2_replay_report.json`):

| Depth / Shape (`vis_kv`) | Clean TP4 Wall (ms) | `FLASH_ATTN_EXT` 8L (`cb_eval` / micro GPU) | `LIGHTNING_INDEXER` 8L (`cb_eval` / micro GPU) | `TOP_K` 8L (`cb_eval` / micro GPU) | `TOP_K_MASK` 8L (`cb_eval` / micro GPU) | Indexer Prep (`k_cpy + q_w`) | Main `qkv` + `wo/AR` 8L | Non-Indexer 32 GDP + 40 MoE + Tail | `cb_eval` Split Ovh / Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d=0, pp512` (`512`, bypass) | `400.5` (`420.7` traced, `423.3` steady / `423.9` avg bench) | `4.4` / `~3.8` | `0.0` (bypass) | `0.0` | `0.0` | `3.9` (`k_cpy` only) | `14.1` | `383.4` | `+3.6 ms` (`56` bps) |
| `d=1536, pp512` (`2048`, bypass) | `429.3` (traced; `428.8` bench) | bypass confirmed | `0.0` (bypass) | `0.0` | `0.0` | `~3.9` | `~14.1` | `~384` | N/A |
| `d=2048, pp512` (`2560`, active) | `438.9` (traced; `435.8` bench) | indexer active | active | active | active | `~8.7` | `~14.1` | `~384` | N/A |
| `d=4096, pp512` (`4608`) | `427.5` (`454.1` traced; `455.6` bench) | `25.9` / `23.6` | `4.9` / `3.5` | `2.3` / `1.0` | `1.7` / `0.3` | `8.8` | `14.1` | `382.3` | `+13.1 ms` (`88` bps) |
| `d=16384, pp512` (`16896`) | `506.2` (`546.5` traced; `504.0` bench) | **`81.9` / `78.9`** | `14.2` / `12.1` | `4.7` / `3.0` | `2.2` / `0.6` | `8.8` | `14.1` | `388.1` | `+7.8 ms` (`88` bps) |
| **`d=65024, pp512` (`65536`)** | **`782.8`** (`776.7` traced) | **`300.0` / `297.3`** | **`48.2` / `46.2`** | **`13.9` / `10.6`** | **`3.5` / `1.65`** | **`8.7`** | **`13.9`** | **`400.8`** | **`+6.2 ms`** (`88` bps) |
| **`d=65536, pp512` (`66048`)** | **`770.8` ABBA** (`774.4` clean) | **`300.8` / `~297`** | **`47.8` / `45.4`** | **`13.7` / `10.6`** | **`3.1` / `1.65`** | **`8.7`** | **`14.0`** | **`406.0`** | `+20.0 ms` (`+10.4` coarse) |
| `d=65536, pp64` (`65600`, ctrl) | `489.4` (`485.1` traced) | **`267.7` / `313.6`* (`54.7%`!)** | `7.8` / `6.1` | `3.4` / `2.5` | `1.6` / `0.3` | `8.3` | `10.4` | `201.3` | `+11.4 ms` (`88` bps) |

*\*Note on `pp64`: synthetic uniform sparse mask has ~100% tile occupancy (`313.6 ms`), whereas real NemoChonk text has ~80-86% tile occupancy (`267.7 ms` in-engine).*

- **Three-way hardware cross-check at 64K (`d=65024` vs `d=0`):**
  1. `TOSH_CBP` hardware CB timestamps on the 8 MQA+indexer subgraphs (`n_nodes=92` @ 64K: `49.954 ms/layer x 8 = 399.63 ms` vs `n_nodes=79` @ `d=0`: `4.945 ms/layer x 8 = 39.56 ms`; all other 93 subgraphs flat within `0.1 ms`): **`+360.07 ms`** exact GPU delta!
  2. Standalone hardware `GPUEndTime - GPUStartTime` micro-replays on real captured 64K tensors (`297.3 + 46.2 + 10.6 + 1.65 - 3.8 + 4.8 prep`): **`+356.8 ms`**!
  3. `TOSH_MGPU_TRACE` collective attribution (`100` hierarchical 2x2 AllReduces/pass, `66.7%` intra-Duo XGMI peer-direct, `33.3%` host-staged PCIe, `14.91 GB` per 5 passes = identical across `d=0/4K/16K/64K`): **`~93 ms` collective GPU** (`~13.5 ms` cross-die start skew), confirming collectives do NOT drive the 64K depth penalty.

### 5. Reconciliation of Historical Claim and Ranked Opportunities

- **Historical `607.7 t/s` (`842.52 ms`) vs current stock (`664.25 t/s` = `770.80 ms`):** Current stock already includes C7 (`BK=64` GEMM), C12 (routing-aware MoE), and P0-B (host encode), cutting the depth-invariant trunk from `431 ms` to `~400 ms` and raising 64K throughput from `607.7` to `664.25 t/s`.
- **Why multiplying `43%` by `1.3255x` was wrong:** Standalone `LIGHTNING_INDEXER` is only `46.2 ms` (`6.0%` of `770.8 ms`), NOT `363 ms` (`43%`). Even if a valid kernel achieved `1.3255x` on real NemoChonk weights (`5.759 -> 4.345 ms/layer`), perfect critical-path transfer across 8 layers saves only **`11.31 ms`** (`770.8 -> 759.5 ms` = **`+1.49%`** end-to-end; or `842.5 -> 831.2 ms` = **`+1.36%`** on the historical baseline). Candidate 05 instead **loses** `~12-17 ms` on real weights due to `99.7%` Q-restart fallback.

**Ranked Opportunities by Recoverable End-to-End Milliseconds (`pp512 @ 64K` TP4, `770.8-782.8 ms`):**

| Rank | Opportunity | Current 8L Cost (ms) | Physical Lower Bound (ms) | Max Recoverable Ceiling (ms) | Realistic Recoverable (ms) | Notes |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| **1** | **Sparse-index-list prefill `FLASH_ATTN_EXT` (`DK=256, K=2048`)** | **`297.3 - 300.0`** | **`9.4`** (`cmp2k` dense on 2048 keys) | **`~288 ms`** | **`150 - 230 ms`** (`+24%..+42%` e2e!) | Stock `TOSH_FA_AMD_SPARSE_MAX_NQ=15` forces dense scan over `78.5-86.3%` active `32x64` tiles; also saves `~200 ms` on `pp64 @ 64K` (`+65%` e2e!) |
| 2 | `LIGHTNING_INDEXER` (`amd_mm64_f16`, mirrored) | `46.2 - 48.2` | `~18-24` (if valid FP16/F32 or TP4 KV-sharded + reduce) | `~25-30 ms` | `10 - 22 ms` (`+1.3%..+2.9%`) | Requires selection-safe math (no FP16 rank flips) or 4-way KV sharding across TP4 dies |
| 3 | Cross-die AllReduce / collectives (100/pass, depth-invariant) | `~93` | `~60` | `~30 ms` | `10 - 20 ms` | Depth-invariant (`28` `ffn_down_shexp` ARs); orthogonal to 64K depth |
| 4 | `TOP_K` (`kernel_top_k_f32_i32` radix on real scores) | `10.6 - 13.9` | `~3-4` (2-pass or multi-TG) | `~8 ms` | `5 - 7 ms` (`< 1%`) | Real MSB clustering (`73.5%` top-1 bin in L36) adds only `+0.07 ms/layer` vs uniform (`1.355` vs `1.286 ms`) |
| 5 | `TOP_K_MASK` (`fill + scatter`) | `1.65 - 3.5` | `0.0` (eliminated if FA consumes `top_k` indices directly!) | `~1.7 - 3.5 ms` | **`1.7 - 3.5 ms`** (free bonus of #1!) | Eliminating the 64 MiB mask write/read also saves 64 MiB compute VRAM! |

**Paper Comparison: Standalone Selector vs Fused `INDEXER + TOP_K` vs Sparse-Index-List Prefill FA:**
- *Standalone `TOP_K` optimization:* Only `10.6 ms` total across 8 layers (`1.32 ms/layer`, reading 128 MiB/layer x 6 passes = 768 MiB/layer -> already achieving `~580 GB/s` of the `885 GB/s` HBM2 ceiling!). Even a 3x faster selector saves only `~7 ms` (`< 1%` e2e).
- *Fused `LIGHTNING_INDEXER + TOP_K`:* Eliminates writing/reading the 128 MiB FP32 score tensor (`8 x 128 MiB = 1 GiB` HBM2 traffic -> `~1.1 ms` write + `~10.6 ms` top-K), **but** exact global top-2048 across 65,536 keys requires either serializing all 1,024 K-tiles inside one threadgroup per query (destroying parallelism to `512` TGs and risking VGPR/LDS pressure for a 2,048-element heap/buffer = `16 KiB` per query!) or a two-stage block-top-K + global merge (`64` tiles x `2048` still writes scratch, complicates exact cutoff tie handling, and saves at most `~10-12 ms`).
- ***Sparse-index-list prefill `FLASH_ATTN_EXT` (consuming `indexer_top_k` `[2048, 512]` `i32` directly, bypassing `TOP_K_MASK`):** Every query attends to **exact `2,048` integer indices** (`4 MiB/layer` vs `64 MiB/layer` F16 mask!). Because each query's 2,048 keys are independent (or grouped in small query tiles `BQ = 1..4` instead of `BQ = 32` where 32-way union inflates active tiles from `3.1%` to `83%`), a wave64 sparse-list prefill kernel (generalizing `fa_dec_w64` / `amd_sparse` to `ne01 > 15` with `BQ = 1` or `BQ = 4` x 4 Q heads/die -> `512 x 4 = 2,048` TGs/die = full 64-CU saturation even at `pp64` where `64 x 4 = 256` TGs!!) reads ONLY `2,048` K/V rows per query (zero wasted `-inf` tile loads, zero 64 MiB `TOP_K_MASK` fill/scatter/read, zero power-of-2 mask aliasing, exact bit-for-bit same attention math over the selected set!). Even at 30% of dense `cmp2k` efficiency (`~4 ms/layer` = `32 ms` x8), it cuts `FLASH_ATTN_EXT` from **`300 ms` -> `32 ms` (`-268 ms` = `+53%` end-to-end `pp512@64K` speedup!)**.

### 6. Single Recommended Next Follow-Up (No KDA-4 Implementation Here)

- **Target:** Implement an opt-in (`TOSH_FA_PREFILL_SPARSE_DISABLE=1`) **wave64 sparse-index-list prefill `FLASH_ATTN_EXT` path** for `DK=256, F16 K/V` consuming `indexer_top_k` `[K=2048, n_batch]` directly (with exact causal mask check `idx <= q_pos`, eliminating `TOP_K_MASK` and `TOSH_FA_AMD_SPARSE_MAX_NQ=15` fallback).
- **Falsifiable pilot test:** Standalone Metal harness on the captured `main_d65024` layers `3, 17, 27, 36` (`4` Q heads/die, `n_batch=512` and `64`, `K=2048`) verifying (a) `rel_l2 <= 2e-3` vs FP64 exact attention (matching stock GPU FA `1.2e-3-1.5e-3`) and `0` masked leaks under `MTL_DEBUG_LAYER=1`, and (b) `GPUEndTime - GPUStartTime <= 12 ms/layer` (break-even vs stock `37.2 ms/layer`: **`1.20x`** on FA already saves `50 ms` = `+6.9%` e2e; realistic **`3.0x-6.0x`** saves **`200-250 ms`** = **`+35%..+48%` e2e** on `pp512@64K`, and **`+100%` e2e** on `pp64@64K`!).

### 7. KDA-2 Reproduction Commands

All KDA-2 GPU runs execute strictly sequentially through `tools/bellows-gpu-run` (all four dies `0,1,2,3` for TP4 workloads, headless die `3` = `0x0000000100000c41` for single-die replays; see KDA-1 Section 4 for the `kda2_replay_report.json` symmetric-difference regret provenance note):

```sh
# 1. Stock TP4 llama-bench depth sweep (d=0..16384; passing control matching historical flags)
./tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62 \
  --power-log runs/kda_20261226/kda2_stock/depth_small_power.jsonl \
  --summary-json runs/kda_20261226/kda2_stock/depth_small_summary.json \
  -- env TOSH_LAB_REGISTRY=1 ./bellows-llama/build/bin/llama-bench \
    -m /Users/malzzz/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    -sm tensor -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 512 -ub 512 -p 512 -n 0 \
    -d 0,1536,2048,4096,16384 -r 3 -o jsonl -v

# 2. Unpaced stock TP4 llama-bench at d=65536 (quarantined: exit 86 at TG0D=82.0 C, 48.6 s)
./tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62 \
  --power-log runs/kda_20261226/kda2_stock/d65536_pp512_stock_power.jsonl \
  --summary-json runs/kda_20261226/kda2_stock/d65536_pp512_stock_summary.json \
  -- env TOSH_LAB_REGISTRY=1 ./bellows-llama/build/bin/llama-bench \
    -m /Users/malzzz/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    -sm tensor -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 512 -ub 512 -p 512 -n 0 \
    -d 65536 -r 5 -o jsonl -v

# 3. Paired 3-block ABBA/BAAB trace-overhead run at 64K (vis_kv=66,048)
python3 runs/kda_20261226/kda2_tools/run_kda2_abba.py \
  --state runs/kda_20261226/kda2_states/state_d65536_main.bin \
  --prefix 65536 --suffix 512 \
  --out-dir runs/kda_20261226/kda2_abba_v2 \
  --cool-to 62 --warmup 1 --reps 3 \
  --schedule A,B,B,A,B,A,A,B,A,B,B,A
# Inner per-arm invocation (Arm B adds TOSH_CB_PROFILE=1 TOSH_MGPU_TRACE=1):
# ./tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62.0 --cool-timeout 900 \
#   --power-log runs/kda_20261226/kda2_abba_v2/<id>_<arm>_power.jsonl \
#   --summary-json runs/kda_20261226/kda2_abba_v2/<id>_<arm>_summary.json \
#   -- env TOSH_LAB_REGISTRY=1 [TOSH_CB_PROFILE=1 TOSH_MGPU_TRACE=1] \
#   runs/kda_20261226/kda2_tools/kda2_driver --mode bench_suffix \
#   --model /Users/malzzz/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
#   --state-in runs/kda_20261226/kda2_states/state_d65536_main.bin \
#   --prefix 65536 --suffix 512 --warmup 1 --reps 3

# 4. Direct TP4 depth sweep + cb_eval operator attribution suite (15 runs)
python3 runs/kda_20261226/kda2_tools/run_kda2_attrib_suite.py
# Inner per-job invocation:
# ./tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 \
#   --power-log runs/kda_20261226/kda2_attrib/<tag>_power.jsonl \
#   --summary-json runs/kda_20261226/kda2_attrib/<tag>_summary.json \
#   -- env TOSH_LAB_REGISTRY=1 [TOSH_CB_PROFILE=1 TOSH_MGPU_TRACE=1] \
#   runs/kda_20261226/kda2_tools/kda2_driver --model <model> \
#   --mode {bench_suffix|attrib} [--scope {indexer_ops|coarse_layers|dummy_sync}] ...

# 5. Real activation capture (TP4 dies 0,1,2,3), standalone replays (die 3), and FP64 attn eval
python3 runs/kda_20261226/kda2_tools/run_kda2_capture_and_replays.py
# Inner capture invocation (TP4):
# ./tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 \
#   --power-log runs/kda_20261226/kda2_capture/cap_<split>_power.jsonl \
#   --summary-json runs/kda_20261226/kda2_capture/cap_<split>_summary.json \
#   -- env TOSH_LAB_REGISTRY=1 runs/kda_20261226/kda2_tools/kda2_driver --mode capture \
#   --model <model> --state-in <state> --prefix <P> --suffix 512 --capture-layers 3,17,27,36 --out <dir>
# Inner single-die replay invocations (MTL3 = 0x0000000100000c41):
# ./tools/bellows-gpu-run run --profile metal --dies 3 --power-log ... --summary-json ... \
#   -- runs/kda_20261226/kda2_tools/judge_harness_v2 --mode replay_file --replay-dir <ldir> \
#   --candidate <metal> --baseline tools/ralph/judges/lightning_indexer_v2/baseline.metal \
#   --nh 4 --nkv <N> --nbatch 512 --top-k 2048
# ./tools/bellows-gpu-run run --profile metal --dies 3 --power-log ... --summary-json ... \
#   -- runs/kda_20261226/kda2_tools/kda2_op_micro_bench --replay-dir <ldir> \
#   --n-kv <N> --n-batch 512 --top-k 2048 --warmup 3 --reps 8
```

---

## Verification Summary and Final Phase Matrix

### Verification Commands & Fresh Results

- **Python unit suites (`-W error`):** **59/59 passed, 0 failed, 0 errors, 0 skipped, 0 warnings** (`tools/gpu_run` 11, `tools/kl` 9, `tools/handoff` 7, `tools/ralph` 18, `tools/ralph/judges/lightning_indexer_v2` 5, `crates/bellows-lab/live` 9):
  ```sh
  python3 -W error -m unittest discover -s tools/gpu_run -p 'test_*.py' -v                               # 11 passed, 0 failed, 0 skipped
  python3 -W error -m unittest discover -s tools/kl -p 'test_*.py' -v                                    #  9 passed, 0 failed, 0 skipped
  python3 -W error -m unittest discover -s tools/handoff -p 'test_*.py' -v                               #  7 passed, 0 failed, 0 skipped
  python3 -W error -m unittest discover -s tools/ralph -p 'test_*.py' -v                                 # 18 passed, 0 failed, 0 skipped
  python3 -W error -m unittest discover -s tools/ralph/judges/lightning_indexer_v2 -p 'test_*.py' -v     #  5 passed, 0 failed, 0 skipped
  python3 -W error -m unittest discover -s crates/bellows-lab/live -p 'test_*.py' -v                     #  9 passed, 0 failed, 0 skipped
  ```
- **Rust workspace (`--locked --offline`):** `cargo fmt --check` PASS, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` PASS, `cargo test --workspace --locked --offline` **55/55 passed, 0 failed, 0 errors, 2 GPU tests ignored** (`bellows-hw` 5, `bellows-lab` 20, `bellows-metal` 5 passed + 2 ignored, `bellows-train` 25):
  ```sh
  cargo fmt --check
  cargo clippy --workspace --all-targets --locked --offline -- -D warnings
  cargo test --workspace --locked --offline
  ```
- **Stock `bellows-llama` Metal debug-layer verification (`MTL_DEBUG_LAYER=1`, headless `MTL3` `0x0000000100000c41` via `bellows-gpu-run`; summaries in `runs/kda_20261226/kda2_stock/tbo_{idx,topk,mask}_debug_summary.json`):** **55/55 passed, 0 failed, 0 errors, 0 skipped, 0 Metal validation warnings**:
  ```sh
  ./tools/bellows-gpu-run run --profile llama --dies 3 \
    --power-log runs/kda_20261226/kda2_stock/tbo_idx_debug_power.jsonl \
    --summary-json runs/kda_20261226/kda2_stock/tbo_idx_debug_summary.json \
    -- env MTL_DEBUG_LAYER=1 ./bellows-llama/build/bin/test-backend-ops test -o LIGHTNING_INDEXER -p 'type_K=f16'         # 36/36 passed

  ./tools/bellows-gpu-run run --profile llama --dies 3 \
    --power-log runs/kda_20261226/kda2_stock/tbo_topk_debug_power.jsonl \
    --summary-json runs/kda_20261226/kda2_stock/tbo_topk_debug_summary.json \
    -- env MTL_DEBUG_LAYER=1 ./bellows-llama/build/bin/test-backend-ops test -o TOP_K -p 'k=2048|ne=\[4096'               # 12/12 passed

  ./tools/bellows-gpu-run run --profile llama --dies 3 \
    --power-log runs/kda_20261226/kda2_stock/tbo_mask_debug_power.jsonl \
    --summary-json runs/kda_20261226/kda2_stock/tbo_mask_debug_summary.json \
    -- env MTL_DEBUG_LAYER=1 ./bellows-llama/build/bin/test-backend-ops test -o TOP_K_MASK -p 'type=f16,n_kv=.*n_blk=0'  #  7/7 passed
  ```
- **KDA-0 / hygiene validators:** `git diff --check` clean; strict ASCII verified across all modified and new tracked files; `45/45` reconstructed snapshot SHA-256 exact; `28/28` `runs/ralph_pilot/` files untouched; `handoff_check.py index` valid on original root, `--path-map` relocated copy, and `--require-v2` `ledger_v2.csv`; v1 (`73e1d26fc...`) and v2 (`73271e97...`) fingerprints and `run_manifest.json` SHA-256 (`bacd2d92...`) verified.

### Final Phase, Verdict, and Readiness Table

| Phase | Key Evidence | Verdict | Remaining Limitation | Next Decision |
| --- | --- | --- | --- | --- |
| **KDA-0** | `kda0_snapshot/manifest.json` (`45/45` reconstructed exact), `handoff_check.py index` (orig & `--path-map`), `THIRD_PARTY_NOTICES.md`, archive split, doc/device-map fixes | **PASS / ACCEPTED** | Stale historical `optimization-matrix.md` row retains pre-C7/C12 `607.7 t/s` figure (preserved as historical record, reconciled here) | Review & commit KDA-0 infra/docs unit |
| **KDA-1** | Judge v2 (`73271e97...`), Vega II hardware rank-flip proof (`1,152/1,152` flips, `--math-safe` identical), negative control (`v1 PASS / v2 FAIL`), v2 replay of `00..05`, Handoff v2 (`index --require-v2` verified), Seatbelt isolation audit | **Judge/Handoff/Seatbelt: PASS; Candidate 05: REJECTED** | `agy_ralph_workflow.py` cannot enforce OS read/IOKit isolation (`fails closed` by default for blinded); real-weight qualification tolerances remain open | Keep candidate 05 archived/rejected; use `run_workflow.py --isolation blinded` for any future blinded search; keep KDA-3 blinded blocked on `agy` runner |
| **KDA-2** | 3-block ABBA/BAAB (`12/12` clean @ `770.80 +/- 1.57 ms`, `-1.03 +/- 1.72 ms` trace ovh), 15-run TP4 `cb_eval` + `TOSH_CBP` + `TOSH_MGPU_TRACE` sweep, real 64K/16K captures (`0.000e+00` fidelity), hardware micro-op replays & FP64 attn eval | **PASS / ATTRIBUTION CLOSED** | Unpaced continuous `llama-bench -d 65536` trips 82 C during prefix build; real capture covers 4 of 8 indexer layers (`3, 17, 27, 36`) | **Pursue sparse-index-list prefill `FLASH_ATTN_EXT` (`DK=256, K=2048`)** (`~297 ms` target, `150-230 ms` realistic savings); do NOT chase `LIGHTNING_INDEXER` or `TOP_K` first |

### Separate Readiness Verdicts

- **Infrastructure acceptance (`tools/handoff`, `tools/ralph`, Judge v2, Seatbelt isolation, docs):** **READY FOR REVIEW** (59/59 Python `-W error`, 55/55 Rust, 55/55 Metal debug-layer checks pass).
- **Candidate 05 eligibility:** **REJECTED / INELIGIBLE** (fails Stage 4 selection gate on deterministic rank-flip fixture AND regresses `0.69x-0.82x` on real NemoChonk activations due to `99.7%` Q-restart fallback).
- **Blinded KDA-3 readiness:** **READY on `tools/ralph/run_workflow.py --isolation blinded` (macOS Seatbelt); BLOCKED on `tools/ralph/agy_ralph_workflow.py` (fails closed without OS workspace isolation).**

### Proposed Commit Groups (No Commits Made)

1. **Commit 1 (`kda0-preserve-and-docs`):** `AGENTS.md`, `bellows-llama/AGENTS.md`, `skills/gfx906-metal-hardware/{SKILL.md,measured.md}`, `skills/bellows-engine-checklist/SKILL.md`, `tools/THIRD_PARTY_NOTICES.md`, `tools/ralph/judges/lightning_indexer/README.md`, and `git mv` of experimental candidates to `tools/ralph/archive/lightning_indexer_v1/`.
2. **Commit 2 (`kda1-judge-v2-and-handoff-v2`):** `tools/ralph/judges/lightning_indexer_v2/{baseline.metal,judge_harness.m,selection_metrics.py,judge.py,README.md,test_judge_v2.py}` and `tools/handoff/{handoff_check.py,test_handoff.py}`.
3. **Commit 3 (`kda1-proposer-isolation`):** `tools/ralph/{isolation.py,run_workflow.py,agy_ralph_workflow.py,workflow.json,test_ralph.py}`.
4. **Commit 4 (`kda2-report`):** `docs/reports/KDA_0_1_2_nemochonk_indexer.md`.
