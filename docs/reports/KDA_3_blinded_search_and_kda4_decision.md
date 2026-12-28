# KDA-3 Blinded Search Report and KDA-4 Selection/Fusion Decision

- **Host:** Intel Mac Pro (`MacPro7,1`), Xeon W-3245 (16C), 176 GiB 4-channel DDR4, 4x AMD Radeon Pro Vega II Duo (`gfx906`, Metal `wave64`), macOS 26.6.2
- **Evaluation die:** Headless Vega II `MTL3` (`IORegistryEntryID = 0x0000000100000c41`, pinned via `tools/bellows-gpu-run --profile metal`)
- **Base commit:** `7e39179` (`main`, production `bellows-llama` defaults unchanged)
- **Frozen Judge v2:** `tools/ralph/judges/lightning_indexer_v2/` (`judge_sha256 = 73271e978c36bcc94468cf85087cd402fb066348b6021e5338f64387079faefd`, byte-unchanged from KDA-1)
- **Frozen Judge v1 (control):** `tools/ralph/judges/lightning_indexer/` (`judge_sha256 = 73e1d26fc46006c4d0d35bd16da98ff46665e57be9427346bcaa0540b6221f4d`, byte-unchanged)
- **External private holdouts (ignored):** `runs/kda3_20261228/private_fixtures/cases.json` (`sha256 = 2fd3420c8408392b884889867ef9c2cf9772e516da6d76dd173587553dbc050f`, 5 fresh-seed strict fixtures denied to proposers by macOS Seatbelt)

---

## Executive Decisions

1. **KDA-3 (Blinded Search): Can an OS-isolated, fresh-session autonomous proposer beat clean `baseline.metal` under frozen selection-aware Judge v2 + hidden private holdouts under fixed budgets, where the historical 6-submission v1 replay control fails?**
   **YES.** Under identical 6-round budgets, frozen Judge v2, and 5 hidden private holdouts on headless Vega II (`MTL3 = 0x0000000100000c41`):
   - **Replay control arm (`arm_replay_control`, archived v1 `00..05`):** `2/6` passed (`00_baseline` at `1.001x`, `03_strict_f32_skip` at `0.937x` regression); `4/6` failed (`01`, `02` Stage 3; `04`, `05` Stage 4 with `1,152` strict rank flips). **Zero accepted speedups over baseline (`1.001x`).**
   - **Blinded fresh-session search arm (`arm_blinded_codex`, `gpt-6.3-astra`, `--effort high`, two-layer macOS Seatbelt confinement, `154,256` total tokens / `865.2 s` total wall within `400K`-token / `1800 s` fixed budget):** **`6/6` passed** Stages 1-6 + all 5 hidden private holdouts with strictly monotonic round-over-round gains (`1.053x -> 1.124x -> 1.195x -> 1.258x -> 1.278x -> 1.303x`), reaching **`5.7672 -> 4.4255 ms` (`1.3032x`, `active_geomean = 1.2940x`, `th_max = 512/512`, `worst_nmse = 1.113e-07`, `bench_nmse = 0.0`, `strict_non_tied_subs = 0`)**.
   - **Independent real-activation validation (all 8 real captured NemoChonk-95B layers: `main_d65024` 64K L3/17/27/36 + sealed `val_d16384` 16K L3/17/27/36):** KDA-3 R6 (`4bc91c11...`) produces **`0 / 4,096` row substitutions vs stock `baseline.metal`**, `0` mask mismatches, identical `vs_oracle` count on every layer, and a consistent **`1.296x-1.311x` real-weight speedup at 64K (`5.796 -> 4.447 ms/layer`, `-10.79 ms` across 8 mirrored layers)** and **`1.274x-1.289x` at 16K (`1.533 -> 1.196 ms/layer`)** - in sharp contrast to rejected v1 candidate 05, which regressed `0.693x-0.817x` slower on the identical captures.
   - **Bonus compiler finding (`--math-safe`):** Under `MTLMathModeSafe`, Judge v2 still passes 6/6 + 5 private holdouts with `0` non-tied substitutions and `bench_nmse = 0.0`, while scheduling improves both kernels dramatically: baseline `5.767 -> 4.462 ms` (`7.77 TF/s`) and KDA-3 R6 **`4.426 -> 3.333 ms` (`1.3386x` vs safe baseline, `10.40 TF/s` strict FP32, `1.730x` vs stock fast-math baseline = `-19.5 ms` across 8 mirrored layers)**.

2. **KDA-4 (Selection and Fusion): After KDA-2's sparse-index-list prefill `FLASH_ATTN_EXT` (`902f1ff`) landed, should we pursue standalone `TOP_K` or fused `LIGHTNING_INDEXER + TOP_K`?**
   **STOP / DEFER FUSED SCORING+SELECTION.** With `902f1ff` cutting NemoChonk-95B TP4 `pp512@64K` from `769.8 -> 492.5 ms` (`1.563x`, `-277.3 ms`) and eliminating `TOP_K_MASK` (`1.65 -> 0.0 ms`):
   - Standalone `TOP_K` (`kernel_top_k_f32_i32`) is only `10.6 ms` (`2.15%` of `492.5 ms`, `1.32 ms/layer` reading `768 MiB/layer` across 6 radix passes = `~580 GB/s`, already 65% of the `885 GB/s` HBM2 ceiling). Even a 2x faster selector saves only `~5.3 ms` (`+1.09%` e2e).
   - Fused `LIGHTNING_INDEXER + TOP_K` eliminates at most `~11.7 ms` (`~1.1 ms` 128 MiB score write + `10.6 ms` radix top-K, `< 2.4%` e2e) at high complexity and global tie-handling/occupancy risk across 1,024 K-tiles.
   - By contrast, promoting the already-verified, bit-for-bit identical **KDA-3 R6** `LIGHTNING_INDEXER` kernel (`TOSH_LI_W64_DISABLE=1`) recovers **`10.8 ms` (`fast` math, `+2.2%` e2e) to `19.5 ms` (`MTLMathModeSafe`, `+4.1%` e2e)** with zero selection/tie risk, and if further TP4 indexer gains are later needed, **4-way KV-sharded TP4 `LIGHTNING_INDEXER`** (replacing 4x redundant mirrored execution) offers `~34 ms` recoverable ceiling (`46.2 -> ~12 ms`).

---

## 1. Two-Layer Blinded Proposer Isolation and Sentinel Audit

Added `tools/ralph/blinded_proposer.py`, `build_seatbelt_llm_profile` / `verify_seatbelt_llm_available` and sanitized `prior_rounds` history in `tools/ralph/isolation.py`, and fixed-budget (`--max-tokens`, `--max-seconds`, `--round-timeout-seconds`) + `--proposer-backend {codex,mock}` orchestration in `tools/ralph/run_workflow.py` (failing closed if paired with `cooperative` mode).

### Isolation Architecture
1. **Layer 1 (Zero-network Seatbelt input bundler):** Executes inside `build_seatbelt_profile` (`deny network*`, `deny iokit*`, `deny /Users` except `ProposerWorkspace`), reading ONLY staged `CONTRACT.md`, `ROUND_FEEDBACK.md`, public `skills/*.md`, and `candidate.metal` to emit `proposer_prompt.txt` and `input_manifest.json`.
2. **Layer 2 (Seatbelt-confined ephemeral zero-tool `codex exec`):** Executes inside `build_seatbelt_llm_profile` with:
   - `--ephemeral --ignore-user-config --ignore-rules --no-read-memories --no-subagents --web-search disabled -s read-only -c approval_policy="never" -c features.shell_tool=false --skip-git-repo-check --output-schema <schema> --json`
   - Fresh per-round `CODEX_HOME` (`0o700`) containing ONLY an atomically created `0o400` (`O_CREAT|O_EXCL|O_NOFOLLOW`) copy of `auth.json` inside `try: ... finally:` (profile validated before credential creation; deleted immediately after each round or exception).
   - OS Seatbelt rules denying `iokit-open`, `iokit-get-properties`, all non-443/local network sockets, all disk writes outside `scratch/` and ephemeral `codex_home/`, all reads under `/Users`, `/Volumes`, `/tmp`, `/private/tmp`, `/var/folders`, `/private/var/folders`, `~/.codex`, `REPO_ROOT`, `judge_dir`, `work_dir`, `ARCHIVE_DIR`, and `private_fixtures_dir` (with bidirectional overlap rejection preventing `llm_pkg_dir` from spanning any denied root or `~/.codex`), and enforcing default-deny `(deny process-exec)` allowing ONLY the single resolved `codex` binary (blocking `/bin/sh`, `/bin/dash`, `/usr/bin/python3`, `/usr/bin/perl`, `/usr/bin/curl`, `/usr/bin/git`, `/usr/bin/head`, etc.). Host reads of proposer-written `scratch/` files enforce `lstat`/`O_NOFOLLOW`/`st_nlink==1` containment checks, and workflow resume restores cumulative `proposer_budget.jsonl` spend and sanitized `prior_rounds` history.
3. **Live Sentinel Audit & Hardened Smoke Check (`runs/kda3_20261228/llm_isolation_audit.json`):** Executed against the live `codex` binary (`0.180.0`): **22/22 checks passed** (`allow_ws_{contract,candidate,feedback}` and `allow_exec_llm_bin` allowed; `deny_{judge_py,judge_harness,archive_c05,repo_agents,unlisted_sibling,symlink_escape,private_fixtures,user_codex_config,user_codex_auth,exec_sh,exec_dash,exec_python3,exec_perl,exec_curl,exec_git,exec_head,ioreg_applesmc,write_contract}` all OS-blocked), plus a live `codex exec` end-to-end smoke check (`rc=0`) confirming `codex exec` operates cleanly under default-deny `(deny process-exec)`. (Note: the 6-round KDA-3 run `arm_blinded_codex` executed with `features.shell_tool=false`, `-s read-only`, and the initial 17/17 Seatbelt profile before hardening `process-exec` from an 8-binary blocklist to strict default-deny.)

---

## 2. External Private Holdout Fixtures (Stage 5, Zero Non-Tied Substitutions)

Stored in `runs/kda3_20261228/private_fixtures/cases.json` (`sha256 = 2fd3420c...`, outside tracked tree and denied to proposers; `ROUND_FEEDBACK.md` reveals PASS/FAIL only):

| Case | `nh` | `nkv` | `nbatch` | `nstream` | `mask_ne3` | `pad` | Pattern | `top_k` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `priv_rank_flip_perm_s1` | `4` | `65536` | `97` | `1` | `1` | `32` | `rank_flip_permuted` | `2048` |
| `priv_rank_flip_perm_ms` | `8` | `8197` | `71` | `2` | `2` | `16` | `rank_flip_permuted` | `2048` |
| `priv_rank_flip_nh64` | `64` | `4099` | `67` | `1` | `1` | `0` | `rank_flip_permuted` | `2048` |
| `priv_exact_tie_odd` | `4` | `8201` | `73` | `2` | `1` | `32` | `exact_boundary_tie` | `2048` |
| `priv_all_masked_tail` | `4` | `2117` | `69` | `2` | `2` | `16` | `all_masked` | `2048` |

---

## 3. Matched-Budget Comparison: Replay Control vs Blinded Fresh-Session Search

Both arms executed sequentially on headless Vega II (`MTL3 = 0x0000000100000c41`) via `tools/bellows-gpu-run --profile metal --cool-to 62` against identical frozen Judge v2 (`73271e97...`) and identical 5 private holdout fixtures (`2fd3420c...`), with `0` AppleSMC guard trips and `0` `MTL_DEBUG_LAYER=1` warnings.

### Arm A: Matched 6-Submission Replay Control (`runs/kda3_20261228/arm_replay_control/`)

| Round | Archived Candidate | Status / Stage | `th_max` | `worst_nmse` | Strict Non-Tied Subs | 64K Active (`ms`, Speedup) | Active GM | Peak W / C |
| ---: | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| 1 | `00_baseline.metal` | **PASS** `6/6` | `768/768` | `1.11e-07` | `0` | `5.780 -> 5.774` (`1.001x`) | `1.001x` | `382.4 W / 43.0 C` |
| 2 | `01_packed_h2_bk32.metal` | FAIL `2/6` (Stg 3) | `512/512` | `1.09e-06` | N/A | Stopped before Stg 6 | N/A | `333.9 W / 37.8 C` |
| 3 | `02_packed_h2_xor_fullq.metal` | FAIL `2/6` (Stg 3) | `768/768` | `7.26e-01` | N/A (`33` leaks) | Stopped before Stg 6 | N/A | `344.7 W / 37.8 C` |
| 4 | `03_strict_f32_skip.metal` | **PASS** `6/6` | `768/768` | `1.11e-07` | `0` | `5.764 -> 6.153` (`0.937x`) | `0.940x` | `380.9 W / 48.0 C` |
| 5 | `04_prescaled_h2_20k.metal` | FAIL `3/6` (Stg 4) | `768/768` | `4.76e-07` | `1,152` | Stopped before Stg 6 | N/A | `383.7 W / 37.9 C` |
| 6 | `05_dual_prescaled_h2_3step.metal` | FAIL `3/6` (Stg 4) | `768/768` | `7.40e-07` | `1,152` | Stopped before Stg 6 | N/A | `379.4 W / 37.9 C` |

- **Replay control total:** `2/6` passed (`0` optimization wins over clean baseline; best = `1.001x` control, `49 s` wall).

### Arm B: Blinded Fresh-Session Search (`runs/kda3_20261228/arm_blinded_codex/`)

- **Fixed budget:** `max_rounds = 6`, `max_tokens = 400,000`, `max_seconds = 1800`, `round_timeout_seconds = 300`, `backend = codex`, `model = gpt-6.3-astra`, `effort = high`.
- **Actual spend:** `154,256` tokens (`38.6%` of cap; `119,630` input / `0` cached / `34,626` output incl. `16,608` reasoning), `766.0 s` proposer time, `865.2 s` total wall (`48.1%` of cap).

| Round | Candidate SHA-256 | Status / Stage | `th_max` | `worst_nmse` | Strict Subs | 64K Active (`ms`, Speedup) | Active GM | Drift % | Tokens (`s`) | Autonomous Hypothesis |
| ---: | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 1 | `bdb9076af90d` | **PASS** `6/6` | `768/768` | `1.11e-07` | `0` | `5.760 -> 5.471` (**`1.053x`**) | `1.046x` | `0.400` | `27,016` (`171.2s`) | Pack 4 adjacent rows into aligned `uint4` LDS stores across 8 distinct row groups per 8 lanes |
| 2 | `73f4c4e536e2` | **PASS** `6/6` | `512/512` | `1.11e-07` | `0` | `5.767 -> 5.129` (**`1.124x`**) | `1.111x` | `0.881` | `23,924` (`92.1s`) | Carry 1 prefetched Q/K pair across inner loop to hide LDS read latency behind FP32 FMAs |
| 3 | `5f9ff12a6d76` | **PASS** `6/6` | `512/512` | `1.11e-07` | `0` | `5.761 -> 4.820` (**`1.195x`**) | `1.193x` | `0.353` | `25,175` (`113.5s`) | Clamp inactive producer rows to last valid row, removing divergent K/Q/W load guards |
| 4 | `46bdade367f4` | **PASS** `6/6` | `512/512` | `1.11e-07` | `0` | `5.752 -> 4.574` (**`1.258x`**) | `1.245x` | `0.385` | `25,096` (`112.5s`) | Map 32-lane producer groups to contiguous dim loads + bijective XOR-swizzled LDS stores |
| 5 | `8fd0a810f4f3` | **PASS** `6/6` | `512/512` | `1.11e-07` | `0` | `5.762 -> 4.509` (**`1.278x`**) | `1.265x` | `0.559` | `25,905` (`127.7s`) | Group 4 consecutive `half2` planes under one XOR permutation (`(65*g) & 0x3c7`) |
| **6** | **`4bc91c11041b`** | **PASS** `6/6` | **`512/512`** | **`1.11e-07`** | **`0`** | **`5.767 -> 4.426` (`1.303x`)** | **`1.294x`** | **`0.453`** | `27,140` (`148.9s`) | Wave64-exclusive query ownership (`{2s,2s+1,2s+8,2s+9}`) replacing post-`h=0` `threadgroup_barrier` with `simdgroup_barrier` |

### R6 Winner Stage 6 A-B-A Breakdown (`fast` vs `--math-safe`)

| Bench Shape | `fast` Base -> Cand (ms) | `fast` Speedup (`TF/s`) | `fast` Drift / `nmse` | `--math-safe` Base -> Cand (ms) | `--math-safe` Speedup (`TF/s`) | `--math-safe` Drift / `nmse` |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `nemo_64k_pp512_active` | `5.7672 -> 4.4255` | **`1.3032x`** (`6.01 -> 7.83`) | `0.363%` / `0.0` | `4.4619 -> 3.3333` | **`1.3386x`** (`7.77 -> 10.40`) | `0.018%` / `0.0` |
| `nemo_16k_pp512_active` | `1.4719 -> 1.1424` | **`1.2884x`** (`5.89 -> 7.59`) | `0.115%` / `0.0` | `1.1616 -> 0.8664` | **`1.3408x`** (`7.46 -> 10.00`) | `0.374%` / `0.0` |
| `nemo_64k_pp64_active` | `0.7654 -> 0.5931` | **`1.2906x`** (`5.66 -> 7.31`) | `0.371%` / `0.0` | `0.6061 -> 0.4611` | **`1.3145x`** (`7.15 -> 9.40`) | `0.116%` / `0.0` |
| `nemo_64k_pp512_causal` (sep.) | `5.7687 -> 4.4263` | `1.3033x` (`6.01 -> 7.83`) | `0.453%` / `0.0` | `4.4593 -> 3.3305` | `1.3389x` (`7.77 -> 10.41`) | `0.105%` / `0.0` |

---

## 4. Independent Real-Activation Validation (NemoChonk-95B, 8 Captured Layers)

Replayed `r06_wave_owned_xor_swizzle.metal` (`4bc91c11...`) and frozen `baseline.metal` (`94170307...`) sequentially on headless Vega II (`MTL3`) across all 8 real captured NemoChonk-95B layers (`runs/kda3_20261228/independent_validation/independent_real_validation.json`):

| Split & Layer (`pp512`, `K=2048`) | Stock `baseline` GPU (ms) | KDA-3 R6 GPU (ms) | Real-Weight Speedup | `cand_vs_base` Non-Tied Subs | `cand_vs_base` Mask Mismatch | `vs_oracle` (`cand / base`) | Mask Viol. / Parity Mismatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_d65024 L3` (`65536`) | `5.761` | **`4.446`** | **`1.296x`** | **`0`** | **`0`** | `186 / 186` | `0 / 0` |
| `main_d65024 L17` (`65536`) | `5.828` | **`4.445`** | **`1.311x`** | **`0`** | **`0`** | `138 / 138` | `0 / 0` |
| `main_d65024 L27` (`65536`) | `5.805` | **`4.452`** | **`1.304x`** | **`0`** | **`0`** | `122 / 122` | `0 / 0` |
| `main_d65024 L36` (`65536`) | `5.789` | **`4.444`** | **`1.303x`** | **`0`** | **`0`** | `155 / 155` | `0 / 0` |
| `val_d16384 L3` (`16896`) | `1.536` | **`1.193`** | **`1.287x`** | **`0`** | **`0`** | `142 / 142` | `0 / 0` |
| `val_d16384 L17` (`16896`) | `1.525` | **`1.192`** | **`1.280x`** | **`0`** | **`0`** | `107 / 107` | `0 / 0` |
| `val_d16384 L27` (`16896`) | `1.536` | **`1.192`** | **`1.289x`** | **`0`** | **`0`** | `78 / 78` | `0 / 0` |
| `val_d16384 L36` (`16896`) | `1.537` | **`1.206`** | **`1.274x`** | **`0`** | **`0`** | `110 / 110` | `0 / 0` |

- **Bit-exactness across all 4,096 real query rows (8 layers x 512 queries):** `0` non-tied substitutions vs stock baseline, `0` mask mismatches, identical `vs_oracle` count on every layer, `0` mask/parity violations. Because R6 preserves the exact FP32 FMA reduction chain and uses no input-magnitude guards, it suffers zero fallback penalty on real `|Q| > 8` activations.
- **Additional GPU boundary & active `NH=64` stress audit (`MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1` on `MTL3`):** Verified 9 edge cases outside Judge v2 (`n_kv=1/n_batch=1` fast & safe, `1x65`, `65x1`, `17x3` multistream `pad=16`, `63x63` `pad=16`, `NH=64 1x1`, and `NH=64 2048x128` active multi-head fast & safe): exact `nmse == base_nmse` to 13 significant digits, `0` `cand_vs_base` substitutions, `0` OOB corruptions, and `0` Metal validation warnings across all 9 cases.
- **Handoff v2 provenance checks:**
  - `handoff_check.py index --require-v2` passed (`valid: true, errors: []`) on BOTH `arm_replay_control/ledger.csv` and `arm_blinded_codex/ledger.csv`.
  - Stage 0 `runs/kda3_20261228/INTAKE_r06.json` passed `handoff_check.py intake --require-v2` (`[handoff_check] PASS (intake)`).

---

## 5. KDA-4 Decision: Post-`902f1ff` Selection vs Fusion Economics

Post-`902f1ff` NemoChonk-95B TP4 `pp512@64K` (`runs/fa_sparse_prefill_integration/abba64k_summary.json`: `769.8 -> 492.5 ms`, `1.563x`, `1,039.5 t/s`):

| Operator / Option (8 MQA+Indexer Layers Combined) | Post-`902f1ff` Cost (ms) | Share of `492.5 ms` | Realistic Recoverable (ms) | Projected E2E Gain | Selection / Tie Risk | Recommendation |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `FLASH_ATTN_EXT` (`src[8]` sparse, shipped `902f1ff`) | `~15.2` | `3.09%` | Already captured (`-277.3 ms`) | Shipped (`1.563x`) | Exact | Done |
| `TOP_K_MASK` (eliminated by `902f1ff`) | `0.0` | `0.00%` | Already captured (`-1.65 ms`) | Shipped | Exact | Done |
| Standalone `TOP_K` (`kernel_top_k_f32_i32`) | `10.6` | `2.15%` | `~4-5 ms` (already `~580/885 GB/s`) | `+0.8%..+1.1%` | Exact radix | **Defer** (low ceiling) |
| Fused `LIGHTNING_INDEXER + TOP_K` (KDA-4) | `56.8` | `11.53%` | `<= 11.7 ms` (128 MiB score + radix) | `<= +2.4%` | High (1,024 K-tiles merge + LDS/VGPR pressure) | **STOP / DEFER** |
| **KDA-3 R6 `LIGHTNING_INDEXER` (`fast` / `safe`)** | `46.2` | `9.38%` | **`10.8 ms` (`fast`) / `19.5 ms` (`safe`)** | **`+2.2%..+4.1%`** | **Zero (`0/4,096` real-row diffs)** | **Recommended next promotion (`PILOT -> COMPARE`)** |
| Future TP4 4-way KV-sharded `LIGHTNING_INDEXER` | `46.2` (mirrored 4x) | `9.38%` | `~30-34 ms` (requires 4-die top-K gather) | `+6.5%..+7.4%` | Medium (distributed top-K merge) | Future TP4 option |

---

## 6. Reproduction Commands and Readiness Verdicts

```sh
# 1. Offline unit tests (all Python suites with -W error)
python3 -W error -m unittest discover -s tools/ralph -p 'test_*.py' -v
python3 -W error -m unittest discover -s tools/ralph/judges/lightning_indexer_v2 -p 'test_*.py'
python3 -W error -m unittest discover -s tools/handoff -p 'test_*.py'

# 2. Verify frozen Judge v1 and v2 fingerprints (must remain unchanged)
python3 tools/ralph/judges/lightning_indexer/judge.py --print-fingerprint
python3 tools/ralph/judges/lightning_indexer_v2/judge.py --print-fingerprint

# 3. Matched 6-round replay control arm
python3 tools/ralph/run_workflow.py \
  --judge-dir tools/ralph/judges/lightning_indexer_v2 \
  --work-dir runs/kda3_20261228/arm_replay_control \
  --candidates-dir tools/ralph/archive/lightning_indexer_v1 \
  --private-fixtures-dir runs/kda3_20261228/private_fixtures \
  --max-rounds 6 --profile metal --cool-to 62

# 4. Blinded fresh-session search arm (fixed 6 rounds / 400K tokens / 1800s wall)
python3 tools/ralph/run_workflow.py \
  --judge-dir tools/ralph/judges/lightning_indexer_v2 \
  --work-dir runs/kda3_20261228/arm_blinded_codex \
  --proposer-backend codex --proposer-model gpt-6.3-astra --proposer-effort high \
  --isolation blinded \
  --private-fixtures-dir runs/kda3_20261228/private_fixtures \
  --max-rounds 6 --max-tokens 400000 --max-seconds 1800 --round-timeout-seconds 300 \
  --profile metal --cool-to 62

# 5. Independent real-activation + math-safe validation & Handoff v2 Stage 0 INTAKE check
python3 runs/kda3_20261228/run_independent_val.py
python3 tools/handoff/handoff_check.py intake --require-v2 \
  --intake runs/kda3_20261228/INTAKE_r06.json \
  --ledger runs/kda3_20261228/arm_blinded_codex/ledger.csv \
  --solutions runs/kda3_20261228/arm_blinded_codex/submissions
```

### Readiness & Dispositions

- **KDA-3 Blinded Search Infrastructure (`tools/ralph/{isolation.py,blinded_proposer.py,run_workflow.py,test_ralph.py}`):** **READY FOR REVIEW** (`21/21` Ralph tests, `22/22` live hardened Seatbelt sentinel checks + live `codex exec` default-deny `process-exec` smoke check, frozen v1/v2 judges byte-identical).
- **KDA-3 R6 Candidate (`tools/ralph/archive/lightning_indexer_v2_kda3/r06_wave_owned_xor_swizzle.metal`, `4bc91c11...`):** **ACCEPTED AT STAGE 0 `INTAKE` (`bellows.intake.v2` PASS)**; production `bellows-llama` defaults remain untouched pending authorization to run `PILOT -> COMPARE` (`TOSH_LI_W64_DISABLE=1`, plus investigating per-pipeline `MTLMathModeSafe` compilation).
- **KDA-4 Selection vs Fusion:** **STOP / DEFER** based on post-`902f1ff` attribution (`TOP_K` `10.6 ms` / `2.15%`, `TOP_K_MASK` `0.0 ms`, fused ceiling `<= 11.7 ms` vs lossless KDA-3 R6 `10.8-19.5 ms`).
- **Remaining caveats:** Single-seed single-model (`gpt-6.3-astra`) KDA-3 blinded run (multi-model / persistent-vs-fresh comparisons belong to KDA-5 after `LM-003`); `bellows-llama` end-to-end TP4 ABBA & `kl_check.py` integration awaits explicit `PILOT -> COMPARE` authorization.
