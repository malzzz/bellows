# C15-C: Elastic Expert and KV Residency on 4x Vega II Duo (`GLM-5.4`)

**Date:** 2026-12-30
**Target:** `GLM-5.4-LoopAware-IQ2` (`199.87 GiB`, 78 physical / 106 virtual layers, `blk.26..53` looped 2x, MLA `576/512` + 32H DSA indexer + `SWA=128` second pass) + `mtp-GLM-5.4-Q3_K_S.gguf` (`5.27 GiB`, `n_max=3`, pinned `MTL3`)
**Hardware:** Intel Mac Pro (`MacPro7,1`), 16-core Xeon W-3245, 176 GiB DDR4 (`47.7 GB/s` 4-channel STREAM), 4x AMD Radeon Pro Vega II Duo (`gfx906`, 32 GiB HBM2/die = 128 GiB total; `MTL0=0x100000c47` headless, `MTL1=0x100000c3e` DISPLAY `~27.8-28.7 GiB` free, `MTL2=0x100000c46` headless, `MTL3=0x100000c41` headless)
**Repository Base:** `malzzz/bellows@74ad9a5` (strictly opt-in, production defaults unchanged, reversible via `TOSH_C15C_ELASTIC_DISABLE=1`)
**Reference:** ReFrame (`arXiv:2612.41967v1`, Appendix G & Table 16)

---

## 1. Executive Summary & Go/Stop Decisions

C15-C asks whether `bellows-llama` can advertise a long logical context (`128K` tokens) on `GLM-5.4` across four 32 GiB Vega II dies without paying its full static KV + compute VRAM cost in expert-cache capacity during short turns, and whether borrowing VRAM in the reverse direction (`Experts -> KV`) improves multi-request tail latency beyond a tuned static partition.

We evaluated both borrowing directions separately across six stages (`C15-C.0` instrumentation and hardware memory curves, `C15-C.1` equal-budget static tuning on dev suites, `C15-C.2` calibrated held-out trace replay, `C15-C.3` live 4-die transition-cost engineering, `C15-C.4` live 4-die paired ABBA and lifecycle validation, and `C15-C.5` eviction-predictor ablation). All modeled replay numbers are strictly separated from live 4-die measurements below.

| Direction / Track | Modeled Replay (Held-Out, vs Tuned Static Control) | Live 4-Die MacPro7,1 Validation (`GLM-5.4 -cmoe` + `MTP3`) | Decision |
|---|---|---|---|
| **Static Per-Die Decoupling (`TOSH_MOE_CACHE_DIE_MIB`, C15-C.1)** | `+4.84 GiB` free static MoE capacity (`68.78 -> 73.62 GiB` at 128K F16) by decoupling per-die MoE budgets from `-ts`: `+7.8%` e2e / `+11.4%` decode on `W2b_short_agent`, `+9.2%..+10.8%` decode across `W1`/`W2` | Verified live (`c4_abba` `OFF` static control runs at `72.07 GiB` across 4 dies with `>= 2.84 GiB` free/die including display die `MTL1`) | **GO (Opt-In, Zero-Cost Baseline Fix)** |
| **Direction 1: `Idle KV -> Experts` (`TOSH_C15C_ELASTIC=1`, C15-C.2..C.4)** | `W2b_short_agent`: **`+20.29%` e2e / `+31.57%` decode** (`+17.29%` KV-only); `W2_agent_mix`: `+3.96%` e2e / `+26.66%` decode; `W1_growing`: `+0.92%` e2e / `+11.96%` decode (94% cold DIO prefill); `W7_adverse_imm120k`: `0.00%` reg | **Paired 4-arm ABBA (`OFF_1 -> ON_1 -> ON_2 -> OFF_2`, same binary, `8K <-> 128K`, `+12.1 GiB` lent, held-out 4-turn coding):** **`+11.93%` e2e committed tok/s** (`0.6901 -> 0.7724`), **`+18.48%` active decode tok/s** (`1.3117 -> 1.5540`), **`-12.07%` ITL p95**, `-16.56%` (`-90.59 GiB`) decode uploads, `1,024/1,024` bit-exact parity, `131,072` advertised `n_ctx`. Live Hybrid `1-drop + N-D2D` transitions: **`293-354 ms`** across all 5 rungs (`8K..128K..8K`, `470` live KV preserved, `64/64` parity), automatic `prompt_grow` `286.0 ms`, `session_shrink` `327.0 ms`, safe headroom refusal recovery. | **GO (Opt-In, Default OFF, `-np 1` Only)** |
| **Direction 2: `Experts -> KV` (C15-C.2)** | `W3_competing_spike` (`158K` peak) vs tuned `static_160k`: only **`+0.59%` e2e / `-0.31%` p95 TTFT** (`oracle_zero_cost`: `+0.68% / -0.47%`; static split captures `> 98%`). `W4_heavy_burst_208k`: `-24.83%` p95 TTFT vs `160K`, but `static_256k` already captures `-23.00%` (leaving only `-2.36%` p95 TTFT / `+2.56%` e2e). Zero-loan `W5` & adverse `W6`: `0` loans, `0.00%`. | Not implemented live (stopped at C15-C.2 gate: fails the `>= 5%` e2e or `>= 15%` p95 TTFT promotion bar against tuned static splits even under zero-cost oracle) | **STOP at C15-C.2 / C15-C.3** |
| **C15-C.5 Predictors on Elastic Pools** | Full 2x2 factorial (`pass_1x` vs `2x` `lru` vs `stage_1x` vs `stage_pass`): `2x` pass-weighted `ClassLRU` beats `pass_1x` by `1.55%-3.36%` miss MiB/tok on multi-turn/competing suites (`W2`, `W3`); static `rho=0.75` C15-A stage shielding helps long `W1` (`-6.12%`..`-6.22%`) and competing `W3` (`-2.08%` with `stage_pass` vs `+0.50%` with `stage_1x`) but slightly over-pins enlarged `85 GiB` short-turn pools (`+2.18%..+3.14%`). | Kept default `2x` pass-weighted `ClassLRU` inside `llama_moe_cache`; C15-A stage protection dynamically rescales `k_target = round(rho * g.n_slots)` on elastic resize (verified on GPU 3 `MTL_DEBUG_LAYER=1`) and remains independently opt-in | **KEEP Pass-Weighted `ClassLRU` Default** |

### Pre-Registered Promotion Criteria Check

Pre-registered limits set prior to held-out replay and live testing:
- Primary win bar: `>= +5.0%` e2e committed tok/s OR `>= -15.0%` p95 TTFT vs tuned static control.
- Allowable regressions: active decode tok/s `<= -2.0%`, ITL p95 `<= +3.0%`, zero-loan overhead `<= -0.5%`, adverse-case overhead `<= -2.0%`.
- Hard invariants: greedy parity, correct restored state, `0` live KV evictions, `0` advertised capacity loss (`n_ctx_slot == 131072`), and safe fallback under insufficient VRAM headroom.

| Criterion | Direction 1 (`Idle KV -> Experts`) Result | Direction 2 (`Experts -> KV`) Result |
|---|---|---|
| `>= +5%` e2e tok/s or `>= -15%` p95 TTFT vs tuned static | **PASS** (Live ABBA: **`+11.93%` e2e**; Modeled `W2b`: `+20.29%` e2e) | **FAIL** (Modeled `W3` vs `160K`: `+0.59%` e2e / `-0.31%` TTFT; `W4` vs `256K`: `+2.56%` e2e / `-2.36%` TTFT) |
| Active decode tok/s (`>= -2.0%`) | **PASS** (Live ABBA: **`+18.48%`**; Modeled: `+11.96%..+31.57%`) | PASS (`+0.71%..+3.55%`) |
| ITL p95 (`<= +3.0%`) | **PASS** (Live ABBA: **`-12.07%`**; Modeled: `-7.1%..-17.6%`) | PASS (`-0.07%..-1.31%`) |
| Zero-loan regression (`<= 0.5%`) | **PASS** (Modeled `W5`: `+2.23%` e2e gain) | **PASS** (`W5`: `0` loans, `0.00%`) |
| Adverse-case regression (`<= 2.0%`) | **PASS** (Modeled `W7` immediate 120K: `0.00%` e2e / `0.00%` decode, `90 ms` grow) | **PASS** (`W6`: `0` loans, `0.00%`) |
| Greedy parity & restored state | **PASS** (Live ABBA `1,024/1,024`, C3 5-rung `64/64`, C4 lifecycle D `24/24` & C1 `24/24` vs `-c 2048` OFF control; see Section 2.4 for upstream `-c` sensitivity) | N/A (stopped) |
| `0` live KV evictions & `0` capacity loss | **PASS** (`adv_ctx = 131072` on all live arms; live KV guard enforced & mutation-tested) | N/A (stopped) |
| Safe headroom refusal & recovery | **PASS** (`MIN_FREE_MIB=99999` cleanly rejected `2,228`-tok prompt > `2048` with HTTP 400 `exceed_context_size_error`, `0` tok, single `status=2`, `lease_gen=0`, `0` corruption, and `24/24` post-recovery parity) | N/A (stopped) |

---

## 2. C15-C.0: Instrumentation, Per-Die Memory Curves, and Live Calibration

### 2.1 Trace Schema (`TOSH_C15C_TRACE=<path>`)

We added an opt-in zero-overhead JSONL telemetry writer in `bellows-llama/tools/server/server-context.cpp` backed by read-only `llama_memory_i::get_usage_stats()`, `llama_moe_cache::get_die_stats()`, `llama_c15c_get_snapshot()`, and macOS `ioreg` per-die `vramFreeBytes` / Mach `host_statistics64`. When `TOSH_C15C_TRACE` is unset, zero hooks execute on the hot path.

Five JSONL record types are emitted (all timestamps `t_us` in monotonic microseconds):
1. `header`: `n_ctx`, `n_ctx_slot`, `n_parallel`, `kv_unified`, `n_ubatch`, `n_batch`, `moe_cache_bytes`, `host_avail_bytes`, `kv_cells_total`, and initial per-die breakdown (`dev_id`, `dev_name`, `vram_total_bytes`, `vram_free_bytes`, `model_bytes`, `compute_bytes`, `kv_reserved`, `moe_reserved`, `moe_host_bytes`, `moe_slots_total`).
2. `request`: `event` in `{"arrive", "admit", "done"}`, `task_id`, `req_id`, `session_id`, `stage`, `slot_id`, `n_prompt`, `n_cached_prefix`, `queue_sched_ms`, `kv_admit_ms`, `prefill_ms`, `decode_ms`, `ttft_ms`, `wall_ms`, `kv_retries`, `kv_idle_purges`, `n_decoded`, `n_draft`, `n_accepted`, `status`, `cancelled`. Separates scheduling wait (`queue_sched_ms`) from KV admission retries (`kv_admit_ms`) and prefill compute (`prefill_ms`/`ttft_ms`).
3. `step`: `step_idx`, `step_wall_us`, `n_tokens`, `phase` (`0=prefill`, `1=decode`, `2=verify`, `3=mixed`), `ret`, `req_id`, `session_id`, `stage`, `active_slots`, `deferred_tasks`, `host_avail_bytes`, `kv_cells` (`total`, `used`, `active`, `idle`, `shared`, `free`), `stalls` (`kv_retries`, `idle_purges`, `preemptions`), and `dies[]` (`dev_id`, `dev_name`, `vram_free`, `model`, `compute`, `kv_reserved`, `kv_live`, `kv_pinned`, `kv_idle_reclaim`, `kv_free_reclaim`, `moe_reserved`, `moe_live`, `moe_pinned`, `moe_cold_reclaim`, `moe_warm_reclaim`, `moe_unfilled`, `moe_inflight`, `moe_slots_total`, `moe_slots_filled`, `moe_hits`, `moe_misses`, `moe_cpu_misses`, `moe_miss_bytes`, `moe_lcopy_bytes`, `moe_ldio_bytes`, `moe_reload_us`, `moe_sync_us`).
4. `kv_event`: `event` in `{"kv_retry", "kv_oom_preempt", "idle_purge", "cancel"}`, `ret`/`slot_id`/`task_id`, `n_batch`, `off`.
5. `elastic_resize`: `reason` (`prompt_grow`, `prompt_cache_grow`, `decode_grow`, `session_shrink`, `bench_rung`), `status` (`0=ok`, `1=disabled`, `2=insufficient_headroom`, `3=live_kv_exceeds`, `4=alloc_failed`, `5=unsupported`), `lease_gen`, `preserve_live_kv`, `preserve_hot_moe`, `old_kv_cells`, `new_kv_cells`, `live_kv_cells`, `old_moe_bytes`, `new_moe_bytes`, `moe_kept_slots`, `moe_evicted_slots`, `moe_d2d_bytes`, `moe_pcie_bytes`, `moe_groups_d2d`, `moe_groups_pcie`, `drain_sync_ms`, `moe_resize_ms`, `kv_resize_ms`, `sched_reserve_ms`, `total_ms`, and `vram_free_after[]`.

### 2.2 Per-Die VRAM Scaling Curves (`runs/c15c/vram_sweep/summary_scaling.json`)

Measured live on 4x Vega II Duo (`-sm layer -ts 27,22,28,23 -cmoe --moe-cache-mib 65536` + `mtp-GLM-5.4-Q3_K_S` pinned `MTL3`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, `peak = 371.5 W / 39.9 C`, `min_free = 3.10 GiB`):

| Config | Status | KV Total (MiB) | Compute Total (MiB) | MoE Cache (MiB) | Loaded Free VRAM `[MTL0, MTL1, MTL2, MTL3]` (GiB) | Notes |
|---|---|---:|---:|---:|---|---|
| `c8k_ub512_f16` | `ok` | `777.9` | `3,747.4` | `65,495.6` | `[6.89, 9.50, 8.57, 6.54]` | Baseline 8K F16 (`-ub 512`) |
| `c32k_ub512_f16` | `ok` | `3,036.9` | `3,952.2` | `65,495.6` | `[6.27, 9.00, 7.90, 5.93]` | `+204.8 MiB` compute vs 8K |
| `c64k_ub512_f16` | `ok` | `6,048.9` | `4,429.1` | `65,495.6` | `[5.44, 8.23, 6.91, 5.11]` | `+681.7 MiB` compute vs 8K |
| `c128k_ub512_f16` | `ok` | `12,072.9` | `5,600.1`* | `65,495.6` | `[3.78, 6.63, 4.89, 3.34]` | **128K F16 fits cleanly on all 4 dies** (`+1,852.7 MiB` compute vs 8K) |
| `c128k_ub256_f16` | `ok` | `12,065.1` | `4,136.8` | `65,495.6` | `[3.79, 6.96, 5.30, 4.05]` | `-ub 256` saves `1,463.3 MiB` compute at 128K |
| `c128k_np4_uni_ub512_f16` | `ok` | `12,080.8` | `5,600.1` | `65,495.6` | `[3.78, 6.62, 4.89, 3.36]` | `-np 4 --kv-unified` matches 1-slot KV + compute |
| `c256k_np4_uni_ub512_f16` | `ok` | `24,128.8` | `7,241.8` | `51,149.2` | `[4.27, 6.82, 5.11, 3.10]` | **256K F16 fits cleanly** (`50 GiB` MoE) |
| `c128k_ub512_q8_0` | `ok` | `6,481.7` | `5,309.3` | `65,495.6` | `[5.34, 7.97, 6.56, 4.54]` | `Q8_0` KV is `53.7%` of F16 (`-5.46 GiB`) |
| `c128k_ub512_turbo4` | `SIGABRT (-6)` | `4,037.3` | `0.0` | `65,495.6` | N/A | Crashes in `ggml_lightning_indexer` (`GGML_TYPE_TURBO4_0` unsupported by indexer) |

*\*Note: `c128k_ub512_f16` ran a smoke decode that emitted a second `sched_reserve` line; the clean single-reserve compute total (`5,600.1 MiB`, matching `c128k_np4_uni_ub512_f16`) is `MTL0=1,884.5, MTL1=950.4, MTL2=1,094.4, MTL3=668.8 + 1,001.9 MTP = 1,670.7 MiB`.*

**Exact Per-Die Scaling Laws (`GLM-5.4` + `MTP3`, `-ts 27,22,28,23`, `-ub 512`, `F16` KV):**
- **Static weights + MTP3 (`23,232.0 MiB`):** `MTL0 = 5,279.5`, `MTL1 = 3,646.1`, `MTL2 = 4,703.6`, `MTL3 = 4,600.3 + 5,002.6 MTP = 9,602.9 MiB`.
- **F16 KV linear slope (`94.125 KiB/tok` total):** `MTL0 = 26.500` (`24.75` MLA + `1.75` LID), `MTL1 = 20.375` (`19.125` MLA + `1.25` LID), `MTL2 = 26.000` (`24.75` MLA + `1.25` LID), `MTL3 = 21.250` (`19.125` MLA + `1.00` LID + `1.125` MTP). Fixed SWA KV (`768` cells) adds `10.97 MiB` (`MTL1`) and `12.66 MiB` (`MTL2`), plus `1.31 MiB` total Hadamard rotation buffers.
- **`sched_reserve` compute scaling (`8K -> 128K` adds `+1,852.7 MiB`):** `MTL0` stays flat (`1,884.5 MiB`), while `MTL1` grows `456.7 -> 950.4 MiB`, `MTL2` grows `448.7 -> 1,094.4 MiB`, and `MTL3` grows `957.5 -> 1,670.7 MiB` (trunk + MTP).
- **Hidden runtime discovery on `MTL0`:** On the first `ub=512` prefill, `MTL0` persistently allocates **`~1,440 MiB`** of unaccounted Metal driver/DIO staging memory (`unaccounted_mib`: `560 -> 2,005 MiB`), making **`MTL0` and `MTL3` the tightest headroom dies during live resizing** alongside display die `MTL1` (`~4.35 GiB` WindowServer overhead).
- **Coupled `-ts` static inefficiency:** Default `-cmoe --moe-cache-mib` splits MoE cache strictly in proportion to host expert bytes per die (`24.0 / 24.4 / 31.1 / 20.5%`), so the tightest die (`MTL3`, carrying the `5.0 GiB` MTP model, or `MTL0`) caps total MoE cache at `68.78 GiB` at `128K` while leaving `> 6 GiB` idle on `MTL1`. Adding `TOSH_MOE_CACHE_DIE_MIB=m0,m1,m2,m3` unlocks **`+4.84 GiB`** of static MoE capacity (`68.78 -> 73.62 GiB` in replay; `72.07 GiB` live at `128K` with `>= 2.84 GiB` free on all 4 dies) with zero dynamic overhead.

### 2.3 Live Calibration & Multi-Request Capture (`runs/c15c/live_cal/`)

1. **4-turn growing session (`static_128k_opt` `72.07 GiB` MoE vs `static_8k_opt` `84.96 GiB` MoE, `+12.89 GiB` lent, `peak = 413.5 W / 45.0 C`):**
   - Wall time fell `523.18 -> 484.85 s` (**`+7.99%` e2e committed tok/s**).
   - Active decode speed rose across all 4 turns: T1 `0.779 -> 0.910` (`+16.8%`), T2 `1.139 -> 1.431` (`+25.6%`), T3 `1.295 -> 1.643` (`+26.9%`), T4 `1.136 -> 1.321` (`+16.3%`, mean **`+21.4%`**).
   - Live `ubatch <= 8` hit rate rose `73.84% -> 76.99%`, cutting decode uploads `324,140 -> 279,357 MiB` (**`-13.82%`**) and total NVMe DIO `1,371,395 -> 1,314,728 MiB`.
   - **OLS calibration fitted to 128 live decode steps and 10 live prefill chunks:** `decode_base = 382.1 ms/step`, `dio_small_eff = 3,050.9 MiB/s` (`pure_reload = 2,979.1 MiB/s`, `77.1%` reload fraction), `prefill_non_reload = 9,017.5 ms/ub`, `dio_large = 3,217.7 MiB/s` (`89.2%` reload fraction), `sched_reserve = 45.0 ms`.
2. **Concurrent `-np 4 --kv-unified -c 2048` trace (`multi_np4_c2048`, `peak = 406.7 W / 47.0 C`, `min_free = 5.78 GiB`):**
   - Verified prefix reuse (`long_bg` reused `cache_n = 320` tokens from `seed_prefix`), late-arrival prefill/decode serialization (`78.3 s` ITL spike on `long_bg` and `short_late` while concurrent prefill ran; `ubatch > 8` hit rate dropped to `50.77%` vs `58.18%` for `ubatch <= 8`), and mid-flight client cancellation (`cancel_mid` cancelled cleanly after `4` tokens with `0` errors).

### 2.4 Root-Cause of `-c`-Dependent Parity Differences (`parity_probe` & `lc_ctrl_2048_off`)

In `growing_compare`, Turn 3 (`kv_used = 922`) differed at token 15 between `static_128k_opt` (`-c 131072, 72.07 GiB` MoE) and `static_8k_opt` (`-c 8192, 84.96 GiB` MoE). Similarly, in `c4_lifecycle` (Section 5.2), Turn C1 (`prompt_n = 424`, BEFORE any resize occurred) differed at token 0 between `lc_static_128k` (`-c 131072, ELASTIC_DISABLE=1`) and `lc_elastic_live` (`-c 2048, ELASTIC=1`).

We ran two isolated causal controls with `TOSH_C15C_ELASTIC_DISABLE=1` and the exact same single-buffer `72.07 GiB` MoE budget as the `128K` arm:
1. **`parity_probe` (`static_8k_same_moe`, `-c 8192, 72.07 GiB` MoE, `394.4 W / 48.0 C`):** matched `static_8k_opt` (`-c 8192, 84.96 GiB` MoE) **`128/128` (`100%`) bit-exact** across all 4 turns, while still diverging from `static_128k_opt` (`-c 131072, 72.07 GiB` MoE) at exact Turn 3 step 40 (`kv_used = 922`, `MTL1` where looped SWA layers reside).
2. **`lc_ctrl_2048_off` (`-c 2048, 72.07 GiB` MoE, `TOSH_C15C_ELASTIC_DISABLE=1`, `385.2 W / 39.9 C`):** matched `lc_elastic_live` (`-c 2048, 81.8 GiB` per-group `ELASTIC=1`) **`24/24` (`100%`) bit-exact** on C1, while diverging identically from `lc_static_128k` on `MTL1` at Step 1 (`kv_used = 424`; `MTL0` hits/misses were `18/462` bit-exact).

**Conclusion:** Neither MoE cache size nor C15-C elastic per-group buffers alter numerical output (`0` diffs). Both observations stem from an upstream `bellows-llama` `-c`-dependent numerical tie-break on `glm-loop` `MTL1` layers (where backing KV strides and `sched_reserve` layouts scale with `n_ctx`). All same-`-c` and `-c 8192 <-> 131072` held-out ABBA runs (`1,024/1,024`) and 5-rung live resize runs (`64/64`) were `100%` bit-exact.

---

## 3. C15-C.1 & C15-C.2: Static Tuning (Dev) and Calibrated Held-Out Replay

We built a deterministic event-driven simulator (`tools/c15c/replay_sim.py`, 8/8 unit tests in `tools/c15c/test_c15c.py`) using the calibrated live cost model (`runs/c15c/eval_v2/c15c_eval_results.json`) and real captured `GLM-5.4` `MOETRC02` expert routing streams split strictly by session into disjoint dev and held-out sets across 7 workload suites:
- `W1_growing_128k`: single session growing monotonically from `2K` to `126K` across 12 turns (`1,344` decode tok).
- `W2_agent_mix_128k`: mixed workload (short interactive coding sessions interleaved with one long `120K` session).
- `W2b_short_agent_128k`: interactive short/medium agent sessions (`<= 8K` active KV) under a `128K` logical context SLA.
- `W3_competing_spike`: concurrent multi-request burst peaking at `158K` total KV (tests Direction 2 admission wait vs tuned `160K` static split).
- `W4_heavy_burst_208k`: heavier concurrent multi-request burst peaking at `208K` total KV.
- `W5_zero_loan`: steady concurrent requests fitting within `128K` without KV pressure (zero-loan overhead test).
- `W6_adverse_thrash`: adverse high-miss multi-request regime for Direction 2.
- `W7_adverse_imm120k`: adverse immediate `120K`-token prompt on Turn 1 for Direction 1 (forces immediate grow with zero short-turn amortization).

### 3.1 C15-C.1 Dev Static-Split Freeze

On dev suites at equal per-die budgets (`>= 2.25 GiB` free on all 4 dies including display `MTL1`), decoupling per-die MoE budgets (`static_128k_opt_f16`: `73.62 GiB` MoE vs `static_128k_coupled_ts`: `68.78 GiB`) improved every suite (`W2b_short_agent`: `0.8199 -> 0.8839` e2e `+7.8%`, `1.1561 -> 1.2874` decode `+11.4%`). On competing dev suite `W3_competing_spike_dev`, increasing static KV from `128K` to `160K` (`static_160k_opt_f16`, `70.20 GiB` MoE) eliminated `1,365.7 s` of p95 KV admission wait and cut p95 TTFT from `2,245.8 s -> 1,825.3 s` (`-18.7%`). Frozen static F16 controls on dev: **`131,072` (`128K`)** for single/zero-loan/adverse suites and **`163,840` (`160K`)** for competing suites (with `256K` also reported on `W4`). `Q8_0` KV (`+5.45 GiB` static MoE -> `79.07 GiB` at 128K) is reported as a reference row; note `Q8_0` KV trades decode attention latency (`-19%..-39%` at depth on Vega II) and precision for static space.

### 3.2 C15-C.2 Held-Out Replay: Direction 1 (`Idle KV -> Experts`)

| Held-Out Suite | Policy | Avg MoE (GiB) | E2E tok/s (vs Opt F16) | Active Decode tok/s (vs Opt F16) | TTFT p95 (s) | ITL p95 (ms) | Miss MiB/tok | Resizes (Time) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`W2b_short_agent`** | `static_128k_coupled_ts` | `68.78` | `0.8203` (`-7.28%`) | `1.1502` (`-10.20%`) | `154.69` | `2,632.4` | `2,068.8` | `0` |
| *(short turns, 128K SLA)* | `static_128k_opt_f16` (ctrl) | `73.62` | `0.8847` (base) | `1.2808` (base) | `154.58` | `2,403.7` | `1,798.8` | `0` |
| | `static_128k_opt_q8kv` (ref) | `79.07` | `0.9509` (`+7.48%`) | `1.4210` (`+10.95%`) | `153.82` | `2,215.7` | `1,564.2` | `0` |
| | `dir1_kv_only_hot` | `84.65` | `1.0377` (**`+17.29%`**) | `1.6194` (**`+26.44%`**) | `153.03` | `2,047.0` | `1,301.5` | `0` (`0.00 s`) |
| | **`dir1_kv_comp_hot`** | **`86.46`** | **`1.0642` (`+20.29%`)** | **`1.6851` (`+31.57%`)** | **`153.03`** | **`1,980.4`** | **`1,228.2`** | `0` (`0.00 s`) |
| **`W2_agent_mix`** | `static_128k_opt_f16` (ctrl) | `73.62` | `0.2169` (base) | `1.2893` (base) | `4,574.77` | `2,483.7` | `1,776.9` | `0` |
| *(short + 120K mix)* | `dir1_kv_comp_cold_drop` | `81.40` | `0.2150` (`-0.88%`) | `1.6505` (`+28.02%`) | `4,892.75` | `2,062.5` | `1,262.5` | `8` (`4.28 s`) |
| | **`dir1_kv_comp_hot`** | **`81.49`** | **`0.2255` (`+3.96%`)** | **`1.6330` (`+26.66%`)** | **`4,553.85`** | **`2,086.0`** | **`1,279.9`** | `8` (`70.63 s`*) |
| | `oracle_zero_cost` | `81.48` | `0.2261` (`+4.24%`) | `1.6330` (`+26.66%`) | `4,545.03` | `2,086.0` | `1,279.9` | `8` (`0.00 s`) |
| **`W1_growing_128k`** | `static_128k_opt_f16` (ctrl) | `73.62` | `0.0651` (base) | `1.1773` (base) | `3,047.28` | `2,797.1` | `1,991.7` | `0` |
| *(94% cold DIO prefill)* | `dir1_kv_comp_cold_drop` | `78.62` | `0.0633` (`-2.76%`) | `1.3111` (`+11.36%`) | `3,156.86` | `2,873.3` | `1,739.1` | `6` (`3.18 s`) |
| | **`dir1_kv_comp_hot`** | **`78.61`** | **`0.0657` (`+0.92%`)** | **`1.3181` (`+11.96%`)** | **`3,048.86`** | **`2,599.0`** | **`1,715.0`** | `6` (`30.53 s`*) |
| **`W7_adverse_imm120k`** | `static_128k_opt_f16` (ctrl) | `73.62` | `0.0120` (base) | `0.9984` (base) | `19,478.43` | `3,097.8` | `2,383.9` | `0` |
| *(adverse: 120K on T1)* | **`dir1_kv_comp_hot`** | **`73.62`** | **`0.0120` (`+0.00%`)** | **`0.9984` (`+0.00%`)** | **`19,478.51`** | **`3,097.8`** | **`2,383.9`** | `1` (`0.09 s`) |

*\*Replay modeled hot-preserving compaction conservatively at `~5-9 s/resize` before C15-C.3 discovered the `293-354 ms` Hybrid `1-drop + N-D2D` mechanism. Notice that cold-drop loses `-0.88%` to `-2.76%` e2e on `W1`/`W2` despite fast `0.5 s` teardown because refilling evicted hot experts costs `+110-318 s` on p95 TTFT.*

### 3.3 C15-C.2 Held-Out Replay: Direction 2 (`Experts -> KV`), Zero-Loan, and Adverse

| Held-Out Suite | Policy | Avg MoE (GiB) | E2E tok/s | Active Decode tok/s | TTFT p95 (s) | KV Wait p95 (s) | Miss MiB/tok | Dir2 Loans (Refused) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`W3_competing_spike`** | `static_128k_opt_f16` | `73.62` | `0.4292` | `0.1918` | `2,220.85` | `1,351.60` | `837.6` | `0 (0)` |
| *(158K peak, 4 slots)* | **`static_tuned_160k_f16` (ctrl)** | **`70.20`** | **`0.4263`** | **`0.1964`** | **`1,786.68`** | **`0.00`** | **`877.6`** | `0 (0)` |
| | `dir2_exp_to_kv_guarded` | `72.09` | `0.4288` (`+0.59%`) | `0.1978` (`+0.71%`) | `1,781.15` (`-0.31%`) | `0.07` | `838.1` | `1 (0)` |
| | `both_dirs_hot` | `72.28` | `0.4287` (`+0.56%`) | `0.1978` (`+0.71%`) | `1,781.18` (`-0.31%`) | `0.10` | `838.1` | `1 (0)` |
| | `oracle_zero_cost` | `72.28` | `0.4292` (`+0.68%`) | `0.1980` (`+0.81%`) | `1,778.37` (`-0.47%`) | `0.00` | `838.1` | `1 (0)` |
| **`W4_heavy_burst_208k`** | `static_tuned_160k_f16` (ctrl) | `70.20` | `0.6037` | `0.2533` | `1,883.84` | `1,182.92` | `785.7` | `0 (0)` |
| *(208K peak, 4 slots)* | `static_256k_opt_f16` (ref) | `59.93` | `0.5938` | `0.2789` | `1,450.51` (`-23.0%`) | `0.00` | `840.5` | `0 (0)` |
| | `dir2_exp_to_kv_guarded` | `68.42` | `0.6090` (`+0.88%` vs 160K / `+2.56%` vs 256K) | `0.2888` | `1,416.17` (`-24.83%` vs 160K / **`-2.36%` vs 256K**) | `496.99` | `726.6` | `3 (45)` |
| | `oracle_zero_cost` | `68.21` | `0.6101` (`+1.06%` vs 160K / `+2.75%` vs 256K) | `0.2892` | `1,411.87` (`-2.66%` vs 256K) | `0.00` | `728.3` | `4 (0)` |
| **`W5_zero_loan`** | `static_tuned_128k_f16` (ctrl) | `73.62` | `0.4935` | `0.2321` | `2,188.99` | `0.00` | `595.9` | `0 (0)` |
| *(zero KV pressure)* | `dir1_alone_128k` / `both_dirs` | `83.95` | `0.5045` (`+2.23%`) | `0.2392` (`+3.06%`) | `2,150.40` (`-1.76%`) | `0.04` | `495.3` | `0 (0)` |
| | `dir2_exp_to_kv_guarded` | `73.62` | `0.4935` (`+0.00%`) | `0.2321` (`+0.00%`) | `2,188.99` (`+0.00%`) | `0.00` | `595.9` | `0 (0)` |
| **`W6_adverse_thrash`** | `static_tuned_128k_f16` (ctrl) | `73.62` | `0.0691` | `0.0950` | `2,865.65` | `0.00` | `2,900.3` | `0 (0)` |
| *(adverse Dir2)* | `dir2_exp_to_kv_guarded` | `73.62` | `0.0691` (`+0.00%`) | `0.0950` (`+0.00%`) | `2,865.65` (`+0.00%`) | `0.00` | `2,900.3` | `0 (0)` |

**Why Direction 2 Stops at C15-C.2:** Directly mirroring ReFrame Table 16, on `GLM-5.4` (where cold NVMe DIO prefill takes `~150-240 ms/tok` and KV takes only `94.125 KiB/tok` across 4 dies = `~3 GiB` per `32K` tokens), tuning the fixed static KV partition from `128K -> 160K` (`W3`) or `256K` (`W4`) eliminates `100%` of KV admission waits at minimal expert-cache cost (`3.4 GiB` per `32K` tokens), capturing `> 98%` of the zero-cost oracle's gain. Even a zero-overhead perfect-foresight Direction 2 oracle clears only `+0.68%` e2e / `-0.47%` p95 TTFT over `static_160k` on `W3` and `+2.75%` e2e / `-2.66%` p95 TTFT over `static_256k` on `W4` - far below the `+5%` e2e / `-15%` p95 TTFT bar and not worth the complexity of multi-request paged-KV leasing.

---

## 4. C15-C.3: Engine Architecture & Live 4-Die Transition-Cost Engineering

To validate Direction 1 (`Idle KV -> Experts`) on real hardware rather than relying on replay, we implemented opt-in live elastic partitioning in `bellows-llama` (all guarded behind `TOSH_C15C_ELASTIC=1` and reversible via `TOSH_C15C_ELASTIC_DISABLE=1`, zero behavior change when unset):

### 4.1 Implementation Summary
- **KV Capacity Resizing (`llama-kv-cells.h`, `llama-memory.h`, `llama-kv-cache.{h,cpp}`, `llama-kv-cache-dsa.{h,cpp}`, `llama-kv-cache-dsa-iswa.{h,cpp}`):** Added `resize_capacity(new_kv_size, preserve_live, backends_by_buft)` with strict live-cell bounds checking (`max_live_cell_p1 > new_kv_size` refuses with `0` mutation), HBM2 D2D async copy (`ggml_backend_tensor_copy_async`), automatic zero-overlap host-staging fallback on both live grow and live shrink when `old_kv + new_kv` would breach the per-die `2.5 GiB` VRAM headroom floor (testable via `TOSH_C15C_FORCE_KV_HOST_STAGE=1`), non-destructive old-buffer rebuild + live-data restoration if allocation fails after zero-overlap teardown (`TOSH_C15C_INJECT_FAIL=kv_alloc` and `kv_alloc_post_clear`), and scalable-only KV accounting (`scalable_bytes`) excluding fixed SWA/rotation buffers.
- **Per-Group Elastic MoE Cache (`llama-moe-cache.{h,cpp}`):** Under `TOSH_C15C_ELASTIC=1`, allocates each of the 13 MoE expert groups in its own `g.ctx`/`g.buf` Metal buffer (rather than one monolithic `~20 GiB` buffer per die), adds `moe_cache_lru::collect_survivors()` + `resize_from_survivors()` preserving CRF/token-age/class lists and coalescing contiguous slot runs, picks the smallest qualifying single-group victim per die (falling back to multi-group eviction only if no single group suffices), recovers dropped groups on mid-resize allocation failure (`TOSH_C15C_INJECT_FAIL=moe_alloc` / `moe_alloc_mid`), dynamically rescales C15-A `stage_prot` key budgets (`round(rho * g.n_slots)`) across resizes, and parallelizes 4-die `resize_budgets()` with live per-group VRAM headroom checks.
- **Coordinated Partition API & Paired MTP3 (`llama-ext.h`, `llama-context.{h,cpp}`, `common/speculative.cpp`):** `llama_c15c_resize_partition` enforces scalable-KV + symmetric signed compute-growth preflight (`((int64_t) target_kv - (int64_t) old_kv) * 4096`), drains all GPU queues before ownership changes, shrinks MoE before growing KV (and shrinks KV before growing MoE) with atomic cross-pool rollback if the second step fails, resizes paired `ctx_dft` (MTP3) KV + compute buffers, dynamically grows/rehashes `common_suffix_drafter` both in `begin()` and mid-decode in `append()`, and publishes a monotonic `lease_gen` only after all 4 dies synchronize.
- **Server Direction 1 Controller (`tools/server/server-context.cpp`):** Advertises `n_ctx_slot() == c15c_elastic_max_ctx` (`131,072`, zero capacity loss) and initializes `server_prompt_cache` (`--cache-ram`) to `c15c_elastic_max_ctx` while starting physical KV at `MIN_CTX` (`8,192`) with expanded MoE (`MOE_MIN`); automatically triggers `prompt_cache_grow` before restoring large cached prompts, `prompt_grow` / `decode_grow` across power-of-two rungs (with per-slot refusal caching eliminating retry spam and physical `llama_n_ctx(ctx_tgt)` draft capping preventing MTP3 KV overflow on refusal), and `session_shrink` on empty-slot session reset.

### 4.2 Two Critical MacPro7,1 Hardware Discoveries (Invisible to Offline Replay)

1. **`AMDRadeonX5000` macOS Metal `orphan` VRAM Queue (`23.22 GiB` Retained on Release):** Initial C15-C.3 live runs tripped `bellows-gpu-run`'s `2.25 GiB` VRAM guard (`MTL3 free = 0.61 GiB`, `MTL1 free = 0.64 GiB`) despite freeing MoE buffers before allocating replacements. Profiling `ioreg` revealed that standard `[MTLBuffer release]` on discrete Vega20 under macOS parks freed private buffers (up to `23.22 GiB`) in the driver's asynchronous `orphan` queue rather than returning pages to `vramFreeBytes`.
   - **Fix (`bellows-llama/ggml/src/ggml-metal/ggml-metal-device.m`):** Strictly opt-in under `TOSH_C15C_ELASTIC=1` (not `DISABLE=1`) for private owned buffers `>= 64 MiB`: detach from `MTLResidencySet` first, mark `[metal setPurgeableState:MTLPurgeableStateEmpty]`, and issue a synchronous 64-byte blit flush. Freed VRAM returns immediately to `ioreg vramFreeBytes` (`min_free >= 2.75 GiB` across all 5 rungs).
2. **Shared MPX PCIe Bounce Cliff (`21-25 s`) vs Hybrid `1-Drop + N-D2D` (`293-354 ms`):** Full hot-preserving resize bounced `~29 GiB` of expert groups D2H+H2D concurrently across the two dual-die MPX PCIe Gen3 x16 links, achieving only `~0.6-1.1 GiB/s/die` (`21.2-25.1 s` per resize), whereas pure HBM2 D2D compaction of the remaining groups ran at `~300-480 GB/s` (`108-174 ms` for `51.5 GiB`!).
   - **Hybrid `1-Drop + N-D2D` Solution (Default in `llama-moe-cache.cpp`; Full PCIe opt-in via `TOSH_C15C_ELASTIC_BOUNCE_PCIE=1`):** On each die, cold-drop ONLY the single smallest victim group (`0 ms` PCIe) to immediately unlock `4-7 GiB` of HBM2 headroom, then HBM2 D2D-compact all remaining `N-1` groups (`~63%` of resident hot experts preserved) directly in VRAM!

### 4.3 Live 4-Die 5-Rung Transition-Cost Benchmark (`runs/c15c/c3_live/`)

All 3 modes served Turn 1 (`prompt_n = 439`, `32` tokens), executed 5 consecutive live resizes (`8K -> 16K -> 32K -> 64K -> 128K -> 8K`) with **`470` live KV cells preserved across every rung**, and served Turn 2 (`cache_n = 470`, `prompt_n = 28`, `32` tokens). `peak = 562.8 W / 44.0 C`, `min_free = 2.99 GiB` (`0` guard trips), **`100%` greedy parity (`turn1_exact=True, turn2_exact_after_5_resizes=True`, `64/64` tokens)**:

| Rung (`live_kv=470`, `adv_ctx=131072`) | Full PCIe Bounce (`BOUNCE_PCIE=1`) | Cold-Drop (`PRESERVE_HOT=0`) | **Hybrid `1-Drop + N-D2D` (Default)** | Hybrid Breakdown (`moe / kv / sched` ms) & D2D GiB | Hybrid Free VRAM After `[MTL0..3]` (GiB) |
|---|---:|---:|---:|---|---|
| `gen=1`: `8K -> 16K` | `25,071.3 ms` (`29.4G` PCIe) | `248.4 ms` | **`293.1 ms`** (`85.5x` faster) | `212.8 / 19.6 / 58.6` (`51.54 GiB` D2D) | `[2.90, 6.60, 2.80, 2.79]` |
| `gen=2`: `16K -> 32K` | `23,644.9 ms` (`29.2G` PCIe) | `278.2 ms` | **`323.3 ms`** (`73.1x` faster) | `207.8 / 58.0 / 55.8` (`50.52 GiB` D2D) | `[2.88, 6.63, 2.80, 2.76]` |
| `gen=3`: `32K -> 64K` | `22,816.0 ms` (`28.7G` PCIe) | `269.4 ms` | **`327.5 ms`** (`69.7x` faster) | `202.1 / 66.2 / 57.5` (`48.44 GiB` D2D) | `[2.83, 6.67, 2.75, 2.73]` |
| `gen=4`: `64K -> 128K` | `21,236.2 ms` (`27.6G` PCIe) | `286.6 ms` | **`353.7 ms`** (`60.0x` faster) | `200.5 / 95.9 / 55.4` (`44.31 GiB` D2D) | `[2.72, 6.81, 2.61, 2.53]` |
| `gen=5`: `128K -> 8K` | refused in pre-signed build | `285.9 ms` | **`313.8 ms`** | `182.2 / 14.5 / 115.1` (`38.75 GiB` D2D) | `[2.91, 6.53, 2.75, 2.79]` |
| **Post-5-Resize Turn 2 (`cache_n=470`)** | `35.69 s` (`ttft 15.67 s`) | `41.72 s` (`+12.38 s` refill, `ttft 25.85 s`) | **`35.67 s` (`+6.33 s` refill, `ttft 19.42 s`, `dec 1.908 t/s`)** | Static `8K` control (no resizes): `29.34 s` (`ttft 13.09 s`, `dec 1.908 t/s`) | **Cuts cold-drop refill penalty in half (`-6.05 s`) at `1/75th` PCIe latency** |

---

## 5. C15-C.4: Live 4-Die Paired ABBA & Lifecycle Validation

### 5.1 Paired Alternating ABBA (`runs/c15c/c4_abba/c4_abba_summary.json`)

Executed on the **same Release binary** (`OFF_1 -> ON_1 -> ON_2 -> OFF_2`, toggled via `TOSH_C15C_ELASTIC_DISABLE=1`, `--cool-to 62`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, `peak = 500.0 W / 48.0 C`, `min_free = 2.84 GiB`, `0` guard trips) on 4 held-out multi-turn interactive coding turns (`2` independent 2-turn sessions, `256` committed tokens/arm, `131,072` advertised `n_ctx` on all 4 arms).
- **`OFF` (Static Tuned `128K` Control):** `-c 131072`, `TOSH_MOE_CACHE_DIE_MIB=17400,18000,20400,15600` (`71,400 MiB` = `69.73 GiB` nominal / `71.36 GiB` allocated).
- **`ON` (Elastic Direction 1 `8K <-> 128K`):** `-c 8192`, `TOSH_C15C_ELASTIC=1`, `MOE_MIN=20400,20800,24000,18600` (`83,800 MiB` = `81.84 GiB`, **`+12.1 GiB` lent** from idle KV + compute), `MIN_FREE_MIB=2304`, `advertised_n_ctx=131072`.

| Arm | Adv `n_ctx` | Wall (s) | E2E tok/s | Active Decode tok/s | TTFT p95 (ms) | ITL p95 (ms) | `ub<=8` Hit Rate | Decode Uploads (MiB) | Total DIO (MiB) | Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `off_1` (`DISABLE=1`) | `131,072` | `372.07` | `0.6880` | `1.3294` | `74,670.9` | `2,857.8` | `73.14%` | `560,058.6` | `1,042,840.3` | `256/256` |
| `on_1` (`ELASTIC=1`) | `131,072` | `331.14` | `0.7731` | `1.5533` | `74,125.0` | `2,596.7` | `77.54%` | `467,295.3` | `932,702.7` | `256/256` |
| `on_2` (`ELASTIC=1`) | `131,072` | `331.74` | `0.7717` | `1.5548` | `73,049.7` | `2,594.6` | `77.54%` | `467,295.3` | `932,702.7` | `256/256` |
| `off_2` (`DISABLE=1`) | `131,072` | `369.88` | `0.6921` | `1.2940` | `73,051.3` | `3,046.2` | `73.14%` | `560,058.6` | `1,042,840.3` | `256/256` |
| **Mean `OFF -> ON` Delta** | **`0` loss** | **`-39.54 s`** | **`+11.93%`** | **`+18.48%`** | **`-0.37%`** | **`-12.07%`** | **`+4.40 pp`** | **`-16.56%` (`-90.59 GiB`)** | **`-10.56%` (`-107.56 GiB`)** | **`1,024/1,024` (`100%`)** |

Additional ABBA details:
- Replicate upload and DIO byte counts were **100% byte-exact identical** (`on_1 == on_2`, `off_1 == off_2`), and MTP3 draft acceptance was identical across all 4 arms (`41/63, 47/50, 39/71, 45/52`).
- Cached Turn 2 (`code_edit`, `cache_n=265`) and Turn 4 (`prose_doc`, `cache_n=267`) TTFT dropped **`-24.7%`** (`19.88 -> 14.98 s`) and **`-16.3%`** (`17.18 -> 14.38 s`).

### 5.2 Live Automatic Lifecycle, Edge-Case, & Safety Validation (`runs/c15c/c4_lifecycle/` & `runs/c15c/c4_edge/`)

Verified live end-to-end on 4x Vega II Duo (`c4_lifecycle` `peak = 465.0 W / 53.0 C`, `c4_edge` `peak = 468.3 W / 45.0 C`, `min_free = 2.84 GiB`, `0` guard trips):
1. **Automatic `prompt_grow` (`2048 -> 4096`, `lease_gen=1`, `live_kv_cells=447` preserved):** Triggered seamlessly when Turn C2 arrived (`n_prompt = 1,994`, `cache_n = 447`), completing in **`286.03 ms`** (`drain 0.04 / moe 210.1 / kv 16.3 / sched 57.7 ms`, `50.75 GiB` D2D, `0` PCIe, `free = [3.08, 6.66, 2.97, 2.96] GiB`).
2. **Automatic `session_shrink` (`4096 -> 2048`, `lease_gen=2`, `live_kv_cells=0`):** Triggered seamlessly when independent short Session D (`prompt_n = 183`) cleared the slot, reclaiming MoE capacity in **`326.98 ms`** (`drain 0.04 / moe 208.4 / kv 4.8 / sched 111.1 ms`, `53.36 GiB` D2D, `0` PCIe, `free = [3.05, 6.70, 2.94, 2.95] GiB`), and Session D matched `lc_static_128k` **`24/24` (`100%`) bit-exact**.
3. **Live Mid-Generation `decode_grow` + Forced Zero-Overlap KV Host-Staging (`runs/c15c/c4_edge/`, `TOSH_C15C_FORCE_KV_HOST_STAGE=1`):** Starting at `MIN_CTX = 1024` with `n_predict = -1` and live MTP3 + `common_suffix_drafter`, generation automatically crossed `961` live KV cells and executed **`decode_grow 1024 -> 2048` in `348.6 ms`** (`drain 0.5 / moe 207.0 / kv_host_stage 83.1 / sched 56.2 ms`, `free = [3.10, 6.70, 2.99, 2.98] GiB`), continued cleanly to token `520` past the `1024` boundary with zero MTP3/draft warnings, handled cancellation, then ran `session_shrink 2048 -> 1024` in **`309.8 ms`** and served a follow-up turn (`24` tok, `err=None`).
4. **Live `prompt_cache` (`--cache-ram`) Grow-Before-Load (`runs/c15c/c4_edge/`):** Turn A1 (`1,986` tok) ran `prompt_grow 2048 -> 4096` (`225.7 ms`, `ttft = 316.15 s`), Turn B (`169` tok) saved A1 into `prompt_cache` and ran `session_shrink 4096 -> 2048` (`316.4 ms`, `65.8%` hot preserved), and Turn A2 (`2,005` tok) triggered **`prompt_cache_grow 2048 -> 4096` in `260.8 ms` (`68.3%` hot preserved) BEFORE `prompt_load`**, restoring **`1,993/1,993` cached KV tokens** (evaluating only `12` new tokens, `ttft = 9.62 s` = **`32.9x` faster** than cold prefill, `5/5` MTP3 draft acceptance).
5. **True `>2048` Headroom Refusal & Post-Refusal Recovery (`MIN_FREE_MIB=99999`, `runs/c15c/c4_edge/`):** A `2,228`-token prompt exceeding `2048` triggered exactly **`1` refused `prompt_grow` event** (`status = 2`, `lease_gen = 0`, zero retry spam) and returned HTTP 400 `exceed_context_size_error` (`0` tokens emitted), after which a short prompt recovered cleanly (`24` tok, `err=None`; `24/24` parity in `c4_lifecycle`).
6. **C1 Parity Attribution:** Turn C1 (`-c 2048`, before any resize) differed from `lc_static_128k` (`-c 131072`) due to the upstream `glm-loop` `-c` sensitivity on `MTL1`, confirmed `24/24` bit-exact against the `TOSH_C15C_ELASTIC_DISABLE=1` `-c 2048` control `lc_ctrl_2048_off` (Section 2.4).

---

## 6. C15-C.5: Eviction Predictor Ablation on Elastic Pools

Evaluated across the complete 2x2 factorial of **loop-pass weighting (C15-B)** x **workflow-stage eviction shielding (C15-A)** (`runs/c15c/eval_v2/c15c_eval_results.json`, verified by `test_prefill_chunk_charges_true_physical_passes_under_pass_1x` and `test_c5_predictor_2x2_factorial_is_distinct` in `tools/c15c/test_c15c.py`):

| Held-Out Suite (Elastic Mode) | `pass_1x` (`1x` Unweighted LRU) | `lru` (`2x` Pass-Weighted `ClassLRU`, Default) | `stage_1x` (C15-A `rho=0.75` + `1x` LRU) | `stage_pass` (C15-A `rho=0.75` + `2x` Pass-Weighted) |
|---|---:|---:|---:|---:|
| `W1_growing_128k` (Miss MiB/tok / E2E) | `1,717.61` (`+0.15%`) / `0.0657` | `1,715.03` (base) / `0.0657` | **`1,608.31` (`-6.22%`)** / `0.0658` | `1,609.99` (`-6.12%`) / `0.0658` |
| `W2_agent_mix_128k` (Miss MiB/tok / E2E) | `1,299.76` (`+1.55%`) / `0.2252` | **`1,279.93`** (base) / **`0.2255`** | `1,319.09` (`+3.06%`) / `0.2248` | `1,307.81` (`+2.18%`) / `0.2250` |
| `W2b_short_agent_128k` (Miss MiB/tok / E2E) | `1,227.58` (`-0.05%`) / `1.0645` | `1,228.17` (base) / `1.0642` | `1,266.70` (`+3.14%`) / `1.0501` | `1,260.20` (`+2.61%`) / `1.0525` |
| `W3_competing_spike` (Miss MiB/tok / E2E) | `866.28` (`+3.36%`) / `0.4270` | `838.08` (base) / `0.4287` | `842.25` (`+0.50%`) / `0.4285` | **`820.62` (`-2.08%`)** / `0.4298` |

**Finding:** Keeping `2x` pass-weighted `ClassLRU` (C15-B) outperforms unweighted `pass_1x` by `1.55%-3.36%` on multi-turn and competing workloads (`W2`, `W3`) and similarly improves `stage_pass` over `stage_1x` (`-11.3` MiB/t on `W2`, `-6.5` MiB/t on `W2b`, `-21.6` MiB/t on `W3`). On enlarged `85 GiB` elastic pools (`W2`/`W2b`), static `rho=0.75` C15-A stage pinning slightly over-pins short-turn pools (`+2.18%..+3.14%` miss MiB/tok), whereas it still reduces misses on long/contended regimes (`-6.12%..-6.22%` on `W1`, `-2.08%` on `W3` with `stage_pass`). Keep `2x` pass-weighted `ClassLRU` as the default elastic policy and leave C15-A stage protection independently opt-in (now dynamically rescaling `k_target = round(rho * g.n_slots)` on elastic resize).

---

## 7. Verification Record & Manifests

### 7.1 Opt-In Controls & Production Safety
- `TOSH_C15C_TRACE=<path>`: opt-in JSONL telemetry (default unset, zero overhead).
- `TOSH_MOE_CACHE_DIE_MIB=m0,m1,m2,m3`: opt-in explicit per-die MoE cache budgets in MiB (default unset, falls back to proportional `-cmoe` split).
- `TOSH_C15C_ELASTIC=1`: opt-in Direction 1 elastic partitioning (default OFF, `-np 1` only; `TOSH_C15C_ELASTIC_DISABLE=1` hard kill-switch). Sub-knobs: `TOSH_C15C_ELASTIC_MIN_CTX`, `TOSH_C15C_ELASTIC_MAX_CTX`, `TOSH_C15C_ELASTIC_MOE_MIN`, `TOSH_C15C_ELASTIC_MOE_MAX`, `TOSH_C15C_ELASTIC_PRESERVE_HOT=1|0`, `TOSH_C15C_ELASTIC_MIN_FREE_MIB`, `TOSH_C15C_ELASTIC_BOUNCE_PCIE=0|1`, `TOSH_C15C_BENCH_RUNGS`, `TOSH_C15C_FORCE_KV_HOST_STAGE=0|1`, `TOSH_C15C_INJECT_FAIL=kv_alloc|kv_alloc_post_clear|moe_alloc|moe_alloc_mid`.

### 7.2 Automated Tests & Hardware Gates
- **Python unit suite:** `python3 -m unittest tools/c15c/test_c15c.py` -> **8/8 PASS** (exact replay parity, headroom guard, Direction 1 & 2 lease invariants, `pass_1x` physical-pass billing, and distinct 2x2 C15-C.5 predictor factorial).
- **C++ CPU & GPU 3 `MTL_DEBUG_LAYER=1` suites (`0` Metal validation warnings):**
  - `test-c` PASS; `test-server-component` **91/91 PASS** (`568` assertions).
  - `test-kv-cache` PASS (8 `resize_capacity` checks including live-guard refusal, `kv_alloc` pre-clear rollback, `TOSH_C15C_FORCE_KV_HOST_STAGE=1` live grow + shrink, and `kv_alloc_post_clear` post-teardown rebuild + live-data recovery).
  - `test-llama-archs -a '^(glm-loop|inkling2_loop)$'` **13/13 PASS** (10 `check_c15c_elastic_resize` GPU checks covering `lease_gen=1..7`, headroom refusal, `preserve_hot=1` & `0`, `cpu_share`, Metal GPU `FORCE_KV_HOST_STAGE=1` live shrink/grow, `kv_alloc_post_clear` cross-pool KV+MoE rollback, `moe_alloc_mid` dropped-group recovery + KV rollback, and simultaneous `TOSH_C15C_ELASTIC=1` + `TOSH_MOE_CACHE_STAGE_PROT_PATH` dynamic `rho` rescaling; `NMSE <= 3.6e-9`, `-v 4` confirmed `hits > 0`).
- **Kill-the-Mutant:** Breaking the `max_live > new_kv_size` guard in `llama-kv-cache.cpp` immediately failed `test-kv-cache` (`rc=134`); reverted and re-verified green.

### 7.3 Run Artifact Manifest (Git-Ignored under `runs/c15c/`)
- `runs/c15c/vram_sweep/summary_scaling.json` + `scaling.smc.jsonl` (9-config hardware memory scaling sweep, `max 371.5 W / 39.9 C`, `min_free 3.10 GiB`).
- `runs/c15c/live_cal/{static_128k_opt,static_8k_opt,static_8k_same_moe,multi_np4_c2048}.*` + `{growing_compare_summary,parity_probe_summary}.json` (`max 413.5 W / 48.0 C`, `min_free 2.44 GiB`).
- `runs/c15c/eval_v2/c15c_eval_results.json` (calibrated dev + held-out C15-C.1/C.2/C.5 replay sweep with complete 2x2 predictor factorial).
- `runs/c15c/c3_live/{c3_rungs_summary,c3_rungs_full_pcie_summary}.json` + `c3_rungs_hybrid.power.jsonl` (`max 562.8 W / 44.0 C`, `min_free 2.99 GiB`).
- `runs/c15c/c4_abba/c4_abba_summary.json` + `c4_abba.power.jsonl` (`max 500.0 W / 48.0 C`, `min_free 2.84 GiB`).
- `runs/c15c/c4_lifecycle/{c4_lifecycle_summary,lc_ctrl_2048_off}.json` + `{c4_lifecycle,ctrl2048}_power.jsonl` (`max 465.0 W / 53.0 C`, `min_free 2.84 GiB`).
- `runs/c15c/c4_edge/c4_edge_probe_summary.json` + `edge_power.jsonl` + `edge.gpu.json` (`max 468.3 W / 45.0 C`, live `decode_grow` + `FORCE_KV_HOST_STAGE=1`, `>2048` HTTP 400 refusal + recovery, and `prompt_cache_grow` `1,993/1,993` hit).

### 7.4 Limitations & Next Steps
1. **Single-slot scope (`-np 1`):** Live `TOSH_C15C_ELASTIC=1` intentionally restricts to `-np 1` Direction 1 (`Idle KV -> Experts`). Multi-request Direction 2 (`Experts -> KV`) was stopped at C15-C.2 because tuned static splits capture `> 98%` of the oracle bound.
2. **Upstream `glm-loop` `-c` numerical tie-break:** As isolated by `parity_probe` and `lc_ctrl_2048_off`, changing `n_ctx` (`2048`/`8192` vs `131072`) can flip a near-tie greedy token on `MTL1` looped SWA layers even with `TOSH_C15C_ELASTIC_DISABLE=1`. Worth a targeted upstream `glm-loop` precision audit if cross-`-c` bit-exactness on long prompts is required.
3. **Cold DIO prefill dominance at long context:** On `W1_growing_128k` (`94%` cold DIO prefill), MoE cache gains improve active decode (`+11.96%..+18.48%`) while full-layer prefill remains NVMe-DIO bound (`~3.2 GiB/s`), which is orthogonal to VRAM partitioning.
