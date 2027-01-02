# C15-E: Owner-Die Large-Batch MoE Prefill Placement on 4x Vega II Duo (`GLM-5.4` `-cmoe`)

- **Date:** 2027-01-01
- **Repository & Revision:** `malzzz/bellows` (`main` base `77b5be132d34b42d5ab6d32592540d694ec7a989`, uncommitted local working tree pending commit confirmation)
- **Hardware:** `MacPro7,1` (16-core Xeon W-3245, 176 GiB RAM, 4x AMD Radeon Pro Vega II Duo `gfx906`, 32 GiB HBM2/die, Metal wave64)
  - Physical registry IDs verified via `tools/bellows-gpu-run map`:
    - `MTL0 = 0x0000000100000ca3` (pci `0x1000007a0`, XGMI hive `4647982285908506405`, headless)
    - `MTL1 = 0x0000000100000ca7` (pci `0x1000007a4`, XGMI hive `4647982285908506405`, DISPLAY)
    - `MTL2 = 0x0000000100000cac` (pci `0x1000006da`, XGMI hive `9354473006829883129`, headless)
    - `MTL3 = 0x0000000100000caa` (pci `0x1000006d6`, XGMI hive `9354473006829883129`, headless)
- **Model & Serving Stack:** `GLM-5.4-LoopAware-IQ2` (`199.87 GiB`, 19 GGUF shards, 78 physical layers = 3 dense lead `blk.0..2` + 75 MoE `blk.3..77` / 103 virtual passes with `blk.26..53` looped 2x, 256E/8A) + `mtp-GLM-5.4-Q3_K_S.gguf` (`--spec-draft-n-max 3`), `-sm layer -ts 27,22,28,23 -ngl 999 -cmoe -b 512 -ub 512 -np 1 -fa on -fit off`, `GGML_METAL_DEVICES=4`, `LLAMA_MOE_CACHE_DIRECT_IO=1`.
- **Disposition:** **GO (opt-in `TOSH_C15E_OWNER_PREFILL=1`, default OFF, reversible via `TOSH_C15E_OWNER_PREFILL_DISABLE=1`)**. Unblocks **C15-D** with `TOSH_C15E_OWNER_PREFILL=1` as the winning verified layer-split `-cmoe` prefill placement baseline and supplies the remaining exposed transfer wait breakdown by physical layer and loop pass.

---

## 1. Executive Summary

Stock `bellows-llama` (`llama-moe-cache.cpp` + `ggml-backend.cpp`) falls back from the per-die slot-mapped `llama_moe_cache` path to host-weight `GGML_OP_MUL_MAT_ID` whenever a prefill microbatch exceeds `max_batch = 32` rows (or exceeds a group's slot count). `ggml_backend_sched` then scans `for (int b = 0; b < src_backend_id; b++)` and offloads all 103 virtual MoE layers (`309` projections) to `MTL0`, ignoring the `61+ GiB` of live cached experts already resident on `MTL1..3` while adding `+84` extra graph splits (`403` vs `319`) and up to `2.04 GiB` of cross-die activation ping-pong per microbatch.

Adding a minimal, opt-in owner-die placement hint in `llm_graph_context::build_lora_mm_id` (`TOSH_C15E_OWNER_PREFILL=1`, default OFF, kill-switch `TOSH_C15E_OWNER_PREFILL_DISABLE=1`) pins host-weight `MUL_MAT_ID` ops to their cache-owning Metal backend when `cparams.op_offload && ggml_backend_supports_op(owner, res) && ggml_backend_offload_op(owner, res)`, preserving exact read-only cache semantics (zero LRU perturbation or slot eviction during large prefill) and safe CPU/stock fallback when unsupported.

### Headline Paired 4-Arm ABBA Results (Same Binary, `OFF_1 -> ON_1 -> ON_2 -> OFF_2`)

| Paired 4-Arm ABBA Suite (`GLM-5.4` + `MTP3`, 5 turns x 64t = 320t/arm) | Per-Die MoE Budget (MiB) | Warm TTFT Mean (s) | Cold TTFT (s) | 5-Turn Wall (s) | E2E Committed (tok/s) | Active Decode (tok/s) | ITL p95 (ms) | Greedy Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Uninstrumented Matched-Headroom 8K** (`--no-c15c-trace`, `TOSH_ADD_RMS_MUL_DISABLE=1`) | `OFF`: `20400,20800,24000,18600` (`81.84G`)<br>`ON`: `20400,20400,22400,17400` (`78.71G`) | `70.96 -> 43.52` (**`-38.68%`**, `-27.45s`) | `70.94 -> 69.57` (`-1.92%`) | `564.01 -> 458.69` (**`-18.67%`**, `-105.3s`) | `0.5674 -> 0.6976` (**`+22.96%`**) | `1.5314 -> 1.4902` (`-2.69%`, `-3.13G` slots) | `2,734 -> 2,708` (`-0.93%`) | **`960/960` (`100.0%`)** |
| **Static 128K Equal Capacity** (`TOSH_C15C_TRACE`, `TOSH_ADD_RMS_MUL_DISABLE=1`) | Both: `16800,17400,19200,14400` (`67.80G`) | `72.85 -> 49.16` (**`-32.51%`**, `-23.69s`) | `70.92 -> 69.86` (`-1.49%`) | `624.73 -> 529.99` (**`-15.16%`**, `-94.7s`) | `0.5122 -> 0.6038` (**`+17.88%`**) | `1.2208 -> 1.2160` (`-0.39%`, flat) | `2,799 -> 2,867` (`on_1`: `2,822`) | `911/960` (`off_1==on_1==off_2`: **`320/320`**, `0`-expert cache diff) |
| **Default-Flags 8K Equal Capacity** (`TOSH_C15C_TRACE`, default `ADD+RMS_NORM+MUL` ON) | Both: `19200,19600,22400,17400` (`78.60G`) | `71.58 -> 45.04` (**`-37.08%`**, `-26.54s`) | `72.46 -> 71.00` (`-2.02%`) | `596.35 -> 493.28` (**`-17.28%`**, `-103.1s`) | `0.5366 -> 0.6487` (**`+20.89%`**) | `1.3485 -> 1.3234` (`-1.87%`*) | `2,226 -> 2,724`* | `340/960`* (localized to 3 `MTL1` `ADD_RMS_MUL` flips; see Sec. 5) |

*\*In the default-flags 8K suite, `OFF_1 == OFF_2` (`320/320`) and `ON_1 == ON_2` (`320/320`), while `OFF` vs `ON` diverged at Turn 0 token 5 due to 3 `MTL1` `ADD+ADD + RMS_NORM+MUL` <-> `ADD + ADD+RMS_NORM+MUL` Metal fusion flips (Section 5), confounding decode acceptance (`draft=6/33` vs `27/81`) and `ITL p95` across different continuations. Holding `ADD+RMS_NORM+MUL` constant (`TOSH_ADD_RMS_MUL_DISABLE=1` on both arms) eliminates that confound (`960/960` exact in matched-headroom 8K, `320/320` exact on `off_1 == on_1 == off_2` with `257,005 == 257,005` decode hits in Static 128K) and confirms flat decode (`-0.39%` at equal capacity) and flat/improved `ITL p95` (`-0.93%`).*

### Countervailing Cost Discovered & Bounded

Placing `MUL_MAT_ID` on `MTL1..3` is **not free in VRAM**:
1. **Per-die compute staging buffer growth (`sched_reserve`):** Moving large host-weight `MUL_MAT_ID` onto `MTL1..3` frees `-288.4 MiB` on `MTL0` at 8K (`-168.4 MiB` at 128K) because `MTL0` no longer stages `MTL1..2`'s `984 MiB` looped-layer tensors, but adds **`+1,135 / +1,144 / +1,160 MiB`** on `MTL1/2/3` at 8K (`+3.08 GiB` net across 4 dies) and **`+762 / +619 / +1,048 MiB`** at 128K (`+2.21 GiB` net). At C15-C's original `20400,20800,24000,18600` 8K budget, `MTL2` fell to `1.66 GiB` free (tripping the `2.25 GiB` `bellows-gpu-run` VRAM guard, `rc=86`).
2. **Post-prefill per-die Direct I/O staging & C15-C elastic resize headroom:** Under `ON`, `MTL2` and `MTL3` allocate per-die DIO/upload staging during large prefill (`-1.06 GiB` on `MTL2`, `-1.32 GiB` on `MTL3` after Turn 1 + rung 1). At `19200,19600,22400,17400`, C15-C's headroom guard cleanly refused rung 2 (`status=2`, `MTL2 free=2207.4 < 2304 MiB`) with zero crash, zero KV loss, and exact parity. Budgeting `19200,19600,20800,15800 <-> 16800,17400,18000,13200` passed **5/5** live C15-C elastic resizes (`8K->16K->32K->64K->128K->8K`) in `256.9-304.7 ms` with `vfree >= 2.79 GiB` on all 4 dies and `64/64` exact parity.
3. **Net verdict on VRAM tradeoff:** Even when `ON` pays `-3.13 GiB` of MoE cache slots (`78.71` vs `81.84 GiB`) to strictly beat `OFF`'s minimum VRAM floor (`>= 3.08 GiB` vs `2.77 GiB`), `ON` still delivers **`-38.68%` warm TTFT**, **`-18.67%` wall time**, and **`+22.96%` committed tok/s** with `960/960` bit-exact parity (`-2.69%` active decode from the `-0.83 pp` decode hit-rate delta, `-0.93%` ITL p95).

---

## 2. Step 1: Counterfactual Replay Reproduction, Layer Coverage, & Active-Fraction Audit

Running the card's exact offline replay against `runs/c15/glm54/glm54_c15ab.mt02` (held-out sessions `200..207`, 32 prompts of `68..186` tokens) with device ownership from `runs/c15/glm_smoke/glm_smoke.mt02` and physical groups matched to `runs/c15c/c4_abba/{off_1,on_1}.server.log` reproduced all 4 rows to the exact hundredth:

| Capacity & Retention | Groups / Per-Die Slots | MTL0 Reuse (GiB/step) | Owner Reuse (GiB/step) | Fewer Bytes | Improved Prompts |
|---|---|---:|---:|---:|---:|
| Static 128K, reset (`[17400,18000,20400,15600]`) | 12 groups / `[1913, 1707, 1955, 1717]` | `156.86` | `108.49` | `30.84%` | `24/32` |
| Static 128K, continuous | 12 groups / `[1913, 1707, 1955, 1717]` | `153.60` | `89.79` | `41.54%` | `31/32` |
| Elastic 8K, reset (`[20400,20800,24000,18600]`) | 13 groups / `[2242, 1972, 2301, 2048]` | `155.27` | `99.89` | `35.67%` | `24/32` |
| Elastic 8K, continuous | 13 groups / `[2242, 1972, 2301, 2048]` | `151.42` | `77.99` | `48.49%` | `31/32` |

### Physical Layer Coverage & Per-Pass Expert Tensor Sizes (19 GGUF Shards)

| Die | Physical Layers | Virtual Passes | Projection Tensor Sizes (`256` experts, MiB: `up / gate / down`) | Full-Pass Weight Volume (GiB) |
|---|---|---:|---|---:|
| `MTL0` | `blk.3..21` (`19` phys) | `19` | `blk.3..8`: `792 / 792 / 888`; `blk.9..21`: `672 / 792 / 792` | `43.12` |
| `MTL1` | `blk.22..38` (`17` phys) | `30` (`13` x 2) | `blk.22..25`: `672 / 792 / 792`; `blk.26..38` (2x): `888 / 888 / 984` | `78.89` |
| `MTL2` | `blk.39..60` (`22` phys) | `37` (`15` x 2) | `blk.39..53` (2x): `888 / 888 / 984`; `blk.54..60`: `672 / 792 / 792` | `96.28` |
| `MTL3` | `blk.61..77` (`17` phys) | `17` | `blk.61..72`: `672 / 792 / 792`; `blk.73..77`: `792 / 792 / 888` | `38.51` |
| **Total** | **`75` MoE (+ `3` dense `blk.0..2`)** | **`103`** | `309` expert `MUL_MAT_ID` projections per large-batch step | **`256.80`** |

### Simulator `>= 256` Active-Fraction Cap Audit

Using live `TOSH_C15E_TRACE_IDS=1` route IDs across all 103 passes on `GLM-5.4`:
- `nt = 31`: `37.6%` (`96.2 / 256`)
- `nt = 32`: `38.4%` (`98.3 / 256`)
- `nt = 33`: `38.9%` (`99.6 / 256`)
- `nt = 195`: `76.9%-77.1%` (`197.0 / 256`)
- `nt = 265`: **`81.7%-81.9%`** (`209.4 / 256`)
- `nt = 508` (`516` prompt under `-b 512 -ub 512` with MTP3 peel): **`87.8%-88.0%`** (`225.0 / 256`)
- `nt = 512` (exact `512`-row probe with `-b 516 -ub 516` + MTP3 peel, `runs/c15e/probe_512_exact/`): **`88.3%`** (`226.1 / 256`)

The simulator's `92%` cap in its `>= 256` branch therefore slightly over-predicts active expert union at `265..512` rows (`81.8%..88.3%` actual).

---

## 3. Step 2: Live Placement Trace & Exact `31/32/33`, `195`, `265`, `508` Boundary Probes

Opt-in `TOSH_C15E_TRACE=<path>` (zero overhead when unset; skips draft contexts via `!model.no_alloc()`) records per-projection (`gate`, `up`, `down`) physical layer, loop pass, unique requested expert count, owner die, execution die, local hits, remote-resident misses, cold misses, `lcopy` / `dio` / `mmap` bytes, exposed waits (`ids_sync_us`, `lcopy_us`, `dio_us`, `total_us`), plus per-step `ggml_backend_sched_get_c15e_stats()` splits, activation crossings, CPU `MUL_MAT_ID` fallbacks, and per-backend staging.

Because MTP3 (`--spec-draft-n-max 3`) peels 4 tail tokens per prompt, `probe_rows --mtp-pad` adds `+4` tokens so the main prefill chunk hits exact `n_tokens = 31, 32, 33, 195, 265, 508`.

### Control Cross-Check (`TOSH_C15E_TRACE` vs `TOSH_C15C_TRACE`)

Across every single probed step in both `runs/c15e/probe_128k/` and `runs/c15e/probe_8k_exact/` (all `slot_cache`, mixed `slot_cache + gpu_large`, and pure `gpu_large` evals):
- `abs(c15e.lcopy_bytes_total - sum(c15c.lcopy_bytes_die)) == 0` bytes (**100.000% byte-exact**)
- `abs(c15e.dio_bytes_total - sum(c15c.ldio_bytes_die + c15c.miss_bytes_die)) == 0` bytes (**100.000% byte-exact**)

### Static 128K Boundary Probe (`16800,17400,19200,14400`, `runs/c15e/probe_128k/`, `peak 436.7 W / 53.0 C`)

| Main Chunk `nt` | Arm | Execution Path | CPU `MMID` | `owner == exec` / `!=` | Splits | Act Crossings (MiB) | Local Copy (GiB) | Direct I/O (GiB) | Remote Hits Missed | Chunk Wall (ms) | Prompt Wall (s) | Speedup |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `31` | `OFF` | `slot_cache: 99`, `CPU: 12` (`blk.22..25`) | `12` | `99 / 0` | `117` | `57` (`36.8`) | `0.00` | `53.09` | `0` | `23,027` | `25.48` | `1.193x` |
| `31` | `ON` | `slot_cache: 99`, `CPU: 12` (`blk.22..25`) | `12` | `99 / 0` | `117` | `57` (`36.8`) | `0.00` | `53.35` | `0` | `18,903` | `21.36` | (path identical) |
| `32` | `OFF` | `slot_cache: 99`, `gpu_large: 12` (`MTL0`) | `0` | `99 / 12` | `125` | `61` (`17.0`) | `0.00` | `43.89` | `450` | `14,738` | `16.69` | `1.007x` |
| `32` | `ON` | `slot_cache: 99`, `gpu_large: 12` (`MTL1`) | `0` | `111 / 0` | `121` | `45` (`10.8`) | `1.32` | `42.84` | `0` | `14,646` | `16.58` | (`-4` splits) |
| **`33`** | `OFF` | `gpu_large: 309` (`MTL0` only) | `0` | `57 / 252` | `403` | `381` (`143.8`) | `15.00` | `84.69` | `19,365` | `27,795` | `28.90` | - |
| **`33`** | **`ON`** | **`gpu_large: 309` (`MTL0..3`)** | `0` | **`309 / 0`** | **`319`** | **`45` (`11.2`)** | **`79.78`** | **`19.92` (`-76.5%`)** | **`0`** | **`8,472`** | **`9.59`** | **`3.014x`** (`3.28x` chunk) |
| **`195`** | `OFF` | `gpu_large: 309` (`MTL0` only) | `0` | `57 / 252` | `403` | `381` (`850.3`) | `16.31` | `181.58` | `23,349` | `65,100` | `68.34` | - |
| **`195`** | **`ON`** | **`gpu_large: 309` (`MTL0..3`)** | `0` | **`309 / 0`** | **`319`** | **`45` (`66.1`)** | **`94.42`** | **`103.01` (`-43.3%`)** | **`0`** | **`36,470`** | **`39.76`** | **`1.719x`** (`1.79x` chunk) |
| **`265`** | `OFF` | `gpu_large: 309` (`MTL0` only) | `0` | `57 / 252` | `403` | `381` (`1,158.5`) | `16.33` | `193.91` | `23,586` | `64,851` | `68.40` | - |
| **`265`** | **`ON`** | **`gpu_large: 309` (`MTL0..3`)** | `0` | **`309 / 0`** | **`319`** | **`45` (`92.7`)** | **`95.39`** | **`114.83` (`-40.8%`)** | **`0`** | **`41,334`** | **`44.94`** | **`1.522x`** (`1.57x` chunk) |
| **`508`** | `OFF` | `gpu_large: 309` (`MTL0` only) | `0` | `57 / 252` | `403` | `381` (`2,220.8`) | `15.95` | `210.17` | `23,337` | `72,801` | `79.73` | - |
| **`508`** | **`ON`** | **`gpu_large: 309` (`MTL0..3`)** | `0` | **`309 / 0`** | **`319`** | **`45` (`177.7`)** | **`94.32`** | **`132.03` (`-37.2%`)** | **`0`** | **`53,906`** | **`60.73`** | **`1.313x`** (`1.35x` chunk) |

### 8K Boundary Probe (`19200,19600,22400,17400`, `runs/c15e/probe_8k_exact/`, `peak 465.0 W / 52.0 C`)

| Main Chunk `nt` | `OFF` Chunk (ms) / Prompt (s) | `ON` Chunk (ms) / Prompt (s) | `OFF -> ON` DIO (GiB) | `OFF -> ON` Local Copy (GiB) | `OFF -> ON` Remote Hits Missed | Prompt Speedup (Chunk) | Top-1 Match |
|---:|---:|---:|---:|---:|---:|---:|---|
| `31` | `18,043` / `20.10s` | `18,444` / `20.52s` | `43.60 -> 44.88` | `0.00 -> 0.00` | `0 -> 0` | `0.980x` (`slot_cache` + 12 CPU) | `True` (`kl=0.0`) |
| `32` | `9,752` / `11.23s` | `10,234` / `11.73s` | `28.11 -> 28.57` | `0.00 -> 1.47` | `495 -> 0` | `0.958x` (`12` projs `MTL0->MTL1`) | `True` (`kl=0.0`) |
| **`33`** | `27,714` / `28.71s` | **`6,601` / `7.51s`** | **`83.00 -> 13.12` (`-84.2%`)** | **`16.70 -> 86.63`** | **`21,054 -> 0`** | **`3.821x` (`4.198x`)** | `True` |
| **`195`** | `62,673` / `65.74s` | **`32,541` / `35.43s`** | **`179.38 -> 89.79` (`-49.9%`)** | **`18.50 -> 108.03`** | **`26,775 -> 0`** | **`1.856x` (`1.926x`)** | `True` (`kl=5.32e-6`) |
| **`265`** | `65,681` / `68.82s` | **`39,302` / `42.40s`** | **`191.60 -> 100.43` (`-47.6%`)** | **`18.65 -> 109.51`** | **`27,201 -> 0`** | **`1.623x` (`1.671x`)** | `True` (`kl=3.51e-4`) |
| **`508`** | `73,034` / `78.73s` | **`44,509` / `50.10s`** | **`207.86 -> 116.64` (`-43.9%`)** | **`18.26 -> 108.99`** | **`27,111 -> 0`** | **`1.572x` (`1.641x`)** | `True` (`kl=2.52e-5`) |
| **`512`*** | `79,213` / `82.77s` | **`49,314` / `52.90s`** | **`211.14 -> 127.48` (`-39.6%`)** | **`15.84 -> 99.50`** | **`24,876 -> 0`** | **`1.565x` (`1.606x`)** | **`True` (`kl=0.0`)** |

*\*Exact `nt = 512` row probe (`runs/c15e/probe_512_exact/`, `-b 516 -ub 516`, `warm_tokens=16`, `TOSH_ADD_RMS_MUL_DISABLE=1`, `peak 439.6 W / 49.0 C`): `splits 403 -> 319`, `act_x 381 (2,238.3 MiB) -> 45 (179.1 MiB)` (`-92.0%`), `eq/ne 57/252 -> 309/0`, `0`-byte error vs `TOSH_C15C_TRACE`, `warm_exact=True` (`16/16`), `kl=0.0 / tv=0.0 / max_dlp=0.0`.*

Key transition mechanics verified live:
- At `nt = 31`, `MTL1` group 0 (`blk.22..25`, `< 248` slots) falls out of `slot_cache` and executes its 12 projections on CPU (`< 32` Metal offload threshold) identically in `OFF` and `ON`.
- At `nt = 32`, `blk.22..25` crosses Metal's `32`-row offload threshold: `OFF` sends those 12 projections to `MTL0` (`450-495` remote hits missed, `splits = 125`), while `ON` keeps them on `MTL1` (`0` remote misses, `1.32-1.47 GiB` local copy, `splits = 121`).
- At `nt = 33`, all 103 virtual layers exceed `max_batch = 32` and enter `gpu_large`: `ON` eliminates `84` graph splits (`403 -> 319`), cuts activation crossings by **`-92.2%`** (`143.8 -> 11.2 MiB` at `nt=33`; `2,220.8 -> 177.7 MiB` at `nt=508`), reduces remote-resident misses to **`0`**, and achieves **`3.82x-4.20x`** at `nt=33` and **`1.57x-1.93x`** at `nt=195..508`.

---

## 4. Step 3: Architecture, Staging Costs, Rebuilds, & Safe Fallback

### Engine Changes (Opt-In, Zero Cost When Unset)
- `bellows-llama/src/llama-moe-cache.{h,cpp}`: adds `TOSH_C15E_OWNER_PREFILL=1` (default OFF, overridden by `TOSH_C15E_OWNER_PREFILL_DISABLE=1`), `owner_prefill_enabled()`, `get_owner_prefill_backend(w, il)`, read-only `audit_large_proj()`, and zero-cost-when-null `set_c15e_slot_callback()`.
- `bellows-llama/src/llama-graph.cpp` (`build_lora_mm_id`): 9-line guarded hint pinning host-weight `MUL_MAT_ID` to `owner` only when `slots == nullptr && moe_cache && sched && il >= 0 && cparams.op_offload && w->buffer && ggml_backend_buffer_is_host(w->buffer) && ggml_backend_supports_op(owner, res) && ggml_backend_offload_op(owner, res)`.
- `bellows-llama/ggml/include/ggml-backend.h` & `ggml-backend.cpp`: read-only `ggml_backend_sched_get_c15e_stats()` reporting splits, activation crossings, per-backend host-weight copies/max staging, and `MUL_MAT_ID` counts.
- `bellows-llama/src/llama-context.{h,cpp}`: opt-in `TOSH_C15E_TRACE` + `TOSH_C15E_TRACE_IDS=1` telemetry (opened only when `moe_cache && moe_cache->n_groups() > 0 && !model.no_alloc()`, with general N-pass `pass_idx_of` mapping supporting 3-loop/epilogue models like `Inkling-2-Mini` and explicit teardown cleanup in `~llama_context()`), plus `n_reallocs_backend` counter.
- `bellows-llama/ggml/src/ggml-metal/ggml-metal-context.m`: fixed pre-existing Metal validation abort (`-[MTLDebugBlitCommandEncoder copyFromBuffer:... size:0]: failed assertion 'size(0) must not be 0'`) triggered on 4-die `Host experts` under `MTL_DEBUG_LAYER=1` by returning early when `ggml_nbytes(src) == 0` in `ggml_metal_cpy_xdev_async` and `ggml_metal_cpy_tensor_async_ex`.
- **Same-pair Infinity Fabric peer blits:** Explicitly deferred until after `V2` establishes valid copy paths and payload costs for both Duos.

### Per-Die Compute Staging & Free VRAM Audit (`runs/c15e/vram_check/vram_check_summary.json`, `peak 403.7 W / 46.6 C`)

| Config | Trunk Compute Buffer `[MTL0, MTL1, MTL2, MTL3]` (MiB) | Net Trunk Compute Delta | Startup Free VRAM `[MTL0, MTL1, MTL2, MTL3]` (GiB) | `splits_pp` / `splits_tg` | Scheduler Reallocs (`same/diff/backend`) |
|---|---|---:|---|---:|---|
| `8K OFF` (`19200,19600,22400,17400`) | `[1884.50, 456.72, 448.72, 436.72]` | baseline | `[5.56, 5.41, 4.34, 4.23]` | `400 / 113` | `0 / 0 / 1` |
| **`8K ON`** (`19200,19600,22400,17400`) | `[1596.06, 1592.06, 1593.11, 1597.11]` | **`+3,151.68 MiB` (`+3.08 GiB`)** | `[5.85, 4.30, 3.22, 3.10]` | **`317 / 113` (`-83`)** | `0 / 0 / 1` |
| `128K OFF` (`16800,17400,19200,14400`) | `[1884.50, 950.43, 1094.43, 668.83]` | baseline | `[4.80, 4.70, 3.80, 3.97]` | `400 / 113` | `0 / 0 / 1` |
| **`128K ON`** (`16800,17400,19200,14400`) | `[1716.06, 1712.06, 1713.11, 1717.11]` | **`+2,260.15 MiB` (`+2.21 GiB`)** | `[4.96, 3.95, 3.20, 2.95]` | **`317 / 113` (`-83`)** | `0 / 0 / 1` |

*Note:* Display die `MTL1` (`0x100000ca7`) stays `>= 3.66 GiB` free at 128K and `>= 3.99 GiB` free at 8K across all 5-turn ABBA runs; draft die `MTL3` (`0x100000caa`, hosting `5.27 GiB` MTP3 weights + `521..1,001 MiB` draft compute) stays `>= 2.96 GiB` free at 128K and `>= 3.08 GiB` free at 8K.

---

## 5. Step 4: Causal Numerical Drift Localization (C18), `kl_check.py`, & Post-Resize Verification

### C18 Causal Localization of Default-Flags `MTL1` Drift

During initial 8K probes under default Metal fusion flags, `warm` (`nt=192`, `n_predict=32`) diverged at step 19 (`token 10053` vs `10233`, step 0 `kl = 0.0539`), with the **first single-expert routing difference** at `blk.30` (`MTL1`, `1` of `1,536` selections: `only_off=[158]`, `only_on=[9]`). We localized this causally via three single-variable controls on `GLM-5.4` (`runs/c15e/{drift_nofuse,drift_fdebug,drift_no_arm}`):

1. **`GGML_METAL_FUSION_DISABLE=1` (`runs/c15e/drift_nofuse/`):**
   - `warm` (`32` tokens): **`32/32` (`100%`) bit-exact**, `max_kl = 0.0`, `max_tv = 0.0`, `max_abs_dlogprob = 0.0`.
   - `rows=195`: **`20/20` top-20 logprobs bit-exact** (`kl_lb = 0.0`, `tv_lb = 0.0`, `max_abs_dlogprob = 0.0`).
   - All 103 layers x 2 large evals: **`0 / 206` gate `unique_ids` diffs**.
   - **Falsifies any C15-E bug, data race, wrong slot, or DIO/copy error.**
2. **`GGML_METAL_FUSION_DEBUG=1 -lv 5` (`runs/c15e/drift_fdebug/`):**
   - Comparing per-die Metal fusion counts across all 4 dies revealed **`0` fusion differences on `MTL0`, `MTL2`, and `MTL3`**, and **exactly `3` instances on `MTL1`** switching from `ADD+ADD + RMS_NORM+MUL` (`OFF`: `84` / `96`) to `ADD + ADD+RMS_NORM+MUL` (`ON`: `81` / `99`) when `moe_out` joined `MTL1`'s split.
   - Cross-comparing step-0 logprobs against unfused ground truth (`nofuse_off`): `fdbg_off vs fdbg_on` (`kl = 0.0539`) is strictly **smaller** than `nofuse_off vs fdbg_off` (`kl = 0.0727`) and `nofuse_off vs noarm_off` (`kl = 0.1165`), confirming the inline JIT `kernel_add2_rms_mul_f32_4` (`ggml-metal-device.m:1735`) vs `kernel_rms_norm_mul_f32_4` (`kernels/norm.metal`) 1-ULP FP32 difference falls inside 103-pass `GLM-5.4`'s baseline fusion-rounding envelope (and also explains the upstream `-c`-dependent `MTL1` sensitivity previously logged in C15-C).
3. **`TOSH_ADD_RMS_MUL_DISABLE=1` ONLY, all other fusions ON (`runs/c15e/drift_no_arm/`):**
   - Step-0 top-20 logprobs: **`kl_lb = 0.0`, `tv_lb = 0.0`, `max_abs_dlogprob = 0.0`, `20/20` overlap**.
   - All 103 layers: **`0 / 103` gate `unique_ids` diffs**.
   - Proves causally that those 3 `MTL1` `ADD+RMS_NORM+MUL` fusion swaps are the **sole** source of default-flags drift between `OFF` and `ON`.

### Formal `tools/kl/kl_check.py` Audit (`>= 195`-Token Prompts, `top_k = 20`, Same Binary)

| Audit (`2` prompts x `16` tok = `32` steps, `8K`, `19200,19600,22400,17400`) | `align` (Same-Shape `MTP3` Free vs Free) | `score` (`B=1` vs `MTP3` `B=4` ref) | `extend` (`stride=4` vs `MTP3` ref) | `xtf` (`OFF` `B=1` scores `ON` free) |
|---|---|---|---|---|
| **Default Metal flags (`runs/c15e/kl_default/`)** | `top1=68.75%` (`raft`: `16/16` `mean_kl=0.00866`; `vgpr`: tie-break step 6) | `mean_kl=0.00848`, `p99=0.0237`, `max_tv=0.0990`, `top1=96.88%` (`31/32`) | `mean_kl=0.01967`, `p99=0.0484`, **`top1=100.00%`** (`10/10`) | `mean_kl=0.01053`, `top1_hit=93.75%`, `ppl=2.535` |
| **`TOSH_ADD_RMS_MUL_DISABLE=1` (`runs/c15e/kl_noarm/`, `-md` MTP3)** | **PASS: `mean_kl=0.0`, `p99=0.0`, `max_kl=0.0`, `max_tv=0.0`, `top1=100.00%` (`32/32`)** | `mean_kl=0.00859`, `top1=93.75%` (pure `B=4` vs `B=1` shape delta)* | `mean_kl=0.01495`, **`top1=100.00%`** | `mean_kl=0.00837`, `top1_hit=93.75%`, `ppl=2.829`* |
| **`TOSH_ADD_RMS_MUL_DISABLE=1` (`runs/c15e/kl_ar_noarm/`, pure AR `--no-draft`)** | **PASS: `mean_kl=0.0`, `p99=0.0`, `max_kl=0.0`, `max_tv=0.0`, `top1=100.00%` (`16/16`)** | **PASS: `mean_kl=0.0`, `p99=0.0`, `max_kl=0.0`, `max_tv=0.0`, `top1=100.00%` (`16/16`)** | `mean_kl=0.01309`, **`top1=100.00%`** (`B=4` vs `B=1`) | **PASS: `mean_kl=0.0`, `max_tv=0.0`, `top1_hit=100.00%` (`16/16`), `ppl=3.840`** |

*\*In `kl_noarm`, `cand_free` (`ON`) is bit-for-bit identical to `ref` (`OFF`) (`align = 0.0`), yet `OFF` scoring `cand_free` at `B=1` (`xtf`) still measures `mean_kl = 0.00837` because `ref`/`cand_free` ran with `-md` MTP3 (`B=4` verify) while `score`/`xtf` force `n_predict=1` (`B=1`). That proves `0.0084` is 100% `OFF`'s own `B=4` vs `B=1` shape difference (`C18`), with `0.000000` C15-E contribution.*

### Live C15-C 5-Rung Elastic Resize Verification (`8K -> 16K -> 32K -> 64K -> 128K -> 8K`, `TOSH_ADD_RMS_MUL_DISABLE=1`)

1. **Tight headroom (`runs/c15e/post_resize/`, `19200,19600,22400,17400 <-> 16800,17400,19200,14400`, `peak 601.7 W / 51.0 C`):**
   - `rz_off` passed 5/5 resizes; `rz_on` passed rung 1 (`8K->16K`, `264.1 ms`) and cleanly refused rung 2 (`status=2`, `headroom preflight refused resize on MTL2: free=2207.4 < 2304.0 MiB`) due to `MTL2`/`MTL3` post-prefill DIO staging (`-1.06/-1.32 GiB`). Zero crash, `235/235` live KV retained, `64/64` (`100%`) bit-exact parity, and Turn 2 still ran at `eq/ne = 309/0`, `69.44 -> 55.31 s` (`-14.13 s`).
2. **Safe C15-E + C15-C headroom (`runs/c15e/post_resize_safe/`, `19200,19600,20800,15800 <-> 16800,17400,18000,13200`, `peak 654.3 W / 50.0 C`):**
   - Both `rz_off` and `rz_on` passed **5/5 live resizes (`status=0`, `lease_gen=1..5`)**:
     - `rz_on` resize latency: `256.9 / 257.2 / 264.8 / 304.7 / 300.8 ms` (vs `rz_off` `242.6 - 307.8 ms`).
     - `rz_on` post-resize free VRAM at 128K peak (`gen=4`): `[3.84, 5.24, 3.28, 2.79]` GiB (`>= 2.79 GiB` on all 4 dies).
     - Live KV preserved: `235 == 235`; greedy token parity: **`64/64` (`100%`) bit-exact**; post-resize Turn 2 (`nt=200`): `splits 403 -> 319`, `eq/ne = 309/0`, `lcopy 10.55 -> 38.32 GiB`, `dio 197.29 -> 169.52 GiB`, `TTFT 69.54 -> 62.75 s` (`-6.79 s`).

---

## 6. Unit Tests, `MTL_DEBUG_LAYER=1`, Composition Edge Cases, & Kill-the-Mutant

- **Added regression (`bellows-llama/tests/test-llama-archs.cpp::check_c15e_owner_prefill`):** Verifies 1-die and 4-die `glm-loop` layer-split parity across `31, 32, 33, 40` rows (`NMSE <= 9.41e-10`), read-only cache preservation (zero slot evictions during large prefill), non-zero-die owner execution (`proj_exec_owner == proj_total`, `exec_nonzero > 0`, `local_hits_nonzero > 0`, `remote_hits == 0`, `max_pass_idx >= 1`), fewer splits and activation crossings vs `OFF`, exact `TOSH_C15E_OWNER_PREFILL_DISABLE=1` revert, post-C15-C elastic resize parity, `--no-op-offload` CPU fallback (`proj_total == 0`, `cpu_mmid > 0`), `--moe-cache-mib 0` no-op, and `-np 2 --kv-unified` multi-slot parity & owner placement.
- **Kill-the-Mutant proof:** Mutating `llama_moe_cache::get_owner_prefill_backend` to return `devices[0].backend` instead of `devices[pb->id].backend` immediately failed 4-die `test-llama-archs -a '^glm-loop$'` at `test-llama-archs.cpp:1994` (`GGML_ASSERT(ts_on.proj_exec_owner == ts_on.proj_total) failed`, `rc=-6`); reverted cleanly and re-verified green.
- **Post-final-edit full regression (`MTL_DEBUG_LAYER=1`, `0` Metal validation warnings):**
  - `test-c`: PASS
  - `test-kv-cache`: PASS
  - `test-moe-routing`: PASS (`0` failures)
  - 4-die `MTL_DEBUG_LAYER=1` `test-llama-archs -a '^(glm-loop|inkling2_loop|deepseek2)$'`: **34/34 PASS** (`NMSE <= 9.41e-10` on all `glm-loop` MoE cache configs, `<= 1.39e-10` on `inkling2_loop`, `<= 4.44e-10` on `deepseek2`, `0` Metal validation warnings/errors).
- **Live 4-die composition & cross-model probes (`MTL_DEBUG_LAYER=1`, `0` warnings):**
  - **`GLM-5.4` C15-A + C15-C + C15-E (`runs/c15e/edge_live/`):** `TOSH_MOE_CACHE_STAGE_PROT_PATH=runs/c15/live/glm54_stage_rho75.prot` + `TOSH_C15C_ELASTIC=1` (`16K -> 8K`, `2/2` resizes OK, `207/207` KV) + `TOSH_C15E_OWNER_PREFILL=1` (`TOSH_ADD_RMS_MUL_DISABLE=1`): `stage_prot=True`, `32/32` (`100%`) bit-exact parity, `splits 403 -> 319`, `eq/ne 309/0`, `remote_hits 13,239 -> 0`, `dio 186.05 -> 158.56 GiB`, `t2_ttft 66.80 -> 59.04 s`.
  - **`GLM-5.4` `-np 2 --kv-unified` (`runs/c15e/edge_np2_det/`, `peak 460.2 W / 43.4 C`):** Deterministic slot-order 2-slot prefill + decode (`OFF` vs `ON`, `TOSH_ADD_RMS_MUL_DISABLE=1`): `slot_a 8/8` and `slot_b 8/8` (`16/16`) bit-exact parity, `splits 400 -> 317`, `eq/ne 58/249 -> 307/0`, `remote_hits 22,473 -> 0`, chunk wall `50.28/50.85 -> 38.84/39.79 s` (`1.28-1.30x`), request wall `128.78 -> 106.72 s` (`-17.1%`).
  - **4-die `Inkling-2-Mini-IQ4_NL --no-repack` (`K=3` loops, 48 virtual / 24 physical layers, `MTL_DEBUG_LAYER=1`):** `OFF == ON` bit-exact, `proj 96/96` `eq/ne 18/78 -> 96/0`, `splits 146 -> 107` (`-39`), `act_x 357 -> 84` (`-76.5%`), cold `nt=66` `4,111 -> 3,479 ms` (`-15.4%`), exact `pass_idx = 0, 1, 2` in both `proj` and `slot_cache`, plus `--no-op-offload`, `--moe-cache-cpu-share 0.5`, `--moe-cache-mib 0`, and `n_groups == 0` trace no-clobber verified.

---

## 7. Handoff to C15-D (Lookahead Expert Scheduling)

- **Winning verified placement baseline:** `TOSH_C15E_OWNER_PREFILL=1` (`-sm layer -ts 27,22,28,23 -cmoe`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, safe per-die budgets: `20400,20400,22400,17400` static 8K, `16800,17400,19200,14400` static 128K, or `19200,19600,20800,15800 <-> 16800,17400,18000,13200` with `TOSH_C15C_ELASTIC=1`). Use `TOSH_ADD_RMS_MUL_DISABLE=1` on both arms when comparing bit-exact token trajectories across placement/scheduling variants.
- **Remaining exposed transfer wait by physical layer group & loop pass (`8K ON`, `nt = 195`, `step_wall = 32,541.2 ms`, `runs/c15e/probe_8k_exact/probe_rows_summary.json`):**

| Layer Group & Loop Pass | Passes | Local Hits | Cold Misses | Hit Rate | Local Copy (GiB) | Remaining DIO (GiB) | Exposed DIO Wait (ms) | Mean DIO Wait / Pass (ms) | `ids_sync` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MTL0 blk.3..8` (`p0`, `792/792/888M`) | `6` | `666` | `638` | `51.1%` | `6.28` | `6.02` | `1,886.7` | `314.5` | `1.0` |
| `MTL0 blk.9..21` (`p0`, `672/792/792M`) | `13` | `1,418` | `934` | `60.3%` | `12.20` | `8.04` | `2,533.2` | `194.9` | `2.2` |
| `MTL1 blk.22..25` (`p0`, `672/792/792M`) | `4` | `239` | `558` | **`30.0%`** | `2.06` | `4.80` | `780.8` | `195.2` | `0.6` |
| `MTL1 blk.26..38` (`p0`, `888/888/984M`) | `13` | `1,534` | `981` | `61.0%` | `16.15` | `10.33` | `3,245.6` | `249.7` | `2.2` |
| `MTL1 blk.26..38` (`p1`, `888/888/984M`) | `13` | `1,550` | `950` | `62.0%` | `16.32` | `10.00` | `3,141.4` | `241.6` | `2.1` |
| `MTL2 blk.39..53` (`p0`, `888/888/984M`) | `15` | `1,662` | `1,283` | `56.4%` | `17.50` | `13.51` | `4,239.7` | `282.6` | `2.5` |
| `MTL2 blk.39..53` (`p1`, `888/888/984M`) | `15` | `1,671` | `1,321` | `55.8%` | `17.59` | `13.91` | `4,350.3` | `290.0` | `2.4` |
| `MTL2 blk.54..60` (`p0`, `672/792/792M`) | `7` | `406` | `976` | **`29.4%`** | `3.49` | `8.40` | `2,620.8` | **`374.4`** | `1.1` |
| `MTL3 blk.61..72` (`p0`, `672/792/792M`) | `12` | `1,314` | `1,161` | `53.1%` | `11.31` | `9.99` | `3,136.9` | `261.4` | `1.9` |
| `MTL3 blk.73..77` (`p0`, `792/792/888M`) | `5` | `544` | `508` | `51.7%` | `5.13` | `4.79` | `1,498.0` | `299.6` | `0.9` |
| **Total (8K `ON`, `nt=195`)** | **`103`** | **`11,004`** | **`9,310`** | **`54.2%`** | **`108.03`** | **`89.79`** | **`27,433.4` (`84.3%`)** | **`266.3`** | **`16.9`** |
| *Total (128K `ON`, `nt=195`, `36,470 ms`)* | *`103`* | *`9,609`* | *`10,667`* | *`47.4%`* | *`94.42`* | *`103.01`* | *`31,499.5` (`86.4%`)* | *`305.8`* | *`17.1`* |
| *Total (8K `ON`, `nt=508`, `44,509 ms`)* | *`103`* | *`11,092`* | *`12,051`* | *`47.9%`* | *`108.99`* | *`116.64`* | *`35,809.9` (`80.5%`)* | *`347.7`* | *`23.3`* |

### Strategic Implications for C15-D & C15-G
1. **Large-prefill lookahead ceiling is strictly compute-overlap-capped:** On `8K ON nt=195`, exposed DIO wait is `27.43 s` (`266.3 ms/pass`) while all non-DIO work (GPU compute + HBM2 `lcopy` + `ids_sync`) is only **`5.11 s` (`49.6 ms/pass`, `15.7%`)**. Even a perfect 100%-accurate 1-layer prefill predictor can hide at most `<= 5.11 s` (`<= 15.7%` of `32.54 s`, `<= 8.70 s` / `19.5%` at `nt=508`) because NVMe Direct I/O (`~3.27 GiB/s`) saturates completely. C15-D should therefore bound **decode (`ub <= 8`)** and **MTP3 verify (`B=4`)** separately from large prefill, where GPU compute per miss is much larger relative to DIO volume.
2. **Looped-layer pass-0 -> pass-1 cold re-reads (`C15-G` opportunity):** `blk.26..53` `p0` and `p1` account for **`47.75 GiB` (`14.98 s` = `54.6%` of all remaining DIO wait)** at `8K ON nt=195` (`55.42 GiB` / `17.36 s` at 128K) because cold misses fetched on `p0` are discarded and re-read from NVMe on `p1`. Staging `p0` misses in host RAM (176 GiB Xeon W host tier, `C15-G`) could eliminate ~24 GiB of redundant NVMe reads per warm prefill without touching HBM2 headroom.
3. **Water-filling skew on mixed-loop dies:** `MTL2 blk.54..60` (`29.4%` hit, `374.4 ms/L`) and `MTL1 blk.22..25` (`30.0%` hit) hold the lowest prefill hit rates because 2x-pass-weighted water-filling prioritizes looped blocks `blk.26..53`.

---

## 8. Reproducible Commands & Raw Artifacts (Git-Ignored `runs/c15e/`)

All GPU commands ran strictly sequentially via `tools/bellows-gpu-run run --profile llama --dies 0,1,2,3`:

- `runs/c15e/vram_check/vram_check_summary.json` - startup compute buffer, splits, and free VRAM (`8K`/`128K`, `OFF`/`ON`).
- `runs/c15e/drift_nofuse/probe_rows_summary.json` - causal control `GGML_METAL_FUSION_DISABLE=1` (`0.0` KL, `0/206` layer routing diffs).
- `runs/c15e/drift_fdebug/probe_rows_summary.json` & `{off,on}.server.log` - `GGML_METAL_FUSION_DEBUG=1 -lv 5` isolating the 3 `MTL1` `ADD+RMS_NORM+MUL` flips.
- `runs/c15e/drift_no_arm/probe_rows_summary.json` - causal control `TOSH_ADD_RMS_MUL_DISABLE=1` (`0.0` KL, `0/103` layer routing diffs).
- `runs/c15e/probe_128k/probe_rows_summary.json` - Static 128K exact `31/32/33/195/265/508` boundary probe + C15-C byte-exact cross-check.
- `runs/c15e/probe_8k_exact/probe_rows_summary.json` - 8K exact `31/32/33/195/265/508` boundary probe + C15-D per-layer wait breakdown.
- `runs/c15e/probe_512_exact/probe_rows_summary.json` - 8K exact `nt=512` (`-b 516 -ub 516`, `TOSH_ADD_RMS_MUL_DISABLE=1`, `1.565x` / `kl=0.0`, `0`-byte error vs C15-C).
- `runs/c15e/abba_8k/abba_8k_summary.json` - 4-arm paired ABBA (`8K` equal capacity `19200,19600,22400,17400`, default flags).
- `runs/c15e/abba_128k/abba_128k_summary.json` - 4-arm paired ABBA (`128K` equal capacity `16800,17400,19200,14400`, `TOSH_ADD_RMS_MUL_DISABLE=1`).
- `runs/c15e/abba_8k_headroom_uninst/abba_8k_headroom_uninst_summary.json` - 4-arm uninstrumented matched-VRAM-headroom ABBA (`OFF=20400,20800,24000,18600` vs `ON=20400,20400,22400,17400`, `--no-c15c-trace`, `TOSH_ADD_RMS_MUL_DISABLE=1`, `960/960` parity).
- `runs/c15e/post_resize/post_resize_summary.json` & `runs/c15e/post_resize_safe/post_resize_summary.json` - live 5-rung C15-C elastic resize verification (`status=2` tight refusal vs `5/5` `status=0` safe pass).
- `runs/c15e/kl_default/kl_audit_summary.json`, `runs/c15e/kl_noarm/kl_audit_summary.json`, & `runs/c15e/kl_ar_noarm/kl_audit_summary.json` - formal `tools/kl/kl_check.py` audits (MTP3 and pure-AR `score`/`align`/`xtf` `0.0` KL PASS).
- `runs/c15e/edge_live/edge_live_summary.json` & `runs/c15e/edge_np2_det/np2_det_summary.json` - live 4-die `MTL_DEBUG_LAYER=1` C15-A+C15-C+C15-E and deterministic `-np 2 --kv-unified` parity & placement proofs.

```sh
# 1. Exact boundary & per-layer wait probe (8K)
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 65 --power-log runs/c15e/probe_8k_exact/power.jsonl -- \
  env PYTHONPATH=. python3 -m tools.c15e.run_c15e probe_rows \
  --out runs/c15e/probe_8k_exact --n-ctx 8192 --moe-mib 80000 --die-mib 19200,19600,22400,17400 \
  --rows 31,32,33,195,265,512 --warm-tokens 32 --mtp-pad

# 2. Uninstrumented matched-VRAM-headroom 4-arm ABBA (100% parity)
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 65 --power-log runs/c15e/abba_8k_headroom_uninst/power.jsonl -- \
  env PYTHONPATH=. python3 -m tools.c15e.run_c15e abba \
  --out runs/c15e/abba_8k_headroom_uninst --label abba_8k_headroom_uninst \
  --n-ctx 8192 --moe-mib 87000 --off-die-mib 20400,20800,24000,18600 --on-die-mib 20400,20400,22400,17400 \
  --order off_1:0,on_1:1,on_2:1,off_2:0 --no-c15c-trace --extra-env TOSH_ADD_RMS_MUL_DISABLE=1

# 3. 4-die MTL_DEBUG_LAYER=1 regression
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 -- \
  env MTL_DEBUG_LAYER=1 bellows-llama/build/bin/test-llama-archs -a '^(glm-loop|inkling2_loop)$'
```
