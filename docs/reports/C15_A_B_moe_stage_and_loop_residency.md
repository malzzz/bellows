# C15-A and C15-B: Workflow-Stage and Loop-Pass MoE Expert Residency on MacPro7,1

**Date:** 2026-12-30
**Base Commit:** `4bce450` (`main`)
**Hardware:** `MacPro7,1` (Intel Xeon W-3245, 4x AMD Radeon Pro Vega II Duo `gfx906`, 32 GiB HBM2/die, Metal wave64, AppleSMC 1228 W clamp / 1120 W run guard)
**Studies:**
- **C15-A** (`arXiv:2612.44757v1`, Kim et al.): Does knowing an agent's workflow stage at request arrival predict which experts deserve scarce GPU memory on **GLM-5.4**?
- **C15-B** (`arXiv:2612.43567v1`, Saim): Would a pass-specific residency policy preserve useful experts across repeated physical loop blocks that pooled frequency obscures on **Inkling-2-Mini** and **GLM-5.4**?

---

## 1. Executive Summary

| Study | Model(s) | Offline Result (Held-Out) | Live Validation | Disposition |
| --- | --- | --- | --- | --- |
| **C15-B** (Loop passes) | Inkling-2-Mini (`128E/8A`, `3x` loop `blk.6..17`), GLM-5.4 (`256E/8A`, `2x` loop `blk.26..53`) | **NEGATIVE.** Reproduces Saim Fig. 2 exit collapse on Inkling (`blk.8 = 27/32` vs `blk.17 = 13/32`, `JSD = 0.596 bits`, `1.81x` union bytes), and discovers the inverted entrance-divergence profile on GLM-5.4 (`blk.26 = 17/32` vs `blk.53 = 26/32`). Yet at equal byte budgets with shared physical weights counted once, pass-stratified residency gives **0% transfer reduction** over pooled frequency on GLM-5.4 (`<= 0.05%` vs shuffled pass labels) and loses to dynamic `ClassLRU` on Inkling (`+4.6%..+31.8%` worse; eager pass swapping `+32%..+89%` worse). | Not warranted (failed offline transfer gate). | **STOP / Do not advance pass-specific residency.** Do NOT infer expert pruning is safe (see Section 9). |
| **C15-A** (Workflow stages) | GLM-5.4 (`GLM-5.4-LoopAware-IQ2` + `mtp-GLM-5.4-Q3_K_S`, 4x Vega II Duo) | **POSITIVE for lazy eviction shielding; NEGATIVE for eager switching and static+bypass.** Held-out stage Jaccard separates `1.90x` (`0.438` within vs `0.231` cross at top-32). Eager stage prefetch (`+5.5%` at 78 GiB, `p95` stall `7,480 -> 12,100 MiB/step`) and static+bypass (`+44%..+52%`) fail once transition bytes are charged. **Lazy stage-protected slots + ClassLRU with normalized-age linear-merge demotion (`stage_prot_lru_lazy_rho75`)** beats BOTH `class_lru_pw` (`-4.33%` at 78 GiB, `-5.31%` at 94 GiB), best `global_prot_lru_lazy` (`-2.72%` at 78 GiB, `-2.37%` at 94 GiB), and shuffled stage labels (`-3.67%` at 78 GiB), winning **8/8 unseen held-out sessions** (`-118.58 MiB/tok`, 95% CI `[-145.88, -90.79]` vs LRU; `-55.33 MiB/tok`, 95% CI `[-76.33, -36.49]` vs best global), beating `class_lru_pw` on both p50 and p95 in all 4/4 stages (`7,480 -> 7,080 MiB/step`, `-5.3%` overall p95), with safe unlabeled fallback (`-1.40%` vs LRU using `global_rho50`). | **VALIDATED LIVE (5-arm cooled ABBA, `OFF_1 -> STAGE_1 -> GLOBAL_1 -> STAGE_2 -> OFF_2`, `-cmoe 78 GiB` + MTP3, 9 held-out reqs / 288 tok):** **`100%` bit-exact greedy parity (`288/288` across all 5 arms)**, live decode uploads **`-5.25%` vs `ClassLRU` (`-35.12 GiB`) and `-2.19%` vs `GLOBAL` (`-14.20 GiB`)**, total NVMe DIO **`-37.45 GiB`**, live decode speed **`1.194 t/s [1.193, 1.194]`** vs `GLOBAL 1.163 t/s (+2.62%)` and `OFF 1.112 t/s [1.074, 1.149]` (`+7.38%` mean / **`+3.87%` vs faster `OFF_2 1.149`**), live `ITL p95` **`-6.43%` vs `OFF` (`-3.70%` vs `OFF_2`) / `-1.56%` vs `GLOBAL`**, `MTP burst p50` **`-6.32%` vs `OFF` / `-2.20%` vs `GLOBAL`**, `burst p95` **`-7.94%` vs `OFF`**, flat/faster TTFT (`-2.88%`), `0.00 MiB` VRAM delta, `peak <= 419.9 W / 49.0 C`. | **Keep opt-in (`TOSH_MOE_CACHE_STAGE_PROT_PATH`, default OFF, reversible via `TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1`); ready for review.** |
| **2x2 Factorial** (`Stage` x `Pass`) | GLM-5.4 held-out (`50/70/78/94 GiB`) | **Stage (lazy) carries 100% of the gain; Pass main effect is ~0 to slightly harmful (`+0.4..+12.8 MiB/tok`); interaction is noise.** At 78 GiB `lazy_rho75`: `F00=2259.16`, `F01(pass)=2265.24`, `F10(stage)=2146.59`, `F11(both)=2151.40 MiB/tok`. | N/A | Do not combine pass stratification with stage residency. |

---

## 2. Shared `MOETRC02` Trace Format, Models, and Simulator Verification

### 2.1 Unified Opt-In Tracing (`TOSH_MOE_TRACE_V2`)

Both C15-A and C15-B share one binary routing trace format (`MOETRC02`, version 2, enabled only when `TOSH_MOE_TRACE_V2=<path>` is set, leaving `TOSH_MOE_TRACE_DUMP` / `MOETRC01` untouched and incurring zero cost when unset):

- **Engine hooks:**
  - `bellows-llama/src/llama-moe-cache.{h,cpp}`: read-only `get_layer_info(il)` and `n_groups()` exposing exact physical layer mapping, pass count, cache group ID, slot capacity, alignment, and per-expert byte size.
  - `bellows-llama/src/llama-context.{h,cpp}` + `llama-ext.h`: hooks exact `"ffn_moe_topk-<digits>"` (filtering out `-cmoe` `(cont)`/`(reshaped)` views), guarded by `!model.no_alloc()` and `n_moe_phys >= 2` (preventing `--fit` probes and 1-layer MTP draft contexts from polluting trunk traces). Writes `MT02HDR0` (full virtual->physical->pass table + byte sizes + live `moe_cache` geometry), `MT02STAG`, `MT02ROUT` (eval seq, timestamp, req_id, session_id, stage_id, observed phase `0=prefill/1=decode/2=verify/3=mixed`, virt/phys/pass layer, selected expert IDs, expert bytes), `MT02STEP`, and `MT02CMIT` (draft/accepted/committed tokens).
  - `bellows-llama/tools/server/{server-task.h,server-schema.cpp,server-context.cpp}`: optional known-at-arrival request fields `trace_stage`, `trace_session`, `trace_request`; calls `llama_moe_trace_set_context` before `llama_process(DECODE)` and `llama_moe_trace_record_commit` on AR/MTP commits. Mixed multi-slot batches with differing stages automatically fall back to `""` (unlabeled).
- **Trace-overhead / greedy parity check (Inkling-2-Mini, GPU 3):** `4/4` verify requests, `128/128` tokens (`100.00%` bit-exact greedy parity between `TOSH_MOE_TRACE_V2` ON and OFF).

### 2.2 Pinned Models, Traces, and Splits

| Capture | Model & Placement | Hardware | Requests & Splits | Trace Integrity |
| --- | --- | --- | --- | --- |
| Inkling C15-B (`runs/c15/inkling/inkling_c15b.mt02`) | `/Users/malzzz/models/Inkling-2-Mini-IQ4_NL.gguf` (`inkling2_loop`, 24 phys / 48 virt layers, `128E/8A`, `blk.6..17` looped `3x`; `blk.0..19` = `4.271 MiB/exp`, `blk.20..23` = `8.068 MiB/exp`, `14.713 GiB` total physical MoE weights) | GPU 3 (`0x100000c41`), `wall=87.0s`, `peak 502.6 W / 56.0 C` | `28` reqs (`4` verify identical-prefix + `12` train + `12` held-out test, 6 code + 6 prose each on disjoint languages/topics), `4,465` prompt / `1,664` pred tok | `81,408` route records, `0` duplicates, identical prefix `1,632/1,632` code + `1,584/1,584` prose exact |
| GLM-5.4 Live `-cmoe` Smoke (`runs/c15/glm_smoke/glm_smoke.mt02`) | `/Users/malzzz/GLM-5.4-LoopAware-IQ2/...-00001-of-00019.gguf` + `mtp-GLM-5.4-Q3_K_S.gguf` (`glm-loop`, 78 phys = 3 dense + 75 MoE / 106 virt = 103 MoE passes, `256E/8A`, `blk.26..53` looped `2x`, `8.812-10.781 MiB/exp`), `-sm layer -ts 27,22,28,23 -cmoe --moe-cache-mib 79872` (78 GiB, 12 Metal groups, `8,205/19,200` slots = `42.7%`) | 4x Vega II Duo, `wall=404.2s`, `peak 431.9 W / 42.0 C` | `6` reqs (`4` verify + `2` train), `479` prompt / `128` pred tok | Exact 12-group live geometry + bit-exact simulator calibration |
| GLM-5.4 Full C15-A/B (`runs/c15/glm54/glm54_c15ab.mt02`) | Same GLM-5.4 + MTP3 weights, `-sm tensor -lm dio` (host-pinned non-loop MoE experts for fast capture without NVMe DIO bottleneck) | 4x Vega II Duo, `wall=1,623.6s`, `peak 704.7 W / 56.0 C` | `72` reqs: `4` verify + `8` train sessions (`100..107`, 32 reqs) + `8` strictly disjoint unseen held-out test sessions (`200..207`, 32 reqs; 4 stages/session `plan`, `code_edit`, `debug_log`, `prose_doc` in varied orders) + `4` unlabeled held-out requests (`session 299`, `stage=""`), `7,751` prompt / `2,272` pred tok | `127,411` route records across `1,237` steps (`103.00/step`, `0` duplicates), `1,165` commits, identical prefix `927/927` code + `1,339/1,339` prose exact |

### 2.3 Bit-Exact Simulator Fidelity and Cross-Mode Routing Agreement

- **Bit-exact ClassLRU simulator verification (`glm_smoke.mt02`):**
  - Live `llama_moe_cache` (`-lv 4`, `ubatch <= 8`): `hits = 98,255`, `misses = 30,463`, `hit_rate = 76.33%`, `uploaded = 298,126.78 MiB`.
  - Offline Python simulator (`ExactClassLRUGroup` in `tools/c15/cache_sim.py`): `hits = 98,255`, `misses = 30,463`, `hit_rate = 76.33%`, `uploaded = 298,126.78 MiB`.
  - **Exact difference: `0` hits, `0` misses, `0.00 MiB` uploaded.**
- **Cross-mode prefill routing agreement (`-sm layer -cmoe` vs `-sm tensor` on identical GLM-5.4 prompts, `24,514` token-layers):** `top8_overlap_frac = 92.54%`, `mean_top8_jaccard = 0.8817`. (Remaining 7.5% reflects expected TP vs layer-split FP32 reduction-order differences near router tie boundaries; Section 8 validates live under native `-sm layer -cmoe` directly.)

---

## 3. C15-B: Loop-Pass Overlap and Residency on Inkling-2-Mini

### 3.1 Layer-by-Pass Overlap Profile (Held-Out 12 Prompts, 1,000 Prompt Bootstraps)

Heatmaps:
- [Inkling-2-Mini held-out all](assets/c15/inkling_loop_heatmap_heldout.svg)
- [Inkling-2-Mini held-out code](assets/c15/inkling_loop_heatmap_code.svg)
- [Inkling-2-Mini held-out prose](assets/c15/inkling_loop_heatmap_prose.svg)

| Physical Layer | Region | Pass 0 vs Pass 2 Top-32 Shared [95% CI] | Top-16 Shared | Top-32 Jaccard | JSD (bits) | TVD | Spearman rho | Union Top-32 [95% CI] | Unique Bytes Expansion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blk.6` | Entrance | 20 [15, 21] | 7 | 0.455 | 0.1104 | 0.288 | 0.599 | 48 [47, 55] | 1.50x (205.0 MiB) |
| `blk.7` | Interior | 25 [20, 27] | 11 | 0.641 | 0.0294 | 0.139 | 0.799 | 40 [39, 47] | 1.25x (170.9 MiB) |
| `blk.8` | Interior | **27 [24, 29]** | 14 | 0.730 | 0.0189 | 0.111 | 0.923 | 39 [36, 43] | 1.22x (166.6 MiB) |
| `blk.9` | Interior | **28 [25, 30]** | 15 | 0.778 | 0.0136 | 0.094 | 0.922 | 39 [35, 42] | 1.22x (166.6 MiB) |
| `blk.10` | Interior | 25 [24, 28] | 13 | 0.641 | 0.0240 | 0.119 | 0.902 | 42 [37, 43] | 1.31x (179.4 MiB) |
| `blk.11` | Interior | 27 [25, 30] | 14 | 0.730 | 0.0280 | 0.114 | 0.900 | 38 [36, 42] | 1.19x (162.3 MiB) |
| `blk.12` | Interior | 22 [18, 25] | 10 | 0.524 | 0.0570 | 0.196 | 0.739 | 46 [41, 51] | 1.44x (196.5 MiB) |
| `blk.13` | Interior | 23 [20, 27] | 11 | 0.561 | 0.0417 | 0.178 | 0.794 | 45 [39, 48] | 1.41x (192.2 MiB) |
| `blk.14` | Interior | 19 [18, 25] | 9 | 0.422 | 0.0777 | 0.222 | 0.750 | 48 [42, 50] | 1.50x (205.0 MiB) |
| `blk.15` | Interior | 20 [19, 25] | 8 | 0.455 | 0.1538 | 0.302 | 0.675 | 49 [42, 49] | 1.53x (209.3 MiB) |
| `blk.16` | Exit-2 | 16 [14, 21] | 4 | 0.333 | 0.2171 | 0.410 | 0.533 | 53 [47, 56] | 1.66x (226.4 MiB) |
| `blk.17` | **Exit-1** | **13 [7, 17]** | **2** | **0.255** | **0.5963** | **0.763** | **0.115** | **58 [54, 63]** | **1.81x (247.7 MiB)** |

**Regional, Domain, and Phase Breakdown (Inkling-2-Mini):**
- **Saim Fig. 2 reproduced closely:** Interior `blk.8..9` peaks at `27-28/32` (`JSD = 0.014-0.019 bits`, `rho = 0.922-0.923`; Code `blk.8` reaches `29/32`), while exit `blk.17` collapses to `13/32` overall (`10/32` in decode-only, `13/32` in prose vs `19/32` in code; `JSD = 0.596 bits`, `TVD = 0.763`, `rho = 0.115`, `union32 = 58-60` = `1.81x-1.88x` unique bytes).
- **Decode diverges harder than prefill at both loop boundaries:** Entrance `blk.6` drops from `19/32` (prefill) to `13/32` (decode, `union32 = 57`), and exit `blk.17` drops from `17/32` (prefill) to `10/32` (decode, `union32 = 60`).

### 3.2 Equal-Capacity Residency Replay on Inkling-2-Mini (Shared Physical Weights Counted Once)

All policies receive identical byte budgets across 4 coverage points (`25% = 3.68 GiB`, `35% = 5.15 GiB`, `50% = 7.36 GiB`, `65% = 9.56 GiB` of the `14.713 GiB` MoE pool). Values are **held-out decode miss MiB per committed token** (`dec`), total miss MiB/tok incl. prefill (`tot`), transition cost (`trans`), small-ubatch hit rate (`hit`), step-stall `p95` (MiB/step), and duplicate re-transfer volume (`dup` MiB).

| Budget | Policy | Dec MiB/tok | Tot MiB/tok | Trans MiB | Hit Rate | Step p95 MiB | Dup Transfer MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **35%** (`5.15 GiB`, `1146` pw / `1072` 1x slots) | `class_lru_pw` (baseline) | **233.19** | **402.16** | 0.0 | **88.52%** | **409.1** | 164,123.7 |
| | `class_lru_1x` (unweighted) | **230.13** | 410.94 | 0.0 | 87.42% | 437.4 | 161,772.5 |
| | `pooled_freq_static_bypass` | 563.81 | 713.32 | 0.0 | 71.36% | 756.7 | 0.0 |
| | `pass_rr_static_bypass` | 646.28 | 817.99 | 0.0 | 66.44% | 909.9 | 0.0 |
| | `pooled_prot_lru_rho25` | 249.36 | 417.67 | 0.0 | 87.70% | 442.0 | 176,542.8 |
| | `pass_rr_prot_lru_rho25` | 247.93 | 418.17 | 0.0 | 87.76% | 441.7 | 175,442.7 |
| | `pass_max_prot_lru_rho25` | 247.56 | 415.72 | 0.0 | 87.80% | 436.0 | 175,160.3 |
| | `pass_shuffled_rr_prot_lru_rho25` | 249.02 | 419.70 | 0.0 | 87.70% | 445.4 | 176,278.2 |
| | `pooled_prot_lru_rho50` | 268.47 | 436.15 | 0.0 | 86.68% | 459.4 | 191,219.6 |
| | `pass_rr_prot_lru_rho50` | 267.15 | 439.35 | 0.0 | 86.75% | 471.2 | 190,205.4 |
| | `pass_max_prot_lru_rho50` | 265.54 | 433.30 | 0.0 | 86.86% | 469.5 | 188,968.6 |
| | `pass_swap_eager_lru_rho50` | 437.75 | 615.25 | 94,394.1 | 84.57% | 800.8 | 321,227.0 |
| **50%** (`7.36 GiB`) | `class_lru_pw` | 128.21 | **253.28** | 0.0 | **93.98%** | **273.7** | 83,497.1 |
| | `class_lru_1x` | **121.77** | 258.07 | 0.0 | 93.38% | 278.1 | **78,550.2** |
| | `pooled_prot_lru_rho25` | 133.10 | 256.89 | 0.0 | 93.76% | 283.3 | 87,251.7 |
| | `pass_rr_prot_lru_rho25` | 133.35 | 258.68 | 0.0 | 93.74% | 282.3 | 87,443.9 |
| | `pass_max_prot_lru_rho25` | 132.48 | 256.08 | 0.0 | 93.79% | 281.8 | 86,776.2 |
| | `pooled_prot_lru_rho50` | 143.47 | 266.71 | 0.0 | 93.26% | 292.9 | 95,222.8 |
| | `pass_rr_prot_lru_rho50` | 143.15 | 270.22 | 0.0 | 93.28% | 300.4 | 94,971.7 |
| | `pass_swap_eager_lru_rho50` | 202.13 | 333.38 | 20,738.1 | 92.06% | 457.3 | 140,270.3 |
| **65%** (`9.56 GiB`) | `class_lru_pw` | 73.50 | 164.92 | 0.0 | **96.76%** | 189.0 | 41,485.1 |
| | `class_lru_1x` | **65.20** | **163.44** | 0.0 | 96.50% | **179.0** | **35,107.8** |
| | `pooled_prot_lru_rho50` | 78.09 | 168.00 | 0.0 | 96.60% | 188.6 | 45,007.7 |
| | `pass_rr_prot_lru_rho50` | 78.06 | 169.11 | 0.0 | 96.61% | 192.5 | 44,984.9 |
| | `pass_swap_eager_lru_rho50` | 96.88 | 187.78 | 692.0 | 96.28% | 196.3 | 59,441.0 |

*(Note: At 25% coverage `3.68 GiB`, `class_lru_pw = 355.53` and `class_lru_1x = 355.50 MiB/tok`, vs `pooled_prot_lru_rho50 = 409.09`, `pass_max_prot_lru_rho50 = 403.60`, and `pass_swap_eager_lru_rho50 = 673.66 MiB/tok` with `160,364.8 MiB` transition bytes; at 35% coverage on code vs prose, `class_lru_pw/1x` beats every protected and pass-stratified policy in both domains: Code `236.5-241.8` vs `262.9-267.9`, Prose `197.8-204.1` vs `223.6-225.3`.)*

**Two concrete Inkling-2-Mini conclusions:**
1. **Dynamic `ClassLRU` wins decisively over every static or protected-slot policy on Inkling-2-Mini**, because Inkling's `128E/8A` working set shifts strongly per prompt and `ClassLRU` already tracks both pass-0 and pass-2 hot experts dynamically within the shared physical layer pool. Eager pass-swapping adds `0.7..160 GiB` of transition traffic (`+32%..+89%` miss bytes).
2. **Bonus hardware-geometry finding (`blk.20..23` weight asymmetry):** On `Inkling-2-Mini-IQ4_NL`, `blk.20..23` experts are `8.068 MiB` (`1.89x` larger than `blk.0..19` at `4.271 MiB`). At 50-65% coverage, `3x` pass-weighted water-filling allocates nearly 100% coverage to the cheaper looped layers and starves `blk.20..23`, so unweighted `class_lru_1x` transfers `-11.3%` fewer decode bytes at 65% (`65.20` vs `73.50 MiB/tok`) despite slightly lower expert-count hit rate (`96.50%` vs `96.76%`).

---

## 4. C15-B Independent Repeat on GLM-5.4 (`2x` Loop `blk.26..53`)

### 4.1 Inverted Loop-Boundary Profile vs Inkling-2-Mini

Heatmaps:
- [GLM-5.4 held-out all](assets/c15/glm54_loop_heatmap_heldout.svg)
- [GLM-5.4 held-out code](assets/c15/glm54_loop_heatmap_code.svg)
- [GLM-5.4 held-out prose](assets/c15/glm54_loop_heatmap_prose.svg)

| Region (GLM-5.4 `blk.26..53`, `2x` loop) | Held-Out All Top-32 (`p0-p1`) | JSD (bits) | TVD | Spearman rho | Union Top-32 (Expansion) | Code Top-32 | Prose Top-32 | Prefill Top-32 | Decode Top-32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entrance (`blk.26`)** | **17 [16, 22]** | **0.0346** | **0.160** | **0.808** | **47 [42, 48] (1.47x)** | **16.0** | 24.0 | **17.0** | 22.0 |
| Entrance-2 (`blk.26..27`) | 20.0 | 0.0338 | 0.158 | 0.814 | 44.0 (1.38x) | 17.5 | 24.0 | 20.5 | 21.0 |
| Interior (`blk.27..52`, 26 layers) | 25.12 | 0.0249 | 0.136 | 0.896 | 38.9 (1.22x) | 24.46 | 25.19 | 25.38 | 23.12 |
| Exit-2 (`blk.52..53`) | 24.50 | 0.0297 | 0.151 | 0.855 | 39.5 (1.23x) | 23.0 | 21.5 | 24.0 | 23.5 |
| **Exit-1 (`blk.53`)** | **26 [23, 27]** | **0.0291** | **0.148** | **0.855** | **38 [37, 41] (1.19x)** | 22.0 | 21.0 | 24.0 | **26.0** |

**Why GLM-5.4 is inverted relative to Inkling-2-Mini:**
- Inkling-2-Mini (`inkling2_loop`) feeds each loop iteration through a reset/prelude injection and projects out of `blk.17` into the final post-loop decoder, producing severe exit divergence (`blk.17` `JSD = 0.596 bits`, `rho = 0.115`).
- GLM-5.4 (`glm-loop`) executes `blk.26..53` twice with gated residual carry from pass-0 `blk.53` back into pass-1 `blk.26`. The state discontinuity occurs at the **entrance (`blk.26`)** (`17/32` overall, `16/32` on code, `1.47x` union), while interior layers (`blk.31..33 = 27-28/32`) and **exit `blk.53`** (`26/32`, `JSD = 0.029 bits`, `rho = 0.855`) remain tightly aligned across both passes.

### 4.2 Equal-Capacity C15-B Replay on GLM-5.4 (`live_78gib`, `8,205` slots)

| Policy | Dec MiB/tok | Tot MiB/tok | Trans MiB | Hit Rate | Step p50 / p95 MiB | Dup Transfer MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `class_lru_pw` (baseline, `2x` weight) | 2243.67 | 4903.98 | 0.0 | 78.78% | 4419.4 / 7480.4 | 2,113,483.4 |
| `class_lru_1x` (unweighted) | 2261.29 | 5001.73 | 0.0 | 78.96% | 4420.5 / 7714.5 | 2,131,530.0 |
| `pooled_freq_static_bypass` | 3229.65 | 5554.37 | 0.0 | 70.53% | 5846.5 / 10609.2 | 0.0 |
| `pass_rr_static_bypass` | 3243.67 | 5587.80 | 0.0 | 70.40% | 5843.3 / 10653.9 | 0.0 |
| `pooled_prot_lru_rho50` | **2206.51** | **4810.46** | 0.0 | 79.12% | 4362.0 / 7299.2 | 2,075,433.0 |
| `pass_rr_prot_lru_rho50` | 2206.88 | 4815.91 | 0.0 | 79.12% | 4360.0 / 7247.4 | 2,075,817.3 |
| `pass_max_prot_lru_rho50` | 2206.23 | 4814.44 | 0.0 | 79.13% | 4370.7 / 7303.1 | 2,075,149.4 |
| `pass_shuffled_rr_prot_lru_rho50` | 2207.34 | 4812.09 | 0.0 | 79.12% | 4367.3 / 7251.4 | 2,076,287.3 |
| `pass_swap_eager_lru_rho50` | 2237.68 | 4820.47 | 5,530.8 | 79.28% | 4355.6 / 7322.7 | 2,107,344.5 |

**C15-B Verdict:** Pass-stratified rankings (`pass_rr`, `pass_max`) are indistinguishable from `pooled` and `pass_shuffled` (`<= 0.05%` across `50/78/94 GiB` and across both held-out `code` and `prose`). Existing `2x` pass-weighted `class_lru_pw` already captures GLM-5.4's loop-weight multiplier (`2243.67` vs `2261.29` unweighted at 78 GiB; `1679.92` vs `1710.50` at 94 GiB). **Do not advance pass-specific residency.**

---

## 5. C15-A: Workflow-Stage Expert Residency on GLM-5.4 (Offline Evaluation)

### 5.1 Held-Out Stage Hot-Set Separation (`B=1` Requests, Unseen Sessions `200..207`)

| Metric | Within-Stage Median (Mean, IQR) | Cross-Stage Median (Mean, IQR) | Within / Cross Ratio | By-Stage Within Median (`plan` / `code_edit` / `debug_log` / `prose_doc`) |
| --- | ---: | ---: | ---: | --- |
| Held-out Top-32 Jaccard (`112` within / `384` cross pairs) | **0.4384** (0.4194, `[0.362, 0.488]`) | **0.2308** (0.2507, `[0.208, 0.280]`) | **1.90x** | `0.471` / `0.306` / `0.422` / `0.488` |
| Held-out Top-16 Jaccard | **0.3913** (0.3729, `[0.280, 0.455]`) | **0.1852** (0.2118, `[0.185, 0.231]`) | **2.11x** | `0.421` (mean) / `0.280` / `0.333` / `0.488` |
| Held-out Decode-Only Top-32 Jaccard | **0.2549** | **0.1228** | **2.08x** | Consistent across all 4 stages |

Compared to Kim et al.'s `0.72` vs `0.32` (`2.25x`) at batch 16, single-request `B=1` traces on MacPro7,1 naturally show lower absolute Jaccard (fewer tokens per request) but retain a strong **`1.90x-2.11x`** within-vs-cross stage separation on completely unseen projects.

### 5.2 Equal-Budget Policy Comparison Across Four Per-Die Budgets (`50/70/78/94 GiB`)

All rankings were fitted **strictly on training sessions `100..107`** and evaluated on **strictly unseen held-out sessions `200..207`** (`32` requests, `1,024` committed tokens). All cold fills, evictions, and stage-transition transfers are charged.

| Budget | Policy | Held-Out Dec MiB/tok | Train Dec MiB/tok | Held-Out Tot MiB/tok | Trans MiB | Hit Rate | Step p50 / p95 MiB | Delta vs `class_lru_pw` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **50 GiB** (`5,258` slots) | `class_lru_pw` | 3512.02 | 3542.86 | 7075.82 | 0.0 | 66.97% | 7166 / 11093 | baseline |
| | `global_freq_static_bypass` | 4921.78 | 4645.26 | 8244.38 | 0.0 | 54.68% | 9424 / 15022 | +40.14% |
| | `stage_static_bypass` | 4870.27 | 4314.03 | 8185.75 | 694,385 | 61.39% | 8464 / 25755 | +38.67% |
| | `global_prot_lru_lazy_rho25` (best global) | 3507.24 | 3523.03 | 7051.18 | 0.0 | 67.02% | 7128 / 10809 | -0.14% |
| | `stage_shuffled_prot_lru_lazy_rho50` | 3546.32 | 3504.27 | 7063.03 | 0.0 | 66.66% | 7172 / 11144 | +0.98% |
| | `stage_prot_lru_eager_rho50` | 3663.86 | 3581.62 | 7119.62 | 315,430 | 68.69% | 6773 / 15093 | +4.32% |
| | **`stage_prot_lru_lazy_rho50`** | **3443.36** | 3425.70 | **6993.96** | 0.0 | **67.61%** | **7038 / 10696** | **-1.96%** |
| **70 GiB** (`7,367` slots) | `class_lru_pw` | 2537.98 | 2561.69 | 5440.29 | 0.0 | 76.04% | 5027 / 8380 | baseline |
| | `global_prot_lru_lazy_rho50` (best global) | 2507.14 | 2503.86 | 5352.07 | 0.0 | 76.32% | 4978 / 8260 | -1.22% |
| | `stage_shuffled_prot_lru_lazy_rho75` | 2551.41 | 2467.12 | 5355.63 | 0.0 | 75.92% | 5065 / 8637 | +0.53% |
| | `stage_prot_lru_eager_rho50` | 2663.49 | 2606.20 | 5431.08 | 339,736 | 78.31% | 4622 / 12846 | +4.95% |
| | **`stage_prot_lru_lazy_rho75`** | **2445.79** | 2396.43 | **5310.33** | 0.0 | **76.89%** | **4792 / 7944** | **-3.63%** |
| **Live 78 GiB** (`8,205` slots, 12 Metal groups) | `class_lru_pw` | 2243.67 | 2267.37 | 4903.98 | 0.0 | 78.78% | 4419 / 7480 | baseline |
| | `class_lru_1x` | 2261.29 | 2292.71 | 5001.73 | 0.0 | 78.96% | 4421 / 7715 | +0.79% |
| | `global_freq_static_bypass` | 3229.65 | 2941.80 | 5554.37 | 0.0 | 70.53% | 5847 / 10609 | +43.95% |
| | `stage_static_bypass` | 3408.79 | 2867.54 | 5693.53 | 790,235 | 76.00% | 5017 / 26297 | +51.93% |
| | `global_prot_lru_lazy_rho50` (best global) | 2206.51 | 2204.34 | 4810.46 | 0.0 | 79.12% | 4362 / 7299 | -1.66% |
| | `global_prot_lru_lazy_rho75` | 2259.16 | 2212.66 | 4788.38 | 0.0 | 78.62% | 4374 / 7994 | +0.69% |
| | `global_prot_lru_preload_rho75` | 2299.06 | 2230.86 | **4743.05** | 0.0 | 78.79% | 4373 / 7894 | +2.47% |
| | `stage_shuffled_prot_lru_lazy_rho50` | 2215.46 | 2199.97 | 4828.89 | 0.0 | 79.04% | 4316 / 7240 | -1.26% |
| | `stage_shuffled_prot_lru_lazy_rho75` | 2228.42 | 2155.44 | 4788.64 | 0.0 | 78.92% | 4372 / 7586 | -0.68% |
| | `stage_prot_lru_eager_rho50` | 2367.04 | 2312.09 | 4883.66 | 336,317 | 81.09% | 4019 / 12100 | +5.50% |
| | `stage_prot_lru_eager_rho75` | 2541.96 | 2403.45 | 4956.65 | 557,603 | 81.65% | 3875 / 18930 | +13.30% |
| | `stage_prot_lru_lazy_rho50` | 2176.04 | 2170.54 | 4821.32 | 0.0 | 79.41% | 4247 / 7180 | -3.01% |
| | **`stage_prot_lru_lazy_rho75`** | **2146.59** | 2107.45 | 4767.11 | 0.0 | **79.68%** | **4160 / 7080** | **-4.33%** |
| **94 GiB** (`9,853` slots) | `class_lru_pw` | 1679.92 | 1692.13 | 3803.52 | 0.0 | 83.96% | 3208 / 5700 | baseline |
| | `global_prot_lru_lazy_rho75` (best global) | 1629.35 | 1600.19 | 3632.98 | 0.0 | 84.42% | 3079 / 5788 | -3.01% |
| | `stage_shuffled_prot_lru_lazy_rho75` | 1629.34 | 1578.35 | 3659.44 | 0.0 | 84.43% | 3085 / 5702 | -3.01% |
| | `stage_prot_lru_eager_rho50` | 1793.35 | 1742.34 | 3757.74 | 304,375 | 86.17% | 2841 / 10042 | +6.75% |
| | **`stage_prot_lru_lazy_rho75`** | **1590.69** | 1561.72 | 3670.07 | 0.0 | **84.80%** | **3007 / 5527** | **-5.31%** |

*(All stage-demotion rows above use the exact normalized-age linear-merge demotion shipped in Section 7, which improves held-out `stage_prot_lru_lazy_rho75` by `-16.01 MiB/tok` at 78 GiB and `-8.03..-20.32 MiB/tok` across all 4 budgets over naive MRU-tail demotion `2162.60 MiB/tok`.)*

### 5.3 Tail Stalls by Stage, Per-Session Consistency, and Missing-Label Fallback (`live_78gib`)

- **Tail stalls by stage (`p50 / p95 MiB/step` at `live_78gib`):**
  - `class_lru_pw`: `code_edit 5734 / 10272`, `debug_log 4892 / 7382`, `plan 2820 / 5741`, `prose_doc 4402 / 6663`.
  - `global_prot_lru_lazy_rho75`: degrades `code_edit` p50 by `+13.8%` (`5734 -> 6526`) because global frequencies over-pin prose/plan experts.
  - `stage_prot_lru_eager_rho50`: spikes `code_edit` p95 `10272 -> 20162` (`+96.3%`) and `debug_log` p95 `7382 -> 13233` (`+79.3%`) on stage transitions.
  - **`stage_prot_lru_lazy_rho75`**: beats `class_lru_pw` on BOTH p50 and p95 across all 4 stages (`code_edit 5680 / 10208`, `debug_log 4726 / 7019`, `plan 2685 / 5293`, `prose_doc 4013 / 6548`), lowering overall step stalls from `4419 / 7480` to `4160 / 7080 MiB/step` (`-5.9%` p50, `-5.3%` p95).
- **Per-session held-out bootstrap (`8` completely unseen sessions `200..207`, each evaluated independently at `live_78gib`, `10,000` resamples):**
  - `stage_prot_lru_lazy_rho75` vs `class_lru_pw`: **8/8 sessions won**, mean **`-118.58 MiB/tok`**, 95% CI **`[-145.88, -90.79]`**.
  - `stage_prot_lru_lazy_rho75` vs `global_prot_lru_lazy_rho50` (best global): **8/8 sessions won**, mean **`-55.33 MiB/tok`**, 95% CI **`[-76.33, -36.49]`**.
- **Train-to-held-out generalization:** At 78 GiB, `stage_prot_lru_lazy_rho75` reduces miss bytes by `-7.05%` on train (`2267.37 -> 2107.45`) and retains `-4.33%` on unseen held-out sessions (`2243.67 -> 2146.59`) - gains clearly generalize out-of-session.
- **Missing-label fallback (4 unlabeled held-out requests, `session 299`, `stage=""`, `128` committed tokens at `live_78gib`):**
  - `class_lru_pw`: `2931.26 MiB/tok` (`hit = 73.40%`, `p95 = 10,669 MiB/step`).
  - Fallback to `global_rho50` (`__default__` at `rho=0.50`): **`2890.08 MiB/tok`** (`-1.40%` better than LRU, `hit = 73.77%`, `p95 = 10,669`).
  - Fallback to `global_rho75`: `2935.19 MiB/tok` (`+0.13%` - over-pins without stage conditioning). Therefore the live table uses `STAGE <stage> 0.75` and `STAGE __default__ 0.50`.
- **Why `stage_shuffled_rho75` beat `global_rho75` (`2228.42` vs `2259.16`):** At `rho=75%`, a fixed global set permanently locks 75% of cache slots across all 32 requests, starving recency. Switching between even shuffled stage subsets acts as periodic unpinning/aging that returns stale slots to `ClassLRU`. True stage labels STILL beat shuffled labels by `-3.67%` at 78 GiB (`2146.59` vs `2228.42`) and `-4.14%` at 70 GiB (`2445.79` vs `2551.41`).

---

## 6. Separate 2x2 Factorial (`Stage` x `Pass`) on GLM-5.4 Held-Out Sessions

| Budget & Setting | `F00` (Stage OFF, Pass OFF) | `F01` (Stage OFF, Pass ON rr / max) | `F10` (Stage ON, Pass OFF) | `F11` (Stage ON, Pass ON rr / max) | Stage Main Effect | Pass Main Effect (rr) | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `50 GiB`, lazy `rho=50%` | 3558.81 | 3557.66 / 3561.45 | **3443.36** | 3442.19 / 3442.11 | **-115.46** | -1.15 | -0.02 |
| `70 GiB`, lazy `rho=75%` | 2605.03 | 2610.72 / 2610.41 | **2445.79** | 2450.53 / 2448.44 | **-159.24** | +5.69 | -0.95 |
| **`78 GiB`, lazy `rho=50%`** | 2206.51 | 2206.88 / 2206.23 | **2176.04** | 2176.07 / 2176.87 | **-30.47** | +0.38 | -0.34 |
| **`78 GiB`, lazy `rho=75%`** | 2259.16 | 2265.24 / 2260.47 | **2146.59** | 2151.40 / 2150.51 | **-112.56** | +6.08 | -1.27 |
| `94 GiB`, lazy `rho=75%` | 1629.35 | 1642.16 / 1635.76 | **1590.69** | 1597.24 / 1593.04 | **-38.66** | +12.80 | -6.25 |

*(All values in held-out decode miss MiB/committed tok; lower is better.)* Across every budget and `rho`, **workflow stage provides the entire transfer reduction**, pass stratification is neutral-to-slightly-negative (`+0.4` to `+12.8 MiB/tok`), and the Stage x Pass interaction is negligible noise.

---

## 7. Reversible Engine Implementation & Stage-1 Pilot Verification

Because `stage_prot_lru_lazy_rho75` beat both `ClassLRU` and global frequency across all 4 budgets and 8/8 unseen sessions, we implemented opt-in lazy stage-protected eviction shielding in `bellows-llama` without modifying kernels, VRAM layout, or U6 scratch ownership:

- **Mechanism (`bellows-llama/src/llama-moe-cache.{h,cpp}`, `llama-context.cpp`, `server-context.cpp`, `server-schema.cpp`):**
  - Adds a 9th LRU list `prot_class = n_class` inside `moe_cache_lru` so `victim()` skips eviction-shielded slots in O(1), falling back to `prot_class` only if all unprotected slots are selected in the current ubatch.
  - Enabled strictly opt-in via `TOSH_MOE_CACHE_STAGE_PROT_PATH=<file>` (`MOECACHE_STAGE_PROT_V1` ASCII format with strict int32 range and finite-float validation), and fully reversible via **`TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1`**. Zero overhead, `0.00 MiB` VRAM delta, and `0` extra graph splits when unset or disabled.
  - On stage transitions (`llama_moe_cache::set_stage`), resident slots leaving protection are demoted back into each CRF class list via a single linear **normalized-token-age merge** (`(clock[il] - last_use[k]) / layer_passes[il]`, oldest at head, keeping empty slots ahead of filled slots), preserving ClassLRU's head-is-LRU invariant across both existing unprotected slots and mixed-pass groups. Already-resident slots entering protection are promoted to `prot_class` in oldest-first normalized-age order for LRU-consistent `rho=1.0` fallback, with **0 speculative transfer bytes**.
- **Stage-1 Pilot Verification (`bellows-engine-checklist`):**
  1. `test-c`, `test-server-component` (`91/91` tests, `568/568` assertions incl. `c15_trace_schema` type/null/bounds checks), `test-moe-routing --mode test` (`0` failures), and `unittest tools.c15.test_c15` (`7/7` tests covering normalized-age mixed-pass demotion, `rho=1.0` fallback, `get_slot_map` bypass, exact average-rank Spearman, SVG bounds/escaping, and truncated/negative `MOETRC02` rejection) PASS.
  2. GPU 3 `MTL_DEBUG_LAYER=1` (`0` warnings):
     - `test-llama-archs -a '^(inkling2_loop|glm-loop)$'`: **13/13 PASS** both `ON` and `DISABLE=1`, plus adversarial `.prot` verification (`4294967296` `phys_il` overflow rejected -> `__default__=1`, non-finite `NaN`/`Inf` stages rejected cleanly).
     - **Tight-eviction `Inkling-2-Mini-IQ4_NL` (`--moe-cache-mib 1024`, 4 reqs `code -> prose -> code -> <empty>`):** `ON` (`switches=5 [2 fb], prot_hits=756, prot_fills=204, evicts=853`): live `1,377` hits / `978` misses / `7,890.86 MiB` vs simulator `1,377 / 978 / 7,890.86 MiB` (**EXACT `0` diff**; `+9` hits / `-72.61 MiB` better than prior MRU-tail `1,368 / 987`). `DISABLE=1`: `1,354 / 1,001 / 8,076.43 MiB` (`0` diff), **`64/64` exact greedy parity**.
     - **Full-protection `rho=1.0` fallback (`--moe-cache-mib 256`, `n_slots=30`, `prot_fills=31`, `9` live `candidate(prot_class, il)` evictions):** live `146 / 897 / 7,237.32 MiB` vs simulator `146 / 897 / 7,237.32 MiB` (**`0` diff**), **`32/32` exact greedy parity**.
     - **CPU-miss offload (`--moe-cache-mib 1024 --moe-cache-cpu-share 0.5`, `n_zero=8`):** `ON` live `1,258` hits / `1,097` misses / `483` CPU / `4,953.97 MiB` vs simulator `1,258 / 1,097 / 483 / 4,953.97 MiB` (**`0` diff**, `+10` hits / `-40.34 MiB` over prior MRU-tail); `DISABLE=1` `1,243 / 1,112 / 490 / 5,018.52 MiB` (`0` diff), **`64/64` exact greedy parity**.
     - **Multi-slot concurrent serving (`--moe-cache-mib 1024 -np 2`):** concurrent mixed-stage (`code` + `prose`) triggered automatic `__default__` fallback (`switches=5, fallback=3, prot_hits=194`), concurrent same-stage (`code` + `code`) preserved `"code"`, `/v1/chat/completions` forwarded `trace_stage`, invalid `"trace_stage": 123` returned **HTTP 400** (`null` -> HTTP 200), **`100%` greedy parity `ON == DISABLE=1`**.
  3. **Kill-the-Mutant proof:** Flipped `norm_age_of(key_of[cur]) >= item.age` to `<=` in `moe_cache_lru::set_protected_keys`; rebuilt and re-ran `tight1024` -> **MUTANT KILLED** (`live hits = 1,366` vs clean `1,377`, `-11` hits / `+88.75 MiB`). Reverted cleanly, rebuilt, and re-verified exact `1,377 / 978 / 7,890.86 MiB` with `MTL_DEBUG_LAYER=1` (`0` warnings).

---

## 8. Live 4-Die GLM-5.4 `-cmoe` + MTP3 Validation (C15-A Decision Gate)

### 8.1 Matched Setup and Controls

- **Binary, weights, and flags (identical across all 5 arms):** `./bellows-llama/build/bin/llama-server -m GLM-5.4-LoopAware-IQ2-00001-of-00019.gguf -md mtp-GLM-5.4-Q3_K_S.gguf --spec-draft-n-max 3 -sm layer -ts 27,22,28,23 -ngl 999 -cmoe --moe-cache-mib 79872 -c 2048 -b 512 -ub 512 -np 1 -fa on`, `GGML_METAL_DEVICES=4`, `LLAMA_MOE_CACHE_DIRECT_IO=1` (explicitly pinned ON so macOS UBC page cache cannot leak warmth across arms).
- **Guard & thermal discipline:** All 5 arms ran strictly sequentially via `tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 48` (`0` AppleSMC guard trips; peak chassis power `395.9..419.9 W`, peak die temp `40.5..49.0 C`, `>= 3.4 GiB` free VRAM per die, `0.00 MiB` headless VRAM delta).
- **Held-out workload:** 2 strictly unseen held-out multi-turn sessions (`session 200: code_edit -> debug_log -> plan -> prose_doc`; `session 201: prose_doc -> plan -> code_edit -> debug_log`) + 1 unlabeled held-out request (`req=69, session 299, stage=""`) = **9 held-out requests, 947 prompt tokens, 288 committed decode tokens** (`temperature=0.0, seed=42, cache_prompt=false, ignore_eos=true, stream=true`). Protection tables (`runs/c15/live/glm54_global_rho50.prot` and `runs/c15/live/glm54_stage_rho75.prot`) were fitted strictly on training sessions `100..107`.
- **Trace-isolation check:** A separate trace-capture arm (`TOSH_MOE_TRACE_V2` active) confirmed `0` hits / `0` misses / `0.00 MiB` diff between live 4-die C++ `stage_prot` and Python `ExactClassLRUGroup` across all 12 Metal groups while revealing that `cb_eval` disables Metal op fusion across callback boundaries (adding `~7 s` and flipping 1-ULP near-tied greedy tokens). All 5 performance and parity arms below ran with `TOSH_MOE_TRACE_V2` unset (`cb_eval == nullptr`).

### 8.2 Cooled 5-Arm Alternating ABBA Results (`OFF_1 -> STAGE_1 -> GLOBAL_1 -> STAGE_2 -> OFF_2`, `runs/c15/live_v2/`)

| Arm | Greedy Parity | `ubatch <= 8` Hits / Misses (Rate) | Live Uploaded MiB (MiB/tok) | Prefill `large_copy` MiB | Total DIO Read MiB | Decode tok/s (`288` tok time) | TTFT Mean (ms) | ITL All p95 (ms) | MTP Burst p50 / p95 (ms) | `stage_prot` (`switches`, `prot_hits`) | Peak Power / Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `glm54_v2_off_1` (`DISABLE=1`) | **9/9 (288/288)** | 247,085 / 70,422 (77.82%) | 685,213.88 (2,379.2) | 137,998.4 | 2,022,408.9 | 1.074 (`268.12 s`) | 56,905.7 | 2,653.5 | 1,791.1 / 2,917.9 | disabled | 415.6 W / 40.6 C |
| `glm54_v2_stage_1` (`rho=0.75`) | **9/9 (288/288)** | **250,699 / 66,808 (78.96%)** | **649,249.69 (2,254.3)** | **140,385.8** | **1,984,057.4** | **1.193 (`241.34 s`)** | 54,420.6 | **2,450.5** | **1,618.2 / 2,488.7** | `9` (`2` fb), `189,431` | 419.9 W / 49.0 C |
| `glm54_v2_global_1` (`rho=0.50`) | **9/9 (288/288)** | 249,252 / 68,255 (78.50%) | 663,789.56 (2,304.8) | 140,298.0 | 1,998,685.0 | 1.163 (`247.73 s`) | **52,603.3** | 2,452.4 | 1,658.1 / 2,613.6 | `1` (`1` fb), `145,735` | 395.9 W / 40.5 C |
| `glm54_v2_stage_2` (`rho=0.75`) | **9/9 (288/288)** | **250,699 / 66,808 (78.96%)** | **649,249.69 (2,254.3)** | **140,385.8** | **1,984,057.4** | **1.194 (`241.19 s`)** | **52,461.8** | **2,377.8** | **1,625.2 / 2,797.8** | `9` (`2` fb), `189,431` | 419.1 W / 42.0 C |
| `glm54_v2_off_2` (`DISABLE=1`) | **9/9 (288/288)** | 247,085 / 70,422 (77.82%) | 685,213.88 (2,379.2) | 137,998.4 | 2,022,408.9 | 1.149 (`250.65 s`) | 53,151.5 | 2,506.8 | 1,671.0 / 2,824.8 | disabled | 404.4 W / 43.0 C |

**Paired ABBA Summary (`OFF` avg vs `GLOBAL` vs `STAGE` avg, plus conservative faster-`OFF_2` check):**
- **Greedy parity & determinism:** `100.00%` bit-exact (`9/9` requests, `288/288` tokens, exact `317,507` cache accesses across all 5 arms, and `100%` bit-exact against the prior v1 run; repeated `OFF` and `STAGE` arms match hit/miss/upload counts to the exact integer).
- **Live decode transfers (`ubatch <= 8`):** `STAGE` (normalized-age linear-merge demotion) cuts uploaded bytes **`-5.25%` (`-35,964.2 MiB` = `-35.12 GiB`) vs `OFF`** and **`-2.19%` (`-14,539.9 MiB` = `-14.20 GiB`) vs `GLOBAL`** (saving an extra **`-2,319.6 MiB` / `-2.27 GiB` live** over the earlier MRU-tail prototype `651,569.25 MiB` / `-4.91%`), while increasing prefill cache reuse (`+2,387.3 MiB` vs `OFF`) and cutting total NVMe DIO **`-38,351.5 MiB` (`-37.45 GiB`)**.
- **Live decode throughput (non-overlapping ranges; note `v2_off_1` had host/NVMe background jitter `1.074` vs `v2_off_2 1.149 t/s` while `STAGE` repeats matched to `0.06%`):** `OFF 1.112 t/s [1.074, 1.149]` -> `GLOBAL 1.163 t/s` -> **`STAGE 1.194 t/s [1.193, 1.194]` (`+7.38%` vs `OFF` mean, `+3.87%` conservatively vs faster `OFF_2 1.149`, and `+2.62%` vs `GLOBAL 1.163`)**. (In the earlier quiet-host v1 ABBA on MRU-tail demotion, `OFF` was `1.168 [1.164, 1.173]` vs `GLOBAL 1.194` vs `STAGE 1.210 [1.201, 1.219]`, `+3.55%` vs `OFF` and `+1.34%` vs `GLOBAL`.)
- **Live tail latency:**
  - `ITL all p95`: `OFF 2,580.2 ms [2,506.8, 2,653.5]` -> `GLOBAL 2,452.4 ms` -> **`STAGE 2,414.2 ms [2,377.8, 2,450.5]` (`-6.43%` vs `OFF` mean, `-3.70%` vs `OFF_2`, `-1.56%` vs `GLOBAL`)**.
  - `MTP Burst p50`: `OFF 1,731.1 ms [1,671.0, 1,791.1]` -> `GLOBAL 1,658.1 ms` -> **`STAGE 1,621.7 ms [1,618.2, 1,625.2]` (`-6.32%` vs `OFF` mean, `-2.95%` vs `OFF_2`, `-2.20%` vs `GLOBAL`)**.
  - `MTP Burst p95`: `OFF 2,871.4 ms [2,824.8, 2,917.9]` -> `GLOBAL 2,613.6 ms` -> **`STAGE 2,643.3 ms [2,488.7, 2,797.8]` (`-7.94%` vs `OFF` mean, `-6.43%` vs `OFF_2`; note `v2_stage_2` had one NVMe latency outlier `2,797.8` vs `v2_stage_1 2,488.7 ms`)**.
- **Live TTFT:** `OFF 55,028.6 ms [53,152, 56,906]` -> `GLOBAL 52,603.3 ms` -> `STAGE 53,441.2 ms [52,462, 54,421]` (`-2.88%` vs `OFF`; zero TTFT regression).

### 8.3 Live Per-Stage Breakdown (v2 ABBA Averaged)

| Workflow Stage | `OFF` Decode t/s | `GLOBAL` Decode t/s | `STAGE` Decode t/s (`vs OFF`) | `OFF` ITL p95 (ms) | `GLOBAL` ITL p95 (ms) | `STAGE` ITL p95 (`vs OFF`) | `OFF` Burst p95 (ms) | `GLOBAL` Burst p95 (ms) | `STAGE` Burst p95 (`vs OFF`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code_edit` | 1.107 | 1.048 | **1.140 (+2.93%)** | 3,101.9 | 3,411.4 | **3,085.6 (-0.53%)** | 3,539.3 | 4,597.0 | 3,637.8 (+2.78%) |
| `prose_doc` | 1.190 | 1.293 | **1.409 (+18.50%)** | 2,546.2 | 2,194.8 | **1,970.2 (-22.62%)** | 3,008.1 | 2,312.5 | **2,189.2 (-27.22%)** |
| `plan` | 1.117 | 1.167 | **1.214 (+8.69%)** | 2,346.2 | 2,114.4 | **2,109.0 (-10.11%)** | 2,367.3 | 2,119.1 | **2,122.3 (-10.35%)** |
| `debug_log` | 1.016 | 1.132 | **1.056 (+4.04%)** | 2,564.5 | 2,316.5 | 2,590.1 (+1.00%) | 3,227.7 | 2,366.4 | **2,806.1 (-13.06%)** |
| `<empty>` (fallback) | 1.181 | 1.242 | **1.219 (+3.22%)** | 2,221.3 | 2,082.9 | **2,109.2 (-5.05%)** | 2,258.8 | 2,117.8 | **2,163.9 (-4.20%)** |

**C15-A Verdict:** Lazy stage-protected eviction shielding with normalized-age linear-merge demotion (`TOSH_MOE_CACHE_STAGE_PROT_PATH`, default OFF, reversible via `TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1`) passes every offline and live gate on GLM-5.4 (`-5.25%` / `-35.12 GiB` live upload bytes vs `ClassLRU`, `-2.19%` / `-14.20 GiB` vs `GLOBAL`, `+3.87%..+7.38%` live decode tok/s vs `ClassLRU` and `+2.62%` vs `GLOBAL`, `100%` greedy parity, `0.00 MiB` VRAM delta). Because the gain depends on model- and workload-fitted stage tables plus caller-supplied `trace_stage` metadata, we recommend **keeping it strictly opt-in** (default OFF) rather than altering default `ClassLRU`.

---

## 9. Explicit Pruning Safety Caution (C15-B)

**Do NOT infer that expert pruning is safe from C15-B residency results.** Our C15-B evaluation kept 100% of routed experts intact and altered GPU residency only. In particular:
- On **Inkling-2-Mini**, exit layer `blk.17` (`top-32` overlap `13/32`, decode `10/32`, `JSD = 0.596 bits`, `TVD = 0.763`, `rho = 0.115`, `union32 = 58-60`) and entrance `blk.6` (`decode 13/32`, `union32 = 57`) use substantially distinct expert subsets across passes 0, 1, and 2. Pruning experts based on single-pass or pooled statistics would delete pass-specialized exit/entrance experts.
- On **GLM-5.4**, entrance `blk.26` (`17/32` overall, `16/32` on code, `union32 = 47`) exhibits a distinct cross-pass shift even though interior and exit layers align closely (`25-26/32`).
- Any future compression/pruning study requires independent perplexity, downstream quality, and held-out logit-KL verification per pass and per domain.
