# Bellows C13-A: Speculative Verification, Rollback, and Branch-Budget Costs on Vega II (gfx906)

**Date:** 2026-12-30
**Study ID:** C13-A (`Bellows C13-A - Measure verification and rollback costs`)
**Repository Base:** `malzzz/bellows` `main` @ `b506029` (no engine code modified for C13-A; all harnesses and raw artifacts under git-ignored `runs/c13a/`)
**Hardware:** Intel MacPro7,1 (Xeon W-3245, 16c, 176 GiB DDR4), 4x AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64). All GPU workloads strictly serialized on headless die `MTL3` (`IORegistryEntryID = 0x0000000100000caa`, `4294970538`) via `tools/bellows-gpu-run run --profile llama`, corroborated with `TOSH_LAB_REGISTRY=1`, cooled before each burst, zero AppleSMC guard trips in final datasets (`PDTR < 1120 W`, `TG0D <= 81.0 C < 82 C`, `vramFreeBytes >= 2.25 GiB`).
**Models:**
- **Primary:** `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf` (dense 64L hybrid: 48 GDN recurrent + 16 full attention; mixed quant: `308` large `Q5_K` projections, `65` `IQ4_XS` `ffn_gate`, `19` `Q6_K` `output`/`attn_v`, `Q4_K` only on `token_embd` and `96` tiny `5120x48` `ssm_alpha`/`ssm_beta`) + `Qwen3.8-27B-DFlash2.bf16.gguf` (`draft-dflash2`, `block_size = 8`, `K <= 7`, `top_k = 16`).
- **Secondary:** `Inkling-2-Mini-IQ4_NL.gguf` (looped 128E/8A MoE: 24 physical blocks, core `[6, 18)` x 3 passes, 48 logical slots: 40 SWA-1024 + 8 global + 48x4 shortconv) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`draft-dspark`, `block_size = 8`, `K <= 7`).

---

## 1. Executive Summary and C13-A Decision

1. **Primary Root-Cause Discovery (`Qwen3.8-27B` `Q5_K` `B = 6 -> 7` Kernel Cliff):**
   On single-die `gfx906`, target verification time on `Qwen3.8-27B Q4_K_P` (`d = 0`) rises smoothly from `36.8 ms` (`B = 1`) to `111.3 ms` (`B = 6`, `K = 5`), then **jumps by `+87.6 ms` (`+78.7%`) to `198.9 ms` at `B = 7` (`K = 6`)** and `206.4 ms` at `B = 8` (`K = 7`). GGUF inspection, `-lv 5` PSO diffs, and an isolated GPU 3 matmul micro-probe (`runs/c13a/probe_b6_b7_cliff`, `status = ok`, `503.7 W / 56.0 C`) prove the root cause is **`GGML_TYPE_Q5_K` at `bellows-llama/ggml/src/ggml-metal/ggml-metal-ops.cpp:7278`** (zero `mul_mv_ext_q4_K` pipelines ever load on this GGUF): for `ne01 >= 4096`, `Q5_K` switches from `nr0 = 4` (`r0_4_r1_6_w64`) at `B = 6` to **`nr0 = 8` (`r0_8_r1_7_w64`, `th_max = 512`, VGPR spill, vs `r0_4_r1_7_w64` `th_max = 768`)** at `B = 7..8`, contributing **`+79.89 ms` (`85.8%`)** of the `+93.16 ms` isolated matmul jump (`154.80 -> 247.96 ms`), plus **`+10.39 ms` (`11.2%`)** from `IQ4_XS` `ffn_gate` (`c3_w64` crossing `2 -> 3` passes) and `+2.88 ms` (`3.1%`) from `Q5_K < 4096` + `Q6_K`. Because default `draft-dflash2` uses `K = 7` (`B = 8`), **default DFlash2 lands on the wrong side of the cliff** and loses `-29.7%` to AR (`19.33` vs `27.49 t/s`, `0.703x`) across our 12 held-out prompts.
2. **Width Recommendation (`Qwen3.8-27B + DFlash2`):**
   - **Recommended chain width:** **`K = 3` (`B = 4`, 1 root + 3 drafts)** is the clear aggregate winner across all 4 tested depths (`100%` exact AR parity):
     - `d = 0` (`n = 12` held-out prompts): **`32.68 t/s [30.33, 35.15]`** (`30.60 ms/tok`, **`1.189x [1.102, 1.280]`** vs AR `27.49 t/s`, and **`1.691x`** vs default `K = 7` `19.33 t/s`), winning `coding` (`1.152x`), `math_reasoning` (`1.159x`), and `low_reuse_prose` (`1.174x`), while effectively tying `K = 4` on `code_edit` (`35.04` vs `35.22 t/s`, `1.279x` vs `1.285x`).
     - Deeper contexts (prompt subsets disclosed explicitly): `d = 4096` (`REP4`, `n = 4`): **`32.43 t/s`** (`1.221x` vs AR `26.57 t/s`; matched `d = 0` `REP4` is `33.77 t/s`); `d = 8192` (`n = 2`): **`33.63 t/s`** (`1.304x` vs AR `25.78 t/s`, elevated by `ho_prose_geology` rising to `L = 3.71` under an 8K prefix); `d = 16384` (`n = 1`, `ho_coding_spsc`): **`28.49 t/s`** (`1.167x` vs AR `24.42 t/s`, decreasing monotonically on `ho_coding_spsc` from `35.57 -> 32.97 -> 31.98 -> 28.49 t/s` across `d = 0..16384`).
   - **Crossover widths where speculation loses to AR:** `K = 1` (`B = 2`, `26.05 t/s`, `0.948x`) loses because `B = 1 -> 2` pays `+22.2 ms` target overhead plus `12.6 ms` draft for only `L = 1.89`; **`K >= 6` (`B >= 7`, `19.49` and `19.33 t/s`, `0.709x` and `0.703x`)** collapses across the `Q5_K` kernel cliff. `K in {2, 3, 4, 5}` beat AR; `K = 4, 5` lose to `K = 3` on mixed prompts.
   - **Tuning `p_min` / `backoff` cannot rescue `K = 7`:** Even `K = 7, p_min = 0.6` reaches only `27.18 t/s` (still slower than AR `27.52 t/s`), while `K = 5, p_min = 0.6` reaches `33.62 t/s` (matching fixed `K = 3, p_min = 0` at `33.83 t/s`).
3. **Width Recommendation (`Inkling-2-Mini + DSpark`):**
   - `Inkling-2-Mini` (`128E/8A` MoE `IQ4_NL`) has no `Q5_K` cliff; target latency grows smoothly with the active expert union (`18.2 -> 65.4 ms` from `B = 1 -> 8` at `d = 0`), plus a `BQ = 32` FlashAttention alignment drop at deep contexts (`B = 32` is `103.9 ms` faster than `B = 24` at `d = 16384`).
   - **Recommended chain width for mixed prompts:** **`K = 1..2` (`B = 2..3`)** across `d = 0..16384`. At `d = 0` (`n = 12`): `K = 1` (`56.55 t/s`, `+2.9%`) and `K = 2` (`56.52 t/s`, `+2.8%`) edge AR (`54.97 t/s`), crossing below AR at **`K = 4`** (`0.980x`) and falling to `44.24 t/s` (`0.805x`) at `K = 7`. Domain spread is severe: `code_edit` peaks at `K = 5..6` (`81.0-81.2 t/s`, `1.534x`), whereas `low_reuse_prose` loses at every `K >= 1` (`0.906x -> 0.533x`).
   - **Depth-sweep acceptance confound isolated:** Raw live `d >= 4096` sweeps (`REP4`, `n = 4`) showed `K = 3..4` rising to `65.82 / 66.60 t/s` (`+35.5%` @ 4K) and `K = 7` beating AR (`59.32 > 49.15 t/s`). A non-repetitive authentic-prose control at `d = 4096` (`--prefix-file docs/reports/C14_compact_gdn_replay.md`) reduced `K = 3` from `65.82 -> 62.26 t/s` (`acc 75.9% -> 69.7%`, isolating `+6.2 pts` repetitive-filler inflation), while both prefixes still shifted `ho_prose_geology` (`L: 2.12 -> 3.26` non-rep / `3.74` rep). Holding `d = 0` all-12 acceptance constant with measured `d = 4096 / 16384` target + synced draft costs proves **`K = 1..2` remains optimal at every depth (`+5%..+14%` vs AR)** and **`K = 5..7` still loses to AR at every depth (`0.83x-0.98x`)**; wider `K = 3..4` only wins when prompt context genuinely raises acceptance (`acc >= 65%`).
4. **Remaining Branch Overhead Budget for C13-C (`Astra` / DFlash2 Trees on `Qwen3.8-27B`):**
   Using the C13-A decision law (`T_round < 1000 * L / R`), synced matched-width draft costs (`K = min(B-1, 7)`), and renewal-consistent held-out live rollouts (`live_rollout_64`, eliminating the length-biased uniform dense-128 overestimation):
   - **Realistic fixed-budget best-first trees (`bf_L`) vs tuned `K = 3` (`32.68 t/s`) on unmodified `bellows-llama`:** ONLY **`B = 4` (`bf_L = 3.25` vs greedy `3.19`)** leaves a tiny positive budget (**`+1.7..+2.0 ms`** across `d = 0..16384`, likely absorbed by tree mask / sibling isolation overhead). **`B = 5` (`bf_L = 3.71`, `-3.2..-5.5 ms`)** and **`B = 6` (`bf_L = 4.05`, `-8.8..-14.3 ms`)** are ALREADY NEGATIVE vs tuned `K = 3` at `0 ms` overhead!
   - **Unconstrained `16^K`-path top-16 hindsight oracle (`orc_L`, upper bound across ALL `16^K` paths, NOT achievable in `B - 1` nodes):** `B = 4..6` leaves `+19.6..+30.2 ms` vs `K = 3` (`+41.7..+65.7 ms` vs AR). **`B = 8` (`orc_L = 6.34` on live-64)** is NEGATIVE vs `K = 3` even at the hindsight oracle (`-31.5..-37.3 ms`) and `-0.7 ms` vs AR at `d = 0`.
   - **`B >= 10` (`B = 10, 12, 16, 20, 24, 32`) is mathematically dead even against AR under the unconstrained top-16 oracle** (`-14.7 ms` to `-136.9 ms` at `d = 0`; `-8.2 ms` to `-341.8 ms` at `d = 4K..16K`) unless the `Q5_K` `nr0 = 4 -> 8` cliff is fixed first (and `B >= 16` requires `L > 9.5..14.6`, exceeding DFlash2's 8-token block horizon).
5. **Rollback Parity and Exported Handoff Artifacts:**
   - Fresh-prefix rollback equivalence passed `14/14` `(B, acc)` cells up to `B = 32` (`n_rs_seq = 31`), checkpoint fallback (`PARTIAL_ONLY`), and EOS handling under `MTL_DEBUG_LAYER=1` (`0` Metal warnings) on both models.
   - Validated v1 DFlash2 lattice + independent AR reference exported to `runs/c13a/dflash2_lattice_v1/` (`18/18` live AR parity, `503/503` greedy walk exact, `2,036` dense anchors, `473/474` dense-vs-live chain match, SHA-256 manifest) alongside canonical synced cost tables `runs/c13a/matched_costs_v1.{json,csv}`.

---

## 2. Historical Greedy Control Reproduction (`llama-server` ABBA)

Historical reference (`6824750:bellows-llama/README.md#L201`): `Qwen3.8-27B Q4_K_P` AR `25.84 t/s` -> `DFlash2 BF16` `33.72 t/s` (`84.9%` acc) on a high-reuse prompt. We remeasured `llama-server` (`-ngl 99 -fa 1 -c 4096 -np 1`, `temp=0`, `n_predict=128`, cooled ABBA `ar_1 -> spec_1 -> spec_2 -> ar_2`) across 4 representative held-out prompts (`ho_coding_spsc`, `ho_edit_config`, `ho_math_comb`, `ho_prose_geology`) for both models (`runs/c13a/server_control/abba_summary.json`):

| Model + Drafter (`K=7, B=8, p_min=0`) | AR (t/s) | AR drift | Spec `K=7` (t/s) | Spec drift | Speedup | Acc | Exact AR parity | `ho_edit_config` (high-reuse) | `ho_prose_geology` (low-reuse) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `Qwen3.8-27B Q4_K_P` + `DFlash2 BF16` | `27.39` | `0.05%` | `18.44` | `0.02%` | `0.673x` | `46.1%` | `4/4` (`100%`) | `33.85 t/s` (`1.253x`, `100.0%` acc) | `14.10 t/s` (`0.518x`, `31.6%` acc) |
| `Inkling-2-Mini IQ4_NL` + `DSpark Q8_0` | `54.11` | `0.04%` | `45.31` | `0.32%` | `0.837x` | `35.1%` | `3/4` (`75%`)* | `92.33 t/s` (`1.810x`, `95.7%` acc) | `34.31 t/s` (`0.629x`, `18.8%` acc) |

*Note on `Inkling-2-Mini` `ho_math_comb`: `spec_1` and `spec_2` were bit-identical to each other (`sha16 = 75e29392ec210b2b`) and differed from `ar_1 == ar_2` (`3323e8c651f4832f`) due to deterministic `B = 8` vs `B = 1` batched-MoE floating-point tie-breaks (`Qwen3.8-27B` dense matched `4/4` verbatim). On `ho_edit_config` (`100%` acc, `L = 7.94`), `Qwen3.8-27B` reproduced `33.85 t/s` (matching historical `33.72 t/s`), demonstrating that the historical win relied on `~85-100%` acceptance masking the `B = 6 -> 7` kernel cliff.*

---

## 3. Fresh-Prefix Rollback, Recurrent State, Checkpoint Fallback, and EOS Verification

Executed via `runs/c13a/c13a_harness --mode verify` under `MTL_DEBUG_LAYER=1` (`0` Metal validation warnings on both models; `runs/c13a/verify_qwen38.json`, `runs/c13a/verify_inkling.json`):

| Check (`MTL_DEBUG_LAYER=1`) | `Qwen3.8-27B Q4_K_P` (48 GDN layers) | `Inkling-2-Mini IQ4_NL` (48x4 shortconv layers) |
|---|---|---|
| 14 `(B, acc)` cells (`B in {2,4,8,16,32}`, `n_rs_seq=31`) | **14/14 PASS** | **14/14 PASS** |
| Post-rollback logit KL vs fresh `B=1` prefix | `5.26e-12 .. 7.02e-7` | `7.23e-12 .. 5.74e-4` |
| Post-rollback `top1_match` & 4-token follow-up exact | `14/14` (`100%`) | `14/14` (`100%`) |
| Recurrent state relative L2 (`R_rel` / `S_rel`) | `S_rel`: `8.02e-6..2.79e-5` (`B<=8`), `1.05e-4..4.12e-4` (`B=16..32`) | `R_rel`: `8.83e-5..4.19e-2`, `S_rel`: `9.74e-5..6.30e-2` (batched MoE routing) |
| `PARTIAL_ONLY` checkpoint fallback (`n_rs=7, B=16, acc=5`) | **PASS** (`176.77 MiB`, `KL = 1.354e-9`, `top1=1`) | **PASS** (`16.78 MiB`, `KL = 3.303e-8`, `top1=1`) |
| EOS rollback test (`B = 8` trailing corrupt slots) | **PASS** (`fresh_len=2, hit_eos=1, stopped=1, rm=1, pos_max=22`) | **PASS** (`exact_match=1, rm=1, pos_max=35`; `hit_eos=0`*) |

*Caveat on Inkling EOS: `Inkling-2-Mini-IQ4_NL.gguf` logs `special_eos_id is not in special_eog_ids` at load, so the short-EOS prompt did not emit an EOG token within 32 tokens; exact prefix match and `seq_rm` state repair still passed cleanly.*

---

## 4. Synthetic 1-32 Target Row Sweep, Cliff Isolation, Switching, and Fallback Costs

Full machine-readable tables are archived in `runs/c13a/matched_costs_v1.json` and `runs/c13a/matched_costs_v1.csv` (`rep2` median drift: `0.089%` at `d=0` and `0.059%` at `d=4096` on Qwen3.8; `0.180%` and `0.132%` on Inkling).

### 4.1 Fixed-Prefix Prefill Cost (Synchronous `n_ubatch = 512`)

| Depth (`P`) | `Qwen3.8-27B` prefill ms (tok/s) | `Inkling-2-Mini` prefill ms (tok/s) |
|---:|---:|---:|
| `d = 0` (`P=74/80`) | `580.3 ms` (`127.5 t/s`) | `318.2 ms` (`251.4 t/s`) |
| `d = 2048` | `8,883.3 ms` (`230.5 t/s`) | `3,581.7 ms` (`571.8 t/s`) |
| `d = 4096` | `18,169.8 ms` (`225.4 t/s`) | `7,448.1 ms` (`549.9 t/s`) |
| `d = 8192` | `38,258.4 ms` (`214.1 t/s`) | `16,581.8 ms` (`494.0 t/s`) |
| `d = 16384` | `84,371.3 ms` (`194.2 t/s`) | `40,183.7 ms` (`407.7 t/s`) |

### 4.2 Target Verification + Sample + Rollback Sweep (`total_target_ms` median: `acc=0 / acc=max`, `n_rs_seq = 31`)

**`Qwen3.8-27B Q4_K_P` (ms per round):**

| Depth | `B=1` | `B=2` | `B=3` | `B=4` | `B=5` | `B=6` | `B=7` (cliff!) | `B=8` | `B=10` | `B=12` | `B=16` | `B=20` | `B=24` | `B=32` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `36.8` | `59.0/59.3` | `68.4/68.8` | `82.2/83.1` | `100.4/101.4` | `111.3/112.7` | **`198.9/200.6`** | `206.4/208.3` | `219.7/222.2` | `232.1/235.0` | `316.4/321.4` | `317.7/324.3` | `323.0/330.4` | `334.2/344.5` |
| `2048` | `37.7` | `59.7/60.0` | `69.8/70.3` | `83.5/84.2` | `101.7/102.8` | `113.5/114.7` | `201.8/203.4` | `208.6/210.4` | `222.5/225.0` | `236.3/239.9` | `339.3/343.9` | `347.8/354.3` | `352.7/360.6` | `353.0/362.7` |
| `4096` | `38.2` | `60.6/60.8` | `71.2/71.6` | `85.0/85.7` | `103.3/104.5` | `116.4/117.6` | `205.2/206.7` | `211.2/212.8` | `225.9/228.2` | `242.1/245.2` | `362.5/366.9` | `379.2/386.0` | `384.5/392.1` | `372.4/382.5` |
| `8192` | `39.3` | `62.1/62.4` | `74.8/75.2` | `88.6/89.4` | `106.5/107.6` | `121.7/123.0` | `211.7/213.3` | `216.3/218.2` | `232.5/234.6` | `253.1/256.2` | `409.0/414.0` | `442.0/448.4` | `447.5/455.0` | `411.1/420.4` |
| `16384` | `41.6` | `65.4/65.7` | `81.6/82.0` | `95.7/96.3` | `113.1/114.3` | `133.1/134.7` | `225.0/226.7` | `226.9/228.6` | `245.0/247.6` | `275.4/278.5` | `502.7/507.0` | `567.9/574.3` | `573.0/581.1` | **`489.1/498.2`** |

**`Inkling-2-Mini IQ4_NL` (ms per round):**

| Depth | `B=1` | `B=2` | `B=3` | `B=4` | `B=5` | `B=6` | `B=7` | `B=8` | `B=10` | `B=12` | `B=16` | `B=20` | `B=24` | `B=32` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `18.2` | `26.4/26.6` | `35.2/34.6` | `41.1/39.8` | `47.2/46.0` | `52.7/51.3` | `56.8/56.2` | `65.4/64.9` | `77.9/78.4` | `85.9/87.1` | `105.0/109.6` | `115.6/122.6` | `132.5/142.0` | `130.5/143.4` |
| `2048` | `20.0` | `27.0/27.0` | `36.5/35.5` | `42.1/40.7` | `48.4/47.3` | `54.3/53.3` | `58.3/60.3` | `67.0/67.1` | `80.7/80.4` | `96.1/96.0` | `150.3/152.8` | `174.3/177.3` | `192.2/196.8` | `158.6/166.6` |
| `4096` | `20.4` | `27.2/27.4` | `37.1/36.3` | `43.0/41.5` | `49.1/48.0` | `55.7/54.4` | `59.9/61.2` | `68.6/68.3` | `82.2/81.7` | `98.2/97.5` | `164.2/166.3` | `192.3/194.7` | `210.2/214.2` | `167.0/174.3` |
| `8192` | `20.8` | `28.0/28.0` | `38.5/37.4` | `44.1/42.5` | `50.3/49.1` | `57.6/56.6` | `62.0/63.1` | `70.4/70.2` | `84.6/84.4` | `101.3/101.2` | `190.6/192.8` | `226.8/229.7` | `245.1/249.5` | `182.8/190.3` |
| `16384` | `22.0` | `29.2/29.4` | `41.5/40.7` | `47.3/45.4` | `53.7/51.9` | `62.2/60.6` | `66.7/65.1` | `75.5/74.5` | `90.8/91.0` | `108.8/109.1` | `243.7/246.4` | `296.1/299.2` | `314.8/319.8` | **`210.9/217.0`** |

**Key structural takeaways from the sweep:**
- **Rejection-position dependence is tiny:** on `Qwen3.8-27B` `B = 8`, `acc = 0 -> 7` adds only `+1.9 ms` (`+0.66 ms` GDN replay + `+1.25 ms` CPU argmax + `0.008 ms` `seq_rm`). Even at `B = 32`, `acc = 0 -> 31` adds only `+9..+10 ms` (`~2.5%`).
- **Second step at `B = 12 -> 16` (`+84 ms` at `d = 0`, `+227 ms` at `d = 16384`):** `Q5_K`/`IQ4_XS` cross from `mul_mv_ext_w64` into matrix-matrix tiling (`B >= 16`), and at `d >= 4096`, `B = 16..24` under-fills `BQ = 32` FlashAttention tiles, making **`B = 32` faster than `B = 24` by `-83.9 ms` on Qwen3.8 and `-103.9 ms` on Inkling at `d = 16384`**.

### 4.3 Empirical Isolation of the `Qwen3.8-27B` `B = 6 -> 7` Cliff (`runs/c13a/probe_b6_b7_cliff`)

Standalone GPU 3 matmul micro-probe (`status = ok`, `503.7 W / 56.0 C`, `ggml_metal` real dispatch across every tensor type and shape in `Qwen3.8-27B-Q4_K_P.gguf`, plus `Q4_K` and `Q5_K ne01 < 4096` controls):

| Tensor / Quant | Shape (`ne00 x ne01`) | Count | `B=6` (ms) | `B=7` (ms) | `B=8` (ms) | `d(6->7)` / call | Model `d(6->7)` | Dispatch change at `B = 6 -> 7` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Q5_K` `ffn_down`** | `17408 x 5120` | `64` | `0.478` | `0.929` | `0.952` | `+0.451` | **`+28.88 ms`** | `r0_4_r1_6` -> `r0_8_r1_7` (`nr0 = 4 -> 8`, `:7278`) |
| **`Q5_K` `ffn_up`** | `5120 x 17408` | `64` | `0.461` | `0.762` | `0.784` | `+0.300` | **`+19.21 ms`** | `r0_4_r1_6` -> `r0_8_r1_7` (`nr0 = 4 -> 8`, `:7278`) |
| **`Q5_K` `ssm_out`** | `6144 x 5120` | `64` | `0.246` | `0.432` | `0.429` | `+0.186` | **`+11.90 ms`** | `r0_4_r1_6` -> `r0_8_r1_7` (`nr0 = 4 -> 8`, `:7278`) |
| **`Q5_K` `attn_qkv`** | `5120 x 10240` | `48` | `0.332` | `0.526` | `0.544` | `+0.195` | **`+9.35 ms`** | `r0_4_r1_6` -> `r0_8_r1_7` (`nr0 = 4 -> 8`, `:7278`) |
| **`Q5_K` `attn_gate`** | `5120 x 6144` | `48` | `0.246` | `0.404` | `0.404` | `+0.157` | **`+7.56 ms`** | `r0_4_r1_6` -> `r0_8_r1_7` (`nr0 = 4 -> 8`, `:7278`) |
| **`Q5_K` `attn_q`** | `5120 x 12288` | `16` | `0.363` | `0.549` | `0.563` | `+0.187` | **`+2.99 ms`** | `r0_4_r1_6` -> `r0_8_r1_7` (`nr0 = 4 -> 8`, `:7278`) |
| `IQ4_XS` `ffn_gate` | `5120 x 17408` | `64` | `0.559` | `0.722` | `0.733` | `+0.162` | `+10.39 ms` | `c3_w64` (`ceil(B/3)`: `2 -> 3` passes) |
| `Q5_K` `attn_k` + `Q6_K` `output`/`attn_v` | `5120 x {1K, 248K}` | `33` | - | - | - | - | `+2.88 ms` | `r0_4` (`<4096`) / `Q6_K` `r0_8` (smooth) |
| **Control:** `Q5_K` (`ne01 < 4096`) | `5120 x 3072` | `0` | `0.185` | `0.225` | `0.271` | `+0.039` | `-` | Stays `r0_4` (`th_max = 768` at `B=7`, smooth) |
| **Control:** `Q4_K` (`nr0 = 8 -> 4`) | `5120 x 17408` | `0` | `0.586` | `0.569` | `0.693` | **`-0.017`** | `-` | `r0_8_r1_6` -> `r0_4_r1_7` (actually *faster*!) |

**Total isolated matmul estimate:** `B = 6` `154.80 ms` -> `B = 7` `247.96 ms` (**`+93.16 ms`**: `Q5_K` `nr0 = 4 -> 8` **`+79.89 ms` (`85.8%`)**, `IQ4_XS` `c3` `+10.39 ms` (`11.2%`), other `+2.88 ms` (`3.1%`)). Fixing `ggml-metal-ops.cpp:7278` to keep `Q5_K` on `nr0 = 4` for `r1ptg = 7..8` (where `r0_4_r1_7_w64` compiles at `th_max = 768` vs `512` for `r0_8_r1_7_w64`) is therefore the primary single-kernel lever to reopen `K = 6..7` and `B = 8` trees on `Qwen3.8-27B`.

### 4.4 Switching Costs, Synced Checkpoint Fallback, Synced Draft Costs, and Unsupported Cells

- **AR (`B = 1`) switching overhead (synced, `status = ok`):**
  - `Qwen3.8-27B`: enabling `n_rs_seq = 0 -> 7` adds `+0.57 ms/tok` at `d = 0` (`36.07 -> 36.64 ms`), `+0.66 ms/tok` at `d = 4096` (`37.36 -> 38.02 ms`), `+0.77 ms/tok` at `d = 8192` (`38.54 -> 39.31 ms`). Extending `n_rs_seq = 7 -> 31` adds `<= 0.03 ms/tok`. Attaching device feature extraction (`embeddings_layer_inp_dev`) adds `+0.06..+0.18 ms/tok` (`<= 0.5%`).
  - `Inkling-2-Mini`: `n_rs_seq = 0 -> 7` adds `+0.25..+0.31 ms/tok` (`17.74 -> 18.05 ms` @ `d = 0`, `19.99 -> 20.23 ms` @ `d = 4K`, `22.43 -> 22.74 ms` @ `d = 16K`); `7 -> 31` adds `<= 0.07 ms/tok`; device feature extraction adds `+0.03..+0.17 ms/tok`.
- **`PARTIAL_ONLY` checkpoint fallback (`n_rs_seq = 7`, `d = 4096`, synced `llama_synchronize` after verify and replay):**
  - `Qwen3.8-27B` (`176.77 MiB`): `save 142.0-144.6 ms` + `verify 368.8 ms (B=16) / 378.5-378.8 ms (B=32)` + `restore+rm 129.1-130.9 ms` + `replay 45.0..356.1 ms` -> **`685.2 .. 1,006.8 ms/round`** (prohibitively slow; any `B > 8` verification MUST raise `n_rs_seq >= B - 1`).
  - `Inkling-2-Mini` (`163.67 MiB` incl. SWA): `save 130.4-131.5 ms` + `verify 176.0-176.2 ms (B=16) / 182.1-182.3 ms (B=32)` + `restore+rm 116.1-119.0 ms` + `replay 28.6..171.7 ms` -> **`451.3 .. 604.5 ms/round`**.
- **Standalone synced draft costs (`draft_decode + draft_rm + draft_inject`, median ms, zero M-RoPE errors):**
  - `DFlash2 BF16` (`Qwen3.8-27B`, `d = 0 / 4096 / 8192`): `K=1: 12.51/13.03/12.94`, `K=2: 14.09/14.84/14.90`, `K=3: 14.67/15.30/15.17`, `K=4: 17.63/18.52/18.67`, `K=5: 20.15/20.88/21.20`, `K=6: 21.20/22.27/22.22`, `K=7: 22.97/23.87/24.31 ms` (matching live `d = 0` `dft + inj = 12.65..22.75 ms` within `0.02-0.22 ms`).
  - `DSpark Q8_0` (`Inkling-2-Mini`, `d = 0 / 4096 / 16384`): `K=1: 3.67/4.06/4.26`, `K=2: 4.33/4.75/5.13`, `K=3: 4.91/5.38/5.89`, `K=4: 5.71/6.06/6.70`, `K=5: 6.65/7.28/7.94`, `K=6: 7.57/8.11/9.03`, `K=7: 9.15/9.72/10.87 ms`.
- **Unsupported cells (explicitly excluded from live runs):**
  1. `K >= 8` (`B >= 9`) live chains on both `DFlash2` and `DSpark` (`block_size = 8`).
  2. Non-chain tree verification topologies at any `B >= 3` (`llama_memory_recurrent` stores a 1D linear sequence rollback ring with no sibling branch isolation; deferred to C13-D).
  3. `B >= 9` rollback under default `n_rs_seq = 7` (requires `n_rs_seq >= B - 1` or prohibitive `451-1,007 ms` checkpoint fallback).

---

## 5. Live Held-Out Phase Breakdown, Uncertainty, Tuning, and Depth Scaling

### 5.1 `d = 0` Live Held-Out Sweep (All 12 Held-Out Prompts, Paired Bootstrap 95% CIs)

**`Qwen3.8-27B Q4_K_P` + `DFlash2 BF16` (`n_predict = 64`, `p_min = 0`, ABBA drift `0.003%-0.031%`):**

| `K` (`B`) | Eff tok/s (95% CI) | ms/tok | Speedup vs AR (95% CI) | `E[L]` | Acc | Round (ms) | `dft` | `inj` | `tgt` | `smpl` | `rm` | AR parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `K=0` (`B=1`) | `27.49 [27.45, 27.52]` | `36.37` | `1.000x` | `1.00` | `0.0%` | `36.37` | `0.00` | `0.00` | `36.19` | `0.19` | `0.00` | `12/12` |
| `K=1` (`B=2`) | `26.05 [25.42, 26.59]` | `38.38` | `0.948x [0.924, 0.968]` | `1.89` | `89.4%` | `72.36` | `11.45` | `1.20` | `59.33` | `0.37` | `0.01` | `12/12` |
| `K=2` (`B=3`) | `31.21 [29.76, 32.65]` | `32.04` | `1.135x [1.082, 1.188]` | `2.61` | `81.8%` | `83.52` | `12.96` | `1.28` | `68.74` | `0.52` | `0.01` | `12/12` |
| **`K=3` (`B=4`)** | **`32.68 [30.33, 35.15]`** | **`30.60`** | **`1.189x [1.102, 1.280]`** | **`3.18`** | **`74.4%`** | **`97.20`** | `13.26` | `1.38` | `81.90` | `0.64` | `0.01` | **`12/12`** |
| `K=4` (`B=5`) | `30.78 [27.48, 34.55]` | `32.49` | `1.120x [0.999, 1.258]` | `3.62` | `67.4%` | `117.51` | `16.08` | `1.48` | `99.19` | `0.75` | `0.01` | `12/12` |
| `K=5` (`B=6`) | `29.71 [26.47, 33.78]` | `33.65` | `1.081x [0.962, 1.230]` | `3.86` | `59.2%` | `129.81` | `17.85` | `1.59` | `109.63` | `0.72` | `0.02` | `12/12` |
| `K=6` (`B=7`) | `19.49 [17.09, 22.60]` | `51.31` | `0.709x [0.621, 0.823]` | `4.18` | `54.9%` | `214.30` | `19.32` | `1.70` | `192.47` | `0.79` | `0.02` | `12/12` |
| `K=7` (`B=8`) | `19.33 [16.90, 22.52]` | `51.73` | `0.703x [0.614, 0.820]` | `4.32` | `49.6%` | `223.47` | `20.92` | `1.83` | `199.89` | `0.81` | `0.02` | `12/12` |

**`Inkling-2-Mini IQ4_NL` + `DSpark Q8_0` (`n_predict = 128`, `p_min = 0`, ABBA drift `0.035%-0.246%`):**

| `K` (`B`) | Eff tok/s (95% CI) | ms/tok | Speedup vs AR (95% CI) | `E[L]` | Acc | Round (ms) | AR parity* |
|---|---:|---:|---:|---:|---:|---:|---|
| `K=0` (`B=1`) | `54.97 [54.22, 55.64]` | `18.19` | `1.000x` | `1.00` | `0.0%` | `18.19` | `12/12` |
| **`K=1` (`B=2`)** | **`56.55 [53.92, 59.33]`** | **`17.68`** | **`1.029x [0.973, 1.091]`** | `1.74` | `74.5%` | `30.76` | `11/12` |
| `K=2` (`B=3`) | `56.52 [51.94, 61.51]` | `17.69` | `1.028x [0.938, 1.128]` | `2.28` | `64.4%` | `40.31` | `8/12` |
| `K=3` (`B=4`) | `55.75 [49.78, 63.06]` | `17.94` | `1.014x [0.899, 1.158]` | `2.57` | `53.0%` | `46.02` | `8/12` |
| `K=4` (`B=5`) | `53.87 [46.61, 63.10]` | `18.56` | `0.980x [0.842, 1.158]` | `2.85` | `47.1%` | `52.98` | `11/12` |
| `K=5` (`B=6`) | `51.96 [44.06, 62.58]` | `19.24` | `0.945x [0.796, 1.149]` | `3.05` | `41.9%` | `58.66` | `11/12` |
| `K=6` (`B=7`) | `48.93 [40.62, 60.73]` | `20.44` | `0.890x [0.734, 1.114]` | `3.12` | `36.3%` | `63.70` | `9/12` |
| `K=7` (`B=8`) | `44.24 [36.66, 55.03]` | `22.61` | `0.805x [0.662, 1.011]` | `3.24` | `33.1%` | `73.30` | `10/12` |

*\*Inkling `sha16` mismatches vs `K = 0` arise from deterministic batched-MoE FP tie-breaks across batch widths `B >= 2`.*

### 5.2 Per-Domain `d = 0` Speedup vs AR & Deeper Context Controls (`d = 4096, 8192, 16384`)

- **`Qwen3.8-27B` by domain (`d = 0`, `n = 12`):** `K = 3` clearly wins `coding` (`31.68` vs `27.51 t/s`, `1.152x`), `math_reasoning` (`31.91` vs `27.53`, `1.159x`), and `low_reuse_prose` (`32.30` vs `27.53`, `1.174x`), while `K = 4` edges `K = 3` by `+0.5%` on `code_edit` (`35.22` vs `35.04 t/s`, `1.285x` vs `1.279x`); `K = 7` loses all four (`0.860x`, `0.658x`, `0.699x`, `0.635x`).
- **`Inkling-2-Mini` by domain (`d = 0`, `n = 12`):** `code_edit` peaks at `K = 5..6` (`80.98-81.23 t/s`, `1.534x`); `math_reasoning` (`1.064x`) and `coding` (`1.038x`) peak at `K = 2`; `low_reuse_prose` loses at every width (`K = 1: 0.906x` down to `K = 7: 0.533x`).
- **Deeper contexts - `Qwen3.8-27B` (100% AR parity at every depth; prompt subsets explicitly tracked):**
  - `d = 0` (`REP4`, `n = 4`): `AR 27.47`, **`K=3: 33.77`** (`L=3.32`), `K=7: 20.69 t/s`.
  - `d = 4096` (`REP4`, `n = 4`): `AR 26.57`, **`K=3: 32.43`** (`L=3.23`), `K=5: 30.06`, `K=7: 20.01 t/s`.
  - `d = 8192` (`n = 2`: `ho_coding_spsc` + `ho_prose_geology`): `AR 25.78`, **`K=3: 33.63`** (`L=3.50`, elevated by `ho_prose_geology` rising to `L=3.71`), `K=5: 31.75`, `K=7: 23.15 t/s`.
  - `d = 16384` (`n = 1`: `ho_coding_spsc`): `AR 24.42`, **`K=3: 28.49`** (`L=3.15`), `K=5: 27.32`, `K=7: 20.10 t/s` (on `ho_coding_spsc` alone, `K=3` scales monotonically: `35.57 -> 32.97 -> 31.98 -> 28.49 t/s`).
- **Deeper contexts - `Inkling-2-Mini` (isolating prefix-conditioning vs hardware depth scaling):**
  - Raw repetitive-filler `REP4` (`n = 4`): `d = 0` `REP4` (`AR 54.68`, `K=1: 57.67`, `K=3: 56.96 [L=2.63, acc=55.3%]`, `K=7: 48.09`) jumped at `d = 4096` (`AR 49.15`, `K=3: 65.82 [L=3.22, acc=75.9%]`, `K=4: 66.60`, `K=7: 59.32`), `d = 8192` (`AR 47.50`, `K=3: 64.80`, `K=7: 60.39`), and `d = 16384` (`AR 44.13`, `K=3: 54.94`, `K=7: 47.88`).
  - **Non-repetitive authentic-prose control at `d = 4096` (`--prefix-file docs/reports/C14_compact_gdn_replay.md`, `REP4`, `n = 4`, `runs/c13a/clean_timing/inkling_live/d4096_nonrep_control.json`):** `AR 49.19`, `K=1: 58.15`, `K=2: 58.81`, `K=3: 62.26 (L=3.08, acc=69.7%)`, `K=4: 62.97 (L=3.55, acc=64.8%)`, `K=7: 55.88 (L=4.50, acc=51.0%)`. Replacing repetitive `FILLER_TEXT` removed `+6.2 pts` of artificial acceptance (`65.82 -> 62.26 t/s`), while prepending unrelated technical prose still shifted `ho_prose_geology` (`L: 2.12 -> 3.26` non-rep / `3.74` rep; `ho_coding_spsc` moved only `2.44 -> 2.54` non-rep).
  - **Unconfounded fixed-acceptance hardware projection (holding `d = 0` all-12 `E[L]` fixed at measured `d = 4096 / 16384` target + synced draft costs):**
    - `d = 0`: `AR 55.00`, **`K=1: 57.92 (1.05x)`**, `K=2: 57.62 (1.05x)`, `K=3: 55.80 (1.01x)`, `K=4: 53.98 (0.98x)`, `K=7: 43.52 (0.79x)`.
    - `d = 4096`: `AR 49.10`, **`K=1: 55.61 (1.13x)`**, `K=2: 54.39 (1.11x)`, `K=3: 52.98 (1.08x)`, `K=4: 51.78 (1.05x)`, `K=5: 48.36 (0.98x)`, `K=7: 41.42 (0.84x)`.
    - `d = 16384`: `AR 45.46`, **`K=1: 51.97 (1.14x)`**, `K=2: 48.82 (1.07x)`, `K=3: 48.21 (1.06x)`, `K=4: 47.24 (1.04x)`, `K=5: 43.43 (0.96x)`, `K=7: 37.56 (0.83x)`.

---

## 6. Exported v1 DFlash2 Lattice and Remaining Branch Overhead Budget for C13-C (`Astra`)

### 6.1 Validated v1 Lattice Export (`runs/c13a/dflash2_lattice_v1/`)

Collected in a strictly separate diagnostic pass (`peak 74.0 C / 541.9 W`, `0` guard trips, SHA-256 checksums in `manifest.json`):
- `ar_reference.jsonl` (`102 KB`): independent `B = 1` AR continuations (`18` prompts: `4 dev`, `12 held_out`, `2 eos`, `n_predict = 128`).
- `dflash2_live_chains.jsonl` (`234 KB`) + `dflash2_live_lattices.bin` (`3.73 MB`): `503` live rounds (`18/18` exact AR parity, `503/503` exact greedy walk reproduction, `503/503` AR-aligned anchors).
- `dflash2_dense_index.jsonl` (`688 KB`) + `dflash2_dense_lattices.bin` (`15.51 MB`): `2,036` dense per-position lattices (`1,524` held-out anchors), `473/474` (`99.79%`) exact greedy chain agreement with `B = 8` live lattices (`1` mismatch at `ho_math_linalg:83` draft pos 5 from `B = 1` vs `B = 8` FP feature drift; median `max_sc_diff = 0.00774`, p90 `0.0141`, max `0.5535` at `ho_coding_spsc:68`).
- **Renewal-process vs uniform dense-anchor bias (`n = 12` held-out prompts):** Uniformly averaging all dense positions overweights high-acceptance spans (`B = 8`: greedy `4.893`, best-first `5.090`, top-16 oracle `6.769`). Simulating actual speculative renewal rollouts on the same held-out traces gives strictly lower, physically consistent `E[L]` (`live_rollout_64` / `live_rollout_128`):
  - `B = 4` (`K = 3`): greedy `3.192 / 3.044`, **fixed-budget best-first tree `3.251 / 3.095`**, unconstrained `16^3` top-16 oracle `3.835 / 3.820`.
  - `B = 5` (`K = 4`): greedy `3.660 / 3.475`, **fixed-budget best-first tree `3.714 / 3.542`**, unconstrained `16^4` top-16 oracle `4.602 / 4.596`.
  - `B = 6` (`K = 5`): greedy `3.943 / 3.714`, **fixed-budget best-first tree `4.053 / 3.847`**, unconstrained `16^5` top-16 oracle `5.326 / 5.239`.
  - `B = 8` (`K = 7`): greedy `4.371 / 4.008`, **fixed-budget best-first tree `4.608 / 4.337`**, unconstrained `16^7` top-16 oracle `6.339 / 6.283`.
  - `B = 10` (`K = 7`): **best-first `4.873 / 4.581`**; `B = 12` (`K = 7`): **best-first `5.039 / 4.737`**.

### 6.2 Remaining Branch Overhead Budget (`1000 * L / R - T_base_round`, ms)

At reference rate `R` tok/s, any verification tree committing `L` tokens must finish in `< 1000 * L / R` ms (`T_base_round = T_target_verify(B, d) + T_dflash2_draft(K = min(B-1, 7), d)` using synced draft costs and `0 ms` tree mask / sibling isolation overhead). We report BOTH the **realistic fixed-budget best-first tree (`bf_L`, `B - 1` draft nodes)** AND the **unconstrained `16^K`-path top-16 hindsight oracle (`orc_L`, upper bound across all `16^K` paths)** on renewal-consistent `live_rollout_64`:

| `B` (`K_dft`) | `d=0` base (ms) | `req_L` (AR / `K=3`) | `bf_L` (live-64) | **Best-first budget vs `K=3` (`d=0 / 4K / 16K`)** | `orc_L` (`16^K` ceiling) | **Oracle budget vs AR (`d=0`)** | **Oracle budget vs `K=3` (`d=0 / 4K / 16K`)** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B = 4` (`K=3`)** | `97.8` | `2.69 / 3.20` | **`3.25`** | **`+1.7 / +1.9 / +2.0 ms`** | `3.83` | `+41.7 ms` | `+19.6 / +20.3 / +22.4 ms` |
| `B = 5` (`K=4`) | `119.1` | `3.27 / 3.89` | `3.71` | **`-5.4 / -5.5 / -3.2 ms`** | `4.60` | `+48.3 ms` | `+21.8 / +22.6 / +27.8 ms` |
| `B = 6` (`K=5`) | `132.8` | `3.65 / 4.34` | `4.05` | **`-8.8 / -10.2 / -14.3 ms`** | `5.33` | `+60.9 ms` | `+30.1 / +30.1 / +30.1 ms` |
| `B = 8` (`K=7`) | `231.3` | `6.36 / 7.56` | `4.61` | **`-90.3 / -90.8 / -91.9 ms`** | `6.34` | **`-0.7 ms`** | **`-37.3 / -36.0 / -31.5 ms`** |
| `B = 10` (`K=7`) | `245.2` | `6.74 / 8.01` | `4.87` | **`-96.1 / -97.9 / -101.7 ms`** | `6.34` | **`-14.7 ms`** | **`-51.3 / -51.4 / -50.5 ms`** |
| `B = 12` (`K=7`) | `258.0` | `7.09 / 8.43` | `5.04` | **`-103.8 / -109.5 / -126.8 ms`** | `6.34` | **`-27.4 ms`** | **`-64.0 / -68.4 / -81.4 ms`** |
| `B = 16` (`K=7`) | `344.3` | `9.47 / 11.25` | `N/A` | `< -150 ms` | `6.34` | **`-113.8 ms`** | **`-150.4 / -190.2 / -310.0 ms`** |
| `B = 24` (`K=7`) | `353.4` | `9.72 / 11.55` | `N/A` | `< -160 ms` | `6.34` | **`-122.8 ms`** | **`-159.4 / -215.4 / -384.0 ms`** |
| `B = 32` (`K=7`) | `367.5` | `10.10 / 12.01` | `N/A` | `< -170 ms` | `6.34` | **`-136.9 ms`** | **`-173.5 / -205.7 / -301.1 ms`** |

**Handoff Guidance for C13-C (`Astra`) and C13-D:**
1. On unmodified `bellows-llama`, **do NOT conflate the unconstrained `16^K` hindsight oracle (`+30.1 ms` at `B = 6`) with an achievable `B - 1` node tree budget**: an actual fixed-budget best-first tree on our held-out renewal rollouts is ALREADY negative vs tuned `K = 3` at `B = 5` (`-5.4 ms`) and `B = 6` (`-8.8 ms`), and leaves only `+1.7..+2.0 ms` at `B = 4` (`bf_L = 3.25` vs greedy `3.19`). C13-C should test whether calibrated tree topologies / confidence-gated branching beat `bf_L` within **`B <= 6`** first, with an explicit stop if no held-out tree topology beats `K = 3` after realistic mask + recurrent sibling-isolation overhead.
2. **`B >= 10` is ruled out unconditionally** even against AR under the unconstrained top-16 oracle (`-14.7..-136.9 ms` at `d = 0`), and `B >= 16` requires `L > 9.5..14.6` exceeding DFlash2's 8-token horizon.
3. **`B = 8` only reopens if a dedicated Metal kernel fix removes the `+79.89 ms` `Q5_K` `nr0 = 4 -> 8` cliff (`ggml-metal-ops.cpp:7278`)** - cutting `B = 8` target verify from `~206 ms` toward `~126-136 ms` would restore `B = 8` best-first budget from `-90.3 ms` toward `-10..0 ms` (and oracle budget from `-37.3 ms` toward `+40 ms`), still requiring strong tree gains to beat `K = 3` or post-fix `K = 7` chains.
