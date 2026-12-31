# Bellows C16: Separating FastLoop Parallel Loop Scheduling from Global KV Reuse on Inkling-2-Mini (gfx906)

**Date:** 2026-12-30
**Study ID:** C16 (`Bellows C16 - Separate loop scheduling from KV reuse`, `arXiv:2612.43564v1` / FastLoop)
**Repository Base:** `malzzz/bellows` `main` @ `b506029` (verified Arm 2 engine prototype archived at git-ignored `runs/c16/c16_arm2_kv_window.patch` and reverted cleanly to `b506029`; all standalone harnesses, raw results, and N1 region fixture live under git-ignored `runs/c16/`)
**Hardware:** Intel MacPro7,1 (Xeon W-3245, 16c, 176 GiB DDR4), 4x AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64). Every GPU workload ran strictly sequentially on headless die `MTL3` (`IORegistryEntryID = 0x0000000100000caa`, `4294970538`) via `tools/bellows-gpu-run run --profile llama`, corroborated with `TOSH_LAB_REGISTRY=1`, with zero AppleSMC guard trips across all 70 runs (`PDTR <= 595.8 W < 1120 W`, `TG0D <= 81.0 C < 82 C`, `vramFreeBytes >= 2.25 GiB`).
**Model:** `Inkling-2-Mini-IQ4_NL.gguf` (`inkling2_loop`: 24 physical blocks = 6 prelude `[0..5]` + 12 core `[6..17]` x `K = 3` passes + 6 epilogue `[18..23]`, expanded to 48 logical cache slots: 40 SWA-1024 + 8 global `{5, 11, 17, 23, 29, 35, 41, 47}`, 48x4 causal short-convolutions (`r_l`, `s_l`), `128E/8A` sigmoid MoE on every layer, `n_embd = 2304`, `n_vocab_unpadded = 200058`).
**Reference Studied:** `David-Berghaus/fastloop` (`src/fastloop/backends/cuda/{core.py,sampling.py}`, `ports/llama.cpp/`) and `arXiv:2612.43564v1` (Appendix N Table 20).

---

## 1. Executive Summary and Separated Dispositions

C16 strictly separates FastLoop's **exact parallel loop scheduling** (Arm 1) from its **approximate recent-window global KV reuse** (Arm 2), while keeping **one-pass document prefill strictly disabled** throughout.

1. **Arm 1 (Exact FastLoop Parallel Loop Scheduling) -> DECISIVE STOP:**
   - **Replay Parity PASSED (`all_core_invariants_pass = true`, `100%`, `MTL_DEBUG_LAYER=1` `0` warnings):** Exact 5-stage disjoint-cache wavefront scheduling (`W = 3, draft_depth in {1, 2}`) with full 3-pass prefill, per-pass KV + 4x shortconv snapshots, cross-pass `control()` carry state, and `splitmix64` Gumbel-max top-p sampling matched unmodified `llama_decode` and 5-stage sequential `W = 1` on **`4/4` dev prompts across every check**: greedy (`KL = 3.42e-9 .. 6.23e-8`), greedy with forced draft rejections (`KL = 2.46e-9 .. 7.93e-8`), seeded Gumbel-max top-p (`T = 1.0, top_p = 0.95`), and seeded Gumbel-max top-p with forced draft rejections.
   - **Wall-Time Criterion FAILED DECISIVELY - confirmed by hardware Metal `GPUEndTime - GPUStartTime` (`TOSH_CB_PROFILE=1`), even at hypothetical 100% oracle acceptance:** Across 8 held-out prompts (`d = 0` ABBA drift `0.06%-0.35%`):
     - Unmodified `llama_decode` (`std`) runs at **`55.03 t/s` (`18.17 ms/tok` wall)**, of which **`16.83 ms/tok` (`92.6%`) is true hardware GPU time** (`encode = 4.56 ms` overlapped across 8 CBs; only **`1.35 ms/tok` = `7.4%`** exposed host overhead).
     - 5-stage sequential (`seq`, `W = 1`) takes `17.27 ms/tok` hardware GPU (`20.51 ms` sched compute+encode+sync, `29.38 ms/tok` / `34.04 t/s` wall).
     - FastLoop `W = 3, dd = 1` achieves `a1 = 82.3%`, `a2 = 83.3%`, `1.411 passes/tok`, with hardware GPU time per pass of **`M = 1: 9.95 ms`**, **`M = 2: 14.27 ms`**, and **`M = 3: 18.13 ms`** (weighted mean **`16.06 ms/pass`** incl. `0.017 ms` snapshot; `19.49 ms/pass` sched compute+encode+sync). That yields **`22.66 ms/tok` true hardware GPU (`1.346x` stock GPU; `1.246x` stock wall)** and `38.13 ms/tok` (`26.23 t/s`) wall. **Even at hypothetical `100%` oracle acceptance (steady `M = 3`, `1.000 pass/tok`), hardware GPU alone is `18.13 ms/tok > 16.83 ms/tok` stock GPU (`+7.7%` slower)** before any host encode, sampling, or rollback! The same loss holds at `d = 4096` (`42.30 ms` wall / `30.80 ms` sched-exec vs `20.42 ms` stock), `d = 16384` (`44.95 ms` wall / `32.78 ms` sched-exec vs `22.86 ms` stock), `W = 3 dd = 2` (`23.28 t/s`), and `W = 2 dd = 1` (`25.17 t/s`).
   - **Causal Root Cause (`GGML_OP_ARGSORT` MoE Expert-Union Measurement):** Unlike dense `Dory 1.0-4B`, `Inkling-2-Mini` uses `128E/8A` MoE on every layer. Measured unique active experts per batched layer jump from **`8.00` (`M = 1`) -> `12.72` (`M = 2`) -> `16.59` (`M = 3`, `2.074x`)**. One steady-state `M = 3` wavefront pass reads `6*8.00 + 12*16.59 + 6*16.59 = 346.6` expert-layer weight sets = **`90.3%`** of a full sequential 3-pass step (`48*8.00 = 384.0`). At `1.411` passes/tok, wavefront scheduling reads **`1.274x` MORE total MoE expert bytes from HBM2** than plain sequential decode, plus `3x` `lm_head` matmuls (`[3, 200058]`).
2. **Arm 2 (Independent Approximate `R = 4096` Recent Global KV Window, Pass-3 Far Reuse) -> STOP for current `bellows-llama` (verified patch archived & reverted):**
   - **Mechanism & Exact Boundary Verification (`MTL_DEBUG_LAYER=1` `0` warnings, `hits > 0`, `test-llama-archs 6/6`, Kill-the-Mutant PASS):** Splitting the 4 non-final core global layers `{11, 17, 29, 35}` into a ring-buffered `R`-token recent cache while reading far K/V (`p1 - p0 >= R`) from pass-3 `{41, 47}` (preserving all 40 SWA-1024 layers, 48x4 shortconvs, and full 3-pass prefill) achieved literal **`0.000e+00` KL** below `R` (`L <= 4095`), activated on the exact token `L = 4097` (`KL = 1.53e-5`), and passed post-window rollback (`4156 -> 4151 -> 4152`).
   - **Retained Cache Drops `-34.8%` at 32K, But Actual Peak Metal VRAM Does NOT Fall and Speed Regresses Across Every Depth:** At `32K`, logical retained cache drops **`-444.0 MiB` (`1,275.7 -> 831.7 MiB`, replicating Appendix N Table 20's `1.25 -> 0.78 GB`)**, **yet actual Metal allocator peak VRAM is flat (`18,831.9 -> 18,829.0 MiB`, `-2.9 MiB`) and INCREASES at `8K` (`+93.1 MiB`) and `16K` (`+61.1 MiB`)**, directly explaining Appendix N Table 20's *"Peak memory did not fall"*: without a bespoke zero-concat two-table FlashAttention kernel, the `n_kv_near * n_tokens * n_head * 2 B` (`4608 * 512 * 32 * 2 = 144 MiB`) dual mask/bias buffer plus `ggml_concat(K_far, K_near)` scratch offsets the saved KV bytes and slows **TTFT by `+3.1% / +4.2% / +6.4%`** and **decode by `-11.2% / -15.5% / -21.9%`** (`41.47 -> 32.38 t/s`, `+6.77 ms/tok` at `32K`).
   - **Quality & Long-Range Copying (`delta NLL` & Paired Tasks):** Teacher-forced NLL across 4 authentic workspace documents (`2,048` scored tokens/depth) shifts by `-0.00055 [-0.00959, +0.00831]` @ `8K`, **`+0.01172 [+0.00179, +0.02208]`** @ `16K` (statistically significant), and **`+0.00659 [-0.00944, +0.02224]`** @ `32K` (reproducing Appendix N Table 20's `+0.008`), worsening monotonically at diagnostic `R = 1024` (`+0.01199 / +0.01312 / +0.01430`). On clean high-baseline completion tasks (`v2`, 36 tasks across `8K/16K/32K`), single-hop copying, 8-key lookup, and full C++ signature copying stayed **`100%` (`30/30`)** up to `31K` distance, while **multi-hop 2-pointer tracking at `30,149`-token distance (`V2_C_d32768_r0`) exhibited the first clean regression** (`PTR_A80 -> TAG_8VE63Z` degraded to `PTR_A80 -> ?` under both `R = 4096` and `R = 1024`).
   - **Disposition:** Reverted cleanly from `bellows-llama/` (archived at `runs/c16/c16_arm2_kv_window.patch`). Revisit only if a future multi-slot (`-np >= 4`) or `>= 128K` Inkling deployment justifies building a bespoke fused two-table FlashAttention kernel.
3. **One-Pass Document Prefill -> STRICTLY DISABLED:** Never enabled in either arm; `arXiv:2612.43564v1` already documents a `-16.1` pooled-point collapse.
4. **N1 Native Execution Handoff (`runs/c16/n1_region_fixture_v1/`) -> EXPORTED & VERIFIED:** Exported **`151` SHA-256-verified binary/JSON files (`71.74 MiB`, `bad_sha = 0`, `MTL_DEBUG_LAYER=1` `0` warnings)** including entry/exit FP32 tensors, 5-stage dependency DAG, all **`24 x 2` FP32 `[2304, 4]` cross-pass control message tensors (`pass{1,2}_ip{6..17}_ctrl_msg.bin`)**, both **full KV + shortconv states (`*_full.bin`)** and `PARTIAL_ONLY` shortconv snapshots (`*_recr.bin`), `splitmix64` Gumbel-max draws, and verified byte-exact **full KV + shortconv** forced-rejection rollbacks (`exact_state_restore = [True, True, True]`), unblocking `Bellows N1`. **Important N1 scope implication:** since stock `llama_decode` is already `92.6%` GPU-bound (`1.35 ms/tok` = `7.4%` exposed host overhead), neither `W = 3` pipelining nor sequential Rust CPU encode recovery alone approaches `N1`'s `15-20%` full-runner threshold on `Inkling-2-Mini`.
5. **Dory Comparison Caveat (`DORY-001`):** Any separate comparison on Dory models must hold announced loop depth fixed per `DORY-001`; `Dory 1.0` results from `David-Berghaus/fastloop` cannot establish `Dory 2.0` behavior, nor do dense `Dory 1.0-4B` speedups transfer to sparse `128E/8A` MoE `Inkling-2-Mini`.

---

## 2. Architecture Comparison: `David-Berghaus/fastloop` (`Dory 1.0`) vs `bellows-llama` (`Inkling-2-Mini`)

| Dimension | `David-Berghaus/fastloop` (`Dory 1.0-4B`) | `bellows-llama` (`Inkling-2-Mini`, `inkling2.cpp` / `inkling2-loop.cpp`) |
|---|---|---|
| Layer topology | Dense FFN; `prelude` + `core` x `K` + `epilogue` | `128E/8A` sigmoid MoE on ALL 24 physical blocks: `[0..5]` prelude + `[6..17]` core x `K=3` + `[18..23]` epilogue (`48` logical slots, `n_embd = 2304`) |
| Attention & positional encoding | Full attention + RoPE | Hybrid ISWA: `40` SWA-1024 + `8` global (`{5, 11, 17, 23, 29, 35, 41, 47}`); no RoPE, learned relative-position bias + log-scale `tau` + per-query sinks |
| Recurrent short-convolutions | None (pure attention KV cache) | **48 layers x 4 causal short-convs** (`l_cache = 4`: `attn_k_conv`, `attn_v_conv` in `r_l`; `attn_post_conv`, `ffn_post_conv` in `s_l`, plus dynamic input-dependent K/V taps on global layers) |
| Cross-pass state carry | Latent vector `h` + initial embedding | **4 vectors/token** (`inpSA_0`, `prelude`, `cur_11`, `cur_17`) feeding block-attention-residual `mix()` and 4 gated `control()` projections (`LOOP_CTRL_{Q,K,V,FFN}`, `inkling2.cpp:259-270`) |
| Sampler coupling | Position-coupled `splitmix64` Gumbel-max top-p (`sampling.py:13-49`) | Implemented verbatim in `c16_arm1_wavefront.cpp` (`hash_uniform_fastloop`, `sample_gumbel_fastloop`) |
| Invalidation / rollback | Overwrite KV slots `>= L + invalid_pos` (`core.py:494-499`) | Must roll back **BOTH KV AND 4x shortconv states** across 4 stages: tentative epilogue (`mem_epi`), plus `mem_pre`, `mem_pass[0]`, `mem_pass[1]` on Jacobi mismatch (`mem_pass[2]` is never written speculatively) |

### Exact 5-Stage Data-Flow, KV/Shortconv Write Order, and Invalidation Diagram (Arm 1)

```text
Wavefront window win[0..M-1] at positions [L .. L+M-1], pass counts c_r in {0, 1, 2} (K = 3):

  NEW token win[M-1] (only if c_{M-1} == 0)                 OLD tokens win[0..n_old-1] (c_r in {1, 2})
  -----------------------------------------                 ------------------------------------------
  [Snapshot mem_pre/p0/p1 via GPU seq_cp]                   Carry buffers: (inpSA_0, prelude, cur_11, cur_17)
        |                                                                          |
        v                                                                          |
  STAGE A: PRELUDE (layers 0..5, nt = 1)                                           |
    writes mem_pre KV[0..5] & 4x shortconv at pos L+M-1                            |
    emits (inpSA_0, prelude) -------------------------------------\                |
                                                                  v                v
                                                        concat along token axis [n_embd, M]
                                                                  |
                                                                  v
  STAGE B: BATCHED CORE (physical layers ip = 6..17, nt = M; 1 physical weight read per layer!)
    For each ip in 6..17:
      1. Batched mix_n + masked control_n (has_ctrl[r] = 0 if c_r==0 else 1) + batched Q/K/V/R/sinks
      2. Per-row r in 0..M-1 -> disjoint logical pass cache il_r = map(ip, c_r):
           - row with c_r==0 writes mem_pass[0] KV & shortconv[6..17]  at pos L+r
           - row with c_r==1 writes mem_pass[1] KV & shortconv[24..35] at pos L+r
           - row with c_r==2 writes mem_pass[2] KV & shortconv[36..47] at pos L+r (never speculative!)
      3. Batched Qgate + wo -> per-row attn_post_conv (single build_rs hoist before post-convs!)
      4. Batched 128E/8A MoE FFN (union of active experts across all M rows!) -> per-row ffn_post_conv
    Emits updated (cur_11, cur_17) for all M rows
                                                                  |
                                                                  v
  STAGE C: BATCHED EPILOGUE (layers 18..23, nt = M) + lm_head ([M, 200058])
    Tentatively writes mem_epi KV[18..23] & shortconv[18..23] at pos L..L+M-1
    Position-coupled splitmix64 Gumbel-max top-p draws pr[r] at (seed_eff, pos_next = L+r+1)
                                                                  |
                                                                  v
  COMMIT & INVALIDATION BARRIER (exact state restoration):
    1. Epilogue rollback:
       - If win[0].c+1 == 3 (committing L): keep pos L, mem_epi->seq_rm(0, L+1, -1) (native n_rs_seq)
       - Else (ramp-up): mem_epi KV seq_rm(L..-1) + restore 468 KiB mem_epi recr PARTIAL_ONLY ckpt
    2. Jacobi consistency scan (i = 0 .. M-2):
       - First i where win[i+1].tok != pr[i]:
           rollback mem_pre, mem_pass[0], mem_pass[1] KV (seq_rm >= L+i+1) AND shortconv (GPU seq_cp ring)
           to target_pos = L+i; truncate win to i+1 and enqueue (pr[i], c = 0)
    3. Commit win[0] if c == 3 (L <- L+1); enqueue speculative draft (pr.back(), c = 0) if |win| < W
```

---

## 3. Arm 1: Exact FastLoop Parallel Loop Scheduling (Results & Root Cause)

### 3.1 Replay Parity Suite (`MTL_DEBUG_LAYER=1`, `0` Metal Validation Warnings)

Executed via `runs/c16/c16_arm1_wavefront --mode parity --n-predict 48` on all 4 dev prompts (`runs/c16/results/arm1/parity.json`: **`all_core_invariants_pass = true`**, 5-stage cache `738.66 MiB`, `peak 466 W / 56 C`). Forced rejections corrupted speculative draft tokens `(dtok + 137) % n_vocab` at pass steps `{3, 7, 11, 15, 19}` to exercise every KV + shortconv rollback path.

| Dev prompt | `std == seq` (`W=1`) | `W=3 d=1` greedy vs `seq` | `W=3 d=1` + forced rej vs `W=3` | Seeded Gumbel-max top-p (`T=1, p=0.95`) `W=3==seq` & `fr==W=3` | `W=3 d=2` vs `seq` |
|---|---|---|---|---|---|
| `dev_code_crc` | **PASS** (`KL=6.17e-9`) | **PASS** (`KL=3.42e-9`) | **PASS** (`4` inj, `KL=6.71e-9`) | **PASS / PASS** (`seed=42`, `5` inj) | **PASS** |
| `dev_math_recur` | **PASS** (`KL=3.82e-9`) | **PASS** (`KL=6.73e-9`) | **PASS** (`3` inj, `KL=2.46e-9`) | **PASS / PASS** (`seed=142`, `4` inj) | **PASS** |
| `dev_edit_toml` | **PASS** (`KL=7.36e-9`) | **PASS** (`KL=4.54e-8`) | **PASS** (`3` inj, `KL=2.36e-8`) | **PASS / PASS** (`seed=242`, `4` inj) | **PASS** |
| `dev_prose_hbm` | **PASS** (`KL=3.54e-8`) | **PASS** (`KL=6.23e-8`) | **PASS** (`3` inj, `KL=7.93e-8`) | **PASS / PASS** (`seed=342`, `2` inj) | **PASS** |

*Critical correctness invariant confirmed during development:* hoisting `build_rs` for `state_post` once per row before both `attn_post_conv` and `ffn_post_conv` (rather than calling `build_rs` twice) eliminated a `KL = 9.45e-2` state-overwrite hazard, collapsing divergence to `<= 7.93e-8` with `100%` exact token parity across every greedy, stochastic, and forced-rejection test.

### 3.2 Clean Cooled ABBA Timing (`d = 0`, `4096`, `16384`) and Hardware GPU (`GPUEndTime - GPUStartTime`) Breakdown

Executed on 8 held-out prompts (`n_predict = 64` at `d = 0` ABBA, `48` at `d = 4096 / 16384`, `0` thermal guard trips; `runs/c16/results/arm1/d*.json`). Note that `Sched-Exec` is the harness's wall timer around `ggml_backend_sched_graph_compute` (hardware GPU + Metal encode + sync), whereas **`HW GPU (ms/tok)`** is the true Metal hardware execution interval `GPUEndTime - GPUStartTime` measured separately via `TOSH_CB_PROFILE=1` at `d = 0`:

| Depth | Arm | Wall (t/s) | Wall (ms/tok) | ABBA drift | Passes/tok | `a1` / `a2` | Sched-Exec (ms/pass -> ms/tok) | **HW GPU (`TOSH_CB_PROFILE`, ms/tok)** | Build / Sample / Rollback (ms/pass) |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| `0` | **`std` (`llama_decode`)** | **`55.03`** | **`18.17`** | `0.07%` | `1.000` | `-` | `-` | **`16.83`** (`92.6%` of wall; `encode=4.56` overlapped) | `-` |
| `0` | `seq` (5-stage `W=1`) | `34.04` | `29.38` | `0.06%` | `1.000` | `-` | `20.51 -> 20.51` | **`17.27`** (`+0.44 ms` vs `std`) | `8.13 / 0.20 / 0.00` |
| `0` | `wave W=3 dd=1` | `26.23` | `38.13` | `0.35%` | `1.411` | `82.3% / 83.3%` | `19.49 -> 27.50` | **`22.66`** (`1.346x` std GPU; `M=1/2/3: 9.95/14.27/18.13 ms`) | `5.60 / 0.52 / 0.38` |
| `0` | `wave W=3 dd=2` | `23.28` | `42.95` | `0.13%` | `2.175` | `83.7% / 83.3%` | `13.74 -> 29.89` | `-` | `4.31 / 0.30 / 0.68` |
| `0` | `wave W=2 dd=1` | `25.17` | `39.72` | `0.09%` | `1.732` | `82.9% / 83.3%` | `16.29 -> 28.22` | `-` | `4.87 / 0.39 / 0.55` |
| `4096` | **`std` (`llama_decode`)** | **`48.98`** | **`20.42`** | `-` | `1.000` | `-` | `-` | `-` | `-` |
| `4096` | `seq` (5-stage `W=1`) | `31.14` | `32.12` | `-` | `1.000` | `-` | `22.73 -> 22.73` | `-` | `8.47 / 0.21 / 0.00` |
| `4096` | `wave W=3 dd=1` | `23.64` | `42.30` | `-` | `1.449` | `80.9% / 82.7%` | `21.25 -> 30.80` | `-` | `5.85 / 0.50 / 0.42` |
| `4096` | `wave W=3 dd=2` | `21.44` | `46.64` | `-` | `2.189` | `82.2% / 82.7%` | `14.91 -> 32.63` | `-` | `4.57 / 0.30 / 0.72` |
| `16384` | **`std` (`llama_decode`)** | **`43.74`** | **`22.86`** | `-` | `1.000` | `-` | `-` | `-` | `-` |
| `16384` | `seq` (5-stage `W=1`) | `28.48` | `35.11` | `-` | `1.000` | `-` | `24.96 -> 24.96` | `-` | `9.18 / 0.20 / 0.00` |
| `16384` | `wave W=3 dd=1` | `22.25` | `44.95` | `-` | `1.378` | `84.0% / 86.4%` | `23.79 -> 32.78` | `-` | `6.57 / 0.52 / 0.44` |
| `16384` | `wave W=3 dd=2` | `20.09` | `49.76` | `-` | `2.157` | `84.0% / 86.4%` | `16.20 -> 34.93` | `-` | `4.84 / 0.30 / 0.81` |

### 3.3 Causal Root-Cause Proof: Sparse `128E/8A` MoE Expert-Union Amplification

Separate diagnostic runs (`--mode experts`, `GGML_OP_ARGSORT` callback over all 8 held-out prompts; `runs/c16/results/arm1/experts_*.json`) measured the exact unique experts activated per MoE layer dispatch (overall mixed-`M` mean across all dispatches incl. prelude: `seq 8.00`, `wave_W2d1 11.38`, `wave_W3d1 12.75`; conditioned on active batched width `M`):

| Active Wavefront Width (`M`) | Observed Dispatches | Mean Unique Experts / Layer (out of 128) | MoE Bandwidth Ratio vs `M = 1` | Hardware GPU (`TOSH_CB_PROFILE`, ms/pass) |
|---:|---:|---:|---:|---:|
| `M = 1` (`seq` / ramp) | `11,904` | **`8.00`** | `1.000x` | `9.95 ms` (`90` passes, `5` CBs) |
| `M = 2` (`wave_W2d1` / `W3d1`) | `7,020` | **`12.72`** | **`1.590x`** | `14.27 ms` (`200` passes, `6` CBs) |
| `M = 3` (`wave_W3d1` steady) | `3,744` | **`16.59`** | **`2.074x`** | **`18.13 ms`** (`433` passes, `6` CBs) |

In a dense looped model (`Dory 1.0`), batching `M = 3` tokens across the 12 core layers reads `1.00x` FFN weights instead of `3.00x`. On `Inkling-2-Mini`, batching `M = 3` tokens across 12 core + 6 epilogue layers reads `6*8.00 + 12*16.59 + 6*16.59 = 346.6` expert-layer sets per wavefront pass vs `48*8.00 = 384.0` for all 3 sequential passes (`90.3%` per pass!), plus `3x` `lm_head` reads (`[3, 200058]`). Consequently, even if CPU graph-build and encode overhead were reduced to literal `0.00 ms` (e.g., via static graph reuse or a native Rust Metal encoder in `N1`) AND acceptance were a hypothetical `100%` (`1.000 pass/tok`, steady `M = 3`), **hardware GPU time alone (`18.13 ms/tok`) is STILL `+7.7%` slower than unmodified `llama_decode` hardware GPU (`16.83 ms/tok`)**. At empirical `1.411 passes/tok`, FastLoop reads `1.274x` more MoE bytes and loses `1.346x` on pure hardware GPU time (`22.66 vs 16.83 ms/tok`). **Arm 1 is a decisive STOP.**

---

## 4. Arm 2: Independent Approximate Global KV Reuse (`R = 4096` and Diagnostic `R = 1024`)

### 4.1 Mechanism & Verification (Strictly Separated from Arm 1; 1-Pass Prefill Disabled)

Implemented opt-in (`TOSH_INKLING_KV_WINDOW=<R>`, default `0` / OFF, archived at `runs/c16/c16_arm2_kv_window.patch`) across `llama-kv-cache.{h,cpp}`, `llama-kv-cache-iswa.{h,cpp}`, `llama-memory-hybrid-iswa.{h,cpp}`, and `llama-graph.{h,cpp}`:
- Full 3-pass prefill is ALWAYS preserved (`1-pass prefill` strictly disabled).
- All 40 SWA-1024 layers (`kv_swa`, `1,536` ring cells), all 48x4 shortconv histories (`mem_recr`), and prelude/epilogue/pass-3 global layers `{5, 23, 41, 47}` remain 100% exact.
- The 4 non-final core global layers `{11, 17, 29, 35}` move out of `kv_base` into a ring-buffered `kv_loop_near` cache (`GGML_PAD(min(n_ctx, R + n_ubatch), 256)` cells). Whenever `n_kv_base > R`, attention reads a disjoint union: far keys/values (`p1 - p0 >= R`) from pass-3 global slots `{41, 47}` (mapping `11, 29 -> 41` and `17, 35 -> 47`) concatenated with near keys/values (`0 <= p1 - p0 < R`) from each layer's own `kv_loop_near` slot.

**Verification summary (`MTL_DEBUG_LAYER=1`, `0` Metal validation warnings):**
- `TOSH_INKLING_KV_WINDOW_LOG=1` confirmed `hits > 0` across all 4 mapped layers (`11->41`, `17->47`, `29->41`, `35->47`).
- Boundary probe (`runs/c16/results/arm2/probe_win*.json`):
  - `win=4096` vs `exact`: literal **`max_abs = 0.000e+00, KL = 0.000e+00`** at `L = 1023, 1025, 2048, 4095`; activates cleanly at **`L = 4097` (`max_abs = 0.3315, KL = 1.534e-5, top1_match = True`)**.
  - `win=1024` vs `exact`: literal **`0.000e+00`** at `L = 1023`; activates cleanly at **`L = 1025` (`max_abs = 0.2065, KL = 1.832e-10`)**, growing to `KL = 6.73e-4` (`L = 2048`) and `1.11e-2` (`L = 4095`).
  - Post-window rollback (`4156 -> 4151 -> 4152`): `rm_ok = True, pmax = 4150, top1_match = True` across `win in {0, 4096, 1024}`.
- `test-kv-cache`, `test-c`, and `test-llama-archs -a inkling2_loop` (`6/6`, `NMSE = 3.17e-6` under `MTL_DEBUG_LAYER=1`) all passed for both `win=4096` and `win=0`.
- **Kill-the-Mutant proof:** Injecting a boundary mask fault (`near_window -> near_window - 512` in `set_input_attn_mask_dual`, double-counting 512 keys) jumped `L = 4097` `max_abs` vs exact by `+65.7%` (`0.3315 -> 0.5494`), `KL` by `+40.7%` (`1.53e-5 -> 2.16e-5`), diverged from clean `win=4096` by `max_abs = 0.4219, KL = 3.51e-5`, and doubled rollback `max_abs` (`0.654 -> 1.395`). Clean `HEAD` (`b506029`) after revert re-verified green (`test-kv-cache`, `test-c`, `test-llama-archs 6/6`, `NMSE = 2.61e-6`, `0` warnings).

### 4.2 Retained Cache Bytes vs Actual Metal Peak VRAM, TTFT, and Decode ABBA (`8K / 16K / 32K`)

Paired cooled ABBA (`win 0 -> 4096 -> 1024 -> 1024 -> 4096 -> 0`, `64` decode tokens, `0` guard trips, `peak <= 580 W / 75 C`; `runs/c16/results/arm2/perf_*.json` and `.gsum.json`):

| Depth | `win` | Retained Cache (MiB) | `base / near / swa / recr` (MiB) | **Peak Metal VRAM (MiB)** | Delta Peak VRAM | TTFT (ms) | TTFT delta | Decode (t/s) | Decode (ms/tok) | Decode delta |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `8K` | `0` | `507.7` | `264 / 0 / 240 / 3.7` | `17,775.9` | `ref` | `12,388.9` | `ref` | `48.27` | `20.72` | `ref` |
| `8K` | **`4096`** | `447.7` (`-60.0`) | `132 / 72 / 240 / 3.7` | **`17,869.0`** | **`+93.1`** | `12,771.8` | `+3.1%` | **`42.88`** | `23.32` | **`-11.2%`** |
| `8K` | `1024` | `399.7` (`-108.0`) | `132 / 24 / 240 / 3.7` | `17,785.0` | `+9.1` | `12,704.8` | `+2.6%` | `43.99` | `22.73` | `-8.9%` |
| `16K` | `0` | `763.7` | `520 / 0 / 240 / 3.7` | `18,127.9` | `ref` | `26,761.1` | `ref` | `45.76` | `21.85` | `ref` |
| `16K` | **`4096`** | `575.7` (`-188.0`) | `260 / 72 / 240 / 3.7` | **`18,189.0`** | **`+61.1`** | `27,877.1` | `+4.2%` | **`38.67`** | `25.86` | **`-15.5%`** |
| `16K` | `1024` | `527.7` (`-236.0`) | `260 / 24 / 240 / 3.7` | `18,105.0` | `-22.9` | `27,693.8` | `+3.5%` | `39.50` | `25.32` | `-13.7%` |
| `32K` | `0` | **`1,275.7`** (`1.25 GiB`) | `1032 / 0 / 240 / 3.7` | `18,831.9` | `ref` | `60,884.9` | `ref` | `41.47` | `24.11` | `ref` |
| `32K` | **`4096`** | **`831.7`** (`-444.0`, `-34.8%`) | `516 / 72 / 240 / 3.7` | **`18,829.0`** | **`-2.9`** | `64,805.1` | **`+6.4%`** | **`32.38`** | `30.88` | **`-21.9%`** |
| `32K` | `1024` | `783.7` (`-492.0`, `-38.6%`) | `516 / 24 / 240 / 3.7` | `18,745.0` | `-86.9` | `63,983.9` | `+5.1%` | `32.97` | `30.33` | `-20.5%` |

*(ABBA drift across all 18 cells: `0.01%..0.60%`.)* This cleanly reproduces FastLoop Appendix N Table 20 (`1.25 -> 0.78 GB` retained cache at 32K, where our `+32 MiB` is `512`-token ubatch ring padding, and **"Peak memory did not fall"**): materializing `ggml_concat(K_far, K_near)` and `ggml_concat(V_far, V_near)` plus the dual mask/rel-pos bias buffer (`n_kv_near * n_ubatch * n_head * 2 B` = `4608 * 512 * 32 * 2 = 144 MiB` for `win=4096`) offsets `-60 / -188 / -444 MiB` of logical KV savings (`+93.1 / +61.1 / -2.9 MiB` net peak Metal VRAM) and adds `+6.77 ms/tok` at `32K`.

### 4.3 Paired Teacher-Forced NLL (`4` Authentic Workspace Docs x `512` Scored Tokens = `2,048` Tokens/Depth)

Documents: `doc_cpp_context` (`bellows-llama/src/llama-context.cpp`), `doc_cpp_moe` (`bellows-llama/src/llama-moe-cache.cpp` + `bellows-llama/src/llama-kv-cache.cpp`), `doc_rust_metal` (`crates/bellows-train/src/metal_linear.rs`), `doc_md_reports` (`docs/reports/*.md`). Paired 10,000-sample bootstrap 95% CIs (`runs/c16/results/arm2/nll_*.json`):

| Depth | Exact (`win=0`) NLL | `win=4096` NLL | `win=4096` `delta NLL` (95% CI) | `win=1024` NLL | `win=1024` `delta NLL` (95% CI) |
|---:|---:|---:|---|---:|---|
| `8,192` | `0.36531` | `0.36475` | **`-0.00055 [-0.00959, +0.00831]`** | `0.37729` | `+0.01199 [-0.00001, +0.02434]` |
| `16,384` | `0.68338` | `0.69510` | **`+0.01172 [+0.00179, +0.02208]`** | `0.69649` | `+0.01312 [+0.00045, +0.02612]` |
| `32,768` | `0.57424` | `0.58084` | **`+0.00659 [-0.00944, +0.02224]`** | `0.58854` | `+0.01430 [-0.00161, +0.03056]` |

At `32K`, `R = 4096` yields `+0.00659` (directly corroborating Appendix N Table 20's `+0.008`), while `16K` shows a statistically significant `+0.01172` increase, and shrinking `R` to `1024` monotonically worsens NLL at all three depths.

### 4.4 Paired Long-Range Copying, Multi-Key, Multi-Hop, and Code-Copying Tasks (with Explicit Failure List)

We evaluated two complementary paired suites (both reported transparently without cherry-picking):
- **Suite `v2` (primary high-baseline clean completion suite, 36 tasks across `8K / 16K / 32K`, clean prose haystack):** `4` single-needle verbatim copies (`8%-94%`), `4` 8-key far lookups (`5%-46%`), `2` two-hop pointer chains (`PTR_B -> PTR_A -> TAG`), and `2` exact full C++ API signature copies (`12` tasks/depth; `runs/c16/results/arm2/v2_tasks_*.json`).
- **Suite `v1` (initial Markdown-table haystack instruction suite, 38 tasks across `8K / 16K`):** suffered base-model formatting noise on `win=0` (`7/19` @ `8K`, `8/19` @ `16K`, though `B_multikey` scored `4/4` at both depths; `runs/c16/results/arm2/tasks_*.json`).

| Suite & Depth | Exact (`win=0`) | `win=4096` (`reg / imp`) | `win=1024` (`reg / imp`) | Single-needle / Multi-key / Code-copy (`win0 -> win4096 -> win1024`) | 2-Hop Chain (`win0 -> win4096 -> win1024`) |
|---|---|---|---|---|---|
| **`v2` `8,192`** | `10/12` (`83.3%`, ct `11/12`) | **`12/12` (`100.0%`, `0 / +2`)** | `12/12` (`100.0%`, `0 / +2`) | `4/4, 4/4, 2/2` across all 3 arms | `0/2* -> 2/2 -> 2/2` |
| **`v2` `16,384`** | **`12/12` (`100.0%`)** | **`12/12` (`100.0%`, `0 / 0`)** | `12/12` (`100.0%`, `0 / 0`) | `4/4, 4/4, 2/2` across all 3 arms | `2/2 -> 2/2 -> 2/2` |
| **`v2` `32,768`** | **`12/12` (`100.0%`)** | **`11/12` (`91.7%`, `-1 / 0`)** | `11/12` (`91.7%`, `-1 / 0`) | `4/4, 4/4, 2/2` across all 3 arms | **`2/2 -> 1/2 -> 1/2`** |
| `v1` `8,192` | `7/19` (`36.8%`) | `7/19` (`36.8%`, `0 / 0`) | `8/19` (`42.1%`, `0 / +1`) | `B_multikey`: `4/4 -> 4/4 -> 4/4` | (4-hop zero-shot: `0/4` all) |
| `v1` `16,384` | `8/19` (`42.1%`) | `8/19` (`42.1%`, `0 / 0`) | `8/19` (`42.1%`, `0 / 0`) | `B_multikey`: `4/4 -> 4/4 -> 4/4` | (4-hop zero-shot: `0/4` all) |

*\*At `v2` `8K`, `win=0` emitted the exact target `PTR_A85 -> TAG_UTLTF9` on `V2_C_d8192_r0` but continued looping `-> PTR_B33 -> ...` and repeated `PTR_A67 -> PTR_A67` on `r1`, whereas `win=4096` and `win=1024` terminated cleanly on `\n`.*

**Explicit Task-Level Regressions and Failure Listing:**
1. **`V2_C_d32768_r0` (`v2`, `32K`, `multi_hop_2hop`, far distance `30,149` tokens) - Primary `win=4096` AND `win=1024` regression:**
   - Expected: `'PTR_A80 -> TAG_8VE63Z'`
   - `win=0` (exact): `'PTR_A80 -> TAG_8VE63Z'` (**PASS**)
   - `win=4096` AND `win=1024`: **`'PTR_A80 -> ?'`** (**FAIL** - hop 1 resolved `PTR_A80`, but hop 2 lookup of `PTR_A80`'s target at `30.1K` distance collapsed to `?` when passes 1-2 read pass-3 far keys/values!)
2. **`v1` individual prediction degradations on already-noisy prompts (logged for completeness):**
   - `A_d8192_f10_r0` (`dist=7,378`, exp `'NRL7-NGQX-8493'`): `win=0` partially copied `'7-NGQX-8493'`; `win=4096` hallucinated `'7X7N-3X7N-7X7N'`.
   - `D_codecopy_d16384_r0` (`dist=14,426`, exp `'stride_q11 0x4DD5u'`): `win=0` retrieved `'0x4DD5u'` and `win=4096` retrieved `'flags = 0x4DD5u'`, whereas `win=1024` collapsed completely to haystack text (`'Qwen3.8-27B 1-die (GPU 3, 4-arm ABBA OFF'`).

---

## 5. Native Execution Handoff Fixture for `Bellows N1`

Exported and verified under `MTL_DEBUG_LAYER=1` (`0` warnings) at git-ignored **`runs/c16/n1_region_fixture_v1/`** (**`151` SHA-256-verified files, `71.74 MiB`, `bad_sha = 0`** in `manifest.json`, physical device `0x0000000100000caa`):
- `dependency_dag.json`: 5-stage decomposition (`prelude [0..5]`, `pass0 [6..17]`, `pass1 [24..35]->phys[6..17]`, `pass2 [36..47]->phys[6..17]`, `epilogue [18..23]`), tensor shapes/dtypes, carry tensors `(inpSA_0, prelude_out, cur_11, cur_17)`, and rollback contract.
- `seq_reference.json` + `tensors/seq_{greedy,seeded}_step{0..2}_*.bin` + `states/seq_*_{recr,full}.bin`: exact entry/exit FP32 boundary tensors (`inpSA_0`, `prelude_out`, `pass{0,1,2}_cur{11,17}`, `epilogue_out`, `result_norm`), all **`24 x 2` FP32 `[2304, 4]` cross-pass control message tensors (`pass{1,2}_ip{6..17}_ctrl_msg.bin`)** at step 0, top-16 logits, `splitmix64` sampling draws, and BOTH **full KV + shortconv entry/exit states (`*_full.bin`, `1.70-3.45 MiB` per stage)** and `PARTIAL_ONLY` shortconv snapshots (`*_recr.bin`) across all 5 stages.
- `wavefront_trace.json`: step-by-step `W = 3, dd = 1` schedules WITH forced draft rejection at pass step 3 in both greedy (`T = 0`, `11` passes, `3` rejections) and seeded Gumbel-max top-p (`T = 1.0, top_p = 0.95, seed = 42`, `12` passes, `3` rejections), verifying **`exact_state_restore = [True, True, True]` on `hash_scope = "full_kv_and_shortconv"`** and `100%` committed-token parity against `seq_reference.json`.

---

## 6. Reproducible Commands and Local Artifact Paths

- **Local artifacts (git-ignored under `runs/c16/`):**
  - Harnesses & scripts: `runs/c16/{make_c16_datasets.py,make_arm2_v2_tasks.py,c16_arm1_wavefront.cpp,c16_arm2_kv_eval.cpp,run_c16.py,analyze_c16.py}`.
  - Archived verified Arm 2 engine patch: `runs/c16/c16_arm2_kv_window.patch` (`+508 / -16` lines across 8 files against `b506029`).
  - Summary JSON & N1 handoff fixture: `runs/c16/c16_summary.json`, `runs/c16/n1_region_fixture_v1/manifest.json`.
  - Raw Arm 1 & Arm 2 logs, JSONs, `.gsum.json`, and `.power.jsonl`: `runs/c16/results/{arm1,arm2}/`.
- **Reproduce commands (strictly sequential on headless GPU 3):**
  ```sh
  # Arm 1: exact replay parity (MTL_DEBUG_LAYER=1), cooled ABBA timing, N1 export, and MoE expert union
  python3 -u runs/c16/run_c16.py arm1
  tools/bellows-gpu-run run --profile llama --cool-to 52 -- env TOSH_LAB_REGISTRY=1 MTL_DEBUG_LAYER=1 \
    runs/c16/c16_arm1_wavefront -m /Users/malzzz/models/Inkling-2-Mini-IQ4_NL.gguf \
    --mode export_n1 --n-ctx 4096 --out-dir runs/c16/n1_region_fixture_v1

  # Arm 2 (requires applying runs/c16/c16_arm2_kv_window.patch and rebuilding llama + c16_arm2_kv_eval):
  python3 -u runs/c16/run_c16.py arm2_probe
  python3 -u runs/c16/run_c16.py arm2_perf
  python3 -u runs/c16/run_c16.py arm2_nll
  python3 -u runs/c16/analyze_c16.py
  ```
