# Bellows C14: Compact GDN Update Replay After Rejection (TurboDecode)

- **Date:** 2026-12-30
- **Experiment ID:** C14 (TurboDecode, `arXiv:2612.43779v1`)
- **Base revision:** `391e04d` (`main`, clean reverted engine tree; verified CompactGDN prototype archived in git-ignored `runs/c14/c14_compact_gdn_prototype.patch`)
- **Build configuration:** CMake `Release`, `/usr/bin/c++`, `CMAKE_CXX_FLAGS="-DTOSH_VERSION=0.89.0"`, `GGML_METAL=ON`, `GGML_METAL_EMBED_LIBRARY=ON`, `GGML_NATIVE=ON`, `TOSH_ENABLE_DYNAMIC_MOE=ON`
- **Host / Hardware:** Intel Mac Pro (`MacPro7,1`), 16-core Xeon W-3245, 176 GiB RAM, 4x AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64, 32 GiB HBM2/die). All GPU workloads ran strictly sequentially via `tools/bellows-gpu-run`: single-die runs pinned to headless GPU 3 (`0x0000000100000c41`), 4-die TP4 runs via `--dies 0,1,2,3 -sm tensor`.
- **Models and weights tested:**
  - `Qwen4-35B-A3B-UD-Q4_K_M` (`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` + `00002`, `32.77 GiB` total; `qwen4exp`, 40 layers = 30 scalar-gate GDN layers, `H_k=16, H_v=32, S=128, G=1`, built-in MTP `K=3`, PLE conv tails `p_l`, 256-expert top-8 MoE; 1-die and 4-die TP4)
  - `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf` (`16.69 GiB`; `qwen35`, 64 layers = 48 scalar-gate GDN layers, `H_k=16, H_v=48, S=128, G=1`, dense) + `Qwen3.8-27B-DFlash2.bf16.gguf` (`3.60 GiB`, `block_size=8`, `n_draft_max=7`; 1-die timing + 4-die TP4 verification)
  - Vector-gated KDA negative controls (`bailingmoe3`, `kimi-linear`, `kimi-k3`, `kimi-k31`, `glm5-next`; `G = S_v`, untouched)
- **Prompt splits:** Separate deterministic coding (`coding`), copy-heavy refactoring (`code_edit`), and low-reuse historical prose (`low_reuse`) prompts (`runs/c14/profile_live.py`, `runs/c14/c14_real_harness.cpp`), plus default 3-prompt KL suite (`code_lru`, `math_proof`, `systems_tcp`) and short natural-EOS prompts.

---

## 1. Executive Summary and Disposition

**Disposition: STOP (0 widths retained; engine prototype reverted after full verification).**

TurboDecode (`arXiv:2612.43779v1`, Table 4) reports a 5.75x commit-kernel speedup over standalone SGLang `ReplaySSM` on NVIDIA B200 by caching the scalar-gate GDN post-projection update `u_t = (v_t - S_{t-1} k_t) * beta_t`, normalized key `k_t`, and exponential decay `alpha_t = exp(g_t)` during verification, reducing rollback commit to a state-independent rank-`n_r` outer-product update:

```
S_out = (prod_{t=0..n_r-1} alpha_t) * S_in + sum_{t=0..n_r-1} (u_t * prod_{j=t+1..n_r-1} alpha_j) * k_t^T
```

We implemented, verified, and benchmarked the full CompactGDN stack in `bellows-llama` (scalar-gate GDN `G == 1` only; conv tails `r_l`/`p_l` preserved; vector-gated KDA untouched; 50% `spgb` shrink with automatic cross-mode checkpoint rejection; fused Metal `seq`, suffix-product `suf`, and 64x64 tiled outer-product `gemm` commit kernels plus `chunk-64` WY `v_new == u_t` support and TP4 `Meta` `new_u` `AXIS_1` head-splitting).

Despite clean mathematical parity on dense models (`Qwen3.8-27B` TP4 `all_pass=true`, 15/15 exact greedy vs fresh & OFF, FP32 `S` `rel_l2 = 1.07e-5..4.13e-5` vs OFF, `save/restore = 0.000e+00`) and up to **3.06x-3.48x** isolated cold-buffer replay-kernel speedup at `n_r = 64..128` (`k_commit_64x64`, `th_max = 1024`), **no draft width `K in {3, 7, 15, 31, 63}` achieved repeatable material lower total `ms` per committed token**, for two independent hardware reasons (plus a causal isolation of prototype overhead):

1. **Bellows' existing in-register `lpr16` replay is already `<= 1.03%` of full step time:** Unlike SGLang's standalone `ReplaySSM` (which pays a separate `2 x 144 MiB` HBM2 state read+write on commit), `bellows-llama`'s `kernel_gated_delta_net_lpr<16>` already replays pending `(k, v, g, beta)` directly on register-resident `ls[0..1]` at the top of the next step. Clean cold multi-layer A-B-A hardware timings (`runs/c14/microbench_clean_aba.txt`) measure total baseline GDN replay at only **`0.25%-0.96%`** of full step time on `Qwen3.8-27B` 1-die (`0.29-4.97 ms` out of `83.9-517.1 ms`), **`0.45%-1.03%`** on `Qwen4-35B-A3B` 1-die (`0.11-1.85 ms` out of `25.3-197.5 ms`), and **`0.08%-0.76%`** on `Qwen4-35B-A3B` TP4 (`0.57%` at `K=63 acc=63`, `1.37 ms` out of `240.6 ms`).
2. **Even the zero-store (`noU`) theoretical ceiling is too small to retain any width:** Even if writing `u_t` during verification had literal `0.00 ms` cost and `64x64 GEMM` had zero launch cost below `n_r = 16`, the absolute theoretical ceiling gain across all tested models and widths is only **`-0.69%` (`Qwen3.8-27B` 1-die) / `-0.60%` (`Qwen4-35B` 1-die) / `-0.35%` (`Qwen4-35B` TP4) at synthetic 100% acceptance `K=63`**, **`-0.19%..-0.32%` at 50% acceptance `K=63`**, and **`-0.05%..-0.22%` at native `DFlash2 K=7` / `MTP K=3` widths**.
3. **Causal root cause of the prototype's `+0.25..+2.49 ms` forward regression (skeleton-proven):** Follow-up A-B-A skeleton profiling (`runs/c14/microbench_clean_aba.txt`) proved that the prototype's `+2.01..+2.49 ms` zero-accept regression on `Qwen3.8-27B` `K=63` was **not** HBM2 bandwidth (`72 MiB / 885 GB/s = 0.081 ms`; hot 1-layer vs cold 48-layer buffers differed by `< 0.03 ms`, and half-size `FP16` stores matched `FP32` within `0.015 ms`). Instead it decomposed cleanly into three fixable kernel/dispatch effects (`+0.83 + 1.18 + 0.48 = +2.49 ms` at `K=63 acc=0`):
   - Splitting `u_t` writes into a separate `if (sub == 0)` block before `ls += kv * d; y = dot(ls, q)` inside `lpr16` (`+0.892 ms` at `T=64 n_r=0` 48L, `+0.831 ms` net after `-0.061 ms` `slim_st`); merging `u_t` into the existing post-`y` `if (sub == 0)` block cut the forward store tax by **88%** down to `+0.105 ms` (`+0.044 ms` net after `slim_st`, right at the HBM2 floor).
   - Prototype runtime `args.compact_mode == 1` (`float4 acc[2]`) + runtime `gemm_done` + 64-bit `ud_nb` math inside `lpr16`, dropping Vega 20 active wave occupancy while still reporting `th_max = 1024` (accounting for the remaining `+1.18 ms` of the `+2.01 ms` `SEQ` regression at `K=63 acc=0`).
   - Unconditional `use_gemm` pre-dispatch of `kernel_gdn_compact_commit_64x64` + `ggml_metal_op_concurrency_reset()` on every step regardless of `T` or `keep` (`+0.48 ms` on `Qwen3.8-27B` 48L `GEMM - SEQ`, `+0.23..+0.48 ms` across models), directly causing `Qwen4-35B` live `ngram-simple K=63` (`low_reuse`: pure `T=1`, `draft=0/0`) to regress `+1.64%` (`+0.229 ms/tok`) and `Qwen3.8-27B` `K=7` (`GEMM`) to regress `+0.12%..+0.19%` (whereas `SEQ` at `K=7` was `+0.08% / +0.07% / -0.06%`).
   Even with all three prototype overheads removed (`merged` or zero-store `noU`), the `-0.05%..-0.69%` hardware ceiling fails to justify maintaining a parallel scalar-GDN op, checkpoint-incompatible `spgb` layout, and MoE 1-ULP tie-break surface.

Per C14's decision rule ("Retain only widths with repeatable lower total ms per committed token"), **0 widths are retained**. The verified `bellows-llama` prototype remains archived locally in git-ignored `runs/c14/c14_compact_gdn_prototype.patch` (129 KiB), and the tracked engine tree is clean at `391e04d`.

---

## 2. Pre-Tuning Baselines, Extra Stores, Memory, and Verification-Time Accounting

### 2.1 Pre-Tuning Live `llama-server` Baselines (`runs/c14/base_*.json`, GPU 3, `OFF`)

| Config (Model, Drafter, `n_predict=192`) | `coding` ms/tok (draft acc) | `code_edit` ms/tok (draft acc) | `low_reuse` ms/tok (draft acc) |
|---|---|---|---|
| `Qwen4-35B-A3B` 1-die, `draft-mtp K=3` | `11.856` (`136/168`, 81.0%) | `11.281` (`139/160`, 86.9%) | `16.919` (`62/156`, 39.7%) |
| `Qwen4-35B-A3B` 1-die, `ngram-simple K=31` | `14.263` (`9/28`, 32.1%) | `12.467` (`41/93`, 44.1%) | `14.292` (`0/0`, pure `T=1`) |
| `Qwen3.8-27B` 1-die, `draft-dflash2 K=7` | `46.243` (`140/247`, 56.7%) | `42.166` (`149/230`, 64.8%) | `58.756` (`115/300`, 38.3%) |

### 2.2 Per-Layer Pending Buffer Layout (`n_pend = n_rs_seq + 1`, FP32, per sequence slot)

| Buffer | Existing `rs_replay` | CompactGDN (`rs_compact = 1`) | Delta |
|---|---|---|---|
| `r_l` (conv tail) | `C_conv * (d_conv - 1 + n_pend) * 4` | Unchanged | `0 B` |
| `p_l` (PLE conv tail, `qwen4exp`) | `C_ple * (w_ple + n_pend) * 4` | Unchanged | `0 B` |
| `s_l` (committed GDN state) | `S_v * S_v * H_v * 4` | Unchanged | `0 B` |
| `spk_l` (pending normalized keys `k`) | `S_k * H_k * n_pend * 4` | `S_k * H_k * n_pend * 4` | `0 B` |
| `spv_l` (pending values `v` vs updates `u`) | `S_v * H_v * n_pend * 4` (`v_t`) | `S_v * H_v * n_pend * 4` (`u_t`) | `0 B` |
| `spgb_l` (pending gate/beta vs decay) | `2 * H_v * n_pend * 4` (`g_t, beta_t`) | `1 * H_v * n_pend * 4` (`alpha_t = exp(g_t)`) | **`-50%` `spgb`** (`-4 * H_v * n_pend` B/layer) |

Exact measured `llama_memory_recurrent` RS buffer VRAM (`n_rs_seq = 64`, `n_pend = 65`, `n_seq_max = 1` / `2`):

| Model (Placement) | Existing RS Buffer (`1 seq` / `2 seq`) | CompactGDN RS Buffer (`1 seq` / `2 seq`) | Memory Saved (`spgb` shrink) |
|---|---|---|---|
| `Qwen4-35B-A3B` 1-die (30 GDN layers, `H_v=32`) | `172.24 MiB` / `344.48 MiB` | `172.00 MiB` / `344.01 MiB` | `-0.24 MiB` / `-0.47 MiB` (`-249,600 B/seq`) |
| `Qwen4-35B-A3B` TP4 (per-die `H_v=8`) | `44.79 MiB/die` (`172.24 MiB` total) | `44.74 MiB/die` (`172.00 MiB` total) | `-0.06 MiB/die` (`-0.24 MiB` total) |
| `Qwen3.8-27B` 1-die (48 GDN layers, `H_v=48`) | `370.14 MiB` / `740.29 MiB` | `369.57 MiB` / `739.14 MiB` | `-0.57 MiB` / `-1.14 MiB` (`-599,040 B/seq`) |

Because `spgb_l[il]->nb[1]` shrinks by 50% (`16,640 -> 8,320 B` on `Qwen4-35B-A3B`; `24,960 -> 12,480 B` on `Qwen3.8-27B`), `llama_memory_recurrent::state_read_data` automatically rejects cross-mode state restores (`mismatched pending row size`) rather than silently misinterpreting `(v, g, beta)` as `(u, alpha)`.

### 2.3 Extra Stores and Verification-Time Cost

| Step Stage | Existing `rs_replay` | CompactGDN Prototype (`c14_compact_gdn_prototype.patch`) | Clean Merged-`sub==0` Lower Bound (`bench_c14_aba.mm`) |
|---|---|---|---|
| GDN forward (`lpr16`, `T` tokens) | Writes `dst_attn` (`T*H_v*S_v*4` B) + `s_l` | Writes `dst_attn` + `s_l` + `u_t` (`n_st*H_v*S_v*4` B) in a **separate pre-`y` `if (sub==0)` block** with runtime `compact_mode`/`gemm_done` + 64-bit `ud_nb`: **`+0.25..+2.01 ms`** (`T=16..64`, `n_r=1`) | Writes `u_t` inside the **existing post-`y` `if (sub==0)` block** with `keep`-gating and pre-offsetted 32-bit stride: **`+0.002..+0.105 ms`** (`T=8..64`, `n_r=0`), right at the `0.081 ms` HBM2 bandwidth floor |
| `store_pending` kernel | Copies `k` (`H_k*S_k`), `v` (`H_v*S_v`), `g`, `beta` (`0.196-0.488 ms` 48L) | Copies `k` and `alpha = exp(g)`, skips `v` and `beta` (`0.160-0.426 ms` 48L) | Saves **`-0.036..-0.062 ms`** (48L) / **`-0.022..-0.041 ms`** (30L), leaving net `merged` forward delta `+0.044 ms` at `T=64, n_r=0` |
| `gemm` commit (`kernel_gdn_compact_commit_64x64`) | Not dispatched | Unconditionally dispatched on every GDN layer (`30` or `48` dispatches + barriers/step) whenever `n_pend >= 16`: **`+0.23..+0.48 ms`** even when `n_r < 16` or `T=1, n_r=0` | Only breaks even vs in-register replay for `n_r >= 16..32` (`1.499 ms` vs `4.583 ms` at `n_r=64`, 48L -> `3.06x` isolated) |

---

## 3. Standalone Cold-Layer Metal Micro-Profiling (`GPUEndTime - GPUStartTime`)

An earlier microbenchmark (`runs/c14/bench_gdn_replay.mm`, `microbench_replay.txt`) used runtime struct fields for `use_l2`/`use_raw` (crippling baseline `ex_gdn` at `T=64` from `8.43` to `9.59 ms`), reused a single hot 1-layer L2 buffer, and omitted `slim_st` at `T=1` only for CompactGDN. We replaced it with a clean A-B-A cold multi-layer benchmark (`runs/c14/bench_c14_aba.mm`, output in `runs/c14/microbench_clean_aba.txt`) allocating distinct Private buffers for all 48 / 30 layers (`144 MiB S + 73 MiB pu` on 48L), using Metal function constants for `FC_l2` and `FC_compact`, symmetric `store_pending` accounting, and `OFF_1 -> variants -> OFF_2` drift checks (`0.00%-1.21%`). All PSOs audited:

- `OFF_l2={0,1}`, `proto_l2={0,1}`, `merged_l2={0,1}`, `noU_l2={0,1}`, `k_store_existing`, `k_store_compact_slim`, `k_commit_64x64`: **`th_max = 1024 | th_width = 64`**.
- Earlier rejected variants (`runs/c14/microbench_lds_gemm.txt` & `microbench_replay.txt`): `gdn_compact_lds_lpr16` dropped **`th_max = 768`** (`+1.347 ms` 48L / `+1.310 ms` 30L `n_r=0` regression); fused `pk`/`pa` writes inside `lpr16` regressed `+1.175 ms` (48L) vs separate `store_pending_compact_slim`.

### 3.1 Clean Cold Multi-Layer A-B-A GPU Timings (ms across ALL GDN layers, GPU 3)

| Shape | `T` | `n_r` | `OFF` (`gdn+st`) | `proto` net `d` | `merged` net `d` | `noU` (`gdn`) | `gemm` (`64x64`) | Baseline Replay % of Real Step | Zero-Tax Ceiling (`noU+gemm`) % of Real Step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 1 | 64 | `5.526` (`4.583` rep) | `-1.278` | `-0.848` | `4.510` | `1.499` (`3.06x`) | - | - |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 1 | 128 | `10.224` (`9.282` rep) | `-2.594` | `-1.738` | `8.316` | `2.666` (`3.48x`) | - | - |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 4 | 4 | `1.720` (`0.290` rep) | `-0.096` | `-0.065` | `1.440` | `0.610` | `0.35%` (of `83.9 ms`) | `-0.14%` (`seq` `-0.12 ms`) |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 8 | 4 | `2.229` (`0.263` rep) | `+0.032` | `-0.003` | `1.952` | `0.610` | `0.13%` (of `208.2 ms`) | `-0.05%` (`seq` `-0.11 ms`) |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 8 | 8 | `2.497` (`0.530` rep) | `-0.035` | `-0.071` | `2.140` | `0.647` | `0.25%` (of `208.6 ms`) | `-0.09%` (`seq` `-0.19 ms`) |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 16 | 16 | `3.958` (`1.198` rep) | `-0.206` | `-0.304` | `3.346` | `0.706` | `0.37%` (of `321.4 ms`) | `-0.17%` (`-0.54 ms`) |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 32 | 32 | `7.241` (`2.405` rep) | `-0.458` | `-0.695` | `6.096` | `0.961` | `0.71%` (of `339.7 ms`) | `-0.45%` (`-1.52 ms`) |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 64 | 0 | `8.919` (`0.000` rep) | **`+0.831`** | **`+0.044`** | `8.404` | `0.000` | `0.00%` (of `510.7 ms`) | `-0.02%` |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 64 | 32 | `11.421` (`2.502` rep) | `-0.118` | `-0.662` | `10.004` | `0.972` | `0.49%` (of `513.8 ms`) | `-0.32%` (`-1.62 ms`) |
| `Qwen3.8-27B` 1-die (48L, `Hv=48`) | 64 | 64 | `13.890` (`4.971` rep) | `-1.036` | `-1.500` | `11.653` | `1.486` (`3.34x`) | **`0.96%`** (of `517.1 ms`) | **`-0.69%`** (`-3.57 ms`) |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 4 | 4 | `0.809` (`0.114` rep) | `-0.027` | `-0.020` | `0.648` | `0.290` | `0.45%` (of `25.3 ms`) | `-0.22%` (`seq` `-0.06 ms`) |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 8 | 8 | `1.193` (`0.244` rep) | `-0.044` | `-0.060` | `0.984` | `0.313` | `0.55%` (of `44.5 ms`) | `-0.23%` (`seq` `-0.10 ms`) |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 16 | 16 | `1.686` (`0.469` rep) | `-0.018` | `-0.132` | `1.400` | `0.372` | `0.70%` (of `66.9 ms`) | `-0.29%` (`-0.19 ms`) |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 32 | 32 | `2.970` (`0.938` rep) | `-0.053` | `-0.270` | `2.489` | `0.469` | **`1.03%`** (of `91.3 ms`) | `-0.55%` (`-0.50 ms`) |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 64 | 0 | `3.678` (`0.000` rep) | **`+0.575`** | **`+0.073`** | `3.416` | `0.000` | `0.00%` (of `192.9 ms`) | `-0.03%` |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 64 | 32 | `4.621` (`0.943` rep) | `+0.287` | `-0.183` | `4.035` | `0.467` | `0.48%` (of `195.7 ms`) | `-0.28%` (`-0.54 ms`) |
| `Qwen4-35B` 1-die (30L, `Hv=32`) | 64 | 64 | `5.525` (`1.847` rep) | `-0.049` | `-0.515` | `4.648` | `0.716` (`2.58x`) | `0.94%` (of `197.5 ms`) | **`-0.60%`** (`-1.19 ms`) |
| `Qwen4-35B` TP4 (30L, `Hv=8`/die) | 64 | 0 | `2.003` (`0.000` rep) | **`+0.409`** | **`+0.063`** | `1.895` | `0.000` | `0.00%` (of `189.6 ms`) | `-0.01%` |
| `Qwen4-35B` TP4 (30L, `Hv=8`/die) | 64 | 64 | `3.376` (`1.372` rep) | `-0.094` | `-0.441` | `2.746` | `0.548` (`2.50x`) | `0.57%` (of `240.6 ms`) | **`-0.35%`** (`-0.84 ms`) |

Note: At `T=1, n_r=128`, `k_commit_64x64` reaches **`3.48x`** commit speedup on `Qwen3.8-27B` 1-die (`9.281 -> 2.666 ms`), **`2.88x`** on `Qwen4-35B` 1-die (`3.822 -> 1.325 ms`), and **`2.79x`** on `Qwen4-35B` TP4 (`2.765 -> 0.991 ms`). In full-model speculative decode at `K <= 63`, however, the `T = K + 1` forward pass dominates by 100x, keeping even the zero-tax ceiling below `0.69%`.

---

## 4. Controlled Width-by-Rejection Tables (Real Weights, Cooled ABBA)

Measured with `runs/c14/c14_real_harness --mode bench` (`n_rs_seq = 64`, fixed 256-token prompt prefix, rolling speculative verify+rollback steps where each timed step replays `n_r = acc + 1` pending tokens and verifies `T = K + 1` tokens with `keep = 1`). Every arm ran strictly sequentially through `tools/bellows-gpu-run` with thermal cooldown (`--cool-to 58` for `Qwen4-35B-A3B`, `--cool-to 46` for `Qwen3.8-27B`) and AppleSMC power logging (`0` guard trips across all reported arms). Raw per-arm summaries are in `runs/c14/matrix/summary_*.json`.

### 4.1 `Qwen4-35B-A3B` 1-die (GPU 3, 6-arm ABBA `OFF -> SEQ -> GEMM -> GEMM -> SEQ -> OFF`, `peak <= 514.4 W / 68.0 C`)

| `K` | `acc` | `n_r` | `OFF` ms/step (`[1, 2]`) | `SEQ` ms/step (`[1, 2]`) | `GEMM` ms/step (`[1, 2]`) | `OFF` ms/tok | `SEQ` ms/tok | `GEMM` ms/tok | `dSEQ%` | `dGEMM%` | `OFF` drift% | Repeatable Win (`SEQ`/`GEMM`) |
|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 3 | 0 | 1 | `25.144` `[25.109, 25.179]` | `25.159` `[25.089, 25.228]` | `25.247` `[25.253, 25.241]` | 25.144 | 25.159 | 25.247 | +0.06% | +0.41% | 0.28% | No / No |
| 3 | 1 | 2 | `25.217` `[25.251, 25.183]` | `25.152` `[25.174, 25.130]` | `25.241` `[25.250, 25.233]` | 12.608 | 12.576 | 12.621 | -0.26% | +0.10% | 0.27% | Yes / No |
| 3 | 3 | 4 | `25.263` `[25.271, 25.255]` | `25.197` `[25.181, 25.214]` | `25.336` `[25.360, 25.313]` | 6.316 | 6.299 | 6.334 | -0.26% | +0.29% | 0.06% | Yes / No |
| 7 | 0 | 1 | `44.094` `[44.086, 44.101]` | `43.881` `[43.877, 43.886]` | `44.082` `[44.059, 44.105]` | 44.094 | 43.881 | 44.082 | -0.48% | -0.03% | 0.03% | Yes / No |
| 7 | 3 | 4 | `44.283` `[44.281, 44.284]` | `44.084` `[44.068, 44.099]` | `44.202` `[44.216, 44.188]` | 11.071 | 11.021 | 11.050 | -0.45% | -0.18% | 0.01% | Yes / Yes |
| 7 | 7 | 8 | `44.542` `[44.533, 44.552]` | `44.398` `[44.418, 44.378]` | `44.483` `[44.506, 44.460]` | 5.568 | 5.550 | 5.560 | -0.32% | -0.13% | 0.04% | Yes / Yes |
| 15 | 0 | 1 | `65.562` `[65.568, 65.556]` | `65.817` `[65.829, 65.805]` | `65.781` `[66.000, 65.562]` | 65.562 | 65.817 | 65.781 | **+0.39%** | **+0.33%** | 0.02% | No / No |
| 15 | 7 | 8 | `66.133` `[66.139, 66.128]` | `66.350` `[66.354, 66.346]` | `66.297` `[66.450, 66.144]` | 8.267 | 8.294 | 8.287 | **+0.33%** | **+0.25%** | 0.02% | No / No |
| 15 | 15 | 16 | `66.909` `[67.013, 66.804]` | `66.880` `[66.840, 66.920]` | `66.745` `[66.959, 66.530]` | 4.182 | 4.180 | 4.172 | -0.04% | -0.24% | 0.31% | No / Yes |
| 31 | 0 | 1 | `89.135` `[89.142, 89.129]` | `89.928` `[89.893, 89.963]` | `89.772` `[89.821, 89.722]` | 89.135 | 89.928 | 89.772 | **+0.89%** | **+0.71%** | 0.02% | No / No |
| 31 | 15 | 16 | `90.405` `[90.532, 90.279]` | `90.753` `[90.745, 90.762]` | `90.559` `[90.547, 90.572]` | 5.650 | 5.672 | 5.660 | **+0.39%** | **+0.17%** | 0.28% | No / No |
| 31 | 31 | 32 | `91.316` `[91.350, 91.283]` | `91.531` `[91.532, 91.530]` | `91.063` `[91.071, 91.055]` | 2.854 | 2.860 | 2.846 | +0.23% | -0.28% | 0.07% | No / Yes |
| 63 | 0 | 1 | `192.886` `[192.844, 192.928]` | `193.320` `[193.393, 193.247]` | `193.192` `[193.260, 193.125]` | 192.886 | 193.320 | 193.192 | **+0.23%** | **+0.16%** | 0.04% | No / No |
| 63 | 31 | 32 | `195.650` `[195.686, 195.614]` | `195.539` `[195.628, 195.451]` | `195.245` `[195.199, 195.290]` | 6.114 | 6.111 | 6.101 | -0.06% | -0.21% | 0.04% | Yes / Yes |
| 63 | 63 | 64 | `197.458` `[197.503, 197.414]` | `196.688` `[196.746, 196.629]` | `195.844` `[196.078, 195.610]` | 3.085 | 3.073 | 3.060 | -0.39% | **-0.82%** | 0.05% | Yes / Yes |

### 4.2 `Qwen4-35B-A3B` 4-die TP4 (`-sm tensor`, 6-arm ABBA, `peak <= 669.0 W / 52.0 C`)

(Note: `K=63 acc=63` steps grow `pos` from `256` to `1,024` across 12 rolling steps, crossing a `pos > 512` KV/FA dispatch bucket on TP4 and raising step time from `~192` to `240.6 ms` identically across `OFF`, `SEQ`, and `GEMM`; within-cell A/B parity is unaffected.)

| `K` | `acc` | `n_r` | `OFF` ms/step (`[1, 2]`) | `SEQ` ms/step (`[1, 2]`) | `GEMM` ms/step (`[1, 2]`) | `OFF` ms/tok | `SEQ` ms/tok | `GEMM` ms/tok | `dSEQ%` | `dGEMM%` | `OFF` drift% | Repeatable Win (`SEQ`/`GEMM`) |
|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 3 | 0 | 1 | `27.159` `[27.217, 27.101]` | `27.144` `[27.105, 27.183]` | `27.329` `[27.249, 27.409]` | 27.159 | 27.144 | 27.329 | -0.05% | +0.63% | 0.43% | No / No |
| 3 | 1 | 2 | `27.182` `[27.340, 27.025]` | `27.172` `[27.110, 27.234]` | `27.338` `[27.337, 27.340]` | 13.591 | 13.586 | 13.669 | -0.04% | +0.57% | 1.16% | No / No |
| 3 | 3 | 4 | `27.382` `[27.250, 27.515]` | `27.469` `[27.591, 27.347]` | `27.344` `[27.329, 27.359]` | 6.846 | 6.867 | 6.836 | +0.32% | -0.14% | 0.97% | No / No |
| 7 | 0 | 1 | `39.306` `[39.292, 39.320]` | `39.214` `[39.079, 39.349]` | `39.270` `[39.300, 39.240]` | 39.306 | 39.214 | 39.270 | -0.23% | -0.09% | 0.07% | No / No |
| 7 | 3 | 4 | `39.348` `[39.366, 39.329]` | `39.310` `[39.352, 39.268]` | `39.365` `[39.377, 39.354]` | 9.837 | 9.828 | 9.841 | -0.10% | +0.05% | 0.09% | Yes / No |
| 7 | 7 | 8 | `39.831` `[39.667, 39.995]` | `39.465` `[39.403, 39.527]` | `39.322` `[39.283, 39.361]` | 4.979 | 4.933 | 4.915 | -0.92% | -1.28% | 0.82% | Yes / Yes |
| 15 | 0 | 1 | `58.822` `[59.092, 58.551]` | `58.614` `[58.638, 58.590]` | `58.854` `[58.890, 58.817]` | 58.822 | 58.614 | 58.854 | -0.35% | +0.05% | 0.92% | No / No |
| 15 | 7 | 8 | `59.385` `[59.428, 59.342]` | `59.155` `[58.975, 59.334]` | `59.278` `[59.189, 59.367]` | 7.423 | 7.394 | 7.410 | -0.39% | -0.18% | 0.14% | Yes / No |
| 15 | 15 | 16 | `59.903` `[59.801, 60.006]` | `59.563` `[59.354, 59.772]` | `59.795` `[59.647, 59.943]` | 3.744 | 3.723 | 3.737 | -0.57% | -0.18% | 0.34% | Yes / Yes |
| 31 | 0 | 1 | `87.547` `[87.474, 87.620]` | `88.057` `[88.207, 87.908]` | `88.019` `[87.914, 88.123]` | 87.547 | 88.057 | 88.019 | **+0.58%** | **+0.54%** | 0.17% | No / No |
| 31 | 15 | 16 | `88.938` `[89.191, 88.686]` | `88.647` `[88.599, 88.694]` | `88.791` `[88.761, 88.821]` | 5.559 | 5.540 | 5.549 | -0.33% | -0.17% | 0.57% | No / No |
| 31 | 31 | 32 | `89.913` `[90.044, 89.782]` | `90.174` `[90.244, 90.103]` | `89.963` `[90.060, 89.866]` | 2.810 | 2.818 | 2.811 | +0.29% | +0.06% | 0.29% | No / No |
| 63 | 0 | 1 | `189.571` `[189.623, 189.519]` | `190.135` `[190.105, 190.165]` | `190.274` `[189.770, 190.777]` | 189.571 | 190.135 | 190.274 | **+0.30%** | **+0.37%** | 0.05% | No / No |
| 63 | 31 | 32 | `192.413` `[191.898, 192.928]` | `192.818` `[192.051, 193.585]` | `192.790` `[192.946, 192.633]` | 6.013 | 6.026 | 6.025 | +0.21% | +0.20% | 0.54% | No / No |
| 63 | 63 | 64 | `240.600` `[240.446, 240.754]` | `240.460` `[240.658, 240.262]` | `240.388` `[240.113, 240.664]` | 3.759 | 3.757 | 3.756 | -0.06% | -0.09% | 0.13% | No / Yes |

### 4.3 `Qwen3.8-27B` 1-die (GPU 3, 4-arm ABBA `OFF -> GEMM -> GEMM -> OFF`, `peak <= 547.4 W / 78.0 C`)

(`GEMM` mode pre-dispatches `kernel_gdn_compact_commit_64x64` unconditionally, early-exiting for `n_r < 16`. A separate single clean `seq_1` arm in `runs/c14/matrix/bench_qwen38_1d_seq_1.json` without `commit_64x64` scored `K=7: 208.110 / 208.292 / 208.467` (`+0.08% / +0.07% / -0.06%`), `K=15: 319.404 / 320.204 / 321.121` (`-0.03% / -0.09% / -0.08%`), `K=31: 336.765 / 337.716 / 339.617` (`+0.14% / -0.06% / -0.03%`), and `K=63: 512.660 / 514.875 / 517.618 ms` (`+0.39% / +0.21% / +0.10%` vs `OFF`).)

| `K` | `acc` | `n_r` | `OFF` ms/step (`[1, 2]`) | `GEMM` ms/step (`[1, 2]`) | `OFF` ms/tok | `GEMM` ms/tok | `dGEMM%` | `OFF` drift% | Repeatable Win |
|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| 3 | 0 | 1 | `83.605` `[83.668, 83.542]` | `83.610` `[83.665, 83.555]` | 83.605 | 83.610 | +0.01% | 0.15% | No |
| 3 | 1 | 2 | `83.694` `[83.641, 83.747]` | `83.691` `[83.697, 83.686]` | 41.847 | 41.846 | -0.00% | 0.13% | No |
| 3 | 3 | 4 | `83.883` `[83.953, 83.813]` | `83.938` `[83.946, 83.930]` | 20.971 | 20.985 | +0.07% | 0.17% | No |
| 7 | 0 | 1 | `207.946` `[207.884, 208.008]` | `208.329` `[208.362, 208.296]` | 207.946 | 208.329 | **+0.18%** | 0.06% | No |
| 7 | 3 | 4 | `208.154` `[208.161, 208.148]` | `208.558` `[208.588, 208.528]` | 52.039 | 52.139 | **+0.19%** | 0.01% | No |
| 7 | 7 | 8 | `208.596` `[208.625, 208.566]` | `208.840` `[208.833, 208.847]` | 26.075 | 26.105 | **+0.12%** | 0.03% | No |
| 15 | 0 | 1 | `319.490` `[319.476, 319.505]` | `319.818` `[319.834, 319.803]` | 319.490 | 319.818 | +0.10% | 0.01% | No |
| 15 | 7 | 8 | `320.494` `[320.456, 320.531]` | `320.196` `[320.250, 320.142]` | 40.062 | 40.025 | -0.09% | 0.02% | Yes |
| 15 | 15 | 16 | `321.377` `[321.441, 321.313]` | `320.915` `[320.924, 320.907]` | 20.086 | 20.057 | -0.14% | 0.04% | Yes |
| 31 | 0 | 1 | `336.294` `[336.282, 336.306]` | `337.110` `[337.067, 337.153]` | 336.294 | 337.110 | **+0.24%** | 0.01% | No |
| 31 | 15 | 16 | `337.905` `[337.921, 337.889]` | `337.913` `[338.004, 337.823]` | 21.119 | 21.120 | +0.00% | 0.01% | No |
| 31 | 31 | 32 | `339.728` `[340.124, 339.332]` | `338.328` `[338.349, 338.308]` | 10.617 | 10.573 | -0.41% | 0.23% | Yes |
| 63 | 0 | 1 | `510.650` `[510.558, 510.743]` | `513.138` `[513.042, 513.234]` | 510.650 | 513.138 | **+0.49%** | 0.04% | No |
| 63 | 31 | 32 | `513.774` `[513.841, 513.707]` | `514.654` `[514.614, 514.694]` | 16.055 | 16.083 | **+0.17%** | 0.03% | No |
| 63 | 63 | 64 | `517.125` `[516.938, 517.312]` | `515.283` `[515.516, 515.050]` | 8.080 | 8.051 | -0.36% | 0.07% | Yes |

Key takeaway: On the heaviest scalar-GDN model (`Qwen3.8-27B`, 48 GDN layers x 48 V-heads), the prototype's split-`sub==0` store + runtime `compact_mode`/`gemm_done` bloat + unconditional `commit_64x64` dispatch added `+2.49 ms` at `T=64 acc=0` (`+2.01 ms` in `SEQ`), offsetting `-4.33 ms` of `GEMM` replay savings down to `-1.84 ms` (`-0.36%`) at 100% acceptance. Section 3.1 proves that even after removing all prototype overhead (`merged` or zero-store `noU`), the `K=63` ceiling remains only `-0.69%` at 100% acceptance and `-0.32%` at 50% acceptance.

---

## 5. Live `llama-server` Paired Alternating ABBA (`coding`, `code_edit`, `low_reuse`)

All live runs used the identical `llama-server` binary toggled solely via `TOSH_GDN_COMPACT_REPLAY=0|1` in 4-arm alternating `OFF_1 -> ON_1 -> ON_2 -> OFF_2` order through `tools/bellows-gpu-run` (`--cool-to 48..55`, `--power-log`, `0` guard trips), separating ordinary coding (`coding`), copy-rich refactoring (`code_edit`), and low-reuse prose (`low_reuse`), greedy `--temp 0 --top-k 1 --seed 42`.

| Config (Model, Placement, Drafter, Mode) | Workload | Draft Acc (ON) | `OFF` ms/tok (`[1, 2]`) | `ON` ms/tok (`[1, 2]`) | Delta% | `OFF` drift% | Greedy SHA Exact | Peak Power / Temp |
|---|---|---|---:|---:|---:|---:|---|---|
| `Qwen4-35B-A3B` 1-die, `draft-mtp K=3` (`seq`, `n=192`) | `coding` | `132/177` (74.6%) | `12.067` `[12.221, 11.914]` | `11.967` `[11.973, 11.961]` | `-0.83%` (non-rep) | `2.54%` | Yes | `468.7 W / 56.0 C` |
| `Qwen4-35B-A3B` 1-die, `draft-mtp K=3` (`seq`, `n=192`) | `code_edit` | `139/162` (85.8%) | `10.953` `[10.964, 10.942]` | `10.958` `[11.016, 10.900]` | `+0.05%` | `0.20%` | Yes | `468.7 W / 56.0 C` |
| `Qwen4-35B-A3B` 1-die, `draft-mtp K=3` (`seq`, `n=192`) | `low_reuse` | `62/120` vs `48/89` | `14.927` `[15.025, 14.829]` | `15.151` `[15.186, 15.115]` | `+1.50%` (diverged) | `1.32%` | **No** (Fixture 1) | `468.7 W / 56.0 C` |
| `Qwen4-35B-A3B` 1-die, `ngram-simple K=63` (`TOSH_N_RS_SEQ=64`, `gemm`, `n=192`) | `coding` | `9/28` (32.1%) | `13.966` `[14.046, 13.887]` | `14.098` `[14.113, 14.083]` | **`+0.94%`** | `1.14%` | Yes | `477.8 W / 57.0 C` |
| `Qwen4-35B-A3B` 1-die, `ngram-simple K=63` (`TOSH_N_RS_SEQ=64`, `gemm`, `n=192`) | `code_edit` | `41/189` (21.7%) | `13.964` `[13.963, 13.965]` | `14.080` `[14.069, 14.091]` | **`+0.83%`** | `0.01%` | Yes | `477.8 W / 57.0 C` |
| `Qwen4-35B-A3B` 1-die, `ngram-simple K=63` (`TOSH_N_RS_SEQ=64`, `gemm`, `n=192`) | `low_reuse` | `0/0` (pure `T=1`) | `13.951` `[13.967, 13.934]` | `14.180` `[14.190, 14.170]` | **`+1.64%`** | `0.24%` | Yes | `477.8 W / 57.0 C` |
| `Qwen4-35B-A3B` TP4, `draft-mtp K=3` (`seq`, `n=192`) | `coding` | `133/174` (76.4%) | `16.571` `[16.531, 16.612]` | `16.421` `[16.430, 16.412]` | `-0.91%` | `0.49%` | Yes | `559.5 W / 46.0 C` |
| `Qwen4-35B-A3B` TP4, `draft-mtp K=3` (`seq`, `n=192`) | `code_edit` | `140/162` (86.4%) | `17.027` `[17.191, 16.862]` | `16.829` `[16.807, 16.852]` | `-1.16%` (`off2~on2`) | `1.93%` | Yes | `559.5 W / 46.0 C` |
| `Qwen4-35B-A3B` TP4, `draft-mtp K=3` (`seq`, `n=192`) | `low_reuse` | `72/140` vs `58/123` | `23.238` `[23.280, 23.195]` | `22.611` `[22.689, 22.533]` | `-2.70%` (diverged) | `0.37%` | **No** (tie-break) | `559.5 W / 46.0 C` |
| `Qwen3.8-27B` 1-die, `draft-dflash2 K=7` (`seq`, `n=128`) | `coding` | `90/157` (57.3%) | `45.572` `[45.585, 45.559]` | `45.537` `[45.547, 45.527]` | `-0.08%` | `0.06%` | Yes | `548.2 W / 78.0 C` |
| `Qwen3.8-27B` 1-die, `draft-dflash2 K=7` (`seq`, `n=128`) | `code_edit` | `83/131` (63.4%) | `41.751` `[41.748, 41.753]` | `41.752` `[41.750, 41.754]` | `+0.00%` | `0.01%` | Yes | `548.2 W / 78.0 C` |
| `Qwen3.8-27B` 1-die, `draft-dflash2 K=7` (`seq`, `n=128`) | `low_reuse` | `80/198` (40.4%) | `57.420` `[57.411, 57.429]` | `57.421` `[57.431, 57.412]` | `+0.00%` | `0.03%` | Yes | `548.2 W / 78.0 C` |

Note on `Qwen4-35B-A3B` TP4 `draft-mtp K=3`: although `coding` (`-0.91%`, `-0.15 ms/tok`) showed a sub-1% shift in live TP4 MTP3, the controlled TP4 matrix at `K=3` showed `-0.05% / -0.04% / +0.32%` (`0.00 ms` within `0.43%-1.16%` drift), and `low_reuse` on TP4 suffered a greedy trajectory divergence (`sha_eq = False`). On `Qwen3.8-27B` `DFlash2 K=7` (`0.01%-0.06%` drift, `384/384` exact greedy tokens), live latency was flat to within `0.035 ms/tok` (`-0.08% / +0.00% / +0.00%`). On wide `ngram-simple K=63` (`gemm`), all three workloads regressed (`+0.83%..+1.64%`), driven primarily by unconditional `commit_64x64` dispatch on `T=1` (`low_reuse`, `draft=0/0`) and low acceptance (`0.2-0.3` tokens/step).

---

## 6. Verification Record and First Mismatch Fixtures

### 6.1 Unit, Graph-Fusion, Architecture, Real-Model, Server, and Post-Revert Validation (All `MTL_DEBUG_LAYER=1`, 0 Warnings)

| Check | Scope & Mode | Result |
|---|---|---|
| Prototype `test-backend-ops -b MTL0 -o GATED_DELTA_NET -p "compact=1"` | 16 configs (`S=32/64/128`, `T=1..513`, `B=1/2`, `keep=0/1`, `chunk-64`) across `seq`, `suf`, `gemm` | **16/16 PASS** in all 3 modes; `th_max=1024` (`impl`/`lpr16`/`commit_64x64`), `512` (`chunk_fwd_h`), `hits > 0` |
| Prototype `test-metal-graph-optimize` (Sections 4b & 4c + full binary) | 8 compact fusion plans + 2-step `K=32, n_acc in {1,7,16,32}` fresh-prefix equivalence (`seq`, `gemm`, `GGML_METAL_FUSION_DISABLE=1`) | **PASS**; `max_diff <= 2.98e-7` vs CPU; 2-step `vs_fresh (out <= 5.82e-10, st <= 4.66e-9)`, `vs_existing = 0.00e+00` (`seq`) / `4.66e-10` (`gemm`) |
| Prototype `test-llama-archs` (1-die GPU 3 + 4-die TP4 `Meta`) | Scalar GDN (`qwen35`, `qwen35moe`, `qwen4exp`, `nemochonk`) + KDA controls (`bailingmoe3`, `kimi-linear`, `kimi-k3`, `kimi-k31`, `glm5-next`) | **9/9 PASS** 1-die (`rs_compact=true` on `qwen4exp`/`nemochonk`, `false` on all 5 KDA arches) + **28/28 PASS** 4-die TP4 (`Meta` `new_u` `AXIS_1` split, `NMSE 8.18e-7`) |
| Prototype Kill-the-Mutant | Flipped `u_t -> -u_t` in `kernel_gated_delta_net_lpr` compact loop (`gated_delta_net.metal`) | **KILLED:** 9/16 `compact=1` tests failed immediately (`ERR = 1.31e-6..0.467 > 1e-7`); reverted and re-verified 16/16 PASS |
| Real-model dense `Qwen3.8-27B` (`c14_real_harness --mode verify`, `MTL_DEBUG_LAYER=1`) | 4-die TP4 `coding` `gemm` (`runs/c14/verify_qwen38_tp4_gemm_coding.json`, `status=ok`, `52.0 C / 747.5 W`, 0 Metal warnings); 1-die `coding` `gemm` (`verify_qwen38_1d_gemm_coding.json`, earlier harness build without `S` extraction) | **TP4: `all_pass = true`:** 15/15 greedy exact vs BOTH fresh & OFF (`worst on_vs_off KL = 7.75e-6`), all 48 GDN layers FP32 `S` extracted (`S_on_vs_off rel_l2 = 1.07e-5..4.13e-5`, `1.59e-5` @ `K=63 acc=63`; batch-matched `S_on_vs_fresh rel_l2 = 1.16e-5..4.14e-5`, partial-accept up to `5.62e-4` matching `OFF`), slot reuse OK (`1.51e-4`), pending `n_r=8` save/restore **`0.000e+00` bit-exact**, cross-mode rejected (`24960 != 12480`), EOS `29/29` exact. **1-die:** 15/15 greedy exact (`worst KL = 1.10e-5`, EOS `29/29`, cross-mode rejected); 1-die `verify` with `S` extraction hit the `82.0 C` dense-27B thermal guard and was quarantined/excluded |
| Real-model MoE `Qwen4-35B-A3B` (`c14_real_harness --mode verify`, `MTL_DEBUG_LAYER=1`) | 1-die (`verify_qwen4_1d_gemm_coding.json`) & 4-die TP4 (`verify_qwen4_tp4_gemm_coding.json`), `coding` `gemm`, 0 Metal warnings | **1-die (`all_pass = true`):** 15/15 greedy exact vs OFF (`on_vs_off_s2 KL <= 7.77e-9`), `S_on_vs_off rel_l2 = 1.15e-5..2.94e-5` on 13/15 cells, with 1-ULP MoE router shifts on 2 cells (`K=15 acc=15` `S rel_l2 = 9.44e-3`, `fin max_abs = 0.418`, `fin KL = 8.46e-7`; `K=63 acc=31` `S rel_l2 = 4.22e-3`, `fin KL = 3.52e-7`); slot reuse OK (`3.91e-4`), save/restore **`0.000e+00`**, cross-mode rejected (`16640 != 8320`), EOS `33/33` exact. **TP4 (`15/15` cells `ok = true`, `all_pass = false` strictly on save/restore threshold):** 15/15 greedy exact vs OFF (`on_vs_off_s2 KL <= 2.37e-7`), `S_on_vs_off rel_l2 = 4.73e-5..5.00e-4` on 14/15 cells (`3.61e-3` on `K=63 acc=31`), slot reuse OK (`4.17e-4`), cross-mode rejected, EOS `33/33` exact, pending `n_r=8` save/restore matched top-1 (`top1 = 1`) with `max_abs = 3.91e-4 > 1e-4` harness cutoff (MoE TP4 reduction jitter; dense `Qwen3.8-27B` TP4 proved `0.000e+00` Meta pending serialization) |
| Prototype live `llama-server` (`Qwen4-35B-A3B` MTP `K=3`, `-np 2`, `MTL_DEBUG_LAYER=1`) | `runs/c14/live_verify/server_verify_qwen4_mtp3.json`: EOS, concurrent `-np 2` + slot reuse, `/slots/0` save/erase/restore, `tools/kl/kl_check.py` (3 prompts x 32 tok, `top_k=20`) | `rs_compact=true` & `GDN compact replay active` logged; `0` Metal warnings; EOS exact (`OK`); `s0`, `s1`, `s0_reuse` all `48/48` exact (`OFF == ON`); save/restore `32/32` exact; **`kl_score`: `mean_kl = 2.79e-9, p99_kl = 6.95e-8, max_tv = 9.07e-5, top1 = 100.00%` (96/96)**; **`kl_align`: `mean_kl = 2.72e-9, p99_kl = 5.11e-8, max_tv = 1.39e-4, top1 = 100.00%` (96/96)**. **Caveats recorded in raw artifacts:** (a) script check `np2_s1_matches_s0_reuse` recorded `False` (`all_pass = false`) because concurrent `B=2` `s1` vs solo `B=1` `s0_reuse` diverges at token 1 identically in baseline `OFF` on batch-sensitive MoE (`off s1 == on s1` is `True` 48/48, while `off s1 != off s0_reuse`); (b) an earlier `kl_extend.json` probe (comparing multi-token prompt-extend chunks against `T=1..4` MTP ref) failed `max_tv` (`0.0551 > 0.05`, `top1 = 93.3%`, MoE `mul_mm` vs `mul_mv` batch skew) |
| Clean reverted tree (`391e04d`, `MTL_DEBUG_LAYER=1`, 0 warnings) | `test-backend-ops -b MTL0 -o GATED_DELTA_NET -p "n_pend="`, `test-metal-graph-optimize`, `test-c`, `git diff --check` | **`18/18` PASS**, **`test-metal-graph-optimize` ALL OK**, **`test-c` PASS**, `git diff --check` clean, 0 non-ASCII bytes in changed repo files |

### 6.2 First Mismatch Fixtures

1. **Fixture 1 (Live `OFF` vs `ON` Greedy Divergence on Sparse MoE - Real CompactGDN Tie-Break):**
   - **Setup:** `Qwen4-35B-A3B-UD-Q4_K_M`, 1-die GPU 3 (`GGML_METAL_DEVICE_INDEX=3`), `llama-server -ngl 99 -fa 1 -c 4096 -np 1 --spec-type draft-mtp --spec-draft-n-max 3`, greedy (`temperature=0.0, top_k=1, seed=42`), `TOSH_GDN_COMPACT_REPLAY=0` vs `=1` (`TOSH_GDN_COMPACT_MODE=seq`).
   - **Prompt (`low_reuse`):** `"Write a concise, original historical essay comparing how maritime chronometers, telegraph cables, and geostationary satellites each transformed global cartography and financial clearing between 1760 and 1980. Avoid lists, tables, or repeated phrasing.\n\n"` (preceded by `"Hello"`, `n_predict=8`).
   - **Exact First Mismatch:** Generated token index **`56`** (after identical 56-token prefix ending in `"...Each innovation fundamentally altered the relationship between"`):
     - `OFF` (existing `rs_replay`): token **`3433`** (`" space"`, `logprob = -0.6189`), runner-up `6745` (`" physical"`, `logprob = -0.8400`).
     - `ON` (CompactGDN `seq`): token **`6745`** (`" physical"`, `logprob = -0.6811`), runner-up `3433` (`" space"`, `logprob = -0.7672`).
   - **Mechanism:** `ls = fma(k, u, ls * alpha)` in CompactGDN (plus caching `u_t` computed with unnormalized `kv * k_n` instead of recomputing `s_k` from stored normalized `k_t`) differs by ~1 ULP (`~1e-7`) from existing `rs_replay`. On dense `Qwen3.8-27B` this stays `<= 1.2e-2` in logits (`0` greedy flips across all 15 controlled cells on both 1-die & TP4 and all 384 live `DFlash2` tokens). On 256-expert top-8 MoE `Qwen4-35B-A3B`, a 1-ULP hidden-state delta can cross a top-8 router boundary, shifting a near-50/50 token pair by `~0.15-0.30` in logprob and flipping the greedy branch. Deterministic within each arm (`off_1 == off_2`, `on_1 == on_2`). Captured in git-ignored `runs/c14/first_mismatch_fixture_live_lowreuse.json`.

2. **Fixture 2 (Batch-Kernel `T >= 16` vs Fresh `T = 1` Divergence - Shared by BOTH Existing `rs_replay` and CompactGDN):**
   - **Setup:** `Qwen4-35B-A3B-UD-Q4_K_M`, 1-die GPU 3, `runs/c14/c14_real_harness --mode verify --prompt-kind coding` (`P = 123`), `K = 31, acc = 31` (`T = 32`).
   - **Exact First Mismatch vs `T = 1` fresh decode:** Step `32`: BOTH existing `rs_replay` (`off_vs_fresh_s2_max_abs = 0.825161`) and CompactGDN (`on_vs_fresh_s2_max_abs = 0.824968`, `kl = 0.0261`) diverge identically from `T = 1` fresh decode while agreeing with each other (`on_vs_off_s2_max_abs = 0.000410`, `KL = 1.11e-9`, `greedy_vs_off_ok = true`) and agreeing with batch-matched fresh replay (`T = 32`, `S rel_l2 = 2.21e-5`, `KL = 1.11e-9`). Cause: `bellows-llama` switches from wave64 `mul_mv` (`T <= 8`) to tiled FP16 `mul_mm` (`T >= 16`), perturbing top-8 MoE expert routing identically in both arms.

3. **Dense Model Zero-Mismatch Confirmation:** On `Qwen3.8-27B` (dense, 48 GDN layers), **zero greedy mismatches** occurred across all 15 controlled width-by-rejection cells (`K = 3..63` x `acc = 0, K/2, K`) against BOTH fresh `T = 1` and existing `rs_replay` on both 1-die and 4-die TP4, and **zero greedy mismatches** across all 384 live `DFlash2 K=7` tokens (`coding`, `code_edit`, `low_reuse`).

---

## 7. Conditions That Would Re-Open C14

Skeleton profiling (`runs/c14/microbench_clean_aba.txt`) already showed how to shrink CompactGDN's forward `u_t` store overhead by 88% (merging `u_t` into the existing post-`y` `if (sub == 0)` block, keeping `compact_mode`/`gemm` out of `lpr16`'s VGPR live range, and gating `commit_64x64` strictly to `n_r >= 16`). Even with that fix (or at literal `0.00 ms` store cost), Bellows' fused in-register `lpr16` replay leaves `< 0.7%` end-to-end headroom at `K <= 63`. CompactGDN (archived in `runs/c14/c14_compact_gdn_prototype.patch`) would therefore only become worth revisiting if **both** of the following hold simultaneously:
1. A future Bellows speculative drafter routinely verifies and accepts **`n_r >= 64..128`** tokens per step (e.g., long copy-heavy edit trees or speculative suffixes), AND
2. GDN replay grows to a **`>= 5-10%`** share of full step time (e.g., smaller linear/MoE compute per token or substantially larger recurrent state per layer).
