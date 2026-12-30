# Bellows T4 Report - Mixed-Precision Burn Training on Vega II (gfx906)

## Executive Verdicts

1. **T4a (Hardware Ceilings & Strict-FP32 Accumulation Verification): Apple `MPS_F16` Uses Strict FP32 Accumulation on `gfx906` (`17.62 TF/s` Effective Linear Suite vs `11.02 TF/s` `MPS_F32`).**
   - Non-foldable `gfx906` ALU micro-probes on headless Vega II `0x0000000100000c47` (`runs/t4/probe_f16_*.mm`) measured: `alu_f32 = 12.69 TF/s`, `alu_dot2_f32_a = 17.26 TF/s` (`V_DOT2_F32_F16`), and `alu_pk_f16 = 23.22 TF/s` (`V_PK_FMA_F16`).
   - A `K=8192` cancellation/overflow probe (`+65536 - 65536 + 12.0 = 12.0000` exact across `NN`, `NT`, and `TN` layouts) proved that Apple `MPSMatrixMultiplication` (`MPSDataTypeFloat16`) accumulates strictly in FP32 internally on `gfx906` (no FP16 accumulator overflow or precision collapse).
   - Keeping activations resident in native FP16 (eliminating T2's rejected per-GEMM F32->F16 staging casts), storing transposed `W_T_f16` (`fc1 NT` `19.7 TF/s`, `dX NN` `16.2 TF/s`), using batched `MPS_F16` Split-K (`sk=8/16`, `qkvo_dw = 18.98 TF/s`, `lm_dw = 14.55 TF/s`), and fusing QKV projections (`21.22 TF/s` fwd, `21.07 TF/s` dX) cut isolated 75-GEMM linear time at `B=64, T=128, D=512` from `56.73 ms` (`11.02 TF/s`) to **`35.47 ms` (`17.62 TF/s` effective)**.

2. **T4b (Production Architecture & Unconfounded Headline Win): `62.61 ms/step` (`10.393 TFLOP/s`, `130,852 targets/s`, `-636 MiB` VRAM, `-27 W` Lower Power) at `B=64, T=128, D=512`.**
   - Implemented an opt-in, strictly reversible mixed-precision and fused wave64 Metal stack (`crates/bellows-metal/src/kernels/t4_ops_w64.metal`, 43 `MTLMathModeSafe` pipelines all audited `th_width = 64, th_max = 512..1024`, zero VGPR spills; `crates/bellows-train/src/metal_t4.rs`; `--precision fp32|amp-fp16`, `--ln-backend stock|metal`, `--gelu-backend stock|metal`, `--loss-scale off|dynamic|fixed:<N>`). Defaults remain `fp32` / `stock` with zero regression to T0-T5.
   - **Zero standalone cast kernels inside Transformer blocks:** FP32->FP16 conversion is fused into LayerNorm output (`ln1`, `ln2`), FP16->FP32 conversion + bias add into `w_o` and `fc2` epilogues, and FP32 accumulation into Split-K `dW` / bias-grad reductions.
   - **Strict FP32 protection for numerically sensitive paths:** residual stream additions, LayerNorm statistics & `dgamma/dbeta`, attention softmax / `LSE` / `O_f32` (`D_i`) / QKV bias reductions, final `ln_f`, `lm_head` logits (`0.86 ms` total), `CrossEntropyLoss`, global grad norm, dynamic `GradScaler`, master weights, and `AdamW` `m1/m2` moments remain strictly FP32.
   - Across **3 matched alternating fresh-process rounds** on the identical release binary at `B=64, T=128, D=512, H=16, F=2048, L=4` (uninterrupted, uninstrumented, `--cool-to 62`, single Vega II die `0x0000000100000c47` corroborated):
     - **Stock WGSL (`b64_d512_stock.json`):** `366.51 ms/step`, `22,351 targets/s`, `1.775 TFLOP/s`, `+2,674.5 MiB`.
     - **Arm A - T5c Strict FP32 (`r1..r3`):** **`94.25 ms/step`** (`[94.16, 94.15, 94.45]`, spread `0.29 ms`), `86,914 targets/s`, `6.904 TFLOP/s`, `+2,320.3 MiB`, `PG2R p90 = 361 W`.
     - **Arm B - Unconfounded FP32 + Metal LN/GELU Control (`r1..r3`):** **`84.45 ms/step`** (`[84.42, 84.36, 84.58]`, spread `0.23 ms`), `97,001 targets/s`, **`7.705 TFLOP/s`** (`54.3%` of Vega II's `14.2 TF/s` FP32 peak end-to-end), `+2,626.9 MiB`, `PG2R p90 = 373 W` (`-9.80 ms` pure Metal LN+GELU fusion gain in strict FP32).
     - **Arm C - T4 Native AMP-FP16 (`r1..r3`):** **`62.61 ms/step`** (`[62.69, 62.54, 62.59]`, spread **`0.16 ms`** = `0.26%`), **`130,852 targets/s`**, **`10.393 TFLOP/s` end-to-end**, **`+1,684.3 MiB`** (`-636.0 MiB` vs T5c, `-942.6 MiB` vs FP32 control, `-990.2 MiB` vs stock), **`PG2R p90 = 335 W`** (`-27 W` vs T5c, `-38 W` vs FP32 control -> `1.63x` higher performance per watt).
     - **Speedups:** **`5.85x`** vs stock WGSL, **`1.93x`** vs T3 MPS (`121.03 ms`), **`1.51x` (`-31.64 ms`)** vs T5c FP32, and **`1.35x` (`-21.84 ms`)** pure native-FP16 gain over the unconfounded FP32 + Metal LN/GELU control.

3. **T4c (Hardware Attribution, Scaling & Memory Pressure): `99.70%` Wall Accounted; Up to `11.320 TFLOP/s` and `-5.62 GiB` VRAM Savings at `(B=128, T=512)`.**
   - Hardware Metal CB timeline tracing (`+0.31 ms / +0.49%` overhead, `0 / 2,192` missing GPU timestamps) accounts for `62.55 ms` of `62.74 ms` (`+0.19 ms` unexplained): `gpu_union = 55.93 ms` (`11.63 TF/s` pure GPU), linear GEMMs + bias grads dropped `58.80 -> 39.28 ms` (`50 -> 34` CBs, `1.50x`), LN dropped `~14.2 -> 2.43 ms`, GELU dropped `~2.84 -> 1.22 ms`, `wgpu_work` fell to `3.77 ms` (`6.0%` of step), while Burn's post-readback `adamw` CPU-encode idle bubble (`~5.8 ms` of `6.63 ms` total idle gap) is now the single largest remaining non-GEMM overhead (`10.6%` of step).
   - Transfers cleanly across all large widths, contexts, and memory-pressure shapes (`0` fallbacks, `0` contiguous copies):
     - `B=32, D=512`: `53.97 -> 44.89 ms` (`1.20x` vs T5c, `4.69x` vs stock, `-184 MiB`).
     - `B=64, D=128`: `31.98 -> 23.74 ms` (`1.35x` vs T5c, `2.20x` vs stock, `345,000 targets/s`, `-104 MiB`).
     - `B=8, D=128`: **`stock` WGSL still wins (`20.18 ms`)** vs AMP-FP16 (`23.83 ms`, `-67.5 MiB`) vs T5c (`30.93 ms`), preserving the small-shape dispatch boundary.
     - Held-out 8,192-target sequence sweep (`D=512`): `(128, 64)` `90.83 -> 59.16 ms` (`1.54x`, `10.781 TF/s`), `(32, 256)` `101.05 -> 69.43 ms` (`1.46x`), `(16, 512)` **`109.05 -> 77.75 ms` (`1.40x` vs T5c, `2.72x` vs T3 MPS `211.52 ms`, VRAM flat at `+1,686 MiB` = `-3,570 MiB` vs T3 MPS)**.
     - Memory-pressure sweep (`D=512, L=4`): `(B=128, T=128)` `214.18 -> 115.33 ms` (**`1.86x`**, `142,063 targets/s`, **`11.284 TFLOP/s`**, `-1.27 GiB`); `(B=32, T=512)` `242.20 -> 144.55 ms` (**`1.68x`**, `-1.27 GiB`); `(B=64, T=512)` `484.55 -> 324.81 ms` (`1.49x`, `-2.68 GiB`); `(B=128, T=512)` (`65,536` targets/step) **`864.08 -> 514.47 ms` (`1.68x`, `11.320 TFLOP/s`, `+17,026 -> +11,275 MiB` = `-5.62 GiB` / `-33.8%` VRAM)**.

4. **T4d (Numerical Fidelity, Convergence Parity & Root-Cause Diagnostics):**
   - **Two subtle FP16 numerical defects caught and fixed during Check 4 forensics:**
     1. *Key-bias (`w_k.bias`) FP16 rounding random walk:* Because `softmax(Q(K + b_k)^T) == softmax(QK^T)`, `dL / db_k == 0` identically. Computing `db_k` from post-quantization `dK_f16` and `D_i = dot(O_f16, dO_f16)` left a `~7.3e-8` spurious cancellation residual (`7.3x` above `adam.epsilon = 1e-8`), causing `w_k.bias` to random-walk to `1.75e-2` (`100x` FP32). Fusing strict-FP32 block-partial `db_q/k/v` directly from pre-quantization `dq/dk/dv` registers inside `t4_causal_attn_bwd_{dkv,dq}_f16` (removing 3 HBM passes, `-1.5 ms/step` faster) and preserving pre-quantization `O_f32` for `D_i = dot(O_f32, dO_f16)` dropped `w_k.bias` `adam_m1` **`600x`** (`7.29e-8 -> 1.23e-10`) and weight drift to `1.94e-4`, matching strict FP32 (`1.02e-10`, `2.00e-4`).
     2. *`lm_head` FP16 logit grid quantization:* Outputting `lm_head` through `MPS_F16` quantized logits in `[4, 8)` onto a `0.00390625` grid before `CrossEntropyLoss`. Keeping `ln_f` and `lm_head` strictly in FP32 eliminated logit quantization at only `0.86 ms/step` (`1.4%` of step).
   - **Correctness & convergence gates:**
     - Check 1 Causality (`AMP-FP16`, `MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1`): **PASS** (`0.0` forward/backward leakage, 0 Metal/shader warnings).
     - Check 2 Flex vs Vega Reference (`FP32 + Metal LN/GELU/T5c`, `MTL_DEBUG_LAYER=1`): **PASS** (`loss_diff = 4.77e-7`, `logits rel_l2 = 3.09e-7`, `worst_grad rel_l2 = 5.46e-7`, **`strict_e2e_elemwise = true, outliers = 0`**, 5-step `final_w_global_rel_l2 = 1.77e-7`).
     - Check 3 200-step Overfit (`AMP-FP16`): **PASS** (`5.516464 -> 0.059481`, `98.92%` reduction vs `>= 75%` gate, all finite).
     - **1,000-step TinyShakespeare Convergence (`AMP-FP16`, dynamic `GradScaler`):** **`val_bpb = 3.272420`** (`2.268269 nats`, `ppl = 9.663`, **`+0.000080 bpb`** vs strict FP32 `3.272340`, `0` overflows, scale cleanly grew `1024 -> 32768`).
     - **Fresh-process step-500->510 restart replay (`Check 4`):**
       - With deterministic WGSL reductions (`--features fusion,mps-linear`, `autotune=OFF`): **`0` differing bits across all 2,626,560 floats** (70 weights + 140 Adam moments) and all 10 steps (`loss` & `grad_norm` bit-exact).
       - With CubeCL `autotune=ON` (`--features fusion,autotune,mps-linear`, matched `--consume-grads --flush-step`): **10/10 steps `0.0` exact loss diff**, `max_grad_norm_abs_diff = 1.19e-7` (1 ULP), **`worst_weight_max_abs = 3.73e-9` (1 ULP)**, `worst_adam_m1 = 1.86e-9`, `worst_adam_m2 = 1.16e-10`, and `probe_logits_diff` `rel_l2 = 8.55e-7`, `elemwise_pass = true` (`max_elemwise_ratio = 0.293`); however, single-element `probe_logits max_abs = 1.27e-4` (up to `1.51e-3` when step-501 `CrossEntropyLoss` autotune flips `2 ULPs`) exceeds the unmodified strict-FP32 `1.0e-4` `max_abs` gate in `verify-restart` because a 1-ULP WGSL autotune flip crosses a single FP16 halfway rounding boundary across 262,144 probe logits. We preserved the strict-FP32 `1.0e-4` gate unmodified rather than weakening it.
     - **All 7 GPU adversarial & regression tests (`mps_linear_tests`, including live GPU `GradScaler` overflow injection & bit-identical skip/recovery, causal attention `Inf`/`NaN` isolation, and 43-PSO T4 + 20-PSO T5c audit under `MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1`) PASS 100%**, and all 8 `bellows-train` Cargo feature arms pass `fmt`, `clippy -D warnings`, and `cpu_tests` (26/26).

---

## 1. T4a - Hardware FP16 Probes and Accumulation Verification

Before touching Burn, standalone Metal micro-probes (`runs/t4/probe_f16_{gemm,v2,v3}.mm`, `probe_t4_{nonlin,attn_gelu}.mm`) established Vega II's real `gfx906` FP16 ceilings and verified Apple MPS FP16 numerical semantics via `GPUEndTime - GPUStartTime`:

| Probe / Workload (`B=64, T=128, D=512, F=2048, L=4`, `0x0000000100000c47`) | Measured Result | Engineering Implication |
| --- | ---: | --- |
| Non-foldable `gfx906` ALU FMA (`f32` / `dot2_f32_f16` / `pk_f16`) | `12.69 / 17.26 / 23.22 TF/s` | Real FP16/dot2 headroom is `1.36x-1.83x` over FP32 ALU |
| `MPS_F16 -> F16` `K=8192` cancellation (`+65536 - 65536 + 12.0`) (`NN, NT, TN`) | `12.0000` exact (`0.0` err) | **Proves Apple `MPS_F16` uses strict FP32 accumulation on all 3 layouts** |
| Isolated 75-GEMM linear suite: `MPS_F32` (T2 baseline) | `56.73 ms` (`11.02 TF/s`) | FP32 baseline (`624.92 GFLOP`) |
| Isolated 75-GEMM linear suite: Native `MPS_F16` + `W_T_f16` + Batched Split-K + Fused QKV | **`35.47 ms` (`17.62 TF/s`)** | **`1.60x` (`-21.26 ms`) pure linear GEMM gain; zero per-GEMM activation casts** |
| Fused Wave64 LayerNorm (`M=8192, D=512`, `9` LNs, `MTLMathModeSafe`) | FP32 `2.48 ms` / FP16-out `1.93 ms` | Replaces `~14.2 ms` WGSL LN (`5.7x-7.4x` faster) |
| Fused Wave64 GELU (`16.78M` x 4L, exact FP32 `erf`, `MTLMathModeSafe`) | FP32 `1.70 ms` / FP16-IO `1.02 ms` | Replaces `~2.84 ms` WGSL GELU (`1.7x-2.8x` faster) |
| Fused Causal Self-Attention FP16-IO / FP32-internal (`(64,128)` / `(16,512)`) | `7.43 ms` / `21.47 ms` | Matches/beats FP32 Metal (`7.92 / 23.28 ms`) while keeping Q/K/V/O native FP16 |

Key architectural decisions grounded in T4a:
1. **Store `W_T_f16` (`[d_out, d_in]`) when `d_out > d_in` (`fc1`):** Converts `fc1` forward from `NN` to `NT` (`19.7 TF/s`) and `fc1` `dX` from `NT` to `NN` (`16.2 TF/s`), avoiding Apple MPS's slower `NN` tall-skinny path.
2. **Batched `MPS_F16` Split-K for tall-K `dW` (`qkvo_dw`, `d128`):** Splits `M_tok` into `sk = 8` or `16` slices in a single batched `MPSMatrixMultiplication` (`18.98 TF/s` on `512x512`) followed by a coalesced FP16->FP32 reduction kernel (`t4_splitk_reduce_f16_to_f32_w64`, strict FP32 accumulation).
3. **Fused QKV + Causal Attention (`Autodiff` `Backward<B, 7>` / `<B, 4>`):** Packs `(Wq, Wk, Wv)` into `W_qkv_T [3D, D]` FP16, executes one `NT` GEMM (`21.22 TF/s`), splits `Q/K/V` + adds FP32 biases, runs FP16-IO/FP32-internal attention returning `O_f16` (for `w_o`) and `O_f32` (for exact `D_i`), and in backward fuses strict-FP32 QKV bias partial sums directly into `t4_causal_attn_bwd_{dkv,dq}_f16` while keeping `CausalLm` parameter names and checkpoint layout 100% compatible with T0-T5.

---

## 2. Headline 3-Arm Alternating Benchmark & Hardware Attribution (`B=64, T=128, D=512`)

### 2.1 Paired Alternating Fresh-Process Results (Uninterrupted, Uninstrumented, `--cool-to 62`)

All runs executed on the identical release binary (`--no-default-features --features fusion,autotune,mps-linear`) on corroborated single Vega II die `0x0000000100000c47` (`+0.0 MiB` on inactive headless dies; `single_die_corroborated = true`), with `0` fallbacks and `0` contiguous copies.

| Arm (`runs/t4/bench/b64_d512_*`) | Rounds (`ms/step`) | Mean (`ms`) | Spread (`ms`) | `fwd` / `bwd` med (`ms`) | `targets/s` | `TFLOP/s` | `0xc47` VRAM (`MiB`) | `PG2R` p90 (`W`) | Speedup vs Stock / T5c / FP32 Ctrl |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `stock` (WGSL baseline) | `[366.51]` | `366.51` | - | `121.22 / 240.01` | `22,351` | `1.775` | `+2,674.5` | `235.9` | `1.00x / - / -` |
| Arm A: `t5c` (`mps-splitk` + T5c, `r1..r3`) | `[94.16, 94.15, 94.45]` | `94.25` | `0.29` | `26.22 / 61.35` | `86,914` | `6.904` | `+2,320.3` | `361.4` | `3.89x / 1.00x / -` |
| Arm B: `fp32ctrl` (T5c + Metal LN/GELU, `r1..r3`) | `[84.42, 84.36, 84.58]` | `84.45` | `0.23` | `25.29 / 52.74` | `97,001` | `7.705` | `+2,626.9` | `372.9` | `4.34x / 1.12x / 1.00x` |
| **Arm C: `amp` (T4 Native AMP-FP16, `r1..r3`)** | **`[62.69, 62.54, 62.59]`** | **`62.61`** | **`0.16`** | **`18.26 / 37.51`** | **`130,852`** | **`10.393`** | **`+1,684.3`** | **`334.8`** | **`5.85x / 1.51x / 1.35x`** |

Notes:
- **Unconfounded decomposition:** Fusing LayerNorm + GELU in Metal in strict FP32 accounts for **`-9.80 ms`** (`94.25 -> 84.45 ms`, `1.12x`); native AMP-FP16 delivers an additional **`-21.84 ms`** (`84.45 -> 62.61 ms`, **`1.35x`**) while cutting VRAM by **`-942.6 MiB`** vs `fp32ctrl` (`-636.0 MiB` vs `t5c`) and cutting Duo A rail power by **`-27 W` vs `t5c` (`-38 W` vs `fp32ctrl`)**.
- **Why `fp32ctrl` uses `+306.6 MiB` more VRAM than `t5c`:** Stock `burn-fusion` can reuse/recompute intermediate elementwise views for stock `GELU`/`LayerNorm`, whereas custom `BellowsLinearBackend::bellows_gelu` / `bellows_layernorm` explicitly checkpoint FP32 inputs (`4 x 64 MiB = 256 MiB` for `fc1` output). Under `amp-fp16`, those saved activations are FP16 (`-942.6 MiB` vs `fp32ctrl`, `-636.0 MiB` vs `t5c`).
- **10-step loss trajectory parity (`B=64, D=512`):** `stock` step-10 loss = `6.771193`, `t5c` = `6.771204` (`max_diff = 1.05e-5`), `fp32ctrl` = `6.770822` (`3.72e-4`), `amp_r1` = `6.768863` (`2.33e-3`), `amp_r1` vs `amp_r3` `max_diff = 3.10e-5`.

### 2.2 Hardware Metal Command-Buffer Timeline Attribution (`GPUEndTime - GPUStartTime`)

| Command-Buffer / Stage Component (`B=64, T=128, D=512`) | T5c FP32 (`v2_all_trace.json`) | FP32 Control (`b64_d512_fp32ctrl_trace.json`) | **T4 AMP-FP16 (`b64_d512_amp_trace.json`)** | CBs / Step (FP32 Ctrl -> AMP) |
| --- | ---: | ---: | ---: | ---: |
| `mps_fwd` (FP32 linear fwd; `lm_head` only in AMP) | `18.67` | `18.57` | `0.30` | `25 -> 1` |
| `mps_bwd_pair_bias` (FP32 linear bwd+bias; `lm_head` only in AMP) | `40.61` | `40.23` | `0.56` | `25 -> 1` |
| `amp_linear_fwd` (`w_o`, `fc1`, `fc2` x 4L) | `0.00` | `0.00` | `10.21` | `0 -> 12` |
| `amp_linear_bwd` (`w_o`, `fc1`, `fc2` x 4L) | `0.00` | `0.00` | `19.88` | `0 -> 12` |
| `amp_qkv_fwd` (fused QKV `NT` x 4L) | `0.00` | `0.00` | `2.80` | `0 -> 4` |
| `amp_qkv_bwd` (fused dX `NN` + 3x Split-K dW x 4L) | `0.00` | `0.00` | `5.53` | `0 -> 4` |
| **Linear GEMM + Bias Grad Subtotal** | **`59.28`** | **`58.80`** | **`39.28`** | **`50 -> 34`** |
| `metal_attn_fwd` / `metal_attn_f16_fwd` (4L) | `2.09` | `2.12` | `2.11` | `4 -> 4` |
| `metal_attn_bwd` / `metal_attn_f16_bwd` (4L; AMP incl. FP32 QKV bias grad) | `6.02` | `5.80` | `6.73` | `4 -> 4` |
| `metal_ln_fwd` + `metal_ln_bwd` (9 LNs) | *(in `wgpu`)* | `0.74 + 2.03 = 2.77` | **`0.63 + 1.80 = 2.43`** | `18 -> 18` |
| `metal_gelu_fwd` + `metal_gelu_bwd` (4L) | *(in `wgpu`)* | `0.72 + 1.04 = 1.76` | **`0.55 + 0.67 = 1.22`** | `8 -> 8` |
| `metal_emb_bwd` (`tok_emb` backward) | `0.63` | `0.59` | `0.62` | `1 -> 1` |
| `wgpu_work` (residual adds, emb fwd, CE loss, global norm, AdamW GPU) | `19.87` | `5.61` | **`3.77`** | `131 -> 83` (`291` disp.) |
| `wgpu_empty_signal` (`interop.queue.submit([])`) | `0.00` | `0.01` | `0.00` | `170 -> 122` |
| GPU overlap (`gpu_sum - gpu_union`) | `-0.23` | `-0.20` | `-0.24` | - |
| **Total GPU Union (`gpu_union`)** | **`87.66`** | **`77.26`** | **`55.93`** | `386 -> 274` CBs |
| GPU idle gap (`gpu_span - gpu_union`, ~`5.8 ms` `adamw` CPU encode bubble) | `6.65` | `6.57` | `6.63` | - |
| Unexplained wall (`wall - gpu_span`) | `+0.21` | `+0.17` | `+0.19` | `99.70%` accounted |
| **Total Traced Steady Step Wall** | **`94.52`** | **`84.00`** | **`62.74`** | `0 / 2,192` missing TS |
| **Tracing Overhead (`traced - uninstr`)** | `-0.07 ms (-0.07%)` | `-0.37 ms (-0.44%)` | `+0.31 ms (+0.49%)` | Negligible |

---

## 3. Shape Transfer, Held-Out Sequence Control, and Memory-Pressure Sweep

### 3.1 Four T3 Shapes (`L=4, T=128`, Single Die `0x0000000100000c47` Corroborated, `0` Fallbacks)

| Shape (`B, T, D, H`) | Arm (`runs/t4/bench/`) | Steady (`ms`) | Speedup vs Stock / T5c / FP32 Ctrl | `fwd` / `bwd` med (`ms`) | `targets/s` | `TFLOP/s` | `0xc47` VRAM (`MiB`) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `B=64, D=512, H=16` | `stock` | `366.51` | `1.00x / - / -` | `121.22 / 240.01` | `22,351` | `1.775` | `+2,674.5` |
| `B=64, D=512, H=16` | `t5c` (`r1..r3`) | `94.25` | `3.89x / 1.00x / -` | `26.22 / 61.35` | `86,914` | `6.904` | `+2,320.3` |
| `B=64, D=512, H=16` | `fp32ctrl` (`r1..r3`) | `84.45` | `4.34x / 1.12x / 1.00x` | `25.29 / 52.74` | `97,001` | `7.705` | `+2,626.9` |
| `B=64, D=512, H=16` | **`amp` (`r1..r3`)** | **`62.61`** | **`5.85x / 1.51x / 1.35x`** | **`18.26 / 37.51`** | **`130,852`** | **`10.393`** | **`+1,684.3`** |
| `B=32, D=512, H=16` | `t5c` | `53.97` | `3.90x* / 1.00x / -` | `14.09 / 33.66` | `75,894` | `6.028` | `+1,175.0` |
| `B=32, D=512, H=16` | `fp32ctrl` | `48.92` | `4.31x* / 1.10x / 1.00x` | `13.59 / 28.93` | `83,722` | `6.650` | `+1,407.9` |
| `B=32, D=512, H=16` | **`amp`** | **`44.89`** | **`4.69x* / 1.20x / 1.09x`** | **`13.54 / 24.90`** | **`91,244`** | **`7.247`** | **`+991.3`** |
| `B=64, D=128, H=4` | `t5c` | `31.98` | `1.64x* / 1.00x / -` | `8.82 / 16.61` | `256,199` | `1.461` | `+403.0` |
| `B=64, D=128, H=4` | `fp32ctrl` | `27.78` | `1.88x* / 1.15x / 1.00x` | `8.64 / 12.51` | `294,920` | `1.682` | `+421.0` |
| `B=64, D=128, H=4` | **`amp`** | **`23.74`** | **`2.20x* / 1.35x / 1.17x`** | **`6.85 / 9.85`** | **`345,000`** | **`1.967`** | **`+299.3`** |
| `B=8, D=128, H=4` | **`stock` (winner)** | **`20.18`** | **`1.00x / 1.53x / 1.33x`** | **`4.93 / 8.73`** | **`50,733`** | **`0.289`** | `+132.3` |
| `B=8, D=128, H=4` | `t5c` | `30.93` | `0.65x / 1.00x / -` | `8.85 / 13.75` | `33,108` | `0.189` | `+77.8` |
| `B=8, D=128, H=4` | `fp32ctrl` | `26.79` | `0.75x / 1.15x / 1.00x` | `8.63 / 9.20` | `38,218` | `0.218` | `+80.2` |
| `B=8, D=128, H=4` | `amp` | `23.83` | `0.85x / 1.30x / 1.12x` | `6.76 / 7.96` | `42,977` | `0.245` | **`+64.8`** |

*`*` Stock controls for `B=32, D=512` (`210.73 ms`) and `B=64, D=128` (`52.33 ms`) are from T5d on the same die.*

### 3.2 Held-Out Fixed-Target Sequence Sweep (`8,192` Targets, `D=512, H=16, L=4, DH=32`)

| `(B, T)` | Score Elems (`B*H*T^2`) | Total GFLOP/step | `t5c` (`ms` / `MiB`) | `fp32ctrl` (`ms` / `MiB`) | **`amp` (`ms` / `MiB`)** | Speedup vs T5c / FP32 Ctrl / T3 MPS | `amp` `TFLOP/s` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `(128, 64)` | `8.39M` (`1x`) | `637.80` | `90.83` / `+2,298.2` | `81.28` / `+2,626.3` | **`59.16` / `+1,683.9`** | **`1.54x / 1.37x / 1.86x`** | **`10.781`** |
| `(64, 128)` | `16.78M` (`2x`) | `650.69` | `94.25` / `+2,320.3` | `84.45` / `+2,626.9` | **`62.61` / `+1,684.3`** | **`1.51x / 1.35x / 1.93x`** | **`10.393`** |
| `(32, 256)` | `33.55M` (`4x`) | `676.46` | `101.05` / `+2,364.2` | `91.14` / `+2,627.6` | **`69.43` / `+1,685.1`** | **`1.46x / 1.31x / 1.99x`** | **`9.742`** |
| `(16, 512)` | `67.11M` (`8x`) | `728.00` | `109.05` / `+2,364.8` | `99.70` / `+2,628.8` | **`77.75` / `+1,686.4`** | **`1.40x / 1.28x / 2.72x`** | **`9.363`** |

Hardware trace at `(B=16, T=512)` (`seq_b16_t512_amp_trace.json`, overhead `-0.11 ms / -0.14%`, `0 / 1,645` missing TS, `+0.24 ms` unexplained): `amp_linear_fwd+bwd` = `29.94 ms`, `amp_qkv_fwd+bwd` = `8.31 ms`, `mps_lm_head` = `0.85 ms`, `metal_attn_f16_fwd+bwd` = `23.98 ms` (`5.99 fwd + 17.99 bwd`), `metal_ln` = `2.43 ms`, `metal_gelu` = `1.28 ms`, `metal_emb_bwd` = `0.61 ms`, `wgpu_work` = `3.90 ms`, `gpu_union` = `71.07 ms`, `idle_gap` = `6.50 ms`.

### 3.3 Memory-Pressure Larger Batch / Context Sweep (`D=512, H=16, F=2048, L=4`)

| `(B, T)` (Targets / Step) | Total GFLOP/step | `t5c` (`ms` / `TF/s` / `MiB`) | `fp32ctrl` (`ms` / `TF/s` / `MiB`) | **`amp` (`ms` / `TF/s` / `MiB`)** | Speedup vs T5c | VRAM Savings vs T5c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(128, 128)` (`16,384`) | `1,301.38` | `214.18` / `6.076` / `+4,348.6` | `195.14` / `6.669` / `+4,868.6` | **`115.33` / `11.284` / `+3,045.1`** | **`1.86x`** (`1.69x` ctrl) | **`-1,303.5 MiB` (`-30.0%`)** |
| `(32, 512)` (`16,384`) | `1,456.00` | `242.20` / `6.011` / `+4,349.6` | `222.99` / `6.529` / `+4,869.5` | **`144.55` / `10.072` / `+3,046.4`** | **`1.68x`** (`1.54x` ctrl) | **`-1,303.2 MiB` (`-30.0%`)** |
| `(64, 512)` (`32,768`) | `2,911.99` | `484.55` / `6.010` / `+8,576.5` | - | **`324.81` / `8.965` / `+5,832.5`** | **`1.49x`** | **`-2,744.0 MiB` (`-32.0%`)** |
| `(128, 512)` (`65,536`) | `5,823.98` | `864.08` / `6.740` / `+17,026.1` | - | **`514.47` / `11.320` / `+11,275.3`** | **`1.68x`** | **`-5,750.8 MiB` (`-5.62 GiB`, `-33.8%`)** |

---

## 4. PSO `th_max` Audit, Correctness Gates, Convergence, and Restart Forensics

### 4.1 Complete 43-Pipeline T4 `gfx906` Occupancy Audit (`MTLMathModeSafe`, `th_width = 64`)

All 43 T4 pipelines (`crates/bellows-metal/src/kernels/t4_ops_w64.metal`) plus all 20 T5c pipelines (63/63 total) compiled cleanly on Vega II `0x0000000100000c47` with zero VGPR spills (`th_max >= 512`):

| Pipeline Family (`t4_ops_w64.metal`) | Count | `th_max` | `th_width` | Status |
| --- | ---: | ---: | ---: | --- |
| `t4_cast_{f32_to_f16,f16_to_f32}_w64`, `t4_{cast_,}transpose_*_w64`, `t4_splitk_reduce*_w64`, `t4_add_bias_f16_inplace_w64`, `t4_cast_bias_f16_to_f32_w64` | `8` | `1024` | `64` | PASS |
| `t4_pack_qkv_weights_t_w64`, `t4_split_qkv_bias_f16_w64`, `t4_concat_dqkv_f16_w64`, `t4_bias_grad_partial_f16{,_f4}_w64` | `5` | `1024` | `64` | PASS |
| `t4_causal_attn_fwd_d{16,32,64}_w64_f16` | `3` | `768 / 512 / 768` | `64` | PASS |
| `t4_causal_attn_bwd_prep_d{16,32,64}_w64_f16` | `3` | `1024 / 1024 / 1024` | `64` | PASS |
| `t4_causal_attn_bwd_dkv_d{16,32,64}_w64_f16` | `3` | `512 / 512 / 512` | `64` | PASS |
| `t4_causal_attn_bwd_dq_d{16,32,64}_w64_f16` | `3` | `768 / 512 / 512` | `64` | PASS |
| `t4_ln_{fwd,bwd_dx,bwd_gb_part}_{f32,f16}{,_f4}_w64`, `t4_ln_bwd_gb_fin{,_f4}_w64` | `14` | `1024` | `64` | PASS |
| `t4_gelu_{fwd,bwd}_{f32,f16}_w64` | `4` | `1024` | `64` | PASS |

### 4.2 Correctness Gates, Convergence Parity, and Adversarial Verification

| Gate / Test | Configuration | Result | Key Metrics |
| --- | --- | --- | --- |
| Check 1: Causality (`causality_amp_fp16_final.json`) | `amp-fp16` + `emb-bwd metal`, `MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1` | **PASS** | `suffix_k1/k8/k15 = 0.0`, `batch_isolation = 0.0`, `per_head = [0,0,0,0]`, `bwd_future_pos/tok = 0.0`, `0` Metal/shader warnings |
| Check 2: Flex vs Vega Ref (`reference_fp32_metal_all_final.json`) | `fp32` + T5c + Metal LN + Metal GELU, `MTL_DEBUG_LAYER=1` | **PASS** | `loss_diff = 4.77e-7`, `logits max_abs = 2.38e-7 (rel_l2 = 3.09e-7)`, `worst_grad rel_l2 = 5.46e-7`, **`strict_e2e_elemwise = true, outliers = 0`**, 5-step `w_global_rel_l2 = 1.77e-7` |
| Check 3: 200-step Overfit (`overfit_amp_fp16_final/`) | `amp-fp16` + `emb-bwd metal` | **PASS** | `5.516464 -> 0.059481` (`98.92%` reduction vs `>= 75%` gate, all finite) |
| **1,000-step TinyShakespeare Train (`train_amp_fp16/`)** | `amp-fp16` + `emb-bwd metal` + dynamic `GradScaler` (`--consume-grads --flush-step`) | **PASS** | `init_val = 7.973758 -> final_val = 3.272420 bpb` (`2.268269 nats`, `ppl = 9.663`, **`+0.000080 bpb`** vs strict FP32 `3.272340`), `overflows = 0`, `final_scale = 32768`, `steady = 23.87 ms/step` |
| **Check 4a: Fresh-Process Step-500->510 Replay (`autotune=OFF`)** | `--features fusion,mps-linear`, `amp-fp16` | **PASS (Bit-Exact)** | **`0` differing bits across all 2,626,560 floats** (70 weights + 140 Adam moments) and all 10 steps (`0.0` loss & grad_norm diff) |
| **Check 4b: Fresh-Process Step-500->510 Replay (`autotune=ON`)** | `--features fusion,autotune,mps-linear`, `amp-fp16` (`--consume-grads --flush-step`) | **NOTE (See 4.3)** | **10/10 steps `0.0` loss diff**, `grad_norm_diff = 1.19e-7`, **`worst_weight = 3.73e-9` (1 ULP)**, `adam_m1 = 1.86e-9`, `adam_m2 = 1.16e-10`, `probe_logits rel_l2 = 8.55e-7`, `elemwise_pass = true` (`ratio = 0.293`), `probe_logits max_abs = 1.27e-4` (exceeds strict-FP32 `1.0e-4` `max_abs` gate) |
| **All 7 GPU regression & adversarial suites (`mps_linear_tests`, 7/7)** | `--release --test-threads=1`, `MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1` | **PASS (7/7)** | All 3 T3 + 2 T5 + 7-stage T4 suite (43-PSO T4 + 20-PSO T5c audit `th_max=512..1024`) + 5-stage T4 adversarial suite (fused QKV+Attn `DH=16/32/64` & odd `T=1/13/63/65/129` with explicit `dbq/dbk/dbv` & `|dbk| < 1e-4`, causal attention `Inf`/`NaN` isolation & `NaN` propagation, non-mult4 even AMP linear `6x10`/`34x66`/`34x1026`, `linear_bias=false` full `CausalLm` under AMP, tiny/odd/non-contig LN/GELU, raw LN bwd frozen-gamma `split_m=1/>1`, 0 Metal API/shader warnings) |
| **Live GPU FP16-only overflow, legacy resume & `DH=128` checks** | `runs/t4/review/`, `MTL_DEBUG_LAYER=1` | **PASS** | Real FP16-only overflow (`init-loss-scale 16777216`, `6` dynamic backoff/skip steps, recovery `val_bpb 7.97 -> 5.64` in 30 steps); legacy pre-T4 T5 `step_0500.ckpt` resumed cleanly under `amp-fp16` (`500 -> 520`); `DH=128` (`d_model=512, n_heads=4`) overfit `99.39%`; post-hardening headline spot-check **`62.41 ms/step` (`10.426 TFLOP/s`, `131,256 targets/s`, `+1,684.4 MiB`, `0` fallbacks)** |
| CPU Unit & Flex Suites (`cpu_tests`, 26/26) + 8-arm Cargo feature matrix | `fmt`, `clippy -D warnings`, workspace + 8 `bellows-train` feature arms | **PASS** | Zero warnings, feature isolation preserved (`fusion`, `autotune`, `mps-linear`, `metal` opt-in), incl. overflow-in-restart-window JSON/replay & `optimizer_step=0` resume tests |

### 4.3 Numerical Forensics on Check 4 (`verify-restart`) Under AMP-FP16
Running `verify-restart` under AMP-FP16 uncovered two real numerical bugs and one fundamental FP16-plus-autotune boundary interaction:
1. **Key-bias (`w_k.bias`) cancellation drift (FIXED):** Because `dL / db_k == 0` mathematically in softmax attention, quantizing `dK` and `O` to FP16 left `~7.3e-8` cancellation noise in `db_k` (above `adam.epsilon = 1e-8`), causing `w_k.bias` to random-walk to `1.75e-2` by step 500 (`worst_weight_max_abs = 1.58e-3` across 10 replay steps). Fusing strict-FP32 `db_q/k/v` block-partial reductions directly inside `t4_causal_attn_bwd_{dkv,dq}_f16` plus preserving `O_f32` for `D_i = dot(O_f32, dO_f16)` reduced `w_k.bias` `m1` by `600x` (`1.23e-10`) and weight drift to `1.94e-4` (matching strict FP32).
2. **`lm_head` logit FP16 grid quantization (FIXED):** Routing `lm_head` through `MPS_F16 -> F16` quantized logits in `[4, 8)` onto a `0.00390625` grid; keeping `ln_f` + `lm_head` strictly in FP32 cut `probe_logits_diff.rel_l2` `4.3x` and protected `CrossEntropyLoss` at `0.86 ms/step`.
3. **1-ULP CubeCL autotune crossing an FP16 halfway boundary (DOCUMENTED, GATE UNWEAKENED):** With `autotune=OFF` (`--features fusion,mps-linear`), fresh-process step-500->510 replay matches **`0` differing bits across all 2,626,560 floats**, proving every Metal T4 kernel, MPS FP16 GEMM, checkpoint, and `GradScaler` restore is bit-for-bit deterministic. With `autotune=ON`, CubeCL's cross-process WGSL reduction autotuner can vary `CrossEntropyLoss` or `global_norm` by `1 ULP` (`1.19e-7`); even when all 10 step losses match `0.0` and all 875,520 weights match to `3.73e-9` (`1 ULP`), one of `262,144` probe logits can cross an FP16 halfway rounding boundary (`max_abs = 1.27e-4`, `rel_l2 = 8.55e-7`, `elemwise_pass = true`), or up to `1.51e-3` (`rel_l2 = 3.83e-5`, `weight_max_abs = 1.94e-6`) when step-501 `CrossEntropyLoss` flips `2 ULPs`. We intentionally left `checks.rs`'s strict-FP32 `1.0e-4` `max_abs` logit gate unmodified.

---

## 5. Recommended Production Dispatch Policy & Follow-Ups

1. **Tiny shapes (`D <= 128` and `M <= 2,048`, e.g. `B=8, T=128, D=128`):** Keep **stock WGSL FP32** (`20.18 ms` vs `23.83 ms` AMP-FP16 vs `30.93 ms` T5c).
2. **Production strict-FP32 training (`D >= 512` or `M >= 4,096`):** Use `--precision fp32 --linear-backend mps-splitk --attn-backend metal --bias-grad-backend metal --emb-bwd-backend metal --ln-backend metal --gelu-backend metal` (`84.45 ms/step`, `7.705 TFLOP/s` at `B=64, D=512`, `0` outliers vs Flex CPU).
3. **Production mixed-precision training (`D >= 512` or `M >= 4,096`, `DH in {16, 32, 64}`):** Use **`--precision amp-fp16 --emb-bwd-backend metal --consume-grads --flush-step`** (`62.61 ms/step`, `10.393 TFLOP/s`, `-636 MiB` VRAM, `-27 W` at `B=64, D=512`; up to **`11.320 TFLOP/s` and `-5.62 GiB` VRAM** at `B=128, T=512`). Dynamic `GradScaler` (`init=1024`, `growth_interval=200`, `backoff=0.5`, `max=65536`) is enabled by default under `--precision amp-fp16`.
4. **Next highest-leverage optimization for T6 (25M-250M parameter scaling):** After T4, `wgpu_work` is only `3.77 ms` (`6.0%`), while Burn's post-readback `adamw` CPU-encode idle bubble is **`~5.8 ms` (`9.3%` of step at `B=64, D=512`)** and will grow linearly with parameter tensor count (`70 -> 300+` tensors in deeper models). A fused multi-tensor strict-FP32 Metal `AdamW` + global-norm kernel is the #1 non-GEMM target before T6 scaling.

---

## 6. Reproducibility & Raw Artifacts

All raw benchmark JSONs, hardware traces, power logs, checkpoints, and T4a micro-probes live under git-ignored `runs/t4/`:
- T4a probes: `runs/t4/probe_f16_{gemm,v2,v3}.mm`, `runs/t4/probe_t4_{nonlin,attn_gelu}.mm`.
- Checks & 1,000-step train: `runs/t4/checks/{causality_amp_fp16_final.json, reference_fp32_metal_all_final.json, overfit_amp_fp16_final/}`, `runs/t4/train_amp_fp16/`.
- Headline 3-arm alternating runs + traces + power logs: `runs/t4/bench/b64_d512_{stock, t5c_r1..3, fp32ctrl_r1..3, amp_r1..3, fp32ctrl_trace, amp_trace}*`.
- Shape, held-out sequence, and memory-pressure sweeps: `runs/t4/bench/{b32_d512_*, b64_d128_*, b8_d128_*, seq_b*, mem_b*}`.

```sh
# Build release binary with Option A + T5c + T4 mixed-precision Metal ops
cargo build --release -p bellows-train --locked --offline \
  --no-default-features --features fusion,autotune,mps-linear

# Headline B=64, T=128, D=512 benchmark (T4 AMP-FP16)
tools/bellows-gpu-run run --profile train --cool-to 62 -- \
  ./target/release/bellows-train bench --gpu-index 0 \
  --batch-size 64 --d-model 512 --n-heads 16 --d-ff 2048 --n-layers 4 --seq-len 128 \
  --warmup-steps 15 --steady-steps 25 --min-steady-secs 6.0 --max-steady-steps 200 --phase-steps 12 \
  --consume-grads --flush-step --precision amp-fp16 --emb-bwd-backend metal \
  --out runs/t4/bench/b64_d512_amp_repro.json

# 1,000-step TinyShakespeare AMP-FP16 training
tools/bellows-gpu-run run --profile train --cool-to 62 -- \
  ./target/release/bellows-train train --backend wgpu \
  --precision amp-fp16 --emb-bwd-backend metal --consume-grads --flush-step \
  --steps 1000 --eval-interval 100 --out-dir runs/t4/train_amp_fp16
```
