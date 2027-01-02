# bellows-server

Standalone CLI and HTTP inference server fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), integrating [ToshLLM](https://github.com/engeldlgado/toshllm) patches and custom AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64) single-die and 4-die tensor-parallel optimizations for Intel Mac Pro (`MacPro7,1`).

## Highlights

- **AMD `gfx906` Wave64 Metal Kernels:** Dedicated wave64 decode/verify (`mul_mv` / `mul_mv_ext` / `v2` sub-wave, `Q5_K` `r1=7..8` 4-wave shared-weight `float2` ping-pong LDS `w4r8` + dedicated loop-interchanged `ir0_4`, plus `Q5_K` 4-way `MUL_MAT_MULTI` `sw16`/`fw16r2`) and tiled prefill kernels for `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_0`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `MXFP4` and `NVFP4` (branchless `e2m1_pk2` + zero-LDS `v2`), and `BF16`; **C7 wave64 `BK=64` tiled prefill GEMM** with conflict-free bank-padded (`stride_u4=9`) and XOR (`stride_u4=8`) `uint4` (`ds_read_b128`) LDS, 21 pair-amortized 32-element dequantizers (plus `IQ4_NL`/`IQ4_XS` 256-entry `half2` LDS LUT and direct `F16`/`BF16`/`F32` paths), CU wave-fill-gated `128x64` / `64x64` / `64x32` dense tiles with X-strip `swz=4` L2 swizzle (`11.2-13.5 TFLOP/s` single-die at `th_max=512`), and `TM16` `XOR` (`th_max=768` = 12 waves/CU) / `TM32` `PAD` (`th_max=512`) MoE tiles across all 29 wave64 `F32` + 16 `F16` `src1` types (with recalibrated C12 `cut0`); **C12 routing-aware MoE execution** combining deterministic `O(T)` counting-sort scatter, single-pass 1/2/3-tier hybrid blockmaps (blockmap-driven wave64 `T0` `FC_mul_mv_id_bmap` + Tier-1 `FM=4` + `TM=16` + `TM=32`), exact-sized GPU indirect dispatch (`dispatchThreadgroupsWithIndirectBuffer` with lookahead cross-projection `moe_cache` reuse and zero CPU readback), occupancy-preserving adaptive `TM16`/`TM32` (`FC_mul_mm_adaptive` on `37/38` zero-spill kernels), and opt-in real routing trace capture (`TOSH_MOE_TRACE_DUMP`); fast wave64 Flash Attention (including asymmetric `192/128`, `320/256`, and `576/512` heads) with GQA-shared and multi-token packed decode/verify (`fa_dec_w64`), direct sparse-index-list `DK=256` (`F16`/`Turbo4`), multi-wave `DK=576/DV=512` `F16`, and `DK=640/DV=640` `Turbo4` `V_IS_K` (`4w_q8_k4`/`8w_q16_k4`/`1w_q2_k4`) attention (`fa_prefill_sparse_w64`, consuming `indexer_top_k` directly and bypassing `TOP_K_MASK`), adaptive wave-quantized split-KV (up to 128 splits), wave-uniform mask skipping, and native indexed relative-position bias (`bias_idxs`); Mamba2 wave64 `lpr16` decode + chunk-64 SSD prefill `SSM_SCAN` with fused `dt`, state fold, `y + x*D + swiglu_split`, and `CONVOLVE_SILU_DEC`/`SSM_CONV_BIAS_SILU`; Gated Delta Net, Householder-3 GDP, & KDA (fused `rs_replay` `CONVOLVE_SILU_REPLAY`, `T <= 16` KDA vector raw gate incl. `raw_mode=2` safe gate + `store_pending`, upgraded 3-kernel chunk-64 `BV=8`/`min_t=512`/`split_h`, and 3-op `NORM_MUL_SWIGLU`); dense/shared-expert `gate+up+GLU`, `RMS_NORM+MUL+ROPE`, plain residual `ADD+RMS_NORM+MUL` (`n_peers == 0`, register-buffered up to `2 x float4` for `D <= 8192`), 5-op `RELU_CLAMP_SQR`, architecture glue (`Hy4` `iHC` `DSV4_HC_MIX`, `Qwen4` HC, `NemoChonk` `HC=3` `HC3_WRITE`/`HC3_READ_NORM`, `Inkling-2` `ATTN_RES_MIX_NORM`/`KV_NORM_STORE`, `Step-3.7` `attn_gate`); and QSA/DSA/CSA/MSA sparse attention with incremental k-pool caching, exact below-bound selection reuse, hoisted 60-layer MSA views, direct-`Q8_0` sparse decode FA, wave64 `MSA_BLOCK_SCORE`, wave64 wave-owned XOR-swizzled `F16` `LIGHTNING_INDEXER` (`lightning_indexer_w64.metal`, lazy per-pipeline `MTLMathModeSafe`), and coalesced `TOP_K_MASK`.
- **4-Die Vega II Duo Tensor Parallelism (`TP4`):** Topology-aware hierarchical collectives across bridged Infinity Fabric pairs + PCIe 3.0 x16 with acyclic split-CB hierarchical Phase 2 exchange default (decoupled from flat butterfly `flat_fused_exchange=1`; `TOSH_MGPU_FUSED_EXCHANGE=1` opt-in), element-gated TP4 collective selection (`TOSH_MGPU_PEER_MIN_ELEMS=327680` decoupled from F16/F32 precision policy), per-model opt-out FP32 one-shot AllReduce policy (`LLM_ARCH_NEMOCHONK` via `ggml_backend_meta_set_allreduce_f32`, opt-out `TOSH_MGPU_ONESHOT_F32=0`), `float4`-vectorized `add_inplace_into` collective reductions (`pl_v4`), F16 peer partials, auto-F16 one-shot reductions, fused peer publish, deferred wait overlap, merged independent-branch AllReduces (`concat`), sharded TP4 top-k/argmax sampling, and full TP2/TP4 support (including `rs_replay` MTP) across `qwen4exp`, `glm5-next`, `glm-dsa`, `glm-loop` (`GLM-5.4`), `bailingmoe3` (`Ling-3.3-flash`), `step35`, `hy_v4_flash`, `inkling2`, `minimax-m3`, `nemotron_h_moe`, `muse_glimmer_text`, `mimo2`, and `nemochonk`.
- **Speculative Decoding:** Optimized Qwen4/GLM-5.3/GLM-5.4/Nemotron-3.5/NemoChonk MTP (including TP2/TP4 `rs_replay`), Inkling2/MiniMax/DeepSeek/Ling-3.3-flash DSpark (`n_vocab_padded` + unfolded `dspark_hidden_out`, `block_size=5`), and single-die pinned small block drafters (`LiLiCorr NVFP4`, `<= 4 GiB`) with automatic mirrored target-head unwrapping and draft-length-scaled backoff.
- **Decision Models (`/v1/systemone`):** Supports `nvidia-nemotron-decision` (Nemotron 3.5 Decision 8B BF16), `d1-2B` / `d1-Omni-2B` typed answers and media preprocessing, `clef`, and `vllm-decision2`, with bounded `1024`-span reservation and zero-reallocation graph scheduling (`scripts/server-test-decision.py`).
- **Dynamic MoE, Looped MoE Cache, Host Encode, & Cascade Lake CPU Kernels:** Includes `tosh-moe` dynamic expert placement/hostcache (`-DTOSH_ENABLE_DYNAMIC_MOE=ON`), upstream-backported looped MoE cache (`-cmoe`) with split-local host weight copies, 2x pass-weighted water-filling, true token-age LRU, Metal 4 GiB max-buffer bank splitting, and 100%-cache zero-split elimination; macOS `F_NOCACHE` + 4 KiB-aligned `pread()` direct I/O (`--load-mode dio` and automatic independent-fd GPU-only tensor loading maintaining `0.0%` UBC residency), 8-thread macOS `moe_cache_reader` + Mach VM `mem_available` sizing, `MTLResourceStorageModeShared` + 4-thread parallel `memcpy` H2D staging (`11.14 GB/s` PCIe 3.0 x16); **P0-B host-CPU Metal encode overhaul** (wait-free atomic pipeline hash table, lock-free `ggml_metal_snprintf` avoiding macOS `localeconv_l` lock contention, `ops[0]`-indexed O(1) fusion matcher + per-graph env cache + 1-slot `can_fuse` cache, `n_cb==1` dead `fusion_max` skip, `thread_local` `ggml_metal_op` scratch reuse, multi-split `ggml-backend-meta` `cgraph->uid` cache, hoisted `fb_residual_before` overlap scan, and cached `add_inplace` / lock-free `fb_residual_get`); and **P1+P2 Cascade Lake x86 CPU kernels** (4 KiB-safe `src1` quantization partitioning, 256-bit AVX2 `quantize_row_q8_K()`, `0-zmm` 256-bit EVEX `vpdpwssd` `IQ2_XS`/`Q2_K` single & `_multi` + upgraded `IQ2_XXS`/`IQ2_S`/`IQ1_S`/`IQ1_M` `_multi` kernels wired into both `MUL_MAT_ID` and dense `MUL_MAT` `n=2..7`).

## Benchmarks

[Live mixed-request experiments](../docs/reports/L2_mixed_request_isolation.md) on MacPro7,1 used the native AR server, continuous batching and a fixed 512-row microbatch. On NemoChonk-Nano-95B UD-Q4_K_XL with a 4096-token background prompt, stock TP4 share 128 gave a 0.354 s median worst active gap and 9.212 s median late TTFT. The opt-in lab priority turn at the same share gave 0.356 s and 0.528 s, with a 13.860 s median long job versus 13.702 s stock. Qwen3.8-27B Q4_K_P missed the 0.5 s gap objective with that policy in a smaller 2048-token smoke case. These are reduced TP4 traces. On the original 131072-token background prompts with two simultaneous bridged TP2 workers, Nemo measured a 0.347 s active gap and 0.361 s late TTFT. Qwen measured 0.505 s and 0.521/0.496 s. Single observations only, with Qwen reaching 1114 W. Full TP4 was thermally blocked. The experimental switches are off by default.

Measured on Intel Mac Pro (`MacPro7,1`), 16-core Xeon W, 176 GiB RAM, dual AMD Radeon Pro Vega II Duo (4x `gfx906` dies, 32 GiB HBM2 each = 128 GiB total), macOS Metal wave64 (`-ngl 99 -fa 1`).

### Wave64 `Q5_K` `r1=7..8` 4-Wave Shared-Weight LDS (`w4r8`) & Loop-Interchanged `ir0_4` Cliff Fix

Eliminates the C13-A `+79.89 ms` `Q5_K` `B=6 -> 7` (`r1ptg=7..8`) VGPR-spill cliff on Vega II (`gfx906`) without regressing `B <= 6` or `B >= 16`. Splits `8` output rows (`2` dequantized per wave64) and `7..8` batch columns (`2` cols/wave) across `4` wave64s (`256` threads/TG) sharing dequantized weights through a `16 KiB` static ping-pong `float2` LDS buffer (`1` barrier/iter, own 2 rows accumulated directly in registers, **`th_max=768` / `12` waves/CU**, bit-exact `0.00e+00` FP32) for `ne01 >= 3072`, paired with dedicated loop-interchanged 1-wave `ir0_4` (`th_max=512`, zero `yl[7..8]` spills) for `512 < ne01 < 3072`. Fully reversible via `TOSH_EXT_Q5K_W4R8_DISABLE=1` (cleanly reverting BOTH `w4r8` and `ir0_4` to exact legacy `r0_8`/`r0_4`; `TOSH_EXT_Q5K_W4R8_DEBUG=1` logs `EXT_Q5K_W4R8` and `EXT_Q5K_IR04` hits); `0` extra graph splits and `0.00 MiB` VRAM delta. Measured across cooled alternating same-binary ABBA arms (`OFF_1 -> ON_1 -> ON_2 -> OFF_2`, `peak <= 81.0 C` / `<= 786.1 W` TP4, `0` guard trips):

| Workload (Same-Binary ABBA, Headless Vega II `MTL3` or 4-Die `TP4`) | `OFF` (`DISABLE=1`) | **`ON` (`w4r8` + `ir0_4`, Default)** | Gain & Parity |
|---|---:|---:|---|
| `Qwen3.8-27B-Q4_K_P` + `DFlash2 K=7` (`MTL3` `llama-server`, 4 held-out prompts x 128t) | `18.466 t/s` (`ho_edit_config 33.88`) | **`25.732 t/s` (`ho_edit_config 47.40`)** | **`+39.3%` (`1.393x`, `ho_edit_config +39.9%`)**; `512/512` (`100%`) bit-exact |
| `Qwen3.8-27B-Q4_K_P` `-np 8 --kv-unified` (`MTL3` `llama-server`, 8 concurrent reqs x 48t) | `10,447.7 ms` `mean_pred` (`21.16` wall t/s) | **`7,262.9 ms` `mean_pred` (`26.05` wall t/s)** | **`1.439x` (`+43.9%` batched decode, `+23.1%` wall)**; `384/384` (`100%`) bit-exact |
| `Qwen3.8-27B-Q4_K_P` target verify sweep (`MTL3`, `d=0` / `4K` / `16K`, `B=7` & `B=8`) | `B=7`: `198.8 / 205.2 / 225.0 ms`; `B=8`: `205.9 / 211.2 / 226.9 ms` | **`B=7`: `135.8 / 142.1 / 161.8 ms`; `B=8`: `139.5 / 144.4 / 159.7 ms`** | **`-63.0..-67.2 ms` (`1.39x-1.48x`)**; `B=6` flat (`111.4 -> 111.4 ms`) |
| `Qwen3.8-27B-Q4_K_P` `llama-bench` (`MTL3`, `d=0` / `d=4096`) | `d=0` `pp7/pp8`: `36.48 / 40.37`; `d=4K`: `35.09 / 39.11 t/s` | **`d=0` `pp7/pp8`: `54.05 / 60.40`; `d=4K`: `51.10 / 57.75 t/s`** | **`+45.6%..+49.6%`**; `tg`/`pp6`/`pp64`/`pp512` flat (`0.999x..1.002x`) |
| `Qwen3.8-27B-Q4_K_P` 4-die `TP4` `llama-bench` (`-sm tensor`, `d=0`, `peak 786.1 W`) | `pp7/pp8`: `88.59 / 93.96 t/s` (`tg32 32.92`) | **`pp7/pp8`: `115.79 / 131.28 t/s` (`tg32 33.17`)** | **`+30.7% / +39.7%`** (`w4r8` + `ir0_4` across all 4 dies); `100%` greedy parity |
| `Ornith-1.5-9B-Q5_K_M` `llama-bench` (`MTL3`, `d=0`, secondary model) | `pp7/pp8`: `141.49 / 153.49 t/s` (`tg32 77.31`) | **`pp7/pp8`: `182.38 / 200.88 t/s` (`tg32 77.23`)** | **`+28.9% / +30.9%`**; `tg`/`pp6`/`pp64`/`pp512` flat (`0.999x..1.002x`) |

*Verification: Post-final-edit full `cmake --build build -j` + GPU 3 & 4-die TP4 `MTL_DEBUG_LAYER=1` (`0` warnings): `test-metal-graph-optimize` (`124/124` `IQ1_S/IQ2_XXS/Q5_K w64` cases both ON and `DISABLE=1`, covering `ir0_4` `N=3071`, `w4r8` `N=3072`/`3079`, odd `nb=3,5`, `K=8192`, 3D/4D broadcast, and 2/3-pass partial tails `b13`/`b15`/`b19`), `test-backend-ops -o MUL_MAT -p 'type_a=q5_K,'` (`92/92` ON, `TOSH_MV_ALIGN=1`, `DISABLE=1`, and `-DGGML_METAL_EMBED_LIBRARY=OFF`), 41-case edge-case stress suite (`0` byte diffs `ON == OFF` across all `N % 8` residues, 4D broadcast, 16B padded & unaligned views, and `N=65539`), `test-llama-archs -a '^qwen35$'` (`4/4`), `test-c`, live 1-die `DFlash2 K=7` & 4-die TP4 `B=7` under `MTL_DEBUG_LAYER=1` (`0` warnings), Kill-the-Mutant (breaking both `ir0_4` col index & `w4r8` peer index failed `13/13` targeted cases `111/124`, reverted green across full rebuild), and `kl_check.py` 5/5 PASS (`align_spec_k7` `mean_kl=0.0, max_tv=0.0, top1=100.00% 128/128`, `align_ar` `0.0`, `score_decode_ar` `2.43e-17`, `score_extend8_ar` `6.18e-7` / `100%`, `xtf_ar` `2.60e-17` / `100%`). On held-out `Qwen3.8-27B` `d=0` (`n=12`), `K=7` rises `19.33 -> 26.89 t/s` (`+39.1%`; `REP4` `20.80 -> 29.10 t/s` `+39.9%`; `K=3` `32.69 t/s` remains `p_min=0` mixed winner) and `B=8` `16^7` oracle headroom vs `K=3` flips `-37.3 -> +29.9 ms` (`d=0`) / `+35.5 ms` (`d=16K`).*

### Opt-In Bounded `F_NOCACHE` Host Expert Tier (`C15-G`, Default OFF)

Adds an opt-in bounded host-RAM expert cache (`TOSH_C15G_HOST_CACHE_MIB=<mib|auto>`, default OFF, kill-switch `TOSH_C15G_HOST_CACHE_DISABLE=1`, OS headroom reserve `TOSH_C15G_HOST_HEADROOM_MIB=32768`, eviction policy `TOSH_C15G_HOST_POLICY=shadow_hot|drop_tail|inclusive`, large-prefill admission `TOSH_C15G_HOST_ADMIT_LARGE=1|0`) directly inside `llama_moe_cache` + `moe_cache_reader` (`0` alloc, `0` extra splits, `0.00 MiB` VRAM delta when unset/disabled, and automatic double-buffering refusal when `LLAMA_MOE_CACHE_DIRECT_IO=0` on mmap'd GGUFs). Uses dynamic uniform-chunk (`256 MiB`) `MAP_ANON` slab pools deduplicated by physical weight tensor (`181.34 GiB` unique vs `256.81 GiB` virtual across looped `blk.26..53`) with strict monotone O(1) zero-syscall warm chunk transfers, 8-thread parallel slab writes inside `moe_cache_reader` workers (`11.30 GiB/s` vs `2.17 GiB/s` 1T zero-fill), zero-PCIe `shadow_hot` eviction (`0.00 GiB` D2H), active `munmap()` shedding under macOS `kern.memorystatus_vm_pressure_level >= 2`, atomic fill commit/abort with stock `mmap` fallback on read failure, and automatic shadow reconciliation across C15-C elastic resizes. Measured on `GLM-5.4-LoopAware-IQ2` + `mtp-GLM-5.4-Q3_K_S` (`n_max=3`, `TOSH_C15E_OWNER_PREFILL=1`, `TOSH_ADD_RMS_MUL_DISABLE=1`, 5 turns / `320` tok per arm, `peak <= 615.5 W / 59.0 C`, `0` AppleSMC guard trips):

| Live 4-Die Suite (`GLM-5.4` + `MTP3`, 5 turns / `320` tok) | Wall (s) | E2E (tok/s) | Active Decode (tok/s) | Cold / Warm TTFT (s) | Engine DIO / `proc_diskio` | Peak RSS / Delta UBC / Swap / Comp | Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **8K ABBA `OFF`** (final binary, `DISABLE=1`, mean) | `463.09` | `0.6912` | `1.4754` | `72.52 / 43.33` | `1,186.56 / 1,159.73 GiB` | `1.68G / +0.0G / +0 / +0` | Ref (`640/640`) |
| **8K ABBA `ON` (`120G shadow_hot`, `256 MiB` dynamic, `0.13%` drift)** | **`290.67` (`-37.23%`)** | **`1.1009` (`+59.27%`)** | **`2.6097` (`+76.87%`)** | **`60.37 (-16.8%) / 25.01 (-42.3%)`** | **`321.88 (-72.9%) / 327.01 GiB (-71.8%)`** | **`120.60G / +0.0G / +0 / +0`** (`39.6G` `mem_avail`) | **`960/960` (`100%`)** |
| **8K macOS Page-Cache Control (`DIO=0`, cold `0.009%` UBC)** | `792.06` (`+67.9%`) | `0.4040` (`-40.45%`) | `2.0863` (`-20.1%` vs ON) | `392.44 / 60.65` | `0 / 234.35 GiB` | `161.04G / 160.27G / 45.8M / 3.71G` (`55.4M` pageins) | `320/320` (`100%`) |
| **Static 128K `OFF` -> `ON` (`66.21 GiB` HBM2 + `120G`)** | `540.01 ->` **`326.74`** (`-39.49%`) | `0.5926 ->` **`0.9794`** (**`+65.27%`**) | `1.1835 ->` **`2.1329`** (**`+80.22%`**) | `69.54->61.99 / 49.94->26.94` | `1,371.2->390.3 / 1,393.4->` **`413.3 GiB`** | `121.17G / 0.012G / 0M / 0G` | **`320/320` (`100%`)** |

*Verification: `test-c`, GPU 3 `MTL_DEBUG_LAYER=1` `test-kv-cache` & `test-moe-routing`, `tools/c15g/test_c15g.py` (`6/6`), 4-die `MTL_DEBUG_LAYER=1` (`0` warnings) `test-llama-archs -a '^(glm-loop|inkling2_loop|deepseek2)$'` (`34/34`, `NMSE <= 7.55e-10`, 10-suite `check_c15g_host_tier`), Kill-the-Mutant (`!ok` abort guard in `finish_fill()` and `shed_under_pressure()` both killed and reverted green), live 5-rung C15-C elastic resize (`5/5` PASS `238.7-310.5 ms`, `144/144` exact, Turn 1 cold TTFT `-13.97%`, post-resize decode `+75.6%`/`+88.2%`, NVMe `-54.95%`), live `32 GiB` eviction stress (`321,119` evictions, `320/320` exact), live `DIO=0` double-cache guard, live `munmap()` pressure shedding (`-4.69 GiB` kernel `phys_footprint` reclaimed, `32/32` exact), live `-np 2 --kv-unified` + `cpu_share=0.25` (`1.43x`, `32/32` exact), live real-GGUF read-failure fallback (`TOSH_C15G_HOST_INJECT_FAIL=50`: `failed_fills=9`, `dio_disabled_after_fail=true`, `64/64` exact), and `kl_check.py` (`0.0` KL / `100.00%` top-1 on pure-AR `score`/`align`/`xtf` across `1,408.9 GiB` host hits and MTP3 `align` across `2,263.4 GiB` host hits); cold-boot `0.006%` UBC 8K ABBA control also recorded (`+62.54%` E2E / `+82.99%` decode, `0.0 MiB` swap / `0.00 GiB` compressor); full report in [docs/reports/C15_G_multi_tier_hbm_host_residency.md](../docs/reports/C15_G_multi_tier_hbm_host_residency.md).*

### Opt-In Owner-Die Large-Batch MoE Prefill Placement (`C15-E`, Default OFF)

Places large-batch (`n_tokens > 32` or exceeding group slots) host-weight `GGML_OP_MUL_MAT_ID` projections onto their `llama_moe_cache`-owning Metal die instead of stock's `MTL0`-only scheduler offload (`TOSH_C15E_OWNER_PREFILL=1`, reversible via `TOSH_C15E_OWNER_PREFILL_DISABLE=1`, plus opt-in `TOSH_C15E_TRACE=<path>` telemetry; `0` overhead when unset). Eliminates `-84` graph splits (`403 -> 319`), cuts cross-die activation crossings `-92.2%` (`2,220.8 -> 177.7 MiB` at `nt=508`), preserves exact read-only cache semantics (`0` LRU perturbation), and reuses `MTL1..3`'s live HBM2 experts (`remote_hits 26,775 -> 0`, cutting warm-prefill DIO `-37%..-84%`). Countervailing cost: `+2.21..+3.08 GiB` net compute staging across `MTL1..3` plus `-1.06/-1.32 GiB` post-prefill DIO staging on `MTL2`/`MTL3`, requiring `~1.4-1.6 GiB` headroom on `MTL2`/`MTL3` (safe static 8K `20400,20400,22400,17400`, static 128K `16800,17400,19200,14400`, elastic C15-C `19200,19600,20800,15800 <-> 16800,17400,18000,13200`). Measured on `GLM-5.4-LoopAware-IQ2` + `mtp-GLM-5.4-Q3_K_S` (`n_max=3`, `-sm layer -ts 27,22,28,23 -cmoe`, `LLAMA_MOE_CACHE_DIRECT_IO=1`) across 4 cooled alternating ABBA arms (`OFF_1 -> ON_1 -> ON_2 -> OFF_2`, same binary, 5 turns = cold start + 2 growing turns + 2 unseen projects / 320t per arm, `peak <= 490.1 W / 61.0 C`):

| Paired 4-Arm ABBA Suite (`GLM-5.4` 4-die `-cmoe` + MTP3) | Warm TTFT Mean (s) | Cold TTFT (s) | 5-Turn Wall (s) | E2E Committed (tok/s) | Active Decode (tok/s) / ITL p95 | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| **Uninstrumented Matched-Headroom 8K** (`OFF 81.84G` vs `ON 78.71G`, `--no-c15c-trace`, `TOSH_ADD_RMS_MUL_DISABLE=1`) | `70.96 ->` **`43.52`** (`-38.68%`) | `70.94 -> 69.57` (`-1.92%`) | `564.01 ->` **`458.69`** (`-18.67%`) | `0.5674 ->` **`0.6976`** (**`+22.96%`**) | `1.5314 -> 1.4902` (`-2.69%`) / `2,734 -> 2,708 ms` (`-0.93%`) | **`960/960` (`100%`)** |
| **Static 128K Equal Capacity** (`67.80G`, `TOSH_ADD_RMS_MUL_DISABLE=1`) | `72.85 ->` **`49.16`** (`-32.51%`) | `70.92 -> 69.86` (`-1.49%`) | `624.73 ->` **`529.99`** (`-15.16%`) | `0.5122 ->` **`0.6038`** (**`+17.88%`**) | `1.2208 -> 1.2160` (`-0.39%`, flat) / `2,799 -> 2,867 ms` (`on_1: 2,822`) | `911/960` (`off_1==on_1==off_2`: **`320/320`**, `0`-expert cache diff) |
| **Default-Flags 8K Equal Capacity** (`78.60G`, default `ADD+RMS_NORM+MUL` ON) | `71.58 ->` **`45.04`** (`-37.08%`) | `72.46 -> 71.00` (`-2.02%`) | `596.35 ->` **`493.28`** (`-17.28%`) | `0.5366 ->` **`0.6487`** (**`+20.89%`**) | `1.3485 -> 1.3234` (`-1.87%`*) / `2,226 -> 2,724 ms`* | `340/960`* (localized to 3 `MTL1` `ADD_RMS_MUL` flips) |

*Verification: Boundary probes (`nt=31/32/33/195/265/508/512`, `0`-byte error vs `TOSH_C15C_TRACE`): `nt=33` **`3.82x` (8K) / `3.01x` (128K)**, `nt=195` **`1.86x` / `1.72x`**, `nt=508` **`1.57x` / `1.31x`**, exact `nt=512` **`1.565x` (`1.606x` chunk, `kl=0.0`)**; `test-c`, `test-kv-cache`, `test-moe-routing`, and 4-die `MTL_DEBUG_LAYER=1` (`0` warnings, incl. `size==0` blit fix in `ggml-metal-context.m`) `test-llama-archs -a '^(glm-loop|inkling2_loop|deepseek2)$'` (`34/34`, `NMSE <= 9.41e-10`, covering `--no-op-offload`, `--moe-cache-mib 0`, `-np 2 --kv-unified`, and `pass_idx`); Kill-the-Mutant (`devices[0]` killed at `test-llama-archs.cpp`, `rc=-6`, reverted green); C18 causal drift localization (`GGML_METAL_FUSION_DISABLE=1` and `TOSH_ADD_RMS_MUL_DISABLE=1` both yield literal `0.0` KL/TV and `0/103` layer routing diffs; `kl_check.py` PASS `0.0` KL / `100.0%` on MTP3 `align` `32/32` and pure-AR `score`/`align`/`xtf` `16/16` under `TOSH_ADD_RMS_MUL_DISABLE=1`); live 5-rung C15-C elastic resize `5/5` PASS (`256.9-304.7 ms`, `vfree >= 2.79 GiB`, `235/235` KV, `64/64` exact, `eq/ne=309/0`); live 4-die `MTL_DEBUG_LAYER=1` composition proofs (`GLM-5.4` C15-A+C15-C+C15-E `32/32` exact, `-np 2 --kv-unified` `16/16` exact `1.28-1.30x`, and 3-loop `Inkling-2-Mini --no-repack` `96/96` owner exec & exact `pass_idx=0,1,2`); full report in [docs/reports/C15_E_owner_prefill_placement.md](../docs/reports/C15_E_owner_prefill_placement.md).*

### Opt-In Elastic Direction 1 (`Idle KV -> Experts`) Residency (`C15-C`, Default OFF)

Allows `-cmoe` `llama-server` (`-np 1`) to advertise a `128K` logical context (`n_ctx_slot == 131072`, zero capacity loss) while starting physical KV at `8K` and lending `+12.1 GiB` of idle KV + compute VRAM to per-group `llama_moe_cache` buffers (`TOSH_C15C_ELASTIC=1`, reversible via `TOSH_C15C_ELASTIC_DISABLE=1`, plus standalone `TOSH_MOE_CACHE_DIE_MIB` per-die budget override and `TOSH_C15C_TRACE` JSONL telemetry; `0` overhead when unset). Reclaims KV ahead of prompt/decode growth via **Hybrid `1-drop + N-D2D`** compaction (`293-354 ms` across `8K -> 16K -> 32K -> 64K -> 128K -> 8K` with `470` live KV cells preserved, `70-85x` faster than full MPX PCIe bounce `21.2-25.1 s`, cutting cold-drop Turn 2 refill in half `12.38 -> 6.33 s`), paired with opt-in `MTLPurgeableStateEmpty` + sync flush eliminating `AMDRadeonX5000` `23.22 GiB` orphan retention and monotonic `lease_gen` / headroom guards. Direction 2 (`Experts -> KV`) stopped at C15-C.2 replay (`+0.59%` e2e / `-0.31%` p95 TTFT over tuned static `160K`). Measured on `GLM-5.4-LoopAware-IQ2` + `mtp-GLM-5.4-Q3_K_S` (`n_max=3`, `LLAMA_MOE_CACHE_DIRECT_IO=1`) across 4 cooled alternating ABBA arms (`OFF_1 -> ON_1 -> ON_2 -> OFF_2`, same binary, 4 held-out coding turns / `256` tok per arm, `peak 500.0 W / 48.0 C`, `min_free 2.84 GiB`):

| Arm (`GLM-5.4` 4-die `-cmoe` + MTP3, `adv_ctx=131072`, 4 held-out coding turns) | Physical KV / MoE Budget | E2E tok/s (Range) | Active Decode tok/s (Range) | ITL p95 (ms) | Decode Uploads / Total DIO (MiB) | Greedy Parity |
|---|---|---:|---:|---:|---:|---|
| `OFF` (Static Tuned `128K`, `DISABLE=1`, 2 arms) | `128K` / `69.7 GiB` | `0.6901` (`[0.6880, 0.6921]`) | `1.3117` (`[1.2940, 1.3294]`) | `2,952.0` | `560,058.6` / `1,042,840.3` (`73.14%`) | `512/512` (`100%`) |
| **`ON` (Elastic `8K <-> 128K`, `ELASTIC=1`, 2 arms)** | **`8K` (`->128K`) / `81.8 GiB`** | **`0.7724` (`[0.7717, 0.7731]`, `+11.93%`)** | **`1.5540` (`[1.5533, 1.5548]`, `+18.48%`)** | **`2,595.6` (`-12.07%`)** | **`467,295.3` (`-16.56%`) / `932,702.7` (`-10.56%`, `77.54%`)** | **`512/512` (`100%`)** |

*Verification: `test-c`, `test-kv-cache` (8 resize/host-stage/post-clear-rollback/live-guard checks), `test-server-component` (`91/91`, `568` assertions), `tools.c15c.test_c15c` (`8/8`), GPU 3 `MTL_DEBUG_LAYER=1` (`0` warnings) `test-llama-archs -a '^(glm-loop|inkling2_loop)$'` (`13/13`, 10 `check_c15c_elastic_resize` checks incl. GPU host-staging, KV/MoE rollback, and elastic+`stage_prot` rescaling, `NMSE <= 3.6e-9`, `-v 4` `hits > 0`), Kill-the-Mutant (`max_live > new_kv_size` guard caught `rc=134`, reverted green), live 5-rung parity (`64/64`), live automatic `prompt_grow` (`286.0 ms`) / `decode_grow` + `FORCE_KV_HOST_STAGE=1` (`348.6 ms`, `961` live KV) / `prompt_cache_grow` (`260.8 ms`, `1,993/1,993` cache hit) / `session_shrink` (`309.8-327.0 ms`) / `>2048` HTTP 400 refusal + recovery, and full report in [docs/reports/C15_C_elastic_expert_kv_residency.md](../docs/reports/C15_C_elastic_expert_kv_residency.md).*

### Opt-In Lazy Stage-Protected `-cmoe` Eviction Shielding (`C15-A`, Default OFF)

Adds an opt-in 9th `prot_class` LRU list with normalized-token-age linear-merge demotion to `llama_moe_cache` (`TOSH_MOE_CACHE_STAGE_PROT_PATH=<file>`, reversible via `TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1`, driven by optional request `trace_stage` metadata; `0` overhead, `0` extra splits, and `0.00 MiB` VRAM delta when unset/disabled) plus unified `MOETRC02` routing traces (`TOSH_MOE_TRACE_V2`). Evaluated on `GLM-5.4-LoopAware-IQ2` (`-sm layer -ts 27,22,28,23 -cmoe --moe-cache-mib 79872`, `LLAMA_MOE_CACHE_DIRECT_IO=1`) + `mtp-GLM-5.4-Q3_K_S` (`n_max=3`) across 5 cooled alternating ABBA arms (`OFF_1 -> STAGE_1 -> GLOBAL_1 -> STAGE_2 -> OFF_2`, 9 unseen held-out agent requests / 288 tokens, train-only `.prot` tables, `peak <= 419.9 W / 49.0 C`):

| Arm (`GLM-5.4` 4-die `-cmoe 78 GiB` + MTP3, 9 held-out reqs / 288 tok) | `ubatch <= 8` Hits / Misses | Live Uploaded MiB (vs `OFF`) | Total DIO Read MiB | Decode tok/s (Range) | ITL All p95 / Burst p50 (ms) | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| `OFF` (`ClassLRU`, `DISABLE=1`, 2 arms) | `247,085 / 70,422` (`77.82%`) | `685,213.9` (baseline) | `2,022,408.9` | `1.112` (`[1.074, 1.149]`) | `2,580.2 / 1,731.1` | `288/288` (`100%`) |
| `GLOBAL` (`__default__`, `rho=0.50`, 1 arm) | `249,252 / 68,255` (`78.50%`) | `663,789.6` (`-3.13%`) | `1,998,685.0` | `1.163` (`+4.63%`) | `2,452.4 / 1,658.1` | `288/288` (`100%`) |
| **`STAGE` (lazy `rho=0.75` + `0.50` fallback, 2 arms)** | **`250,699 / 66,808` (`78.96%`)** | **`649,249.7` (`-5.25%` / `-35.12 GiB`)** | **`1,984,057.4` (`-37.45 GiB`)** | **`1.194` (`[1.193, 1.194]`, `+3.87%` vs `OFF_2`, `+2.62%` vs `GLOBAL`)** | **`2,414.2 / 1,621.7`** | **`288/288` (`100%`)** |

*Verification: `test-c`, `test-server-component` (`91/91`, `568` assertions incl. `c15_trace_schema`), `test-moe-routing` (`0` failures), `tools.c15.test_c15` (`7/7`), GPU 3 `MTL_DEBUG_LAYER=1` (`0` warnings) `test-llama-archs` (`13/13` ON/DISABLE=1 + adversarial `NaN`/`4294967296` `.prot` rejection), `Inkling-2-Mini` `0`-diff live-vs-sim across `1024 MiB`, `256 MiB rho=1.0` (`9` live `prot_class` fallback evicts), `cpu_share=0.5`, and `-np 2` mixed-stage fallback + HTTP 400 validation + `100%` parity, Kill-the-Mutant (`>=` -> `<=` regressed `1,377 -> 1,366` hits, caught & reverted green), and full report in [docs/reports/C15_A_B_moe_stage_and_loop_residency.md](../docs/reports/C15_A_B_moe_stage_and_loop_residency.md).*

### Wave64 `F16` `LIGHTNING_INDEXER` (`lightning_indexer_w64.metal`, KDA-3 R6)

Replaces the stock `amd_mm64_f16` `LIGHTNING_INDEXER` kernel (`DK=128`, `F16` K, `n_batch > 32 && ntg_mm64 >= 64`) on AMD wave64 with the KDA-3 R6 wave-owned XOR-swizzled kernel (`NK=64, NB=64, NT=256`, `32 KiB` LDS, `th_max=512`, `th_width=64`, post-`h=0` `simdgroup_barrier`, exact baseline FP32 FMA order) compiled lazily with per-pipeline `MTLMathModeSafe` (`1 ms` compile on first indexer use, `0 ms` on non-indexer models; reversible via `TOSH_LI_W64_DISABLE=1` and `TOSH_LI_W64_MATH_SAFE=0|1`):

| Configuration (`NemoChonk-Nano-95B-UD-Q4_K_XL`, 4x Vega II Duo TP4, `F16` KV, `-ub 512`) | Stock `OFF` (`DISABLE=1`) | KDA-3 R6 `FAST` (`MATH_SAFE=0`) | KDA-3 R6 `SAFE` (Default) | Net Gain & Parity |
|---|---:|---:|---:|---|
| 64K TP4 ABBA (`state_d65536_main.bin`, `pp512@64K`, 2 paired cycles, `53 C / 745 W`) | `516.32 ms` (`991.6 t/s`) | `501.89 ms` (`1,020.1 t/s`, `-14.42 ms`, `1.0287x`) | **`496.06 ms` (`1,032.1 t/s`)** | **`-20.26 ms` (`1.0408x` / `+4.08%` e2e)**; `0.00 MiB` VRAM delta, `0` extra splits |
| 64K TP4 ABBA (`pp64@64K` / `tg64@64K`) | `224.41 ms` (`285.2 t/s`) / `46.23 t/s` | `224.04 ms` (`285.7 t/s`) / `46.15 t/s` | **`221.29 ms` (`289.2 t/s`)** / `46.18 t/s` | **`-3.12 ms` (`1.0141x`)** `pp64`; flat `tg64` (`-0.11%`); `64/64` exact greedy |
| `llama-bench` TP4 ABBA (`pp512@d16384` / `tg64@d16384`, `57 C / 803 W`) | `1,053.7 t/s` / `51.86 t/s` | Not measured | **`1,064.2 t/s`** / `51.80 t/s` | **`+1.00%`** `pp512@16K`; flat `tg64` (`-0.12%`) |

*Verification: Post-final-edit `MTL_DEBUG_LAYER=1` (`0` warnings) across both embedded (`GGML_METAL_EMBED_LIBRARY=ON`) and non-embedded (`GGML_METAL_EMBED_LIBRARY=OFF`) builds: `test-backend-ops -o LIGHTNING_INDEXER` (`40/40` `f16` default/`MATH_SAFE=0`/`DISABLE=1` + `304/304` all `type_K`, with `-inf` NMSE NaN fix in `test_lightning_indexer::err()`), `test-metal-graph-optimize` (`18/18` hit-asserted `fast`+`safe` bit-exact cases incl. `nb=33` with `0` bit diffs vs stock, `5/5` misaligned K/Q offset/stride & `ntg<64` guard refusals, `10/10` boolean env-flag cases, 4-thread concurrent lazy `MTLMathModeSafe` compile, plus non-embedded safe-math unavailable fallback & relative-path `chdir` probe), `test-llama-archs` (`20/20` 1-die + `35/35` 4-die TP4), `test-c`, Kill-the-Mutant (`0x3c7u -> 0x3c0u` killed both `14/14` active `test-metal-graph-optimize` cases and `test-backend-ops` `ERR=1.216 > 1e-6`); live TP4 `llama-server` `kl_check.py` (`3,328` `safe` / `2,720` `fast` hits, `0` `OFF` hits): `align` `mean_kl=0.0, max_tv=0.0, top1=100.00% (96/96)`, `decode` `mean_kl=2.31e-18, top1=100.00%`, `extend` `mean_kl=2.08e-5, top1=100.00%`, `xtf` `top1_hit=100.00%, ppl=1.246`, `-np 2 --kv-unified` `slot0=True, slot1=True`, plus final TP4 `llama-completion` 4,589-tok `OFF == FAST == SAFE` byte-exact parity (`160` hits each); Handoff v2 `index -> intake -> pilot -> compare` PASS.*

### Ling-3.3-flash (`560B`, `bailingmoe3`): TP4, KDA Fusion, Multi-Wave CSA Direct Sparse FA, Selective KDA `Q5_K`, & `128K` Turbo4

Full support and end-to-end 4x Vega II Duo optimization stack for `inclusionAI/Ling-3.3-flash` (`560B`, 72 layers = 63 KDA + 9 CSA MLA `DK=576/DV=512`, `kpool=4`, `top_k=2048`, 512E/8A MoE, centered M-RoPE + vision `mmproj`, and `Ling3 DSpark` `block_size=5`):

- **Runtime & Selective Re-Quant (`llama-quant.cpp`):** DSpark tuned to `--spec-draft-n-max 5 --spec-draft-p-min 0.0` reaches `22.29 t/s` (`85.0%` accept, `1.92x` over AR) under `-sm layer --fit on -fitt 3072` (beating `-cmoe 84 GiB` `7.54 t/s` and `n_max=3` `18.8-19.3 t/s`). Fixed unchanged-type imatrix guard in `llama-quant.cpp` to selectively re-quantize the 378 `Q8_0` KDA projections to `Q5_K` (`-4.43 GiB`, keeping MLA `wk_b`/`wv_b`/`indexer*` and `IQ1_M` intact; `+3.3%..+6.4%` speed, `-9 C`, `mean_kl=0.0232`, held-out 3-chunk `PPL` `22.78` vs `Q8_0` `23.17`; 24-chunk diverse imatrix `KDA_Q5K` cuts worst-case `max_kl` `-38.3%` `1.38 -> 0.85`, raises `extend top1` `86.7% -> 93.3%`, and tracks `Q8_0` `PPL` at `23.02`, with mixed `decode mean_kl` `0.0318`).
- **TP4 (`-sm tensor`), Split-CB Phase 2 Default, KDA Fusion (`Q8_0` & `Q5_K` `MUL_MAT_MULTI`, `raw_mode=2`), C3 Below-Bound Skip, & Multi-Wave `F16`/`Turbo4` Direct Sparse FA (`fa_prefill_sparse_w64.metal`):** Enabled 4-die TP4 (`+12.8%..+21.9%` pp / `+6.1%..+8.4%` tg vs `-sm layer`, `-6 C`); promoted acyclic split-CB hierarchical Phase 2 to default (decoupled from flat butterfly `flat_fused_exchange=1`, `36/36` soak reqs, `80,862` pp tok, `0` timeouts, `+0.22%` heavy-prefill delta vs fused-CB, reversible via `TOSH_MGPU_FUSED_EXCHANGE=1`); added `Q5_K` `MUL_MAT_MULTI` (`sw16` `th_max=1024`, `fw16r2` `th_max=768`, `TOSH_MV_MULTI_Q5K_DISABLE=1`) unlocking `100%` 4-way KDA fusion on `KDA_Q5K` (`+1.5%..+3.6%` decode, peak `13.00 t/s` AR, `100%` bit-exact); pre-emitted `wq/wk/wv/ssm_f_a` + `NORM_MUL_GATED` + `l2q/l2k` + `raw_mode=2` KDA safe gate; enabled C3 below-bound skip + reserve headroom fix (`-1.33 GiB/die` saved, `0` buffer growth warnings); added multi-wave GQA-sharing direct `src[8]` sparse FA for both `F16` (`dk576_dv512{_vk}_{1w_q2,4w_q8,8w_q16}_k4_f32`) and `Turbo4` (`dk640_dv640_turbo4{_vk}_{1w_q2,4w_q8,8w_q16}_k4_f32` + `dk256_dv256_turbo4_1w_q4_k8`, exact FP32, all `th_max=512`, `TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE=1`); and enabled `FP32_QK` for `DK=640` in `fa_dec_w64.metal` (`th_max=768`) to keep `below_bound`/`TURBO4_DISABLE=1` decode FP32-consistent with `src[8]`.

| Configuration (`Ling-3.3-flash-IQ1_M`, 4x Vega II Duo, non-quarantined guarded runs) | Prefill (t/s) | Decode (t/s) | Telemetry & Notes |
|---|---:|---:|---|
| Opt 4 + Opt 5A/5B (`4w_q8_k4`) clean 4/4 `status=ok` TP4 ABBA (`Q8_0`, `-ncmoe 24 -c 8192 -ub 128`): `OFF` -> **`ON`** | `short` `27.43 ->` **`27.92`**; `code` `35.39 ->` **`36.09`**; `pp512` `63.61 ->` **`64.31`**; `pp3200` `64.80 ->` **`66.08`** (`+1.97%`) | `short` `10.62 ->` **`11.34`** (`+6.83%`); `code` `10.51 ->` **`11.31`** (`+7.61%`); `pp512` `10.57 ->` **`11.35`** (`+7.43%`); `pp3200` `10.29 ->` **`10.57`** (`+2.72%`) | Identical warmup across all 4 arms (`49-50 C`, `< 0.7%` drift, `OFF1==OFF2` & `ON1==ON2` exact); `TOSH_CB_PROFILE=1` `tg128`: `OFF 9.96 -> Opt4 10.37 (+4.12%) -> Opt4+5A 10.70 (+7.43%)` (`-11.2%` Metal encode, `-13.5%` `cpu_wait`) |
| Isolated `Q5_K` `MUL_MAT_MULTI` clean 4/4 `status=ok` TP4 ABBA (`KDA_Q5K`, `-ncmoe 19 -c 8192 -ub 128`): `OFF` -> **`ON`** | `pp512` `72.94 ->` **`74.84`**; `pp3200` `77.16 ->` **`78.07`** (`+1.18%`) | `short` `12.68 ->` **`12.88`** (`+1.57%`); `code` `12.52 ->` **`12.85`** (`+2.62%`); `pp512` `12.48 ->` **`12.93`** (`+3.58%`, peak **`13.00`**); `pp3200` `11.90 ->` **`12.09`** (`+1.53%`) | `49-51 C`, `100%` bit-exact `OFF1==ON1==OFF2==ON2` across all 4 prompts, `7,812` per-die 4-way KDA hits (`100%` hit rate) |
| `-sm layer --fit on -fitt 3072` + GPU DSpark `n_max=5, p_min=0.0` (`Q8_0`, `-ub 128` / `KDA_Q5K`, `-ub 64`) | `pp512` `66.7` / `pp5916` `41.8` | `code` **`22.29`** (`85.0%` acc, `1.92x`) / `pp512` **`21.16`** | Best short-prompt interactive decode (`-ub 64` safe at `54-76 C`; `-ub 128` trips `82 C` on `pp>=946` under `-sm layer`) |
| `32K` `KDA_Q5K` TP4 (`-c 32768 -ncmoe 21 -ub 128`): post-`4w` `F16 src[8]` vs paired `Turbo4 src[8]` (`OFF` -> **`ON`**) | `pp16k (15,950t)`: `F16` **`70.8`** (`+3.1%` vs `1w`); `Turbo4` `65.95 ->` **`70.43`** (**`+6.79%`**, `-15.4s`) | `pp16k`: `F16` `11.65`; `Turbo4` `11.64 ->` **`11.88`** (**`+2.06%`**) | `Turbo4 src[8]` matches `F16` prefill within `0.5%`, beats `F16` decode `+2.0%`, cuts power/temp `694 -> 655 W / 55 -> 52 C`, and cuts MLA KV `3.39x` (`324.0 -> 95.6 MiB/die`) |
| `128K` `KDA_Q5K` TP4 + DSpark `n_max=5 -cmoed` (`-c 131072 -ncmoe 25 -ctk/-ctv/-ctkd/-ctvd turbo4`): `OFF` -> **`ON`** | `pp8k (7,992t)`: `58.64 ->` **`60.32`** (**`+2.87%`**) | `18.50` (`82.2%` acc) / `15.49` (`62.5%` acc; prior `-ncmoe 24` **`21.06`** @ `84.4%`) | `657 -> 634 W, 54 -> 50 C`; `382.5 MiB/die` Turbo4 MLA KV (`-3.65 GiB` vs F16 + `-76.6 MiB/die` peak VRAM saved) |

*Verification: Post-final-edit `MTL_DEBUG_LAYER=1` (`0` warnings): `test-backend-ops -o FLASH_ATTN_EXT -p '(top_k=|hsk=640.*turbo4)'` (`34/34` + `55/55` `-p turbo4`, `9/9` each `NW=1/8`, incl. 9 `TURBO4_0` `dk256`/`dk640` `vk=0/1` cases & dense `dk640` `fa_dec_w64` `th_max=768`), `test-metal-graph-optimize` (`Q5_K MUL_MAT_MULTI` guards/misaligned/disable + `sw16`/`fw16r2` `<= 1.07e-4` `th_max=1024/768`, `20/20` `C5_SSM_KDA_GDN`, `52/52` `FA prefill sparse-list` incl. 16 `TURBO4_0` cases, exact live-560B `k=2051` shapes all `th_max=512`, & `fa_dec_w64 dk640_turbo4` large-Q MLA cancelling/overflow regression), 4-die `test-ling33` (ALL 7 suites, `443` hits, incl. `F16`/`Q8_0`/`Q5_K` 1-die/TP4 + `7e` `non-unified`/`unified` `-np 2` `Turbo4 src[8]` `<= 5.8e-7 / 8.07e-8`), 4-die `test-backend-allreduce` (`891/891`, cross-PCIe TP2 `140.75 us/run` default), 4-die `test-llama-archs` (`bailingmoe3` `7/7`, `nemochonk` `7/7`, `glm5-next` `7/7`), `test-c3-sparse-skip`, `test-c`, `test-bailingmoe3-mrope`, `test-mtmd-impl`, `test-cpu-extra-bufts`; Kill-the-Mutant dead-pool sentinel fault (`max_NMSE=1.280`), `Turbo4` block-4 load omission (`ERR=0.296`, `6/6` `dk640` caught), and pre-fix `fa_dec_w64` `half2` large-Q MLA (`nmse_b4=0.974`, `nmse=1.000`) all verified green; TP4 split-CB Phase 2 soak `36/36` reqs (`80,862` pp tok, `0` timeouts); live 560B `kl_check.py` & `-np 2 --kv-unified`: `< 2048` `Q5_K MUL_MAT_MULTI` + `Turbo4` `decode mean_kl=1.85e-17, top1=100.00% (192/192)`, `> 2048` `Turbo4` updated `OFF` (`fa_dec_w64 FP32_QK`) vs `ON_src8` `tech_mix_3k med_kl=0.0261` (`6.6x` closer than prior `half2` `0.1717`, `mean_kl` `1.93x` lower `0.2094 -> 0.1083`), live `-np 2 --kv-unified -ctk/-ctv turbo4` (`7,995` cells, `3,456` hits incl. `1,116` concurrent `ne01=2`, `50.0 C`), held-out 3-chunk `README.md` `PPL` (`Q8_0 23.17`, `KDA_Q5K uncal 22.78`, `KDA_Q5K imatrix 23.02 +/- 2.6`).*

### P0-B + P2: Host-CPU Metal Encode Overhaul & 256-bit VNNI Multi-Token CPU `vec_dot` (`GLM-5.4` & `Qwen4-35B`)

Cuts host-CPU Metal graph encoding / fusion / Meta-split dispatch overhead (**P0-B**, reversible via `TOSH_P0B_DISABLE=1` plus per-component opt-outs) and accelerates multi-token (`n >= 2..4`, MTP3 verify & prefill) CPU weight-reusing `vec_dot_multi` kernels plus `IQ2_XS`/`Q2_K` `vpdpwssd` without triggering Cascade Lake AVX-512 License 2 frequency downclocking (**P2**, `0 zmm` across all touched integer/IQ/K-quant kernels):

- **P0-B (`ggml-metal-device.{h,cpp,m}`, `ggml-metal-fusion.{h,cpp}`, `ggml-metal-ops.cpp`, `ggml-metal-common.{h,cpp}`, `ggml-metal-context.m`, `ggml-backend-meta.cpp`):** Wait-free atomic open-addressing FNV-1a pipeline table with deduplicated value ownership (eliminates `[lib->lock lock]` & `std::string` allocs on hit), lock-free `ggml_metal_snprintf` (eliminates macOS `localeconv_l` global lock contention), `ops[0]`-indexed O(1) fusion table + per-graph `thread_local` env cache + 1-slot `can_fuse` cache, `n_cb == 1` dead `fusion_max` scan skip (`340 -> 0` samples), `thread_local` `ggml_metal_op` scratch reuse, multi-split `ggml-backend-meta` `cgraph->uid` cache (`156 -> 5` samples, `-97%`, validated jointly by atomic `stc_gen` + `slot_gen` counters and `cgraph_main_valid` tracking), hoisted `fb_residual_before` overlap scan with early break, cached `add_inplace_supported`, lock-free `fb_residual_get`, serial fused-held oneshot publish (`TOSH_MGPU_OS_PARALLEL=2` override), and `1024 KiB` default H2D parallel `memcpy` floor (`TOSH_STAGE_MEMCPY_MIN_KB`).
- **P2 (`arch/x86/quants.c`, `ggml-cpu.c`):** Pure 256-bit `ymm` (`AVX512VL+VNNI`, `0 zmm` on all touched quant kernels, `0` vector stack spills on `Q2_K`/`IQ2_*`/`IQ1_M`) `madd_epi16_acc()` (`vpdpwssd`) upgrades to `IQ2_XS` (`x1` `+6.7%..+16.4%`, `x4` `+28.8%` beating ZMM on both pure `x4` and mixed workloads, `0.00e+00` bit-exact), `IQ2_XXS` (`_multi` `+6.9%`, `0.00e+00`), `IQ2_S` (`_multi` `vpsignb` + single `sumi`, `0.00e+00`), `IQ1_S` (`_multi` split-`c` + `vpdpwssd`), `IQ1_M` (`_multi` fused `8*q+d` + 1 `_pdep_u64`/64 elems + split-`c`, **`+26.1%`**), and new `Q2_K` `x1`/`x2`/`x3`/`x4` wired into `ggml_get_vec_dot_multi` (**`+42.1%`**, `46.81 GB/s`, `0.00e+00`), plus dense `MUL_MAT` `vec_dot_multi` dispatch for `n=2..7` in `ggml_compute_forward_mul_mat_one_chunk` (`GGML_CPU_NO_MM_MULTI_DOT=1` toggle; `Q4_K 4096x4x4096` `235.03 -> 145.29 us`, `+61.8%` / `923.8 GFLOPS`).

| Workload & Configuration (Paired A/B vs `49c6e79` Post-P0-A+P1 Baseline) | Baseline (`49c6e79`) | New P2 Only (`TOSH_P0B_DISABLE=1`) | New P0-B + P2 (Default) | Net Delta & Parity |
|---|---:|---:|---:|---|
| `GLM-5.4` Arm 2 (4-die TP4, `36` GPU + `39` CPU, clean `-lm dio`, `pp338`/`tg47`, `--temp 0`) | `31.70` pp / `4.58` tg (`218.36 ms/t`) | `32.37` pp / `4.56` tg (`219.51 ms/t`) | **`32.94` pp / `4.92` tg (`203.11 ms/t`)** | **`+3.9%` pp / `+7.4%` tg (`-15.25 ms/t` vs base, `+7.9%` / `-16.40 ms/t` pure P0-B; `1.71x` vs `2.88 t/s` pre-P0-A)**; `100%` bit-exact `P0B OFF == ON` |
| `GLM-5.4` Arm 2 (4-die TP4, `36` GPU + `39` CPU, warm `-lm auto`, `pp265`/`tg47`, `--temp 0`) | `17.74` pp / `4.46` tg (`224.1 ms/t`, 2-run avg) | `17.94` pp / `4.44` tg (`225.2 ms/t`) | **`18.26` pp / `4.77` tg (`209.6 ms/t`)** (`4.81` on `pp353`) | **`+2.9%` pp / `+6.9%` tg (`-14.5 ms/t` vs base; `+7.4%..+10.3%` pure P0-B)**; `100%` bit-exact `P0B OFF == ON` |
| `GLM-5.4` Arm 1 (`-cmoe 94 GiB` + MTP3 `n_max=3`, 3-turn chat `--reasoning-budget 0`, `temp=0`) | `153.99 s` wall; T1 `2.19/3.33` (`765.6 ms/st`); T2 `9.09/3.64` (`587.7`); T3 `9.88/4.31` (`580.0`) | `142.63 s` wall (`+8.0%`); T1 `2.52/4.38` (`574.8`); T2 `10.92/4.01` (`571.7`); T3 `11.25/3.58` (`494.6`) | **`138.51 s` wall (`+11.2%`); T1 `2.55/4.55` (`553.4 ms/st`); T2 `11.19/4.10` (`558.7`); T3 `10.87/3.72` (`475.6 ms/st`)** | **3-turn wall `+11.2%` (`-4.12 s` pure P0-B on `100%` identical tokens `OFF == ON`); T1 step `1.38x` faster, T3 step `1.22x` faster (`-104.4 ms/step`), pp `+15%..+23%`** |
| `Qwen4-35B-A3B-UD-Q4_K_M` (100% GPU-resident 4-die TP4, warm `pp530`/`tg127`, `--temp 0`) | `788.96` pp / `58.47` tg (`17.10 ms/t`) | `804.37` pp / `58.23` tg (`17.17 ms/t`) | **`981.95` pp / `59.81` tg (`16.72 ms/t`)** | **`+24.5%` pp / `+2.3%` tg (`100%` bit-exact `sha=8dae9a44f81a` vs baseline)**; zero GPU-resident TP4 regressions |

*Verification: CPU `test-backend-ops` (`MUL_MAT` `1391/1391` across all 18 `vec_dot_multi` types + `MUL_MAT_ID` `261/261` across `iq2_xxs|iq2_xs|iq2_s|iq1_m|iq1_s|q2_K|q4_K`, default & `GGML_CPU_NO_MULTI_DOT=1`), non-VNNI + non-BMI2 runtime execution (`-mno-avx512f -mno-avx512vl -mno-avx512vnni -mno-bmi2`, normal + `+/-127` inputs, `<= 1.5e-5` vs generic), AVX1-only (`-mavx -mno-avx2`) & `-mno-avx2 -mno-avx` compile checks PASS, `test-quantize-fns` (all touched types PASS), `test-tiled-mulmat`, `test-llama-mmap`, `test-sampling`, `objdump` disassembly audit (`0 zmm` on all touched quant kernels, `0` vector stack spills on `q2_K`/`iq2_*`/`iq1_m`); `MallocScribble=1 MallocGuardEdges=1` stress tests (Meta `uid=0 <-> uid!=0` `cgraph_main`, `shape_active=0` + non-slotted buffer invalidation, `> 256` UID eviction, `shape_swap 0<->1`, `shape_reset`, `ggml_metal_snprintf` edge cases, and `ggml_metal_pipelines` concurrent resize & overwrite); GPU 3 `MTL_DEBUG_LAYER=1` `test-backend-ops` (`40/40` `MUL_MAT`, zero validation warnings), `test-kv-cache`, `test-backend-sched -v` (`43/107` pass, `64` skipped); 4-GPU `test-metal-graph-optimize` (`0` failures), `test-backend-allreduce` (`891/891` PASS), and `test-llama-archs` (`55/55` PASS across `glm-loop`, `glm-dsa`, `deepseek2`, `qwen4exp`, `inkling2_loop`, `mimo2`); post-fix paired `P0B OFF == ON` bit-exact checks on `Qwen4-35B` TP4 (`pp821 851.17 -> 1017.17 +19.5%`, `tg127 57.82 -> 59.68 +3.2%`), `GLM-5.4` Arm 2 `-lm dio` (`pp526 27.04 -> 27.45`, `tg47 4.47 -> 4.91 t/s`, `223.46 -> 203.63 ms/tok`, `+9.8%` pure P0-B), and `GLM-5.4` Arm 1 `-cmoe 94 GiB + MTP3` default reasoning.*

### P0-A + P1: macOS `F_NOCACHE` Direct I/O, `moe_cache_reader`, Shared+4T H2D Staging, & Cascade Lake `Q8_K` Quantization (`GLM-5.4`)

Eliminates macOS XNU Unified Buffer Cache (UBC) pollution, single-threaded NVMe mmap page-fault stalls, WriteCombined H2D staging bottlenecks, and Cascade Lake 4 KiB multi-writer quantization stalls on `GLM-5.4-LoopAware-IQ2` (`199.87 GiB`) + `mtp-GLM-5.4-Q3_K_S.gguf` (`5.27 GiB`) across 4x Vega II Duo (`GGML_METAL_DEVICES=4 -ngl 99 -fa 1 -t 16 -c 8192 -b 512 -ub 256 --temp 0`):

- **P0-A.1 (`llama-mmap.cpp`, `llama-model-loader.cpp`):** Enables `--load-mode dio` (`F_NOCACHE` + page-aligned `pread()`, `>= sysconf(_SC_PAGESIZE)`) on macOS plus automatic independent-fd `F_NOCACHE` GPU-only tensor loading across `auto`/`mmap`/`none` (and restricts `POSIX_MADV_WILLNEED` to host-used ranges so GGUF headers, alignment gaps, and GPU tensors stay out of UBC). Verified `0.00 / 67.3 GiB` (`0.0%`) UBC residency across all 6 GPU-only GLM-5.4 shards, `0.00 / 2,279.7 MiB` GPU UBC on mixed CPU+GPU `MiniCPM5-2B` (`270.94 MiB` `CPU_Mapped` kept cached), and `0.00 / 5,002.6 MiB` GPU UBC on `mtp-Q3_K_S`.
- **P0-A.2 (`llama-moe-cache.cpp`):** Ports `llama_moe_cache_mem_available()` (Mach `host_statistics64` non-purgeable App Memory + `hw.memsize`) and the 8-thread `F_NOCACHE` `pread()` `moe_cache_reader` (`32 x 2 MiB` page-aligned slots per Metal die, `dio_ratio = 1.0` on macOS).
- **P0-A.3 (`ggml-metal-device.m`):** Defaults discrete-GPU `stage_set` / `stage_set_2d` (incl. small-`k` wide strided rows) to `MTLResourceStorageModeShared` + 4-thread parallel `memcpy` for `>= 512 KiB` while preserving 1-tensor/CB pipelining (GPU 3 H2D: `2 MiB` `7.91 -> 10.90 GB/s`, `4 MiB` `8.08 -> 11.14 GB/s`, `16 MiB` `7.37 -> 10.63 GB/s`).
- **P1.1 (`ggml-cpu.c`) & P1.2 (`arch/x86/quants.c`):** Keeps `<= 32 KiB` activation quantization single-threaded and partitions `> 32 KiB` whole rows (and single wide rows) in `>= 16 KiB` spans preferring 4 KiB page-aligned boundaries when feasible and falling back to 64-byte cache-line alignment (`40.8x` on `7 KiB` `write+barrier+16T read`), plus replaces the placeholder `quantize_row_q8_K()` with pure 256-bit AVX2 (`0 zmm`, `9.431 -> 0.904 us`, `10.44x` vs scalar ref, `memcmp == 0` bit-exact incl. tiny-normal/subnormal `iscale` overflow guard).

| Arm & Configuration (`GLM-5.4-LoopAware-IQ2` + `mtp-Q3_K_S`, 4x Vega II Duo) | Prompt (t/s) | Decode (t/s) | Step / Latency & Telemetry (`100%` bit-exact parity) |
|---|---:|---:|---|
| Arm 1 (`-cmoe 94 GiB` + MTP3, 3-turn chat): Cold `DIO=0` (P0-A.2 OFF) | `0.45` / `1.93` / `1.77` | `2.16` / `3.69` / `4.82` | Turn 3 `692.9 ms/step`; 3-turn wall `341.1 s`; `majflt=28.9M`; RSS `162.2 GiB` |
| Arm 1 (`-cmoe 94 GiB` + MTP3, 3-turn chat): Warm `DIO=0` (P0-A.2 OFF) | `0.74` / `2.25` / `1.71` | `1.99` / `4.34` / `5.08` | Turn 3 `657.4 ms/step`; 3-turn wall `292.4 s`; `majflt=12.0M` |
| Arm 1 (`-cmoe 94 GiB` + MTP3, 3-turn chat): `P0-A.3 OFF` (`WC+1T`, DIO ON) | `1.86` / `2.45` / `2.72` | `3.83` / `5.82` / `6.30` | Turn 3 `530.1 ms/step`; 3-turn wall `180.4 s` (`+36%..+39%` pp from P0-A.3) |
| Arm 1 (`-cmoe 94 GiB` + MTP3, 3-turn chat): `P1.1 OFF` (`QUANT_OLD=1`) | `2.49` / `3.34` / `3.73` | `4.17` / `5.69` / `5.77` | Turn 3 `579.5 ms/step`; 3-turn wall `152.1 s`; `majflt=2,834` |
| **Arm 1 (`-cmoe 94 GiB` + MTP3, 3-turn chat): ALL ON (`P0-A + P1`)** | **`2.55` / `3.34` / `3.77`** | **`4.08` / `5.80` / `6.36`** | **Turn 3 `155.9 ms/tok` (`525.2 ms/step`, `77.6%` acc, mean len `3.37`, hit `72.83%`); 3-turn wall `149.6 s` (`2.28x` vs cold / `1.95x` vs warm mmap); load `16.7-17.7 s`; RSS `76.8 GiB`; `614.4 GiB` direct I/O** |
| Arm 2 (TP4, `36` GPU + `39` CPU, `-lm auto` warm, `P1.1 OFF`) | `7.59` (`42t`) | `4.04` | `247.8 ms/tok`; `majflt=0`; `66.16 GiB` locked UBC (`96.3 GiB` free RAM) |
| **Arm 2 (TP4, `36` GPU + `39` CPU, `-lm auto` back-to-back warm, ALL ON)** | **`7.55` (`42t`)** | **`4.30`** | **`232.6 ms/tok` (`+6.4%` P1.1); `majflt=0`; `0.0%` GPU-shard UBC; zero swap (`3.81x` vs warm-UBC swap collapse `1.13 t/s` / `majflt=30,910`)** |
| Arm 2 (TP4, `36` GPU + `39` CPU, `-lm dio` clean, `P1.1 OFF`, `255t`) | `27.19` | `4.40` | `227.4 ms/tok`; `majflt=4`; `108.4 s` load |
| **Arm 2 (TP4, `36` GPU + `39` CPU, `-lm dio` clean, ALL ON, `255t`)** | **`27.27`** | **`4.69`** | **`213.4 ms/tok` (`+6.6%` P1.1; `+62.8%` vs `2.88 t/s` / `347.6 ms/tok` baseline); `majflt=0`; `0.00 GiB` UBC added; `108.5 s` load** |

*Verification: `test-llama-mmap` (`7/7`, `510/510` assertions incl. `apple_direct_at_and_no_prefetch` `mincore()` check), CPU `test-backend-ops` (`MUL_MAT` `1158/1158` `iq2/iq1/q4_K/q8_0/f16/bf16`, `MUL_MAT_ID` `243/243`), GPU 3 `test-backend-ops` (`MUL_MAT` `42/42`, `MUL_MAT_ID` `2/2`) + 2D/1D `stage_set` stress (`24/24` across default/`MIN_KB=0`/`WC+1T`), `test-kv-cache` PASS, `test-backend-sched -v` (`43/107` pass, `64` skipped), `LLAMA_APPLE_DIRECT_GPU_LOAD=0/1` bit-exact & UBC check, `-mno-avx2` compile check, and 4-die `test-llama-archs` PASS across `glm-loop` (`12/12` default & `LLAMA_MOE_CACHE_DIRECT_IO=1`), `glm-dsa` (`7/7`), `inkling2_loop` (`11/11`), and `deepseek2` (`11/11`).*

### GLM-5.4 (`glm-loop`) Support, `-sm tensor` TP4, & Looped MoE Cache (`-cmoe`)

Adds `glm-loop` (`GLM-5.4`, 78 physical layers = 3 dense + 75 MoE `256E/8A` with `blk.26..53` looped 2x -> 106 virtual layers / 103 MoE passes, MLA `576/512` + `32H` DSA indexer + `SWA=128` second pass, PR #35707), `-sm tensor` TP4 support for `glm-dsa`/`glm-loop` (PR #35214), and looped MoE cache upgrades (split-local host weight copies & multi-device/looped cache backports PR #33256, #33130, #34482, #34911, plus 2x pass-weighted water-filling, true token-age LRU, Metal 4 GiB max-buffer bank splitting, and 100%-cache zero-split elimination). Measured on `GLM-5.4-LoopAware-IQ2` (`199.87 GiB`: `72.70 GiB` `IQ2_XXS`, `58.10 GiB` `IQ2_XS`, `26.91 GiB` `IQ2_S`, `23.62 GiB` `IQ1_M`, `17.34 GiB` `Q8_0`) + standalone MTP `mtp-GLM-5.4-Q3_K_S.gguf` (`5.27 GiB`) on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -ngl 99 -fa 1 -t 16 -c 8192 -b 512 -ub 256 --temp 0`):

| Configuration (`GLM-5.4-LoopAware-IQ2`, 4x Vega II Duo) | Prompt (t/s) | Decode (t/s) | Latency & Speculative / Cache Telemetry |
|---|---:|---:|---|
| TP4 (`-sm tensor`, 28 looped + 8 non-looped GPU, 39 layers CPU, AR) | `0.79 t/s` | `1.71 t/s` | `586.3 ms/tok` (hybrid GPU/CPU partial offload baseline) |
| `-sm layer` + `19 GiB` MoE cache (`cpu-share 1.0`, `blk.26..53` pinned `7/7/7/7`, AR) | `1.07 t/s` | `2.78 t/s` | `359.1 ms/tok` (`47.4 s` load; `+62.6%` AR decode vs TP4 hybrid) |
| `-sm layer` + `15 GiB` MoE cache (`cpu-share 1.0`, `blk.26..53` pinned `6/8/8/6`) + MTP3 | `6.67 t/s` (warm) | `5.12 t/s` (warm) | `195.4 ms/tok` (`674 ms/step`, `81.53%` acc, mean len `3.45`, hit rate `18.95%`, `MTL3` free `240 MiB`) |
| Full dynamic `-cmoe` `88 GiB` (`2x`-weighted, `-ts 26,27,27,20`) + MTP3 | `8.21-11.40 t/s` (warm) | `4.66-4.74 t/s` (warm) | `625-682 ms/step`, peak `5.62 t/s`, looped `2x` coverage `47.1%/52.9%`, hit rate `59.55%` |
| Full dynamic `-cmoe` `94 GiB` (`2x`-weighted, `-ts 25,26,27,22`) + MTP3 | **`8.97 t/s`** (warm) | **`5.23 t/s`** (warm) | **`191.1 ms/tok`** (`701 ms/step`, peak **`6.17 t/s`**, `89.68%` acc, mean len `3.67`, hit rate `63.23%` / `>8` `71.81%`, looped `2x` coverage `50.0%/55.7%`, free VRAM `1944/1775/2158/1659 MiB` across `MTL0..MTL3`) |

*Verification: `test-backend-sched -v` (`43/107` pass, `64` skipped), `test-kv-cache` PASS, and 4-die `test-llama-archs` PASS across `glm-loop` (`12/12`, incl. 4-die `Meta` TP4 `NMSE 3.48e-06` and 4x `MoE cache*` `1.1e-09`), `inkling2_loop` (`11/11`), `deepseek2` (`11/11`), and `glm-dsa` (`7/7`).*

### C7: Wave64 `BK=64` Tiled Prefill GEMM (Dense & MoE, All 29 Wave64 Types)

Doubles the K-tile to `BK=64` across both dense `MUL_MAT` (`128x64` / `64x64` / `64x32`) and MoE `MUL_MAT_ID` (`TM16` / `TM32`) wave64 kernels using conflict-free bank-padded (`stride_u4=9`) and XOR (`stride_u4=8`) `uint4` (`ds_read_b128`) LDS, 21 pair-amortized 32-element dequantizers (`dequantize_c7_pair`, plus `IQ4_NL`/`IQ4_XS` 256-entry `half2` LDS LUT and direct `F16`/`BF16`/`F32` loads), CU wave-fill-gated `128x64` (`tg_128 >= 128` with `>= 75%` fill across 64 Vega CUs or `>= 384` WGs, `th_max=512`, `c7_bpre=0` on 8 heavy-register types to prevent spills) + X-strip `swz=4` L2 swizzle, `TM16` `XOR` (`10 KiB` LDS -> `th_max=768` = 12 waves/CU except `Q2_K`/`Q4_K` `PAD`) + `TM32` `PAD` (`th_max=512`) with adaptive dead-column skipping, and recalibrated C12 `cut0` (`3` for 1-3 bit IQ / K-quants / `Q5_0` / `Q8_0`, `4` for `IQ4_NL`). Unblocks wave64 dense `Q8_0`, dense `IQ4_NL < 384`, and MoE `Q4_K` `TM32` on top of C12. Single-die GPU 3 dense `MUL_MAT` (`4096x512x14336`) climbs to **`11.2-13.5 TFLOP/s`** across all quants (`mxfp4` `9.77 -> 13.47`, `q4_K` `10.23 -> 12.94`, `iq4_nl` `8.08 -> 12.88`, `q2_K` `9.97 -> 12.88`, `nvfp4` `9.74 -> 12.82`, `q4_0` `10.67 -> 12.53`, `q8_0` `8.55 -> 12.18`, `iq2_xxs` `7.38 -> 12.06`, `iq1_s` `8.49 -> 12.03`, `iq3_xxs` `7.90 -> 11.41`, `iq3_s` `7.33 -> 11.25`, `f16` `11.72 -> 12.60`, `bf16` `11.53 -> 12.34 TFLOP/s`). Measured paired alternating `TOSH_C7_DISABLE=1 -> ON` in the same binary (2 alternating pairs x `r=3`; warm Pair 2 reported where Pair 1 OFF had cold page-cache warmup):

| Model & Placement | Metric | C7 OFF (`TOSH_C7_DISABLE=1`) | C7 ON (Default) | Gain |
|---|---|---:|---:|---:|
| `Muse-Glimmer-30B-Heretic-IQ4_NL` (1-die GPU 3) | `pp64` / `pp256` / `pp512` (`tg64`) | `116.6` / `159.2` / `179.5 t/s` (`27.8`) | **`167.1` / `246.1` / `258.3 t/s`** (`27.9`) | **`+43.3%` / `+54.6%` / `+43.9%`** (flat tg) |
| `Muse-Glimmer-1.5-30B-Q8_0` (1-die GPU 3) | `pp64` / `pp128` / `pp256` / `pp512` / `pp2048` (`-ub 2048`) | `129.3` / `160.2` / `186.3` / `192.3` / `201.6 t/s` | **`169.9` / `206.6` / `241.3` / `253.4` / `266.9 t/s`** | **`+31.5%` / `+29.0%` / `+29.6%` / `+31.8%` / `+32.4%`** (`tg64` `20.5 -> 20.5`) |
| `Muse-Glimmer-1.5-30B-Q8_0` (4-die TP4) | `pp64` / `pp128` / `pp256` / `pp512` / `pp2048` (`-ub 2048`) | `194.4` / `282.5` / `389.9` / `449.6` / `466.6 t/s` | **`231.3` / `341.3` / `470.8` / `549.2` / `613.5 t/s`** | **`+19.0%` / `+20.8%` / `+20.7%` / `+22.2%` / `+31.5%`** (`tg64` `35.7 -> 35.8`) |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (1-die / 4-die TP4) | `pp512` (`pp64` / `pp256`) | `203.6` / `462.7 t/s` | **`254.7` / `553.6 t/s`** (`+27.3%/+33.0%`, `+19.5%/+18.3%`) | **`+25.1%` / `+19.7%`** (`tg64` flat) |
| `Qwen3.8-27B-Q4_K_P` (1-die / 4-die TP4) | `pp64` / `pp256` / `pp512` | `110.1/161.7/181.1` & `189.0/372.2/466.2 t/s` | **`138.9/209.1/239.2`** & **`223.5/444.9/548.8 t/s`** | **`+26.2%/+29.3%/+32.1%`** & **`+18.3%/+19.5%/+17.7%`** (`tg64` flat) |
| `Qwen3-Embedding-8B-f16` (1-die) / `K2-Horizon-36B-BF16` (4-die layer) | `pp64` / `pp256` / `pp512` | `348.9/698.2/772.2` & `278.1/642.8/737.8 t/s` | **`386.2/731.3/811.5`** & **`323.5/687.7/778.4 t/s`** | **`+10.7%/+4.8%/+5.1%`** & **`+16.3%/+7.0%/+5.5%`** (`tg64` flat) |
| `GLM-5.3-Flash-UD-IQ3_XXS` (320B, 4-die TP4) | `pp64` / `pp256` / `pp512` (`tg64`) | `117.7` / `240.5` / `324.6 t/s` (`34.3`) | **`147.6` / `368.3` / `503.8 t/s`** (`34.2`) | **`+25.4%` / `+53.1%` / `+55.2%`** (flat tg) |
| `MiniMax-M3.1-Flash-UD-IQ2_XXS` (428B, 4-die TP4, `blk.59` CPU) | `pp64` / `pp256` / `pp512` (`tg64`) | `110.9` / `233.4` / `299.6 t/s` (`26.8`) | **`138.5` / `307.1` / `415.3 t/s`** (`26.9`) | **`+24.8%` / `+31.6%` / `+38.6%`** (flat tg) |
| `Inkling-2-Mini-IQ4_NL` (1-die GPU 3) | `pp64` / `pp128` / `pp256` / `pp512` (`tg64`) | `246.2` / `387.3` / `524.0` / `644.8 t/s` (`54.4`) | **`299.4` / `473.3` / `643.0` / `791.3 t/s`** (`54.3`) | **`+21.6%` / `+22.2%` / `+22.7%` / `+22.7%`** (flat tg) |
| `Inkling-2-Mini-UD-Q8_K_XL` (`NVFP4`+`BF16`, 1-die GPU 3) | `pp64` / `pp256` / `pp512` (`tg64`) | `281.5` / `641.6` / `770.2 t/s` (`47.8`) | **`314.8` / `658.7` / `788.6 t/s`** (`47.9`) | **`+11.8%` / `+2.7%` / `+2.4%`** (flat tg) |
| `Step-3.7-Flash-UD-IQ4_NL` (198B, 4-die TP4) | `pp64` / `pp256` / `pp512` (`tg64`) | `206.4` / `457.4` / `575.9 t/s` (`46.2`) | **`238.6` / `544.2` / `695.6 t/s`** (`46.2`) | **`+15.6%` / `+19.0%` / `+20.8%`** (flat tg) |
| `DeepSeek-V4.1-Flash-1214-UD-IQ1_S` (748B, 4-die TP4 `-b 2048 -ub 256`, warm) | `pp512` / `pp2048` (`tg32`) | `384.0` / `480.8 t/s` (`34.2`) | **`458.1` / `566.4 t/s`** (`34.1`) | **`+19.3%` / `+17.8%`** (flat tg) |
| `Inkling-2-Small-IQ1_S` (594B, 4-die TP4) | `pp64` / `pp128` / `pp256` / `pp512` (`tg64`) | `144.8` / `195.5` / `270.1` / `321.6 t/s` (`29.8`) | **`173.5` / `235.8` / `316.6` / `370.7 t/s`** (`29.8`) | **`+19.8%` / `+20.6%` / `+17.2%` / `+15.3%`** (flat tg) |
| `Qwen4-35B-A3B-UD-Q4_K_M` (1-die / 4-die TP4, warm) | 1-die `pp512` / TP4 `pp512` / TP4 `pp2048` (`-ub 2048`) | `936.9` / `1,206.9` / `1,423.1 t/s` (`55.3` TP4) | **`1,101.7` / `1,317.1` / `1,830.1 t/s`** (`55.5`) | **`+17.6%` / `+9.1%` / `+28.6%`** (flat tg) |
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` (124B, 4-die TP4) | `pp64` / `pp256` / `pp512` (`tg64`) | `247.6` / `538.4` / `679.7 t/s` (`39.5`) | **`271.9` / `600.9` / `768.2 t/s`** (`39.3`) | **`+9.8%` / `+11.6%` / `+13.0%`** (flat tg) |
| `MiMo-V2.6-Flash-MOPD-Q2_K` (309B, 4-die TP4) | `pp64` / `pp128` / `pp256` / `pp512` (`tg64`) | `296.7` / `415.1` / `540.7` / `691.2 t/s` (`49.3`) | **`309.9` / `483.7` / `600.1` / `769.1 t/s`** (`49.1`) | **`+4.5%` / `+16.5%` / `+11.0%` / `+11.3%`** (flat tg) |
| `NemoChonk-Nano-95B` (2-die TP2 / 4-die TP4) | `pp64` / `pp256` / `pp512` (`tg64`) | `320.3/697.2/828.9` & `296.1/850.2/1,223.9 t/s` | **`364.4/837.6/973.5`** (peak `1,014`) & **`318.1/933.2/1,289.7 t/s`** | **`+13.8%/+20.1%/+17.4%`** & **`+7.4%/+9.8%/+5.4%`** (flat tg) |
| `Hy4-flash-Q4_K_M` (219B, 4-die TP4, warm) | `pp64` / `pp256` / `pp512` (`tg64`) | `206.1` / `435.8` / `547.9 t/s` (`29.7`) | **`222.1` / `470.9` / `585.8 t/s`** (`29.5`) | **`+7.8%` / `+8.1%` / `+6.9%`** (flat tg) |

*Verification & controls: Master toggle `TOSH_C7_DISABLE=1` plus independent `TOSH_C7_MODE`, `TOSH_C7_XOR`, `TOSH_C7_FLUSH` (`64` default, `32` forced for `NVFP4`), `TOSH_C7_SWIZZLE` (`4` default), `TOSH_C7_128_MIN_TG`, `TOSH_C7_LUT_DISABLE`, and `TOSH_C7_BPRE`. Zero new CPU fallbacks, zero new graph splits (`splits=2`), and `0.00 MiB` VRAM delta (`Muse-Glimmer Q8_0` `475.70 MiB` compute; `GLM-5.3-Flash` `464.38 MiB` compute). GPU 3 `test-backend-ops` (`MUL_MAT` `303/303` default + `30/30` forced `128x64` + `2/2` `LUT_DISABLE=1` + `10/10` `XOR=1` + `17/17` `MTL_DEBUG_LAYER=1` zero validation warnings; `MUL_MAT_ID` `1382/1382` default across all 29 wave64 types + `F32`/`F16` `src1` + `39/39` `LUT_DISABLE=1`), `test-moe-routing` (`32/32` test, `70/70` stress, `MTL_DEBUG_LAYER=1`, and `TOSH_C7_DISABLE=1` all `0` failures), 4-GPU `test-metal-graph-optimize` (`0` failures, incl. `37/37` new C7 `128x64`/swizzle/`F16`/`XOR`/`LUT_DISABLE`/`4D`/`acc_f32`/unaligned cases), 4-GPU `test-llama-archs` (`77/77` across 11 target architectures; `1,092/1,101` full-repo sweep with `0` C7 regressions), and `test-c` PASS. Real-model greedy `--temp 0` (`OFF == ON`, 128 tok on ~400-472 tok prompts): `100%` verbatim on `Qwen3.8-27B` (`594/594`), `Inkling-2-Mini-IQ4_NL` (`240/240`), `Inkling-2-Mini-UD-Q8_K_XL` `NVFP4` (`240/240`), and `Inkling-2-Small-IQ1_S` TP4 (`240/240`); 3-chunk `README.md` `PPL` (`-c 512 -b 512 -ub 512`) improves or matches on `Muse-Glimmer Q8_0` (`27.6621 -> 27.6383`, `2.86 -> 2.22 s/pass`), `Muse-Glimmer IQ4_NL` (`40.7846 -> 40.7756`, `3.07 -> 2.27 s/pass`), `Inkling-2-Mini NVFP4` (`14.5390 -> 14.5349`), `Qwen4-35B` (`25.1360 -> 25.1349`, `0.87 -> 0.80 s/pass`), `MiMo-V2.6` (`24.7998 -> 24.5799`), and `Inkling-2-Small` (`13.0326 -> 12.9964`, `2.11 -> 1.90 s/pass`), while `GLM-5.3-Flash` (`33.3207 -> 33.9218`, `+0.12 sigma` on chunk 3 vs FP32 MoE truth `33.4456`) matches to 4 digits under `TOSH_C7_FLUSH=32` (`33.4506`) or `TOSH_MOE_HYBRID_CUT0=6` (`33.3249`).*

### C12: Routing-Aware MoE Execution (GPU Indirect Dispatch + Multi-Tier Hybrid Blockmaps + Adaptive `TM16`/`TM32`)

Exploits Zipfian expert routing skew directly on the GPU with zero CPU synchronization: single-pass `moe_emit_blockmap` partitions experts by live occupancy `cnt_b = off_s[b+1] - off_s[b]` into 1, 2, or 3 disjoint blockmaps (blockmap-driven wave64 `T0` `FC_mul_mv_id_bmap` or Tier-1 `FM=4` for cold `1..cut0`-row experts, `TM16` for medium `cut0+1..16`-row experts, and `TM32` for hot `17+`-row experts), writes exact `{grid_x, run_b, 1, 0}` (`{0, 0, 0, 0}` for empty tiers) indirect dispatch arguments for lookahead cross-projection `moe_cache` reuse, skips dead half-tile accumulators in `TM16` (`nr1 <= 8`) / `TM32` (`nr1 <= 16`) across `37/38` zero-spill wave64 kernels (`FC_mul_mm_adaptive`, excluding only `IQ4_NL` `TM16` to preserve `th_max = 1024`), and routes sparse small-batch K-quants/`IQ4_XS` (`ne02 >= 128 && ne21 <= 24 && T < ne02`) directly to `T0`. Measured paired alternating `TOSH_C12_DISABLE=1 -> ON` in the same binary (2 alternating pairs x `r=3`):

| Model & Placement | Metric | C12 OFF (`TOSH_C12_DISABLE=1`) | C12 ON (Default) | Gain |
|---|---|---:|---:|---:|
| `Inkling-2-Small-IQ1_S` (`384E/8A`, 4-die TP4 `-ub 512`) | `pp36` / `pp48` / `pp64` / `pp128` / `pp256` / `pp512` | `71.1` / `85.3` / `101.3` / `147.9` / `215.4` / `279.8 t/s` | **`107.0` / `125.5` / `143.8` / `194.1` / `269.3` / `323.2 t/s`** | **`+50.4%` / `+47.1%` / `+42.0%` / `+31.2%` / `+25.0%` / `+15.5%`** |
| `Inkling-2-Small-IQ1_S` (`384E/8A`, 4-die TP4 `-ub 256`) | `pp128` / `pp256` / `pp512` (`tg64` `-ub 512`) | `148.4` / `213.5` / `209.6 t/s` (`29.54`) | **`195.6` / `268.3` / `257.8 t/s`** (`29.57`) | **`+31.9%` / `+25.7%` / `+23.0%`** (`+0.1%` tg) |
| `MiMo-V2.6-Flash-MOPD-Q2_K` (`256E/8A`, 4-die TP4 `-ub 512`) | `pp32` / `pp36` / `pp48` / `pp64` / `pp192` / `pp512` | `211.0` / `187.6` / `218.2` / `245.9` / `458.6` / `639.2 t/s` | **`242.9` / `230.0` / `264.9` / `292.8` / `503.2` / `684.4 t/s`** | **`+15.1%` / `+22.6%` / `+21.4%` / `+19.1%` / `+9.7%` / `+7.1%`** (`tg64`: `48.6 -> 48.6`) |
| `Inkling-2-Mini-IQ4_NL` (`128E/8A`, 1-die GPU 3 `-ub 512`) | `pp32` / `pp36` / `pp64` / `pp128` / `pp256` / `pp512` | `199.8` / `135.3` / `205.2` / `345.5` / `484.6` / `620.9 t/s` | **`222.4` / `160.7` / `246.6` / `391.7` / `527.3` / `650.5 t/s`** | **`+11.3%` / `+18.8%` / `+20.1%` / `+13.4%` / `+8.8%` / `+4.8%`** (`tg64`: `54.6 -> 54.7`) |
| `NemoChonk-Nano-95B` (`512E/10A`, 2-die TP2 `MTL2,3`) | `pp36` / `pp64` / `pp128` / `pp256` / `pp512` (`tg64`) | `193.4` / `300.1` / `496.4` / `688.6` / `855.3 t/s` (`57.9`) | **`204.8` / `322.1` / `521.7` / `763.4` / `916.5 t/s`** (`58.1`) | **`+5.9%` / `+7.3%` / `+5.1%` / `+10.9%` / `+7.2%`** (`+0.3%` tg) |
| `NemoChonk-Nano-95B` (`512E/10A`, 4-die TP4 `-ub 512`) | `pp48` / `pp128` / `pp192` / `pp512` (`tg64`) | `253.5` / `565.8` / `720.9` / `1,184.3 t/s` (`55.9`) | **`261.3` / `582.7` / `748.5` / `1,214.3 t/s`** (`55.7`) | **`+3.1%` / `+3.0%` / `+3.8%` / `+2.5%`** (flat tg) |
| `Qwen4-35B-A3B-UD-Q4_K_M` (`256E/8A`, 4-die TP4, warm) | `pp4` / `pp6` / `pp8` / `pp16` / `pp32` / `pp64` / `pp512` | `143.8` / `183.3` / `213.7` / `300.1` / `422.6` / `361.2` / `1,191.0 t/s` | **`158.5` / `194.2` / `232.1` / `324.3` / `447.5` / `376.4` / `1,197.1 t/s`** | **`+10.2%` / `+5.9%` / `+8.6%` / `+8.1%` / `+5.9%` / `+4.2%` / `+0.5%`** (`16/16` wins) |
| `Qwen4-35B-A3B` TP4 + built-in MTP (`-ctxcp 0`, `--temp 0`) | `K=3` (`B=4` verify) / `K=5` (`B=6` verify) | `74.46` / `76.67 t/s` (`90/110`, `98/140`) | **`79.46` / `81.17 t/s`** (`100%` verbatim, exact draft counts) | **`+6.72%` / `+5.86%`** |

*Verification & controls: Master toggle `TOSH_C12_DISABLE=1` plus independent `TOSH_MOE_HYBRID_DISABLE`, `TOSH_MOE_INDIRECT_DISABLE`, `TOSH_MMID_ADAPTIVE_DISABLE`, and `TOSH_MOE_TRACE_DUMP=<path>`. Zero new CPU fallbacks, zero new graph splits, `< 40 KiB` extra scratch per `MUL_MAT_ID`. GPU 3 `test-moe-routing --mode test` (`32/32` NaN-prefilled edge cases) & `--mode stress` (`70/70` cases across all 28 wave64 types, `DMOE_PUBLISH` wide/narrow/MultiWG/all-`-1` sentinel, scaled `NVFP4`, `F16` `src1`, `ntg=640` `ne01=32768`, `bc_inp` `K=68/70` incl. `bf16e4x4` fix, non-contig `src0`/`ids`, `6x grid_x` overflow, alternating policies, `ne02=1024`, empty-slice lookahead; zero `MTL_DEBUG_LAYER=1` validation warnings incl. `{0,0,0}` indirect dispatch; `0` `th_max` drops across `67` audited `mul_mm_id` pipelines), 4-GPU `test-metal-graph-optimize` (`0` failures), GPU 3 `test-backend-ops` (`MUL_MAT_ID` `659/659` default + `995/995` `HYBRID_FORCE` `COLD=t0` + `414/414` post-fix, `MUL_MAT` `bf16` `228/228`), 4-GPU `test-llama-archs` (`69/69` across 10 MoE arches), and `test-c` PASS. Real `tosh-moe` dynamic MoE (`Inkling-2-Mini` `-cmoe --moe-cache-mib 4096`: `100%` verbatim `OFF == ON == full-GPU`), `d=4096` long-context `Inkling-2-Mini` (`+1.4%..+15.3%` across `pp16..512`/`tg64`), and `-np 2 --kv-unified -c 16384` `llama-server` multi-slot soak (`+3.7%..+9.2%` prefill, bit-exact `ON == NO_INDIRECT == NO_CACHE == NO_ADAPT`, identical graph reallocs) verified. Real-model greedy `--temp 0` (`OFF == ON`): `100%` verbatim on `Inkling-2-Mini` (`2531/2531` chars), `MiMo-V2.6` TP4 (`2555/2555` chars), `NemoChonk-95B` TP4 AR (`2522/2522` chars) & MTP `K=3` (`AR_ON == MTP3_ON == MTP3_OFF`), and `Qwen4-35B` TP4 MTP `K=3`/`K=5`; 3-chunk `README.md` `PPL` (`-c 512 -b 512 -ub 512`) improves on `Inkling-2-Small` (`15.0715 -> 14.9785`, `2.39 -> 2.08 s/pass`) and `Inkling-2-Mini` (`17.1093 -> 17.1020`, `1.08 -> 0.98 s/pass`), and matches on `MiMo-V2.6` (`24.1365 -> 24.1398`), `NemoChonk-95B` (`27.0005 -> 27.0261`, `0.81 -> 0.74 s/pass`), and `Qwen4-35B` (`24.0350 -> 23.5137`, equidistant `+/- 0.21` around FP32-T0 ref `23.7836 +/- 2.92`).*

### Plain Residual `ADD + RMS_NORM + MUL` Fusion for `n_peers == 0` (`P1-1` / `C11c`)

Fuses non-peer residual `ADD + RMS_NORM + MUL` (`GGML_METAL_FUSION_ADD_RMS_NORM_MUL`, `kernel_add2_rms_mul_f32_4`, `th_max = 1024`) across single-die, `-sm layer`, and non-AR / Hierarchical-AR TP2/TP4 prefill residuals while keeping `n_peers >= 1` `fb_residual` untouched. Register-buffering up to `2 x float4` (`ne00 <= 8192`) eliminates the second global read of the residual sum even at `pp512` (with a 2-pass fallback capped at `nrows <= 64` for `ne00 > 8192`, a zero-barrier 1-SG path when `nsg == 1`, and reversible `TOSH_ADD_RMS_MUL_DISABLE` / `TOSH_ADD_RMS_MUL_MAX_ROWS` env toggles). Measured paired alternating `TOSH_ADD_RMS_MUL_DISABLE=1 -> ON`:

| Model & Placement | Metric | Fusion OFF (`DISABLE=1`) | Fusion ON (`P1-1`) | Gain |
|---|---|---:|---:|---:|
| `Qwen3-VL-2B-Instruct` `Q8_0` (`D=2048`, 1-die GPU 3, 3 pairs) | `tg64` / `pp64` / `pp256` / `pp512` | `176.4` / `1080.2` / `2180.3` / `2456.0 t/s` | **`185.0` / `1085.8` / `2194.7` / `2476.4 t/s`** | **`+4.84%`** / `+0.51%` / `+0.66%` / **`+0.83%`** |
| `Qwen3.8-27B` `Q4_K_P` (`D=5120`, 2-die `-sm layer`, 2 pairs) | `tg64` / `pp64` | `25.79` / `104.32 t/s` | **`26.14` / `105.77 t/s`** | **`+1.36%`** / **`+1.39%`** |
| `Qwen3.8-27B` `Q4_K_P` (`D=5120`, 4-die `-sm layer`, 2 pairs) | `tg64` / warm `pp512` | `25.33` / `170.05 t/s` | **`25.66` / `172.40 t/s`** | **`+1.32%`** / **`+1.38%`** |
| `Qwen3.8-27B` `Q4_K_P` (`D=5120`, 1-die GPU 3, 3 pairs) | `tg64` (pairs 1 / 2 / 3) | `26.36` / `26.09` / `26.06 t/s` | **`26.87` / `26.45` / `26.28 t/s`** | **`+0.8%..+1.4%`** (`-10 MiB` compute VRAM) |
| `Qwen3.8-27B` `Q4_K_P` (`D=5120`, 4-die TP4 `-ub 512`, 2 pairs) | `pp64` / `pp256` / `pp512` (`tg64` `n_peers=3`) | `188.1` / `371.4` / `464.8 t/s` (`36.4`) | **`189.3` / `373.2` / `466.3 t/s`** (`36.3`) | **`+0.62%` / `+0.48%` / `+0.33%`** (beats `CAP64`) |
| `Qwen3-VL-32B` `Q4_K_M` (`D=5120`, 1-die GPU 3, 3 pairs) | warm `tg64` / `pp512` | `23.21` / `160.44 t/s` | **`23.47` / `160.67 t/s`** | **`+1.12%`** / `+0.14%` |
| `Ornith-1.5-35B-A3B` `Q5_K_S` (`D=2048`, 1-die GPU 3, 3 pairs) | `tg64` / `pp512` | `99.47` / `1073.1 t/s` | **`100.37` / `1074.8 t/s`** | **`+0.91%`** / `+0.16%` |

*Verification: `GGML_METAL_FUSION_DEBUG=1` hits `128/128` (`100%`) residual sites/pass on 64L `Qwen3.8-27B` (`-10.0 MiB` compute buffer, `splits = 2/2`, `0` changed reallocs), `84/84` (`100%`) on `MiniCPM5-2B`, and `40/40` `attn_residual` sites/pass on `Ornith-35B`; 4-GPU `test-metal-graph-optimize` (`0` failures, incl. `55/55` new `P1-1` cases covering all 3 kernel branches, 1-SG, 3D/4D, exact in-place `add_inplace`/`mul_inplace`, interposed `VIEW`, same-buffer disjoint/shifted views, zero-sum cancellation, shifted-overlap/alias/`w==add`/`rms_norm_inplace`/alignment/shape/use-count rejections, toggles, and real `ggml_backend_sched` `MUL_MAT(Q4_K)+ADD+RMS+MUL` & 4-layer `D=5120`/`D=12288` chains, plus GPU 3 `MTL_DEBUG_LAYER=1` PASS), 4-GPU `test-llama-archs` (`77/77` across 10 target architectures; `1,092/1,101` full-repo sweep with `0` P1-1 regressions), 4-GPU `test-backend-allreduce` (`891/891`), GPU 3 `test-backend-ops` (`ADD f32` `47/47`, `RMS_NORM f32` `61/61`), and `test-c` PASS. Real-model greedy `--temp 0`: `128/128` verbatim `OFF == ON` on `Qwen3.8-27B` 1-die, `Qwen3.8-27B` TP4 (`1-die == TP4`), `Qwen3.8-27B` + `DFlash2 BF16` (`draft 212/96`), `Qwen3-VL-32B`, and `Qwen3-VL-2B`, plus `64/64` verbatim on `MiniCPM5-2B` and `Gemma-4-E4B`; 3-chunk `README.md` `PPL` matches `OFF`/`FUSION_DISABLE` within fast-math reassociation tolerance (`Qwen3.8-27B` `18.5857 -> 18.5834`, `Qwen3-VL-2B` `50.0275 -> 50.0384`, `Ornith-35B` `33.4656 -> 33.5086` vs `FUSION_DISABLE` `33.4184`).*

### Per-Model FP32 AllReduce Precision Policy (`P0-3`: `LLM_ARCH_NEMOCHONK`)

Enables FP32 one-shot AllReduce by default for `LLM_ARCH_NEMOCHONK` (`llm_arch_prefers_f32_allreduce` -> `ggml_backend_meta_set_allreduce_f32` -> optional `ggml_backend_comm_set_f32` hook) without altering global `auto-f16 batch>=4` for any other TP4 architecture, while keeping `TOSH_MGPU_STAGE_F16` auto ON for Hierarchical 2x2 / bridged TP2 prefill and allowing clean opt-out via `TOSH_MGPU_ONESHOT_F32=0` (or `TOSH_MGPU_ONESHOT_F16=1`):

| Workload (`NemoChonk-Nano-95B-UD-Q4_K_XL` + `mtp-Q8_0`) | Opt-Out (`TOSH_MGPU_ONESHOT_F32=0`, `auto-f16`) | Default (`P0-3`, `f32, model policy`, zero env vars) | Notes / Reference |
|---|---:|---:|---|
| 4-die TP4 `-ub 512` `pp512` / `tg64` (`r=3`) | `1,192.3` / `54.4 t/s` | **`1,194.0` / `55.4 t/s`** | `0.0%` regression on headline prefill & decode |
| 2-die TP2 (`MTL2,MTL3`) `-ub 512` `pp16` / `pp512` / `tg64` (`r=2`) | `262.7` / `837.8` / `58.3 t/s` | **`258.7` / `850.6` / `58.5 t/s`** | Flat `pp512`/`tg64`, `-1.5%` `pp16`; uneven `-ts 4,5` MTP `K=3` `128/128` exact |
| 4-die TP4 `-ub 256` `pp128` / `pp256` / `pp512` (`r=3`) | `579.9` / `876.5` / `812.0 t/s` | `566.6` / `835.8` / `768.6 t/s` | `pp32/64`: `417.0/373.9 -> 340.8/289.5` (2x F32 one-shot wire) |
| 4-die TP4 `-np 4 --kv-unified` AR & MTP `K=3` (`batch=4..16`, `128` tok) | `33.43 t/s`/slot AR (`134.9` agg) | **`34.04 t/s`/slot AR (`136.2` agg)** | **`4/4` slots `128/128` exact == AR** for both AR and MTP `K=3` (`draft 161/65`) |
| 4-die TP4 uneven `-ts 1,2,3,4` + MTP `K=3` (`--temp 0`, `128` tok) | `64.86 t/s` (**diverges at line 7** vs AR) | **`64.33 t/s` (`128/128` verbatim == AR)** | Exact `draft 141/79`; `-np 2` uneven MTP, `TP3`, & `MERGE_AR=0` `128/128` exact |
| 3-chunk `README.md` `PPL` (`-c 512 -b 512`, `-ub 64` / `-ub 256`) | `23.6903` / `23.5469` | **`23.5825` / `23.6257`** | 2-die layer ref: `23.6065` / `23.6213` (post-edit `-ub 512`: TP4 `22.4278` vs layer `22.3950`) |

*Verification: 4-GPU `test-metal-graph-optimize` (`0` failures; Section 6 env policy truth table + Section 6c 2-GPU, 3-GPU, & 4-GPU cancelling-partial hardware tests: `def=0.06250/0.09375/0.10938`, hinted `f32=0.00000`, concurrent-backend isolation, mid-flight async toggle with `64->128 KiB` ring growth, `ONESHOT_F32=0`/`ONESHOT_F16=1`/`ONESHOT_F32=1` overrides, null/CPU/single-GPU/1-GPU-Meta no-ops, and once-per-`(n,mode)` logging with zero ping-pong spam), `test-llama-archs` (`42/42` 4-GPU across `qwen35`/`qwen35moe`/`qwen4exp`/`nemochonk`/`mimo2`/`glm5-next` confirming only `nemochonk` uses `f32, model policy` + `6/6` 3-GPU, `5/5` 2-GPU, `4/4` 1-GPU), `test-backend-allreduce` (`891/891` PASS), `test-speculative-mtp` (`16/16` PASS), `test-c` PASS, live 95B `TOSH_MGPU_ONESHOT_F16=1` CLI override, and real-model negative control (`Qwen4-35B-A3B` TP4 logs `auto-f16 batch>=4` unchanged).*

### Quick Win Pack (`C11a/b/d`): Element-Gated TP4 Collectives, Vectorized `add_inplace`, & MTP Slot Reset

Measured paired A/B on 4-die TP4 (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1 -b 512 -ub 256 -r 3`) comparing the legacy TP4 row-count threshold (`TOSH_MGPU_PEER_MIN_BATCH=512`) against the calibrated element threshold (`TOSH_MGPU_PEER_MIN_ELEMS=327680`, `1.25 MiB` F32 = `640 KiB` F16 wire, strictly decoupled from `TOSH_MGPU_ONESHOT_F32`) plus `pl_v4`-vectorized `ggml_metal_add_inplace_into` (`kernel_add_inp1_f32_4`), dead `TOSH_MGPU_PEER_FUSED` removal (~514 lines), and the `common/speculative.cpp` MTP `pending_h` reused-slot reset fix:

| Model (`n_embd`, Quant) | Metric (`-ub 256`) | Legacy (`PMB=512`) | New (`ELEMS=327680` + `pl_v4`) | Delta |
|---|---|---:|---:|---:|
| `Qwen3.8-27B` (`D=5120`, `Q4_K_P`) | `pp64` / `pp128` / `pp256` / `pp512` | `162.8` / `202.0` / `237.1` / `232.9 t/s` | **`188.7` / `275.4` / `372.1` / `361.2 t/s`** | **`+15.9%` / `+36.3%` / `+56.9%` / `+55.1%`** |
| `MiMo-V2.6-Flash-MOPD` (`D=4096`, `Q2_K`) | `pp64` / `pp128` / `pp256` / `pp512` | `249.5` / `326.0` / `389.2` / `381.9 t/s` | **`250.2` / `387.7` / `526.0` / `517.3 t/s`** | `+0.3%` / **`+18.9%` / `+35.1%` / `+35.5%`** |
| `NemoChonk-Nano-95B` (`D=3072`, `UD-Q4_K_XL`) | `pp64` / `pp128` / `pp256` / `pp512` | `368.6` / `520.2` / `665.3` / `627.9 t/s` | **`369.1` / `578.8` / `878.2` / `808.6 t/s`** | `+0.1%` / **`+11.3%` / `+32.0%` / `+28.8%`** |
| `Qwen4-35B-A3B` (`D=2048`, `Q4_K_M`) | `pp64` / `pp128` / `pp256` / `pp512` | `382.8` / `620.5` / `871.9` / `768.4 t/s` | `382.8` / `619.6` / `846.8` / `749.5 t/s` | `0.0%` / `-0.1%` / `-2.9%` / `-2.5%` |
| `test-backend-allreduce` (`64 MiB` F32) | 2-die `MTL2,3` (`STAGE_F16=0`) / 4-die Hier `F16` / `F32` | `32.82` / `39.15` / `74.31 ms` | **`3.43` / `9.79` / `15.40 ms`** (`19.56` / `10.29` / `6.54 GB/s` bus) | **`9.57x` / `4.00x` / `4.82x`** |

*Telemetry & parity: `TOSH_MGPU_TRACE=1` on `Qwen3.8-27B pp256` confirms Infinity Fabric peer share rises from `0.0% -> 66.7%` (`5.28 GB`), cutting host-staged PCIe bytes `-75.0%` (`10.57 -> 2.64 GB`) and collective GPU time `18.8x` (`8,454 -> 449.9 ms`). Decode (`tg64`) and `-ub 512` prefill remain flat across all 4 models. `NemoChonk` keeps `768`-wide latent MoE AllReduces on fused One-Shot while routing `3072`-wide main AllReduces through Hierarchical 2x2. Verification: `test-speculative-mtp` (`16/16` CPU+GPU incl. `set_state`, partial-prefix reuse, and `step35` `chain_heads` `n_layer_nextn=2`; mutation-verified), live `llama-server` TP4 MTP parity on `Qwen4-35B-A3B` (`-np 1 --no-cache-prompt` `30/15` & `27/9`, `-np 2 --kv-unified` concurrent reused-slot `cache_prompt: false` `20/20`, and `cache_prompt: true` checkpoint restore + 1-tok suffix `17/14` verbatim), `test-metal-graph-optimize` (4-GPU `0` failures, incl. `13/13` `add_inplace` `pl_v4`/fallback/empty/non-contig), `test-backend-allreduce` (`891/891` PASS default & `PEER_MIN_ELEMS=0`), `test-llama-archs` (`35/35` PASS), and `test-backend-ops -o ADD -p type=f32` (`47/47` PASS).*

### Architecture Expansion: `Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B-A7B-Preview`, & `MiMo-V2.6-Flash-MOPD`

Measured sequentially on 1-die (`GGML_METAL_DEVICE_INDEX=3`), 2-die headless bridged Duo (`GGML_METAL_DEVICE_LIST=2,3`), and 4-die (`GGML_METAL_DEVICES=4`) Vega II Duo after backporting Mistral NemoChonk support (`#35028`, `#35052`, `#35206`):

| Model & Quant (Size) | Placement & Flags | `pp512` (`d=0 / 4K / 16K`) | `tg64` (`d=0 / 4K / 16K`) | Max-Die VRAM & Parity |
|---|---|---:|---:|---|
| `Muse-Glimmer-1.5-30B` `UD-Q4_K_XL` (`14.60 GiB`) | 1-die GPU 3 (`-fa 1`) | `218.1` / `200.6` / `187.3 t/s` | `27.4` / `26.1` / `25.5 t/s` | `14.87 GiB` (`splits=2`, `0` CPU fallbacks) |
| `Muse-Glimmer-1.5-30B` `UD-Q4_K_XL` (`14.60 GiB`) | 4-die `-sm tensor` (`-fa 1`) | **`465.1`** / `433.0` / `388.7 t/s` (`2.13x`) | **`38.6`** / `35.9` / `34.8 t/s` (`1.41x`) | `4.12 GiB/die` (`64/64` exact `1-die == TP4`) |
| `Muse-Glimmer-1.5-30B` `Q8_0` (`27.57 GiB`) | 1-die GPU 3 (`-fa 1`) | `197.7` / `184.2` / `168.9 t/s` | `20.6` (`568 GB/s`) / `19.7` / `19.1 t/s` | `27.51 GiB` (`splits=2`, `0` CPU fallbacks) |
| `Muse-Glimmer-1.5-30B` `Q8_0` (`27.57 GiB`) | 4-die `-sm tensor` (`-fa 1`) | **`453.0`** / `416.8` / `376.9 t/s` (`2.29x`) | **`34.9`** / `32.6` / `31.8 t/s` (`1.69x`) | `7.29 GiB/die` (`64/64` exact `1-die == TP4`) |
| `NemoChonk-Nano-95B` `UD-Q4_K_XL` (`49.70 GiB`) | 2-die `MTL2,MTL3` (`-sm tensor -fa 1`, C9+TP2+HC3) | **`851.3`** / **`749.0`** / **`594.6`** (`373.5` @ `64K`, **`1.97x`**) | **`57.7`** / **`57.4`** / **`54.3`** (`48.2` @ `64K`) / **`62.4`** MTP3 | `26.92 GiB` @ `128K` / `28.71 GiB` @ `256K` (`splits=2`, `256/256` exact) |
| `NemoChonk-Nano-95B` `UD-Q4_K_XL` (`49.70 GiB`) | 4-die `-sm tensor` (`-fa 1`) + MTP (`mtp-Q8_0`, C9+TP4+HC3) | **`1,194.9`** / **`1,068.1`** / **`916.3`** (`607.7` @ `64K`, **`2.99x`**) | **`56.0`** (`58.3` comp) AR / **`63.9`** MTP2 / **`60.9`** MTP3 (`47.2` @ `64K`) | `16.55 / 20.55 / 28.69 GiB` @ `256K / 512K / 1M` (`19.11 GiB` w/ MTP, `splits=2`) |
| `MiMo-V2.6-Flash-MOPD` `Q2_K` (`117.68 GiB`) | 4-die `-sm layer -fa 1 -ub 256` (C8) | `180.9` / `172.2` / `139.9 t/s` (`+38.4%` vs pre-C8) | `31.8` / `30.3` / `27.8 t/s` (`1.93x` vs pre-C8 `-fa 1`) | `30.10 GiB` max die (`splits=5`, `0` CPU fallbacks; was `101` splits) |
| `MiMo-V2.6-Flash-MOPD` `Q2_K` (`117.68 GiB`) | 4-die `-sm tensor -fa 1 -ub 512` (C8+C9) | **`647.0`** / **`598.5`** / **`490.0`** (`214.2`* @ `64K`) | **`48.7`** (`48.5` `-ub 256`) / **`46.9`** / **`45.2`** (`37.9`* @ `64K`) | `29.63 GiB/die` @ `4K` / `30.38 GiB/die` @ `64K` (`splits=2`, 5-digit exact `PPL`) |
| `MiMo-V2.6-Flash-MOPD` `Q2_K` (`117.68 GiB`) | 4-die `-sm tensor -fa 1 -ub 512` (`Q8_0` KV, C8) | **`609.1`** / -- / `476.4 t/s` | `42.6` / -- / `39.8 t/s` | `30.20 GiB/die` @ `64K`; `128K` fits all-GPU w/ `Q4_0`/`Q4_0+Q8_0` KV (`30.03 GiB/die`) |

*\*C8 adds native AMD wave64 Flash Attention across all 9 `{F16, Q8_0, Q4_0} x {F16, Q8_0, Q4_0}` KV pairs for asymmetric `DK=192, DV=128` heads with FP32 Q.K/P.V accumulation, eliminating all 48 CPU FA fallbacks (`splits 101 -> 5` layer / `2` TP4, `CPU compute 5,660 -> 53 MiB`), fixing the `-fa 0` `d=16K` decode drop (`20.2 -> 45.2 t/s` TP4 post-C9, `2.24x`), and unlocking all-GPU 4-die TP4 (`62/62` verbatim greedy EOS `-sm layer -fa 1 == CPU FA`; 3-chunk `PPL 6.6218` vs CPU FA `6.6258`). Cells marked `*` were measured pre-C9.*

### C9: Wave64 `Q2_K` & `MXFP4` MoE Overhaul (2-Die & 4-Die Vega II Duo)

Measured paired A/B in the same binary (`TOSH_C9_DISABLE=1` vs C9 ON) on 4-die TP4 (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`) for `MiMo-V2.6-Flash-MOPD-Q2_K` (`61.69 GiB` `Q2_K` gate/up + `49.94 GiB` `MXFP4` down, `256E/8A`) and 2-die headless bridged (`GGML_METAL_DEVICE_LIST=2,3 -sm layer -ngl 99 -fa 1`) + 4-die `-sm layer` MTP for `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (`44.62 GiB` `MXFP4` `512E/10A` + `mtp-Q8_0`). Combines zero-LDS burst-prefetched `v2` `mul_mv`/`mul_mv_id`, preloaded Tier-1 `FM=4` streaming (`moe_w64.metal`), branchless `e2m1_pk2` + `e8m0_to_fp32_s14` / shift-mask `Q2_K` `dequantize_words` (`+32%..+39%` `MXFP4` tiled GEMM), and skew-calibrated tier routing (`ne21 <= 32 && T <= ne02 -> T0 v2`, wide-K `MXFP4` `ne00 >= 768 && 0.25 < avg <= 1.0 && ne21 <= 64 -> T1 FM=4`, `ne02 <= 64` `avg <= 2 -> T1 FM=4`, `avg <= 12 -> TM16`):

| Model & Configuration | Metric | C9 OFF (`TOSH_C9_DISABLE=1`) | C9 ON | Gain |
|---|---|---:|---:|---:|
| `MiMo-V2.6-Flash-MOPD` TP4 (`-ub 256`) | `pp2` / `pp4` / `pp8` / `pp16` (`d=0`) | `71.1` / `107.4` / `139.7` / `162.8 t/s` | **`76.9` / `122.9` / `165.1` / `199.0 t/s`** | **`+8.1%` / `+14.4%` / `+18.2%` / `+22.3%`** |
| `MiMo-V2.6-Flash-MOPD` TP4 (`-ub 256`) | `pp32` / `pp64` / `pp128` / `pp256` (`d=0`) | `178.8` / `237.4` / `307.4` / `362.4 t/s` | **`213.4` / `254.6` / `325.7` / `387.8 t/s`** | **`+19.3%` / `+7.2%` / `+6.0%` / `+7.0%`** |
| `MiMo-V2.6-Flash-MOPD` TP4 (`-ub 256`) | `pp512` (`d=0 / 4K / 16K`) | `360.1` / `347.9` / `308.0 t/s` | **`380.9` / `368.2` / `324.5 t/s`** | **`+5.8%` / `+5.8%` / `+5.4%`** |
| `MiMo-V2.6-Flash-MOPD` TP4 (`-ub 256`) | `tg64` (`d=0 / 4K / 16K`) | `45.4` / `44.0` / `42.6 t/s` | **`48.5` / `46.5` / `45.2 t/s`** | **`+6.8%` / `+5.6%` / `+6.1%`** |
| `MiMo-V2.6-Flash-MOPD` TP4 (`-ub 512`) | `pp512` / `tg64` (`d=0`) | `622.8` / `45.5 t/s` | **`647.0` / `48.7 t/s`** | **`+3.9%` / `+7.1%`** |
| `MiMo-V2.6-Flash-MOPD` TP4 (`-ub 512`) | `pp512` / `tg64` (`d=4K / 16K`) | `583.1 / 481.2` & `44.1 / 42.6 t/s` | **`598.5 / 490.0` & `46.9 / 45.2 t/s`** | **`+2.6% / +1.8%` & `+6.4% / +6.1%`** |
| `NemoChonk-Nano-95B` 2-die (`MTL2,MTL3`) | `pp2` / `pp4` / `pp8` (`T0 v2`, `d=0`) | `71.2` / `101.7` / `114.3 t/s` | **`77.8` / `116.2` / `133.4 t/s`** | **`+9.3%` / `+14.2%` / `+16.7%`** |
| `NemoChonk-Nano-95B` 2-die (`MTL2,MTL3`) | `pp16` / `pp32` / `pp40` / `pp48` (`T1 FM=4`, `d=0`) | `129.2` / `154.9` / `138.7` / `154.6 t/s` | **`160.0` / `190.0` / `164.7` / `178.9 t/s`** | **`+23.9%` / `+22.6%` / `+18.8%` / `+15.7%`** |
| `NemoChonk-Nano-95B` 2-die (`MTL2,MTL3`) | `pp64` / `pp128` / `pp256` / `pp512` (`TM16`, `d=0`) | `186.8` / `255.2` / `331.8` / `412.4 t/s` | **`210.4` / `289.9` / `359.9` / `431.7 t/s`** | **`+12.6%` / `+13.6%` / `+8.5%` / `+4.7%`** |
| `NemoChonk-Nano-95B` 2-die (`MTL2,MTL3`) | `tg64` (`d=0 / 4K`) | `51.0` / `47.7 t/s` | **`53.7` / `51.3 t/s`** (`100%` exact) | **`+5.3%` / `+7.5%`** |
| `NemoChonk-Nano-95B` 4-die + MTP (`mtp-Q8_0`) | `n_max=1` (`71.1%` acc) / `n_max=2` / `n_max=3` | `48.87` / `43.32` / `39.11 t/s` | **`52.96` / `48.19` / `41.52 t/s`** (`100%` exact) | **`+8.4%` / `+11.2%` / `+6.2%`** |

*Parity & tests: `MiMo-V2.6` TP4 3-chunk (`12,288`-tok, `-ub 256`) `README.md` `PPL = 2.8447 +/- 0.07302` matches to all 5 digits on every chunk (`13.96 -> 13.16 s/pass`, `+6.1%`); `NemoChonk` 2-die AR (`128/128` and `116/116` EOS exercising `T1 FM=4` prompt eval `+26.2%` + `T0 v2` decode) and 4-die MTP `n_max=1/2/3` (`129/129`, `130/130`, `129/129`) are 100% verbatim identical; GPU 3 `test-backend-ops` (`112/112` `MUL_MAT_ID` x4 modes, `292/292` regression, `146/146` dense `MUL_MAT`) and `test-metal-graph-optimize` (`62/62` C9 cases) PASS.*

### NemoChonk-Nano-95B TP2/TP4, `HC=3` / GDP Fusions, & MTP (`2-Die` & `4-Die` Vega II Duo)

Native `-sm tensor` (`TP2` / `TP4`) for `LLM_ARCH_NEMOCHONK` (multi-segment `r=3` Householder GDP sharding, MQA `16Q/1KV` head sharding + mirrored KV/indexer, `512E/10A` latent `MXFP4` MoE sharding, and full Meta `rs_replay` MTP rollback support) combined with profile-guided Metal fusions and collective merging (all reversible via env toggles):

- **`HC3_WRITE` + `HC3_READ_NORM` (`TOSH_HC3_FUSE_DISABLE=1`):** Fuses all `72` `HC=3` stream writes and `101` stream read + RMS norm + mul chains (`~418` tiny ops/tok) into true FP32 Metal kernels (also eliminating `FP16` truncation from unfused `mul_mm_f32_f32_w64` on 3-stream residuals).
- **`MERGE_AR` (`TOSH_NEMOCHONK_MERGE_AR_DISABLE=1`):** Coalesces independent `attn_out` + `moe_latent` AllReduces via flat 1D `concat` for `n_tokens <= 16` (`100 -> 72` collectives/tok on both AR decode and MTP verify).
- **`RELU_CLAMP_SQR` (`TOSH_RELU_CLAMP_SQR_DISABLE=1`) & `GDP_REORDER` (`TOSH_NEMOCHONK_GDP_REORDER_DISABLE=1`):** Fuses 5-op `SCALE+TANH+SCALE+RELU+SQR` into 1 unary pass (`60/pass`, `-240` launches/tok), unlocks 4-way + 2-way GDP `MUL_MAT_MULTI`, 32 `RMS_NORM+MUL` fusions, and 100% `CONVOLVE_SILU_REPLAY` during MTP `rs_replay`.

**Paired A/B Ablation (`llama-bench -p 512 -n 64 -r 3`, `d=0`, `NemoChonk-Nano-95B-UD-Q4_K_XL`):**

| Placement & Stage | `pp512` (t/s) | `tg64` (t/s) | Incremental / Total Gain |
|---|---:|---:|---|
| 4-die TP4, all Obj2 toggles OFF (TP4 + C9 baseline) | `701.36 +/- 11.08` | `44.97 +/- 0.64` | baseline TP4 (`+75.7%` pp vs `-sm layer` `399.1`) |
| 4-die TP4 + `GDP_REORDER` (`MUL_MAT_MULTI` 4w+2w) | `708.68 +/- 1.52` | `46.17 +/- 0.68` | `+1.0%` pp / `+2.7%` tg |
| 4-die TP4 + `RELU_CLAMP_SQR` (`5-op -> 1`) | `713.78 +/- 2.39` | `47.09 +/- 0.83` | `+0.7%` pp / `+2.0%` tg |
| 4-die TP4 + `HC3_FUSE` (`HC3_WRITE` + `HC3_READ_NORM`) | `1,192.17 +/- 3.14` | `50.10 +/- 0.94` | **`+67.0%` pp** / `+6.4%` tg |
| 4-die TP4 + `MERGE_AR` (`n_tokens <= 16`, **ALL ON**) | **`1,194.90 +/- 2.95`** | **`55.96 +/- 1.19`** | **`+70.4%` pp / `+24.4%` tg** vs TP4 OFF (**`2.99x` pp / `+14.7%` tg** vs 4-die `-sm layer`) |
| 2-die TP2 (`MTL2,MTL3`), all Obj2 toggles OFF -> **ALL ON** | `547.90 ->` **`799.40`** (`851.25` r=2) | `47.51 ->` **`56.13`** (`57.67` r=2) | **`+45.9%..+55.4%` pp / `+18.1%..+21.4%` tg** (`MERGE_AR` `+8.6%` tg, `HC3` `+39.8%` pp) |

**`NemoChonk-Nano-95B-A7B-Preview` (`UD-Q4_K_XL` + `mtp-Q8_0`, `F16` KV) 6-Configuration Context Matrix (`-sm tensor` vs Prior `-sm layer`):**

| Configuration | Context | Per-Die VRAM (Free Headroom) | `pp512` (`d=0 / 4K / 16K / 64K`) | `tg64` (`d=0 / 4K / 16K / 64K`) | Notes & Parity (`splits=2`, `0` CPU fallbacks) |
|---|---:|---:|---:|---:|---|
| Two dies TP2 (`MTL2,MTL3`) | `128K` | `26.92 GiB` (`5.08 GiB` free) | **`851.3` / `749.0` / `594.6` / `373.5 t/s`** | **`57.7` / `57.4` / `54.3` / `48.2 t/s`** | **`1.97x` pp / `+15.6%` tg@64K** vs 2-die layer; **2x 128K replicas fit** (`256/256` exact) |
| Two dies TP2 (`MTL2,MTL3`) | `256K` | `28.71 GiB` (`3.29 GiB` free) | **`851.3` / `749.0` / `594.6` / `373.5 t/s`** | **`57.7` / `57.4` / `54.3` / `48.2 t/s`** | **2x independent 256K TP2 replicas fit w/ `F16` KV**; `PPL 14.8440` vs layer `14.8545` |
| Four dies TP4 (`-sm tensor`) | `256K` | `16.55 GiB` (`15.4 GiB` free) | **`1,187.2` / `1,068.1` / `916.3` / `607.7 t/s`** | **`55.8` / `55.6` / `52.8` / `47.2 t/s`** | **`2.99x` pp / `+16.6%` tg@64K** vs 4-die layer; AR comp **`58.3 t/s`** (`256/256` exact) |
| Four dies TP4 (`-sm tensor`) | `512K` | `20.55 GiB` (`11.4 GiB` free) | **`1,187.2` / `1,068.1` / `916.3` / `607.7 t/s`** | **`55.8` / `55.6` / `52.8` / `47.2 t/s`** | `11.4 GiB/die` free (`44.6 GiB` aggregate); `graphs reused = 30`, `0` changed reallocs |
| Four dies TP4 (`-sm tensor`) | `1M` | `28.69 GiB` (`3.31 GiB` free) | **`1,194.9 t/s`** (`d=0`) | **`55.8 t/s`** comp (`17.94 ms/tok`) | **Full `1,048,576` `F16` KV all-GPU TP4** (`12,768` model + `10,253` ctx + `6,353` comp MiB/die) |
| Four dies TP4 + MTP (`mtp-Q8_0`) | `256K` | `19.11 GiB` (`~11.0 GiB` free) | `140 t/s` (`31`-tok prompt) | **`63.9`** `K=2` (`72.6%` acc) / **`60.9`** `K=3` (`67.6%`) | `+9.6%` vs TP4 AR (`58.3`); `+32.6%..+46.6%` vs layer MTP; `256/256` exact `K=1,3,5` |
| Two dies TP2 + MTP (`mtp-Q8_0`) | `128K` | `28.99 GiB` (`1.95 GiB` free) | `143 t/s` (`31`-tok prompt) | **`62.4 t/s`** (`K=3`, `69.7%` acc) | **2x independent 128K TP2+MTP replicas fit all-GPU** (`256/256` exact vs AR) |

*Verification: `test-llama-archs -a nemochonk -s 1` passes 1/2/3/4-die Meta with `rs_replay` rollback, cross-placement state roundtrip (`n_rs_seq=0,2`), and uneven `-ts` GDN head ratios (`4/4`, `5/5`, `6/6`, `7/7`), plus 4-die `qwen4exp` (`7/7`), `glm5-next` (`7/7`), and `nemotron_h_moe` (`7/7`); `test-metal-graph-optimize` passes `39/39` NemoChonk fusion + `62/62` C9 cases (`0` failures); GPU 3 `test-backend-ops` passes `CONCAT` (`46/46`), `RMS_NORM` (`61/61`), `SQR` (`3/3`). Real 95B greedy parity (`--temp 0`): `256/256` verbatim on LRU code across `2-die layer == 2-die TP2 == 4-die TP4 AR == TP4 MTP K=1,3,5 == TP4 MTP K=3 (-devd MTL3) == TP2 MTP K=3`; `128/128` verbatim on concurrent `llama-server -np 2 --kv-unified` TP4+MTP `K=3` (both slots == AR) and uneven `-ts 1,2,3,4` TP4+MTP `K=3` (now default with zero env vars via `P0-3`); `100%` verbatim across `layer <-> TP4 <-> TP3 <-> uneven TP4` `--prompt-cache` save/load. Prior 3-chunk `README.md` `PPL` (at `ae834a841`): `2-die layer 18.4941` (`HC3 OFF 18.4958`), `4-die TP4` `18.5663` (legacy `auto-f16`) -> `18.5079` (`ONESHOT_F32=1`, `2.19 s/pass`) -> `18.4947` (`+ STAGE_F16=0`, within `+0.0006` of layer).*

### Upstream Backport U3: DeepSeek-V4.1-Flash Backbone Prefill Pruning (`#33578`, 4-Die Vega II Duo)

Measured paired A/B (`TOSH_DSV41_PREFILL_PRUNE=0` vs `1`) on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -ngl 99 -fa 1 -b 2048 -ub 256`) running 748B `DeepSeek-V4.1-Flash-1214-UD-IQ1_S` (`prune_layer_id=20`, pruning layers `21..39` outside the `n_swa=128 + n_rs_seq` window while keeping compressed KV mirrors and DSpark `swa_bound` replay synchronized):

| Mode & Workload | `PRUNE=0` (Ref) | `PRUNE=1` (U3) | Speedup |
|---|---:|---:|---:|
| `-sm tensor` (`TP4`) `llama-bench` `pp512` (`-b 2048 -ub 256`) | `169.88 +/- 2.31 t/s` | **`288.80 +/- 3.14 t/s`** | **`1.70x` (`+70.0%`)** |
| `-sm tensor` (`TP4`) `llama-bench` `pp1024` (`-b 2048 -ub 256`) | `184.62 +/- 0.81 t/s` | **`338.51 +/- 3.58 t/s`** | **`1.83x` (`+83.4%`)** |
| `-sm tensor` (`TP4`) `llama-bench` `pp2048` (`-b 2048 -ub 256`) | `190.53 +/- 0.07 t/s` | **`371.64 +/- 8.11 t/s`** | **`1.95x` (`+95.1%`)** |
| `-sm tensor` (`TP4`) `llama-bench` `tg32` (`-b 2048 -ub 256`) | `33.87 +/- 0.04 t/s` | `33.68 +/- 0.09 t/s` | `0.99x` (flat) |
| `-sm layer` `llama-bench` `pp512` / `pp1024` / `pp2048` | `86.77` / `116.51` / `143.29 t/s` | **`147.57` / `195.76` / `233.88 t/s`** | **`1.70x` / `1.68x` / `1.63x`** |
| `-sm tensor` server 2-turn (`653` / `663` tok) `pp` | `172.91` / `181.76 t/s` | **`234.58` / `238.93 t/s`** | **`+35.7%` / `+31.5%`** |
| `-sm layer` + all-GPU auto-packed `DSpark` (`706`-tok code, `n_max=5`) | `pp 107.19` / `tg 38.37 t/s` (`88.0%` acc) | **`pp 148.07` / `tg 39.20 t/s`** (`88.0%` acc, `128/128` exact) | **`+38.1%` pp (`+2.2%` tg)** |

### Upstream Backport U2: Multi-Slot Unified KV Sizing, Strided Attention Gates, & Speculative Fixes (1-Die & 4-Die Vega II Duo)

Measured on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`) and 1-die GPU 3 (`GGML_METAL_DEVICE_INDEX=3 -ngl 99 -fa 1`). Backports stream-sized k-pool graph reservation (`#34964`), strided 3D attention-gate sigmoid (`#35118`, keeping Metal 2-op `UNARY_MUL` fusion), last-layer crop before `wo` (`#34046`), `qwen4exp` DFlash2 `attn_input` tap (`#33695`/`#34791`), `n_embd_nextn` embedding separation (`#34462`), `dspark` single-block anchor view (`#34357`), `spark2-5` `GELU_ERF` + DFlash `fc_norm`/head-gate (`#34316`), `qwen35moe` fused QKV+gate/beta+alpha (`#35001`), and a zero-slice Meta TP4 `SIGFPE` fix across Metal fusion broadcast-modulo checkers:

| Model & Configuration | Metric | Baseline / Reference | Post-U2 | Result |
|---|---|---:|---:|---:|
| `Qwen4-35B-A3B` TP4 (`-c 1048576 --kv-unified -ctk/-ctv q8_0`) | Compute buffer (`-np 4` vs `-np 1`) | scales `4x` w/ `-np 4` | **`2,875.82 MiB` GPU / `1,128.51 MiB` CPU** (`2,875.85` @ `-np 1`) | **flat across slots (eliminates `4x` reserve)** |
| `Qwen3.8-27B` (`qwen35`, 1-die GPU 3) | `pp512` / `tg64` (`d=0`) | `176.16` / `25.26 t/s` (C5) | **`178.00 +/- 0.57`** / **`25.63 +/- 0.13 t/s`** | **`+1.04%` / `+1.46%`** |
| `Qwen3.8-27B` + `DFlash2 BF16` (1-die GPU 3, `--temp 0`) | Server AR -> `draft-dflash2` (`64/64` exact) | `25.84 t/s` AR | **`33.72 t/s`** (`84.9%` acc, `0/0` reallocs) | **`+30.5%`** |
| `Qwen4-35B-A3B` `Q4_K_M` TP4 | `pp512` / `tg64` / `--embedding` | `1,191.4` / `54.28 t/s` / OOB abort | **`1,191.17 +/- 7.17`** / **`54.36 +/- 1.00 t/s`** / PASS | **parity + embedding fixed (`64/64` AR==MTP3)** |
| `Qwen3.8-Flash-Next` (`IQ4_XS`, 177B) TP4 | `pp512` / `tg64` (warm) | `704.51` / `36.44 t/s` (C5) | **`702.16 +/- 2.06`** / **`35.94 +/- 0.50 t/s`** | **parity** |
| `Inkling-2-Small` (`IQ1_S`) TP4 (`-ub 256 -np 1`) | Server AR -> `DSpark Q8_0` (`#34357`) | `29.82 t/s` AR | **`34.01 t/s`** (`81.5%` acc) | **`+14.1%`** |

### C5: Recurrent & SSM Kernel Fusion (`Mamba2`, `KDA`, `GDN`, 1-Die & 4-Die Vega II Duo)

Measured on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`) and 1-die GPU 3 (`GGML_METAL_DEVICE_INDEX=3 -ngl 99 -fa 1`). Combines full Mamba2 SSM fusion (`CONVOLVE_SILU_DEC` with bias/rollback, `SSM_CONV_BIAS_SILU`, wave64 `lpr16` decode + chunk-64 SSD prefill `SSM_SCAN` with fused `dt`, state fold, and `y + x*D + swiglu_split`), `GLM-5.3` KDA graph/fusion fixes (`3-way` QKV/gate `MUL_MAT_MULTI`, `CONVOLVE_SILU_REPLAY`, 1-SG `d=128` `NORM_MUL_GATED`, and `T <= 16` KDA vector raw gate + `store_pending`), and GDN 3-kernel chunk-64 upgrades (`min_t=512` for `H < 24`, `BV=8` `chunk_fwd_h_8`, `split_h` dispatch, 3-op `NORM_MUL_SWIGLU`, and `conv_output_silu` expand-before-`build_rs`):

| Model & Configuration | Metric | Pre-C5 / Paired OFF | Post-C5 ON | Gain |
|---|---|---:|---:|---:|
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` TP4 | `pp512` (`d=0`) | `597.45 +/- 0.46 t/s` | **`654.45 +/- 1.42 t/s`** | **`+9.54%`** |
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` TP4 | `tg64` (`d=0`) | `36.34 +/- 0.49 t/s` | **`39.25 +/- 0.49 t/s`** | **`+8.01%`** |
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` TP4 | `MTP3` / `LiLiCorr NVFP4` (`--temp 0`) | `44.98` / `33.31 t/s` | **`50.28` / `34.83 t/s`** | **`+11.78%` / `+4.58%`** |
| `GLM-5.3-Flash-UD-IQ3_XXS` TP4 | `tg64` (`d=0`, bench / AR completion) | `31.95` / `34.06* t/s` | **`34.23` / `34.58 t/s`** | **`+7.14%` (`-2.09 ms/tok`)** |
| `GLM-5.3-Flash-UD-IQ3_XXS` TP4 | `pp512` (`d=0`) | `337.44 +/- 2.59 t/s` | **`336.62 +/- 6.76 t/s`** | `-0.2%` (parity) |
| `Qwen4-35B-A3B` `Q4_K_M` TP4 | `pp512` / `pp2048` (`-ub 2048`) | `1,179.4` / `1,446.4 t/s` | **`1,191.4` / `1,453.6 t/s`** | **`+1.01%` / `+0.50%`** |
| `Qwen3.8-Flash-Next` (`IQ4_XS`, 177B) TP4 | `pp512` / `tg64` (`d=0`) | `692.06` / `36.42 t/s` | **`704.51` / `36.44 t/s`** | **`+1.80%` / `0.0%`** |
| `Qwen3.8-27B` (`qwen35`, 1-die GPU 3) | `pp512` / `tg64` (`d=0`) | `174.92` / `25.01 t/s` | **`176.16` / `25.26 t/s`** | **`+0.71%` / `+1.00%`** |

*\*`GLM-5.3-Flash` AR completion `34.06 -> 34.58 t/s` compares `TOSH_KDA_RAW_GATE_DISABLE=1` vs ON (`64/64` bit-exact; total `tg64` gain vs pre-C5 `31.95 t/s` is `+7.14%` on `llama-bench`). KDA chunk-64 WY prefill (`g->ne[0]=128`) and Radiance 2-kernel chunk-64 GDN (`A7`) were both implemented, verified (`103/103` PASS), and reverted after profiling showed them `1.19x-2.73x` and `1.06x-2.06x` slower than `lpr16` and upgraded 3-kernel chunk-64 respectively on `gfx906` without WMMA; FP16 GDN state was deferred (`<=0.2%` TP4 ceiling).*

### C6: Dense/Glue Fusions & MiniMax-M3.1 Sparse Decode Overhaul (1-Die & 4-Die Vega II Duo)

Measured on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`) and 1-die GPU 3 (`GGML_METAL_DEVICE_INDEX=3 -ngl 99 -fa 1`). Combines wave64 dense/shared-expert `gate+up+GLU`, `A5` `RMS_NORM+MUL+ROPE` + single-SIMD-group `rms_norm` + `norm` wave64 fixes, architecture glue (`Hy4` `DSV4_HC_MIX` `iHC` `mode=2`, `Qwen4` `HC_POST_NORM_MUL`/`HC_UP_PRE_GATED`, `Inkling-2` strided `control` + `ATTN_RES_MIX_NORM` + `KV_NORM_STORE`, `Step-3.7` 4-way `wqkv_gate` + 3D `attn_gate`), and the `MiniMax-M3.1` MSA decode overhaul (hoisting 60-layer MSA input views to eliminate `960` sync H2D blits/tok and `-216 MiB/die` compute buffer, direct-`Q8_0` sparse decode FA, wave64 `MSA_BLOCK_SCORE`, coalesced `TOP_K_MASK`, and default `TOSH_MSA_SKIP_DECODE=1`):

| Model & Configuration | Metric | Pre-C6 / Paired OFF | Post-C6 ON | Gain |
|---|---|---:|---:|---:|
| `MiniMax-M3.1-Flash` TP4 (`Q8_0` KV, all-GPU) | `tg64 @ d=0` | `15.9` (`26.92` post-hoist `EAGER`) `t/s` | **`31.18 +/- 0.02 t/s`** | **`+96.1%` (`1.96x`)** |
| `MiniMax-M3.1-Flash` TP4 (`Q8_0` KV, `-ot blk.59`) | `tg64 @ d=0` | `13.9` (`21.54` post-hoist `EAGER`) `t/s` | **`25.35 +/- 0.07 t/s`** | **`+82.4%` (`1.82x`)** |
| `MiniMax-M3.1-Flash` TP4 (`Q8_0` KV, `-ot blk.59`*) | `pp512` / `tg64 @ d=4096` | `161.8` / `12.8 t/s` | **`228.25` / `19.25 t/s`** | **`+41.1%` / `+50.4%`** |
| `MiniMax-M3.1-Flash` TP4 (`Q8_0` KV, `-ot blk.(58\|59)`) | `tg64 @ d=4096` | `10.76` (`16.85` post-hoist `EAGER`) `t/s` | **`19.00 +/- 0.19 t/s`** | **`+76.6%` (`+12.8%` vs hoist)** |
| `MiniMax-M3.1-Flash` TP4 (`Q8_0` KV, `-ot blk.(58\|59)`) | `tg64 @ d=16384` | `11.3` (`17.11` post-hoist `EAGER`) `t/s` | **`18.90 +/- 0.20 t/s`** | **`+67.3%` (`-0.5%` 4K->16K)** |
| `Hy4-flash-Q4_K_M` TP4 | `pp512` (`d=0`) | `351.46` (`360.4` pre-C6) `t/s` | **`523.36 +/- 0.47 t/s`** | **`+48.9%` (`+45.2%` pre-C6)** |
| `Hy4-flash-Q4_K_M` TP4 | `tg64` (`d=0` / `d=4096`) | `28.25` / `26.44 t/s` | **`29.49` / `27.80 t/s`** | **`+4.4%` / `+5.1%`** |
| `Qwen4-35B-A3B` `Q4_K_M` (1-die GPU 3) | `pp512` / `tg64` | `827.66` / `78.18 t/s` | **`922.93` / `81.00 t/s`** | **`+11.5%` / `+3.6%`** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die TP4) | `pp512` / `tg64` | `1,098.3` / `51.6* t/s` | **`1,174.4` / `54.94 t/s`** | **`+6.9%` / `+6.5%`** |
| `Step-3.7-Flash-UD-IQ4_NL` TP4 | `tg64` (`d=0`) | `43.7` (`42.86` pre-C6) `t/s` | **`45.99 +/- 0.02 t/s`** | **`+5.2%` (`+7.3%` pre-C6)** |
| `Inkling-2-Mini-IQ4_NL` / `UD-Q8_K_XL` (1-die `F16` KV) | `tg64` (`d=0`) | `53.59` / `47.00 t/s` | **`54.72` / `48.07 t/s`** | **`+2.1%` / `+2.3%`** |
| `Inkling-2-Small-IQ1_S` TP4 | `tg64` (`d=0` / `d=16384`) | `29.33` / `29.16 t/s` | **`29.55` / `29.62 t/s`** | **`+0.8%` / `+1.6%`** |
| `GLM-5.3-Flash-UD-IQ3_XXS` TP4 | `pp512` / `tg64` (`d=0`) | `328.74` / `32.25 t/s` | **`334.89` / `32.29 t/s`** | **`+1.9%` / `0.0%`** |

*\*Hoisting 60-layer MSA input views saves `~216 MiB/die` of compute buffer, allowing `MiniMax-M3.1` `d=4096` (`Q8_0` KV) to fit with 1 CPU MoE layer (`-ot blk.59`) instead of 2. `Qwen4` TP4 `tg64` compares against `51.6 t/s` pre-C6 (`54.59` with HC/dense/norm-rope env disables only, as structural 3D gate + `norm`/`rope` fixes remain active). MoE `gate_up + act` was evaluated (`58/58` tests PASS) and dropped after showing `-0.3%` to `-2.7%` loss from 4096B L1/HBM2 aliasing without offline interleaved weight repacking.*

### Single-Die and 4-Die TP4 vs. `tosh-v0.89.0` Baseline

| Model & Configuration | Metric | `tosh-v0.89.0` | `bellows-server` | Speedup |
|---|---|---:|---:|---:|
| `Inkling-2-Mini-UD-Q8_K_XL` (1-die, `d0`) | `pp512` | `56.3 t/s` | **`747.7 t/s`** | **13.3x** |
| `Inkling-2-Mini-UD-Q8_K_XL` (1-die, `d0`) | `tg` (AR) | `8.68 t/s` | **`46.6 t/s`** | **5.4x** |
| `Inkling-2-Mini-UD-Q8_K_XL` (1-die, `d0`) | `tg` (DSpark) | `0%` acc | **`51 - 55 t/s`** | **~6x vs. baseline AR** |
| `Inkling-2-Mini-IQ4_NL` (1-die, `d0`) | `pp512` | `472.2 t/s` | **`621.7 t/s`** | **1.32x (+31.7%)** |
| `Inkling-2-Mini-IQ4_NL` (1-die, `d0`) | `tg` (AR) | `29.25 t/s` | **`52.8 t/s`** | **1.81x (+80.6%)** |
| `Inkling-2-Mini-IQ4_NL` (2-die `-sm layer`) | `tg` (AR) | `6.17 t/s` | **`42.9 t/s`** | **6.9x** |
| `Qwen4-35B-A3B` `Q4_K_M` (1-die, `d0`) | `pp512` | `~633 t/s` | **`913 t/s`** | **1.44x (+44%)** |
| `Qwen4-35B-A3B` `Q4_K_M` (1-die, `d0`) | `tg` (AR) | `45.6 t/s` | **`79.3 t/s`** | **1.74x (+73.8%)** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die `-sm tensor`) | `pp512` / `pp2048` | `648.0 t/s` | **`1,115.7` / `1,343 t/s`** | **1.72x (+72.2%)** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die `-sm tensor`) | `tg` (AR / MTP) | `46.2 t/s` | **`49.7` / `54.8 t/s`** | **+7.6% / +18.6%** |

### 6-Model Frontier MoE Campaign (4-Die Vega II Duo, Quick-Win + C1 `v2`/`FM=4` + C2 TP4)

Measured on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`) comparing pre-campaign baselines (`f5e37ca2e`) against Wave 1 (MLA TP4 prefill fix, DSpark `n_vocab_padded`, Hy4 incremental k-pool cache, single-die draft pinning, server `kv_unified` reuse), Wave 2 C1 (wave64 `v2` + `FM=4` for `IQ3_S`/`IQ2_S`/`IQ3_XXS`/`IQ1_M`/`Q5_0` + `FM=4` for `IQ1_S`/`IQ2_XXS`), and Wave 3 C2 (4-die `-sm tensor` for `hy_v4_flash`, `inkling2`, `minimax-m3`, `nemotron_h_moe`):

| Model (Size) | Metric | Campaign Baseline | Post Wave 1 + C1 + C2 (TP4) | Gain |
|---|---|---:|---:|---:|
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` (`80.9 GiB`, `124B/12B`) | `pp512` (`d=0 / 4K / 16K`) | `219.8` / `262.7` / `249.1 t/s` | **`598.0` / `571.3` / `522.6 t/s`** | **2.72x / 2.17x / 2.10x** |
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` (`80.9 GiB`, `124B/12B`) | `tg64` (`d=0 / 16K`) | `29.7` / `28.4 t/s` | **`36.8` / `35.2 t/s`** | **+23.8% / +23.9%** |
| `Nemotron-3.5-Super-VL-UD-Q4_K_XL` (`80.9 GiB`, `124B/12B`) | Server `AR` / `MTP3` / `LiLiCorr NVFP4` | `30.1` / `34.8` / `26.3 t/s` | **`37.3` / `55.2` / `33.3 t/s`** | **+24.0% / +58.5% / +26.7%** |
| `Step-3.7-Flash-UD-IQ4_NL` (`90.6 GiB`, `197B/11B`) | `pp512` (`d=0 / 4K / 16K`) | `318.1` / `313.2` / `292.9 t/s` | **`538.4` / `513.3` / `456.8 t/s`** | **+69.3% / +63.9% / +56.0%** |
| `Step-3.7-Flash-UD-IQ4_NL` (`90.6 GiB`, `197B/11B`) | `tg64` (`d=0 / 16K`) | `43.3` / `40.0 t/s` | **`43.7` / `40.2 t/s`** | **+3.5% vs v1 A/B (`42.2`)** |
| `GLM-5.3-Flash-UD-IQ3_XXS` (`112.1 GiB`, `320B/18B`) | `pp512` (`d=0 / 4K / 16K`) | `198.0*` / `175.4*` / `153.9* t/s` | **`335.0` / `302.1` / `242.1 t/s`** | **+69.2% / +72.2% / +57.3%** |
| `GLM-5.3-Flash-UD-IQ3_XXS` (`112.1 GiB`, `320B/18B`) | `tg64` (`d=0 / 16K`) | `25.5` / `24.1 t/s` | **`30.6` / `28.6 t/s`** | **+19.9% / +18.8%** |
| `GLM-5.3-Flash-UD-IQ3_XXS` (`112.1 GiB`, `320B/18B`) | Default server `AR` / `MTP3` | `11.9` (`25.2` `-ctxcp 0`) / `33.9 t/s` | **`31.6` / `50.3 t/s`** | **2.66x default / +48.5% MTP3** |
| `Hy4-flash-Q4_K_M` (`118.5 GiB`, `219B/11B`) | `pp512` (`d=0 / 4K / 16K`) | `180.2` / `145.2` / `110.7 t/s` | **`360.4` / `311.7` / `262.9 t/s`** | **2.00x / 2.15x / 2.38x** |
| `Hy4-flash-Q4_K_M` (`118.5 GiB`, `219B/11B`) | `tg64` (`d=0 / 4K / 16K`) | `24.0` / `20.6` / `15.7 t/s` | **`28.1` / `26.2` / `25.1 t/s`** | **+17.2% / +27.2% / +60.0%** |
| `Inkling-2-Small-IQ1_S` (`118.8 GiB`, `594B/17B`) | `pp512` (`d=0 / 4K / 16K`) | `117.2` / `113.8` / `104.4 t/s` | **`281.7` / `272.2` / `255.9 t/s`** | **2.40x / 2.39x / 2.45x** |
| `Inkling-2-Small-IQ1_S` (`118.8 GiB`, `594B/17B`) | `tg64` (`d=0 / 16K`) / TP4 DSpark | `26.2` / `23.9 t/s` / broken | **`29.7` (`30.8` srv) / `29.4` / `25.6 t/s`** | **+13.2% / +22.8% / unblocked** |
| `MiniMax-M3.1-Flash-UD-IQ2_XXS` (`125.7 GiB`, `426B/23B`) | `pp512` (`d=0 / 4K / 16K`) | `45.5` / `55.9` / `45.7 t/s` | **`139.0` / `123.6` / `52.1 t/s`** | **3.05x / 2.21x / +13.9%** |
| `MiniMax-M3.1-Flash-UD-IQ2_XXS` (`125.7 GiB`, `426B/23B`) | `tg64` (`d=0` all-GPU / `-ot blk.59` / `d=4K` / `d=16K`) | `12.4` / `10.5` / `9.8 t/s` | **`15.9` / `13.9` / `12.8` / `11.3 t/s`** | **+28.5% all-GPU / +21.9% @ 4K** |

*\*`GLM-5.3-Flash` baseline TP4 prefill required `TOSH_FA_AMD_PREFILL_DECOMPOSED_DISABLE=1` before Wave 1 fixed `ggml-backend-meta.cpp:784`. `MiniMax-M3.1` (`125.7 GiB`) runs all-GPU at `d=0`, with `-ot 'blk\.59\.ffn_.*_exps\.weight=CPU'` at `c=4K` and `-ot 'blk\.(58|59)\.ffn_.*_exps\.weight=CPU'` at `c=16K` to stay within 32 GiB/die; `Inkling-2-Small` TP4 + `dspark-Q8_0` uses `-ub 256 -np 1`. Full optimization details and regression records live in [docs/optimization-matrix.md](docs/optimization-matrix.md).*

### Sparse-Attention Selection Elision & Fused `TOP_K_MASK` (C3, 4-Die Vega II Duo)

Paired alternating medians (`3` pairs, forced reference via `TOSH_MSA_EAGER=1` / `TOSH_GLM5_DSA_EAGER=1`, 100% greedy token parity across all enabled default paths; `0.0` logprob diff on `MiniMax` batch/fused and byte-exact masks on `GLM-5.3`) on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1`; identical placement, offload, context, and KV types within every pair):

| Model & Mode | Workload | Forced Ref (`EAGER=1`) | C3 Default Enabled | Delta |
|---|---|---:|---:|---:|
| `MiniMax-M3.1-Flash` TP4 (`-ot blk.59`, `Q8_0` KV) | `pp512 @ d=0 / d=1536` | `252.6` / `233.9 t/s` | **`265.0` / `255.9 t/s`** | **`+4.9%` / `+9.4%`** |
| `MiniMax-M3.1-Flash` TP4 (`-ot blk.(58\|59)`, above bound) | `pp512 @ d=4096` (fused `TOP_K_MASK`) | `108.5 t/s` | **`161.8 t/s`** (`161.8 - 194.0`) | **`+49.2%`** |
| `MiniMax-M3.1-Flash` TP4 + `dspark-Q8_0` (`blk=7`, `-ot blk.(56..59)`) | Server short (`512`) / near (`1536`) wall `tg` | `18.83` / `22.96 t/s` | **`23.59` / `30.55 t/s`** | **`+25.3%` / `+33.1%`** |
| `MiniMax-M3.1-Flash` `-sm layer --fit on` (`Q8_0` KV) | Server AR `pp512` / `pp1536` (TTFT) | `69.2` / `70.7 t/s` | **`73.6` / `75.3 t/s`** (`-6.1%` TTFT) | **`+6.4%` / `+6.6%`** |
| `GLM-5.3-Flash` TP4 (`F16` KV, `11` trunk + `1` MTP DSA) | `pp512 @ d=0 / d=1536` | `335.6` / `307.5 t/s` | **`339.3` / `315.5 t/s`** | **`+1.1%` / `+2.6%`** |
| `GLM-5.3-Flash` TP4 (`F16` KV) | `tg64 @ d=0 / d=1536` (`d=4096` control) | `31.53` / `30.48` (`30.25`) `t/s` | **`32.59` / `31.61`** (`30.14`) `t/s` | **`+3.4%` / `+3.7%`** (`-0.4%`) |
| `GLM-5.3-Flash` TP4 default server (`-ctxcp` enabled) | AR `s512` / `n1536` / multi-turn restore `tg` | `31.35` / `31.08` / `31.08 t/s` | **`32.48` / `32.28` / `32.21 t/s`** | **`+3.6%` / `+3.9%` / `+3.6%`** |
| `GLM-5.3-Flash` TP4 Native `MTP3` (`--spec-type draft-mtp`) | Short (`512`) / near (`1536`) wall `tg` | `39.34` / `30.17 t/s` | **`41.06` / `31.60 t/s`** | **`+4.4%` / `+4.7%`** |

*Note: `MiniMax-M3.1` single-token decode below 2,048 (`TOSH_MSA_SKIP_DECODE=1`) achieves `13.7 -> 24.5 t/s` (`+78.4%`) and `12.8 -> 23.4 t/s` (`+82.8%`) and is bit-exact against `--kv-unified` dense FA, but is kept OFF by default because replacing the reference `Q8_0 -> F32 -> F16` top-k gather with direct `Q8_0` FA changes reduction order and can flip tight greedy tie-breaks.*

### DeepSeek-V4.1-Flash (`748B` `UD-IQ1_S`, 4-Die Vega II Duo)

Measured on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -ngl 99 -fa 1 -b 512 -ub 256`) with wave64 `v2` `IQ1_S`/`IQ2_XXS` `MUL_MAT_ID`, wave64 `Q5_K` `mul_mv`/`mul_mv_ext`, `FA` `wg32` head-count gate, fused `DSV4_HC_MIX`, automatic multi-die DSpark stage packing, and block-draft ubatch capping (zero manual `-otd` or `--spec-draft-n-ubatch` flags, zero VRAM spill):

| Configuration | Initial (`9950c94a8`) | Post-HC (`79a5835d1`) | After P0+P1+P2 | Total Gain |
|---|---:|---:|---:|---:|
| `-sm layer` `llama-bench` `pp512` (`d=0`, 3 reps) | `88.74 t/s` | `107.27 t/s` | **`123.97 +/- 1.25 t/s`** | **+39.7%** |
| `-sm layer` `llama-bench` `tg128` (`d=0`, 3 reps) | `9.69 t/s` | `18.47 t/s` | **`26.41 +/- 0.11 t/s`** | **2.73x (+172.5%)** |
| `-sm layer` live `tg64` (`d=4096`, `llama-bench -p 0`) | -- | `14.26 t/s` | **`24.97 t/s`** | **+75.1%** vs `79a5835d1` |
| `-sm layer` 200-tok LRU cache AR (`--temp 0`) | `9.75 t/s` | `18.42 t/s` | **`26.53 t/s`** | **2.72x (+172.1%)** |
| `-sm tensor -ub 64 -c 8192` 64-tok LRU cache AR (`--temp 0`) | broken (`8.29 t/s`) | `23.04 t/s` | **`30.81 t/s`** | **+33.7%** vs `79a5835d1` |
| `-sm tensor -ub 256` `llama-bench` `pp512` / `pp2048` / `tg32` (Wave 1+C1+U3, zero workarounds) | aborted (`kq-0`) | aborted (`kq-0`) | **`288.80` / `371.64` / `33.68 t/s`** | **`1.95x` pp2048 vs ref (`190.5`)** |
| `-sm layer` + all-GPU DSpark (`n_max=5`, `706`-tok code, auto-packed, U3) | `11.94 t/s`* | `18.64 t/s`* | **`39.20 t/s`** (`pp 148.1`, `88.0%` acc) | **`3.28x` tg / `+38.1%` pp vs ref** |

*\*Initial and `79a5835d1` DSpark runs required `-cmoed` CPU-offload; all-GPU without manual `-otd`/`--spec-draft-n-ubatch` previously spilled VRAM (`0.74-1.14 t/s`).*

### Wave64 GQA-Shared + Packed Verify Flash Attention with Adaptive Split-KV (`fa_dec_w64`)

Measured A/B against `TOSH_FA_W64_DEC_DISABLE=1` (`vec_amd` wave64 baseline) on Vega II Duo (single-die pinned to headless GPU 3 via `GGML_METAL_DEVICE_INDEX=3`; 4-die via `GGML_METAL_DEVICES=4`). Combines cooperative LDS KV sharing across packed `(query_token, gqa_head)` rows (`BQ` in `{2, 4, 8, 16}`), branchless dense KV burst loads, packed `half2` `Q.K` scoring with 4-key butterfly reduce-scatter on `DK=128/256/320`, batched 8/16-key online softmax, wave-uniform mask skipping, cyclic split-KV for SWA load balance, and full-wave occupancy-matched split-KV up to 128 splits with a zero-LDS wave64 reduction pass:

| Model / Benchmark | Context / Mode | Baseline (`vec_amd`) | `fa_dec_w64` | Speedup |
|---|---|---:|---:|---:|
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `AR tg32 @ d=0 / 4K` | `94.49` / `84.52 t/s` | **`94.81` / `90.51 t/s`** | `1.00x` / **`+7.1%`** |
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `AR tg32 @ d=16K / 32K` | `72.20` / `60.37 t/s` | **`80.87` / `71.64 t/s`** | **`+12.0%` / `+18.7%`** |
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `AR tg32 @ d=64K` | `45.41 t/s` | **`58.06 t/s`** | **`+27.9%`** |
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `MTP (n=2)` `~16K` prompt (`--temp 0`) | `62.70 t/s` | **`76.53 t/s`** | **`+22.1%`** |
| `MiniCPM5-2B` (`Q8_0`, `F16` KV, 1-die) | `AR tg32 @ d=0 / 4K` | `152.81` / `103.33 t/s` | **`152.17` / `122.29 t/s`** | `1.00x` / **`+18.3%`** |
| `MiniCPM5-2B` (`Q8_0`, `F16` KV, 1-die) | `AR tg32 @ d=16K / 32K / 64K` | `76.17` / `56.23` / `36.46 t/s` | **`94.87` / `72.61` / `50.37 t/s`** | **`+24.6%` / `+29.1%` / `+38.2%`** |
| `Gemma-4-26B-A4B` (`Q4_K_M`, `Q8_0` KV, 1-die) | `AR tg32 @ d=0 / 4K` | `72.80` / `59.23 t/s` | **`72.82` / `62.23 t/s`** | `1.00x` / **`+5.1%`** |
| `Gemma-4-26B-A4B` (`Q4_K_M`, `Q8_0` KV, 1-die) | `AR tg32 @ d=16K / 32K` | `52.81` / `46.16 t/s` | **`57.88` / `53.36 t/s`** | **`+9.6%` / `+15.6%`** |
| `Inkling-2-Mini-IQ4_NL` (`Q8_0` KV, `bias_idxs`, 1-die) | `AR tg32 @ d=0 / 4K / 16K / 32K` | `48.68` / `41.70` / `38.58` / `35.41 t/s` | **`48.65` / `44.34` / `40.96` / `37.22 t/s`** | `1.00x` / **`+6.3%` / `+6.2%` / `+5.1%`** |
| `Inkling-2-Mini-IQ4_NL` + `DSpark` (`n=4`, 1-die) | `~17.5K` prompt (`--temp 0`) | `55.76 t/s` | **`65.19 t/s`** | **`+16.9%`** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die `-sm tensor`) | `MTP (n=2)` `~16K` prompt (`--temp 0`) | `58.92 t/s` | **`63.38 t/s`** | **`+7.6%`** |
| `test-backend-ops` `DK=256 nh=2 GQA=12 Q8_0` | `kv=4096 / 32768, nb=1` | `259.28` / `937.00 us` | **`74.75` / `447.24 us`** | **`3.47x` / `2.10x`** |
| `test-backend-ops` `DK=256 nh=2 GQA=12 Q4_0` QSA | `kv=4096, n_kv_max=2048` | `166.66 us` | **`65.93 us`** | **`2.53x`** |
| `test-backend-ops` `DK=576/512 nh=1 GQA=16 F16` MLA | `kv=4096, n_kv_max=512` | `103.03 us` | **`46.20 us`** | **`2.23x`** |
| `test-backend-ops` `DK=512 nh=8 GQA=8 F16` | `kv=32768 / 65536, nb=1` | `3,641.69` / `7,228.35 us` | **`2,085.57` / `4,145.16 us`** | **`1.75x` / `1.74x`** |
| `test-backend-ops` `DK=128 nh=4 GQA=16 F16` verify | `kv=32768, nb=5` (padded) | `27,107.89 us` | **`3,015.76 us`** | **`8.99x`** |
| `test-backend-ops` `DK=256 nh=4 GQA=16 F16` verify | `kv=32768, nb=5` (padded) | `60,205.25 us` | **`4,407.38 us`** | **`13.66x`** |

### Wave64 Direct Sparse-Index-List Flash Attention (`fa_prefill_sparse_w64`) at 64K Depth

Cooled paired 4-arm TP4 ABBA (`OFF -> ON -> OFF -> ON`, toggling `TOSH_FA_PREFILL_SPARSE_DISABLE=1` on the same Release binary, `GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 512 -ub 512`) on `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` at 64K context (`prefix=65,536`, bypassing `TOP_K_MASK` and consuming `indexer_top_k` `[2048, n_batch]` directly with base-mask validation):

| Benchmark (`NemoChonk-Nano-95B` TP4, `d=0..64K`) | Baseline (`DISABLE=1`) | `fa_prefill_sparse_w64` | Saved / Speedup |
|---|---:|---:|---:|
| `pp512@0` / `tg64@0` (`llama-bench` ABBA, bypass) | `1,295.8 t/s` / `57.62 t/s` | **`1,287.8 t/s` / `58.03 t/s`** | `0.994x` / `1.007x` (flat) |
| `pp512@2K` / `tg64@2K` (`llama-bench` ABBA, boundary) | `1,145.0 t/s` / `57.83 t/s` | **`1,140.5 t/s` / `58.00 t/s`** | `0.996x` / `1.003x` (flat) |
| `pp512@4K` / `tg64@4K` (`llama-bench` ABBA) | `1,157.9 t/s` / `57.51 t/s` | **`1,176.4 t/s` / `57.87 t/s`** | **`+1.6%` / `+0.6%`** |
| `pp512@16K` / `tg64@16K` (`llama-bench` ABBA) | `984.3 t/s` / `54.35 t/s` | **`1,135.2 t/s` / `56.35 t/s`** | **`+15.3%` / `+3.7%`** |
| `pp512@64K` (`vis_kv = 66,048`) | `769.79 ms` (`665.1 t/s`) | **`492.53 ms` (`1,039.5 t/s`)** | **`-277.25 ms` (`1.563x` / `+56.3%`)** |
| `pp64@64K` (`vis_kv = 65,600`) | `487.24 ms` (`131.4 t/s`) | **`217.95 ms` (`293.7 t/s`)** | **`-269.29 ms` (`2.236x` / `+123.6%`)** |
| `tg64@64K` (`vis_kv = 65,537..65,600`) | `1,308.27 ms` (`48.92 t/s`) | **`1,255.48 ms` (`50.98 t/s`)** | **`-52.79 ms` (`1.042x` / `+4.2%`)** |

*Lossless validation (`llama-server`, `tools/kl/kl_check.py`, 3 prompts x `4,589-4,814` tokens `> 2048` x 32 steps): `decode` `mean_kl=7.72e-5` / `top1=100.00%` (`96/96`), `extend` `mean_kl=3.11e-4` / `top1=100.00%` (`6/6`), `xtf` `top1_hit=100.00%` / `max_regret_nll=0.0`, concurrent 2-slot `--kv-unified` and non-unified `-np 2` 100% bit-exact, `NemoChonk + mtp-Q8_0` (`K=3`, `4.6K` depth, `48/48` exact, `31/47` acc, `52.98 -> 53.29 t/s`), live `-ctk q8_0 -ctv q8_0` / `-sm layer -fa 0` / `-nkvo` fallbacks verified, and 64K greedy `tg64` `64/64` exact.*

### Native Metal `bias_idxs` Impact on `Inkling-2-Mini` at 256K Context (1-Die, `-c 262144 -ctk q8_0 -ctv q8_0`)

Replacing the `dense_bias_mask()` fallback with native indexed relative-position bias in wave64 Flash Attention cuts 256K compute VRAM by **84.8%** (`21,748 MiB -> 3,295 MiB` at `-ub 512`), eliminating PCIe VRAM spill and doubling long-context prefill speed:

| `Inkling-2-Mini-IQ4_NL` (`pp512`, GPU 3) | Pre-Patch (`-ub 64` workaround)* | Native `bias_idxs` (`-ub 512`) | Gain |
|---|---:|---:|---:|
| `d = 64K` (`65,536`) | `128.9 t/s` | **`288.1 t/s`** | **2.23x** |
| `d = 128K` (`131,072`) | `85.8 t/s` | **`189.1 t/s`** | **2.20x** |
| `d = 256K` (`256,000`) | `57.7 t/s` | **`113.9 t/s`** | **1.97x** |

*\*Before native `bias_idxs`, default `-ub 512` at 256K spilled 10+ GiB over PCIe (`1.0 - 1.4 t/s`).*

### 4-Die Data-Parallel Aggregate Throughput at 256K Context (`4x` Replicas, 1M Total Live KV Tokens)

Four concurrent `llama-server` replicas (1 full model per die, `-c 262144 -ctk q8_0 -ctv q8_0 -t 4`, synchronized barrier requests on mixed code + docs prompts):

| Model (4x Replicas) | Mode | `d = 512` (PP / TG) | `d = 64K` (PP / TG) | `d = 128K` (PP / TG) | `d = 256K` (PP / TG) |
|---|---|---:|---:|---:|---:|
| `Qwen4-35B-A3B-TBrill-Q4_K_M` (`-ub 512`) | AR | `1,174* / 276.3 t/s` | `1,622 / 213.5 t/s` | `1,126 / 187.2 t/s` | **`850 / 151.9 t/s`** |
| `Qwen4-35B-A3B-TBrill-Q4_K_M` (`-ub 512`) | MTP (`n=2`) | `1,980 / 243.2 t/s` | **`1,575 / 300.7 t/s`** | **`1,079 / 247.5 t/s`** | **`812 / 188.2 t/s`** (`~211` on accepting dies) |
| `Inkling-2-Mini-IQ4_NL` (pre-`bias_idxs`, `-ub 64`) | AR | `614 / 180.9 t/s` | `512 / 116.2 t/s` | `339 / 92.6 t/s` | `244 / 65.2 t/s` |
| `Inkling-2-Mini-UD-Q8_K_XL` (pre-`bias_idxs`, `-ub 64`) | AR | `891 / 156.6 t/s` | `625 / 109.4 t/s` | `387 / 86.7 t/s` | `276 / 62.4 t/s` |

*\*First cold PLE pass on `Qwen4` AR (`1,980 t/s` once host PLE pages are warm in `MTP`).*

## Building

Requires Xcode Command Line Tools and CMake on macOS:

```sh
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=Apple \
  -DGGML_ACCELERATE=ON \
  -DTOSH_ENABLE_DYNAMIC_MOE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_CXX_FLAGS="-DTOSH_VERSION=0.89.0"

cmake --build build -j
```

Binaries are placed in `build/bin/` (`llama-server`, `llama-cli`, `llama-completion`, `llama-bench`, `llama-quantize`, `test-backend-ops`, etc.).

## Usage Examples

Single-die benchmark on headless GPU 3:

```sh
GGML_METAL_DEVICE_INDEX=3 ./build/bin/llama-bench \
  -m /path/to/model.gguf -ngl 99 -fa 1 -p 512 -n 64
```

4-die tensor-parallel server (`--split-mode tensor`):

```sh
GGML_METAL_DEVICES=4 ./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -sm tensor -ngl 99 -fa 1 -c 32768 --host 127.0.0.1 --port 8080
```

4-die tensor-parallel CLI with Qwen4 MTP drafting:

```sh
GGML_METAL_DEVICES=4 ./build/bin/llama-cli \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -sm tensor -ngl 99 -fa 1 --spec-type draft-mtp --spec-draft-n-max 2
```

## Documentation

- [Build guide](docs/build.md)
- [Multi-GPU guide](docs/multi-gpu.md)
- [Speculative decoding](docs/speculative.md)
- [Server usage](tools/server/README.md)
- [Agent and contributor guidelines](AGENTS.md)

## License

MIT License (see [LICENSE](LICENSE)). Based on `ggml-org/llama.cpp` and `engeldlgado/toshllm`.
