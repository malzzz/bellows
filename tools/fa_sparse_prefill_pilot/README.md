# Wave64 Sparse-Index-List Prefill `FLASH_ATTN_EXT` Pilot (DK=256, F16 K/V)

Standalone falsifiable Metal pilot for Section 6 of
`docs/reports/KDA_0_1_2_nemochonk_indexer.md` targeting NemoChonk-95B's 8
MQA+indexer attention layers (`DK=256, DV=256, F16 K/V, top_k=2048`) on
MacPro7,1 / AMD Radeon Pro Vega II Duo (`gfx906`, Metal `wave64`).

## Files

- `fa_prefill_sparse_kargs.h`: Shared host/Metal argument structs (`fa_prefill_sparse_kargs`, `fa_prefill_sparse_reduce_kargs`).
- `fa_prefill_sparse_w64.metal`: Wave64 Metal kernels consuming `indexer_top_k` (`[K, n_batch]` `int32`) directly, supporting both zero-mask-read exact causal (`i11 <= causal_q_base + iq1`) and general F16 base-mask (`has_mask=1`, multi-slot / SWA / additive bias) modes without `TOP_K_MASK`.
- `pilot_harness.mm`: Standalone ObjC++ Metal harness with PSO `th_max`/`th_width==64`/LDS audit, 16-case adversarial leak/OOB/NaN-poison/strided/Split-KV(`nwg<=128`)/immutability suite with GPU `0xFF` NaN pre-poisoning of `dst`/`tmp` before every dispatch, exact FP64 CPU reference, live `attn_out.bin` capture fidelity cross-check, cross-wave reduced pure-load skeleton ceiling (`nwg=1,4,8`), and A-B-A `GPUEndTime - GPUStartTime` timing against stock `kernel_flash_attn_ext_pf_amd_dk256_kf16_vf16_w64_lg16` and `kernel_flash_attn_ext_gqa_w64_dk256_q4_kf16_vf16`.
- `run_pilot.py`: Sequential GPU pilot orchestrator using `tools/bellows-gpu-run` on headless Vega II die 3 (`0x0000000100000c41`), validating `MTL_DEBUG_LAYER=1` active banner + zero warnings, `*_gpu_summary.json` SMC/die telemetry across every step, and dual causal-leak + base-mask-leak mutation checks.
- `test_pilot.py`: Offline unit tests for pilot gate evaluation, debug-layer banner/stderr scanning, telemetry safety checks, and causal/base-mask mutant injection.

## Reproduction

```sh
# Offline unit tests
python3 -W error -m unittest discover -s tools/fa_sparse_prefill_pilot -p 'test_*.py' -v

# Full 6-stage hardware pilot on headless Vega II (MTL3 = 0x0000000100000c41)
python3 tools/fa_sparse_prefill_pilot/run_pilot.py \
  --out-dir runs/fa_sparse_prefill_pilot/run_verified_v2 --cool-to 62 --reps 8 --warmup 3
```

## Winning Kernel Architecture (`kernel_fa_sp_1w_q4_k8_f32`)

- `NT=64` (1 `wave64` per threadgroup -> zero cross-wave `threadgroup_barrier`), `BQ=4` Q heads/TG (`SUBW=16`), `BK=8`, `th_max=512`, `static_lds=8192 B` (8 full waves/CU).
- Register-resident per-tile indices and mask values in lanes `0..7` broadcast via unconditional `simd_shuffle` (zero LDS overhead, safe under GCN `ds_bpermute` EXEC rules).
- Coalesced 16-byte `uint4` (`buffer_load_dwordx4`) K/V row gathers (32 lanes = one full 512B F16 row per load) with `V` global loads overlapped with `Q.K` + online softmax.
- Strict FP32 `Q.K` and `P.V` accumulation (`rel_l2 <= 6.42e-7` vs FP64 exact attention, >2,000x more accurate than stock `pf_w64`'s `1.2e-3-1.5e-3`, with zero speed penalty vs FP16).
- Adaptive Split-KV (`nwg=1` for `n_batch=512`; `nwg=8` + `kernel_fa_prefill_sparse_reduce_w64` for `n_batch=64` to saturate all 8 waves/CU).

## Verified Pilot Results (`runs/fa_sparse_prefill_pilot/run_verified_v2/pilot_summary.json`)

- **Gate A (Accuracy & Safety):** `PASS` - `408/408` adversarial checks across 16 cases passed under `MTL_DEBUG_LAYER=1` (`active=true`, `0` warnings, `0` masked leaks, `0` NaN/Inf with `0xFF` NaN pre-poisoned `dst`/`tmp`, `100%` input immutability); captured 64K `b512` and `b64` passed under `MTL_DEBUG_LAYER=1` (`active=true`, `0` warnings); all 18 replays match captured `attn_out.bin` Die-0 shard bit-for-bit (`0.000e+00`); both causal-leak (`24/24`) and base-mask-leak (`72/72`) mutants killed; `24/24` GPU runs verified via `*_gpu_summary.json` (`0` guard trips, `MTL3=0x0000000100000c41`, `max_power=494.3 W`, `max_temp=77.0 C`, `max_aba_drift=1.26%`).
- **Gate B (Speed, `<= 12.0 ms/layer`):** `PASS` on all 4 captured `main_d65024` layers (`3, 17, 27, 36`, `4` Q heads/die TP4, `K=2048`):
  - `pp512@64K` (`nwg=1`): `1.825 ms/layer` causal / `1.905 ms/layer` base-mask vs stock `37.157 ms/layer` (**`20.36x` / `19.50x`** faster; `max_rel_l2=6.42e-7`; pure load skeleton `nwg=1`: `0.816 ms/layer`).
  - `pp64@64K` (`nwg=8`): `0.246 ms/layer` causal / `0.259 ms/layer` base-mask vs stock `32.259 ms/layer` (**`130.97x` / `124.43x`** faster; `max_rel_l2=2.08e-7`; pure load skeleton `nwg=8`: `0.116 ms/layer`).
  - Sealed `val_d16384` (16K, layers `3, 17, 27, 36`, `4` Q heads/die): `1.774 ms/layer` (`5.57x` vs `9.874 ms`) at `pp512`, `0.244 ms/layer` (`40.93x` vs `9.984 ms`) at `pp64`.
  - Single-die `16` Q heads (`main_d65024` L3): `6.624 ms` (`24.06x` vs `159.354 ms`, `1w_k8_f32`) at `pp512`; `0.881 ms` (`39.90x` vs `35.164 ms`, `4w_q16_f32`) at `pp64`.

## Next Step: `bellows-llama` Integration Plan (`PILOT -> COMPARE`)

1. Wire `indexer_top_k` (`int32` `[K, n_batch]`) + base mask `attn->self_attn_mask.raw` directly into `FLASH_ATTN_EXT` (bypassing `build_top_k_mask` / `TOP_K_MASK` when enabled), guarded by `TOSH_FA_PREFILL_SPARSE_DISABLE=1` for same-binary A/B.
2. Prefer the `base_mask` (`has_mask=1`) path by default in `bellows-llama` (only `+0.08 ms/layer` vs causal-only) so multi-slot `--kv-unified`, partial prefixes (`< 2048` valid tokens), SWA, and additive mask biases work identically without special-case assumptions, while still eliminating the `64.5 MiB` `TOP_K_MASK` allocation and fill/scatter pass.
3. Follow `skills/bellows-engine-checklist/SKILL.md`: `MTL_DEBUG_LAYER=1`, `hits > 0` proof, `test-backend-ops -o FLASH_ATTN_EXT`, `llama-server` `kl_check.py` lossless KL check, and paired cooled TP4 ABBA benchmarks on `NemoChonk-Nano-95B` (`pp512@64K`, `pp64@64K`, multi-slot, and decode non-regression).
