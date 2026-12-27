# Frozen Standalone Metal Micro-Judge v2 (Selection-Aware): NemoChonk `LIGHTNING_INDEXER`

Versioned selection-aware judge (`bellows.judge_verdict.v2`) built alongside frozen v1 (`tools/ralph/judges/lightning_indexer/`).

## Why v2 Exists

NemoChonk's graph runs `LIGHTNING_INDEXER -> ggml_top_k (K=2048) -> build_top_k_mask -> FLASH_ATTN_EXT`. A kernel can pass legacy `NMSE <= 1e-6` while flipping which tokens enter the top-2048 attention mask (for example, the KDA-1 mandatory public rank-flip fixture has `NMSE = 7.28e-12` yet drops key `A` and selects key `B` on 100% of rows under packed FP16 accumulation).

## Frozen Files (Hashed by `judge.py --print-fingerprint`)

- `baseline.metal`: verbatim `kernel_lightning_indexer_amd_mm` (`NB=64, NK=64, NT=256`, SHA-256 `94170307deab8e07804ded8c5c3bb734e5973674c49713f42dfbd0a81cad6891`).
- `judge_harness.m`: standalone Objective-C/Metal harness with `StorageModePrivate` HBM2 buffers, NaN sentinels, input immutability checks, FP64/FP32 CPU reference oracle, embedded verbatim production Metal `kernel_top_k_f32_i32` + `kernel_top_k_mask*`, independent stable CPU selector, full selection metrics, binary real-activation replay (`--mode replay_file`), and A-B-A hardware timing.
- `selection_metrics.py`: pure-Python selection metrics and reviewer counterexample CPU model.
- `judge.py`: 6-stage selection-aware evaluator enforcing frozen pre-declared criteria before competitive timing.

## Stages and Frozen Gate Criteria

1. **Stage 1 (`stage1_static_pso`)**: static ABI/const/ASCII checks, `th_width == 64`, `th_max >= max(nt, 256)`, static LDS `<= 65536 B`.
2. **Stage 2 (`stage2_smoke_debug`)**: smoke correctness under `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` (zero warnings, `NMSE <= 1e-6`).
3. **Stage 3 (`stage3_stress`)**: all 18 v1 stress shapes plus selection edge cases (underfilled rows, all-masked rows, tails/multistream, mixed-slice guard, late Q outlier, signs/cancellation, multiscale near-ties).
4. **Stage 4 (`stage4_selection_fixtures`)**: mandatory deterministic strict selection fixtures (`rank_flip_64k_q64`, `rank_flip_64k_q512`, `rank_flip_64k_suffix`, `rank_flip_permuted_leaders`, `sel_exact_boundary_tie`) requiring **zero non-tied substitutions**, zero mask/memory/duplicate/invalid-ID/leak violations, exact Metal-vs-CPU selector parity, and `NMSE <= 1e-6`. No post hoc epsilon is allowed.
5. **Stage 5 (`stage5_holdout_perturbed` + optional external `--private-fixtures-dir`)**: holdouts, fresh-seed perturbed replays, and private fixtures kept outside proposer-visible workspaces (private details withheld from proposer feedback).
6. **Stage 6 (`stage6_bench_aba`)**: paired A-B-A `GPUEndTime - GPUStartTime` timing. Failed candidates stop before Stage 6. Active suffix shapes (`nemo_64k_pp512_active`, `nemo_16k_pp512_active`, `nemo_64k_pp64_active`) are reported separately from synthetic `nemo_64k_pp512_causal` tile-skipping.

## Usage

```sh
# Print frozen v2 judge fingerprint:
python3 tools/ralph/judges/lightning_indexer_v2/judge.py --print-fingerprint

# Evaluate a candidate safely on headless Vega II:
tools/bellows-gpu-run run --profile metal --cool-to 62 -- \
  python3 tools/ralph/judges/lightning_indexer_v2/judge.py \
    --candidate tools/ralph/judges/lightning_indexer_v2/baseline.metal \
    --ledger runs/kda_v2/ledger.csv \
    --out runs/kda_v2/verdict_base.json
```
