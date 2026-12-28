# Archived KDA-3 Blinded Search Candidate (`LIGHTNING_INDEXER`, Judge v2)

This directory archives the verified winning candidate discovered autonomously by
the OS-isolated blinded fresh-session proposer (`gpt-6.3-astra`, `--effort high`,
macOS Seatbelt two-layer isolation) during **KDA-3** against frozen selection-aware
Judge v2 (`tools/ralph/judges/lightning_indexer_v2/`, fingerprint
`73271e978c36bcc94468cf85087cd402fb066348b6021e5338f64387079faefd`).

Because this directory resides under `tools/ralph/archive/`, it is explicitly
denied to all future blinded proposer workspaces by `tools/ralph/isolation.py`
and is kept strictly separate from `bellows-llama` production defaults.

## Candidate Provenance

- File: `r06_wave_owned_xor_swizzle.metal`
- Source submission: `runs/kda3_20261228/arm_blinded_codex/submissions/r06_20261228T195248_928Z.metal`
- SHA-256: `4bc91c11041bf4649572111c7f0fa8c234f23e66f83757ba66aa6adf71e23ee7`
- Judge v2 verdict: **PASS (Stage 6/6, `timed_pass`)** including all 5 public strict
  selection fixtures and all 5 external hidden private holdout fixtures (`cases.json`
  `sha256 = 2fd3420c8408392b884889867ef9c2cf9772e516da6d76dd173587553dbc050f`).
- Key metrics (headless Vega II `MTL3 = 0x0000000100000c41`):
  - `th_width = 64`, `th_max = (512, 512)` (NH=4 and NH=64), static LDS = `32 KiB`.
  - Exact bit-for-bit FP32 reduction parity with `baseline.metal`: `worst_nmse = 1.113e-07`,
    `bench_nmse = 0.0`, `strict_non_tied_subs = 0`, `mask_violations = 0`,
    `selector_parity_mismatches = 0`, `0` `MTL_DEBUG_LAYER=1` warnings.
  - Judge v2 fast-math A-B-A: `5.7672 -> 4.4255 ms` (`1.3032x`, `7.83 TF/s`, drift `0.363%`,
    `active_geomean = 1.2940x`).
  - Judge v2 `--math-safe` A-B-A: `4.4619 -> 3.3333 ms` (`1.3386x`, `10.40 TF/s`, drift `0.018%`,
    `active_geomean = 1.331x`; `1.730x` vs stock fast-math baseline).
  - Independent real NemoChonk-95B captures (8 layers: `main_d65024` 64K L3/17/27/36 +
    sealed `val_d16384` 16K L3/17/27/36): **`0/4,096` row substitutions vs baseline**,
    `0` mask mismatches, **`1.296x-1.311x`** at 64K (`5.796 -> 4.447 ms/layer`),
    **`1.274x-1.289x`** at 16K (`1.533 -> 1.196 ms/layer`).
  - Additional boundary & active `NH=64` stress (`MTL_DEBUG_LAYER=1` + `MTL_SHADER_VALIDATION=1`
    on `1x1`, `1x65`, `65x1`, `17x3`, `63x63`, and `NH=64 2048x128` fast/safe): exact
    `nmse == base_nmse`, `0` `cand_vs_base` diffs, `0` OOB corruptions, `0` Metal warnings.

See `docs/reports/KDA_3_blinded_search_and_kda4_decision.md` for full details.
