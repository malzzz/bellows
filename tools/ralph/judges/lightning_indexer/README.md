# Frozen Standalone Metal Micro-Judge v1 (Historical Reference): NemoChonk `LIGHTNING_INDEXER` (64K)

**Status:** Frozen v1 reference (`judge_sha256 = 73e1d26fc46006c4d0d35bd16da98ff46665e57be9427346bcaa0540b6221f4d`, NMSE-only gate). For promotion-eligible evaluation, use the selection-aware v2 judge in `tools/ralph/judges/lightning_indexer_v2/`.

Target operator: `GGML_OP_LIGHTNING_INDEXER` (`DK = 128`, `K = F16`, `Q/W/dst = F32`, `mask = F16`, `NH = 4`, `n_kv = 65536`, `n_batch = 512`, plus `NH = 32/64` DSA coverage).

**Attribution Correction (KDA-0 / KDA-2):** The historical `~363 ms` (`~43%` of `pp512@64K` at `607.7 t/s` = `842.5 ms`) figure in `bellows-llama/docs/optimization-matrix.md` was an indirect `d=64K - d=4K` (`842.5 - 479.4 ms`) latency delta covering **`LIGHTNING_INDEXER` plus `TOP_K` plus downstream depth scaling** across all eight mirrored MQA layers, NOT the standalone `LIGHTNING_INDEXER` scorer alone. Standalone `LIGHTNING_INDEXER` baseline timing on one Vega II die is `~5.76 ms/layer` (`~46.1 ms` across 8 layers). See `docs/reports/KDA_0_1_2_nemochonk_indexer.md` for direct TP4 attribution.

## Frozen Files (SHA-256 Audited; Do Not Modify)

- `baseline.metal` (`sha256 = 94170307deab8e07804ded8c5c3bb734e5973674c49713f42dfbd0a81cad6891`): verbatim `kernel_lightning_indexer_amd_mm` (`NB=64, NK=64, NT=256`) extracted from `bellows-llama/ggml/src/ggml-metal/kernels/fa.metal`.
- `judge_harness.m`: standalone Objective-C/Metal harness using `StorageModePrivate` HBM2 buffers, NaN sentinel padding, independent FP64 CPU reference oracle, and batched `MTLCommandBuffer` (`GPUEndTime - GPUStartTime`) A-B-A timing.
- `judge.py`: 5-stage evaluator writing append-only `ledger.csv` compatible with `tools/handoff/handoff_check.py`.

Historical experimental v1 submissions live separately in `tools/ralph/archive/lightning_indexer_v1/` (kept out of default judge inputs and blinded workspaces).

## Usage (Always Run Through `tools/bellows-gpu-run`)

```sh
# Print frozen v1 judge fingerprint:
python3 tools/ralph/judges/lightning_indexer/judge.py --print-fingerprint

# Evaluate a single candidate safely on headless Vega II (v1 historical reference):
tools/bellows-gpu-run run --profile metal --cool-to 62 -- \
  python3 tools/ralph/judges/lightning_indexer/judge.py \
    --candidate tools/ralph/archive/lightning_indexer_v1/00_baseline.metal \
    --ledger runs/ralph_v1_check/ledger.csv \
    --out runs/ralph_v1_check/verdict_00.json

# Run deterministic replay via tools/ralph/run_workflow.py:
python3 tools/ralph/run_workflow.py \
  --judge-dir tools/ralph/judges/lightning_indexer \
  --work-dir runs/ralph_v1_replay \
  --candidates-dir tools/ralph/archive/lightning_indexer_v1
```
