# Frozen Standalone Metal Micro-Judge: NemoChonk `LIGHTNING_INDEXER` (64K)

Target: `GGML_OP_LIGHTNING_INDEXER` (`DK = 128`, `K = F16`, `Q/W/dst = F32`, `mask = F16`), which accounts for ~43% (~363 ms) of `NemoChonk-Nano-95B` `pp512@64K` prefill (`NH = 4`, `n_kv = 65536`, `n_batch = 512`), plus `NH = 32/64` DSA coverage.

## Frozen Files (SHA-256 Audited Before Every Ralph Round)

- `baseline.metal`: verbatim `kernel_lightning_indexer_amd_mm` (`NB=64, NK=64, NT=256`) extracted from `bellows-llama/ggml/src/ggml-metal/kernels/fa.metal`.
- `judge_harness.m`: standalone Objective-C/Metal harness using `StorageModePrivate` HBM2 buffers, NaN sentinel padding, independent FP64 CPU reference oracle, and batched `MTLCommandBuffer` (`GPUEndTime - GPUStartTime`) A-B-A timing.
- `judge.py`: 5-stage evaluator writing append-only `ledger.csv` compatible with `tools/handoff/handoff_check.py`.

## Usage (Always Run Through `tools/bellows-gpu-run`)

```sh
# Evaluate a single candidate safely on headless Vega II:
tools/bellows-gpu-run run --profile metal --cool-to 62 -- \
  python3 tools/ralph/judges/lightning_indexer/judge.py \
    --candidate tools/ralph/judges/lightning_indexer/candidates/01_packed_h2_bk32.metal \
    --ledger runs/ralph_pilot/ledger.csv \
    --out runs/ralph_pilot/verdict_01.json

# Run deterministic replay or external proposer CLI via tools/ralph/run_workflow.py:
python3 tools/ralph/run_workflow.py \
  --judge-dir tools/ralph/judges/lightning_indexer \
  --work-dir runs/ralph_pilot \
  --candidates-dir tools/ralph/judges/lightning_indexer/candidates

# Run fresh-session agentic Ralph Loop via Antigravity's native run_workflow tool
# (args validated by tools/ralph/workflow.json; drops dialogue history every round):
#   run_workflow(
#       ScriptPath="/Users/malzzz/repos/bellows/tools/ralph/agy_ralph_workflow.py",
#       Description="Ralph Loop for lightning_indexer",
#       Args={
#           "judge_dir": "tools/ralph/judges/lightning_indexer",
#           "work_dir": "runs/ralph_agy",
#           "max_rounds": 5,
#           "target_speedup": 1.25,
#           "cool_to": 62.0,
#       },
#   )
```
