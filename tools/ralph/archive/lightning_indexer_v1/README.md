# Historical Experimental Candidate Archive: `lightning_indexer` Pilot v1

**NOT part of default judge inputs or blinded proposer workspaces.**

This directory preserves the six historical experimental `.metal` kernels replayed during the v1 `LIGHTNING_INDEXER` pilot (`runs/ralph_pilot/ledger.csv`, commit `623a998c0cd3e1188c8d63ce2c3ff0094a3c01df`). They are separated from `tools/ralph/judges/lightning_indexer/` so frozen judges, shared tooling, and experimental submissions remain distinct review units and blinded proposers cannot read prior candidates or winners.

## Historical Pilot v1 Reconciliation

- Frozen v1 judge SHA-256 (`judge.py --print-fingerprint`): `73e1d26fc46006c4d0d35bd16da98ff46665e57be9427346bcaa0540b6221f4d`
- Execution mode in `runs/ralph_pilot/ledger.csv`: all six rows are deterministic `replay:` rows (distinct from the separate fresh-agent smoke run that executed stages 1-4 with `--skip-bench`).
- Note on `00_baseline.metal` vs frozen `baseline.metal`: `00_baseline.metal` (`9b74d8e3...`) differs from `tools/ralph/judges/lightning_indexer/baseline.metal` (`94170307...`) solely in its 2-line header comment; the Metal kernel source is identical.
- Note on `r02` and `r03`: `stage_reached=2` in `ledger.csv` records the last completed stage (Stage 2 smoke passed); both failed in **Stage 3 (`stage3_stress`)** on `stress_cancelling` (`r02`, NMSE `1.0928e-06`) and `stress_high_mag` (`r03`, NMSE `7.2574e-01`).

| File | SHA-256 | Pilot Submission ID | v1 Outcome | v1 64K Suffix Speedup | Notes |
| --- | --- | --- | --- | ---: | --- |
| `00_baseline.metal` | `9b74d8e3f0c9f7ca8b17b971dd0fe770a79a3ff69f5b76107b51155f5553201b` | `r01_20261226T215545Z` | Pass (Stage 5) | `0.9995x` | Control (`baseline.metal` body) |
| `01_packed_h2_bk32.metal` | `c4aef008cbcb47d7b75dddde535319fa8b1953347662c4f9473fca991f0ba0f4` | `r02_20261226T215552Z` | Fail in Stage 3 (`stage_reached=2`) | Unmeasured | Failed `stress_cancelling` |
| `02_packed_h2_xor_fullq.metal` | `3ab8124cf2896e59e91c13d85ef5a121743521538454c9ede7b1abbea3970c9b` | `r03_20261226T215555Z` | Fail in Stage 3 (`stage_reached=2`) | Unmeasured | Failed `stress_high_mag` |
| `03_strict_f32_skip.metal` | `c995b8784cb68e9d74d50e603e0c1259ff5dd8ef4375197841da201dad471479` | `r04_20261226T215557Z` | Pass (Stage 5, slower) | `0.9333x` | Strict FP32 + mask skip |
| `04_prescaled_h2_20k.metal` | `51402eba2004cd1499eb3e1082b62fd62a9c86a2726567724af80f3969544a8d` | `r05_20261226T215604Z` | Pass (Stage 5) | `1.2364x` | Guarded half2 (2-step flush) |
| `05_dual_prescaled_h2_3step.metal` | `a9aabffd6b99f0cb680001e06966e4d5492433b435d8243b39af88b0e41de92d` | `r06_20261226T215614Z` | Pass v1 (Stage 5); see v2 report | `1.3255x` | Matches `runs/ralph_pilot/best.metal`; subject to KDA-1 selection-aware v2 gate |

Do NOT edit these archived files in place. Any v2 evaluation or serving claim must be traced through `tools/ralph/judges/lightning_indexer_v2/` and `docs/reports/`.
