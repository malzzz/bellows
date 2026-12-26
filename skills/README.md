# Bellows Agent Skills

Concise, evidence-backed Agent Skills for kernel optimization, profiling, and engine integration on `bellows` (`MacPro7,1` / 4x AMD Radeon Pro Vega II Duo `gfx906`, Metal wave64, `bellows-llama` + `bellows-train`).

## Auto-Discovery

Antigravity auto-discovers all skills under `skills/` via [../.agents/skills.json](../.agents/skills.json) (`{"entries": [{"path": "skills"}]}`). Keep each `SKILL.md` concise and strictly ASCII.

## Skills

| Skill | Path | Purpose |
| --- | --- | --- |
| `gfx906-metal-hardware` | [gfx906-metal-hardware/SKILL.md](gfx906-metal-hardware/SKILL.md) + [measured.md](gfx906-metal-hardware/measured.md) | Silicon ceilings, MacPro7,1 topology, Metal/Burn contracts, SMC safety limits, and rejected dead ends. |
| `bellows-kernel-profiling` | [bellows-kernel-profiling/SKILL.md](bellows-kernel-profiling/SKILL.md) | Sequential GPU hygiene (`bellows-gpu-run`), skeleton/delay-injection profiling, `GPUEndTime - GPUStartTime`, `th_max` PSO audits, and ABBA cooldowns. |
| `bellows-engine-checklist` | [bellows-engine-checklist/SKILL.md](bellows-engine-checklist/SKILL.md) | Engine promotion gate: `TOSH_*_DISABLE`, `MTL_DEBUG_LAYER=1`, `hits > 0`, mutation checks, `kl_check.py` (including `xtf`), and `handoff_check.py` (`INTAKE`/`PILOT`/`COMPARE`). |

## Supporting Tools

- Shared GPU lock + AppleSMC safety guard + auto-pinning: `tools/bellows-gpu-run`
- Top-K KL lossless validation against `llama-server` (`record` / `score` / `align` / `xtf`): `tools/kl/kl_check.py` (`tools/kl/kllib.py`)
- Schema-checked `INTAKE` / `PILOT` / `COMPARE` handoff verifier: `tools/handoff/handoff_check.py`
- Frozen Metal micro-judge + Ralph Loop runners: `tools/ralph/agy_ralph_workflow.py` (Antigravity `run_workflow` + `tools/ralph/workflow.json`) and `tools/ralph/run_workflow.py` (CLI/replay)
