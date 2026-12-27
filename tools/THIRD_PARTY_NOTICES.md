# Third-Party Notices and Upstream Attributions

This directory contains tooling authored for `bellows` alongside components adapted from or modeled on upstream open-source projects. All upstream licenses, copyright notices, and attribution requirements are preserved below.

## 1. NVlabs/kda (Kernel Design Agents)

- Upstream repository: `https://github.com/NVlabs/kda`
- Upstream reference: KDA (Kernel Design Agents), NVIDIA Research (`arXiv:2612.38337`)
- Upstream licensing:
  - Source code: **Apache License, Version 2.0 (`Apache-2.0`)**
  - Documentation, prompts, and skill-style materials: **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**

### Adapted or Modeled Files in `bellows`

- `tools/kl/kllib.py` (Apache-2.0): Adapted from `NVlabs/kda` `engine/skills/engine-checklist/tools/kllib.py` for `bellows-llama` (`llama-server` native `/completion` + `/tokenize`) top-K coarse KL/JS/TV lower-bound and cross-teacher-forcing (`xtf`) checks.
- `tools/kl/kl_check.py` (Apache-2.0): Adapted from `NVlabs/kda` `engine/skills/engine-checklist/tools/kl_check.py` for `llama-server` `record`, `score`, `align`, and `xtf` workflows.
- `tools/handoff/handoff_check.py` (Apache-2.0): Modeled on `NVlabs/kda` `engine/workflows/kernel_to_engine/check.py` for bellows `index`, `INTAKE`, `PILOT`, and `COMPARE` schema verification (v1 and v2).
- `tools/ralph/run_workflow.py` and `tools/ralph/agy_ralph_workflow.py` (Apache-2.0): Modeled on the KDA task-contract and isolated-judge evaluation workflow pattern for standalone Metal micro-judges.
- `skills/bellows-engine-checklist/SKILL.md` (CC-BY-4.0 attribution where structured on KDA's engine-checklist stage handoff discipline).

### Apache License 2.0 Notice Summary

Copyright (c) NVIDIA Corporation and contributors (for upstream portions adapted from `NVlabs/kda`).

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these adapted files except in compliance with the License. You may obtain a copy of the License at:

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

Modifications made in `bellows` include:
- Porting HTTP client and response extraction to `llama-server` native `/completion`, `/tokenize`, and `/props`.
- Adding union-based TV lower bounds, Pinsker KL lower bounds, and cross-teacher-forcing (`xtf`) metrics.
- Adding `bellows` hardware safety bounds (MacPro7,1 AppleSMC 1120 W rail, 82 C thermal, 2.25 GiB VRAM floor), `--path-map` provenance relocation checks, and v2 selection-aware indexer promotion evidence bindings.
- Adding standalone macOS Metal wave64 (`gfx906`) micro-judges and Seatbelt (`sandbox-exec`) proposer isolation.

## 2. Internal Bellows Extractions

- `tools/gpu_run/gpu_run.py` and `tools/gpu_run/monitor.m`: Extracted and generalized from `crates/bellows-lab/live/guard.py` and `crates/bellows-lab/live/monitor.m` inside this repository.
- `tools/ralph/judges/lightning_indexer/baseline.metal` and `tools/ralph/judges/lightning_indexer_v2/baseline.metal`: Extracted verbatim from `bellows-llama/ggml/src/ggml-metal/kernels/fa.metal` (`kernel_lightning_indexer_amd_mm`, MIT-licensed upstream `llama.cpp` / `ggml` with ToshLLM / `bellows` gfx906 Metal modifications).
- `tools/ralph/judges/lightning_indexer_v2/judge_harness.m` embeds the production Metal top-K radix-select (`kernel_top_k_f32_i32`) and mask (`kernel_top_k_mask_fill`, `kernel_top_k_mask`) kernels from `bellows-llama/ggml/src/ggml-metal/kernels/{argsort,misc}.metal` (MIT-licensed upstream `llama.cpp` / `ggml` with `bellows` modifications).
