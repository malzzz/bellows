> Provenance: Migrated from the standalone `/Users/malzzz/bellows-train-t0` prototype run. Raw checkpoints and sweep JSON/CSV artifacts remain archived outside Git.

# Bellows T0 Report  -  Single-Die Vega II Causal Transformer Training in Stock Burn

## Executive Verdicts

1. **Training correctness: PASS (with documented step-1 AdamW near-zero-gradient sensitivity & driver blind spots).**
   - Stock Burn `0.22.1` + CubeCL `0.11.4` + wgpu `30.0.2` (WGSL path, fusion OFF, native MSL OFF, zero patches) trained all `875,520` parameters (`70` parameter tensors) of the 4-layer causal language model end-to-end on a single AMD Radeon Pro Vega II Duo die (`DiscreteGpu(0)`, `IORegistryEntryID = 0x0000000100000c47`).
   - All four correctness checks passed, backed by an independent FP64 scalar/finite-difference oracle test on CPU (`15/15` unit tests, zero clippy warnings):
     1. **Causality & alignment**: `0.0` forward suffix leakage across `k in {1, 8, 15}`, `0.0` batch cross-talk, `0.0` per-head leakage with active past-to-future flow (`0.088-0.114`) on all 4 heads, and `0.0` backward gradient leakage into future `pos_emb`/`tok_emb` entries on both Flex and Vega.
     2. **Flex-vs-Vega reference check** from identical serialized weights (`134,144` parameters, 2 blocks): `logits max_abs = 2.980e-7` (`rel_l2 = 2.962e-7`), `loss abs_diff = 9.537e-7`, `worst grad max_abs = 5.960e-6` (`rel_l2 = 3.332e-5`), isolated identical-gradient `AdamW max_abs = 3.725e-9` (`rel_l2 = 1.043e-7`), 2 step-1 near-zero-gradient outliers matched the exact FP64 analytical step-1 AdamW formula to `<= 1.37e-10` residual, and a 5-step Flex-vs-Vega trajectory starting from the exact same batch stayed tightly bounded (`max_loss_diff = 1.431e-6`, `final_logits_rel_l2 = 2.147e-5`, `final_weight_global_rel_l2 = 9.385e-6`).
     3. **Single-batch overfit**: `98.93%` cross-entropy reduction (`5.516467 -> 0.058931`) in 200 updates on Vega `DiscreteGpu(0)`.
     4. **Fresh-process step-500 restart & 10-step replay**: `0.0` drift across batch IDs, losses, grad norms, `262,144` probe logits, `875,520` weights, weight deltas, and all AdamW `m1`/`m2` moments.
   - Every model parameter and AdamW moment stayed resident on `DiscreteGpu(0)` with zero unexplained memory growth across 1,000 updates. Unresolved placement blind spots are explicitly documented below.

2. **Learning: PASS.**
   - On the exact 8,192 frozen held-out validation targets (64 evenly spaced non-overlapping 129-byte windows), validation cross-entropy decreased monotonically at every evaluation from `7.973776 bpb` (step 0 init, `5.527000 nats`, `ppl 251.39`) to **`3.272340 bpb`** (step 1000 best & final, `2.268213 nats`, `ppl 9.66`), beating uniform bytes (`8.000000 bpb`) by `4.728 bpb` and beating the train-only add-one byte unigram (`4.852404 bpb`, `3.363430 nats`, `ppl 28.89`) by **`1.580 bpb`**.
   - Fixed-prompt greedy generation shifted from random high-bit binary bytes at step 0 to valid English ASCII tokens (`"the the thean the ..."`) at step 1000 under the identical sliding-window context policy.

---

## Summary Table

| Metric | Measured Result |
| --- | --- |
| Predictions processed (main run) | `1,024,000` target bytes (`1,000` updates x `8` seq x `128` pos; replay excluded) |
| Validation bits per byte (8,192 frozen targets) | Uniform `8.000000` | Init `7.973776` | Unigram(+1) `4.852404` | **Best/Final (step 1000) `3.272340`** |
| Reference errors (Flex vs Vega, 2-block serialized) | Logits `max_abs 2.98e-7` (`rel_l2 2.96e-7`) | Loss `9.54e-7` | Worst grad `max_abs 5.96e-6` (`rel_l2 3.33e-5`) | Isolated AdamW `3.73e-9` | E2E step-1 upd_w `max_abs 1.37e-4` (`rel_l2 1.07e-4`, 2 near-zero `g` outliers matching exact AdamW within `1.37e-10`) | 5-step trajectory `max_loss_diff 1.43e-6`, `global_w_rel_l2 9.39e-6` |
| Resume drift (fresh process, step 500 -> 510) | Batch IDs: **exact match** | Loss `0.0` | Grad norm `0.0` | Probe logits `0.0` | Weights `0.0` | Weight deltas `0.0` | AdamW `m1/m2` `0.0` |
| Steady-state throughput (18 x 50-step synced blocks) | **`26,368.0 targets/s`** (`38.83 ms/step` mean across 900 steady-state updates; warm-up `44.95 ms/step`; total wall `44.78s`, pure train `39.13s`) |
| Peak memory (`DiscreteGpu(0)` / `0x100000c47`) | Burn pool: `10.68 MB` live in-use (`726` allocs), `96.84 MB` reserved | OS `ioreg`: `309.91 MB` peak (`+108.08 MB` delta over `201.83 MB` idle; flat from step 150 to 1000) |

---

## 1. Environment, Control Check, and Single-Die Corroboration

- **Host**: 2019 Intel Mac Pro (`Intel Xeon W-3245 @ 3.20GHz`, `x86_64`), macOS `26.6.2` (`Build 25G83`).
- **Toolchain & Crates**: `rustc 1.100.1`, `cargo 1.100.1`, `burn 0.22.1` (`features = ["std", "wgpu", "flex", "extension", "autodiff", "optim"]`, default features off, fusion off, native MSL off), `cubecl-wgpu 0.11.4`, `wgpu 30.0.2`. Full tree recorded in [artifacts/env_versions.txt](artifacts/env_versions.txt).
- **Immutable Control (`BurnVega.zip`)**:
  - Verified SHA-256: `1ad29e70959fa771f3a6f055dd5c457bfccbf03669be89a86d5ac7bb0382919b` (matches brief).
  - Extracted read-only to `reference/burn-vega-check/` (built with `CARGO_TARGET_DIR` outside the extracted directory so the control remained untouched).
  - `flex`: MSE `0.58047360 -> 0.08005592` in 32 steps, `PASS`.
  - `wgpu 0`: MSE `0.58047497 -> 0.08005600` in 32 steps, `PASS`.
- **Selected GPU & Per-Die Corroboration**:
  - Selected adapter: `Device::wgpu(DeviceKind::DiscreteGpu(0)).autodiff()` kept constant for all GPU checks and training.
  - `Device::identity()` reported: `AMD Radeon Pro Vega II Duo`, `IORegistryEntryID = 0x0000000100000c47` (`4294970439`).
  - Live macOS `ioreg -r -d 1 -w 0 -c IOAccelerator` sampling across all four Vega II dies during the 1,000-step run corroborated selection unambiguously (no slot mapping assumed):

| IORegistryEntryID | Idle VRAM | Peak VRAM | VRAM Delta | Peak `Device Utilization %` | Role during run |
| --- | ---: | ---: | ---: | ---: | --- |
| `0x0000000100000c47` | `201.83 MB` | `309.91 MB` | **`+108.08 MB`** | **`43%`** | **Active training die (`DiscreteGpu(0)`)** |
| `0x0000000100000c41` | `83.93 MB` | `83.93 MB` | `0.00 MB` | `0%` | Idle |
| `0x0000000100000c46` | `92.50 MB` | `92.50 MB` | `0.00 MB` | `0%` | Idle |
| `0x0000000100000c3e` | `557.21 MB` | `557.21 MB` | `0.00 MB` | `4%` | Idle / macOS WindowServer display |

---

## 2. Dataset, Model, Initialization, and Optimizer

- **Dataset**: Raw bytes of Tiny Shakespeare (`data/tinyshakespeare/input.txt`, gitignored), verified `1,115,394` bytes, SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
  - Split strictly before sampling: train `[0 .. 1,003,854)` (`sha256: a9e24e23a1ec77744dad26844bfd5a09b6e041954e1eef0000e7f24cba6db735`), validation `[1,003,854 .. 1,115,394)` (`sha256: c54f3753a4e6e3c3d1759212815a7caf826e68a33021b25312984400bed40a1f`). Full manifest & all 64 frozen non-overlapping validation offsets saved in [artifacts/dataset_manifest.json](artifacts/dataset_manifest.json).
  - Seeded training sampler: explicit serializable `xoshiro256++` seeded at `42`, drawing `8` offsets per update from `[0 .. 1,003,726)`.
- **Model (`CausalLm`)**: 4 pre-LayerNorm blocks, `d_model = 128`, `n_heads = 4` (`d_head = 32`), `d_ff = 512` GELU MLP, learned token (`256 x 128`) and position (`128 x 128`) embeddings, final LayerNorm (`eps = 1e-5`), untied `lm_head` (`128 -> 256`), all `Linear` layers with bias, FP32 throughout, no dropout. Scaled causal self-attention uses ordinary differentiable Burn ops (`matmul`, `mul_scalar(1/sqrt(32))`, `mask_fill` with `-1e9f32` for `j > i` so the diagonal is included, `softmax`).
- **Initialization (seed 42, deterministic host `xoshiro256++` + Box-Muller)**:
  - `tok_emb.weight`, `pos_emb.weight`, `w_q/k/v.weight`, `mlp.fc1.weight`, `lm_head.weight`: `N(0, 0.02^2)`.
  - Residual output projections (`attn.w_o.weight`, `mlp.fc2.weight`): GPT-2 scaled `N(0, (0.02 / sqrt(2 * n_layers))^2)` (`std = 0.007071`).
  - All Linear biases: `0.0`; all LayerNorm `gamma = 1.0`, `beta = 0.0`.
- **Actual trainable parameter count** (verified equal to `Module::num_params()`):
  - **Total: `875,520` parameters across `70` parameter tensors** (`868,352` decayed 2D weight parameters + `7,168` excluded 1D parameters).
- **Optimizer**: Stock `burn::optim::AdamW` (`lr = 3e-4`, `beta1 = 0.9`, `beta2 = 0.99`, `eps = 1e-8`, `weight_decay = 0.01`) driven with true **global L2 gradient norm clipping at `1.0`** across all parameters on GPU.
  - **Weight-decay exclusions**: All 1D parameters (`7,168` total: all LayerNorm `gamma`/`beta` and all Linear `bias` vectors) use `weight_decay = 0.0`; all 2D weight matrices (`868,352` total, including `tok_emb`, `pos_emb`, Q/K/V/O, MLP `fc1`/`fc2`, `lm_head`) use `weight_decay = 0.01`.
  - Note: Burn's built-in `GradientClipping::Norm` clips per-tensor rather than globally, and `ModuleOptimizer::load_record` materializes loaded states on `Device::default()` rather than an explicit device; driving stock `burn::optim::AdamW::step` directly avoided both pitfalls while staying 100% on stock Burn AdamW kernels.

---

## 3. Correctness Proofs

1. **Check 1  -  Causality & alignment** ([artifacts/causality_flex.json](artifacts/causality_flex.json), [artifacts/causality_wgpu0.json](artifacts/causality_wgpu0.json)):
   - Hand-checked shifted loader (`[10..=18]`, `seq_len=4`): PASS.
   - Suffix perturbation at `k in {1, 8, 15}` on both Flex and Vega (`B=4, T=16, H=4`): `max_abs = 0.0` across all earlier logits.
   - Batch isolation (perturbing batch item 2): `max_abs = 0.0` on items 0, 1, 3.
   - Per-head isolated mask check (all 4 heads individually): forward leakage `[0.0, 0.0, 0.0, 0.0]`, and every isolated head confirmed active past-to-future flow (`[0.0881, 0.0964, 0.0933, 0.1138]`).
   - Backward causality (autodiff loss on prefix `0..8` with disjoint token IDs in `8..16`): `0.0` gradient on future `pos_emb[8..16]` and future-only `tok_emb` rows, non-zero gradient (`5.26e-3`) on past `pos_emb[0..8]`.
   - Position 0 finite: `true`; past-to-future perturbation delta: `0.156329`.

2. **Check 2  -  Flex vs Vega reference check & independent FP64 oracle** ([artifacts/reference_check.json](artifacts/reference_check.json)):
   - Independent CPU FP64 scalar/finite-difference oracle test (`test_independent_fp64_oracle_forward_backward_and_adamw`) verified forward logits (`<1e-5`), cross-entropy loss (`<1e-5`), central finite-difference gradients across every parameter tensor, and global-clipped decoupled AdamW (`<2e-6`) from first principles.
   - Tiny 2-block model (`d_model=64, H=4, d_ff=256, T=16, B=4`, `134,144` parameters) with repeated token IDs (`"the"`, spaces, `0x00`, `0xff`), loaded identically from serialized [artifacts/ref_check_init.ckpt](artifacts/ref_check_init.ckpt) (`541,558 B`, `sha256: d5806ae094df...`).
   - Forward logits: `max_abs = 2.980e-7`, `rel_l2 = 2.962e-7`. Mean loss: Flex `5.53359509` vs Vega `5.53359413` (`abs_diff = 9.537e-7`). Pre-clip grad norm: Flex `5.30854511` vs Vega `5.30854225` (`abs_diff = 2.861e-6`).
   - All 20 parameter groups (`tok_emb`, `pos_emb`, `ln1/2`, `w_q/k/v/o`, `fc1/fc2` in both blocks, `ln_f`, `lm_head`): **every gradient passed** strict `|delta| <= 1e-4 + 1e-3 |ref|` (`worst_grad_max_abs = 5.960e-6`, `worst_grad_rel_l2 = 3.332e-5`, worst elementwise ratio `0.0335`), all values finite, and every block updated (`dW_l2 in [3.39e-3, 3.87e-2]`). Note: `w_k.bias` in each block has `near_zero_ref: true` (`ref_l2 ~ 6e-11`, `max_abs ~ 4e-11`) because adding a constant to every key is mathematically invariant under softmax (`dL/db_k == 0`).
   - **Investigated exception on step-1 updated weights**: 2 out of `134,144` elements slightly exceeded `1e-4` after end-to-end step-1 AdamW:
     - `blocks.0.mlp.fc1.weight[1935]`: `g_clip_flex = -2.891e-10`, `g_clip_vega = +5.027e-9` (`g_diff = 2.822e-8` unclipped), observed `w_diff = 1.087883e-4`, exact FP64 analytical AdamW `w_diff = 1.087883e-4`, **residual = `6.923e-11`**.
     - `blocks.0.mlp.fc2.weight[12846]`: `g_clip_flex = +3.343e-8`, `g_clip_vega = +4.560e-9` (`g_diff = 1.533e-7` unclipped), observed `w_diff = 1.369724e-4`, exact FP64 analytical AdamW `w_diff = 1.369723e-4`, **residual = `1.374e-10`**.
     - **Root cause proven**: At AdamW step 1 (`t=1`), `delta_w = -lr * g / (|g| + eps)` has derivative `lr * eps / (|g| + eps)^2 = 30,000` at `g = 0`, amplifying normal `O(1e-8)` FP32 reduction-order differences across `g ~ 0` by `~10^4x`. Feeding **identical Flex gradients** directly to Flex and Vega `AdamW` passed with `max_abs = 3.725e-9` and `rel_l2 = 1.043e-7`, and continuing a **5-step Flex-vs-Vega trajectory** from that exact step-1 batch stayed tightly aligned (`max_loss_diff = 1.431e-6`, `final_logits_rel_l2 = 2.147e-5`, `final_weight_max_abs = 1.368e-4`, `final_weight_global_rel_l2 = 9.385e-6`, `final_weight_max_param_rel_l2 = 1.067e-4`).

3. **Check 3  -  Overfit one fixed baseline batch** ([artifacts/overfit/overfit_one_batch.json](artifacts/overfit/overfit_one_batch.json), [artifacts/overfit/overfit_one_batch.csv](artifacts/overfit/overfit_one_batch.csv)):
   - Fresh 4-layer baseline model on Vega `DiscreteGpu(0)`: loss fell from `5.516467` (step 1) to `0.058931` (step 200)  -  a **`98.93%` reduction** (target >= 75%), all finite.

4. **Check 4  -  Fresh-process restart at step 500** ([artifacts/baseline/restart_check.json](artifacts/baseline/restart_check.json)):
   - Reloaded [artifacts/baseline/checkpoints/step_0500.ckpt](artifacts/baseline/checkpoints/step_0500.ckpt) (weights + AdamW `m1/m2/time` + sampler RNG state + dataset fingerprints + config) in a brand-new OS process and replayed steps `501..=510` on Vega `DiscreteGpu(0)`.
   - Exact batch ID match (`true`), `all_finite = true`, `0.0` drift on all 10 step losses and grad norms, `0.0` drift across all `262,144` step-510 probe logits, `0.0` drift across all `875,520` weights and weight deltas `w_510 - w_500`, and `0.0` drift on all AdamW `m1/m2` moments. Weights-only resume rejection and invalid/partial resume checks are also enforced and unit-tested.

---

## 4. Learning Curve and Greedy Samples

Held-out validation over all 8,192 frozen targets (`uniform = 8.000000 bpb`, `train-only add-one unigram = 4.852404 bpb`):

| Step | Targets Processed | Val Mean Nats | Val BPB | Val Perplexity |
| ---: | ---: | ---: | ---: | ---: |
| 0 (init) | 0 | 5.527000 | 7.973776 | 251.389 |
| 100 | 102,400 | 2.764754 | 3.988697 | 15.875 |
| 200 | 204,800 | 2.554919 | 3.685969 | 12.870 |
| 300 | 307,200 | 2.505365 | 3.614478 | 12.248 |
| 400 | 409,600 | 2.460361 | 3.549551 | 11.709 |
| 500 | 512,000 | 2.414141 | 3.482869 | 11.180 |
| 600 | 614,400 | 2.389340 | 3.447089 | 10.906 |
| 700 | 716,800 | 2.363498 | 3.409807 | 10.628 |
| 800 | 819,200 | 2.326268 | 3.356096 | 10.240 |
| 900 | 921,600 | 2.279666 | 3.288862 | 9.773 |
| **1000 (best & final)** | **1,024,000** | **2.268213** | **3.272340** | **9.662** |

Fixed-prompt greedy generation (`sliding_window_last_128_bytes_greedy_argmax_tie_lowest_id`, prompt `"FIRST CITIZEN:\nBefore we proceed any further, "`, 160 generated bytes; full output in [artifacts/baseline/samples.txt](artifacts/baseline/samples.txt)):
- **Before training (step 0, escaped ASCII)**: `y\xf6\xbd\xe5m0\xbd\xcc\xdb\xd8\xbd\x1eI\xc5.dw\xf6>\x1b\xda\xa6...` (arbitrary non-ASCII bytes).
- **After training (step 1000)**: `the the thean the the the the the the the the...` (clean ASCII word/space tokens; expected greedy repetition after 1M byte tokens).

---

## 5. Device Placement Audit, Throughput, and Memory

- **Device placement**:
  - Programmatic assertions (`audit_device_placement`) verified every model parameter (`require_grad=true`, `F32`) and every AdamW `m1`/`m2` state tensor (`F32`) resided on `DiscreteGpu(0)` at init and steps 50, 500, 1000.
  - Source audit of `burn-cubecl 0.22.1` confirmed all ops used in forward, backward, and AdamW (`embedding` / `select_assign`, `layer_norm`, `matmul`, `mask_fill`, `softmax`, `gelu`, `log_softmax`, `gather`, reductions, elementwise arithmetic) execute on GPU kernels with zero CPU fallbacks.
  - **Known per-step host/device transfers**: (1) `8 KB` H2D batch upload (`inputs`, `targets`: `2 x 8 x 128 x i32`); (2) `8 bytes` D2H combined diagnostic readback (`[loss, total_sq_norm]`) per step so step loss and pre-clip grad norm can be logged and clip scale computed in a single sync.
  - **Blind spots**: We cannot inspect hidden Metal/wgpu internal driver staging buffers, command-encoder CPU overhead, or Naga->MSL pipeline cache memory beyond `ioreg` counters and Burn's allocator stats.
- **Release timing blocks** (each synced with `device.sync()` at start & end; validation, checkpointing, generation, replay, `ioreg` telemetry, and CSV/JSONL logging all excluded):
  - Warm-up (`steps 1..=50`): `2.248s`, `44.95 ms/step`, `22,778.6 targets/s`.
  - Steady-state blocks (18 non-overlapping 50-step blocks: `51..=500` and `551..=1000`, excluding replay window `501..=510`): range `37.97-39.41 ms/step`, **`38.83 ms/step` mean**, **`26,368.0 targets/s`** (`921,600` targets in `34.951s`; total wall `44.78s`, pure train `39.13s`).
- **Memory stability**: Ephemeral activations and gradient buffers are scoped and released immediately after each optimizer step (before telemetry, validation, and checkpointing). Burn live pool stayed flat at `10.655-10.677 MB` (`726` live allocations) from step 50 through end of run; reserved pool stayed at `95.80-96.84 MB`; OS `ioreg` `inUseVidMemoryBytes` on `0x0000000100000c47` plateaued at `309.912 MB` from step 150 through step 1000 (**zero unexplained memory growth**).

---

## 6. Checkpoints & Reproducibility Commands

| Checkpoint | Step | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `artifacts/baseline/checkpoints/step_0500.ckpt` | 500 | 10,533,605 B | `0f5adfa22f8c89ed8bfb48589298472ef69019e9ca833056595a8c753bf85f41` |
| `artifacts/baseline/checkpoints/ref_step_0510.ckpt` | 510 | 10,533,604 B | `2894c80b5b1e0f1f61cd490f036cafa6836a1b7a71e6fc2f47f357d3824b4ef1` |
| `artifacts/baseline/checkpoints/best.ckpt` | 1000 | 10,533,750 B | `063501266976ad5fe00ebad32985efc584ff60d448016c370fba770ed2b4b3f2` |
| `artifacts/baseline/checkpoints/final.ckpt` | 1000 | 10,533,750 B | `063501266976ad5fe00ebad32985efc584ff60d448016c370fba770ed2b4b3f2` |
| `artifacts/ref_check_init.ckpt` | 0 (2-block ref) | 541,558 B | `d5806ae094df199190a8c9e97dfac2d3813fce8ec4c34f0a24f7bacbd433c551` |

Exact commands (from `~/bellows-train-t0`):
```sh
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
cargo build --release --locked
./target/release/bellows-train-t0 probe-device --backend wgpu --gpu-index 0 --out artifacts/device_probe.json
./target/release/bellows-train-t0 manifest --out artifacts/dataset_manifest.json
./target/release/bellows-train-t0 check-causality --backend flex --out artifacts/causality_flex.json
./target/release/bellows-train-t0 check-causality --backend wgpu --gpu-index 0 --out artifacts/causality_wgpu0.json
./target/release/bellows-train-t0 check-reference --gpu-index 0 --out artifacts/reference_check.json
./target/release/bellows-train-t0 check-overfit --backend wgpu --gpu-index 0 --steps 200
./target/release/bellows-train-t0 train --backend wgpu --gpu-index 0 --steps 1000 --eval-interval 100 --out-dir artifacts/baseline
./target/release/bellows-train-t0 verify-restart --backend wgpu --gpu-index 0 --out-dir artifacts/baseline
./target/release/bellows-train-t0 eval --checkpoint artifacts/baseline/checkpoints/best.ckpt --backend wgpu --gpu-index 0
./target/release/bellows-train-t0 sample --checkpoint artifacts/baseline/checkpoints/final.ckpt --backend wgpu --gpu-index 0
./target/release/bellows-train-t0 train --backend wgpu --gpu-index 0 --resume artifacts/baseline/checkpoints/step_0500.ckpt --steps 1000 --out-dir artifacts/resumed
```

---

## 7. What Failed or Remains Unknown

- **Strict end-to-end step-1 AdamW elementwise bound**: 2/134,144 elements (`blocks.0.mlp.fc1.weight[1935]` and `blocks.0.mlp.fc2.weight[12846]`) hit `1.09e-4` and `1.37e-4` (above `1.0e-4`) due to `O(1e-8)` near-zero gradient differences amplified by `lr/eps = 3e4` at step 1; both matched the exact FP64 analytical AdamW formula within `<= 1.37e-10` residual, isolated identical-grad AdamW passed at `3.73e-9`, and a 5-step trajectory stayed bounded (`max_loss_diff = 1.43e-6`, `global_w_rel_l2 = 9.39e-6`).
- **Per-phase GPU kernel timing & Metal command-buffer internals**: We measured synchronized end-to-end 50-step wall times and OS `ioreg` utilization (`~38-43%`), not per-kernel GPU timestamp breakdowns (forward vs backward vs AdamW vs sync wait) or Metal internal staging overhead.
- **Unexplored regimes**: Multi-die scaling, larger model/context sizes (`d_model >= 512`, `seq_len >= 512`), `burn/fusion`, native MSL (with CMMA gated off), and FP16/BF16 mixed precision were intentionally excluded from T0.
- **Control `BurnVega` vs T0 `optim` feature**: T0 enabled stock `burn/optim` (same locked `burn 0.22.1`) to use stock `burn::optim::AdamW`; stock Burn's `ModuleOptimizer` was bypassed for global norm clipping and explicit-device checkpoint loading.

---

## 8. Recommended Next Experiment

**Largest measured limitation**: The single Vega II die ran at only **`38-43%` device utilization** (`38.83 ms/step`, `26.4k targets/s`) while using just **`108 MB` of `32 GB` VRAM (`0.33%`)** because un-fused elementwise, LayerNorm, global-norm, and 70-tensor AdamW dispatches dominate step time on a small batch (`8 x 128`, width `128`).

**Recommended next experiment (T1)**: On the same single Vega II die (`DiscreteGpu(0)`), run a controlled A/B benchmark enabling **Burn `fusion`** and sweeping **microbatch size (`B in {8, 32, 64}`) and width (`d_model in {128, 256, 512}`)** while keeping the exact T0 Check 1-4 correctness gate and adding per-phase timers (forward, backward, global-norm/clip, AdamW) to determine whether Burn+WGSL can saturate >80% of one Vega II die before investing in a standalone `bellows-train` crate or native MSL/CMMA workarounds.
