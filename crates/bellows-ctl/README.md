# bellows-ctl

Worker-level serving control-plane core (`L5`) and versioned, self-describing inference
state envelope codec (`S1`, `"BLLWST01"` v1) for `bellows`.

`bellows-ctl` keeps `bellows-llama` strictly decoupled across process/HTTP/Unix-socket
boundaries (per [docs/architecture.md](../../docs/architecture.md)) and depends only on
`bellows-hw`, `serde`, `serde_json`, and `sha2` (zero Burn/GPU SDK dependencies).

## S1: Self-Describing Inference State Envelope (`BLLWST01`, v1)

Shared canonical little-endian binary wire format implemented identically in:

- C++: `bellows-llama/tools/server/server-state-envelope.h` (opt-in `"format": "bellows_s1"`
  on `/slots/:id?action=save|restore` over file, bounded host RAM, or raw binary
  `target="bytes"` / `application/octet-stream`, backed by `llama_state_seq_get_data_ext` /
  `llama_state_seq_set_data_ext`, `ctx_dft`, and speculator `spec_state`; reversible via
  `TOSH_S1_DISABLE=1`, RAM budget via `TOSH_S1_RAM_MAX_MIB`, hybrid rollback layout match
  via `TOSH_N_RS_SEQ`).
- Rust: `crates/bellows-ctl/src/envelope.rs` (`StateEnvelope`, `TransferReceipt`,
  `RestorePolicy`, `HostEnvelopeStore`).

Fail-closed validation checks magic, version, known flag bits, strict bounds, trailing
bytes, `payload_sha256`, `prompt_token_digest`, `all_tokens_digest`, `checkpoint_sha256`,
`tokenizer_sha256`, full KV/model layout geometry (including `n_rs_seq` on hybrid/recurrent
models), memory family (`recurrent`/`hybrid`), slot context bounds, same-backend
restoration policy, compact/partial state rejection, draft presence (`allow_drop_draft`),
and `TransferReceipt` invariants (`y0`, `finished`, `rng_seed`, `rng_step`).

## L5: Worker Scheduler and Control-Plane Core

- `channels.rs`: Infire-inspired dual `AdmissionChannel` (bounded, immediate `QueueFull`
  backpressure) and priority-ordered `ControlChannel` (`Shutdown > ThermalPowerStop >
  Cancel > Suspend > Handoff > ThermalResume > Resume > Normal`) so cancellations,
  handoffs, and thermal/power stops never block behind saturated admission.
- `lease.rs`: Atomic RAII `CapacityLease` drop guards across slots, KV pages, and
  MacPro7,1 AppleSMC power/thermal budgets (`bellows_hw::evaluate_safety` hard stops at
  `1120 W` / `82 C` / `2.25 GiB` free VRAM plus soft admission ceilings and cooldown
  hysteresis).
- `session.rs`: Explicit host-owned continuation/session state (`prompt_token_digest`,
  `decoded_tokens`, pending `y0`, `pos_next`, `rng_seed`, `rng_step`, branch lineage,
  and RAII lease ownership).
- `counters.rs`: Serializable `BatcherCounters`-style diagnostics.
- `worker.rs`: Decoupled `WorkerClient` trait, std-only TCP/Unix-socket `HttpWorkerClient`
  targeting `llama-server` `/props`, `/health`, `/tokenize`, `/slots`, streaming SSE
  `/completion` with cross-thread mid-generation socket cancellation (`StreamCancelHandle`),
  raw binary S1 transfer (`save_slot_envelope_bytes` / `restore_slot_envelope_bytes`), and
  S2-ready Infire PD handoff primitives (`prefill_to_s1_envelope` / `decode_from_s1_envelope`),
  plus deterministic `MockWorker` with fault injection.
- `scheduler.rs`: Multi-worker `WorkerScheduler<W>` orchestrating control-first draining,
  interactive-first admission, suspend-to-RAM, lossless resume, branching/replay,
  fail-closed cross-worker handoffs, and AppleSMC thermal-stop auto-suspend.

## Usage & Verification

```sh
cargo test -p bellows-ctl --locked --offline
cargo run -p bellows-ctl --locked --offline -- hw-status
cargo run -p bellows-ctl --locked --offline -- inspect-envelope path/to/state.bllw
cargo run -p bellows-ctl --locked --offline -- worker-probe unix:///tmp/llama.sock
```

Live MacPro7,1 Metal hardware tests (run strictly sequentially via `tools/bellows-gpu-run`
with `MTL_DEBUG_LAYER=1`):

```sh
python3 tools/bellows-gpu-run run --profile llama --dies 3 -- \
  cargo test -p bellows-ctl --test live_metal_s1 --locked --offline \
  gpu_live_sse_cancel_suspend_resume_and_pd_handoff_unix_socket -- --ignored --nocapture --test-threads=1

python3 tools/bellows-gpu-run run --profile llama --dies 3 -- \
  cargo test -p bellows-ctl --test live_metal_s1 --locked --offline \
  gpu_live_speculative_dspark_s1_metal -- --ignored --nocapture --test-threads=1

python3 tools/bellows-gpu-run run --profile llama --dies 2,3 -- \
  cargo test -p bellows-ctl --test live_metal_s1 --locked --offline \
  gpu_live_nemochonk_mtp_tp2_s1_metal -- --ignored --nocapture --test-threads=1
```
