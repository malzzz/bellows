//! Decoupled worker boundary (`WorkerClient` trait, std-only HTTP/Unix-socket client
//! for `bellows-llama`, and deterministic `MockWorker` for CPU scheduler tests).
//!
//! Per `docs/architecture.md`, `bellows-ctl` interacts with `bellows-llama` across
//! process/HTTP/Unix-socket boundaries rather than wrapping `llama_decode` in FFI.

use crate::envelope::{
    ENVELOPE_VERSION, EnvelopeError, ExpectedTarget, FLAG_FINISHED, FLAG_HAS_Y0, FLAG_HYBRID,
    FLAG_KV_UNIFIED, FLAG_NONE, FLAG_RECURRENT, LLAMA_STATE_SEQ_FLAGS_NONE, LayoutGeometry,
    RestorePolicy, Sha256Digest, StateEnvelope, StateEnvelopeHeader, StopReason, TransferReceipt,
    ZERO_DIGEST, compute_token_digest, digest_from_hex, digest_to_hex, sha256_bytes,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerHealth {
    pub ready: bool,
    pub slots_idle: u32,
    pub slots_processing: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerStepRequest {
    /// Evaluate the next prompt chunk into `slot_id`. If `sample_y0` is true, also sample `y0`.
    PrefillChunk {
        tokens: Vec<i32>,
        pos_start: i32,
        sample_y0: bool,
        rng_seed: u32,
        rng_step: u64,
        max_tokens: u32,
    },
    /// Feed `input_token` (e.g. `y0` or previous sampled token) at `pos` and sample the next token.
    DecodeToken {
        input_token: i32,
        pos: i32,
        rng_seed: u32,
        rng_step: u64,
        decoded_so_far: u32,
        max_tokens: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerStepOutcome {
    pub tokens_evaluated: usize,
    pub sampled_token: Option<i32>,
    pub finished: bool,
    pub stop_reason: StopReason,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveEnvelopeMeta {
    pub receipt: TransferReceipt,
    pub has_y0: bool,
    pub finished: bool,
    pub parent_envelope_sha256: Sha256Digest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerError {
    ValidationFailed(EnvelopeError),
    SlotEmpty(u32),
    SlotOutOfRange(u32),
    Transport(String),
    Protocol(String),
    FaultInjected(String),
}

impl fmt::Display for WorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ValidationFailed(e) => write!(f, "S1 validation failed: {e}"),
            Self::SlotEmpty(s) => write!(f, "slot {s} is empty"),
            Self::SlotOutOfRange(s) => write!(f, "slot {s} out of range"),
            Self::Transport(msg) => write!(f, "worker transport error: {msg}"),
            Self::Protocol(msg) => write!(f, "worker protocol error: {msg}"),
            Self::FaultInjected(msg) => write!(f, "worker fault injected: {msg}"),
        }
    }
}

impl std::error::Error for WorkerError {}

impl From<EnvelopeError> for WorkerError {
    fn from(value: EnvelopeError) -> Self {
        Self::ValidationFailed(value)
    }
}

/// Abstract worker interface decoupled across HTTP/Unix-socket boundaries.
pub trait WorkerClient {
    fn worker_id(&self) -> &str;
    fn expected_target(&self) -> &ExpectedTarget;
    fn health(&self) -> Result<WorkerHealth, WorkerError>;
    fn step_slot(
        &mut self,
        slot_id: u32,
        req: &WorkerStepRequest,
    ) -> Result<WorkerStepOutcome, WorkerError>;
    fn cancel_slot(&mut self, slot_id: u32) -> Result<(), WorkerError>;
    fn save_slot_envelope(
        &mut self,
        slot_id: u32,
        meta: &SaveEnvelopeMeta,
    ) -> Result<StateEnvelope, WorkerError>;
    fn restore_slot_envelope(
        &mut self,
        slot_id: u32,
        envelope: &StateEnvelope,
        policy: &RestorePolicy,
    ) -> Result<(), WorkerError>;
    fn erase_slot(&mut self, slot_id: u32) -> Result<(), WorkerError>;
}

// ---------------------------------------------------------------------------
// Deterministic MockWorker for CPU scheduler, S1 handoff, and fault tests
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MockFaults {
    pub corrupt_saved_payload: bool,
    pub fail_next_step: Option<String>,
    pub fail_next_save: Option<String>,
    pub force_eos_at_decoded_len: Option<u32>,
}

#[derive(Clone, Debug, Default)]
struct MockSlotState {
    tokens: Vec<i32>,
    kv_digest: Sha256Digest,
}

#[derive(Clone, Debug)]
pub struct MockWorker {
    id: String,
    target: ExpectedTarget,
    max_slots: u32,
    eos_token: i32,
    slots: HashMap<u32, MockSlotState>,
    pub cancelled_slots: Vec<u32>,
    pub erased_slots: Vec<u32>,
    pub prefill_calls: u64,
    pub decode_calls: u64,
    pub save_calls: u64,
    pub restore_calls: u64,
    pub faults: MockFaults,
}

impl MockWorker {
    pub fn new(id: impl Into<String>, target: ExpectedTarget, max_slots: u32) -> Self {
        Self {
            id: id.into(),
            target,
            max_slots,
            eos_token: 2,
            slots: HashMap::new(),
            cancelled_slots: Vec::new(),
            erased_slots: Vec::new(),
            prefill_calls: 0,
            decode_calls: 0,
            save_calls: 0,
            restore_calls: 0,
            faults: MockFaults::default(),
        }
    }

    pub fn slot_tokens(&self, slot_id: u32) -> Option<&[i32]> {
        self.slots.get(&slot_id).map(|s| s.tokens.as_slice())
    }

    /// Deterministic token generator depending strictly on materialized KV state + RNG alignment.
    fn deterministic_sample(&self, kv_digest: &Sha256Digest, rng_seed: u32, rng_step: u64) -> i32 {
        let mut buf = Vec::with_capacity(32 + 4 + 8 + 32);
        buf.extend_from_slice(&self.target.checkpoint_sha256);
        buf.extend_from_slice(kv_digest);
        buf.extend_from_slice(&rng_seed.to_le_bytes());
        buf.extend_from_slice(&rng_step.to_le_bytes());
        let h = sha256_bytes(&buf);
        let raw = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
        let vocab = self.target.n_vocab.max(1024) as u32;
        let tok = 10 + (raw % (vocab - 10));
        tok as i32
    }

    fn compute_slot_kv_digest(&self, tokens: &[i32]) -> Sha256Digest {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(b"mock-kv-v1");
        buf.extend_from_slice(&self.target.checkpoint_sha256);
        buf.extend_from_slice(&compute_token_digest(tokens));
        sha256_bytes(&buf)
    }

    fn encode_mock_kv_state(&self, slot: &MockSlotState) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 32 + slot.tokens.len() * 4);
        out.extend_from_slice(&0xaf143cd8u32.to_le_bytes());
        out.extend_from_slice(&slot.kv_digest);
        for &t in &slot.tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    fn check_slot_bounds(&self, slot_id: u32) -> Result<(), WorkerError> {
        if slot_id >= self.max_slots {
            return Err(WorkerError::SlotOutOfRange(slot_id));
        }
        Ok(())
    }
}

impl WorkerClient for MockWorker {
    fn worker_id(&self) -> &str {
        &self.id
    }

    fn expected_target(&self) -> &ExpectedTarget {
        &self.target
    }

    fn health(&self) -> Result<WorkerHealth, WorkerError> {
        let active = self.slots.len() as u32;
        Ok(WorkerHealth {
            ready: true,
            slots_idle: self.max_slots.saturating_sub(active),
            slots_processing: active,
        })
    }

    fn step_slot(
        &mut self,
        slot_id: u32,
        req: &WorkerStepRequest,
    ) -> Result<WorkerStepOutcome, WorkerError> {
        self.check_slot_bounds(slot_id)?;
        if let Some(msg) = self.faults.fail_next_step.take() {
            return Err(WorkerError::FaultInjected(msg));
        }

        match req {
            WorkerStepRequest::PrefillChunk {
                tokens,
                pos_start,
                sample_y0,
                rng_seed,
                rng_step,
                max_tokens,
            } => {
                self.prefill_calls += 1;
                let entry = self.slots.entry(slot_id).or_default();
                if *pos_start < 0 || (*pos_start as usize) != entry.tokens.len() {
                    return Err(WorkerError::Protocol(format!(
                        "slot {slot_id} prefill pos mismatch: expected {}, got {pos_start}",
                        entry.tokens.len()
                    )));
                }
                entry.tokens.extend_from_slice(tokens);
                let toks_snapshot = entry.tokens.clone();
                let kv_digest = self.compute_slot_kv_digest(&toks_snapshot);
                self.slots.get_mut(&slot_id).unwrap().kv_digest = kv_digest;

                if *sample_y0 {
                    if *max_tokens == 0 {
                        return Ok(WorkerStepOutcome {
                            tokens_evaluated: tokens.len(),
                            sampled_token: None,
                            finished: true,
                            stop_reason: StopReason::LimitToken,
                        });
                    }
                    let y0 = if self.faults.force_eos_at_decoded_len == Some(1) {
                        self.eos_token
                    } else {
                        self.deterministic_sample(&kv_digest, *rng_seed, *rng_step)
                    };
                    let hit_eos = y0 == self.eos_token;
                    let hit_limit = *max_tokens <= 1;
                    let (finished, stop_reason) = if hit_eos {
                        (true, StopReason::Eos)
                    } else if hit_limit {
                        (true, StopReason::LimitToken)
                    } else {
                        (false, StopReason::None)
                    };
                    Ok(WorkerStepOutcome {
                        tokens_evaluated: tokens.len(),
                        sampled_token: Some(y0),
                        finished,
                        stop_reason,
                    })
                } else {
                    Ok(WorkerStepOutcome {
                        tokens_evaluated: tokens.len(),
                        sampled_token: None,
                        finished: false,
                        stop_reason: StopReason::None,
                    })
                }
            }
            WorkerStepRequest::DecodeToken {
                input_token,
                pos,
                rng_seed,
                rng_step,
                decoded_so_far,
                max_tokens,
            } => {
                if *decoded_so_far >= *max_tokens {
                    return Ok(WorkerStepOutcome {
                        tokens_evaluated: 0,
                        sampled_token: None,
                        finished: true,
                        stop_reason: StopReason::LimitToken,
                    });
                }
                self.decode_calls += 1;
                let entry = self
                    .slots
                    .get_mut(&slot_id)
                    .ok_or(WorkerError::SlotEmpty(slot_id))?;
                if *pos < 0 || (*pos as usize) != entry.tokens.len() {
                    return Err(WorkerError::Protocol(format!(
                        "slot {slot_id} decode pos mismatch: expected {}, got {pos}",
                        entry.tokens.len()
                    )));
                }
                entry.tokens.push(*input_token);
                let toks_snapshot = entry.tokens.clone();
                let kv_digest = self.compute_slot_kv_digest(&toks_snapshot);
                self.slots.get_mut(&slot_id).unwrap().kv_digest = kv_digest;

                let next_count = decoded_so_far + 1;
                let next_tok = if self.faults.force_eos_at_decoded_len == Some(next_count) {
                    self.eos_token
                } else {
                    self.deterministic_sample(&kv_digest, *rng_seed, *rng_step)
                };
                let hit_eos = next_tok == self.eos_token;
                let hit_limit = next_count >= *max_tokens;
                let (finished, stop_reason) = if hit_eos {
                    (true, StopReason::Eos)
                } else if hit_limit {
                    (true, StopReason::LimitToken)
                } else {
                    (false, StopReason::None)
                };
                Ok(WorkerStepOutcome {
                    tokens_evaluated: 1,
                    sampled_token: Some(next_tok),
                    finished,
                    stop_reason,
                })
            }
        }
    }

    fn cancel_slot(&mut self, slot_id: u32) -> Result<(), WorkerError> {
        self.check_slot_bounds(slot_id)?;
        self.cancelled_slots.push(slot_id);
        Ok(())
    }

    fn save_slot_envelope(
        &mut self,
        slot_id: u32,
        meta: &SaveEnvelopeMeta,
    ) -> Result<StateEnvelope, WorkerError> {
        self.check_slot_bounds(slot_id)?;
        if let Some(msg) = self.faults.fail_next_save.take() {
            return Err(WorkerError::FaultInjected(msg));
        }
        self.save_calls += 1;
        let slot = self
            .slots
            .get(&slot_id)
            .ok_or(WorkerError::SlotEmpty(slot_id))?;

        let mut flags = FLAG_NONE;
        if meta.has_y0 {
            flags |= FLAG_HAS_Y0;
        }
        if meta.finished {
            flags |= FLAG_FINISHED;
        }
        if self.target.is_recurrent {
            flags |= FLAG_RECURRENT;
        }
        if self.target.is_hybrid {
            flags |= FLAG_HYBRID;
        }
        if self.target.kv_unified {
            flags |= FLAG_KV_UNIFIED;
        }

        let mut geom = self.target.geometry.clone();
        geom.n_state_cells = slot.tokens.len() as u32;
        geom.state_flags = LLAMA_STATE_SEQ_FLAGS_NONE;

        let mut env = StateEnvelope {
            header: StateEnvelopeHeader {
                version: ENVELOPE_VERSION,
                flags,
                checkpoint_sha256: self.target.checkpoint_sha256,
                tokenizer_sha256: self.target.tokenizer_sha256,
                prompt_token_digest: ZERO_DIGEST,
                all_tokens_digest: ZERO_DIGEST,
                parent_envelope_sha256: meta.parent_envelope_sha256,
                geometry: geom,
                receipt: meta.receipt.clone(),
                payload_sha256: ZERO_DIGEST,
            },
            tokens: slot.tokens.clone(),
            target_state: self.encode_mock_kv_state(slot),
            draft_state: Vec::new(),
            spec_state: Vec::new(),
            rng_state: Vec::new(),
        };
        env.finalize()?;
        if self.faults.corrupt_saved_payload && !env.target_state.is_empty() {
            env.target_state[0] ^= 0xff;
            // Intentionally leave payload_sha256 stale to test fail-closed validation.
        }
        Ok(env)
    }

    fn restore_slot_envelope(
        &mut self,
        slot_id: u32,
        envelope: &StateEnvelope,
        policy: &RestorePolicy,
    ) -> Result<(), WorkerError> {
        self.check_slot_bounds(slot_id)?;
        // Fail-closed: validate BEFORE mutating slot state.
        envelope.validate(&self.target, policy)?;
        let expected_payload_sha = {
            let mut copy = envelope.clone();
            copy.finalize()?;
            copy.header.payload_sha256
        };
        if expected_payload_sha != envelope.header.payload_sha256 {
            return Err(WorkerError::ValidationFailed(
                EnvelopeError::PayloadChecksumMismatch,
            ));
        }

        self.restore_calls += 1;
        let kv_digest = self.compute_slot_kv_digest(&envelope.tokens);
        self.slots.insert(
            slot_id,
            MockSlotState {
                tokens: envelope.tokens.clone(),
                kv_digest,
            },
        );
        Ok(())
    }

    fn erase_slot(&mut self, slot_id: u32) -> Result<(), WorkerError> {
        self.check_slot_bounds(slot_id)?;
        self.erased_slots.push(slot_id);
        self.slots.remove(&slot_id);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Std-only HTTP/1.1 TCP / Unix-socket worker adapter for bellows-llama
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerEndpoint {
    Tcp(String),
    #[cfg(unix)]
    Unix(PathBuf),
}

impl WorkerEndpoint {
    /// Parse `"unix:///path/to.sock"` or `"tcp://127.0.0.1:8080"` or `"http://127.0.0.1:8080"` or `"127.0.0.1:8080"`.
    pub fn parse(raw: &str) -> Result<Self, WorkerError> {
        #[cfg(unix)]
        if let Some(path) = raw.strip_prefix("unix://") {
            if path.is_empty() || path.bytes().any(|b| b < 0x20 || b == 0x7f) {
                return Err(WorkerError::Protocol(
                    "invalid unix socket path".to_string(),
                ));
            }
            return Ok(Self::Unix(PathBuf::from(path)));
        }
        let host_port = if let Some(rest) = raw.strip_prefix("http://") {
            rest
        } else if let Some(rest) = raw.strip_prefix("tcp://") {
            rest
        } else if raw.contains("://") {
            return Err(WorkerError::Protocol(format!(
                "unsupported worker endpoint scheme: {raw}"
            )));
        } else {
            raw
        };
        let host_port = host_port.trim_end_matches('/');
        if host_port.is_empty()
            || host_port.contains('/')
            || host_port.bytes().any(|b| b <= 0x20 || b >= 0x7f)
        {
            return Err(WorkerError::Protocol(format!(
                "invalid TCP endpoint: {raw}"
            )));
        }
        Ok(Self::Tcp(host_port.to_string()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletionPrompt {
    Tokens(Vec<i32>),
    Text(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompletionSampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u32>,
    pub repeat_penalty: f32,
}

impl Default for CompletionSampling {
    fn default() -> Self {
        Self::greedy()
    }
}

impl CompletionSampling {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            repeat_penalty: 1.0,
        }
    }

    pub fn seeded_dist(seed: u32, temperature: f32, top_k: i32, top_p: f32) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            seed: Some(seed),
            repeat_penalty: 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompletionRequest {
    pub prompt: CompletionPrompt,
    pub id_slot: Option<u32>,
    pub n_predict: i32,
    pub cache_prompt: bool,
    pub return_tokens: bool,
    pub return_progress: bool,
    pub ignore_eos: bool,
    pub stop: Vec<String>,
    pub sampling: CompletionSampling,
    pub sse_ping_interval: Option<i32>,
    pub s1_rng_step: Option<u64>,
}

impl CompletionRequest {
    pub fn from_tokens(tokens: Vec<i32>, n_predict: i32) -> Self {
        Self {
            prompt: CompletionPrompt::Tokens(tokens),
            id_slot: None,
            n_predict,
            cache_prompt: true,
            return_tokens: true,
            return_progress: false,
            ignore_eos: false,
            stop: Vec::new(),
            sampling: CompletionSampling::greedy(),
            sse_ping_interval: None,
            s1_rng_step: None,
        }
    }

    pub fn from_text(prompt: impl Into<String>, n_predict: i32) -> Self {
        Self {
            prompt: CompletionPrompt::Text(prompt.into()),
            id_slot: None,
            n_predict,
            cache_prompt: true,
            return_tokens: true,
            return_progress: false,
            ignore_eos: false,
            stop: Vec::new(),
            sampling: CompletionSampling::greedy(),
            sse_ping_interval: None,
            s1_rng_step: None,
        }
    }

    fn to_json_body(&self) -> serde_json::Value {
        let prompt_val = match &self.prompt {
            CompletionPrompt::Tokens(toks) => serde_json::json!(toks),
            CompletionPrompt::Text(text) => serde_json::Value::String(text.clone()),
        };
        let mut obj = serde_json::json!({
            "prompt": prompt_val,
            "stream": true,
            "n_predict": self.n_predict,
            "cache_prompt": self.cache_prompt,
            "return_tokens": self.return_tokens,
            "return_progress": self.return_progress,
            "ignore_eos": self.ignore_eos,
            "temperature": self.sampling.temperature,
            "top_k": self.sampling.top_k,
            "top_p": self.sampling.top_p,
            "min_p": self.sampling.min_p,
            "repeat_penalty": self.sampling.repeat_penalty,
        });
        if let Some(slot) = self.id_slot {
            obj["id_slot"] = serde_json::json!(slot);
        }
        if let Some(seed) = self.sampling.seed {
            obj["seed"] = serde_json::json!(seed);
        }
        if !self.stop.is_empty() {
            obj["stop"] = serde_json::json!(self.stop);
        }
        if let Some(ping) = self.sse_ping_interval {
            obj["sse_ping_interval"] = serde_json::json!(ping);
        }
        if let Some(step) = self.s1_rng_step
            && step > 0
        {
            obj["s1_rng_step"] = serde_json::json!(step);
        }
        obj
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsePromptProgress {
    pub total: u32,
    pub cache: u32,
    pub processed: u32,
    pub time_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SseTokenChunk {
    pub id_slot: i32,
    pub content: String,
    pub tokens: Vec<i32>,
    pub tokens_predicted: u32,
    pub tokens_evaluated: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SseFinalChunk {
    pub id_slot: i32,
    pub content: String,
    pub tokens: Vec<i32>,
    pub tokens_predicted: u32,
    pub tokens_evaluated: u32,
    pub tokens_cached: u32,
    pub stop_reason: StopReason,
    pub truncated: bool,
    pub stopping_word: String,
    pub prompt_n: Option<u32>,
    pub cache_n: Option<u32>,
    pub predicted_n: Option<u32>,
    pub prompt_ms: Option<f64>,
    pub predicted_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SseCompletionEvent {
    Ping,
    PromptProgress(SsePromptProgress),
    Token(SseTokenChunk),
    Final(SseFinalChunk),
    Error { message: String, error_type: String },
    Cancelled,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CollectedCompletion {
    pub content: String,
    pub tokens: Vec<i32>,
    pub final_chunk: Option<SseFinalChunk>,
    pub cancelled: bool,
    pub progress_events: Vec<SsePromptProgress>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSlotStatus {
    pub id: u32,
    pub is_processing: bool,
    pub n_ctx: u32,
    pub id_task: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteS1SlotResponse {
    pub id_slot: i32,
    pub envelope_id: String,
    pub envelope_sha256: String,
    pub prompt_token_digest: String,
    pub n_tokens: usize,
    pub n_bytes: usize,
    pub flags: u32,
    pub has_draft: bool,
    pub has_spec: bool,
    pub target_state_bytes: usize,
    pub draft_state_bytes: usize,
    pub spec_state_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrefillHandoffResult {
    pub envelope: StateEnvelope,
    pub raw_bytes: Vec<u8>,
    pub y0: Option<i32>,
    pub y0_text: String,
    pub finished: bool,
    pub stop_reason: StopReason,
    pub prefill_final: SseFinalChunk,
}

enum TransportStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

enum CancelSocket {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl CancelSocket {
    fn shutdown_both(&self) {
        match self {
            Self::Tcp(s) => {
                let _ = s.shutdown(Shutdown::Both);
            }
            #[cfg(unix)]
            Self::Unix(s) => {
                let _ = s.shutdown(Shutdown::Both);
            }
        }
    }
}

impl TransportStream {
    fn connect(endpoint: &WorkerEndpoint, timeout: Duration) -> Result<Self, WorkerError> {
        match endpoint {
            WorkerEndpoint::Tcp(addr) => {
                let stream = TcpStream::connect(addr)
                    .map_err(|e| WorkerError::Transport(format!("tcp connect {addr}: {e}")))?;
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                Ok(Self::Tcp(stream))
            }
            #[cfg(unix)]
            WorkerEndpoint::Unix(sock_path) => {
                let stream = UnixStream::connect(sock_path).map_err(|e| {
                    WorkerError::Transport(format!("unix connect {}: {e}", sock_path.display()))
                })?;
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                Ok(Self::Unix(stream))
            }
        }
    }

    fn try_clone_cancel(&self) -> io::Result<CancelSocket> {
        match self {
            Self::Tcp(s) => Ok(CancelSocket::Tcp(s.try_clone()?)),
            #[cfg(unix)]
            Self::Unix(s) => Ok(CancelSocket::Unix(s.try_clone()?)),
        }
    }
}

impl Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
        }
    }
}

struct StreamCancelState {
    cancelled: AtomicBool,
    socket: Mutex<Option<CancelSocket>>,
}

/// Thread-safe handle that aborts an in-flight `/completion` SSE stream immediately
/// by shutting down the underlying TCP/Unix socket, triggering `llama-server` slot cancellation.
#[derive(Clone)]
pub struct StreamCancelHandle {
    state: Arc<StreamCancelState>,
}

impl fmt::Debug for StreamCancelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamCancelHandle")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

impl StreamCancelHandle {
    fn new(socket: CancelSocket) -> Self {
        Self {
            state: Arc::new(StreamCancelState {
                cancelled: AtomicBool::new(false),
                socket: Mutex::new(Some(socket)),
            }),
        }
    }

    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.state.socket.lock()
            && let Some(sock) = guard.take()
        {
            sock.shutdown_both();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::SeqCst)
    }

    fn detach(&self) {
        if let Ok(mut guard) = self.state.socket.lock() {
            guard.take();
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveStreamEntry {
    stream_id: u64,
    handle: StreamCancelHandle,
}

struct ActiveStreamGuard {
    slot_id: u32,
    stream_id: u64,
    registry: Arc<Mutex<HashMap<u32, Vec<ActiveStreamEntry>>>>,
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.registry.lock()
            && let Some(entries) = map.get_mut(&self.slot_id)
        {
            entries.retain(|e| e.stream_id != self.stream_id);
            if entries.is_empty() {
                map.remove(&self.slot_id);
            }
        }
    }
}

enum HttpBodyReader<R: BufRead> {
    Chunked {
        reader: R,
        chunk_remaining: usize,
        eof: bool,
    },
    FixedLength {
        reader: R,
        remaining: usize,
    },
    UntilEof {
        reader: R,
    },
}

impl<R: BufRead> Read for HttpBodyReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        match self {
            Self::UntilEof { reader } => reader.read(buf),
            Self::FixedLength { reader, remaining } => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let max_take = buf.len().min(*remaining);
                let n = reader.read(&mut buf[..max_take])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated HTTP fixed-length body",
                    ));
                }
                *remaining -= n;
                Ok(n)
            }
            Self::Chunked {
                reader,
                chunk_remaining,
                eof,
            } => {
                if *eof {
                    return Ok(0);
                }
                while *chunk_remaining == 0 {
                    let mut sz_line = String::new();
                    let n = reader.read_line(&mut sz_line)?;
                    if n == 0 || !sz_line.ends_with('\n') {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated HTTP chunk size line",
                        ));
                    }
                    let sz_hex = sz_line.split(';').next().unwrap_or("").trim();
                    let chunk_len = usize::from_str_radix(sz_hex, 16).map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("bad HTTP chunk length: {sz_line:?}"),
                        )
                    })?;
                    if chunk_len == 0 {
                        // Consume optional HTTP trailer headers through the terminating blank line.
                        loop {
                            let mut trailer = String::new();
                            let tn = reader.read_line(&mut trailer)?;
                            if tn == 0 {
                                return Err(io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    "truncated HTTP chunk trailer",
                                ));
                            }
                            if trailer == "\r\n" || trailer == "\n" {
                                break;
                            }
                        }
                        *eof = true;
                        return Ok(0);
                    }
                    *chunk_remaining = chunk_len;
                }

                let take = buf.len().min(*chunk_remaining);
                let n = reader.read(&mut buf[..take])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated HTTP chunk payload",
                    ));
                }
                *chunk_remaining -= n;
                if *chunk_remaining == 0 {
                    let mut crlf = [0u8; 2];
                    reader.read_exact(&mut crlf)?;
                    if &crlf != b"\r\n" {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "malformed HTTP chunk terminator",
                        ));
                    }
                }
                Ok(n)
            }
        }
    }
}

/// Live incremental SSE reader for `llama-server` `POST /completion` (`stream: true`).
pub struct LiveCompletionStream {
    reader: BufReader<HttpBodyReader<BufReader<TransportStream>>>,
    cancel_handle: StreamCancelHandle,
    saw_final: bool,
    finished: bool,
    _slot_guard: Option<ActiveStreamGuard>,
}

impl fmt::Debug for LiveCompletionStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveCompletionStream")
            .field("saw_final", &self.saw_final)
            .field("finished", &self.finished)
            .field("cancelled", &self.cancel_handle.is_cancelled())
            .finish()
    }
}

impl Drop for LiveCompletionStream {
    fn drop(&mut self) {
        self.cancel_handle.detach();
    }
}

impl LiveCompletionStream {
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.cancel_handle.clone()
    }

    pub fn cancel(&self) {
        self.cancel_handle.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_handle.is_cancelled()
    }

    /// Read the next SSE event from the live `/completion` stream.
    /// Returns `Ok(None)` cleanly once the stream finishes (`stop: true` + EOF, `[DONE]`,
    /// or after `SseCompletionEvent::Cancelled` has been reported).
    pub fn next_event(&mut self) -> Result<Option<SseCompletionEvent>, WorkerError> {
        if self.finished {
            return Ok(None);
        }
        if self.cancel_handle.is_cancelled() {
            self.finished = true;
            return Ok(Some(SseCompletionEvent::Cancelled));
        }

        let mut data_lines: Vec<String> = Vec::new();
        let mut saw_comment = false;
        let mut line = String::new();

        loop {
            line.clear();
            let read_res = self.reader.read_line(&mut line);
            match read_res {
                Ok(0) => {
                    if self.cancel_handle.is_cancelled() {
                        self.finished = true;
                        return Ok(Some(SseCompletionEvent::Cancelled));
                    }
                    if !data_lines.is_empty() {
                        let payload = data_lines.join("\n");
                        return self.parse_sse_payload(&payload);
                    }
                    self.finished = true;
                    if self.saw_final {
                        return Ok(None);
                    }
                    return Err(WorkerError::Transport(
                        "unexpected EOF before SSE stop event".to_string(),
                    ));
                }
                Ok(_) => {
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        if !data_lines.is_empty() {
                            let payload = data_lines.join("\n");
                            return self.parse_sse_payload(&payload);
                        }
                        if saw_comment {
                            return Ok(Some(SseCompletionEvent::Ping));
                        }
                        continue;
                    }
                    if trimmed.starts_with(':') {
                        saw_comment = true;
                        continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix("data:") {
                        let value = rest.strip_prefix(' ').unwrap_or(rest);
                        data_lines.push(value.to_string());
                    }
                    // Ignore standard SSE metadata fields (`event:`, `id:`, `retry:`).
                }
                Err(err) => {
                    if self.cancel_handle.is_cancelled() {
                        self.finished = true;
                        return Ok(Some(SseCompletionEvent::Cancelled));
                    }
                    self.finished = true;
                    return Err(WorkerError::Transport(format!("SSE stream read: {err}")));
                }
            }
        }
    }

    fn parse_sse_payload(
        &mut self,
        payload: &str,
    ) -> Result<Option<SseCompletionEvent>, WorkerError> {
        let trimmed = payload.trim();
        if trimmed == "[DONE]" {
            self.finished = true;
            return Ok(None);
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| WorkerError::Protocol(format!("invalid SSE JSON {trimmed:?}: {e}")))?;
        if let Some(err_obj) = val.get("error") {
            self.finished = true;
            let message = err_obj
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("server SSE error")
                .to_string();
            let error_type = err_obj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("server_error")
                .to_string();
            return Ok(Some(SseCompletionEvent::Error {
                message,
                error_type,
            }));
        }

        let stop = val.get("stop").and_then(|v| v.as_bool()).unwrap_or(false);
        if stop {
            self.saw_final = true;
            return Ok(Some(SseCompletionEvent::Final(parse_sse_final_chunk(&val))));
        }

        let tokens = parse_i32_array(val.get("tokens"));
        let content = val
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(prog) = val.get("prompt_progress")
            && tokens.is_empty()
            && content.is_empty()
        {
            return Ok(Some(SseCompletionEvent::PromptProgress(
                SsePromptProgress {
                    total: prog.get("total").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    cache: prog.get("cache").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    processed: prog.get("processed").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    time_ms: prog.get("time_ms").and_then(|v| v.as_u64()).unwrap_or(0),
                },
            )));
        }

        Ok(Some(SseCompletionEvent::Token(SseTokenChunk {
            id_slot: val.get("id_slot").and_then(|v| v.as_i64()).unwrap_or(-1) as i32,
            content,
            tokens,
            tokens_predicted: val
                .get("tokens_predicted")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32,
            tokens_evaluated: val
                .get("tokens_evaluated")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32,
        })))
    }

    /// Consume the stream to completion (or cancellation), aggregating all emitted tokens and text.
    pub fn collect_all(&mut self) -> Result<CollectedCompletion, WorkerError> {
        let mut out = CollectedCompletion {
            content: String::new(),
            tokens: Vec::new(),
            final_chunk: None,
            cancelled: false,
            progress_events: Vec::new(),
        };
        while let Some(ev) = self.next_event()? {
            match ev {
                SseCompletionEvent::Ping => {}
                SseCompletionEvent::PromptProgress(p) => out.progress_events.push(p),
                SseCompletionEvent::Token(t) => {
                    out.content.push_str(&t.content);
                    out.tokens.extend_from_slice(&t.tokens);
                }
                SseCompletionEvent::Final(f) => {
                    if !f.content.is_empty() {
                        out.content.push_str(&f.content);
                    }
                    if !f.tokens.is_empty() {
                        out.tokens.extend_from_slice(&f.tokens);
                    }
                    out.final_chunk = Some(f);
                }
                SseCompletionEvent::Error {
                    message,
                    error_type,
                } => {
                    return Err(WorkerError::Protocol(format!(
                        "SSE error ({error_type}): {message}"
                    )));
                }
                SseCompletionEvent::Cancelled => {
                    out.cancelled = true;
                    break;
                }
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct HttpWorkerClient {
    id: String,
    endpoint: WorkerEndpoint,
    timeout: Duration,
    target: ExpectedTarget,
    sampling: CompletionSampling,
    slot_tokens: HashMap<u32, Vec<i32>>,
    active_streams: Arc<Mutex<HashMap<u32, Vec<ActiveStreamEntry>>>>,
    next_stream_id: Arc<AtomicU64>,
}

impl HttpWorkerClient {
    pub fn new(
        id: impl Into<String>,
        endpoint: WorkerEndpoint,
        target: ExpectedTarget,
        timeout: Duration,
    ) -> Self {
        Self {
            id: id.into(),
            endpoint,
            timeout,
            target,
            sampling: CompletionSampling::greedy(),
            slot_tokens: HashMap::new(),
            active_streams: Arc::new(Mutex::new(HashMap::new())),
            next_stream_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Connect to a live `llama-server` `/props` endpoint and construct an `HttpWorkerClient`
    /// populated with its authoritative `s1_target` identity.
    pub fn discover(
        id: impl Into<String>,
        endpoint: WorkerEndpoint,
        timeout: Duration,
    ) -> Result<Self, WorkerError> {
        let id_str = id.into();
        let (status, body) = Self::http_request(&endpoint, timeout, "GET", "/props", None)?;
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "GET /props returned HTTP {status}: {body}"
            )));
        }
        let val: serde_json::Value = serde_json::from_str(&body)
            .map_err(|e| WorkerError::Protocol(format!("invalid /props JSON: {e}")))?;
        let s1 = val
            .get("s1_target")
            .ok_or_else(|| WorkerError::Protocol("missing s1_target in /props".to_string()))?;
        let target = parse_s1_target_json(s1)?;
        Ok(Self::new(id_str, endpoint, target, timeout))
    }

    pub fn with_sampling(mut self, sampling: CompletionSampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn sampling(&self) -> &CompletionSampling {
        &self.sampling
    }

    pub fn endpoint(&self) -> &WorkerEndpoint {
        &self.endpoint
    }

    pub fn worker_id(&self) -> &str {
        &self.id
    }

    pub fn expected_target(&self) -> &ExpectedTarget {
        &self.target
    }

    pub fn slot_tokens(&self, slot_id: u32) -> Option<&[i32]> {
        self.slot_tokens.get(&slot_id).map(Vec::as_slice)
    }

    pub fn check_health(&self) -> Result<WorkerHealth, WorkerError> {
        let (status, body) =
            Self::http_request(&self.endpoint, self.timeout, "GET", "/health", None)?;
        if status == 503 {
            return Ok(WorkerHealth {
                ready: false,
                slots_idle: 0,
                slots_processing: 0,
            });
        }
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "GET /health returned HTTP {status}: {body}"
            )));
        }
        let val: serde_json::Value = serde_json::from_str(&body)
            .map_err(|e| WorkerError::Protocol(format!("invalid /health JSON: {e}")))?;
        let ok = val
            .get("status")
            .and_then(|v| v.as_str())
            .map(|s| s == "ok")
            .unwrap_or(true);
        Ok(WorkerHealth {
            ready: ok,
            slots_idle: val.get("slots_idle").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            slots_processing: val
                .get("slots_processing")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32,
        })
    }

    /// Tokenize text via `POST /tokenize`.
    pub fn tokenize(
        &self,
        content: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<i32>, WorkerError> {
        let payload = serde_json::json!({
            "content": content,
            "add_special": add_special,
            "parse_special": parse_special,
        });
        let (status, body) = Self::http_request(
            &self.endpoint,
            self.timeout,
            "POST",
            "/tokenize",
            Some(&payload.to_string()),
        )?;
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "POST /tokenize returned HTTP {status}: {body}"
            )));
        }
        let val: serde_json::Value = serde_json::from_str(&body)
            .map_err(|e| WorkerError::Protocol(format!("invalid /tokenize JSON: {e}")))?;
        let arr = val
            .get("tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| WorkerError::Protocol("missing tokens in /tokenize".to_string()))?;
        let mut toks = Vec::with_capacity(arr.len());
        for item in arr {
            let id = item.as_i64().ok_or_else(|| {
                WorkerError::Protocol("non-integer token in /tokenize".to_string())
            })?;
            toks.push(id as i32);
        }
        Ok(toks)
    }

    /// Query live per-slot state via `GET /slots`.
    pub fn slots_status(&self) -> Result<Vec<RemoteSlotStatus>, WorkerError> {
        let (status, body) =
            Self::http_request(&self.endpoint, self.timeout, "GET", "/slots", None)?;
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "GET /slots returned HTTP {status}: {body}"
            )));
        }
        let val: serde_json::Value = serde_json::from_str(&body)
            .map_err(|e| WorkerError::Protocol(format!("invalid /slots JSON: {e}")))?;
        let arr = val
            .as_array()
            .ok_or_else(|| WorkerError::Protocol("/slots response is not an array".to_string()))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let id = item
                .get("id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| WorkerError::Protocol("missing slot.id in /slots".to_string()))?
                as u32;
            let is_processing = item
                .get("is_processing")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let n_ctx = item.get("n_ctx").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let id_task = item.get("id_task").and_then(|v| v.as_i64());
            out.push(RemoteSlotStatus {
                id,
                is_processing,
                n_ctx,
                id_task,
            });
        }
        Ok(out)
    }

    /// Poll `GET /slots` until `slot_id` reports `is_processing == false` (or `timeout` expires).
    pub fn wait_slot_idle(
        &self,
        slot_id: u32,
        timeout: Duration,
    ) -> Result<RemoteSlotStatus, WorkerError> {
        let deadline = Instant::now() + timeout;
        loop {
            let slots = self.slots_status()?;
            let status = slots
                .into_iter()
                .find(|s| s.id == slot_id)
                .ok_or(WorkerError::SlotOutOfRange(slot_id))?;
            if !status.is_processing {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Err(WorkerError::Transport(format!(
                    "timed out waiting for slot {slot_id} to become idle"
                )));
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Open a live streaming `POST /completion` (`stream: true`) SSE connection over TCP or Unix socket.
    /// When `req.id_slot` is set, registers a `StreamCancelHandle` so `cancel_active_slot(slot_id)`
    /// or `WorkerClient::cancel_slot(slot_id)` aborts the live stream immediately from any thread.
    pub fn start_completion_stream(
        &self,
        req: &CompletionRequest,
    ) -> Result<LiveCompletionStream, WorkerError> {
        let body_str = req.to_json_body().to_string();
        let body_bytes = body_str.as_bytes();
        let host = match &self.endpoint {
            WorkerEndpoint::Tcp(addr) => addr.as_str(),
            #[cfg(unix)]
            WorkerEndpoint::Unix(_) => "localhost",
        };
        let header = format!(
            "POST /completion HTTP/1.1\r\nHost: {host}\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );

        let mut stream = TransportStream::connect(&self.endpoint, self.timeout)?;
        let cancel_sock = stream
            .try_clone_cancel()
            .map_err(|e| WorkerError::Transport(format!("clone socket for cancel handle: {e}")))?;
        let cancel_handle = StreamCancelHandle::new(cancel_sock);

        let slot_guard = req.id_slot.map(|slot_id| {
            let stream_id = self.next_stream_id.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut map) = self.active_streams.lock() {
                map.entry(slot_id).or_default().push(ActiveStreamEntry {
                    stream_id,
                    handle: cancel_handle.clone(),
                });
            }
            ActiveStreamGuard {
                slot_id,
                stream_id,
                registry: Arc::clone(&self.active_streams),
            }
        });

        stream
            .write_all(header.as_bytes())
            .and_then(|_| stream.write_all(body_bytes))
            .and_then(|_| stream.flush())
            .map_err(|e| {
                let cancelled = cancel_handle.is_cancelled();
                cancel_handle.detach();
                if cancelled {
                    WorkerError::Transport(
                        "completion stream cancelled before request completed".to_string(),
                    )
                } else {
                    WorkerError::Transport(format!("write /completion request: {e}"))
                }
            })?;

        let (status, _headers, body_reader) = read_http_head(stream).map_err(|err| {
            let cancelled = cancel_handle.is_cancelled();
            cancel_handle.detach();
            if cancelled {
                WorkerError::Transport(
                    "completion stream cancelled before response headers".to_string(),
                )
            } else {
                err
            }
        })?;
        if status != 200 {
            let mut err_buf = Vec::new();
            let mut br = body_reader;
            let _ = br.read_to_end(&mut err_buf);
            let err_text = String::from_utf8_lossy(&err_buf);
            cancel_handle.detach();
            return Err(WorkerError::Protocol(format!(
                "POST /completion returned HTTP {status}: {err_text}"
            )));
        }

        Ok(LiveCompletionStream {
            reader: BufReader::new(body_reader),
            cancel_handle,
            saw_final: false,
            finished: false,
            _slot_guard: slot_guard,
        })
    }

    pub fn cancel_handle_for_slot(&self, slot_id: u32) -> Option<StreamCancelHandle> {
        self.active_streams.lock().ok().and_then(|m| {
            m.get(&slot_id)
                .and_then(|v| v.last().map(|e| e.handle.clone()))
        })
    }

    /// Abort any active SSE stream(s) pinned to `slot_id` (returns `true` if at least one live stream was signalled).
    pub fn cancel_active_slot(&self, slot_id: u32) -> bool {
        let handles: Vec<StreamCancelHandle> = self
            .active_streams
            .lock()
            .ok()
            .and_then(|m| {
                m.get(&slot_id)
                    .map(|v| v.iter().map(|e| e.handle.clone()).collect())
            })
            .unwrap_or_default();
        if handles.is_empty() {
            return false;
        }
        for h in handles {
            h.cancel();
        }
        true
    }

    /// Invoke `POST /slots/{slot_id}?action=save` with `format=bellows_s1` (`target=ram|file`).
    pub fn save_slot_s1(
        &self,
        slot_id: u32,
        to_ram: bool,
        name_or_id: &str,
        meta: &SaveEnvelopeMeta,
    ) -> Result<RemoteS1SlotResponse, WorkerError> {
        let mut payload = build_s1_save_json(if to_ram { "ram" } else { "file" }, meta);
        if to_ram {
            payload["envelope_id"] = serde_json::Value::String(name_or_id.to_string());
        } else {
            payload["filename"] = serde_json::Value::String(name_or_id.to_string());
        }
        let path = format!("/slots/{slot_id}?action=save");
        let (status, body) = Self::http_request(
            &self.endpoint,
            self.timeout,
            "POST",
            &path,
            Some(&payload.to_string()),
        )?;
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "POST {path} returned HTTP {status}: {body}"
            )));
        }
        parse_s1_slot_response(&body, true)
    }

    /// Capture a slot's S1 state envelope directly as raw `BLLWST01` bytes over HTTP/Unix socket
    /// (`target=bytes`, zero disk I/O), and verify its integrity fail-closed in Rust.
    pub fn save_slot_envelope_bytes(
        &self,
        slot_id: u32,
        meta: &SaveEnvelopeMeta,
    ) -> Result<(StateEnvelope, Vec<u8>), WorkerError> {
        let payload = build_s1_save_json("bytes", meta).to_string();
        let path = format!("/slots/{slot_id}?action=save");
        let resp = Self::http_request_raw(
            &self.endpoint,
            self.timeout,
            "POST",
            &path,
            Some("application/json"),
            payload.as_bytes(),
        )?;
        if resp.status != 200 {
            let body_txt = String::from_utf8_lossy(&resp.body);
            return Err(WorkerError::Protocol(format!(
                "POST {path} (target=bytes) returned HTTP {}: {body_txt}",
                resp.status
            )));
        }
        let env = StateEnvelope::from_bytes(&resp.body)?;
        Ok((env, resp.body))
    }

    /// Invoke `POST /slots/{slot_id}?action=restore` with `format=bellows_s1` (`target=ram|file`).
    pub fn restore_slot_s1(
        &self,
        slot_id: u32,
        from_ram: bool,
        name_or_id: &str,
        policy: &RestorePolicy,
    ) -> Result<RemoteS1SlotResponse, WorkerError> {
        let mut payload = serde_json::json!({
            "format": "bellows_s1",
            "target": if from_ram { "ram" } else { "file" },
            "require_same_backend": policy.require_same_backend,
            "require_same_tp_width": policy.require_same_tp_width,
            "allow_compact": policy.allow_compact,
            "allow_partial_only": policy.allow_partial_only,
            "allow_drop_draft": policy.allow_drop_draft,
            "allow_finished": policy.allow_finished,
        });
        if from_ram {
            payload["envelope_id"] = serde_json::Value::String(name_or_id.to_string());
        } else {
            payload["filename"] = serde_json::Value::String(name_or_id.to_string());
        }
        if let Some(pd) = &policy.expected_prompt_digest {
            payload["expected_prompt_digest"] = serde_json::Value::String(digest_to_hex(pd));
        }
        if let Some(seed) = policy.expected_rng_seed {
            payload["expected_rng_seed"] = serde_json::Value::Number(seed.into());
        }
        if let Some(sc) = &policy.expected_sampler_config {
            payload["expected_sampler_config"] = serde_json::Value::String(digest_to_hex(sc));
        }
        let path = format!("/slots/{slot_id}?action=restore");
        let (status, body) = Self::http_request(
            &self.endpoint,
            self.timeout,
            "POST",
            &path,
            Some(&payload.to_string()),
        )?;
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "POST {path} returned HTTP {status}: {body}"
            )));
        }
        parse_s1_slot_response(&body, false)
    }

    /// Fail-closed pre-validated binary S1 restore over HTTP/Unix socket (`application/octet-stream`).
    pub fn restore_slot_envelope_bytes(
        &self,
        slot_id: u32,
        raw_bytes: &[u8],
        policy: &RestorePolicy,
    ) -> Result<RemoteS1SlotResponse, WorkerError> {
        let env = StateEnvelope::from_bytes(raw_bytes)?;
        env.validate(&self.target, policy)?;
        self.restore_slot_envelope_bytes_unchecked(slot_id, raw_bytes, policy)
    }

    /// Send raw binary S1 bytes directly to `POST /slots/{slot_id}?action=restore&format=bellows_s1`
    /// without client-side pre-validation (useful for verifying server-side fail-closed rejection).
    pub fn restore_slot_envelope_bytes_unchecked(
        &self,
        slot_id: u32,
        raw_bytes: &[u8],
        policy: &RestorePolicy,
    ) -> Result<RemoteS1SlotResponse, WorkerError> {
        let mut path = format!(
            "/slots/{slot_id}?action=restore&format=bellows_s1&require_same_backend={}&require_same_tp_width={}&allow_compact={}&allow_partial_only={}&allow_drop_draft={}&allow_finished={}",
            u8::from(policy.require_same_backend),
            u8::from(policy.require_same_tp_width),
            u8::from(policy.allow_compact),
            u8::from(policy.allow_partial_only),
            u8::from(policy.allow_drop_draft),
            u8::from(policy.allow_finished),
        );
        if let Some(pd) = &policy.expected_prompt_digest {
            path.push_str("&expected_prompt_digest=");
            path.push_str(&digest_to_hex(pd));
        }
        if let Some(seed) = policy.expected_rng_seed {
            path.push_str(&format!("&expected_rng_seed={seed}"));
        }
        if let Some(sc) = &policy.expected_sampler_config {
            path.push_str("&expected_sampler_config=");
            path.push_str(&digest_to_hex(sc));
        }

        let resp = Self::http_request_raw(
            &self.endpoint,
            self.timeout,
            "POST",
            &path,
            Some("application/octet-stream"),
            raw_bytes,
        )?;
        let body_txt = String::from_utf8(resp.body)
            .map_err(|e| WorkerError::Protocol(format!("non-UTF8 restore response: {e}")))?;
        if resp.status != 200 {
            return Err(WorkerError::Protocol(format!(
                "POST {path} returned HTTP {}: {body_txt}",
                resp.status
            )));
        }
        parse_s1_slot_response(&body_txt, false)
    }

    pub fn erase_slot_s1(&self, slot_id: u32) -> Result<(), WorkerError> {
        let path = format!("/slots/{slot_id}?action=erase");
        let payload = serde_json::json!({ "format": "bellows_s1" }).to_string();
        let (status, body) =
            Self::http_request(&self.endpoint, self.timeout, "POST", &path, Some(&payload))?;
        if status != 200 {
            return Err(WorkerError::Protocol(format!(
                "POST {path} returned HTTP {status}: {body}"
            )));
        }
        Ok(())
    }

    /// Infire-style PD prefill primitive (leading into S2 static 2x TP2 handoff):
    /// evaluates `prompt_tokens` into `slot_id`, captures first token `y0` (when `max_tokens > 0`),
    /// exports a verified `BLLWST01` S1 envelope into local host RAM, and optionally frees `slot_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_to_s1_envelope(
        &mut self,
        slot_id: u32,
        session_id: u64,
        branch_id: u64,
        prompt_tokens: &[i32],
        sampling: &CompletionSampling,
        sampler_config_sha256: Sha256Digest,
        max_tokens: u32,
        erase_source_slot: bool,
    ) -> Result<PrefillHandoffResult, WorkerError> {
        if prompt_tokens.is_empty() {
            return Err(WorkerError::Protocol(
                "prefill_to_s1_envelope requires non-empty prompt_tokens".to_string(),
            ));
        }

        let req = CompletionRequest {
            prompt: CompletionPrompt::Tokens(prompt_tokens.to_vec()),
            id_slot: Some(slot_id),
            n_predict: if max_tokens == 0 { 0 } else { 1 },
            cache_prompt: true,
            return_tokens: true,
            return_progress: false,
            ignore_eos: false,
            stop: Vec::new(),
            sampling: sampling.clone(),
            sse_ping_interval: None,
            s1_rng_step: None,
        };
        let mut stream = self.start_completion_stream(&req)?;
        let collected = stream.collect_all()?;
        if collected.cancelled {
            return Err(WorkerError::Transport(
                "prefill SSE stream was cancelled".to_string(),
            ));
        }
        let prefill_final = collected.final_chunk.ok_or_else(|| {
            WorkerError::Protocol("prefill SSE stream ended without final chunk".to_string())
        })?;

        let (y0, y0_text, finished, stop_reason) = if max_tokens == 0 {
            (None, String::new(), true, StopReason::LimitToken)
        } else {
            let tok = collected.tokens.first().copied().ok_or_else(|| {
                WorkerError::Protocol(
                    "prefill SSE stream produced no y0 token with n_predict=1".to_string(),
                )
            })?;
            let (fin, sr) = match prefill_final.stop_reason {
                StopReason::Eos => (true, StopReason::Eos),
                StopReason::Word => (true, StopReason::Word),
                StopReason::LimitContext => (true, StopReason::LimitContext),
                _ if max_tokens <= 1 => (true, StopReason::LimitToken),
                _ => (false, StopReason::None),
            };
            (Some(tok), collected.content, fin, sr)
        };

        let track_seeded_rng = sampling.temperature > 0.0 && sampling.seed.is_some();
        let meta = SaveEnvelopeMeta {
            receipt: TransferReceipt {
                session_id,
                branch_id,
                n_prompt_tokens: prompt_tokens.len() as u32,
                n_decoded_tokens: u32::from(y0.is_some()),
                pos_next: prompt_tokens.len() as i32,
                y0: y0.unwrap_or(-1),
                stop_reason: if finished {
                    stop_reason
                } else {
                    StopReason::None
                },
                rng_seed: if track_seeded_rng {
                    sampling.seed.unwrap_or(0)
                } else {
                    0
                },
                rng_step: if track_seeded_rng {
                    u64::from(y0.is_some())
                } else {
                    0
                },
                sampler_config_sha256,
            },
            has_y0: y0.is_some(),
            finished,
            parent_envelope_sha256: ZERO_DIGEST,
        };

        let (envelope, raw_bytes) = self.save_slot_envelope_bytes(slot_id, &meta)?;
        let expected_prompt_digest = compute_token_digest(prompt_tokens);
        if envelope.header.prompt_token_digest != expected_prompt_digest {
            return Err(WorkerError::Protocol(
                "captured S1 envelope prompt_token_digest does not match prefill prompt"
                    .to_string(),
            ));
        }
        if erase_source_slot {
            self.erase_slot_s1(slot_id)?;
            self.slot_tokens.remove(&slot_id);
        } else {
            self.slot_tokens.insert(slot_id, envelope.tokens.clone());
        }

        Ok(PrefillHandoffResult {
            envelope,
            raw_bytes,
            y0,
            y0_text,
            finished,
            stop_reason,
            prefill_final,
        })
    }

    /// Infire-style PD decode primitive: restores a verified S1 envelope onto `slot_id`
    /// and starts a continuous live SSE `/completion` stream continuing from `[tokens..., y0]`
    /// with zero prompt re-prefill and RNG step alignment.
    pub fn decode_from_s1_envelope(
        &mut self,
        slot_id: u32,
        envelope: &StateEnvelope,
        raw_bytes: &[u8],
        policy: &RestorePolicy,
        remaining_max_tokens: u32,
        sampling: &CompletionSampling,
    ) -> Result<LiveCompletionStream, WorkerError> {
        let parsed = StateEnvelope::from_bytes(raw_bytes)?;
        if parsed.header.payload_sha256 != envelope.header.payload_sha256
            || parsed.header.all_tokens_digest != envelope.header.all_tokens_digest
            || parsed.has_y0() != envelope.has_y0()
            || parsed.header.receipt.y0 != envelope.header.receipt.y0
        {
            return Err(WorkerError::Protocol(
                "decode_from_s1_envelope: raw_bytes does not match supplied StateEnvelope"
                    .to_string(),
            ));
        }
        parsed.validate(&self.target, policy)?;
        self.restore_slot_envelope_bytes_unchecked(slot_id, raw_bytes, policy)?;
        self.slot_tokens.insert(slot_id, parsed.tokens.clone());

        let y0 = parsed.has_y0().then_some(parsed.header.receipt.y0);
        let mut prompt = parsed.tokens;
        if let Some(tok) = y0 {
            prompt.push(tok);
        }
        let req = CompletionRequest {
            prompt: CompletionPrompt::Tokens(prompt),
            id_slot: Some(slot_id),
            n_predict: remaining_max_tokens as i32,
            cache_prompt: true,
            return_tokens: true,
            return_progress: false,
            ignore_eos: false,
            stop: Vec::new(),
            sampling: sampling.clone(),
            sse_ping_interval: None,
            s1_rng_step: None,
        };
        self.start_completion_stream(&req)
    }

    fn http_request(
        endpoint: &WorkerEndpoint,
        timeout: Duration,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> Result<(u16, String), WorkerError> {
        let (ct, bytes) = match body {
            Some(s) => (Some("application/json"), s.as_bytes()),
            None => (None, &[][..]),
        };
        let resp = Self::http_request_raw(endpoint, timeout, method, path, ct, bytes)?;
        let body = String::from_utf8(resp.body)
            .map_err(|e| WorkerError::Protocol(format!("non-UTF8 HTTP body: {e}")))?;
        Ok((resp.status, body))
    }

    fn http_request_raw(
        endpoint: &WorkerEndpoint,
        timeout: Duration,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body_bytes: &[u8],
    ) -> Result<RawHttpResponse, WorkerError> {
        let host = match endpoint {
            WorkerEndpoint::Tcp(addr) => addr.as_str(),
            #[cfg(unix)]
            WorkerEndpoint::Unix(_) => "localhost",
        };
        let req = if let Some(ct) = content_type {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body_bytes.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n")
        };

        let mut stream = TransportStream::connect(endpoint, timeout)?;
        stream
            .write_all(req.as_bytes())
            .and_then(|_| stream.write_all(body_bytes))
            .and_then(|_| stream.flush())
            .map_err(|e| WorkerError::Transport(format!("write {method} {path}: {e}")))?;

        let (status, headers, mut body_reader) = read_http_head(stream)?;
        let mut body = Vec::new();
        body_reader
            .read_to_end(&mut body)
            .map_err(|e| WorkerError::Transport(format!("read body {method} {path}: {e}")))?;
        Ok(RawHttpResponse {
            status,
            headers,
            body,
        })
    }
}

impl WorkerClient for HttpWorkerClient {
    fn worker_id(&self) -> &str {
        &self.id
    }

    fn expected_target(&self) -> &ExpectedTarget {
        &self.target
    }

    fn health(&self) -> Result<WorkerHealth, WorkerError> {
        self.check_health()
    }

    fn step_slot(
        &mut self,
        slot_id: u32,
        req: &WorkerStepRequest,
    ) -> Result<WorkerStepOutcome, WorkerError> {
        match req {
            WorkerStepRequest::PrefillChunk {
                tokens,
                pos_start,
                sample_y0,
                rng_seed,
                rng_step,
                max_tokens,
            } => {
                let existing = self.slot_tokens.entry(slot_id).or_default();
                if *pos_start < 0 || (*pos_start as usize) != existing.len() {
                    return Err(WorkerError::Protocol(format!(
                        "slot {slot_id} prefill pos mismatch: expected {}, got {pos_start}",
                        existing.len()
                    )));
                }
                let mut full_prompt = Vec::with_capacity(existing.len() + tokens.len());
                full_prompt.extend_from_slice(existing);
                full_prompt.extend_from_slice(tokens);

                let mut sampling = self.sampling.clone();
                if sampling.temperature > 0.0 || sampling.seed.is_none() {
                    sampling.seed = Some(*rng_seed);
                }
                let want_y0 = *sample_y0 && *max_tokens > 0;
                let align_step = if want_y0 && sampling.temperature > 0.0 && *rng_step > 0 {
                    Some(*rng_step)
                } else {
                    None
                };
                let cmpl = CompletionRequest {
                    prompt: CompletionPrompt::Tokens(full_prompt.clone()),
                    id_slot: Some(slot_id),
                    n_predict: if want_y0 { 1 } else { 0 },
                    cache_prompt: true,
                    return_tokens: true,
                    return_progress: false,
                    ignore_eos: false,
                    stop: Vec::new(),
                    sampling,
                    sse_ping_interval: None,
                    s1_rng_step: align_step,
                };
                let mut stream = self.start_completion_stream(&cmpl)?;
                let collected = stream.collect_all()?;
                if collected.cancelled {
                    return Ok(WorkerStepOutcome {
                        tokens_evaluated: 0,
                        sampled_token: None,
                        finished: true,
                        stop_reason: StopReason::Cancelled,
                    });
                }
                let final_chunk = collected.final_chunk.ok_or_else(|| {
                    WorkerError::Protocol(
                        "prefill SSE stream ended without final stop chunk".to_string(),
                    )
                })?;

                self.slot_tokens.insert(slot_id, full_prompt);

                if !want_y0 {
                    if *sample_y0 && *max_tokens == 0 {
                        return Ok(WorkerStepOutcome {
                            tokens_evaluated: tokens.len(),
                            sampled_token: None,
                            finished: true,
                            stop_reason: StopReason::LimitToken,
                        });
                    }
                    return Ok(WorkerStepOutcome {
                        tokens_evaluated: tokens.len(),
                        sampled_token: None,
                        finished: false,
                        stop_reason: StopReason::None,
                    });
                }

                let y0 = collected.tokens.first().copied().ok_or_else(|| {
                    WorkerError::Protocol(
                        "prefill SSE stream returned no token for sample_y0=true".to_string(),
                    )
                })?;
                let (finished, stop_reason) = match final_chunk.stop_reason {
                    StopReason::Eos => (true, StopReason::Eos),
                    StopReason::Word => (true, StopReason::Word),
                    StopReason::LimitContext => (true, StopReason::LimitContext),
                    _ if *max_tokens <= 1 => (true, StopReason::LimitToken),
                    _ => (false, StopReason::None),
                };
                Ok(WorkerStepOutcome {
                    tokens_evaluated: tokens.len(),
                    sampled_token: Some(y0),
                    finished,
                    stop_reason,
                })
            }
            WorkerStepRequest::DecodeToken {
                input_token,
                pos,
                rng_seed,
                rng_step,
                decoded_so_far,
                max_tokens,
            } => {
                if *decoded_so_far >= *max_tokens {
                    return Ok(WorkerStepOutcome {
                        tokens_evaluated: 0,
                        sampled_token: None,
                        finished: true,
                        stop_reason: StopReason::LimitToken,
                    });
                }
                let existing = self
                    .slot_tokens
                    .get(&slot_id)
                    .ok_or(WorkerError::SlotEmpty(slot_id))?;
                if *pos < 0 || (*pos as usize) != existing.len() {
                    return Err(WorkerError::Protocol(format!(
                        "slot {slot_id} decode pos mismatch: expected {}, got {pos}",
                        existing.len()
                    )));
                }
                let mut full_prompt = Vec::with_capacity(existing.len() + 1);
                full_prompt.extend_from_slice(existing);
                full_prompt.push(*input_token);

                let mut sampling = self.sampling.clone();
                if sampling.temperature > 0.0 || sampling.seed.is_none() {
                    sampling.seed = Some(*rng_seed);
                }
                let align_step = if sampling.temperature > 0.0 && *rng_step > 0 {
                    Some(*rng_step)
                } else {
                    None
                };
                let cmpl = CompletionRequest {
                    prompt: CompletionPrompt::Tokens(full_prompt.clone()),
                    id_slot: Some(slot_id),
                    n_predict: 1,
                    cache_prompt: true,
                    return_tokens: true,
                    return_progress: false,
                    ignore_eos: false,
                    stop: Vec::new(),
                    sampling,
                    sse_ping_interval: None,
                    s1_rng_step: align_step,
                };
                let mut stream = self.start_completion_stream(&cmpl)?;
                let collected = stream.collect_all()?;
                if collected.cancelled {
                    return Ok(WorkerStepOutcome {
                        tokens_evaluated: 0,
                        sampled_token: None,
                        finished: true,
                        stop_reason: StopReason::Cancelled,
                    });
                }
                let final_chunk = collected.final_chunk.ok_or_else(|| {
                    WorkerError::Protocol(
                        "decode SSE stream ended without final stop chunk".to_string(),
                    )
                })?;

                self.slot_tokens.insert(slot_id, full_prompt);

                let next_tok = collected.tokens.first().copied().ok_or_else(|| {
                    WorkerError::Protocol("decode SSE stream returned no sampled token".to_string())
                })?;
                let next_count = decoded_so_far + 1;
                let (finished, stop_reason) = match final_chunk.stop_reason {
                    StopReason::Eos => (true, StopReason::Eos),
                    StopReason::Word => (true, StopReason::Word),
                    StopReason::LimitContext => (true, StopReason::LimitContext),
                    _ if next_count >= *max_tokens => (true, StopReason::LimitToken),
                    _ => (false, StopReason::None),
                };
                Ok(WorkerStepOutcome {
                    tokens_evaluated: 1,
                    sampled_token: Some(next_tok),
                    finished,
                    stop_reason,
                })
            }
        }
    }

    fn cancel_slot(&mut self, slot_id: u32) -> Result<(), WorkerError> {
        if self.cancel_active_slot(slot_id) {
            let wait = self.timeout.min(Duration::from_secs(5));
            let _ = self.wait_slot_idle(slot_id, wait);
        }
        Ok(())
    }

    fn save_slot_envelope(
        &mut self,
        slot_id: u32,
        meta: &SaveEnvelopeMeta,
    ) -> Result<StateEnvelope, WorkerError> {
        let (env, _) = self.save_slot_envelope_bytes(slot_id, meta)?;
        Ok(env)
    }

    fn restore_slot_envelope(
        &mut self,
        slot_id: u32,
        envelope: &StateEnvelope,
        policy: &RestorePolicy,
    ) -> Result<(), WorkerError> {
        envelope.validate(&self.target, policy)?;
        let raw = envelope.to_bytes_validated()?;
        self.restore_slot_envelope_bytes_unchecked(slot_id, &raw, policy)?;
        self.slot_tokens.insert(slot_id, envelope.tokens.clone());
        Ok(())
    }

    fn erase_slot(&mut self, slot_id: u32) -> Result<(), WorkerError> {
        let _ = self.cancel_slot(slot_id);
        self.erase_slot_s1(slot_id)?;
        self.slot_tokens.remove(&slot_id);
        Ok(())
    }
}

struct RawHttpResponse {
    status: u16,
    #[allow(dead_code)]
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

type HttpHeadResult = (
    u16,
    HashMap<String, String>,
    HttpBodyReader<BufReader<TransportStream>>,
);

fn read_http_head(stream: TransportStream) -> Result<HttpHeadResult, WorkerError> {
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| WorkerError::Transport(format!("read status line: {e}")))?;
    if n == 0 {
        return Err(WorkerError::Transport(
            "connection closed before HTTP status line".to_string(),
        ));
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| WorkerError::Protocol(format!("malformed HTTP status: {status_line:?}")))?;

    let mut headers = HashMap::new();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| WorkerError::Transport(format!("read header: {e}")))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().ok();
            } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
            headers.insert(key, val);
        }
    }

    let body_reader = if chunked {
        HttpBodyReader::Chunked {
            reader,
            chunk_remaining: 0,
            eof: false,
        }
    } else if let Some(remaining) = content_length {
        HttpBodyReader::FixedLength { reader, remaining }
    } else {
        HttpBodyReader::UntilEof { reader }
    };
    Ok((status, headers, body_reader))
}

fn build_s1_save_json(target: &str, meta: &SaveEnvelopeMeta) -> serde_json::Value {
    serde_json::json!({
        "format": "bellows_s1",
        "target": target,
        "session_id": meta.receipt.session_id,
        "branch_id": meta.receipt.branch_id,
        "parent_envelope_sha256": digest_to_hex(&meta.parent_envelope_sha256),
        "n_prompt_tokens": meta.receipt.n_prompt_tokens,
        "has_y0": meta.has_y0,
        "y0": meta.receipt.y0,
        "finished": meta.finished,
        "stop_reason": meta.receipt.stop_reason as u32,
        "rng_seed": meta.receipt.rng_seed,
        "rng_step": meta.receipt.rng_step,
        "sampler_config_sha256": digest_to_hex(&meta.receipt.sampler_config_sha256),
    })
}

fn parse_i32_array(val: Option<&serde_json::Value>) -> Vec<i32> {
    val.and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_sse_final_chunk(val: &serde_json::Value) -> SseFinalChunk {
    let truncated = val
        .get("truncated")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stop_type = val.get("stop_type").and_then(|v| v.as_str()).unwrap_or("");
    let stop_reason = match stop_type {
        "eos" => StopReason::Eos,
        "word" => StopReason::Word,
        "limit" => {
            if truncated {
                StopReason::LimitContext
            } else {
                StopReason::LimitToken
            }
        }
        _ => StopReason::None,
    };
    let timings = val.get("timings");
    SseFinalChunk {
        id_slot: val.get("id_slot").and_then(|v| v.as_i64()).unwrap_or(-1) as i32,
        content: val
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        tokens: parse_i32_array(val.get("tokens")),
        tokens_predicted: val
            .get("tokens_predicted")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        tokens_evaluated: val
            .get("tokens_evaluated")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        tokens_cached: val
            .get("tokens_cached")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        stop_reason,
        truncated,
        stopping_word: val
            .get("stopping_word")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        prompt_n: timings
            .and_then(|t| t.get("prompt_n"))
            .and_then(|v| v.as_u64())
            .map(|n| n as u32),
        cache_n: timings
            .and_then(|t| t.get("cache_n"))
            .and_then(|v| v.as_u64())
            .map(|n| n as u32),
        predicted_n: timings
            .and_then(|t| t.get("predicted_n"))
            .and_then(|v| v.as_u64())
            .map(|n| n as u32),
        prompt_ms: timings
            .and_then(|t| t.get("prompt_ms"))
            .and_then(|v| v.as_f64()),
        predicted_ms: timings
            .and_then(|t| t.get("predicted_ms"))
            .and_then(|v| v.as_f64()),
    }
}

fn parse_s1_target_json(v: &serde_json::Value) -> Result<ExpectedTarget, WorkerError> {
    let get_str = |k: &str| -> Result<String, WorkerError> {
        v.get(k)
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| WorkerError::Protocol(format!("missing s1_target.{k}")))
    };
    let get_u32 = |k: &str| -> Result<u32, WorkerError> {
        v.get(k)
            .and_then(|x| x.as_u64())
            .map(|n| n as u32)
            .ok_or_else(|| WorkerError::Protocol(format!("missing s1_target.{k}")))
    };
    let get_i32 = |k: &str| -> Result<i32, WorkerError> {
        v.get(k)
            .and_then(|x| x.as_i64())
            .map(|n| n as i32)
            .ok_or_else(|| WorkerError::Protocol(format!("missing s1_target.{k}")))
    };
    let get_bool = |k: &str| -> Result<bool, WorkerError> {
        v.get(k)
            .and_then(|x| x.as_bool())
            .ok_or_else(|| WorkerError::Protocol(format!("missing s1_target.{k}")))
    };

    Ok(ExpectedTarget {
        checkpoint_sha256: digest_from_hex(&get_str("checkpoint_sha256")?)?,
        tokenizer_sha256: digest_from_hex(&get_str("tokenizer_sha256")?)?,
        geometry: LayoutGeometry {
            arch: get_str("arch")?,
            backend_kind: get_str("backend_kind")?,
            n_layer: get_u32("n_layer")?,
            n_embd: get_u32("n_embd")?,
            n_head: get_u32("n_head")?,
            n_head_kv: get_u32("n_head_kv")?,
            n_embd_k_gqa: get_u32("n_embd_k_gqa")?,
            n_embd_v_gqa: get_u32("n_embd_v_gqa")?,
            n_ctx_train: get_u32("n_ctx_train")?,
            n_ctx_slot: get_u32("n_ctx_slot")?,
            type_k: get_i32("type_k")?,
            type_v: get_i32("type_v")?,
            n_swa: get_u32("n_swa")?,
            n_rs_seq: get_u32("n_rs_seq")?,
            n_state_cells: 0,
            source_tp_width: get_u32("source_tp_width")?,
            state_flags: LLAMA_STATE_SEQ_FLAGS_NONE,
        },
        is_recurrent: get_bool("is_recurrent")?,
        is_hybrid: get_bool("is_hybrid")?,
        kv_unified: get_bool("kv_unified")?,
        has_draft: get_bool("has_draft")?,
        n_vocab: get_i32("n_vocab")?,
    })
}

fn parse_s1_slot_response(body: &str, is_save: bool) -> Result<RemoteS1SlotResponse, WorkerError> {
    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| WorkerError::Protocol(format!("invalid slot response JSON: {e}")))?;
    let s1 = val
        .get("s1")
        .ok_or_else(|| WorkerError::Protocol("missing s1 metadata in slot response".to_string()))?;
    let id_slot =
        val.get("id_slot")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| WorkerError::Protocol("missing id_slot".to_string()))? as i32;
    let envelope_id = s1
        .get("envelope_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| WorkerError::Protocol("missing s1.envelope_id".to_string()))?
        .to_string();
    let envelope_sha256 = s1
        .get("envelope_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| WorkerError::Protocol("missing s1.envelope_sha256".to_string()))?
        .to_string();
    let prompt_token_digest = s1
        .get("prompt_token_digest")
        .and_then(|v| v.as_str())
        .ok_or_else(|| WorkerError::Protocol("missing s1.prompt_token_digest".to_string()))?
        .to_string();
    let n_tokens = val
        .get(if is_save { "n_saved" } else { "n_restored" })
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let n_bytes = val
        .get(if is_save { "n_written" } else { "n_read" })
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    Ok(RemoteS1SlotResponse {
        id_slot,
        envelope_id,
        envelope_sha256,
        prompt_token_digest,
        n_tokens,
        n_bytes,
        flags: s1.get("flags").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        has_draft: s1
            .get("has_draft")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        has_spec: s1
            .get("has_spec")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        target_state_bytes: s1
            .get("target_state_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        draft_state_bytes: s1
            .get("draft_state_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        spec_state_bytes: s1
            .get("spec_state_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
    })
}
