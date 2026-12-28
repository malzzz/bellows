//! Explicit host-owned session and continuation state machine.
//!
//! All session metadata, prompt token digests, decoded token traces, `TransferReceipt`
//! fields (`y0`, `finished`, `rng_seed`, `rng_step`), and RAII `CapacityLease` ownership
//! live explicitly on the host so workers stay stateless across suspend, resume, branch,
//! and handoff boundaries.

use crate::envelope::{
    Sha256Digest, StopReason, TransferReceipt, ZERO_DIGEST, compute_token_digest,
};
use crate::lease::CapacityLease;
use serde::{Deserialize, Serialize};

pub type SessionId = u64;
pub type BranchId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RequestClass {
    Interactive,
    Background,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdmissionRequest {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub class: RequestClass,
    pub prompt_tokens: Vec<i32>,
    pub max_tokens: u32,
    pub rng_seed: u32,
    pub sampler_config_sha256: Sha256Digest,
    pub estimated_power_watts: f64,
    pub preferred_worker: Option<String>,
}

impl AdmissionRequest {
    pub fn prompt_token_digest(&self) -> Sha256Digest {
        compute_token_digest(&self.prompt_tokens)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionPhase {
    Queued,
    Prefilling {
        worker_id: String,
        slot_id: u32,
    },
    Decoding {
        worker_id: String,
        slot_id: u32,
    },
    Suspended {
        envelope_id: String,
        envelope_sha256: Sha256Digest,
    },
    Completed {
        stop_reason: StopReason,
    },
    Cancelled {
        reason: String,
    },
    Failed {
        error: String,
    },
}

/// Host-owned continuation state for a single inference session.
#[derive(Debug)]
pub struct SessionRecord {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub class: RequestClass,
    pub phase: SessionPhase,
    pub prompt_tokens: Vec<i32>,
    pub prompt_token_digest: Sha256Digest,
    pub prompt_processed: usize,
    pub decoded_tokens: Vec<i32>,
    /// Next sampled token `y0` not yet evaluated into KV (Infire prefill->decode / suspend receipt).
    pub pending_y0: Option<i32>,
    pub pos_next: i32,
    pub max_tokens: u32,
    pub rng_seed: u32,
    pub rng_step: u64,
    pub sampler_config_sha256: Sha256Digest,
    pub estimated_power_watts: f64,
    pub parent_envelope_sha256: Sha256Digest,
    pub lease: Option<CapacityLease>,
}

impl SessionRecord {
    pub fn from_request(req: AdmissionRequest) -> Self {
        let prompt_token_digest = req.prompt_token_digest();
        Self {
            session_id: req.session_id,
            branch_id: req.branch_id,
            class: req.class,
            phase: SessionPhase::Queued,
            prompt_tokens: req.prompt_tokens,
            prompt_token_digest,
            prompt_processed: 0,
            decoded_tokens: Vec::new(),
            pending_y0: None,
            pos_next: 0,
            max_tokens: req.max_tokens,
            rng_seed: req.rng_seed,
            rng_step: 0,
            sampler_config_sha256: req.sampler_config_sha256,
            estimated_power_watts: req.estimated_power_watts,
            parent_envelope_sha256: ZERO_DIGEST,
            lease: None,
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(
            self.phase,
            SessionPhase::Prefilling { .. } | SessionPhase::Decoding { .. }
        )
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self.phase,
            SessionPhase::Completed { .. }
                | SessionPhase::Cancelled { .. }
                | SessionPhase::Failed { .. }
        )
    }

    pub fn active_location(&self) -> Option<(&str, u32)> {
        match &self.phase {
            SessionPhase::Prefilling { worker_id, slot_id }
            | SessionPhase::Decoding { worker_id, slot_id } => Some((worker_id.as_str(), *slot_id)),
            _ => None,
        }
    }

    /// Exact tokens currently materialized inside the worker's KV/recurrent state.
    pub fn materialized_tokens(&self) -> Vec<i32> {
        let mut toks = Vec::with_capacity(self.pos_next.max(0) as usize);
        let p_end = self.prompt_processed.min(self.prompt_tokens.len());
        toks.extend_from_slice(&self.prompt_tokens[..p_end]);
        let decoded_in_kv = if self.pending_y0.is_some() {
            self.decoded_tokens.len().saturating_sub(1)
        } else {
            self.decoded_tokens.len()
        };
        toks.extend_from_slice(&self.decoded_tokens[..decoded_in_kv]);
        toks
    }

    /// Canonical SHA-256 digest of the prompt prefix materialized in KV so far.
    pub fn materialized_prompt_digest(&self) -> Sha256Digest {
        let p_end = self.prompt_processed.min(self.prompt_tokens.len());
        compute_token_digest(&self.prompt_tokens[..p_end])
    }

    pub fn build_receipt(&self, finished: bool, stop_reason: StopReason) -> TransferReceipt {
        let materialized_len = self.materialized_tokens().len();
        let n_prompt_mat = self.prompt_processed.min(materialized_len) as u32;
        TransferReceipt {
            session_id: self.session_id,
            branch_id: self.branch_id,
            n_prompt_tokens: n_prompt_mat,
            n_decoded_tokens: self.decoded_tokens.len() as u32,
            pos_next: materialized_len as i32,
            y0: self.pending_y0.unwrap_or(-1),
            stop_reason: if finished {
                stop_reason
            } else {
                StopReason::None
            },
            rng_seed: self.rng_seed,
            rng_step: self.rng_step,
            sampler_config_sha256: self.sampler_config_sha256,
        }
    }

    /// Explicitly drop the RAII lease (e.g., on suspend, completion, cancellation, or error).
    pub fn release_lease(&mut self) {
        self.lease = None;
    }
}
