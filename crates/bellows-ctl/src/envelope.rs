//! S1 versioned, self-describing inference state envelope (`BLLWST01`, v1).
//!
//! Binary layout matches `bellows-llama/tools/server/server-state-envelope.h` byte-for-byte
//! so envelopes produced by `llama-server` (`llama_state_seq_get_data_ext`) can be validated,
//! stored in host RAM, branched, and handed off fail-closed by `bellows-ctl`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fmt;

pub const ENVELOPE_MAGIC: &[u8; 8] = b"BLLWST01";
pub const ENVELOPE_VERSION: u32 = 1;
pub const MAX_IDENT_LEN: usize = 256;
pub const MAX_TOKENS_CAP: usize = 16 * 1024 * 1024;

pub const LLAMA_STATE_SEQ_FLAGS_NONE: u32 = 0;
pub const LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY: u32 = 1;
pub const LLAMA_STATE_SEQ_FLAGS_ON_DEVICE: u32 = 2;
pub const LLAMA_STATE_SEQ_FLAGS_COMPACT: u32 = 4;

pub const FLAG_NONE: u32 = 0;
pub const FLAG_HAS_DRAFT: u32 = 1 << 0;
pub const FLAG_HAS_SPEC: u32 = 1 << 1;
pub const FLAG_HAS_Y0: u32 = 1 << 2;
pub const FLAG_FINISHED: u32 = 1 << 3;
pub const FLAG_COMPACT: u32 = 1 << 4;
pub const FLAG_PARTIAL_ONLY: u32 = 1 << 5;
pub const FLAG_RECURRENT: u32 = 1 << 6;
pub const FLAG_HYBRID: u32 = 1 << 7;
pub const FLAG_KV_UNIFIED: u32 = 1 << 8;
pub const FLAG_HAS_RNG_STATE: u32 = 1 << 9;
pub const FLAG_KNOWN_MASK: u32 = (1 << 10) - 1;

pub type Sha256Digest = [u8; 32];
pub const ZERO_DIGEST: Sha256Digest = [0u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum StopReason {
    None = 0,
    Eos = 1,
    Word = 2,
    LimitToken = 3,
    LimitContext = 4,
    Cancelled = 5,
    ThermalStop = 6,
}

impl StopReason {
    pub fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Eos),
            2 => Some(Self::Word),
            3 => Some(Self::LimitToken),
            4 => Some(Self::LimitContext),
            5 => Some(Self::Cancelled),
            6 => Some(Self::ThermalStop),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutGeometry {
    pub arch: String,
    pub backend_kind: String,
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub n_embd_k_gqa: u32,
    pub n_embd_v_gqa: u32,
    pub n_ctx_train: u32,
    pub n_ctx_slot: u32,
    pub type_k: i32,
    pub type_v: i32,
    pub n_swa: u32,
    pub n_rs_seq: u32,
    pub n_state_cells: u32,
    pub source_tp_width: u32,
    pub state_flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferReceipt {
    pub session_id: u64,
    pub branch_id: u64,
    pub n_prompt_tokens: u32,
    pub n_decoded_tokens: u32,
    pub pos_next: i32,
    pub y0: i32,
    pub stop_reason: StopReason,
    pub rng_seed: u32,
    pub rng_step: u64,
    pub sampler_config_sha256: Sha256Digest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateEnvelopeHeader {
    pub version: u32,
    pub flags: u32,
    pub checkpoint_sha256: Sha256Digest,
    pub tokenizer_sha256: Sha256Digest,
    pub prompt_token_digest: Sha256Digest,
    pub all_tokens_digest: Sha256Digest,
    pub parent_envelope_sha256: Sha256Digest,
    pub geometry: LayoutGeometry,
    pub receipt: TransferReceipt,
    pub payload_sha256: Sha256Digest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateEnvelope {
    pub header: StateEnvelopeHeader,
    pub tokens: Vec<i32>,
    pub target_state: Vec<u8>,
    pub draft_state: Vec<u8>,
    pub spec_state: Vec<u8>,
    pub rng_state: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedTarget {
    pub checkpoint_sha256: Sha256Digest,
    pub tokenizer_sha256: Sha256Digest,
    pub geometry: LayoutGeometry,
    pub is_recurrent: bool,
    pub is_hybrid: bool,
    pub kv_unified: bool,
    pub has_draft: bool,
    pub n_vocab: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestorePolicy {
    pub require_same_backend: bool,
    pub require_same_tp_width: bool,
    pub allow_compact: bool,
    pub allow_partial_only: bool,
    pub allow_drop_draft: bool,
    pub allow_finished: bool,
    pub expected_prompt_digest: Option<Sha256Digest>,
    pub expected_rng_seed: Option<u32>,
    pub expected_sampler_config: Option<Sha256Digest>,
}

impl Default for RestorePolicy {
    fn default() -> Self {
        Self {
            require_same_backend: true,
            require_same_tp_width: false,
            allow_compact: false,
            allow_partial_only: false,
            allow_drop_draft: false,
            allow_finished: true,
            expected_prompt_digest: None,
            expected_rng_seed: None,
            expected_sampler_config: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnvelopeError {
    BadMagic,
    UnsupportedVersion(u32),
    UnknownFlags(u32),
    Truncated(&'static str),
    TrailingBytes(usize),
    PayloadChecksumMismatch,
    PromptTokenDigestMismatch,
    AllTokensDigestMismatch,
    InvalidHeader(String),
    InvalidReceipt(String),
    IncompatibleTarget(String),
    StoreError(String),
}

impl fmt::Display for EnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "invalid S1 envelope magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported S1 envelope version {v}"),
            Self::UnknownFlags(bits) => write!(f, "unknown S1 envelope flag bits 0x{bits:08x}"),
            Self::Truncated(field) => write!(f, "truncated S1 envelope at {field}"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in S1 envelope"),
            Self::PayloadChecksumMismatch => write!(f, "S1 payload_sha256 verification failed"),
            Self::PromptTokenDigestMismatch => write!(f, "S1 prompt_token_digest mismatch"),
            Self::AllTokensDigestMismatch => write!(f, "S1 all_tokens_digest mismatch"),
            Self::InvalidHeader(msg) => write!(f, "invalid S1 header: {msg}"),
            Self::InvalidReceipt(msg) => write!(f, "invalid S1 receipt: {msg}"),
            Self::IncompatibleTarget(msg) => write!(f, "incompatible S1 target: {msg}"),
            Self::StoreError(msg) => write!(f, "S1 store error: {msg}"),
        }
    }
}

impl std::error::Error for EnvelopeError {}

pub fn sha256_bytes(data: &[u8]) -> Sha256Digest {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let out = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

pub fn compute_token_digest(tokens: &[i32]) -> Sha256Digest {
    let mut hasher = Sha256::new();
    hasher.update((tokens.len() as u64).to_le_bytes());
    for &tok in tokens {
        hasher.update(tok.to_le_bytes());
    }
    let out = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

pub fn digest_to_hex(d: &Sha256Digest) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in d {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn digest_from_hex(s: &str) -> Result<Sha256Digest, EnvelopeError> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return Err(EnvelopeError::InvalidHeader(
            "expected 64-char hex sha256".to_string(),
        ));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = nibble(bytes[i * 2])
            .ok_or_else(|| EnvelopeError::InvalidHeader("invalid hex char".to_string()))?;
        let lo = nibble(bytes[i * 2 + 1])
            .ok_or_else(|| EnvelopeError::InvalidHeader("invalid hex char".to_string()))?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn is_printable_ascii(s: &str) -> bool {
    !s.is_empty() && s.len() <= MAX_IDENT_LEN && s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

fn payload_encoded_len(env: &StateEnvelope) -> usize {
    8 + env.tokens.len() * 4
        + 32
        + env.target_state.len()
        + env.draft_state.len()
        + env.spec_state.len()
        + env.rng_state.len()
}

fn hash_payload(env: &StateEnvelope) -> Sha256Digest {
    let mut hasher = Sha256::new();
    hasher.update((env.tokens.len() as u64).to_le_bytes());
    for &tok in &env.tokens {
        hasher.update(tok.to_le_bytes());
    }
    for blob in [
        &env.target_state,
        &env.draft_state,
        &env.spec_state,
        &env.rng_state,
    ] {
        hasher.update((blob.len() as u64).to_le_bytes());
        hasher.update(blob);
    }
    let out = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

fn append_payload(out: &mut Vec<u8>, env: &StateEnvelope) {
    out.extend_from_slice(&(env.tokens.len() as u64).to_le_bytes());
    for &tok in &env.tokens {
        out.extend_from_slice(&tok.to_le_bytes());
    }
    for blob in [
        &env.target_state,
        &env.draft_state,
        &env.spec_state,
        &env.rng_state,
    ] {
        out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        out.extend_from_slice(blob);
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_exact(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], EnvelopeError> {
        if n > self.remaining() {
            return Err(EnvelopeError::Truncated(field));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32, EnvelopeError> {
        let b = self.read_exact(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self, field: &'static str) -> Result<i32, EnvelopeError> {
        let b = self.read_exact(4, field)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self, field: &'static str) -> Result<u64, EnvelopeError> {
        let b = self.read_exact(8, field)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_digest(&mut self, field: &'static str) -> Result<Sha256Digest, EnvelopeError> {
        let b = self.read_exact(32, field)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(b);
        Ok(out)
    }

    fn read_str(&mut self, field: &'static str) -> Result<String, EnvelopeError> {
        let len = self.read_u32(field)? as usize;
        if len > MAX_IDENT_LEN || len > self.remaining() {
            return Err(EnvelopeError::Truncated(field));
        }
        let raw = self.read_exact(len, field)?;
        let s = std::str::from_utf8(raw)
            .map_err(|_| EnvelopeError::InvalidHeader(format!("{field} is not valid UTF-8")))?;
        Ok(s.to_string())
    }

    fn read_blob(&mut self, field: &'static str) -> Result<Vec<u8>, EnvelopeError> {
        let len = self.read_u64(field)?;
        let len_usize = usize::try_from(len).map_err(|_| EnvelopeError::Truncated(field))?;
        if len_usize > self.remaining() {
            return Err(EnvelopeError::Truncated(field));
        }
        Ok(self.read_exact(len_usize, field)?.to_vec())
    }
}

impl StateEnvelope {
    pub fn has_flag(&self, bit: u32) -> bool {
        (self.header.flags & bit) != 0
    }

    pub fn has_y0(&self) -> bool {
        self.has_flag(FLAG_HAS_Y0)
    }

    pub fn has_draft(&self) -> bool {
        self.has_flag(FLAG_HAS_DRAFT)
    }

    pub fn has_spec(&self) -> bool {
        self.has_flag(FLAG_HAS_SPEC)
    }

    pub fn is_finished(&self) -> bool {
        self.has_flag(FLAG_FINISHED)
    }

    /// Recompute canonical digests and validate self-consistency.
    pub fn finalize(&mut self) -> Result<(), EnvelopeError> {
        self.header.version = ENVELOPE_VERSION;
        let n_prompt = self.header.receipt.n_prompt_tokens as usize;
        if n_prompt > self.tokens.len() {
            return Err(EnvelopeError::InvalidReceipt(
                "n_prompt_tokens exceeds materialized token count".to_string(),
            ));
        }
        self.header.prompt_token_digest = compute_token_digest(&self.tokens[..n_prompt]);
        self.header.all_tokens_digest = compute_token_digest(&self.tokens);
        self.header.payload_sha256 = hash_payload(self);
        self.validate_self_consistent_inner(false)?;
        Ok(())
    }

    pub fn validate_self_consistent(&self) -> Result<(), EnvelopeError> {
        self.validate_self_consistent_inner(true)
    }

    fn validate_self_consistent_inner(
        &self,
        verify_payload_hash: bool,
    ) -> Result<(), EnvelopeError> {
        let h = &self.header;
        if h.version != ENVELOPE_VERSION {
            return Err(EnvelopeError::UnsupportedVersion(h.version));
        }
        if (h.flags & !FLAG_KNOWN_MASK) != 0 {
            return Err(EnvelopeError::UnknownFlags(h.flags & !FLAG_KNOWN_MASK));
        }
        if self.tokens.len() > MAX_TOKENS_CAP {
            return Err(EnvelopeError::InvalidHeader(
                "token count exceeds MAX_TOKENS_CAP".to_string(),
            ));
        }
        const STATE_FLAGS_HOST_ALLOWED: u32 =
            LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_COMPACT;
        if (h.geometry.state_flags & !STATE_FLAGS_HOST_ALLOWED) != 0 {
            return Err(EnvelopeError::InvalidHeader(format!(
                "state_flags contains unsupported or device-only bits 0x{:08x}",
                h.geometry.state_flags & !STATE_FLAGS_HOST_ALLOWED
            )));
        }
        if !is_printable_ascii(&h.geometry.arch) {
            return Err(EnvelopeError::InvalidHeader(
                "invalid or empty arch identifier".to_string(),
            ));
        }
        if !is_printable_ascii(&h.geometry.backend_kind) {
            return Err(EnvelopeError::InvalidHeader(
                "invalid or empty backend_kind identifier".to_string(),
            ));
        }
        if h.geometry.n_layer == 0 || h.geometry.n_embd == 0 || h.geometry.n_head == 0 {
            return Err(EnvelopeError::InvalidHeader(
                "zero model geometry dimension".to_string(),
            ));
        }
        if h.geometry.source_tp_width == 0 {
            return Err(EnvelopeError::InvalidHeader(
                "zero source_tp_width".to_string(),
            ));
        }
        if h.checkpoint_sha256 == ZERO_DIGEST {
            return Err(EnvelopeError::InvalidHeader(
                "missing checkpoint_sha256".to_string(),
            ));
        }
        if h.tokenizer_sha256 == ZERO_DIGEST {
            return Err(EnvelopeError::InvalidHeader(
                "missing tokenizer_sha256".to_string(),
            ));
        }

        let flag_compact = (h.flags & FLAG_COMPACT) != 0;
        let sf_compact = (h.geometry.state_flags & LLAMA_STATE_SEQ_FLAGS_COMPACT) != 0;
        if flag_compact != sf_compact {
            return Err(EnvelopeError::InvalidHeader(
                "FLAG_COMPACT disagrees with state_flags".to_string(),
            ));
        }
        let flag_partial = (h.flags & FLAG_PARTIAL_ONLY) != 0;
        let sf_partial = (h.geometry.state_flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
        if flag_partial != sf_partial {
            return Err(EnvelopeError::InvalidHeader(
                "FLAG_PARTIAL_ONLY disagrees with state_flags".to_string(),
            ));
        }
        if (h.flags & FLAG_HAS_DRAFT != 0) != !self.draft_state.is_empty() {
            return Err(EnvelopeError::InvalidHeader(
                "FLAG_HAS_DRAFT disagrees with draft_state payload".to_string(),
            ));
        }
        if (h.flags & FLAG_HAS_SPEC != 0) != !self.spec_state.is_empty() {
            return Err(EnvelopeError::InvalidHeader(
                "FLAG_HAS_SPEC disagrees with spec_state payload".to_string(),
            ));
        }
        if (h.flags & FLAG_HAS_RNG_STATE != 0) != !self.rng_state.is_empty() {
            return Err(EnvelopeError::InvalidHeader(
                "FLAG_HAS_RNG_STATE disagrees with rng_state payload".to_string(),
            ));
        }
        if !self.tokens.is_empty() && self.target_state.is_empty() {
            return Err(EnvelopeError::InvalidHeader(
                "tokens present with empty target_state".to_string(),
            ));
        }

        let r = &h.receipt;
        let n_prompt = r.n_prompt_tokens as usize;
        if n_prompt > self.tokens.len() {
            return Err(EnvelopeError::InvalidReceipt(
                "n_prompt_tokens exceeds materialized token count".to_string(),
            ));
        }
        if r.pos_next < 0 || (r.pos_next as usize) != self.tokens.len() {
            return Err(EnvelopeError::InvalidReceipt(
                "pos_next does not match materialized token count".to_string(),
            ));
        }
        let n_decoded_in_kv = self.tokens.len() - n_prompt;
        if self.has_y0() {
            if r.y0 < 0 {
                return Err(EnvelopeError::InvalidReceipt(
                    "FLAG_HAS_Y0 set with negative y0".to_string(),
                ));
            }
            if (r.n_decoded_tokens as usize) != n_decoded_in_kv + 1 {
                return Err(EnvelopeError::InvalidReceipt(
                    "n_decoded_tokens mismatch with pending y0".to_string(),
                ));
            }
        } else {
            if r.y0 != -1 {
                return Err(EnvelopeError::InvalidReceipt(
                    "y0 must be -1 when FLAG_HAS_Y0 is unset".to_string(),
                ));
            }
            if (r.n_decoded_tokens as usize) != n_decoded_in_kv {
                return Err(EnvelopeError::InvalidReceipt(
                    "n_decoded_tokens mismatch without y0".to_string(),
                ));
            }
        }

        if self.is_finished() && r.stop_reason == StopReason::None {
            return Err(EnvelopeError::InvalidReceipt(
                "FLAG_FINISHED set with stop_reason=None".to_string(),
            ));
        }
        if !self.is_finished() && r.stop_reason != StopReason::None {
            return Err(EnvelopeError::InvalidReceipt(
                "stop_reason set without FLAG_FINISHED".to_string(),
            ));
        }

        let expected_prompt = compute_token_digest(&self.tokens[..n_prompt]);
        if h.prompt_token_digest != expected_prompt {
            return Err(EnvelopeError::PromptTokenDigestMismatch);
        }
        let expected_all = compute_token_digest(&self.tokens);
        if h.all_tokens_digest != expected_all {
            return Err(EnvelopeError::AllTokensDigestMismatch);
        }
        if verify_payload_hash && h.payload_sha256 != hash_payload(self) {
            return Err(EnvelopeError::PayloadChecksumMismatch);
        }

        Ok(())
    }

    pub fn to_bytes(&mut self) -> Result<Vec<u8>, EnvelopeError> {
        self.finalize()?;
        Ok(self.encode_unchecked())
    }

    /// Validate self-consistency (including payload SHA-256) and encode directly from `&self`
    /// without cloning large state blobs.
    pub fn to_bytes_validated(&self) -> Result<Vec<u8>, EnvelopeError> {
        self.validate_self_consistent()?;
        Ok(self.encode_unchecked())
    }

    fn encode_unchecked(&self) -> Vec<u8> {
        let h = &self.header;
        let mut out = Vec::with_capacity(512 + payload_encoded_len(self));
        out.extend_from_slice(ENVELOPE_MAGIC);
        out.extend_from_slice(&h.version.to_le_bytes());
        out.extend_from_slice(&h.flags.to_le_bytes());
        out.extend_from_slice(&h.checkpoint_sha256);
        out.extend_from_slice(&h.tokenizer_sha256);
        out.extend_from_slice(&h.prompt_token_digest);
        out.extend_from_slice(&h.all_tokens_digest);
        out.extend_from_slice(&h.parent_envelope_sha256);
        push_str(&mut out, &h.geometry.arch);
        push_str(&mut out, &h.geometry.backend_kind);
        out.extend_from_slice(&h.geometry.n_layer.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_embd.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_head.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_head_kv.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_embd_k_gqa.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_embd_v_gqa.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_ctx_train.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_ctx_slot.to_le_bytes());
        out.extend_from_slice(&h.geometry.type_k.to_le_bytes());
        out.extend_from_slice(&h.geometry.type_v.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_swa.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_rs_seq.to_le_bytes());
        out.extend_from_slice(&h.geometry.n_state_cells.to_le_bytes());
        out.extend_from_slice(&h.geometry.source_tp_width.to_le_bytes());
        out.extend_from_slice(&h.geometry.state_flags.to_le_bytes());
        out.extend_from_slice(&h.receipt.session_id.to_le_bytes());
        out.extend_from_slice(&h.receipt.branch_id.to_le_bytes());
        out.extend_from_slice(&h.receipt.n_prompt_tokens.to_le_bytes());
        out.extend_from_slice(&h.receipt.n_decoded_tokens.to_le_bytes());
        out.extend_from_slice(&h.receipt.pos_next.to_le_bytes());
        out.extend_from_slice(&h.receipt.y0.to_le_bytes());
        out.extend_from_slice(&(h.receipt.stop_reason as u32).to_le_bytes());
        out.extend_from_slice(&h.receipt.rng_seed.to_le_bytes());
        out.extend_from_slice(&h.receipt.rng_step.to_le_bytes());
        out.extend_from_slice(&h.receipt.sampler_config_sha256);
        out.extend_from_slice(&h.payload_sha256);
        append_payload(&mut out, self);
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, EnvelopeError> {
        let mut rd = Reader::new(data);
        let magic = rd.read_exact(8, "magic")?;
        if magic != ENVELOPE_MAGIC {
            return Err(EnvelopeError::BadMagic);
        }
        let version = rd.read_u32("version")?;
        if version != ENVELOPE_VERSION {
            return Err(EnvelopeError::UnsupportedVersion(version));
        }
        let flags = rd.read_u32("flags")?;
        if (flags & !FLAG_KNOWN_MASK) != 0 {
            return Err(EnvelopeError::UnknownFlags(flags & !FLAG_KNOWN_MASK));
        }

        let checkpoint_sha256 = rd.read_digest("checkpoint_sha256")?;
        let tokenizer_sha256 = rd.read_digest("tokenizer_sha256")?;
        let prompt_token_digest = rd.read_digest("prompt_token_digest")?;
        let all_tokens_digest = rd.read_digest("all_tokens_digest")?;
        let parent_envelope_sha256 = rd.read_digest("parent_envelope_sha256")?;

        let geometry = LayoutGeometry {
            arch: rd.read_str("arch")?,
            backend_kind: rd.read_str("backend_kind")?,
            n_layer: rd.read_u32("n_layer")?,
            n_embd: rd.read_u32("n_embd")?,
            n_head: rd.read_u32("n_head")?,
            n_head_kv: rd.read_u32("n_head_kv")?,
            n_embd_k_gqa: rd.read_u32("n_embd_k_gqa")?,
            n_embd_v_gqa: rd.read_u32("n_embd_v_gqa")?,
            n_ctx_train: rd.read_u32("n_ctx_train")?,
            n_ctx_slot: rd.read_u32("n_ctx_slot")?,
            type_k: rd.read_i32("type_k")?,
            type_v: rd.read_i32("type_v")?,
            n_swa: rd.read_u32("n_swa")?,
            n_rs_seq: rd.read_u32("n_rs_seq")?,
            n_state_cells: rd.read_u32("n_state_cells")?,
            source_tp_width: rd.read_u32("source_tp_width")?,
            state_flags: rd.read_u32("state_flags")?,
        };

        let session_id = rd.read_u64("session_id")?;
        let branch_id = rd.read_u64("branch_id")?;
        let n_prompt_tokens = rd.read_u32("n_prompt_tokens")?;
        let n_decoded_tokens = rd.read_u32("n_decoded_tokens")?;
        let pos_next = rd.read_i32("pos_next")?;
        let y0 = rd.read_i32("y0")?;
        let stop_reason_raw = rd.read_u32("stop_reason")?;
        let stop_reason = StopReason::from_u32(stop_reason_raw).ok_or_else(|| {
            EnvelopeError::InvalidReceipt(format!("invalid stop_reason {stop_reason_raw}"))
        })?;
        let rng_seed = rd.read_u32("rng_seed")?;
        let rng_step = rd.read_u64("rng_step")?;
        let sampler_config_sha256 = rd.read_digest("sampler_config_sha256")?;
        let payload_sha256 = rd.read_digest("payload_sha256")?;

        let payload_slice = &data[rd.pos..];
        if sha256_bytes(payload_slice) != payload_sha256 {
            return Err(EnvelopeError::PayloadChecksumMismatch);
        }

        let n_tokens_u64 = rd.read_u64("n_tokens")?;
        let n_tokens =
            usize::try_from(n_tokens_u64).map_err(|_| EnvelopeError::Truncated("n_tokens"))?;
        if n_tokens > MAX_TOKENS_CAP || n_tokens > rd.remaining() / 4 {
            return Err(EnvelopeError::Truncated("tokens"));
        }
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            tokens.push(rd.read_i32("token")?);
        }
        let target_state = rd.read_blob("target_state")?;
        let draft_state = rd.read_blob("draft_state")?;
        let spec_state = rd.read_blob("spec_state")?;
        let rng_state = rd.read_blob("rng_state")?;

        if rd.remaining() != 0 {
            return Err(EnvelopeError::TrailingBytes(rd.remaining()));
        }

        let env = Self {
            header: StateEnvelopeHeader {
                version,
                flags,
                checkpoint_sha256,
                tokenizer_sha256,
                prompt_token_digest,
                all_tokens_digest,
                parent_envelope_sha256,
                geometry,
                receipt: TransferReceipt {
                    session_id,
                    branch_id,
                    n_prompt_tokens,
                    n_decoded_tokens,
                    pos_next,
                    y0,
                    stop_reason,
                    rng_seed,
                    rng_step,
                    sampler_config_sha256,
                },
                payload_sha256,
            },
            tokens,
            target_state,
            draft_state,
            spec_state,
            rng_state,
        };
        // payload_sha256 was already verified over the exact wire payload bytes above.
        env.validate_self_consistent_inner(false)?;
        Ok(env)
    }

    /// Fail-closed validation against destination model, tokenizer, geometry, backend, and policy.
    pub fn validate(
        &self,
        target: &ExpectedTarget,
        policy: &RestorePolicy,
    ) -> Result<(), EnvelopeError> {
        self.validate_self_consistent()?;
        let h = &self.header;
        let g = &h.geometry;
        let t = &target.geometry;

        if h.checkpoint_sha256 != target.checkpoint_sha256 {
            return Err(EnvelopeError::IncompatibleTarget(
                "checkpoint_sha256 mismatch".to_string(),
            ));
        }
        if h.tokenizer_sha256 != target.tokenizer_sha256 {
            return Err(EnvelopeError::IncompatibleTarget(
                "tokenizer_sha256 mismatch".to_string(),
            ));
        }
        if g.arch != t.arch {
            return Err(EnvelopeError::IncompatibleTarget(format!(
                "arch mismatch: {} != {}",
                g.arch, t.arch
            )));
        }
        if g.n_layer != t.n_layer
            || g.n_embd != t.n_embd
            || g.n_head != t.n_head
            || g.n_head_kv != t.n_head_kv
            || g.n_embd_k_gqa != t.n_embd_k_gqa
            || g.n_embd_v_gqa != t.n_embd_v_gqa
        {
            return Err(EnvelopeError::IncompatibleTarget(
                "model geometry mismatch".to_string(),
            ));
        }
        if g.type_k != t.type_k || g.type_v != t.type_v || g.n_swa != t.n_swa {
            return Err(EnvelopeError::IncompatibleTarget(
                "KV cache type or SWA layout mismatch".to_string(),
            ));
        }
        if self.has_flag(FLAG_RECURRENT) != target.is_recurrent
            || self.has_flag(FLAG_HYBRID) != target.is_hybrid
        {
            return Err(EnvelopeError::IncompatibleTarget(
                "memory family (recurrent/hybrid) mismatch".to_string(),
            ));
        }
        if (target.is_recurrent || target.is_hybrid) && g.n_rs_seq != t.n_rs_seq {
            return Err(EnvelopeError::IncompatibleTarget(format!(
                "recurrent rollback layout (n_rs_seq) mismatch: {} != {}",
                g.n_rs_seq, t.n_rs_seq
            )));
        }
        if t.n_ctx_slot > 0 && self.tokens.len() > t.n_ctx_slot as usize {
            return Err(EnvelopeError::IncompatibleTarget(format!(
                "token count {} exceeds slot context {}",
                self.tokens.len(),
                t.n_ctx_slot
            )));
        }
        if t.n_ctx_slot > 0 && g.n_state_cells > t.n_ctx_slot {
            return Err(EnvelopeError::IncompatibleTarget(format!(
                "state cells {} exceed slot context {}",
                g.n_state_cells, t.n_ctx_slot
            )));
        }
        if policy.require_same_backend && g.backend_kind != t.backend_kind {
            return Err(EnvelopeError::IncompatibleTarget(format!(
                "backend mismatch: {} != {}",
                g.backend_kind, t.backend_kind
            )));
        }
        if policy.require_same_tp_width && g.source_tp_width != t.source_tp_width {
            return Err(EnvelopeError::IncompatibleTarget(format!(
                "TP width mismatch: {} != {}",
                g.source_tp_width, t.source_tp_width
            )));
        }
        if !policy.allow_compact && self.has_flag(FLAG_COMPACT) {
            return Err(EnvelopeError::IncompatibleTarget(
                "compact state rejected under exact restore policy".to_string(),
            ));
        }
        if !policy.allow_partial_only && self.has_flag(FLAG_PARTIAL_ONLY) {
            return Err(EnvelopeError::IncompatibleTarget(
                "partial-only state rejected under full restore policy".to_string(),
            ));
        }
        if !policy.allow_finished && self.is_finished() {
            return Err(EnvelopeError::IncompatibleTarget(
                "finished envelope rejected by policy".to_string(),
            ));
        }
        if (self.has_flag(FLAG_HAS_DRAFT) || self.has_flag(FLAG_HAS_SPEC))
            && !target.has_draft
            && !policy.allow_drop_draft
        {
            return Err(EnvelopeError::IncompatibleTarget(
                "envelope includes draft or spec state but target has no draft context".to_string(),
            ));
        }
        if let Some(expected_pd) = policy.expected_prompt_digest
            && h.prompt_token_digest != expected_pd
        {
            return Err(EnvelopeError::PromptTokenDigestMismatch);
        }
        if let Some(expected_seed) = policy.expected_rng_seed
            && h.receipt.rng_seed != expected_seed
        {
            return Err(EnvelopeError::InvalidReceipt(format!(
                "rng_seed mismatch: {} != {}",
                h.receipt.rng_seed, expected_seed
            )));
        }
        if let Some(expected_sc) = policy.expected_sampler_config
            && h.receipt.sampler_config_sha256 != expected_sc
        {
            return Err(EnvelopeError::InvalidReceipt(
                "sampler_config_sha256 mismatch".to_string(),
            ));
        }
        if target.n_vocab > 0 {
            for &tok in &self.tokens {
                if tok < 0 || tok >= target.n_vocab {
                    return Err(EnvelopeError::IncompatibleTarget(format!(
                        "token {tok} out of vocab range [0, {})",
                        target.n_vocab
                    )));
                }
            }
            if self.has_y0() && h.receipt.y0 >= target.n_vocab {
                return Err(EnvelopeError::IncompatibleTarget(format!(
                    "y0 {} out of vocab range [0, {})",
                    h.receipt.y0, target.n_vocab
                )));
            }
        }
        Ok(())
    }

    /// Derive a branched copy pointing `parent_envelope_sha256` at this envelope's canonical digest.
    pub fn branch(
        &mut self,
        new_session_id: u64,
        new_branch_id: u64,
    ) -> Result<Self, EnvelopeError> {
        let parent_bytes = self.to_bytes()?;
        let parent_sha = sha256_bytes(&parent_bytes);
        let mut child = self.clone();
        child.header.parent_envelope_sha256 = parent_sha;
        child.header.receipt.session_id = new_session_id;
        child.header.receipt.branch_id = new_branch_id;
        child.finalize()?;
        Ok(child)
    }

    pub fn encoded_len_estimate(&self) -> usize {
        512 + self.tokens.len() * 4
            + self.target_state.len()
            + self.draft_state.len()
            + self.spec_state.len()
            + self.rng_state.len()
    }
}

#[derive(Clone, Debug)]
pub struct StoredEnvelope {
    pub id: String,
    pub envelope_sha256: Sha256Digest,
    pub bytes: Vec<u8>,
}

/// Bounded host-RAM store for suspended and branched S1 envelopes with LRU eviction.
#[derive(Debug)]
pub struct HostEnvelopeStore {
    max_bytes: usize,
    used_bytes: usize,
    peak_bytes: usize,
    order: VecDeque<String>,
    entries: HashMap<String, StoredEnvelope>,
}

impl HostEnvelopeStore {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            peak_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn put(
        &mut self,
        id: impl Into<String>,
        envelope: &mut StateEnvelope,
    ) -> Result<(Sha256Digest, usize), EnvelopeError> {
        let id = id.into();
        if !is_printable_ascii(&id) {
            return Err(EnvelopeError::StoreError(
                "invalid envelope store id".to_string(),
            ));
        }
        let bytes = envelope.to_bytes()?;
        let len = bytes.len();
        if self.max_bytes == 0 || len > self.max_bytes {
            return Err(EnvelopeError::StoreError(format!(
                "envelope size {len} exceeds host RAM budget {}",
                self.max_bytes
            )));
        }
        self.remove(&id);
        while len > self.max_bytes - self.used_bytes {
            let Some(victim_id) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_id) {
                self.used_bytes -= removed.bytes.len();
            }
        }
        let sha = sha256_bytes(&bytes);
        self.used_bytes += len;
        if self.used_bytes > self.peak_bytes {
            self.peak_bytes = self.used_bytes;
        }
        self.order.push_back(id.clone());
        self.entries.insert(
            id.clone(),
            StoredEnvelope {
                id,
                envelope_sha256: sha,
                bytes,
            },
        );
        Ok((sha, len))
    }

    pub fn get_bytes(&mut self, id: &str) -> Option<&StoredEnvelope> {
        if !self.entries.contains_key(id) {
            return None;
        }
        self.order.retain(|k| k != id);
        self.order.push_back(id.to_string());
        self.entries.get(id)
    }

    pub fn load_envelope(&mut self, id: &str) -> Result<StateEnvelope, EnvelopeError> {
        let entry = self
            .get_bytes(id)
            .ok_or_else(|| EnvelopeError::StoreError(format!("envelope '{id}' not found")))?;
        StateEnvelope::from_bytes(&entry.bytes)
    }

    pub fn remove(&mut self, id: &str) -> bool {
        if let Some(removed) = self.entries.remove(id) {
            self.used_bytes -= removed.bytes.len();
            self.order.retain(|k| k != id);
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.used_bytes = 0;
    }
}
