//! Bellows S1 self-describing state envelope and L5 worker-level control plane (`bellows-ctl`).
//!
//! Keeps `bellows-llama` strictly decoupled across process/HTTP/Unix-socket boundaries while
//! providing fail-closed S1 state envelopes, dual Admission/Control channels, RAII capacity
//! leases (slots, KV pages, AppleSMC power/thermal budgets), host-owned continuation state,
//! and `BatcherCounters` diagnostics.

pub mod channels;
pub mod counters;
pub mod envelope;
pub mod lease;
pub mod scheduler;
pub mod session;
pub mod worker;

pub use channels::{
    AdmissionChannel, AdmissionError, AdmissionStats, ControlChannel, ControlError,
    ControlPriority, ControlStats, PrioritizedControl,
};
pub use counters::BatcherCounters;
pub use envelope::{
    ENVELOPE_MAGIC, ENVELOPE_VERSION, EnvelopeError, ExpectedTarget, FLAG_COMPACT, FLAG_FINISHED,
    FLAG_HAS_DRAFT, FLAG_HAS_RNG_STATE, FLAG_HAS_SPEC, FLAG_HAS_Y0, FLAG_HYBRID, FLAG_KNOWN_MASK,
    FLAG_KV_UNIFIED, FLAG_NONE, FLAG_PARTIAL_ONLY, FLAG_RECURRENT, HostEnvelopeStore,
    LLAMA_STATE_SEQ_FLAGS_COMPACT, LLAMA_STATE_SEQ_FLAGS_NONE, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, LayoutGeometry, RestorePolicy, Sha256Digest, StateEnvelope,
    StateEnvelopeHeader, StopReason, StoredEnvelope, TransferReceipt, ZERO_DIGEST,
    compute_token_digest, digest_from_hex, digest_to_hex, sha256_bytes,
};
pub use lease::{
    CapacityConfig, CapacityLease, CapacityPool, CapacitySnapshot, LeaseError, PowerThermalBudget,
    TelemetryDecision,
};
pub use scheduler::{
    ControlCommand, ControlEvent, SchedulerConfig, ThermalStopPolicy, WorkerScheduler,
};
pub use session::{
    AdmissionRequest, BranchId, RequestClass, SessionId, SessionPhase, SessionRecord,
};
pub use worker::{
    CollectedCompletion, CompletionPrompt, CompletionRequest, CompletionSampling, HttpWorkerClient,
    LiveCompletionStream, MockFaults, MockWorker, PrefillHandoffResult, RemoteS1SlotResponse,
    RemoteSlotStatus, SaveEnvelopeMeta, SseCompletionEvent, SseFinalChunk, SsePromptProgress,
    SseTokenChunk, StreamCancelHandle, WorkerClient, WorkerEndpoint, WorkerError, WorkerHealth,
    WorkerStepOutcome, WorkerStepRequest,
};
