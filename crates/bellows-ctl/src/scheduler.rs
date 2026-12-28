//! L5 worker-level scheduler and control-plane core (`WorkerScheduler`).
//!
//! Combines:
//! - Dual `AdmissionChannel` / `ControlChannel` (control always drains first, never blocks)
//! - Atomic RAII `CapacityLease` management (slots, KV pages, AppleSMC power/thermal budgets)
//! - Host-owned continuation state (`SessionRecord`, `TransferReceipt`, `HostEnvelopeStore`)
//! - S1 fail-closed suspend/resume, branching/replay, and multi-worker handoffs
//! - `BatcherCounters` diagnostics

use crate::channels::{
    AdmissionChannel, AdmissionError, ControlChannel, ControlError, ControlPriority,
    PrioritizedControl,
};
use crate::counters::BatcherCounters;
use crate::envelope::{HostEnvelopeStore, RestorePolicy, Sha256Digest, StopReason};
use crate::lease::{CapacityConfig, CapacityPool, CapacitySnapshot, LeaseError, TelemetryDecision};
use crate::session::{
    AdmissionRequest, BranchId, RequestClass, SessionId, SessionPhase, SessionRecord,
};
use crate::worker::{SaveEnvelopeMeta, WorkerClient, WorkerStepRequest};
use bellows_hw::{SafetyLimits, SafetyViolation, SmcTelemetry, VegaDieTelemetry, evaluate_safety};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalStopPolicy {
    /// Save every active session as a verified S1 envelope into host RAM and release all GPU leases.
    SuspendToRam,
    /// Immediately cancel and erase all active sessions and release all GPU leases.
    CancelActive,
}

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub admission_capacity: usize,
    pub host_envelope_ram_bytes: usize,
    pub prefill_chunk_tokens: usize,
    pub thermal_stop_policy: ThermalStopPolicy,
    pub default_restore_policy: RestorePolicy,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            admission_capacity: 64,
            host_envelope_ram_bytes: 512 * 1024 * 1024,
            prefill_chunk_tokens: 256,
            thermal_stop_policy: ThermalStopPolicy::SuspendToRam,
            default_restore_policy: RestorePolicy::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum ControlCommand {
    Cancel {
        session_id: SessionId,
        reason: String,
    },
    Suspend {
        session_id: SessionId,
        envelope_id: Option<String>,
    },
    Resume {
        session_id: SessionId,
        target_worker: Option<String>,
        policy: Option<RestorePolicy>,
    },
    Branch {
        source_session_id: SessionId,
        new_session_id: SessionId,
        new_branch_id: BranchId,
        new_max_tokens: Option<u32>,
        new_rng_seed: Option<u32>,
    },
    Handoff {
        session_id: SessionId,
        target_worker: String,
        policy: Option<RestorePolicy>,
    },
    ThermalPowerStop {
        reason: String,
        violations: Vec<SafetyViolation>,
    },
    ThermalPowerResume {
        smc: SmcTelemetry,
        dies: Vec<VegaDieTelemetry>,
    },
    DrainWorker {
        worker_id: String,
        draining: bool,
    },
    Shutdown,
}

impl PrioritizedControl for ControlCommand {
    fn priority(&self) -> ControlPriority {
        match self {
            Self::Shutdown => ControlPriority::Shutdown,
            Self::ThermalPowerStop { .. } => ControlPriority::ThermalPowerStop,
            Self::Cancel { .. } => ControlPriority::Cancel,
            Self::Suspend { .. } => ControlPriority::Suspend,
            Self::Handoff { .. } => ControlPriority::Handoff,
            Self::ThermalPowerResume { .. } => ControlPriority::ThermalResume,
            Self::Resume { .. } | Self::Branch { .. } => ControlPriority::Resume,
            Self::DrainWorker { .. } => ControlPriority::Drain,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlEvent {
    Cancelled {
        session_id: SessionId,
        was_active: bool,
    },
    Suspended {
        session_id: SessionId,
        envelope_id: String,
        envelope_sha256: Sha256Digest,
        bytes: usize,
    },
    Resumed {
        session_id: SessionId,
        worker_id: String,
        slot_id: u32,
    },
    ResumeRejected {
        session_id: SessionId,
        reason: String,
    },
    Branched {
        source_session_id: SessionId,
        new_session_id: SessionId,
        branch_id: BranchId,
        envelope_id: String,
        parent_envelope_sha256: Sha256Digest,
    },
    HandoffCompleted {
        session_id: SessionId,
        from_worker: String,
        to_worker: String,
        to_slot: u32,
    },
    HandoffRejected {
        session_id: SessionId,
        target_worker: String,
        error: String,
    },
    ThermalStopEnacted {
        reason: String,
        affected_sessions: usize,
    },
    ThermalResumeCleared,
    ThermalResumeRejected {
        reason: String,
    },
    ShutdownCompleted,
}

#[derive(Debug)]
struct ManagedWorker<W: WorkerClient> {
    client: W,
    pool: CapacityPool,
    draining: bool,
}

/// Decoupled multi-worker scheduler and control-plane core.
#[derive(Debug)]
pub struct WorkerScheduler<W: WorkerClient> {
    cfg: SchedulerConfig,
    admission: AdmissionChannel<AdmissionRequest>,
    control: ControlChannel<ControlCommand>,
    workers: BTreeMap<String, ManagedWorker<W>>,
    sessions: BTreeMap<SessionId, SessionRecord>,
    queued_requests: Vec<AdmissionRequest>,
    pending_cancellations: HashSet<SessionId>,
    envelope_store: HostEnvelopeStore,
    counters: BatcherCounters,
    events: Vec<ControlEvent>,
    thermal_stopped: bool,
    shutdown: bool,
}

impl<W: WorkerClient> WorkerScheduler<W> {
    pub fn new(cfg: SchedulerConfig) -> Self {
        let admission = AdmissionChannel::new(cfg.admission_capacity.max(1));
        let control = ControlChannel::new();
        let envelope_store = HostEnvelopeStore::new(cfg.host_envelope_ram_bytes);
        Self {
            cfg,
            admission,
            control,
            workers: BTreeMap::new(),
            sessions: BTreeMap::new(),
            queued_requests: Vec::new(),
            pending_cancellations: HashSet::new(),
            envelope_store,
            counters: BatcherCounters::default(),
            events: Vec::new(),
            thermal_stopped: false,
            shutdown: false,
        }
    }

    pub fn register_worker(&mut self, client: W, capacity: CapacityConfig) {
        let id = client.worker_id().to_string();
        assert_eq!(
            id, capacity.worker_id,
            "worker_id mismatch between client and capacity config"
        );
        self.workers.insert(
            id,
            ManagedWorker {
                client,
                pool: CapacityPool::new(capacity),
                draining: false,
            },
        );
    }

    pub fn admission_channel(&self) -> AdmissionChannel<AdmissionRequest> {
        self.admission.clone()
    }

    pub fn control_channel(&self) -> ControlChannel<ControlCommand> {
        self.control.clone()
    }

    pub fn submit_admission(
        &mut self,
        req: AdmissionRequest,
    ) -> Result<(), (AdmissionError, Box<AdmissionRequest>)> {
        self.counters.admissions_submitted += 1;
        match self.admission.try_submit(req) {
            Ok(()) => Ok(()),
            Err((err, req)) => {
                if err == AdmissionError::QueueFull {
                    self.counters.admissions_rejected_full += 1;
                }
                Err((err, Box::new(req)))
            }
        }
    }

    pub fn send_control(
        &mut self,
        cmd: ControlCommand,
    ) -> Result<(), (ControlError, Box<ControlCommand>)> {
        self.counters.control_commands_received += 1;
        self.control
            .send(cmd)
            .map_err(|(err, cmd)| (err, Box::new(cmd)))
    }

    /// Observe live MacPro7,1 AppleSMC + Vega ioreg telemetry across all managed workers.
    /// Hard safety violations immediately inject a high-priority `ThermalPowerStop` command.
    pub fn observe_telemetry(
        &mut self,
        smc: &SmcTelemetry,
        dies: &[VegaDieTelemetry],
    ) -> TelemetryDecision {
        self.counters.telemetry_samples_observed += 1;
        self.counters.last_rail_w = smc.max_rail_w();
        self.counters.last_max_temp_c = smc.max_temp_c();

        let mut worst = TelemetryDecision::Healthy;
        if self.workers.is_empty() {
            if let Err(violations) = evaluate_safety(smc, dies, &SafetyLimits::default()) {
                worst = TelemetryDecision::HardStop { violations };
            }
        } else {
            for worker in self.workers.values() {
                match worker.pool.observe_telemetry(smc, dies) {
                    TelemetryDecision::HardStop { violations } => {
                        worst = TelemetryDecision::HardStop { violations };
                    }
                    TelemetryDecision::SoftThrottle { reason } => {
                        if matches!(worst, TelemetryDecision::Healthy) {
                            worst = TelemetryDecision::SoftThrottle { reason };
                        }
                    }
                    TelemetryDecision::Healthy => {}
                }
            }
        }

        match &worst {
            TelemetryDecision::HardStop { violations } => {
                self.counters.safety_violations_seen += violations.len() as u64;
                let reason = violations
                    .iter()
                    .map(|v| format!("{}:{}", v.kind, v.detail))
                    .collect::<Vec<_>>()
                    .join("; ");
                let _ = self.send_control(ControlCommand::ThermalPowerStop {
                    reason,
                    violations: violations.clone(),
                });
            }
            TelemetryDecision::SoftThrottle { .. } => {
                self.counters.soft_throttles_seen += 1;
            }
            TelemetryDecision::Healthy => {}
        }

        worst
    }

    pub fn counters(&self) -> &BatcherCounters {
        &self.counters
    }

    pub fn session(&self, id: SessionId) -> Option<&SessionRecord> {
        self.sessions.get(&id)
    }

    pub fn worker_client(&self, id: &str) -> Option<&W> {
        self.workers.get(id).map(|w| &w.client)
    }

    pub fn worker_client_mut(&mut self, id: &str) -> Option<&mut W> {
        self.workers.get_mut(id).map(|w| &mut w.client)
    }

    pub fn capacity_snapshots(&self) -> Vec<CapacitySnapshot> {
        self.workers.values().map(|w| w.pool.snapshot()).collect()
    }

    pub fn take_events(&mut self) -> Vec<ControlEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn is_thermal_stopped(&self) -> bool {
        self.thermal_stopped
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown
    }

    pub fn envelope_store_len(&self) -> usize {
        self.envelope_store.len()
    }

    /// Execute one deterministic scheduler tick:
    /// 1) Drain ALL control commands in strict priority order BEFORE touching admissions.
    /// 2) Pull newly submitted admissions and admit interactive-first while capacity permits.
    /// 3) Step every active session (prefill chunk or decode token) and update host state.
    pub fn tick(&mut self) {
        self.counters.scheduler_ticks += 1;

        self.drain_control_commands();
        if self.shutdown {
            self.refresh_gauges();
            return;
        }

        self.pull_and_admit_requests();
        self.step_active_sessions();
        self.refresh_gauges();
    }

    fn drain_control_commands(&mut self) {
        let cmds = self.control.drain_prioritized();
        if cmds.is_empty() {
            return;
        }
        self.counters.control_commands_drained += cmds.len() as u64;
        for cmd in cmds {
            self.handle_control(cmd);
        }
    }

    fn handle_control(&mut self, cmd: ControlCommand) {
        match cmd {
            ControlCommand::Shutdown => {
                self.shutdown = true;
                self.admission.close();
                self.control.close();
                let non_terminal_ids: Vec<SessionId> = self
                    .sessions
                    .iter()
                    .filter(|(_, s)| !s.is_terminal())
                    .map(|(&id, _)| id)
                    .collect();
                for id in non_terminal_ids {
                    self.cancel_session(id, "scheduler shutdown".to_string());
                }
                while self.admission.try_pop().is_some() {}
                self.queued_requests.clear();
                self.envelope_store.clear();
                self.events.push(ControlEvent::ShutdownCompleted);
            }
            ControlCommand::ThermalPowerStop {
                reason,
                violations: _,
            } => {
                self.thermal_stopped = true;
                self.counters.thermal_stops_triggered += 1;
                for worker in self.workers.values() {
                    worker.pool.latch_thermal_power_stop(&reason);
                }
                let active_ids: Vec<SessionId> = self
                    .sessions
                    .iter()
                    .filter(|(_, s)| s.is_active())
                    .map(|(&id, _)| id)
                    .collect();
                let mut affected = 0usize;
                for id in active_ids {
                    match self.cfg.thermal_stop_policy {
                        ThermalStopPolicy::SuspendToRam => {
                            let is_unstarted = self
                                .sessions
                                .get(&id)
                                .map(|s| s.pos_next == 0 && s.prompt_processed == 0)
                                .unwrap_or(false);
                            if is_unstarted {
                                self.requeue_unstarted_session(id);
                                affected += 1;
                                continue;
                            }
                            let env_id = format!("thermal-suspend-s{id}");
                            if self.suspend_session(id, Some(env_id)).is_ok() {
                                affected += 1;
                            } else {
                                self.cancel_session(id, format!("thermal stop fallback: {reason}"));
                                affected += 1;
                            }
                        }
                        ThermalStopPolicy::CancelActive => {
                            self.cancel_session(id, format!("thermal stop: {reason}"));
                            affected += 1;
                        }
                    }
                }
                self.events.push(ControlEvent::ThermalStopEnacted {
                    reason,
                    affected_sessions: affected,
                });
            }
            ControlCommand::ThermalPowerResume { smc, dies } => {
                // Atomic check across all workers before mutating any worker pool.
                let mut err_reason: Option<String> = None;
                if self.workers.is_empty() {
                    if let Err(violations) = evaluate_safety(&smc, &dies, &SafetyLimits::default())
                    {
                        err_reason = Some(format!("hard safety still violated: {violations:?}"));
                    }
                } else {
                    for worker in self.workers.values() {
                        if let Err(msg) = worker.pool.can_clear_thermal_stop(&smc, &dies) {
                            err_reason = Some(msg);
                            break;
                        }
                    }
                }
                if let Some(reason) = err_reason {
                    self.events
                        .push(ControlEvent::ThermalResumeRejected { reason });
                } else {
                    for worker in self.workers.values() {
                        let _ = worker.pool.try_clear_thermal_stop(&smc, &dies);
                    }
                    self.thermal_stopped = false;
                    self.counters.thermal_resumes_cleared += 1;
                    self.events.push(ControlEvent::ThermalResumeCleared);
                }
            }
            ControlCommand::Cancel { session_id, reason } => {
                self.cancel_session(session_id, reason);
            }
            ControlCommand::Suspend {
                session_id,
                envelope_id,
            } => {
                let _ = self.suspend_session(session_id, envelope_id);
            }
            ControlCommand::Resume {
                session_id,
                target_worker,
                policy,
            } => {
                if let Err(reason) =
                    self.resume_session(session_id, target_worker.as_deref(), policy)
                {
                    self.events
                        .push(ControlEvent::ResumeRejected { session_id, reason });
                }
            }
            ControlCommand::Branch {
                source_session_id,
                new_session_id,
                new_branch_id,
                new_max_tokens,
                new_rng_seed,
            } => {
                let _ = self.branch_session(
                    source_session_id,
                    new_session_id,
                    new_branch_id,
                    new_max_tokens,
                    new_rng_seed,
                );
            }
            ControlCommand::Handoff {
                session_id,
                target_worker,
                policy,
            } => {
                self.handoff_session(session_id, &target_worker, policy);
            }
            ControlCommand::DrainWorker {
                worker_id,
                draining,
            } => {
                if let Some(w) = self.workers.get_mut(&worker_id) {
                    w.draining = draining;
                }
            }
        }
    }

    fn cancel_session(&mut self, session_id: SessionId, reason: String) {
        // 1) Remove directly from bounded AdmissionChannel if still queued there.
        let removed_from_channel = self.admission.retain(|req| req.session_id != session_id);
        let before_q = self.queued_requests.len();
        self.queued_requests
            .retain(|req| req.session_id != session_id);
        let removed_from_local = before_q - self.queued_requests.len();

        if let Some(session) = self.sessions.get_mut(&session_id) {
            if session.is_terminal() {
                return;
            }
            match session.phase.clone() {
                SessionPhase::Prefilling { worker_id, slot_id }
                | SessionPhase::Decoding { worker_id, slot_id } => {
                    if let Some(w) = self.workers.get_mut(&worker_id) {
                        let _ = w.client.cancel_slot(slot_id);
                        let _ = w.client.erase_slot(slot_id);
                    }
                    session.release_lease();
                    session.phase = SessionPhase::Cancelled { reason };
                    self.counters.cancellations_active += 1;
                    self.events.push(ControlEvent::Cancelled {
                        session_id,
                        was_active: true,
                    });
                }
                SessionPhase::Suspended { envelope_id, .. } => {
                    self.envelope_store.remove(&envelope_id);
                    session.release_lease();
                    session.phase = SessionPhase::Cancelled { reason };
                    self.counters.cancellations_suspended += 1;
                    self.events.push(ControlEvent::Cancelled {
                        session_id,
                        was_active: false,
                    });
                }
                SessionPhase::Queued => {
                    session.release_lease();
                    session.phase = SessionPhase::Cancelled { reason };
                    self.counters.cancellations_queued += 1;
                    self.events.push(ControlEvent::Cancelled {
                        session_id,
                        was_active: false,
                    });
                }
                _ => {}
            }
            return;
        }

        if removed_from_channel > 0 || removed_from_local > 0 {
            self.counters.cancellations_queued += 1;
            self.events.push(ControlEvent::Cancelled {
                session_id,
                was_active: false,
            });
        } else {
            // Tombstone in case a producer races to submit this session_id later.
            self.pending_cancellations.insert(session_id);
        }
    }

    fn suspend_session(
        &mut self,
        session_id: SessionId,
        envelope_id: Option<String>,
    ) -> Result<(String, Sha256Digest), String> {
        let (worker_id, slot_id, meta) = {
            let session = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| format!("session {session_id} not found"))?;
            let (w_id, s_id) = session
                .active_location()
                .ok_or_else(|| format!("session {session_id} is not active"))?;
            let receipt = session.build_receipt(false, StopReason::None);
            let meta = SaveEnvelopeMeta {
                receipt,
                has_y0: session.pending_y0.is_some(),
                finished: false,
                parent_envelope_sha256: session.parent_envelope_sha256,
            };
            (w_id.to_string(), s_id, meta)
        };

        let mut env = {
            let worker = self
                .workers
                .get_mut(&worker_id)
                .ok_or_else(|| format!("worker {worker_id} not found"))?;
            worker
                .client
                .save_slot_envelope(slot_id, &meta)
                .map_err(|e| {
                    self.counters.worker_errors += 1;
                    e.to_string()
                })?
        };

        let env_id = envelope_id.unwrap_or_else(|| {
            let branch = self
                .sessions
                .get(&session_id)
                .map(|s| s.branch_id)
                .unwrap_or(0);
            format!("s{session_id}-b{branch}")
        });
        let (sha, n_bytes) = self
            .envelope_store
            .put(env_id.clone(), &mut env)
            .map_err(|e| e.to_string())?;

        if let Some(worker) = self.workers.get_mut(&worker_id) {
            let _ = worker.client.erase_slot(slot_id);
        }

        if let Some(session) = self.sessions.get_mut(&session_id) {
            session.release_lease();
            session.phase = SessionPhase::Suspended {
                envelope_id: env_id.clone(),
                envelope_sha256: sha,
            };
        }

        self.counters.suspends_completed += 1;
        self.counters.envelope_bytes_saved += n_bytes as u64;
        self.events.push(ControlEvent::Suspended {
            session_id,
            envelope_id: env_id.clone(),
            envelope_sha256: sha,
            bytes: n_bytes,
        });
        Ok((env_id, sha))
    }

    fn requeue_unstarted_session(&mut self, session_id: SessionId) {
        if let Some(mut session) = self.sessions.remove(&session_id) {
            if let Some((w_id, slot_id)) = session.active_location() {
                let w_id = w_id.to_string();
                if let Some(w) = self.workers.get_mut(&w_id) {
                    let _ = w.client.cancel_slot(slot_id);
                    let _ = w.client.erase_slot(slot_id);
                }
            }
            session.release_lease();
            self.queued_requests.push(AdmissionRequest {
                session_id: session.session_id,
                branch_id: session.branch_id,
                class: session.class,
                prompt_tokens: session.prompt_tokens,
                max_tokens: session.max_tokens,
                rng_seed: session.rng_seed,
                sampler_config_sha256: session.sampler_config_sha256,
                estimated_power_watts: session.estimated_power_watts,
                preferred_worker: None,
            });
        }
    }

    fn resume_session(
        &mut self,
        session_id: SessionId,
        target_worker: Option<&str>,
        policy_override: Option<RestorePolicy>,
    ) -> Result<(), String> {
        let (
            envelope_id,
            est_power,
            materialized_prompt_digest,
            prompt_processed,
            total_prompt_len,
            rng_seed,
            sampler_cfg,
        ) = {
            let session = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| format!("session {session_id} not found"))?;
            let env_id = match &session.phase {
                SessionPhase::Suspended { envelope_id, .. } => envelope_id.clone(),
                other => {
                    return Err(format!(
                        "session {session_id} cannot resume from phase {other:?}"
                    ));
                }
            };
            (
                env_id,
                session.estimated_power_watts,
                session.materialized_prompt_digest(),
                session.prompt_processed,
                session.prompt_tokens.len(),
                session.rng_seed,
                session.sampler_config_sha256,
            )
        };

        let env = self
            .envelope_store
            .load_envelope(&envelope_id)
            .map_err(|e| e.to_string())?;
        if env.header.receipt.n_prompt_tokens as usize != prompt_processed {
            return Err(format!(
                "envelope n_prompt_tokens {} != session prompt_processed {}",
                env.header.receipt.n_prompt_tokens, prompt_processed
            ));
        }
        let env_len = self
            .envelope_store
            .get_bytes(&envelope_id)
            .map(|e| e.bytes.len())
            .unwrap_or(0);

        let mut policy = policy_override.unwrap_or_else(|| self.cfg.default_restore_policy.clone());
        if policy.expected_prompt_digest.is_none() {
            policy.expected_prompt_digest = Some(materialized_prompt_digest);
        }
        if policy.expected_rng_seed.is_none() {
            policy.expected_rng_seed = Some(rng_seed);
        }
        if policy.expected_sampler_config.is_none() {
            policy.expected_sampler_config = Some(sampler_cfg);
        }

        let reserve_tokens = total_prompt_len.max(env.tokens.len()).max(1);
        let (worker_id, lease) = self.acquire_worker_for_envelope(
            target_worker,
            &env,
            &policy,
            reserve_tokens,
            est_power,
        )?;
        let slot_id = lease.slot_id();

        let restore_res = {
            let w = self.workers.get_mut(&worker_id).unwrap();
            w.client.restore_slot_envelope(slot_id, &env, &policy)
        };
        if let Err(err) = restore_res {
            drop(lease); // RAII release on failed restore
            self.counters.worker_errors += 1;
            return Err(err.to_string());
        }

        if let Some(session) = self.sessions.get_mut(&session_id) {
            session.lease = Some(lease);
            session.pos_next = env.header.receipt.pos_next;
            session.pending_y0 = if env.has_y0() {
                Some(env.header.receipt.y0)
            } else {
                None
            };
            session.rng_step = env.header.receipt.rng_step;
            let next_phase = if session.prompt_processed < session.prompt_tokens.len() {
                SessionPhase::Prefilling {
                    worker_id: worker_id.clone(),
                    slot_id,
                }
            } else {
                SessionPhase::Decoding {
                    worker_id: worker_id.clone(),
                    slot_id,
                }
            };
            session.phase = next_phase;
        }

        let still_referenced = self.sessions.values().any(|s| {
            matches!(&s.phase, SessionPhase::Suspended { envelope_id: id, .. } if id == &envelope_id)
        });
        if !still_referenced {
            self.envelope_store.remove(&envelope_id);
        }

        self.counters.resumes_completed += 1;
        self.counters.envelope_bytes_restored += env_len as u64;
        self.events.push(ControlEvent::Resumed {
            session_id,
            worker_id,
            slot_id,
        });
        Ok(())
    }

    fn branch_session(
        &mut self,
        source_session_id: SessionId,
        new_session_id: SessionId,
        new_branch_id: BranchId,
        new_max_tokens: Option<u32>,
        new_rng_seed: Option<u32>,
    ) -> Result<(), String> {
        if self.sessions.contains_key(&new_session_id) {
            return Err(format!(
                "branch target session {new_session_id} already exists"
            ));
        }
        let (src_env_id, src_clone) = {
            let src = self
                .sessions
                .get(&source_session_id)
                .ok_or_else(|| format!("source session {source_session_id} not found"))?;
            let env_id = match &src.phase {
                SessionPhase::Suspended { envelope_id, .. } => envelope_id.clone(),
                other => {
                    return Err(format!(
                        "source session {source_session_id} must be Suspended to branch (phase {other:?})"
                    ));
                }
            };
            (
                env_id,
                (
                    src.class,
                    src.prompt_tokens.clone(),
                    src.prompt_token_digest,
                    src.prompt_processed,
                    src.decoded_tokens.clone(),
                    src.pending_y0,
                    src.pos_next,
                    src.max_tokens,
                    src.rng_seed,
                    src.rng_step,
                    src.sampler_config_sha256,
                    src.estimated_power_watts,
                ),
            )
        };

        let mut parent_env = self
            .envelope_store
            .load_envelope(&src_env_id)
            .map_err(|e| e.to_string())?;
        let mut child_env = parent_env
            .branch(new_session_id, new_branch_id)
            .map_err(|e| e.to_string())?;
        if let Some(seed) = new_rng_seed {
            child_env.header.receipt.rng_seed = seed;
            child_env.finalize().map_err(|e| e.to_string())?;
        }
        let parent_sha = child_env.header.parent_envelope_sha256;
        let child_env_id = format!("s{new_session_id}-b{new_branch_id}");
        let (child_sha, n_bytes) = self
            .envelope_store
            .put(child_env_id.clone(), &mut child_env)
            .map_err(|e| e.to_string())?;

        let (
            class,
            prompt_tokens,
            prompt_token_digest,
            prompt_processed,
            decoded_tokens,
            pending_y0,
            pos_next,
            old_max_tokens,
            old_rng_seed,
            rng_step,
            sampler_config_sha256,
            estimated_power_watts,
        ) = src_clone;

        self.sessions.insert(
            new_session_id,
            SessionRecord {
                session_id: new_session_id,
                branch_id: new_branch_id,
                class,
                phase: SessionPhase::Suspended {
                    envelope_id: child_env_id.clone(),
                    envelope_sha256: child_sha,
                },
                prompt_tokens,
                prompt_token_digest,
                prompt_processed,
                decoded_tokens,
                pending_y0,
                pos_next,
                max_tokens: new_max_tokens.unwrap_or(old_max_tokens),
                rng_seed: new_rng_seed.unwrap_or(old_rng_seed),
                rng_step,
                sampler_config_sha256,
                estimated_power_watts,
                parent_envelope_sha256: parent_sha,
                lease: None,
            },
        );
        self.counters.branches_created += 1;
        self.counters.envelope_bytes_saved += n_bytes as u64;
        self.events.push(ControlEvent::Branched {
            source_session_id,
            new_session_id,
            branch_id: new_branch_id,
            envelope_id: child_env_id,
            parent_envelope_sha256: parent_sha,
        });
        Ok(())
    }

    fn handoff_session(
        &mut self,
        session_id: SessionId,
        target_worker: &str,
        policy_override: Option<RestorePolicy>,
    ) {
        let Some((
            from_worker,
            from_slot,
            meta,
            est_power,
            materialized_prompt_digest,
            prompt_processed,
            total_prompt_len,
            rng_seed,
            sampler_cfg,
        )) = self.sessions.get(&session_id).and_then(|s| {
            s.active_location().map(|(w, slot)| {
                (
                    w.to_string(),
                    slot,
                    SaveEnvelopeMeta {
                        receipt: s.build_receipt(false, StopReason::None),
                        has_y0: s.pending_y0.is_some(),
                        finished: false,
                        parent_envelope_sha256: s.parent_envelope_sha256,
                    },
                    s.estimated_power_watts,
                    s.materialized_prompt_digest(),
                    s.prompt_processed,
                    s.prompt_tokens.len(),
                    s.rng_seed,
                    s.sampler_config_sha256,
                )
            })
        })
        else {
            self.events.push(ControlEvent::HandoffRejected {
                session_id,
                target_worker: target_worker.to_string(),
                error: "session is not active".to_string(),
            });
            return;
        };

        let Some(dst_worker) = self.workers.get(target_worker) else {
            self.counters.handoffs_failed_validation += 1;
            self.events.push(ControlEvent::HandoffRejected {
                session_id,
                target_worker: target_worker.to_string(),
                error: format!("target worker '{target_worker}' not registered"),
            });
            return;
        };
        if dst_worker.draining {
            self.counters.handoffs_failed_capacity += 1;
            self.events.push(ControlEvent::HandoffRejected {
                session_id,
                target_worker: target_worker.to_string(),
                error: format!("target worker '{target_worker}' is draining"),
            });
            return;
        }

        let env = match self
            .workers
            .get_mut(&from_worker)
            .unwrap()
            .client
            .save_slot_envelope(from_slot, &meta)
        {
            Ok(e) => e,
            Err(err) => {
                self.counters.worker_errors += 1;
                self.events.push(ControlEvent::HandoffRejected {
                    session_id,
                    target_worker: target_worker.to_string(),
                    error: err.to_string(),
                });
                return;
            }
        };

        if env.header.receipt.n_prompt_tokens as usize != prompt_processed {
            self.counters.handoffs_failed_validation += 1;
            self.events.push(ControlEvent::HandoffRejected {
                session_id,
                target_worker: target_worker.to_string(),
                error: format!(
                    "envelope n_prompt_tokens {} != session prompt_processed {}",
                    env.header.receipt.n_prompt_tokens, prompt_processed
                ),
            });
            return;
        }

        let mut policy = policy_override.unwrap_or_else(|| self.cfg.default_restore_policy.clone());
        if policy.expected_prompt_digest.is_none() {
            policy.expected_prompt_digest = Some(materialized_prompt_digest);
        }
        if policy.expected_rng_seed.is_none() {
            policy.expected_rng_seed = Some(rng_seed);
        }
        if policy.expected_sampler_config.is_none() {
            policy.expected_sampler_config = Some(sampler_cfg);
        }

        // Fail-closed pre-validation BEFORE touching destination capacity or source slot!
        let dst_target = self.workers[target_worker].client.expected_target().clone();
        if let Err(err) = env.validate(&dst_target, &policy) {
            self.counters.handoffs_failed_validation += 1;
            self.events.push(ControlEvent::HandoffRejected {
                session_id,
                target_worker: target_worker.to_string(),
                error: err.to_string(),
            });
            return;
        }

        // Acquire destination lease before releasing source slot (if handoff fails capacity, source stays intact!).
        let pages_needed = self.workers[target_worker]
            .pool
            .pages_for_tokens(total_prompt_len.max(env.tokens.len()).max(1));
        let dst_lease =
            match self.workers[target_worker]
                .pool
                .try_acquire(pages_needed, est_power, None)
            {
                Ok(l) => l,
                Err(err) => {
                    self.counters.handoffs_failed_capacity += 1;
                    self.events.push(ControlEvent::HandoffRejected {
                        session_id,
                        target_worker: target_worker.to_string(),
                        error: err.to_string(),
                    });
                    return;
                }
            };
        let to_slot = dst_lease.slot_id();

        let restore_res = self
            .workers
            .get_mut(target_worker)
            .unwrap()
            .client
            .restore_slot_envelope(to_slot, &env, &policy);
        if let Err(err) = restore_res {
            drop(dst_lease);
            self.counters.handoffs_failed_validation += 1;
            self.events.push(ControlEvent::HandoffRejected {
                session_id,
                target_worker: target_worker.to_string(),
                error: err.to_string(),
            });
            return;
        }

        let env_bytes_len = env.encoded_len_estimate() as u64;
        if let Some(src_w) = self.workers.get_mut(&from_worker) {
            let _ = src_w.client.erase_slot(from_slot);
        }
        if let Some(session) = self.sessions.get_mut(&session_id) {
            // Replace old lease (dropping old lease atomically releases source slot/KV/power!).
            session.lease = Some(dst_lease);
            session.phase = if session.prompt_processed < session.prompt_tokens.len() {
                SessionPhase::Prefilling {
                    worker_id: target_worker.to_string(),
                    slot_id: to_slot,
                }
            } else {
                SessionPhase::Decoding {
                    worker_id: target_worker.to_string(),
                    slot_id: to_slot,
                }
            };
        }

        self.counters.handoffs_completed += 1;
        self.counters.envelope_bytes_saved += env_bytes_len;
        self.counters.envelope_bytes_restored += env_bytes_len;
        self.events.push(ControlEvent::HandoffCompleted {
            session_id,
            from_worker,
            to_worker: target_worker.to_string(),
            to_slot,
        });
    }

    fn pull_and_admit_requests(&mut self) {
        if self.thermal_stopped {
            return;
        }

        while let Some(req) = self.admission.try_pop() {
            if self.pending_cancellations.remove(&req.session_id) {
                self.counters.cancellations_queued += 1;
                self.events.push(ControlEvent::Cancelled {
                    session_id: req.session_id,
                    was_active: false,
                });
                continue;
            }
            self.queued_requests.push(req);
        }

        if self.queued_requests.is_empty() {
            return;
        }

        // Stable sort admits Interactive ahead of Background while preserving exact FIFO arrival order.
        self.queued_requests.sort_by_key(|r| r.class);

        let mut remaining = Vec::new();
        let pending = std::mem::take(&mut self.queued_requests);
        for req in pending {
            if self.sessions.contains_key(&req.session_id) {
                continue;
            }
            if req.prompt_tokens.is_empty() {
                let mut rec = SessionRecord::from_request(req);
                rec.phase = SessionPhase::Failed {
                    error: "empty prompt_tokens rejected".to_string(),
                };
                self.sessions.insert(rec.session_id, rec);
                continue;
            }
            match self.try_admit_one(&req) {
                Ok((worker_id, lease)) => {
                    let slot_id = lease.slot_id();
                    let mut rec = SessionRecord::from_request(req);
                    rec.phase = SessionPhase::Prefilling { worker_id, slot_id };
                    rec.lease = Some(lease);
                    self.sessions.insert(rec.session_id, rec);
                    self.counters.admissions_accepted += 1;
                }
                Err(LeaseError::ThermalPowerStopped(_))
                | Err(LeaseError::SoftThermalThrottle(_)) => {
                    self.counters.admissions_rejected_thermal += 1;
                    self.counters.admissions_deferred += 1;
                    remaining.push(req);
                }
                Err(_) => {
                    self.counters.admissions_rejected_capacity += 1;
                    self.counters.admissions_deferred += 1;
                    remaining.push(req);
                }
            }
        }
        self.queued_requests = remaining;
    }

    fn try_admit_one(
        &self,
        req: &AdmissionRequest,
    ) -> Result<(String, crate::lease::CapacityLease), LeaseError> {
        let mut last_err = LeaseError::NoFreeSlot;
        let candidate_ids: Vec<String> = match &req.preferred_worker {
            Some(pref) => self
                .workers
                .get(pref)
                .filter(|w| !w.draining)
                .map(|_| vec![pref.clone()])
                .unwrap_or_default(),
            None => self
                .workers
                .iter()
                .filter(|(_, w)| !w.draining)
                .map(|(id, _)| id.clone())
                .collect(),
        };

        for worker_id in candidate_ids {
            let w = &self.workers[&worker_id];
            let pages = w.pool.pages_for_tokens(req.prompt_tokens.len().max(1));
            match w.pool.try_acquire(pages, req.estimated_power_watts, None) {
                Ok(lease) => return Ok((worker_id, lease)),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn acquire_worker_for_envelope(
        &self,
        preferred: Option<&str>,
        env: &crate::envelope::StateEnvelope,
        policy: &RestorePolicy,
        reserve_tokens: usize,
        est_power: f64,
    ) -> Result<(String, crate::lease::CapacityLease), String> {
        let candidates: Vec<&String> = match preferred {
            Some(p) => self
                .workers
                .get_key_value(p)
                .filter(|(_, w)| !w.draining)
                .map(|(k, _)| vec![k])
                .unwrap_or_default(),
            None => self
                .workers
                .iter()
                .filter(|(_, w)| !w.draining)
                .map(|(k, _)| k)
                .collect(),
        };

        let mut saw_compatible = false;
        let mut last_err = "no eligible worker available for resume".to_string();
        for id in candidates {
            let w = &self.workers[id];
            if let Err(err) = env.validate(w.client.expected_target(), policy) {
                if !saw_compatible {
                    last_err = err.to_string();
                }
                continue;
            }
            saw_compatible = true;
            let pages_needed = w.pool.pages_for_tokens(reserve_tokens.max(1));
            match w.pool.try_acquire(pages_needed, est_power, None) {
                Ok(lease) => return Ok((id.clone(), lease)),
                Err(err) => last_err = err.to_string(),
            }
        }
        Err(last_err)
    }

    fn step_active_sessions(&mut self) {
        let mut active_ids: Vec<(RequestClass, SessionId)> = self
            .sessions
            .values()
            .filter(|s| s.is_active())
            .map(|s| (s.class, s.session_id))
            .collect();
        active_ids.sort();

        for (_, session_id) in active_ids {
            let phase = self.sessions[&session_id].phase.clone();
            match phase {
                SessionPhase::Prefilling { worker_id, slot_id } => {
                    self.step_prefill(session_id, &worker_id, slot_id);
                }
                SessionPhase::Decoding { worker_id, slot_id } => {
                    self.step_decode(session_id, &worker_id, slot_id);
                }
                _ => {}
            }
        }
    }

    fn step_prefill(&mut self, session_id: SessionId, worker_id: &str, slot_id: u32) {
        let (chunk, pos_start, is_final_chunk, rng_seed, rng_step, max_tokens) = {
            let s = &self.sessions[&session_id];
            let rem = s.prompt_tokens.len().saturating_sub(s.prompt_processed);
            let take = rem.min(self.cfg.prefill_chunk_tokens.max(1));
            let slice = s.prompt_tokens[s.prompt_processed..s.prompt_processed + take].to_vec();
            let is_final = s.prompt_processed + take >= s.prompt_tokens.len();
            (
                slice,
                s.pos_next,
                is_final,
                s.rng_seed,
                s.rng_step,
                s.max_tokens,
            )
        };

        let req = WorkerStepRequest::PrefillChunk {
            tokens: chunk,
            pos_start,
            sample_y0: is_final_chunk && max_tokens > 0,
            rng_seed,
            rng_step,
            max_tokens,
        };

        let res = self
            .workers
            .get_mut(worker_id)
            .unwrap()
            .client
            .step_slot(slot_id, &req);

        match res {
            Ok(out) => {
                self.counters.prefill_steps += 1;
                self.counters.tokens_prefilled += out.tokens_evaluated as u64;
                let s = self.sessions.get_mut(&session_id).unwrap();
                s.prompt_processed += out.tokens_evaluated;
                s.pos_next += out.tokens_evaluated as i32;
                if let Some(y0) = out.sampled_token {
                    s.decoded_tokens.push(y0);
                    s.pending_y0 = Some(y0);
                    s.rng_step += 1;
                    self.counters.tokens_decoded += 1;
                }
                if out.finished || (is_final_chunk && max_tokens == 0) {
                    if let Some(w) = self.workers.get_mut(worker_id) {
                        let _ = w.client.erase_slot(slot_id);
                    }
                    s.release_lease();
                    s.phase = SessionPhase::Completed {
                        stop_reason: if out.finished {
                            out.stop_reason
                        } else {
                            StopReason::LimitToken
                        },
                    };
                } else if is_final_chunk {
                    s.phase = SessionPhase::Decoding {
                        worker_id: worker_id.to_string(),
                        slot_id,
                    };
                }
            }
            Err(err) => {
                self.counters.worker_errors += 1;
                if let Some(w) = self.workers.get_mut(worker_id) {
                    let _ = w.client.erase_slot(slot_id);
                }
                let s = self.sessions.get_mut(&session_id).unwrap();
                s.release_lease();
                s.phase = SessionPhase::Failed {
                    error: err.to_string(),
                };
            }
        }
    }

    fn step_decode(&mut self, session_id: SessionId, worker_id: &str, slot_id: u32) {
        // Ensure KV page lease covers the token we are about to evaluate into KV.
        let need_pages = {
            let s = &self.sessions[&session_id];
            let next_kv_len = (s.pos_next.max(0) as usize) + 1;
            self.workers[worker_id].pool.pages_for_tokens(next_kv_len)
        };
        let grow_err = {
            let s = self.sessions.get_mut(&session_id).unwrap();
            if let Some(lease) = s.lease.as_mut() {
                if need_pages > lease.kv_pages() {
                    lease.try_grow_kv_pages(need_pages - lease.kv_pages()).err()
                } else {
                    None
                }
            } else {
                Some(LeaseError::NoFreeSlot)
            }
        };
        if grow_err.is_some() {
            // KV pool saturated: suspend cleanly to host RAM, or fail-closed LimitContext if RAM is full.
            if self.suspend_session(session_id, None).is_err() {
                if let Some(w) = self.workers.get_mut(worker_id) {
                    let _ = w.client.erase_slot(slot_id);
                }
                if let Some(s) = self.sessions.get_mut(&session_id) {
                    s.release_lease();
                    s.phase = SessionPhase::Completed {
                        stop_reason: StopReason::LimitContext,
                    };
                }
            }
            return;
        }

        let (input_token, pos, rng_seed, rng_step, decoded_so_far, max_tokens) = {
            let s = &self.sessions[&session_id];
            let Some(y0) = s.pending_y0 else {
                // Fail closed instead of leaking the slot/KV/power lease forever.
                if let Some(w) = self.workers.get_mut(worker_id) {
                    let _ = w.client.erase_slot(slot_id);
                }
                if let Some(s) = self.sessions.get_mut(&session_id) {
                    s.release_lease();
                    s.phase = SessionPhase::Failed {
                        error: "decoding session missing pending y0 token".to_string(),
                    };
                }
                return;
            };
            (
                y0,
                s.pos_next,
                s.rng_seed,
                s.rng_step,
                s.decoded_tokens.len() as u32,
                s.max_tokens,
            )
        };

        let req = WorkerStepRequest::DecodeToken {
            input_token,
            pos,
            rng_seed,
            rng_step,
            decoded_so_far,
            max_tokens,
        };

        let res = self
            .workers
            .get_mut(worker_id)
            .unwrap()
            .client
            .step_slot(slot_id, &req);

        match res {
            Ok(out) => {
                self.counters.decode_steps += 1;
                let s = self.sessions.get_mut(&session_id).unwrap();
                s.pos_next += out.tokens_evaluated as i32;
                if let Some(tok) = out.sampled_token {
                    s.decoded_tokens.push(tok);
                    s.pending_y0 = Some(tok);
                    s.rng_step += 1;
                    self.counters.tokens_decoded += 1;
                } else {
                    s.pending_y0 = None;
                }
                if out.finished {
                    if let Some(w) = self.workers.get_mut(worker_id) {
                        let _ = w.client.erase_slot(slot_id);
                    }
                    s.release_lease();
                    s.phase = SessionPhase::Completed {
                        stop_reason: out.stop_reason,
                    };
                }
            }
            Err(err) => {
                self.counters.worker_errors += 1;
                if let Some(w) = self.workers.get_mut(worker_id) {
                    let _ = w.client.erase_slot(slot_id);
                }
                let s = self.sessions.get_mut(&session_id).unwrap();
                s.release_lease();
                s.phase = SessionPhase::Failed {
                    error: err.to_string(),
                };
            }
        }
    }

    fn refresh_gauges(&mut self) {
        let active = self.sessions.values().filter(|s| s.is_active()).count() as u32;
        let suspended = self
            .sessions
            .values()
            .filter(|s| matches!(s.phase, SessionPhase::Suspended { .. }))
            .count() as u32;
        self.counters
            .record_active_gauge(active, suspended, self.envelope_store.used_bytes());
    }
}
