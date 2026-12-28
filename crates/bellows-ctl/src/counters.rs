//! Infire-style `BatcherCounters` diagnostics for `bellows-ctl`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BatcherCounters {
    // Admission & backpressure
    pub admissions_submitted: u64,
    pub admissions_accepted: u64,
    pub admissions_rejected_full: u64,
    pub admissions_rejected_capacity: u64,
    pub admissions_rejected_thermal: u64,
    pub admissions_deferred: u64,

    // Control plane & preemption
    pub control_commands_received: u64,
    pub control_commands_drained: u64,
    pub cancellations_queued: u64,
    pub cancellations_active: u64,
    pub cancellations_suspended: u64,
    pub suspends_completed: u64,
    pub resumes_completed: u64,
    pub branches_created: u64,
    pub handoffs_completed: u64,
    pub handoffs_failed_validation: u64,
    pub handoffs_failed_capacity: u64,

    // Thermal / AppleSMC guardrails
    pub telemetry_samples_observed: u64,
    pub soft_throttles_seen: u64,
    pub thermal_stops_triggered: u64,
    pub thermal_resumes_cleared: u64,
    pub safety_violations_seen: u64,

    // Step / token / S1 envelope throughput
    pub scheduler_ticks: u64,
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub tokens_prefilled: u64,
    pub tokens_decoded: u64,
    pub envelope_bytes_saved: u64,
    pub envelope_bytes_restored: u64,
    pub worker_errors: u64,

    // Live and peak gauges
    pub active_sessions: u32,
    pub peak_active_sessions: u32,
    pub suspended_sessions: u32,
    pub envelope_store_bytes: usize,
    pub peak_envelope_store_bytes: usize,
    pub last_rail_w: Option<f64>,
    pub last_max_temp_c: Option<f64>,
}

impl BatcherCounters {
    pub fn record_active_gauge(&mut self, active: u32, suspended: u32, store_bytes: usize) {
        self.active_sessions = active;
        if active > self.peak_active_sessions {
            self.peak_active_sessions = active;
        }
        self.suspended_sessions = suspended;
        self.envelope_store_bytes = store_bytes;
        if store_bytes > self.peak_envelope_store_bytes {
            self.peak_envelope_store_bytes = store_bytes;
        }
    }
}
