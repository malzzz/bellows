//! RAII capacity leases across slots, KV pages, and AppleSMC power/thermal budgets.
//!
//! Dropping a `CapacityLease` (normal completion, cancellation, error, or panic)
//! atomically returns its slot ID, KV pages, and committed power budget to the pool.

use bellows_hw::{
    DEFAULT_MAX_RAIL_W, DEFAULT_MAX_TEMP_C, DEFAULT_MIN_RAIL_W, DEFAULT_MIN_VRAM_FREE_BYTES,
    SafetyLimits, SafetyViolation, SmcTelemetry, VegaDieTelemetry, evaluate_safety,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PowerThermalBudget {
    /// Hard MacPro7,1 AppleSMC safety limits (default 1120 W / 82 C / 2.25 GiB free VRAM).
    pub hard_limits: SafetyLimits,
    /// Soft rail admission ceiling below the hard stop so new work pauses before tripping.
    pub soft_admit_max_power_w: f64,
    /// Soft thermal admission ceiling below the hard stop.
    pub soft_admit_max_temp_c: f64,
    /// Hysteresis rail threshold required to clear a latched thermal/power stop.
    pub cool_resume_power_w: f64,
    /// Hysteresis thermal threshold required to clear a latched thermal/power stop.
    pub cool_resume_temp_c: f64,
    /// Aggregate synthetic power budget (watts) available for concurrent admission leases.
    pub max_reserved_power_w: f64,
}

impl Default for PowerThermalBudget {
    fn default() -> Self {
        Self {
            hard_limits: SafetyLimits {
                min_rail_w: DEFAULT_MIN_RAIL_W,
                max_rail_w: DEFAULT_MAX_RAIL_W,
                max_temp_c: DEFAULT_MAX_TEMP_C,
                min_vram_free_bytes: DEFAULT_MIN_VRAM_FREE_BYTES,
            },
            soft_admit_max_power_w: 1020.0,
            soft_admit_max_temp_c: 77.0,
            cool_resume_power_w: 800.0,
            cool_resume_temp_c: 70.0,
            max_reserved_power_w: 900.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CapacityConfig {
    pub worker_id: String,
    pub max_slots: u32,
    pub max_kv_pages: u32,
    pub page_size_tokens: u32,
    pub power_thermal: PowerThermalBudget,
}

impl CapacityConfig {
    pub fn pages_for_tokens(&self, tokens: usize) -> u32 {
        let page = self.page_size_tokens.max(1) as usize;
        if tokens == 0 {
            return 1;
        }
        tokens.div_ceil(page) as u32
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LeaseError {
    ThermalPowerStopped(String),
    SoftThermalThrottle(String),
    NoFreeSlot,
    InsufficientKvPages { requested: u32, available: u32 },
    InsufficientPowerBudget { requested_w: f64, available_w: f64 },
    InvalidRequest(String),
}

impl fmt::Display for LeaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ThermalPowerStopped(r) => write!(f, "thermal/power stop latched: {r}"),
            Self::SoftThermalThrottle(r) => write!(f, "soft thermal/power throttle: {r}"),
            Self::NoFreeSlot => write!(f, "no free worker slot available"),
            Self::InsufficientKvPages {
                requested,
                available,
            } => write!(
                f,
                "insufficient KV pages: requested {requested}, available {available}"
            ),
            Self::InsufficientPowerBudget {
                requested_w,
                available_w,
            } => write!(
                f,
                "insufficient power budget: requested {requested_w:.1}W, available {available_w:.1}W"
            ),
            Self::InvalidRequest(msg) => write!(f, "invalid lease request: {msg}"),
        }
    }
}

impl std::error::Error for LeaseError {}

#[derive(Clone, Debug, PartialEq)]
pub enum TelemetryDecision {
    Healthy,
    SoftThrottle { reason: String },
    HardStop { violations: Vec<SafetyViolation> },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CapacitySnapshot {
    pub worker_id: String,
    pub max_slots: u32,
    pub active_slots: u32,
    pub peak_active_slots: u32,
    pub max_kv_pages: u32,
    pub reserved_kv_pages: u32,
    pub peak_kv_pages: u32,
    pub max_reserved_power_w: f64,
    pub reserved_power_w: f64,
    pub thermal_power_tripped: bool,
    pub soft_throttled: bool,
    pub last_rail_w: Option<f64>,
    pub last_max_temp_c: Option<f64>,
}

#[derive(Debug)]
struct CapacityInner {
    cfg: CapacityConfig,
    free_slots: BTreeSet<u32>,
    reserved_kv_pages: u32,
    reserved_power_w: f64,
    peak_active_slots: u32,
    peak_kv_pages: u32,
    thermal_power_tripped: bool,
    trip_reason: Option<String>,
    soft_throttled: bool,
    soft_reason: Option<String>,
    last_rail_w: Option<f64>,
    last_max_temp_c: Option<f64>,
}

/// Shared worker capacity pool issuing atomic RAII `CapacityLease` guards.
#[derive(Clone, Debug)]
pub struct CapacityPool {
    inner: Arc<Mutex<CapacityInner>>,
}

impl CapacityPool {
    pub fn new(cfg: CapacityConfig) -> Self {
        assert!(cfg.max_slots > 0, "max_slots must be > 0");
        assert!(cfg.max_kv_pages > 0, "max_kv_pages must be > 0");
        assert!(cfg.page_size_tokens > 0, "page_size_tokens must be > 0");
        let free_slots: BTreeSet<u32> = (0..cfg.max_slots).collect();
        Self {
            inner: Arc::new(Mutex::new(CapacityInner {
                cfg,
                free_slots,
                reserved_kv_pages: 0,
                reserved_power_w: 0.0,
                peak_active_slots: 0,
                peak_kv_pages: 0,
                thermal_power_tripped: false,
                trip_reason: None,
                soft_throttled: false,
                soft_reason: None,
                last_rail_w: None,
                last_max_temp_c: None,
            })),
        }
    }

    pub fn config(&self) -> CapacityConfig {
        self.inner
            .lock()
            .expect("capacity mutex poisoned")
            .cfg
            .clone()
    }

    pub fn pages_for_tokens(&self, tokens: usize) -> u32 {
        self.inner
            .lock()
            .expect("capacity mutex poisoned")
            .cfg
            .pages_for_tokens(tokens)
    }

    pub fn snapshot(&self) -> CapacitySnapshot {
        let g = self.inner.lock().expect("capacity mutex poisoned");
        let active_slots = g.cfg.max_slots - g.free_slots.len() as u32;
        CapacitySnapshot {
            worker_id: g.cfg.worker_id.clone(),
            max_slots: g.cfg.max_slots,
            active_slots,
            peak_active_slots: g.peak_active_slots,
            max_kv_pages: g.cfg.max_kv_pages,
            reserved_kv_pages: g.reserved_kv_pages,
            peak_kv_pages: g.peak_kv_pages,
            max_reserved_power_w: g.cfg.power_thermal.max_reserved_power_w,
            reserved_power_w: g.reserved_power_w,
            thermal_power_tripped: g.thermal_power_tripped,
            soft_throttled: g.soft_throttled,
            last_rail_w: g.last_rail_w,
            last_max_temp_c: g.last_max_temp_c,
        }
    }

    /// Evaluate live MacPro7,1 AppleSMC + Vega ioreg telemetry against hard and soft limits.
    pub fn observe_telemetry(
        &self,
        smc: &SmcTelemetry,
        dies: &[VegaDieTelemetry],
    ) -> TelemetryDecision {
        let mut g = self.inner.lock().expect("capacity mutex poisoned");
        g.last_rail_w = smc.max_rail_w();
        g.last_max_temp_c = smc.max_temp_c();

        if let Err(violations) = evaluate_safety(smc, dies, &g.cfg.power_thermal.hard_limits) {
            let summary = violations
                .iter()
                .map(|v| format!("{}:{}", v.kind, v.detail))
                .collect::<Vec<_>>()
                .join("; ");
            g.thermal_power_tripped = true;
            g.trip_reason = Some(summary);
            g.soft_throttled = true;
            g.soft_reason = g.trip_reason.clone();
            return TelemetryDecision::HardStop { violations };
        }

        let rail = g.last_rail_w.unwrap_or(0.0);
        let temp = g.last_max_temp_c.unwrap_or(0.0);
        if rail >= g.cfg.power_thermal.soft_admit_max_power_w {
            let reason = format!(
                "rail {rail:.1}W >= soft ceiling {:.1}W",
                g.cfg.power_thermal.soft_admit_max_power_w
            );
            g.soft_throttled = true;
            g.soft_reason = Some(reason.clone());
            return TelemetryDecision::SoftThrottle { reason };
        }
        if temp >= g.cfg.power_thermal.soft_admit_max_temp_c {
            let reason = format!(
                "temp {temp:.1}C >= soft ceiling {:.1}C",
                g.cfg.power_thermal.soft_admit_max_temp_c
            );
            g.soft_throttled = true;
            g.soft_reason = Some(reason.clone());
            return TelemetryDecision::SoftThrottle { reason };
        }

        if g.thermal_power_tripped {
            let reason = g
                .trip_reason
                .clone()
                .unwrap_or_else(|| "thermal/power stop latched pending cooldown".to_string());
            g.soft_throttled = true;
            g.soft_reason = Some(reason.clone());
            return TelemetryDecision::SoftThrottle { reason };
        }

        g.soft_throttled = false;
        g.soft_reason = None;
        TelemetryDecision::Healthy
    }

    pub fn latch_thermal_power_stop(&self, reason: impl Into<String>) {
        let mut g = self.inner.lock().expect("capacity mutex poisoned");
        g.thermal_power_tripped = true;
        g.trip_reason = Some(reason.into());
    }

    /// Read-only check for whether cooled telemetry satisfies hysteresis targets.
    pub fn can_clear_thermal_stop(
        &self,
        smc: &SmcTelemetry,
        dies: &[VegaDieTelemetry],
    ) -> Result<(), String> {
        let g = self.inner.lock().expect("capacity mutex poisoned");
        if let Err(violations) = evaluate_safety(smc, dies, &g.cfg.power_thermal.hard_limits) {
            return Err(format!("hard safety still violated: {violations:?}"));
        }
        let rail = smc.max_rail_w().unwrap_or(f64::INFINITY);
        let temp = smc.max_temp_c().unwrap_or(f64::INFINITY);
        if rail > g.cfg.power_thermal.cool_resume_power_w {
            return Err(format!(
                "rail {rail:.1}W > cool_resume {:.1}W",
                g.cfg.power_thermal.cool_resume_power_w
            ));
        }
        if temp > g.cfg.power_thermal.cool_resume_temp_c {
            return Err(format!(
                "temp {temp:.1}C > cool_resume {:.1}C",
                g.cfg.power_thermal.cool_resume_temp_c
            ));
        }
        Ok(())
    }

    /// Clear a latched thermal/power stop only after cooled telemetry meets hysteresis targets.
    pub fn try_clear_thermal_stop(
        &self,
        smc: &SmcTelemetry,
        dies: &[VegaDieTelemetry],
    ) -> Result<(), String> {
        let mut g = self.inner.lock().expect("capacity mutex poisoned");
        g.last_rail_w = smc.max_rail_w();
        g.last_max_temp_c = smc.max_temp_c();

        if let Err(violations) = evaluate_safety(smc, dies, &g.cfg.power_thermal.hard_limits) {
            return Err(format!("hard safety still violated: {violations:?}"));
        }
        let rail = g.last_rail_w.unwrap_or(f64::INFINITY);
        let temp = g.last_max_temp_c.unwrap_or(f64::INFINITY);
        if rail > g.cfg.power_thermal.cool_resume_power_w {
            return Err(format!(
                "rail {rail:.1}W > cool_resume {:.1}W",
                g.cfg.power_thermal.cool_resume_power_w
            ));
        }
        if temp > g.cfg.power_thermal.cool_resume_temp_c {
            return Err(format!(
                "temp {temp:.1}C > cool_resume {:.1}C",
                g.cfg.power_thermal.cool_resume_temp_c
            ));
        }
        g.thermal_power_tripped = false;
        g.trip_reason = None;
        g.soft_throttled = false;
        g.soft_reason = None;
        Ok(())
    }

    /// Atomically acquire a slot, KV pages, and power budget; returns RAII guard or zero mutation.
    pub fn try_acquire(
        &self,
        kv_pages: u32,
        power_watts: f64,
        preferred_slot: Option<u32>,
    ) -> Result<CapacityLease, LeaseError> {
        if kv_pages == 0 {
            return Err(LeaseError::InvalidRequest(
                "kv_pages must be > 0".to_string(),
            ));
        }
        if !power_watts.is_finite() || power_watts < 0.0 {
            return Err(LeaseError::InvalidRequest(
                "power_watts must be finite and >= 0".to_string(),
            ));
        }

        let mut g = self.inner.lock().expect("capacity mutex poisoned");
        if g.thermal_power_tripped {
            return Err(LeaseError::ThermalPowerStopped(
                g.trip_reason
                    .clone()
                    .unwrap_or_else(|| "thermal/power stop active".to_string()),
            ));
        }
        if g.soft_throttled {
            return Err(LeaseError::SoftThermalThrottle(
                g.soft_reason
                    .clone()
                    .unwrap_or_else(|| "soft thermal/power throttle active".to_string()),
            ));
        }

        let avail_pages = g.cfg.max_kv_pages.saturating_sub(g.reserved_kv_pages);
        if kv_pages > avail_pages {
            return Err(LeaseError::InsufficientKvPages {
                requested: kv_pages,
                available: avail_pages,
            });
        }

        let avail_power = (g.cfg.power_thermal.max_reserved_power_w - g.reserved_power_w).max(0.0);
        if power_watts > avail_power + 1e-6 {
            return Err(LeaseError::InsufficientPowerBudget {
                requested_w: power_watts,
                available_w: avail_power,
            });
        }

        let slot_id = match preferred_slot {
            Some(pref) if g.free_slots.contains(&pref) => pref,
            _ => *g.free_slots.iter().next().ok_or(LeaseError::NoFreeSlot)?,
        };

        g.free_slots.remove(&slot_id);
        g.reserved_kv_pages += kv_pages;
        g.reserved_power_w += power_watts;
        let active_slots = g.cfg.max_slots - g.free_slots.len() as u32;
        if active_slots > g.peak_active_slots {
            g.peak_active_slots = active_slots;
        }
        if g.reserved_kv_pages > g.peak_kv_pages {
            g.peak_kv_pages = g.reserved_kv_pages;
        }
        let worker_id = g.cfg.worker_id.clone();

        Ok(CapacityLease {
            pool: Arc::clone(&self.inner),
            worker_id,
            slot_id,
            kv_pages,
            power_watts,
        })
    }
}

/// RAII capacity guard; automatically releases slot, KV pages, and power budget on Drop.
#[derive(Debug)]
pub struct CapacityLease {
    pool: Arc<Mutex<CapacityInner>>,
    worker_id: String,
    slot_id: u32,
    kv_pages: u32,
    power_watts: f64,
}

impl CapacityLease {
    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    pub fn slot_id(&self) -> u32 {
        self.slot_id
    }

    pub fn kv_pages(&self) -> u32 {
        self.kv_pages
    }

    pub fn power_watts(&self) -> f64 {
        self.power_watts
    }

    /// Grow the lease's KV page reservation atomically as decode extends context.
    pub fn try_grow_kv_pages(&mut self, extra_pages: u32) -> Result<(), LeaseError> {
        if extra_pages == 0 {
            return Ok(());
        }
        let mut g = self.pool.lock().expect("capacity mutex poisoned");
        let avail = g.cfg.max_kv_pages.saturating_sub(g.reserved_kv_pages);
        if extra_pages > avail {
            return Err(LeaseError::InsufficientKvPages {
                requested: extra_pages,
                available: avail,
            });
        }
        g.reserved_kv_pages += extra_pages;
        self.kv_pages += extra_pages;
        if g.reserved_kv_pages > g.peak_kv_pages {
            g.peak_kv_pages = g.reserved_kv_pages;
        }
        Ok(())
    }

    /// Release excess KV pages while keeping at least 1 page reserved.
    pub fn shrink_kv_pages(&mut self, release_pages: u32) -> u32 {
        let actual = release_pages.min(self.kv_pages.saturating_sub(1));
        if actual == 0 {
            return 0;
        }
        let mut g = self.pool.lock().expect("capacity mutex poisoned");
        g.reserved_kv_pages = g.reserved_kv_pages.saturating_sub(actual);
        self.kv_pages -= actual;
        actual
    }
}

impl Drop for CapacityLease {
    fn drop(&mut self) {
        let mut g = match self.pool.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        g.free_slots.insert(self.slot_id);
        g.reserved_kv_pages = g.reserved_kv_pages.saturating_sub(self.kv_pages);
        if g.free_slots.len() == g.cfg.max_slots as usize {
            g.reserved_power_w = 0.0;
        } else {
            g.reserved_power_w = (g.reserved_power_w - self.power_watts).max(0.0);
        }
    }
}
