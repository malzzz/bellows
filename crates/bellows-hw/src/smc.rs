use serde::{Deserialize, Serialize};

use crate::vega::VegaDieTelemetry;

pub const GIB: u64 = 1 << 30;
pub const DEFAULT_MIN_RAIL_W: f64 = 100.0;
pub const DEFAULT_MAX_RAIL_W: f64 = 1120.0;
pub const DEFAULT_MAX_TEMP_C: f64 = 82.0;
pub const DEFAULT_MIN_VRAM_FREE_BYTES: u64 = (9 * GIB) / 4; // 2.25 GiB

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SmcTelemetry {
    pub pdtr_w: Option<f64>,
    pub pstr_w: Option<f64>,
    pub pg0r_w: Option<f64>,
    pub pg2r_w: Option<f64>,
    pub tg0d_c: Option<f64>,
    pub tg1d_c: Option<f64>,
    pub tg2d_c: Option<f64>,
    pub tg3d_c: Option<f64>,
    pub tg4d_c: Option<f64>,
    pub tg2p_c: Option<f64>,
    pub tg3p_c: Option<f64>,
    pub tg4p_c: Option<f64>,
    pub tg6p_c: Option<f64>,
    pub f0ac_rpm: Option<f64>,
    pub f1ac_rpm: Option<f64>,
    pub f2ac_rpm: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SafetyLimits {
    pub min_rail_w: f64,
    pub max_rail_w: f64,
    pub max_temp_c: f64,
    pub min_vram_free_bytes: u64,
}

impl Default for SafetyLimits {
    fn default() -> Self {
        Self {
            min_rail_w: DEFAULT_MIN_RAIL_W,
            max_rail_w: DEFAULT_MAX_RAIL_W,
            max_temp_c: DEFAULT_MAX_TEMP_C,
            min_vram_free_bytes: DEFAULT_MIN_VRAM_FREE_BYTES,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SafetyViolation {
    pub kind: String,
    pub detail: String,
}

impl SmcTelemetry {
    pub fn required_sensors(&self) -> [(&'static str, Option<f64>); 15] {
        [
            ("PDTR", self.pdtr_w),
            ("PSTR", self.pstr_w),
            ("PG0R", self.pg0r_w),
            ("PG2R", self.pg2r_w),
            ("TG0D", self.tg0d_c),
            ("TG1D", self.tg1d_c),
            ("TG3D", self.tg3d_c),
            ("TG4D", self.tg4d_c),
            ("TG2P", self.tg2p_c),
            ("TG3P", self.tg3p_c),
            ("TG4P", self.tg4p_c),
            ("TG6P", self.tg6p_c),
            ("F0Ac", self.f0ac_rpm),
            ("F1Ac", self.f1ac_rpm),
            ("F2Ac", self.f2ac_rpm),
        ]
    }

    pub fn thermal_sensors(&self) -> [(&'static str, Option<f64>); 9] {
        [
            ("TG0D", self.tg0d_c),
            ("TG1D", self.tg1d_c),
            ("TG2D", self.tg2d_c),
            ("TG3D", self.tg3d_c),
            ("TG4D", self.tg4d_c),
            ("TG2P", self.tg2p_c),
            ("TG3P", self.tg3p_c),
            ("TG4P", self.tg4p_c),
            ("TG6P", self.tg6p_c),
        ]
    }

    pub fn max_rail_w(&self) -> Option<f64> {
        match (self.pdtr_w, self.pstr_w) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Some(a.max(b)),
            _ => None,
        }
    }

    pub fn min_rail_w(&self) -> Option<f64> {
        match (self.pdtr_w, self.pstr_w) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Some(a.min(b)),
            _ => None,
        }
    }

    pub fn max_temp_c(&self) -> Option<f64> {
        let mut peak: Option<f64> = None;
        for (_, v) in self.thermal_sensors() {
            if let Some(val) = v
                && val.is_finite()
                && val > 0.0
            {
                peak = Some(match peak {
                    Some(p) => p.max(val),
                    None => val,
                });
            }
        }
        peak
    }
}

/// Evaluate MacPro7,1 SMC rail, thermal, and per-die VRAM safety invariants.
/// Returns `Ok(())` when all sensors are healthy and within limits, or a list of violations.
pub fn evaluate_safety(
    smc: &SmcTelemetry,
    dies: &[VegaDieTelemetry],
    limits: &SafetyLimits,
) -> Result<(), Vec<SafetyViolation>> {
    let mut violations = Vec::new();

    if !limits.min_rail_w.is_finite()
        || !limits.max_rail_w.is_finite()
        || !limits.max_temp_c.is_finite()
        || limits.min_rail_w < 0.0
        || limits.max_rail_w <= limits.min_rail_w
        || limits.max_temp_c <= 0.0
    {
        violations.push(SafetyViolation {
            kind: "invalid_limits".to_string(),
            detail: format!(
                "invalid safety limits: min_rail={} max_rail={} max_temp={}",
                limits.min_rail_w, limits.max_rail_w, limits.max_temp_c
            ),
        });
    }

    for (name, reading) in smc.required_sensors() {
        match reading {
            Some(v) if v.is_finite() && v > 0.0 => {}
            other => violations.push(SafetyViolation {
                kind: "missing_sensor".to_string(),
                detail: format!("{name}={other:?}"),
            }),
        }
    }

    if let (Some(lo), Some(hi)) = (smc.min_rail_w(), smc.max_rail_w())
        && (lo <= limits.min_rail_w || hi >= limits.max_rail_w)
    {
        violations.push(SafetyViolation {
            kind: "rail_guard".to_string(),
            detail: format!(
                "rail min={lo:.1}W max={hi:.1}W outside ({:.1}W, {:.1}W)",
                limits.min_rail_w, limits.max_rail_w
            ),
        });
    }

    for (name, reading) in smc.thermal_sensors() {
        if let Some(t) = reading {
            if !t.is_finite() {
                violations.push(SafetyViolation {
                    kind: "invalid_sensor".to_string(),
                    detail: format!("{name}={t:?} is non-finite"),
                });
            } else if t >= limits.max_temp_c {
                violations.push(SafetyViolation {
                    kind: "temperature_guard".to_string(),
                    detail: format!("{name}={t:.1}C >= {:.1}C", limits.max_temp_c),
                });
            }
        }
    }

    if dies.is_empty() {
        violations.push(SafetyViolation {
            kind: "missing_ioreg".to_string(),
            detail: "no Vega die telemetry provided".to_string(),
        });
    }

    for die in dies {
        match die.vram_free_bytes {
            Some(free) if free < limits.min_vram_free_bytes => {
                violations.push(SafetyViolation {
                    kind: "vram_guard".to_string(),
                    detail: format!(
                        "die {} vram_free={} < {}",
                        die.registry_id_hex, free, limits.min_vram_free_bytes
                    ),
                });
            }
            None => {
                violations.push(SafetyViolation {
                    kind: "missing_ioreg".to_string(),
                    detail: format!("die {} missing vram_free_bytes", die.registry_id_hex),
                });
            }
            _ => {}
        }
        if die.in_use_vram_bytes.is_none() || die.device_utilization_pct.is_none() {
            violations.push(SafetyViolation {
                kind: "missing_ioreg".to_string(),
                detail: format!(
                    "die {} missing in_use_vram_bytes or device_utilization_pct",
                    die.registry_id_hex
                ),
            });
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct BellowsSmcRaw {
    pdtr: f64,
    pstr: f64,
    pg0r: f64,
    pg2r: f64,
    tg0d: f64,
    tg1d: f64,
    tg2d: f64,
    tg3d: f64,
    tg4d: f64,
    tg2p: f64,
    tg3p: f64,
    tg4p: f64,
    tg6p: f64,
    f0ac: f64,
    f1ac: f64,
    f2ac: f64,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn bellows_hw_read_applesmc(out_raw: *mut BellowsSmcRaw) -> i32;
}

#[cfg(target_os = "macos")]
fn valid_opt(v: f64) -> Option<f64> {
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        None
    }
}

/// Query macOS `AppleSMC` directly via passwordless read-only IOKit (zero Metal deps).
#[cfg(target_os = "macos")]
pub fn query_macos_applesmc() -> Option<SmcTelemetry> {
    let mut raw = BellowsSmcRaw {
        pdtr: -1.0,
        pstr: -1.0,
        pg0r: -1.0,
        pg2r: -1.0,
        tg0d: -1.0,
        tg1d: -1.0,
        tg2d: -1.0,
        tg3d: -1.0,
        tg4d: -1.0,
        tg2p: -1.0,
        tg3p: -1.0,
        tg4p: -1.0,
        tg6p: -1.0,
        f0ac: -1.0,
        f1ac: -1.0,
        f2ac: -1.0,
    };
    let rc = unsafe { bellows_hw_read_applesmc(&mut raw) };
    if rc != 0 {
        return None;
    }
    Some(SmcTelemetry {
        pdtr_w: valid_opt(raw.pdtr),
        pstr_w: valid_opt(raw.pstr),
        pg0r_w: valid_opt(raw.pg0r),
        pg2r_w: valid_opt(raw.pg2r),
        tg0d_c: valid_opt(raw.tg0d),
        tg1d_c: valid_opt(raw.tg1d),
        tg2d_c: valid_opt(raw.tg2d),
        tg3d_c: valid_opt(raw.tg3d),
        tg4d_c: valid_opt(raw.tg4d),
        tg2p_c: valid_opt(raw.tg2p),
        tg3p_c: valid_opt(raw.tg3p),
        tg4p_c: valid_opt(raw.tg4p),
        tg6p_c: valid_opt(raw.tg6p),
        f0ac_rpm: valid_opt(raw.f0ac),
        f1ac_rpm: valid_opt(raw.f1ac),
        f2ac_rpm: valid_opt(raw.f2ac),
    })
}

#[cfg(not(target_os = "macos"))]
pub fn query_macos_applesmc() -> Option<SmcTelemetry> {
    None
}
