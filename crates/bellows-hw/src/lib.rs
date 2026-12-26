pub mod smc;
pub mod stats;
pub mod vega;

pub use smc::{
    DEFAULT_MAX_RAIL_W, DEFAULT_MAX_TEMP_C, DEFAULT_MIN_RAIL_W, DEFAULT_MIN_VRAM_FREE_BYTES,
    SafetyLimits, SafetyViolation, SmcTelemetry, evaluate_safety, query_macos_applesmc,
};
pub use stats::{MetricSummary, summarize_f64, summarize_u64};
pub use vega::{
    BackgroundVegaSampler, HardwareSample, VegaDieTelemetry, VegaHiveInfo, parse_macos_vega_ioreg,
    parse_macos_xgmi_hives, query_macos_vega_telemetry, query_macos_xgmi_hives,
};
