use std::time::Duration;

use burn::backend::{Backend, Dispatch};
use burn::tensor::{Device, DeviceKind};
use serde::{Deserialize, Serialize};

pub use bellows_hw::{
    MetricSummary, VegaDieTelemetry, VegaHiveInfo, query_macos_vega_telemetry,
    query_macos_xgmi_hives, summarize_f64, summarize_u64,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceProbeInfo {
    pub backend_mode: String,
    pub discrete_index: Option<usize>,
    pub fusion_enabled: bool,
    pub autotune_enabled: bool,
    pub backend_name: String,
    pub device_debug: String,
    pub identity_name: Option<String>,
    pub identity_fingerprint: Option<String>,
    pub registry_entry_id_dec: Option<u64>,
    pub registry_entry_id_hex: Option<String>,
}

pub fn backend_name(device: &Device) -> String {
    <Dispatch as Backend>::name(device.as_dispatch())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BurnPoolSnapshot {
    pub bytes_in_use: u64,
    pub bytes_padding: u64,
    pub bytes_reserved: u64,
    pub number_allocs: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub elapsed_secs: f64,
    pub label: String,
    pub burn_pool: Option<BurnPoolSnapshot>,
    pub vega_dies: Vec<VegaDieTelemetry>,
}

pub fn make_wgpu_device(index: usize) -> Device {
    Device::wgpu(DeviceKind::DiscreteGpu(index)).autodiff()
}

pub fn make_flex_device() -> Device {
    Device::flex().autodiff()
}

pub fn probe_device(device: &Device, mode: &str, index: Option<usize>) -> DeviceProbeInfo {
    let identity = device.identity();
    let (identity_name, identity_fingerprint, registry_entry_id_dec, registry_entry_id_hex) =
        if let Some(id) = identity {
            let reg_dec = id
                .physical
                .as_ref()
                .and_then(|p| p.registry_entry_id)
                .map(|r| r.get());
            let reg_hex = reg_dec.map(|v| format!("0x{v:016x}"));
            (Some(id.name), Some(id.fingerprint), reg_dec, reg_hex)
        } else {
            (None, None, None, None)
        };

    DeviceProbeInfo {
        backend_mode: mode.to_string(),
        discrete_index: index,
        fusion_enabled: cfg!(feature = "fusion"),
        autotune_enabled: cfg!(feature = "autotune"),
        backend_name: backend_name(device),
        device_debug: format!("{device:?}"),
        identity_name,
        identity_fingerprint,
        registry_entry_id_dec,
        registry_entry_id_hex,
    }
}

pub fn snapshot_burn_pool(device: &Device) -> Option<BurnPoolSnapshot> {
    device.memory_pool_usage().map(|u| BurnPoolSnapshot {
        bytes_in_use: u.bytes_in_use,
        bytes_padding: u.bytes_padding,
        bytes_reserved: u.bytes_reserved,
        number_allocs: u.number_allocs,
    })
}

/// Burn-side wrapper around `bellows_hw::BackgroundVegaSampler` preserving `TelemetrySample`
/// serialization compatibility.
pub struct BackgroundGpuSampler {
    inner: bellows_hw::BackgroundVegaSampler,
}

impl BackgroundGpuSampler {
    pub fn start(interval: Duration) -> Self {
        Self {
            inner: bellows_hw::BackgroundVegaSampler::start(interval),
        }
    }

    pub fn start_after_delay(initial_delay: Duration, interval: Duration) -> Self {
        Self {
            inner: bellows_hw::BackgroundVegaSampler::start_after_delay(initial_delay, interval),
        }
    }

    pub fn stop_and_collect(self) -> Vec<TelemetrySample> {
        self.inner
            .stop_and_collect()
            .into_iter()
            .map(|s| TelemetrySample {
                elapsed_secs: s.elapsed_secs,
                label: s.label,
                burn_pool: None,
                vega_dies: s.vega_dies,
            })
            .collect()
    }
}
