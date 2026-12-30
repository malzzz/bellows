use std::time::Duration;

use burn::backend::{Backend, Dispatch};
use burn::tensor::{Device, DeviceKind};
use serde::{Deserialize, Serialize};

pub use bellows_hw::{
    MetricSummary, VegaDieTelemetry, VegaHiveInfo, query_macos_vega_telemetry,
    query_macos_xgmi_hives, summarize_f64, summarize_u64,
};

use crate::metal_linear::{
    attn_accel_mode, bias_grad_accel_mode, emb_bwd_accel_mode, ensure_wgpu_metal_interop,
    gelu_accel_mode, linear_accel_mode, ln_accel_mode, mps_linear_compiled, optim_accel_mode,
    precision_mode, skip_empty_submits, wgpu_metal_interop_registered,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceProbeInfo {
    pub backend_mode: String,
    pub discrete_index: Option<usize>,
    pub fusion_enabled: bool,
    pub autotune_enabled: bool,
    #[serde(default)]
    pub metal_enabled: bool,
    #[serde(default)]
    pub mps_linear_compiled: bool,
    #[serde(default)]
    pub linear_accel_mode: String,
    #[serde(default)]
    pub attn_accel_mode: String,
    #[serde(default)]
    pub bias_grad_accel_mode: String,
    #[serde(default)]
    pub emb_bwd_accel_mode: String,
    #[serde(default)]
    pub ln_accel_mode: String,
    #[serde(default)]
    pub gelu_accel_mode: String,
    #[serde(default)]
    pub optim_accel_mode: String,
    #[serde(default)]
    pub precision_mode: String,
    #[serde(default)]
    pub skip_empty_submits: bool,
    #[serde(default)]
    pub wgpu_metal_interop_registered: bool,
    pub backend_name: String,
    pub device_debug: String,
    pub identity_name: Option<String>,
    pub identity_fingerprint: Option<String>,
    pub registry_entry_id_dec: Option<u64>,
    pub registry_entry_id_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane_size_min: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane_size_max: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmma_count: Option<usize>,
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
    if let Err(err) = ensure_wgpu_metal_interop(index) {
        eprintln!("warning: wgpu Metal interop init for DiscreteGpu({index}) failed: {err}");
    }
    Device::wgpu(DeviceKind::DiscreteGpu(index)).autodiff()
}

#[cfg(feature = "metal")]
pub fn make_metal_device(index: usize) -> Device {
    Device::new(burn_cubecl::CubeDevice::Metal(
        cubecl::device::MetalDevice::DiscreteGpu(index),
    ))
    .autodiff()
}

pub fn make_flex_device() -> Device {
    Device::flex().autodiff()
}

pub fn is_gpu_backend(mode: &str) -> bool {
    matches!(mode, "wgpu" | "metal")
}

#[cfg(any(feature = "fusion", feature = "autotune", feature = "metal"))]
fn probe_cube_hardware(device: &Device) -> (Option<u32>, Option<u32>, Option<usize>) {
    let inner = device.as_dispatch().clone().inner();
    if let burn::backend::DispatchDevice::Cube(cube_dev) = inner {
        let client = cube_dev.client();
        let props = client.properties();
        return (
            Some(props.hardware.plane_size_min),
            Some(props.hardware.plane_size_max),
            Some(props.features.matmul.cmma.len()),
        );
    }
    (None, None, None)
}

#[cfg(not(any(feature = "fusion", feature = "autotune", feature = "metal")))]
fn probe_cube_hardware(_device: &Device) -> (Option<u32>, Option<u32>, Option<usize>) {
    (None, None, None)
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
    let (plane_size_min, plane_size_max, cmma_count) = probe_cube_hardware(device);

    DeviceProbeInfo {
        backend_mode: mode.to_string(),
        discrete_index: index,
        fusion_enabled: cfg!(feature = "fusion"),
        autotune_enabled: cfg!(feature = "autotune"),
        metal_enabled: cfg!(feature = "metal"),
        mps_linear_compiled: mps_linear_compiled(),
        linear_accel_mode: linear_accel_mode().as_str().to_string(),
        attn_accel_mode: attn_accel_mode().as_str().to_string(),
        bias_grad_accel_mode: bias_grad_accel_mode().as_str().to_string(),
        emb_bwd_accel_mode: emb_bwd_accel_mode().as_str().to_string(),
        ln_accel_mode: ln_accel_mode().as_str().to_string(),
        gelu_accel_mode: gelu_accel_mode().as_str().to_string(),
        optim_accel_mode: optim_accel_mode().as_str().to_string(),
        precision_mode: precision_mode().as_str().to_string(),
        skip_empty_submits: skip_empty_submits(),
        wgpu_metal_interop_registered: (mode == "wgpu")
            .then_some(index)
            .flatten()
            .map(wgpu_metal_interop_registered)
            .unwrap_or(false),
        backend_name: backend_name(device),
        device_debug: format!("{device:?}"),
        identity_name,
        identity_fingerprint,
        registry_entry_id_dec,
        registry_entry_id_hex,
        plane_size_min,
        plane_size_max,
        cmma_count,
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
