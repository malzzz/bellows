use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::ops::{FloatTensorOps, ModuleOps};
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::backend::{Backend, Dispatch, Flex, TensorMetadata, backend_extension};
use burn::nn::{Embedding, Linear};
use burn::tensor::{Int, Shape, Tensor, TensorData};
use burn_cubecl::CubeBackend;
use serde::{Deserialize, Serialize};

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use std::collections::HashMap;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use std::ffi::c_void;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use bellows_metal::{
    GemmKind, GemmLayout, MetalExternalContext, RawGemmParams, select_dw_gemm_strategy,
};
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn::backend::Device as CubeDeviceTrait;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn::tensor::DType;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn_cubecl::cubecl::device::DeviceId;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn_cubecl::tensor::CubeTensor;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use cubecl_wgpu::{
    AutoCompiler, AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuDeviceKind, WgpuServer, wgpu,
};

/// Runtime linear acceleration strategy for Option A (`wgpu` host + raw Metal buffer interop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum LinearAccelMode {
    /// Stock Burn `ModuleOps::linear` (WGSL / CubeCL default).
    Stock = 0,
    /// Milestone 1 strict-FP32 `MPS_F32` + `MPS_F32_SWAP_T` on `TN && M < N && N >= 1024`.
    Mps = 1,
    /// Milestone 2 strict-FP32 `MPS_F32` + `MPS_F32_SWAP_T` + `w64_f32` Split-K on small-output tall-K `dW`.
    MpsSplitK = 2,
}

impl LinearAccelMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Mps => "mps",
            Self::MpsSplitK => "mps-splitk",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Mps,
            2 => Self::MpsSplitK,
            _ => Self::Stock,
        }
    }
}

impl FromStr for LinearAccelMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stock" | "off" | "0" => Ok(Self::Stock),
            "mps" | "on" | "1" => Ok(Self::Mps),
            "mps-splitk" | "mps_splitk" | "splitk" | "hybrid" => Ok(Self::MpsSplitK),
            other => Err(format!(
                "invalid linear backend `{other}`; expected stock, mps, or mps-splitk"
            )),
        }
    }
}

/// Reversible binary backend selector for T5c strict-FP32 Metal operators
/// (causal self-attention, linear bias gradient, embedding backward).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum MetalOpMode {
    Stock = 0,
    Metal = 1,
}

impl MetalOpMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Metal => "metal",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Metal,
            _ => Self::Stock,
        }
    }
}

impl FromStr for MetalOpMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stock" | "off" | "0" => Ok(Self::Stock),
            "metal" | "on" | "1" => Ok(Self::Metal),
            other => Err(format!(
                "invalid op backend `{other}`; expected stock or metal"
            )),
        }
    }
}

static LINEAR_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static ATTN_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static BIAS_GRAD_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static EMB_BWD_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static SKIP_EMPTY_SUBMITS: AtomicBool = AtomicBool::new(false);

static STAT_MPS_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_MPS_DX: AtomicU64 = AtomicU64::new(0);
static STAT_MPS_DW: AtomicU64 = AtomicU64::new(0);
static STAT_MPS_SWAP_T_DW: AtomicU64 = AtomicU64::new(0);
static STAT_W64_SPLITK_DW: AtomicU64 = AtomicU64::new(0);
static STAT_CONTIGUOUS_COPIES: AtomicU64 = AtomicU64::new(0);
static STAT_STOCK_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ATTN_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ATTN_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_BIAS_GRAD_FUSED: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_BIAS_GRAD_STANDALONE: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_EMB_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_T5_OP_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of runtime dispatch counters proving which kernels executed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearAccelStats {
    pub mps_f32_fwd: u64,
    pub mps_f32_dx: u64,
    pub mps_f32_dw: u64,
    pub mps_f32_swap_t_dw: u64,
    pub w64_splitk_dw: u64,
    pub contiguous_copies: u64,
    pub stock_fallbacks: u64,
    #[serde(default)]
    pub metal_attn_fwd: u64,
    #[serde(default)]
    pub metal_attn_bwd: u64,
    #[serde(default)]
    pub metal_bias_grad_fused: u64,
    #[serde(default)]
    pub metal_bias_grad_standalone: u64,
    #[serde(default)]
    pub metal_emb_bwd: u64,
    #[serde(default)]
    pub t5_op_fallbacks: u64,
}

impl LinearAccelStats {
    pub fn total_accelerated_calls(&self) -> u64 {
        self.mps_f32_fwd
            + self.mps_f32_dx
            + self.mps_f32_dw
            + self.mps_f32_swap_t_dw
            + self.w64_splitk_dw
            + self.metal_attn_fwd
            + self.metal_attn_bwd
            + self.metal_bias_grad_fused
            + self.metal_bias_grad_standalone
            + self.metal_emb_bwd
    }
}

pub fn mps_linear_compiled() -> bool {
    cfg!(all(target_os = "macos", feature = "mps-linear"))
}

pub fn linear_accel_mode() -> LinearAccelMode {
    LinearAccelMode::from_u8(LINEAR_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_linear_accel_mode(mode: LinearAccelMode) -> Result<(), String> {
    if mode != LinearAccelMode::Stock && !mps_linear_compiled() {
        return Err(
            "mps linear acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    LINEAR_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

/// Read `BELLOWS_LINEAR_BACKEND` if present (defaulting to `Stock` when unset).
pub fn linear_accel_mode_from_env() -> Result<LinearAccelMode, String> {
    match std::env::var("BELLOWS_LINEAR_BACKEND") {
        Ok(val) if !val.trim().is_empty() => LinearAccelMode::from_str(&val),
        _ => Ok(LinearAccelMode::Stock),
    }
}

pub fn attn_accel_mode() -> MetalOpMode {
    MetalOpMode::from_u8(ATTN_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_attn_accel_mode(mode: MetalOpMode) -> Result<(), String> {
    if mode != MetalOpMode::Stock && !mps_linear_compiled() {
        return Err(
            "metal attention acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    ATTN_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

pub fn attn_accel_mode_from_env() -> Result<MetalOpMode, String> {
    match std::env::var("BELLOWS_ATTN_BACKEND") {
        Ok(val) if !val.trim().is_empty() => MetalOpMode::from_str(&val),
        _ => Ok(MetalOpMode::Stock),
    }
}

pub fn bias_grad_accel_mode() -> MetalOpMode {
    MetalOpMode::from_u8(BIAS_GRAD_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_bias_grad_accel_mode(mode: MetalOpMode) -> Result<(), String> {
    if mode != MetalOpMode::Stock && !mps_linear_compiled() {
        return Err(
            "metal bias-grad acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    BIAS_GRAD_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

pub fn bias_grad_accel_mode_from_env() -> Result<MetalOpMode, String> {
    match std::env::var("BELLOWS_BIAS_GRAD_BACKEND") {
        Ok(val) if !val.trim().is_empty() => MetalOpMode::from_str(&val),
        _ => Ok(MetalOpMode::Stock),
    }
}

pub fn emb_bwd_accel_mode() -> MetalOpMode {
    MetalOpMode::from_u8(EMB_BWD_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_emb_bwd_accel_mode(mode: MetalOpMode) -> Result<(), String> {
    if mode != MetalOpMode::Stock && !mps_linear_compiled() {
        return Err(
            "metal embedding backward acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    EMB_BWD_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

pub fn emb_bwd_accel_mode_from_env() -> Result<MetalOpMode, String> {
    match std::env::var("BELLOWS_EMB_BWD_BACKEND") {
        Ok(val) if !val.trim().is_empty() => MetalOpMode::from_str(&val),
        _ => Ok(MetalOpMode::Stock),
    }
}

pub fn skip_empty_submits() -> bool {
    SKIP_EMPTY_SUBMITS.load(Ordering::Relaxed)
}

pub fn set_skip_empty_submits(skip: bool) {
    SKIP_EMPTY_SUBMITS.store(skip, Ordering::Relaxed);
}

pub fn skip_empty_submits_from_env() -> bool {
    matches!(
        std::env::var("BELLOWS_SKIP_EMPTY_SUBMITS")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes")
    )
}

pub fn linear_accel_stats() -> LinearAccelStats {
    LinearAccelStats {
        mps_f32_fwd: STAT_MPS_FWD.load(Ordering::Relaxed),
        mps_f32_dx: STAT_MPS_DX.load(Ordering::Relaxed),
        mps_f32_dw: STAT_MPS_DW.load(Ordering::Relaxed),
        mps_f32_swap_t_dw: STAT_MPS_SWAP_T_DW.load(Ordering::Relaxed),
        w64_splitk_dw: STAT_W64_SPLITK_DW.load(Ordering::Relaxed),
        contiguous_copies: STAT_CONTIGUOUS_COPIES.load(Ordering::Relaxed),
        stock_fallbacks: STAT_STOCK_FALLBACKS.load(Ordering::Relaxed),
        metal_attn_fwd: STAT_METAL_ATTN_FWD.load(Ordering::Relaxed),
        metal_attn_bwd: STAT_METAL_ATTN_BWD.load(Ordering::Relaxed),
        metal_bias_grad_fused: STAT_METAL_BIAS_GRAD_FUSED.load(Ordering::Relaxed),
        metal_bias_grad_standalone: STAT_METAL_BIAS_GRAD_STANDALONE.load(Ordering::Relaxed),
        metal_emb_bwd: STAT_METAL_EMB_BWD.load(Ordering::Relaxed),
        t5_op_fallbacks: STAT_T5_OP_FALLBACKS.load(Ordering::Relaxed),
    }
}

pub fn reset_linear_accel_stats() {
    STAT_MPS_FWD.store(0, Ordering::Relaxed);
    STAT_MPS_DX.store(0, Ordering::Relaxed);
    STAT_MPS_DW.store(0, Ordering::Relaxed);
    STAT_MPS_SWAP_T_DW.store(0, Ordering::Relaxed);
    STAT_W64_SPLITK_DW.store(0, Ordering::Relaxed);
    STAT_CONTIGUOUS_COPIES.store(0, Ordering::Relaxed);
    STAT_STOCK_FALLBACKS.store(0, Ordering::Relaxed);
    STAT_METAL_ATTN_FWD.store(0, Ordering::Relaxed);
    STAT_METAL_ATTN_BWD.store(0, Ordering::Relaxed);
    STAT_METAL_BIAS_GRAD_FUSED.store(0, Ordering::Relaxed);
    STAT_METAL_BIAS_GRAD_STANDALONE.store(0, Ordering::Relaxed);
    STAT_METAL_EMB_BWD.store(0, Ordering::Relaxed);
    STAT_T5_OP_FALLBACKS.store(0, Ordering::Relaxed);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
struct WgpuMetalInterop {
    device: wgpu::Device,
    queue: wgpu::Queue,
    ctx: Mutex<MetalExternalContext>,
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn interop_registry() -> &'static Mutex<HashMap<DeviceId, Arc<WgpuMetalInterop>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<DeviceId, Arc<WgpuMetalInterop>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Pre-initialize the `wgpu` runtime for `DiscreteGpu(index)` so we retain a handle to its exact
/// `wgpu::Device` and `wgpu::Queue` (and therefore its underlying Metal `MTLCommandQueue`) for
/// zero-copy, same-queue MPS/Metal dispatch.
///
/// Safe to call multiple times for the same device index. If another caller already initialized
/// `wgpu` for this index outside this helper, registration is skipped gracefully and linear ops
/// fall back cleanly to stock CubeCL.
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn ensure_wgpu_metal_interop(discrete_index: usize) -> Result<bool, String> {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let dev_id = wgpu_dev.to_id();

    {
        let reg = interop_registry().lock().unwrap();
        if reg.contains_key(&dev_id) {
            return Ok(true);
        }
    }

    let options = RuntimeOptions::try_default().map_err(|e| e.to_string())?;
    let setup = match cubecl_wgpu::try_init_setup::<AutoGraphicsApi>(&wgpu_dev, options) {
        Ok(setup) => setup,
        Err(cubecl_wgpu::WgpuInitError::Registration { .. }) => {
            // Runtime was already registered earlier without capturing WgpuSetup.
            return Ok(false);
        }
        Err(err) => return Err(err.to_string()),
    };

    if setup.backend != wgpu::Backend::Metal {
        return Ok(false);
    }

    let ctx = unsafe {
        let raw_dev_ptr = {
            let Some(hal_dev) = setup.device.as_hal::<wgpu_hal::api::Metal>() else {
                return Ok(false);
            };
            (&**hal_dev.raw_device()) as *const _ as *mut c_void
        };
        let raw_queue_ptr = {
            let Some(hal_queue) = setup.queue.as_hal::<wgpu_hal::api::Metal>() else {
                return Ok(false);
            };
            hal_queue.as_raw() as *const _ as *mut c_void
        };
        MetalExternalContext::from_raw_device_and_queue(raw_dev_ptr, raw_queue_ptr)?
    };

    let entry = Arc::new(WgpuMetalInterop {
        device: setup.device,
        queue: setup.queue,
        ctx: Mutex::new(ctx),
    });

    let mut reg = interop_registry().lock().unwrap();
    reg.entry(dev_id).or_insert(entry);
    Ok(true)
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn ensure_wgpu_metal_interop(_discrete_index: usize) -> Result<bool, String> {
    Ok(false)
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wgpu_metal_interop_registered(discrete_index: usize) -> bool {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let reg = interop_registry().lock().unwrap();
    reg.contains_key(&wgpu_dev.to_id())
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wgpu_metal_interop_registered(_discrete_index: usize) -> bool {
    false
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wgpu_metal_async_error_count(discrete_index: usize) -> u64 {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let interop = {
        let reg = interop_registry().lock().unwrap();
        reg.get(&wgpu_dev.to_id()).cloned()
    };
    interop
        .map(|entry| entry.ctx.lock().unwrap().async_error_count())
        .unwrap_or(0)
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wgpu_metal_async_error_count(_discrete_index: usize) -> u64 {
    0
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wgpu_metal_audit_t5_pipelines(
    discrete_index: usize,
) -> Result<Vec<(String, u32, u32)>, String> {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let interop = {
        let reg = interop_registry().lock().unwrap();
        reg.get(&wgpu_dev.to_id()).cloned()
    }
    .ok_or_else(|| "wgpu Metal interop not registered for device".to_string())?;
    let ctx = interop.ctx.lock().unwrap();
    ctx.audit_t5_pipelines()
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wgpu_metal_audit_t5_pipelines(
    _discrete_index: usize,
) -> Result<Vec<(String, u32, u32)>, String> {
    Err("mps-linear feature not compiled".into())
}

/// Wait for the last asynchronously committed external Metal command buffer on all registered
/// `wgpu` Metal interop contexts. Needed when `--skip-empty-submits` is enabled or when draining
/// trace completion handlers before reading records.
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wait_all_wgpu_metal_last_cbs() -> Result<(), String> {
    let entries: Vec<Arc<WgpuMetalInterop>> = {
        let reg = interop_registry().lock().unwrap();
        reg.values().cloned().collect()
    };
    for entry in entries {
        entry.ctx.lock().unwrap().wait_last_cb()?;
    }
    Ok(())
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wait_all_wgpu_metal_last_cbs() -> Result<(), String> {
    Ok(())
}

#[cfg(any(feature = "fusion", all(target_os = "macos", feature = "mps-linear")))]
fn linear_output_shape(x_shape: &Shape, weight_shape: &Shape) -> Shape {
    let mut out = x_shape.clone();
    let rank = out.num_dims();
    assert!(rank >= 2, "linear input must have rank >= 2, got {rank}");
    assert_eq!(
        weight_shape.num_dims(),
        2,
        "linear weight must be 2D, got {:?}",
        weight_shape
    );
    assert_eq!(
        x_shape[rank - 1],
        weight_shape[0],
        "linear contraction mismatch: x {:?} vs weight {:?}",
        x_shape,
        weight_shape
    );
    out[rank - 1] = weight_shape[1];
    out
}

#[cfg(any(feature = "fusion", all(target_os = "macos", feature = "mps-linear")))]
fn linear_x_backward_shape(weight_shape: &Shape, grad_shape: &Shape) -> Shape {
    let mut out = grad_shape.clone();
    let rank = out.num_dims();
    assert!(rank >= 2, "linear grad must have rank >= 2, got {rank}");
    assert_eq!(
        weight_shape.num_dims(),
        2,
        "linear weight must be 2D, got {:?}",
        weight_shape
    );
    assert_eq!(
        grad_shape[rank - 1],
        weight_shape[1],
        "linear_x_backward mismatch: grad {:?} vs weight {:?}",
        grad_shape,
        weight_shape
    );
    out[rank - 1] = weight_shape[0];
    out
}

#[cfg(any(feature = "fusion", all(target_os = "macos", feature = "mps-linear")))]
fn linear_weight_backward_shape(x_shape: &Shape, grad_shape: &Shape) -> Shape {
    let x_rank = x_shape.num_dims();
    let g_rank = grad_shape.num_dims();
    assert!(x_rank >= 2 && g_rank >= 2);
    Shape::new([x_shape[x_rank - 1], grad_shape[g_rank - 1]])
}

fn unsqueeze_bias_shape(d_output: usize, target_rank: usize) -> Shape {
    let mut dims = vec![1usize; target_rank];
    dims[target_rank - 1] = d_output;
    Shape::from(dims)
}

fn causal_mask_bool<B: Backend>(
    b: usize,
    h: usize,
    t: usize,
    device: &B::Device,
) -> burn::backend::tensor::BoolTensor<B> {
    let mut mask_vals = Vec::with_capacity(t * t);
    for i in 0..t {
        for j in 0..t {
            mask_vals.push(j > i);
        }
    }
    let bool_dtype = burn::backend::get_or_init_device_settings::<B>(device).bool_dtype;
    let data = TensorData::new(mask_vals, [1, 1, t, t]).convert_dtype(bool_dtype.into());
    let base = B::bool_from_data(data, device);
    B::bool_expand(base, Shape::new([b, h, t, t]))
}

fn causal_attn_fwd_fallback<B: Backend>(
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    n_heads: usize,
) -> (FloatTensor<B>, FloatTensor<B>) {
    let q_shape = q.shape();
    let b = q_shape[0];
    let t = q_shape[1];
    let d = q_shape[2];
    let dh = d / n_heads;
    let device = q.device();
    let scale = 1.0_f32 / (dh as f32).sqrt();

    let q4 = B::float_swap_dims(B::float_reshape(q, Shape::new([b, t, n_heads, dh])), 1, 2);
    let k4 = B::float_swap_dims(B::float_reshape(k, Shape::new([b, t, n_heads, dh])), 1, 2);
    let v4 = B::float_swap_dims(B::float_reshape(v, Shape::new([b, t, n_heads, dh])), 1, 2);

    let scores = B::float_mul_scalar(
        B::float_matmul(q4, B::float_swap_dims(k4, 2, 3)),
        scale.into(),
    );
    let mask = causal_mask_bool::<B>(b, n_heads, t, &device);
    let masked = B::float_mask_fill(scores, mask, (-1.0e9_f32).into());
    let m = B::float_max_dim(masked.clone(), 3);
    let exp_s = B::float_exp(B::float_sub(masked, m.clone()));
    let sum_e = B::float_sum_dim(exp_s.clone(), 3);
    let lse = B::float_reshape(
        B::float_add(m, B::float_log(sum_e.clone())),
        Shape::new([b, n_heads, t]),
    );
    let attn = B::float_div(exp_s, sum_e);
    let o4 = B::float_matmul(attn, v4);
    let o = B::float_reshape(B::float_swap_dims(o4, 1, 2), Shape::new([b, t, d]));
    (o, lse)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn causal_attn_bwd_fallback<B: Backend>(
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    o: FloatTensor<B>,
    lse: FloatTensor<B>,
    grad_o: FloatTensor<B>,
    n_heads: usize,
) -> (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) {
    let q_shape = q.shape();
    let b = q_shape[0];
    let t = q_shape[1];
    let d = q_shape[2];
    let dh = d / n_heads;
    let device = q.device();
    let scale = 1.0_f32 / (dh as f32).sqrt();

    let q4 = B::float_swap_dims(B::float_reshape(q, Shape::new([b, t, n_heads, dh])), 1, 2);
    let k4 = B::float_swap_dims(B::float_reshape(k, Shape::new([b, t, n_heads, dh])), 1, 2);
    let v4 = B::float_swap_dims(B::float_reshape(v, Shape::new([b, t, n_heads, dh])), 1, 2);
    let o4 = B::float_swap_dims(B::float_reshape(o, Shape::new([b, t, n_heads, dh])), 1, 2);
    let do4 = B::float_swap_dims(
        B::float_reshape(grad_o, Shape::new([b, t, n_heads, dh])),
        1,
        2,
    );

    let d_vec = B::float_sum_dim(B::float_mul(o4, do4.clone()), 3);
    let scores = B::float_mul_scalar(
        B::float_matmul(q4.clone(), B::float_swap_dims(k4.clone(), 2, 3)),
        scale.into(),
    );
    let mask = causal_mask_bool::<B>(b, n_heads, t, &device);
    let masked = B::float_mask_fill(scores, mask.clone(), (-1.0e9_f32).into());
    let lse4 = B::float_reshape(lse, Shape::new([b, n_heads, t, 1]));
    let p_raw = B::float_exp(B::float_sub(masked, lse4));
    let p = B::float_mask_fill(p_raw, mask, 0.0_f32.into());

    let dv4 = B::float_matmul(B::float_swap_dims(p.clone(), 2, 3), do4.clone());
    let dp = B::float_matmul(do4, B::float_swap_dims(v4, 2, 3));
    let ds = B::float_mul_scalar(B::float_mul(p, B::float_sub(dp, d_vec)), scale.into());
    let dq4 = B::float_matmul(ds.clone(), k4);
    let dk4 = B::float_matmul(B::float_swap_dims(ds, 2, 3), q4);

    let dq = B::float_reshape(B::float_swap_dims(dq4, 1, 2), Shape::new([b, t, d]));
    let dk = B::float_reshape(B::float_swap_dims(dk4, 1, 2), Shape::new([b, t, d]));
    let dv = B::float_reshape(B::float_swap_dims(dv4, 1, 2), Shape::new([b, t, d]));
    (dq, dk, dv)
}

#[backend_extension(Autodiff, Cube, Flex)]
pub trait BellowsLinearBackend: Backend {
    fn bellows_linear_no_bias(x: FloatTensor<Self>, weight: FloatTensor<Self>)
    -> FloatTensor<Self>;

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::type_complexity)]
    fn bellows_linear_xwb_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    fn bellows_linear_bias_backward(output_grad: FloatTensor<Self>) -> FloatTensor<Self>;

    fn bellows_causal_attn(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self>;

    fn bellows_causal_attn_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bellows_causal_attn_bwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    fn bellows_embedding(weights: FloatTensor<Self>, indices: IntTensor<Self>)
    -> FloatTensor<Self>;

    fn bellows_embedding_backward(
        weights: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self>;
}

impl BellowsLinearBackend for Flex {
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear(x, weight, None)
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear(x, weight, Some(bias))
    }

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear_x_backward(weight, output_grad)
    }

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear_weight_backward(x, output_grad)
    }

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let dx = <Flex as ModuleOps<Flex>>::linear_x_backward(weight, output_grad.clone());
        let dw = <Flex as ModuleOps<Flex>>::linear_weight_backward(x, output_grad);
        (dx, dw)
    }

    fn bellows_linear_xwb_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let dx = <Flex as ModuleOps<Flex>>::linear_x_backward(weight, output_grad.clone());
        let dw = <Flex as ModuleOps<Flex>>::linear_weight_backward(x, output_grad.clone());
        let db = <Flex as ModuleOps<Flex>>::linear_bias_backward(output_grad);
        (dx, dw, db)
    }

    fn bellows_linear_bias_backward(output_grad: FloatTensor<Self>) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear_bias_backward(output_grad)
    }

    fn bellows_causal_attn(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        causal_attn_fwd_fallback::<Flex>(q, k, v, n_heads).0
    }

    fn bellows_causal_attn_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        causal_attn_fwd_fallback::<Flex>(q, k, v, n_heads)
    }

    fn bellows_causal_attn_bwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        causal_attn_bwd_fallback::<Flex>(q, k, v, o, lse, grad_o, n_heads)
    }

    fn bellows_embedding(
        weights: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::embedding(weights, indices)
    }

    fn bellows_embedding_backward(
        weights: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::embedding_backward(weights, output_grad, indices)
    }
}

impl<B: BellowsLinearBackend, C: CheckpointStrategy> BellowsLinearBackend for Autodiff<B, C> {
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsLinearNoBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 2> for BellowsLinearNoBiasBackward {
            type State = (Option<NodeId>, Option<NodeId>);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_weight] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);

                let (x_state, weight_state) = ops.state;
                let x = x_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));
                let weight = weight_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));

                match (node_x, node_weight) {
                    (Some(nx), Some(nw)) => {
                        let (grad_x, grad_w) =
                            B::bellows_linear_xw_backward(x.unwrap(), weight.unwrap(), grad);
                        grads.register::<B>(nx.id, grad_x);
                        grads.register::<B>(nw.id, grad_w);
                    }
                    (Some(nx), None) => {
                        let grad_x = B::bellows_linear_x_backward(weight.unwrap(), grad);
                        grads.register::<B>(nx.id, grad_x);
                    }
                    (None, Some(nw)) => {
                        let grad_w = B::bellows_linear_weight_backward(x.unwrap(), grad);
                        grads.register::<B>(nw.id, grad_w);
                    }
                    (None, None) => {}
                }
            }
        }

        let x_tracked = x.is_tracked();
        let weight_tracked = weight.is_tracked();

        match BellowsLinearNoBiasBackward
            .prepare::<C>([x.node(), weight.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_state = weight_tracked.then(|| prep.checkpoint(&x));
                let weight_state = x_tracked.then(|| prep.checkpoint(&weight));
                prep.finish(
                    (x_state, weight_state),
                    B::bellows_linear_no_bias(x.into_primitive(), weight.into_primitive()),
                )
            }
            OpsKind::UnTracked(prep) => prep.finish(B::bellows_linear_no_bias(
                x.into_primitive(),
                weight.into_primitive(),
            )),
        }
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsLinearWithBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 3> for BellowsLinearWithBiasBackward {
            type State = (Option<NodeId>, Option<NodeId>);

            fn backward(
                self,
                ops: Ops<Self::State, 3>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);

                let (x_state, weight_state) = ops.state;
                let x = x_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));
                let weight = weight_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));

                if let Some(node_b) = node_bias {
                    let use_metal_bias = bias_grad_accel_mode() == MetalOpMode::Metal;
                    match (node_x, node_weight) {
                        (Some(nx), Some(nw)) => {
                            if use_metal_bias {
                                let (grad_x, grad_w, grad_b) = B::bellows_linear_xwb_backward(
                                    x.unwrap(),
                                    weight.unwrap(),
                                    grad,
                                );
                                grads.register::<B>(nx.id, grad_x);
                                grads.register::<B>(nw.id, grad_w);
                                grads.register::<B>(node_b.id, grad_b);
                            } else {
                                let (grad_x, grad_w) = B::bellows_linear_xw_backward(
                                    x.unwrap(),
                                    weight.unwrap(),
                                    grad.clone(),
                                );
                                grads.register::<B>(nx.id, grad_x);
                                grads.register::<B>(nw.id, grad_w);
                                let grad_b = B::linear_bias_backward(grad);
                                grads.register::<B>(node_b.id, grad_b);
                            }
                        }
                        (Some(nx), None) => {
                            let grad_x =
                                B::bellows_linear_x_backward(weight.unwrap(), grad.clone());
                            grads.register::<B>(nx.id, grad_x);
                            let grad_b = if use_metal_bias {
                                B::bellows_linear_bias_backward(grad)
                            } else {
                                B::linear_bias_backward(grad)
                            };
                            grads.register::<B>(node_b.id, grad_b);
                        }
                        (None, Some(nw)) => {
                            let grad_w =
                                B::bellows_linear_weight_backward(x.unwrap(), grad.clone());
                            grads.register::<B>(nw.id, grad_w);
                            let grad_b = if use_metal_bias {
                                B::bellows_linear_bias_backward(grad)
                            } else {
                                B::linear_bias_backward(grad)
                            };
                            grads.register::<B>(node_b.id, grad_b);
                        }
                        (None, None) => {
                            let grad_b = if use_metal_bias {
                                B::bellows_linear_bias_backward(grad)
                            } else {
                                B::linear_bias_backward(grad)
                            };
                            grads.register::<B>(node_b.id, grad_b);
                        }
                    }
                } else {
                    match (node_x, node_weight) {
                        (Some(nx), Some(nw)) => {
                            let (grad_x, grad_w) =
                                B::bellows_linear_xw_backward(x.unwrap(), weight.unwrap(), grad);
                            grads.register::<B>(nx.id, grad_x);
                            grads.register::<B>(nw.id, grad_w);
                        }
                        (Some(nx), None) => {
                            let grad_x = B::bellows_linear_x_backward(weight.unwrap(), grad);
                            grads.register::<B>(nx.id, grad_x);
                        }
                        (None, Some(nw)) => {
                            let grad_w = B::bellows_linear_weight_backward(x.unwrap(), grad);
                            grads.register::<B>(nw.id, grad_w);
                        }
                        (None, None) => {}
                    }
                }
            }
        }

        let x_tracked = x.is_tracked();
        let weight_tracked = weight.is_tracked();

        match BellowsLinearWithBiasBackward
            .prepare::<C>([x.node(), weight.node(), bias.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_state = weight_tracked.then(|| prep.checkpoint(&x));
                let weight_state = x_tracked.then(|| prep.checkpoint(&weight));
                prep.finish(
                    (x_state, weight_state),
                    B::bellows_linear_with_bias(
                        x.into_primitive(),
                        weight.into_primitive(),
                        bias.into_primitive(),
                    ),
                )
            }
            OpsKind::UnTracked(prep) => prep.finish(B::bellows_linear_with_bias(
                x.into_primitive(),
                weight.into_primitive(),
                bias.into_primitive(),
            )),
        }
    }

    fn bellows_linear_x_backward(
        _weight: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_linear_x_backward.");
    }

    fn bellows_linear_weight_backward(
        _x: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_linear_weight_backward.");
    }

    fn bellows_linear_xw_backward(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_linear_xw_backward.");
    }

    fn bellows_linear_xwb_backward(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_linear_xwb_backward.");
    }

    fn bellows_linear_bias_backward(_output_grad: FloatTensor<Self>) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_linear_bias_backward.");
    }

    fn bellows_causal_attn(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsCausalAttnBackward;

        impl<B: BellowsLinearBackend> Backward<B, 3> for BellowsCausalAttnBackward {
            type State = (
                NodeId,
                NodeId,
                NodeId,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                usize,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 3>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_q, node_k, node_v] = ops.parents;
                let grad_o = grads.consume::<B>(&ops.node);
                let (q_id, k_id, v_id, o, lse, n_heads) = ops.state;
                let q = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(q_id);
                let k = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(k_id);
                let v = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(v_id);
                let (dq, dk, dv) = B::bellows_causal_attn_bwd(q, k, v, o, lse, grad_o, n_heads);
                if let Some(nq) = node_q {
                    grads.register::<B>(nq.id, dq);
                }
                if let Some(nk) = node_k {
                    grads.register::<B>(nk.id, dk);
                }
                if let Some(nv) = node_v {
                    grads.register::<B>(nv.id, dv);
                }
            }
        }

        match BellowsCausalAttnBackward
            .prepare::<C>([q.node(), k.node(), v.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let q_id = prep.checkpoint(&q);
                let k_id = prep.checkpoint(&k);
                let v_id = prep.checkpoint(&v);
                let (o, lse) = B::bellows_causal_attn_fwd(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    n_heads,
                );
                prep.finish((q_id, k_id, v_id, o.clone(), lse, n_heads), o)
            }
            OpsKind::UnTracked(prep) => {
                let (o, _lse) = B::bellows_causal_attn_fwd(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    n_heads,
                );
                prep.finish(o)
            }
        }
    }

    fn bellows_causal_attn_fwd(
        _q: FloatTensor<Self>,
        _k: FloatTensor<Self>,
        _v: FloatTensor<Self>,
        _n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Use bellows_causal_attn for autodiff forward.");
    }

    fn bellows_causal_attn_bwd(
        _q: FloatTensor<Self>,
        _k: FloatTensor<Self>,
        _v: FloatTensor<Self>,
        _o: FloatTensor<Self>,
        _lse: FloatTensor<Self>,
        _grad_o: FloatTensor<Self>,
        _n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_causal_attn_bwd.");
    }

    fn bellows_embedding(
        weights: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsEmbeddingBackward;

        impl<B: BellowsLinearBackend> Backward<B, 1> for BellowsEmbeddingBackward {
            type State = (NodeId, IntTensor<B>);

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_w] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (w_id, indices) = ops.state;
                if let Some(nw) = node_w {
                    let weights =
                        checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(w_id);
                    let dw = B::bellows_embedding_backward(weights, grad, indices);
                    grads.register::<B>(nw.id, dw);
                }
            }
        }

        match BellowsEmbeddingBackward
            .prepare::<C>([weights.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let w_id = prep.checkpoint(&weights);
                prep.finish(
                    (w_id, indices.clone()),
                    B::bellows_embedding(weights.into_primitive(), indices),
                )
            }
            OpsKind::UnTracked(prep) => {
                prep.finish(B::bellows_embedding(weights.into_primitive(), indices))
            }
        }
    }

    fn bellows_embedding_backward(
        _weights: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
        _indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_embedding_backward.");
    }
}

#[cfg(feature = "fusion")]
impl<B: burn_fusion::FusionBackend + BellowsLinearBackend> BellowsLinearBackend
    for burn_fusion::Fusion<B>
{
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = linear_output_shape(&x.shape, &weight.shape);
        let out_dtype = x.dtype;
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let out_id = client.create_empty_handle();
        let out_ir = fusion::TensorIr::uninit(out_id, out_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_no_bias".into(),
            inputs: vec![x_ir.clone(), w_ir.clone()],
            outputs: vec![out_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let out = B::bellows_linear_no_bias(x_t, w_t);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs.next().expect("bellows_linear_no_bias output")
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        // Decompose bias add in Fusion IR so bias addition can fuse with downstream
        // elementwise ops (e.g., GELU or residual add) while keeping the GEMM opaque.
        let target_rank = x.shape.num_dims();
        let d_output = weight.shape[1];
        let y = <Self as BellowsLinearBackend>::bellows_linear_no_bias(x, weight);
        let bias = <Self as FloatTensorOps<Self>>::float_reshape(
            bias,
            unsqueeze_bias_shape(d_output, target_rank),
        );
        <Self as FloatTensorOps<Self>>::float_add(y, bias)
    }

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = linear_x_backward_shape(&weight.shape, &output_grad.shape);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let w_ir = weight.into_ir();
        let g_ir = output_grad.into_ir();
        let out_id = client.create_empty_handle();
        let out_ir = fusion::TensorIr::uninit(out_id, out_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_x_backward".into(),
            inputs: vec![w_ir.clone(), g_ir.clone()],
            outputs: vec![out_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let out = B::bellows_linear_x_backward(w_t, g_t);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs.next().expect("bellows_linear_x_backward output")
    }

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = linear_weight_backward_shape(&x.shape, &output_grad.shape);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let x_ir = x.into_ir();
        let g_ir = output_grad.into_ir();
        let out_id = client.create_empty_handle();
        let out_ir = fusion::TensorIr::uninit(out_id, out_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_weight_backward".into(),
            inputs: vec![x_ir.clone(), g_ir.clone()],
            outputs: vec![out_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let out = B::bellows_linear_weight_backward(x_t, g_t);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs
            .next()
            .expect("bellows_linear_weight_backward output")
    }

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let dx_shape = linear_x_backward_shape(&weight.shape, &output_grad.shape);
        let dw_shape = linear_weight_backward_shape(&x.shape, &output_grad.shape);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let g_ir = output_grad.into_ir();
        let dx_id = client.create_empty_handle();
        let dw_id = client.create_empty_handle();
        let dx_ir = fusion::TensorIr::uninit(dx_id, dx_shape, out_dtype);
        let dw_ir = fusion::TensorIr::uninit(dw_id, dw_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_xw_backward".into(),
            inputs: vec![x_ir.clone(), w_ir.clone(), g_ir.clone()],
            outputs: vec![dx_ir, dw_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let (dx, dw) = B::bellows_linear_xw_backward(x_t, w_t, g_t);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dw_id, dw);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        let dx = outputs.next().expect("bellows_linear_xw_backward dx");
        let dw = outputs.next().expect("bellows_linear_xw_backward dw");
        (dx, dw)
    }

    fn bellows_linear_xwb_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let dx_shape = linear_x_backward_shape(&weight.shape, &output_grad.shape);
        let dw_shape = linear_weight_backward_shape(&x.shape, &output_grad.shape);
        let db_shape = Shape::new([weight.shape[1]]);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let g_ir = output_grad.into_ir();
        let dx_id = client.create_empty_handle();
        let dw_id = client.create_empty_handle();
        let db_id = client.create_empty_handle();
        let dx_ir = fusion::TensorIr::uninit(dx_id, dx_shape, out_dtype);
        let dw_ir = fusion::TensorIr::uninit(dw_id, dw_shape, out_dtype);
        let db_ir = fusion::TensorIr::uninit(db_id, db_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_xwb_backward".into(),
            inputs: vec![x_ir.clone(), w_ir.clone(), g_ir.clone()],
            outputs: vec![dx_ir, dw_ir, db_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let (dx, dw, db) = B::bellows_linear_xwb_backward(x_t, w_t, g_t);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dw_id, dw);
                handles.register_float_tensor::<B>(&db_id, db);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        let dx = outputs.next().expect("bellows_linear_xwb_backward dx");
        let dw = outputs.next().expect("bellows_linear_xwb_backward dw");
        let db = outputs.next().expect("bellows_linear_xwb_backward db");
        (dx, dw, db)
    }

    fn bellows_linear_bias_backward(output_grad: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let rank = output_grad.shape.num_dims();
        let db_shape = Shape::new([output_grad.shape[rank - 1]]);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let g_ir = output_grad.into_ir();
        let db_id = client.create_empty_handle();
        let db_ir = fusion::TensorIr::uninit(db_id, db_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_bias_backward".into(),
            inputs: vec![g_ir.clone()],
            outputs: vec![db_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let db = B::bellows_linear_bias_backward(g_t);
                handles.register_float_tensor::<B>(&db_id, db);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs.next().expect("bellows_linear_bias_backward db")
    }

    fn bellows_causal_attn(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_causal_attn_fwd(q, k, v, n_heads).0
    }

    fn bellows_causal_attn_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let o_shape = q.shape.clone();
        let lse_shape = Shape::new([o_shape[0], n_heads, o_shape[1]]);
        let out_dtype = q.dtype;
        let client = q.client.clone();
        let q_ir = q.into_ir();
        let k_ir = k.into_ir();
        let v_ir = v.into_ir();
        let o_id = client.create_empty_handle();
        let lse_id = client.create_empty_handle();
        let o_ir = fusion::TensorIr::uninit(o_id, o_shape, out_dtype);
        let lse_ir = fusion::TensorIr::uninit(lse_id, lse_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: format!("bellows_causal_attn_fwd_h{n_heads}"),
            inputs: vec![q_ir.clone(), k_ir.clone(), v_ir.clone()],
            outputs: vec![o_ir, lse_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let q_t = handles.get_float_tensor::<B>(&q_ir);
                let k_t = handles.get_float_tensor::<B>(&k_ir);
                let v_t = handles.get_float_tensor::<B>(&v_ir);
                let (o, lse) = B::bellows_causal_attn_fwd(q_t, k_t, v_t, n_heads);
                handles.register_float_tensor::<B>(&o_id, o);
                handles.register_float_tensor::<B>(&lse_id, lse);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        let o = outputs.next().expect("bellows_causal_attn_fwd o");
        let lse = outputs.next().expect("bellows_causal_attn_fwd lse");
        (o, lse)
    }

    fn bellows_causal_attn_bwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let q_shape = q.shape.clone();
        let k_shape = k.shape.clone();
        let v_shape = v.shape.clone();
        let out_dtype = q.dtype;
        let client = q.client.clone();
        let q_ir = q.into_ir();
        let k_ir = k.into_ir();
        let v_ir = v.into_ir();
        let o_ir = o.into_ir();
        let lse_ir = lse.into_ir();
        let go_ir = grad_o.into_ir();
        let dq_id = client.create_empty_handle();
        let dk_id = client.create_empty_handle();
        let dv_id = client.create_empty_handle();
        let dq_ir = fusion::TensorIr::uninit(dq_id, q_shape, out_dtype);
        let dk_ir = fusion::TensorIr::uninit(dk_id, k_shape, out_dtype);
        let dv_ir = fusion::TensorIr::uninit(dv_id, v_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: format!("bellows_causal_attn_bwd_h{n_heads}"),
            inputs: vec![
                q_ir.clone(),
                k_ir.clone(),
                v_ir.clone(),
                o_ir.clone(),
                lse_ir.clone(),
                go_ir.clone(),
            ],
            outputs: vec![dq_ir, dk_ir, dv_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let q_t = handles.get_float_tensor::<B>(&q_ir);
                let k_t = handles.get_float_tensor::<B>(&k_ir);
                let v_t = handles.get_float_tensor::<B>(&v_ir);
                let o_t = handles.get_float_tensor::<B>(&o_ir);
                let lse_t = handles.get_float_tensor::<B>(&lse_ir);
                let go_t = handles.get_float_tensor::<B>(&go_ir);
                let (dq, dk, dv) =
                    B::bellows_causal_attn_bwd(q_t, k_t, v_t, o_t, lse_t, go_t, n_heads);
                handles.register_float_tensor::<B>(&dq_id, dq);
                handles.register_float_tensor::<B>(&dk_id, dk);
                handles.register_float_tensor::<B>(&dv_id, dv);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        let dq = outputs.next().expect("bellows_causal_attn_bwd dq");
        let dk = outputs.next().expect("bellows_causal_attn_bwd dk");
        let dv = outputs.next().expect("bellows_causal_attn_bwd dv");
        (dq, dk, dv)
    }

    fn bellows_embedding(
        weights: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        <Self as ModuleOps<Self>>::embedding(weights, indices)
    }

    fn bellows_embedding_backward(
        weights: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let dw_shape = weights.shape.clone();
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let w_ir = weights.into_ir();
        let g_ir = output_grad.into_ir();
        let idx_ir = indices.into_ir();
        let dw_id = client.create_empty_handle();
        let dw_ir = fusion::TensorIr::uninit(dw_id, dw_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_embedding_backward".into(),
            inputs: vec![w_ir.clone(), g_ir.clone(), idx_ir.clone()],
            outputs: vec![dw_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let idx_t = handles.get_int_tensor::<B>(&idx_ir);
                let dw = B::bellows_embedding_backward(w_t, g_t, idx_t);
                handles.register_float_tensor::<B>(&dw_id, dw);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs.next().expect("bellows_embedding_backward dw")
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn lookup_wgpu_interop(device: &burn_cubecl::CubeDevice) -> Option<Arc<WgpuMetalInterop>> {
    let burn_cubecl::CubeDevice::Wgpu(wgpu_dev) = device else {
        return None;
    };
    let reg = interop_registry().lock().unwrap();
    reg.get(&wgpu_dev.to_id()).cloned()
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn ensure_contiguous_tracked(tensor: CubeTensor) -> CubeTensor {
    if !tensor.meta.is_tiled() && tensor.is_contiguous() {
        return tensor;
    }
    STAT_CONTIGUOUS_COPIES.fetch_add(1, Ordering::Relaxed);
    burn_cubecl::kernel::into_contiguous(tensor)
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[allow(clippy::too_many_arguments)]
fn try_wgpu_metal_gemm(
    a: CubeTensor,
    b: CubeTensor,
    out_shape: Shape,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    kind: GemmKind,
    split_k: usize,
) -> Result<CubeTensor, Box<(CubeTensor, CubeTensor)>> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Box::new((a, b)));
    }
    if a.dtype != DType::F32 || b.dtype != DType::F32 {
        return Err(Box::new((a, b)));
    }
    if a.device != b.device || a.client.is_capturing() {
        return Err(Box::new((a, b)));
    }
    let Some(interop) = lookup_wgpu_interop(&a.device) else {
        return Err(Box::new((a, b)));
    };

    let a_c = ensure_contiguous_tracked(a);
    let b_c = ensure_contiguous_tracked(b);

    let client = a_c.client.clone();
    let device = a_c.device.clone();
    let out_elems = out_shape.num_elements();
    let out_handle = client.empty(out_elems * DType::F32.size());
    let out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        out_shape,
        out_handle.clone(),
        DType::F32,
    );

    let res_a = match client.get_resource::<WgpuServer<AutoCompiler>>(a_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((a_c, b_c))),
    };
    let res_b = match client.get_resource::<WgpuServer<AutoCompiler>>(b_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((a_c, b_c))),
    };
    let res_c = match client.get_resource::<WgpuServer<AutoCompiler>>(out_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((a_c, b_c))),
    };

    let a_bytes = (m as u64)
        .checked_mul(k as u64)
        .and_then(|v| v.checked_mul(4));
    let b_bytes = (k as u64)
        .checked_mul(n as u64)
        .and_then(|v| v.checked_mul(4));
    let c_bytes = (m as u64)
        .checked_mul(n as u64)
        .and_then(|v| v.checked_mul(4));
    let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) = (a_bytes, b_bytes, c_bytes) else {
        return Err(Box::new((a_c, b_c)));
    };
    if res_a.resource().size < a_bytes
        || res_b.resource().size < b_bytes
        || res_c.resource().size < c_bytes
    {
        return Err(Box::new((a_c, b_c)));
    }

    let a_offset = res_a.resource().offset;
    let b_offset = res_b.resource().offset;
    let c_offset = res_c.resource().offset;
    if (a_offset & 3) != 0 || (b_offset & 3) != 0 || (c_offset & 3) != 0 {
        return Err(Box::new((a_c, b_c)));
    }

    // Select final kind respecting 16-byte alignment requirement for w64_f32 float4 loads.
    let (eff_kind, eff_split_k) = if kind.supports_split_k()
        && ((a_offset & 15) != 0 || (b_offset & 15) != 0 || (c_offset & 15) != 0)
    {
        if layout == GemmLayout::TN && m < n && n >= 1024 {
            (GemmKind::MpsF32SwapT, 1)
        } else {
            (GemmKind::MpsF32, 1)
        }
    } else {
        (kind, split_k)
    };

    let params = RawGemmParams::contiguous(
        eff_kind,
        layout,
        m,
        n,
        k,
        a_offset,
        b_offset,
        c_offset,
        eff_split_k,
    );

    // Order prior CubeCL compute passes onto the shared Metal command queue before our
    // MPS/Metal command buffer.
    if client.flush().is_err() {
        return Err(Box::new((a_c, b_c)));
    }

    // Extract raw id<MTLBuffer> pointers sequentially (one as_hal guard at a time so we never
    // hold wgpu's per-device SnatchLock recursively). The buffers remain alive and non-destroyed
    // via ManagedResource pins (res_a, res_b, res_c) until Metal completes the command buffer.
    let raw_ptrs = unsafe {
        let ptr_a = res_a
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let ptr_b = res_b
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let ptr_c = res_c
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (ptr_a, ptr_b, ptr_c)
    };

    let c_clear_len = c_bytes.next_multiple_of(4);
    let exec_result = match raw_ptrs {
        (Some(ptr_a), Some(ptr_b), Some(ptr_c)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            // Only emit wgpu clear_buffer once per uninitialized output slice (during warmup on
            // newly allocated CubeCL pool pages). In steady state this hits the associated-object
            // interval cache and skips clear_buffer completely.
            let c_already_init = unsafe { ctx.buffer_range_is_init(ptr_c, c_offset, c_clear_len) };
            if !c_already_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_mps_init_buf_c"),
                        });
                enc.clear_buffer(&res_c.resource().buffer, c_offset, Some(c_clear_len));
                interop.queue.submit([enc.finish()]);
                unsafe { ctx.buffer_mark_range_init(ptr_c, c_offset, c_clear_len) };
            } else if !skip_empty_submits() {
                // Flush any staged wgpu::Queue::write_buffer copies when tasks_count == 0.
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_gemm_raw(
                    &params,
                    ptr_a,
                    ptr_b,
                    ptr_c,
                    false,
                    Some(Box::new(move || {
                        drop(res_a);
                        drop(res_b);
                        drop(res_c);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            // Advance wgpu's internal completion fence past our committed Metal command buffer
            // so Device::sync() / client.sync() waits for it even without a trailing WGSL pass.
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            match (layout, eff_kind) {
                (GemmLayout::NN, _) => {
                    STAT_MPS_FWD.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::NT, _) => {
                    STAT_MPS_DX.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::TN, GemmKind::MpsF32) => {
                    STAT_MPS_DW.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::TN, GemmKind::MpsF32SwapT) => {
                    STAT_MPS_SWAP_T_DW.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::TN, _) => {
                    STAT_W64_SPLITK_DW.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(out)
        }
        Err(_) => Err(Box::new((a_c, b_c))),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
type XwBackwardFallback = Box<(CubeTensor, CubeTensor, CubeTensor)>;

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[allow(clippy::too_many_arguments)]
fn try_wgpu_metal_xw_backward(
    x: CubeTensor,
    weight: CubeTensor,
    output_grad: CubeTensor,
    dx_shape: Shape,
    dw_shape: Shape,
    m_tok: usize,
    d_in: usize,
    d_out: usize,
    allow_splitk: bool,
) -> Result<(CubeTensor, CubeTensor), XwBackwardFallback> {
    if m_tok == 0 || d_in == 0 || d_out == 0 {
        return Err(Box::new((x, weight, output_grad)));
    }
    if x.dtype != DType::F32 || weight.dtype != DType::F32 || output_grad.dtype != DType::F32 {
        return Err(Box::new((x, weight, output_grad)));
    }
    if x.device != weight.device || x.device != output_grad.device || x.client.is_capturing() {
        return Err(Box::new((x, weight, output_grad)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, weight, output_grad)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let w_c = ensure_contiguous_tracked(weight);
    let g_c = ensure_contiguous_tracked(output_grad);

    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let dx_handle = client.empty(dx_shape.num_elements() * DType::F32.size());
    let dw_handle = client.empty(dw_shape.num_elements() * DType::F32.size());
    let dx_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        dx_shape,
        dx_handle.clone(),
        DType::F32,
    );
    let dw_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        dw_shape,
        dw_handle.clone(),
        DType::F32,
    );

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_w = match client.get_resource::<WgpuServer<AutoCompiler>>(w_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dx = match client.get_resource::<WgpuServer<AutoCompiler>>(dx_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dw = match client.get_resource::<WgpuServer<AutoCompiler>>(dw_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };

    let x_bytes = (m_tok as u64)
        .checked_mul(d_in as u64)
        .and_then(|v| v.checked_mul(4));
    let w_bytes = (d_in as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let g_bytes = (m_tok as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let (Some(x_bytes), Some(w_bytes), Some(g_bytes)) = (x_bytes, w_bytes, g_bytes) else {
        return Err(Box::new((x_c, w_c, g_c)));
    };
    if res_x.resource().size < x_bytes
        || res_w.resource().size < w_bytes
        || res_g.resource().size < g_bytes
        || res_dx.resource().size < x_bytes
        || res_dw.resource().size < w_bytes
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let x_off = res_x.resource().offset;
    let w_off = res_w.resource().offset;
    let g_off = res_g.resource().offset;
    let dx_off = res_dx.resource().offset;
    let dw_off = res_dw.resource().offset;
    if (x_off & 3) != 0
        || (w_off & 3) != 0
        || (g_off & 3) != 0
        || (dx_off & 3) != 0
        || (dw_off & 3) != 0
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let offsets_aligned_16 = (x_off & 15) == 0 && (g_off & 15) == 0 && (dw_off & 15) == 0;
    let (dw_kind, dw_split_k) =
        select_dw_gemm_strategy(d_in, d_out, m_tok, allow_splitk, offsets_aligned_16);

    // Op 1: dX[m_tok, d_in] = G[m_tok, d_out] * W[d_in, d_out]^T (NT)
    let params_dx = RawGemmParams::contiguous(
        GemmKind::MpsF32,
        GemmLayout::NT,
        m_tok,
        d_in,
        d_out,
        g_off,
        w_off,
        dx_off,
        1,
    );
    // Op 2: dW[d_in, d_out] = X[m_tok, d_in]^T * G[m_tok, d_out] (TN)
    let params_dw = RawGemmParams::contiguous(
        dw_kind,
        GemmLayout::TN,
        d_in,
        d_out,
        m_tok,
        x_off,
        g_off,
        dw_off,
        dw_split_k,
    );

    if client.flush().is_err() {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let raw_ptrs = unsafe {
        let px = res_x
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pw = res_w
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pg = res_g
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdx = res_dx
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdw = res_dw
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (px, pw, pg, pdx, pdw)
    };

    let dx_clear_len = x_bytes.next_multiple_of(4);
    let dw_clear_len = w_bytes.next_multiple_of(4);

    let exec_result = match raw_ptrs {
        (Some(px), Some(pw), Some(pg), Some(pdx), Some(pdw)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let dx_init = unsafe { ctx.buffer_range_is_init(pdx, dx_off, dx_clear_len) };
            let dw_init = unsafe { ctx.buffer_range_is_init(pdw, dw_off, dw_clear_len) };
            if !dx_init || !dw_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_mps_init_dx_dw"),
                        });
                if !dx_init {
                    enc.clear_buffer(&res_dx.resource().buffer, dx_off, Some(dx_clear_len));
                }
                if !dw_init {
                    enc.clear_buffer(&res_dw.resource().buffer, dw_off, Some(dw_clear_len));
                }
                interop.queue.submit([enc.finish()]);
                if !dx_init {
                    unsafe { ctx.buffer_mark_range_init(pdx, dx_off, dx_clear_len) };
                }
                if !dw_init {
                    unsafe { ctx.buffer_mark_range_init(pdw, dw_off, dw_clear_len) };
                }
            } else if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_gemm_pair_raw(
                    &params_dx,
                    pg,
                    pw,
                    pdx,
                    &params_dw,
                    px,
                    pg,
                    pdw,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_w);
                        drop(res_g);
                        drop(res_dx);
                        drop(res_dw);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            STAT_MPS_DX.fetch_add(1, Ordering::Relaxed);
            match dw_kind {
                GemmKind::MpsF32 => {
                    STAT_MPS_DW.fetch_add(1, Ordering::Relaxed);
                }
                GemmKind::MpsF32SwapT => {
                    STAT_MPS_SWAP_T_DW.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    STAT_W64_SPLITK_DW.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok((dx_out, dw_out))
        }
        Err(_) => Err(Box::new((x_c, w_c, g_c))),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[allow(clippy::too_many_arguments)]
fn try_wgpu_metal_xwb_backward(
    x: CubeTensor,
    weight: CubeTensor,
    output_grad: CubeTensor,
    dx_shape: Shape,
    dw_shape: Shape,
    m_tok: usize,
    d_in: usize,
    d_out: usize,
    allow_splitk: bool,
) -> Result<(CubeTensor, CubeTensor, CubeTensor), XwBackwardFallback> {
    if m_tok == 0 || d_in == 0 || d_out == 0 {
        return Err(Box::new((x, weight, output_grad)));
    }
    if x.dtype != DType::F32 || weight.dtype != DType::F32 || output_grad.dtype != DType::F32 {
        return Err(Box::new((x, weight, output_grad)));
    }
    if x.device != weight.device || x.device != output_grad.device || x.client.is_capturing() {
        return Err(Box::new((x, weight, output_grad)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, weight, output_grad)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let w_c = ensure_contiguous_tracked(weight);
    let g_c = ensure_contiguous_tracked(output_grad);

    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let dx_handle = client.empty(dx_shape.num_elements() * DType::F32.size());
    let dw_handle = client.empty(dw_shape.num_elements() * DType::F32.size());
    let db_handle = client.empty(d_out * DType::F32.size());
    let dx_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        dx_shape,
        dx_handle.clone(),
        DType::F32,
    );
    let dw_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        dw_shape,
        dw_handle.clone(),
        DType::F32,
    );
    let db_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        Shape::new([d_out]),
        db_handle.clone(),
        DType::F32,
    );

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_w = match client.get_resource::<WgpuServer<AutoCompiler>>(w_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dx = match client.get_resource::<WgpuServer<AutoCompiler>>(dx_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dw = match client.get_resource::<WgpuServer<AutoCompiler>>(dw_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_db = match client.get_resource::<WgpuServer<AutoCompiler>>(db_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };

    let x_bytes = (m_tok as u64)
        .checked_mul(d_in as u64)
        .and_then(|v| v.checked_mul(4));
    let w_bytes = (d_in as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let g_bytes = (m_tok as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let db_bytes = (d_out as u64).checked_mul(4);
    let (Some(x_bytes), Some(w_bytes), Some(g_bytes), Some(db_bytes)) =
        (x_bytes, w_bytes, g_bytes, db_bytes)
    else {
        return Err(Box::new((x_c, w_c, g_c)));
    };
    if res_x.resource().size < x_bytes
        || res_w.resource().size < w_bytes
        || res_g.resource().size < g_bytes
        || res_dx.resource().size < x_bytes
        || res_dw.resource().size < w_bytes
        || res_db.resource().size < db_bytes
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let x_off = res_x.resource().offset;
    let w_off = res_w.resource().offset;
    let g_off = res_g.resource().offset;
    let dx_off = res_dx.resource().offset;
    let dw_off = res_dw.resource().offset;
    let db_off = res_db.resource().offset;
    if (x_off & 3) != 0
        || (w_off & 3) != 0
        || (g_off & 3) != 0
        || (dx_off & 3) != 0
        || (dw_off & 3) != 0
        || (db_off & 3) != 0
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let offsets_aligned_16 = (x_off & 15) == 0 && (g_off & 15) == 0 && (dw_off & 15) == 0;
    let (dw_kind, dw_split_k) =
        select_dw_gemm_strategy(d_in, d_out, m_tok, allow_splitk, offsets_aligned_16);

    let params_dx = RawGemmParams::contiguous(
        GemmKind::MpsF32,
        GemmLayout::NT,
        m_tok,
        d_in,
        d_out,
        g_off,
        w_off,
        dx_off,
        1,
    );
    let params_dw = RawGemmParams::contiguous(
        dw_kind,
        GemmLayout::TN,
        d_in,
        d_out,
        m_tok,
        x_off,
        g_off,
        dw_off,
        dw_split_k,
    );

    if client.flush().is_err() {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let raw_ptrs = unsafe {
        let px = res_x
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pw = res_w
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pg = res_g
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdx = res_dx
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdw = res_dw
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdb = res_db
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (px, pw, pg, pdx, pdw, pdb)
    };

    let dx_clear_len = x_bytes.next_multiple_of(4);
    let dw_clear_len = w_bytes.next_multiple_of(4);
    let db_clear_len = db_bytes.next_multiple_of(4);

    let exec_result = match raw_ptrs {
        (Some(px), Some(pw), Some(pg), Some(pdx), Some(pdw), Some(pdb)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let dx_init = unsafe { ctx.buffer_range_is_init(pdx, dx_off, dx_clear_len) };
            let dw_init = unsafe { ctx.buffer_range_is_init(pdw, dw_off, dw_clear_len) };
            let db_init = unsafe { ctx.buffer_range_is_init(pdb, db_off, db_clear_len) };
            if !dx_init || !dw_init || !db_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_mps_init_dx_dw_db"),
                        });
                if !dx_init {
                    enc.clear_buffer(&res_dx.resource().buffer, dx_off, Some(dx_clear_len));
                }
                if !dw_init {
                    enc.clear_buffer(&res_dw.resource().buffer, dw_off, Some(dw_clear_len));
                }
                if !db_init {
                    enc.clear_buffer(&res_db.resource().buffer, db_off, Some(db_clear_len));
                }
                interop.queue.submit([enc.finish()]);
                if !dx_init {
                    unsafe { ctx.buffer_mark_range_init(pdx, dx_off, dx_clear_len) };
                }
                if !dw_init {
                    unsafe { ctx.buffer_mark_range_init(pdw, dw_off, dw_clear_len) };
                }
                if !db_init {
                    unsafe { ctx.buffer_mark_range_init(pdb, db_off, db_clear_len) };
                }
            } else if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_gemm_pair_with_bias_raw(
                    &params_dx,
                    pg,
                    pw,
                    pdx,
                    &params_dw,
                    px,
                    pg,
                    pdw,
                    m_tok,
                    d_out,
                    pg,
                    g_off,
                    pdb,
                    db_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_w);
                        drop(res_g);
                        drop(res_dx);
                        drop(res_dw);
                        drop(res_db);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            STAT_MPS_DX.fetch_add(1, Ordering::Relaxed);
            match dw_kind {
                GemmKind::MpsF32 => {
                    STAT_MPS_DW.fetch_add(1, Ordering::Relaxed);
                }
                GemmKind::MpsF32SwapT => {
                    STAT_MPS_SWAP_T_DW.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    STAT_W64_SPLITK_DW.fetch_add(1, Ordering::Relaxed);
                }
            }
            STAT_METAL_BIAS_GRAD_FUSED.fetch_add(1, Ordering::Relaxed);
            Ok((dx_out, dw_out, db_out))
        }
        Err(_) => Err(Box::new((x_c, w_c, g_c))),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn try_wgpu_metal_bias_grad(
    output_grad: CubeTensor,
    m_tok: usize,
    d_out: usize,
) -> Result<CubeTensor, Box<CubeTensor>> {
    if m_tok == 0
        || d_out == 0
        || output_grad.dtype != DType::F32
        || output_grad.client.is_capturing()
    {
        return Err(Box::new(output_grad));
    }
    let Some(interop) = lookup_wgpu_interop(&output_grad.device) else {
        return Err(Box::new(output_grad));
    };

    let g_c = ensure_contiguous_tracked(output_grad);
    let client = g_c.client.clone();
    let device = g_c.device.clone();
    let db_handle = client.empty(d_out * DType::F32.size());
    let db_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        Shape::new([d_out]),
        db_handle.clone(),
        DType::F32,
    );

    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new(g_c)),
    };
    let res_db = match client.get_resource::<WgpuServer<AutoCompiler>>(db_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new(g_c)),
    };

    let g_bytes = (m_tok as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let db_bytes = (d_out as u64).checked_mul(4);
    let (Some(g_bytes), Some(db_bytes)) = (g_bytes, db_bytes) else {
        return Err(Box::new(g_c));
    };
    if res_g.resource().size < g_bytes || res_db.resource().size < db_bytes {
        return Err(Box::new(g_c));
    }

    let g_off = res_g.resource().offset;
    let db_off = res_db.resource().offset;
    if (g_off & 3) != 0 || (db_off & 3) != 0 {
        return Err(Box::new(g_c));
    }
    if client.flush().is_err() {
        return Err(Box::new(g_c));
    }

    let raw_ptrs = unsafe {
        let pg = res_g
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdb = res_db
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (pg, pdb)
    };

    let db_clear_len = db_bytes.next_multiple_of(4);
    let exec_result = match raw_ptrs {
        (Some(pg), Some(pdb)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let db_init = unsafe { ctx.buffer_range_is_init(pdb, db_off, db_clear_len) };
            if !db_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_metal_init_db"),
                        });
                enc.clear_buffer(&res_db.resource().buffer, db_off, Some(db_clear_len));
                interop.queue.submit([enc.finish()]);
                unsafe { ctx.buffer_mark_range_init(pdb, db_off, db_clear_len) };
            } else if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_bias_grad_raw(
                    m_tok,
                    d_out,
                    pg,
                    g_off,
                    pdb,
                    db_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_g);
                        drop(res_db);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            STAT_METAL_BIAS_GRAD_STANDALONE.fetch_add(1, Ordering::Relaxed);
            Ok(db_out)
        }
        Err(_) => Err(Box::new(g_c)),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn try_wgpu_metal_causal_attn_fwd(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    n_heads: usize,
) -> Result<(CubeTensor, CubeTensor), XwBackwardFallback> {
    let q_shape = q.shape();
    if q_shape.num_dims() != 3 || k.shape() != q_shape || v.shape() != q_shape {
        return Err(Box::new((q, k, v)));
    }
    let b = q_shape[0];
    let t = q_shape[1];
    let d = q_shape[2];
    if b == 0 || t == 0 || n_heads == 0 || !d.is_multiple_of(n_heads) {
        return Err(Box::new((q, k, v)));
    }
    let dh = d / n_heads;
    if !matches!(dh, 16 | 32 | 64) {
        return Err(Box::new((q, k, v)));
    }
    if q.dtype != DType::F32 || k.dtype != DType::F32 || v.dtype != DType::F32 {
        return Err(Box::new((q, k, v)));
    }
    if q.device != k.device || q.device != v.device || q.client.is_capturing() {
        return Err(Box::new((q, k, v)));
    }
    let Some(interop) = lookup_wgpu_interop(&q.device) else {
        return Err(Box::new((q, k, v)));
    };

    let q_c = ensure_contiguous_tracked(q);
    let k_c = ensure_contiguous_tracked(k);
    let v_c = ensure_contiguous_tracked(v);

    let client = q_c.client.clone();
    let device = q_c.device.clone();
    let o_shape = Shape::new([b, t, d]);
    let lse_shape = Shape::new([b, n_heads, t]);
    let o_handle = client.empty(o_shape.num_elements() * DType::F32.size());
    let lse_handle = client.empty(lse_shape.num_elements() * DType::F32.size());
    let o_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        o_shape,
        o_handle.clone(),
        DType::F32,
    );
    let lse_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        lse_shape,
        lse_handle.clone(),
        DType::F32,
    );

    let res_q = match client.get_resource::<WgpuServer<AutoCompiler>>(q_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_k = match client.get_resource::<WgpuServer<AutoCompiler>>(k_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_v = match client.get_resource::<WgpuServer<AutoCompiler>>(v_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_o = match client.get_resource::<WgpuServer<AutoCompiler>>(o_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_lse = match client.get_resource::<WgpuServer<AutoCompiler>>(lse_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };

    let qkvo_bytes = (b as u64)
        .checked_mul(t as u64)
        .and_then(|x| x.checked_mul(d as u64))
        .and_then(|x| x.checked_mul(4));
    let lse_bytes = (b as u64)
        .checked_mul(n_heads as u64)
        .and_then(|x| x.checked_mul(t as u64))
        .and_then(|x| x.checked_mul(4));
    let (Some(qkvo_bytes), Some(lse_bytes)) = (qkvo_bytes, lse_bytes) else {
        return Err(Box::new((q_c, k_c, v_c)));
    };
    if res_q.resource().size < qkvo_bytes
        || res_k.resource().size < qkvo_bytes
        || res_v.resource().size < qkvo_bytes
        || res_o.resource().size < qkvo_bytes
        || res_lse.resource().size < lse_bytes
    {
        return Err(Box::new((q_c, k_c, v_c)));
    }

    let q_off = res_q.resource().offset;
    let k_off = res_k.resource().offset;
    let v_off = res_v.resource().offset;
    let o_off = res_o.resource().offset;
    let lse_off = res_lse.resource().offset;
    if (q_off & 15) != 0
        || (k_off & 15) != 0
        || (v_off & 15) != 0
        || (o_off & 15) != 0
        || (lse_off & 3) != 0
    {
        return Err(Box::new((q_c, k_c, v_c)));
    }

    if client.flush().is_err() {
        return Err(Box::new((q_c, k_c, v_c)));
    }

    let raw_ptrs = unsafe {
        let pq = res_q
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pk = res_k
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pv = res_v
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let po = res_o
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let plse = res_lse
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (pq, pk, pv, po, plse)
    };

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let o_clear = qkvo_bytes.next_multiple_of(4);
    let lse_clear = lse_bytes.next_multiple_of(4);
    let exec_result = match raw_ptrs {
        (Some(pq), Some(pk), Some(pv), Some(po), Some(plse)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let o_init = unsafe { ctx.buffer_range_is_init(po, o_off, o_clear) };
            let lse_init = unsafe { ctx.buffer_range_is_init(plse, lse_off, lse_clear) };
            if !o_init || !lse_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_metal_init_attn_fwd"),
                        });
                if !o_init {
                    enc.clear_buffer(&res_o.resource().buffer, o_off, Some(o_clear));
                }
                if !lse_init {
                    enc.clear_buffer(&res_lse.resource().buffer, lse_off, Some(lse_clear));
                }
                interop.queue.submit([enc.finish()]);
                if !o_init {
                    unsafe { ctx.buffer_mark_range_init(po, o_off, o_clear) };
                }
                if !lse_init {
                    unsafe { ctx.buffer_mark_range_init(plse, lse_off, lse_clear) };
                }
            } else if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_causal_attn_fwd_raw(
                    b,
                    t,
                    n_heads,
                    dh,
                    scale,
                    pq,
                    q_off,
                    pk,
                    k_off,
                    pv,
                    v_off,
                    po,
                    o_off,
                    plse,
                    lse_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_q);
                        drop(res_k);
                        drop(res_v);
                        drop(res_o);
                        drop(res_lse);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            STAT_METAL_ATTN_FWD.fetch_add(1, Ordering::Relaxed);
            Ok((o_out, lse_out))
        }
        Err(_) => Err(Box::new((q_c, k_c, v_c))),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
type AttnBwdFallback = Box<(
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
)>;

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[allow(clippy::too_many_arguments)]
fn try_wgpu_metal_causal_attn_bwd(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    o: CubeTensor,
    lse: CubeTensor,
    grad_o: CubeTensor,
    n_heads: usize,
) -> Result<(CubeTensor, CubeTensor, CubeTensor), AttnBwdFallback> {
    let q_shape = q.shape();
    if q_shape.num_dims() != 3
        || k.shape() != q_shape
        || v.shape() != q_shape
        || o.shape() != q_shape
        || grad_o.shape() != q_shape
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    let b = q_shape[0];
    let t = q_shape[1];
    let d = q_shape[2];
    if b == 0
        || t == 0
        || n_heads == 0
        || !d.is_multiple_of(n_heads)
        || lse.shape() != Shape::new([b, n_heads, t])
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    let dh = d / n_heads;
    if !matches!(dh, 16 | 32 | 64) {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    if q.dtype != DType::F32
        || k.dtype != DType::F32
        || v.dtype != DType::F32
        || o.dtype != DType::F32
        || lse.dtype != DType::F32
        || grad_o.dtype != DType::F32
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    if q.device != k.device
        || q.device != v.device
        || q.device != o.device
        || q.device != lse.device
        || q.device != grad_o.device
        || q.client.is_capturing()
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    let Some(interop) = lookup_wgpu_interop(&q.device) else {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    };

    let q_c = ensure_contiguous_tracked(q);
    let k_c = ensure_contiguous_tracked(k);
    let v_c = ensure_contiguous_tracked(v);
    let o_c = ensure_contiguous_tracked(o);
    let lse_c = ensure_contiguous_tracked(lse);
    let do_c = ensure_contiguous_tracked(grad_o);

    let client = q_c.client.clone();
    let device = q_c.device.clone();
    let out_shape = Shape::new([b, t, d]);
    let bytes = out_shape.num_elements() * DType::F32.size();
    let dq_handle = client.empty(bytes);
    let dk_handle = client.empty(bytes);
    let dv_handle = client.empty(bytes);
    let dq_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        out_shape.clone(),
        dq_handle.clone(),
        DType::F32,
    );
    let dk_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        out_shape.clone(),
        dk_handle.clone(),
        DType::F32,
    );
    let dv_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        out_shape,
        dv_handle.clone(),
        DType::F32,
    );

    let res_q = match client.get_resource::<WgpuServer<AutoCompiler>>(q_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_k = match client.get_resource::<WgpuServer<AutoCompiler>>(k_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_v = match client.get_resource::<WgpuServer<AutoCompiler>>(v_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_o = match client.get_resource::<WgpuServer<AutoCompiler>>(o_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_lse = match client.get_resource::<WgpuServer<AutoCompiler>>(lse_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_do = match client.get_resource::<WgpuServer<AutoCompiler>>(do_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_dq = match client.get_resource::<WgpuServer<AutoCompiler>>(dq_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_dk = match client.get_resource::<WgpuServer<AutoCompiler>>(dk_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_dv = match client.get_resource::<WgpuServer<AutoCompiler>>(dv_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };

    let qkvo_bytes = (b as u64)
        .checked_mul(t as u64)
        .and_then(|x| x.checked_mul(d as u64))
        .and_then(|x| x.checked_mul(4));
    let lse_bytes = (b as u64)
        .checked_mul(n_heads as u64)
        .and_then(|x| x.checked_mul(t as u64))
        .and_then(|x| x.checked_mul(4));
    let (Some(qkvo_bytes), Some(lse_bytes)) = (qkvo_bytes, lse_bytes) else {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    };
    if res_q.resource().size < qkvo_bytes
        || res_k.resource().size < qkvo_bytes
        || res_v.resource().size < qkvo_bytes
        || res_o.resource().size < qkvo_bytes
        || res_do.resource().size < qkvo_bytes
        || res_lse.resource().size < lse_bytes
        || res_dq.resource().size < qkvo_bytes
        || res_dk.resource().size < qkvo_bytes
        || res_dv.resource().size < qkvo_bytes
    {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    let q_off = res_q.resource().offset;
    let k_off = res_k.resource().offset;
    let v_off = res_v.resource().offset;
    let o_off = res_o.resource().offset;
    let do_off = res_do.resource().offset;
    let lse_off = res_lse.resource().offset;
    let dq_off = res_dq.resource().offset;
    let dk_off = res_dk.resource().offset;
    let dv_off = res_dv.resource().offset;
    if (q_off & 15) != 0
        || (k_off & 15) != 0
        || (v_off & 15) != 0
        || (o_off & 15) != 0
        || (do_off & 15) != 0
        || (lse_off & 3) != 0
        || (dq_off & 15) != 0
        || (dk_off & 15) != 0
        || (dv_off & 15) != 0
    {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    if client.flush().is_err() {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    let raw_ptrs = unsafe {
        let pq = res_q
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pk = res_k
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pv = res_v
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let po = res_o
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdo = res_do
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let plse = res_lse
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdq = res_dq
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdk = res_dk
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdv = res_dv
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (pq, pk, pv, po, pdo, plse, pdq, pdk, pdv)
    };

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let clear_len = qkvo_bytes.next_multiple_of(4);
    let exec_result = match raw_ptrs {
        (
            Some(pq),
            Some(pk),
            Some(pv),
            Some(po),
            Some(pdo),
            Some(plse),
            Some(pdq),
            Some(pdk),
            Some(pdv),
        ) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let dq_init = unsafe { ctx.buffer_range_is_init(pdq, dq_off, clear_len) };
            let dk_init = unsafe { ctx.buffer_range_is_init(pdk, dk_off, clear_len) };
            let dv_init = unsafe { ctx.buffer_range_is_init(pdv, dv_off, clear_len) };
            if !dq_init || !dk_init || !dv_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_metal_init_attn_bwd"),
                        });
                if !dq_init {
                    enc.clear_buffer(&res_dq.resource().buffer, dq_off, Some(clear_len));
                }
                if !dk_init {
                    enc.clear_buffer(&res_dk.resource().buffer, dk_off, Some(clear_len));
                }
                if !dv_init {
                    enc.clear_buffer(&res_dv.resource().buffer, dv_off, Some(clear_len));
                }
                interop.queue.submit([enc.finish()]);
                if !dq_init {
                    unsafe { ctx.buffer_mark_range_init(pdq, dq_off, clear_len) };
                }
                if !dk_init {
                    unsafe { ctx.buffer_mark_range_init(pdk, dk_off, clear_len) };
                }
                if !dv_init {
                    unsafe { ctx.buffer_mark_range_init(pdv, dv_off, clear_len) };
                }
            } else if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_causal_attn_bwd_raw(
                    b,
                    t,
                    n_heads,
                    dh,
                    scale,
                    pq,
                    q_off,
                    pk,
                    k_off,
                    pv,
                    v_off,
                    po,
                    o_off,
                    pdo,
                    do_off,
                    plse,
                    lse_off,
                    pdq,
                    dq_off,
                    pdk,
                    dk_off,
                    pdv,
                    dv_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_q);
                        drop(res_k);
                        drop(res_v);
                        drop(res_o);
                        drop(res_do);
                        drop(res_lse);
                        drop(res_dq);
                        drop(res_dk);
                        drop(res_dv);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            STAT_METAL_ATTN_BWD.fetch_add(1, Ordering::Relaxed);
            Ok((dq_out, dk_out, dv_out))
        }
        Err(_) => Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn try_wgpu_metal_embedding_bwd(
    weights: CubeTensor,
    output_grad: CubeTensor,
    indices: CubeTensor,
) -> Result<CubeTensor, XwBackwardFallback> {
    let w_shape = weights.shape();
    let g_shape = output_grad.shape();
    if w_shape.num_dims() != 2 || g_shape.num_dims() < 2 {
        return Err(Box::new((weights, output_grad, indices)));
    }
    let v = w_shape[0];
    let d = w_shape[1];
    let m = indices.shape().num_elements();
    if v == 0
        || v > 2048
        || d == 0
        || m == 0
        || g_shape[g_shape.num_dims() - 1] != d
        || g_shape.num_elements() != m * d
    {
        return Err(Box::new((weights, output_grad, indices)));
    }
    let (is_i64, idx_elem_bytes) = match indices.dtype {
        DType::I32 => (false, 4u64),
        DType::I64 => (true, 8u64),
        _ => return Err(Box::new((weights, output_grad, indices))),
    };
    if output_grad.dtype != DType::F32
        || weights.device != output_grad.device
        || weights.device != indices.device
        || weights.client.is_capturing()
    {
        return Err(Box::new((weights, output_grad, indices)));
    }
    let Some(interop) = lookup_wgpu_interop(&weights.device) else {
        return Err(Box::new((weights, output_grad, indices)));
    };

    let g_c = ensure_contiguous_tracked(output_grad);
    let idx_c = ensure_contiguous_tracked(indices);
    let client = g_c.client.clone();
    let device = g_c.device.clone();
    let dw_shape = Shape::new([v, d]);
    let dw_handle = client.empty(dw_shape.num_elements() * DType::F32.size());
    let dw_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        dw_shape,
        dw_handle.clone(),
        DType::F32,
    );

    let res_idx = match client.get_resource::<WgpuServer<AutoCompiler>>(idx_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((weights, g_c, idx_c))),
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((weights, g_c, idx_c))),
    };
    let res_dw = match client.get_resource::<WgpuServer<AutoCompiler>>(dw_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((weights, g_c, idx_c))),
    };

    let idx_bytes = (m as u64).checked_mul(idx_elem_bytes);
    let g_bytes = (m as u64)
        .checked_mul(d as u64)
        .and_then(|x| x.checked_mul(4));
    let dw_bytes = (v as u64)
        .checked_mul(d as u64)
        .and_then(|x| x.checked_mul(4));
    let (Some(idx_bytes), Some(g_bytes), Some(dw_bytes)) = (idx_bytes, g_bytes, dw_bytes) else {
        return Err(Box::new((weights, g_c, idx_c)));
    };
    if res_idx.resource().size < idx_bytes
        || res_g.resource().size < g_bytes
        || res_dw.resource().size < dw_bytes
    {
        return Err(Box::new((weights, g_c, idx_c)));
    }

    let idx_off = res_idx.resource().offset;
    let g_off = res_g.resource().offset;
    let dw_off = res_dw.resource().offset;
    if (idx_off & (idx_elem_bytes - 1)) != 0 || (g_off & 3) != 0 || (dw_off & 3) != 0 {
        return Err(Box::new((weights, g_c, idx_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((weights, g_c, idx_c)));
    }

    let raw_ptrs = unsafe {
        let pidx = res_idx
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pg = res_g
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdw = res_dw
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (pidx, pg, pdw)
    };

    let dw_clear = dw_bytes.next_multiple_of(4);
    let exec_result = match raw_ptrs {
        (Some(pidx), Some(pg), Some(pdw)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let dw_init = unsafe { ctx.buffer_range_is_init(pdw, dw_off, dw_clear) };
            if !dw_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_metal_init_emb_dw"),
                        });
                enc.clear_buffer(&res_dw.resource().buffer, dw_off, Some(dw_clear));
                interop.queue.submit([enc.finish()]);
                unsafe { ctx.buffer_mark_range_init(pdw, dw_off, dw_clear) };
            } else if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_embedding_bwd_raw(
                    m,
                    v,
                    d,
                    is_i64,
                    pidx,
                    idx_off,
                    pg,
                    g_off,
                    pdw,
                    dw_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_idx);
                        drop(res_g);
                        drop(res_dw);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            STAT_METAL_EMB_BWD.fetch_add(1, Ordering::Relaxed);
            Ok(dw_out)
        }
        Err(_) => Err(Box::new((weights, g_c, idx_c))),
    }
}

impl BellowsLinearBackend for CubeBackend {
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if linear_accel_mode() != LinearAccelMode::Stock {
                let x_shape = x.shape();
                let w_shape = weight.shape();
                let rank = x_shape.num_dims();
                if rank >= 2 && w_shape.num_dims() == 2 && x_shape[rank - 1] == w_shape[0] {
                    let k = x_shape[rank - 1];
                    let n = w_shape[1];
                    let m = x_shape.num_elements().checked_div(k).unwrap_or(0);
                    let out_shape = linear_output_shape(&x_shape, &w_shape);
                    match try_wgpu_metal_gemm(
                        x,
                        weight,
                        out_shape,
                        GemmLayout::NN,
                        m,
                        n,
                        k,
                        GemmKind::MpsF32,
                        1,
                    ) {
                        Ok(out) => return out,
                        Err(boxed) => {
                            let (x, weight) = *boxed;
                            STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                            return <CubeBackend as ModuleOps<CubeBackend>>::linear(
                                x, weight, None,
                            );
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear(x, weight, None)
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        if linear_accel_mode() == LinearAccelMode::Stock || !mps_linear_compiled() {
            STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return <CubeBackend as ModuleOps<CubeBackend>>::linear(x, weight, Some(bias));
        }
        let target_rank = x.shape().num_dims();
        let d_output = weight.shape()[1];
        let y = <CubeBackend as BellowsLinearBackend>::bellows_linear_no_bias(x, weight);
        let bias = <CubeBackend as FloatTensorOps<CubeBackend>>::float_reshape(
            bias,
            unsqueeze_bias_shape(d_output, target_rank),
        );
        <CubeBackend as FloatTensorOps<CubeBackend>>::float_add(y, bias)
    }

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if linear_accel_mode() != LinearAccelMode::Stock {
                let g_shape = output_grad.shape();
                let w_shape = weight.shape();
                let rank = g_shape.num_dims();
                if rank >= 2 && w_shape.num_dims() == 2 && g_shape[rank - 1] == w_shape[1] {
                    let k = g_shape[rank - 1]; // d_output
                    let n = w_shape[0]; // d_input
                    let m = g_shape.num_elements().checked_div(k).unwrap_or(0);
                    let out_shape = linear_x_backward_shape(&w_shape, &g_shape);
                    // dX[M, d_input] = G[M, d_output] * W[d_input, d_output]^T (NT)
                    match try_wgpu_metal_gemm(
                        output_grad,
                        weight,
                        out_shape,
                        GemmLayout::NT,
                        m,
                        n,
                        k,
                        GemmKind::MpsF32,
                        1,
                    ) {
                        Ok(out) => return out,
                        Err(boxed) => {
                            let (output_grad, weight) = *boxed;
                            STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                            return <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(
                                weight,
                                output_grad,
                            );
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(weight, output_grad)
    }

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let mode = linear_accel_mode();
            if mode != LinearAccelMode::Stock {
                let x_shape = x.shape();
                let g_shape = output_grad.shape();
                let xr = x_shape.num_dims();
                let gr = g_shape.num_dims();
                if xr >= 2 && gr >= 2 {
                    let m = x_shape[xr - 1]; // d_input
                    let n = g_shape[gr - 1]; // d_output
                    let kx = x_shape.num_elements().checked_div(m).unwrap_or(0);
                    let kg = g_shape.num_elements().checked_div(n).unwrap_or(0);
                    if kx == kg && kx > 0 {
                        let out_shape = linear_weight_backward_shape(&x_shape, &g_shape);
                        let allow_splitk = mode == LinearAccelMode::MpsSplitK;
                        let (kind, split_k) = select_dw_gemm_strategy(m, n, kx, allow_splitk, true);
                        // dW[d_input, d_output] = X[M_tok, d_input]^T * G[M_tok, d_output] (TN)
                        match try_wgpu_metal_gemm(
                            x,
                            output_grad,
                            out_shape,
                            GemmLayout::TN,
                            m,
                            n,
                            kx,
                            kind,
                            split_k,
                        ) {
                            Ok(out) => return out,
                            Err(boxed) => {
                                let (x, output_grad) = *boxed;
                                STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                                return <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(
                                    x,
                                    output_grad,
                                );
                            }
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(x, output_grad)
    }

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let mode = linear_accel_mode();
            if mode != LinearAccelMode::Stock {
                let x_shape = x.shape();
                let w_shape = weight.shape();
                let g_shape = output_grad.shape();
                let xr = x_shape.num_dims();
                let gr = g_shape.num_dims();
                if xr >= 2
                    && gr >= 2
                    && w_shape.num_dims() == 2
                    && x_shape[xr - 1] == w_shape[0]
                    && g_shape[gr - 1] == w_shape[1]
                {
                    let d_in = w_shape[0];
                    let d_out = w_shape[1];
                    let m_x = x_shape.num_elements().checked_div(d_in).unwrap_or(0);
                    let m_g = g_shape.num_elements().checked_div(d_out).unwrap_or(0);
                    if m_x == m_g && m_x > 0 {
                        let dx_shape = linear_x_backward_shape(&w_shape, &g_shape);
                        let dw_shape = linear_weight_backward_shape(&x_shape, &g_shape);
                        let allow_splitk = mode == LinearAccelMode::MpsSplitK;
                        match try_wgpu_metal_xw_backward(
                            x,
                            weight,
                            output_grad,
                            dx_shape,
                            dw_shape,
                            m_x,
                            d_in,
                            d_out,
                            allow_splitk,
                        ) {
                            Ok(pair) => return pair,
                            Err(boxed) => {
                                let (x, weight, output_grad) = *boxed;
                                STAT_STOCK_FALLBACKS.fetch_add(2, Ordering::Relaxed);
                                let dx = <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(
                                    weight,
                                    output_grad.clone(),
                                );
                                let dw =
                                    <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(
                                        x,
                                        output_grad,
                                    );
                                return (dx, dw);
                            }
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(2, Ordering::Relaxed);
        let dx =
            <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(weight, output_grad.clone());
        let dw = <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(x, output_grad);
        (dx, dw)
    }

    fn bellows_linear_xwb_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let mode = linear_accel_mode();
            if mode != LinearAccelMode::Stock && bias_grad_accel_mode() == MetalOpMode::Metal {
                let x_shape = x.shape();
                let w_shape = weight.shape();
                let g_shape = output_grad.shape();
                let xr = x_shape.num_dims();
                let gr = g_shape.num_dims();
                if xr >= 2
                    && gr >= 2
                    && w_shape.num_dims() == 2
                    && x_shape[xr - 1] == w_shape[0]
                    && g_shape[gr - 1] == w_shape[1]
                {
                    let d_in = w_shape[0];
                    let d_out = w_shape[1];
                    let m_x = x_shape.num_elements().checked_div(d_in).unwrap_or(0);
                    let m_g = g_shape.num_elements().checked_div(d_out).unwrap_or(0);
                    if m_x == m_g && m_x > 0 {
                        let dx_shape = linear_x_backward_shape(&w_shape, &g_shape);
                        let dw_shape = linear_weight_backward_shape(&x_shape, &g_shape);
                        let allow_splitk = mode == LinearAccelMode::MpsSplitK;
                        match try_wgpu_metal_xwb_backward(
                            x,
                            weight,
                            output_grad,
                            dx_shape,
                            dw_shape,
                            m_x,
                            d_in,
                            d_out,
                            allow_splitk,
                        ) {
                            Ok(triple) => return triple,
                            Err(boxed) => {
                                let (x, weight, output_grad) = *boxed;
                                STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                                let (dx, dw) = <CubeBackend as BellowsLinearBackend>::bellows_linear_xw_backward(
                                    x,
                                    weight,
                                    output_grad.clone(),
                                );
                                let db =
                                    <CubeBackend as ModuleOps<CubeBackend>>::linear_bias_backward(
                                        output_grad,
                                    );
                                return (dx, dw, db);
                            }
                        }
                    }
                }
            }
        }
        let (dx, dw) = <CubeBackend as BellowsLinearBackend>::bellows_linear_xw_backward(
            x,
            weight,
            output_grad.clone(),
        );
        let db = <CubeBackend as BellowsLinearBackend>::bellows_linear_bias_backward(output_grad);
        (dx, dw, db)
    }

    fn bellows_linear_bias_backward(output_grad: FloatTensor<Self>) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if bias_grad_accel_mode() == MetalOpMode::Metal {
                let g_shape = output_grad.shape();
                let rank = g_shape.num_dims();
                if rank >= 2 {
                    let d_out = g_shape[rank - 1];
                    let m_tok = g_shape.num_elements().checked_div(d_out).unwrap_or(0);
                    if m_tok > 0 && d_out > 0 {
                        match try_wgpu_metal_bias_grad(output_grad, m_tok, d_out) {
                            Ok(db) => return db,
                            Err(boxed) => {
                                STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                                return <CubeBackend as ModuleOps<CubeBackend>>::linear_bias_backward(
                                    *boxed,
                                );
                            }
                        }
                    }
                }
            }
        }
        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear_bias_backward(output_grad)
    }

    fn bellows_causal_attn(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_causal_attn_fwd(q, k, v, n_heads).0
    }

    fn bellows_causal_attn_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if attn_accel_mode() == MetalOpMode::Metal {
                match try_wgpu_metal_causal_attn_fwd(q, k, v, n_heads) {
                    Ok(res) => return res,
                    Err(boxed) => {
                        let (q, k, v) = *boxed;
                        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        return causal_attn_fwd_fallback::<CubeBackend>(q, k, v, n_heads);
                    }
                }
            }
        }
        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        causal_attn_fwd_fallback::<CubeBackend>(q, k, v, n_heads)
    }

    fn bellows_causal_attn_bwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if attn_accel_mode() == MetalOpMode::Metal {
                match try_wgpu_metal_causal_attn_bwd(q, k, v, o, lse, grad_o, n_heads) {
                    Ok(res) => return res,
                    Err(boxed) => {
                        let (q, k, v, o, lse, grad_o) = *boxed;
                        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        return causal_attn_bwd_fallback::<CubeBackend>(
                            q, k, v, o, lse, grad_o, n_heads,
                        );
                    }
                }
            }
        }
        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        causal_attn_bwd_fallback::<CubeBackend>(q, k, v, o, lse, grad_o, n_heads)
    }

    fn bellows_embedding(
        weights: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        <CubeBackend as ModuleOps<CubeBackend>>::embedding(weights, indices)
    }

    fn bellows_embedding_backward(
        weights: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if emb_bwd_accel_mode() == MetalOpMode::Metal {
                match try_wgpu_metal_embedding_bwd(weights, output_grad, indices) {
                    Ok(dw) => return dw,
                    Err(boxed) => {
                        let (weights, output_grad, indices) = *boxed;
                        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        return <CubeBackend as ModuleOps<CubeBackend>>::embedding_backward(
                            weights,
                            output_grad,
                            indices,
                        );
                    }
                }
            }
        }
        STAT_T5_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::embedding_backward(weights, output_grad, indices)
    }
}

/// Public tensor-level entry point invoking our `#[backend_extension]` directly.
pub fn bellows_linear_tensor<const D: usize>(
    input: Tensor<D>,
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
) -> Tensor<D> {
    let out = match bias {
        Some(b) => Dispatch::bellows_linear_with_bias(
            input.into_dispatch(),
            weight.into_dispatch(),
            b.into_dispatch(),
        ),
        None => Dispatch::bellows_linear_no_bias(input.into_dispatch(), weight.into_dispatch()),
    };
    Tensor::from_dispatch(out)
}

/// Public tensor-level entry point for fused strict-FP32 causal self-attention on `[B, T, D]`.
pub fn bellows_causal_attn_tensor(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    n_heads: usize,
) -> Tensor<3> {
    let out = Dispatch::bellows_causal_attn(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_heads,
    );
    Tensor::from_dispatch(out)
}

/// Public tensor-level entry point for embedding with zero-atomic Metal backward.
pub fn bellows_embedding_tensor(weights: Tensor<2>, indices: Tensor<2, Int>) -> Tensor<3> {
    let out = Dispatch::bellows_embedding(weights.into_dispatch(), indices.into_dispatch());
    Tensor::from_dispatch(out)
}

/// Reversible linear forward used by `CausalLm`.
///
/// When both linear and bias-grad acceleration are `Stock`, delegates directly to Burn's stock
/// `Linear::forward` with zero extension dispatch overhead.
pub fn linear_forward<const D: usize>(linear: &Linear, input: Tensor<D>) -> Tensor<D> {
    if linear_accel_mode() == LinearAccelMode::Stock && bias_grad_accel_mode() == MetalOpMode::Stock
    {
        return linear.forward(input);
    }
    let weight = linear.weight.val();
    let [d_input, _] = weight.dims();
    let dims = input.dims();
    assert_eq!(
        dims[D - 1],
        d_input,
        "linear input last dim ({}) != weight d_input ({d_input})",
        dims[D - 1]
    );
    bellows_linear_tensor(input, weight, linear.bias.as_ref().map(|b| b.val()))
}

/// Reversible token embedding forward used by `CausalLm`.
///
/// When `emb_bwd_accel_mode() == MetalOpMode::Stock`, delegates directly to Burn's stock
/// `Embedding::forward` with zero overhead.
pub fn embedding_forward(embedding: &Embedding, indices: Tensor<2, Int>) -> Tensor<3> {
    if emb_bwd_accel_mode() == MetalOpMode::Stock {
        return embedding.forward(indices);
    }
    bellows_embedding_tensor(embedding.weight.val(), indices)
}
