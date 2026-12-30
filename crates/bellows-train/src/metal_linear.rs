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
use burn::nn::{Embedding, LayerNorm, Linear};
use burn::tensor::{DType, FloatDType, Int, Shape, Slice, Tensor, TensorData};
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

/// Training precision mode (T4).
///
/// Default is strict `Fp32` so all prior T0..T5 behavior is preserved unchanged.
/// `AmpFp16` executes linear GEMMs, fused QKV, GELU, and attention I/O in FP16 while strictly
/// preserving FP32 accumulation, FP32 residual stream, FP32 LayerNorm stats, FP32 softmax/LSE,
/// FP32 Cross-Entropy logits, FP32 master weights, FP32 parameter gradients, and FP32 AdamW state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PrecisionMode {
    Fp32 = 0,
    AmpFp16 = 1,
}

impl PrecisionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::AmpFp16 => "amp-fp16",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::AmpFp16,
            _ => Self::Fp32,
        }
    }
}

impl FromStr for PrecisionMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" | "off" | "stock" => Ok(Self::Fp32),
            "amp-fp16" | "amp_fp16" | "amp" | "fp16" | "f16" => Ok(Self::AmpFp16),
            other => Err(format!(
                "invalid precision mode `{other}`; expected fp32 or amp-fp16"
            )),
        }
    }
}

/// Deterministic orientation policy for cached AMP FP16 linear weights.
///
/// Storing `W` transposed (`[d_out, d_in]`) for wide expansion projections (`d_out > d_in &&
/// d_out >= 1024`, e.g., MLP `fc1` `512 -> 2048`) puts forward (`NT`) and backward `dX` (`NN`)
/// onto Apple MPS's highest-throughput tile paths (`19.7` and `16.2 TFLOP/s` on Vega II).
pub fn amp_linear_store_w_transposed(d_in: usize, d_out: usize) -> bool {
    d_out > d_in && d_out >= 1024
}

static LINEAR_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static ATTN_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static BIAS_GRAD_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static EMB_BWD_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static LN_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static GELU_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static OPTIM_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);
static PRECISION_MODE: AtomicU8 = AtomicU8::new(0);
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
static STAT_METAL_LN_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_LN_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_GELU_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_GELU_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ATTN_F16_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ATTN_F16_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_AMP_LINEAR_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_AMP_LINEAR_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_AMP_QKV_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_AMP_QKV_BWD: AtomicU64 = AtomicU64::new(0);
static STAT_T4_OP_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_GLOBAL_NORM: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ADAMW: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ADAMW_INPLACE: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_ADAMW_OUTOFPLACE: AtomicU64 = AtomicU64::new(0);
static STAT_METAL_GRAD_ACCUM: AtomicU64 = AtomicU64::new(0);
static STAT_T6_OPTIM_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_ln_fwd() {
    STAT_METAL_LN_FWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_ln_bwd() {
    STAT_METAL_LN_BWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_gelu_fwd() {
    STAT_METAL_GELU_FWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_gelu_bwd() {
    STAT_METAL_GELU_BWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_attn_f16_fwd() {
    STAT_METAL_ATTN_F16_FWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_attn_f16_bwd() {
    STAT_METAL_ATTN_F16_BWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_amp_linear_fwd() {
    STAT_AMP_LINEAR_FWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_amp_linear_bwd() {
    STAT_AMP_LINEAR_BWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_amp_qkv_fwd() {
    STAT_AMP_QKV_FWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_amp_qkv_bwd() {
    STAT_AMP_QKV_BWD.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_global_norm() {
    STAT_METAL_GLOBAL_NORM.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_adamw() {
    STAT_METAL_ADAMW.fetch_add(1, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_adamw_inplace(inplace: u64, out_of_place: u64) {
    STAT_METAL_ADAMW_INPLACE.fetch_add(inplace, Ordering::Relaxed);
    STAT_METAL_ADAMW_OUTOFPLACE.fetch_add(out_of_place, Ordering::Relaxed);
}
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn record_metal_grad_accum() {
    STAT_METAL_GRAD_ACCUM.fetch_add(1, Ordering::Relaxed);
}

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
    #[serde(default)]
    pub metal_ln_fwd: u64,
    #[serde(default)]
    pub metal_ln_bwd: u64,
    #[serde(default)]
    pub metal_gelu_fwd: u64,
    #[serde(default)]
    pub metal_gelu_bwd: u64,
    #[serde(default)]
    pub metal_attn_f16_fwd: u64,
    #[serde(default)]
    pub metal_attn_f16_bwd: u64,
    #[serde(default)]
    pub amp_linear_fwd: u64,
    #[serde(default)]
    pub amp_linear_bwd: u64,
    #[serde(default)]
    pub amp_qkv_fwd: u64,
    #[serde(default)]
    pub amp_qkv_bwd: u64,
    #[serde(default)]
    pub t4_op_fallbacks: u64,
    #[serde(default)]
    pub metal_global_norm: u64,
    #[serde(default)]
    pub metal_adamw: u64,
    #[serde(default)]
    pub metal_adamw_inplace_tensors: u64,
    #[serde(default)]
    pub metal_adamw_outofplace_tensors: u64,
    #[serde(default)]
    pub metal_grad_accum: u64,
    #[serde(default)]
    pub t6_optim_fallbacks: u64,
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
            + self.metal_ln_fwd
            + self.metal_ln_bwd
            + self.metal_gelu_fwd
            + self.metal_gelu_bwd
            + self.metal_attn_f16_fwd
            + self.metal_attn_f16_bwd
            + self.amp_linear_fwd
            + self.amp_linear_bwd
            + self.amp_qkv_fwd
            + self.amp_qkv_bwd
            + self.metal_global_norm
            + self.metal_adamw
            + self.metal_grad_accum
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

pub fn ln_accel_mode() -> MetalOpMode {
    MetalOpMode::from_u8(LN_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_ln_accel_mode(mode: MetalOpMode) -> Result<(), String> {
    if mode != MetalOpMode::Stock && !mps_linear_compiled() {
        return Err(
            "metal layernorm acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    LN_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

pub fn ln_accel_mode_from_env() -> Result<MetalOpMode, String> {
    match std::env::var("BELLOWS_LN_BACKEND") {
        Ok(val) if !val.trim().is_empty() => MetalOpMode::from_str(&val),
        _ => Ok(MetalOpMode::Stock),
    }
}

pub fn gelu_accel_mode() -> MetalOpMode {
    MetalOpMode::from_u8(GELU_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_gelu_accel_mode(mode: MetalOpMode) -> Result<(), String> {
    if mode != MetalOpMode::Stock && !mps_linear_compiled() {
        return Err(
            "metal gelu acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    GELU_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

pub fn gelu_accel_mode_from_env() -> Result<MetalOpMode, String> {
    match std::env::var("BELLOWS_GELU_BACKEND") {
        Ok(val) if !val.trim().is_empty() => MetalOpMode::from_str(&val),
        _ => Ok(MetalOpMode::Stock),
    }
}

pub fn optim_accel_mode() -> MetalOpMode {
    MetalOpMode::from_u8(OPTIM_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_optim_accel_mode(mode: MetalOpMode) -> Result<(), String> {
    if mode != MetalOpMode::Stock && !mps_linear_compiled() {
        return Err(
            "metal optimizer acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    OPTIM_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

pub fn optim_accel_mode_from_env() -> Result<MetalOpMode, String> {
    match std::env::var("BELLOWS_OPTIM_BACKEND") {
        Ok(val) if !val.trim().is_empty() => MetalOpMode::from_str(&val),
        _ => Ok(MetalOpMode::Stock),
    }
}

pub fn precision_mode() -> PrecisionMode {
    PrecisionMode::from_u8(PRECISION_MODE.load(Ordering::Relaxed))
}

/// Effective FP32 linear backend mode: respects explicit `--linear-backend` in FP32 mode, and
/// upgrades FP32-protected layers (such as `lm_head`) to `MpsSplitK` under `AmpFp16` so they
/// run on Apple MPS FP32 instead of falling back to WGSL.
#[inline]
fn effective_fp32_linear_mode() -> LinearAccelMode {
    let mode = linear_accel_mode();
    if mode != LinearAccelMode::Stock {
        mode
    } else if precision_mode() == PrecisionMode::AmpFp16 && mps_linear_compiled() {
        LinearAccelMode::MpsSplitK
    } else {
        LinearAccelMode::Stock
    }
}

/// Effective FP32 linear bias-gradient mode (upgrades to `Metal` under `AmpFp16` for FP32 layers).
#[inline]
fn effective_fp32_bias_grad_mode() -> MetalOpMode {
    let mode = bias_grad_accel_mode();
    if mode != MetalOpMode::Stock {
        mode
    } else if precision_mode() == PrecisionMode::AmpFp16 && mps_linear_compiled() {
        MetalOpMode::Metal
    } else {
        MetalOpMode::Stock
    }
}

pub fn set_precision_mode(mode: PrecisionMode) {
    PRECISION_MODE.store(mode as u8, Ordering::Relaxed);
}

pub fn precision_mode_from_env() -> Result<PrecisionMode, String> {
    match std::env::var("BELLOWS_PRECISION") {
        Ok(val) if !val.trim().is_empty() => PrecisionMode::from_str(&val),
        _ => Ok(PrecisionMode::Fp32),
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
        metal_ln_fwd: STAT_METAL_LN_FWD.load(Ordering::Relaxed),
        metal_ln_bwd: STAT_METAL_LN_BWD.load(Ordering::Relaxed),
        metal_gelu_fwd: STAT_METAL_GELU_FWD.load(Ordering::Relaxed),
        metal_gelu_bwd: STAT_METAL_GELU_BWD.load(Ordering::Relaxed),
        metal_attn_f16_fwd: STAT_METAL_ATTN_F16_FWD.load(Ordering::Relaxed),
        metal_attn_f16_bwd: STAT_METAL_ATTN_F16_BWD.load(Ordering::Relaxed),
        amp_linear_fwd: STAT_AMP_LINEAR_FWD.load(Ordering::Relaxed),
        amp_linear_bwd: STAT_AMP_LINEAR_BWD.load(Ordering::Relaxed),
        amp_qkv_fwd: STAT_AMP_QKV_FWD.load(Ordering::Relaxed),
        amp_qkv_bwd: STAT_AMP_QKV_BWD.load(Ordering::Relaxed),
        t4_op_fallbacks: STAT_T4_OP_FALLBACKS.load(Ordering::Relaxed),
        metal_global_norm: STAT_METAL_GLOBAL_NORM.load(Ordering::Relaxed),
        metal_adamw: STAT_METAL_ADAMW.load(Ordering::Relaxed),
        metal_adamw_inplace_tensors: STAT_METAL_ADAMW_INPLACE.load(Ordering::Relaxed),
        metal_adamw_outofplace_tensors: STAT_METAL_ADAMW_OUTOFPLACE.load(Ordering::Relaxed),
        metal_grad_accum: STAT_METAL_GRAD_ACCUM.load(Ordering::Relaxed),
        t6_optim_fallbacks: STAT_T6_OPTIM_FALLBACKS.load(Ordering::Relaxed),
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
    STAT_METAL_LN_FWD.store(0, Ordering::Relaxed);
    STAT_METAL_LN_BWD.store(0, Ordering::Relaxed);
    STAT_METAL_GELU_FWD.store(0, Ordering::Relaxed);
    STAT_METAL_GELU_BWD.store(0, Ordering::Relaxed);
    STAT_METAL_ATTN_F16_FWD.store(0, Ordering::Relaxed);
    STAT_METAL_ATTN_F16_BWD.store(0, Ordering::Relaxed);
    STAT_AMP_LINEAR_FWD.store(0, Ordering::Relaxed);
    STAT_AMP_LINEAR_BWD.store(0, Ordering::Relaxed);
    STAT_AMP_QKV_FWD.store(0, Ordering::Relaxed);
    STAT_AMP_QKV_BWD.store(0, Ordering::Relaxed);
    STAT_T4_OP_FALLBACKS.store(0, Ordering::Relaxed);
    STAT_METAL_GLOBAL_NORM.store(0, Ordering::Relaxed);
    STAT_METAL_ADAMW.store(0, Ordering::Relaxed);
    STAT_METAL_ADAMW_INPLACE.store(0, Ordering::Relaxed);
    STAT_METAL_ADAMW_OUTOFPLACE.store(0, Ordering::Relaxed);
    STAT_METAL_GRAD_ACCUM.store(0, Ordering::Relaxed);
    STAT_T6_OPTIM_FALLBACKS.store(0, Ordering::Relaxed);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) struct WgpuMetalInterop {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) ctx: Mutex<MetalExternalContext>,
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

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wgpu_metal_audit_t4_pipelines(
    discrete_index: usize,
) -> Result<Vec<(String, u32, u32)>, String> {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let interop = {
        let reg = interop_registry().lock().unwrap();
        reg.get(&wgpu_dev.to_id()).cloned()
    }
    .ok_or_else(|| "wgpu Metal interop not registered for device".to_string())?;
    let ctx = interop.ctx.lock().unwrap();
    ctx.audit_t4_pipelines()
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wgpu_metal_audit_t4_pipelines(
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

fn cast_float_if_needed<B: Backend>(t: FloatTensor<B>, target: FloatDType) -> FloatTensor<B> {
    let target_dt: DType = target.into();
    if t.dtype() == target_dt {
        t
    } else {
        B::float_cast(t, target)
    }
}

fn causal_attn_fwd_fallback<B: Backend>(
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    n_heads: usize,
) -> (FloatTensor<B>, FloatTensor<B>) {
    let orig_dtype = q.dtype();
    let q = cast_float_if_needed::<B>(q, FloatDType::F32);
    let k = cast_float_if_needed::<B>(k, FloatDType::F32);
    let v = cast_float_if_needed::<B>(v, FloatDType::F32);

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
    let o_f32 = B::float_reshape(B::float_swap_dims(o4, 1, 2), Shape::new([b, t, d]));
    let o = if orig_dtype == DType::F16 {
        B::float_cast(o_f32, FloatDType::F16)
    } else {
        o_f32
    };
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
    let orig_dtype = q.dtype();
    let q = cast_float_if_needed::<B>(q, FloatDType::F32);
    let k = cast_float_if_needed::<B>(k, FloatDType::F32);
    let v = cast_float_if_needed::<B>(v, FloatDType::F32);
    let o = cast_float_if_needed::<B>(o, FloatDType::F32);
    let lse = cast_float_if_needed::<B>(lse, FloatDType::F32);
    let grad_o = cast_float_if_needed::<B>(grad_o, FloatDType::F32);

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

    let dq_f32 = B::float_reshape(B::float_swap_dims(dq4, 1, 2), Shape::new([b, t, d]));
    let dk_f32 = B::float_reshape(B::float_swap_dims(dk4, 1, 2), Shape::new([b, t, d]));
    let dv_f32 = B::float_reshape(B::float_swap_dims(dv4, 1, 2), Shape::new([b, t, d]));
    if orig_dtype == DType::F16 {
        (
            B::float_cast(dq_f32, FloatDType::F16),
            B::float_cast(dk_f32, FloatDType::F16),
            B::float_cast(dv_f32, FloatDType::F16),
        )
    } else {
        (dq_f32, dk_f32, dv_f32)
    }
}

fn layernorm_fwd_fallback<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    beta: Option<FloatTensor<B>>,
    eps: f32,
    out_f16: bool,
) -> (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) {
    let x_shape = x.shape();
    let rank = x_shape.num_dims();
    let d = x_shape[rank - 1];
    let m = x_shape.num_elements() / d;
    let x2 = B::float_reshape(x, Shape::new([m, d]));
    let mean2 = B::float_mean_dim(x2.clone(), 1);
    let centered = B::float_sub(x2, mean2.clone());
    let var2 = B::float_mean_dim(B::float_mul(centered.clone(), centered.clone()), 1);
    let rstd2 = B::float_recip(B::float_sqrt(B::float_add_scalar(var2, eps.into())));
    let xhat = B::float_mul(centered, rstd2.clone());
    let g2 = B::float_reshape(gamma, Shape::new([1, d]));
    let mut y2 = B::float_mul(xhat, g2);
    if let Some(b) = beta {
        let b2 = B::float_reshape(b, Shape::new([1, d]));
        y2 = B::float_add(y2, b2);
    }
    let y_f32 = B::float_reshape(y2, x_shape);
    let y = if out_f16 {
        B::float_cast(y_f32, FloatDType::F16)
    } else {
        y_f32
    };
    let mean = B::float_reshape(mean2, Shape::new([m]));
    let rstd = B::float_reshape(rstd2, Shape::new([m]));
    (y, mean, rstd)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn layernorm_bwd_fallback<B: Backend>(
    x: FloatTensor<B>,
    grad_y: FloatTensor<B>,
    gamma: FloatTensor<B>,
    mean: FloatTensor<B>,
    rstd: FloatTensor<B>,
    want_db: bool,
) -> (FloatTensor<B>, FloatTensor<B>, Option<FloatTensor<B>>) {
    let x_shape = x.shape();
    let rank = x_shape.num_dims();
    let d = x_shape[rank - 1];
    let m = x_shape.num_elements() / d;
    let x2 = B::float_reshape(x, Shape::new([m, d]));
    let dy_f32 = cast_float_if_needed::<B>(grad_y, FloatDType::F32);
    let dy2 = B::float_reshape(dy_f32, Shape::new([m, d]));
    let mean2 = B::float_reshape(mean, Shape::new([m, 1]));
    let rstd2 = B::float_reshape(rstd, Shape::new([m, 1]));
    let g2 = B::float_reshape(gamma, Shape::new([1, d]));

    let xhat = B::float_mul(B::float_sub(x2, mean2), rstd2.clone());
    let dy_g = B::float_mul(dy2.clone(), g2);
    let c1 = B::float_mean_dim(dy_g.clone(), 1);
    let c2 = B::float_mean_dim(B::float_mul(dy_g.clone(), xhat.clone()), 1);
    let dx2 = B::float_mul(
        B::float_sub(B::float_sub(dy_g, c1), B::float_mul(xhat.clone(), c2)),
        rstd2,
    );
    let dx = B::float_reshape(dx2, x_shape);
    let dg = B::float_reshape(
        B::float_sum_dim(B::float_mul(dy2.clone(), xhat), 0),
        Shape::new([d]),
    );
    let db = want_db.then(|| B::float_reshape(B::float_sum_dim(dy2, 0), Shape::new([d])));
    (dx, dg, db)
}

fn gelu_fwd_fallback<B: Backend>(x: FloatTensor<B>) -> FloatTensor<B> {
    let orig_dtype = x.dtype();
    let xf = cast_float_if_needed::<B>(x, FloatDType::F32);
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let erf_v = B::float_erf(B::float_mul_scalar(xf.clone(), inv_sqrt2.into()));
    let y_f32 = B::float_mul(
        B::float_mul_scalar(xf, 0.5_f32.into()),
        B::float_add_scalar(erf_v, 1.0_f32.into()),
    );
    if orig_dtype == DType::F16 {
        B::float_cast(y_f32, FloatDType::F16)
    } else {
        y_f32
    }
}

fn gelu_bwd_fallback<B: Backend>(x: FloatTensor<B>, grad_y: FloatTensor<B>) -> FloatTensor<B> {
    let orig_dtype = x.dtype();
    let xf = cast_float_if_needed::<B>(x, FloatDType::F32);
    let dy = cast_float_if_needed::<B>(grad_y, FloatDType::F32);
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let inv_sqrt_2pi: f32 = (2.0 * std::f32::consts::PI).sqrt().recip();
    let cdf = B::float_mul_scalar(
        B::float_add_scalar(
            B::float_erf(B::float_mul_scalar(xf.clone(), inv_sqrt2.into())),
            1.0_f32.into(),
        ),
        0.5_f32.into(),
    );
    let pdf = B::float_mul_scalar(
        B::float_exp(B::float_mul_scalar(
            B::float_mul(xf.clone(), xf.clone()),
            (-0.5_f32).into(),
        )),
        inv_sqrt_2pi.into(),
    );
    let grad_scale = B::float_add(cdf, B::float_mul(xf, pdf));
    let dx_f32 = B::float_mul(dy, grad_scale);
    if orig_dtype == DType::F16 {
        B::float_cast(dx_f32, FloatDType::F16)
    } else {
        dx_f32
    }
}

fn amp_linear_fwd_fallback<B: Backend>(
    x: FloatTensor<B>,
    weight: FloatTensor<B>,
    bias: Option<FloatTensor<B>>,
    out_f16: bool,
) -> (FloatTensor<B>, FloatTensor<B>) {
    let w_shape = weight.shape();
    let d_in = w_shape[0];
    let d_out = w_shape[1];
    let store_t = amp_linear_store_w_transposed(d_in, d_out);

    let w_f16_base = B::float_cast(weight, FloatDType::F16);
    let w_f16_saved = if store_t {
        B::float_swap_dims(w_f16_base.clone(), 0, 1)
    } else {
        w_f16_base.clone()
    };

    // Match AMP rounding semantics: round X & W to FP16, accumulate strictly in FP32.
    let x_q = B::float_cast(
        cast_float_if_needed::<B>(x, FloatDType::F16),
        FloatDType::F32,
    );
    let w_q = B::float_cast(w_f16_base, FloatDType::F32);
    let y_f32 = <B as ModuleOps<B>>::linear(x_q, w_q, bias);
    let y = if out_f16 {
        B::float_cast(y_f32, FloatDType::F16)
    } else {
        y_f32
    };
    (y, w_f16_saved)
}

fn recover_amp_w_f32<B: Backend>(
    w_f16: FloatTensor<B>,
    d_in: usize,
    d_out: usize,
) -> FloatTensor<B> {
    let store_t = amp_linear_store_w_transposed(d_in, d_out);
    let wf = cast_float_if_needed::<B>(w_f16, FloatDType::F32);
    if store_t {
        B::float_swap_dims(wf, 0, 1)
    } else {
        wf
    }
}

fn amp_linear_x_bwd_fallback<B: Backend>(
    w_f16: FloatTensor<B>,
    grad_y: FloatTensor<B>,
    d_in: usize,
    d_out: usize,
    dx_f16: bool,
) -> FloatTensor<B> {
    let w_f32 = recover_amp_w_f32::<B>(w_f16, d_in, d_out);
    let g_q = B::float_cast(
        cast_float_if_needed::<B>(grad_y, FloatDType::F16),
        FloatDType::F32,
    );
    let dx_f32 = <B as ModuleOps<B>>::linear_x_backward(w_f32, g_q);
    if dx_f16 {
        B::float_cast(dx_f32, FloatDType::F16)
    } else {
        dx_f32
    }
}

fn amp_linear_w_bwd_fallback<B: Backend>(
    x: FloatTensor<B>,
    grad_y: FloatTensor<B>,
) -> FloatTensor<B> {
    let x_q = B::float_cast(
        cast_float_if_needed::<B>(x, FloatDType::F16),
        FloatDType::F32,
    );
    let g_q = B::float_cast(
        cast_float_if_needed::<B>(grad_y, FloatDType::F16),
        FloatDType::F32,
    );
    <B as ModuleOps<B>>::linear_weight_backward(x_q, g_q)
}

fn amp_linear_b_bwd_fallback<B: Backend>(grad_y: FloatTensor<B>) -> FloatTensor<B> {
    let g_f32 = cast_float_if_needed::<B>(grad_y, FloatDType::F32);
    <B as ModuleOps<B>>::linear_bias_backward(g_f32)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn amp_qkv_attn_fwd_fallback<B: Backend>(
    x: FloatTensor<B>,
    wq: FloatTensor<B>,
    wk: FloatTensor<B>,
    wv: FloatTensor<B>,
    biases: Option<[FloatTensor<B>; 3]>,
    n_heads: usize,
) -> (
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
) {
    let [bq, bk, bv] = match biases {
        Some([q, k, v]) => [Some(q), Some(k), Some(v)],
        None => [None, None, None],
    };
    let wq_t_f16 = B::float_swap_dims(B::float_cast(wq.clone(), FloatDType::F16), 0, 1);
    let wk_t_f16 = B::float_swap_dims(B::float_cast(wk.clone(), FloatDType::F16), 0, 1);
    let wv_t_f16 = B::float_swap_dims(B::float_cast(wv.clone(), FloatDType::F16), 0, 1);
    let wqkv_t = B::float_cat(vec![wq_t_f16, wk_t_f16, wv_t_f16], 0);

    let (q, _) = amp_linear_fwd_fallback::<B>(x.clone(), wq, bq, true);
    let (k, _) = amp_linear_fwd_fallback::<B>(x.clone(), wk, bk, true);
    let (v, _) = amp_linear_fwd_fallback::<B>(x, wv, bv, true);
    let q_f32 = cast_float_if_needed::<B>(q.clone(), FloatDType::F32);
    let k_f32 = cast_float_if_needed::<B>(k.clone(), FloatDType::F32);
    let v_f32 = cast_float_if_needed::<B>(v.clone(), FloatDType::F32);
    let (o_f32, lse) = causal_attn_fwd_fallback::<B>(q_f32, k_f32, v_f32, n_heads);
    let o_f16 = B::float_cast(o_f32.clone(), FloatDType::F16);
    (o_f16, o_f32, lse, q, k, v, wqkv_t)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn amp_qkv_attn_bwd_fallback<B: Backend>(
    x: FloatTensor<B>,
    wqkv_t: FloatTensor<B>,
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    o: FloatTensor<B>,
    lse: FloatTensor<B>,
    grad_o: FloatTensor<B>,
    n_heads: usize,
    want_bias: bool,
) -> (
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    FloatTensor<B>,
    Option<[FloatTensor<B>; 3]>,
) {
    let (dq, dk, dv) = causal_attn_bwd_fallback::<B>(q, k, v, o, lse, grad_o, n_heads);
    let wqkv_f32 = cast_float_if_needed::<B>(wqkv_t, FloatDType::F32);
    let d = wqkv_f32.shape()[1];
    let wq_f32 = B::float_swap_dims(
        B::float_slice(wqkv_f32.clone(), &[Slice::from(0..d), Slice::from(0..d)]),
        0,
        1,
    );
    let wk_f32 = B::float_swap_dims(
        B::float_slice(
            wqkv_f32.clone(),
            &[Slice::from(d..(2 * d)), Slice::from(0..d)],
        ),
        0,
        1,
    );
    let wv_f32 = B::float_swap_dims(
        B::float_slice(
            wqkv_f32,
            &[Slice::from((2 * d)..(3 * d)), Slice::from(0..d)],
        ),
        0,
        1,
    );

    let dq_f32 = cast_float_if_needed::<B>(dq.clone(), FloatDType::F32);
    let dk_f32 = cast_float_if_needed::<B>(dk.clone(), FloatDType::F32);
    let dv_f32 = cast_float_if_needed::<B>(dv.clone(), FloatDType::F32);
    let dx_q = <B as ModuleOps<B>>::linear_x_backward(wq_f32, dq_f32.clone());
    let dx_k = <B as ModuleOps<B>>::linear_x_backward(wk_f32, dk_f32.clone());
    let dx_v = <B as ModuleOps<B>>::linear_x_backward(wv_f32, dv_f32.clone());
    let dx = B::float_cast(
        B::float_add(B::float_add(dx_q, dx_k), dx_v),
        FloatDType::F16,
    );

    let x_f32 = cast_float_if_needed::<B>(x, FloatDType::F32);
    let dwq = <B as ModuleOps<B>>::linear_weight_backward(x_f32.clone(), dq_f32.clone());
    let dwk = <B as ModuleOps<B>>::linear_weight_backward(x_f32.clone(), dk_f32.clone());
    let dwv = <B as ModuleOps<B>>::linear_weight_backward(x_f32, dv_f32.clone());

    let db = want_bias.then(|| {
        [
            <B as ModuleOps<B>>::linear_bias_backward(dq_f32),
            <B as ModuleOps<B>>::linear_bias_backward(dk_f32),
            <B as ModuleOps<B>>::linear_bias_backward(dv_f32),
        ]
    });
    (dx, dwq, dwk, dwv, db)
}

fn global_sq_norm_fallback<B: Backend>(
    grads: Vec<FloatTensor<B>>,
    inv_scale: f32,
) -> FloatTensor<B> {
    let mut acc: Option<FloatTensor<B>> = None;
    for g in grads {
        let g_scaled = if inv_scale != 1.0 {
            B::float_mul_scalar(g, inv_scale.into())
        } else {
            g
        };
        let sq = B::float_sum(B::float_mul(g_scaled.clone(), g_scaled));
        acc = Some(match acc {
            Some(prev) => B::float_add(prev, sq),
            None => sq,
        });
    }
    acc.expect("global_sq_norm requires at least one gradient tensor")
}

#[allow(clippy::too_many_arguments)]
fn adamw_multi_fallback<B: Backend>(
    ws: Vec<FloatTensor<B>>,
    gs: Vec<FloatTensor<B>>,
    m1s: Vec<FloatTensor<B>>,
    m2s: Vec<FloatTensor<B>>,
    wd_factors: Vec<f32>,
    first_step: bool,
    lr: f32,
    beta1: f32,
    beta2: f32,
    inv_bias_corr1: f32,
    inv_bias_corr2: f32,
    eps: f32,
    grad_scale: f32,
) -> Vec<FloatTensor<B>> {
    let n = ws.len();
    let one_minus_b1 = 1.0_f32 - beta1;
    let one_minus_b2 = 1.0_f32 - beta2;
    let mut w_outs = Vec::with_capacity(n);
    let mut m1_outs = Vec::with_capacity(n);
    let mut m2_outs = Vec::with_capacity(n);
    let mut m1_iter = m1s.into_iter();
    let mut m2_iter = m2s.into_iter();
    for ((w, g_raw), wd_factor) in ws.into_iter().zip(gs).zip(wd_factors) {
        let g = if grad_scale != 1.0 {
            B::float_mul_scalar(g_raw, grad_scale.into())
        } else {
            g_raw
        };
        let g_sq = B::float_mul(g.clone(), g.clone());
        let (m1, m2) = if first_step {
            (
                B::float_mul_scalar(g, one_minus_b1.into()),
                B::float_mul_scalar(g_sq, one_minus_b2.into()),
            )
        } else {
            let m1_prev = m1_iter.next().expect("missing m1");
            let m2_prev = m2_iter.next().expect("missing m2");
            let m1 = B::float_add(
                B::float_mul_scalar(m1_prev, beta1.into()),
                B::float_mul_scalar(g, one_minus_b1.into()),
            );
            let m2 = B::float_add(
                B::float_mul_scalar(m2_prev, beta2.into()),
                B::float_mul_scalar(g_sq, one_minus_b2.into()),
            );
            (m1, m2)
        };
        let m1_hat = B::float_mul_scalar(m1.clone(), inv_bias_corr1.into());
        let m2_hat = B::float_mul_scalar(m2.clone(), inv_bias_corr2.into());
        let denom = B::float_add_scalar(B::float_sqrt(m2_hat), eps.into());
        let update = B::float_mul_scalar(B::float_div(m1_hat, denom), lr.into());
        let w_dec = if wd_factor != 1.0 {
            B::float_mul_scalar(w, wd_factor.into())
        } else {
            w
        };
        let w_new = B::float_sub(w_dec, update);
        w_outs.push(w_new);
        m1_outs.push(m1);
        m2_outs.push(m2);
    }
    let mut out = Vec::with_capacity(n * 3);
    out.extend(w_outs);
    out.extend(m1_outs);
    out.extend(m2_outs);
    out
}

fn grad_accum_multi_fallback<B: Backend>(
    dsts: Vec<FloatTensor<B>>,
    srcs: Vec<FloatTensor<B>>,
) -> Vec<FloatTensor<B>> {
    dsts.into_iter()
        .zip(srcs)
        .map(|(a, b)| B::float_add(a, b))
        .collect()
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

    // ---- T4: Fused Wave64 LayerNorm (FP32->FP32 and FP32->FP16; strict FP32 stats) ----
    fn bellows_layernorm_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self>;

    fn bellows_layernorm_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self>;

    #[allow(clippy::type_complexity)]
    fn bellows_layernorm_fwd_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::type_complexity)]
    fn bellows_layernorm_fwd_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments)]
    fn bellows_layernorm_bwd_no_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bellows_layernorm_bwd_with_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    // ---- T4: Fused Wave64 GELU (FP32 and FP16-IO / strict FP32 erf) ----
    fn bellows_gelu(x: FloatTensor<Self>) -> FloatTensor<Self>;

    fn bellows_gelu_bwd(x: FloatTensor<Self>, grad_y: FloatTensor<Self>) -> FloatTensor<Self>;

    // ---- T4: AMP Linear (MPS_F16 strict FP32 acc + Batched Split-K dW -> FP32) ----
    fn bellows_amp_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self>;

    fn bellows_amp_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self>;

    fn bellows_amp_linear_fwd_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    fn bellows_amp_linear_fwd_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::type_complexity)]
    fn bellows_amp_linear_xwb_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    fn bellows_amp_linear_xw_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    fn bellows_amp_linear_x_backward(
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
        dx_f16: bool,
    ) -> FloatTensor<Self>;

    fn bellows_amp_linear_w_backward(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> FloatTensor<Self>;

    fn bellows_amp_linear_b_backward(grad_y: FloatTensor<Self>) -> FloatTensor<Self>;

    // ---- T4: Fused AMP QKV Projection + FP16-IO Causal Attention ----
    fn bellows_amp_qkv_attn_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self>;

    #[allow(clippy::too_many_arguments)]
    fn bellows_amp_qkv_attn_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self>;

    #[allow(clippy::type_complexity)]
    fn bellows_amp_qkv_attn_fwd_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bellows_amp_qkv_attn_fwd_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bellows_amp_qkv_attn_bwd_no_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bellows_amp_qkv_attn_bwd_with_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

pub trait BellowsOptimBackend: Backend {
    // ---- T6: Multi-Tensor Strict-FP32 Metal Global Norm, AdamW, and Grad Accumulation ----
    fn bellows_global_sq_norm(grads: Vec<FloatTensor<Self>>, inv_scale: f32) -> FloatTensor<Self>;

    #[allow(clippy::too_many_arguments)]
    fn bellows_adamw_multi(
        ws: Vec<FloatTensor<Self>>,
        gs: Vec<FloatTensor<Self>>,
        m1s: Vec<FloatTensor<Self>>,
        m2s: Vec<FloatTensor<Self>>,
        wd_factors: Vec<f32>,
        first_step: bool,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bias_corr1: f32,
        inv_bias_corr2: f32,
        eps: f32,
        grad_scale: f32,
    ) -> Vec<FloatTensor<Self>>;

    fn bellows_grad_accum_multi(
        dsts: Vec<FloatTensor<Self>>,
        srcs: Vec<FloatTensor<Self>>,
    ) -> Vec<FloatTensor<Self>>;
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

    fn bellows_layernorm_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        layernorm_fwd_fallback::<Flex>(x, gamma, None, eps, out_f16).0
    }

    fn bellows_layernorm_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        layernorm_fwd_fallback::<Flex>(x, gamma, Some(beta), eps, out_f16).0
    }

    fn bellows_layernorm_fwd_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        layernorm_fwd_fallback::<Flex>(x, gamma, None, eps, out_f16)
    }

    fn bellows_layernorm_fwd_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        layernorm_fwd_fallback::<Flex>(x, gamma, Some(beta), eps, out_f16)
    }

    fn bellows_layernorm_bwd_no_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        _eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dg, _) = layernorm_bwd_fallback::<Flex>(x, grad_y, gamma, mean, rstd, false);
        (dx, dg)
    }

    fn bellows_layernorm_bwd_with_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        _eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dg, db) = layernorm_bwd_fallback::<Flex>(x, grad_y, gamma, mean, rstd, true);
        (dx, dg, db.unwrap())
    }

    fn bellows_gelu(x: FloatTensor<Self>) -> FloatTensor<Self> {
        gelu_fwd_fallback::<Flex>(x)
    }

    fn bellows_gelu_bwd(x: FloatTensor<Self>, grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        gelu_bwd_fallback::<Flex>(x, grad_y)
    }

    fn bellows_amp_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        amp_linear_fwd_fallback::<Flex>(x, weight, None, out_f16).0
    }

    fn bellows_amp_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        amp_linear_fwd_fallback::<Flex>(x, weight, Some(bias), out_f16).0
    }

    fn bellows_amp_linear_fwd_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        amp_linear_fwd_fallback::<Flex>(x, weight, None, out_f16)
    }

    fn bellows_amp_linear_fwd_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        amp_linear_fwd_fallback::<Flex>(x, weight, Some(bias), out_f16)
    }

    fn bellows_amp_linear_xwb_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let dx_f16 = x.dtype() == DType::F16;
        let dx = amp_linear_x_bwd_fallback::<Flex>(w_f16, grad_y.clone(), d_in, d_out, dx_f16);
        let dw = amp_linear_w_bwd_fallback::<Flex>(x, grad_y.clone());
        let db = amp_linear_b_bwd_fallback::<Flex>(grad_y);
        (dx, dw, db)
    }

    fn bellows_amp_linear_xw_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let dx_f16 = x.dtype() == DType::F16;
        let dx = amp_linear_x_bwd_fallback::<Flex>(w_f16, grad_y.clone(), d_in, d_out, dx_f16);
        let dw = amp_linear_w_bwd_fallback::<Flex>(x, grad_y);
        (dx, dw)
    }

    fn bellows_amp_linear_x_backward(
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
        dx_f16: bool,
    ) -> FloatTensor<Self> {
        amp_linear_x_bwd_fallback::<Flex>(w_f16, grad_y, d_in, d_out, dx_f16)
    }

    fn bellows_amp_linear_w_backward(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        _d_in: usize,
        _d_out: usize,
    ) -> FloatTensor<Self> {
        amp_linear_w_bwd_fallback::<Flex>(x, grad_y)
    }

    fn bellows_amp_linear_b_backward(grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        amp_linear_b_bwd_fallback::<Flex>(grad_y)
    }

    fn bellows_amp_qkv_attn_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        amp_qkv_attn_fwd_fallback::<Flex>(x, wq, wk, wv, None, n_heads).0
    }

    fn bellows_amp_qkv_attn_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        amp_qkv_attn_fwd_fallback::<Flex>(x, wq, wk, wv, Some([bq, bk, bv]), n_heads).0
    }

    fn bellows_amp_qkv_attn_fwd_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        amp_qkv_attn_fwd_fallback::<Flex>(x, wq, wk, wv, None, n_heads)
    }

    fn bellows_amp_qkv_attn_fwd_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        amp_qkv_attn_fwd_fallback::<Flex>(x, wq, wk, wv, Some([bq, bk, bv]), n_heads)
    }

    fn bellows_amp_qkv_attn_bwd_no_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let (dx, dwq, dwk, dwv, _) =
            amp_qkv_attn_bwd_fallback::<Flex>(x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, false);
        (dx, dwq, dwk, dwv)
    }

    fn bellows_amp_qkv_attn_bwd_with_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let (dx, dwq, dwk, dwv, db) =
            amp_qkv_attn_bwd_fallback::<Flex>(x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, true);
        let [dbq, dbk, dbv] = db.unwrap();
        (dx, dwq, dwk, dwv, dbq, dbk, dbv)
    }
}

impl BellowsOptimBackend for Flex {
    fn bellows_global_sq_norm(grads: Vec<FloatTensor<Self>>, inv_scale: f32) -> FloatTensor<Self> {
        global_sq_norm_fallback::<Flex>(grads, inv_scale)
    }

    fn bellows_adamw_multi(
        ws: Vec<FloatTensor<Self>>,
        gs: Vec<FloatTensor<Self>>,
        m1s: Vec<FloatTensor<Self>>,
        m2s: Vec<FloatTensor<Self>>,
        wd_factors: Vec<f32>,
        first_step: bool,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bias_corr1: f32,
        inv_bias_corr2: f32,
        eps: f32,
        grad_scale: f32,
    ) -> Vec<FloatTensor<Self>> {
        adamw_multi_fallback::<Flex>(
            ws,
            gs,
            m1s,
            m2s,
            wd_factors,
            first_step,
            lr,
            beta1,
            beta2,
            inv_bias_corr1,
            inv_bias_corr2,
            eps,
            grad_scale,
        )
    }

    fn bellows_grad_accum_multi(
        dsts: Vec<FloatTensor<Self>>,
        srcs: Vec<FloatTensor<Self>>,
    ) -> Vec<FloatTensor<Self>> {
        grad_accum_multi_fallback::<Flex>(dsts, srcs)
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
                    let use_metal_bias = effective_fp32_bias_grad_mode() == MetalOpMode::Metal;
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

    fn bellows_layernorm_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsLayerNormNoBetaBackward;

        impl<B: BellowsLinearBackend> Backward<B, 2> for BellowsLayerNormNoBetaBackward {
            type State = (
                NodeId,
                NodeId,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                f32,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_g] = ops.parents;
                let grad_y = grads.consume::<B>(&ops.node);
                let (x_id, g_id, mean, rstd, eps) = ops.state;
                let x = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(x_id);
                let gamma = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(g_id);
                let (dx, dg) = B::bellows_layernorm_bwd_no_beta(x, grad_y, gamma, mean, rstd, eps);
                if let Some(nx) = node_x {
                    grads.register::<B>(nx.id, dx);
                }
                if let Some(ng) = node_g {
                    grads.register::<B>(ng.id, dg);
                }
            }
        }

        match BellowsLayerNormNoBetaBackward
            .prepare::<C>([x.node(), gamma.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_id = prep.checkpoint(&x);
                let g_id = prep.checkpoint(&gamma);
                let (y, mean, rstd) = B::bellows_layernorm_fwd_no_beta(
                    x.into_primitive(),
                    gamma.into_primitive(),
                    eps,
                    out_f16,
                );
                prep.finish((x_id, g_id, mean, rstd, eps), y)
            }
            OpsKind::UnTracked(prep) => {
                let (y, _, _) = B::bellows_layernorm_fwd_no_beta(
                    x.into_primitive(),
                    gamma.into_primitive(),
                    eps,
                    out_f16,
                );
                prep.finish(y)
            }
        }
    }

    fn bellows_layernorm_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsLayerNormWithBetaBackward;

        impl<B: BellowsLinearBackend> Backward<B, 3> for BellowsLayerNormWithBetaBackward {
            type State = (
                NodeId,
                NodeId,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                f32,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 3>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_g, node_b] = ops.parents;
                let grad_y = grads.consume::<B>(&ops.node);
                let (x_id, g_id, mean, rstd, eps) = ops.state;
                let x = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(x_id);
                let gamma = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(g_id);
                if let Some(nb) = node_b {
                    let (dx, dg, db) =
                        B::bellows_layernorm_bwd_with_beta(x, grad_y, gamma, mean, rstd, eps);
                    if let Some(nx) = node_x {
                        grads.register::<B>(nx.id, dx);
                    }
                    if let Some(ng) = node_g {
                        grads.register::<B>(ng.id, dg);
                    }
                    grads.register::<B>(nb.id, db);
                } else {
                    let (dx, dg) =
                        B::bellows_layernorm_bwd_no_beta(x, grad_y, gamma, mean, rstd, eps);
                    if let Some(nx) = node_x {
                        grads.register::<B>(nx.id, dx);
                    }
                    if let Some(ng) = node_g {
                        grads.register::<B>(ng.id, dg);
                    }
                }
            }
        }

        match BellowsLayerNormWithBetaBackward
            .prepare::<C>([x.node(), gamma.node(), beta.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_id = prep.checkpoint(&x);
                let g_id = prep.checkpoint(&gamma);
                let (y, mean, rstd) = B::bellows_layernorm_fwd_with_beta(
                    x.into_primitive(),
                    gamma.into_primitive(),
                    beta.into_primitive(),
                    eps,
                    out_f16,
                );
                prep.finish((x_id, g_id, mean, rstd, eps), y)
            }
            OpsKind::UnTracked(prep) => {
                let (y, _, _) = B::bellows_layernorm_fwd_with_beta(
                    x.into_primitive(),
                    gamma.into_primitive(),
                    beta.into_primitive(),
                    eps,
                    out_f16,
                );
                prep.finish(y)
            }
        }
    }

    fn bellows_layernorm_fwd_no_beta(
        _x: FloatTensor<Self>,
        _gamma: FloatTensor<Self>,
        _eps: f32,
        _out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Use bellows_layernorm_no_beta for autodiff forward.");
    }

    fn bellows_layernorm_fwd_with_beta(
        _x: FloatTensor<Self>,
        _gamma: FloatTensor<Self>,
        _beta: FloatTensor<Self>,
        _eps: f32,
        _out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Use bellows_layernorm_with_beta for autodiff forward.");
    }

    fn bellows_layernorm_bwd_no_beta(
        _x: FloatTensor<Self>,
        _grad_y: FloatTensor<Self>,
        _gamma: FloatTensor<Self>,
        _mean: FloatTensor<Self>,
        _rstd: FloatTensor<Self>,
        _eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_layernorm_bwd_no_beta.");
    }

    fn bellows_layernorm_bwd_with_beta(
        _x: FloatTensor<Self>,
        _grad_y: FloatTensor<Self>,
        _gamma: FloatTensor<Self>,
        _mean: FloatTensor<Self>,
        _rstd: FloatTensor<Self>,
        _eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_layernorm_bwd_with_beta.");
    }

    fn bellows_gelu(x: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsGeluBackward;

        impl<B: BellowsLinearBackend> Backward<B, 1> for BellowsGeluBackward {
            type State = NodeId;

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x] = ops.parents;
                let grad_y = grads.consume::<B>(&ops.node);
                if let Some(nx) = node_x {
                    let x = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(ops.state);
                    let dx = B::bellows_gelu_bwd(x, grad_y);
                    grads.register::<B>(nx.id, dx);
                }
            }
        }

        match BellowsGeluBackward
            .prepare::<C>([x.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_id = prep.checkpoint(&x);
                prep.finish(x_id, B::bellows_gelu(x.into_primitive()))
            }
            OpsKind::UnTracked(prep) => prep.finish(B::bellows_gelu(x.into_primitive())),
        }
    }

    fn bellows_gelu_bwd(_x: FloatTensor<Self>, _grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_gelu_bwd.");
    }

    fn bellows_amp_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsAmpLinearNoBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 2> for BellowsAmpLinearNoBiasBackward {
            type State = (
                Option<NodeId>,
                Option<B::FloatTensorPrimitive>,
                usize,
                usize,
                bool,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_w] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x_id, w_f16, d_in, d_out, dx_f16) = ops.state;
                let x =
                    x_id.map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));
                match (node_x, node_w) {
                    (Some(nx), Some(nw)) => {
                        let (dx, dw) = B::bellows_amp_linear_xw_backward(
                            x.unwrap(),
                            w_f16.unwrap(),
                            grad,
                            d_in,
                            d_out,
                        );
                        grads.register::<B>(nx.id, dx);
                        grads.register::<B>(nw.id, dw);
                    }
                    (Some(nx), None) => {
                        let dx = B::bellows_amp_linear_x_backward(
                            w_f16.unwrap(),
                            grad,
                            d_in,
                            d_out,
                            dx_f16,
                        );
                        grads.register::<B>(nx.id, dx);
                    }
                    (None, Some(nw)) => {
                        let dw = B::bellows_amp_linear_w_backward(x.unwrap(), grad, d_in, d_out);
                        grads.register::<B>(nw.id, dw);
                    }
                    (None, None) => {}
                }
            }
        }

        let x_tracked = x.is_tracked();
        let w_tracked = weight.is_tracked();
        let dx_f16 = x.dtype() == DType::F16;
        let w_shape = weight.shape();
        let d_in = w_shape[0];
        let d_out = w_shape[1];

        match BellowsAmpLinearNoBiasBackward
            .prepare::<C>([x.node(), weight.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_state = w_tracked.then(|| prep.checkpoint(&x));
                let (y, w_f16) = B::bellows_amp_linear_fwd_no_bias(
                    x.into_primitive(),
                    weight.into_primitive(),
                    out_f16,
                );
                let w_state = x_tracked.then_some(w_f16);
                prep.finish((x_state, w_state, d_in, d_out, dx_f16), y)
            }
            OpsKind::UnTracked(prep) => {
                let (y, _) = B::bellows_amp_linear_fwd_no_bias(
                    x.into_primitive(),
                    weight.into_primitive(),
                    out_f16,
                );
                prep.finish(y)
            }
        }
    }

    fn bellows_amp_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsAmpLinearWithBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 3> for BellowsAmpLinearWithBiasBackward {
            type State = (
                Option<NodeId>,
                Option<B::FloatTensorPrimitive>,
                usize,
                usize,
                bool,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 3>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_w, node_b] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x_id, w_f16, d_in, d_out, dx_f16) = ops.state;
                let x =
                    x_id.map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));
                match (node_x, node_w, node_b) {
                    (Some(nx), Some(nw), Some(nb)) => {
                        let (dx, dw, db) = B::bellows_amp_linear_xwb_backward(
                            x.unwrap(),
                            w_f16.unwrap(),
                            grad,
                            d_in,
                            d_out,
                        );
                        grads.register::<B>(nx.id, dx);
                        grads.register::<B>(nw.id, dw);
                        grads.register::<B>(nb.id, db);
                    }
                    (Some(nx), Some(nw), None) => {
                        let (dx, dw) = B::bellows_amp_linear_xw_backward(
                            x.unwrap(),
                            w_f16.unwrap(),
                            grad,
                            d_in,
                            d_out,
                        );
                        grads.register::<B>(nx.id, dx);
                        grads.register::<B>(nw.id, dw);
                    }
                    (Some(nx), None, Some(nb)) => {
                        let dx = B::bellows_amp_linear_x_backward(
                            w_f16.unwrap(),
                            grad.clone(),
                            d_in,
                            d_out,
                            dx_f16,
                        );
                        let db = B::bellows_amp_linear_b_backward(grad);
                        grads.register::<B>(nx.id, dx);
                        grads.register::<B>(nb.id, db);
                    }
                    (Some(nx), None, None) => {
                        let dx = B::bellows_amp_linear_x_backward(
                            w_f16.unwrap(),
                            grad,
                            d_in,
                            d_out,
                            dx_f16,
                        );
                        grads.register::<B>(nx.id, dx);
                    }
                    (None, Some(nw), Some(nb)) => {
                        let dw =
                            B::bellows_amp_linear_w_backward(x.unwrap(), grad.clone(), d_in, d_out);
                        let db = B::bellows_amp_linear_b_backward(grad);
                        grads.register::<B>(nw.id, dw);
                        grads.register::<B>(nb.id, db);
                    }
                    (None, Some(nw), None) => {
                        let dw = B::bellows_amp_linear_w_backward(x.unwrap(), grad, d_in, d_out);
                        grads.register::<B>(nw.id, dw);
                    }
                    (None, None, Some(nb)) => {
                        let db = B::bellows_amp_linear_b_backward(grad);
                        grads.register::<B>(nb.id, db);
                    }
                    (None, None, None) => {}
                }
            }
        }

        let x_tracked = x.is_tracked();
        let w_tracked = weight.is_tracked();
        let dx_f16 = x.dtype() == DType::F16;
        let w_shape = weight.shape();
        let d_in = w_shape[0];
        let d_out = w_shape[1];

        match BellowsAmpLinearWithBiasBackward
            .prepare::<C>([x.node(), weight.node(), bias.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_state = w_tracked.then(|| prep.checkpoint(&x));
                let (y, w_f16) = B::bellows_amp_linear_fwd_with_bias(
                    x.into_primitive(),
                    weight.into_primitive(),
                    bias.into_primitive(),
                    out_f16,
                );
                let w_state = x_tracked.then_some(w_f16);
                prep.finish((x_state, w_state, d_in, d_out, dx_f16), y)
            }
            OpsKind::UnTracked(prep) => {
                let (y, _) = B::bellows_amp_linear_fwd_with_bias(
                    x.into_primitive(),
                    weight.into_primitive(),
                    bias.into_primitive(),
                    out_f16,
                );
                prep.finish(y)
            }
        }
    }

    fn bellows_amp_linear_fwd_no_bias(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Use bellows_amp_linear_no_bias for autodiff forward.");
    }

    fn bellows_amp_linear_fwd_with_bias(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _bias: FloatTensor<Self>,
        _out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Use bellows_amp_linear_with_bias for autodiff forward.");
    }

    fn bellows_amp_linear_xwb_backward(
        _x: FloatTensor<Self>,
        _w_f16: FloatTensor<Self>,
        _grad_y: FloatTensor<Self>,
        _d_in: usize,
        _d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_amp_linear_xwb_backward.");
    }

    fn bellows_amp_linear_xw_backward(
        _x: FloatTensor<Self>,
        _w_f16: FloatTensor<Self>,
        _grad_y: FloatTensor<Self>,
        _d_in: usize,
        _d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_amp_linear_xw_backward.");
    }

    fn bellows_amp_linear_x_backward(
        _w_f16: FloatTensor<Self>,
        _grad_y: FloatTensor<Self>,
        _d_in: usize,
        _d_out: usize,
        _dx_f16: bool,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_amp_linear_x_backward.");
    }

    fn bellows_amp_linear_w_backward(
        _x: FloatTensor<Self>,
        _grad_y: FloatTensor<Self>,
        _d_in: usize,
        _d_out: usize,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_amp_linear_w_backward.");
    }

    fn bellows_amp_linear_b_backward(_grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_amp_linear_b_backward.");
    }

    fn bellows_amp_qkv_attn_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsAmpQkvAttnNoBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 4> for BellowsAmpQkvAttnNoBiasBackward {
            type State = (
                NodeId,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                usize,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 4>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_wq, node_wk, node_wv] = ops.parents;
                let grad_o = grads.consume::<B>(&ops.node);
                let (x_id, wqkv_t, q, k, v, o, lse, n_heads) = ops.state;
                let x = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(x_id);
                let (dx, dwq, dwk, dwv) = B::bellows_amp_qkv_attn_bwd_no_bias(
                    x, wqkv_t, q, k, v, o, lse, grad_o, n_heads,
                );
                if let Some(n) = node_x {
                    grads.register::<B>(n.id, dx);
                }
                if let Some(n) = node_wq {
                    grads.register::<B>(n.id, dwq);
                }
                if let Some(n) = node_wk {
                    grads.register::<B>(n.id, dwk);
                }
                if let Some(n) = node_wv {
                    grads.register::<B>(n.id, dwv);
                }
            }
        }

        match BellowsAmpQkvAttnNoBiasBackward
            .prepare::<C>([x.node(), wq.node(), wk.node(), wv.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_id = prep.checkpoint(&x);
                let (o, o_f32, lse, q, k, v, wqkv_t) = B::bellows_amp_qkv_attn_fwd_no_bias(
                    x.into_primitive(),
                    wq.into_primitive(),
                    wk.into_primitive(),
                    wv.into_primitive(),
                    n_heads,
                );
                prep.finish((x_id, wqkv_t, q, k, v, o_f32, lse, n_heads), o)
            }
            OpsKind::UnTracked(prep) => {
                let (o, _, _, _, _, _, _) = B::bellows_amp_qkv_attn_fwd_no_bias(
                    x.into_primitive(),
                    wq.into_primitive(),
                    wk.into_primitive(),
                    wv.into_primitive(),
                    n_heads,
                );
                prep.finish(o)
            }
        }
    }

    fn bellows_amp_qkv_attn_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsAmpQkvAttnWithBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 7> for BellowsAmpQkvAttnWithBiasBackward {
            type State = (
                NodeId,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                usize,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 7>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_wq, node_wk, node_wv, node_bq, node_bk, node_bv] = ops.parents;
                let grad_o = grads.consume::<B>(&ops.node);
                let (x_id, wqkv_t, q, k, v, o, lse, n_heads) = ops.state;
                let x = checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(x_id);
                let (dx, dwq, dwk, dwv, dbq, dbk, dbv) = B::bellows_amp_qkv_attn_bwd_with_bias(
                    x, wqkv_t, q, k, v, o, lse, grad_o, n_heads,
                );
                if let Some(n) = node_x {
                    grads.register::<B>(n.id, dx);
                }
                if let Some(n) = node_wq {
                    grads.register::<B>(n.id, dwq);
                }
                if let Some(n) = node_wk {
                    grads.register::<B>(n.id, dwk);
                }
                if let Some(n) = node_wv {
                    grads.register::<B>(n.id, dwv);
                }
                if let Some(n) = node_bq {
                    grads.register::<B>(n.id, dbq);
                }
                if let Some(n) = node_bk {
                    grads.register::<B>(n.id, dbk);
                }
                if let Some(n) = node_bv {
                    grads.register::<B>(n.id, dbv);
                }
            }
        }

        match BellowsAmpQkvAttnWithBiasBackward
            .prepare::<C>([
                x.node(),
                wq.node(),
                wk.node(),
                wv.node(),
                bq.node(),
                bk.node(),
                bv.node(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_id = prep.checkpoint(&x);
                let (o, o_f32, lse, q, k, v, wqkv_t) = B::bellows_amp_qkv_attn_fwd_with_bias(
                    x.into_primitive(),
                    wq.into_primitive(),
                    wk.into_primitive(),
                    wv.into_primitive(),
                    bq.into_primitive(),
                    bk.into_primitive(),
                    bv.into_primitive(),
                    n_heads,
                );
                prep.finish((x_id, wqkv_t, q, k, v, o_f32, lse, n_heads), o)
            }
            OpsKind::UnTracked(prep) => {
                let (o, _, _, _, _, _, _) = B::bellows_amp_qkv_attn_fwd_with_bias(
                    x.into_primitive(),
                    wq.into_primitive(),
                    wk.into_primitive(),
                    wv.into_primitive(),
                    bq.into_primitive(),
                    bk.into_primitive(),
                    bv.into_primitive(),
                    n_heads,
                );
                prep.finish(o)
            }
        }
    }

    fn bellows_amp_qkv_attn_fwd_no_bias(
        _x: FloatTensor<Self>,
        _wq: FloatTensor<Self>,
        _wk: FloatTensor<Self>,
        _wv: FloatTensor<Self>,
        _n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        panic!("Use bellows_amp_qkv_attn_no_bias for autodiff forward.");
    }

    fn bellows_amp_qkv_attn_fwd_with_bias(
        _x: FloatTensor<Self>,
        _wq: FloatTensor<Self>,
        _wk: FloatTensor<Self>,
        _wv: FloatTensor<Self>,
        _bq: FloatTensor<Self>,
        _bk: FloatTensor<Self>,
        _bv: FloatTensor<Self>,
        _n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        panic!("Use bellows_amp_qkv_attn_with_bias for autodiff forward.");
    }

    fn bellows_amp_qkv_attn_bwd_no_bias(
        _x: FloatTensor<Self>,
        _wqkv_t: FloatTensor<Self>,
        _q: FloatTensor<Self>,
        _k: FloatTensor<Self>,
        _v: FloatTensor<Self>,
        _o: FloatTensor<Self>,
        _lse: FloatTensor<Self>,
        _grad_o: FloatTensor<Self>,
        _n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        panic!("Cannot differentiate bellows_amp_qkv_attn_bwd_no_bias.");
    }

    fn bellows_amp_qkv_attn_bwd_with_bias(
        _x: FloatTensor<Self>,
        _wqkv_t: FloatTensor<Self>,
        _q: FloatTensor<Self>,
        _k: FloatTensor<Self>,
        _v: FloatTensor<Self>,
        _o: FloatTensor<Self>,
        _lse: FloatTensor<Self>,
        _grad_o: FloatTensor<Self>,
        _n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        panic!("Cannot differentiate bellows_amp_qkv_attn_bwd_with_bias.");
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
        let lse_ir = fusion::TensorIr::uninit(lse_id, lse_shape, DType::F32);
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

    fn bellows_layernorm_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_layernorm_fwd_no_beta(x, gamma, eps, out_f16).0
    }

    fn bellows_layernorm_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_layernorm_fwd_with_beta(
            x, gamma, beta, eps, out_f16,
        )
        .0
    }

    fn bellows_layernorm_fwd_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let d = x_shape[x_shape.num_dims() - 1];
        let m = x_shape.num_elements() / d;
        let out_dtype = if out_f16 { DType::F16 } else { DType::F32 };
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let g_ir = gamma.into_ir();
        let y_id = client.create_empty_handle();
        let mean_id = client.create_empty_handle();
        let rstd_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_ln_fwd_nb_{out_f16}"),
            inputs: vec![x_ir.clone(), g_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(y_id, x_shape, out_dtype),
                fusion::TensorIr::uninit(mean_id, Shape::new([m]), DType::F32),
                fusion::TensorIr::uninit(rstd_id, Shape::new([m]), DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let (y, mean, rstd) = B::bellows_layernorm_fwd_no_beta(xt, gt, eps, out_f16);
                handles.register_float_tensor::<B>(&y_id, y);
                handles.register_float_tensor::<B>(&mean_id, mean);
                handles.register_float_tensor::<B>(&rstd_id, rstd);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_layernorm_fwd_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let d = x_shape[x_shape.num_dims() - 1];
        let m = x_shape.num_elements() / d;
        let out_dtype = if out_f16 { DType::F16 } else { DType::F32 };
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let g_ir = gamma.into_ir();
        let b_ir = beta.into_ir();
        let y_id = client.create_empty_handle();
        let mean_id = client.create_empty_handle();
        let rstd_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_ln_fwd_wb_{out_f16}"),
            inputs: vec![x_ir.clone(), g_ir.clone(), b_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(y_id, x_shape, out_dtype),
                fusion::TensorIr::uninit(mean_id, Shape::new([m]), DType::F32),
                fusion::TensorIr::uninit(rstd_id, Shape::new([m]), DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let bt = handles.get_float_tensor::<B>(&b_ir);
                let (y, mean, rstd) = B::bellows_layernorm_fwd_with_beta(xt, gt, bt, eps, out_f16);
                handles.register_float_tensor::<B>(&y_id, y);
                handles.register_float_tensor::<B>(&mean_id, mean);
                handles.register_float_tensor::<B>(&rstd_id, rstd);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_layernorm_bwd_no_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let g_shape = gamma.shape.clone();
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let dy_ir = grad_y.into_ir();
        let g_ir = gamma.into_ir();
        let m_ir = mean.into_ir();
        let r_ir = rstd.into_ir();
        let dx_id = client.create_empty_handle();
        let dg_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_ln_bwd_nb".into(),
            inputs: vec![
                x_ir.clone(),
                dy_ir.clone(),
                g_ir.clone(),
                m_ir.clone(),
                r_ir.clone(),
            ],
            outputs: vec![
                fusion::TensorIr::uninit(dx_id, x_shape, DType::F32),
                fusion::TensorIr::uninit(dg_id, g_shape, DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let dyt = handles.get_float_tensor::<B>(&dy_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let mt = handles.get_float_tensor::<B>(&m_ir);
                let rt = handles.get_float_tensor::<B>(&r_ir);
                let (dx, dg) = B::bellows_layernorm_bwd_no_beta(xt, dyt, gt, mt, rt, eps);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dg_id, dg);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (outs.next().unwrap(), outs.next().unwrap())
    }

    fn bellows_layernorm_bwd_with_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let g_shape = gamma.shape.clone();
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let dy_ir = grad_y.into_ir();
        let g_ir = gamma.into_ir();
        let m_ir = mean.into_ir();
        let r_ir = rstd.into_ir();
        let dx_id = client.create_empty_handle();
        let dg_id = client.create_empty_handle();
        let db_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_ln_bwd_wb".into(),
            inputs: vec![
                x_ir.clone(),
                dy_ir.clone(),
                g_ir.clone(),
                m_ir.clone(),
                r_ir.clone(),
            ],
            outputs: vec![
                fusion::TensorIr::uninit(dx_id, x_shape, DType::F32),
                fusion::TensorIr::uninit(dg_id, g_shape.clone(), DType::F32),
                fusion::TensorIr::uninit(db_id, g_shape, DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let dyt = handles.get_float_tensor::<B>(&dy_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let mt = handles.get_float_tensor::<B>(&m_ir);
                let rt = handles.get_float_tensor::<B>(&r_ir);
                let (dx, dg, db) = B::bellows_layernorm_bwd_with_beta(xt, dyt, gt, mt, rt, eps);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dg_id, dg);
                handles.register_float_tensor::<B>(&db_id, db);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_gelu(x: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = x.shape.clone();
        let out_dtype = x.dtype;
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let y_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_gelu".into(),
            inputs: vec![x_ir.clone()],
            outputs: vec![fusion::TensorIr::uninit(y_id, out_shape, out_dtype)],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let y = B::bellows_gelu(xt);
                handles.register_float_tensor::<B>(&y_id, y);
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .next()
            .expect("bellows_gelu output")
    }

    fn bellows_gelu_bwd(x: FloatTensor<Self>, grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = x.shape.clone();
        let out_dtype = x.dtype;
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let dy_ir = grad_y.into_ir();
        let dx_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_gelu_bwd".into(),
            inputs: vec![x_ir.clone(), dy_ir.clone()],
            outputs: vec![fusion::TensorIr::uninit(dx_id, out_shape, out_dtype)],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let dyt = handles.get_float_tensor::<B>(&dy_ir);
                let dx = B::bellows_gelu_bwd(xt, dyt);
                handles.register_float_tensor::<B>(&dx_id, dx);
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .next()
            .expect("bellows_gelu_bwd output")
    }

    fn bellows_amp_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_amp_linear_fwd_no_bias(x, weight, out_f16).0
    }

    fn bellows_amp_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_amp_linear_fwd_with_bias(x, weight, bias, out_f16).0
    }

    fn bellows_amp_linear_fwd_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let out_shape = linear_output_shape(&x.shape, &weight.shape);
        let d_in = weight.shape[0];
        let d_out = weight.shape[1];
        let wf16_shape = if amp_linear_store_w_transposed(d_in, d_out) {
            Shape::new([d_out, d_in])
        } else {
            Shape::new([d_in, d_out])
        };
        let out_dtype = if out_f16 { DType::F16 } else { DType::F32 };
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let y_id = client.create_empty_handle();
        let wf16_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_linear_fwd_nb_{out_f16}"),
            inputs: vec![x_ir.clone(), w_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(y_id, out_shape, out_dtype),
                fusion::TensorIr::uninit(wf16_id, wf16_shape, DType::F16),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let (y, wf16) = B::bellows_amp_linear_fwd_no_bias(xt, wt, out_f16);
                handles.register_float_tensor::<B>(&y_id, y);
                handles.register_float_tensor::<B>(&wf16_id, wf16);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (outs.next().unwrap(), outs.next().unwrap())
    }

    fn bellows_amp_linear_fwd_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let out_shape = linear_output_shape(&x.shape, &weight.shape);
        let d_in = weight.shape[0];
        let d_out = weight.shape[1];
        let wf16_shape = if amp_linear_store_w_transposed(d_in, d_out) {
            Shape::new([d_out, d_in])
        } else {
            Shape::new([d_in, d_out])
        };
        let out_dtype = if out_f16 { DType::F16 } else { DType::F32 };
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let b_ir = bias.into_ir();
        let y_id = client.create_empty_handle();
        let wf16_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_linear_fwd_wb_{out_f16}"),
            inputs: vec![x_ir.clone(), w_ir.clone(), b_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(y_id, out_shape, out_dtype),
                fusion::TensorIr::uninit(wf16_id, wf16_shape, DType::F16),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let bt = handles.get_float_tensor::<B>(&b_ir);
                let (y, wf16) = B::bellows_amp_linear_fwd_with_bias(xt, wt, bt, out_f16);
                handles.register_float_tensor::<B>(&y_id, y);
                handles.register_float_tensor::<B>(&wf16_id, wf16);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (outs.next().unwrap(), outs.next().unwrap())
    }

    fn bellows_amp_linear_xwb_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let dx_shape = x.shape.clone();
        let dx_dtype = x.dtype;
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = w_f16.into_ir();
        let g_ir = grad_y.into_ir();
        let dx_id = client.create_empty_handle();
        let dw_id = client.create_empty_handle();
        let db_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_amp_linear_xwb_bwd".into(),
            inputs: vec![x_ir.clone(), w_ir.clone(), g_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(dx_id, dx_shape, dx_dtype),
                fusion::TensorIr::uninit(dw_id, Shape::new([d_in, d_out]), DType::F32),
                fusion::TensorIr::uninit(db_id, Shape::new([d_out]), DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let (dx, dw, db) = B::bellows_amp_linear_xwb_backward(xt, wt, gt, d_in, d_out);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dw_id, dw);
                handles.register_float_tensor::<B>(&db_id, db);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_amp_linear_xw_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let dx_shape = x.shape.clone();
        let dx_dtype = x.dtype;
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = w_f16.into_ir();
        let g_ir = grad_y.into_ir();
        let dx_id = client.create_empty_handle();
        let dw_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_amp_linear_xw_bwd".into(),
            inputs: vec![x_ir.clone(), w_ir.clone(), g_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(dx_id, dx_shape, dx_dtype),
                fusion::TensorIr::uninit(dw_id, Shape::new([d_in, d_out]), DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let (dx, dw) = B::bellows_amp_linear_xw_backward(xt, wt, gt, d_in, d_out);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dw_id, dw);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (outs.next().unwrap(), outs.next().unwrap())
    }

    fn bellows_amp_linear_x_backward(
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
        dx_f16: bool,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let mut dx_shape = grad_y.shape.clone();
        let rank = dx_shape.num_dims();
        dx_shape[rank - 1] = d_in;
        let dx_dtype = if dx_f16 { DType::F16 } else { DType::F32 };
        let client = grad_y.client.clone();
        let w_ir = w_f16.into_ir();
        let g_ir = grad_y.into_ir();
        let dx_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_linear_x_bwd_{dx_f16}"),
            inputs: vec![w_ir.clone(), g_ir.clone()],
            outputs: vec![fusion::TensorIr::uninit(dx_id, dx_shape, dx_dtype)],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let dx = B::bellows_amp_linear_x_backward(wt, gt, d_in, d_out, dx_f16);
                handles.register_float_tensor::<B>(&dx_id, dx);
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .next()
            .unwrap()
    }

    fn bellows_amp_linear_w_backward(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let client = grad_y.client.clone();
        let x_ir = x.into_ir();
        let g_ir = grad_y.into_ir();
        let dw_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_amp_linear_w_bwd".into(),
            inputs: vec![x_ir.clone(), g_ir.clone()],
            outputs: vec![fusion::TensorIr::uninit(
                dw_id,
                Shape::new([d_in, d_out]),
                DType::F32,
            )],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let dw = B::bellows_amp_linear_w_backward(xt, gt, d_in, d_out);
                handles.register_float_tensor::<B>(&dw_id, dw);
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .next()
            .unwrap()
    }

    fn bellows_amp_linear_b_backward(grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let rank = grad_y.shape.num_dims();
        let d_out = grad_y.shape[rank - 1];
        let client = grad_y.client.clone();
        let g_ir = grad_y.into_ir();
        let db_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: "bellows_amp_linear_b_bwd".into(),
            inputs: vec![g_ir.clone()],
            outputs: vec![fusion::TensorIr::uninit(
                db_id,
                Shape::new([d_out]),
                DType::F32,
            )],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let gt = handles.get_float_tensor::<B>(&g_ir);
                let db = B::bellows_amp_linear_b_backward(gt);
                handles.register_float_tensor::<B>(&db_id, db);
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .next()
            .unwrap()
    }

    fn bellows_amp_qkv_attn_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_amp_qkv_attn_fwd_no_bias(x, wq, wk, wv, n_heads).0
    }

    fn bellows_amp_qkv_attn_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        <Self as BellowsLinearBackend>::bellows_amp_qkv_attn_fwd_with_bias(
            x, wq, wk, wv, bq, bk, bv, n_heads,
        )
        .0
    }

    fn bellows_amp_qkv_attn_fwd_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let b = x_shape[0];
        let t = x_shape[1];
        let d = x_shape[2];
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let wq_ir = wq.into_ir();
        let wk_ir = wk.into_ir();
        let wv_ir = wv.into_ir();
        let o_id = client.create_empty_handle();
        let o_f32_id = client.create_empty_handle();
        let lse_id = client.create_empty_handle();
        let q_id = client.create_empty_handle();
        let k_id = client.create_empty_handle();
        let v_id = client.create_empty_handle();
        let wqkv_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_qkv_attn_fwd_nb_h{n_heads}"),
            inputs: vec![x_ir.clone(), wq_ir.clone(), wk_ir.clone(), wv_ir.clone()],
            outputs: vec![
                fusion::TensorIr::uninit(o_id, x_shape.clone(), DType::F16),
                fusion::TensorIr::uninit(o_f32_id, x_shape.clone(), DType::F32),
                fusion::TensorIr::uninit(lse_id, Shape::new([b, n_heads, t]), DType::F32),
                fusion::TensorIr::uninit(q_id, x_shape.clone(), DType::F16),
                fusion::TensorIr::uninit(k_id, x_shape.clone(), DType::F16),
                fusion::TensorIr::uninit(v_id, x_shape, DType::F16),
                fusion::TensorIr::uninit(wqkv_id, Shape::new([3 * d, d]), DType::F16),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wqt = handles.get_float_tensor::<B>(&wq_ir);
                let wkt = handles.get_float_tensor::<B>(&wk_ir);
                let wvt = handles.get_float_tensor::<B>(&wv_ir);
                let (o, o_f32, lse, q, k, v, wqkv) =
                    B::bellows_amp_qkv_attn_fwd_no_bias(xt, wqt, wkt, wvt, n_heads);
                handles.register_float_tensor::<B>(&o_id, o);
                handles.register_float_tensor::<B>(&o_f32_id, o_f32);
                handles.register_float_tensor::<B>(&lse_id, lse);
                handles.register_float_tensor::<B>(&q_id, q);
                handles.register_float_tensor::<B>(&k_id, k);
                handles.register_float_tensor::<B>(&v_id, v);
                handles.register_float_tensor::<B>(&wqkv_id, wqkv);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_amp_qkv_attn_fwd_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let b = x_shape[0];
        let t = x_shape[1];
        let d = x_shape[2];
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let wq_ir = wq.into_ir();
        let wk_ir = wk.into_ir();
        let wv_ir = wv.into_ir();
        let bq_ir = bq.into_ir();
        let bk_ir = bk.into_ir();
        let bv_ir = bv.into_ir();
        let o_id = client.create_empty_handle();
        let o_f32_id = client.create_empty_handle();
        let lse_id = client.create_empty_handle();
        let q_id = client.create_empty_handle();
        let k_id = client.create_empty_handle();
        let v_id = client.create_empty_handle();
        let wqkv_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_qkv_attn_fwd_wb_h{n_heads}"),
            inputs: vec![
                x_ir.clone(),
                wq_ir.clone(),
                wk_ir.clone(),
                wv_ir.clone(),
                bq_ir.clone(),
                bk_ir.clone(),
                bv_ir.clone(),
            ],
            outputs: vec![
                fusion::TensorIr::uninit(o_id, x_shape.clone(), DType::F16),
                fusion::TensorIr::uninit(o_f32_id, x_shape.clone(), DType::F32),
                fusion::TensorIr::uninit(lse_id, Shape::new([b, n_heads, t]), DType::F32),
                fusion::TensorIr::uninit(q_id, x_shape.clone(), DType::F16),
                fusion::TensorIr::uninit(k_id, x_shape.clone(), DType::F16),
                fusion::TensorIr::uninit(v_id, x_shape, DType::F16),
                fusion::TensorIr::uninit(wqkv_id, Shape::new([3 * d, d]), DType::F16),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wqt = handles.get_float_tensor::<B>(&wq_ir);
                let wkt = handles.get_float_tensor::<B>(&wk_ir);
                let wvt = handles.get_float_tensor::<B>(&wv_ir);
                let bqt = handles.get_float_tensor::<B>(&bq_ir);
                let bkt = handles.get_float_tensor::<B>(&bk_ir);
                let bvt = handles.get_float_tensor::<B>(&bv_ir);
                let (o, o_f32, lse, q, k, v, wqkv) = B::bellows_amp_qkv_attn_fwd_with_bias(
                    xt, wqt, wkt, wvt, bqt, bkt, bvt, n_heads,
                );
                handles.register_float_tensor::<B>(&o_id, o);
                handles.register_float_tensor::<B>(&o_f32_id, o_f32);
                handles.register_float_tensor::<B>(&lse_id, lse);
                handles.register_float_tensor::<B>(&q_id, q);
                handles.register_float_tensor::<B>(&k_id, k);
                handles.register_float_tensor::<B>(&v_id, v);
                handles.register_float_tensor::<B>(&wqkv_id, wqkv);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_amp_qkv_attn_bwd_no_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let d = x_shape[2];
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = wqkv_t.into_ir();
        let q_ir = q.into_ir();
        let k_ir = k.into_ir();
        let v_ir = v.into_ir();
        let o_ir = o.into_ir();
        let lse_ir = lse.into_ir();
        let go_ir = grad_o.into_ir();
        let dx_id = client.create_empty_handle();
        let dwq_id = client.create_empty_handle();
        let dwk_id = client.create_empty_handle();
        let dwv_id = client.create_empty_handle();
        let dd = Shape::new([d, d]);
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_qkv_attn_bwd_nb_h{n_heads}"),
            inputs: vec![
                x_ir.clone(),
                w_ir.clone(),
                q_ir.clone(),
                k_ir.clone(),
                v_ir.clone(),
                o_ir.clone(),
                lse_ir.clone(),
                go_ir.clone(),
            ],
            outputs: vec![
                fusion::TensorIr::uninit(dx_id, x_shape, DType::F16),
                fusion::TensorIr::uninit(dwq_id, dd.clone(), DType::F32),
                fusion::TensorIr::uninit(dwk_id, dd.clone(), DType::F32),
                fusion::TensorIr::uninit(dwv_id, dd, DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let qt = handles.get_float_tensor::<B>(&q_ir);
                let kt = handles.get_float_tensor::<B>(&k_ir);
                let vt = handles.get_float_tensor::<B>(&v_ir);
                let ot = handles.get_float_tensor::<B>(&o_ir);
                let lset = handles.get_float_tensor::<B>(&lse_ir);
                let got = handles.get_float_tensor::<B>(&go_ir);
                let (dx, dwq, dwk, dwv) =
                    B::bellows_amp_qkv_attn_bwd_no_bias(xt, wt, qt, kt, vt, ot, lset, got, n_heads);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dwq_id, dwq);
                handles.register_float_tensor::<B>(&dwk_id, dwk);
                handles.register_float_tensor::<B>(&dwv_id, dwv);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }

    fn bellows_amp_qkv_attn_bwd_with_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        use burn_fusion::custom as fusion;
        let x_shape = x.shape.clone();
        let d = x_shape[2];
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = wqkv_t.into_ir();
        let q_ir = q.into_ir();
        let k_ir = k.into_ir();
        let v_ir = v.into_ir();
        let o_ir = o.into_ir();
        let lse_ir = lse.into_ir();
        let go_ir = grad_o.into_ir();
        let dx_id = client.create_empty_handle();
        let dwq_id = client.create_empty_handle();
        let dwk_id = client.create_empty_handle();
        let dwv_id = client.create_empty_handle();
        let dbq_id = client.create_empty_handle();
        let dbk_id = client.create_empty_handle();
        let dbv_id = client.create_empty_handle();
        let dd = Shape::new([d, d]);
        let d1 = Shape::new([d]);
        let desc = fusion::CustomOpIr {
            id: format!("bellows_amp_qkv_attn_bwd_wb_h{n_heads}"),
            inputs: vec![
                x_ir.clone(),
                w_ir.clone(),
                q_ir.clone(),
                k_ir.clone(),
                v_ir.clone(),
                o_ir.clone(),
                lse_ir.clone(),
                go_ir.clone(),
            ],
            outputs: vec![
                fusion::TensorIr::uninit(dx_id, x_shape, DType::F16),
                fusion::TensorIr::uninit(dwq_id, dd.clone(), DType::F32),
                fusion::TensorIr::uninit(dwk_id, dd.clone(), DType::F32),
                fusion::TensorIr::uninit(dwv_id, dd, DType::F32),
                fusion::TensorIr::uninit(dbq_id, d1.clone(), DType::F32),
                fusion::TensorIr::uninit(dbk_id, d1.clone(), DType::F32),
                fusion::TensorIr::uninit(dbv_id, d1, DType::F32),
            ],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let xt = handles.get_float_tensor::<B>(&x_ir);
                let wt = handles.get_float_tensor::<B>(&w_ir);
                let qt = handles.get_float_tensor::<B>(&q_ir);
                let kt = handles.get_float_tensor::<B>(&k_ir);
                let vt = handles.get_float_tensor::<B>(&v_ir);
                let ot = handles.get_float_tensor::<B>(&o_ir);
                let lset = handles.get_float_tensor::<B>(&lse_ir);
                let got = handles.get_float_tensor::<B>(&go_ir);
                let (dx, dwq, dwk, dwv, dbq, dbk, dbv) = B::bellows_amp_qkv_attn_bwd_with_bias(
                    xt, wt, qt, kt, vt, ot, lset, got, n_heads,
                );
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dwq_id, dwq);
                handles.register_float_tensor::<B>(&dwk_id, dwk);
                handles.register_float_tensor::<B>(&dwv_id, dwv);
                handles.register_float_tensor::<B>(&dbq_id, dbq);
                handles.register_float_tensor::<B>(&dbk_id, dbk);
                handles.register_float_tensor::<B>(&dbv_id, dbv);
                Ok(())
            },
        );
        let mut outs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        (
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
            outs.next().unwrap(),
        )
    }
}

#[cfg(feature = "fusion")]
impl<B: burn_fusion::FusionBackend + BellowsOptimBackend> BellowsOptimBackend
    for burn_fusion::Fusion<B>
{
    fn bellows_global_sq_norm(grads: Vec<FloatTensor<Self>>, inv_scale: f32) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        assert!(
            !grads.is_empty(),
            "bellows_global_sq_norm requires >= 1 grad"
        );
        let client = grads[0].client.clone();
        let g_irs: Vec<fusion::TensorIr> = grads.into_iter().map(|g| g.into_ir()).collect();
        let out_id = client.create_empty_handle();
        let desc = fusion::CustomOpIr {
            id: format!("bellows_global_sq_norm_n{}", g_irs.len()),
            inputs: g_irs.clone(),
            outputs: vec![fusion::TensorIr::uninit(
                out_id,
                Shape::new([1]),
                DType::F32,
            )],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let gs: Vec<_> = g_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let out = B::bellows_global_sq_norm(gs, inv_scale);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .next()
            .unwrap()
    }

    fn bellows_adamw_multi(
        ws: Vec<FloatTensor<Self>>,
        gs: Vec<FloatTensor<Self>>,
        m1s: Vec<FloatTensor<Self>>,
        m2s: Vec<FloatTensor<Self>>,
        wd_factors: Vec<f32>,
        first_step: bool,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bias_corr1: f32,
        inv_bias_corr2: f32,
        eps: f32,
        grad_scale: f32,
    ) -> Vec<FloatTensor<Self>> {
        use burn_fusion::custom as fusion;
        let n = ws.len();
        assert!(n > 0 && gs.len() == n && wd_factors.len() == n);
        let client = ws[0].client.clone();
        let shapes: Vec<Shape> = ws.iter().map(|w| w.shape.clone()).collect();
        let w_irs: Vec<fusion::TensorIr> = ws.into_iter().map(|t| t.into_ir()).collect();
        let g_irs: Vec<fusion::TensorIr> = gs.into_iter().map(|t| t.into_ir()).collect();
        let m1_irs: Vec<fusion::TensorIr> = m1s.into_iter().map(|t| t.into_ir()).collect();
        let m2_irs: Vec<fusion::TensorIr> = m2s.into_iter().map(|t| t.into_ir()).collect();

        let mut inputs = Vec::with_capacity(n * 4);
        inputs.extend(w_irs.iter().cloned());
        inputs.extend(g_irs.iter().cloned());
        inputs.extend(m1_irs.iter().cloned());
        inputs.extend(m2_irs.iter().cloned());

        let mut out_ids = Vec::with_capacity(n * 3);
        let mut outputs = Vec::with_capacity(n * 3);
        for _ in 0..3 {
            for shape in &shapes {
                let id = client.create_empty_handle();
                out_ids.push(id);
                outputs.push(fusion::TensorIr::uninit(id, shape.clone(), DType::F32));
            }
        }
        let desc = fusion::CustomOpIr {
            id: format!("bellows_adamw_multi_n{n}_fs{}", u8::from(first_step)),
            inputs,
            outputs,
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let wt: Vec<_> = w_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let gt: Vec<_> = g_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let m1t: Vec<_> = m1_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let m2t: Vec<_> = m2_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let res = B::bellows_adamw_multi(
                    wt,
                    gt,
                    m1t,
                    m2t,
                    wd_factors.clone(),
                    first_step,
                    lr,
                    beta1,
                    beta2,
                    inv_bias_corr1,
                    inv_bias_corr2,
                    eps,
                    grad_scale,
                );
                for (id, t) in out_ids.iter().zip(res) {
                    handles.register_float_tensor::<B>(id, t);
                }
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .collect()
    }

    fn bellows_grad_accum_multi(
        dsts: Vec<FloatTensor<Self>>,
        srcs: Vec<FloatTensor<Self>>,
    ) -> Vec<FloatTensor<Self>> {
        use burn_fusion::custom as fusion;
        let n = dsts.len();
        assert!(n > 0 && srcs.len() == n);
        let client = dsts[0].client.clone();
        let shapes: Vec<Shape> = dsts.iter().map(|t| t.shape.clone()).collect();
        let d_irs: Vec<fusion::TensorIr> = dsts.into_iter().map(|t| t.into_ir()).collect();
        let s_irs: Vec<fusion::TensorIr> = srcs.into_iter().map(|t| t.into_ir()).collect();
        let mut inputs = Vec::with_capacity(n * 2);
        inputs.extend(d_irs.iter().cloned());
        inputs.extend(s_irs.iter().cloned());
        let mut out_ids = Vec::with_capacity(n);
        let mut outputs = Vec::with_capacity(n);
        for shape in &shapes {
            let id = client.create_empty_handle();
            out_ids.push(id);
            outputs.push(fusion::TensorIr::uninit(id, shape.clone(), DType::F32));
        }
        let desc = fusion::CustomOpIr {
            id: format!("bellows_grad_accum_multi_n{n}"),
            inputs,
            outputs,
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let dt: Vec<_> = d_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let st: Vec<_> = s_irs
                    .iter()
                    .map(|ir| handles.get_float_tensor::<B>(ir))
                    .collect();
                let res = B::bellows_grad_accum_multi(dt, st);
                for (id, t) in out_ids.iter().zip(res) {
                    handles.register_float_tensor::<B>(id, t);
                }
                Ok(())
            },
        );
        client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter()
            .collect()
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn lookup_wgpu_interop(
    device: &burn_cubecl::CubeDevice,
) -> Option<Arc<WgpuMetalInterop>> {
    let burn_cubecl::CubeDevice::Wgpu(wgpu_dev) = device else {
        return None;
    };
    let reg = interop_registry().lock().unwrap();
    reg.get(&wgpu_dev.to_id()).cloned()
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub(crate) fn ensure_contiguous_tracked(tensor: CubeTensor) -> CubeTensor {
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
            if effective_fp32_linear_mode() != LinearAccelMode::Stock {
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
        if effective_fp32_linear_mode() == LinearAccelMode::Stock || !mps_linear_compiled() {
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
            if effective_fp32_linear_mode() != LinearAccelMode::Stock {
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
            let mode = effective_fp32_linear_mode();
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
            let mode = effective_fp32_linear_mode();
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
            let mode = effective_fp32_linear_mode();
            if mode != LinearAccelMode::Stock
                && effective_fp32_bias_grad_mode() == MetalOpMode::Metal
            {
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
            if effective_fp32_bias_grad_mode() == MetalOpMode::Metal {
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
            if q.dtype == DType::F16 {
                match crate::metal_t4::try_wgpu_metal_causal_attn_fwd_f16(q, k, v, n_heads) {
                    Ok(res) => return res,
                    Err(boxed) => {
                        let (q, k, v) = *boxed;
                        STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        return causal_attn_fwd_fallback::<CubeBackend>(q, k, v, n_heads);
                    }
                }
            }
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
            if q.dtype == DType::F16 {
                match crate::metal_t4::try_wgpu_metal_causal_attn_bwd_f16(
                    q, k, v, o, lse, grad_o, n_heads,
                ) {
                    Ok(res) => return res,
                    Err(boxed) => {
                        let (q, k, v, o, lse, grad_o) = *boxed;
                        STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        return causal_attn_bwd_fallback::<CubeBackend>(
                            q, k, v, o, lse, grad_o, n_heads,
                        );
                    }
                }
            }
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

    fn bellows_layernorm_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_layernorm_fwd_no_beta(x, gamma, eps, out_f16)
            .0
    }

    fn bellows_layernorm_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_layernorm_fwd_with_beta(
            x, gamma, beta, eps, out_f16,
        )
        .0
    }

    fn bellows_layernorm_fwd_no_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_layernorm_fwd(x, gamma, None, eps, out_f16) {
                Ok(res) => res,
                Err(boxed) => {
                    let (x, gamma, _) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    layernorm_fwd_fallback::<CubeBackend>(x, gamma, None, eps, out_f16)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            layernorm_fwd_fallback::<CubeBackend>(x, gamma, None, eps, out_f16)
        }
    }

    fn bellows_layernorm_fwd_with_beta(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        eps: f32,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_layernorm_fwd(x, gamma, Some(beta), eps, out_f16)
            {
                Ok(res) => res,
                Err(boxed) => {
                    let (x, gamma, beta) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    layernorm_fwd_fallback::<CubeBackend>(x, gamma, beta, eps, out_f16)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            layernorm_fwd_fallback::<CubeBackend>(x, gamma, Some(beta), eps, out_f16)
        }
    }

    fn bellows_layernorm_bwd_no_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_layernorm_bwd(
                x, grad_y, gamma, mean, rstd, eps, false,
            ) {
                Ok((dx, dg, _)) => (dx, dg),
                Err(boxed) => {
                    let (x, grad_y, gamma, mean, rstd) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    let (dx, dg, _) =
                        layernorm_bwd_fallback::<CubeBackend>(x, grad_y, gamma, mean, rstd, false);
                    (dx, dg)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            let _ = eps;
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let (dx, dg, _) =
                layernorm_bwd_fallback::<CubeBackend>(x, grad_y, gamma, mean, rstd, false);
            (dx, dg)
        }
    }

    fn bellows_layernorm_bwd_with_beta(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        rstd: FloatTensor<Self>,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_layernorm_bwd(
                x, grad_y, gamma, mean, rstd, eps, true,
            ) {
                Ok((dx, dg, db)) => (dx, dg, db.unwrap()),
                Err(boxed) => {
                    let (x, grad_y, gamma, mean, rstd) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    let (dx, dg, db) =
                        layernorm_bwd_fallback::<CubeBackend>(x, grad_y, gamma, mean, rstd, true);
                    (dx, dg, db.unwrap())
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            let _ = eps;
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let (dx, dg, db) =
                layernorm_bwd_fallback::<CubeBackend>(x, grad_y, gamma, mean, rstd, true);
            (dx, dg, db.unwrap())
        }
    }

    fn bellows_gelu(x: FloatTensor<Self>) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_gelu_fwd(x) {
                Ok(y) => y,
                Err(boxed) => {
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    gelu_fwd_fallback::<CubeBackend>(*boxed)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            gelu_fwd_fallback::<CubeBackend>(x)
        }
    }

    fn bellows_gelu_bwd(x: FloatTensor<Self>, grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_gelu_bwd(x, grad_y) {
                Ok(dx) => dx,
                Err(boxed) => {
                    let (x, grad_y) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    gelu_bwd_fallback::<CubeBackend>(x, grad_y)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            gelu_bwd_fallback::<CubeBackend>(x, grad_y)
        }
    }

    fn bellows_amp_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_amp_linear_fwd_no_bias(x, weight, out_f16).0
    }

    fn bellows_amp_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_amp_linear_fwd_with_bias(
            x, weight, bias, out_f16,
        )
        .0
    }

    fn bellows_amp_linear_fwd_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_linear_fwd(x, weight, None, out_f16) {
                Ok(res) => res,
                Err(boxed) => {
                    let (x, weight, _) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_linear_fwd_fallback::<CubeBackend>(x, weight, None, out_f16)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_linear_fwd_fallback::<CubeBackend>(x, weight, None, out_f16)
        }
    }

    fn bellows_amp_linear_fwd_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        out_f16: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_linear_fwd(x, weight, Some(bias), out_f16) {
                Ok(res) => res,
                Err(boxed) => {
                    let (x, weight, bias) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_linear_fwd_fallback::<CubeBackend>(x, weight, bias, out_f16)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_linear_fwd_fallback::<CubeBackend>(x, weight, Some(bias), out_f16)
        }
    }

    fn bellows_amp_linear_xwb_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let dx_f16 = x.dtype == DType::F16;
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_linear_bwd(
                Some(x),
                Some(w_f16),
                grad_y,
                d_in,
                d_out,
                dx_f16,
                true,
                true,
                true,
            ) {
                Ok(out) => (out.dx.unwrap(), out.dw.unwrap(), out.db.unwrap()),
                Err(boxed) => {
                    let (x_opt, w_opt, grad_y) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    let dx = amp_linear_x_bwd_fallback::<CubeBackend>(
                        w_opt.unwrap(),
                        grad_y.clone(),
                        d_in,
                        d_out,
                        dx_f16,
                    );
                    let dw =
                        amp_linear_w_bwd_fallback::<CubeBackend>(x_opt.unwrap(), grad_y.clone());
                    let db = amp_linear_b_bwd_fallback::<CubeBackend>(grad_y);
                    (dx, dw, db)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let dx = amp_linear_x_bwd_fallback::<CubeBackend>(
                w_f16,
                grad_y.clone(),
                d_in,
                d_out,
                dx_f16,
            );
            let dw = amp_linear_w_bwd_fallback::<CubeBackend>(x, grad_y.clone());
            let db = amp_linear_b_bwd_fallback::<CubeBackend>(grad_y);
            (dx, dw, db)
        }
    }

    fn bellows_amp_linear_xw_backward(
        x: FloatTensor<Self>,
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let dx_f16 = x.dtype == DType::F16;
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_linear_bwd(
                Some(x),
                Some(w_f16),
                grad_y,
                d_in,
                d_out,
                dx_f16,
                true,
                true,
                false,
            ) {
                Ok(out) => (out.dx.unwrap(), out.dw.unwrap()),
                Err(boxed) => {
                    let (x_opt, w_opt, grad_y) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    let dx = amp_linear_x_bwd_fallback::<CubeBackend>(
                        w_opt.unwrap(),
                        grad_y.clone(),
                        d_in,
                        d_out,
                        dx_f16,
                    );
                    let dw = amp_linear_w_bwd_fallback::<CubeBackend>(x_opt.unwrap(), grad_y);
                    (dx, dw)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let dx = amp_linear_x_bwd_fallback::<CubeBackend>(
                w_f16,
                grad_y.clone(),
                d_in,
                d_out,
                dx_f16,
            );
            let dw = amp_linear_w_bwd_fallback::<CubeBackend>(x, grad_y);
            (dx, dw)
        }
    }

    fn bellows_amp_linear_x_backward(
        w_f16: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
        dx_f16: bool,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_linear_bwd(
                None,
                Some(w_f16),
                grad_y,
                d_in,
                d_out,
                dx_f16,
                true,
                false,
                false,
            ) {
                Ok(out) => out.dx.unwrap(),
                Err(boxed) => {
                    let (_, w_opt, grad_y) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_linear_x_bwd_fallback::<CubeBackend>(
                        w_opt.unwrap(),
                        grad_y,
                        d_in,
                        d_out,
                        dx_f16,
                    )
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_linear_x_bwd_fallback::<CubeBackend>(w_f16, grad_y, d_in, d_out, dx_f16)
        }
    }

    fn bellows_amp_linear_w_backward(
        x: FloatTensor<Self>,
        grad_y: FloatTensor<Self>,
        d_in: usize,
        d_out: usize,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_linear_bwd(
                Some(x),
                None,
                grad_y,
                d_in,
                d_out,
                false,
                false,
                true,
                false,
            ) {
                Ok(out) => out.dw.unwrap(),
                Err(boxed) => {
                    let (x_opt, _, grad_y) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_linear_w_bwd_fallback::<CubeBackend>(x_opt.unwrap(), grad_y)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            let _ = (d_in, d_out);
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_linear_w_bwd_fallback::<CubeBackend>(x, grad_y)
        }
    }

    fn bellows_amp_linear_b_backward(grad_y: FloatTensor<Self>) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let g_shape = grad_y.shape();
            let rank = g_shape.num_dims();
            let d_out = g_shape[rank - 1];
            match crate::metal_t4::try_wgpu_metal_amp_linear_bwd(
                None, None, grad_y, 2, d_out, false, false, false, true,
            ) {
                Ok(out) => out.db.unwrap(),
                Err(boxed) => {
                    let (_, _, grad_y) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_linear_b_bwd_fallback::<CubeBackend>(grad_y)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_linear_b_bwd_fallback::<CubeBackend>(grad_y)
        }
    }

    fn bellows_amp_qkv_attn_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_amp_qkv_attn_fwd_no_bias(
            x, wq, wk, wv, n_heads,
        )
        .0
    }

    fn bellows_amp_qkv_attn_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> FloatTensor<Self> {
        <CubeBackend as BellowsLinearBackend>::bellows_amp_qkv_attn_fwd_with_bias(
            x, wq, wk, wv, bq, bk, bv, n_heads,
        )
        .0
    }

    fn bellows_amp_qkv_attn_fwd_no_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_qkv_attn_fwd(x, wq, wk, wv, None, n_heads) {
                Ok(res) => res,
                Err(boxed) => {
                    let (x, wq, wk, wv, _) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_qkv_attn_fwd_fallback::<CubeBackend>(x, wq, wk, wv, None, n_heads)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_qkv_attn_fwd_fallback::<CubeBackend>(x, wq, wk, wv, None, n_heads)
        }
    }

    fn bellows_amp_qkv_attn_fwd_with_bias(
        x: FloatTensor<Self>,
        wq: FloatTensor<Self>,
        wk: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        bq: FloatTensor<Self>,
        bk: FloatTensor<Self>,
        bv: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_qkv_attn_fwd(
                x,
                wq,
                wk,
                wv,
                Some([bq, bk, bv]),
                n_heads,
            ) {
                Ok(res) => res,
                Err(boxed) => {
                    let (x, wq, wk, wv, bs) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    amp_qkv_attn_fwd_fallback::<CubeBackend>(x, wq, wk, wv, bs, n_heads)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            amp_qkv_attn_fwd_fallback::<CubeBackend>(x, wq, wk, wv, Some([bq, bk, bv]), n_heads)
        }
    }

    fn bellows_amp_qkv_attn_bwd_no_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_qkv_attn_bwd(
                x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, false,
            ) {
                Ok(out) => (out.dx, out.dwq, out.dwk, out.dwv),
                Err(boxed) => {
                    let (x, wqkv_t, q, k, v, o, lse, grad_o) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    let (dx, dwq, dwk, dwv, _) = amp_qkv_attn_bwd_fallback::<CubeBackend>(
                        x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, false,
                    );
                    (dx, dwq, dwk, dwv)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let (dx, dwq, dwk, dwv, _) = amp_qkv_attn_bwd_fallback::<CubeBackend>(
                x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, false,
            );
            (dx, dwq, dwk, dwv)
        }
    }

    fn bellows_amp_qkv_attn_bwd_with_bias(
        x: FloatTensor<Self>,
        wqkv_t: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        o: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        grad_o: FloatTensor<Self>,
        n_heads: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t4::try_wgpu_metal_amp_qkv_attn_bwd(
                x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, true,
            ) {
                Ok(out) => {
                    let [dbq, dbk, dbv] = out.db.unwrap();
                    (out.dx, out.dwq, out.dwk, out.dwv, dbq, dbk, dbv)
                }
                Err(boxed) => {
                    let (x, wqkv_t, q, k, v, o, lse, grad_o) = *boxed;
                    STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    let (dx, dwq, dwk, dwv, db) = amp_qkv_attn_bwd_fallback::<CubeBackend>(
                        x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, true,
                    );
                    let [dbq, dbk, dbv] = db.unwrap();
                    (dx, dwq, dwk, dwv, dbq, dbk, dbv)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T4_OP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let (dx, dwq, dwk, dwv, db) = amp_qkv_attn_bwd_fallback::<CubeBackend>(
                x, wqkv_t, q, k, v, o, lse, grad_o, n_heads, true,
            );
            let [dbq, dbk, dbv] = db.unwrap();
            (dx, dwq, dwk, dwv, dbq, dbk, dbv)
        }
    }
}

impl BellowsOptimBackend for CubeBackend {
    fn bellows_global_sq_norm(grads: Vec<FloatTensor<Self>>, inv_scale: f32) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t6::try_wgpu_metal_global_sq_norm(grads, inv_scale) {
                Ok(out) => out,
                Err(gs) => {
                    STAT_T6_OPTIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    global_sq_norm_fallback::<CubeBackend>(gs, inv_scale)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T6_OPTIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            global_sq_norm_fallback::<CubeBackend>(grads, inv_scale)
        }
    }

    fn bellows_adamw_multi(
        ws: Vec<FloatTensor<Self>>,
        gs: Vec<FloatTensor<Self>>,
        m1s: Vec<FloatTensor<Self>>,
        m2s: Vec<FloatTensor<Self>>,
        wd_factors: Vec<f32>,
        first_step: bool,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bias_corr1: f32,
        inv_bias_corr2: f32,
        eps: f32,
        grad_scale: f32,
    ) -> Vec<FloatTensor<Self>> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let hyper = bellows_metal::RawAdamWHyper {
                lr,
                beta1,
                beta2,
                one_minus_beta1: 1.0_f32 - beta1,
                one_minus_beta2: 1.0_f32 - beta2,
                inv_bias_corr1,
                inv_bias_corr2,
                eps,
                grad_scale,
            };
            match crate::metal_t6::try_wgpu_metal_adamw_multi(crate::metal_t6::MetalAdamWArgs {
                ws,
                gs,
                m1s,
                m2s,
                wd_factors,
                first_step,
                hyper,
            }) {
                Ok(out) => out,
                Err(boxed) => {
                    STAT_T6_OPTIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    adamw_multi_fallback::<CubeBackend>(
                        boxed.ws,
                        boxed.gs,
                        boxed.m1s,
                        boxed.m2s,
                        boxed.wd_factors,
                        boxed.first_step,
                        lr,
                        beta1,
                        beta2,
                        inv_bias_corr1,
                        inv_bias_corr2,
                        eps,
                        grad_scale,
                    )
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T6_OPTIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            adamw_multi_fallback::<CubeBackend>(
                ws,
                gs,
                m1s,
                m2s,
                wd_factors,
                first_step,
                lr,
                beta1,
                beta2,
                inv_bias_corr1,
                inv_bias_corr2,
                eps,
                grad_scale,
            )
        }
    }

    fn bellows_grad_accum_multi(
        dsts: Vec<FloatTensor<Self>>,
        srcs: Vec<FloatTensor<Self>>,
    ) -> Vec<FloatTensor<Self>> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            match crate::metal_t6::try_wgpu_metal_grad_accum_multi(dsts, srcs) {
                Ok(out) => out,
                Err(boxed) => {
                    let (dsts, srcs) = *boxed;
                    STAT_T6_OPTIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    grad_accum_multi_fallback::<CubeBackend>(dsts, srcs)
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
        {
            STAT_T6_OPTIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            grad_accum_multi_fallback::<CubeBackend>(dsts, srcs)
        }
    }
}

#[cfg(feature = "fusion")]
type DispatchCubeBackend = burn_fusion::Fusion<CubeBackend>;
#[cfg(not(feature = "fusion"))]
type DispatchCubeBackend = CubeBackend;

impl BellowsOptimBackend for Dispatch {
    fn bellows_global_sq_norm(grads: Vec<FloatTensor<Self>>, inv_scale: f32) -> FloatTensor<Self> {
        use burn::backend::{
            BackendTensor, DispatchAutodiffContext, DispatchTensor, DispatchTensorKind,
        };
        match grads.first().map(|t| &t.kind) {
            Some(DispatchTensorKind::Cube(_)) => {
                let inner = grads
                    .into_iter()
                    .map(|t| match t.kind {
                        DispatchTensorKind::Cube(bt) => bt.float(),
                        _ => panic!("mixed backend tensors in bellows_global_sq_norm"),
                    })
                    .collect();
                let out = <DispatchCubeBackend as BellowsOptimBackend>::bellows_global_sq_norm(
                    inner, inv_scale,
                );
                DispatchTensor {
                    kind: DispatchTensorKind::Cube(BackendTensor::Float(out)),
                    autodiff: DispatchAutodiffContext::Disabled,
                }
            }
            Some(DispatchTensorKind::Flex(_)) => {
                let inner = grads
                    .into_iter()
                    .map(|t| match t.kind {
                        DispatchTensorKind::Flex(bt) => bt.float(),
                        _ => panic!("mixed backend tensors in bellows_global_sq_norm"),
                    })
                    .collect();
                let out = <Flex as BellowsOptimBackend>::bellows_global_sq_norm(inner, inv_scale);
                DispatchTensor {
                    kind: DispatchTensorKind::Flex(BackendTensor::Float(out)),
                    autodiff: DispatchAutodiffContext::Disabled,
                }
            }
            _ => global_sq_norm_fallback::<Dispatch>(grads, inv_scale),
        }
    }

    fn bellows_adamw_multi(
        ws: Vec<FloatTensor<Self>>,
        gs: Vec<FloatTensor<Self>>,
        m1s: Vec<FloatTensor<Self>>,
        m2s: Vec<FloatTensor<Self>>,
        wd_factors: Vec<f32>,
        first_step: bool,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bias_corr1: f32,
        inv_bias_corr2: f32,
        eps: f32,
        grad_scale: f32,
    ) -> Vec<FloatTensor<Self>> {
        use burn::backend::{
            BackendTensor, DispatchAutodiffContext, DispatchTensor, DispatchTensorKind,
        };
        match ws.first().map(|t| &t.kind) {
            Some(DispatchTensorKind::Cube(_)) => {
                let unwrap = |v: Vec<FloatTensor<Self>>| -> Vec<FloatTensor<DispatchCubeBackend>> {
                    v.into_iter()
                        .map(|t| match t.kind {
                            DispatchTensorKind::Cube(bt) => bt.float(),
                            _ => panic!("mixed backend tensors in bellows_adamw_multi"),
                        })
                        .collect()
                };
                <DispatchCubeBackend as BellowsOptimBackend>::bellows_adamw_multi(
                    unwrap(ws),
                    unwrap(gs),
                    unwrap(m1s),
                    unwrap(m2s),
                    wd_factors,
                    first_step,
                    lr,
                    beta1,
                    beta2,
                    inv_bias_corr1,
                    inv_bias_corr2,
                    eps,
                    grad_scale,
                )
                .into_iter()
                .map(|out| DispatchTensor {
                    kind: DispatchTensorKind::Cube(BackendTensor::Float(out)),
                    autodiff: DispatchAutodiffContext::Disabled,
                })
                .collect()
            }
            Some(DispatchTensorKind::Flex(_)) => {
                let unwrap = |v: Vec<FloatTensor<Self>>| -> Vec<FloatTensor<Flex>> {
                    v.into_iter()
                        .map(|t| match t.kind {
                            DispatchTensorKind::Flex(bt) => bt.float(),
                            _ => panic!("mixed backend tensors in bellows_adamw_multi"),
                        })
                        .collect()
                };
                <Flex as BellowsOptimBackend>::bellows_adamw_multi(
                    unwrap(ws),
                    unwrap(gs),
                    unwrap(m1s),
                    unwrap(m2s),
                    wd_factors,
                    first_step,
                    lr,
                    beta1,
                    beta2,
                    inv_bias_corr1,
                    inv_bias_corr2,
                    eps,
                    grad_scale,
                )
                .into_iter()
                .map(|out| DispatchTensor {
                    kind: DispatchTensorKind::Flex(BackendTensor::Float(out)),
                    autodiff: DispatchAutodiffContext::Disabled,
                })
                .collect()
            }
            _ => adamw_multi_fallback::<Dispatch>(
                ws,
                gs,
                m1s,
                m2s,
                wd_factors,
                first_step,
                lr,
                beta1,
                beta2,
                inv_bias_corr1,
                inv_bias_corr2,
                eps,
                grad_scale,
            ),
        }
    }

    fn bellows_grad_accum_multi(
        dsts: Vec<FloatTensor<Self>>,
        srcs: Vec<FloatTensor<Self>>,
    ) -> Vec<FloatTensor<Self>> {
        use burn::backend::{
            BackendTensor, DispatchAutodiffContext, DispatchTensor, DispatchTensorKind,
        };
        match dsts.first().map(|t| &t.kind) {
            Some(DispatchTensorKind::Cube(_)) => {
                let unwrap = |v: Vec<FloatTensor<Self>>| -> Vec<FloatTensor<DispatchCubeBackend>> {
                    v.into_iter()
                        .map(|t| match t.kind {
                            DispatchTensorKind::Cube(bt) => bt.float(),
                            _ => panic!("mixed backend tensors in bellows_grad_accum_multi"),
                        })
                        .collect()
                };
                <DispatchCubeBackend as BellowsOptimBackend>::bellows_grad_accum_multi(
                    unwrap(dsts),
                    unwrap(srcs),
                )
                .into_iter()
                .map(|out| DispatchTensor {
                    kind: DispatchTensorKind::Cube(BackendTensor::Float(out)),
                    autodiff: DispatchAutodiffContext::Disabled,
                })
                .collect()
            }
            Some(DispatchTensorKind::Flex(_)) => {
                let unwrap = |v: Vec<FloatTensor<Self>>| -> Vec<FloatTensor<Flex>> {
                    v.into_iter()
                        .map(|t| match t.kind {
                            DispatchTensorKind::Flex(bt) => bt.float(),
                            _ => panic!("mixed backend tensors in bellows_grad_accum_multi"),
                        })
                        .collect()
                };
                <Flex as BellowsOptimBackend>::bellows_grad_accum_multi(unwrap(dsts), unwrap(srcs))
                    .into_iter()
                    .map(|out| DispatchTensor {
                        kind: DispatchTensorKind::Flex(BackendTensor::Float(out)),
                        autodiff: DispatchAutodiffContext::Disabled,
                    })
                    .collect()
            }
            _ => grad_accum_multi_fallback::<Dispatch>(dsts, srcs),
        }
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
    if effective_fp32_linear_mode() == LinearAccelMode::Stock
        && effective_fp32_bias_grad_mode() == MetalOpMode::Stock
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

/// Public tensor-level entry point for fused wave64 LayerNorm (FP32->FP32 or FP32->FP16).
pub fn bellows_layernorm_tensor<const D: usize>(
    input: Tensor<D>,
    gamma: Tensor<1>,
    beta: Option<Tensor<1>>,
    eps: f32,
    out_f16: bool,
) -> Tensor<D> {
    let out = match beta {
        Some(b) => Dispatch::bellows_layernorm_with_beta(
            input.into_dispatch(),
            gamma.into_dispatch(),
            b.into_dispatch(),
            eps,
            out_f16,
        ),
        None => Dispatch::bellows_layernorm_no_beta(
            input.into_dispatch(),
            gamma.into_dispatch(),
            eps,
            out_f16,
        ),
    };
    Tensor::from_dispatch(out)
}

/// Public tensor-level entry point for fused wave64 GELU (FP32 or FP16-IO / strict FP32 erf).
pub fn bellows_gelu_tensor<const D: usize>(input: Tensor<D>) -> Tensor<D> {
    Tensor::from_dispatch(Dispatch::bellows_gelu(input.into_dispatch()))
}

/// Public tensor-level entry point for AMP Linear (`MPS_F16` strict FP32 acc + FP32 master grads).
pub fn bellows_amp_linear_tensor<const D: usize>(
    input: Tensor<D>,
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
    out_f16: bool,
) -> Tensor<D> {
    let out = match bias {
        Some(b) => Dispatch::bellows_amp_linear_with_bias(
            input.into_dispatch(),
            weight.into_dispatch(),
            b.into_dispatch(),
            out_f16,
        ),
        None => Dispatch::bellows_amp_linear_no_bias(
            input.into_dispatch(),
            weight.into_dispatch(),
            out_f16,
        ),
    };
    Tensor::from_dispatch(out)
}

/// Public tensor-level entry point for fused AMP QKV projection + FP16-IO causal attention.
#[allow(clippy::too_many_arguments)]
pub fn bellows_amp_qkv_attn_tensor(
    input: Tensor<3>,
    wq: Tensor<2>,
    wk: Tensor<2>,
    wv: Tensor<2>,
    biases: Option<[Tensor<1>; 3]>,
    n_heads: usize,
) -> Tensor<3> {
    let out = match biases {
        Some([bq, bk, bv]) => Dispatch::bellows_amp_qkv_attn_with_bias(
            input.into_dispatch(),
            wq.into_dispatch(),
            wk.into_dispatch(),
            wv.into_dispatch(),
            bq.into_dispatch(),
            bk.into_dispatch(),
            bv.into_dispatch(),
            n_heads,
        ),
        None => Dispatch::bellows_amp_qkv_attn_no_bias(
            input.into_dispatch(),
            wq.into_dispatch(),
            wk.into_dispatch(),
            wv.into_dispatch(),
            n_heads,
        ),
    };
    Tensor::from_dispatch(out)
}

/// Reversible LayerNorm forward used by `CausalLm`.
///
/// When `out_f16` is false and `ln_accel_mode() == Stock`, delegates directly to Burn's stock
/// `LayerNorm::forward` with zero overhead.
pub fn layernorm_forward(ln: &LayerNorm, input: Tensor<3>, eps: f32, out_f16: bool) -> Tensor<3> {
    if !out_f16 && ln_accel_mode() == MetalOpMode::Stock && precision_mode() == PrecisionMode::Fp32
    {
        return ln.forward(input);
    }
    bellows_layernorm_tensor(
        input,
        ln.gamma.val(),
        ln.beta.as_ref().map(|b| b.val()),
        eps,
        out_f16,
    )
}

/// Reversible GELU forward used by `CausalLm`.
///
/// When `precision_mode() == Fp32` and `gelu_accel_mode() == Stock`, delegates directly to Burn's
/// stock `burn::tensor::activation::gelu`.
pub fn gelu_forward<const D: usize>(input: Tensor<D>) -> Tensor<D> {
    if precision_mode() == PrecisionMode::Fp32 && gelu_accel_mode() == MetalOpMode::Stock {
        return burn::tensor::activation::gelu(input);
    }
    bellows_gelu_tensor(input)
}

/// AMP linear forward used by `CausalLm` under `--precision amp-fp16`.
pub fn amp_linear_forward<const D: usize>(
    linear: &Linear,
    input: Tensor<D>,
    out_f16: bool,
) -> Tensor<D> {
    bellows_amp_linear_tensor(
        input,
        linear.weight.val(),
        linear.bias.as_ref().map(|b| b.val()),
        out_f16,
    )
}

/// Fused AMP QKV + FP16-IO causal attention forward used by `CausalSelfAttention` under AMP.
pub fn amp_qkv_causal_attn_forward(
    w_q: &Linear,
    w_k: &Linear,
    w_v: &Linear,
    input: Tensor<3>,
    n_heads: usize,
) -> Tensor<3> {
    let biases = match (&w_q.bias, &w_k.bias, &w_v.bias) {
        (Some(bq), Some(bk), Some(bv)) => Some([bq.val(), bk.val(), bv.val()]),
        (None, None, None) => None,
        _ => panic!("inconsistent bias configuration across Q/K/V linear projections"),
    };
    bellows_amp_qkv_attn_tensor(
        input,
        w_q.weight.val(),
        w_k.weight.val(),
        w_v.weight.val(),
        biases,
        n_heads,
    )
}
