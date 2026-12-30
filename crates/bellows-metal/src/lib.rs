#[cfg(target_os = "macos")]
use std::ffi::CStr;
#[cfg(target_os = "macos")]
use std::os::raw::{c_char, c_void};
use std::thread;

use bellows_hw::MetricSummary;
#[cfg(target_os = "macos")]
use bellows_hw::summarize_f64;
use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
const GEMM_W64_MSL: &str = concat!(include_str!("kernels/gemm_w64.metal"), "\0");
#[cfg(target_os = "macos")]
const LLAMA_W64_MSL: &str = concat!(include_str!("kernels/bellows_llama_w64.metal"), "\0");
#[cfg(target_os = "macos")]
const T5_OPS_W64_MSL: &str = concat!(include_str!("kernels/t5_ops_w64.metal"), "\0");
#[cfg(target_os = "macos")]
const T4_OPS_W64_MSL: &str = concat!(include_str!("kernels/t4_ops_w64.metal"), "\0");
#[cfg(target_os = "macos")]
const T6_OPTIM_W64_MSL: &str = concat!(include_str!("kernels/t6_optim_w64.metal"), "\0");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum GemmLayout {
    /// C[M, N] = A[M, K] * B[K, N]  (Forward Y = X W)
    NN = 0,
    /// C[M, N] = A[M, K] * B[N, K]^T (Input grad dX = G W^T)
    NT = 1,
    /// C[M, N] = A[K, M]^T * B[K, N] (Weight grad dW = X^T G)
    TN = 2,
}

impl GemmLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NN => "NN",
            Self::NT => "NT",
            Self::TN => "TN",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecisionClass {
    StrictFp32,
    F16Staged,
}

impl PrecisionClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StrictFp32 => "strict_fp32",
            Self::F16Staged => "f16_staged",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum GemmKind {
    MpsF32 = 0,
    MpsF16Staged = 1,
    W64F32_128x128 = 2,
    W64F32_128x64 = 3,
    W64F32_64x64 = 4,
    W64F16StgPk128x128 = 5,
    W64F16StgF32Acc128x128 = 6,
    LlamaW64Nk32AccF32 = 7,
    LlamaW64Nk32AccF16 = 8,
    LlamaW64C7Bk64AccF32 = 9,
    LlamaW64C7Bk64AccF16 = 10,
    MpsF32SwapT = 11,
}

impl GemmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::MpsF32 => "mps_f32",
            Self::MpsF16Staged => "mps_f16_staged",
            Self::W64F32_128x128 => "w64_f32_128x128",
            Self::W64F32_128x64 => "w64_f32_128x64",
            Self::W64F32_64x64 => "w64_f32_64x64",
            Self::W64F16StgPk128x128 => "w64_f16stg_pk_128x128",
            Self::W64F16StgF32Acc128x128 => "w64_f16stg_f32acc_128x128",
            Self::LlamaW64Nk32AccF32 => "llama_w64_nk32_acc_f32",
            Self::LlamaW64Nk32AccF16 => "llama_w64_nk32_acc_f16",
            Self::LlamaW64C7Bk64AccF32 => "llama_w64_c7_bk64_acc_f32",
            Self::LlamaW64C7Bk64AccF16 => "llama_w64_c7_bk64_acc_f16",
            Self::MpsF32SwapT => "mps_f32_swap_t",
        }
    }

    pub fn precision_class(self) -> PrecisionClass {
        match self {
            Self::MpsF32
            | Self::MpsF32SwapT
            | Self::W64F32_128x128
            | Self::W64F32_128x64
            | Self::W64F32_64x64 => PrecisionClass::StrictFp32,
            Self::MpsF16Staged
            | Self::W64F16StgPk128x128
            | Self::W64F16StgF32Acc128x128
            | Self::LlamaW64Nk32AccF32
            | Self::LlamaW64Nk32AccF16
            | Self::LlamaW64C7Bk64AccF32
            | Self::LlamaW64C7Bk64AccF16 => PrecisionClass::F16Staged,
        }
    }

    pub fn supports_split_k(self) -> bool {
        matches!(
            self,
            Self::W64F32_128x128
                | Self::W64F32_128x64
                | Self::W64F32_64x64
                | Self::W64F16StgPk128x128
                | Self::W64F16StgF32Acc128x128
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalDeviceInfo {
    pub registry_id_dec: u64,
    pub registry_id_hex: String,
    pub name: String,
    pub arch_name: String,
    pub thread_execution_width: u32,
    pub has_unified_memory: bool,
    pub supports_mps: bool,
    pub max_buffer_length: u64,
    pub recommended_max_working_set: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GemmTimingResult {
    pub iter_gpu_ms: MetricSummary,
    pub batched_total_gpu_ms: f64,
    pub batched_wall_ms: f64,
    pub prep_gpu_ms: f64,
    pub gemm_only_gpu_ms: f64,
    pub effective_tflops: f64,
    pub gemm_only_tflops: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NumericalErrorStats {
    pub max_abs: f64,
    pub rel_l2: f64,
    pub max_elemwise_ratio: f64,
    pub all_finite: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteDiffResult {
    pub num_probes: usize,
    pub eps: f64,
    pub max_abs_diff: f64,
    pub max_rel_diff: f64,
    pub passed: bool,
}

#[derive(Clone, Debug)]
pub struct GemmRunParams {
    pub kind: GemmKind,
    pub layout: GemmLayout,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub split_k: usize,
    pub swizzle_w: usize,
    pub warmup_iters: usize,
    pub bench_iters: usize,
}

impl GemmRunParams {
    pub fn contiguous(kind: GemmKind, layout: GemmLayout, m: usize, n: usize, k: usize) -> Self {
        let lda = match layout {
            GemmLayout::NN | GemmLayout::NT => k,
            GemmLayout::TN => m,
        };
        let ldb = match layout {
            GemmLayout::NN | GemmLayout::TN => n,
            GemmLayout::NT => k,
        };
        Self {
            kind,
            layout,
            m,
            n,
            k,
            lda,
            ldb,
            ldc: n,
            split_k: 1,
            swizzle_w: 8,
            warmup_iters: 5,
            bench_iters: 20,
        }
    }

    pub fn flops(&self) -> f64 {
        2.0 * (self.m as f64) * (self.n as f64) * (self.k as f64)
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct FfiMetalDeviceInfo {
    registry_id: u64,
    thread_execution_width: u32,
    has_unified_memory: u32,
    supports_mps: u32,
    max_buffer_length: u64,
    recommended_max_working_set: u64,
    name: [c_char; 128],
    arch_name: [c_char; 128],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct FfiGemmBenchResult {
    status: i32,
    iter_count: u32,
    batched_total_gpu_ms_per_iter: f64,
    batched_wall_ms_per_iter: f64,
    prep_gpu_ms_per_iter: f64,
    gemm_only_gpu_ms_per_iter: f64,
    error_msg: [c_char; 256],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct FfiRawGemmOp {
    kind_raw: i32,
    layout_raw: i32,
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    split_k: u32,
    swizzle_w: u32,
    buf_a_ptr: *mut c_void,
    a_offset: u64,
    buf_b_ptr: *mut c_void,
    b_offset: u64,
    buf_c_ptr: *mut c_void,
    c_offset: u64,
}

#[cfg(target_os = "macos")]
type FfiCompletionFn = unsafe extern "C" fn(*mut c_void);

#[cfg(target_os = "macos")]
type CompletionPin = Box<dyn FnOnce() + Send>;

#[cfg(target_os = "macos")]
type PreparedFfiCb = (Option<FfiCompletionFn>, *mut c_void, Option<CompletionPin>);

#[cfg(target_os = "macos")]
pub type RawMetalBuf = (*mut c_void, u64);

/// Raw pre-commit metadata emitted by `bellows-metal` when trace hooks are installed.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MetalGemmTracePreCommit {
    pub is_pair: u32,
    pub kind1: i32,
    pub layout1: i32,
    pub m1: u32,
    pub n1: u32,
    pub k1: u32,
    pub split_k1: u32,
    pub kind2: i32,
    pub layout2: i32,
    pub m2: u32,
    pub n2: u32,
    pub k2: u32,
    pub split_k2: u32,
    pub cpu_pre_commit_s: f64,
}

pub type MetalGemmTracePreFn = unsafe extern "C" fn(*const MetalGemmTracePreCommit) -> u64;
pub type MetalGemmTracePostFn = unsafe extern "C" fn(u64, f64);
pub type MetalGemmTraceCompleteFn = unsafe extern "C" fn(u64, f64, f64, f64, f64, u64);

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn bellows_metal_now_secs() -> f64;

    fn bellows_metal_set_trace_hooks(
        pre_fn: Option<MetalGemmTracePreFn>,
        post_fn: Option<MetalGemmTracePostFn>,
        complete_fn: Option<MetalGemmTraceCompleteFn>,
    );
    fn bellows_metal_create(
        target_registry_id: u64,
        gemm_w64_src: *const c_char,
        llama_w64_src: *const c_char,
        out_info: *mut FfiMetalDeviceInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    fn bellows_metal_create_external(
        mtl_device_ptr: *mut c_void,
        mtl_queue_ptr: *mut c_void,
        gemm_w64_src: *const c_char,
        t5_ops_w64_src: *const c_char,
        t4_ops_w64_src: *const c_char,
        t6_optim_w64_src: *const c_char,
        out_info: *mut FfiMetalDeviceInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    fn bellows_metal_audit_pipeline(
        ctx_ptr: *mut c_void,
        fn_name: *const c_char,
        out_th_max: *mut u32,
        out_th_width: *mut u32,
    ) -> i32;

    fn bellows_metal_destroy(ctx_ptr: *mut c_void);

    fn bellows_metal_bench_gemm(
        ctx_ptr: *mut c_void,
        kind_raw: i32,
        layout_raw: i32,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        split_k: u32,
        swizzle_w: u32,
        warmup_iters: u32,
        bench_iters: u32,
        host_a: *const f32,
        a_len: usize,
        host_b: *const f32,
        b_len: usize,
        host_c_out: *mut f32,
        c_len: usize,
        out_iter_gpu_ms: *mut f64,
        out_res: *mut FfiGemmBenchResult,
    );

    fn bellows_metal_exec_gemm_raw(
        ctx_ptr: *mut c_void,
        kind_raw: i32,
        layout_raw: i32,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        split_k: u32,
        swizzle_w: u32,
        buf_a_ptr: *mut c_void,
        a_offset: u64,
        buf_b_ptr: *mut c_void,
        b_offset: u64,
        buf_c_ptr: *mut c_void,
        c_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_gemm_pair_raw(
        ctx_ptr: *mut c_void,
        op1: *const FfiRawGemmOp,
        op2: *const FfiRawGemmOp,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_gemm_pair_with_bias_raw(
        ctx_ptr: *mut c_void,
        op1: *const FfiRawGemmOp,
        op2: *const FfiRawGemmOp,
        bias_m: u32,
        bias_n: u32,
        buf_g_ptr: *mut c_void,
        g_offset: u64,
        buf_db_ptr: *mut c_void,
        db_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_bias_grad_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        n: u32,
        buf_g_ptr: *mut c_void,
        g_offset: u64,
        buf_db_ptr: *mut c_void,
        db_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_causal_attn_fwd_raw(
        ctx_ptr: *mut c_void,
        b: u32,
        t: u32,
        h: u32,
        dh: u32,
        scale: f32,
        buf_q_ptr: *mut c_void,
        q_offset: u64,
        buf_k_ptr: *mut c_void,
        k_offset: u64,
        buf_v_ptr: *mut c_void,
        v_offset: u64,
        buf_o_ptr: *mut c_void,
        o_offset: u64,
        buf_lse_ptr: *mut c_void,
        lse_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_causal_attn_bwd_raw(
        ctx_ptr: *mut c_void,
        b: u32,
        t: u32,
        h: u32,
        dh: u32,
        scale: f32,
        buf_q_ptr: *mut c_void,
        q_offset: u64,
        buf_k_ptr: *mut c_void,
        k_offset: u64,
        buf_v_ptr: *mut c_void,
        v_offset: u64,
        buf_o_ptr: *mut c_void,
        o_offset: u64,
        buf_do_ptr: *mut c_void,
        do_offset: u64,
        buf_lse_ptr: *mut c_void,
        lse_offset: u64,
        buf_dq_ptr: *mut c_void,
        dq_offset: u64,
        buf_dk_ptr: *mut c_void,
        dk_offset: u64,
        buf_dv_ptr: *mut c_void,
        dv_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_embedding_bwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        v: u32,
        d: u32,
        is_i64: i32,
        buf_idx_ptr: *mut c_void,
        idx_offset: u64,
        buf_g_ptr: *mut c_void,
        g_offset: u64,
        buf_dw_ptr: *mut c_void,
        dw_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_layernorm_fwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        d: u32,
        eps: f32,
        out_f16: i32,
        has_beta: i32,
        buf_x_ptr: *mut c_void,
        x_offset: u64,
        buf_g_ptr: *mut c_void,
        g_offset: u64,
        buf_b_ptr: *mut c_void,
        b_offset: u64,
        buf_y_ptr: *mut c_void,
        y_offset: u64,
        buf_mean_ptr: *mut c_void,
        mean_offset: u64,
        buf_rstd_ptr: *mut c_void,
        rstd_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_layernorm_bwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        d: u32,
        eps: f32,
        dy_f16: i32,
        buf_x_ptr: *mut c_void,
        x_offset: u64,
        buf_dy_ptr: *mut c_void,
        dy_offset: u64,
        buf_g_ptr: *mut c_void,
        g_offset: u64,
        buf_mean_ptr: *mut c_void,
        mean_offset: u64,
        buf_rstd_ptr: *mut c_void,
        rstd_offset: u64,
        buf_dx_ptr: *mut c_void,
        dx_offset: u64,
        buf_dg_ptr: *mut c_void,
        dg_offset: u64,
        buf_db_ptr: *mut c_void,
        db_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_gelu_fwd_raw(
        ctx_ptr: *mut c_void,
        count: u32,
        is_f16: i32,
        buf_x_ptr: *mut c_void,
        x_offset: u64,
        buf_y_ptr: *mut c_void,
        y_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_gelu_bwd_raw(
        ctx_ptr: *mut c_void,
        count: u32,
        is_f16: i32,
        buf_x_ptr: *mut c_void,
        x_offset: u64,
        buf_dy_ptr: *mut c_void,
        dy_offset: u64,
        buf_dx_ptr: *mut c_void,
        dx_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_causal_attn_fwd_f16_raw(
        ctx_ptr: *mut c_void,
        b: u32,
        t: u32,
        h: u32,
        dh: u32,
        scale: f32,
        buf_q_ptr: *mut c_void,
        q_offset: u64,
        buf_k_ptr: *mut c_void,
        k_offset: u64,
        buf_v_ptr: *mut c_void,
        v_offset: u64,
        buf_o_ptr: *mut c_void,
        o_offset: u64,
        buf_lse_ptr: *mut c_void,
        lse_offset: u64,
        buf_o_f32_ptr: *mut c_void,
        o_f32_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_causal_attn_bwd_f16_raw(
        ctx_ptr: *mut c_void,
        b: u32,
        t: u32,
        h: u32,
        dh: u32,
        scale: f32,
        o_is_f32: i32,
        buf_q_ptr: *mut c_void,
        q_offset: u64,
        buf_k_ptr: *mut c_void,
        k_offset: u64,
        buf_v_ptr: *mut c_void,
        v_offset: u64,
        buf_o_ptr: *mut c_void,
        o_offset: u64,
        buf_do_ptr: *mut c_void,
        do_offset: u64,
        buf_lse_ptr: *mut c_void,
        lse_offset: u64,
        buf_dq_ptr: *mut c_void,
        dq_offset: u64,
        buf_dk_ptr: *mut c_void,
        dk_offset: u64,
        buf_dv_ptr: *mut c_void,
        dv_offset: u64,
        buf_dbq_f32_ptr: *mut c_void,
        dbq_offset: u64,
        buf_dbk_f32_ptr: *mut c_void,
        dbk_offset: u64,
        buf_dbv_f32_ptr: *mut c_void,
        dbv_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_amp_linear_fwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        d_in: u32,
        d_out: u32,
        x_is_f16: i32,
        out_is_f16: i32,
        has_bias: i32,
        store_w_transposed: i32,
        buf_x_ptr: *mut c_void,
        x_offset: u64,
        buf_w_f32_ptr: *mut c_void,
        w_f32_offset: u64,
        buf_bias_f32_ptr: *mut c_void,
        bias_offset: u64,
        buf_w_f16_out_ptr: *mut c_void,
        w_f16_offset: u64,
        buf_y_out_ptr: *mut c_void,
        y_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_amp_linear_bwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        d_in: u32,
        d_out: u32,
        x_is_f16: i32,
        g_is_f16: i32,
        dx_is_f16: i32,
        w_is_transposed: i32,
        buf_x_ptr: *mut c_void,
        x_offset: u64,
        buf_w_f16_ptr: *mut c_void,
        w_f16_offset: u64,
        buf_g_ptr: *mut c_void,
        g_offset: u64,
        buf_dx_ptr: *mut c_void,
        dx_offset: u64,
        buf_dw_f32_ptr: *mut c_void,
        dw_offset: u64,
        buf_db_f32_ptr: *mut c_void,
        db_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_amp_qkv_fwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        d: u32,
        has_bias: i32,
        buf_x_f16_ptr: *mut c_void,
        x_offset: u64,
        buf_wq_f32_ptr: *mut c_void,
        wq_offset: u64,
        buf_wk_f32_ptr: *mut c_void,
        wk_offset: u64,
        buf_wv_f32_ptr: *mut c_void,
        wv_offset: u64,
        buf_bq_f32_ptr: *mut c_void,
        bq_offset: u64,
        buf_bk_f32_ptr: *mut c_void,
        bk_offset: u64,
        buf_bv_f32_ptr: *mut c_void,
        bv_offset: u64,
        buf_wqkv_t_f16_ptr: *mut c_void,
        wqkv_offset: u64,
        buf_q_f16_ptr: *mut c_void,
        q_offset: u64,
        buf_k_f16_ptr: *mut c_void,
        k_offset: u64,
        buf_v_f16_ptr: *mut c_void,
        v_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_amp_qkv_bwd_raw(
        ctx_ptr: *mut c_void,
        m: u32,
        d: u32,
        buf_x_f16_ptr: *mut c_void,
        x_offset: u64,
        buf_wqkv_t_f16_ptr: *mut c_void,
        wqkv_offset: u64,
        buf_dq_f16_ptr: *mut c_void,
        dq_offset: u64,
        buf_dk_f16_ptr: *mut c_void,
        dk_offset: u64,
        buf_dv_f16_ptr: *mut c_void,
        dv_offset: u64,
        buf_dx_f16_ptr: *mut c_void,
        dx_offset: u64,
        buf_dwq_f32_ptr: *mut c_void,
        dwq_offset: u64,
        buf_dwk_f32_ptr: *mut c_void,
        dwk_offset: u64,
        buf_dwv_f32_ptr: *mut c_void,
        dwv_offset: u64,
        buf_dbq_f32_ptr: *mut c_void,
        dbq_offset: u64,
        buf_dbk_f32_ptr: *mut c_void,
        dbk_offset: u64,
        buf_dbv_f32_ptr: *mut c_void,
        dbv_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_global_sq_norm_raw(
        ctx_ptr: *mut c_void,
        ops: *const RawSqNormOp,
        num_ops: usize,
        inv_scale: f32,
        buf_out_ptr: *mut c_void,
        out_offset: u64,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_adamw_multi_raw(
        ctx_ptr: *mut c_void,
        ops: *const RawAdamWOp,
        num_ops: usize,
        hyper: *const RawAdamWHyper,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_exec_grad_accum_multi_raw(
        ctx_ptr: *mut c_void,
        ops: *const RawGradAccumOp,
        num_ops: usize,
        wait_until_completed: i32,
        on_complete: Option<FfiCompletionFn>,
        on_complete_ctx: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_wait_last_cb(
        ctx_ptr: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn bellows_metal_async_error_count(ctx_ptr: *mut c_void) -> u64;

    fn bellows_metal_buffer_range_is_init(buf_ptr: *mut c_void, offset: u64, len: u64) -> i32;

    fn bellows_metal_buffer_mark_range_init(buf_ptr: *mut c_void, offset: u64, len: u64);
}

/// Monotonic host clock in seconds matching Metal's `GPUStartTime`/`GPUEndTime`.
#[cfg(target_os = "macos")]
pub fn metal_now_secs() -> f64 {
    unsafe { bellows_metal_now_secs() }
}

#[cfg(not(target_os = "macos"))]
pub fn metal_now_secs() -> f64 {
    0.0
}

/// Install or clear opt-in Metal GEMM command-buffer trace callbacks (zero overhead when cleared).
#[cfg(target_os = "macos")]
pub fn set_metal_gemm_trace_hooks(
    hooks: Option<(
        MetalGemmTracePreFn,
        MetalGemmTracePostFn,
        MetalGemmTraceCompleteFn,
    )>,
) {
    match hooks {
        Some((pre, post, comp)) => unsafe {
            bellows_metal_set_trace_hooks(Some(pre), Some(post), Some(comp))
        },
        None => unsafe { bellows_metal_set_trace_hooks(None, None, None) },
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_metal_gemm_trace_hooks(
    _hooks: Option<(
        MetalGemmTracePreFn,
        MetalGemmTracePostFn,
        MetalGemmTraceCompleteFn,
    )>,
) {
}

#[cfg(target_os = "macos")]
fn c_char_buf_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub struct MetalGemmContext {
    #[cfg(target_os = "macos")]
    ptr: *mut c_void,
    info: MetalDeviceInfo,
}

impl MetalGemmContext {
    #[cfg(target_os = "macos")]
    pub fn new(target_registry_id: u64) -> Result<Self, String> {
        let mut raw_info = FfiMetalDeviceInfo {
            registry_id: 0,
            thread_execution_width: 0,
            has_unified_memory: 0,
            supports_mps: 0,
            max_buffer_length: 0,
            recommended_max_working_set: 0,
            name: [0; 128],
            arch_name: [0; 128],
        };
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe {
            bellows_metal_create(
                target_registry_id,
                GEMM_W64_MSL.as_ptr() as *const c_char,
                LLAMA_W64_MSL.as_ptr() as *const c_char,
                &mut raw_info,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ptr.is_null() {
            return Err(c_char_buf_to_string(&err_buf));
        }
        let info = MetalDeviceInfo {
            registry_id_dec: raw_info.registry_id,
            registry_id_hex: format!("0x{:016x}", raw_info.registry_id),
            name: c_char_buf_to_string(&raw_info.name),
            arch_name: c_char_buf_to_string(&raw_info.arch_name),
            thread_execution_width: raw_info.thread_execution_width,
            has_unified_memory: raw_info.has_unified_memory != 0,
            supports_mps: raw_info.supports_mps != 0,
            max_buffer_length: raw_info.max_buffer_length,
            recommended_max_working_set: raw_info.recommended_max_working_set,
        };
        Ok(Self { ptr, info })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn new(_target_registry_id: u64) -> Result<Self, String> {
        Err("bellows-metal requires macOS".into())
    }

    pub fn info(&self) -> &MetalDeviceInfo {
        &self.info
    }

    #[cfg(target_os = "macos")]
    pub fn bench_gemm(
        &self,
        params: &GemmRunParams,
        host_a: &[f32],
        host_b: &[f32],
    ) -> Result<(Vec<f32>, GemmTimingResult), String> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Err(format!(
                "GEMM dimensions must be > 0 (got M={}, N={}, K={})",
                params.m, params.n, params.k
            ));
        }
        if params.bench_iters == 0 {
            return Err("bench_iters must be >= 1".into());
        }
        let min_lda = match params.layout {
            GemmLayout::NN | GemmLayout::NT => params.k,
            GemmLayout::TN => params.m,
        };
        let min_ldb = match params.layout {
            GemmLayout::NN | GemmLayout::TN => params.n,
            GemmLayout::NT => params.k,
        };
        if params.lda < min_lda || params.ldb < min_ldb || params.ldc < params.n {
            return Err(format!(
                "invalid strides: lda={} (min {}), ldb={} (min {}), ldc={} (min {})",
                params.lda, min_lda, params.ldb, min_ldb, params.ldc, params.n
            ));
        }
        let expected_a = match params.layout {
            GemmLayout::NN | GemmLayout::NT => params.m * params.lda,
            GemmLayout::TN => params.k * params.lda,
        };
        let expected_b = match params.layout {
            GemmLayout::NN | GemmLayout::TN => params.k * params.ldb,
            GemmLayout::NT => params.n * params.ldb,
        };
        let expected_c = params.m * params.ldc;
        if host_a.len() < expected_a {
            return Err(format!(
                "host_a too short: {} < {}",
                host_a.len(),
                expected_a
            ));
        }
        if host_b.len() < expected_b {
            return Err(format!(
                "host_b too short: {} < {}",
                host_b.len(),
                expected_b
            ));
        }
        let mut host_c = vec![0.0_f32; expected_c];
        let mut iter_ms = vec![0.0_f64; params.bench_iters.max(1)];
        let mut raw_res = FfiGemmBenchResult {
            status: 0,
            iter_count: 0,
            batched_total_gpu_ms_per_iter: 0.0,
            batched_wall_ms_per_iter: 0.0,
            prep_gpu_ms_per_iter: 0.0,
            gemm_only_gpu_ms_per_iter: 0.0,
            error_msg: [0; 256],
        };

        unsafe {
            bellows_metal_bench_gemm(
                self.ptr,
                params.kind as i32,
                params.layout as i32,
                params.m as u32,
                params.n as u32,
                params.k as u32,
                params.lda as u32,
                params.ldb as u32,
                params.ldc as u32,
                params.split_k as u32,
                params.swizzle_w as u32,
                params.warmup_iters as u32,
                params.bench_iters as u32,
                host_a.as_ptr(),
                expected_a,
                host_b.as_ptr(),
                expected_b,
                host_c.as_mut_ptr(),
                expected_c,
                iter_ms.as_mut_ptr(),
                &mut raw_res,
            );
        }

        if raw_res.status != 0 {
            return Err(c_char_buf_to_string(&raw_res.error_msg));
        }

        iter_ms.truncate(raw_res.iter_count as usize);
        let summary = summarize_f64(&iter_ms).ok_or("no benchmark iterations recorded")?;
        let flops = params.flops();
        let effective_tflops = if raw_res.batched_total_gpu_ms_per_iter > 0.0 {
            flops / (raw_res.batched_total_gpu_ms_per_iter * 1e9)
        } else {
            0.0
        };
        let gemm_only_tflops = if raw_res.gemm_only_gpu_ms_per_iter > 0.0 {
            flops / (raw_res.gemm_only_gpu_ms_per_iter * 1e9)
        } else {
            0.0
        };

        Ok((
            host_c,
            GemmTimingResult {
                iter_gpu_ms: summary,
                batched_total_gpu_ms: raw_res.batched_total_gpu_ms_per_iter,
                batched_wall_ms: raw_res.batched_wall_ms_per_iter,
                prep_gpu_ms: raw_res.prep_gpu_ms_per_iter,
                gemm_only_gpu_ms: raw_res.gemm_only_gpu_ms_per_iter,
                effective_tflops,
                gemm_only_tflops,
            },
        ))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn bench_gemm(
        &self,
        _params: &GemmRunParams,
        _host_a: &[f32],
        _host_b: &[f32],
    ) -> Result<(Vec<f32>, GemmTimingResult), String> {
        Err("bellows-metal requires macOS".into())
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalGemmContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { bellows_metal_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Parameters for executing a strict-FP32 GEMM directly on caller-owned `id<MTLBuffer>` handles.
#[derive(Clone, Copy, Debug)]
pub struct RawGemmParams {
    pub kind: GemmKind,
    pub layout: GemmLayout,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub split_k: usize,
    pub swizzle_w: usize,
    pub a_offset: u64,
    pub b_offset: u64,
    pub c_offset: u64,
}

impl RawGemmParams {
    #[allow(clippy::too_many_arguments)]
    pub fn contiguous(
        kind: GemmKind,
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        a_offset: u64,
        b_offset: u64,
        c_offset: u64,
        split_k: usize,
    ) -> Self {
        let lda = match layout {
            GemmLayout::NN | GemmLayout::NT => k,
            GemmLayout::TN => m,
        };
        let ldb = match layout {
            GemmLayout::NN | GemmLayout::TN => n,
            GemmLayout::NT => k,
        };
        Self {
            kind,
            layout,
            m,
            n,
            k,
            lda,
            ldb,
            ldc: n,
            split_k: split_k.max(1),
            swizzle_w: 8,
            a_offset,
            b_offset,
            c_offset,
        }
    }
}

/// T2-qualified strict-FP32 dispatch rule for weight-gradient GEMMs (`TN`: `dW[M, N] = X[K, M]^T * G[K, N]`).
///
/// - When `allow_splitk` is true and offsets are 16-byte aligned, small-output tall-K `dW`
///   (`K >= 1024`, `32 <= M <= 512`, `32 <= N <= 512`, `M * N <= 512 * 256`) routes to
///   hand-tuned `w64_f32` Split-K kernels.
/// - When `M < N && N >= 1024` (e.g., `fc1_dw` `512 x 2048 x 8192`), routes to `MpsF32SwapT`
///   to avoid Apple MPS's `M < N` `TN` slowdown (`2.42x` speedup on Vega II).
/// - Otherwise routes to direct `MpsF32`.
pub fn select_dw_gemm_strategy(
    m: usize,
    n: usize,
    k: usize,
    allow_splitk: bool,
    offsets_aligned_16: bool,
) -> (GemmKind, usize) {
    if allow_splitk
        && offsets_aligned_16
        && k >= 1024
        && (32..=512).contains(&m)
        && (32..=512).contains(&n)
        && (m as u64).saturating_mul(n as u64) <= 512 * 256
    {
        if k >= 4096 {
            if m >= 256 {
                return (GemmKind::W64F32_128x64, 16);
            }
            return (GemmKind::W64F32_64x64, 8);
        }
        return (GemmKind::W64F32_64x64, 8);
    }
    if m < n && n >= 1024 {
        (GemmKind::MpsF32SwapT, 1)
    } else {
        (GemmKind::MpsF32, 1)
    }
}

#[cfg(target_os = "macos")]
fn try_u32_dim(name: &str, value: usize) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("GEMM parameter {name}={value} exceeds u32::MAX"))
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn drop_boxed_pin(ptr: *mut c_void) {
    if !ptr.is_null() {
        let boxed: Box<Box<dyn FnOnce() + Send>> = unsafe { Box::from_raw(ptr.cast()) };
        (boxed)();
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawSqNormOp {
    pub count: u32,
    pub buf_g_ptr: *mut c_void,
    pub g_offset: u64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawAdamWOp {
    pub count: u32,
    pub first_step: u32,
    pub wd_factor: f32,
    pub buf_w_in_ptr: *mut c_void,
    pub w_in_offset: u64,
    pub buf_g_in_ptr: *mut c_void,
    pub g_in_offset: u64,
    pub buf_m1_in_ptr: *mut c_void,
    pub m1_in_offset: u64,
    pub buf_m2_in_ptr: *mut c_void,
    pub m2_in_offset: u64,
    pub buf_w_out_ptr: *mut c_void,
    pub w_out_offset: u64,
    pub buf_m1_out_ptr: *mut c_void,
    pub m1_out_offset: u64,
    pub buf_m2_out_ptr: *mut c_void,
    pub m2_out_offset: u64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawAdamWHyper {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub one_minus_beta1: f32,
    pub one_minus_beta2: f32,
    pub inv_bias_corr1: f32,
    pub inv_bias_corr2: f32,
    pub eps: f32,
    pub grad_scale: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawGradAccumOp {
    pub count: u32,
    pub buf_a_ptr: *mut c_void,
    pub a_offset: u64,
    pub buf_b_ptr: *mut c_void,
    pub b_offset: u64,
    pub buf_out_ptr: *mut c_void,
    pub out_offset: u64,
}

/// Zero-copy Metal GEMM context bound to an externally owned `id<MTLDevice>` and `id<MTLCommandQueue>`
/// (such as `wgpu`'s Metal queue obtained via `wgpu_hal::api::Metal`).
///
/// Serialized externally via `Mutex`; `Send` because the underlying Objective-C state
/// retains its Metal objects and is only accessed under exclusive mutable reference.
pub struct MetalExternalContext {
    #[cfg(target_os = "macos")]
    ptr: *mut c_void,
    info: MetalDeviceInfo,
}

#[cfg(target_os = "macos")]
unsafe impl Send for MetalExternalContext {}

impl MetalExternalContext {
    /// Create a strict-FP32 Metal execution context attached to raw Objective-C `id<MTLDevice>`
    /// and `id<MTLCommandQueue>` pointers (passing null for `mtl_queue_ptr` creates a private queue).
    ///
    /// # Safety
    ///
    /// `mtl_device_ptr` must be a valid non-null Objective-C `id<MTLDevice>` pointer, and
    /// `mtl_queue_ptr` must either be null or a valid `id<MTLCommandQueue>` created from that device.
    #[cfg(target_os = "macos")]
    pub unsafe fn from_raw_device_and_queue(
        mtl_device_ptr: *mut c_void,
        mtl_queue_ptr: *mut c_void,
    ) -> Result<Self, String> {
        let mut raw_info = FfiMetalDeviceInfo {
            registry_id: 0,
            thread_execution_width: 0,
            has_unified_memory: 0,
            supports_mps: 0,
            max_buffer_length: 0,
            recommended_max_working_set: 0,
            name: [0; 128],
            arch_name: [0; 128],
        };
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe {
            bellows_metal_create_external(
                mtl_device_ptr,
                mtl_queue_ptr,
                GEMM_W64_MSL.as_ptr() as *const c_char,
                T5_OPS_W64_MSL.as_ptr() as *const c_char,
                T4_OPS_W64_MSL.as_ptr() as *const c_char,
                T6_OPTIM_W64_MSL.as_ptr() as *const c_char,
                &mut raw_info,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ptr.is_null() {
            return Err(c_char_buf_to_string(&err_buf));
        }
        let info = MetalDeviceInfo {
            registry_id_dec: raw_info.registry_id,
            registry_id_hex: format!("0x{:016x}", raw_info.registry_id),
            name: c_char_buf_to_string(&raw_info.name),
            arch_name: c_char_buf_to_string(&raw_info.arch_name),
            thread_execution_width: raw_info.thread_execution_width,
            has_unified_memory: raw_info.has_unified_memory != 0,
            supports_mps: raw_info.supports_mps != 0,
            max_buffer_length: raw_info.max_buffer_length,
            recommended_max_working_set: raw_info.recommended_max_working_set,
        };
        Ok(Self { ptr, info })
    }

    pub fn info(&self) -> &MetalDeviceInfo {
        &self.info
    }

    /// Encode and commit a strict-FP32 GEMM directly onto raw `id<MTLBuffer>` handles.
    ///
    /// When `wait_until_completed` is `false` and `on_complete` is `Some(f)`, `f` is invoked from
    /// Metal's command-buffer completion handler (ideal for keeping upstream buffer pins alive
    /// without stalling the CPU). If this call returns `Err`, `on_complete` is dropped immediately
    /// without running on Metal.
    ///
    /// # Safety
    ///
    /// `buf_a_ptr`, `buf_b_ptr`, and `buf_c_ptr` must be valid `id<MTLBuffer>` pointers on the
    /// same Metal device, and the caller must ensure prior writes to A/B are ordered before this
    /// command buffer on the shared queue.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_gemm_raw(
        &mut self,
        params: &RawGemmParams,
        buf_a_ptr: *mut c_void,
        buf_b_ptr: *mut c_void,
        buf_c_ptr: *mut c_void,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let m = try_u32_dim("m", params.m)?;
        let n = try_u32_dim("n", params.n)?;
        let k = try_u32_dim("k", params.k)?;
        let lda = try_u32_dim("lda", params.lda)?;
        let ldb = try_u32_dim("ldb", params.ldb)?;
        let ldc = try_u32_dim("ldc", params.ldc)?;
        let split_k = try_u32_dim("split_k", params.split_k)?;
        let swizzle_w = try_u32_dim("swizzle_w", params.swizzle_w)?;

        let mut err_buf = [0 as c_char; 512];

        // If waiting synchronously, keep `on_complete` on Rust side and run after wait so
        // ownership is unambiguous even if the GPU returns a command-buffer error.
        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<Box<dyn FnOnce() + Send>> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_gemm_raw(
                self.ptr,
                params.kind as i32,
                params.layout as i32,
                m,
                n,
                k,
                lda,
                ldb,
                ldc,
                split_k,
                swizzle_w,
                buf_a_ptr,
                params.a_offset,
                buf_b_ptr,
                params.b_offset,
                buf_c_ptr,
                params.c_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if status != 0 {
            if !ffi_ctx.is_null() {
                // Command buffer was not committed; reclaim the callback cleanly without executing.
                let _reclaimed: Box<Box<dyn FnOnce() + Send>> =
                    unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }

        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    /// Encode and commit two strict-FP32 GEMMs (e.g., backward `dX` + `dW`) into a single
    /// `MTLCommandBuffer` on the shared queue with one completion pin.
    ///
    /// # Safety
    ///
    /// All six `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_gemm_pair_raw(
        &mut self,
        params1: &RawGemmParams,
        buf_a1: *mut c_void,
        buf_b1: *mut c_void,
        buf_c1: *mut c_void,
        params2: &RawGemmParams,
        buf_a2: *mut c_void,
        buf_b2: *mut c_void,
        buf_c2: *mut c_void,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let op1 = FfiRawGemmOp {
            kind_raw: params1.kind as i32,
            layout_raw: params1.layout as i32,
            m: try_u32_dim("op1.m", params1.m)?,
            n: try_u32_dim("op1.n", params1.n)?,
            k: try_u32_dim("op1.k", params1.k)?,
            lda: try_u32_dim("op1.lda", params1.lda)?,
            ldb: try_u32_dim("op1.ldb", params1.ldb)?,
            ldc: try_u32_dim("op1.ldc", params1.ldc)?,
            split_k: try_u32_dim("op1.split_k", params1.split_k)?,
            swizzle_w: try_u32_dim("op1.swizzle_w", params1.swizzle_w)?,
            buf_a_ptr: buf_a1,
            a_offset: params1.a_offset,
            buf_b_ptr: buf_b1,
            b_offset: params1.b_offset,
            buf_c_ptr: buf_c1,
            c_offset: params1.c_offset,
        };
        let op2 = FfiRawGemmOp {
            kind_raw: params2.kind as i32,
            layout_raw: params2.layout as i32,
            m: try_u32_dim("op2.m", params2.m)?,
            n: try_u32_dim("op2.n", params2.n)?,
            k: try_u32_dim("op2.k", params2.k)?,
            lda: try_u32_dim("op2.lda", params2.lda)?,
            ldb: try_u32_dim("op2.ldb", params2.ldb)?,
            ldc: try_u32_dim("op2.ldc", params2.ldc)?,
            split_k: try_u32_dim("op2.split_k", params2.split_k)?,
            swizzle_w: try_u32_dim("op2.swizzle_w", params2.swizzle_w)?,
            buf_a_ptr: buf_a2,
            a_offset: params2.a_offset,
            buf_b_ptr: buf_b2,
            b_offset: params2.b_offset,
            buf_c_ptr: buf_c2,
            c_offset: params2.c_offset,
        };

        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionCb> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_gemm_pair_raw(
                self.ptr,
                &op1,
                &op2,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }

        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    /// Inspect `maxTotalThreadsPerThreadgroup` (`th_max`) and `threadExecutionWidth` (`th_width`)
    /// for a compiled compute pipeline on this device.
    #[cfg(target_os = "macos")]
    pub fn audit_pipeline(&self, fn_name: &str) -> Result<(u32, u32), String> {
        let cname = std::ffi::CString::new(fn_name)
            .map_err(|_| format!("invalid pipeline name: {fn_name}"))?;
        let mut th_max = 0u32;
        let mut th_width = 0u32;
        let rc = unsafe {
            bellows_metal_audit_pipeline(self.ptr, cname.as_ptr(), &mut th_max, &mut th_width)
        };
        if rc != 0 {
            return Err(format!("pipeline `{fn_name}` not found (rc={rc})"));
        }
        Ok((th_max, th_width))
    }

    /// Audit all 20 T5c compute pipelines for `(name, th_max, th_width)`.
    #[cfg(target_os = "macos")]
    pub fn audit_t5_pipelines(&self) -> Result<Vec<(String, u32, u32)>, String> {
        const NAMES: &[&str] = &[
            "causal_attn_fwd_d16_w64_f32",
            "causal_attn_fwd_d32_w64_f32",
            "causal_attn_fwd_d64_w64_f32",
            "causal_attn_bwd_prep_d16_w64_f32",
            "causal_attn_bwd_prep_d32_w64_f32",
            "causal_attn_bwd_prep_d64_w64_f32",
            "causal_attn_bwd_dkv_d16_w64_f32",
            "causal_attn_bwd_dkv_d32_w64_f32",
            "causal_attn_bwd_dkv_d64_w64_f32",
            "causal_attn_bwd_dq_d16_w64_f32",
            "causal_attn_bwd_dq_d32_w64_f32",
            "causal_attn_bwd_dq_d64_w64_f32",
            "bias_grad_partial_f4_w64_f32",
            "bias_grad_finalize_f4_w64_f32",
            "bias_grad_partial_w64_f32",
            "bias_grad_finalize_w64_f32",
            "embedding_bwd_i32_f4_w64_f32",
            "embedding_bwd_i64_f4_w64_f32",
            "embedding_bwd_i32_w64_f32",
            "embedding_bwd_i64_w64_f32",
        ];
        let mut out = Vec::with_capacity(NAMES.len());
        for &name in NAMES {
            let (th_max, th_width) = self.audit_pipeline(name)?;
            out.push((name.to_string(), th_max, th_width));
        }
        Ok(out)
    }

    /// Audit all 43 T4 compute pipelines for `(name, th_max, th_width)`.
    #[cfg(target_os = "macos")]
    pub fn audit_t4_pipelines(&self) -> Result<Vec<(String, u32, u32)>, String> {
        const NAMES: &[&str] = &[
            "t4_cast_f32_to_f16_w64",
            "t4_cast_f16_to_f32_w64",
            "t4_cast_transpose_f32_to_f16_w64",
            "t4_transpose_f16_to_f32_w64",
            "t4_splitk_reduce_f16_to_f32_w64",
            "t4_splitk_reduce_transpose_f16_to_f32_w64",
            "t4_add_bias_f16_inplace_w64",
            "t4_cast_bias_f16_to_f32_w64",
            "t4_pack_qkv_weights_t_w64",
            "t4_split_qkv_bias_f16_w64",
            "t4_concat_dqkv_f16_w64",
            "t4_bias_grad_partial_f16_f4_w64",
            "t4_bias_grad_partial_f16_w64",
            "t4_causal_attn_fwd_d16_w64_f16",
            "t4_causal_attn_fwd_d32_w64_f16",
            "t4_causal_attn_fwd_d64_w64_f16",
            "t4_causal_attn_bwd_prep_d16_w64_f16",
            "t4_causal_attn_bwd_prep_d32_w64_f16",
            "t4_causal_attn_bwd_prep_d64_w64_f16",
            "t4_causal_attn_bwd_dkv_d16_w64_f16",
            "t4_causal_attn_bwd_dkv_d32_w64_f16",
            "t4_causal_attn_bwd_dkv_d64_w64_f16",
            "t4_causal_attn_bwd_dq_d16_w64_f16",
            "t4_causal_attn_bwd_dq_d32_w64_f16",
            "t4_causal_attn_bwd_dq_d64_w64_f16",
            "t4_ln_fwd_f32_f4_w64",
            "t4_ln_fwd_f32_w64",
            "t4_ln_fwd_f16_f4_w64",
            "t4_ln_fwd_f16_w64",
            "t4_ln_bwd_dx_f32_f4_w64",
            "t4_ln_bwd_dx_f32_w64",
            "t4_ln_bwd_dx_f16_f4_w64",
            "t4_ln_bwd_dx_f16_w64",
            "t4_ln_bwd_gb_part_f32_f4_w64",
            "t4_ln_bwd_gb_part_f32_w64",
            "t4_ln_bwd_gb_part_f16_f4_w64",
            "t4_ln_bwd_gb_part_f16_w64",
            "t4_ln_bwd_gb_fin_f4_w64",
            "t4_ln_bwd_gb_fin_w64",
            "t4_gelu_fwd_f32_w64",
            "t4_gelu_fwd_f16_w64",
            "t4_gelu_bwd_f32_w64",
            "t4_gelu_bwd_f16_w64",
        ];
        let mut out = Vec::with_capacity(NAMES.len());
        for &name in NAMES {
            let (th_max, th_width) = self.audit_pipeline(name)?;
            out.push((name.to_string(), th_max, th_width));
        }
        Ok(out)
    }

    /// Encode `dX`, `dW`, and deterministic 2-stage column-sum bias gradient `dB` in ONE
    /// `MTLCommandBuffer` on the shared queue.
    ///
    /// # Safety
    ///
    /// All raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_gemm_pair_with_bias_raw(
        &mut self,
        params1: &RawGemmParams,
        buf_a1: *mut c_void,
        buf_b1: *mut c_void,
        buf_c1: *mut c_void,
        params2: &RawGemmParams,
        buf_a2: *mut c_void,
        buf_b2: *mut c_void,
        buf_c2: *mut c_void,
        bias_m: usize,
        bias_n: usize,
        buf_g: *mut c_void,
        g_offset: u64,
        buf_db: *mut c_void,
        db_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let op1 = FfiRawGemmOp {
            kind_raw: params1.kind as i32,
            layout_raw: params1.layout as i32,
            m: try_u32_dim("op1.m", params1.m)?,
            n: try_u32_dim("op1.n", params1.n)?,
            k: try_u32_dim("op1.k", params1.k)?,
            lda: try_u32_dim("op1.lda", params1.lda)?,
            ldb: try_u32_dim("op1.ldb", params1.ldb)?,
            ldc: try_u32_dim("op1.ldc", params1.ldc)?,
            split_k: try_u32_dim("op1.split_k", params1.split_k)?,
            swizzle_w: try_u32_dim("op1.swizzle_w", params1.swizzle_w)?,
            buf_a_ptr: buf_a1,
            a_offset: params1.a_offset,
            buf_b_ptr: buf_b1,
            b_offset: params1.b_offset,
            buf_c_ptr: buf_c1,
            c_offset: params1.c_offset,
        };
        let op2 = FfiRawGemmOp {
            kind_raw: params2.kind as i32,
            layout_raw: params2.layout as i32,
            m: try_u32_dim("op2.m", params2.m)?,
            n: try_u32_dim("op2.n", params2.n)?,
            k: try_u32_dim("op2.k", params2.k)?,
            lda: try_u32_dim("op2.lda", params2.lda)?,
            ldb: try_u32_dim("op2.ldb", params2.ldb)?,
            ldc: try_u32_dim("op2.ldc", params2.ldc)?,
            split_k: try_u32_dim("op2.split_k", params2.split_k)?,
            swizzle_w: try_u32_dim("op2.swizzle_w", params2.swizzle_w)?,
            buf_a_ptr: buf_a2,
            a_offset: params2.a_offset,
            buf_b_ptr: buf_b2,
            b_offset: params2.b_offset,
            buf_c_ptr: buf_c2,
            c_offset: params2.c_offset,
        };
        let bm = try_u32_dim("bias_m", bias_m)?;
        let bn = try_u32_dim("bias_n", bias_n)?;

        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionCb> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_gemm_pair_with_bias_raw(
                self.ptr,
                &op1,
                &op2,
                bm,
                bn,
                buf_g,
                g_offset,
                buf_db,
                db_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }
        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    /// Standalone strict-FP32 deterministic column-sum bias gradient `dB[N] = sum_r G[r, c]`.
    ///
    /// # Safety
    ///
    /// `buf_g` and `buf_db` must be valid `id<MTLBuffer>` handles on the same Metal device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_bias_grad_raw(
        &mut self,
        m: usize,
        n: usize,
        buf_g: *mut c_void,
        g_offset: u64,
        buf_db: *mut c_void,
        db_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let bm = try_u32_dim("m", m)?;
        let bn = try_u32_dim("n", n)?;

        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionCb> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_bias_grad_raw(
                self.ptr,
                bm,
                bn,
                buf_g,
                g_offset,
                buf_db,
                db_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }
        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    /// Strict-FP32 wave64 fused causal self-attention forward on contiguous `[B, T, H*DH]` buffers.
    ///
    /// # Safety
    ///
    /// All raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_causal_attn_fwd_raw(
        &mut self,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        scale: f32,
        buf_q: *mut c_void,
        q_offset: u64,
        buf_k: *mut c_void,
        k_offset: u64,
        buf_v: *mut c_void,
        v_offset: u64,
        buf_o: *mut c_void,
        o_offset: u64,
        buf_lse: *mut c_void,
        lse_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let bu = try_u32_dim("b", b)?;
        let tu = try_u32_dim("t", t)?;
        let hu = try_u32_dim("h", h)?;
        let dhu = try_u32_dim("dh", dh)?;

        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionCb> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_causal_attn_fwd_raw(
                self.ptr,
                bu,
                tu,
                hu,
                dhu,
                scale,
                buf_q,
                q_offset,
                buf_k,
                k_offset,
                buf_v,
                v_offset,
                buf_o,
                o_offset,
                buf_lse,
                lse_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }
        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    /// Strict-FP32 wave64 zero-atomic deterministic causal self-attention backward in ONE CB.
    ///
    /// # Safety
    ///
    /// All raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_causal_attn_bwd_raw(
        &mut self,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        scale: f32,
        buf_q: *mut c_void,
        q_offset: u64,
        buf_k: *mut c_void,
        k_offset: u64,
        buf_v: *mut c_void,
        v_offset: u64,
        buf_o: *mut c_void,
        o_offset: u64,
        buf_do: *mut c_void,
        do_offset: u64,
        buf_lse: *mut c_void,
        lse_offset: u64,
        buf_dq: *mut c_void,
        dq_offset: u64,
        buf_dk: *mut c_void,
        dk_offset: u64,
        buf_dv: *mut c_void,
        dv_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let bu = try_u32_dim("b", b)?;
        let tu = try_u32_dim("t", t)?;
        let hu = try_u32_dim("h", h)?;
        let dhu = try_u32_dim("dh", dh)?;

        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionCb> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_causal_attn_bwd_raw(
                self.ptr,
                bu,
                tu,
                hu,
                dhu,
                scale,
                buf_q,
                q_offset,
                buf_k,
                k_offset,
                buf_v,
                v_offset,
                buf_o,
                o_offset,
                buf_do,
                do_offset,
                buf_lse,
                lse_offset,
                buf_dq,
                dq_offset,
                buf_dk,
                dk_offset,
                buf_dv,
                dv_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }
        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    /// Strict-FP32 zero-atomic wave-uniform embedding backward `dW[V, D] = sum_{idx==v} G[i, D]`.
    ///
    /// # Safety
    ///
    /// All raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_embedding_bwd_raw(
        &mut self,
        m: usize,
        v: usize,
        d: usize,
        is_i64: bool,
        buf_idx: *mut c_void,
        idx_offset: u64,
        buf_g: *mut c_void,
        g_offset: u64,
        buf_dw: *mut c_void,
        dw_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let vu = try_u32_dim("v", v)?;
        let du = try_u32_dim("d", d)?;

        type CompletionCb = Box<dyn FnOnce() + Send>;
        let (ffi_cb, ffi_ctx, sync_cb): (
            Option<FfiCompletionFn>,
            *mut c_void,
            Option<CompletionCb>,
        ) = if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionCb> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        };

        let status = unsafe {
            bellows_metal_exec_embedding_bwd_raw(
                self.ptr,
                mu,
                vu,
                du,
                i32::from(is_i64),
                buf_idx,
                idx_offset,
                buf_g,
                g_offset,
                buf_dw,
                dw_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(&err_buf));
        }
        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn finish_ffi_cb(
        status: i32,
        ffi_ctx: *mut c_void,
        sync_cb: Option<Box<dyn FnOnce() + Send>>,
        err_buf: &[c_char],
    ) -> Result<(), String> {
        type CompletionCb = Box<dyn FnOnce() + Send>;
        if status != 0 {
            if !ffi_ctx.is_null() {
                let _reclaimed: Box<CompletionCb> = unsafe { Box::from_raw(ffi_ctx.cast()) };
            }
            drop(sync_cb);
            return Err(c_char_buf_to_string(err_buf));
        }
        if let Some(cb) = sync_cb {
            cb();
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn prepare_ffi_cb(
        wait_until_completed: bool,
        on_complete: Option<CompletionPin>,
    ) -> PreparedFfiCb {
        if wait_until_completed {
            (None, std::ptr::null_mut(), on_complete)
        } else if let Some(cb) = on_complete {
            let boxed: Box<CompletionPin> = Box::new(cb);
            (
                Some(drop_boxed_pin),
                Box::into_raw(boxed).cast::<c_void>(),
                None,
            )
        } else {
            (None, std::ptr::null_mut(), None)
        }
    }

    /// Fused wave64 LayerNorm forward (FP32 input/stats/params, FP32 or FP16 output).
    ///
    /// # Safety
    ///
    /// All non-null raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_layernorm_fwd_raw(
        &mut self,
        m: usize,
        d: usize,
        eps: f32,
        out_f16: bool,
        buf_x: *mut c_void,
        x_offset: u64,
        buf_g: *mut c_void,
        g_offset: u64,
        buf_b: Option<(*mut c_void, u64)>,
        buf_y: *mut c_void,
        y_offset: u64,
        buf_mean: *mut c_void,
        mean_offset: u64,
        buf_rstd: *mut c_void,
        rstd_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let du = try_u32_dim("d", d)?;
        let (has_beta, b_ptr, b_off) = match buf_b {
            Some((p, o)) => (1, p, o),
            None => (0, std::ptr::null_mut(), 0),
        };
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_layernorm_fwd_raw(
                self.ptr,
                mu,
                du,
                eps,
                i32::from(out_f16),
                has_beta,
                buf_x,
                x_offset,
                buf_g,
                g_offset,
                b_ptr,
                b_off,
                buf_y,
                y_offset,
                buf_mean,
                mean_offset,
                buf_rstd,
                rstd_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused wave64 LayerNorm backward (FP32 or FP16 `dY`, strict FP32 `dX`/`dGamma`/`dBeta`).
    ///
    /// # Safety
    ///
    /// All non-null raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_layernorm_bwd_raw(
        &mut self,
        m: usize,
        d: usize,
        eps: f32,
        dy_f16: bool,
        buf_x: *mut c_void,
        x_offset: u64,
        buf_dy: *mut c_void,
        dy_offset: u64,
        buf_g: *mut c_void,
        g_offset: u64,
        buf_mean: *mut c_void,
        mean_offset: u64,
        buf_rstd: *mut c_void,
        rstd_offset: u64,
        buf_dx: Option<(*mut c_void, u64)>,
        buf_dg: Option<(*mut c_void, u64)>,
        buf_db: Option<(*mut c_void, u64)>,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let du = try_u32_dim("d", d)?;
        let (dx_ptr, dx_off) = buf_dx.unwrap_or((std::ptr::null_mut(), 0));
        let (dg_ptr, dg_off) = buf_dg.unwrap_or((std::ptr::null_mut(), 0));
        let (db_ptr, db_off) = buf_db.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_layernorm_bwd_raw(
                self.ptr,
                mu,
                du,
                eps,
                i32::from(dy_f16),
                buf_x,
                x_offset,
                buf_dy,
                dy_offset,
                buf_g,
                g_offset,
                buf_mean,
                mean_offset,
                buf_rstd,
                rstd_offset,
                dx_ptr,
                dx_off,
                dg_ptr,
                dg_off,
                db_ptr,
                db_off,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused wave64 GELU forward (FP32 or FP16 I/O with strict FP32 exact `erf`).
    ///
    /// # Safety
    ///
    /// `buf_x` and `buf_y` must be valid `id<MTLBuffer>` handles on the same Metal device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_gelu_fwd_raw(
        &mut self,
        count: usize,
        is_f16: bool,
        buf_x: *mut c_void,
        x_offset: u64,
        buf_y: *mut c_void,
        y_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let cnt = try_u32_dim("count", count)?;
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_gelu_fwd_raw(
                self.ptr,
                cnt,
                i32::from(is_f16),
                buf_x,
                x_offset,
                buf_y,
                y_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused wave64 GELU backward (FP32 or FP16 I/O with strict FP32 exact `erf` + Gaussian PDF).
    ///
    /// # Safety
    ///
    /// `buf_x`, `buf_dy`, and `buf_dx` must be valid `id<MTLBuffer>` handles on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_gelu_bwd_raw(
        &mut self,
        count: usize,
        is_f16: bool,
        buf_x: *mut c_void,
        x_offset: u64,
        buf_dy: *mut c_void,
        dy_offset: u64,
        buf_dx: *mut c_void,
        dx_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let cnt = try_u32_dim("count", count)?;
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_gelu_bwd_raw(
                self.ptr,
                cnt,
                i32::from(is_f16),
                buf_x,
                x_offset,
                buf_dy,
                dy_offset,
                buf_dx,
                dx_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused wave64 causal self-attention forward with FP16 Q/K/V/O and strict FP32 softmax/LSE.
    ///
    /// # Safety
    ///
    /// All raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_causal_attn_fwd_f16_raw(
        &mut self,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        scale: f32,
        buf_q: *mut c_void,
        q_offset: u64,
        buf_k: *mut c_void,
        k_offset: u64,
        buf_v: *mut c_void,
        v_offset: u64,
        buf_o: *mut c_void,
        o_offset: u64,
        buf_lse: *mut c_void,
        lse_offset: u64,
        buf_o_f32: Option<RawMetalBuf>,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let bu = try_u32_dim("b", b)?;
        let tu = try_u32_dim("t", t)?;
        let hu = try_u32_dim("h", h)?;
        let dhu = try_u32_dim("dh", dh)?;
        let (of32_p, of32_o) = buf_o_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_causal_attn_fwd_f16_raw(
                self.ptr,
                bu,
                tu,
                hu,
                dhu,
                scale,
                buf_q,
                q_offset,
                buf_k,
                k_offset,
                buf_v,
                v_offset,
                buf_o,
                o_offset,
                buf_lse,
                lse_offset,
                of32_p,
                of32_o,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused wave64 causal self-attention backward with FP16 I/O and strict FP32 internal math.
    ///
    /// # Safety
    ///
    /// All raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_causal_attn_bwd_f16_raw(
        &mut self,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        scale: f32,
        o_is_f32: bool,
        buf_q: *mut c_void,
        q_offset: u64,
        buf_k: *mut c_void,
        k_offset: u64,
        buf_v: *mut c_void,
        v_offset: u64,
        buf_o: *mut c_void,
        o_offset: u64,
        buf_do: *mut c_void,
        do_offset: u64,
        buf_lse: *mut c_void,
        lse_offset: u64,
        buf_dq: *mut c_void,
        dq_offset: u64,
        buf_dk: *mut c_void,
        dk_offset: u64,
        buf_dv: *mut c_void,
        dv_offset: u64,
        buf_dbq_f32: Option<RawMetalBuf>,
        buf_dbk_f32: Option<RawMetalBuf>,
        buf_dbv_f32: Option<RawMetalBuf>,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let bu = try_u32_dim("b", b)?;
        let tu = try_u32_dim("t", t)?;
        let hu = try_u32_dim("h", h)?;
        let dhu = try_u32_dim("dh", dh)?;
        let (dbq_p, dbq_o) = buf_dbq_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dbk_p, dbk_o) = buf_dbk_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dbv_p, dbv_o) = buf_dbv_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_causal_attn_bwd_f16_raw(
                self.ptr,
                bu,
                tu,
                hu,
                dhu,
                scale,
                i32::from(o_is_f32),
                buf_q,
                q_offset,
                buf_k,
                k_offset,
                buf_v,
                v_offset,
                buf_o,
                o_offset,
                buf_do,
                do_offset,
                buf_lse,
                lse_offset,
                buf_dq,
                dq_offset,
                buf_dk,
                dk_offset,
                buf_dv,
                dv_offset,
                dbq_p,
                dbq_o,
                dbk_p,
                dbk_o,
                dbv_p,
                dbv_o,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// AMP linear forward (`MPS_F16` with strict FP32 accumulation + optional fused FP32 bias).
    ///
    /// # Safety
    ///
    /// All non-null raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_amp_linear_fwd_raw(
        &mut self,
        m: usize,
        d_in: usize,
        d_out: usize,
        x_is_f16: bool,
        out_is_f16: bool,
        store_w_transposed: bool,
        buf_x: *mut c_void,
        x_offset: u64,
        buf_w_f32: *mut c_void,
        w_f32_offset: u64,
        buf_bias_f32: Option<(*mut c_void, u64)>,
        buf_w_f16_out: Option<(*mut c_void, u64)>,
        buf_y_out: *mut c_void,
        y_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let di = try_u32_dim("d_in", d_in)?;
        let do_ = try_u32_dim("d_out", d_out)?;
        let (has_bias, b_ptr, b_off) = match buf_bias_f32 {
            Some((p, o)) => (1, p, o),
            None => (0, std::ptr::null_mut(), 0),
        };
        let (wf16_ptr, wf16_off) = buf_w_f16_out.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_amp_linear_fwd_raw(
                self.ptr,
                mu,
                di,
                do_,
                i32::from(x_is_f16),
                i32::from(out_is_f16),
                has_bias,
                i32::from(store_w_transposed),
                buf_x,
                x_offset,
                buf_w_f32,
                w_f32_offset,
                b_ptr,
                b_off,
                wf16_ptr,
                wf16_off,
                buf_y_out,
                y_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// AMP linear backward (`dX` + Batched Split-K `MPS_F16` `dW -> FP32` + `dB -> FP32` in one CB).
    ///
    /// # Safety
    ///
    /// All non-null raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_amp_linear_bwd_raw(
        &mut self,
        m: usize,
        d_in: usize,
        d_out: usize,
        x_is_f16: bool,
        g_is_f16: bool,
        dx_is_f16: bool,
        w_is_transposed: bool,
        buf_x: Option<(*mut c_void, u64)>,
        buf_w_f16: Option<(*mut c_void, u64)>,
        buf_g: *mut c_void,
        g_offset: u64,
        buf_dx: Option<(*mut c_void, u64)>,
        buf_dw_f32: Option<(*mut c_void, u64)>,
        buf_db_f32: Option<(*mut c_void, u64)>,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let di = try_u32_dim("d_in", d_in)?;
        let do_ = try_u32_dim("d_out", d_out)?;
        let (x_ptr, x_off) = buf_x.unwrap_or((std::ptr::null_mut(), 0));
        let (w_ptr, w_off) = buf_w_f16.unwrap_or((std::ptr::null_mut(), 0));
        let (dx_ptr, dx_off) = buf_dx.unwrap_or((std::ptr::null_mut(), 0));
        let (dw_ptr, dw_off) = buf_dw_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (db_ptr, db_off) = buf_db_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_amp_linear_bwd_raw(
                self.ptr,
                mu,
                di,
                do_,
                i32::from(x_is_f16),
                i32::from(g_is_f16),
                i32::from(dx_is_f16),
                i32::from(w_is_transposed),
                x_ptr,
                x_off,
                w_ptr,
                w_off,
                buf_g,
                g_offset,
                dx_ptr,
                dx_off,
                dw_ptr,
                dw_off,
                db_ptr,
                db_off,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused AMP QKV projection forward (packs `Wq/Wk/Wv -> W_qkv_T [3D, D]`, single `NT` GEMM, splits `Q/K/V`).
    ///
    /// # Safety
    ///
    /// All non-null raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_amp_qkv_fwd_raw(
        &mut self,
        m: usize,
        d: usize,
        buf_x_f16: *mut c_void,
        x_offset: u64,
        buf_wq_f32: *mut c_void,
        wq_offset: u64,
        buf_wk_f32: *mut c_void,
        wk_offset: u64,
        buf_wv_f32: *mut c_void,
        wv_offset: u64,
        buf_biases_f32: Option<[RawMetalBuf; 3]>,
        buf_wqkv_t_f16: Option<RawMetalBuf>,
        buf_q_f16: *mut c_void,
        q_offset: u64,
        buf_k_f16: *mut c_void,
        k_offset: u64,
        buf_v_f16: *mut c_void,
        v_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let du = try_u32_dim("d", d)?;
        let (has_bias, (bq_p, bq_o), (bk_p, bk_o), (bv_p, bv_o)) = match buf_biases_f32 {
            Some([q, k, v]) => (1, q, k, v),
            None => (
                0,
                (std::ptr::null_mut(), 0),
                (std::ptr::null_mut(), 0),
                (std::ptr::null_mut(), 0),
            ),
        };
        let (wqkv_p, wqkv_o) = buf_wqkv_t_f16.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_amp_qkv_fwd_raw(
                self.ptr,
                mu,
                du,
                has_bias,
                buf_x_f16,
                x_offset,
                buf_wq_f32,
                wq_offset,
                buf_wk_f32,
                wk_offset,
                buf_wv_f32,
                wv_offset,
                bq_p,
                bq_o,
                bk_p,
                bk_o,
                bv_p,
                bv_o,
                wqkv_p,
                wqkv_o,
                buf_q_f16,
                q_offset,
                buf_k_f16,
                k_offset,
                buf_v_f16,
                v_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Fused AMP QKV projection backward (single `dX` `NN` GEMM + 3 Batched Split-K `dW -> FP32` + 3 `dB -> FP32`).
    ///
    /// # Safety
    ///
    /// All non-null raw `id<MTLBuffer>` pointers must be valid Metal buffers on the same device.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_amp_qkv_bwd_raw(
        &mut self,
        m: usize,
        d: usize,
        buf_x_f16: Option<(*mut c_void, u64)>,
        buf_wqkv_t_f16: Option<(*mut c_void, u64)>,
        buf_dq_f16: *mut c_void,
        dq_offset: u64,
        buf_dk_f16: *mut c_void,
        dk_offset: u64,
        buf_dv_f16: *mut c_void,
        dv_offset: u64,
        buf_dx_f16: Option<(*mut c_void, u64)>,
        buf_dwq_f32: Option<(*mut c_void, u64)>,
        buf_dwk_f32: Option<(*mut c_void, u64)>,
        buf_dwv_f32: Option<(*mut c_void, u64)>,
        buf_dbq_f32: Option<(*mut c_void, u64)>,
        buf_dbk_f32: Option<(*mut c_void, u64)>,
        buf_dbv_f32: Option<(*mut c_void, u64)>,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let mu = try_u32_dim("m", m)?;
        let du = try_u32_dim("d", d)?;
        let (x_p, x_o) = buf_x_f16.unwrap_or((std::ptr::null_mut(), 0));
        let (wqkv_p, wqkv_o) = buf_wqkv_t_f16.unwrap_or((std::ptr::null_mut(), 0));
        let (dx_p, dx_o) = buf_dx_f16.unwrap_or((std::ptr::null_mut(), 0));
        let (dwq_p, dwq_o) = buf_dwq_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dwk_p, dwk_o) = buf_dwk_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dwv_p, dwv_o) = buf_dwv_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dbq_p, dbq_o) = buf_dbq_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dbk_p, dbk_o) = buf_dbk_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (dbv_p, dbv_o) = buf_dbv_f32.unwrap_or((std::ptr::null_mut(), 0));
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_amp_qkv_bwd_raw(
                self.ptr,
                mu,
                du,
                x_p,
                x_o,
                wqkv_p,
                wqkv_o,
                buf_dq_f16,
                dq_offset,
                buf_dk_f16,
                dk_offset,
                buf_dv_f16,
                dv_offset,
                dx_p,
                dx_o,
                dwq_p,
                dwq_o,
                dwk_p,
                dwk_o,
                dwv_p,
                dwv_o,
                dbq_p,
                dbq_o,
                dbk_p,
                dbk_o,
                dbv_p,
                dbv_o,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    #[cfg(target_os = "macos")]
    pub fn wait_last_cb(&mut self) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let status =
            unsafe { bellows_metal_wait_last_cb(self.ptr, err_buf.as_mut_ptr(), err_buf.len()) };
        if status != 0 {
            return Err(c_char_buf_to_string(&err_buf));
        }
        Ok(())
    }

    /// Compute deterministic strict-FP32 global squared L2 gradient norm across all `ops` in
    /// one `MTLCommandBuffer` (fusing optional `GradScaler` `inv_scale`).
    ///
    /// # Safety
    ///
    /// Every raw `id<MTLBuffer>` pointer in `ops` and `buf_out_ptr` must be a valid Metal buffer
    /// owned by the same device and remain alive until GPU completion (pinned via `on_complete`).
    #[cfg(target_os = "macos")]
    pub unsafe fn exec_global_sq_norm_raw(
        &mut self,
        ops: &[RawSqNormOp],
        inv_scale: f32,
        buf_out_ptr: *mut c_void,
        out_offset: u64,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_global_sq_norm_raw(
                self.ptr,
                ops.as_ptr(),
                ops.len(),
                inv_scale,
                buf_out_ptr,
                out_offset,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Execute strict-FP32 decoupled `AdamW` across all `ops` in one `MTLCommandBuffer`
    /// (supports in-place `w`/`m1`/`m2` updates or alias-safe out-of-place buffers).
    ///
    /// # Safety
    ///
    /// Every non-null raw `id<MTLBuffer>` pointer in `ops` must be a valid Metal buffer on the
    /// same device and remain alive until GPU completion (pinned via `on_complete`).
    #[cfg(target_os = "macos")]
    pub unsafe fn exec_adamw_multi_raw(
        &mut self,
        ops: &[RawAdamWOp],
        hyper: &RawAdamWHyper,
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_adamw_multi_raw(
                self.ptr,
                ops.as_ptr(),
                ops.len(),
                hyper as *const RawAdamWHyper,
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    /// Accumulate `dst += src` in-place across all `ops` in one `MTLCommandBuffer`.
    ///
    /// # Safety
    ///
    /// Every raw `id<MTLBuffer>` pointer in `ops` must be a valid Metal buffer on the same device
    /// and remain alive until GPU completion (pinned via `on_complete`).
    #[cfg(target_os = "macos")]
    pub unsafe fn exec_grad_accum_multi_raw(
        &mut self,
        ops: &[RawGradAccumOp],
        wait_until_completed: bool,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let (ffi_cb, ffi_ctx, sync_cb) = Self::prepare_ffi_cb(wait_until_completed, on_complete);
        let status = unsafe {
            bellows_metal_exec_grad_accum_multi_raw(
                self.ptr,
                ops.as_ptr(),
                ops.len(),
                i32::from(wait_until_completed),
                ffi_cb,
                ffi_ctx,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        Self::finish_ffi_cb(status, ffi_ctx, sync_cb, &err_buf)
    }

    #[cfg(target_os = "macos")]
    pub fn async_error_count(&self) -> u64 {
        unsafe { bellows_metal_async_error_count(self.ptr) }
    }

    /// Check whether `[offset, offset + len)` on a raw `id<MTLBuffer>` has already been marked
    /// initialized in `wgpu-core`'s `BufferInitTracker` during this buffer's lifetime.
    ///
    /// # Safety
    ///
    /// `buf_ptr` must be a valid `id<MTLBuffer>` pointer. Must be called under the context mutex.
    #[cfg(target_os = "macos")]
    pub unsafe fn buffer_range_is_init(&self, buf_ptr: *mut c_void, offset: u64, len: u64) -> bool {
        unsafe { bellows_metal_buffer_range_is_init(buf_ptr, offset, len) != 0 }
    }

    /// Record `[offset, offset + len)` on a raw `id<MTLBuffer>` as initialized in `wgpu-core`.
    /// Stored as an Objective-C associated object on the `id<MTLBuffer>` so it is automatically
    /// reclaimed when Metal deallocates the buffer.
    ///
    /// # Safety
    ///
    /// `buf_ptr` must be a valid `id<MTLBuffer>` pointer. Must be called under the context mutex.
    #[cfg(target_os = "macos")]
    pub unsafe fn buffer_mark_range_init(&mut self, buf_ptr: *mut c_void, offset: u64, len: u64) {
        unsafe { bellows_metal_buffer_mark_range_init(buf_ptr, offset, len) };
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalExternalContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { bellows_metal_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Deterministic SplitMix64 PRNG for reproducible GEMM benchmark inputs.
pub struct DetRng {
    state: u64,
}

impl DetRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-scale, +scale]`, deterministic across platforms.
    pub fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32));
        (2.0_f32 * u - 1.0_f32) * scale
    }

    pub fn fill_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

/// Exact multi-threaded FP64 reference GEMM supporting NN, NT, TN and arbitrary strides.
/// Returns packed `[M, N]` FP64 output (row-major, stride N).
#[allow(clippy::too_many_arguments)]
pub fn gemm_ref_f64(
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let n_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(m.max(1));
    let rows_per_chunk = m.div_ceil(n_threads);

    thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * n).enumerate() {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = out_chunk.len() / n;
            s.spawn(move || match layout {
                GemmLayout::NN => {
                    for lr in 0..row_count {
                        let r = row_start + lr;
                        let a_row = &a[r * lda..r * lda + k];
                        let dst = &mut out_chunk[lr * n..(lr + 1) * n];
                        for kk in 0..k {
                            let av = a_row[kk] as f64;
                            let b_row = &b[kk * ldb..kk * ldb + n];
                            for c in 0..n {
                                dst[c] += av * (b_row[c] as f64);
                            }
                        }
                    }
                }
                GemmLayout::NT => {
                    for lr in 0..row_count {
                        let r = row_start + lr;
                        let a_row = &a[r * lda..r * lda + k];
                        let dst = &mut out_chunk[lr * n..(lr + 1) * n];
                        for c in 0..n {
                            let b_row = &b[c * ldb..c * ldb + k];
                            let mut acc = 0.0_f64;
                            for kk in 0..k {
                                acc += (a_row[kk] as f64) * (b_row[kk] as f64);
                            }
                            dst[c] = acc;
                        }
                    }
                }
                GemmLayout::TN => {
                    for lr in 0..row_count {
                        let r = row_start + lr;
                        let dst = &mut out_chunk[lr * n..(lr + 1) * n];
                        for kk in 0..k {
                            let av = a[kk * lda + r] as f64;
                            let b_row = &b[kk * ldb..kk * ldb + n];
                            for c in 0..n {
                                dst[c] += av * (b_row[c] as f64);
                            }
                        }
                    }
                }
            });
        }
    });

    out
}

/// Compare GPU FP32 output `[M, ldc]` against exact packed FP64 reference `[M, N]`.
pub fn compare_vs_f64(
    gpu_c: &[f32],
    m: usize,
    n: usize,
    ldc: usize,
    ref_f64: &[f64],
    atol: f64,
    rtol: f64,
) -> NumericalErrorStats {
    assert_eq!(ref_f64.len(), m * n);
    assert!(gpu_c.len() >= m * ldc);
    let mut max_abs = 0.0_f64;
    let mut sum_sq_diff = 0.0_f64;
    let mut sum_sq_ref = 0.0_f64;
    let mut max_ratio = 0.0_f64;
    let mut all_finite = true;

    for r in 0..m {
        for c in 0..n {
            let g = gpu_c[r * ldc + c] as f64;
            let rf = ref_f64[r * n + c];
            if !g.is_finite() {
                all_finite = false;
                continue;
            }
            let diff = (g - rf).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            sum_sq_diff += diff * diff;
            sum_sq_ref += rf * rf;
            let denom = atol + rtol * rf.abs();
            let ratio = diff / denom;
            if ratio > max_ratio {
                max_ratio = ratio;
            }
        }
    }

    let rel_l2 = if sum_sq_ref > 0.0 {
        (sum_sq_diff / sum_sq_ref).sqrt()
    } else {
        sum_sq_diff.sqrt()
    };
    NumericalErrorStats {
        max_abs,
        rel_l2,
        max_elemwise_ratio: max_ratio,
        all_finite,
    }
}

/// Compare two GPU FP32 outputs `[M, N]` directly (e.g., Metal path vs Stock Burn WGSL).
pub fn compare_f32_vs_f32(a: &[f32], b: &[f32], atol: f64, rtol: f64) -> NumericalErrorStats {
    assert_eq!(a.len(), b.len());
    let b_f64: Vec<f64> = b.iter().map(|&x| x as f64).collect();
    compare_vs_f64(a, 1, a.len(), a.len(), &b_f64, atol, rtol)
}

/// Central finite-difference directional derivative check in FP64 for the bilinear loss
/// `L(X, W) = sum_{i,j} G[i,j] * (X W)[i,j]` with `X [M, K]`, `W [K, N]`, `G [M, N]`.
///
/// Checks both `dx_gpu` (shape `[M, K]`) and `dw_gpu` (shape `[K, N]`) against direct FP64
/// central finite differences `(L(X + eps*u, W) - L(X - eps*u, W)) / (2*eps)` and
/// `(L(X, W + eps*v) - L(X, W - eps*v)) / (2*eps)` on `num_probes` deterministic unit probes.
#[allow(clippy::too_many_arguments)]
pub fn finite_diff_check_grads(
    m: usize,
    k: usize,
    n: usize,
    x: &[f32],
    w: &[f32],
    g: &[f32],
    dx_gpu: &[f32],
    dw_gpu: &[f32],
    num_probes: usize,
    eps: f64,
    rel_tol: f64,
) -> (FiniteDiffResult, FiniteDiffResult) {
    let mut rng = DetRng::new(0x5152_5354_5556_5758);

    // Direct FP64 scalar loss evaluator L(X_f64, W_f64) = sum_{i,j} G[i,j] * sum_p X[i,p] W[p,j]
    // Using multi-threaded evaluation so even M=8192 runs in < 0.2s.
    let eval_loss = |xf: &[f64], wf: &[f64]| -> f64 {
        let n_threads = thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .min(m.max(1));
        let rows_per_chunk = m.div_ceil(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk_idx in 0..n_threads {
                let r0 = chunk_idx * rows_per_chunk;
                if r0 >= m {
                    break;
                }
                let r1 = (r0 + rows_per_chunk).min(m);
                handles.push(s.spawn(move || {
                    let mut sum = 0.0_f64;
                    let mut y_row = vec![0.0_f64; n];
                    for r in r0..r1 {
                        y_row.fill(0.0);
                        let xr = &xf[r * k..(r + 1) * k];
                        for kk in 0..k {
                            let xv = xr[kk];
                            let wr = &wf[kk * n..(kk + 1) * n];
                            for c in 0..n {
                                y_row[c] += xv * wr[c];
                            }
                        }
                        let gr = &g[r * n..(r + 1) * n];
                        for c in 0..n {
                            sum += (gr[c] as f64) * y_row[c];
                        }
                    }
                    sum
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        })
    };

    let x_f64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let w_f64: Vec<f64> = w.iter().map(|&v| v as f64).collect();

    let mut dx_max_abs = 0.0_f64;
    let mut dx_max_rel = 0.0_f64;
    let mut dw_max_abs = 0.0_f64;
    let mut dw_max_rel = 0.0_f64;

    for _ in 0..num_probes {
        // Unit-norm probe in X-space
        let mut u: Vec<f64> = (0..m * k).map(|_| rng.next_f32(1.0) as f64).collect();
        let u_norm = u.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut u {
            *v /= u_norm;
        }
        let xp: Vec<f64> = x_f64
            .iter()
            .zip(&u)
            .map(|(&xv, &uv)| xv + eps * uv)
            .collect();
        let xm: Vec<f64> = x_f64
            .iter()
            .zip(&u)
            .map(|(&xv, &uv)| xv - eps * uv)
            .collect();
        let fd_x = (eval_loss(&xp, &w_f64) - eval_loss(&xm, &w_f64)) / (2.0 * eps);
        let ana_x: f64 = dx_gpu
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| (gv as f64) * uv)
            .sum();
        let abs_diff = (ana_x - fd_x).abs();
        let rel_diff = abs_diff / fd_x.abs().max(1e-8);
        dx_max_abs = dx_max_abs.max(abs_diff);
        dx_max_rel = dx_max_rel.max(rel_diff);

        // Unit-norm probe in W-space
        let mut v_dir: Vec<f64> = (0..k * n).map(|_| rng.next_f32(1.0) as f64).collect();
        let v_norm = v_dir.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut v_dir {
            *v /= v_norm;
        }
        let wp: Vec<f64> = w_f64
            .iter()
            .zip(&v_dir)
            .map(|(&wv, &vv)| wv + eps * vv)
            .collect();
        let wm: Vec<f64> = w_f64
            .iter()
            .zip(&v_dir)
            .map(|(&wv, &vv)| wv - eps * vv)
            .collect();
        let fd_w = (eval_loss(&x_f64, &wp) - eval_loss(&x_f64, &wm)) / (2.0 * eps);
        let ana_w: f64 = dw_gpu
            .iter()
            .zip(&v_dir)
            .map(|(&gv, &vv)| (gv as f64) * vv)
            .sum();
        let abs_diff_w = (ana_w - fd_w).abs();
        let rel_diff_w = abs_diff_w / fd_w.abs().max(1e-8);
        dw_max_abs = dw_max_abs.max(abs_diff_w);
        dw_max_rel = dw_max_rel.max(rel_diff_w);
    }

    (
        FiniteDiffResult {
            num_probes,
            eps,
            max_abs_diff: dx_max_abs,
            max_rel_diff: dx_max_rel,
            passed: dx_max_rel <= rel_tol,
        },
        FiniteDiffResult {
            num_probes,
            eps,
            max_abs_diff: dw_max_abs,
            max_rel_diff: dw_max_rel,
            passed: dw_max_rel <= rel_tol,
        },
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct T2GemmCase {
    pub id: String,
    pub group: String,
    pub family: String,
    pub op: String,
    pub layout: GemmLayout,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub calls_per_step: usize,
    pub seed: u64,
    pub scale_a: f32,
    pub scale_b: f32,
}

impl T2GemmCase {
    #[allow(clippy::too_many_arguments)]
    pub fn contiguous(
        id: &str,
        group: &str,
        family: &str,
        op: &str,
        layout: GemmLayout,
        m: usize,
        n: usize,
        k: usize,
        calls_per_step: usize,
        seed: u64,
        scale_a: f32,
        scale_b: f32,
    ) -> Self {
        let lda = match layout {
            GemmLayout::NN | GemmLayout::NT => k,
            GemmLayout::TN => m,
        };
        let ldb = match layout {
            GemmLayout::NN | GemmLayout::TN => n,
            GemmLayout::NT => k,
        };
        Self {
            id: id.to_string(),
            group: group.to_string(),
            family: family.to_string(),
            op: op.to_string(),
            layout,
            m,
            n,
            k,
            lda,
            ldb,
            ldc: n,
            calls_per_step,
            seed,
            scale_a,
            scale_b,
        }
    }

    pub fn flops(&self) -> f64 {
        2.0 * (self.m as f64) * (self.n as f64) * (self.k as f64)
    }

    pub fn physical_a_dims(&self) -> (usize, usize) {
        match self.layout {
            GemmLayout::NN | GemmLayout::NT => (self.m, self.k),
            GemmLayout::TN => (self.k, self.m),
        }
    }

    pub fn physical_b_dims(&self) -> (usize, usize) {
        match self.layout {
            GemmLayout::NN | GemmLayout::TN => (self.k, self.n),
            GemmLayout::NT => (self.n, self.k),
        }
    }

    /// Generate deterministic physical A and B buffers respecting `lda` and `ldb`.
    /// Padding columns (if `lda > a_cols` or `ldb > b_cols`) are filled with sentinel `999.0`
    /// so any stride bug immediately corrupts the output and fails FP64 verification.
    pub fn generate_inputs(&self) -> (Vec<f32>, Vec<f32>) {
        let mut rng = DetRng::new(self.seed);
        let (a_rows, a_cols) = self.physical_a_dims();
        let (b_rows, b_cols) = self.physical_b_dims();
        let mut a = vec![999.0_f32; a_rows * self.lda];
        for r in 0..a_rows {
            for c in 0..a_cols {
                a[r * self.lda + c] = rng.next_f32(self.scale_a);
            }
        }
        let mut b = vec![999.0_f32; b_rows * self.ldb];
        for r in 0..b_rows {
            for c in 0..b_cols {
                b[r * self.ldb + c] = rng.next_f32(self.scale_b);
            }
        }
        (a, b)
    }
}

/// Canonical T2 GEMM benchmark matrix covering:
/// - Primary `B=64, T=128, D=512` (`M=8192`): MLP fc1/fc2, QKV/O, LM head (fwd Y, dX, dW)
/// - Small `D=128` controls (`B=8` and `B=64`)
/// - Edge cases: non-aligned tails, padded leading strides, and unscaled small-gradient dW
pub fn t2_gemm_cases() -> Vec<T2GemmCase> {
    let mut cases = Vec::new();
    let mut seed = 0x1000_u64;
    let mut push_triplet = |group: &str,
                            prefix: &str,
                            family: &str,
                            m_tok: usize,
                            d_in: usize,
                            d_out: usize,
                            calls: usize| {
        let s_x = 1.0_f32;
        let s_w = 0.05_f32;
        let s_g = 0.05_f32;
        cases.push(T2GemmCase::contiguous(
            &format!("{prefix}_fwd"),
            group,
            family,
            "fwd_Y",
            GemmLayout::NN,
            m_tok,
            d_out,
            d_in,
            calls,
            seed,
            s_x,
            s_w,
        ));
        seed += 1;
        cases.push(T2GemmCase::contiguous(
            &format!("{prefix}_dx"),
            group,
            family,
            "bwd_dX",
            GemmLayout::NT,
            m_tok,
            d_in,
            d_out,
            calls,
            seed,
            s_g,
            s_w,
        ));
        seed += 1;
        cases.push(T2GemmCase::contiguous(
            &format!("{prefix}_dw"),
            group,
            family,
            "bwd_dW",
            GemmLayout::TN,
            d_in,
            d_out,
            m_tok,
            calls,
            seed,
            s_x,
            s_g,
        ));
        seed += 1;
    };

    // Primary workload: B=64, T=128, D=512 (M=8192), 4 layers
    push_triplet("primary_b64_d512", "p_fc1", "mlp_fc1", 8192, 512, 2048, 4);
    push_triplet("primary_b64_d512", "p_fc2", "mlp_fc2", 8192, 2048, 512, 4);
    push_triplet(
        "primary_b64_d512",
        "p_qkvo",
        "attn_qkvo",
        8192,
        512,
        512,
        16,
    );
    push_triplet("primary_b64_d512", "p_lm", "lm_head", 8192, 512, 256, 1);

    // Small D=128 controls (B=8 -> M=1024, and B=64 -> M=8192)
    push_triplet("control_b8_d128", "c8_fc1", "mlp_fc1", 1024, 128, 512, 4);
    push_triplet("control_b8_d128", "c8_fc2", "mlp_fc2", 1024, 512, 128, 4);
    push_triplet(
        "control_b8_d128",
        "c8_qkvo",
        "attn_qkvo",
        1024,
        128,
        128,
        16,
    );
    push_triplet("control_b8_d128", "c8_lm", "lm_head", 1024, 128, 256, 1);
    push_triplet("control_b64_d128", "c64_fc1", "mlp_fc1", 8192, 128, 512, 4);
    push_triplet("control_b64_d128", "c64_fc2", "mlp_fc2", 8192, 512, 128, 4);

    // Edge 1: non-aligned tails (not divisible by 4, 16, 32, 64, or 128)
    push_triplet(
        "edge_tail",
        "e_tail",
        "tail_1027x131x259",
        1027,
        131,
        259,
        0,
    );

    // Edge 2: non-contiguous padded leading dimensions (+16 floats)
    let mut e_str_fwd = T2GemmCase::contiguous(
        "e_strided_fwd",
        "edge_strided",
        "strided_1024x512x256",
        "fwd_Y",
        GemmLayout::NN,
        1024,
        256,
        512,
        0,
        seed,
        1.0,
        0.05,
    );
    e_str_fwd.lda += 16;
    e_str_fwd.ldb += 16;
    e_str_fwd.ldc += 16;
    cases.push(e_str_fwd);
    seed += 1;

    let mut e_str_dx = T2GemmCase::contiguous(
        "e_strided_dx",
        "edge_strided",
        "strided_1024x512x256",
        "bwd_dX",
        GemmLayout::NT,
        1024,
        512,
        256,
        0,
        seed,
        0.05,
        0.05,
    );
    e_str_dx.lda += 16;
    e_str_dx.ldb += 16;
    e_str_dx.ldc += 16;
    cases.push(e_str_dx);
    seed += 1;

    let mut e_str_dw = T2GemmCase::contiguous(
        "e_strided_dw",
        "edge_strided",
        "strided_1024x512x256",
        "bwd_dW",
        GemmLayout::TN,
        512,
        256,
        1024,
        0,
        seed,
        1.0,
        0.05,
    );
    e_str_dw.lda += 16;
    e_str_dw.ldb += 16;
    e_str_dw.ldc += 16;
    cases.push(e_str_dw);
    seed += 1;

    // Edge 3: realistic unscaled FP32 training gradient dW (G ~ U[-1.5e-4, 1.5e-4], ~1/8192)
    cases.push(T2GemmCase::contiguous(
        "e_smallgrad_fc1_dw",
        "edge_smallgrad",
        "smallgrad_fc1_dw",
        "bwd_dW",
        GemmLayout::TN,
        512,
        2048,
        8192,
        0,
        seed,
        1.0,
        1.5e-4,
    ));

    cases
}
