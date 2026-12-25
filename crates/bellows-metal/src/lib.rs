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
unsafe extern "C" {
    fn bellows_metal_create(
        target_registry_id: u64,
        gemm_w64_src: *const c_char,
        llama_w64_src: *const c_char,
        out_info: *mut FfiMetalDeviceInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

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
