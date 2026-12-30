use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::telemetry::{MetricSummary, summarize_f64};

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use bellows_metal::{MetalGemmTracePreCommit, set_metal_gemm_trace_hooks};
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use wgpu_hal::metal::{
    MetalCbComplete, MetalCbKind, MetalCbPreCommit, MetalCbTraceHooks, set_metal_cb_trace_hooks,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TracePhase {
    Steady = 0,
    H2d = 1,
    Forward = 2,
    Backward = 3,
    GlobalNorm = 4,
    ClipScale = 5,
    AdamW = 6,
    Other = 7,
}

impl TracePhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Steady => "steady",
            Self::H2d => "h2d",
            Self::Forward => "forward",
            Self::Backward => "backward",
            Self::GlobalNorm => "global_norm",
            Self::ClipScale => "clip_scale",
            Self::AdamW => "adamw",
            Self::Other => "other",
        }
    }

    #[cfg(all(target_os = "macos", feature = "mps-linear"))]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Steady,
            1 => Self::H2d,
            2 => Self::Forward,
            3 => Self::Backward,
            4 => Self::GlobalNorm,
            5 => Self::ClipScale,
            6 => Self::AdamW,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalCbRecord {
    pub seq_id: u64,
    pub step_idx: u32,
    pub phase: String,
    pub source: String,
    pub detail: String,
    pub compute_dispatches: u32,
    pub blit_ops: u32,
    pub gemm_products: u32,
    pub cpu_pre_commit_s: f64,
    pub cpu_post_commit_s: f64,
    pub kernel_start_s: f64,
    pub kernel_end_s: f64,
    pub gpu_start_s: f64,
    pub gpu_end_s: f64,
    pub status: u64,
}

impl MetalCbRecord {
    pub fn gpu_ms(&self) -> f64 {
        if self.gpu_end_s > self.gpu_start_s && self.gpu_start_s > 0.0 {
            (self.gpu_end_s - self.gpu_start_s) * 1000.0
        } else {
            0.0
        }
    }

    pub fn cpu_commit_ms(&self) -> f64 {
        if self.cpu_post_commit_s >= self.cpu_pre_commit_s && self.cpu_pre_commit_s > 0.0 {
            (self.cpu_post_commit_s - self.cpu_pre_commit_s) * 1000.0
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GapClassSummary {
    pub transition: String,
    pub count_per_step: f64,
    pub total_ms_per_step: f64,
    pub gap_ms: MetricSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceSummary {
    pub source: String,
    pub count_per_step: f64,
    pub gpu_ms_per_step: f64,
    pub cpu_commit_ms_per_step: f64,
    pub per_cb_gpu_ms: Option<MetricSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WindowTraceSummary {
    pub label: String,
    pub num_steps: usize,
    pub wall_ms_per_step: f64,
    pub total_cbs_per_step: f64,
    pub completed_cbs_with_gpu_ts: usize,
    pub missing_gpu_ts_cbs: usize,
    pub wgpu_compute_dispatches_per_step: f64,
    pub wgpu_blit_ops_per_step: f64,
    pub metal_gemm_submissions_per_step: f64,
    pub linear_gemm_products_per_step: f64,
    pub gpu_sum_ms_per_step: f64,
    pub gpu_union_ms_per_step: f64,
    pub gpu_overlap_ms_per_step: f64,
    pub gpu_span_ms_per_step: f64,
    pub gpu_idle_gap_ms_per_step: f64,
    pub unexplained_wall_ms_per_step: f64,
    pub cpu_commit_total_ms_per_step: f64,
    pub cpu_lead_ms: Option<MetricSummary>,
    pub by_source: Vec<SourceSummary>,
    pub gap_breakdown: Vec<GapClassSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelativeCbEvent {
    pub seq_id: u64,
    pub phase: String,
    pub source: String,
    pub detail: String,
    pub compute_dispatches: u32,
    pub blit_ops: u32,
    pub gemm_products: u32,
    pub cpu_pre_ms: f64,
    pub cpu_post_ms: f64,
    pub cpu_commit_ms: f64,
    pub kernel_start_ms: f64,
    pub kernel_end_ms: f64,
    pub gpu_start_ms: f64,
    pub gpu_end_ms: f64,
    pub gpu_dur_ms: f64,
    pub cpu_lead_ms: f64,
    pub gap_from_prev_gpu_ms: f64,
    pub status: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalTraceReport {
    pub uninstrumented_steady_ms_per_step: f64,
    pub traced_steady_ms_per_step: f64,
    pub tracing_overhead_ms_per_step: f64,
    pub tracing_overhead_pct: f64,
    pub steady_summary: WindowTraceSummary,
    pub phased_summary: WindowTraceSummary,
    pub phased_by_stage: Vec<WindowTraceSummary>,
    pub sample_steady_step_idx: u32,
    pub sample_steady_step_events: Vec<RelativeCbEvent>,
    pub sample_phased_step_idx: u32,
    pub sample_phased_step_events: Vec<RelativeCbEvent>,
}

static TRACE_STEP: AtomicU32 = AtomicU32::new(0);
static TRACE_PHASE: AtomicU8 = AtomicU8::new(TracePhase::Other as u8);
static NEXT_SEQ_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct TraceState {
    records: Vec<MetalCbRecord>,
    index_by_seq: BTreeMap<u64, usize>,
    pending_completions: usize,
}

fn trace_store() -> &'static Mutex<TraceState> {
    static STORE: OnceLock<Mutex<TraceState>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(TraceState::default()))
}

pub fn set_trace_context(step_idx: u32, phase: TracePhase) {
    TRACE_STEP.store(step_idx, Ordering::Relaxed);
    TRACE_PHASE.store(phase as u8, Ordering::Relaxed);
}

pub fn set_trace_phase(phase: TracePhase) {
    TRACE_PHASE.store(phase as u8, Ordering::Relaxed);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn gemm_kind_name(raw: i32) -> &'static str {
    match raw {
        0 => "mps_f32",
        1 => "mps_f16_staged",
        2 => "w64_f32_128x128",
        3 => "w64_f32_128x64",
        4 => "w64_f32_64x64",
        11 => "mps_f32_swap_t",
        _ => "other",
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn gemm_layout_name(raw: i32) -> &'static str {
    match raw {
        0 => "NN",
        1 => "NT",
        2 => "TN",
        _ => "??",
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn push_record(rec: MetalCbRecord) -> u64 {
    let seq_id = rec.seq_id;
    let mut store = trace_store().lock().unwrap();
    let idx = store.records.len();
    store.records.push(rec);
    store.index_by_seq.insert(seq_id, idx);
    store.pending_completions = store.pending_completions.saturating_add(1);
    seq_id
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn record_post_commit(seq_id: u64, post_s: f64) {
    let mut store = trace_store().lock().unwrap();
    if let Some(&idx) = store.index_by_seq.get(&seq_id) {
        store.records[idx].cpu_post_commit_s = post_s;
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn record_complete(
    seq_id: u64,
    kernel_start_s: f64,
    kernel_end_s: f64,
    gpu_start_s: f64,
    gpu_end_s: f64,
    status: u64,
) {
    let mut store = trace_store().lock().unwrap();
    if let Some(&idx) = store.index_by_seq.get(&seq_id) {
        let was_pending = store.records[idx].status == 0;
        let r = &mut store.records[idx];
        r.kernel_start_s = kernel_start_s;
        r.kernel_end_s = kernel_end_s;
        r.gpu_start_s = gpu_start_s;
        r.gpu_end_s = gpu_end_s;
        r.status = status;
        if was_pending {
            store.pending_completions = store.pending_completions.saturating_sub(1);
        }
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn wgpu_on_pre_commit(info: MetalCbPreCommit) -> u64 {
    let seq_id = NEXT_SEQ_ID.fetch_add(1, Ordering::Relaxed);
    let step_idx = TRACE_STEP.load(Ordering::Relaxed);
    let phase = TracePhase::from_u8(TRACE_PHASE.load(Ordering::Relaxed))
        .as_str()
        .to_string();
    let (source, detail) = match info.kind {
        MetalCbKind::Work => (
            "wgpu_work".to_string(),
            format!(
                "cb={}/{} disp={} blit={}",
                info.cb_index_in_submit,
                info.cb_count_in_submit,
                info.compute_dispatches,
                info.blit_ops
            ),
        ),
        MetalCbKind::EmptySignal => ("wgpu_empty_signal".to_string(), "empty_signal".to_string()),
        MetalCbKind::Wait => ("wgpu_wait".to_string(), "wait".to_string()),
    };
    push_record(MetalCbRecord {
        seq_id,
        step_idx,
        phase,
        source,
        detail,
        compute_dispatches: info.compute_dispatches,
        blit_ops: info.blit_ops,
        gemm_products: 0,
        cpu_pre_commit_s: info.cpu_pre_commit_s,
        cpu_post_commit_s: info.cpu_pre_commit_s,
        kernel_start_s: 0.0,
        kernel_end_s: 0.0,
        gpu_start_s: 0.0,
        gpu_end_s: 0.0,
        status: 0,
    })
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn wgpu_on_post_commit(seq_id: u64, post_s: f64) {
    record_post_commit(seq_id, post_s);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn wgpu_on_complete(info: MetalCbComplete) {
    record_complete(
        info.seq_id,
        info.kernel_start_s,
        info.kernel_end_s,
        info.gpu_start_s,
        info.gpu_end_s,
        info.status,
    );
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
unsafe extern "C" fn gemm_on_pre_commit(info_ptr: *const MetalGemmTracePreCommit) -> u64 {
    let info = unsafe { *info_ptr };
    let seq_id = NEXT_SEQ_ID.fetch_add(1, Ordering::Relaxed);
    let step_idx = TRACE_STEP.load(Ordering::Relaxed);
    let phase = TracePhase::from_u8(TRACE_PHASE.load(Ordering::Relaxed))
        .as_str()
        .to_string();
    let (source, detail, products) = match info.is_pair {
        1 => (
            "mps_bwd_pair".to_string(),
            format!(
                "op1={}:{}:{}x{}x{} + op2={}:{}:{}x{}x{}(sk={})",
                gemm_layout_name(info.layout1),
                gemm_kind_name(info.kind1),
                info.m1,
                info.n1,
                info.k1,
                gemm_layout_name(info.layout2),
                gemm_kind_name(info.kind2),
                info.m2,
                info.n2,
                info.k2,
                info.split_k2
            ),
            2u32,
        ),
        2 => (
            "mps_bwd_pair_bias".to_string(),
            format!(
                "op1={}:{}:{}x{}x{} + op2={}:{}:{}x{}x{}(sk={}) + bias",
                gemm_layout_name(info.layout1),
                gemm_kind_name(info.kind1),
                info.m1,
                info.n1,
                info.k1,
                gemm_layout_name(info.layout2),
                gemm_kind_name(info.kind2),
                info.m2,
                info.n2,
                info.k2,
                info.split_k2
            ),
            2u32,
        ),
        3 => (
            "metal_attn_fwd".to_string(),
            format!(
                "B={} T={} H={} DH={}",
                info.m1, info.n1, info.k1, info.split_k1
            ),
            0u32,
        ),
        4 => (
            "metal_attn_bwd".to_string(),
            format!(
                "B={} T={} H={} DH={}",
                info.m1, info.n1, info.k1, info.split_k1
            ),
            0u32,
        ),
        5 => (
            "metal_bias_grad".to_string(),
            format!("M={} N={} split_m={}", info.m1, info.n1, info.k1),
            0u32,
        ),
        6 => (
            "metal_emb_bwd".to_string(),
            format!(
                "M={} V={} D={} i64={}",
                info.m1, info.n1, info.k1, info.kind1
            ),
            0u32,
        ),
        7 => (
            "metal_ln_fwd".to_string(),
            format!(
                "M={} D={} out_f16={} beta={}",
                info.m1, info.n1, info.kind1, info.k1
            ),
            0u32,
        ),
        8 => (
            "metal_ln_bwd".to_string(),
            format!("M={} D={} dy_f16={}", info.m1, info.n1, info.kind1),
            0u32,
        ),
        9 => (
            "metal_gelu_fwd".to_string(),
            format!("count={} f16={}", info.m1, info.kind1),
            0u32,
        ),
        10 => (
            "metal_gelu_bwd".to_string(),
            format!("count={} f16={}", info.m1, info.kind1),
            0u32,
        ),
        11 => (
            "metal_attn_f16_fwd".to_string(),
            format!(
                "B={} T={} H={} DH={}",
                info.m1, info.n1, info.k1, info.split_k1
            ),
            0u32,
        ),
        12 => (
            "metal_attn_f16_bwd".to_string(),
            format!(
                "B={} T={} H={} DH={}",
                info.m1, info.n1, info.k1, info.split_k1
            ),
            0u32,
        ),
        13 => (
            "amp_linear_fwd".to_string(),
            format!(
                "{}x{}x{} w_t={} out_f16={}",
                info.m1, info.n1, info.k1, info.kind1, info.layout1
            ),
            1u32,
        ),
        14 => {
            let prods = u32::from(info.kind1 != 0) + u32::from(info.layout1 != 0);
            (
                "amp_linear_bwd".to_string(),
                format!(
                    "{}x{}x{} dx={} dw={}(sk={}) db={}",
                    info.m1, info.n1, info.k1, info.kind1, info.layout1, info.split_k1, info.kind2
                ),
                prods,
            )
        }
        15 => (
            "amp_qkv_fwd".to_string(),
            format!("{}x{}x{} bias={}", info.m1, info.n1, info.k1, info.kind1),
            3u32,
        ),
        16 => {
            let prods =
                (if info.kind1 != 0 { 3 } else { 0 }) + (if info.layout1 != 0 { 3 } else { 0 });
            (
                "amp_qkv_bwd".to_string(),
                format!(
                    "{}x{}x{} dx={} dw={}(sk={}) db={}",
                    info.m1, info.n1, info.k1, info.kind1, info.layout1, info.split_k1, info.kind2
                ),
                prods,
            )
        }
        17 => (
            "metal_global_norm".to_string(),
            format!("tensors={} elems={} partials={}", info.m1, info.n1, info.k1),
            0u32,
        ),
        18 => (
            "metal_adamw".to_string(),
            format!("tensors={} elems={}", info.m1, info.n1),
            0u32,
        ),
        19 => (
            "metal_grad_accum".to_string(),
            format!("tensors={} elems={}", info.m1, info.n1),
            0u32,
        ),
        _ => {
            let src = match info.layout1 {
                0 => "mps_fwd",
                1 => "mps_dx",
                2 => "mps_dw",
                _ => "mps_other",
            };
            (
                src.to_string(),
                format!(
                    "{}:{}:{}x{}x{}(sk={})",
                    gemm_layout_name(info.layout1),
                    gemm_kind_name(info.kind1),
                    info.m1,
                    info.n1,
                    info.k1,
                    info.split_k1
                ),
                1u32,
            )
        }
    };
    push_record(MetalCbRecord {
        seq_id,
        step_idx,
        phase,
        source,
        detail,
        compute_dispatches: 0,
        blit_ops: 0,
        gemm_products: products,
        cpu_pre_commit_s: info.cpu_pre_commit_s,
        cpu_post_commit_s: info.cpu_pre_commit_s,
        kernel_start_s: 0.0,
        kernel_end_s: 0.0,
        gpu_start_s: 0.0,
        gpu_end_s: 0.0,
        status: 0,
    })
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
unsafe extern "C" fn gemm_on_post_commit(seq_id: u64, post_s: f64) {
    record_post_commit(seq_id, post_s);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
unsafe extern "C" fn gemm_on_complete(
    seq_id: u64,
    kernel_start_s: f64,
    kernel_end_s: f64,
    gpu_start_s: f64,
    gpu_end_s: f64,
    status: u64,
) {
    record_complete(
        seq_id,
        kernel_start_s,
        kernel_end_s,
        gpu_start_s,
        gpu_end_s,
        status,
    );
}

pub fn metal_trace_supported() -> bool {
    cfg!(all(target_os = "macos", feature = "mps-linear"))
}

pub fn start_metal_trace_capture() {
    {
        let mut store = trace_store().lock().unwrap();
        store.records.clear();
        store.index_by_seq.clear();
        store.pending_completions = 0;
    }
    // Keep NEXT_SEQ_ID strictly monotonic across captures so any late completion handler
    // from a prior window can never collide with a newly captured sequence ID.
    let _ = NEXT_SEQ_ID.load(Ordering::Relaxed);
    #[cfg(all(target_os = "macos", feature = "mps-linear"))]
    {
        set_metal_cb_trace_hooks(Some(MetalCbTraceHooks {
            on_pre_commit: wgpu_on_pre_commit,
            on_post_commit: wgpu_on_post_commit,
            on_complete: wgpu_on_complete,
        }));
        set_metal_gemm_trace_hooks(Some((
            gemm_on_pre_commit,
            gemm_on_post_commit,
            gemm_on_complete,
        )));
    }
}

pub fn stop_metal_trace_capture_and_take() -> Vec<MetalCbRecord> {
    #[cfg(all(target_os = "macos", feature = "mps-linear"))]
    {
        set_metal_cb_trace_hooks(None);
        set_metal_gemm_trace_hooks(None);
        let _ = crate::metal_linear::wait_all_wgpu_metal_last_cbs();
    }
    // Wait boundedly for asynchronous Metal completion callbacks to deliver GPU timestamps.
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        let pending = trace_store().lock().unwrap().pending_completions;
        if pending == 0 || Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut store = trace_store().lock().unwrap();
    store.index_by_seq.clear();
    store.pending_completions = 0;
    std::mem::take(&mut store.records)
}

pub fn summarize_window(
    label: &str,
    records: &[MetalCbRecord],
    num_steps: usize,
    wall_ms_total: f64,
) -> WindowTraceSummary {
    let steps_f = (num_steps.max(1)) as f64;
    let wall_ms_per_step = wall_ms_total / steps_f;

    let mut total_disp = 0u64;
    let mut total_blits = 0u64;
    let mut total_gemm_subs = 0u64;
    let mut total_gemm_prods = 0u64;
    let mut gpu_sum_ms = 0.0_f64;
    let mut cpu_commit_total_ms = 0.0_f64;
    let mut completed_ts = 0usize;
    let mut missing_ts = 0usize;

    let mut by_src_map: BTreeMap<String, (usize, f64, f64, Vec<f64>)> = BTreeMap::new();
    let mut intervals: Vec<(f64, f64, &str)> = Vec::new();
    let mut cpu_leads: Vec<f64> = Vec::new();

    for r in records {
        total_disp += r.compute_dispatches as u64;
        total_blits += r.blit_ops as u64;
        if r.gemm_products > 0 {
            total_gemm_subs += 1;
            total_gemm_prods += r.gemm_products as u64;
        }
        let g_ms = r.gpu_ms();
        let c_ms = r.cpu_commit_ms();
        cpu_commit_total_ms += c_ms;

        let entry = by_src_map
            .entry(r.source.clone())
            .or_insert_with(|| (0, 0.0, 0.0, Vec::new()));
        entry.0 += 1;
        entry.2 += c_ms;

        if r.gpu_end_s > r.gpu_start_s && r.gpu_start_s > 0.0 {
            completed_ts += 1;
            gpu_sum_ms += g_ms;
            entry.1 += g_ms;
            entry.3.push(g_ms);
            intervals.push((r.gpu_start_s, r.gpu_end_s, r.source.as_str()));
            if r.cpu_post_commit_s > 0.0 {
                cpu_leads.push((r.gpu_start_s - r.cpu_post_commit_s) * 1000.0);
            }
        } else {
            missing_ts += 1;
        }
    }

    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut gpu_union_s = 0.0_f64;
    let mut gpu_span_s = 0.0_f64;
    let mut gap_buckets: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    if let Some(&(first_s, first_e, first_src)) = intervals.first() {
        let mut cur_s = first_s;
        let mut cur_e = first_e;
        let mut cur_src = first_src;
        let min_s = first_s;
        let mut max_e = first_e;

        for &(s, e, src) in intervals.iter().skip(1) {
            if e > max_e {
                max_e = e;
            }
            if s > cur_e {
                gpu_union_s += cur_e - cur_s;
                let gap_ms = (s - cur_e) * 1000.0;
                let key = format!("{cur_src} -> {src}");
                gap_buckets.entry(key).or_default().push(gap_ms);
                cur_s = s;
                cur_e = e;
                cur_src = src;
            } else if e > cur_e {
                cur_e = e;
                cur_src = src;
            }
        }
        gpu_union_s += cur_e - cur_s;
        gpu_span_s = max_e - min_s;
    }

    let gpu_sum_ms_per_step = gpu_sum_ms / steps_f;
    let gpu_union_ms_per_step = (gpu_union_s * 1000.0) / steps_f;
    let gpu_overlap_ms_per_step = gpu_sum_ms_per_step - gpu_union_ms_per_step;
    let gpu_span_ms_per_step = (gpu_span_s * 1000.0) / steps_f;
    let gpu_idle_gap_ms_per_step = (gpu_span_ms_per_step - gpu_union_ms_per_step).max(0.0);
    let unexplained_wall_ms_per_step = wall_ms_per_step - gpu_span_ms_per_step;

    let by_source: Vec<SourceSummary> = by_src_map
        .into_iter()
        .map(|(source, (cnt, g_ms, c_ms, vals))| SourceSummary {
            source,
            count_per_step: (cnt as f64) / steps_f,
            gpu_ms_per_step: g_ms / steps_f,
            cpu_commit_ms_per_step: c_ms / steps_f,
            per_cb_gpu_ms: summarize_f64(&vals),
        })
        .collect();

    let mut gap_breakdown: Vec<GapClassSummary> = gap_buckets
        .into_iter()
        .filter_map(|(transition, vals)| {
            let stats = summarize_f64(&vals)?;
            let total_ms: f64 = vals.iter().sum();
            Some(GapClassSummary {
                transition,
                count_per_step: (vals.len() as f64) / steps_f,
                total_ms_per_step: total_ms / steps_f,
                gap_ms: stats,
            })
        })
        .collect();
    gap_breakdown.sort_by(|a, b| b.total_ms_per_step.total_cmp(&a.total_ms_per_step));

    WindowTraceSummary {
        label: label.to_string(),
        num_steps,
        wall_ms_per_step,
        total_cbs_per_step: (records.len() as f64) / steps_f,
        completed_cbs_with_gpu_ts: completed_ts,
        missing_gpu_ts_cbs: missing_ts,
        wgpu_compute_dispatches_per_step: (total_disp as f64) / steps_f,
        wgpu_blit_ops_per_step: (total_blits as f64) / steps_f,
        metal_gemm_submissions_per_step: (total_gemm_subs as f64) / steps_f,
        linear_gemm_products_per_step: (total_gemm_prods as f64) / steps_f,
        gpu_sum_ms_per_step,
        gpu_union_ms_per_step,
        gpu_overlap_ms_per_step,
        gpu_span_ms_per_step,
        gpu_idle_gap_ms_per_step,
        unexplained_wall_ms_per_step,
        cpu_commit_total_ms_per_step: cpu_commit_total_ms / steps_f,
        cpu_lead_ms: summarize_f64(&cpu_leads),
        by_source,
        gap_breakdown,
    }
}

pub fn build_relative_events(records: &[MetalCbRecord]) -> Vec<RelativeCbEvent> {
    let t0 = records
        .iter()
        .filter(|r| r.cpu_pre_commit_s > 0.0)
        .map(|r| r.cpu_pre_commit_s)
        .fold(f64::INFINITY, f64::min);
    if !t0.is_finite() {
        return Vec::new();
    }
    let mut prev_gpu_end: Option<f64> = None;
    let mut out = Vec::with_capacity(records.len());
    for r in records {
        let gpu_start_ms = if r.gpu_start_s > 0.0 {
            (r.gpu_start_s - t0) * 1000.0
        } else {
            -1.0
        };
        let gpu_end_ms = if r.gpu_end_s > 0.0 {
            (r.gpu_end_s - t0) * 1000.0
        } else {
            -1.0
        };
        let gap_ms = match (prev_gpu_end, r.gpu_start_s > 0.0) {
            (Some(pe), true) => (r.gpu_start_s - pe) * 1000.0,
            _ => 0.0,
        };
        if r.gpu_end_s > 0.0 {
            prev_gpu_end = Some(prev_gpu_end.map_or(r.gpu_end_s, |p| p.max(r.gpu_end_s)));
        }
        let cpu_lead_ms = if r.gpu_start_s > 0.0 && r.cpu_post_commit_s > 0.0 {
            (r.gpu_start_s - r.cpu_post_commit_s) * 1000.0
        } else {
            0.0
        };
        out.push(RelativeCbEvent {
            seq_id: r.seq_id,
            phase: r.phase.clone(),
            source: r.source.clone(),
            detail: r.detail.clone(),
            compute_dispatches: r.compute_dispatches,
            blit_ops: r.blit_ops,
            gemm_products: r.gemm_products,
            cpu_pre_ms: (r.cpu_pre_commit_s - t0) * 1000.0,
            cpu_post_ms: (r.cpu_post_commit_s - t0) * 1000.0,
            cpu_commit_ms: r.cpu_commit_ms(),
            kernel_start_ms: if r.kernel_start_s > 0.0 {
                (r.kernel_start_s - t0) * 1000.0
            } else {
                -1.0
            },
            kernel_end_ms: if r.kernel_end_s > 0.0 {
                (r.kernel_end_s - t0) * 1000.0
            } else {
                -1.0
            },
            gpu_start_ms,
            gpu_end_ms,
            gpu_dur_ms: r.gpu_ms(),
            cpu_lead_ms,
            gap_from_prev_gpu_ms: gap_ms,
            status: r.status,
        });
    }
    out
}
