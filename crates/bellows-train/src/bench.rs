use std::time::{Duration, Instant};

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use crate::config::{DataConfig, ModelConfig, OptimConfig};
use crate::data::{ByteDataset, TrainSampler};
use crate::metal_linear::{
    LinearAccelStats, linear_accel_stats, reset_linear_accel_stats, skip_empty_submits,
    wait_all_wgpu_metal_last_cbs,
};
use crate::metal_trace::{
    MetalTraceReport, TracePhase, build_relative_events, metal_trace_supported, set_trace_context,
    start_metal_trace_capture, stop_metal_trace_capture_and_take, summarize_window,
};
use crate::model::{CausalLm, CausalRuntimeCache};
use crate::optim::{
    GlobalClipAdamW, GradAccumulator, GradScalerConfig, PhasedOptimTiming, StepStats,
};
use crate::telemetry::{
    BackgroundGpuSampler, BurnPoolSnapshot, DeviceProbeInfo, MetricSummary, TelemetrySample,
    VegaDieTelemetry, is_gpu_backend, probe_device, query_macos_vega_telemetry, snapshot_burn_pool,
    summarize_f64, summarize_u64,
};

fn default_one() -> usize {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchConfig {
    pub model: ModelConfig,
    pub optim: OptimConfig,
    pub data: DataConfig,
    pub gpu_index: usize,
    pub warmup_steps: usize,
    pub steady_steps: usize,
    pub min_steady_secs: f64,
    pub max_steady_steps: usize,
    #[serde(default)]
    pub phase_warmup_steps: usize,
    pub phase_steps: usize,
    pub poll_ms: u64,
    #[serde(default)]
    pub consume_grads: bool,
    #[serde(default)]
    pub flush_after_step: bool,
    #[serde(default)]
    pub metal_trace_steps: usize,
    #[serde(default)]
    pub grad_scaler: GradScalerConfig,
    #[serde(default = "default_one")]
    pub grad_accum_steps: usize,
}

impl BenchConfig {
    pub fn for_shape(batch_size: usize, d_model: usize, gpu_index: usize) -> Self {
        let mut data = DataConfig::baseline();
        data.batch_size = batch_size;
        Self {
            model: ModelConfig::with_width(d_model),
            optim: OptimConfig::baseline(),
            data,
            gpu_index,
            warmup_steps: 10,
            steady_steps: 20,
            min_steady_secs: 6.0,
            max_steady_steps: 250,
            phase_warmup_steps: 2,
            phase_steps: 15,
            poll_ms: 200,
            consume_grads: false,
            flush_after_step: false,
            metal_trace_steps: 0,
            grad_scaler: GradScalerConfig::disabled(),
            grad_accum_steps: 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InitialStepRecord {
    pub step: usize,
    pub loss: f32,
    pub pre_clip_grad_norm: Option<f32>,
    pub clip_scale: f32,
    #[serde(default)]
    pub skipped_overflow: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepPhaseTiming {
    pub step: usize,
    pub data_h2d_ms: f64,
    pub forward_ms: f64,
    pub backward_ms: f64,
    pub global_norm_ms: f64,
    pub clip_scale_ms: f64,
    pub global_norm_clip_ms: f64,
    pub adamw_ms: f64,
    pub total_phased_ms: f64,
    pub loss: f32,
    pub pre_clip_grad_norm: Option<f32>,
    pub clip_scale: f32,
    #[serde(default)]
    pub skipped_overflow: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhaseBreakdownEntry {
    pub phase: String,
    pub stats: MetricSummary,
    pub pct_of_phased_total: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchDieSummary {
    pub registry_id_hex: String,
    pub registry_id_dec: u64,
    pub is_selected_device: bool,
    pub sample_count: usize,
    pub baseline_vram_bytes: Option<u64>,
    pub peak_vram_bytes: Option<u64>,
    pub end_vram_bytes: Option<u64>,
    pub max_vram_delta_bytes: Option<i64>,
    pub device_utilization_pct: Option<MetricSummary>,
    pub gpu_activity_pct: Option<MetricSummary>,
    pub core_clock_mhz: Option<MetricSummary>,
    pub mem_clock_mhz: Option<MetricSummary>,
    pub total_power_w: Option<MetricSummary>,
    pub temperature_c: Option<MetricSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchReport {
    pub config: BenchConfig,
    pub device_probe: DeviceProbeInfo,
    pub total_params: usize,
    pub decayed_params: usize,
    pub no_decay_params: usize,
    pub num_param_tensors: usize,
    pub targets_per_step: usize,
    pub estimated_matmul_flops_per_step: f64,

    // Warmup
    pub warmup_steps: usize,
    pub warmup_elapsed_secs: f64,
    pub warmup_ms_per_step: f64,
    pub warmup_tail_ms_per_step: f64,
    pub initial_steps_trace: Vec<InitialStepRecord>,

    // Uninterrupted steady-state window (no extra sync barriers, no I/O)
    pub steady_steps: usize,
    pub steady_targets: u64,
    pub steady_elapsed_secs: f64,
    pub steady_ms_per_step: f64,
    pub steady_targets_per_sec: f64,
    pub steady_achieved_matmul_tflops: f64,
    pub steady_start_loss: f32,
    pub steady_end_loss: f32,
    pub steady_min_loss: f32,
    pub steady_clip_triggered_steps: usize,
    pub steady_all_finite: bool,
    #[serde(default)]
    pub steady_overflow_steps: usize,
    #[serde(default)]
    pub final_loss_scale: f32,
    #[serde(default)]
    pub steady_linear_accel_stats: LinearAccelStats,

    // Phase-synced breakdown window
    #[serde(default)]
    pub phase_warmup_steps: usize,
    pub phase_steps: usize,
    pub phase_clip_triggered_steps: usize,
    pub phase_all_finite: bool,
    #[serde(default)]
    pub clip_fused_into_adamw: bool,
    pub phase_breakdown: Vec<PhaseBreakdownEntry>,
    pub total_phased_mean_ms: f64,
    #[serde(default)]
    pub total_phased_median_ms: f64,
    pub phase_sync_overhead_ms: f64,
    pub phase_sync_overhead_pct: f64,
    pub per_step_phases: Vec<StepPhaseTiming>,

    // Memory & per-die corroboration
    pub device_placement_audit_passed: bool,
    pub burn_pool_after_init: Option<BurnPoolSnapshot>,
    pub burn_pool_after_warmup: Option<BurnPoolSnapshot>,
    pub burn_pool_after_steady: Option<BurnPoolSnapshot>,
    pub burn_pool_after_phase: Option<BurnPoolSnapshot>,
    pub steady_ioreg_sample_count: usize,
    pub per_die_steady_summary: Vec<BenchDieSummary>,
    pub single_die_corroborated: bool,
    pub steady_ioreg_samples: Vec<TelemetrySample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metal_trace: Option<MetalTraceReport>,
}

/// Exact forward + backward GEMM FLOPs for one training step of `CausalLm`:
/// - Forward:
///   - Per block: 4 projections `[M, D]@[D, D]` (`8 M D^2`), QK^T and Attn*V (`4 M T D`),
///     MLP fc1/fc2 (`4 M D F`).
///   - Output lm_head: `[M, D]@[D, V]` (`2 M D V`).
/// - Backward: 2x forward matmul FLOPs (dx and dw for every matmul).
///
/// Total = `6 * M * (L * (4 * D^2 + 2 * D * F + 2 * T * D) + D * V)` where `M = B * T`.
pub fn estimate_step_matmul_flops(cfg: &ModelConfig, batch_size: usize, seq_len: usize) -> f64 {
    let m = (batch_size * seq_len) as f64;
    let l = cfg.n_layers as f64;
    let d = cfg.d_model as f64;
    let f = cfg.d_ff as f64;
    let t = seq_len as f64;
    let v = cfg.vocab_size as f64;
    let per_block = 4.0 * d * d + 2.0 * d * f + 2.0 * t * d;
    6.0 * m * (l * per_block + d * v)
}

fn summarize_bench_dies(
    baseline: &[VegaDieTelemetry],
    samples: &[TelemetrySample],
    selected_registry_id: Option<u64>,
) -> Vec<BenchDieSummary> {
    let mut out = Vec::with_capacity(baseline.len());
    for base in baseline {
        let id = base.registry_id_dec;
        let mut vram_vals = Vec::new();
        let mut util_vals = Vec::new();
        let mut act_vals = Vec::new();
        let mut core_clk_vals = Vec::new();
        let mut mem_clk_vals = Vec::new();
        let mut power_vals = Vec::new();
        let mut temp_vals = Vec::new();

        let mut peak_vram = base.in_use_vram_bytes;
        let mut end_vram = base.in_use_vram_bytes;

        for s in samples {
            if let Some(d) = s.vega_dies.iter().find(|x| x.registry_id_dec == id) {
                if let Some(v) = d.in_use_vram_bytes {
                    vram_vals.push(v);
                    peak_vram = Some(peak_vram.map_or(v, |p| p.max(v)));
                    end_vram = Some(v);
                }
                if let Some(u) = d.device_utilization_pct {
                    util_vals.push(u);
                }
                if let Some(a) = d.gpu_activity_pct {
                    act_vals.push(a);
                }
                if let Some(c) = d.core_clock_mhz {
                    core_clk_vals.push(c);
                }
                if let Some(m) = d.mem_clock_mhz {
                    mem_clk_vals.push(m);
                }
                if let Some(p) = d.total_power_w {
                    power_vals.push(p);
                }
                if let Some(tc) = d.temperature_c {
                    temp_vals.push(tc);
                }
            }
        }

        let max_vram_delta_bytes = match (peak_vram, base.in_use_vram_bytes) {
            (Some(p), Some(b)) => Some(p as i64 - b as i64),
            _ => None,
        };

        out.push(BenchDieSummary {
            registry_id_hex: base.registry_id_hex.clone(),
            registry_id_dec: id,
            is_selected_device: selected_registry_id == Some(id),
            sample_count: vram_vals.len().max(util_vals.len()),
            baseline_vram_bytes: base.in_use_vram_bytes,
            peak_vram_bytes: peak_vram,
            end_vram_bytes: end_vram,
            max_vram_delta_bytes,
            device_utilization_pct: summarize_u64(&util_vals),
            gpu_activity_pct: summarize_u64(&act_vals),
            core_clock_mhz: summarize_u64(&core_clk_vals),
            mem_clock_mhz: summarize_u64(&mem_clk_vals),
            total_power_w: summarize_u64(&power_vals),
            temperature_c: summarize_u64(&temp_vals),
        });
    }
    out
}

/// Corroborate single-die GPU execution:
/// - Selected die must match `device_probe.registry_entry_id_dec`, exhibit positive VRAM delta (> 1 MB),
///   and non-zero peak utilization.
/// - Every other die must stay near-zero VRAM delta (<= 16 MB tolerance for OS WindowServer noise).
fn check_single_die_corroboration(dies: &[BenchDieSummary], backend_mode: &str) -> bool {
    if !is_gpu_backend(backend_mode) || dies.is_empty() {
        return true;
    }
    let Some(sel) = dies.iter().find(|d| d.is_selected_device) else {
        return false;
    };
    let sel_vram_ok = sel.max_vram_delta_bytes.is_some_and(|d| d > 1_048_576);
    let sel_util_ok = sel
        .device_utilization_pct
        .as_ref()
        .is_some_and(|u| u.max > 0.0);
    let others_quiet = dies
        .iter()
        .filter(|d| !d.is_selected_device)
        .all(|d| d.max_vram_delta_bytes.unwrap_or(0) <= 16 * 1_048_576);
    sel_vram_ok && sel_util_ok && others_quiet
}

pub fn run_benchmark(
    cfg: &BenchConfig,
    dataset: &ByteDataset,
    device: &Device,
    backend_mode: &str,
) -> Result<BenchReport, String> {
    if cfg.model.vocab_size == 0
        || cfg.model.max_seq_len == 0
        || cfg.model.n_layers == 0
        || cfg.model.d_model == 0
        || cfg.model.n_heads == 0
        || cfg.model.d_ff == 0
        || !cfg.model.d_model.is_multiple_of(cfg.model.n_heads)
    {
        return Err(format!("invalid model config: {:?}", cfg.model));
    }
    if cfg.data.batch_size == 0 || cfg.data.seq_len == 0 {
        return Err(format!(
            "batch_size ({}) and seq_len ({}) must be >= 1",
            cfg.data.batch_size, cfg.data.seq_len
        ));
    }
    if cfg.data.seq_len > cfg.model.max_seq_len {
        return Err(format!(
            "data.seq_len ({}) exceeds model.max_seq_len ({})",
            cfg.data.seq_len, cfg.model.max_seq_len
        ));
    }
    if cfg.warmup_steps == 0 {
        return Err("warmup_steps must be >= 1".into());
    }
    if cfg.steady_steps == 0 {
        return Err("steady_steps must be >= 1".into());
    }
    if cfg.max_steady_steps == 0 {
        return Err("max_steady_steps must be >= 1".into());
    }
    if !cfg.min_steady_secs.is_finite() || cfg.min_steady_secs < 0.0 {
        return Err(format!(
            "min_steady_secs must be finite and >= 0.0, got {}",
            cfg.min_steady_secs
        ));
    }
    if cfg.phase_steps == 0 {
        return Err("phase_steps must be >= 1".into());
    }
    if cfg.grad_accum_steps == 0 {
        return Err("grad_accum_steps must be >= 1".into());
    }
    cfg.model.validate();

    let device_probe = probe_device(
        device,
        backend_mode,
        if is_gpu_backend(backend_mode) {
            Some(cfg.gpu_index)
        } else {
            None
        },
    );

    // Capture clean idle baseline VRAM across all dies BEFORE model allocation.
    let baseline_dies = query_macos_vega_telemetry();

    let mut model = CausalLm::init_seeded(&cfg.model, device);
    let cache = CausalRuntimeCache::new(cfg.model.max_seq_len, device);
    let mut optim = GlobalClipAdamW::new_with_scaler(&cfg.optim, cfg.grad_scaler.clone());
    let mut sampler = TrainSampler::new(cfg.data.sampler_seed);

    model.audit_device_placement(device, true);
    let (total_params, decayed_params, no_decay_params) = model.param_summary();
    let mut num_param_tensors = 0usize;
    model.visit_named_params(|_, _| num_param_tensors += 1);
    let accum = cfg.grad_accum_steps;
    let targets_per_step = cfg.data.batch_size * cfg.data.seq_len * accum;
    let est_flops = estimate_step_matmul_flops(&cfg.model, cfg.data.batch_size, cfg.data.seq_len)
        * (accum as f64);

    device
        .sync()
        .map_err(|e| format!("post-init sync failed: {e:?}"))?;
    let burn_pool_after_init = snapshot_burn_pool(device);

    // -------------------------------------------------------------------------
    // Phase 1: Warmup (shader compilation, fusion plan caching, pool warmup)
    // -------------------------------------------------------------------------
    let mut initial_steps_trace = Vec::new();
    let trace_limit = cfg.warmup_steps.min(10);
    let tail_start = (cfg.warmup_steps / 2).max(1);
    let mut tail_timer_start: Option<Instant> = None;

    let warmup_t0 = Instant::now();
    for step in 1..=cfg.warmup_steps {
        if step == tail_start + 1 {
            device
                .sync()
                .map_err(|e| format!("warmup mid-sync failed: {e:?}"))?;
            tail_timer_start = Some(Instant::now());
        }
        let stats = run_bench_step(
            &mut model,
            &mut optim,
            &mut sampler,
            &dataset.train,
            &cache,
            device,
            cfg.data.batch_size,
            cfg.data.seq_len,
            accum,
            cfg.consume_grads,
            cfg.flush_after_step,
        )?;
        if step <= trace_limit {
            initial_steps_trace.push(InitialStepRecord {
                step,
                loss: stats.loss,
                pre_clip_grad_norm: (!stats.skipped_overflow
                    && stats.pre_clip_grad_norm.is_finite())
                .then_some(stats.pre_clip_grad_norm),
                clip_scale: stats.clip_scale,
                skipped_overflow: stats.skipped_overflow,
            });
        }
    }
    device
        .sync()
        .map_err(|e| format!("post-warmup sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }
    let warmup_elapsed_secs = warmup_t0.elapsed().as_secs_f64();
    let warmup_ms_per_step = (warmup_elapsed_secs * 1000.0) / (cfg.warmup_steps as f64);
    let warmup_tail_ms_per_step = if let Some(t_tail) = tail_timer_start {
        let tail_steps = cfg.warmup_steps - tail_start;
        (t_tail.elapsed().as_secs_f64() * 1000.0) / (tail_steps as f64)
    } else {
        warmup_ms_per_step
    };

    model.audit_device_placement(device, true);
    optim.audit_device_placement(device);
    let burn_pool_after_warmup = snapshot_burn_pool(device);

    // Choose steady-state step count so fast configs still run long enough for rich `ioreg` sampling,
    // while slow configs remain bounded.
    let effective_steady_steps = if cfg.min_steady_secs > 0.0 && warmup_tail_ms_per_step > 0.0 {
        let target_from_time =
            ((cfg.min_steady_secs * 1000.0) / warmup_tail_ms_per_step).ceil() as usize;
        target_from_time
            .max(cfg.steady_steps)
            .min(cfg.max_steady_steps.max(cfg.steady_steps))
    } else {
        cfg.steady_steps
    };

    // -------------------------------------------------------------------------
    // Phase 2: Uninterrupted Steady-State Throughput & Utilization Window
    // -------------------------------------------------------------------------
    device
        .sync()
        .map_err(|e| format!("pre-steady sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }
    reset_linear_accel_stats();
    let poll_interval = Duration::from_millis(cfg.poll_ms.max(50));
    let initial_delay = Duration::from_millis((cfg.poll_ms.max(50) / 2).max(50));
    let bg_sampler = BackgroundGpuSampler::start_after_delay(initial_delay, poll_interval);
    let steady_t0 = Instant::now();

    let mut steady_start_loss = 0.0_f32;
    let mut steady_end_loss = 0.0_f32;
    let mut steady_min_loss = f32::INFINITY;
    let mut steady_clip_triggered = 0usize;
    let mut steady_overflow_steps = 0usize;
    let mut steady_all_finite = true;

    for idx in 0..effective_steady_steps {
        let stats = run_bench_step(
            &mut model,
            &mut optim,
            &mut sampler,
            &dataset.train,
            &cache,
            device,
            cfg.data.batch_size,
            cfg.data.seq_len,
            accum,
            cfg.consume_grads,
            cfg.flush_after_step,
        )?;
        if stats.skipped_overflow {
            steady_overflow_steps += 1;
            if !stats.loss.is_finite() {
                steady_all_finite = false;
            }
        } else if !stats.loss.is_finite() || !stats.pre_clip_grad_norm.is_finite() {
            steady_all_finite = false;
        }
        if idx == 0 {
            steady_start_loss = stats.loss;
        }
        steady_end_loss = stats.loss;
        steady_min_loss = steady_min_loss.min(stats.loss);
        if stats.clip_scale < 1.0 {
            steady_clip_triggered += 1;
        }
    }
    device
        .sync()
        .map_err(|e| format!("post-steady sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }
    let steady_elapsed_secs = steady_t0.elapsed().as_secs_f64();
    let steady_linear_accel_stats = linear_accel_stats();
    let steady_ioreg_samples = bg_sampler.stop_and_collect();

    let burn_pool_after_steady = snapshot_burn_pool(device);
    model.audit_device_placement(device, true);
    optim.audit_device_placement(device);

    let steady_targets = (effective_steady_steps as u64) * (targets_per_step as u64);
    let steady_ms_per_step = (steady_elapsed_secs * 1000.0) / (effective_steady_steps as f64);
    let steady_targets_per_sec = (steady_targets as f64) / steady_elapsed_secs;
    let steady_achieved_matmul_tflops =
        (est_flops * (effective_steady_steps as f64)) / (steady_elapsed_secs * 1e12);

    let per_die_steady_summary = summarize_bench_dies(
        &baseline_dies,
        &steady_ioreg_samples,
        device_probe.registry_entry_id_dec,
    );
    let single_die_corroborated =
        check_single_die_corroboration(&per_die_steady_summary, backend_mode);

    // -------------------------------------------------------------------------
    // Phase 3: Phase-Synced Per-Stage Timing Window
    // -------------------------------------------------------------------------
    // Run `phase_warmup_steps` unmeasured phased steps first so introducing sync
    // boundaries compiles/warms its fusion plans BEFORE recording `per_step_phases`.
    device
        .sync()
        .map_err(|e| format!("pre-phase sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }
    for _ in 0..cfg.phase_warmup_steps {
        let _ = run_bench_step_phased(
            &mut model,
            &mut optim,
            &mut sampler,
            &dataset.train,
            &cache,
            device,
            cfg.data.batch_size,
            cfg.data.seq_len,
            accum,
            cfg.consume_grads,
            cfg.flush_after_step,
            None,
        )?;
    }

    let mut per_step_phases = Vec::with_capacity(cfg.phase_steps);
    let mut phase_clip_triggered = 0usize;
    let mut phase_all_finite = true;
    let mut clip_fused_into_adamw = cfg!(feature = "fusion");
    let base_step_num = cfg.warmup_steps + effective_steady_steps + cfg.phase_warmup_steps;

    for idx in 0..cfg.phase_steps {
        let step_num = base_step_num + idx + 1;
        let (stats, data_h2d_ms, forward_ms, backward_ms, opt_timing) = run_bench_step_phased(
            &mut model,
            &mut optim,
            &mut sampler,
            &dataset.train,
            &cache,
            device,
            cfg.data.batch_size,
            cfg.data.seq_len,
            accum,
            cfg.consume_grads,
            cfg.flush_after_step,
            None,
        )?;
        clip_fused_into_adamw = opt_timing.clip_fused_into_adamw;

        if stats.skipped_overflow {
            if !stats.loss.is_finite() {
                phase_all_finite = false;
            }
        } else if !stats.loss.is_finite() || !stats.pre_clip_grad_norm.is_finite() {
            phase_all_finite = false;
        }
        if stats.clip_scale < 1.0 {
            phase_clip_triggered += 1;
        }
        let total_phased_ms = data_h2d_ms
            + forward_ms
            + backward_ms
            + opt_timing.global_norm_clip_ms
            + opt_timing.adamw_ms;
        per_step_phases.push(StepPhaseTiming {
            step: step_num,
            data_h2d_ms,
            forward_ms,
            backward_ms,
            global_norm_ms: opt_timing.global_norm_ms,
            clip_scale_ms: opt_timing.clip_scale_ms,
            global_norm_clip_ms: opt_timing.global_norm_clip_ms,
            adamw_ms: opt_timing.adamw_ms,
            total_phased_ms,
            loss: stats.loss,
            pre_clip_grad_norm: (!stats.skipped_overflow && stats.pre_clip_grad_norm.is_finite())
                .then_some(stats.pre_clip_grad_norm),
            clip_scale: stats.clip_scale,
            skipped_overflow: stats.skipped_overflow,
        });
    }

    model.audit_device_placement(device, true);
    optim.audit_device_placement(device);
    let burn_pool_after_phase = snapshot_burn_pool(device);

    // -------------------------------------------------------------------------
    // Optional Phase 4: Hardware Metal Command Buffer Timeline Trace (T5a)
    // -------------------------------------------------------------------------
    let metal_trace =
        if cfg.metal_trace_steps > 0 && metal_trace_supported() && backend_mode == "wgpu" {
            let trace_steady_steps = cfg.metal_trace_steps;
            device
                .sync()
                .map_err(|e| format!("pre-trace steady sync failed: {e:?}"))?;
            if skip_empty_submits() {
                wait_all_wgpu_metal_last_cbs()?;
            }
            start_metal_trace_capture();
            let tr_t0 = Instant::now();
            for idx in 0..trace_steady_steps {
                set_trace_context((idx + 1) as u32, TracePhase::Steady);
                let _ = run_bench_step(
                    &mut model,
                    &mut optim,
                    &mut sampler,
                    &dataset.train,
                    &cache,
                    device,
                    cfg.data.batch_size,
                    cfg.data.seq_len,
                    accum,
                    cfg.consume_grads,
                    cfg.flush_after_step,
                )?;
            }
            device
                .sync()
                .map_err(|e| format!("post-trace steady sync failed: {e:?}"))?;
            if skip_empty_submits() {
                wait_all_wgpu_metal_last_cbs()?;
            }
            let traced_steady_wall_ms = tr_t0.elapsed().as_secs_f64() * 1000.0;
            let steady_records = stop_metal_trace_capture_and_take();

            // Capture 2 phased steps with per-stage tags for stage-by-stage GPU attribution.
            let trace_phased_steps = 2usize;
            device
                .sync()
                .map_err(|e| format!("pre-trace phased sync failed: {e:?}"))?;
            if skip_empty_submits() {
                wait_all_wgpu_metal_last_cbs()?;
            }
            start_metal_trace_capture();
            let ph_t0 = Instant::now();
            let mut stage_wall_ms = [0.0_f64; 5]; // h2d, fwd, bwd, norm, adamw
            for idx in 0..trace_phased_steps {
                let step_id = (idx + 1) as u32;
                let (_, h2d_ms, fwd_ms, bwd_ms, opt_t) = run_bench_step_phased(
                    &mut model,
                    &mut optim,
                    &mut sampler,
                    &dataset.train,
                    &cache,
                    device,
                    cfg.data.batch_size,
                    cfg.data.seq_len,
                    accum,
                    cfg.consume_grads,
                    cfg.flush_after_step,
                    Some(step_id),
                )?;
                stage_wall_ms[0] += h2d_ms;
                stage_wall_ms[1] += fwd_ms;
                stage_wall_ms[2] += bwd_ms;
                stage_wall_ms[3] += opt_t.global_norm_clip_ms;
                stage_wall_ms[4] += opt_t.adamw_ms;
            }
            device
                .sync()
                .map_err(|e| format!("post-trace phased sync failed: {e:?}"))?;
            if skip_empty_submits() {
                wait_all_wgpu_metal_last_cbs()?;
            }
            let traced_phased_wall_ms = ph_t0.elapsed().as_secs_f64() * 1000.0;
            let phased_records = stop_metal_trace_capture_and_take();

            let traced_steady_ms_per_step = traced_steady_wall_ms / (trace_steady_steps as f64);
            let tracing_overhead_ms_per_step = traced_steady_ms_per_step - steady_ms_per_step;
            let tracing_overhead_pct = if steady_ms_per_step > 0.0 {
                (tracing_overhead_ms_per_step / steady_ms_per_step) * 100.0
            } else {
                0.0
            };

            let steady_summary = summarize_window(
                "steady_traced",
                &steady_records,
                trace_steady_steps,
                traced_steady_wall_ms,
            );
            let phased_summary = summarize_window(
                "phased_traced",
                &phased_records,
                trace_phased_steps,
                traced_phased_wall_ms,
            );

            let stage_specs = [
                ("h2d", stage_wall_ms[0]),
                ("forward", stage_wall_ms[1]),
                ("backward", stage_wall_ms[2]),
                ("global_norm", stage_wall_ms[3]),
                ("adamw", stage_wall_ms[4]),
            ];
            let mut phased_by_stage = Vec::new();
            for (stage_name, stage_wall) in stage_specs {
                let filtered: Vec<_> = phased_records
                    .iter()
                    .filter(|r| r.phase == stage_name)
                    .cloned()
                    .collect();
                phased_by_stage.push(summarize_window(
                    stage_name,
                    &filtered,
                    trace_phased_steps,
                    stage_wall,
                ));
            }

            let sample_steady_idx = ((trace_steady_steps / 2).max(1)) as u32;
            let sample_steady_recs: Vec<_> = steady_records
                .iter()
                .filter(|r| r.step_idx == sample_steady_idx)
                .cloned()
                .collect();
            let sample_phased_idx = trace_phased_steps as u32;
            let sample_phased_recs: Vec<_> = phased_records
                .iter()
                .filter(|r| r.step_idx == sample_phased_idx)
                .cloned()
                .collect();

            Some(MetalTraceReport {
                uninstrumented_steady_ms_per_step: steady_ms_per_step,
                traced_steady_ms_per_step,
                tracing_overhead_ms_per_step,
                tracing_overhead_pct,
                steady_summary,
                phased_summary,
                phased_by_stage,
                sample_steady_step_idx: sample_steady_idx,
                sample_steady_step_events: build_relative_events(&sample_steady_recs),
                sample_phased_step_idx: sample_phased_idx,
                sample_phased_step_events: build_relative_events(&sample_phased_recs),
            })
        } else {
            None
        };

    let totals: Vec<f64> = per_step_phases.iter().map(|p| p.total_phased_ms).collect();
    let total_stats = summarize_f64(&totals).expect("phase_steps >= 1");
    let total_phased_mean_ms = total_stats.mean;
    let total_phased_median_ms = total_stats.median;
    let make_entry = |name: &str, vals: Vec<f64>| -> PhaseBreakdownEntry {
        let stats = summarize_f64(&vals).expect("phase_steps >= 1");
        let pct = if total_phased_mean_ms > 0.0 {
            (stats.mean / total_phased_mean_ms) * 100.0
        } else {
            0.0
        };
        PhaseBreakdownEntry {
            phase: name.to_string(),
            stats,
            pct_of_phased_total: pct,
        }
    };

    let phase_breakdown = vec![
        make_entry(
            "data_h2d",
            per_step_phases.iter().map(|p| p.data_h2d_ms).collect(),
        ),
        make_entry(
            "forward",
            per_step_phases.iter().map(|p| p.forward_ms).collect(),
        ),
        make_entry(
            "backward",
            per_step_phases.iter().map(|p| p.backward_ms).collect(),
        ),
        make_entry(
            "global_norm_readback",
            per_step_phases.iter().map(|p| p.global_norm_ms).collect(),
        ),
        make_entry(
            "clip_scale",
            per_step_phases.iter().map(|p| p.clip_scale_ms).collect(),
        ),
        make_entry(
            "global_norm_clip",
            per_step_phases
                .iter()
                .map(|p| p.global_norm_clip_ms)
                .collect(),
        ),
        make_entry(
            "adamw",
            per_step_phases.iter().map(|p| p.adamw_ms).collect(),
        ),
        make_entry("total_phased", totals),
    ];

    let phase_sync_overhead_ms = total_phased_mean_ms - steady_ms_per_step;
    let phase_sync_overhead_pct = if steady_ms_per_step > 0.0 {
        (phase_sync_overhead_ms / steady_ms_per_step) * 100.0
    } else {
        0.0
    };

    Ok(BenchReport {
        config: cfg.clone(),
        device_probe,
        total_params,
        decayed_params,
        no_decay_params,
        num_param_tensors,
        targets_per_step,
        estimated_matmul_flops_per_step: est_flops,
        warmup_steps: cfg.warmup_steps,
        warmup_elapsed_secs,
        warmup_ms_per_step,
        warmup_tail_ms_per_step,
        initial_steps_trace,
        steady_steps: effective_steady_steps,
        steady_targets,
        steady_elapsed_secs,
        steady_ms_per_step,
        steady_targets_per_sec,
        steady_achieved_matmul_tflops,
        steady_start_loss,
        steady_end_loss,
        steady_min_loss,
        steady_clip_triggered_steps: steady_clip_triggered,
        steady_all_finite,
        steady_overflow_steps,
        final_loss_scale: optim.current_loss_scale(),
        steady_linear_accel_stats,
        phase_warmup_steps: cfg.phase_warmup_steps,
        phase_steps: cfg.phase_steps,
        phase_clip_triggered_steps: phase_clip_triggered,
        phase_all_finite,
        clip_fused_into_adamw,
        phase_breakdown,
        total_phased_mean_ms,
        total_phased_median_ms,
        phase_sync_overhead_ms,
        phase_sync_overhead_pct,
        per_step_phases,
        device_placement_audit_passed: true,
        burn_pool_after_init,
        burn_pool_after_warmup,
        burn_pool_after_steady,
        burn_pool_after_phase,
        steady_ioreg_sample_count: steady_ioreg_samples.len(),
        per_die_steady_summary,
        single_die_corroborated,
        steady_ioreg_samples,
        metal_trace,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_bench_step(
    model: &mut CausalLm,
    optim: &mut GlobalClipAdamW,
    sampler: &mut TrainSampler,
    train_bytes: &[u8],
    cache: &CausalRuntimeCache,
    device: &Device,
    batch_size: usize,
    seq_len: usize,
    grad_accum_steps: usize,
    consume_grads: bool,
    flush_after_step: bool,
) -> Result<StepStats, String> {
    if grad_accum_steps == 1 {
        let batch = sampler.next_batch(train_bytes, batch_size, seq_len);
        let (x, y) = batch.to_tensors(device);
        let loss = model.forward_loss_only(x, y, cache);
        let loss_inner = loss.clone().inner();
        let grads = optim.scale_loss(loss).backward();
        return if consume_grads {
            optim.step_with_loss_consuming(model, loss_inner, grads, device, flush_after_step)
        } else {
            let st = optim.step_with_loss(model, loss_inner, &grads)?;
            if flush_after_step {
                device
                    .flush()
                    .map_err(|e| format!("post-step device flush failed: {e:?}"))?;
            }
            Ok(st)
        };
    }

    let mut acc = GradAccumulator::new();
    let mut loss_sum: Option<burn::tensor::Tensor<1>> = None;
    for mb in 0..grad_accum_steps {
        let batch = sampler.next_batch(train_bytes, batch_size, seq_len);
        let (x, y) = batch.to_tensors(device);
        let loss = model.forward_loss_only(x, y, cache);
        // Detach scalar loss from the autodiff tape BEFORE backward so moving `loss`
        // into `.backward()` releases 100% of this microbatch's saved activations!
        let loss_inner = loss.clone().inner();
        let grads = optim
            .scale_loss_for_accum(loss, grad_accum_steps)
            .backward();
        if consume_grads {
            acc.accumulate_consuming(model, grads);
        } else {
            acc.accumulate_borrowing(model, &grads);
            drop(grads);
        }
        loss_sum = Some(match loss_sum.take() {
            Some(s) => s + loss_inner,
            None => loss_inner,
        });
        if mb + 1 < grad_accum_steps {
            // Drain this microbatch on GPU so Metal CB completion handlers release its
            // pinned activation slices back into CubeCL's pool before the next microbatch.
            device
                .sync()
                .map_err(|e| format!("inter-microbatch device sync failed: {e:?}"))?;
            if skip_empty_submits() {
                wait_all_wgpu_metal_last_cbs()?;
            }
        } else if flush_after_step {
            device
                .flush()
                .map_err(|e| format!("post-microbatch device flush failed: {e:?}"))?;
        }
    }
    let mean_loss = loss_sum
        .expect("grad_accum_steps >= 1")
        .mul_scalar(1.0_f32 / (grad_accum_steps as f32));
    optim.step_with_extracted_grads(
        model,
        mean_loss,
        acc.into_grads(),
        Some(device),
        flush_after_step,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_bench_step_phased(
    model: &mut CausalLm,
    optim: &mut GlobalClipAdamW,
    sampler: &mut TrainSampler,
    train_bytes: &[u8],
    cache: &CausalRuntimeCache,
    device: &Device,
    batch_size: usize,
    seq_len: usize,
    grad_accum_steps: usize,
    consume_grads: bool,
    flush_after_step: bool,
    trace_step_id: Option<u32>,
) -> Result<(StepStats, f64, f64, f64, PhasedOptimTiming), String> {
    let mut data_h2d_ms = 0.0_f64;
    let mut forward_ms = 0.0_f64;
    let mut backward_ms = 0.0_f64;
    let mut acc = GradAccumulator::new();
    let mut loss_sum: Option<burn::tensor::Tensor<1>> = None;

    for _ in 0..grad_accum_steps {
        let batch = sampler.next_batch(train_bytes, batch_size, seq_len);

        if let Some(sid) = trace_step_id {
            set_trace_context(sid, TracePhase::H2d);
        }
        let t_h2d = Instant::now();
        let (x, y) = batch.to_tensors(device);
        device
            .sync()
            .map_err(|e| format!("post-h2d sync failed: {e:?}"))?;
        data_h2d_ms += t_h2d.elapsed().as_secs_f64() * 1000.0;

        if let Some(sid) = trace_step_id {
            set_trace_context(sid, TracePhase::Forward);
        }
        let t_fwd = Instant::now();
        let loss = model.forward_loss_only(x, y, cache);
        device
            .sync()
            .map_err(|e| format!("post-forward sync failed: {e:?}"))?;
        if skip_empty_submits() {
            wait_all_wgpu_metal_last_cbs()?;
        }
        forward_ms += t_fwd.elapsed().as_secs_f64() * 1000.0;

        if let Some(sid) = trace_step_id {
            set_trace_context(sid, TracePhase::Backward);
        }
        let t_bwd = Instant::now();
        if grad_accum_steps > 1 {
            let loss_inner = loss.clone().inner();
            let grads = optim
                .scale_loss_for_accum(loss, grad_accum_steps)
                .backward();
            if consume_grads {
                acc.accumulate_consuming(model, grads);
            } else {
                acc.accumulate_borrowing(model, &grads);
                drop(grads);
            }
            loss_sum = Some(match loss_sum.take() {
                Some(s) => s + loss_inner,
                None => loss_inner,
            });
            if flush_after_step {
                device
                    .flush()
                    .map_err(|e| format!("post-microbatch device flush failed: {e:?}"))?;
            }
        } else {
            let loss_inner = loss.clone().inner();
            let grads = optim.scale_loss(loss).backward();
            device
                .sync()
                .map_err(|e| format!("post-backward sync failed: {e:?}"))?;
            if skip_empty_submits() {
                wait_all_wgpu_metal_last_cbs()?;
            }
            backward_ms += t_bwd.elapsed().as_secs_f64() * 1000.0;
            if let Some(sid) = trace_step_id {
                set_trace_context(sid, TracePhase::GlobalNorm);
            }
            let (stats, opt_timing) = optim.step_with_loss_phased_opts(
                model,
                loss_inner,
                grads,
                device,
                consume_grads,
                flush_after_step,
            )?;
            return Ok((stats, data_h2d_ms, forward_ms, backward_ms, opt_timing));
        }
        device
            .sync()
            .map_err(|e| format!("post-backward sync failed: {e:?}"))?;
        if skip_empty_submits() {
            wait_all_wgpu_metal_last_cbs()?;
        }
        backward_ms += t_bwd.elapsed().as_secs_f64() * 1000.0;
    }

    let mean_loss = loss_sum
        .expect("grad_accum_steps >= 1")
        .mul_scalar(1.0_f32 / (grad_accum_steps as f32));
    if let Some(sid) = trace_step_id {
        set_trace_context(sid, TracePhase::GlobalNorm);
    }
    let (stats, opt_timing) = optim.step_with_extracted_grads_phased(
        model,
        mean_loss,
        acc.into_grads(),
        device,
        flush_after_step,
        None,
    )?;
    Ok((stats, data_h2d_ms, forward_ms, backward_ms, opt_timing))
}
