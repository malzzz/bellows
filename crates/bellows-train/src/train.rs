use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use crate::checkpoint::{load_checkpoint, save_checkpoint};
use crate::checks::{RestartReference, RestartStepRecord};
use crate::config::{CheckpointPolicy, TrainConfig};
use crate::data::{BaselineScore, ByteDataset, TrainSampler, baseline_from_nll, sha256_hex};
use crate::generate::{GreedySample, generate_greedy};
use crate::model::{CausalLm, CausalRuntimeCache};
use crate::optim::{
    GlobalClipAdamW, GradAccumulator, extract_grads_borrowing, extract_grads_consuming,
};
use crate::telemetry::{
    BackgroundGpuSampler, BurnPoolSnapshot, DeviceProbeInfo, TelemetrySample, probe_device,
    query_macos_vega_telemetry, snapshot_burn_pool,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalPoint {
    pub step: usize,
    pub targets_processed: u64,
    pub val_targets: usize,
    pub total_nll_nats: f64,
    pub mean_nats_per_byte: f64,
    pub bits_per_byte: f64,
    pub perplexity: f64,
    pub eval_wall_secs: f64,
    #[serde(default)]
    pub elapsed_train_secs: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimingBlock {
    pub block_index: usize,
    pub start_step: usize,
    pub end_step: usize,
    pub num_steps: usize,
    pub targets: u64,
    pub elapsed_secs: f64,
    pub ms_per_step: f64,
    pub tokens_per_sec: f64,
    pub is_warmup: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub label: String,
    pub step: usize,
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DieSummary {
    pub registry_id_hex: String,
    pub registry_id_dec: u64,
    pub baseline_vram_bytes: Option<u64>,
    pub peak_vram_bytes: Option<u64>,
    pub max_vram_delta_bytes: Option<i64>,
    pub peak_device_utilization_pct: Option<u64>,
    pub peak_gpu_activity_pct: Option<u64>,
    pub peak_power_w: Option<u64>,
    pub end_vram_bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunSummary {
    pub config: TrainConfig,
    pub device_probe: DeviceProbeInfo,
    pub total_params: usize,
    pub decayed_params: usize,
    pub no_decay_params: usize,
    pub targets_processed: u64,
    pub total_wall_secs: f64,
    pub pure_train_steps_wall_secs: f64,
    pub warmup_block: Option<TimingBlock>,
    pub steady_state_blocks: Vec<TimingBlock>,
    pub steady_state_mean_ms_per_step: f64,
    pub steady_state_mean_tokens_per_sec: f64,
    pub steady_state_total_targets: u64,
    pub steady_state_total_secs: f64,
    pub peak_burn_pool_in_use_bytes: Option<u64>,
    pub peak_burn_pool_reserved_bytes: Option<u64>,
    pub per_die_summary: Vec<DieSummary>,
    pub uniform_baseline: BaselineScore,
    pub unigram_baseline: BaselineScore,
    pub eval_curve: Vec<EvalPoint>,
    pub init_val: EvalPoint,
    pub best_val: EvalPoint,
    pub final_val: EvalPoint,
    pub checkpoints: Vec<CheckpointRecord>,
    pub samples: Vec<GreedySample>,
    #[serde(default)]
    pub overflow_steps: usize,
    #[serde(default)]
    pub final_loss_scale: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_target_val_bpb_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_to_target_val_bpb: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets_to_target_val_bpb: Option<u64>,
}

/// Evaluate the model on ALL frozen validation windows without autodiff or updates.
/// Accumulates exact total NLL in FP64 across all `val_windows * seq_len` targets.
pub fn evaluate_validation(
    model: &CausalLm,
    dataset: &ByteDataset,
    batch_size: usize,
    eval_device: &Device,
    eval_cache: &CausalRuntimeCache,
    step: usize,
    targets_processed: u64,
) -> Result<EvalPoint, String> {
    let t0 = Instant::now();
    let valid_model = model.clone().valid();
    let ce = CrossEntropyLossConfig::new().init(eval_device);
    let val_batches = dataset.val_batches(batch_size);

    let mut total_nll_nats = 0.0_f64;
    let mut total_targets = 0usize;

    for batch in &val_batches {
        let (x, y) = batch.to_tensors(eval_device);
        let [b, t] = x.dims();
        let logits = valid_model.forward(x, eval_cache);
        let logits_flat = logits.reshape([b * t, model.config.vocab_size]);
        let targets_flat = y.reshape([b * t]);
        let mean_loss = ce.forward(logits_flat, targets_flat).into_scalar::<f32>();
        if !mean_loss.is_finite() {
            return Err(format!(
                "non-finite validation loss at step {step}: {mean_loss}"
            ));
        }
        let n = batch.num_targets();
        total_nll_nats += (mean_loss as f64) * (n as f64);
        total_targets += n;
    }
    eval_device
        .sync()
        .map_err(|e| format!("eval device sync failed: {e:?}"))?;

    assert_eq!(
        total_targets,
        dataset.total_val_targets(),
        "validation target count mismatch"
    );
    let score = baseline_from_nll("val", total_targets, total_nll_nats);
    Ok(EvalPoint {
        step,
        targets_processed,
        val_targets: total_targets,
        total_nll_nats: score.total_nll_nats,
        mean_nats_per_byte: score.mean_nats_per_byte,
        bits_per_byte: score.bits_per_byte,
        perplexity: score.perplexity,
        eval_wall_secs: t0.elapsed().as_secs_f64(),
        elapsed_train_secs: 0.0,
    })
}

fn file_size(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn summarize_dies(
    baseline: &[crate::telemetry::VegaDieTelemetry],
    samples: &[TelemetrySample],
) -> Vec<DieSummary> {
    let mut out = Vec::new();
    for base in baseline {
        let id = base.registry_id_dec;
        let mut peak_vram = base.in_use_vram_bytes;
        let mut peak_util = base.device_utilization_pct;
        let mut peak_act = base.gpu_activity_pct;
        let mut peak_pow = base.total_power_w;
        let mut end_vram = base.in_use_vram_bytes;

        for s in samples {
            if let Some(d) = s.vega_dies.iter().find(|x| x.registry_id_dec == id) {
                if let Some(v) = d.in_use_vram_bytes {
                    peak_vram = Some(peak_vram.map_or(v, |p| p.max(v)));
                    end_vram = Some(v);
                }
                if let Some(u) = d.device_utilization_pct {
                    peak_util = Some(peak_util.map_or(u, |p| p.max(u)));
                }
                if let Some(a) = d.gpu_activity_pct {
                    peak_act = Some(peak_act.map_or(a, |p| p.max(a)));
                }
                if let Some(p) = d.total_power_w {
                    peak_pow = Some(peak_pow.map_or(p, |mx| mx.max(p)));
                }
            }
        }
        let max_vram_delta_bytes = match (peak_vram, base.in_use_vram_bytes) {
            (Some(p), Some(b)) => Some(p as i64 - b as i64),
            _ => None,
        };
        out.push(DieSummary {
            registry_id_hex: base.registry_id_hex.clone(),
            registry_id_dec: id,
            baseline_vram_bytes: base.in_use_vram_bytes,
            peak_vram_bytes: peak_vram,
            max_vram_delta_bytes,
            peak_device_utilization_pct: peak_util,
            peak_gpu_activity_pct: peak_act,
            peak_power_w: peak_pow,
            end_vram_bytes: end_vram,
        });
    }
    out
}

/// Returns true iff the 50-step window `[start_step ..= start_step + block_len - 1]` has zero
/// validation, checkpointing, restart replay, or telemetry interruptions on any step inside
/// the timer (note: the timer stops at `end_step` BEFORE end-of-step eval/checkpoint/telemetry,
/// while replay steps are strictly excluded from all positions of a timed block).
pub fn is_clean_timing_block(start_step: usize, block_len: usize, cfg: &TrainConfig) -> bool {
    if block_len == 0 || start_step == 0 {
        return false;
    }
    let end_step = start_step + block_len - 1;
    if end_step > cfg.total_steps {
        return false;
    }
    let in_replay = |s: usize| {
        cfg.restart_checkpoint_step > 0
            && s > cfg.restart_checkpoint_step
            && s <= cfg.restart_checkpoint_step + cfg.restart_replay_steps
    };
    if in_replay(start_step) || in_replay(end_step) {
        return false;
    }
    for s in start_step..end_step {
        if in_replay(s) {
            return false;
        }
        if cfg.eval_interval > 0 && s % cfg.eval_interval == 0 {
            return false;
        }
        if cfg.restart_checkpoint_step > 0 && s == cfg.restart_checkpoint_step {
            return false;
        }
        if s % 50 == 0 {
            return false;
        }
    }
    true
}

/// Select non-overlapping steady-state timing block start steps after the initial warm-up block.
pub fn select_steady_state_starts(
    start_step: usize,
    block_len: usize,
    cfg: &TrainConfig,
) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut cand = start_step + block_len + 1;
    while cand + block_len - 1 <= cfg.total_steps {
        if is_clean_timing_block(cand, block_len, cfg) {
            starts.push(cand);
            cand += block_len;
        } else {
            cand += 1;
        }
    }
    starts
}

/// Main training run (or resumed run from checkpoint).
/// Automatically enables deterministic gradient consumption + post-step flush when `fusion`
/// is active so real training runs avoid `burn-fusion`'s `HashMap::drop` cache-thrashing path,
/// while preserving T0's exact unfused step loop when `fusion` is off.
pub fn run_training(
    cfg: &TrainConfig,
    dataset: &ByteDataset,
    device: &Device,
    mode_label: &str,
    out_dir: &Path,
    resume_from: Option<&Path>,
) -> Result<RunSummary, String> {
    run_training_with_options(
        cfg,
        dataset,
        device,
        mode_label,
        out_dir,
        resume_from,
        cfg!(feature = "fusion"),
        cfg!(feature = "fusion"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_training_with_options(
    cfg: &TrainConfig,
    dataset: &ByteDataset,
    device: &Device,
    mode_label: &str,
    out_dir: &Path,
    resume_from: Option<&Path>,
    consume_grads: bool,
    flush_after_step: bool,
) -> Result<RunSummary, String> {
    let run_t0 = Instant::now();
    if cfg.grad_accum_steps == 0 {
        return Err("grad_accum_steps must be >= 1".into());
    }
    let save_restart_ref =
        cfg.save_checkpoints == CheckpointPolicy::All && cfg.restart_checkpoint_step > 0;

    // Validate resume checkpoint BEFORE creating output files or starting background telemetry.
    let loaded_resume = if let Some(ckpt_path) = resume_from {
        let ckpt = load_checkpoint(ckpt_path)?;
        if !ckpt.meta.has_optimizer_state
            || (ckpt.meta.optimizer_step > 0 && ckpt.adam_states.is_empty())
        {
            return Err("cannot resume training from weights-only checkpoint".into());
        }
        if ckpt.meta.model_config != cfg.model {
            return Err("model_config mismatch on resume".into());
        }
        if ckpt.meta.optim_config.as_ref() != Some(&cfg.optim) {
            return Err("optim_config mismatch on resume".into());
        }
        if ckpt.meta.dataset_fingerprint.as_ref() != Some(&dataset.fingerprint) {
            return Err("dataset_fingerprint mismatch on resume".into());
        }
        let ckpt_overflows = ckpt
            .meta
            .grad_scaler_state
            .as_ref()
            .map(|s| s.overflow_steps)
            .unwrap_or(0);
        if ckpt.meta.step != ckpt.meta.optimizer_step + ckpt_overflows {
            return Err(format!(
                "checkpoint step ({}) != optimizer_step ({}) + overflow_steps ({}) on resume",
                ckpt.meta.step, ckpt.meta.optimizer_step, ckpt_overflows
            ));
        }
        if ckpt.meta.step >= cfg.total_steps {
            return Err(format!(
                "cannot resume: checkpoint step ({}) >= requested total_steps ({})",
                ckpt.meta.step, cfg.total_steps
            ));
        }
        if ckpt.meta.sampler_state.is_none() {
            return Err("missing sampler_state in checkpoint".to_string());
        }
        Some(ckpt)
    } else {
        None
    };

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let ckpt_dir = out_dir.join("checkpoints");
    if cfg.save_checkpoints != CheckpointPolicy::None {
        fs::create_dir_all(&ckpt_dir)
            .map_err(|e| format!("failed to create checkpoints dir: {e}"))?;
    }

    let eval_device = device.clone().without_autodiff();
    let device_probe = probe_device(
        device,
        mode_label,
        if crate::telemetry::is_gpu_backend(mode_label) {
            Some(cfg.gpu_index)
        } else {
            None
        },
    );
    println!(
        "device_probe={}",
        serde_json::to_string(&device_probe).unwrap()
    );

    // Capture baseline idle per-die VRAM/utilization before model allocation.
    let baseline_dies = query_macos_vega_telemetry();
    let bg_sampler = BackgroundGpuSampler::start(Duration::from_millis(500));

    let train_cache = CausalRuntimeCache::new(cfg.model.max_seq_len, device);
    let eval_cache = CausalRuntimeCache::new(cfg.model.max_seq_len, &eval_device);

    let (
        mut model,
        mut optim,
        mut sampler,
        start_step,
        mut targets_processed,
        mut best_val_nats,
        mut best_val_step,
    ) = if let Some(ckpt) = loaded_resume {
        let model = CausalLm::from_host_weights(&cfg.model, &ckpt.weights, device);
        let mut optim = GlobalClipAdamW::new_with_scaler(&cfg.optim, cfg.grad_scaler.clone());
        optim.load_host_states(
            ckpt.meta.optimizer_step,
            &ckpt.adam_states,
            &ckpt.weights,
            device,
        )?;
        optim.restore_scaler(
            ckpt.meta.grad_scaler_config.clone(),
            ckpt.meta.grad_scaler_state.clone(),
        );
        let sampler = TrainSampler::from_state(ckpt.meta.sampler_state.unwrap());
        (
            model,
            optim,
            sampler,
            ckpt.meta.step,
            ckpt.meta.targets_processed,
            ckpt.meta.best_val_nats.unwrap_or(f64::INFINITY),
            ckpt.meta.best_val_step.unwrap_or(0),
        )
    } else {
        let model = CausalLm::init_seeded(&cfg.model, device);
        let optim = GlobalClipAdamW::new_with_scaler(&cfg.optim, cfg.grad_scaler.clone());
        let sampler = TrainSampler::new(cfg.data.sampler_seed);
        (model, optim, sampler, 0usize, 0u64, f64::INFINITY, 0usize)
    };

    model.audit_device_placement(device, true);
    let (total_params, decayed_params, no_decay_params) = model.param_summary();
    println!(
        "model params: total={total_params} decayed={decayed_params} no_decay={no_decay_params}"
    );

    // Save config and dataset manifest into out_dir.
    fs::write(
        out_dir.join("config.json"),
        serde_json::to_string_pretty(cfg).unwrap(),
    )
    .map_err(|e| format!("failed to write config.json: {e}"))?;
    let manifest = dataset.manifest();
    fs::write(
        out_dir.join("dataset_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .map_err(|e| format!("failed to write dataset_manifest.json: {e}"))?;

    let mut steps_csv = BufWriter::new(
        File::create(out_dir.join("train_steps.csv"))
            .map_err(|e| format!("failed to create train_steps.csv: {e}"))?,
    );
    writeln!(
        steps_csv,
        "step,targets_processed,loss,pre_clip_grad_norm,clip_scale,lr,step_ms"
    )
    .unwrap();
    let mut metrics_jsonl = BufWriter::new(
        File::create(out_dir.join("metrics.jsonl"))
            .map_err(|e| format!("failed to create metrics.jsonl: {e}"))?,
    );

    let mut checkpoints: Vec<CheckpointRecord> = Vec::new();
    let mut eval_curve: Vec<EvalPoint> = Vec::new();
    let mut samples: Vec<GreedySample> = Vec::new();
    let mut telemetry_points: Vec<TelemetrySample> = Vec::new();
    let mut peak_pool_in_use: Option<u64> = None;
    let mut peak_pool_reserved: Option<u64> = None;

    let mut record_telemetry = |label: &str| {
        let pool: Option<BurnPoolSnapshot> = snapshot_burn_pool(device);
        if let Some(ref p) = pool {
            peak_pool_in_use =
                Some(peak_pool_in_use.map_or(p.bytes_in_use, |m| m.max(p.bytes_in_use)));
            peak_pool_reserved =
                Some(peak_pool_reserved.map_or(p.bytes_reserved, |m| m.max(p.bytes_reserved)));
        }
        telemetry_points.push(TelemetrySample {
            elapsed_secs: run_t0.elapsed().as_secs_f64(),
            label: label.to_string(),
            burn_pool: pool,
            vega_dies: query_macos_vega_telemetry(),
        });
    };

    record_telemetry("after_model_init");

    // Step 0 evaluation & before-training greedy sample (if fresh run).
    let init_val = evaluate_validation(
        &model,
        dataset,
        cfg.data.batch_size,
        &eval_device,
        &eval_cache,
        start_step,
        targets_processed,
    )?;
    println!(
        "[eval] step={:>4} targets={:>7} val_nats={:.6} val_bpb={:.6} val_ppl={:.3} ({:.2}s)",
        init_val.step,
        init_val.targets_processed,
        init_val.mean_nats_per_byte,
        init_val.bits_per_byte,
        init_val.perplexity,
        init_val.eval_wall_secs
    );
    writeln!(
        metrics_jsonl,
        "{}",
        serde_json::json!({ "event": "eval", "data": &init_val })
    )
    .unwrap();
    eval_curve.push(init_val.clone());

    let mut best_val_point = if init_val.mean_nats_per_byte <= best_val_nats {
        best_val_nats = init_val.mean_nats_per_byte;
        best_val_step = init_val.step;
        if cfg.save_checkpoints == CheckpointPolicy::All {
            let best_path = ckpt_dir.join("best.ckpt");
            let sha = save_checkpoint(
                &best_path,
                &model,
                Some(&optim),
                Some(cfg),
                Some(&sampler.state),
                Some(&dataset.fingerprint),
                start_step,
                targets_processed,
                Some(best_val_nats),
                Some(best_val_step),
            )?;
            checkpoints.push(CheckpointRecord {
                label: "best".to_string(),
                step: start_step,
                path: best_path.display().to_string(),
                sha256: sha,
                size_bytes: file_size(&best_path),
            });
        }
        init_val.clone()
    } else {
        let val_targets = dataset.total_val_targets();
        let score = baseline_from_nll("val", val_targets, best_val_nats * (val_targets as f64));
        EvalPoint {
            step: best_val_step,
            targets_processed: (best_val_step as u64)
                * ((cfg.data.batch_size * cfg.data.seq_len * cfg.grad_accum_steps) as u64),
            val_targets,
            total_nll_nats: score.total_nll_nats,
            mean_nats_per_byte: score.mean_nats_per_byte,
            bits_per_byte: score.bits_per_byte,
            perplexity: score.perplexity,
            eval_wall_secs: 0.0,
            elapsed_train_secs: 0.0,
        }
    };

    let mut time_to_target_val_bpb_secs: Option<f64> = None;
    let mut step_to_target_val_bpb: Option<usize> = None;
    let mut targets_to_target_val_bpb: Option<u64> = None;
    if let Some(target) = cfg.target_val_bpb
        && init_val.bits_per_byte <= target
    {
        time_to_target_val_bpb_secs = Some(0.0);
        step_to_target_val_bpb = Some(init_val.step);
        targets_to_target_val_bpb = Some(init_val.targets_processed);
        println!(
            "[target] reached val_bpb={:.6} <= {:.6} at step={} targets={} train_s=0.00s",
            init_val.bits_per_byte, target, init_val.step, init_val.targets_processed
        );
    }

    if start_step == 0 && cfg.sample_new_bytes > 0 {
        let pre_sample = generate_greedy(
            &model,
            &eval_device,
            &eval_cache,
            &cfg.sample_prompt,
            cfg.sample_new_bytes,
            "before_training",
            0,
        )?;
        println!("[sample:before] {}", pre_sample.generated_ascii_escaped);
        samples.push(pre_sample);
    }

    // Timing block schedule:
    // - Warm-up block: first 50 steps after start_step (if clean of interior eval/checkpoint/replay).
    // - Steady-state 50-step blocks: dynamically selected non-overlapping blocks strictly excluding
    //   all interior validation, checkpointing, generation, replay, and telemetry subprocess calls.
    let block_len = 50usize;
    let warmup_start = start_step + 1;
    let run_warmup_timer = is_clean_timing_block(warmup_start, block_len, cfg);
    let steady_starts = select_steady_state_starts(start_step, block_len, cfg);
    let mut warmup_block: Option<TimingBlock> = None;
    let mut steady_blocks: Vec<TimingBlock> = Vec::new();
    let mut active_block_timer: Option<(usize, usize, bool, Instant)> = None;

    // Buffer per-step log rows during timed blocks so zero formatting/JSON/file I/O occurs
    // inside synchronized timing windows.
    struct PendingStepLog {
        step: usize,
        targets_processed: u64,
        loss: f32,
        pre_clip_grad_norm: f32,
        clip_scale: f32,
        lr: f64,
        step_ms: f64,
        loss_scale: f32,
        skipped_overflow: bool,
    }
    let mut pending_logs: Vec<PendingStepLog> = Vec::with_capacity(block_len);

    // Restart reference capture state (for steps 501..=510).
    let mut step500_ckpt_path: Option<PathBuf> = None;
    let mut step500_ckpt_sha: Option<String> = None;
    let mut restart_records: Vec<RestartStepRecord> = Vec::new();
    let mut restart_probe_batch = None;

    let mut pure_train_steps_wall_secs = 0.0_f64;
    let mut current_step = start_step;
    let skip_train_loop = cfg.stop_at_target && time_to_target_val_bpb_secs.is_some();

    for step in (start_step + 1)..=cfg.total_steps {
        if skip_train_loop {
            break;
        }
        current_step = step;
        // Check if a timed 50-step block starts at this step.
        if run_warmup_timer && step == warmup_start {
            let _ = steps_csv.flush();
            let _ = metrics_jsonl.flush();
            device
                .sync()
                .map_err(|e| format!("pre-warmup sync failed: {e:?}"))?;
            if crate::metal_linear::skip_empty_submits() {
                crate::metal_linear::wait_all_wgpu_metal_last_cbs()?;
            }
            active_block_timer = Some((0, step, true, Instant::now()));
        } else if let Some(pos) = steady_starts.iter().position(|&s| s == step) {
            let _ = steps_csv.flush();
            let _ = metrics_jsonl.flush();
            device
                .sync()
                .map_err(|e| format!("pre-block sync failed: {e:?}"))?;
            if crate::metal_linear::skip_empty_submits() {
                crate::metal_linear::wait_all_wgpu_metal_last_cbs()?;
            }
            active_block_timer = Some((pos + 1, step, false, Instant::now()));
        }

        let step_t0 = Instant::now();
        let step_lr = cfg.optim.lr_for_step(step, cfg.total_steps);
        let (stats, step_targets, step_batch_offsets, probe_batch_for_restart) = if cfg
            .grad_accum_steps
            == 1
        {
            let batch = sampler.next_batch(&dataset.train, cfg.data.batch_size, cfg.data.seq_len);
            let batch_targets = batch.num_targets() as u64;
            let offsets = batch.offsets.clone();
            // Scope tensors and Gradients tightly so activations and gradient buffers are released
            // immediately after the optimizer step (before telemetry, validation, and checkpointing).
            let stats = {
                let (x, y) = batch.to_tensors(device);
                let loss = model.forward_loss_only(x, y, &train_cache);
                let loss_inner = loss.clone().inner();
                let grads = optim.scale_loss(loss).backward();
                let extracted = if consume_grads {
                    extract_grads_consuming(&model, grads)
                } else {
                    let ex = extract_grads_borrowing(&model, &grads);
                    drop(grads);
                    ex
                };
                optim.step_with_extracted_grads(
                    &mut model,
                    loss_inner,
                    extracted,
                    Some(device),
                    flush_after_step,
                    Some(step_lr),
                )?
            };
            (stats, batch_targets, offsets, Some(batch))
        } else {
            let mut acc = GradAccumulator::new();
            let mut loss_sum: Option<burn::tensor::Tensor<1>> = None;
            let mut accum_targets = 0u64;
            let mut step_offsets = Vec::with_capacity(cfg.data.batch_size * cfg.grad_accum_steps);
            let mut first_microbatch = None;
            for mb in 0..cfg.grad_accum_steps {
                let batch =
                    sampler.next_batch(&dataset.train, cfg.data.batch_size, cfg.data.seq_len);
                accum_targets += batch.num_targets() as u64;
                step_offsets.extend_from_slice(&batch.offsets);
                let (x, y) = batch.to_tensors(device);
                if mb == 0
                    && save_restart_ref
                    && step == cfg.restart_checkpoint_step + cfg.restart_replay_steps
                {
                    first_microbatch = Some(batch);
                }
                let loss = model.forward_loss_only(x, y, &train_cache);
                // Detach scalar loss before backward so each microbatch's autodiff graph
                // and saved activations are released immediately before the next microbatch.
                let loss_inner = loss.clone().inner();
                let grads = optim
                    .scale_loss_for_accum(loss, cfg.grad_accum_steps)
                    .backward();
                if consume_grads {
                    acc.accumulate_consuming(&model, grads);
                } else {
                    acc.accumulate_borrowing(&model, &grads);
                    drop(grads);
                }
                loss_sum = Some(match loss_sum.take() {
                    Some(s) => s + loss_inner,
                    None => loss_inner,
                });
                if mb + 1 < cfg.grad_accum_steps {
                    // Drain this microbatch on GPU so Metal CB completion handlers release
                    // its pinned activation slices back to CubeCL's pool before microbatch mb+1.
                    device
                        .sync()
                        .map_err(|e| format!("inter-microbatch device sync failed: {e:?}"))?;
                    if crate::metal_linear::skip_empty_submits() {
                        crate::metal_linear::wait_all_wgpu_metal_last_cbs()?;
                    }
                } else if flush_after_step {
                    device
                        .flush()
                        .map_err(|e| format!("post-microbatch device flush failed: {e:?}"))?;
                }
            }
            let mean_loss = loss_sum
                .expect("grad_accum_steps >= 1")
                .mul_scalar(1.0_f32 / (cfg.grad_accum_steps as f32));
            let stats = optim.step_with_extracted_grads(
                &mut model,
                mean_loss,
                acc.into_grads(),
                Some(device),
                flush_after_step,
                Some(step_lr),
            )?;
            (stats, accum_targets, step_offsets, first_microbatch)
        };
        let step_secs = step_t0.elapsed().as_secs_f64();
        pure_train_steps_wall_secs += step_secs;

        targets_processed += step_targets;

        // Finish timed block BEFORE any logging/telemetry/eval/checkpointing!
        if let Some((bidx, bstart, is_warmup, bt0)) = active_block_timer
            && step == bstart + block_len - 1
        {
            device
                .sync()
                .map_err(|e| format!("post-block sync failed: {e:?}"))?;
            if crate::metal_linear::skip_empty_submits() {
                crate::metal_linear::wait_all_wgpu_metal_last_cbs()?;
            }
            let elapsed = bt0.elapsed().as_secs_f64();
            let block_targets = (block_len as u64) * step_targets;
            let tb = TimingBlock {
                block_index: bidx,
                start_step: bstart,
                end_step: step,
                num_steps: block_len,
                targets: block_targets,
                elapsed_secs: elapsed,
                ms_per_step: (elapsed * 1000.0) / (block_len as f64),
                tokens_per_sec: (block_targets as f64) / elapsed,
                is_warmup,
            };
            println!(
                "[timing] block={} steps={}..={} warmup={} elapsed={:.3}s ms/step={:.2} tok/s={:.1}",
                tb.block_index,
                tb.start_step,
                tb.end_step,
                tb.is_warmup,
                tb.elapsed_secs,
                tb.ms_per_step,
                tb.tokens_per_sec
            );
            if is_warmup {
                warmup_block = Some(tb);
            } else {
                steady_blocks.push(tb);
            }
            active_block_timer = None;
        }

        pending_logs.push(PendingStepLog {
            step,
            targets_processed,
            loss: stats.loss,
            pre_clip_grad_norm: stats.pre_clip_grad_norm,
            clip_scale: stats.clip_scale,
            lr: stats.lr,
            step_ms: step_secs * 1000.0,
            loss_scale: stats.loss_scale,
            skipped_overflow: stats.skipped_overflow,
        });

        // Flush buffered logs only when outside any active timed block.
        if active_block_timer.is_none() {
            for row in pending_logs.drain(..) {
                writeln!(
                    steps_csv,
                    "{},{},{:.8},{:.8},{:.8},{:.6e},{:.3}",
                    row.step,
                    row.targets_processed,
                    row.loss,
                    row.pre_clip_grad_norm,
                    row.clip_scale,
                    row.lr,
                    row.step_ms
                )
                .unwrap();
                writeln!(
                    metrics_jsonl,
                    "{}",
                    serde_json::json!({
                        "event": "train_step",
                        "step": row.step,
                        "targets_processed": row.targets_processed,
                        "loss": row.loss,
                        "pre_clip_grad_norm": row.pre_clip_grad_norm,
                        "clip_scale": row.clip_scale,
                        "lr": row.lr,
                        "step_ms": row.step_ms,
                        "loss_scale": row.loss_scale,
                        "skipped_overflow": row.skipped_overflow
                    })
                )
                .unwrap();
            }
        }

        if active_block_timer.is_none() && (step == 1 || step % 50 == 0 || step == cfg.total_steps)
        {
            println!(
                "[train] step={step:>4}/{} targets={targets_processed:>7} loss={:.6} grad_norm={:.4} clip={:.4}",
                cfg.total_steps, stats.loss, stats.pre_clip_grad_norm, stats.clip_scale
            );
            // Audit device placement outside timed blocks (at first non-timed checkpoint, step 500, and final step).
            if step == 1
                || step == warmup_start + block_len - 1
                || step == cfg.restart_checkpoint_step
                || step == cfg.total_steps
            {
                model.audit_device_placement(device, true);
                optim.audit_device_placement(device);
            }
            record_telemetry(&format!("step_{step:04}"));
        }

        // Capture restart reference steps (501..=510).
        if save_restart_ref
            && step > cfg.restart_checkpoint_step
            && step <= cfg.restart_checkpoint_step + cfg.restart_replay_steps
        {
            restart_records.push(RestartStepRecord {
                step,
                batch_offsets: step_batch_offsets,
                loss: stats.loss,
                pre_clip_grad_norm: (!stats.skipped_overflow
                    && stats.pre_clip_grad_norm.is_finite())
                .then_some(stats.pre_clip_grad_norm),
                clip_scale: stats.clip_scale,
                skipped_overflow: stats.skipped_overflow,
                loss_scale: Some(stats.loss_scale),
            });
            if step == cfg.restart_checkpoint_step + cfg.restart_replay_steps
                && let Some(batch) = probe_batch_for_restart
            {
                restart_probe_batch = Some(batch);
            }
        }

        // Periodic validation.
        let mut hit_early_stop = false;
        if (cfg.eval_interval > 0 && step % cfg.eval_interval == 0) || step == cfg.total_steps {
            let sync_t0 = Instant::now();
            device
                .sync()
                .map_err(|e| format!("pre-eval sync failed: {e:?}"))?;
            if crate::metal_linear::skip_empty_submits() {
                crate::metal_linear::wait_all_wgpu_metal_last_cbs()?;
            }
            pure_train_steps_wall_secs += sync_t0.elapsed().as_secs_f64();
            let mut ev = evaluate_validation(
                &model,
                dataset,
                cfg.data.batch_size,
                &eval_device,
                &eval_cache,
                step,
                targets_processed,
            )?;
            ev.elapsed_train_secs = pure_train_steps_wall_secs;
            println!(
                "[eval] step={:>4} targets={:>7} val_nats={:.6} val_bpb={:.6} val_ppl={:.3} train_s={:.2}s ({:.2}s)",
                ev.step,
                ev.targets_processed,
                ev.mean_nats_per_byte,
                ev.bits_per_byte,
                ev.perplexity,
                ev.elapsed_train_secs,
                ev.eval_wall_secs
            );
            writeln!(
                metrics_jsonl,
                "{}",
                serde_json::json!({ "event": "eval", "data": &ev })
            )
            .unwrap();
            eval_curve.push(ev.clone());

            if ev.mean_nats_per_byte < best_val_nats {
                best_val_nats = ev.mean_nats_per_byte;
                best_val_step = ev.step;
                best_val_point = ev.clone();
                if cfg.save_checkpoints == CheckpointPolicy::All {
                    let best_path = ckpt_dir.join("best.ckpt");
                    let sha = save_checkpoint(
                        &best_path,
                        &model,
                        Some(&optim),
                        Some(cfg),
                        Some(&sampler.state),
                        Some(&dataset.fingerprint),
                        step,
                        targets_processed,
                        Some(best_val_nats),
                        Some(best_val_step),
                    )?;
                    checkpoints.retain(|c| c.label != "best");
                    checkpoints.push(CheckpointRecord {
                        label: "best".to_string(),
                        step,
                        path: best_path.display().to_string(),
                        sha256: sha,
                        size_bytes: file_size(&best_path),
                    });
                }
            }

            if let Some(target) = cfg.target_val_bpb
                && time_to_target_val_bpb_secs.is_none()
                && ev.bits_per_byte <= target
            {
                time_to_target_val_bpb_secs = Some(ev.elapsed_train_secs);
                step_to_target_val_bpb = Some(ev.step);
                targets_to_target_val_bpb = Some(ev.targets_processed);
                println!(
                    "[target] reached val_bpb={:.6} <= {:.6} at step={} targets={} train_s={:.2}s",
                    ev.bits_per_byte, target, ev.step, ev.targets_processed, ev.elapsed_train_secs
                );
            }
            if cfg.stop_at_target && time_to_target_val_bpb_secs.is_some() {
                hit_early_stop = true;
            }
        }

        // Save restart checkpoint at step 500.
        if save_restart_ref && step == cfg.restart_checkpoint_step {
            let p500 = ckpt_dir.join(format!("step_{step:04}.ckpt"));
            let sha = save_checkpoint(
                &p500,
                &model,
                Some(&optim),
                Some(cfg),
                Some(&sampler.state),
                Some(&dataset.fingerprint),
                step,
                targets_processed,
                Some(best_val_nats),
                Some(best_val_step),
            )?;
            println!("[ckpt] saved {} sha256={}", p500.display(), sha);
            checkpoints.push(CheckpointRecord {
                label: format!("step_{step:04}"),
                step,
                path: p500.display().to_string(),
                sha256: sha.clone(),
                size_bytes: file_size(&p500),
            });
            step500_ckpt_path = Some(p500);
            step500_ckpt_sha = Some(sha);
        }

        // Save step-510 reference snapshot & probe logits for fresh-process restart check.
        if save_restart_ref
            && step == cfg.restart_checkpoint_step + cfg.restart_replay_steps
            && let (Some(base_path), Some(base_sha), Some(probe_b)) =
                (&step500_ckpt_path, &step500_ckpt_sha, &restart_probe_batch)
        {
            let post_path = ckpt_dir.join(format!("ref_step_{step:04}.ckpt"));
            let post_sha = save_checkpoint(
                &post_path,
                &model,
                Some(&optim),
                Some(cfg),
                Some(&sampler.state),
                Some(&dataset.fingerprint),
                step,
                targets_processed,
                Some(best_val_nats),
                Some(best_val_step),
            )?;
            let (px, _) = probe_b.to_tensors(&eval_device);
            let probe_logits = model
                .clone()
                .valid()
                .forward(px, &eval_cache)
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("failed to read probe logits: {e:?}"))?;
            let mut logits_bytes = Vec::with_capacity(probe_logits.len() * 4);
            for &v in &probe_logits {
                logits_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let logits_sha = sha256_hex(&logits_bytes);
            let logits_path = out_dir.join(format!("restart_probe_logits_step_{step:04}.bin"));
            fs::write(&logits_path, &logits_bytes)
                .map_err(|e| format!("failed to write probe logits: {e}"))?;

            let ref_obj = RestartReference {
                base_step: cfg.restart_checkpoint_step,
                base_checkpoint_path: base_path.display().to_string(),
                base_checkpoint_sha256: base_sha.clone(),
                post_checkpoint_path: post_path.display().to_string(),
                post_checkpoint_sha256: post_sha.clone(),
                probe_inputs: probe_b.inputs.clone(),
                probe_batch_size: probe_b.batch_size,
                probe_seq_len: probe_b.seq_len,
                probe_logits_f32_sha256: logits_sha,
                probe_logits_len: probe_logits.len(),
                steps: restart_records.clone(),
            };
            fs::write(
                out_dir.join("restart_reference_501_510.json"),
                serde_json::to_string_pretty(&ref_obj).unwrap(),
            )
            .map_err(|e| format!("failed to write restart reference JSON: {e}"))?;
            checkpoints.push(CheckpointRecord {
                label: format!("ref_step_{step:04}"),
                step,
                path: post_path.display().to_string(),
                sha256: post_sha,
                size_bytes: file_size(&post_path),
            });
            println!(
                "[restart-ref] saved step {}..={} reference snapshot for fresh-process replay check",
                cfg.restart_checkpoint_step + 1,
                step
            );
        }

        if hit_early_stop {
            break;
        }
    }

    // Flush any remaining buffered step logs.
    for row in pending_logs.drain(..) {
        writeln!(
            steps_csv,
            "{},{},{:.8},{:.8},{:.8},{:.6e},{:.3}",
            row.step,
            row.targets_processed,
            row.loss,
            row.pre_clip_grad_norm,
            row.clip_scale,
            row.lr,
            row.step_ms
        )
        .unwrap();
        writeln!(
            metrics_jsonl,
            "{}",
            serde_json::json!({
                "event": "train_step",
                "step": row.step,
                "targets_processed": row.targets_processed,
                "loss": row.loss,
                "pre_clip_grad_norm": row.pre_clip_grad_norm,
                "clip_scale": row.clip_scale,
                "lr": row.lr,
                "step_ms": row.step_ms,
                "loss_scale": row.loss_scale,
                "skipped_overflow": row.skipped_overflow
            })
        )
        .unwrap();
    }
    steps_csv
        .flush()
        .map_err(|e| format!("failed to flush train_steps.csv: {e}"))?;
    metrics_jsonl
        .flush()
        .map_err(|e| format!("failed to flush metrics.jsonl: {e}"))?;

    // Save final checkpoint separately from best checkpoint.
    if cfg.save_checkpoints != CheckpointPolicy::None {
        let final_path = ckpt_dir.join("final.ckpt");
        let final_sha = save_checkpoint(
            &final_path,
            &model,
            Some(&optim),
            Some(cfg),
            Some(&sampler.state),
            Some(&dataset.fingerprint),
            current_step,
            targets_processed,
            Some(best_val_nats),
            Some(best_val_step),
        )?;
        checkpoints.push(CheckpointRecord {
            label: "final".to_string(),
            step: current_step,
            path: final_path.display().to_string(),
            sha256: final_sha,
            size_bytes: file_size(&final_path),
        });
    }

    // After-training greedy sample with identical prompt and context policy.
    if cfg.sample_new_bytes > 0 {
        let post_sample = generate_greedy(
            &model,
            &eval_device,
            &eval_cache,
            &cfg.sample_prompt,
            cfg.sample_new_bytes,
            "after_training_final",
            current_step,
        )?;
        println!("[sample:after]  {}", post_sample.generated_ascii_escaped);
        samples.push(post_sample);
    }

    record_telemetry("end_of_run");
    let mut bg_samples = bg_sampler.stop_and_collect();
    bg_samples.extend(telemetry_points.clone());

    let per_die_summary = summarize_dies(&baseline_dies, &bg_samples);

    let steady_total_targets: u64 = steady_blocks.iter().map(|b| b.targets).sum();
    let steady_total_secs: f64 = steady_blocks.iter().map(|b| b.elapsed_secs).sum();
    let steady_total_steps: usize = steady_blocks.iter().map(|b| b.num_steps).sum();
    let steady_mean_ms = if steady_total_steps > 0 {
        (steady_total_secs * 1000.0) / (steady_total_steps as f64)
    } else {
        0.0
    };
    let steady_mean_tps = if steady_total_secs > 0.0 {
        (steady_total_targets as f64) / steady_total_secs
    } else {
        0.0
    };

    let final_val = eval_curve.last().unwrap().clone();
    let total_wall_secs = run_t0.elapsed().as_secs_f64();

    let summary = RunSummary {
        config: cfg.clone(),
        device_probe,
        total_params,
        decayed_params,
        no_decay_params,
        targets_processed,
        total_wall_secs,
        pure_train_steps_wall_secs,
        warmup_block,
        steady_state_blocks: steady_blocks,
        steady_state_mean_ms_per_step: steady_mean_ms,
        steady_state_mean_tokens_per_sec: steady_mean_tps,
        steady_state_total_targets: steady_total_targets,
        steady_state_total_secs: steady_total_secs,
        peak_burn_pool_in_use_bytes: peak_pool_in_use,
        peak_burn_pool_reserved_bytes: peak_pool_reserved,
        per_die_summary,
        uniform_baseline: dataset.uniform_baseline(),
        unigram_baseline: dataset.train_unigram_laplace_baseline(),
        eval_curve,
        init_val,
        best_val: best_val_point,
        final_val,
        checkpoints,
        samples: samples.clone(),
        overflow_steps: optim.scaler_state.overflow_steps,
        final_loss_scale: optim.current_loss_scale(),
        time_to_target_val_bpb_secs,
        step_to_target_val_bpb,
        targets_to_target_val_bpb,
    };

    fs::write(
        out_dir.join("run_summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .map_err(|e| format!("failed to write run_summary.json: {e}"))?;
    fs::write(
        out_dir.join("samples.json"),
        serde_json::to_string_pretty(&samples).unwrap(),
    )
    .map_err(|e| format!("failed to write samples.json: {e}"))?;
    fs::write(
        out_dir.join("telemetry_checkpoints.json"),
        serde_json::to_string_pretty(&telemetry_points).unwrap(),
    )
    .map_err(|e| format!("failed to write telemetry_checkpoints.json: {e}"))?;

    // Write human-readable samples.txt too.
    let mut samples_txt = String::new();
    for s in &samples {
        use std::fmt::Write as _;
        let _ = writeln!(&mut samples_txt, "=== {} (step {}) ===", s.label, s.step);
        let _ = writeln!(&mut samples_txt, "Context policy: {}", s.context_policy);
        let _ = writeln!(&mut samples_txt, "Prompt: {:?}", s.prompt_text);
        let _ = writeln!(
            &mut samples_txt,
            "Generated (escaped ASCII): {}",
            s.generated_ascii_escaped
        );
        let _ = writeln!(
            &mut samples_txt,
            "Full text (lossy UTF-8):\n{}\n",
            s.full_text_lossy
        );
    }
    fs::write(out_dir.join("samples.txt"), samples_txt)
        .map_err(|e| format!("failed to write samples.txt: {e}"))?;

    Ok(summary)
}
