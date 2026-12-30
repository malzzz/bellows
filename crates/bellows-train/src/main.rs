use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::str::FromStr;

use burn::tensor::Device;

use bellows_train::bench::{BenchConfig, run_benchmark};
use bellows_train::checkpoint::load_checkpoint;
use bellows_train::checks::{
    run_causality_check, run_overfit_one_batch, run_reference_check, run_restart_verification,
};
use bellows_train::config::{
    CheckpointPolicy, DEFAULT_SAMPLE_PROMPT, DataConfig, LrSchedule, ModelConfig, OptimConfig,
    TrainConfig,
};
use bellows_train::data::ByteDataset;
use bellows_train::gemm_bench::run_burn_gemm_benchmark;
use bellows_train::generate::generate_greedy;
use bellows_train::metal_linear::{
    LinearAccelMode, MetalOpMode, PrecisionMode, attn_accel_mode_from_env,
    bias_grad_accel_mode_from_env, emb_bwd_accel_mode_from_env, gelu_accel_mode_from_env,
    linear_accel_mode_from_env, ln_accel_mode_from_env, optim_accel_mode_from_env,
    precision_mode_from_env, set_attn_accel_mode, set_bias_grad_accel_mode, set_emb_bwd_accel_mode,
    set_gelu_accel_mode, set_linear_accel_mode, set_ln_accel_mode, set_optim_accel_mode,
    set_precision_mode, set_skip_empty_submits, skip_empty_submits_from_env,
};
use bellows_train::model::{CausalLm, CausalRuntimeCache};
use bellows_train::optim::GradScalerConfig;
#[cfg(feature = "metal")]
use bellows_train::telemetry::make_metal_device;
use bellows_train::telemetry::{
    is_gpu_backend, make_flex_device, make_wgpu_device, probe_device, query_macos_vega_telemetry,
    query_macos_xgmi_hives,
};
use bellows_train::train::{evaluate_validation, run_training_with_options};

struct CliArgs {
    cmd: String,
    backend: String,
    linear_backend: Option<String>,
    attn_backend: Option<String>,
    bias_grad_backend: Option<String>,
    emb_bwd_backend: Option<String>,
    ln_backend: Option<String>,
    gelu_backend: Option<String>,
    optim_backend: Option<String>,
    precision: Option<String>,
    loss_scale: Option<String>,
    init_loss_scale: Option<f32>,
    loss_scale_growth_interval: Option<usize>,
    skip_empty_submits: bool,
    gpu_index: usize,
    out_dir: Option<PathBuf>,
    out_file: Option<PathBuf>,
    init_ckpt: Option<PathBuf>,
    checkpoint: Option<PathBuf>,
    resume: Option<PathBuf>,
    steps: Option<usize>,
    eval_interval: Option<usize>,
    prompt: Option<String>,
    new_bytes: Option<usize>,
    batch_size: Option<usize>,
    grad_accum_steps: Option<usize>,
    val_windows: Option<usize>,
    lr: Option<f64>,
    weight_decay: Option<f32>,
    lr_schedule: Option<String>,
    lr_warmup_steps: Option<usize>,
    lr_min: Option<f64>,
    target_val_bpb: Option<f64>,
    stop_at_target: bool,
    save_checkpoints: Option<String>,
    d_model: Option<usize>,
    n_heads: Option<usize>,
    d_ff: Option<usize>,
    n_layers: Option<usize>,
    seq_len: Option<usize>,
    warmup_steps: Option<usize>,
    steady_steps: Option<usize>,
    min_steady_secs: Option<f64>,
    max_steady_steps: Option<usize>,
    phase_warmup_steps: Option<usize>,
    phase_steps: Option<usize>,
    poll_ms: Option<u64>,
    consume_grads: bool,
    flush_step: bool,
    dump_dir: Option<PathBuf>,
    group: Option<String>,
    warmup_iters: Option<usize>,
    bench_iters: Option<usize>,
    metal_trace: Option<PathBuf>,
    metal_trace_steps: Option<usize>,
}

fn gpu_index_from_env() -> Result<usize, String> {
    for key in ["BELLOWS_TRAIN_GPU_INDEX", "BELLOWS_GPU_INDEX"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return trimmed
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {key}={raw:?}"));
            }
        }
    }
    Ok(0)
}

fn parse_args() -> Result<CliArgs, String> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().ok_or_else(usage)?;
    let mut backend = "wgpu".to_string();
    let mut linear_backend = None;
    let mut attn_backend = None;
    let mut bias_grad_backend = None;
    let mut emb_bwd_backend = None;
    let mut ln_backend = None;
    let mut gelu_backend = None;
    let mut optim_backend = None;
    let mut precision = None;
    let mut loss_scale = None;
    let mut init_loss_scale = None;
    let mut loss_scale_growth_interval = None;
    let mut skip_empty_submits = skip_empty_submits_from_env();
    let mut gpu_index = gpu_index_from_env()?;
    let mut out_dir = None;
    let mut out_file = None;
    let mut init_ckpt = None;
    let mut checkpoint = None;
    let mut resume = None;
    let mut steps = None;
    let mut eval_interval = None;
    let mut prompt = None;
    let mut new_bytes = None;
    let mut batch_size = None;
    let mut grad_accum_steps = None;
    let mut val_windows = None;
    let mut lr = None;
    let mut weight_decay = None;
    let mut lr_schedule = None;
    let mut lr_warmup_steps = None;
    let mut lr_min = None;
    let mut target_val_bpb = None;
    let mut stop_at_target = false;
    let mut save_checkpoints = None;
    let mut d_model = None;
    let mut n_heads = None;
    let mut d_ff = None;
    let mut n_layers = None;
    let mut seq_len = None;
    let mut warmup_steps = None;
    let mut steady_steps = None;
    let mut min_steady_secs = None;
    let mut max_steady_steps = None;
    let mut phase_warmup_steps = None;
    let mut phase_steps = None;
    let mut poll_ms = None;
    let mut consume_grads = false;
    let mut flush_step = false;
    let mut dump_dir = None;
    let mut group = None;
    let mut warmup_iters = None;
    let mut bench_iters = None;
    let mut metal_trace = None;
    let mut metal_trace_steps = None;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--backend" => backend = it.next().ok_or("missing value for --backend")?,
            "--linear-backend" => {
                linear_backend = Some(it.next().ok_or("missing value for --linear-backend")?)
            }
            "--attn-backend" => {
                attn_backend = Some(it.next().ok_or("missing value for --attn-backend")?)
            }
            "--bias-grad-backend" => {
                bias_grad_backend = Some(it.next().ok_or("missing value for --bias-grad-backend")?)
            }
            "--emb-bwd-backend" => {
                emb_bwd_backend = Some(it.next().ok_or("missing value for --emb-bwd-backend")?)
            }
            "--ln-backend" => ln_backend = Some(it.next().ok_or("missing value for --ln-backend")?),
            "--gelu-backend" => {
                gelu_backend = Some(it.next().ok_or("missing value for --gelu-backend")?)
            }
            "--optim-backend" => {
                optim_backend = Some(it.next().ok_or("missing value for --optim-backend")?)
            }
            "--precision" => precision = Some(it.next().ok_or("missing value for --precision")?),
            "--loss-scale" => loss_scale = Some(it.next().ok_or("missing value for --loss-scale")?),
            "--init-loss-scale" => {
                init_loss_scale = Some(
                    it.next()
                        .ok_or("missing value for --init-loss-scale")?
                        .parse()
                        .map_err(|_| "invalid --init-loss-scale")?,
                );
            }
            "--loss-scale-growth-interval" => {
                loss_scale_growth_interval = Some(
                    it.next()
                        .ok_or("missing value for --loss-scale-growth-interval")?
                        .parse()
                        .map_err(|_| "invalid --loss-scale-growth-interval")?,
                );
            }
            "--skip-empty-submits" => skip_empty_submits = true,
            "--gpu-index" => {
                gpu_index = it
                    .next()
                    .ok_or("missing value for --gpu-index")?
                    .parse()
                    .map_err(|_| "invalid --gpu-index")?;
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    it.next().ok_or("missing value for --out-dir")?,
                ))
            }
            "--out" => out_file = Some(PathBuf::from(it.next().ok_or("missing value for --out")?)),
            "--init-ckpt" => {
                init_ckpt = Some(PathBuf::from(
                    it.next().ok_or("missing value for --init-ckpt")?,
                ))
            }
            "--checkpoint" => {
                checkpoint = Some(PathBuf::from(
                    it.next().ok_or("missing value for --checkpoint")?,
                ))
            }
            "--resume" => {
                resume = Some(PathBuf::from(
                    it.next().ok_or("missing value for --resume")?,
                ))
            }
            "--steps" => {
                steps = Some(
                    it.next()
                        .ok_or("missing value for --steps")?
                        .parse()
                        .map_err(|_| "invalid --steps")?,
                );
            }
            "--eval-interval" => {
                eval_interval = Some(
                    it.next()
                        .ok_or("missing value for --eval-interval")?
                        .parse()
                        .map_err(|_| "invalid --eval-interval")?,
                );
            }
            "--prompt" => prompt = Some(it.next().ok_or("missing value for --prompt")?),
            "--new-bytes" => {
                new_bytes = Some(
                    it.next()
                        .ok_or("missing value for --new-bytes")?
                        .parse()
                        .map_err(|_| "invalid --new-bytes")?,
                );
            }
            "--batch-size" => {
                batch_size = Some(
                    it.next()
                        .ok_or("missing value for --batch-size")?
                        .parse()
                        .map_err(|_| "invalid --batch-size")?,
                );
            }
            "--grad-accum-steps" => {
                grad_accum_steps = Some(
                    it.next()
                        .ok_or("missing value for --grad-accum-steps")?
                        .parse()
                        .map_err(|_| "invalid --grad-accum-steps")?,
                );
            }
            "--val-windows" => {
                val_windows = Some(
                    it.next()
                        .ok_or("missing value for --val-windows")?
                        .parse()
                        .map_err(|_| "invalid --val-windows")?,
                );
            }
            "--lr" => {
                lr = Some(
                    it.next()
                        .ok_or("missing value for --lr")?
                        .parse()
                        .map_err(|_| "invalid --lr")?,
                );
            }
            "--weight-decay" => {
                weight_decay = Some(
                    it.next()
                        .ok_or("missing value for --weight-decay")?
                        .parse()
                        .map_err(|_| "invalid --weight-decay")?,
                );
            }
            "--lr-schedule" => {
                lr_schedule = Some(it.next().ok_or("missing value for --lr-schedule")?)
            }
            "--lr-warmup-steps" => {
                lr_warmup_steps = Some(
                    it.next()
                        .ok_or("missing value for --lr-warmup-steps")?
                        .parse()
                        .map_err(|_| "invalid --lr-warmup-steps")?,
                );
            }
            "--lr-min" => {
                lr_min = Some(
                    it.next()
                        .ok_or("missing value for --lr-min")?
                        .parse()
                        .map_err(|_| "invalid --lr-min")?,
                );
            }
            "--target-val-bpb" => {
                target_val_bpb = Some(
                    it.next()
                        .ok_or("missing value for --target-val-bpb")?
                        .parse()
                        .map_err(|_| "invalid --target-val-bpb")?,
                );
            }
            "--stop-at-target" => stop_at_target = true,
            "--save-checkpoints" => {
                save_checkpoints = Some(it.next().ok_or("missing value for --save-checkpoints")?)
            }
            "--d-model" => {
                d_model = Some(
                    it.next()
                        .ok_or("missing value for --d-model")?
                        .parse()
                        .map_err(|_| "invalid --d-model")?,
                );
            }
            "--n-heads" => {
                n_heads = Some(
                    it.next()
                        .ok_or("missing value for --n-heads")?
                        .parse()
                        .map_err(|_| "invalid --n-heads")?,
                );
            }
            "--d-ff" => {
                d_ff = Some(
                    it.next()
                        .ok_or("missing value for --d-ff")?
                        .parse()
                        .map_err(|_| "invalid --d-ff")?,
                );
            }
            "--n-layers" => {
                n_layers = Some(
                    it.next()
                        .ok_or("missing value for --n-layers")?
                        .parse()
                        .map_err(|_| "invalid --n-layers")?,
                );
            }
            "--seq-len" => {
                seq_len = Some(
                    it.next()
                        .ok_or("missing value for --seq-len")?
                        .parse()
                        .map_err(|_| "invalid --seq-len")?,
                );
            }
            "--warmup-steps" => {
                warmup_steps = Some(
                    it.next()
                        .ok_or("missing value for --warmup-steps")?
                        .parse()
                        .map_err(|_| "invalid --warmup-steps")?,
                );
            }
            "--steady-steps" => {
                steady_steps = Some(
                    it.next()
                        .ok_or("missing value for --steady-steps")?
                        .parse()
                        .map_err(|_| "invalid --steady-steps")?,
                );
            }
            "--min-steady-secs" => {
                min_steady_secs = Some(
                    it.next()
                        .ok_or("missing value for --min-steady-secs")?
                        .parse()
                        .map_err(|_| "invalid --min-steady-secs")?,
                );
            }
            "--max-steady-steps" => {
                max_steady_steps = Some(
                    it.next()
                        .ok_or("missing value for --max-steady-steps")?
                        .parse()
                        .map_err(|_| "invalid --max-steady-steps")?,
                );
            }
            "--phase-warmup-steps" => {
                phase_warmup_steps = Some(
                    it.next()
                        .ok_or("missing value for --phase-warmup-steps")?
                        .parse()
                        .map_err(|_| "invalid --phase-warmup-steps")?,
                );
            }
            "--phase-steps" => {
                phase_steps = Some(
                    it.next()
                        .ok_or("missing value for --phase-steps")?
                        .parse()
                        .map_err(|_| "invalid --phase-steps")?,
                );
            }
            "--poll-ms" => {
                poll_ms = Some(
                    it.next()
                        .ok_or("missing value for --poll-ms")?
                        .parse()
                        .map_err(|_| "invalid --poll-ms")?,
                );
            }
            "--consume-grads" => consume_grads = true,
            "--flush-step" => flush_step = true,
            "--dump-dir" => {
                dump_dir = Some(PathBuf::from(
                    it.next().ok_or("missing value for --dump-dir")?,
                ))
            }
            "--group" => group = Some(it.next().ok_or("missing value for --group")?),
            "--warmup-iters" => {
                warmup_iters = Some(
                    it.next()
                        .ok_or("missing value for --warmup-iters")?
                        .parse()
                        .map_err(|_| "invalid --warmup-iters")?,
                );
            }
            "--bench-iters" => {
                bench_iters = Some(
                    it.next()
                        .ok_or("missing value for --bench-iters")?
                        .parse()
                        .map_err(|_| "invalid --bench-iters")?,
                );
            }
            "--metal-trace" => {
                metal_trace = Some(PathBuf::from(
                    it.next().ok_or("missing value for --metal-trace")?,
                ));
            }
            "--metal-trace-steps" => {
                metal_trace_steps = Some(
                    it.next()
                        .ok_or("missing value for --metal-trace-steps")?
                        .parse()
                        .map_err(|_| "invalid --metal-trace-steps")?,
                );
            }
            "-h" | "--help" => return Err(usage()),
            other => return Err(format!("unknown argument: {other}\n\n{}", usage())),
        }
    }

    Ok(CliArgs {
        cmd,
        backend,
        linear_backend,
        attn_backend,
        bias_grad_backend,
        emb_bwd_backend,
        ln_backend,
        gelu_backend,
        optim_backend,
        precision,
        loss_scale,
        init_loss_scale,
        loss_scale_growth_interval,
        skip_empty_submits,
        gpu_index,
        out_dir,
        out_file,
        init_ckpt,
        checkpoint,
        resume,
        steps,
        eval_interval,
        prompt,
        new_bytes,
        batch_size,
        grad_accum_steps,
        val_windows,
        lr,
        weight_decay,
        lr_schedule,
        lr_warmup_steps,
        lr_min,
        target_val_bpb,
        stop_at_target,
        save_checkpoints,
        d_model,
        n_heads,
        d_ff,
        n_layers,
        seq_len,
        warmup_steps,
        steady_steps,
        min_steady_secs,
        max_steady_steps,
        phase_warmup_steps,
        phase_steps,
        poll_ms,
        consume_grads,
        flush_step,
        dump_dir,
        group,
        warmup_iters,
        bench_iters,
        metal_trace,
        metal_trace_steps,
    })
}

fn usage() -> String {
    "Usage: bellows-train <command> [options]

Commands:
  probe-device     Inspect selected Burn device identity + macOS IOAccelerator dies
  manifest         Verify Tiny Shakespeare SHA-256 and write dataset_manifest.json
  check-causality  Run Check 1 (data alignment + suffix/head/batch causality)
  check-reference  Run Check 2 (identical serialized weights on Flex vs Vega)
  check-overfit    Run Check 3 (overfit one fixed baseline batch up to 200 steps)
  train            Run full training trajectory with eval, checkpoints, timing & samples
  verify-restart   Run Check 4 (fresh-process step-500 reload & 10-step replay check)
  bench            Run T1 throughput, per-phase timing, and single-die utilization benchmark
  bench-gemm       Run T2 standalone GEMM benchmark matrix on selected Burn backend
  eval             Evaluate a saved checkpoint on the 64 frozen validation windows
  sample           Run fixed-prompt greedy generation from a saved checkpoint

Options:
  --backend <wgpu|metal|flex> Backend (default: wgpu; metal requires --features metal)
  --linear-backend <MODE>     Linear GEMM backend: stock, mps, mps-splitk (default: env BELLOWS_LINEAR_BACKEND or stock)
  --attn-backend <MODE>       Causal attention backend: stock, metal (default: env BELLOWS_ATTN_BACKEND or stock)
  --bias-grad-backend <MODE>  Linear bias grad backend: stock, metal (default: env BELLOWS_BIAS_GRAD_BACKEND or stock)
  --emb-bwd-backend <MODE>    Token embedding backward backend: stock, metal (default: env BELLOWS_EMB_BWD_BACKEND or stock)
  --ln-backend <MODE>         LayerNorm backend (FP32 control): stock, metal (default: env BELLOWS_LN_BACKEND or stock)
  --gelu-backend <MODE>       GELU backend (FP32 control): stock, metal (default: env BELLOWS_GELU_BACKEND or stock)
  --optim-backend <MODE>      Optimizer + grad-norm backend: stock, metal (default: env BELLOWS_OPTIM_BACKEND or stock)
  --precision <MODE>          Training precision: fp32, amp-fp16 (default: env BELLOWS_PRECISION or fp32)
  --loss-scale <SPEC>         Loss scaling: off, dynamic, fixed:<N> (default: dynamic for amp-fp16, off for fp32)
  --init-loss-scale <F32>     Override initial GradScaler loss scale (default: 1024.0)
  --loss-scale-growth-interval <N>  Clean steps between dynamic loss-scale doublings (default: 200)
  --skip-empty-submits        Ablation: omit wgpu empty submit([]) fences around Metal CBs (default: false)
  --gpu-index <N>             Discrete GPU adapter index (default: env BELLOWS_TRAIN_GPU_INDEX / BELLOWS_GPU_INDEX or 0)
  --out-dir <DIR>             Output directory (default: artifacts/baseline or artifacts/overfit)
  --out <FILE>                Output JSON file path (for manifest/checks/bench)
  --init-ckpt <FILE>          Init checkpoint path for check-reference
  --checkpoint <FILE>         Checkpoint path (for eval/sample)
  --resume <FILE>             Resume training from checkpoint
  --steps <N>                 Override total steps
  --eval-interval <N>         Override evaluation interval
  --prompt <TEXT>             Override prompt for sample
  --new-bytes <N>             Number of bytes to generate (default: 160)
  --batch-size <B>            Microbatch size (default: 8)
  --grad-accum-steps <K>      Gradient accumulation microbatches per optimizer step (default: 1)
  --val-windows <N>           Override frozen validation window count (auto-clamped for long seq-len)
  --lr <F64>                  Override peak learning rate (default: 3e-4)
  --weight-decay <F32>        Override AdamW weight decay (default: 0.01)
  --lr-schedule <MODE>        LR schedule: constant, cosine (default: constant)
  --lr-warmup-steps <N>       Linear LR warmup steps (default: 0)
  --lr-min <F64>              Cosine minimum LR floor (default: 0.1 * lr)
  --target-val-bpb <F64>      Record time/steps/targets to reach val_bpb <= target
  --stop-at-target            Stop training cleanly once --target-val-bpb is reached
  --save-checkpoints <POLICY> Checkpoint policy: all, final, none (default: all)
  --d-model <D>               Transformer width (default: 128)
  --n-heads <H>               Attention heads (default: d_model / 32)
  --d-ff <F>                  MLP hidden width (default: 4 * d_model)
  --n-layers <L>              Number of transformer blocks (default: 4)
  --seq-len <T>               Sequence length (default: 128)
  --warmup-steps <N>          Benchmark warmup steps (default: 10)
  --steady-steps <N>          Benchmark minimum steady-state steps (default: 20)
  --min-steady-secs <S>       Minimum steady-state window duration in seconds (default: 6.0)
  --max-steady-steps <N>      Maximum steady-state steps cap (default: 250)
  --phase-warmup-steps <N>    Unmeasured phase-sync warmup steps before profiling (default: 2)
  --phase-steps <N>           Phase-synced profiling steps (default: 15)
  --poll-ms <MS>              macOS ioreg polling interval during steady window (default: 200)
  --consume-grads             Use deterministic grad_remove() in optimizer (avoids HashMap::drop order jitter)
  --flush-step                Issue non-blocking device.flush() after each optimizer step
  --dump-dir <DIR>            Optional directory to save raw FP32 GEMM outputs for cross-backend comparison
  --group <NAME>              Filter bench-gemm cases by group name
  --warmup-iters <N>          GEMM benchmark warmup iterations (default: 5)
  --bench-iters <N>           GEMM benchmark measured iterations (default: 20)
  --metal-trace <FILE>        Write T5a hardware Metal command-buffer timeline trace JSON (bench only)
  --metal-trace-steps <N>     Uninterrupted steady steps to capture when --metal-trace is set (default: 8)"
        .to_string()
}

fn build_device(backend: &str, gpu_index: usize) -> Result<Device, String> {
    match backend {
        "wgpu" => Ok(make_wgpu_device(gpu_index)),
        "metal" => {
            #[cfg(feature = "metal")]
            {
                Ok(make_metal_device(gpu_index))
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = gpu_index;
                Err("backend 'metal' requires building bellows-train with --features metal".into())
            }
        }
        "flex" => Ok(make_flex_device()),
        other => Err(format!(
            "unsupported backend: {other} (expected wgpu, metal, or flex)"
        )),
    }
}

fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
    }
    let txt = serde_json::to_string_pretty(value).map_err(|e| format!("json error: {e}"))?;
    fs::write(path, txt).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn apply_shape_overrides(
    model: &mut ModelConfig,
    data: &mut DataConfig,
    args: &CliArgs,
) -> Result<(), String> {
    if let Some(d) = args.d_model {
        if d == 0 {
            return Err("--d-model must be > 0".into());
        }
        model.d_model = d;
        if args.n_heads.is_none() {
            if !d.is_multiple_of(32) {
                return Err(format!(
                    "--d-model ({d}) is not divisible by 32; pass --n-heads explicitly"
                ));
            }
            model.n_heads = d / 32;
        }
        if args.d_ff.is_none() {
            model.d_ff = 4 * d;
        }
    }
    if let Some(h) = args.n_heads {
        if h == 0 {
            return Err("--n-heads must be > 0".into());
        }
        model.n_heads = h;
    }
    if let Some(ff) = args.d_ff {
        if ff == 0 {
            return Err("--d-ff must be > 0".into());
        }
        model.d_ff = ff;
    }
    if let Some(l) = args.n_layers {
        if l == 0 {
            return Err("--n-layers must be > 0".into());
        }
        model.n_layers = l;
    }
    if let Some(t) = args.seq_len {
        if t == 0 {
            return Err("--seq-len must be > 0".into());
        }
        model.max_seq_len = t;
        data.seq_len = t;
    }
    if let Some(b) = args.batch_size {
        if b == 0 {
            return Err("--batch-size must be > 0".into());
        }
        data.batch_size = b;
    }
    if let Some(vw) = args.val_windows {
        if vw == 0 {
            return Err("--val-windows must be > 0".into());
        }
        data.val_windows = vw;
    } else if data.val_windows.saturating_mul(data.seq_len + 1) > data.val_bytes {
        let max_vw = data.val_bytes / (data.seq_len + 1);
        if max_vw == 0 {
            return Err(format!(
                "--seq-len ({}) exceeds validation split size ({} bytes)",
                data.seq_len, data.val_bytes
            ));
        }
        data.val_windows = max_vw;
    }
    if !model.d_model.is_multiple_of(model.n_heads) {
        return Err(format!(
            "d_model ({}) must be divisible by n_heads ({})",
            model.d_model, model.n_heads
        ));
    }
    model.validate();
    Ok(())
}

fn apply_optim_overrides(optim: &mut OptimConfig, args: &CliArgs) -> Result<(), String> {
    if let Some(lr) = args.lr {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(format!("--lr must be finite and > 0, got {lr}"));
        }
        optim.lr = lr;
    }
    if let Some(wd) = args.weight_decay {
        if !wd.is_finite() || wd < 0.0 {
            return Err(format!("--weight-decay must be finite and >= 0, got {wd}"));
        }
        optim.weight_decay = wd;
    }
    if let Some(ref sched) = args.lr_schedule {
        optim.lr_schedule = LrSchedule::from_str(sched)?;
    }
    if let Some(w) = args.lr_warmup_steps {
        optim.lr_warmup_steps = w;
    }
    if let Some(lr_min) = args.lr_min {
        if !lr_min.is_finite() || lr_min < 0.0 {
            return Err(format!("--lr-min must be finite and >= 0, got {lr_min}"));
        }
        optim.lr_min = Some(lr_min);
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let linear_mode = match &args.linear_backend {
        Some(raw) => LinearAccelMode::from_str(raw)?,
        None => linear_accel_mode_from_env()?,
    };
    set_linear_accel_mode(linear_mode)?;
    let attn_mode = match &args.attn_backend {
        Some(raw) => MetalOpMode::from_str(raw)?,
        None => attn_accel_mode_from_env()?,
    };
    set_attn_accel_mode(attn_mode)?;
    let bias_mode = match &args.bias_grad_backend {
        Some(raw) => MetalOpMode::from_str(raw)?,
        None => bias_grad_accel_mode_from_env()?,
    };
    set_bias_grad_accel_mode(bias_mode)?;
    let emb_mode = match &args.emb_bwd_backend {
        Some(raw) => MetalOpMode::from_str(raw)?,
        None => emb_bwd_accel_mode_from_env()?,
    };
    set_emb_bwd_accel_mode(emb_mode)?;
    let ln_mode = match &args.ln_backend {
        Some(raw) => MetalOpMode::from_str(raw)?,
        None => ln_accel_mode_from_env()?,
    };
    set_ln_accel_mode(ln_mode)?;
    let gelu_mode = match &args.gelu_backend {
        Some(raw) => MetalOpMode::from_str(raw)?,
        None => gelu_accel_mode_from_env()?,
    };
    set_gelu_accel_mode(gelu_mode)?;
    let optim_mode = match &args.optim_backend {
        Some(raw) => MetalOpMode::from_str(raw)?,
        None => optim_accel_mode_from_env()?,
    };
    set_optim_accel_mode(optim_mode)?;
    let prec_mode = match &args.precision {
        Some(raw) => PrecisionMode::from_str(raw)?,
        None => precision_mode_from_env()?,
    };
    set_precision_mode(prec_mode);
    let scaler_cfg = GradScalerConfig::from_cli(
        args.loss_scale.as_deref(),
        prec_mode == PrecisionMode::AmpFp16,
        args.init_loss_scale,
        args.loss_scale_growth_interval,
    )?;
    set_skip_empty_submits(args.skip_empty_submits);
    if linear_mode != LinearAccelMode::Stock
        || attn_mode != MetalOpMode::Stock
        || bias_mode != MetalOpMode::Stock
        || emb_mode != MetalOpMode::Stock
        || ln_mode != MetalOpMode::Stock
        || gelu_mode != MetalOpMode::Stock
        || optim_mode != MetalOpMode::Stock
    {
        let effective_backend = if args.cmd == "check-reference" && args.backend == "flex" {
            "wgpu"
        } else {
            args.backend.as_str()
        };
        if effective_backend != "wgpu" {
            eprintln!(
                "warning: Metal extensions only accelerate --backend wgpu; `--backend {}` will fall back to stock ops",
                effective_backend
            );
        }
    }
    match args.cmd.as_str() {
        "probe-device" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let info = probe_device(
                &device,
                &args.backend,
                if is_gpu_backend(&args.backend) {
                    Some(args.gpu_index)
                } else {
                    None
                },
            );
            let dies = query_macos_vega_telemetry();
            let hives = query_macos_xgmi_hives();
            let payload = serde_json::json!({
                "device_probe": info,
                "macos_vega_dies": dies,
                "macos_xgmi_hives": hives,
            });
            println!("{}", serde_json::to_string_pretty(&payload).unwrap());
            if let Some(out) = args.out_file {
                write_json(&out, &payload)?;
            }
            Ok(())
        }
        "manifest" => {
            let ds = ByteDataset::load(&DataConfig::baseline())?;
            let manifest = ds.manifest();
            let out = args
                .out_file
                .unwrap_or_else(|| PathBuf::from("artifacts/dataset_manifest.json"));
            write_json(&out, &manifest)?;
            println!(
                "Verified dataset: {} bytes sha256={}",
                manifest.fingerprint.total_bytes, manifest.fingerprint.full_sha256
            );
            println!(
                "Uniform baseline: nats={:.6} bpb={:.6} ppl={:.3}",
                manifest.uniform_baseline.mean_nats_per_byte,
                manifest.uniform_baseline.bits_per_byte,
                manifest.uniform_baseline.perplexity
            );
            println!(
                "Train-only unigram (+1) baseline: nats={:.6} bpb={:.6} ppl={:.3}",
                manifest.train_unigram_laplace_baseline.mean_nats_per_byte,
                manifest.train_unigram_laplace_baseline.bits_per_byte,
                manifest.train_unigram_laplace_baseline.perplexity
            );
            Ok(())
        }
        "check-causality" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let label = if is_gpu_backend(&args.backend) {
                format!("{}:DiscreteGpu({})", args.backend, args.gpu_index)
            } else {
                "flex:Cpu".to_string()
            };
            let report = run_causality_check(&device, &label)?;
            let out = args.out_file.unwrap_or_else(|| {
                PathBuf::from(format!("artifacts/causality_{}.json", args.backend))
            });
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if !report.passed {
                return Err("Check 1 (causality) FAILED".into());
            }
            println!("PASS: Check 1 (causality & alignment) on {label}");
            Ok(())
        }
        "check-reference" => {
            let flex = make_flex_device();
            let target_backend = if args.backend == "flex" {
                "wgpu"
            } else {
                args.backend.as_str()
            };
            let vega = build_device(target_backend, args.gpu_index)?;
            let init_ckpt = args
                .init_ckpt
                .unwrap_or_else(|| PathBuf::from("artifacts/ref_check_init.ckpt"));
            let report = run_reference_check(&flex, &vega, &init_ckpt)?;
            let out = args
                .out_file
                .unwrap_or_else(|| PathBuf::from("artifacts/reference_check.json"));
            write_json(&out, &report)?;

            println!(
                "Reference Check (Flex vs {} DiscreteGpu({})):",
                target_backend, args.gpu_index
            );
            println!(
                "  loss: flex={:.8} vega={:.8} abs_diff={:.3e}",
                report.flex_loss, report.vega_loss, report.loss_abs_diff
            );
            println!(
                "  pre_clip_grad_norm: flex={:.8} vega={:.8} abs_diff={:.3e}",
                report.flex_pre_clip_grad_norm,
                report.vega_pre_clip_grad_norm,
                report.grad_norm_abs_diff
            );
            println!(
                "  logits: max_abs={:.3e} rel_l2={:.3e} max_ratio={:.3e} pass={}",
                report.logits_diff.max_abs,
                report.logits_diff.rel_l2,
                report.logits_diff.max_elemwise_ratio,
                report.logits_diff.elemwise_pass
            );
            println!("  Parameter groups:");
            for g in &report.groups {
                println!(
                    "    {:20} grad(max_abs={:.2e}, rel_l2={:.2e}, ratio={:.2e}) upd_w(max_abs={:.2e}, rel_l2={:.2e}) dW_l2(vega={:.2e})",
                    g.group,
                    g.grad_diff.max_abs,
                    g.grad_diff.rel_l2,
                    g.grad_diff.max_elemwise_ratio,
                    g.updated_weight_diff.max_abs,
                    g.updated_weight_diff.rel_l2,
                    g.vega_update_l2
                );
            }
            println!(
                "  worst_grad_max_abs={:.3e} worst_grad_rel_l2={:.3e} worst_grad_ratio={:.3e}",
                report.worst_grad_max_abs,
                report.worst_grad_rel_l2,
                report.worst_grad_elemwise_ratio
            );
            println!(
                "  worst_upd_w_max_abs={:.3e} worst_upd_w_rel_l2={:.3e} strict_e2e_elemwise={} outliers={}",
                report.worst_updated_weight_max_abs,
                report.worst_updated_weight_rel_l2,
                report.strict_end_to_end_elemwise_passed,
                report.update_outliers.len()
            );
            println!(
                "  isolated_adamw (identical grads): max_abs={:.3e} rel_l2={:.3e} passed={}",
                report.isolated_adamw_max_abs,
                report.isolated_adamw_rel_l2,
                report.isolated_adamw_passed
            );
            for o in &report.update_outliers {
                println!(
                    "    outlier: {}[{}] g_clip(flex={:.3e}, vega={:.3e}, diff={:.3e}) w_diff={:.3e} exact_adamw={:.3e} resid={:.3e}",
                    o.param,
                    o.index,
                    o.g_clipped_flex,
                    o.g_clipped_vega,
                    o.g_abs_diff,
                    o.w_abs_diff,
                    o.expected_w_diff_exact_adamw,
                    o.residual_vs_exact_adamw
                );
            }
            println!(
                "  multistep ({} steps): max_loss_diff={:.3e} final_logits_rel_l2={:.3e} final_w_max_abs={:.3e} final_w_global_rel_l2={:.3e} final_w_param_rel_l2={:.3e} passed={}",
                report.multistep_trajectory.steps,
                report.multistep_trajectory.max_loss_abs_diff,
                report.multistep_trajectory.final_logits_rel_l2,
                report.multistep_trajectory.final_weight_max_abs,
                report.multistep_trajectory.final_weight_global_rel_l2,
                report.multistep_trajectory.final_weight_max_param_rel_l2,
                report.multistep_trajectory.passed
            );
            println!(
                "  all_blocks_updated={} all_finite={} passed={}",
                report.all_blocks_updated, report.all_finite, report.passed
            );
            if !report.passed {
                return Err("Check 2 (Flex vs Vega reference check) FAILED".into());
            }
            println!("PASS: Check 2 (Flex vs Vega reference check)");
            Ok(())
        }
        "check-overfit" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let mut cfg = TrainConfig::baseline(args.gpu_index);
            cfg.grad_scaler = scaler_cfg.clone();
            apply_shape_overrides(&mut cfg.model, &mut cfg.data, &args)?;
            apply_optim_overrides(&mut cfg.optim, &args)?;
            let ds = ByteDataset::load(&cfg.data)?;
            let steps = args.steps.unwrap_or(200);
            let out_dir = args
                .out_dir
                .unwrap_or_else(|| PathBuf::from("artifacts/overfit"));
            let csv_path = out_dir.join("overfit_one_batch.csv");
            let report = run_overfit_one_batch(&cfg, &ds, &device, steps, &csv_path)?;
            write_json(&out_dir.join("overfit_one_batch.json"), &report)?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if !report.passed {
                return Err("Check 3 (overfit one batch) FAILED".into());
            }
            println!(
                "PASS: Check 3 (overfit one batch): {:.2}% cross-entropy reduction",
                report.reduction_percent
            );
            Ok(())
        }
        "train" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let mut cfg = TrainConfig::baseline(args.gpu_index);
            cfg.grad_scaler = scaler_cfg.clone();
            apply_shape_overrides(&mut cfg.model, &mut cfg.data, &args)?;
            apply_optim_overrides(&mut cfg.optim, &args)?;
            if let Some(s) = args.steps {
                cfg.total_steps = s;
            }
            if let Some(ei) = args.eval_interval {
                cfg.eval_interval = ei;
            }
            if let Some(k) = args.grad_accum_steps {
                if k == 0 {
                    return Err("--grad-accum-steps must be >= 1".into());
                }
                cfg.grad_accum_steps = k;
            }
            if let Some(t) = args.target_val_bpb {
                if !t.is_finite() || t <= 0.0 {
                    return Err(format!("--target-val-bpb must be finite and > 0, got {t}"));
                }
                cfg.target_val_bpb = Some(t);
            }
            cfg.stop_at_target = args.stop_at_target;
            if let Some(ref pol) = args.save_checkpoints {
                cfg.save_checkpoints = CheckpointPolicy::from_str(pol)?;
            }
            if let Some(nb) = args.new_bytes {
                cfg.sample_new_bytes = nb;
            }
            let out_dir = args
                .out_dir
                .unwrap_or_else(|| PathBuf::from("artifacts/baseline"));
            let ds = ByteDataset::load(&cfg.data)?;
            let consume = args.consume_grads || cfg!(feature = "fusion");
            let flush = args.flush_step || cfg!(feature = "fusion");
            let summary = run_training_with_options(
                &cfg,
                &ds,
                &device,
                &args.backend,
                &out_dir,
                args.resume.as_deref(),
                consume,
                flush,
            )?;
            println!("=== TRAINING SUMMARY ===");
            println!(
                "targets={} wall={:.2}s pure_train={:.2}s steady_ms/step={:.2} steady_tok/s={:.1}",
                summary.targets_processed,
                summary.total_wall_secs,
                summary.pure_train_steps_wall_secs,
                summary.steady_state_mean_ms_per_step,
                summary.steady_state_mean_tokens_per_sec
            );
            println!(
                "val_bpb: init={:.6} best={:.6} (step {}) final={:.6} | unigram={:.6} uniform={:.6} | overflows={} final_scale={}",
                summary.init_val.bits_per_byte,
                summary.best_val.bits_per_byte,
                summary.best_val.step,
                summary.final_val.bits_per_byte,
                summary.unigram_baseline.bits_per_byte,
                summary.uniform_baseline.bits_per_byte,
                summary.overflow_steps,
                summary.final_loss_scale
            );
            if let (Some(secs), Some(st), Some(tgts)) = (
                summary.time_to_target_val_bpb_secs,
                summary.step_to_target_val_bpb,
                summary.targets_to_target_val_bpb,
            ) {
                println!(
                    "target_val_bpb={:?}: reached at step={} targets={} pure_train={:.2}s",
                    cfg.target_val_bpb, st, tgts, secs
                );
            }
            Ok(())
        }
        "verify-restart" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let out_dir = args
                .out_dir
                .unwrap_or_else(|| PathBuf::from("artifacts/baseline"));
            let base_ckpt = out_dir.join("checkpoints/step_0500.ckpt");
            let peek_ckpt = load_checkpoint(&base_ckpt)?;
            let mut data_cfg = peek_ckpt
                .meta
                .train_config
                .as_ref()
                .map(|c| c.data.clone())
                .unwrap_or_else(DataConfig::baseline);
            if data_cfg.seq_len > peek_ckpt.meta.model_config.max_seq_len {
                data_cfg.seq_len = peek_ckpt.meta.model_config.max_seq_len;
            }
            let ds = ByteDataset::load(&data_cfg)?;
            let ref_json = out_dir.join("restart_reference_501_510.json");
            let ref_post = out_dir.join("checkpoints/ref_step_0510.ckpt");
            let ref_logits = out_dir.join("restart_probe_logits_step_0510.bin");
            let report = run_restart_verification(
                &base_ckpt,
                &ref_json,
                &ref_post,
                &ref_logits,
                &ds,
                &device,
            )?;
            let out = args
                .out_file
                .unwrap_or_else(|| out_dir.join("restart_check.json"));
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if !report.passed {
                return Err("Check 4 (fresh-process restart verification) FAILED".into());
            }
            println!("PASS: Check 4 (fresh-process step-500 restart & 10-step replay)");
            Ok(())
        }
        "bench" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let mut cfg = BenchConfig::for_shape(8, 128, args.gpu_index);
            cfg.grad_scaler = scaler_cfg.clone();
            apply_shape_overrides(&mut cfg.model, &mut cfg.data, &args)?;
            apply_optim_overrides(&mut cfg.optim, &args)?;
            if let Some(k) = args.grad_accum_steps {
                if k == 0 {
                    return Err("--grad-accum-steps must be >= 1".into());
                }
                cfg.grad_accum_steps = k;
            }
            if let Some(w) = args.warmup_steps {
                cfg.warmup_steps = w;
            }
            if let Some(s) = args.steady_steps {
                cfg.steady_steps = s;
            }
            if let Some(secs) = args.min_steady_secs {
                cfg.min_steady_secs = secs;
            }
            if let Some(max_s) = args.max_steady_steps {
                cfg.max_steady_steps = max_s;
            }
            if let Some(pw) = args.phase_warmup_steps {
                cfg.phase_warmup_steps = pw;
            }
            if let Some(p) = args.phase_steps {
                cfg.phase_steps = p;
            }
            if let Some(poll) = args.poll_ms {
                cfg.poll_ms = poll;
            }
            cfg.consume_grads = args.consume_grads;
            cfg.flush_after_step = args.flush_step;
            if args.metal_trace.is_some() {
                cfg.metal_trace_steps = args.metal_trace_steps.unwrap_or(8);
            }
            let ds = ByteDataset::load(&cfg.data)?;
            let mut report = run_benchmark(&cfg, &ds, &device, &args.backend)?;
            if let Some(trace_path) = args.metal_trace {
                if let Some(trace_report) = report.metal_trace.take() {
                    write_json(&trace_path, &trace_report)?;
                    println!(
                        "metal_trace -> {} (uninstr={:.2} ms, traced={:.2} ms, overhead={:+.2} ms / {:+.2}%)",
                        trace_path.display(),
                        trace_report.uninstrumented_steady_ms_per_step,
                        trace_report.traced_steady_ms_per_step,
                        trace_report.tracing_overhead_ms_per_step,
                        trace_report.tracing_overhead_pct
                    );
                } else {
                    eprintln!(
                        "warning: --metal-trace requested, but metal tracing is unavailable on this build"
                    );
                }
            }
            let arm_tag = match (
                report.device_probe.fusion_enabled,
                report.device_probe.autotune_enabled,
            ) {
                (true, true) => "fusion_autotune",
                (true, false) => "fusion_on",
                (false, true) => "autotune_only",
                (false, false) => "fusion_off",
            };
            let out = args.out_file.unwrap_or_else(|| {
                PathBuf::from(format!(
                    "artifacts/t1/bench_{}_{}_B{}_D{}.json",
                    args.backend, arm_tag, cfg.data.batch_size, cfg.model.d_model
                ))
            });
            write_json(&out, &report)?;

            println!("=== T1 BENCHMARK SUMMARY ({}) ===", out.display());
            println!(
                "backend={} precision={} fusion={} autotune={} linear_accel={} attn={} bias_grad={} emb_bwd={} ln={} gelu={} optim={} skip_empty={} interop={} die={:?}",
                report.device_probe.backend_name,
                report.device_probe.precision_mode,
                report.device_probe.fusion_enabled,
                report.device_probe.autotune_enabled,
                report.device_probe.linear_accel_mode,
                report.device_probe.attn_accel_mode,
                report.device_probe.bias_grad_accel_mode,
                report.device_probe.emb_bwd_accel_mode,
                report.device_probe.ln_accel_mode,
                report.device_probe.gelu_accel_mode,
                report.device_probe.optim_accel_mode,
                report.device_probe.skip_empty_submits,
                report.device_probe.wgpu_metal_interop_registered,
                report.device_probe.registry_entry_id_hex
            );
            let ls = &report.steady_linear_accel_stats;
            if ls.total_accelerated_calls() > 0
                || ls.stock_fallbacks > 0
                || ls.t5_op_fallbacks > 0
                || ls.t4_op_fallbacks > 0
                || ls.t6_optim_fallbacks > 0
            {
                println!(
                    "steady dispatch: fwd={} dx={} dw_mps={} dw_swap_t={} dw_w64_sk={} attn_fwd={} attn_bwd={} bias_fused={} bias_solo={} emb_bwd={} ln={}/{} gelu={}/{} attn16={}/{} amp_lin={}/{} amp_qkv={}/{} gn={} adamw={}(inpl={},oop={}) accum={} contig={} fb={} t5_fb={} t4_fb={} t6_fb={}",
                    ls.mps_f32_fwd,
                    ls.mps_f32_dx,
                    ls.mps_f32_dw,
                    ls.mps_f32_swap_t_dw,
                    ls.w64_splitk_dw,
                    ls.metal_attn_fwd,
                    ls.metal_attn_bwd,
                    ls.metal_bias_grad_fused,
                    ls.metal_bias_grad_standalone,
                    ls.metal_emb_bwd,
                    ls.metal_ln_fwd,
                    ls.metal_ln_bwd,
                    ls.metal_gelu_fwd,
                    ls.metal_gelu_bwd,
                    ls.metal_attn_f16_fwd,
                    ls.metal_attn_f16_bwd,
                    ls.amp_linear_fwd,
                    ls.amp_linear_bwd,
                    ls.amp_qkv_fwd,
                    ls.amp_qkv_bwd,
                    ls.metal_global_norm,
                    ls.metal_adamw,
                    ls.metal_adamw_inplace_tensors,
                    ls.metal_adamw_outofplace_tensors,
                    ls.metal_grad_accum,
                    ls.contiguous_copies,
                    ls.stock_fallbacks,
                    ls.t5_op_fallbacks,
                    ls.t4_op_fallbacks,
                    ls.t6_optim_fallbacks
                );
            }
            println!(
                "shape: B={} accum={} T={} L={} d_model={} n_heads={} d_ff={} params={} ({} tensors) est_gflops/step={:.2}",
                cfg.data.batch_size,
                cfg.grad_accum_steps,
                cfg.data.seq_len,
                cfg.model.n_layers,
                cfg.model.d_model,
                cfg.model.n_heads,
                cfg.model.d_ff,
                report.total_params,
                report.num_param_tensors,
                report.estimated_matmul_flops_per_step / 1e9
            );
            println!(
                "steady ({} steps, {:.2}s): {:.2} ms/step | {:.1} targets/s | {:.3} TFLOP/s | loss {:.4}->{:.4} | finite={} overflows={} scale={}",
                report.steady_steps,
                report.steady_elapsed_secs,
                report.steady_ms_per_step,
                report.steady_targets_per_sec,
                report.steady_achieved_matmul_tflops,
                report.steady_start_loss,
                report.steady_end_loss,
                report.steady_all_finite,
                report.steady_overflow_steps,
                report.final_loss_scale
            );
            println!(
                "phases ({} steps): phased_total={:.2} ms/step (sync_overhead={:+.2} ms / {:+.1}%)",
                report.phase_steps,
                report.total_phased_mean_ms,
                report.phase_sync_overhead_ms,
                report.phase_sync_overhead_pct
            );
            for p in &report.phase_breakdown {
                println!(
                    "  {:20} mean={:7.2} ms  med={:7.2} ms  p90={:7.2} ms  ({:5.1}%)",
                    p.phase, p.stats.mean, p.stats.median, p.stats.p90, p.pct_of_phased_total
                );
            }
            println!(
                "single_die_corroborated={} (ioreg samples={})",
                report.single_die_corroborated, report.steady_ioreg_sample_count
            );
            for dsum in &report.per_die_steady_summary {
                let util_str = dsum.device_utilization_pct.as_ref().map_or_else(
                    || "n/a".to_string(),
                    |u| {
                        format!(
                            "mean={:.1}% med={:.1}% p90={:.1}% max={:.0}%",
                            u.mean, u.median, u.p90, u.max
                        )
                    },
                );
                let delta_mb = dsum
                    .max_vram_delta_bytes
                    .map(|b| (b as f64) / (1024.0 * 1024.0))
                    .unwrap_or(0.0);
                println!(
                    "  die {} selected={:<5} vram_delta={:+7.1} MB  util: {}",
                    dsum.registry_id_hex, dsum.is_selected_device, delta_mb, util_str
                );
            }
            if !report.steady_all_finite || !report.phase_all_finite {
                return Err("benchmark encountered non-finite values".into());
            }
            Ok(())
        }
        "bench-gemm" => {
            let device = build_device(&args.backend, args.gpu_index)?;
            let warmup = args.warmup_iters.unwrap_or(5);
            let iters = args.bench_iters.unwrap_or(20);
            let report = run_burn_gemm_benchmark(
                &device,
                &args.backend,
                args.gpu_index,
                warmup,
                iters,
                args.dump_dir.as_deref(),
                args.group.as_deref(),
            )?;
            let out = args.out_file.unwrap_or_else(|| {
                PathBuf::from(format!("runs/t2/bench_gemm_{}.json", report.backend_arm))
            });
            write_json(&out, &report)?;
            println!(
                "=== BURN GEMM BENCH COMPLETE ({}, single_die_corroborated={}) -> {} ===",
                report.backend_arm,
                report.single_die_corroborated,
                out.display()
            );
            Ok(())
        }
        "eval" => {
            let ckpt_path = args.checkpoint.ok_or("eval requires --checkpoint <FILE>")?;
            let device = build_device(&args.backend, args.gpu_index)?;
            let eval_device = device.clone().without_autodiff();
            let ckpt = load_checkpoint(&ckpt_path)?;
            let mut data_cfg = ckpt
                .meta
                .train_config
                .as_ref()
                .map(|c| c.data.clone())
                .unwrap_or_else(DataConfig::baseline);
            if data_cfg.seq_len > ckpt.meta.model_config.max_seq_len {
                data_cfg.seq_len = ckpt.meta.model_config.max_seq_len;
            }
            let ds = ByteDataset::load(&data_cfg)?;
            if let Some(ref expected_fp) = ckpt.meta.dataset_fingerprint
                && ds.fingerprint != *expected_fp
            {
                return Err(format!(
                    "dataset fingerprint mismatch during eval: checkpoint expects {:?}, loaded {:?}",
                    expected_fp, ds.fingerprint
                ));
            }
            let model =
                CausalLm::from_host_weights(&ckpt.meta.model_config, &ckpt.weights, &eval_device);
            let eval_cache =
                CausalRuntimeCache::new(ckpt.meta.model_config.max_seq_len, &eval_device);
            let ev = evaluate_validation(
                &model,
                &ds,
                data_cfg.batch_size,
                &eval_device,
                &eval_cache,
                ckpt.meta.step,
                ckpt.meta.targets_processed,
            )?;
            println!(
                "checkpoint={} sha256={}",
                ckpt_path.display(),
                ckpt.file_sha256
            );
            println!("{}", serde_json::to_string_pretty(&ev).unwrap());
            Ok(())
        }
        "sample" => {
            let ckpt_path = args
                .checkpoint
                .ok_or("sample requires --checkpoint <FILE>")?;
            let device = build_device(&args.backend, args.gpu_index)?;
            let eval_device = device.clone().without_autodiff();
            let ckpt = load_checkpoint(&ckpt_path)?;
            let model =
                CausalLm::from_host_weights(&ckpt.meta.model_config, &ckpt.weights, &eval_device);
            let eval_cache =
                CausalRuntimeCache::new(ckpt.meta.model_config.max_seq_len, &eval_device);
            let prompt = args
                .prompt
                .unwrap_or_else(|| DEFAULT_SAMPLE_PROMPT.to_string());
            let new_bytes = args.new_bytes.unwrap_or(160);
            let sample = generate_greedy(
                &model,
                &eval_device,
                &eval_cache,
                &prompt,
                new_bytes,
                "cli_sample",
                ckpt.meta.step,
            )?;
            println!("{}", serde_json::to_string_pretty(&sample).unwrap());
            Ok(())
        }
        other => Err(format!("unknown command: {other}\n\n{}", usage())),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {err}");
        process::exit(1);
    }
}
