use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::optim::GradScalerConfig;

pub const EXPECTED_TINY_SHAKESPEARE_BYTES: usize = 1_115_394;
pub const EXPECTED_TINY_SHAKESPEARE_SHA256: &str =
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed";
pub const DEFAULT_TRAIN_BYTES: usize = 1_003_854;
pub const DEFAULT_VAL_BYTES: usize = 111_540;
pub const DEFAULT_SAMPLE_PROMPT: &str = "FIRST CITIZEN:\nBefore we proceed any further, ";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub ln_eps: f64,
    pub init_seed: u64,
    pub init_std: f32,
    pub linear_bias: bool,
}

impl ModelConfig {
    pub fn baseline() -> Self {
        Self {
            vocab_size: 256,
            max_seq_len: 128,
            n_layers: 4,
            d_model: 128,
            n_heads: 4,
            d_ff: 512,
            ln_eps: 1e-5,
            init_seed: 42,
            init_std: 0.02,
            linear_bias: true,
        }
    }

    pub fn tiny_reference() -> Self {
        Self {
            vocab_size: 256,
            max_seq_len: 16,
            n_layers: 2,
            d_model: 64,
            n_heads: 4,
            d_ff: 256,
            ln_eps: 1e-5,
            init_seed: 42,
            init_std: 0.02,
            linear_bias: true,
        }
    }

    /// Baseline 4-layer causal LM scaled to `d_model`, keeping `d_head = 32` (`n_heads = d_model / 32`)
    /// and `d_ff = 4 * d_model`. At `d_model = 128`, this is identical to `ModelConfig::baseline()`.
    pub fn with_width(d_model: usize) -> Self {
        assert!(
            d_model >= 32 && d_model.is_multiple_of(32),
            "d_model ({d_model}) must be a positive multiple of 32"
        );
        let mut cfg = Self::baseline();
        cfg.d_model = d_model;
        cfg.n_heads = d_model / 32;
        cfg.d_ff = 4 * d_model;
        cfg.validate();
        cfg
    }

    pub fn validate(&self) {
        assert!(self.vocab_size > 0, "vocab_size must be > 0");
        assert!(self.max_seq_len > 0, "max_seq_len must be > 0");
        assert!(self.n_layers > 0, "n_layers must be > 0");
        assert!(self.d_model > 0, "d_model must be > 0");
        assert!(self.n_heads > 0, "n_heads must be > 0");
        assert_eq!(
            self.d_model % self.n_heads,
            0,
            "d_model ({}) must be divisible by n_heads ({})",
            self.d_model,
            self.n_heads
        );
        assert!(self.d_ff > 0, "d_ff must be > 0");
    }

    pub fn d_head(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Residual output projection std following GPT-2 scaling: init_std / sqrt(2 * n_layers).
    pub fn residual_init_std(&self) -> f32 {
        self.init_std / ((2 * self.n_layers) as f32).sqrt()
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LrSchedule {
    #[default]
    Constant,
    Cosine,
}

impl LrSchedule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Cosine => "cosine",
        }
    }
}

impl FromStr for LrSchedule {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "constant" | "const" => Ok(Self::Constant),
            "cosine" | "cos" => Ok(Self::Cosine),
            other => Err(format!(
                "invalid --lr-schedule `{other}`; expected constant or cosine"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointPolicy {
    #[default]
    All,
    Final,
    None,
}

impl CheckpointPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Final => "final",
            Self::None => "none",
        }
    }
}

impl FromStr for CheckpointPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "final" => Ok(Self::Final),
            "none" | "off" => Ok(Self::None),
            other => Err(format!(
                "invalid --save-checkpoints `{other}`; expected all, final, or none"
            )),
        }
    }
}

fn default_one() -> usize {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OptimConfig {
    pub lr: f64,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    #[serde(default)]
    pub lr_schedule: LrSchedule,
    #[serde(default)]
    pub lr_warmup_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr_min: Option<f64>,
}

impl OptimConfig {
    pub fn baseline() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-8,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            lr_schedule: LrSchedule::Constant,
            lr_warmup_steps: 0,
            lr_min: None,
        }
    }

    /// Compute scheduled learning rate for 1-indexed optimizer step `step` out of `total_steps`.
    /// When `lr_warmup_steps == 0` and `lr_schedule == LrSchedule::Constant`, returns `self.lr`
    /// identically (preserving T0-T5 bit-exactness).
    pub fn lr_for_step(&self, step: usize, total_steps: usize) -> f64 {
        if self.lr_warmup_steps == 0 && self.lr_schedule == LrSchedule::Constant {
            return self.lr;
        }
        if self.lr_warmup_steps > 0 && step <= self.lr_warmup_steps {
            let frac = (step.max(1) as f64) / (self.lr_warmup_steps as f64);
            return self.lr * frac;
        }
        match self.lr_schedule {
            LrSchedule::Constant => self.lr,
            LrSchedule::Cosine => {
                let min_lr = self.lr_min.unwrap_or(self.lr * 0.1);
                let decay_steps = total_steps.saturating_sub(self.lr_warmup_steps).max(1);
                let progress = ((step.saturating_sub(self.lr_warmup_steps)) as f64
                    / (decay_steps as f64))
                    .clamp(0.0, 1.0);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                min_lr + (self.lr - min_lr) * cosine
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DataConfig {
    pub dataset_path: String,
    pub expected_bytes: usize,
    pub expected_sha256: String,
    pub train_bytes: usize,
    pub val_bytes: usize,
    pub val_windows: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub sampler_seed: u64,
}

impl DataConfig {
    pub fn baseline() -> Self {
        Self {
            dataset_path: "data/tinyshakespeare/input.txt".to_string(),
            expected_bytes: EXPECTED_TINY_SHAKESPEARE_BYTES,
            expected_sha256: EXPECTED_TINY_SHAKESPEARE_SHA256.to_string(),
            train_bytes: DEFAULT_TRAIN_BYTES,
            val_bytes: DEFAULT_VAL_BYTES,
            val_windows: 64,
            batch_size: 8,
            seq_len: 128,
            sampler_seed: 42,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainConfig {
    pub model: ModelConfig,
    pub optim: OptimConfig,
    pub data: DataConfig,
    pub total_steps: usize,
    pub eval_interval: usize,
    pub restart_checkpoint_step: usize,
    pub restart_replay_steps: usize,
    pub sample_prompt: String,
    pub sample_new_bytes: usize,
    pub gpu_index: usize,
    #[serde(default)]
    pub grad_scaler: GradScalerConfig,
    #[serde(default = "default_one")]
    pub grad_accum_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_val_bpb: Option<f64>,
    #[serde(default)]
    pub stop_at_target: bool,
    #[serde(default)]
    pub save_checkpoints: CheckpointPolicy,
}

impl TrainConfig {
    pub fn baseline(gpu_index: usize) -> Self {
        Self {
            model: ModelConfig::baseline(),
            optim: OptimConfig::baseline(),
            data: DataConfig::baseline(),
            total_steps: 1000,
            eval_interval: 100,
            restart_checkpoint_step: 500,
            restart_replay_steps: 10,
            sample_prompt: DEFAULT_SAMPLE_PROMPT.to_string(),
            sample_new_bytes: 160,
            gpu_index,
            grad_scaler: GradScalerConfig::disabled(),
            grad_accum_steps: 1,
            target_val_bpb: None,
            stop_at_target: false,
            save_checkpoints: CheckpointPolicy::All,
        }
    }
}
