use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::checkpoint::{load_checkpoint, save_checkpoint};
use crate::config::{ModelConfig, OptimConfig, TrainConfig};
use crate::data::{ByteBatch, ByteDataset, TrainSampler, extract_batch};
use crate::metal_linear::{
    BellowsOptimBackend, MetalOpMode, optim_accel_mode, skip_empty_submits,
    wait_all_wgpu_metal_last_cbs,
};
use crate::model::{CausalLm, CausalRuntimeCache, HostTensor, generate_initial_weights};
use crate::optim::{
    GlobalClipAdamW, GradAccumulator, extract_grads_borrowing, extract_grads_consuming,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CausalityReport {
    pub backend: String,
    pub dataloader_handcheck_passed: bool,
    pub first_position_all_finite: bool,
    pub all_logits_finite: bool,
    pub suffix_perturbation_k1_max_abs: f32,
    pub suffix_perturbation_k8_max_abs: f32,
    pub suffix_perturbation_k15_max_abs: f32,
    pub batch_isolation_max_abs: f32,
    pub past_to_future_effect_max_abs: f32,
    pub per_head_causality_max_abs: Vec<f32>,
    pub per_head_past_to_future_max_abs: Vec<f32>,
    pub backward_future_pos_emb_grad_max_abs: f32,
    pub backward_future_tok_emb_grad_max_abs: f32,
    pub backward_past_pos_emb_grad_max_abs: f32,
    pub tolerance: f32,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorDiffStats {
    pub name: String,
    pub num_elements: usize,
    pub all_finite: bool,
    pub max_abs: f64,
    pub ref_l2: f64,
    pub diff_l2: f64,
    pub rel_l2: f64,
    pub near_zero_ref: bool,
    /// Worst-case ratio `|a - ref| / (atol + rtol * |ref|)` (<= 1.0 means elementwise pass).
    pub max_elemwise_ratio: f64,
    pub elemwise_pass: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GroupRefReport {
    pub group: String,
    pub num_elements: usize,
    pub grad_diff: TensorDiffStats,
    pub updated_weight_diff: TensorDiffStats,
    pub weight_delta_diff: TensorDiffStats,
    pub flex_update_l2: f64,
    pub vega_update_l2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateOutlier {
    pub param: String,
    pub index: usize,
    pub g_flex: f32,
    pub g_vega: f32,
    pub g_abs_diff: f64,
    pub g_clipped_flex: f32,
    pub g_clipped_vega: f32,
    pub w_init: f32,
    pub w_flex: f32,
    pub w_vega: f32,
    pub w_abs_diff: f64,
    /// Analytical step-1 AdamW sensitivity `lr * eps / (|g_clip| + eps)^2`.
    pub adam_step1_sensitivity: f64,
    /// Linearized first-order estimate `adam_step1_sensitivity * |g_clip_vega - g_clip_flex|`.
    pub predicted_amplified_diff: f64,
    /// Exact FP64 analytical step-1 AdamW weight difference `|w_exact(g_vega) - w_exact(g_flex)|`.
    pub expected_w_diff_exact_adamw: f64,
    /// Residual `|(w_vega - w_flex) - (w_exact(g_vega) - w_exact(g_flex))|` isolating any non-gradient error.
    pub residual_vs_exact_adamw: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiStepTrajectoryReport {
    pub steps: usize,
    pub all_finite: bool,
    pub max_loss_abs_diff: f64,
    pub final_logits_max_abs: f64,
    pub final_logits_rel_l2: f64,
    pub final_weight_max_abs: f64,
    pub final_weight_global_rel_l2: f64,
    pub final_weight_max_param_rel_l2: f64,
    pub per_step_losses: Vec<(usize, f32, f32, f64)>,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReferenceCheckReport {
    pub init_checkpoint_path: String,
    pub init_checkpoint_sha256: String,
    pub model_config: ModelConfig,
    pub optim_config: OptimConfig,
    pub batch_size: usize,
    pub seq_len: usize,
    pub elemwise_atol: f64,
    pub elemwise_rtol: f64,
    pub flex_loss: f32,
    pub vega_loss: f32,
    pub loss_abs_diff: f64,
    pub flex_pre_clip_grad_norm: f32,
    pub vega_pre_clip_grad_norm: f32,
    pub grad_norm_abs_diff: f64,
    pub logits_diff: TensorDiffStats,
    pub worst_grad_max_abs: f64,
    pub worst_grad_rel_l2: f64,
    pub worst_grad_elemwise_ratio: f64,
    pub worst_updated_weight_max_abs: f64,
    pub worst_updated_weight_rel_l2: f64,
    pub worst_updated_weight_elemwise_ratio: f64,
    pub worst_weight_delta_max_abs: f64,
    /// Isolated AdamW check feeding identical Flex gradients to both Flex and Vega AdamW.
    pub isolated_adamw_max_abs: f64,
    pub isolated_adamw_rel_l2: f64,
    pub isolated_adamw_passed: bool,
    pub strict_end_to_end_elemwise_passed: bool,
    pub update_outliers: Vec<UpdateOutlier>,
    pub multistep_trajectory: MultiStepTrajectoryReport,
    pub all_blocks_updated: bool,
    pub all_finite: bool,
    pub passed: bool,
    pub groups: Vec<GroupRefReport>,
    pub per_param_grad: Vec<TensorDiffStats>,
    pub per_param_updated_weight: Vec<TensorDiffStats>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverfitReport {
    pub steps_run: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub min_loss: f32,
    pub reduction_fraction: f64,
    pub reduction_percent: f64,
    pub target_reduction_percent: f64,
    pub all_finite: bool,
    pub passed: bool,
    pub batch_offsets: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RestartStepRecord {
    pub step: usize,
    pub batch_offsets: Vec<usize>,
    pub loss: f32,
    /// `None` when the step skipped due to gradient overflow (serializes as `null` in JSON;
    /// backwards-compatible with existing finite float values in pre-T4 JSON files).
    pub pre_clip_grad_norm: Option<f32>,
    pub clip_scale: f32,
    #[serde(default)]
    pub skipped_overflow: bool,
    #[serde(default)]
    pub loss_scale: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RestartReference {
    pub base_step: usize,
    pub base_checkpoint_path: String,
    pub base_checkpoint_sha256: String,
    pub post_checkpoint_path: String,
    pub post_checkpoint_sha256: String,
    pub probe_inputs: Vec<i32>,
    pub probe_batch_size: usize,
    pub probe_seq_len: usize,
    pub probe_logits_f32_sha256: String,
    pub probe_logits_len: usize,
    pub steps: Vec<RestartStepRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RestartVerificationReport {
    pub base_step: usize,
    pub replayed_steps: usize,
    pub batch_ids_exact_match: bool,
    pub all_finite: bool,
    pub max_loss_abs_diff: f64,
    pub max_loss_rel_diff: f64,
    pub max_grad_norm_abs_diff: f64,
    pub probe_logits_diff: TensorDiffStats,
    pub worst_weight_max_abs: f64,
    pub worst_weight_rel_l2: f64,
    pub worst_weight_delta_max_abs: f64,
    pub worst_weight_delta_rel_l2: f64,
    pub worst_adam_m1_max_abs: f64,
    pub worst_adam_m2_max_abs: f64,
    pub loss_tolerance: f64,
    pub grad_norm_tolerance: f64,
    pub logit_tolerance: f64,
    pub weight_tolerance: f64,
    pub adam_moment_tolerance: f64,
    pub passed: bool,
    pub per_step_loss_diffs: Vec<(usize, f32, f32, f64)>,
}

pub fn compare_slices(
    name: &str,
    actual: &[f32],
    reference: &[f32],
    atol: f64,
    rtol: f64,
) -> TensorDiffStats {
    assert_eq!(
        actual.len(),
        reference.len(),
        "length mismatch comparing {name}: {} vs {}",
        actual.len(),
        reference.len()
    );
    let mut all_finite = true;
    let mut max_abs = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    let mut max_ratio = 0.0_f64;

    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            all_finite = false;
        }
        let af = a as f64;
        let rf = r as f64;
        let d = (af - rf).abs();
        if d > max_abs {
            max_abs = d;
        }
        ref_sq += rf * rf;
        diff_sq += d * d;
        let tol = atol + rtol * rf.abs();
        let ratio = d / tol;
        if ratio > max_ratio {
            max_ratio = ratio;
        }
    }

    let ref_l2 = ref_sq.sqrt();
    let diff_l2 = diff_sq.sqrt();
    let near_zero_ref = ref_l2 < 1e-6;
    let rel_l2 = if ref_l2 > 1e-12 {
        diff_l2 / ref_l2
    } else if diff_l2 == 0.0 {
        0.0
    } else {
        diff_l2 / 1e-12
    };
    let elemwise_pass = all_finite && max_ratio <= 1.0;

    TensorDiffStats {
        name: name.to_string(),
        num_elements: actual.len(),
        all_finite,
        max_abs,
        ref_l2,
        diff_l2,
        rel_l2,
        near_zero_ref,
        max_elemwise_ratio: max_ratio,
        elemwise_pass,
    }
}

/// Hand-checked data loader alignment check (usable in unit tests and CLI check).
pub fn verify_dataloader_handcheck() -> Result<(), String> {
    let seq: Vec<u8> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18];
    let batch = extract_batch(&seq, &[0, 4], 4);
    if batch.inputs != vec![10, 11, 12, 13, 14, 15, 16, 17] {
        return Err(format!("unexpected inputs: {:?}", batch.inputs));
    }
    if batch.targets != vec![11, 12, 13, 14, 15, 16, 17, 18] {
        return Err(format!("unexpected targets: {:?}", batch.targets));
    }
    Ok(())
}

/// Check 1: Causality & alignment on the supplied device (Flex or Vega).
pub fn run_causality_check(
    device: &Device,
    backend_label: &str,
) -> Result<CausalityReport, String> {
    verify_dataloader_handcheck()?;

    let eval_device = device.clone().without_autodiff();
    let cfg = ModelConfig::tiny_reference(); // 2 layers, d=64, 4 heads, T=16
    let model = CausalLm::init_seeded(&cfg, &eval_device);
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &eval_device);

    let b = 4usize;
    let t = 16usize;
    let v = cfg.vocab_size;

    // Base tokens: varied bytes across all 4 batch items.
    let mut base_ids = vec![0i32; b * t];
    for bi in 0..b {
        for ti in 0..t {
            base_ids[bi * t + ti] = ((bi * 37 + ti * 13 + 7) % 256) as i32;
        }
    }

    let run_logits = |ids: &[i32]| -> Vec<f32> {
        let x = Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [b, t]), &eval_device);
        model
            .forward(x, &cache)
            .to_data()
            .try_to_vec::<f32>()
            .expect("expected f32 logits")
    };

    let base_logits = run_logits(&base_ids);
    let all_logits_finite = base_logits.iter().all(|x| x.is_finite());
    let mut first_pos_finite = true;
    for bi in 0..b {
        let start = (bi * t) * v;
        if !base_logits[start..start + v].iter().all(|x| x.is_finite()) {
            first_pos_finite = false;
        }
    }

    let suffix_max_diff = |k: usize| -> f32 {
        let mut mod_ids = base_ids.clone();
        for bi in 0..b {
            for ti in k..t {
                mod_ids[bi * t + ti] = (mod_ids[bi * t + ti] + 101) % 256;
            }
        }
        let mod_logits = run_logits(&mod_ids);
        let mut max_d = 0.0_f32;
        for bi in 0..b {
            for ti in 0..k {
                let off = (bi * t + ti) * v;
                for vi in 0..v {
                    let d = (base_logits[off + vi] - mod_logits[off + vi]).abs();
                    if d > max_d {
                        max_d = d;
                    }
                }
            }
        }
        max_d
    };

    let k1 = suffix_max_diff(1);
    let k8 = suffix_max_diff(8);
    let k15 = suffix_max_diff(15);

    // Batch isolation: perturb EVERY position in batch item 2 only; batch items 0, 1, 3 must be unchanged.
    let mut batch2_mod = base_ids.clone();
    for ti in 0..t {
        batch2_mod[2 * t + ti] = (batch2_mod[2 * t + ti] + 73) % 256;
    }
    let batch2_logits = run_logits(&batch2_mod);
    let mut batch_iso_max = 0.0_f32;
    for bi in [0usize, 1, 3] {
        for ti in 0..t {
            let off = (bi * t + ti) * v;
            for vi in 0..v {
                let d = (base_logits[off + vi] - batch2_logits[off + vi]).abs();
                if d > batch_iso_max {
                    batch_iso_max = d;
                }
            }
        }
    }

    // Past-to-future influence: perturb position 0 only; later positions 1..T MUST change.
    let mut past_mod = base_ids.clone();
    for bi in 0..b {
        past_mod[bi * t] = (past_mod[bi * t] + 55) % 256;
    }
    let past_logits = run_logits(&past_mod);
    let mut past_effect_max = 0.0_f32;
    for bi in 0..b {
        for ti in 1..t {
            let off = (bi * t + ti) * v;
            for vi in 0..v {
                let d = (base_logits[off + vi] - past_logits[off + vi]).abs();
                if d > past_effect_max {
                    past_effect_max = d;
                }
            }
        }
    }

    // Per-head causality check: isolate each head's V projection in every block to verify
    // both (a) zero future-to-past leakage and (b) non-zero past-to-future flow per head.
    let init_w = generate_initial_weights(&cfg);
    let mut per_head_max = Vec::with_capacity(cfg.n_heads);
    let mut per_head_past_max = Vec::with_capacity(cfg.n_heads);
    let dh = cfg.d_head();
    let d = cfg.d_model;
    let mut mod_suffix_8 = base_ids.clone();
    for bi in 0..b {
        for ti in 8..t {
            mod_suffix_8[bi * t + ti] = (mod_suffix_8[bi * t + ti] + 101) % 256;
        }
    }
    for head in 0..cfg.n_heads {
        let mut w_head = init_w.clone();
        // Zero out all columns of w_v in every block except the slice for `head`.
        for layer in 0..cfg.n_layers {
            let key = format!("blocks.{layer}.attn.w_v.weight");
            let ht = w_head.get_mut(&key).unwrap();
            for row in 0..d {
                for col in 0..d {
                    if col < head * dh || col >= (head + 1) * dh {
                        ht.data[row * d + col] = 0.0;
                    }
                }
            }
        }
        let m_head = CausalLm::from_host_weights(&cfg, &w_head, &eval_device);
        let x0 =
            Tensor::<2, Int>::from_data(TensorData::new(base_ids.clone(), [b, t]), &eval_device);
        let x1 = Tensor::<2, Int>::from_data(
            TensorData::new(mod_suffix_8.clone(), [b, t]),
            &eval_device,
        );
        let x_past =
            Tensor::<2, Int>::from_data(TensorData::new(past_mod.clone(), [b, t]), &eval_device);
        let l0 = m_head
            .forward(x0, &cache)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let l1 = m_head
            .forward(x1, &cache)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let l_past = m_head
            .forward(x_past, &cache)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut hmax = 0.0_f32;
        for bi in 0..b {
            for ti in 0..8 {
                let off = (bi * t + ti) * v;
                for vi in 0..v {
                    let diff = (l0[off + vi] - l1[off + vi]).abs();
                    if diff > hmax {
                        hmax = diff;
                    }
                }
            }
        }
        let mut hpast = 0.0_f32;
        for bi in 0..b {
            for ti in 1..t {
                let off = (bi * t + ti) * v;
                for vi in 0..v {
                    let diff = (l0[off + vi] - l_past[off + vi]).abs();
                    if diff > hpast {
                        hpast = diff;
                    }
                }
            }
        }
        per_head_max.push(hmax);
        per_head_past_max.push(hpast);
    }

    // Backward causality check on autodiff `device`:
    // Use disjoint token IDs for prefix [0..8] (`10..42`) vs suffix [8..16] (`150..182`).
    // A loss depending ONLY on logits[.., 0..8, ..] must produce ZERO gradient into
    // `pos_emb.weight[8..16]` and `tok_emb.weight[150..182]`, and non-zero gradient into `pos_emb[0..8]`.
    let ad_model = CausalLm::from_host_weights(&cfg, &init_w, device);
    let ad_cache = CausalRuntimeCache::new(cfg.max_seq_len, device);
    let mut disjoint_ids = vec![0i32; b * t];
    for bi in 0..b {
        for ti in 0..8 {
            disjoint_ids[bi * t + ti] = (10 + (bi * 8 + ti) % 32) as i32;
        }
        for ti in 8..t {
            disjoint_ids[bi * t + ti] = (150 + (bi * 8 + (ti - 8)) % 32) as i32;
        }
    }
    let ad_x = Tensor::<2, Int>::from_data(TensorData::new(disjoint_ids, [b, t]), device);
    let ad_logits = ad_model.forward(ad_x, &ad_cache);
    let prefix_loss = ad_logits.slice([0..b, 0..8, 0..v]).square().mean();
    let ad_grads = prefix_loss.backward();
    let ad_host_grads = ad_model.export_host_grads(&ad_grads);
    let pos_g = &ad_host_grads["pos_emb.weight"].data;
    let tok_g = &ad_host_grads["tok_emb.weight"].data;
    let mut backward_past_pos_max = 0.0_f32;
    let mut backward_future_pos_max = 0.0_f32;
    for pos in 0..8 {
        for j in 0..d {
            backward_past_pos_max = backward_past_pos_max.max(pos_g[pos * d + j].abs());
        }
    }
    for pos in 8..t {
        for j in 0..d {
            backward_future_pos_max = backward_future_pos_max.max(pos_g[pos * d + j].abs());
        }
    }
    let mut backward_future_tok_max = 0.0_f32;
    for tok in 150..182 {
        for j in 0..d {
            backward_future_tok_max = backward_future_tok_max.max(tok_g[tok * d + j].abs());
        }
    }

    let tol = 1e-5_f32;
    let passed = all_logits_finite
        && first_pos_finite
        && k1 <= tol
        && k8 <= tol
        && k15 <= tol
        && batch_iso_max <= tol
        && past_effect_max > 1e-4
        && per_head_max.iter().all(|&m| m <= tol)
        && per_head_past_max.iter().all(|&m| m > 1e-4)
        && backward_future_pos_max <= tol
        && backward_future_tok_max <= tol
        && backward_past_pos_max > 1e-6;

    Ok(CausalityReport {
        backend: backend_label.to_string(),
        dataloader_handcheck_passed: true,
        first_position_all_finite: first_pos_finite,
        all_logits_finite,
        suffix_perturbation_k1_max_abs: k1,
        suffix_perturbation_k8_max_abs: k8,
        suffix_perturbation_k15_max_abs: k15,
        batch_isolation_max_abs: batch_iso_max,
        past_to_future_effect_max_abs: past_effect_max,
        per_head_causality_max_abs: per_head_max,
        per_head_past_to_future_max_abs: per_head_past_max,
        backward_future_pos_emb_grad_max_abs: backward_future_pos_max,
        backward_future_tok_emb_grad_max_abs: backward_future_tok_max,
        backward_past_pos_emb_grad_max_abs: backward_past_pos_max,
        tolerance: tol,
        passed,
    })
}

fn param_group_name(param_name: &str) -> String {
    if param_name.starts_with("tok_emb.") {
        "tok_emb".to_string()
    } else if param_name.starts_with("pos_emb.") {
        "pos_emb".to_string()
    } else if param_name.starts_with("ln_f.") {
        "ln_f".to_string()
    } else if param_name.starts_with("lm_head.") {
        "lm_head".to_string()
    } else if let Some(rest) = param_name.strip_prefix("blocks.") {
        let parts: Vec<&str> = rest.split('.').collect();
        // e.g. blocks.0.attn.w_q.weight -> blocks.0.attn.w_q
        // e.g. blocks.0.ln1.gamma -> blocks.0.ln1
        // e.g. blocks.0.mlp.fc1.weight -> blocks.0.mlp.fc1
        if parts.len() >= 2 {
            let block = parts[0];
            match parts[1] {
                "ln1" => format!("blocks.{block}.ln1"),
                "ln2" => format!("blocks.{block}.ln2"),
                "attn" if parts.len() >= 3 => format!("blocks.{block}.attn.{}", parts[2]),
                "mlp" if parts.len() >= 3 => format!("blocks.{block}.mlp.{}", parts[2]),
                other => format!("blocks.{block}.{other}"),
            }
        } else {
            param_name.to_string()
        }
    } else {
        param_name.to_string()
    }
}

struct SingleStepTrace {
    logits: Vec<f32>,
    loss: f32,
    pre_clip_grad_norm: f32,
    clip_scale: f32,
    grads: BTreeMap<String, HostTensor>,
    updated_weights: BTreeMap<String, HostTensor>,
}

fn run_single_step_from_checkpoint(
    ckpt_path: &Path,
    optim_cfg: &OptimConfig,
    batch: &ByteBatch,
    device: &Device,
) -> Result<SingleStepTrace, String> {
    let loaded = load_checkpoint(ckpt_path)?;
    let mut model = CausalLm::from_host_weights(&loaded.meta.model_config, &loaded.weights, device);
    model.audit_device_placement(device, true);
    let cache = CausalRuntimeCache::new(loaded.meta.model_config.max_seq_len, device);
    let mut optim = GlobalClipAdamW::new(optim_cfg);

    let (x, y) = batch.to_tensors(device);
    let (logits_t, loss_t) = model.forward_with_loss(x, y, &cache);
    let logits = logits_t
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("failed to read logits: {e:?}"))?;
    let grads = loss_t.clone().backward();
    let host_grads = model.export_host_grads(&grads);
    let stats = optim.step_with_loss(&mut model, loss_t, &grads)?;
    device
        .sync()
        .map_err(|e| format!("device sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }
    optim.audit_device_placement(device);
    model.audit_device_placement(device, true);

    let updated_weights = model.export_host_weights();
    Ok(SingleStepTrace {
        logits,
        loss: stats.loss,
        pre_clip_grad_norm: stats.pre_clip_grad_norm,
        clip_scale: stats.clip_scale,
        grads: host_grads,
        updated_weights,
    })
}

/// Run one AdamW step on `device` given IDENTICAL host weights and IDENTICAL host gradients,
/// isolating the AdamW GPU math from upstream FP32 matmul/GELU reduction order differences.
/// When `use_active_optim_backend` is true and `--optim-backend metal` is active, exercises the
/// batched Metal AdamW kernel (`bellows_adamw_multi`); otherwise uses stock Burn `AdamW`.
fn run_isolated_adamw_on_device(
    weights: &BTreeMap<String, HostTensor>,
    grads: &BTreeMap<String, HostTensor>,
    clip_scale: f32,
    optim_cfg: &OptimConfig,
    device: &Device,
    use_active_optim_backend: bool,
) -> Result<BTreeMap<String, HostTensor>, String> {
    use burn::backend::Dispatch;
    use burn::backend::tensor::FloatTensor;
    use burn::optim::{AdamWConfig, Optimizer};
    let inner = device.clone().without_autodiff();

    if use_active_optim_backend && optim_accel_mode() == MetalOpMode::Metal {
        let n = weights.len();
        let mut meta = Vec::with_capacity(n);
        let mut ws: Vec<FloatTensor<Dispatch>> = Vec::with_capacity(n);
        let mut gs: Vec<FloatTensor<Dispatch>> = Vec::with_capacity(n);
        let mut wd_factors = Vec::with_capacity(n);
        for (name, w) in weights {
            let g = &grads[name];
            let rank = w.shape.len();
            let wd = if crate::model::param_uses_weight_decay(name, rank) {
                optim_cfg.weight_decay as f64
            } else {
                0.0
            };
            wd_factors.push((1.0_f64 - optim_cfg.lr * wd) as f32);
            match rank {
                1 => {
                    ws.push(w.to_tensor_1d(&inner).into_dispatch());
                    gs.push(g.to_tensor_1d(&inner).into_dispatch());
                }
                2 => {
                    ws.push(w.to_tensor_2d(&inner).into_dispatch());
                    gs.push(g.to_tensor_2d(&inner).into_dispatch());
                }
                r => return Err(format!("unexpected rank {r} for {name}")),
            }
            meta.push((name.clone(), rank));
        }
        let inv_bc1 = (1.0_f64 / (1.0_f64 - optim_cfg.beta1 as f64)) as f32;
        let inv_bc2 = (1.0_f64 / (1.0_f64 - optim_cfg.beta2 as f64)) as f32;
        let mut outs = Dispatch::bellows_adamw_multi(
            ws,
            gs,
            Vec::new(),
            Vec::new(),
            wd_factors,
            true,
            optim_cfg.lr as f32,
            optim_cfg.beta1,
            optim_cfg.beta2,
            inv_bc1,
            inv_bc2,
            optim_cfg.epsilon,
            clip_scale,
        );
        outs.truncate(n);
        inner
            .sync()
            .map_err(|e| format!("isolated metal adamw sync failed: {e:?}"))?;
        if skip_empty_submits() {
            wait_all_wgpu_metal_last_cbs()?;
        }
        let mut out = BTreeMap::new();
        for ((name, rank), w_prim) in meta.into_iter().zip(outs) {
            let ht = match rank {
                1 => HostTensor::from_tensor_1d(&Tensor::<1>::from_dispatch(w_prim)),
                2 => HostTensor::from_tensor_2d(&Tensor::<2>::from_dispatch(w_prim)),
                _ => unreachable!(),
            };
            out.insert(name, ht);
        }
        return Ok(out);
    }

    let opt_decay = AdamWConfig::new()
        .with_beta_1(optim_cfg.beta1)
        .with_beta_2(optim_cfg.beta2)
        .with_epsilon(optim_cfg.epsilon)
        .with_weight_decay(optim_cfg.weight_decay)
        .build();
    let opt_no_decay = AdamWConfig::new()
        .with_beta_1(optim_cfg.beta1)
        .with_beta_2(optim_cfg.beta2)
        .with_epsilon(optim_cfg.epsilon)
        .with_weight_decay(0.0)
        .build();

    let mut out = BTreeMap::new();
    for (name, w) in weights {
        let g = &grads[name];
        let use_decay = crate::model::param_uses_weight_decay(name, w.shape.len());
        let opt = if use_decay { &opt_decay } else { &opt_no_decay };
        let ht = match w.shape.len() {
            1 => {
                let wt = w.to_tensor_1d(&inner);
                let mut gt = g.to_tensor_1d(&inner);
                if clip_scale < 1.0 {
                    gt = gt.mul_scalar(clip_scale);
                }
                let (w_new, _) = opt.step(optim_cfg.lr, wt, gt, None);
                HostTensor::from_tensor_1d(&w_new)
            }
            2 => {
                let wt = w.to_tensor_2d(&inner);
                let mut gt = g.to_tensor_2d(&inner);
                if clip_scale < 1.0 {
                    gt = gt.mul_scalar(clip_scale);
                }
                let (w_new, _) = opt.step(optim_cfg.lr, wt, gt, None);
                HostTensor::from_tensor_2d(&w_new)
            }
            r => return Err(format!("unexpected rank {r} for {name}")),
        };
        out.insert(name.clone(), ht);
    }
    inner
        .sync()
        .map_err(|e| format!("isolated adamw sync failed: {e:?}"))?;
    Ok(out)
}

/// Check 2: Load identical serialized weights and token IDs (with repeated tokens) on Flex and Vega,
/// compare logits, mean loss, per-group & per-parameter gradients, and 1 AdamW update.
pub fn run_reference_check(
    flex_device: &Device,
    vega_device: &Device,
    init_ckpt_path: &Path,
) -> Result<ReferenceCheckReport, String> {
    let model_cfg = ModelConfig::tiny_reference();
    let optim_cfg = OptimConfig::baseline();
    let b = 4usize;
    let t = model_cfg.max_seq_len; // 16

    // Construct deterministic sequences containing repeated token IDs across positions and batches.
    let pattern: &[u8] = b"the the thee   \nFirst Citizen:\n\x00\xff\x00\xffthe ";
    let mut inputs = Vec::with_capacity(b * t);
    let mut targets = Vec::with_capacity(b * t);
    for bi in 0..b {
        for ti in 0..t {
            let idx = (bi * 5 + ti) % (pattern.len() - 1);
            inputs.push(pattern[idx] as i32);
            targets.push(pattern[idx + 1] as i32);
        }
    }
    let batch = ByteBatch {
        offsets: vec![0, 5, 10, 15],
        batch_size: b,
        seq_len: t,
        inputs,
        targets,
    };

    // Serialize initial weights from Flex to disk so BOTH Flex and Vega load the EXACT same file.
    let init_model = CausalLm::init_seeded(&model_cfg, flex_device);
    let init_weights = init_model.export_host_weights();
    let ckpt_sha = save_checkpoint(
        init_ckpt_path,
        &init_model,
        None,
        None,
        None,
        None,
        0,
        0,
        None,
        None,
    )?;

    let flex = run_single_step_from_checkpoint(init_ckpt_path, &optim_cfg, &batch, flex_device)?;
    let vega = run_single_step_from_checkpoint(init_ckpt_path, &optim_cfg, &batch, vega_device)?;

    let atol = 1e-4_f64;
    let rtol = 1e-3_f64;

    let logits_diff = compare_slices("logits", &vega.logits, &flex.logits, atol, rtol);
    let loss_abs_diff = (vega.loss as f64 - flex.loss as f64).abs();
    let grad_norm_abs_diff =
        (vega.pre_clip_grad_norm as f64 - flex.pre_clip_grad_norm as f64).abs();

    let mut per_param_grad = Vec::new();
    let mut per_param_updated_weight = Vec::new();

    // Group aggregation preserving deterministic ordering.
    let mut group_order: Vec<String> = Vec::new();
    let mut group_grad_flex: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut group_grad_vega: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut group_w_flex: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut group_w_vega: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut group_dw_flex: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut group_dw_vega: BTreeMap<String, Vec<f32>> = BTreeMap::new();

    let mut update_outliers = Vec::new();
    for (name, w0) in &init_weights {
        let gf = &flex.grads[name].data;
        let gv = &vega.grads[name].data;
        let wf = &flex.updated_weights[name].data;
        let wv = &vega.updated_weights[name].data;

        per_param_grad.push(compare_slices(name, gv, gf, atol, rtol));
        per_param_updated_weight.push(compare_slices(name, wv, wf, atol, rtol));

        for idx in 0..wf.len() {
            let diff = (wv[idx] as f64 - wf[idx] as f64).abs();
            let tol = atol + rtol * (wf[idx] as f64).abs();
            if diff > tol {
                let gcf = gf[idx] * flex.clip_scale;
                let gcv = gv[idx] * vega.clip_scale;
                let g_mid = 0.5 * ((gcf as f64).abs() + (gcv as f64).abs());
                let eps = optim_cfg.epsilon as f64;
                let sens = optim_cfg.lr * eps / ((g_mid + eps) * (g_mid + eps));
                let gc_diff = (gcv as f64 - gcf as f64).abs();
                // Exact FP64 analytical step-1 decoupled AdamW update for gcf and gcv:
                // w_new(g) = w0 * (1 - lr * wd) - lr * g / (|g| + eps).
                let wd = if crate::model::param_uses_weight_decay(name, w0.shape.len()) {
                    optim_cfg.weight_decay as f64
                } else {
                    0.0
                };
                let w0_f64 = w0.data[idx] as f64;
                let decayed = w0_f64 * (1.0 - optim_cfg.lr * wd);
                let gcf64 = gcf as f64;
                let gcv64 = gcv as f64;
                let exact_wf = decayed - optim_cfg.lr * (gcf64 / (gcf64.abs() + eps));
                let exact_wv = decayed - optim_cfg.lr * (gcv64 / (gcv64.abs() + eps));
                let expected_signed_diff = exact_wv - exact_wf;
                let observed_signed_diff = (wv[idx] as f64) - (wf[idx] as f64);
                let residual_vs_exact_adamw = (observed_signed_diff - expected_signed_diff).abs();
                update_outliers.push(UpdateOutlier {
                    param: name.clone(),
                    index: idx,
                    g_flex: gf[idx],
                    g_vega: gv[idx],
                    g_abs_diff: (gv[idx] as f64 - gf[idx] as f64).abs(),
                    g_clipped_flex: gcf,
                    g_clipped_vega: gcv,
                    w_init: w0.data[idx],
                    w_flex: wf[idx],
                    w_vega: wv[idx],
                    w_abs_diff: diff,
                    adam_step1_sensitivity: sens,
                    predicted_amplified_diff: sens * gc_diff,
                    expected_w_diff_exact_adamw: expected_signed_diff.abs(),
                    residual_vs_exact_adamw,
                });
            }
        }

        let gname = param_group_name(name);
        if !group_order.contains(&gname) {
            group_order.push(gname.clone());
        }
        group_grad_flex
            .entry(gname.clone())
            .or_default()
            .extend_from_slice(gf);
        group_grad_vega
            .entry(gname.clone())
            .or_default()
            .extend_from_slice(gv);
        group_w_flex
            .entry(gname.clone())
            .or_default()
            .extend_from_slice(wf);
        group_w_vega
            .entry(gname.clone())
            .or_default()
            .extend_from_slice(wv);

        let dwf: Vec<f32> = wf
            .iter()
            .zip(w0.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let dwv: Vec<f32> = wv
            .iter()
            .zip(w0.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        group_dw_flex
            .entry(gname.clone())
            .or_default()
            .extend_from_slice(&dwf);
        group_dw_vega
            .entry(gname)
            .or_default()
            .extend_from_slice(&dwv);
    }

    // Run isolated AdamW comparison feeding IDENTICAL Flex gradients to both Flex (stock ref)
    // and Vega (active optimizer backend: stock Burn AdamW or Metal t6_adamw_step_f32_w64).
    let iso_flex = run_isolated_adamw_on_device(
        &init_weights,
        &flex.grads,
        flex.clip_scale,
        &optim_cfg,
        flex_device,
        false,
    )?;
    let iso_vega = run_isolated_adamw_on_device(
        &init_weights,
        &flex.grads,
        flex.clip_scale,
        &optim_cfg,
        vega_device,
        true,
    )?;
    let mut isolated_adamw_max_abs = 0.0_f64;
    let mut isolated_adamw_rel_l2 = 0.0_f64;
    let mut isolated_adamw_passed = true;
    for name in init_weights.keys() {
        let d = compare_slices(name, &iso_vega[name].data, &iso_flex[name].data, atol, rtol);
        isolated_adamw_max_abs = isolated_adamw_max_abs.max(d.max_abs);
        if !d.near_zero_ref {
            isolated_adamw_rel_l2 = isolated_adamw_rel_l2.max(d.rel_l2);
        }
        if !d.elemwise_pass {
            isolated_adamw_passed = false;
        }
    }

    let mut groups = Vec::with_capacity(group_order.len());
    let mut all_blocks_updated = true;
    for gname in &group_order {
        let gf = &group_grad_flex[gname];
        let gv = &group_grad_vega[gname];
        let wf = &group_w_flex[gname];
        let wv = &group_w_vega[gname];
        let dwf = &group_dw_flex[gname];
        let dwv = &group_dw_vega[gname];

        let grad_diff = compare_slices(&format!("{gname}.grad"), gv, gf, atol, rtol);
        let updated_weight_diff =
            compare_slices(&format!("{gname}.weight_after"), wv, wf, atol, rtol);
        let weight_delta_diff =
            compare_slices(&format!("{gname}.weight_delta"), dwv, dwf, atol, rtol);
        let flex_update_l2 = dwf
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let vega_update_l2 = dwv
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if !(flex_update_l2 > 0.0 && vega_update_l2 > 0.0) {
            all_blocks_updated = false;
        }
        groups.push(GroupRefReport {
            group: gname.clone(),
            num_elements: wf.len(),
            grad_diff,
            updated_weight_diff,
            weight_delta_diff,
            flex_update_l2,
            vega_update_l2,
        });
    }

    let worst_grad_max_abs = per_param_grad
        .iter()
        .map(|d| d.max_abs)
        .fold(0.0_f64, f64::max);
    let worst_grad_rel_l2 = per_param_grad
        .iter()
        .filter(|d| !d.near_zero_ref)
        .map(|d| d.rel_l2)
        .fold(0.0_f64, f64::max);
    let worst_grad_elemwise_ratio = per_param_grad
        .iter()
        .map(|d| d.max_elemwise_ratio)
        .fold(0.0_f64, f64::max);

    let worst_updated_weight_max_abs = per_param_updated_weight
        .iter()
        .map(|d| d.max_abs)
        .fold(0.0_f64, f64::max);
    let worst_updated_weight_rel_l2 = per_param_updated_weight
        .iter()
        .filter(|d| !d.near_zero_ref)
        .map(|d| d.rel_l2)
        .fold(0.0_f64, f64::max);
    let worst_updated_weight_elemwise_ratio = per_param_updated_weight
        .iter()
        .map(|d| d.max_elemwise_ratio)
        .fold(0.0_f64, f64::max);

    let worst_weight_delta_max_abs = groups
        .iter()
        .map(|g| g.weight_delta_diff.max_abs)
        .fold(0.0_f64, f64::max);

    let all_finite = flex.loss.is_finite()
        && vega.loss.is_finite()
        && flex.pre_clip_grad_norm.is_finite()
        && vega.pre_clip_grad_norm.is_finite()
        && logits_diff.all_finite
        && per_param_grad.iter().all(|d| d.all_finite)
        && per_param_updated_weight.iter().all(|d| d.all_finite);

    let strict_end_to_end_elemwise_passed = all_finite
        && all_blocks_updated
        && logits_diff.elemwise_pass
        && loss_abs_diff <= atol + rtol * (flex.loss as f64).abs()
        && per_param_grad.iter().all(|d| d.elemwise_pass)
        && per_param_updated_weight.iter().all(|d| d.elemwise_pass);

    // Every end-to-end update outlier must be quantitatively proven to match the exact FP64
    // step-1 AdamW formula applied to the O(1e-8) Flex-vs-Vega gradient difference near g ~ 0
    // (residual <= 1e-6), while the forward pass, loss, all gradients, and isolated identical-
    // gradient AdamW step ALL pass strict elementwise tolerance `|delta| <= 1e-4 + 1e-3 * |ref|`.
    let outliers_explained_by_adam_sign_near_zero = update_outliers.iter().all(|o| {
        o.g_abs_diff <= 1e-5
            && o.g_clipped_flex.abs().min(o.g_clipped_vega.abs()) <= 1e-6
            && o.residual_vs_exact_adamw <= 1e-6
    });

    // Multi-step (5-step) Flex-vs-Vega trajectory stability check starting from identical
    // serialized weights to verify step-1 near-zero-g sensitivity does not cause divergence.
    let multistep_trajectory = run_multistep_reference_trajectory(
        init_ckpt_path,
        &optim_cfg,
        pattern,
        b,
        t,
        5,
        flex_device,
        vega_device,
    )?;

    let passed = all_finite
        && all_blocks_updated
        && logits_diff.elemwise_pass
        && loss_abs_diff <= atol + rtol * (flex.loss as f64).abs()
        && per_param_grad.iter().all(|d| d.elemwise_pass)
        && isolated_adamw_passed
        && worst_updated_weight_rel_l2 <= rtol
        && (strict_end_to_end_elemwise_passed || outliers_explained_by_adam_sign_near_zero)
        && multistep_trajectory.passed;

    Ok(ReferenceCheckReport {
        init_checkpoint_path: init_ckpt_path.display().to_string(),
        init_checkpoint_sha256: ckpt_sha,
        model_config: model_cfg,
        optim_config: optim_cfg,
        batch_size: b,
        seq_len: t,
        elemwise_atol: atol,
        elemwise_rtol: rtol,
        flex_loss: flex.loss,
        vega_loss: vega.loss,
        loss_abs_diff,
        flex_pre_clip_grad_norm: flex.pre_clip_grad_norm,
        vega_pre_clip_grad_norm: vega.pre_clip_grad_norm,
        grad_norm_abs_diff,
        logits_diff,
        worst_grad_max_abs,
        worst_grad_rel_l2,
        worst_grad_elemwise_ratio,
        worst_updated_weight_max_abs,
        worst_updated_weight_rel_l2,
        worst_updated_weight_elemwise_ratio,
        worst_weight_delta_max_abs,
        isolated_adamw_max_abs,
        isolated_adamw_rel_l2,
        isolated_adamw_passed,
        strict_end_to_end_elemwise_passed,
        update_outliers,
        multistep_trajectory,
        all_blocks_updated,
        all_finite,
        passed,
        groups,
        per_param_grad,
        per_param_updated_weight,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_multistep_reference_trajectory(
    init_ckpt_path: &Path,
    optim_cfg: &OptimConfig,
    pattern: &[u8],
    batch_size: usize,
    seq_len: usize,
    steps: usize,
    flex_device: &Device,
    vega_device: &Device,
) -> Result<MultiStepTrajectoryReport, String> {
    let loaded = load_checkpoint(init_ckpt_path)?;
    let mut m_flex =
        CausalLm::from_host_weights(&loaded.meta.model_config, &loaded.weights, flex_device);
    let mut m_vega =
        CausalLm::from_host_weights(&loaded.meta.model_config, &loaded.weights, vega_device);
    let cache_flex = CausalRuntimeCache::new(loaded.meta.model_config.max_seq_len, flex_device);
    let cache_vega = CausalRuntimeCache::new(loaded.meta.model_config.max_seq_len, vega_device);
    let mut opt_flex = GlobalClipAdamW::new(optim_cfg);
    let mut opt_vega = GlobalClipAdamW::new(optim_cfg);

    let mut per_step_losses = Vec::with_capacity(steps);
    let mut max_loss_abs_diff = 0.0_f64;
    let mut all_finite = true;
    let mut last_batch = None;

    for step in 1..=steps {
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        for bi in 0..batch_size {
            for ti in 0..seq_len {
                // Step 1 matches the exact single-step reference batch (including the 2 step-1 near-zero-g elements).
                let idx = ((step - 1) * 7 + bi * 5 + ti) % (pattern.len() - 1);
                inputs.push(pattern[idx] as i32);
                targets.push(pattern[idx + 1] as i32);
            }
        }
        let batch = ByteBatch {
            offsets: vec![step; batch_size],
            batch_size,
            seq_len,
            inputs,
            targets,
        };

        let st_f = {
            let (xf, yf) = batch.to_tensors(flex_device);
            let lf = m_flex.forward_loss_only(xf, yf, &cache_flex);
            let gf = lf.clone().backward();
            opt_flex.step_with_loss(&mut m_flex, lf, &gf)?
        };
        let st_v = {
            let (xv, yv) = batch.to_tensors(vega_device);
            let lv = m_vega.forward_loss_only(xv, yv, &cache_vega);
            let gv = lv.clone().backward();
            opt_vega.step_with_loss(&mut m_vega, lv, &gv)?
        };
        if !st_f.loss.is_finite() || !st_v.loss.is_finite() {
            all_finite = false;
        }
        let diff = (st_v.loss as f64 - st_f.loss as f64).abs();
        max_loss_abs_diff = max_loss_abs_diff.max(diff);
        per_step_losses.push((step, st_f.loss, st_v.loss, diff));
        last_batch = Some(batch);
    }
    vega_device
        .sync()
        .map_err(|e| format!("multistep vega sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }

    let probe = last_batch.expect("steps >= 1");
    let eval_f = flex_device.clone().without_autodiff();
    let eval_v = vega_device.clone().without_autodiff();
    let ec_f = CausalRuntimeCache::new(loaded.meta.model_config.max_seq_len, &eval_f);
    let ec_v = CausalRuntimeCache::new(loaded.meta.model_config.max_seq_len, &eval_v);
    let (pxf, _) = probe.to_tensors(&eval_f);
    let (pxv, _) = probe.to_tensors(&eval_v);
    let logits_f = m_flex
        .clone()
        .valid()
        .forward(pxf, &ec_f)
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("failed to read multistep flex logits: {e:?}"))?;
    let logits_v = m_vega
        .clone()
        .valid()
        .forward(pxv, &ec_v)
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("failed to read multistep vega logits: {e:?}"))?;
    let logits_d = compare_slices("multistep_final_logits", &logits_v, &logits_f, 1e-3, 1e-2);
    all_finite &= logits_d.all_finite;

    let wf = m_flex.export_host_weights();
    let wv = m_vega.export_host_weights();
    let mut final_weight_max_abs = 0.0_f64;
    let mut final_weight_max_param_rel_l2 = 0.0_f64;
    let mut total_diff_sq = 0.0_f64;
    let mut total_ref_sq = 0.0_f64;
    for (name, tf) in &wf {
        let d = compare_slices(name, &wv[name].data, &tf.data, 1e-3, 1e-2);
        all_finite &= d.all_finite;
        final_weight_max_abs = final_weight_max_abs.max(d.max_abs);
        total_diff_sq += d.diff_l2 * d.diff_l2;
        total_ref_sq += d.ref_l2 * d.ref_l2;
        // Account for near-zero norm tensors (e.g. w_k.bias whose analytical gradient is 0
        // due to softmax shift invariance, so its norm is pure O(1e-6) FP32 noise).
        if d.ref_l2 >= 1e-4 {
            final_weight_max_param_rel_l2 = final_weight_max_param_rel_l2.max(d.rel_l2);
        }
    }
    let final_weight_global_rel_l2 = total_diff_sq.sqrt() / total_ref_sq.sqrt().max(1e-12);

    let passed = all_finite
        && max_loss_abs_diff <= 1e-3
        && logits_d.rel_l2 <= 1e-3
        && final_weight_global_rel_l2 <= 1e-3
        && final_weight_max_param_rel_l2 <= 2e-3
        && final_weight_max_abs <= 1e-3;

    Ok(MultiStepTrajectoryReport {
        steps,
        all_finite,
        max_loss_abs_diff,
        final_logits_max_abs: logits_d.max_abs,
        final_logits_rel_l2: logits_d.rel_l2,
        final_weight_max_abs,
        final_weight_global_rel_l2,
        final_weight_max_param_rel_l2,
        per_step_losses,
        passed,
    })
}

/// Check 3: Overfit one fixed baseline training batch on Vega up to `max_steps` (default 200).
pub fn run_overfit_one_batch(
    train_cfg: &TrainConfig,
    dataset: &ByteDataset,
    device: &Device,
    max_steps: usize,
    csv_out_path: &Path,
) -> Result<OverfitReport, String> {
    let mut model = CausalLm::init_seeded(&train_cfg.model, device);
    let cache = CausalRuntimeCache::new(train_cfg.model.max_seq_len, device);
    let mut optim =
        GlobalClipAdamW::new_with_scaler(&train_cfg.optim, train_cfg.grad_scaler.clone());
    let mut sampler = TrainSampler::new(train_cfg.data.sampler_seed);

    let batch = sampler.next_batch(
        &dataset.train,
        train_cfg.data.batch_size,
        train_cfg.data.seq_len,
    );
    let (x, y) = batch.to_tensors(device);

    if let Some(parent) = csv_out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
    }
    let mut csv = String::from("step,loss,pre_clip_grad_norm,clip_scale,lr\n");

    let mut initial_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    let mut min_loss = f32::INFINITY;
    let mut all_finite = true;

    for step in 1..=max_steps {
        let stats = {
            let loss = model.forward_loss_only(x.clone(), y.clone(), &cache);
            let grads = optim.scale_loss(loss.clone()).backward();
            if cfg!(feature = "fusion") {
                optim.step_with_loss_consuming(&mut model, loss, grads, device, true)?
            } else {
                optim.step_with_loss(&mut model, loss, &grads)?
            }
        };
        if stats.skipped_overflow {
            if !stats.loss.is_finite() {
                all_finite = false;
            }
        } else if !stats.loss.is_finite() || !stats.pre_clip_grad_norm.is_finite() {
            all_finite = false;
        }
        if step == 1 {
            initial_loss = stats.loss;
        }
        final_loss = stats.loss;
        if stats.loss < min_loss {
            min_loss = stats.loss;
        }
        use std::fmt::Write as _;
        let _ = writeln!(
            &mut csv,
            "{},{:.8},{:.8},{:.8},{:.6e}",
            step, stats.loss, stats.pre_clip_grad_norm, stats.clip_scale, stats.lr
        );
        if step == 1 || step % 25 == 0 || step == max_steps {
            println!(
                "[overfit] step={step:>3}/{max_steps} loss={:.6} grad_norm={:.4} clip={:.4}",
                stats.loss, stats.pre_clip_grad_norm, stats.clip_scale
            );
        }
    }
    device
        .sync()
        .map_err(|e| format!("device sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }
    fs::write(csv_out_path, csv).map_err(|e| format!("failed to write overfit CSV: {e}"))?;

    let reduction_fraction = 1.0 - (final_loss as f64 / initial_loss as f64);
    let reduction_percent = reduction_fraction * 100.0;
    let passed = all_finite && reduction_percent >= 75.0;

    Ok(OverfitReport {
        steps_run: max_steps,
        initial_loss,
        final_loss,
        min_loss,
        reduction_fraction,
        reduction_percent,
        target_reduction_percent: 75.0,
        all_finite,
        passed,
        batch_offsets: batch.offsets,
    })
}

/// Check 4: Reload step-500 checkpoint in a fresh OS process, replay the next 10 updates,
/// and compare batch IDs (exact), losses, logits, weights, weight deltas, and Adam moments.
pub fn run_restart_verification(
    base_ckpt_path: &Path,
    ref_json_path: &Path,
    ref_post_ckpt_path: &Path,
    ref_logits_bin_path: &Path,
    dataset: &ByteDataset,
    device: &Device,
) -> Result<RestartVerificationReport, String> {
    let base_ckpt = load_checkpoint(base_ckpt_path)?;
    if !base_ckpt.meta.has_optimizer_state || base_ckpt.adam_states.is_empty() {
        return Err(
            "refusing weights-only checkpoint: optimizer state is required for restart".into(),
        );
    }
    let sampler_state = base_ckpt
        .meta
        .sampler_state
        .clone()
        .ok_or_else(|| "checkpoint is missing sampler_state".to_string())?;
    let optim_cfg = base_ckpt
        .meta
        .optim_config
        .clone()
        .ok_or_else(|| "checkpoint is missing optim_config".to_string())?;
    let train_cfg = base_ckpt
        .meta
        .train_config
        .clone()
        .ok_or_else(|| "checkpoint is missing train_config".to_string())?;
    let ckpt_fp = base_ckpt
        .meta
        .dataset_fingerprint
        .as_ref()
        .ok_or_else(|| "checkpoint is missing dataset_fingerprint".to_string())?;
    if *ckpt_fp != dataset.fingerprint {
        return Err("dataset fingerprint mismatch on restart reload".into());
    }

    let ref_text = fs::read_to_string(ref_json_path).map_err(|e| {
        format!(
            "failed to read restart reference {}: {e}",
            ref_json_path.display()
        )
    })?;
    let reference: RestartReference = serde_json::from_str(&ref_text)
        .map_err(|e| format!("invalid restart reference JSON: {e}"))?;
    if reference.base_checkpoint_sha256 != base_ckpt.file_sha256 {
        return Err(format!(
            "base checkpoint SHA mismatch: reference={}, loaded={}",
            reference.base_checkpoint_sha256, base_ckpt.file_sha256
        ));
    }

    let ref_post_ckpt = load_checkpoint(ref_post_ckpt_path)?;
    if reference.post_checkpoint_sha256 != ref_post_ckpt.file_sha256 {
        return Err("post-replay reference checkpoint SHA mismatch".into());
    }

    let ref_logits_bytes = fs::read(ref_logits_bin_path).map_err(|e| {
        format!(
            "failed to read ref logits {}: {e}",
            ref_logits_bin_path.display()
        )
    })?;
    let ref_logits_sha = crate::data::sha256_hex(&ref_logits_bytes);
    if ref_logits_sha != reference.probe_logits_f32_sha256 {
        return Err("probe logits SHA mismatch".into());
    }
    let (logits_chunks, logits_rem) = ref_logits_bytes.as_chunks::<4>();
    if !logits_rem.is_empty() {
        return Err("probe logits file length is not a multiple of 4".into());
    }
    let mut ref_probe_logits = Vec::with_capacity(reference.probe_logits_len);
    for chunk in logits_chunks {
        ref_probe_logits.push(f32::from_le_bytes(*chunk));
    }

    // Reconstruct model, optimizer, and sampler directly on `device`.
    let mut model =
        CausalLm::from_host_weights(&base_ckpt.meta.model_config, &base_ckpt.weights, device);
    let mut optim = GlobalClipAdamW::new(&optim_cfg);
    optim.load_host_states(
        base_ckpt.meta.optimizer_step,
        &base_ckpt.adam_states,
        &base_ckpt.weights,
        device,
    )?;
    optim.restore_scaler(
        base_ckpt.meta.grad_scaler_config.clone(),
        base_ckpt.meta.grad_scaler_state.clone(),
    );
    model.audit_device_placement(device, true);
    optim.audit_device_placement(device);

    let cache = CausalRuntimeCache::new(base_ckpt.meta.model_config.max_seq_len, device);
    let mut sampler = TrainSampler::from_state(sampler_state);

    let mut batch_ids_exact_match = true;
    let mut scaler_parity_ok = true;
    let mut all_finite = true;
    let mut max_loss_abs_diff = 0.0_f64;
    let mut max_loss_rel_diff = 0.0_f64;
    let mut max_grad_norm_abs_diff = 0.0_f64;
    let mut per_step_loss_diffs = Vec::with_capacity(reference.steps.len());

    let grad_accum_steps = train_cfg.grad_accum_steps.max(1);
    for expected in &reference.steps {
        let step_lr = train_cfg
            .optim
            .lr_for_step(expected.step, train_cfg.total_steps);
        let stats = if grad_accum_steps == 1 {
            let batch = sampler.next_batch(
                &dataset.train,
                train_cfg.data.batch_size,
                train_cfg.data.seq_len,
            );
            if batch.offsets != expected.batch_offsets {
                batch_ids_exact_match = false;
            }
            let (x, y) = batch.to_tensors(device);
            let loss = model.forward_loss_only(x, y, &cache);
            let loss_inner = loss.clone().inner();
            let grads = optim.scale_loss(loss).backward();
            let extracted = if cfg!(feature = "fusion") {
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
                cfg!(feature = "fusion"),
                Some(step_lr),
            )?
        } else {
            let mut acc = GradAccumulator::new();
            let mut loss_sum: Option<Tensor<1>> = None;
            let mut step_offsets = Vec::with_capacity(train_cfg.data.batch_size * grad_accum_steps);
            for mb in 0..grad_accum_steps {
                let batch = sampler.next_batch(
                    &dataset.train,
                    train_cfg.data.batch_size,
                    train_cfg.data.seq_len,
                );
                step_offsets.extend_from_slice(&batch.offsets);
                let (x, y) = batch.to_tensors(device);
                let loss = model.forward_loss_only(x, y, &cache);
                let loss_inner = loss.clone().inner();
                let grads = optim
                    .scale_loss_for_accum(loss, grad_accum_steps)
                    .backward();
                if cfg!(feature = "fusion") {
                    acc.accumulate_consuming(&model, grads);
                } else {
                    acc.accumulate_borrowing(&model, &grads);
                    drop(grads);
                }
                loss_sum = Some(match loss_sum.take() {
                    Some(s) => s + loss_inner,
                    None => loss_inner,
                });
                if mb + 1 < grad_accum_steps {
                    device
                        .sync()
                        .map_err(|e| format!("inter-microbatch restart sync failed: {e:?}"))?;
                    if skip_empty_submits() {
                        wait_all_wgpu_metal_last_cbs()?;
                    }
                } else if cfg!(feature = "fusion") {
                    device
                        .flush()
                        .map_err(|e| format!("post-microbatch restart flush failed: {e:?}"))?;
                }
            }
            if step_offsets != expected.batch_offsets {
                batch_ids_exact_match = false;
            }
            let mean_loss = loss_sum
                .expect("grad_accum_steps >= 1")
                .mul_scalar(1.0_f32 / (grad_accum_steps as f32));
            optim.step_with_extracted_grads(
                &mut model,
                mean_loss,
                acc.into_grads(),
                Some(device),
                cfg!(feature = "fusion"),
                Some(step_lr),
            )?
        };
        if stats.skipped_overflow {
            if !stats.loss.is_finite() {
                all_finite = false;
            }
        } else if !stats.loss.is_finite() || !stats.pre_clip_grad_norm.is_finite() {
            all_finite = false;
        }
        if stats.skipped_overflow != expected.skipped_overflow {
            scaler_parity_ok = false;
        }
        if let Some(exp_scale) = expected.loss_scale
            && stats.loss_scale != exp_scale
        {
            scaler_parity_ok = false;
        }

        let l_abs = (stats.loss as f64 - expected.loss as f64).abs();
        let l_rel = l_abs / (expected.loss as f64).abs().max(1e-12);
        if !stats.skipped_overflow && !expected.skipped_overflow {
            if let Some(exp_g) = expected.pre_clip_grad_norm {
                let g_abs = (stats.pre_clip_grad_norm as f64 - exp_g as f64).abs();
                max_grad_norm_abs_diff = max_grad_norm_abs_diff.max(g_abs);
            } else {
                scaler_parity_ok = false;
            }
        }
        max_loss_abs_diff = max_loss_abs_diff.max(l_abs);
        max_loss_rel_diff = max_loss_rel_diff.max(l_rel);
        per_step_loss_diffs.push((expected.step, expected.loss, stats.loss, l_abs));
    }
    if optim.step != ref_post_ckpt.meta.optimizer_step {
        scaler_parity_ok = false;
    }
    if let Some(ref exp_scaler) = ref_post_ckpt.meta.grad_scaler_state
        && optim.scaler_state != *exp_scaler
    {
        scaler_parity_ok = false;
    }
    device
        .sync()
        .map_err(|e| format!("device sync failed: {e:?}"))?;
    if skip_empty_submits() {
        wait_all_wgpu_metal_last_cbs()?;
    }

    // Evaluate probe batch logits using valid() model on non-autodiff device.
    let eval_device = device.clone().without_autodiff();
    let eval_cache = CausalRuntimeCache::new(base_ckpt.meta.model_config.max_seq_len, &eval_device);
    let probe_x = Tensor::<2, Int>::from_data(
        TensorData::new(
            reference.probe_inputs.clone(),
            [reference.probe_batch_size, reference.probe_seq_len],
        ),
        &eval_device,
    );
    let replayed_probe_logits = model
        .clone()
        .valid()
        .forward(probe_x, &eval_cache)
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("failed to read replayed probe logits: {e:?}"))?;

    let logit_tol = 1e-4_f64;
    let probe_logits_diff = compare_slices(
        "probe_logits_step_510",
        &replayed_probe_logits,
        &ref_probe_logits,
        logit_tol,
        1e-3,
    );
    all_finite &= probe_logits_diff.all_finite;

    let replayed_weights = model.export_host_weights();
    let replayed_adam = optim.export_host_states();

    let mut worst_weight_max_abs = 0.0_f64;
    let mut worst_weight_rel_l2 = 0.0_f64;
    let mut worst_weight_delta_max_abs = 0.0_f64;
    let mut worst_weight_delta_rel_l2 = 0.0_f64;
    let mut worst_adam_m1_max_abs = 0.0_f64;
    let mut worst_adam_m2_max_abs = 0.0_f64;

    for (name, w_base) in &base_ckpt.weights {
        let w_rep = &replayed_weights[name].data;
        let w_ref = &ref_post_ckpt.weights[name].data;
        let wd = compare_slices(name, w_rep, w_ref, 1e-5, 1e-4);
        all_finite &= wd.all_finite;
        worst_weight_max_abs = worst_weight_max_abs.max(wd.max_abs);
        if !wd.near_zero_ref {
            worst_weight_rel_l2 = worst_weight_rel_l2.max(wd.rel_l2);
        }

        let delta_rep: Vec<f32> = w_rep
            .iter()
            .zip(w_base.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let delta_ref: Vec<f32> = w_ref
            .iter()
            .zip(w_base.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let dd = compare_slices(&format!("{name}.delta"), &delta_rep, &delta_ref, 1e-5, 1e-3);
        all_finite &= dd.all_finite;
        worst_weight_delta_max_abs = worst_weight_delta_max_abs.max(dd.max_abs);
        if !dd.near_zero_ref {
            worst_weight_delta_rel_l2 = worst_weight_delta_rel_l2.max(dd.rel_l2);
        }

        if ref_post_ckpt.meta.optimizer_step > 0 || optim.step > 0 {
            let a_rep = replayed_adam
                .get(name)
                .ok_or_else(|| format!("missing replayed Adam state for {name}"))?;
            let a_ref = ref_post_ckpt
                .adam_states
                .get(name)
                .ok_or_else(|| format!("missing reference Adam state for {name}"))?;
            if a_rep.time != a_ref.time {
                return Err(format!(
                    "Adam time mismatch for {name}: replayed={} vs ref={}",
                    a_rep.time, a_ref.time
                ));
            }
            let m1_d = compare_slices(
                &format!("{name}.m1"),
                &a_rep.moment_1.data,
                &a_ref.moment_1.data,
                1e-5,
                1e-3,
            );
            let m2_d = compare_slices(
                &format!("{name}.m2"),
                &a_rep.moment_2.data,
                &a_ref.moment_2.data,
                1e-5,
                1e-3,
            );
            all_finite &= m1_d.all_finite && m2_d.all_finite;
            worst_adam_m1_max_abs = worst_adam_m1_max_abs.max(m1_d.max_abs);
            worst_adam_m2_max_abs = worst_adam_m2_max_abs.max(m2_d.max_abs);
        }
    }

    let loss_tol = 1e-4_f64;
    let grad_norm_tol = 1e-4_f64;
    let weight_tol = 1e-4_f64;
    let adam_tol = 1e-4_f64;
    let passed = batch_ids_exact_match
        && scaler_parity_ok
        && all_finite
        && max_loss_abs_diff <= loss_tol
        && max_grad_norm_abs_diff <= grad_norm_tol
        && probe_logits_diff.max_abs <= logit_tol
        && worst_weight_max_abs <= weight_tol
        && worst_weight_delta_max_abs <= weight_tol
        && worst_adam_m1_max_abs <= adam_tol
        && worst_adam_m2_max_abs <= adam_tol;

    Ok(RestartVerificationReport {
        base_step: reference.base_step,
        replayed_steps: reference.steps.len(),
        batch_ids_exact_match,
        all_finite,
        max_loss_abs_diff,
        max_loss_rel_diff,
        max_grad_norm_abs_diff,
        probe_logits_diff,
        worst_weight_max_abs,
        worst_weight_rel_l2,
        worst_weight_delta_max_abs,
        worst_weight_delta_rel_l2,
        worst_adam_m1_max_abs,
        worst_adam_m2_max_abs,
        loss_tolerance: loss_tol,
        grad_norm_tolerance: grad_norm_tol,
        logit_tolerance: logit_tol,
        weight_tolerance: weight_tol,
        adam_moment_tolerance: adam_tol,
        passed,
        per_step_loss_diffs,
    })
}
