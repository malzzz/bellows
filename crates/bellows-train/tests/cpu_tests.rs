use std::collections::BTreeMap;
use std::path::PathBuf;

use burn::module::Module;
use burn::tensor::{Int, Tensor, TensorData};

use bellows_train::bench::{BenchConfig, estimate_step_matmul_flops, run_benchmark};
use bellows_train::checkpoint::{load_checkpoint, save_checkpoint};
use bellows_train::checks::{run_causality_check, verify_dataloader_handcheck};
use bellows_train::config::{DataConfig, ModelConfig, OptimConfig, TrainConfig};
use bellows_train::data::{
    ByteDataset, TrainSampler, baseline_from_nll, compute_frozen_val_offsets, extract_batch,
};
use bellows_train::generate::generate_greedy;
use bellows_train::metal_linear::{
    PrecisionMode, bellows_amp_linear_tensor, bellows_amp_qkv_attn_tensor, bellows_gelu_tensor,
    bellows_layernorm_tensor,
};
use bellows_train::model::{CausalLm, CausalRuntimeCache, HostTensor, param_uses_weight_decay};
use bellows_train::optim::{GlobalClipAdamW, GradScalerConfig};
use bellows_train::rng::SeededRng;
use bellows_train::telemetry::{make_flex_device, summarize_f64, summarize_u64};
use bellows_train::train::{is_clean_timing_block, select_steady_state_starts};

fn temp_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "bellows_train_test_{}_{}",
        std::process::id(),
        name
    ));
    p
}

#[test]
fn test_dataloader_handcheck_and_boundaries() {
    verify_dataloader_handcheck().expect("hand-checked dataloader alignment failed");

    let seq: Vec<u8> = (0u8..=20).collect();
    // Window at last valid offset: len=21, seq_len=4, window_len=5 -> max offset=16
    let b = extract_batch(&seq, &[16], 4);
    assert_eq!(b.inputs, vec![16, 17, 18, 19]);
    assert_eq!(b.targets, vec![17, 18, 19, 20]);

    // Check 64 evenly spaced non-overlapping validation windows on 111,540 bytes.
    let offsets = compute_frozen_val_offsets(111_540, 128, 64);
    assert_eq!(offsets.len(), 64);
    assert_eq!(offsets[0], 0);
    assert_eq!(*offsets.last().unwrap(), 111_540 - 129);
    for pair in offsets.windows(2) {
        assert!(pair[0] + 129 <= pair[1], "windows overlapped: {pair:?}");
    }
}

#[test]
fn test_seeded_rng_serialization_replay() {
    let mut r1 = SeededRng::from_seed(42);
    for _ in 0..100 {
        let _ = r1.gen_range_usize(1_003_726);
    }
    let json = serde_json::to_string(&r1).unwrap();
    let mut r2: SeededRng = serde_json::from_str(&json).unwrap();
    for _ in 0..50 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    assert_eq!(r1, r2);
}

#[test]
fn test_baseline_model_param_count_and_decay_exclusions() {
    let device = make_flex_device();
    let cfg = ModelConfig::baseline();
    let model = CausalLm::init_seeded(&cfg, &device);
    let (total, decayed, no_decay) = model.param_summary();
    assert_eq!(total, model.num_params());
    // Exact parameter count:
    // tok_emb (32768) + pos_emb (16384)
    // + 4 * [ln1(256) + 4*Linear(128,128)(4*16512=66048) + ln2(256) + fc1(66048) + fc2(65664)] = 4 * 198272 = 793088
    // + ln_f(256) + lm_head(33024)
    // = 875,520
    assert_eq!(total, 875_520);
    // 1D no-decay params:
    // 4 * [ln1(256) + 4*bias(512) + ln2(256) + fc1.bias(512) + fc2.bias(128)] = 4 * 1664 = 6656
    // + ln_f(256) + lm_head.bias(256) = 7,168
    assert_eq!(no_decay, 7_168);
    assert_eq!(decayed, total - no_decay);
    assert!(param_uses_weight_decay("tok_emb.weight", 2));
    assert!(param_uses_weight_decay("blocks.0.attn.w_q.weight", 2));
    assert!(!param_uses_weight_decay("blocks.0.ln1.gamma", 1));
    assert!(!param_uses_weight_decay("blocks.0.attn.w_q.bias", 1));
}

#[test]
fn test_causality_on_flex_cpu() {
    let device = make_flex_device();
    let report = run_causality_check(&device, "flex:Cpu").expect("causality check errored");
    assert!(report.passed, "causality failed: {report:#?}");
    assert!(report.first_position_all_finite);
    assert!(report.all_logits_finite);
    assert!(report.suffix_perturbation_k1_max_abs <= 1e-5);
    assert!(report.suffix_perturbation_k8_max_abs <= 1e-5);
    assert!(report.suffix_perturbation_k15_max_abs <= 1e-5);
    assert!(report.batch_isolation_max_abs <= 1e-5);
    assert!(report.past_to_future_effect_max_abs > 1e-4);
    assert_eq!(report.per_head_causality_max_abs.len(), 4);
    assert!(report.per_head_causality_max_abs.iter().all(|&v| v <= 1e-5));
    assert_eq!(report.per_head_past_to_future_max_abs.len(), 4);
    assert!(
        report
            .per_head_past_to_future_max_abs
            .iter()
            .all(|&v| v > 1e-4)
    );
    assert!(report.backward_future_pos_emb_grad_max_abs <= 1e-5);
    assert!(report.backward_future_tok_emb_grad_max_abs <= 1e-5);
    assert!(report.backward_past_pos_emb_grad_max_abs > 1e-6);
}

#[test]
fn test_global_grad_clipping_and_checkpoint_restart_on_flex() {
    let device = make_flex_device();
    let model_cfg = ModelConfig::tiny_reference();
    let optim_cfg = OptimConfig {
        grad_clip_norm: 0.05, // small threshold so clipping definitely engages
        ..OptimConfig::baseline()
    };
    let synth_train: Vec<u8> = (0..2048).map(|i| ((i * 31 + 17) % 256) as u8).collect();
    let mut model = CausalLm::init_seeded(&model_cfg, &device);
    let cache = CausalRuntimeCache::new(model_cfg.max_seq_len, &device);
    let mut optim = GlobalClipAdamW::new(&optim_cfg);
    let mut sampler = TrainSampler::new(42);

    // Run 2 steps, verify clipping engages when grad_norm > 0.05.
    let mut clip_engaged = false;
    for _ in 0..2 {
        let batch = sampler.next_batch(&synth_train, 4, model_cfg.max_seq_len);
        let (x, y) = batch.to_tensors(&device);
        let (_logits, loss) = model.forward_with_loss(x, y, &cache);
        let grads = loss.clone().backward();
        let st = optim.step_with_loss(&mut model, loss, &grads).unwrap();
        assert!(st.loss.is_finite() && st.pre_clip_grad_norm.is_finite());
        if st.pre_clip_grad_norm > optim_cfg.grad_clip_norm {
            assert!(
                (st.clip_scale * st.pre_clip_grad_norm - optim_cfg.grad_clip_norm).abs() < 1e-5
            );
            clip_engaged = true;
        }
    }
    assert!(
        clip_engaged,
        "expected global grad clipping to engage at threshold 0.05"
    );

    // Save checkpoint at step 2.
    let ckpt_path = temp_path("restart_step2.ckpt");
    let _sha = save_checkpoint(
        &ckpt_path,
        &model,
        Some(&optim),
        None,
        Some(&sampler.state),
        None,
        2,
        128,
        None,
        None,
    )
    .unwrap();

    // Branch A: continue 3 more steps in memory.
    let mut losses_a = Vec::new();
    let mut offsets_a = Vec::new();
    for _ in 0..3 {
        let batch = sampler.next_batch(&synth_train, 4, model_cfg.max_seq_len);
        offsets_a.push(batch.offsets.clone());
        let (x, y) = batch.to_tensors(&device);
        let (_logits, loss) = model.forward_with_loss(x, y, &cache);
        let grads = loss.clone().backward();
        let st = optim.step_with_loss(&mut model, loss, &grads).unwrap();
        losses_a.push(st.loss);
    }
    let weights_a = model.export_host_weights();
    let adam_a = optim.export_host_states();

    // Branch B: reload from disk checkpoint and replay those exact 3 steps.
    let loaded = load_checkpoint(&ckpt_path).unwrap();
    assert!(loaded.meta.has_optimizer_state);
    assert_eq!(loaded.meta.optimizer_step, 2);
    let mut model_b =
        CausalLm::from_host_weights(&loaded.meta.model_config, &loaded.weights, &device);
    let mut optim_b = GlobalClipAdamW::new(&optim_cfg);
    optim_b
        .load_host_states(
            loaded.meta.optimizer_step,
            &loaded.adam_states,
            &loaded.weights,
            &device,
        )
        .unwrap();
    let mut sampler_b = TrainSampler::from_state(loaded.meta.sampler_state.unwrap());

    let mut losses_b = Vec::new();
    let mut offsets_b = Vec::new();
    for _ in 0..3 {
        let batch = sampler_b.next_batch(&synth_train, 4, model_cfg.max_seq_len);
        offsets_b.push(batch.offsets.clone());
        let (x, y) = batch.to_tensors(&device);
        let (_logits, loss) = model_b.forward_with_loss(x, y, &cache);
        let grads = loss.clone().backward();
        let st = optim_b.step_with_loss(&mut model_b, loss, &grads).unwrap();
        losses_b.push(st.loss);
    }
    let weights_b = model_b.export_host_weights();
    let adam_b = optim_b.export_host_states();

    assert_eq!(
        offsets_a, offsets_b,
        "replayed batch IDs must match exactly"
    );
    for (la, lb) in losses_a.iter().zip(losses_b.iter()) {
        assert!(
            (la - lb).abs() < 1e-6,
            "loss drift on Flex restart: {la} vs {lb}"
        );
    }
    for (name, wa) in &weights_a {
        let wb = &weights_b[name];
        for (&x, &y) in wa.data.iter().zip(wb.data.iter()) {
            assert!((x - y).abs() < 1e-6, "weight drift for {name}: {x} vs {y}");
        }
        let aa = &adam_a[name];
        let ab = &adam_b[name];
        assert_eq!(aa.time, ab.time);
        for (&x, &y) in aa.moment_1.data.iter().zip(ab.moment_1.data.iter()) {
            assert!((x - y).abs() < 1e-6, "adam m1 drift for {name}: {x} vs {y}");
        }
        for (&x, &y) in aa.moment_2.data.iter().zip(ab.moment_2.data.iter()) {
            assert!((x - y).abs() < 1e-6, "adam m2 drift for {name}: {x} vs {y}");
        }
    }

    // Verify tamper detection on checkpoint blob.
    let mut corrupted = std::fs::read(&ckpt_path).unwrap();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xff;
    let bad_path = temp_path("corrupted.ckpt");
    std::fs::write(&bad_path, corrupted).unwrap();
    assert!(load_checkpoint(&bad_path).is_err());

    let _ = std::fs::remove_file(ckpt_path);
    let _ = std::fs::remove_file(bad_path);
}

#[test]
fn test_greedy_generation_sliding_window() {
    let device = make_flex_device();
    let eval_device = device.without_autodiff();
    let cfg = ModelConfig::tiny_reference(); // max_seq_len = 16
    let model = CausalLm::init_seeded(&cfg, &eval_device);
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &eval_device);

    // Prompt length 24 > max_seq_len 16 forces sliding-window truncation from step 0 onward.
    let prompt = "FIRST CITIZEN:\nBefore we";
    let s1 = generate_greedy(&model, &eval_device, &cache, prompt, 20, "t1", 0).unwrap();
    let s2 = generate_greedy(&model, &eval_device, &cache, prompt, 20, "t2", 0).unwrap();
    assert_eq!(s1.generated_len_bytes, 20);
    assert_eq!(s1.generated_bytes_hex, s2.generated_bytes_hex);

    // Also test a shorter prompt (len 5 < max_seq_len 16) crossing the window boundary during generation.
    let s3 = generate_greedy(&model, &eval_device, &cache, "Hello", 20, "t3", 0).unwrap();
    assert_eq!(s3.generated_len_bytes, 20);

    // Empty prompt must return Err rather than panicking.
    assert!(generate_greedy(&model, &eval_device, &cache, "", 4, "empty", 0).is_err());
}

#[test]
fn test_real_dataset_manifest_and_unigram_baseline() {
    let cfg = DataConfig::baseline();
    if !std::path::Path::new(&cfg.dataset_path).exists() {
        return;
    }
    let ds = ByteDataset::load(&cfg).expect("failed to load verified Tiny Shakespeare dataset");
    assert_eq!(ds.train.len(), 1_003_854);
    assert_eq!(ds.val.len(), 111_540);
    assert_eq!(ds.total_val_targets(), 8_192);

    let uniform = ds.uniform_baseline();
    assert!((uniform.bits_per_byte - 8.0).abs() < 1e-12);
    assert!((uniform.perplexity - 256.0).abs() < 1e-9);

    let unigram = ds.train_unigram_laplace_baseline();
    assert_eq!(unigram.targets, 8_192);
    assert!(unigram.bits_per_byte < 6.0 && unigram.bits_per_byte > 3.5);
    assert!(unigram.mean_nats_per_byte < uniform.mean_nats_per_byte);

    // Sanity check baseline_from_nll formula consistency.
    let recomputed = baseline_from_nll("check", unigram.targets, unigram.total_nll_nats);
    assert!((recomputed.perplexity - unigram.perplexity).abs() < 1e-12);
}

#[test]
fn test_position_embedding_receives_batch_gradients() {
    let device = make_flex_device();
    let cfg = ModelConfig::tiny_reference();
    let model = CausalLm::init_seeded(&cfg, &device);
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let ids: Vec<i32> = (0..(4 * 16)).map(|i| i * 7 % 256).collect();
    let targets: Vec<i32> = (0..(4 * 16)).map(|i| (i * 7 + 1) % 256).collect();
    let x = Tensor::<2, Int>::from_data(TensorData::new(ids, [4, 16]), &device);
    let y = Tensor::<2, Int>::from_data(TensorData::new(targets, [4, 16]), &device);
    let (_logits, loss) = model.forward_with_loss(x, y, &cache);
    let grads = loss.backward();
    let host_grads = model.export_host_grads(&grads);
    let pos_grad = &host_grads["pos_emb.weight"];
    let l2: f64 = pos_grad
        .data
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    assert!(l2.is_finite() && l2 > 0.0, "pos_emb grad l2 was {l2}");
}

#[test]
fn test_train_config_serialization() {
    let cfg = TrainConfig::baseline(0);
    let json = serde_json::to_string(&cfg).unwrap();
    let back: TrainConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(cfg, back);
}

#[test]
fn test_weights_only_checkpoint_rejected_for_resume() {
    let cfg = DataConfig::baseline();
    if !std::path::Path::new(&cfg.dataset_path).exists() {
        return;
    }
    let ds = ByteDataset::load(&cfg).unwrap();
    let device = make_flex_device();
    let train_cfg = TrainConfig::baseline(0);
    let model = CausalLm::init_seeded(&train_cfg.model, &device);

    let wo_ckpt = temp_path("weights_only.ckpt");
    let _ = save_checkpoint(
        &wo_ckpt,
        &model,
        None,
        Some(&train_cfg),
        None,
        Some(&ds.fingerprint),
        10,
        10240,
        None,
        None,
    )
    .unwrap();

    let out_dir = temp_path("resume_reject_out");
    let res = bellows_train::train::run_training(
        &train_cfg,
        &ds,
        &device,
        "flex",
        &out_dir,
        Some(&wo_ckpt),
    );
    assert!(
        res.is_err(),
        "weights-only checkpoint must be rejected for training resume"
    );
    let err = res.err().unwrap();
    assert!(
        err.contains("weights-only"),
        "unexpected error message: {err}"
    );

    let _ = std::fs::remove_file(wo_ckpt);
    let _ = std::fs::remove_dir_all(out_dir);
}

/// High-precision FP64 erf(x) via power series (|x| <= 4) / asymptotic expansion for independent oracle.
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 6.0 {
        return sign;
    }
    // Abramowitz & Stegun 7.1.26 is ~1.5e-7; power series gives <1e-15 for ax <= 4.0.
    if ax <= 4.0 {
        let mut sum = ax;
        let mut term = ax;
        let x2 = ax * ax;
        for n in 1..60 {
            term *= -x2 / (n as f64);
            let add = term / ((2 * n + 1) as f64);
            sum += add;
            if add.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        return sign * (2.0 / std::f64::consts::PI.sqrt()) * sum;
    }
    // Asymptotic continued fraction for 4 < ax <= 6.
    let a1 = 0.254829592_f64;
    let a2 = -0.284496736_f64;
    let a3 = 1.421413741_f64;
    let a4 = -1.453152027_f64;
    let a5 = 1.061405429_f64;
    let p = 0.3275911_f64;
    let t = 1.0 / (1.0 + p * ax);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-ax * ax).exp();
    sign * y
}

/// Independent scalar FP64 forward pass + cross-entropy loss for a tiny CausalLm.
fn fp64_causal_lm_forward_and_loss(
    cfg: &ModelConfig,
    weights: &BTreeMap<String, HostTensor>,
    inputs: &[i32],
    targets: &[i32],
    b: usize,
    t: usize,
) -> (Vec<f64>, f64) {
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let dh = cfg.d_head();
    let ff = cfg.d_ff;
    let v = cfg.vocab_size;

    let get = |k: &str| -> Vec<f64> { weights[k].data.iter().map(|&x| x as f64).collect() };
    let layer_norm = |x: &[f64], gamma: &[f64], beta: &[f64], eps: f64| -> Vec<f64> {
        let rows = x.len() / d;
        let mut out = vec![0.0_f64; x.len()];
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let mean: f64 = row.iter().sum::<f64>() / (d as f64);
            let var: f64 = row.iter().map(|&u| (u - mean) * (u - mean)).sum::<f64>() / (d as f64);
            let inv = 1.0 / (var + eps).sqrt();
            for c in 0..d {
                out[r * d + c] = (row[c] - mean) * inv * gamma[c] + beta[c];
            }
        }
        out
    };
    let linear =
        |x: &[f64], in_d: usize, out_d: usize, w: &[f64], bias: Option<&[f64]>| -> Vec<f64> {
            let rows = x.len() / in_d;
            let mut out = vec![0.0_f64; rows * out_d];
            for r in 0..rows {
                for c in 0..out_d {
                    let mut acc = bias.map_or(0.0, |bv| bv[c]);
                    for k in 0..in_d {
                        acc += x[r * in_d + k] * w[k * out_d + c];
                    }
                    out[r * out_d + c] = acc;
                }
            }
            out
        };

    let tok_w = get("tok_emb.weight");
    let pos_w = get("pos_emb.weight");
    let mut x = vec![0.0_f64; b * t * d];
    for bi in 0..b {
        for ti in 0..t {
            let tid = inputs[bi * t + ti] as usize;
            for c in 0..d {
                x[(bi * t + ti) * d + c] = tok_w[tid * d + c] + pos_w[ti * d + c];
            }
        }
    }

    for layer in 0..cfg.n_layers {
        let p = format!("blocks.{layer}");
        let ln1 = layer_norm(
            &x,
            &get(&format!("{p}.ln1.gamma")),
            &get(&format!("{p}.ln1.beta")),
            cfg.ln_eps,
        );
        let q = linear(
            &ln1,
            d,
            d,
            &get(&format!("{p}.attn.w_q.weight")),
            cfg.linear_bias
                .then(|| get(&format!("{p}.attn.w_q.bias")))
                .as_deref(),
        );
        let k = linear(
            &ln1,
            d,
            d,
            &get(&format!("{p}.attn.w_k.weight")),
            cfg.linear_bias
                .then(|| get(&format!("{p}.attn.w_k.bias")))
                .as_deref(),
        );
        let val = linear(
            &ln1,
            d,
            d,
            &get(&format!("{p}.attn.w_v.weight")),
            cfg.linear_bias
                .then(|| get(&format!("{p}.attn.w_v.bias")))
                .as_deref(),
        );

        let scale = 1.0 / (dh as f64).sqrt();
        let mut ctx = vec![0.0_f64; b * t * d];
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    let mut scores = vec![f64::NEG_INFINITY; t];
                    let mut mx = f64::NEG_INFINITY;
                    for tj in 0..=ti {
                        let mut dot = 0.0;
                        for dk in 0..dh {
                            let c = hi * dh + dk;
                            dot += q[(bi * t + ti) * d + c] * k[(bi * t + tj) * d + c];
                        }
                        let s = dot * scale;
                        scores[tj] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut exps = vec![0.0_f64; t];
                    let mut denom = 0.0;
                    for tj in 0..=ti {
                        let e = (scores[tj] - mx).exp();
                        exps[tj] = e;
                        denom += e;
                    }
                    for dk in 0..dh {
                        let c = hi * dh + dk;
                        let mut acc = 0.0;
                        for tj in 0..=ti {
                            acc += (exps[tj] / denom) * val[(bi * t + tj) * d + c];
                        }
                        ctx[(bi * t + ti) * d + c] = acc;
                    }
                }
            }
        }
        let attn_out = linear(
            &ctx,
            d,
            d,
            &get(&format!("{p}.attn.w_o.weight")),
            cfg.linear_bias
                .then(|| get(&format!("{p}.attn.w_o.bias")))
                .as_deref(),
        );
        for i in 0..x.len() {
            x[i] += attn_out[i];
        }

        let ln2 = layer_norm(
            &x,
            &get(&format!("{p}.ln2.gamma")),
            &get(&format!("{p}.ln2.beta")),
            cfg.ln_eps,
        );
        let mut h1 = linear(
            &ln2,
            d,
            ff,
            &get(&format!("{p}.mlp.fc1.weight")),
            cfg.linear_bias
                .then(|| get(&format!("{p}.mlp.fc1.bias")))
                .as_deref(),
        );
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for u in &mut h1 {
            *u = 0.5 * *u * (1.0 + erf_f64(*u * inv_sqrt2));
        }
        let mlp_out = linear(
            &h1,
            ff,
            d,
            &get(&format!("{p}.mlp.fc2.weight")),
            cfg.linear_bias
                .then(|| get(&format!("{p}.mlp.fc2.bias")))
                .as_deref(),
        );
        for i in 0..x.len() {
            x[i] += mlp_out[i];
        }
    }

    let x_f = layer_norm(&x, &get("ln_f.gamma"), &get("ln_f.beta"), cfg.ln_eps);
    let logits = linear(
        &x_f,
        d,
        v,
        &get("lm_head.weight"),
        cfg.linear_bias.then(|| get("lm_head.bias")).as_deref(),
    );

    let n = b * t;
    let mut nll = 0.0_f64;
    for row in 0..n {
        let row_l = &logits[row * v..(row + 1) * v];
        let mx = row_l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = mx + row_l.iter().map(|&z| (z - mx).exp()).sum::<f64>().ln();
        let y = targets[row] as usize;
        nll += lse - row_l[y];
    }
    (logits, nll / (n as f64))
}

#[test]
fn test_independent_fp64_oracle_forward_backward_and_adamw() {
    let device = make_flex_device();
    let cfg = ModelConfig {
        vocab_size: 16,
        max_seq_len: 4,
        n_layers: 1,
        d_model: 8,
        n_heads: 2,
        d_ff: 16,
        ln_eps: 1e-5,
        init_seed: 42,
        init_std: 0.2,
        linear_bias: true,
    };
    let optim_cfg = OptimConfig {
        grad_clip_norm: 0.5, // triggers global clipping
        ..OptimConfig::baseline()
    };
    let b = 2usize;
    let t = 4usize;
    let inputs: Vec<i32> = vec![1, 3, 1, 7, 2, 5, 3, 9];
    let targets: Vec<i32> = vec![3, 1, 7, 2, 5, 3, 9, 4];

    let mut model = CausalLm::init_seeded(&cfg, &device);
    let init_weights = model.export_host_weights();
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);

    let x = Tensor::<2, Int>::from_data(TensorData::new(inputs.clone(), [b, t]), &device);
    let y = Tensor::<2, Int>::from_data(TensorData::new(targets.clone(), [b, t]), &device);
    let (logits_t, loss_t) = model.forward_with_loss(x, y, &cache);
    let burn_logits = logits_t.to_data().try_to_vec::<f32>().unwrap();
    let burn_loss = loss_t.clone().into_scalar::<f32>() as f64;
    let grads = loss_t.clone().backward();
    let burn_grads = model.export_host_grads(&grads);

    // 1. Verify forward logits and cross-entropy loss against independent FP64 oracle.
    let (oracle_logits, oracle_loss) =
        fp64_causal_lm_forward_and_loss(&cfg, &init_weights, &inputs, &targets, b, t);
    let mut max_logit_err = 0.0_f64;
    for (&bl, &ol) in burn_logits.iter().zip(oracle_logits.iter()) {
        max_logit_err = max_logit_err.max((bl as f64 - ol).abs());
    }
    assert!(
        max_logit_err < 1e-5,
        "forward logits vs FP64 oracle max_err={max_logit_err:.3e}"
    );
    assert!(
        (burn_loss - oracle_loss).abs() < 1e-5,
        "loss vs FP64 oracle: burn={burn_loss} oracle={oracle_loss}"
    );

    // 2. Verify Burn autodiff gradients against FP64 central finite differences across EVERY parameter tensor!
    let h_fd = 1e-5_f64;
    for (name, ht) in &init_weights {
        let g_burn = &burn_grads[name].data;
        // Sample up to 6 spread indices per parameter tensor (covering all 1D/2D groups).
        let stride = (ht.data.len() / 6).max(1);
        for idx in (0..ht.data.len()).step_by(stride).take(6) {
            let mut w_plus = init_weights.clone();
            let mut w_minus = init_weights.clone();
            let base = ht.data[idx] as f64;
            w_plus.get_mut(name).unwrap().data[idx] = (base + h_fd) as f32;
            w_minus.get_mut(name).unwrap().data[idx] = (base - h_fd) as f32;
            // Use actual f32-rounded delta for exact FD denominator.
            let actual_step = (w_plus[name].data[idx] as f64) - (w_minus[name].data[idx] as f64);
            let (_, l_plus) =
                fp64_causal_lm_forward_and_loss(&cfg, &w_plus, &inputs, &targets, b, t);
            let (_, l_minus) =
                fp64_causal_lm_forward_and_loss(&cfg, &w_minus, &inputs, &targets, b, t);
            let fd_grad = (l_plus - l_minus) / actual_step;
            let err = (g_burn[idx] as f64 - fd_grad).abs();
            let tol = 2e-4 + 1e-3 * fd_grad.abs();
            assert!(
                err <= tol,
                "FD gradient mismatch for {name}[{idx}]: burn={} fd={} err={err:.3e} tol={tol:.3e}",
                g_burn[idx],
                fd_grad
            );
        }
    }

    // 3. Verify GlobalClipAdamW step (global norm, clipping, decoupled WD exclusions, step-1 update) vs FP64 oracle.
    let mut optim = GlobalClipAdamW::new(&optim_cfg);
    let stats = optim.step_with_loss(&mut model, loss_t, &grads).unwrap();
    let updated_weights = model.export_host_weights();

    let oracle_sq_norm: f64 = burn_grads
        .values()
        .flat_map(|g| g.data.iter())
        .map(|&v| (v as f64) * (v as f64))
        .sum();
    let oracle_grad_norm = oracle_sq_norm.sqrt();
    assert!(
        (stats.pre_clip_grad_norm as f64 - oracle_grad_norm).abs() < 1e-5,
        "pre_clip_grad_norm mismatch: burn={} oracle={oracle_grad_norm}",
        stats.pre_clip_grad_norm
    );
    let expected_clip = if oracle_grad_norm > optim_cfg.grad_clip_norm as f64 {
        (optim_cfg.grad_clip_norm as f64) / oracle_grad_norm
    } else {
        1.0
    };
    assert!(
        expected_clip < 1.0,
        "expected clipping to trigger in oracle test"
    );
    assert!((stats.clip_scale as f64 - expected_clip).abs() < 1e-6);

    for (name, w0) in &init_weights {
        let wd = if param_uses_weight_decay(name, w0.shape.len()) {
            optim_cfg.weight_decay as f64
        } else {
            0.0
        };
        let g = &burn_grads[name].data;
        let w1 = &updated_weights[name].data;
        for idx in 0..w0.data.len() {
            let gc = (g[idx] as f64) * expected_clip;
            let expected_w = (w0.data[idx] as f64) * (1.0 - optim_cfg.lr * wd)
                - optim_cfg.lr * (gc / (gc.abs() + optim_cfg.epsilon as f64));
            let err = (w1[idx] as f64 - expected_w).abs();
            assert!(
                err < 2e-6,
                "AdamW update mismatch vs FP64 oracle on {name}[{idx}]: burn={} expected={expected_w} err={err:.3e}",
                w1[idx]
            );
        }
    }
}

#[test]
fn test_linear_bias_false_forward_backward_and_checkpoint() {
    let device = make_flex_device();
    let mut cfg = ModelConfig::tiny_reference();
    cfg.linear_bias = false;
    let optim_cfg = OptimConfig::baseline();

    let mut model = CausalLm::init_seeded(&cfg, &device);
    let (total, decayed, no_decay) = model.param_summary();
    assert_eq!(total, model.num_params());
    // Only LayerNorm gamma/beta are 1D when linear_bias = false: (2 * 2 + 1) * 2 * 64 = 640
    assert_eq!(no_decay, 640);
    assert_eq!(decayed, total - no_decay);

    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let mut optim = GlobalClipAdamW::new(&optim_cfg);
    let synth: Vec<u8> = (0..512).map(|i| ((i * 19 + 3) % 256) as u8).collect();
    let mut sampler = TrainSampler::new(7);
    let batch = sampler.next_batch(&synth, 2, cfg.max_seq_len);
    let (x, y) = batch.to_tensors(&device);
    let loss = model.forward_loss_only(x, y, &cache);
    let grads = loss.clone().backward();
    let st = optim.step_with_loss(&mut model, loss, &grads).unwrap();
    assert!(st.loss.is_finite() && st.pre_clip_grad_norm.is_finite());

    let ckpt_path = temp_path("no_bias.ckpt");
    save_checkpoint(
        &ckpt_path,
        &model,
        Some(&optim),
        None,
        Some(&sampler.state),
        None,
        1,
        32,
        None,
        None,
    )
    .unwrap();
    let loaded = load_checkpoint(&ckpt_path).unwrap();
    assert!(!loaded.meta.model_config.linear_bias);
    let mut opt2 = GlobalClipAdamW::new(&optim_cfg);
    opt2.load_host_states(
        loaded.meta.optimizer_step,
        &loaded.adam_states,
        &loaded.weights,
        &device,
    )
    .unwrap();
    let _ = std::fs::remove_file(ckpt_path);
}

#[test]
fn test_global_grad_clipping_untriggered_vs_triggered() {
    let device = make_flex_device();
    let cfg = ModelConfig::tiny_reference();
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let synth: Vec<u8> = (0..512).map(|i| ((i * 23 + 11) % 256) as u8).collect();
    let mut sampler = TrainSampler::new(99);
    let batch = sampler.next_batch(&synth, 2, cfg.max_seq_len);

    // Untriggered clipping (very high threshold).
    let mut m_unclipped = CausalLm::init_seeded(&cfg, &device);
    let mut opt_high = GlobalClipAdamW::new(&OptimConfig {
        grad_clip_norm: 1e6,
        ..OptimConfig::baseline()
    });
    let (x1, y1) = batch.to_tensors(&device);
    let l1 = m_unclipped.forward_loss_only(x1, y1, &cache);
    let g1 = l1.clone().backward();
    let st1 = opt_high.step_with_loss(&mut m_unclipped, l1, &g1).unwrap();
    assert_eq!(st1.clip_scale, 1.0);

    // Triggered clipping (threshold below grad norm).
    let mut m_clipped = CausalLm::init_seeded(&cfg, &device);
    let mut opt_low = GlobalClipAdamW::new(&OptimConfig {
        grad_clip_norm: 0.01,
        ..OptimConfig::baseline()
    });
    let (x2, y2) = batch.to_tensors(&device);
    let l2 = m_clipped.forward_loss_only(x2, y2, &cache);
    let g2 = l2.clone().backward();
    let st2 = opt_low.step_with_loss(&mut m_clipped, l2, &g2).unwrap();
    assert!(st2.clip_scale < 1.0);
    assert!((st2.clip_scale * st2.pre_clip_grad_norm - 0.01).abs() < 1e-6);
}

#[test]
fn test_resume_rejects_invalid_steps_mismatched_optim_and_partial_states() {
    let data_cfg = DataConfig::baseline();
    if !std::path::Path::new(&data_cfg.dataset_path).exists() {
        return;
    }
    let ds = ByteDataset::load(&data_cfg).unwrap();
    let device = make_flex_device();
    let mut train_cfg = TrainConfig::baseline(0);
    train_cfg.model = ModelConfig::tiny_reference();
    train_cfg.data.seq_len = train_cfg.model.max_seq_len;
    train_cfg.total_steps = 5;

    let mut model = CausalLm::init_seeded(&train_cfg.model, &device);
    let cache = CausalRuntimeCache::new(train_cfg.model.max_seq_len, &device);
    let mut optim = GlobalClipAdamW::new(&train_cfg.optim);
    let mut sampler = TrainSampler::new(42);
    let batch = sampler.next_batch(&ds.train, 2, train_cfg.model.max_seq_len);
    let (x, y) = batch.to_tensors(&device);
    let loss = model.forward_loss_only(x, y, &cache);
    let grads = loss.clone().backward();
    optim.step_with_loss(&mut model, loss, &grads).unwrap();

    // Save valid step-1 checkpoint (re-load dataset with matching seq_len for fingerprint).
    let ds_tiny = ByteDataset::load(&train_cfg.data).unwrap();
    let ckpt_path = temp_path("resume_valid_step1.ckpt");
    save_checkpoint(
        &ckpt_path,
        &model,
        Some(&optim),
        Some(&train_cfg),
        Some(&sampler.state),
        Some(&ds_tiny.fingerprint),
        1,
        32,
        Some(5.0),
        Some(1),
    )
    .unwrap();

    // 1. Reject total_steps <= checkpoint.step (step=1, total_steps=1).
    let mut cfg_bad_steps = train_cfg.clone();
    cfg_bad_steps.total_steps = 1;
    let out1 = temp_path("resume_bad_steps_out");
    let err1 = bellows_train::train::run_training(
        &cfg_bad_steps,
        &ds_tiny,
        &device,
        "flex",
        &out1,
        Some(&ckpt_path),
    )
    .expect_err("must reject resume when total_steps <= checkpoint step");
    assert!(err1.contains("cannot resume"), "unexpected error: {err1}");

    // 2. Reject mismatched optim_config.
    let mut cfg_bad_opt = train_cfg.clone();
    cfg_bad_opt.optim.lr = 1e-2;
    let out2 = temp_path("resume_bad_opt_out");
    let err2 = bellows_train::train::run_training(
        &cfg_bad_opt,
        &ds_tiny,
        &device,
        "flex",
        &out2,
        Some(&ckpt_path),
    )
    .expect_err("must reject resume with mismatched optim_config");
    assert!(
        err2.contains("optim_config mismatch"),
        "unexpected error: {err2}"
    );

    // 3. Reject partial Adam states in load_host_states.
    let loaded = load_checkpoint(&ckpt_path).unwrap();
    let mut partial = loaded.adam_states.clone();
    partial.pop_first();
    let mut opt_partial = GlobalClipAdamW::new(&train_cfg.optim);
    assert!(
        opt_partial
            .load_host_states(
                loaded.meta.optimizer_step,
                &partial,
                &loaded.weights,
                &device
            )
            .is_err()
    );

    let _ = std::fs::remove_file(ckpt_path);
    let _ = std::fs::remove_dir_all(out1);
    let _ = std::fs::remove_dir_all(out2);
}

#[test]
fn test_timing_block_schedule_excludes_eval_and_replay() {
    let base = TrainConfig::baseline(0);
    // Warmup 1..=50 is clean; 501..=550 overlaps replay 501..=510 so must be rejected.
    assert!(is_clean_timing_block(1, 50, &base));
    assert!(is_clean_timing_block(51, 50, &base));
    assert!(!is_clean_timing_block(501, 50, &base));
    let starts = select_steady_state_starts(0, 50, &base);
    assert!(
        starts.len() >= 8,
        "expected >=8 clean blocks, got {starts:?}"
    );
    for &s in &starts {
        assert!(is_clean_timing_block(s, 50, &base));
    }

    // Custom eval_interval = 75 puts eval at step 75 inside [51..=100] -> MUST exclude [51..=100]!
    let mut custom = base.clone();
    custom.eval_interval = 75;
    assert!(!is_clean_timing_block(51, 50, &custom));
    assert!(is_clean_timing_block(101, 50, &custom));
    let custom_starts = select_steady_state_starts(0, 50, &custom);
    for &s in &custom_starts {
        // Confirm NO interior step triggers eval at 75*k.
        for step in s..(s + 49) {
            assert_ne!(
                step % 75,
                0,
                "eval step {step} contaminated block starting at {s}"
            );
        }
    }
}

#[test]
fn test_phased_optim_matches_uninterrupted_clipped_and_unclipped() {
    let device = make_flex_device();
    let cfg = ModelConfig::tiny_reference();
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let synth: Vec<u8> = (0..1024).map(|i| ((i * 29 + 5) % 256) as u8).collect();

    for (clip_norm, expect_clipped) in [(0.05_f32, true), (1e6_f32, false)] {
        let optim_cfg = OptimConfig {
            grad_clip_norm: clip_norm,
            ..OptimConfig::baseline()
        };
        let mut m_plain = CausalLm::init_seeded(&cfg, &device);
        let mut m_phased = CausalLm::init_seeded(&cfg, &device);
        let mut opt_plain = GlobalClipAdamW::new(&optim_cfg);
        let mut opt_phased = GlobalClipAdamW::new(&optim_cfg);
        let mut s_plain = TrainSampler::new(123);
        let mut s_phased = TrainSampler::new(123);

        for _ in 0..2 {
            let b1 = s_plain.next_batch(&synth, 2, cfg.max_seq_len);
            let b2 = s_phased.next_batch(&synth, 2, cfg.max_seq_len);
            assert_eq!(b1, b2);

            let (x1, y1) = b1.to_tensors(&device);
            let l1 = m_plain.forward_loss_only(x1, y1, &cache);
            let g1 = l1.clone().backward();
            let st1 = opt_plain.step_with_loss(&mut m_plain, l1, &g1).unwrap();

            let (x2, y2) = b2.to_tensors(&device);
            let l2 = m_phased.forward_loss_only(x2, y2, &cache);
            let g2 = l2.clone().backward();
            let (st2, pt) = opt_phased
                .step_with_loss_phased(&mut m_phased, l2, &g2, &device)
                .unwrap();

            assert_eq!(st1.optimizer_step, st2.optimizer_step);
            assert!((st1.loss - st2.loss).abs() < 1e-7);
            assert!((st1.pre_clip_grad_norm - st2.pre_clip_grad_norm).abs() < 1e-7);
            assert!((st1.clip_scale - st2.clip_scale).abs() < 1e-7);
            if expect_clipped {
                assert!(st2.clip_scale < 1.0);
                assert!(pt.clip_scale_ms >= 0.0);
            } else {
                assert_eq!(st2.clip_scale, 1.0);
                assert_eq!(pt.clip_scale_ms, 0.0);
            }
            assert!(pt.global_norm_ms >= 0.0 && pt.adamw_ms >= 0.0);
            assert!(
                (pt.global_norm_clip_ms - (pt.global_norm_ms + pt.clip_scale_ms)).abs() < 1e-12
            );
        }

        let w1 = m_plain.export_host_weights();
        let w2 = m_phased.export_host_weights();
        let a1 = opt_plain.export_host_states();
        let a2 = opt_phased.export_host_states();
        for (name, t1) in &w1 {
            let t2 = &w2[name];
            for (&u, &v) in t1.data.iter().zip(t2.data.iter()) {
                assert!(
                    (u - v).abs() < 1e-7,
                    "weight mismatch on {name}: {u} vs {v}"
                );
            }
            for (&u, &v) in a1[name]
                .moment_1
                .data
                .iter()
                .zip(a2[name].moment_1.data.iter())
            {
                assert!((u - v).abs() < 1e-7, "m1 mismatch on {name}: {u} vs {v}");
            }
            for (&u, &v) in a1[name]
                .moment_2
                .data
                .iter()
                .zip(a2[name].moment_2.data.iter())
            {
                assert!((u - v).abs() < 1e-7, "m2 mismatch on {name}: {u} vs {v}");
            }
        }
    }
}

#[test]
fn test_matmul_flops_and_width_scaling_params() {
    let c128 = ModelConfig::with_width(128);
    assert_eq!(c128, ModelConfig::baseline());
    assert_eq!(c128.d_head(), 32);
    assert_eq!(c128.d_ff, 512);

    let c256 = ModelConfig::with_width(256);
    assert_eq!(c256.n_heads, 8);
    assert_eq!(c256.d_head(), 32);
    assert_eq!(c256.d_ff, 1024);

    let c512 = ModelConfig::with_width(512);
    assert_eq!(c512.n_heads, 16);
    assert_eq!(c512.d_head(), 32);
    assert_eq!(c512.d_ff, 2048);

    // Exact hand-verified GEMM FLOPs:
    // Baseline (B=8, T=128, L=4, D=128, F=512, V=256): 5,838,471,168
    assert!((estimate_step_matmul_flops(&c128, 8, 128) - 5_838_471_168.0).abs() < 1.0);
    // Largest sweep point (B=64, T=128, L=4, D=512, F=2048, V=256): 650,687,545,344
    assert!((estimate_step_matmul_flops(&c512, 64, 128) - 650_687_545_344.0).abs() < 1.0);

    // Verify param_summary matches Module::num_params() and exact expected counts for 256 & 512 widths.
    let device = make_flex_device();
    let m256 = CausalLm::init_seeded(&c256, &device);
    let (total256, decayed256, no_decay256) = m256.param_summary();
    assert_eq!(total256, m256.num_params());
    assert_eq!(total256, 3_323_648);
    assert_eq!(decayed256 + no_decay256, total256);

    let m512 = CausalLm::init_seeded(&c512, &device);
    let (total512, decayed512, no_decay512) = m512.param_summary();
    assert_eq!(total512, m512.num_params());
    assert_eq!(total512, 12_938_496);
    assert_eq!(decayed512 + no_decay512, total512);
}

#[test]
fn test_metric_summary_percentiles_and_edge_cases() {
    assert!(summarize_f64(&[]).is_none());
    assert!(summarize_u64(&[]).is_none());

    let single = summarize_f64(&[42.0]).unwrap();
    assert_eq!(single.count, 1);
    assert_eq!(single.min, 42.0);
    assert_eq!(single.mean, 42.0);
    assert_eq!(single.median, 42.0);
    assert_eq!(single.p90, 42.0);
    assert_eq!(single.max, 42.0);

    let even = summarize_u64(&[90, 10, 50, 30, 70, 20, 80, 40, 60, 100]).unwrap();
    assert_eq!(even.count, 10);
    assert_eq!(even.min, 10.0);
    assert_eq!(even.max, 100.0);
    assert!((even.mean - 55.0).abs() < 1e-12);
    assert!((even.median - 55.0).abs() < 1e-12);
    assert_eq!(even.p90, 90.0);

    let odd = summarize_f64(&[3.0, 1.0, 2.0]).unwrap();
    assert_eq!(odd.median, 2.0);
    assert_eq!(odd.p90, 3.0);
}

#[test]
fn test_benchmark_runner_end_to_end_on_flex() {
    let data_cfg = DataConfig::baseline();
    if !std::path::Path::new(&data_cfg.dataset_path).exists() {
        return;
    }
    let mut cfg = BenchConfig::for_shape(2, 32, 0);
    cfg.model.n_layers = 1;
    cfg.model.max_seq_len = 8;
    cfg.data.seq_len = 8;
    cfg.warmup_steps = 2;
    cfg.steady_steps = 3;
    cfg.min_steady_secs = 0.0;
    cfg.phase_steps = 2;
    cfg.poll_ms = 50;

    let ds = ByteDataset::load(&cfg.data).unwrap();
    let device = make_flex_device();
    let rep = run_benchmark(&cfg, &ds, &device, "flex").unwrap();

    assert!(rep.steady_all_finite);
    assert!(rep.phase_all_finite);
    assert!(rep.device_placement_audit_passed);
    assert_eq!(rep.initial_steps_trace.len(), 2);
    assert_eq!(rep.steady_steps, 3);
    assert_eq!(rep.phase_steps, 2);
    assert_eq!(rep.per_step_phases.len(), 2);
    assert!(rep.steady_ms_per_step > 0.0);
    assert!(rep.steady_targets_per_sec > 0.0);
    assert!(rep.steady_achieved_matmul_tflops > 0.0);
    for p in &rep.per_step_phases {
        let sum = p.data_h2d_ms + p.forward_ms + p.backward_ms + p.global_norm_clip_ms + p.adamw_ms;
        assert!((p.total_phased_ms - sum).abs() < 1e-12);
    }
}

#[test]
fn test_consuming_optim_matches_borrowing_optim() {
    let device = make_flex_device();
    let cfg = ModelConfig::tiny_reference();
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let synth: Vec<u8> = (0..1024).map(|i| ((i * 37 + 13) % 256) as u8).collect();

    for clip_norm in [0.05_f32, 1e6_f32] {
        let optim_cfg = OptimConfig {
            grad_clip_norm: clip_norm,
            ..OptimConfig::baseline()
        };
        let mut m1 = CausalLm::init_seeded(&cfg, &device);
        let mut m2 = CausalLm::init_seeded(&cfg, &device);
        let mut o1 = GlobalClipAdamW::new(&optim_cfg);
        let mut o2 = GlobalClipAdamW::new(&optim_cfg);
        let mut s1 = TrainSampler::new(55);
        let mut s2 = TrainSampler::new(55);

        for _ in 0..3 {
            let b1 = s1.next_batch(&synth, 2, cfg.max_seq_len);
            let b2 = s2.next_batch(&synth, 2, cfg.max_seq_len);

            let (x1, y1) = b1.to_tensors(&device);
            let l1 = m1.forward_loss_only(x1, y1, &cache);
            let g1 = l1.clone().backward();
            let st1 = o1.step_with_loss(&mut m1, l1, &g1).unwrap();

            let (x2, y2) = b2.to_tensors(&device);
            let l2 = m2.forward_loss_only(x2, y2, &cache);
            let g2 = l2.clone().backward();
            let st2 = o2
                .step_with_loss_consuming(&mut m2, l2, g2, &device, true)
                .unwrap();

            assert_eq!(st1.optimizer_step, st2.optimizer_step);
            assert!((st1.loss - st2.loss).abs() < 1e-7);
            assert!((st1.pre_clip_grad_norm - st2.pre_clip_grad_norm).abs() < 1e-7);
            assert!((st1.clip_scale - st2.clip_scale).abs() < 1e-7);
        }

        let w1 = m1.export_host_weights();
        let w2 = m2.export_host_weights();
        for (name, t1) in &w1 {
            for (&u, &v) in t1.data.iter().zip(w2[name].data.iter()) {
                assert!(
                    (u - v).abs() < 1e-7,
                    "weight mismatch on {name}: {u} vs {v}"
                );
            }
        }
    }
}

#[test]
fn test_phased_optim_opts_consuming_matches_plain() {
    let device = make_flex_device();
    let cfg = ModelConfig::tiny_reference();
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let synth: Vec<u8> = (0..1024).map(|i| ((i * 41 + 7) % 256) as u8).collect();

    for (clip_norm, consume_grads) in [
        (0.05_f32, true),
        (1e6_f32, true),
        (0.05_f32, false),
        (1e6_f32, false),
    ] {
        let optim_cfg = OptimConfig {
            grad_clip_norm: clip_norm,
            ..OptimConfig::baseline()
        };
        let mut m1 = CausalLm::init_seeded(&cfg, &device);
        let mut m2 = CausalLm::init_seeded(&cfg, &device);
        let mut o1 = GlobalClipAdamW::new(&optim_cfg);
        let mut o2 = GlobalClipAdamW::new(&optim_cfg);
        let mut s1 = TrainSampler::new(77);
        let mut s2 = TrainSampler::new(77);

        for _ in 0..2 {
            let b1 = s1.next_batch(&synth, 2, cfg.max_seq_len);
            let b2 = s2.next_batch(&synth, 2, cfg.max_seq_len);

            let (x1, y1) = b1.to_tensors(&device);
            let l1 = m1.forward_loss_only(x1, y1, &cache);
            let g1 = l1.clone().backward();
            let st1 = o1.step_with_loss(&mut m1, l1, &g1).unwrap();

            let (x2, y2) = b2.to_tensors(&device);
            let l2 = m2.forward_loss_only(x2, y2, &cache);
            let g2 = l2.clone().backward();
            let (st2, pt) = o2
                .step_with_loss_phased_opts(&mut m2, l2, g2, &device, consume_grads, true)
                .unwrap();

            assert_eq!(st1.optimizer_step, st2.optimizer_step);
            assert!((st1.loss - st2.loss).abs() < 1e-7);
            assert!((st1.pre_clip_grad_norm - st2.pre_clip_grad_norm).abs() < 1e-7);
            assert!((st1.clip_scale - st2.clip_scale).abs() < 1e-7);
            assert_eq!(pt.clip_fused_into_adamw, cfg!(feature = "fusion"));
            if cfg!(feature = "fusion") {
                assert_eq!(pt.clip_scale_ms, 0.0);
            }
        }

        let w1 = m1.export_host_weights();
        let w2 = m2.export_host_weights();
        for (name, t1) in &w1 {
            for (&u, &v) in t1.data.iter().zip(w2[name].data.iter()) {
                assert!(
                    (u - v).abs() < 1e-7,
                    "weight mismatch on {name}: {u} vs {v}"
                );
            }
        }
    }
}

#[test]
fn test_benchmark_validation_rejects_invalid_configs_and_supports_custom_widths() {
    let data_cfg = DataConfig::baseline();
    if !std::path::Path::new(&data_cfg.dataset_path).exists() {
        return;
    }
    let mut base = BenchConfig::for_shape(2, 32, 0);
    base.model.n_layers = 1;
    base.model.max_seq_len = 8;
    base.data.seq_len = 8;
    base.warmup_steps = 1;
    base.steady_steps = 2;
    base.min_steady_secs = 0.0;
    base.phase_warmup_steps = 2;
    base.phase_steps = 2;
    base.poll_ms = 50;

    let ds = ByteDataset::load(&base.data).unwrap();
    let device = make_flex_device();

    // Non-multiple-of-32 width (d_model=48, n_heads=4) + phase_warmup_steps check.
    let mut custom = base.clone();
    custom.model.d_model = 48;
    custom.model.n_heads = 4;
    custom.model.d_ff = 192;
    custom.consume_grads = true;
    custom.flush_after_step = true;
    let rep = run_benchmark(&custom, &ds, &device, "flex").unwrap();
    assert_eq!(rep.phase_warmup_steps, 2);
    assert_eq!(rep.per_step_phases.len(), 2);
    assert_eq!(rep.per_step_phases[0].step, 1 + 2 + 2 + 1);
    assert!(rep.total_phased_median_ms > 0.0);

    // Invalid configs must return Err rather than panic.
    let mut bad_warmup = base.clone();
    bad_warmup.warmup_steps = 0;
    assert!(run_benchmark(&bad_warmup, &ds, &device, "flex").is_err());

    let mut bad_steady = base.clone();
    bad_steady.steady_steps = 0;
    assert!(run_benchmark(&bad_steady, &ds, &device, "flex").is_err());

    let mut bad_phase = base.clone();
    bad_phase.phase_steps = 0;
    assert!(run_benchmark(&bad_phase, &ds, &device, "flex").is_err());

    let mut bad_secs = base.clone();
    bad_secs.min_steady_secs = -1.0;
    assert!(run_benchmark(&bad_secs, &ds, &device, "flex").is_err());

    let mut bad_nan = base.clone();
    bad_nan.min_steady_secs = f64::NAN;
    assert!(run_benchmark(&bad_nan, &ds, &device, "flex").is_err());

    let mut bad_seq = base.clone();
    bad_seq.data.seq_len = 16;
    assert!(run_benchmark(&bad_seq, &ds, &device, "flex").is_err());
}

#[test]
fn test_t4_precision_and_grad_scaler_parsing() {
    use std::str::FromStr;
    assert_eq!(
        PrecisionMode::from_str("fp32").unwrap(),
        PrecisionMode::Fp32
    );
    assert_eq!(
        PrecisionMode::from_str("amp-fp16").unwrap(),
        PrecisionMode::AmpFp16
    );
    assert_eq!(
        PrecisionMode::from_str("amp").unwrap(),
        PrecisionMode::AmpFp16
    );
    assert!(PrecisionMode::from_str("bf16").is_err());

    let off = GradScalerConfig::from_cli(None, false, None, None).unwrap();
    assert!(!off.enabled);
    let dyn_default = GradScalerConfig::from_cli(None, true, None, None).unwrap();
    assert!(dyn_default.enabled && dyn_default.dynamic);
    assert_eq!(dyn_default.init_scale, 1024.0);
    let fixed = GradScalerConfig::from_cli(Some("fixed:512"), true, None, None).unwrap();
    assert!(fixed.enabled && !fixed.dynamic && fixed.init_scale == 512.0);
    let custom = GradScalerConfig::from_cli(Some("dynamic"), true, Some(2048.0), Some(10)).unwrap();
    assert_eq!(custom.init_scale, 2048.0);
    assert_eq!(custom.growth_interval, 10);
    assert!(GradScalerConfig::from_cli(Some("fixed:0"), true, None, None).is_err());
    assert!(GradScalerConfig::from_cli(Some("fixed:-4"), true, None, None).is_err());
    assert!(GradScalerConfig::from_cli(Some("dynamic"), true, Some(1024.0), Some(0)).is_err());
    assert!(GradScalerConfig::from_cli(Some("bogus"), true, None, None).is_err());
}

#[test]
fn test_t4_grad_scaler_overflow_skip_growth_and_checkpoint_replay_on_flex() {
    let device = make_flex_device();
    let cfg = ModelConfig::tiny_reference();
    let optim_cfg = OptimConfig::baseline();
    let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
    let synth: Vec<u8> = (0..2048).map(|i| ((i * 53 + 11) % 256) as u8).collect();

    // 1. Clean steps with power-of-2 dynamic loss scaling match unscaled FP32 AdamW, and grow scale.
    let scaler_cfg = GradScalerConfig {
        enabled: true,
        dynamic: true,
        init_scale: 256.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        min_scale: 1.0,
        max_scale: 4096.0,
    };
    let mut m_ref = CausalLm::init_seeded(&cfg, &device);
    let mut m_sc = CausalLm::init_seeded(&cfg, &device);
    let mut o_ref = GlobalClipAdamW::new(&optim_cfg);
    let mut o_sc = GlobalClipAdamW::new_with_scaler(&optim_cfg, scaler_cfg.clone());
    let mut s_ref = TrainSampler::new(101);
    let mut s_sc = TrainSampler::new(101);

    for step in 1..=2 {
        let b1 = s_ref.next_batch(&synth, 2, cfg.max_seq_len);
        let (x1, y1) = b1.to_tensors(&device);
        let l1 = m_ref.forward_loss_only(x1, y1, &cache);
        let g1 = l1.clone().backward();
        let st1 = o_ref.step_with_loss(&mut m_ref, l1, &g1).unwrap();

        let b2 = s_sc.next_batch(&synth, 2, cfg.max_seq_len);
        let (x2, y2) = b2.to_tensors(&device);
        let l2 = m_sc.forward_loss_only(x2, y2, &cache);
        let g2 = o_sc.scale_loss(l2.clone()).backward();
        let st2 = o_sc.step_with_loss(&mut m_sc, l2, &g2).unwrap();

        assert!(!st2.skipped_overflow);
        assert_eq!(st2.loss_scale, 256.0);
        assert_eq!(st1.optimizer_step, st2.optimizer_step);
        assert!((st1.loss - st2.loss).abs() < 1e-6);
        assert!((st1.pre_clip_grad_norm - st2.pre_clip_grad_norm).abs() < 1e-5);
        if step == 2 {
            assert_eq!(
                o_sc.current_loss_scale(),
                512.0,
                "scale must double at growth_interval=2"
            );
            assert_eq!(o_sc.scaler_state.growth_tracker, 0);
        }
    }
    let w_ref = m_ref.export_host_weights();
    let w_sc = m_sc.export_host_weights();
    for (name, wr) in &w_ref {
        for (&a, &b) in wr.data.iter().zip(w_sc[name].data.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "scaled step weight drift on {name}: {a} vs {b}"
            );
        }
    }

    // 2. Inject extreme scale causing FP32 gradient overflow -> verify skip preserves weights &
    //    AdamW moments bit-identically across borrowing, consuming, and phased step variants.
    let w_before = m_sc.export_host_weights();
    let adam_before = o_sc.export_host_states();
    let opt_step_before = o_sc.step;

    for variant in 0..3 {
        o_sc.scaler_state.scale = 1e38_f32;
        let b = s_sc.next_batch(&synth, 2, cfg.max_seq_len);
        let (x, y) = b.to_tensors(&device);
        let loss = m_sc.forward_loss_only(x, y, &cache);
        let grads = o_sc.scale_loss(loss.clone()).backward();
        let st = match variant {
            0 => o_sc.step_with_loss(&mut m_sc, loss, &grads).unwrap(),
            1 => o_sc
                .step_with_loss_consuming(&mut m_sc, loss, grads, &device, false)
                .unwrap(),
            _ => {
                o_sc.step_with_loss_phased_opts(&mut m_sc, loss, grads, &device, true, false)
                    .unwrap()
                    .0
            }
        };
        assert!(
            st.skipped_overflow,
            "variant {variant} must detect overflow"
        );
        assert_eq!(st.optimizer_step, opt_step_before);
        assert_eq!(o_sc.step, opt_step_before);
        assert_eq!(o_sc.scaler_state.overflow_steps, variant + 1);
        assert_eq!(o_sc.scaler_state.scale, 0.5e38_f32);
        assert_eq!(o_sc.scaler_state.growth_tracker, 0);

        let w_after = m_sc.export_host_weights();
        let adam_after = o_sc.export_host_states();
        for (name, wb) in &w_before {
            assert_eq!(
                wb.data, w_after[name].data,
                "overflow skip mutated weights on {name} (variant {variant})"
            );
            assert_eq!(adam_before[name].time, adam_after[name].time);
            assert_eq!(
                adam_before[name].moment_1.data,
                adam_after[name].moment_1.data
            );
            assert_eq!(
                adam_before[name].moment_2.data,
                adam_after[name].moment_2.data
            );
        }
    }

    // 3. Checkpoint round-trip preserves GradScalerConfig & GradScalerState (including overflow_steps).
    o_sc.scaler_state.scale = 512.0;
    o_sc.scaler_state.growth_tracker = 1;
    let ckpt_path = temp_path("t4_scaler_ckpt.ckpt");
    let _ = save_checkpoint(
        &ckpt_path,
        &m_sc,
        Some(&o_sc),
        None,
        Some(&s_sc.state),
        None,
        o_sc.step + o_sc.scaler_state.overflow_steps,
        320,
        None,
        None,
    )
    .unwrap();
    let loaded = load_checkpoint(&ckpt_path).unwrap();
    assert_eq!(loaded.meta.grad_scaler_config.as_ref(), Some(&scaler_cfg));
    assert_eq!(
        loaded.meta.grad_scaler_state.as_ref(),
        Some(&o_sc.scaler_state)
    );
    let mut o_reloaded = GlobalClipAdamW::new(&optim_cfg);
    o_reloaded
        .load_host_states(
            loaded.meta.optimizer_step,
            &loaded.adam_states,
            &loaded.weights,
            &device,
        )
        .unwrap();
    o_reloaded.restore_scaler(
        loaded.meta.grad_scaler_config,
        loaded.meta.grad_scaler_state,
    );
    assert_eq!(o_reloaded.scaler_state, o_sc.scaler_state);
    let _ = std::fs::remove_file(ckpt_path);
}

#[test]
fn test_t4_overflow_in_restart_window_and_zero_opt_step_resume_on_flex() {
    let data_cfg = DataConfig::baseline();
    if !std::path::Path::new(&data_cfg.dataset_path).exists() {
        return;
    }
    let device = make_flex_device();

    // 1. All-overflow checkpoint (`optimizer_step == 0`, `overflow_steps == 3`) MUST resume cleanly!
    let mut cfg = TrainConfig::baseline(0);
    cfg.model = ModelConfig {
        vocab_size: 256,
        max_seq_len: 16,
        n_layers: 1,
        d_model: 32,
        n_heads: 2,
        d_ff: 64,
        ln_eps: 1e-5,
        init_seed: 42,
        init_std: 0.02,
        linear_bias: true,
    };
    cfg.data.batch_size = 2;
    cfg.data.seq_len = 16;
    cfg.total_steps = 3;
    cfg.eval_interval = 3;
    cfg.restart_checkpoint_step = 0;
    cfg.grad_scaler = GradScalerConfig {
        enabled: true,
        dynamic: true,
        init_scale: 1e38,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        min_scale: 1.0,
        max_scale: 1e38,
    };
    let ds = ByteDataset::load(&cfg.data).unwrap();
    let out_dir1 = temp_path("t4_all_overflow_run1");
    let sum1 = bellows_train::train::run_training(&cfg, &ds, &device, "flex", &out_dir1, None)
        .expect("all-overflow initial run");
    assert_eq!(sum1.overflow_steps, 3);

    let mut cfg_resume = cfg.clone();
    cfg_resume.total_steps = 5;
    cfg_resume.eval_interval = 5;
    let out_dir2 = temp_path("t4_all_overflow_resumed");
    let ckpt_final = out_dir1.join("checkpoints/final.ckpt");
    let sum2 = bellows_train::train::run_training(
        &cfg_resume,
        &ds,
        &device,
        "flex",
        &out_dir2,
        Some(&ckpt_final),
    )
    .expect("resume from optimizer_step=0 all-overflow checkpoint must succeed");
    assert_eq!(sum2.overflow_steps, 5);

    // 2. Overflow INSIDE the restart reference window (steps 4..=6) MUST serialize & pass
    //    run_restart_verification with exact overflow/scale/weight parity (no JSON null crash!).
    let mut cfg_win = cfg.clone();
    cfg_win.total_steps = 6;
    cfg_win.eval_interval = 6;
    cfg_win.restart_checkpoint_step = 3;
    cfg_win.restart_replay_steps = 3;
    cfg_win.grad_scaler = GradScalerConfig {
        enabled: true,
        dynamic: true,
        init_scale: 1e38,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        min_scale: 1.0,
        max_scale: 1e38,
    };
    let out_win = temp_path("t4_overflow_restart_win");
    let _ = bellows_train::train::run_training(&cfg_win, &ds, &device, "flex", &out_win, None)
        .expect("run with overflow inside restart window");
    let rep = bellows_train::checks::run_restart_verification(
        &out_win.join("checkpoints/step_0003.ckpt"),
        &out_win.join("restart_reference_501_510.json"),
        &out_win.join("checkpoints/ref_step_0006.ckpt"),
        &out_win.join("restart_probe_logits_step_0006.bin"),
        &ds,
        &device,
    )
    .expect("verify-restart must deserialize & verify overflow steps cleanly");
    assert!(rep.passed, "overflow restart verification failed: {rep:?}");
    assert_eq!(rep.max_loss_abs_diff, 0.0);
    assert_eq!(rep.max_grad_norm_abs_diff, 0.0);
    assert_eq!(rep.worst_weight_max_abs, 0.0);

    // 3. Backwards compatibility: pre-T4 RestartStepRecord JSON (finite float, missing new fields)
    //    must still deserialize cleanly.
    let legacy_json = r#"{"step":501,"batch_offsets":[1,2],"loss":2.5,"pre_clip_grad_norm":1.25,"clip_scale":0.8}"#;
    let parsed: bellows_train::checks::RestartStepRecord =
        serde_json::from_str(legacy_json).expect("legacy RestartStepRecord JSON");
    assert_eq!(parsed.pre_clip_grad_norm, Some(1.25));
    assert!(!parsed.skipped_overflow);
    assert_eq!(parsed.loss_scale, None);

    let _ = std::fs::remove_dir_all(out_dir1);
    let _ = std::fs::remove_dir_all(out_dir2);
    let _ = std::fs::remove_dir_all(out_win);
}

#[test]
fn test_t4_custom_ops_forward_and_backward_on_flex() {
    let device = make_flex_device();
    let mut rng = SeededRng::from_seed(0x7404_0001);

    // 1. LayerNorm (FP32 and FP16 out, with and without beta) vs Burn stock LayerNorm.
    let (b, t, d) = (2usize, 5usize, 16usize);
    let xv = rng.normal_vec(b * t * d, 0.8);
    let gv = vec![1.1_f32; d];
    let bv = rng.normal_vec(d, 0.2);
    let dyv = rng.normal_vec(b * t * d, 0.3);

    let x_ref =
        Tensor::<3>::from_data(TensorData::new(xv.clone(), [b, t, d]), &device).require_grad();
    let g_ref = Tensor::<1>::from_data(TensorData::new(gv.clone(), [d]), &device).require_grad();
    let b_ref = Tensor::<1>::from_data(TensorData::new(bv.clone(), [d]), &device).require_grad();
    let dy_t = Tensor::<3>::from_data(TensorData::new(dyv.clone(), [b, t, d]), &device);

    let mean_r = x_ref.clone().mean_dim(2);
    let centered_r = x_ref.clone() - mean_r;
    let var_r = centered_r.clone().square().mean_dim(2);
    let y_ref = centered_r / (var_r + 1e-5_f32).sqrt() * g_ref.clone().unsqueeze_dims(&[0, 1])
        + b_ref.clone().unsqueeze_dims(&[0, 1]);
    let grads_ref = (y_ref.clone() * dy_t.clone()).sum().backward();

    for out_f16 in [false, true] {
        let x =
            Tensor::<3>::from_data(TensorData::new(xv.clone(), [b, t, d]), &device).require_grad();
        let g = Tensor::<1>::from_data(TensorData::new(gv.clone(), [d]), &device).require_grad();
        let beta = Tensor::<1>::from_data(TensorData::new(bv.clone(), [d]), &device).require_grad();
        let y = bellows_layernorm_tensor(x.clone(), g.clone(), Some(beta.clone()), 1e-5, out_f16);
        let y_f32 = y.cast(burn::tensor::DType::F32);
        let grads = (y_f32.clone() * dy_t.clone()).sum().backward();
        let tol = if out_f16 { 5e-3 } else { 1e-5 };
        for (a, c) in y_f32
            .to_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(y_ref.to_data().try_to_vec::<f32>().unwrap().iter())
        {
            assert!(
                (a - c).abs() < tol,
                "LN out_f16={out_f16} y diff: {a} vs {c}"
            );
        }
        for (a, c) in x
            .grad(&grads)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(
                x_ref
                    .grad(&grads_ref)
                    .unwrap()
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter(),
            )
        {
            assert!(
                (a - c).abs() < tol,
                "LN out_f16={out_f16} dx diff: {a} vs {c}"
            );
        }
    }

    // 2. GELU (FP32 and FP16) vs Burn stock gelu.
    let gx_ref =
        Tensor::<2>::from_data(TensorData::new(xv.clone(), [b * t, d]), &device).require_grad();
    let gy_ref = burn::tensor::activation::gelu(gx_ref.clone());
    let gdy = Tensor::<2>::from_data(TensorData::new(dyv.clone(), [b * t, d]), &device);
    let g_grads_ref = (gy_ref.clone() * gdy.clone()).sum().backward();

    let gx =
        Tensor::<2>::from_data(TensorData::new(xv.clone(), [b * t, d]), &device).require_grad();
    let gy = bellows_gelu_tensor(gx.clone());
    let g_grads = (gy.clone() * gdy).sum().backward();
    for (a, c) in gy
        .to_data()
        .try_to_vec::<f32>()
        .unwrap()
        .iter()
        .zip(gy_ref.to_data().try_to_vec::<f32>().unwrap().iter())
    {
        assert!((a - c).abs() < 1e-5, "GELU y diff: {a} vs {c}");
    }
    for (a, c) in gx
        .grad(&g_grads)
        .unwrap()
        .to_data()
        .try_to_vec::<f32>()
        .unwrap()
        .iter()
        .zip(
            gx_ref
                .grad(&g_grads_ref)
                .unwrap()
                .to_data()
                .try_to_vec::<f32>()
                .unwrap()
                .iter(),
        )
    {
        assert!((a - c).abs() < 1e-5, "GELU dx diff: {a} vs {c}");
    }

    // 3. AMP linear + AMP QKV+Attn backward on Flex produces finite FP32 parameter grads.
    let wq = Tensor::<2>::from_data(TensorData::new(rng.normal_vec(d * d, 0.1), [d, d]), &device)
        .require_grad();
    let wk = Tensor::<2>::from_data(TensorData::new(rng.normal_vec(d * d, 0.1), [d, d]), &device)
        .require_grad();
    let wv = Tensor::<2>::from_data(TensorData::new(rng.normal_vec(d * d, 0.1), [d, d]), &device)
        .require_grad();
    let wo = Tensor::<2>::from_data(TensorData::new(rng.normal_vec(d * d, 0.1), [d, d]), &device)
        .require_grad();
    let bq = Tensor::<1>::from_data(TensorData::new(vec![0.0; d], [d]), &device).require_grad();
    let bk = Tensor::<1>::from_data(TensorData::new(vec![0.0; d], [d]), &device).require_grad();
    let bv_t = Tensor::<1>::from_data(TensorData::new(vec![0.0; d], [d]), &device).require_grad();
    let bo = Tensor::<1>::from_data(TensorData::new(vec![0.0; d], [d]), &device).require_grad();
    let ax = Tensor::<3>::from_data(TensorData::new(xv, [b, t, d]), &device)
        .cast(burn::tensor::DType::F16)
        .require_grad();
    let ctx = bellows_amp_qkv_attn_tensor(
        ax.clone(),
        wq.clone(),
        wk.clone(),
        wv.clone(),
        Some([bq.clone(), bk.clone(), bv_t.clone()]),
        1,
    );
    let out = bellows_amp_linear_tensor(ctx, wo.clone(), Some(bo.clone()), false);
    assert_eq!(out.dtype(), burn::tensor::DType::F32);
    let agr = (out * dy_t).sum().backward();
    assert_eq!(wq.grad(&agr).unwrap().dtype(), burn::tensor::DType::F32);
    assert_eq!(wo.grad(&agr).unwrap().dtype(), burn::tensor::DType::F32);
    assert_eq!(bo.grad(&agr).unwrap().dtype(), burn::tensor::DType::F32);
    assert!(
        wq.grad(&agr)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn test_t6_grad_accum_equivalence_and_lr_schedule_on_flex() {
    use bellows_train::config::{CheckpointPolicy, LrSchedule};
    use bellows_train::optim::{GradAccumulator, GradScalerConfig};
    use std::str::FromStr;

    // 1. LrSchedule and CheckpointPolicy parsing + OptimConfig::lr_for_step edge cases.
    assert_eq!(
        LrSchedule::from_str("constant").unwrap(),
        LrSchedule::Constant
    );
    assert_eq!(LrSchedule::from_str("cosine").unwrap(), LrSchedule::Cosine);
    assert!(LrSchedule::from_str("linear").is_err());
    assert_eq!(
        CheckpointPolicy::from_str("all").unwrap(),
        CheckpointPolicy::All
    );
    assert_eq!(
        CheckpointPolicy::from_str("final").unwrap(),
        CheckpointPolicy::Final
    );
    assert_eq!(
        CheckpointPolicy::from_str("none").unwrap(),
        CheckpointPolicy::None
    );
    assert!(CheckpointPolicy::from_str("bogus").is_err());

    let mut opt_cfg = OptimConfig::baseline();
    assert_eq!(opt_cfg.lr_for_step(1, 100), 3e-4);
    assert_eq!(opt_cfg.lr_for_step(100, 100), 3e-4);

    opt_cfg.lr = 1e-3;
    opt_cfg.lr_schedule = LrSchedule::Cosine;
    opt_cfg.lr_warmup_steps = 10;
    opt_cfg.lr_min = Some(1e-4);
    assert!((opt_cfg.lr_for_step(1, 110) - 1e-4).abs() < 1e-12);
    assert!((opt_cfg.lr_for_step(5, 110) - 5e-4).abs() < 1e-12);
    assert!((opt_cfg.lr_for_step(10, 110) - 1e-3).abs() < 1e-12);
    assert!((opt_cfg.lr_for_step(60, 110) - 5.5e-4).abs() < 1e-12);
    assert!((opt_cfg.lr_for_step(110, 110) - 1e-4).abs() < 1e-12);
    assert!((opt_cfg.lr_for_step(200, 110) - 1e-4).abs() < 1e-12);

    // 2. Exact equivalence: B=8 single step vs B=2 x grad_accum_steps=4 over 3 steps
    //    with active GradScaler (scale=256) and global clipping.
    let device = make_flex_device();
    let model_cfg = ModelConfig::tiny_reference();
    let optim_cfg = OptimConfig {
        grad_clip_norm: 0.2,
        ..OptimConfig::baseline()
    };
    let scaler_cfg = GradScalerConfig::fixed(256.0).unwrap();
    let synth_train: Vec<u8> = (0..4096).map(|i| ((i * 53 + 11) % 256) as u8).collect();
    let cache = CausalRuntimeCache::new(model_cfg.max_seq_len, &device);

    let mut model_big = CausalLm::init_seeded(&model_cfg, &device);
    let mut model_acc = CausalLm::init_seeded(&model_cfg, &device);
    let mut optim_big = GlobalClipAdamW::new_with_scaler(&optim_cfg, scaler_cfg.clone());
    let mut optim_acc = GlobalClipAdamW::new_with_scaler(&optim_cfg, scaler_cfg);
    let mut sampler_big = TrainSampler::new(123);
    let mut sampler_acc = TrainSampler::new(123);

    for step in 1..=3usize {
        // Big batch: B=8
        let big_batch = sampler_big.next_batch(&synth_train, 8, model_cfg.max_seq_len);
        let (xb, yb) = big_batch.to_tensors(&device);
        let loss_b = model_big.forward_loss_only(xb, yb, &cache);
        let grads_b = optim_big.scale_loss(loss_b.clone()).backward();
        let st_b = optim_big
            .step_with_loss_consuming(&mut model_big, loss_b, grads_b, &device, false)
            .unwrap();

        // Microbatched: B=2 x 4 microbatches with identical offsets as big_batch
        let mut acc = GradAccumulator::new();
        let mut loss_sum: Option<Tensor<1>> = None;
        for mb in 0..4usize {
            let micro = sampler_acc.next_batch(&synth_train, 2, model_cfg.max_seq_len);
            assert_eq!(
                micro.offsets,
                big_batch.offsets[(mb * 2)..((mb + 1) * 2)],
                "sampler stream must match big batch offsets"
            );
            let (xm, ym) = micro.to_tensors(&device);
            let loss_m = model_acc.forward_loss_only(xm, ym, &cache);
            let grads_m = optim_acc.scale_loss_for_accum(loss_m.clone(), 4).backward();
            acc.accumulate_consuming(&model_acc, grads_m);
            loss_sum = Some(match loss_sum.take() {
                Some(s) => s + loss_m,
                None => loss_m,
            });
        }
        let mean_loss = loss_sum.unwrap().mul_scalar(0.25_f32);
        let st_a = optim_acc
            .step_with_extracted_grads(
                &mut model_acc,
                mean_loss,
                acc.into_grads(),
                Some(&device),
                false,
                None,
            )
            .unwrap();

        assert!(
            (st_b.loss - st_a.loss).abs() < 1e-5,
            "step {step} loss mismatch: big={} acc={}",
            st_b.loss,
            st_a.loss
        );
        assert!(
            (st_b.pre_clip_grad_norm - st_a.pre_clip_grad_norm).abs() < 1e-4,
            "step {step} grad_norm mismatch: big={} acc={}",
            st_b.pre_clip_grad_norm,
            st_a.pre_clip_grad_norm
        );
        assert!(
            (st_b.clip_scale - st_a.clip_scale).abs() < 1e-5,
            "step {step} clip_scale mismatch: big={} acc={}",
            st_b.clip_scale,
            st_a.clip_scale
        );
    }

    let w_big = model_big.export_host_weights();
    let w_acc = model_acc.export_host_weights();
    let mut max_w_diff = 0.0_f32;
    for (name, wb) in &w_big {
        let wa = &w_acc[name];
        for (&a, &b) in wa.data.iter().zip(wb.data.iter()) {
            max_w_diff = max_w_diff.max((a - b).abs());
        }
    }
    assert!(
        max_w_diff < 2e-5,
        "accumulated vs single-batch weight divergence: max_abs={max_w_diff:.3e}"
    );
}

#[test]
fn test_t6_checkpoint_policy_target_early_stop_and_streaming_sha_on_flex() {
    use bellows_train::config::{CheckpointPolicy, DataConfig, LrSchedule, TrainConfig};
    use bellows_train::data::{ByteDataset, sha256_hex};
    use bellows_train::train::run_training_with_options;
    use std::fs;

    let device = make_flex_device();
    let mut cfg = TrainConfig::baseline(0);
    cfg.model = ModelConfig::tiny_reference();
    cfg.data = DataConfig {
        dataset_path: "../../data/tinyshakespeare/input.txt".to_string(),
        expected_bytes: bellows_train::config::EXPECTED_TINY_SHAKESPEARE_BYTES,
        expected_sha256: bellows_train::config::EXPECTED_TINY_SHAKESPEARE_SHA256.to_string(),
        train_bytes: bellows_train::config::DEFAULT_TRAIN_BYTES,
        val_bytes: bellows_train::config::DEFAULT_VAL_BYTES,
        val_windows: 4,
        batch_size: 2,
        seq_len: cfg.model.max_seq_len,
        sampler_seed: 42,
    };
    cfg.total_steps = 18;
    cfg.eval_interval = 3;
    cfg.restart_checkpoint_step = 0;
    cfg.sample_new_bytes = 0;
    cfg.grad_accum_steps = 2;
    cfg.optim.lr = 3e-3;
    cfg.optim.lr_schedule = LrSchedule::Cosine;
    cfg.optim.lr_warmup_steps = 2;
    cfg.save_checkpoints = CheckpointPolicy::None;
    cfg.target_val_bpb = Some(7.5); // strictly below init (~8.0), reachable within a few steps
    cfg.stop_at_target = true;

    let ds = ByteDataset::load(&cfg.data).expect("load TinyShakespeare");
    let out_none = temp_path("t6_policy_none");
    let _ = fs::remove_dir_all(&out_none);
    let summary_none =
        run_training_with_options(&cfg, &ds, &device, "flex", &out_none, None, true, false)
            .expect("train with CheckpointPolicy::None");
    assert!(summary_none.checkpoints.is_empty());
    assert!(!out_none.join("checkpoints").exists());
    assert!(summary_none.time_to_target_val_bpb_secs.unwrap() > 0.0);
    let hit_step = summary_none.step_to_target_val_bpb.unwrap();
    assert!(
        hit_step > 0 && hit_step < cfg.total_steps,
        "hit_step={hit_step}"
    );
    assert!(summary_none.samples.is_empty());
    assert_eq!(
        summary_none.eval_curve.last().unwrap().step,
        hit_step,
        "stop_at_target should halt at the eval step that reached target"
    );

    // CheckpointPolicy::Final saves ONLY final.ckpt and streaming SHA matches on-disk bytes!
    cfg.save_checkpoints = CheckpointPolicy::Final;
    cfg.target_val_bpb = None;
    cfg.stop_at_target = false;
    cfg.total_steps = 4;
    cfg.eval_interval = 2;
    let out_final = temp_path("t6_policy_final");
    let _ = fs::remove_dir_all(&out_final);
    let summary_final =
        run_training_with_options(&cfg, &ds, &device, "flex", &out_final, None, true, false)
            .expect("train with CheckpointPolicy::Final");
    assert_eq!(summary_final.checkpoints.len(), 1);
    assert_eq!(summary_final.checkpoints[0].label, "final");
    assert!(!out_final.join("checkpoints/best.ckpt").exists());
    let final_bytes = fs::read(&summary_final.checkpoints[0].path).unwrap();
    assert_eq!(
        sha256_hex(&final_bytes),
        summary_final.checkpoints[0].sha256,
        "streaming checkpoint SHA-256 mismatch vs on-disk file"
    );
    assert_eq!(
        summary_final.targets_processed,
        (4 * 2 * 2 * cfg.model.max_seq_len) as u64
    );

    let _ = fs::remove_dir_all(&out_none);
    let _ = fs::remove_dir_all(&out_final);
}

#[test]
fn test_t6_restart_replay_cosine_grad_accum_and_step0_early_stop_on_flex() {
    use bellows_train::checks::run_restart_verification;
    use bellows_train::config::{CheckpointPolicy, DataConfig, LrSchedule, TrainConfig};
    use bellows_train::data::ByteDataset;
    use bellows_train::train::run_training_with_options;
    use std::fs;

    let device = make_flex_device();
    let mut cfg = TrainConfig::baseline(0);
    cfg.model = ModelConfig::tiny_reference();
    cfg.data = DataConfig {
        dataset_path: "../../data/tinyshakespeare/input.txt".to_string(),
        expected_bytes: bellows_train::config::EXPECTED_TINY_SHAKESPEARE_BYTES,
        expected_sha256: bellows_train::config::EXPECTED_TINY_SHAKESPEARE_SHA256.to_string(),
        train_bytes: bellows_train::config::DEFAULT_TRAIN_BYTES,
        val_bytes: bellows_train::config::DEFAULT_VAL_BYTES,
        val_windows: 4,
        batch_size: 2,
        seq_len: cfg.model.max_seq_len,
        sampler_seed: 42,
    };
    cfg.total_steps = 12;
    cfg.eval_interval = 12;
    cfg.restart_checkpoint_step = 5;
    cfg.restart_replay_steps = 5;
    cfg.sample_new_bytes = 0;
    cfg.optim.lr = 3e-3;
    cfg.optim.lr_schedule = LrSchedule::Cosine;
    cfg.optim.lr_warmup_steps = 3;
    cfg.optim.lr_min = Some(3e-4);
    cfg.save_checkpoints = CheckpointPolicy::All;

    let ds = ByteDataset::load(&cfg.data).expect("load TinyShakespeare");

    // 1. Check 4 restart verification with cosine LR schedule + warmup (`grad_accum_steps = 1`).
    cfg.grad_accum_steps = 1;
    let out_cos = temp_path("t6_restart_cosine");
    let _ = fs::remove_dir_all(&out_cos);
    run_training_with_options(&cfg, &ds, &device, "flex", &out_cos, None, true, false)
        .expect("train cosine restart ref");
    let rep_cos = run_restart_verification(
        &out_cos.join("checkpoints/step_0005.ckpt"),
        &out_cos.join("restart_reference_501_510.json"),
        &out_cos.join("checkpoints/ref_step_0010.ckpt"),
        &out_cos.join("restart_probe_logits_step_0010.bin"),
        &ds,
        &device,
    )
    .expect("verify cosine restart");
    assert!(
        rep_cos.passed && rep_cos.batch_ids_exact_match,
        "cosine restart failed: {rep_cos:?}"
    );
    assert_eq!(rep_cos.max_loss_abs_diff, 0.0);
    assert_eq!(rep_cos.worst_weight_max_abs, 0.0);
    assert_eq!(rep_cos.probe_logits_diff.max_abs, 0.0);

    // 2. Check 4 restart verification with `--grad-accum-steps 2` + cosine LR schedule.
    cfg.grad_accum_steps = 2;
    let out_ga = temp_path("t6_restart_cosine_ga2");
    let _ = fs::remove_dir_all(&out_ga);
    run_training_with_options(&cfg, &ds, &device, "flex", &out_ga, None, true, false)
        .expect("train cosine grad_accum=2 restart ref");
    let rep_ga = run_restart_verification(
        &out_ga.join("checkpoints/step_0005.ckpt"),
        &out_ga.join("restart_reference_501_510.json"),
        &out_ga.join("checkpoints/ref_step_0010.ckpt"),
        &out_ga.join("restart_probe_logits_step_0010.bin"),
        &ds,
        &device,
    )
    .expect("verify cosine grad_accum=2 restart");
    assert!(
        rep_ga.passed && rep_ga.batch_ids_exact_match,
        "cosine grad_accum=2 restart failed: {rep_ga:?}"
    );
    assert_eq!(rep_ga.max_loss_abs_diff, 0.0);
    assert_eq!(rep_ga.worst_weight_max_abs, 0.0);
    assert_eq!(rep_ga.probe_logits_diff.max_abs, 0.0);

    // 3. `--stop-at-target` stops immediately at step 0 when init_val already meets target.
    cfg.grad_accum_steps = 1;
    cfg.restart_checkpoint_step = 0;
    cfg.save_checkpoints = CheckpointPolicy::None;
    cfg.target_val_bpb = Some(9.0); // strictly above init (~8.0 bpb)
    cfg.stop_at_target = true;
    cfg.eval_interval = 5;
    let out_s0 = temp_path("t6_stop_at_step0");
    let _ = fs::remove_dir_all(&out_s0);
    let summary_s0 =
        run_training_with_options(&cfg, &ds, &device, "flex", &out_s0, None, true, false)
            .expect("train stop_at_target step 0");
    assert_eq!(summary_s0.step_to_target_val_bpb, Some(0));
    assert_eq!(summary_s0.targets_to_target_val_bpb, Some(0));
    assert_eq!(summary_s0.time_to_target_val_bpb_secs, Some(0.0));
    assert_eq!(
        summary_s0.targets_processed, 0,
        "stop_at_target must not run training steps when init_val already meets target"
    );
    assert_eq!(summary_s0.eval_curve.len(), 1);
    assert_eq!(summary_s0.eval_curve[0].step, 0);

    let _ = fs::remove_dir_all(&out_cos);
    let _ = fs::remove_dir_all(&out_ga);
    let _ = fs::remove_dir_all(&out_s0);
}
