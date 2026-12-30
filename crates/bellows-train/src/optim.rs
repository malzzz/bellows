use std::collections::BTreeMap;
use std::time::Instant;

use burn::backend::Dispatch;
use burn::backend::tensor::FloatTensor;
use burn::module::Param;
use burn::optim::{AdamW, AdamWConfig, AdamWState, AdaptiveMomentumState, Optimizer};
use burn::tensor::{Device, Gradients, Tensor};
use serde::{Deserialize, Serialize};

use crate::config::OptimConfig;
use crate::metal_linear::{BellowsOptimBackend, MetalOpMode, optim_accel_mode};
use crate::model::{CausalLm, HostTensor, ParamTensorMut, ParamTensorRef, param_uses_weight_decay};

pub enum ExtractedGrad {
    D1(Tensor<1>),
    D2(Tensor<2>),
}

/// Accumulates parameter gradients across `K >= 1` microbatches in deterministic named-parameter
/// order, releasing each microbatch's autodiff graph before the next microbatch executes.
pub struct GradAccumulator {
    grads: Option<Vec<(String, ExtractedGrad)>>,
    microbatches: usize,
}

impl Default for GradAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl GradAccumulator {
    pub fn new() -> Self {
        Self {
            grads: None,
            microbatches: 0,
        }
    }

    pub fn microbatches(&self) -> usize {
        self.microbatches
    }

    pub fn accumulate_consuming(&mut self, model: &CausalLm, grads: Gradients) {
        let extracted = extract_grads_consuming(model, grads);
        self.accumulate_extracted(extracted);
    }

    pub fn accumulate_borrowing(&mut self, model: &CausalLm, grads: &Gradients) {
        let extracted = extract_grads_borrowing(model, grads);
        self.accumulate_extracted(extracted);
    }

    pub fn accumulate_extracted(&mut self, incoming: Vec<(String, ExtractedGrad)>) {
        self.microbatches += 1;
        let Some(existing) = self.grads.take() else {
            self.grads = Some(incoming);
            return;
        };
        assert_eq!(
            existing.len(),
            incoming.len(),
            "gradient count mismatch during microbatch accumulation"
        );
        if optim_accel_mode() == MetalOpMode::Metal {
            let mut meta = Vec::with_capacity(existing.len());
            let mut dst_prims: Vec<FloatTensor<Dispatch>> = Vec::with_capacity(existing.len());
            let mut src_prims: Vec<FloatTensor<Dispatch>> = Vec::with_capacity(incoming.len());
            for ((name, d), (inc_name, s)) in existing.into_iter().zip(incoming) {
                debug_assert_eq!(name, inc_name);
                match (d, s) {
                    (ExtractedGrad::D1(dt), ExtractedGrad::D1(st)) => {
                        meta.push((name, 1usize));
                        dst_prims.push(dt.into_dispatch());
                        src_prims.push(st.into_dispatch());
                    }
                    (ExtractedGrad::D2(dt), ExtractedGrad::D2(st)) => {
                        meta.push((name, 2usize));
                        dst_prims.push(dt.into_dispatch());
                        src_prims.push(st.into_dispatch());
                    }
                    _ => unreachable!("gradient rank mismatch during accumulation"),
                }
            }
            let out_prims = Dispatch::bellows_grad_accum_multi(dst_prims, src_prims);
            let merged = meta
                .into_iter()
                .zip(out_prims)
                .map(|((name, rank), prim)| {
                    let g = if rank == 1 {
                        ExtractedGrad::D1(Tensor::<1>::from_dispatch(prim))
                    } else {
                        ExtractedGrad::D2(Tensor::<2>::from_dispatch(prim))
                    };
                    (name, g)
                })
                .collect();
            self.grads = Some(merged);
        } else {
            let merged = existing
                .into_iter()
                .zip(incoming)
                .map(|((name, d), (inc_name, s))| {
                    debug_assert_eq!(name, inc_name);
                    match (d, s) {
                        (ExtractedGrad::D1(a), ExtractedGrad::D1(b)) => {
                            (name, ExtractedGrad::D1(a + b))
                        }
                        (ExtractedGrad::D2(a), ExtractedGrad::D2(b)) => {
                            (name, ExtractedGrad::D2(a + b))
                        }
                        _ => unreachable!("gradient rank mismatch during accumulation"),
                    }
                })
                .collect();
            self.grads = Some(merged);
        }
    }

    pub fn into_grads(self) -> Vec<(String, ExtractedGrad)> {
        self.grads
            .expect("GradAccumulator::into_grads called with zero accumulated microbatches")
    }
}

pub fn extract_grads_borrowing(
    model: &CausalLm,
    grads: &Gradients,
) -> Vec<(String, ExtractedGrad)> {
    let mut extracted = Vec::new();
    model.visit_named_params(|name, param| match param {
        ParamTensorRef::D1(p) => {
            let g = p
                .grad(grads)
                .unwrap_or_else(|| panic!("missing gradient for 1D parameter {name}"));
            extracted.push((name, ExtractedGrad::D1(g)));
        }
        ParamTensorRef::D2(p) => {
            let g = p
                .grad(grads)
                .unwrap_or_else(|| panic!("missing gradient for 2D parameter {name}"));
            extracted.push((name, ExtractedGrad::D2(g)));
        }
    });
    extracted
}

pub fn extract_grads_consuming(
    model: &CausalLm,
    mut grads: Gradients,
) -> Vec<(String, ExtractedGrad)> {
    let mut extracted = Vec::new();
    model.visit_named_params(|name, param| match param {
        ParamTensorRef::D1(p) => {
            let g = p
                .grad_remove(&mut grads)
                .unwrap_or_else(|| panic!("missing gradient for 1D parameter {name}"));
            extracted.push((name, ExtractedGrad::D1(g)));
        }
        ParamTensorRef::D2(p) => {
            let g = p
                .grad_remove(&mut grads)
                .unwrap_or_else(|| panic!("missing gradient for 2D parameter {name}"));
            extracted.push((name, ExtractedGrad::D2(g)));
        }
    });
    drop(grads);
    extracted
}

fn compute_global_sq_norm_tensor(
    extracted: &[(String, ExtractedGrad)],
    has_loss_scale: bool,
    inv_scale: f32,
) -> Tensor<1> {
    if optim_accel_mode() == MetalOpMode::Metal {
        let prims: Vec<FloatTensor<Dispatch>> = extracted
            .iter()
            .map(|(_, g)| match g {
                ExtractedGrad::D1(t) => t.clone().into_dispatch(),
                ExtractedGrad::D2(t) => t.clone().into_dispatch(),
            })
            .collect();
        let eff_inv = if has_loss_scale { inv_scale } else { 1.0_f32 };
        return Tensor::<1>::from_dispatch(Dispatch::bellows_global_sq_norm(prims, eff_inv));
    }

    let mut total_sq_norm: Option<Tensor<1>> = None;
    for (_, g) in extracted {
        let sq = match g {
            ExtractedGrad::D1(t) => {
                if has_loss_scale {
                    t.clone().mul_scalar(inv_scale).square().sum()
                } else {
                    t.clone().square().sum()
                }
            }
            ExtractedGrad::D2(t) => {
                if has_loss_scale {
                    t.clone().mul_scalar(inv_scale).square().sum()
                } else {
                    t.clone().square().sum()
                }
            }
        };
        total_sq_norm = Some(match total_sq_norm.take() {
            Some(acc) => acc + sq,
            None => sq,
        });
    }
    total_sq_norm.expect("model has no trainable parameters")
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PhasedOptimTiming {
    pub global_norm_ms: f64,
    pub clip_scale_ms: f64,
    pub global_norm_clip_ms: f64,
    pub adamw_ms: f64,
    #[serde(default)]
    pub clip_fused_into_adamw: bool,
}

#[derive(Clone)]
pub enum ParamAdamState {
    D1(AdamWState<1>),
    D2(AdamWState<2>),
}

#[derive(Clone, Debug)]
pub struct HostAdamState {
    pub time: usize,
    pub moment_1: HostTensor,
    pub moment_2: HostTensor,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GradScalerConfig {
    pub enabled: bool,
    pub dynamic: bool,
    pub init_scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: usize,
    pub min_scale: f32,
    pub max_scale: f32,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl GradScalerConfig {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            dynamic: false,
            init_scale: 1.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            min_scale: 1.0,
            max_scale: 65536.0,
        }
    }

    /// Dynamic power-of-2 loss scaler tuned for AMP FP16 training on Vega II.
    pub fn amp_default() -> Self {
        Self {
            enabled: true,
            dynamic: true,
            init_scale: 1024.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            min_scale: 1.0,
            max_scale: 65536.0,
        }
    }

    pub fn fixed(scale: f32) -> Result<Self, String> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "fixed loss scale must be finite and > 0, got {scale}"
            ));
        }
        Ok(Self {
            enabled: true,
            dynamic: false,
            init_scale: scale,
            growth_factor: 1.0,
            backoff_factor: 1.0,
            growth_interval: usize::MAX,
            min_scale: scale,
            max_scale: scale,
        })
    }

    /// Parse `--loss-scale <off|dynamic|fixed:N>` with optional overrides.
    pub fn from_cli(
        spec: Option<&str>,
        amp_enabled: bool,
        init_scale_override: Option<f32>,
        growth_interval_override: Option<usize>,
    ) -> Result<Self, String> {
        let mut cfg = match spec.map(|s| s.trim().to_ascii_lowercase()) {
            None => {
                if amp_enabled {
                    Self::amp_default()
                } else {
                    Self::disabled()
                }
            }
            Some(ref s) if s == "off" || s == "none" || s == "0" => Self::disabled(),
            Some(ref s) if s == "dynamic" || s == "auto" => Self::amp_default(),
            Some(ref s) if s.starts_with("fixed:") => {
                let val_str = s.trim_start_matches("fixed:");
                let scale: f32 = val_str
                    .parse()
                    .map_err(|_| format!("invalid fixed loss scale `{s}`"))?;
                Self::fixed(scale)?
            }
            Some(other) => {
                return Err(format!(
                    "invalid --loss-scale `{other}`; expected off, dynamic, or fixed:<N>"
                ));
            }
        };
        if let Some(s) = init_scale_override {
            if !s.is_finite() || s <= 0.0 {
                return Err(format!("--init-loss-scale must be finite and > 0, got {s}"));
            }
            cfg.init_scale = s;
            if cfg.max_scale < s {
                cfg.max_scale = s;
            }
            if cfg.min_scale > s {
                cfg.min_scale = s;
            }
        }
        if let Some(gi) = growth_interval_override {
            if gi == 0 {
                return Err("--loss-scale-growth-interval must be >= 1".into());
            }
            cfg.growth_interval = gi;
        }
        Ok(cfg)
    }

    pub fn initial_state(&self) -> GradScalerState {
        GradScalerState {
            scale: if self.enabled { self.init_scale } else { 1.0 },
            growth_tracker: 0,
            overflow_steps: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GradScalerState {
    pub scale: f32,
    pub growth_tracker: usize,
    pub overflow_steps: usize,
}

#[derive(Clone, Debug)]
pub struct StepStats {
    pub loss: f32,
    pub pre_clip_grad_norm: f32,
    pub clip_scale: f32,
    pub lr: f64,
    pub optimizer_step: usize,
    pub loss_scale: f32,
    pub skipped_overflow: bool,
}

/// Stock Burn `AdamW` driver with:
/// - True global L2 gradient norm clipping across all trainable parameters on GPU.
/// - Optional dynamic/fixed FP16 loss scaling (`GradScaler`) with overflow skip preserving
///   master FP32 weights and AdamW moments bit-identically.
/// - Explicit decoupled weight-decay exclusions (2D weights decayed; 1D norms/biases excluded).
/// - Single 8-byte `[loss, total_sq_norm]` GPU->host diagnostic readback per step.
/// - Explicit-device state residency & bit-exact checkpoint serialization (never calls `Device::default()`).
pub struct GlobalClipAdamW {
    pub config: OptimConfig,
    pub step: usize,
    pub scaler_config: GradScalerConfig,
    pub scaler_state: GradScalerState,
    adamw_decay: AdamW,
    adamw_no_decay: AdamW,
    states: BTreeMap<String, ParamAdamState>,
}

impl GlobalClipAdamW {
    pub fn new(config: &OptimConfig) -> Self {
        Self::new_with_scaler(config, GradScalerConfig::disabled())
    }

    pub fn new_with_scaler(config: &OptimConfig, scaler_config: GradScalerConfig) -> Self {
        let adamw_decay = AdamWConfig::new()
            .with_beta_1(config.beta1)
            .with_beta_2(config.beta2)
            .with_epsilon(config.epsilon)
            .with_weight_decay(config.weight_decay)
            .build();
        let adamw_no_decay = AdamWConfig::new()
            .with_beta_1(config.beta1)
            .with_beta_2(config.beta2)
            .with_epsilon(config.epsilon)
            .with_weight_decay(0.0)
            .build();
        let scaler_state = scaler_config.initial_state();
        Self {
            config: config.clone(),
            step: 0,
            scaler_config,
            scaler_state,
            adamw_decay,
            adamw_no_decay,
            states: BTreeMap::new(),
        }
    }

    pub fn current_loss_scale(&self) -> f32 {
        if self.scaler_config.enabled {
            self.scaler_state.scale
        } else {
            1.0
        }
    }

    /// Scale `loss` before calling `.backward()`. No-op when `GradScaler` is disabled or scale == 1.0.
    pub fn scale_loss(&self, loss: Tensor<1>) -> Tensor<1> {
        self.scale_loss_for_accum(loss, 1)
    }

    /// Scale `loss` by `loss_scale / grad_accum_steps` before `.backward()` so accumulated
    /// microbatch gradients match the mean gradient scaled by `loss_scale`.
    pub fn scale_loss_for_accum(&self, loss: Tensor<1>, grad_accum_steps: usize) -> Tensor<1> {
        assert!(grad_accum_steps >= 1, "grad_accum_steps must be >= 1");
        let scale = self.current_loss_scale() / (grad_accum_steps as f32);
        if scale != 1.0 {
            loss.mul_scalar(scale)
        } else {
            loss
        }
    }

    fn apply_adamw_update(
        &mut self,
        model: &mut CausalLm,
        extracted: Vec<(String, ExtractedGrad)>,
        effective_grad_scale: f32,
        lr: f64,
        force_mul_scalar: bool,
    ) {
        if optim_accel_mode() == MetalOpMode::Metal {
            let n = extracted.len();
            let next_t = self.step + 1;
            let first_step = self.step == 0 && self.states.is_empty();
            let w_dev = model.tok_emb.weight.val().device();
            let dummy_1d = Tensor::<1>::zeros([1], &w_dev);
            let dummy_2d = Tensor::<2>::zeros([1, 1], &w_dev);

            let mut meta = Vec::with_capacity(n);
            let mut ws: Vec<FloatTensor<Dispatch>> = Vec::with_capacity(n);
            let mut gs: Vec<FloatTensor<Dispatch>> = Vec::with_capacity(n);
            let mut m1s: Vec<FloatTensor<Dispatch>> = if first_step {
                Vec::new()
            } else {
                Vec::with_capacity(n)
            };
            let mut m2s: Vec<FloatTensor<Dispatch>> = if first_step {
                Vec::new()
            } else {
                Vec::with_capacity(n)
            };
            let mut wd_factors = Vec::with_capacity(n);

            let mut grad_iter = extracted.into_iter();
            let states = &mut self.states;
            let wd_cfg = self.config.weight_decay as f64;

            model.map_named_params_mut(|name, param| {
                let (g_name, g_enum) = grad_iter
                    .next()
                    .expect("gradient count mismatch during Metal AdamW update");
                debug_assert_eq!(name, g_name);
                match (param, g_enum) {
                    (ParamTensorMut::D1(p), ExtractedGrad::D1(g)) => {
                        let id = p.id;
                        let w_inner = p.val().inner();
                        // Release Param's reference to `w` so `w_inner` is uniquely owned
                        // (`TensorStatus::ReadWrite` in burn-fusion -> true in-place update).
                        *p = Param::initialized(id, dummy_1d.clone());
                        ws.push(w_inner.into_dispatch());
                        gs.push(g.into_dispatch());
                        if !first_step {
                            let prev = states
                                .remove(&name)
                                .unwrap_or_else(|| panic!("missing AdamW state for {name}"));
                            match prev {
                                ParamAdamState::D1(st) => {
                                    m1s.push(st.momentum.moment_1.into_dispatch());
                                    m2s.push(st.momentum.moment_2.into_dispatch());
                                }
                                ParamAdamState::D2(_) => {
                                    panic!("rank mismatch in AdamW state for {name}")
                                }
                            }
                        }
                        let wd = if param_uses_weight_decay(&name, 1) {
                            wd_cfg
                        } else {
                            0.0
                        };
                        wd_factors.push((1.0_f64 - lr * wd) as f32);
                        meta.push((name, 1usize, id));
                    }
                    (ParamTensorMut::D2(p), ExtractedGrad::D2(g)) => {
                        let id = p.id;
                        let w_inner = p.val().inner();
                        *p = Param::initialized(id, dummy_2d.clone());
                        ws.push(w_inner.into_dispatch());
                        gs.push(g.into_dispatch());
                        if !first_step {
                            let prev = states
                                .remove(&name)
                                .unwrap_or_else(|| panic!("missing AdamW state for {name}"));
                            match prev {
                                ParamAdamState::D2(st) => {
                                    m1s.push(st.momentum.moment_1.into_dispatch());
                                    m2s.push(st.momentum.moment_2.into_dispatch());
                                }
                                ParamAdamState::D1(_) => {
                                    panic!("rank mismatch in AdamW state for {name}")
                                }
                            }
                        }
                        let wd = if param_uses_weight_decay(&name, 2) {
                            wd_cfg
                        } else {
                            0.0
                        };
                        wd_factors.push((1.0_f64 - lr * wd) as f32);
                        meta.push((name, 2usize, id));
                    }
                    _ => unreachable!("parameter rank mismatch"),
                }
            });
            assert!(grad_iter.next().is_none(), "leftover gradients after step");

            let t_i32 = next_t as i32;
            let inv_bc1 = (1.0_f64 / (1.0_f64 - (self.config.beta1 as f64).powi(t_i32))) as f32;
            let inv_bc2 = (1.0_f64 / (1.0_f64 - (self.config.beta2 as f64).powi(t_i32))) as f32;
            let mut outs = Dispatch::bellows_adamw_multi(
                ws,
                gs,
                m1s,
                m2s,
                wd_factors,
                first_step,
                lr as f32,
                self.config.beta1,
                self.config.beta2,
                inv_bc1,
                inv_bc2,
                self.config.epsilon,
                effective_grad_scale,
            );
            assert_eq!(
                outs.len(),
                n * 3,
                "bellows_adamw_multi output length mismatch"
            );
            let m2_outs = outs.split_off(n * 2);
            let m1_outs = outs.split_off(n);
            let w_outs = outs;

            let mut w_iter = w_outs.into_iter();
            let mut m1_iter = m1_outs.into_iter();
            let mut m2_iter = m2_outs.into_iter();
            let mut meta_iter = meta.into_iter();

            model.map_named_params_mut(|name, param| {
                let (m_name, rank, id) = meta_iter.next().expect("meta mismatch");
                debug_assert_eq!(name, m_name);
                let w_p = w_iter.next().expect("w_out mismatch");
                let m1_p = m1_iter.next().expect("m1_out mismatch");
                let m2_p = m2_iter.next().expect("m2_out mismatch");
                match (param, rank) {
                    (ParamTensorMut::D1(p), 1) => {
                        let w_new =
                            Tensor::from_inner(Tensor::<1>::from_dispatch(w_p)).require_grad();
                        *p = Param::initialized(id, w_new);
                        states.insert(
                            name,
                            ParamAdamState::D1(AdamWState::new(AdaptiveMomentumState {
                                time: next_t,
                                moment_1: Tensor::<1>::from_dispatch(m1_p),
                                moment_2: Tensor::<1>::from_dispatch(m2_p),
                                max_moment_2: None,
                            })),
                        );
                    }
                    (ParamTensorMut::D2(p), 2) => {
                        let w_new =
                            Tensor::from_inner(Tensor::<2>::from_dispatch(w_p)).require_grad();
                        *p = Param::initialized(id, w_new);
                        states.insert(
                            name,
                            ParamAdamState::D2(AdamWState::new(AdaptiveMomentumState {
                                time: next_t,
                                moment_1: Tensor::<2>::from_dispatch(m1_p),
                                moment_2: Tensor::<2>::from_dispatch(m2_p),
                                max_moment_2: None,
                            })),
                        );
                    }
                    _ => unreachable!("parameter rank mismatch during Metal AdamW restore"),
                }
            });
            return;
        }

        // Stock Burn per-parameter AdamW update on GPU.
        let mut grad_iter = extracted.into_iter();
        let decay_opt = &self.adamw_decay;
        let no_decay_opt = &self.adamw_no_decay;
        let states = &mut self.states;

        model.map_named_params_mut(|name, param| {
            let (g_name, g_enum) = grad_iter
                .next()
                .expect("gradient count mismatch during optimizer update");
            debug_assert_eq!(name, g_name);

            match (param, g_enum) {
                (ParamTensorMut::D1(p), ExtractedGrad::D1(mut g)) => {
                    if force_mul_scalar || effective_grad_scale != 1.0 {
                        g = g.mul_scalar(effective_grad_scale);
                    }
                    let opt = if param_uses_weight_decay(&name, 1) {
                        decay_opt
                    } else {
                        no_decay_opt
                    };
                    let prev = states.remove(&name).map(|s| match s {
                        ParamAdamState::D1(st) => st,
                        ParamAdamState::D2(_) => panic!("rank mismatch in AdamW state for {name}"),
                    });
                    let w_inner = p.val().inner();
                    let (w_new_inner, next_state) = opt.step(lr, w_inner, g, prev);
                    if let Some(st) = next_state {
                        states.insert(name, ParamAdamState::D1(st));
                    }
                    let id = p.id;
                    let w_new = Tensor::from_inner(w_new_inner).require_grad();
                    *p = Param::initialized(id, w_new);
                }
                (ParamTensorMut::D2(p), ExtractedGrad::D2(mut g)) => {
                    if force_mul_scalar || effective_grad_scale != 1.0 {
                        g = g.mul_scalar(effective_grad_scale);
                    }
                    let opt = if param_uses_weight_decay(&name, 2) {
                        decay_opt
                    } else {
                        no_decay_opt
                    };
                    let prev = states.remove(&name).map(|s| match s {
                        ParamAdamState::D2(st) => st,
                        ParamAdamState::D1(_) => panic!("rank mismatch in AdamW state for {name}"),
                    });
                    let w_inner = p.val().inner();
                    let (w_new_inner, next_state) = opt.step(lr, w_inner, g, prev);
                    if let Some(st) = next_state {
                        states.insert(name, ParamAdamState::D2(st));
                    }
                    let id = p.id;
                    let w_new = Tensor::from_inner(w_new_inner).require_grad();
                    *p = Param::initialized(id, w_new);
                }
                _ => unreachable!("parameter rank mismatch"),
            }
        });
        assert!(grad_iter.next().is_none(), "leftover gradients after step");
    }

    pub fn restore_scaler(
        &mut self,
        cfg: Option<GradScalerConfig>,
        state: Option<GradScalerState>,
    ) {
        if let Some(c) = cfg {
            self.scaler_config = c;
        }
        if let Some(s) = state {
            self.scaler_state = s;
        } else {
            self.scaler_state = self.scaler_config.initial_state();
        }
    }

    fn record_overflow_skip(&mut self) {
        self.scaler_state.overflow_steps += 1;
        self.scaler_state.growth_tracker = 0;
        if self.scaler_config.dynamic {
            self.scaler_state.scale = (self.scaler_state.scale * self.scaler_config.backoff_factor)
                .max(self.scaler_config.min_scale);
        }
    }

    fn record_clean_step(&mut self) {
        self.step += 1;
        if self.scaler_config.enabled && self.scaler_config.dynamic {
            self.scaler_state.growth_tracker += 1;
            if self.scaler_state.growth_tracker >= self.scaler_config.growth_interval {
                self.scaler_state.growth_tracker = 0;
                self.scaler_state.scale = (self.scaler_state.scale
                    * self.scaler_config.growth_factor)
                    .min(self.scaler_config.max_scale);
            }
        }
    }

    /// Run one full optimization step:
    /// 1. Compute global squared gradient L2 norm on GPU across all trainable parameters.
    /// 2. Read back combined 2-element `[loss, total_sq_norm]` (8 bytes) once to host.
    /// 3. Verify finiteness and compute global clip multiplier `min(1.0, max_norm / grad_norm)`.
    /// 4. Scale gradients on GPU and apply `AdamW` update per parameter on GPU.
    pub fn step_with_loss(
        &mut self,
        model: &mut CausalLm,
        loss: Tensor<1>,
        grads: &Gradients,
    ) -> Result<StepStats, String> {
        let extracted = extract_grads_borrowing(model, grads);
        self.step_with_extracted_grads(model, loss, extracted, None, false, None)
    }

    /// Mathematically equivalent to `step_with_loss`, but consumes `grads` via `grad_remove`
    /// in deterministic named-parameter order (preventing `HashMap::drop` inside `Gradients`
    /// from emitting randomized-shape `OperationIr::Drop` sequences into `burn-fusion`'s stream)
    /// and optionally issues a non-blocking `device.flush()` after AdamW to close the step's
    /// fusion segment without blocking the GPU.
    pub fn step_with_loss_consuming(
        &mut self,
        model: &mut CausalLm,
        loss: Tensor<1>,
        grads: Gradients,
        device: &Device,
        flush_after_step: bool,
    ) -> Result<StepStats, String> {
        let extracted = extract_grads_consuming(model, grads);
        self.step_with_extracted_grads(model, loss, extracted, Some(device), flush_after_step, None)
    }

    /// Execute one optimization step from pre-extracted (single or microbatch-accumulated)
    /// gradients with an optional per-step learning-rate override.
    pub fn step_with_extracted_grads(
        &mut self,
        model: &mut CausalLm,
        loss: Tensor<1>,
        extracted: Vec<(String, ExtractedGrad)>,
        device: Option<&Device>,
        flush_after_step: bool,
        lr_override: Option<f64>,
    ) -> Result<StepStats, String> {
        let used_scale = self.current_loss_scale();
        let inv_scale = 1.0_f32 / used_scale;
        let has_loss_scale = self.scaler_config.enabled && used_scale != 1.0;
        let lr = lr_override.unwrap_or(self.config.lr);

        let sq_norm_tensor = compute_global_sq_norm_tensor(&extracted, has_loss_scale, inv_scale);
        let diag = Tensor::<1>::cat(vec![loss.inner(), sq_norm_tensor], 0)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read [loss, sq_norm]: {e:?}"))?;
        let loss_val = diag[0];
        let sq_norm_val = diag[1];
        if !loss_val.is_finite() {
            return Err(format!("non-finite loss detected: {loss_val}"));
        }
        let grad_overflow =
            !sq_norm_val.is_finite() || sq_norm_val < 0.0 || !sq_norm_val.sqrt().is_finite();
        if grad_overflow {
            if self.scaler_config.enabled {
                drop(extracted);
                if flush_after_step && let Some(dev) = device {
                    dev.flush()
                        .map_err(|e| format!("post-overflow flush failed: {e:?}"))?;
                }
                self.record_overflow_skip();
                return Ok(StepStats {
                    loss: loss_val,
                    pre_clip_grad_norm: f32::INFINITY,
                    clip_scale: 0.0,
                    lr,
                    optimizer_step: self.step,
                    loss_scale: used_scale,
                    skipped_overflow: true,
                });
            }
            return Err(format!(
                "invalid squared gradient norm detected: {sq_norm_val}"
            ));
        }

        let pre_clip_grad_norm = sq_norm_val.sqrt();
        let max_norm = self.config.grad_clip_norm;
        let clip_scale = if max_norm > 0.0 && pre_clip_grad_norm > max_norm {
            max_norm / pre_clip_grad_norm
        } else {
            1.0_f32
        };
        let effective_grad_scale = inv_scale * clip_scale;

        self.apply_adamw_update(
            model,
            extracted,
            effective_grad_scale,
            lr,
            cfg!(feature = "fusion"),
        );

        if flush_after_step && let Some(dev) = device {
            dev.flush()
                .map_err(|e| format!("post-step device flush failed: {e:?}"))?;
        }

        self.record_clean_step();
        Ok(StepStats {
            loss: loss_val,
            pre_clip_grad_norm,
            clip_scale,
            lr,
            optimizer_step: self.step,
            loss_scale: used_scale,
            skipped_overflow: false,
        })
    }

    /// Mathematically equivalent to `step_with_loss`, inserting explicit device sync boundaries
    /// to measure per-phase GPU wall time.
    ///
    /// When `fusion` or Metal optimizer is enabled, `mul_scalar(clip_scale)` is fused directly
    /// into the `AdamW` update (`clip_scale_ms = 0.0`, `clip_fused_into_adamw = true`).
    /// When neither is enabled, `clip_scale_ms` is measured separately whenever `clip_scale < 1.0`.
    pub fn step_with_loss_phased(
        &mut self,
        model: &mut CausalLm,
        loss: Tensor<1>,
        grads: &Gradients,
        device: &Device,
    ) -> Result<(StepStats, PhasedOptimTiming), String> {
        let extracted = extract_grads_borrowing(model, grads);
        self.step_with_extracted_grads_phased(model, loss, extracted, device, false, None)
    }

    /// Consuming/configurable variant of `step_with_loss_phased` that honors `consume_grads`
    /// (`grad_remove` in deterministic parameter order) and `flush_after_step`.
    pub fn step_with_loss_phased_opts(
        &mut self,
        model: &mut CausalLm,
        loss: Tensor<1>,
        grads: Gradients,
        device: &Device,
        consume_grads: bool,
        flush_after_step: bool,
    ) -> Result<(StepStats, PhasedOptimTiming), String> {
        let extracted = if consume_grads {
            extract_grads_consuming(model, grads)
        } else {
            let ex = extract_grads_borrowing(model, &grads);
            drop(grads);
            ex
        };
        self.step_with_extracted_grads_phased(
            model,
            loss,
            extracted,
            device,
            flush_after_step,
            None,
        )
    }

    /// Phase-synced optimizer step operating on pre-extracted (or microbatch-accumulated) gradients.
    pub fn step_with_extracted_grads_phased(
        &mut self,
        model: &mut CausalLm,
        loss: Tensor<1>,
        extracted: Vec<(String, ExtractedGrad)>,
        device: &Device,
        flush_after_step: bool,
        lr_override: Option<f64>,
    ) -> Result<(StepStats, PhasedOptimTiming), String> {
        let norm_t0 = Instant::now();
        let used_scale = self.current_loss_scale();
        let inv_scale = 1.0_f32 / used_scale;
        let has_loss_scale = self.scaler_config.enabled && used_scale != 1.0;
        let lr = lr_override.unwrap_or(self.config.lr);

        let sq_norm_tensor = compute_global_sq_norm_tensor(&extracted, has_loss_scale, inv_scale);
        let diag = Tensor::<1>::cat(vec![loss.inner(), sq_norm_tensor], 0)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read [loss, sq_norm]: {e:?}"))?;
        let loss_val = diag[0];
        let sq_norm_val = diag[1];
        if !loss_val.is_finite() {
            return Err(format!("non-finite loss detected: {loss_val}"));
        }
        let global_norm_ms = norm_t0.elapsed().as_secs_f64() * 1000.0;
        let clip_fused_into_adamw =
            cfg!(feature = "fusion") || optim_accel_mode() == MetalOpMode::Metal;

        let grad_overflow =
            !sq_norm_val.is_finite() || sq_norm_val < 0.0 || !sq_norm_val.sqrt().is_finite();
        if grad_overflow {
            if self.scaler_config.enabled {
                drop(extracted);
                if flush_after_step {
                    device
                        .flush()
                        .map_err(|e| format!("post-overflow flush failed: {e:?}"))?;
                }
                device
                    .sync()
                    .map_err(|e| format!("post-overflow sync failed: {e:?}"))?;
                self.record_overflow_skip();
                return Ok((
                    StepStats {
                        loss: loss_val,
                        pre_clip_grad_norm: f32::INFINITY,
                        clip_scale: 0.0,
                        lr,
                        optimizer_step: self.step,
                        loss_scale: used_scale,
                        skipped_overflow: true,
                    },
                    PhasedOptimTiming {
                        global_norm_ms,
                        clip_scale_ms: 0.0,
                        global_norm_clip_ms: global_norm_ms,
                        adamw_ms: 0.0,
                        clip_fused_into_adamw,
                    },
                ));
            }
            return Err(format!(
                "invalid squared gradient norm detected: {sq_norm_val}"
            ));
        }

        let pre_clip_grad_norm = sq_norm_val.sqrt();
        let max_norm = self.config.grad_clip_norm;
        let clip_scale = if max_norm > 0.0 && pre_clip_grad_norm > max_norm {
            max_norm / pre_clip_grad_norm
        } else {
            1.0_f32
        };
        let effective_grad_scale = inv_scale * clip_scale;

        let (extracted, clip_scale_ms, adamw_grad_scale) =
            if !clip_fused_into_adamw && effective_grad_scale != 1.0 {
                let clip_t0 = Instant::now();
                let scaled: Vec<(String, ExtractedGrad)> = extracted
                    .into_iter()
                    .map(|(name, g)| match g {
                        ExtractedGrad::D1(t) => {
                            (name, ExtractedGrad::D1(t.mul_scalar(effective_grad_scale)))
                        }
                        ExtractedGrad::D2(t) => {
                            (name, ExtractedGrad::D2(t.mul_scalar(effective_grad_scale)))
                        }
                    })
                    .collect();
                device
                    .sync()
                    .map_err(|e| format!("post-clip sync failed: {e:?}"))?;
                (scaled, clip_t0.elapsed().as_secs_f64() * 1000.0, 1.0_f32)
            } else {
                (extracted, 0.0, effective_grad_scale)
            };
        let global_norm_clip_ms = global_norm_ms + clip_scale_ms;

        crate::metal_trace::set_trace_phase(crate::metal_trace::TracePhase::AdamW);
        let adamw_t0 = Instant::now();
        self.apply_adamw_update(
            model,
            extracted,
            adamw_grad_scale,
            lr,
            clip_fused_into_adamw,
        );
        if flush_after_step {
            device
                .flush()
                .map_err(|e| format!("post-adamw flush failed: {e:?}"))?;
        }
        device
            .sync()
            .map_err(|e| format!("post-adamw sync failed: {e:?}"))?;
        if crate::metal_linear::skip_empty_submits() {
            crate::metal_linear::wait_all_wgpu_metal_last_cbs()?;
        }
        let adamw_ms = adamw_t0.elapsed().as_secs_f64() * 1000.0;

        self.record_clean_step();
        Ok((
            StepStats {
                loss: loss_val,
                pre_clip_grad_norm,
                clip_scale,
                lr,
                optimizer_step: self.step,
                loss_scale: used_scale,
                skipped_overflow: false,
            },
            PhasedOptimTiming {
                global_norm_ms,
                clip_scale_ms,
                global_norm_clip_ms,
                adamw_ms,
                clip_fused_into_adamw,
            },
        ))
    }

    pub fn num_state_entries(&self) -> usize {
        self.states.len()
    }

    /// Audit that every optimizer moment tensor (`moment_1`, `moment_2`) resides on `expected_device`
    /// and has dtype FP32.
    pub fn audit_device_placement(&self, expected_device: &Device) {
        let expected_inner = expected_device.clone().without_autodiff();
        for (name, st) in &self.states {
            match st {
                ParamAdamState::D1(s) => {
                    assert_eq!(
                        s.momentum.moment_1.device(),
                        expected_inner,
                        "AdamW m1 for {name} on wrong device"
                    );
                    assert_eq!(
                        s.momentum.moment_2.device(),
                        expected_inner,
                        "AdamW m2 for {name} on wrong device"
                    );
                    assert_eq!(s.momentum.moment_1.dtype(), burn::tensor::DType::F32);
                    assert_eq!(s.momentum.moment_2.dtype(), burn::tensor::DType::F32);
                }
                ParamAdamState::D2(s) => {
                    assert_eq!(
                        s.momentum.moment_1.device(),
                        expected_inner,
                        "AdamW m1 for {name} on wrong device"
                    );
                    assert_eq!(
                        s.momentum.moment_2.device(),
                        expected_inner,
                        "AdamW m2 for {name} on wrong device"
                    );
                    assert_eq!(s.momentum.moment_1.dtype(), burn::tensor::DType::F32);
                    assert_eq!(s.momentum.moment_2.dtype(), burn::tensor::DType::F32);
                }
            }
        }
    }

    pub fn export_host_states(&self) -> BTreeMap<String, HostAdamState> {
        let mut out = BTreeMap::new();
        for (name, st) in &self.states {
            let hs = match st {
                ParamAdamState::D1(s) => HostAdamState {
                    time: s.momentum.time,
                    moment_1: HostTensor::from_tensor_1d(&s.momentum.moment_1),
                    moment_2: HostTensor::from_tensor_1d(&s.momentum.moment_2),
                },
                ParamAdamState::D2(s) => HostAdamState {
                    time: s.momentum.time,
                    moment_1: HostTensor::from_tensor_2d(&s.momentum.moment_1),
                    moment_2: HostTensor::from_tensor_2d(&s.momentum.moment_2),
                },
            };
            out.insert(name.clone(), hs);
        }
        out
    }

    /// Restore optimizer states directly onto `device.without_autodiff()` (never touching `Device::default()`).
    /// Validates 1-to-1 parameter key parity, shape equality, and step counter consistency.
    pub fn load_host_states(
        &mut self,
        step: usize,
        host_states: &BTreeMap<String, HostAdamState>,
        expected_weights: &BTreeMap<String, HostTensor>,
        device: &Device,
    ) -> Result<(), String> {
        if step > 0 {
            if host_states.len() != expected_weights.len() {
                return Err(format!(
                    "optimizer state count ({}) does not match model parameter count ({})",
                    host_states.len(),
                    expected_weights.len()
                ));
            }
            for (name, w) in expected_weights {
                let Some(hs) = host_states.get(name) else {
                    return Err(format!(
                        "missing AdamW optimizer state for parameter {name}"
                    ));
                };
                if hs.time != step {
                    return Err(format!(
                        "AdamW time mismatch for {name}: state.time={} != optimizer_step={step}",
                        hs.time
                    ));
                }
                if hs.moment_1.shape != w.shape || hs.moment_2.shape != w.shape {
                    return Err(format!(
                        "AdamW moment shape mismatch for {name}: m1={:?}, m2={:?}, weight={:?}",
                        hs.moment_1.shape, hs.moment_2.shape, w.shape
                    ));
                }
            }
        }

        let inner_device = device.clone().without_autodiff();
        let mut map = BTreeMap::new();
        for (name, hs) in host_states {
            if hs.moment_1.shape != hs.moment_2.shape {
                return Err(format!(
                    "mismatched m1/m2 shapes for {name}: {:?} vs {:?}",
                    hs.moment_1.shape, hs.moment_2.shape
                ));
            }
            let st = match hs.moment_1.shape.len() {
                1 => ParamAdamState::D1(AdamWState::new(AdaptiveMomentumState {
                    time: hs.time,
                    moment_1: hs.moment_1.to_tensor_1d(&inner_device),
                    moment_2: hs.moment_2.to_tensor_1d(&inner_device),
                    max_moment_2: None,
                })),
                2 => ParamAdamState::D2(AdamWState::new(AdaptiveMomentumState {
                    time: hs.time,
                    moment_1: hs.moment_1.to_tensor_2d(&inner_device),
                    moment_2: hs.moment_2.to_tensor_2d(&inner_device),
                    max_moment_2: None,
                })),
                r => return Err(format!("unsupported AdamW state rank {r} for {name}")),
            };
            map.insert(name.clone(), st);
        }
        self.step = step;
        self.states = map;
        Ok(())
    }
}
