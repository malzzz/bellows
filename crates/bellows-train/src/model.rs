use std::cell::OnceCell;
use std::collections::BTreeMap;

use burn::module::{Module, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use burn::tensor::activation::softmax;
use burn::tensor::{Bool, DType, Device, Gradients, Int, Tensor, TensorData};

use crate::config::ModelConfig;
use crate::metal_linear::{
    MetalOpMode, PrecisionMode, amp_linear_forward, amp_qkv_causal_attn_forward, attn_accel_mode,
    bellows_causal_attn_tensor, embedding_forward, gelu_forward, layernorm_forward, linear_forward,
    precision_mode,
};
use crate::rng::SeededRng;

/// Precomputed device-resident causal mask (lazily materialized on first use) and position IDs
/// so training and eval steps never re-upload static index/mask buffers from host and long-context
/// fused Metal attention runs pay zero VRAM/CPU cost for an unused `[1, 1, T, T]` mask.
pub struct CausalRuntimeCache {
    pub device: Device,
    pub max_seq_len: usize,
    /// Shape `[1, 1, max_seq_len, max_seq_len]`: `true` where `j > i` (strictly upper triangular).
    causal_mask: OnceCell<Tensor<4, Bool>>,
    /// Shape `[1, max_seq_len]`: `[0, 1, ..., max_seq_len - 1]`.
    pub pos_ids: Tensor<2, Int>,
}

impl CausalRuntimeCache {
    pub fn new(max_seq_len: usize, device: &Device) -> Self {
        let pos_vals: Vec<i32> = (0..max_seq_len as i32).collect();
        let pos_ids =
            Tensor::<2, Int>::from_data(TensorData::new(pos_vals, [1, max_seq_len]), device);
        Self {
            device: device.clone(),
            max_seq_len,
            causal_mask: OnceCell::new(),
            pos_ids,
        }
    }

    pub fn mask_for(&self, seq_len: usize) -> Tensor<4, Bool> {
        assert!(
            seq_len <= self.max_seq_len,
            "seq_len ({seq_len}) exceeds max_seq_len ({})",
            self.max_seq_len
        );
        let full = self.causal_mask.get_or_init(|| {
            let mut mask_vals = Vec::with_capacity(self.max_seq_len * self.max_seq_len);
            for i in 0..self.max_seq_len {
                for j in 0..self.max_seq_len {
                    // Lower-triangular INCLUDING the diagonal (j <= i) is allowed (false).
                    // Strictly upper-triangular (j > i) is masked out (true).
                    mask_vals.push(j > i);
                }
            }
            Tensor::<4, Bool>::from_data(
                TensorData::new(mask_vals, [1, 1, self.max_seq_len, self.max_seq_len]),
                &self.device,
            )
        });
        if seq_len == self.max_seq_len {
            full.clone()
        } else {
            full.clone().slice([0..1, 0..1, 0..seq_len, 0..seq_len])
        }
    }

    pub fn pos_ids_for(&self, seq_len: usize) -> Tensor<2, Int> {
        assert!(
            seq_len <= self.max_seq_len,
            "seq_len ({seq_len}) exceeds max_seq_len ({})",
            self.max_seq_len
        );
        if seq_len == self.max_seq_len {
            self.pos_ids.clone()
        } else {
            self.pos_ids.clone().slice([0..1, 0..seq_len])
        }
    }
}

#[derive(Module, Debug)]
pub struct CausalSelfAttention {
    pub w_q: Linear,
    pub w_k: Linear,
    pub w_v: Linear,
    pub w_o: Linear,
    #[module(skip)]
    pub n_heads: usize,
    #[module(skip)]
    pub d_head: usize,
}

impl CausalSelfAttention {
    pub fn uses_fused_causal_attn(&self) -> bool {
        matches!(self.d_head, 16 | 32 | 64)
            && (precision_mode() == PrecisionMode::AmpFp16
                || attn_accel_mode() == MetalOpMode::Metal)
    }

    pub fn forward(&self, x: Tensor<3>, causal_mask: Option<Tensor<4, Bool>>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let h = self.n_heads;
        let dh = self.d_head;
        debug_assert_eq!(d, h * dh);

        if precision_mode() == PrecisionMode::AmpFp16 {
            if matches!(dh, 16 | 32 | 64) {
                let x_f16 = if x.dtype() == DType::F16 {
                    x
                } else {
                    x.cast(DType::F16)
                };
                let ctx = amp_qkv_causal_attn_forward(&self.w_q, &self.w_k, &self.w_v, x_f16, h);
                return amp_linear_forward(&self.w_o, ctx, false);
            }
            // Fallback for unusual head dims under AMP: run AMP QKV -> FP32 softmax (protecting
            // -1e9 causal mask semantics) -> AMP output projection back to FP32 residual stream.
            let q_lin = amp_linear_forward(&self.w_q, x.clone(), false);
            let k_lin = amp_linear_forward(&self.w_k, x.clone(), false);
            let v_lin = amp_linear_forward(&self.w_v, x, false);
            let q = q_lin.reshape([b, t, h, dh]).swap_dims(1, 2);
            let k = k_lin.reshape([b, t, h, dh]).swap_dims(1, 2);
            let v = v_lin.reshape([b, t, h, dh]).swap_dims(1, 2);
            let scale = 1.0_f32 / (dh as f32).sqrt();
            let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale);
            let mask = causal_mask
                .expect("causal_mask required for stock attention fallback")
                .expand([b, h, t, t]);
            let masked_scores = scores.mask_fill(mask, -1.0e9_f32);
            let attn = softmax(masked_scores, 3);
            let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
            return amp_linear_forward(&self.w_o, ctx, false);
        }

        let q_lin = linear_forward(&self.w_q, x.clone());
        let k_lin = linear_forward(&self.w_k, x.clone());
        let v_lin = linear_forward(&self.w_v, x);

        if attn_accel_mode() == MetalOpMode::Metal && matches!(dh, 16 | 32 | 64) {
            let ctx = bellows_causal_attn_tensor(q_lin, k_lin, v_lin, h);
            return linear_forward(&self.w_o, ctx);
        }

        let q = q_lin.reshape([b, t, h, dh]).swap_dims(1, 2);
        let k = k_lin.reshape([b, t, h, dh]).swap_dims(1, 2);
        let v = v_lin.reshape([b, t, h, dh]).swap_dims(1, 2);

        let scale = 1.0_f32 / (dh as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale);

        // Expand [1, 1, T, T] mask explicitly across all batches and heads.
        let mask = causal_mask
            .expect("causal_mask required for stock attention")
            .expand([b, h, t, t]);
        // Use a large finite negative value (-1e9) rather than -inf so softmax and its backward
        // pass can never encounter 0 * (-inf) or (-inf) - (-inf). In FP32, exp(-1e9) == 0.0.
        let masked_scores = scores.mask_fill(mask, -1.0e9_f32);
        let attn = softmax(masked_scores, 3);

        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
        linear_forward(&self.w_o, ctx)
    }
}

#[derive(Module, Debug)]
pub struct Mlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl Mlp {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        if precision_mode() == PrecisionMode::AmpFp16 {
            let h = gelu_forward(amp_linear_forward(&self.fc1, x, true));
            return amp_linear_forward(&self.fc2, h, false);
        }
        let h = gelu_forward(linear_forward(&self.fc1, x));
        linear_forward(&self.fc2, h)
    }
}

#[derive(Module, Debug)]
pub struct TransformerBlock {
    pub ln1: LayerNorm,
    pub attn: CausalSelfAttention,
    pub ln2: LayerNorm,
    pub mlp: Mlp,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: Tensor<3>,
        causal_mask: Option<Tensor<4, Bool>>,
        ln_eps: f32,
    ) -> Tensor<3> {
        let is_amp = precision_mode() == PrecisionMode::AmpFp16;
        let ln1_out = layernorm_forward(&self.ln1, x.clone(), ln_eps, is_amp);
        let h = x + self.attn.forward(ln1_out, causal_mask);
        let ln2_out = layernorm_forward(&self.ln2, h.clone(), ln_eps, is_amp);
        h + self.mlp.forward(ln2_out)
    }
}

#[derive(Module, Debug)]
pub struct CausalLm {
    pub tok_emb: Embedding,
    pub pos_emb: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub ln_f: LayerNorm,
    pub lm_head: Linear,
    #[module(skip)]
    pub config: ModelConfig,
}

/// Host-side raw FP32 tensor snapshot used for deterministic init, checkpointing,
/// and exact Flex-vs-Vega serialized loading.
#[derive(Clone, Debug)]
pub struct HostTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl HostTensor {
    pub fn from_tensor_1d(t: &Tensor<1>) -> Self {
        let shape = t.dims().to_vec();
        let data = t
            .to_data()
            .try_to_vec::<f32>()
            .expect("expected f32 tensor");
        Self { shape, data }
    }

    pub fn from_tensor_2d(t: &Tensor<2>) -> Self {
        let shape = t.dims().to_vec();
        let data = t
            .to_data()
            .try_to_vec::<f32>()
            .expect("expected f32 tensor");
        Self { shape, data }
    }

    pub fn to_param_1d(&self, device: &Device) -> Param<Tensor<1>> {
        assert_eq!(
            self.shape.len(),
            1,
            "expected 1D shape, got {:?}",
            self.shape
        );
        let shape = [self.shape[0]];
        Param::from_data(TensorData::new(self.data.clone(), shape), device)
    }

    pub fn to_param_2d(&self, device: &Device) -> Param<Tensor<2>> {
        assert_eq!(
            self.shape.len(),
            2,
            "expected 2D shape, got {:?}",
            self.shape
        );
        let shape = [self.shape[0], self.shape[1]];
        Param::from_data(TensorData::new(self.data.clone(), shape), device)
    }

    pub fn to_tensor_1d(&self, device: &Device) -> Tensor<1> {
        assert_eq!(
            self.shape.len(),
            1,
            "expected 1D shape, got {:?}",
            self.shape
        );
        let shape = [self.shape[0]];
        Tensor::<1>::from_data(TensorData::new(self.data.clone(), shape), device)
    }

    pub fn to_tensor_2d(&self, device: &Device) -> Tensor<2> {
        assert_eq!(
            self.shape.len(),
            2,
            "expected 2D shape, got {:?}",
            self.shape
        );
        let shape = [self.shape[0], self.shape[1]];
        Tensor::<2>::from_data(TensorData::new(self.data.clone(), shape), device)
    }
}

/// Deterministic host-side GPT-2 initialization from `cfg.init_seed`:
/// - `tok_emb.weight`, `pos_emb.weight`, `w_q/k/v.weight`, `fc1.weight`, `lm_head.weight`: N(0, init_std^2)
/// - residual projections (`w_o.weight`, `fc2.weight`): N(0, (init_std / sqrt(2 * n_layers))^2)
/// - all Linear biases: 0.0
/// - all LayerNorm gamma: 1.0, beta: 0.0
pub fn generate_initial_weights(cfg: &ModelConfig) -> BTreeMap<String, HostTensor> {
    cfg.validate();
    let mut rng = SeededRng::from_seed(cfg.init_seed);
    let mut map = BTreeMap::new();
    let std = cfg.init_std;
    let res_std = cfg.residual_init_std();
    let d = cfg.d_model;
    let ff = cfg.d_ff;

    let insert_2d = |map: &mut BTreeMap<String, HostTensor>,
                     rng: &mut SeededRng,
                     name: String,
                     rows: usize,
                     cols: usize,
                     s: f32| {
        let data = rng.normal_vec(rows * cols, s);
        map.insert(
            name,
            HostTensor {
                shape: vec![rows, cols],
                data,
            },
        );
    };
    let insert_zeros_1d = |map: &mut BTreeMap<String, HostTensor>, name: String, len: usize| {
        map.insert(
            name,
            HostTensor {
                shape: vec![len],
                data: vec![0.0_f32; len],
            },
        );
    };
    let insert_ones_1d = |map: &mut BTreeMap<String, HostTensor>, name: String, len: usize| {
        map.insert(
            name,
            HostTensor {
                shape: vec![len],
                data: vec![1.0_f32; len],
            },
        );
    };

    insert_2d(
        &mut map,
        &mut rng,
        "tok_emb.weight".into(),
        cfg.vocab_size,
        d,
        std,
    );
    insert_2d(
        &mut map,
        &mut rng,
        "pos_emb.weight".into(),
        cfg.max_seq_len,
        d,
        std,
    );

    for layer in 0..cfg.n_layers {
        let p = format!("blocks.{layer}");
        insert_ones_1d(&mut map, format!("{p}.ln1.gamma"), d);
        insert_zeros_1d(&mut map, format!("{p}.ln1.beta"), d);

        insert_2d(
            &mut map,
            &mut rng,
            format!("{p}.attn.w_q.weight"),
            d,
            d,
            std,
        );
        if cfg.linear_bias {
            insert_zeros_1d(&mut map, format!("{p}.attn.w_q.bias"), d);
        }
        insert_2d(
            &mut map,
            &mut rng,
            format!("{p}.attn.w_k.weight"),
            d,
            d,
            std,
        );
        if cfg.linear_bias {
            insert_zeros_1d(&mut map, format!("{p}.attn.w_k.bias"), d);
        }
        insert_2d(
            &mut map,
            &mut rng,
            format!("{p}.attn.w_v.weight"),
            d,
            d,
            std,
        );
        if cfg.linear_bias {
            insert_zeros_1d(&mut map, format!("{p}.attn.w_v.bias"), d);
        }
        insert_2d(
            &mut map,
            &mut rng,
            format!("{p}.attn.w_o.weight"),
            d,
            d,
            res_std,
        );
        if cfg.linear_bias {
            insert_zeros_1d(&mut map, format!("{p}.attn.w_o.bias"), d);
        }

        insert_ones_1d(&mut map, format!("{p}.ln2.gamma"), d);
        insert_zeros_1d(&mut map, format!("{p}.ln2.beta"), d);

        insert_2d(
            &mut map,
            &mut rng,
            format!("{p}.mlp.fc1.weight"),
            d,
            ff,
            std,
        );
        if cfg.linear_bias {
            insert_zeros_1d(&mut map, format!("{p}.mlp.fc1.bias"), ff);
        }
        insert_2d(
            &mut map,
            &mut rng,
            format!("{p}.mlp.fc2.weight"),
            ff,
            d,
            res_std,
        );
        if cfg.linear_bias {
            insert_zeros_1d(&mut map, format!("{p}.mlp.fc2.bias"), d);
        }
    }

    insert_ones_1d(&mut map, "ln_f.gamma".into(), d);
    insert_zeros_1d(&mut map, "ln_f.beta".into(), d);
    insert_2d(
        &mut map,
        &mut rng,
        "lm_head.weight".into(),
        d,
        cfg.vocab_size,
        std,
    );
    if cfg.linear_bias {
        insert_zeros_1d(&mut map, "lm_head.bias".into(), cfg.vocab_size);
    }

    map
}

fn make_linear(
    weights: &BTreeMap<String, HostTensor>,
    prefix: &str,
    has_bias: bool,
    device: &Device,
) -> Linear {
    let w_key = format!("{prefix}.weight");
    let w = weights
        .get(&w_key)
        .unwrap_or_else(|| panic!("missing weight tensor {w_key}"))
        .to_param_2d(device);
    let bias = if has_bias {
        let b_key = format!("{prefix}.bias");
        Some(
            weights
                .get(&b_key)
                .unwrap_or_else(|| panic!("missing bias tensor {b_key}"))
                .to_param_1d(device),
        )
    } else {
        None
    };
    Linear { weight: w, bias }
}

fn make_layer_norm(
    weights: &BTreeMap<String, HostTensor>,
    prefix: &str,
    d_model: usize,
    eps: f64,
    device: &Device,
) -> LayerNorm {
    let mut ln = LayerNormConfig::new(d_model).with_epsilon(eps).init(device);
    let g_key = format!("{prefix}.gamma");
    let b_key = format!("{prefix}.beta");
    ln.gamma = weights
        .get(&g_key)
        .unwrap_or_else(|| panic!("missing tensor {g_key}"))
        .to_param_1d(device);
    ln.beta = Some(
        weights
            .get(&b_key)
            .unwrap_or_else(|| panic!("missing tensor {b_key}"))
            .to_param_1d(device),
    );
    ln
}

/// Rank-tagged mutable/immutable views for deterministic named traversal.
pub enum ParamTensorRef<'a> {
    D1(&'a Param<Tensor<1>>),
    D2(&'a Param<Tensor<2>>),
}

pub enum ParamTensorMut<'a> {
    D1(&'a mut Param<Tensor<1>>),
    D2(&'a mut Param<Tensor<2>>),
}

/// Whether a named parameter receives decoupled AdamW weight decay.
/// All 2D weight tensors (embeddings, Q/K/V/O, MLP fc1/fc2, untied lm_head) get weight decay;
/// all 1D parameters (LayerNorm gamma/beta and Linear biases) are excluded (weight_decay = 0.0).
pub fn param_uses_weight_decay(name: &str, rank: usize) -> bool {
    debug_assert!(rank == 1 || rank == 2);
    if rank == 2 {
        true
    } else {
        debug_assert!(
            name.ends_with(".bias") || name.ends_with(".gamma") || name.ends_with(".beta"),
            "unexpected 1D parameter name: {name}"
        );
        false
    }
}

impl CausalLm {
    pub fn init_seeded(cfg: &ModelConfig, device: &Device) -> Self {
        let weights = generate_initial_weights(cfg);
        Self::from_host_weights(cfg, &weights, device)
    }

    pub fn from_host_weights(
        cfg: &ModelConfig,
        weights: &BTreeMap<String, HostTensor>,
        device: &Device,
    ) -> Self {
        cfg.validate();
        let tok_emb = Embedding {
            weight: weights
                .get("tok_emb.weight")
                .expect("missing tok_emb.weight")
                .to_param_2d(device),
        };
        let pos_emb = Embedding {
            weight: weights
                .get("pos_emb.weight")
                .expect("missing pos_emb.weight")
                .to_param_2d(device),
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let p = format!("blocks.{layer}");
            let ln1 = make_layer_norm(
                weights,
                &format!("{p}.ln1"),
                cfg.d_model,
                cfg.ln_eps,
                device,
            );
            let attn = CausalSelfAttention {
                w_q: make_linear(weights, &format!("{p}.attn.w_q"), cfg.linear_bias, device),
                w_k: make_linear(weights, &format!("{p}.attn.w_k"), cfg.linear_bias, device),
                w_v: make_linear(weights, &format!("{p}.attn.w_v"), cfg.linear_bias, device),
                w_o: make_linear(weights, &format!("{p}.attn.w_o"), cfg.linear_bias, device),
                n_heads: cfg.n_heads,
                d_head: cfg.d_head(),
            };
            let ln2 = make_layer_norm(
                weights,
                &format!("{p}.ln2"),
                cfg.d_model,
                cfg.ln_eps,
                device,
            );
            let mlp = Mlp {
                fc1: make_linear(weights, &format!("{p}.mlp.fc1"), cfg.linear_bias, device),
                fc2: make_linear(weights, &format!("{p}.mlp.fc2"), cfg.linear_bias, device),
            };
            blocks.push(TransformerBlock {
                ln1,
                attn,
                ln2,
                mlp,
            });
        }

        let ln_f = make_layer_norm(weights, "ln_f", cfg.d_model, cfg.ln_eps, device);
        let lm_head = make_linear(weights, "lm_head", cfg.linear_bias, device);

        let model = Self {
            tok_emb,
            pos_emb,
            blocks,
            ln_f,
            lm_head,
            config: cfg.clone(),
        };

        // Sanity-check that our named traversal matches Burn's Module::num_params() exactly.
        let named_total = model.count_named_params();
        let burn_total = model.num_params();
        assert_eq!(
            named_total, burn_total,
            "named param count ({named_total}) != Burn Module::num_params() ({burn_total})"
        );
        model
    }

    pub fn forward(&self, input_ids: Tensor<2, Int>, cache: &CausalRuntimeCache) -> Tensor<3> {
        let [_b, t] = input_ids.dims();
        assert!(
            t <= self.config.max_seq_len,
            "sequence length {t} exceeds max_seq_len {}",
            self.config.max_seq_len
        );

        let tok_h = embedding_forward(&self.tok_emb, input_ids);
        let pos_h = self.pos_emb.forward(cache.pos_ids_for(t));
        let mut x = tok_h + pos_h;

        let ln_eps = self.config.ln_eps as f32;
        let need_mask = self
            .blocks
            .iter()
            .any(|blk| !blk.attn.uses_fused_causal_attn());
        let mask = need_mask.then(|| cache.mask_for(t));
        for block in &self.blocks {
            x = block.forward(x, mask.clone(), ln_eps);
        }

        // Keep final LayerNorm (ln_f), lm_head logits, and CrossEntropyLoss strictly in FP32
        // to protect log-softmax probabilities from FP16 logit quantization (lm_head is ~1%
        // of total linear FLOPs at V=256).
        let x = layernorm_forward(&self.ln_f, x, ln_eps, false);
        linear_forward(&self.lm_head, x)
    }

    /// Forward pass + stock Burn CrossEntropyLoss returning `(logits [B, T, V], mean_loss [1])`.
    pub fn forward_with_loss(
        &self,
        input_ids: Tensor<2, Int>,
        target_ids: Tensor<2, Int>,
        cache: &CausalRuntimeCache,
    ) -> (Tensor<3>, Tensor<1>) {
        let [b, t] = input_ids.dims();
        let logits = self.forward(input_ids, cache);
        let logits_flat = logits.clone().reshape([b * t, self.config.vocab_size]);
        let targets_flat = target_ids.reshape([b * t]);
        let ce = CrossEntropyLossConfig::new().init(&cache.device);
        let loss = ce.forward(logits_flat, targets_flat);
        (logits, loss)
    }

    /// Forward pass + stock Burn CrossEntropyLoss returning only `mean_loss [1]` without cloning
    /// or retaining the `[B, T, V]` logits tensor across the optimizer step.
    pub fn forward_loss_only(
        &self,
        input_ids: Tensor<2, Int>,
        target_ids: Tensor<2, Int>,
        cache: &CausalRuntimeCache,
    ) -> Tensor<1> {
        let [b, t] = input_ids.dims();
        let logits = self.forward(input_ids, cache);
        let logits_flat = logits.reshape([b * t, self.config.vocab_size]);
        let targets_flat = target_ids.reshape([b * t]);
        let ce = CrossEntropyLossConfig::new().init(&cache.device);
        ce.forward(logits_flat, targets_flat)
    }

    pub fn visit_named_params<F>(&self, mut f: F)
    where
        F: FnMut(String, ParamTensorRef<'_>),
    {
        f(
            "tok_emb.weight".into(),
            ParamTensorRef::D2(&self.tok_emb.weight),
        );
        f(
            "pos_emb.weight".into(),
            ParamTensorRef::D2(&self.pos_emb.weight),
        );

        for (i, blk) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            f(format!("{p}.ln1.gamma"), ParamTensorRef::D1(&blk.ln1.gamma));
            if let Some(beta) = &blk.ln1.beta {
                f(format!("{p}.ln1.beta"), ParamTensorRef::D1(beta));
            }
            visit_linear_ref(&format!("{p}.attn.w_q"), &blk.attn.w_q, &mut f);
            visit_linear_ref(&format!("{p}.attn.w_k"), &blk.attn.w_k, &mut f);
            visit_linear_ref(&format!("{p}.attn.w_v"), &blk.attn.w_v, &mut f);
            visit_linear_ref(&format!("{p}.attn.w_o"), &blk.attn.w_o, &mut f);
            f(format!("{p}.ln2.gamma"), ParamTensorRef::D1(&blk.ln2.gamma));
            if let Some(beta) = &blk.ln2.beta {
                f(format!("{p}.ln2.beta"), ParamTensorRef::D1(beta));
            }
            visit_linear_ref(&format!("{p}.mlp.fc1"), &blk.mlp.fc1, &mut f);
            visit_linear_ref(&format!("{p}.mlp.fc2"), &blk.mlp.fc2, &mut f);
        }

        f("ln_f.gamma".into(), ParamTensorRef::D1(&self.ln_f.gamma));
        if let Some(beta) = &self.ln_f.beta {
            f("ln_f.beta".into(), ParamTensorRef::D1(beta));
        }
        visit_linear_ref("lm_head", &self.lm_head, &mut f);
    }

    pub fn map_named_params_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(String, ParamTensorMut<'_>),
    {
        f(
            "tok_emb.weight".into(),
            ParamTensorMut::D2(&mut self.tok_emb.weight),
        );
        f(
            "pos_emb.weight".into(),
            ParamTensorMut::D2(&mut self.pos_emb.weight),
        );

        for (i, blk) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            f(
                format!("{p}.ln1.gamma"),
                ParamTensorMut::D1(&mut blk.ln1.gamma),
            );
            if let Some(beta) = &mut blk.ln1.beta {
                f(format!("{p}.ln1.beta"), ParamTensorMut::D1(beta));
            }
            visit_linear_mut(&format!("{p}.attn.w_q"), &mut blk.attn.w_q, &mut f);
            visit_linear_mut(&format!("{p}.attn.w_k"), &mut blk.attn.w_k, &mut f);
            visit_linear_mut(&format!("{p}.attn.w_v"), &mut blk.attn.w_v, &mut f);
            visit_linear_mut(&format!("{p}.attn.w_o"), &mut blk.attn.w_o, &mut f);
            f(
                format!("{p}.ln2.gamma"),
                ParamTensorMut::D1(&mut blk.ln2.gamma),
            );
            if let Some(beta) = &mut blk.ln2.beta {
                f(format!("{p}.ln2.beta"), ParamTensorMut::D1(beta));
            }
            visit_linear_mut(&format!("{p}.mlp.fc1"), &mut blk.mlp.fc1, &mut f);
            visit_linear_mut(&format!("{p}.mlp.fc2"), &mut blk.mlp.fc2, &mut f);
        }

        f(
            "ln_f.gamma".into(),
            ParamTensorMut::D1(&mut self.ln_f.gamma),
        );
        if let Some(beta) = &mut self.ln_f.beta {
            f("ln_f.beta".into(), ParamTensorMut::D1(beta));
        }
        visit_linear_mut("lm_head", &mut self.lm_head, &mut f);
    }

    pub fn count_named_params(&self) -> usize {
        let mut total = 0usize;
        self.visit_named_params(|_, p| match p {
            ParamTensorRef::D1(t) => total += t.shape().num_elements(),
            ParamTensorRef::D2(t) => total += t.shape().num_elements(),
        });
        total
    }

    /// Count trainable parameters broken down by decay vs no-decay groups.
    pub fn param_summary(&self) -> (usize, usize, usize) {
        let mut decay = 0usize;
        let mut no_decay = 0usize;
        self.visit_named_params(|name, p| match p {
            ParamTensorRef::D1(t) => {
                let n = t.shape().num_elements();
                if param_uses_weight_decay(&name, 1) {
                    decay += n;
                } else {
                    no_decay += n;
                }
            }
            ParamTensorRef::D2(t) => {
                let n = t.shape().num_elements();
                if param_uses_weight_decay(&name, 2) {
                    decay += n;
                } else {
                    no_decay += n;
                }
            }
        });
        (decay + no_decay, decay, no_decay)
    }

    /// Export all weights to host FP32 tensors.
    pub fn export_host_weights(&self) -> BTreeMap<String, HostTensor> {
        let mut out = BTreeMap::new();
        self.visit_named_params(|name, p| {
            let ht = match p {
                ParamTensorRef::D1(t) => HostTensor::from_tensor_1d(&t.val()),
                ParamTensorRef::D2(t) => HostTensor::from_tensor_2d(&t.val()),
            };
            out.insert(name, ht);
        });
        out
    }

    /// Extract all parameter gradients from `Gradients` as host FP32 tensors (for reference checks).
    pub fn export_host_grads(&self, grads: &Gradients) -> BTreeMap<String, HostTensor> {
        let mut out = BTreeMap::new();
        self.visit_named_params(|name, p| {
            let ht = match p {
                ParamTensorRef::D1(t) => {
                    let g = t
                        .grad(grads)
                        .unwrap_or_else(|| panic!("missing gradient for 1D param {name}"));
                    HostTensor::from_tensor_1d(&g)
                }
                ParamTensorRef::D2(t) => {
                    let g = t
                        .grad(grads)
                        .unwrap_or_else(|| panic!("missing gradient for 2D param {name}"));
                    HostTensor::from_tensor_2d(&g)
                }
            };
            out.insert(name, ht);
        });
        out
    }

    /// Verify every trainable parameter resides on `expected_device`, is FP32, and requires grad
    /// (when `expect_require_grad` is true).
    pub fn audit_device_placement(&self, expected_device: &Device, expect_require_grad: bool) {
        self.visit_named_params(|name, p| match p {
            ParamTensorRef::D1(t) => {
                let val = t.val();
                assert_eq!(
                    val.device(),
                    *expected_device,
                    "param {name} on wrong device: {:?} != {:?}",
                    val.device(),
                    expected_device
                );
                assert_eq!(
                    val.dtype(),
                    burn::tensor::DType::F32,
                    "param {name} expected F32, got {:?}",
                    val.dtype()
                );
                if expect_require_grad {
                    assert!(
                        val.is_require_grad(),
                        "param {name} is missing require_grad"
                    );
                }
            }
            ParamTensorRef::D2(t) => {
                let val = t.val();
                assert_eq!(
                    val.device(),
                    *expected_device,
                    "param {name} on wrong device: {:?} != {:?}",
                    val.device(),
                    expected_device
                );
                assert_eq!(
                    val.dtype(),
                    burn::tensor::DType::F32,
                    "param {name} expected F32, got {:?}",
                    val.dtype()
                );
                if expect_require_grad {
                    assert!(
                        val.is_require_grad(),
                        "param {name} is missing require_grad"
                    );
                }
            }
        });
    }
}

fn visit_linear_ref<F>(prefix: &str, linear: &Linear, f: &mut F)
where
    F: FnMut(String, ParamTensorRef<'_>),
{
    f(
        format!("{prefix}.weight"),
        ParamTensorRef::D2(&linear.weight),
    );
    if let Some(bias) = &linear.bias {
        f(format!("{prefix}.bias"), ParamTensorRef::D1(bias));
    }
}

fn visit_linear_mut<F>(prefix: &str, linear: &mut Linear, f: &mut F)
where
    F: FnMut(String, ParamTensorMut<'_>),
{
    f(
        format!("{prefix}.weight"),
        ParamTensorMut::D2(&mut linear.weight),
    );
    if let Some(bias) = &mut linear.bias {
        f(format!("{prefix}.bias"), ParamTensorMut::D1(bias));
    }
}
