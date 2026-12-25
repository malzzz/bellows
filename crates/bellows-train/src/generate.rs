use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::model::{CausalLm, CausalRuntimeCache};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GreedySample {
    pub label: String,
    pub step: usize,
    pub context_policy: String,
    pub max_seq_len: usize,
    pub prompt_text: String,
    pub prompt_len_bytes: usize,
    pub generated_len_bytes: usize,
    pub generated_bytes_hex: String,
    pub generated_ascii_escaped: String,
    pub full_text_lossy: String,
}

pub fn escape_bytes_ascii(bytes: &[u8]) -> String {
    let mut out = String::new();
    for &b in bytes {
        match b {
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "\\x{b:02x}");
            }
        }
    }
    out
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Fixed-prompt greedy generation with explicit sliding-window context policy:
/// at each step, feed the most recent `min(ctx.len(), max_seq_len)` bytes into the
/// non-autodiff (`valid()`) model, take logits at the final position `len - 1`,
/// select deterministic argmax (breaking ties toward lowest byte ID `0..=255`),
/// and append the selected byte.
pub fn generate_greedy(
    model: &CausalLm,
    eval_device: &Device,
    eval_cache: &CausalRuntimeCache,
    prompt: &str,
    new_bytes: usize,
    label: &str,
    step: usize,
) -> Result<GreedySample, String> {
    if prompt.is_empty() {
        return Err("prompt must be non-empty".to_string());
    }
    let valid_model = model.clone().valid();
    let max_seq_len = model.config.max_seq_len;
    let vocab_size = model.config.vocab_size;

    let prompt_bytes = prompt.as_bytes().to_vec();
    let mut ctx = prompt_bytes.clone();
    let mut generated = Vec::with_capacity(new_bytes);

    for _ in 0..new_bytes {
        let start = ctx.len().saturating_sub(max_seq_len);
        let window = &ctx[start..];
        let t = window.len();
        let ids: Vec<i32> = window.iter().map(|&b| b as i32).collect();
        let input = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, t]), eval_device);
        let logits = valid_model.forward(input, eval_cache);
        // Extract last position logits [1, 1, vocab_size] -> Vec<f32>
        let last_logits = logits
            .slice([0..1, (t - 1)..t, 0..vocab_size])
            .reshape([vocab_size])
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read f32 logits during generation: {e:?}"))?;

        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in last_logits.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!("non-finite logit during generation at byte {idx}"));
            }
            if val > best_val {
                best_val = val;
                best_id = idx;
            }
        }
        let next_byte = best_id as u8;
        ctx.push(next_byte);
        generated.push(next_byte);
    }

    let full_text_lossy = String::from_utf8_lossy(&ctx).into_owned();
    Ok(GreedySample {
        label: label.to_string(),
        step,
        context_policy: format!(
            "sliding_window_last_{max_seq_len}_bytes_greedy_argmax_tie_lowest_id"
        ),
        max_seq_len,
        prompt_text: prompt.to_string(),
        prompt_len_bytes: prompt_bytes.len(),
        generated_len_bytes: generated.len(),
        generated_bytes_hex: bytes_to_hex(&generated),
        generated_ascii_escaped: escape_bytes_ascii(&generated),
        full_text_lossy,
    })
}
