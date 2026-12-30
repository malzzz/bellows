use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{ModelConfig, OptimConfig, TrainConfig};
use crate::data::{DatasetFingerprint, SamplerState, sha256_hex};
use crate::model::{CausalLm, HostTensor};
use crate::optim::{GlobalClipAdamW, GradScalerConfig, GradScalerState, HostAdamState};

const MAGIC: &[u8; 8] = b"BWT0CKPT";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TensorKind {
    Weight,
    AdamM1,
    AdamM2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorManifestEntry {
    pub name: String,
    pub kind: TensorKind,
    pub shape: Vec<usize>,
    pub offset_bytes: u64,
    pub len_bytes: u64,
    pub adam_time: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub format_version: u32,
    pub step: usize,
    pub targets_processed: u64,
    pub optimizer_step: usize,
    pub has_optimizer_state: bool,
    pub model_config: ModelConfig,
    pub optim_config: Option<OptimConfig>,
    pub train_config: Option<TrainConfig>,
    pub sampler_state: Option<SamplerState>,
    pub dataset_fingerprint: Option<DatasetFingerprint>,
    pub best_val_nats: Option<f64>,
    pub best_val_step: Option<usize>,
    #[serde(default)]
    pub grad_scaler_config: Option<GradScalerConfig>,
    #[serde(default)]
    pub grad_scaler_state: Option<GradScalerState>,
    pub tensor_blob_sha256: String,
    pub tensors: Vec<TensorManifestEntry>,
}

pub struct LoadedCheckpoint {
    pub meta: CheckpointMeta,
    pub file_sha256: String,
    pub weights: BTreeMap<String, HostTensor>,
    pub adam_states: BTreeMap<String, HostAdamState>,
}

fn push_f32_le(blob: &mut Vec<u8>, data: &[f32]) -> (u64, u64) {
    let offset = blob.len() as u64;
    blob.reserve(data.len() * 4);
    for &v in data {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    let len = (blob.len() as u64) - offset;
    (offset, len)
}

fn read_f32_le(blob: &[u8], offset: u64, len: u64) -> Result<Vec<f32>, String> {
    let start = offset as usize;
    let end = start
        .checked_add(len as usize)
        .ok_or_else(|| "tensor offset overflow".to_string())?;
    if end > blob.len() || !(len as usize).is_multiple_of(4) {
        return Err(format!(
            "invalid tensor slice [{start}..{end}) in blob of len {}",
            blob.len()
        ));
    }
    let slice = &blob[start..end];
    let (chunks, remainder) = slice.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err("unaligned f32 tensor slice".to_string());
    }
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint(
    path: &Path,
    model: &CausalLm,
    optimizer: Option<&GlobalClipAdamW>,
    train_config: Option<&TrainConfig>,
    sampler_state: Option<&SamplerState>,
    dataset_fingerprint: Option<&DatasetFingerprint>,
    step: usize,
    targets_processed: u64,
    best_val_nats: Option<f64>,
    best_val_step: Option<usize>,
) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create checkpoint dir {}: {e}", parent.display()))?;
    }

    let weights = model.export_host_weights();
    let mut blob = Vec::<u8>::new();
    let mut entries = Vec::<TensorManifestEntry>::new();

    for (name, ht) in &weights {
        let (offset_bytes, len_bytes) = push_f32_le(&mut blob, &ht.data);
        entries.push(TensorManifestEntry {
            name: name.clone(),
            kind: TensorKind::Weight,
            shape: ht.shape.clone(),
            offset_bytes,
            len_bytes,
            adam_time: None,
        });
    }

    let (has_optimizer_state, optimizer_step, optim_config, grad_scaler_config, grad_scaler_state) =
        if let Some(opt) = optimizer {
            let states = opt.export_host_states();
            for (name, st) in &states {
                let (m1_off, m1_len) = push_f32_le(&mut blob, &st.moment_1.data);
                entries.push(TensorManifestEntry {
                    name: name.clone(),
                    kind: TensorKind::AdamM1,
                    shape: st.moment_1.shape.clone(),
                    offset_bytes: m1_off,
                    len_bytes: m1_len,
                    adam_time: Some(st.time),
                });
                let (m2_off, m2_len) = push_f32_le(&mut blob, &st.moment_2.data);
                entries.push(TensorManifestEntry {
                    name: name.clone(),
                    kind: TensorKind::AdamM2,
                    shape: st.moment_2.shape.clone(),
                    offset_bytes: m2_off,
                    len_bytes: m2_len,
                    adam_time: Some(st.time),
                });
            }
            (
                !states.is_empty() || opt.step == 0,
                opt.step,
                Some(opt.config.clone()),
                Some(opt.scaler_config.clone()),
                Some(opt.scaler_state.clone()),
            )
        } else {
            (false, 0, None, None, None)
        };

    let meta = CheckpointMeta {
        format_version: 1,
        step,
        targets_processed,
        optimizer_step,
        has_optimizer_state,
        model_config: model.config.clone(),
        optim_config,
        train_config: train_config.cloned(),
        sampler_state: sampler_state.cloned(),
        dataset_fingerprint: dataset_fingerprint.cloned(),
        best_val_nats,
        best_val_step,
        grad_scaler_config,
        grad_scaler_state,
        tensor_blob_sha256: sha256_hex(&blob),
        tensors: entries,
    };

    let meta_bytes = serde_json::to_vec(&meta)
        .map_err(|e| format!("failed to serialize checkpoint meta: {e}"))?;
    let meta_len_le = (meta_bytes.len() as u64).to_le_bytes();

    // Stream directly to disk with incremental SHA-256 (avoids doubling host RAM for 250M+ models).
    let mut hasher = Sha256::new();
    hasher.update(MAGIC);
    hasher.update(meta_len_le);
    hasher.update(&meta_bytes);
    hasher.update(&blob);
    let digest = hasher.finalize();
    let mut file_hash = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut file_hash, "{b:02x}");
    }

    let tmp_path = path.with_extension("ckpt.tmp");
    {
        let file = File::create(&tmp_path).map_err(|e| {
            format!(
                "failed to create temp checkpoint {}: {e}",
                tmp_path.display()
            )
        })?;
        let mut f = BufWriter::new(file);
        f.write_all(MAGIC)
            .and_then(|()| f.write_all(&meta_len_le))
            .and_then(|()| f.write_all(&meta_bytes))
            .and_then(|()| f.write_all(&blob))
            .and_then(|()| f.flush())
            .map_err(|e| format!("failed to write temp checkpoint: {e}"))?;
        let file = f
            .into_inner()
            .map_err(|e| format!("failed to flush temp checkpoint: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("failed to fsync temp checkpoint: {e}"))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("failed to rename checkpoint to {}: {e}", path.display()))?;

    Ok(file_hash)
}

pub fn load_checkpoint(path: &Path) -> Result<LoadedCheckpoint, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| format!("failed to open checkpoint {}: {e}", path.display()))?
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read checkpoint {}: {e}", path.display()))?;

    let file_sha256 = sha256_hex(&bytes);
    if bytes.len() < 16 || &bytes[0..8] != MAGIC {
        return Err(format!("invalid checkpoint magic in {}", path.display()));
    }
    let meta_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let meta_end = 16usize
        .checked_add(meta_len)
        .ok_or_else(|| "checkpoint header overflow".to_string())?;
    if meta_end > bytes.len() {
        return Err("truncated checkpoint metadata".to_string());
    }
    let meta: CheckpointMeta = serde_json::from_slice(&bytes[16..meta_end])
        .map_err(|e| format!("failed to parse checkpoint metadata: {e}"))?;
    if meta.format_version != 1 {
        return Err(format!(
            "unsupported checkpoint format_version: {} (expected 1)",
            meta.format_version
        ));
    }
    let blob = &bytes[meta_end..];
    let blob_sha = sha256_hex(blob);
    if blob_sha != meta.tensor_blob_sha256 {
        return Err(format!(
            "checkpoint tensor blob SHA-256 mismatch: expected {}, got {}",
            meta.tensor_blob_sha256, blob_sha
        ));
    }

    let mut weights = BTreeMap::new();
    let mut m1_map: BTreeMap<String, (usize, HostTensor)> = BTreeMap::new();
    let mut m2_map: BTreeMap<String, (usize, HostTensor)> = BTreeMap::new();

    for entry in &meta.tensors {
        let data = read_f32_le(blob, entry.offset_bytes, entry.len_bytes)?;
        let expected_elems: usize = entry.shape.iter().product();
        if data.len() != expected_elems {
            return Err(format!(
                "tensor {} element count {} != shape {:?} ({expected_elems})",
                entry.name,
                data.len(),
                entry.shape
            ));
        }
        let ht = HostTensor {
            shape: entry.shape.clone(),
            data,
        };
        match entry.kind {
            TensorKind::Weight => {
                if weights.insert(entry.name.clone(), ht).is_some() {
                    return Err(format!(
                        "duplicate weight tensor {} in checkpoint",
                        entry.name
                    ));
                }
            }
            TensorKind::AdamM1 => {
                let time = entry
                    .adam_time
                    .ok_or_else(|| format!("missing adam_time for AdamM1 tensor {}", entry.name))?;
                if m1_map.insert(entry.name.clone(), (time, ht)).is_some() {
                    return Err(format!(
                        "duplicate AdamM1 tensor {} in checkpoint",
                        entry.name
                    ));
                }
            }
            TensorKind::AdamM2 => {
                let time = entry
                    .adam_time
                    .ok_or_else(|| format!("missing adam_time for AdamM2 tensor {}", entry.name))?;
                if m2_map.insert(entry.name.clone(), (time, ht)).is_some() {
                    return Err(format!(
                        "duplicate AdamM2 tensor {} in checkpoint",
                        entry.name
                    ));
                }
            }
        }
    }

    let mut adam_states = BTreeMap::new();
    for (name, (t1, m1)) in m1_map {
        let (t2, m2) = m2_map
            .remove(&name)
            .ok_or_else(|| format!("missing AdamM2 state for {name}"))?;
        if t1 != t2 {
            return Err(format!("mismatched Adam time for {name}: {t1} vs {t2}"));
        }
        adam_states.insert(
            name,
            HostAdamState {
                time: t1,
                moment_1: m1,
                moment_2: m2,
            },
        );
    }
    if !m2_map.is_empty() {
        return Err(format!(
            "unmatched AdamM2 states: {:?}",
            m2_map.keys().collect::<Vec<_>>()
        ));
    }
    if meta.has_optimizer_state && meta.optimizer_step > 0 {
        if adam_states.len() != weights.len() {
            return Err(format!(
                "incomplete optimizer state in checkpoint: {} Adam entries vs {} weights",
                adam_states.len(),
                weights.len()
            ));
        }
        for (name, st) in &adam_states {
            if !weights.contains_key(name) {
                return Err(format!("orphan Adam state {name} without matching weight"));
            }
            if st.time != meta.optimizer_step {
                return Err(format!(
                    "Adam state time mismatch for {name}: {} != {}",
                    st.time, meta.optimizer_step
                ));
            }
        }
    }

    Ok(LoadedCheckpoint {
        meta,
        file_sha256,
        weights,
        adam_states,
    })
}
