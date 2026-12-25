use std::fs;
use std::path::Path;

use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::DataConfig;
use crate::rng::SeededRng;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetFingerprint {
    pub path: String,
    pub total_bytes: usize,
    pub full_sha256: String,
    pub train_bytes: usize,
    pub train_sha256: String,
    pub val_bytes: usize,
    pub val_sha256: String,
    pub seq_len: usize,
    pub val_windows: usize,
    pub val_offsets_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaselineScore {
    pub name: String,
    pub targets: usize,
    pub total_nll_nats: f64,
    pub mean_nats_per_byte: f64,
    pub bits_per_byte: f64,
    pub perplexity: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub fingerprint: DatasetFingerprint,
    pub val_relative_offsets: Vec<usize>,
    pub val_absolute_offsets: Vec<usize>,
    pub uniform_baseline: BaselineScore,
    pub train_unigram_laplace_baseline: BaselineScore,
}

pub struct ByteDataset {
    pub train: Vec<u8>,
    pub val: Vec<u8>,
    pub val_relative_offsets: Vec<usize>,
    pub seq_len: usize,
    pub fingerprint: DatasetFingerprint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteBatch {
    pub offsets: Vec<usize>,
    pub batch_size: usize,
    pub seq_len: usize,
    /// Row-major `[batch_size * seq_len]` input byte IDs (`0..=255`).
    pub inputs: Vec<i32>,
    /// Row-major `[batch_size * seq_len]` next-byte target IDs (`0..=255`).
    pub targets: Vec<i32>,
}

impl ByteBatch {
    pub fn to_tensors(&self, device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let shape = [self.batch_size, self.seq_len];
        let x = Tensor::<2, Int>::from_data(TensorData::new(self.inputs.clone(), shape), device);
        let y = Tensor::<2, Int>::from_data(TensorData::new(self.targets.clone(), shape), device);
        (x, y)
    }

    pub fn num_targets(&self) -> usize {
        self.batch_size * self.seq_len
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SamplerState {
    pub rng: SeededRng,
    pub batch_index: usize,
}

pub struct TrainSampler {
    pub state: SamplerState,
}

impl TrainSampler {
    pub fn new(seed: u64) -> Self {
        Self {
            state: SamplerState {
                rng: SeededRng::from_seed(seed),
                batch_index: 0,
            },
        }
    }

    pub fn from_state(state: SamplerState) -> Self {
        Self { state }
    }

    pub fn next_batch(
        &mut self,
        train_bytes: &[u8],
        batch_size: usize,
        seq_len: usize,
    ) -> ByteBatch {
        let window_len = seq_len + 1;
        assert!(
            train_bytes.len() >= window_len,
            "train split too short ({}) for window_len ({})",
            train_bytes.len(),
            window_len
        );
        let num_starts = train_bytes.len() - seq_len; // valid offsets: 0..num_starts
        let mut offsets = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            offsets.push(self.state.rng.gen_range_usize(num_starts));
        }
        self.state.batch_index += 1;
        extract_batch(train_bytes, &offsets, seq_len)
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Extract `[batch_size, seq_len]` input and shifted next-byte target sequences from `slice`
/// using the provided starting offsets. Each window reads `seq_len + 1` consecutive bytes.
pub fn extract_batch(slice: &[u8], offsets: &[usize], seq_len: usize) -> ByteBatch {
    let window_len = seq_len + 1;
    let batch_size = offsets.len();
    let mut inputs = Vec::with_capacity(batch_size * seq_len);
    let mut targets = Vec::with_capacity(batch_size * seq_len);

    for &off in offsets {
        assert!(
            off + window_len <= slice.len(),
            "window [{off}..{}) exceeds slice len {}",
            off + window_len,
            slice.len()
        );
        let window = &slice[off..off + window_len];
        for t in 0..seq_len {
            inputs.push(window[t] as i32);
            targets.push(window[t + 1] as i32);
        }
    }

    ByteBatch {
        offsets: offsets.to_vec(),
        batch_size,
        seq_len,
        inputs,
        targets,
    }
}

/// Compute evenly spaced, strictly non-overlapping `n_windows` starting offsets of length
/// `seq_len + 1` inside a validation slice of length `val_len`.
pub fn compute_frozen_val_offsets(val_len: usize, seq_len: usize, n_windows: usize) -> Vec<usize> {
    let window_len = seq_len + 1;
    assert!(n_windows >= 1, "n_windows must be >= 1");
    assert!(
        val_len >= n_windows * window_len,
        "val split ({val_len}) too small for {n_windows} non-overlapping windows of {window_len} bytes"
    );

    let max_start = val_len - window_len;
    let offsets: Vec<usize> = if n_windows == 1 {
        vec![0]
    } else {
        (0..n_windows)
            .map(|i| (i * max_start) / (n_windows - 1))
            .collect()
    };

    for pair in offsets.windows(2) {
        assert!(
            pair[0] + window_len <= pair[1],
            "validation windows overlap: {} + {} > {}",
            pair[0],
            window_len,
            pair[1]
        );
    }
    assert!(
        *offsets.last().unwrap() + window_len <= val_len,
        "last validation window exceeds val split"
    );
    offsets
}

impl ByteDataset {
    pub fn load(cfg: &DataConfig) -> Result<Self, String> {
        let raw = fs::read(Path::new(&cfg.dataset_path))
            .map_err(|e| format!("failed to read dataset {}: {e}", cfg.dataset_path))?;

        let full_sha = sha256_hex(&raw);
        if raw.len() != cfg.expected_bytes {
            return Err(format!(
                "dataset size mismatch: expected {} bytes, got {}",
                cfg.expected_bytes,
                raw.len()
            ));
        }
        if full_sha != cfg.expected_sha256 {
            return Err(format!(
                "dataset SHA-256 mismatch: expected {}, got {}",
                cfg.expected_sha256, full_sha
            ));
        }
        if cfg.train_bytes + cfg.val_bytes != raw.len() {
            return Err(format!(
                "train_bytes ({}) + val_bytes ({}) != total_bytes ({})",
                cfg.train_bytes,
                cfg.val_bytes,
                raw.len()
            ));
        }

        // Split strictly BEFORE any sampling so no window can ever cross the boundary.
        let train = raw[..cfg.train_bytes].to_vec();
        let val = raw[cfg.train_bytes..].to_vec();
        assert_eq!(train.len(), cfg.train_bytes);
        assert_eq!(val.len(), cfg.val_bytes);

        let val_relative_offsets =
            compute_frozen_val_offsets(val.len(), cfg.seq_len, cfg.val_windows);
        let offsets_bytes: Vec<u8> = val_relative_offsets
            .iter()
            .flat_map(|&o| (o as u64).to_le_bytes())
            .collect();

        let fingerprint = DatasetFingerprint {
            path: cfg.dataset_path.clone(),
            total_bytes: raw.len(),
            full_sha256: full_sha,
            train_bytes: train.len(),
            train_sha256: sha256_hex(&train),
            val_bytes: val.len(),
            val_sha256: sha256_hex(&val),
            seq_len: cfg.seq_len,
            val_windows: cfg.val_windows,
            val_offsets_sha256: sha256_hex(&offsets_bytes),
        };

        Ok(Self {
            train,
            val,
            val_relative_offsets,
            seq_len: cfg.seq_len,
            fingerprint,
        })
    }

    /// Frozen validation batches partitioned into chunks of `batch_size`.
    pub fn val_batches(&self, batch_size: usize) -> Vec<ByteBatch> {
        self.val_relative_offsets
            .chunks(batch_size)
            .map(|chunk| extract_batch(&self.val, chunk, self.seq_len))
            .collect()
    }

    pub fn total_val_targets(&self) -> usize {
        self.val_relative_offsets.len() * self.seq_len
    }

    pub fn val_target_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_val_targets());
        for &off in &self.val_relative_offsets {
            for t in 0..self.seq_len {
                out.push(self.val[off + t + 1]);
            }
        }
        out
    }

    pub fn uniform_baseline(&self) -> BaselineScore {
        let targets = self.total_val_targets();
        let nll_per_byte = (256.0_f64).ln();
        let total_nll = nll_per_byte * (targets as f64);
        baseline_from_nll("uniform_256", targets, total_nll)
    }

    /// Train-only byte unigram with add-one (Laplace) smoothing scored on exact frozen val targets.
    pub fn train_unigram_laplace_baseline(&self) -> BaselineScore {
        let mut counts = [1u64; 256]; // add-one smoothing
        for &b in &self.train {
            counts[b as usize] += 1;
        }
        let denom = (self.train.len() as f64) + 256.0;
        let val_targets = self.val_target_bytes();
        let mut total_nll = 0.0_f64;
        for &b in &val_targets {
            let p = (counts[b as usize] as f64) / denom;
            total_nll += -p.ln();
        }
        baseline_from_nll("train_unigram_add_one", val_targets.len(), total_nll)
    }

    pub fn manifest(&self) -> DatasetManifest {
        let train_len = self.train.len();
        let val_absolute_offsets = self
            .val_relative_offsets
            .iter()
            .map(|&r| train_len + r)
            .collect();
        DatasetManifest {
            fingerprint: self.fingerprint.clone(),
            val_relative_offsets: self.val_relative_offsets.clone(),
            val_absolute_offsets,
            uniform_baseline: self.uniform_baseline(),
            train_unigram_laplace_baseline: self.train_unigram_laplace_baseline(),
        }
    }
}

pub fn baseline_from_nll(name: &str, targets: usize, total_nll_nats: f64) -> BaselineScore {
    let mean_nats = total_nll_nats / (targets as f64);
    let bpb = mean_nats / std::f64::consts::LN_2;
    let ppl = mean_nats.exp();
    BaselineScore {
        name: name.to_string(),
        targets,
        total_nll_nats,
        mean_nats_per_byte: mean_nats,
        bits_per_byte: bpb,
        perplexity: ppl,
    }
}
