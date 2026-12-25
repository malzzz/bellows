use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MetricSummary {
    pub count: usize,
    pub min: f64,
    pub mean: f64,
    pub median: f64,
    pub p90: f64,
    pub max: f64,
}

pub fn summarize_f64(values: &[f64]) -> Option<MetricSummary> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let sum: f64 = sorted.iter().sum();
    let mean = sum / (n as f64);
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    // Nearest-rank p90 (1-indexed ceil(0.90 * n) - 1).
    let p90_idx = (((0.90 * (n as f64)).ceil() as usize).saturating_sub(1)).min(n - 1);
    Some(MetricSummary {
        count: n,
        min: sorted[0],
        mean,
        median,
        p90: sorted[p90_idx],
        max: sorted[n - 1],
    })
}

pub fn summarize_u64(values: &[u64]) -> Option<MetricSummary> {
    let fvals: Vec<f64> = values.iter().map(|&v| v as f64).collect();
    summarize_f64(&fvals)
}
