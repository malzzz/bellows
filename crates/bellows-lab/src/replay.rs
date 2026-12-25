use crate::{Config, Job, Jobs, indices, profile::Evidence};
use serde::Serialize;

#[derive(Clone, Copy, Default, Debug, Serialize, PartialEq)]
pub struct Metrics {
    pub end_s: f64,
    pub max_ttft_s: f64,
    pub max_gap_s: f64,
}

impl Metrics {
    pub fn merge(&mut self, other: Self) {
        self.end_s = self.end_s.max(other.end_s);
        self.max_ttft_s = self.max_ttft_s.max(other.max_ttft_s);
        self.max_gap_s = self.max_gap_s.max(other.max_gap_s);
    }
    pub fn score(self, c: &Config) -> f64 {
        self.end_s + c.hol * (self.max_ttft_s + self.max_gap_s)
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Emission {
    pub job: usize,
    pub first_s: f64,
    pub last_s: f64,
    pub max_gap_s: f64,
}

pub(crate) fn replay(
    jobs: &[Job],
    set: Jobs,
    evidence: Evidence,
    c: &Config,
) -> (Metrics, Vec<Emission>) {
    let mut order: Vec<_> = indices(set).collect();
    order.sort_by(|&a, &b| jobs[a].arrival.total_cmp(&jobs[b].arrival));
    if c.bypass {
        order.sort_by_key(|&i| !jobs[i].interactive);
    }
    let mut t = 0.;
    let mut prompt = [0; 8];
    let mut decoded = [0; 8];
    let mut emissions = [Emission::default(); 8];
    while order.iter().any(|&i| decoded[i] < jobs[i].output) {
        if let Some(&i) = order
            .iter()
            .find(|&&i| jobs[i].arrival <= t && prompt[i] < jobs[i].prompt)
        {
            let mut rem = c.chunk.min(jobs[i].prompt - prompt[i]);
            while rem > 0 {
                let n = rem.min(512);
                t += n as f64 / evidence.rates(prompt[i], c).0;
                prompt[i] += n;
                rem -= n;
            }
        }
        // Freeze membership for the duration of this synchronous round.
        let mut active = 0u8;
        let mut slowest = 0_f64;
        for &i in &order {
            if prompt[i] == jobs[i].prompt && decoded[i] < jobs[i].output {
                active |= 1 << i;
                slowest = slowest.max(1. / evidence.rates(prompt[i] + decoded[i], c).1);
            }
        }
        if active != 0 {
            t += slowest * (active.count_ones() as f64).powf(1. - c.beta);
            for i in indices(active) {
                let e = &mut emissions[i];
                if decoded[i] == 0 {
                    e.job = i + 1;
                    e.first_s = t;
                } else {
                    e.max_gap_s = e.max_gap_s.max(t - e.last_s);
                }
                e.last_s = t;
                decoded[i] += 1;
            }
        } else {
            // An unfinished job still needs prefill here. Stay at t if ready.
            let next = order
                .iter()
                .copied()
                .filter(|&i| prompt[i] < jobs[i].prompt)
                .map(|i| jobs[i].arrival)
                .fold(f64::INFINITY, f64::min);
            t = t.max(next);
        }
    }
    let mut metrics = Metrics {
        end_s: t,
        ..Default::default()
    };
    for &i in &order {
        if jobs[i].interactive {
            metrics.max_ttft_s = metrics
                .max_ttft_s
                .max(emissions[i].first_s - jobs[i].arrival);
            metrics.max_gap_s = metrics.max_gap_s.max(emissions[i].max_gap_s);
        }
    }
    (metrics, indices(set).map(|i| emissions[i]).collect())
}
