use serde::{Deserialize, Serialize};

/// Deterministic, explicitly serializable xoshiro256++ PRNG seeded via SplitMix64.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SeededRng {
    pub seed: u64,
    pub state: [u64; 4],
    pub draws: u64,
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl SeededRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let state = [
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ];
        Self {
            seed,
            state,
            draws: 0,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        self.draws += 1;
        result
    }

    /// Uniform integer in `[0, upper)` using Lemire's rejection sampling (unbiased).
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "upper bound must be > 0");
        let range = upper as u64;
        let threshold = range.wrapping_neg() % range;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % range) as usize;
            }
        }
    }

    /// Uniform float in `(0, 1]` using 53 bits of precision.
    pub fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11; // 53 bits in [0, 2^53)
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal pair via Box-Muller transform.
    pub fn next_normal_pair(&mut self) -> (f32, f32) {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
    }

    /// Fill a Vec<f32> with i.i.d. N(0, std^2) samples.
    pub fn normal_vec(&mut self, len: usize, std: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let (z0, z1) = self.next_normal_pair();
            out.push(z0 * std);
            if out.len() < len {
                out.push(z1 * std);
            }
        }
        out
    }
}
