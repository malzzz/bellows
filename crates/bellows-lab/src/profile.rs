use crate::Config;
use serde::Serialize;

pub const REFERENCE: &str = "L1-v1 / bellows-server 3c7ef4c0b09d81f0cfcb0eb785c14bc8d5c360cf";
pub(crate) const K: usize = 1024;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Profile {
    Q,
    N,
    N3,
}

/// Only the requested target relative to itself has a known delta in L1.
pub fn quality(delta: Option<f64>, max_kl: f64) -> bool {
    max_kl.is_finite() && delta.is_some_and(|d| d.is_finite() && d >= 0. && d <= max_kl)
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Evidence {
    pub model: &'static str,
    pub quant: &'static str,
    pub speculation: &'static str,
    pub settings: &'static str,
    pub prompt_family: Option<&'static str>,
    pub width: u32,
    /// Measured AR anchors before discount, scale or speculation.
    pub ar_depth_tokens: &'static [usize],
    pub ar_pp512_tps: &'static [f64],
    pub ar_tg64_tps: &'static [f64],
    pub ar_reference_pool_tokens: Option<usize>,
    pub mtp3_short_code_tps: Option<f64>,
    pub rate_model: &'static str,
    pub memory_model: &'static str,
}

impl Profile {
    pub fn evidence(self, width: u32) -> Option<Evidence> {
        let (pp, tg, settings) = match (self, width) {
            (Self::Q, 1) => (&[178.][..], &[25.63][..], "MTL3 ub512"),
            (Self::Q, 2) => (&[276.7][..], &[33.49][..], "bridged ub512"),
            (Self::Q, 4) => (&[464.3][..], &[36.51][..], "ub512 historical pmb=256"),
            (Self::N | Self::N3, 2 | 4) => {
                let pair = width == 2;
                let mtp = self == Self::N3;
                return Some(Evidence {
                    model: "NemoChonk-Nano-95B",
                    quant: "UD-Q4_K_XL",
                    speculation: if mtp { "MTP K=3, mtp-Q8_0" } else { "AR" },
                    settings: if pair {
                        "C10 tensor ngl99 fa1 F16 KV splits=2, MTL2,3"
                    } else {
                        "C10 tensor ngl99 fa1 F16 KV splits=2, TP4"
                    },
                    prompt_family: mtp.then_some("code"),
                    width,
                    ar_depth_tokens: &[0, 4 * K, 16 * K, 64 * K],
                    ar_pp512_tps: if pair {
                        &[851.3, 749., 594.6, 373.5]
                    } else {
                        &[1194.9, 1068.1, 916.3, 607.7]
                    },
                    ar_tg64_tps: if pair {
                        &[57.7, 57.4, 54.3, 48.2]
                    } else {
                        &[56., 55.6, 52.8, 47.2]
                    },
                    ar_reference_pool_tokens: Some(if pair { 128 * K } else { 256 * K }),
                    mtp3_short_code_tps: mtp.then_some(if pair { 62.4 } else { 60.9 }),
                    rate_model: if mtp {
                        "borrow log-interpolated AR prefill and decode, hold beyond 64 Ki, scale decode by short code K=3 ratio, unverified at depth"
                    } else {
                        "log interpolation on linear depth, hold 64 Ki beyond measured range"
                    },
                    memory_model: if mtp {
                        "32 GiB minus reported minimum free"
                    } else {
                        "whole measured tier"
                    },
                });
            }
            _ => return None,
        };
        Some(Evidence {
            model: "Qwen3.8-27B",
            quant: "Q4_K_P",
            speculation: "AR",
            settings,
            prompt_family: None,
            width,
            ar_depth_tokens: &[0],
            ar_pp512_tps: pp,
            ar_tg64_tps: tg,
            ar_reference_pool_tokens: None,
            mtp3_short_code_tps: None,
            rate_model: "assume 0.8 per 64 Ki depth for both phases through 256 Ki",
            memory_model: "prior 18/width + 1 GiB plus sharded KV",
        })
    }
}

impl Evidence {
    pub(crate) fn rates(self, depth: usize, c: &Config) -> (f64, f64) {
        let (pp, tg) = if self.ar_depth_tokens.len() == 1 {
            let f = 0.80_f64.powf(depth.min(256 * K) as f64 / (64 * K) as f64);
            (self.ar_pp512_tps[0] * f, self.ar_tg64_tps[0] * f)
        } else {
            let x = depth.min(64 * K);
            let b = self.ar_depth_tokens;
            let i = b[1..].partition_point(|&v| v < x);
            let f = (x - b[i]) as f64 / (b[i + 1] - b[i]) as f64;
            let lerp = |a: &[f64]| (a[i].ln() * (1. - f) + a[i + 1].ln() * f).exp();
            let mult = self
                .mtp3_short_code_tps
                .map_or(1., |t| t / self.ar_tg64_tps[0]);
            (lerp(self.ar_pp512_tps), lerp(self.ar_tg64_tps) * mult)
        };
        let factor = (1. - c.discount)
            * match self.width {
                1 => c.dp_scale,
                2 => c.pair_scale,
                _ => 1.,
            };
        (pp * factor, tg * factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anchors() {
        let c = Config {
            discount: 0.,
            ..Default::default()
        };
        for (model, width, depth, pp, tg) in [
            (Profile::Q, 1, 0, 178., 25.63),
            (Profile::Q, 2, 0, 276.7, 33.49),
            (Profile::Q, 4, 0, 464.3, 36.51),
            (Profile::Q, 4, 64 * K, 464.3 * 0.8, 36.51 * 0.8),
            (Profile::N, 2, 64 * K, 373.5, 48.2),
            (Profile::N, 4, 4 * K, 1068.1, 55.6),
            (
                Profile::N,
                2,
                2 * K,
                (851.3_f64 * 749.).sqrt(),
                (57.7_f64 * 57.4).sqrt(),
            ),
            (Profile::N, 4, 100 * K, 607.7, 47.2),
            (Profile::N3, 2, 0, 851.3, 62.4),
            (Profile::N3, 4, 0, 1194.9, 60.9),
        ] {
            let (a, b) = model.evidence(width).unwrap().rates(depth, &c);
            assert!((a - pp).abs() + (b - tg).abs() < 1e-8);
        }
    }
}
