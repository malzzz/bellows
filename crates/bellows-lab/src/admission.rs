use crate::{Config, Job, Jobs, Mask, Profile, Topology, indices, profile::K, quality};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum Rejection {
    IllegalMask,
    InvalidSubset,
    MixedProfiles,
    UnsupportedProfile,
    UnknownQuality,
    Overflow,
    SlotLimit {
        slots: usize,
    },
    SequenceLimit {
        job: usize,
        limit: usize,
    },
    PoolExhausted {
        reserved: usize,
        ceiling: usize,
    },
    LimitingDie {
        metal: usize,
        required_gib: f64,
        budget_gib: f64,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct Charge {
    pub metal: usize,
    pub budget_gib: f64,
    pub headroom_gib: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Admission {
    pub profile: Profile,
    pub reserved_tokens: usize,
    pub pool_tokens: usize,
    pub charge_per_die_gib: f64,
    pub members: Vec<Charge>,
}

fn pool(profile: Profile, width: u32, reserved: usize, kv: f64) -> Result<(usize, f64), Rejection> {
    let tiers: &[(usize, f64)] = match (profile, width) {
        (Profile::Q, 1 | 2 | 4) => {
            if reserved > 256 * K {
                return Err(Rejection::PoolExhausted {
                    reserved,
                    ceiling: 256 * K,
                });
            }
            let w = width as f64;
            return Ok((
                reserved,
                18. / w + 1. + reserved as f64 * kv / (w * 1048576.),
            ));
        }
        (Profile::N, 2) => &[(128 * K, 26.92), (256 * K, 28.71)],
        (Profile::N, 4) => &[(256 * K, 16.55), (512 * K, 20.55), (1024 * K, 28.69)],
        (Profile::N3, 2) => &[(128 * K, 30.05)],
        (Profile::N3, 4) => &[(256 * K, 21.)],
        _ => return Err(Rejection::UnsupportedProfile),
    };
    tiers
        .iter()
        .copied()
        .find(|(tokens, _)| reserved <= *tokens)
        .ok_or(Rejection::PoolExhausted {
            reserved,
            ceiling: tiers[tiers.len() - 1].0,
        })
}

pub(crate) fn admit(
    jobs: &[Job],
    topology: &Topology,
    c: &Config,
    mask: Mask,
    set: Jobs,
) -> Result<Admission, Rejection> {
    if !topology.legal(mask) {
        return Err(Rejection::IllegalMask);
    }
    if set == 0 || usize::from(set) >= 1 << jobs.len() {
        return Err(Rejection::InvalidSubset);
    }
    let count = set.count_ones() as usize;
    if count > c.slots {
        return Err(Rejection::SlotLimit { slots: c.slots });
    }
    let profile = jobs[set.trailing_zeros() as usize].profile;
    if !quality(Some(0.), c.max_kl) {
        return Err(Rejection::UnknownQuality);
    }
    let mut reserved = 0usize;
    for i in indices(set) {
        let j = &jobs[i];
        if profile != j.profile {
            return Err(Rejection::MixedProfiles);
        }
        let padded = j.reservation().ok_or(Rejection::Overflow)?;
        if let Some(limit) = c.sequence_limit
            && j.prompt + j.cap > limit
        {
            return Err(Rejection::SequenceLimit { job: i + 1, limit });
        }
        reserved = reserved.checked_add(padded).ok_or(Rejection::Overflow)?;
    }
    let (pool_tokens, base) = pool(profile, mask.count_ones(), reserved, c.kv_kib)?;
    let charge = base + (count - 1) as f64 * 0.125;
    let mut members = Vec::new();
    for metal in indices(mask) {
        let budget_gib = topology.dies()[metal].budget_gib;
        members.push(Charge {
            metal,
            budget_gib,
            headroom_gib: budget_gib - (charge + c.reserve),
        });
    }
    if let Some(d) = members
        .iter()
        .min_by(|a, b| a.budget_gib.total_cmp(&b.budget_gib))
        && d.headroom_gib < 0.
    {
        return Err(Rejection::LimitingDie {
            metal: d.metal,
            required_gib: charge + c.reserve,
            budget_gib: d.budget_gib,
        });
    }
    Ok(Admission {
        profile,
        reserved_tokens: reserved,
        pool_tokens,
        charge_per_die_gib: charge,
        members,
    })
}
