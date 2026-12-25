mod greedy;
mod milp;

use crate::{
    Admission, Config, Emission, Error, Job, Jobs, Layout, Mask, Metrics, Profile, Rejection,
    Topology, admission, indices, input, profile, replay,
};
use serde::Serialize;
use std::cell::OnceCell;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    Greedy,
    Milp,
    Lookahead,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Modeled,
    Infeasible,
    NoPlan,
}

#[derive(Clone, Debug, Serialize)]
pub struct Worker {
    pub mask: Mask,
    pub set: Jobs,
    pub admission: Admission,
    pub metrics: Metrics,
    pub emissions: Vec<Emission>,
    pub evidence: profile::Evidence,
    pub held_beyond_64ki: bool,
}

#[derive(Debug, Serialize)]
pub struct Plan {
    pub workers: Vec<Worker>,
    pub metrics: Metrics,
    pub score_s: f64,
    pub output_tps: f64,
}

#[derive(Debug, Serialize)]
pub struct Outcome {
    pub layout: &'static str,
    pub policy: Policy,
    pub status: Status,
    pub plan: Option<Plan>,
    pub attempts: Vec<Attempt>,
}

#[derive(Debug, Serialize)]
pub struct Attempt {
    pub job: usize,
    pub mask: Mask,
    /// Job ID, source and destination masks for the single optional repair.
    pub relocation: Option<(usize, Mask, Mask)>,
    pub rejection: Option<Rejection>,
    pub stranded_job: Option<usize>,
    pub score_s: Option<f64>,
    pub selected: bool,
}

/// Pass outcomes in layout order. Equal scores retain the earlier layout.
pub fn best(outcomes: &[Outcome]) -> Option<&Outcome> {
    outcomes
        .iter()
        .filter_map(|o| o.plan.as_ref().map(|p| (o, p.score_s)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(o, _)| o)
}

type Column = Result<Worker, Rejection>;

/// One validated case/configuration. Lazily memoize even rejected columns so
/// a standalone heuristic need only evaluate subsets that it visits.
pub struct Planner<'a> {
    pub(crate) jobs: &'a [Job],
    pub(crate) topology: &'a Topology,
    pub(crate) config: &'a Config,
    layouts: Vec<Layout>,
    columns: Vec<Vec<OnceCell<Column>>>,
    pub(crate) all: Jobs,
}

impl<'a> Planner<'a> {
    pub fn new(jobs: &'a [Job], topology: &'a Topology, config: &'a Config) -> Result<Self, Error> {
        input::validate_case(jobs, config)?;
        let count = 1usize << jobs.len();
        let columns = (0..16)
            .map(|mask| {
                if topology.legal(mask) {
                    vec![OnceCell::new(); count]
                } else {
                    Vec::new()
                }
            })
            .collect();
        Ok(Self {
            jobs,
            topology,
            config,
            layouts: topology.layouts(),
            columns,
            all: (count - 1) as Jobs,
        })
    }

    pub fn layouts(&self) -> &[Layout] {
        &self.layouts
    }

    pub fn admit(&self, mask: Mask, set: Jobs) -> Result<Admission, Rejection> {
        admission::admit(self.jobs, self.topology, self.config, mask, set)
    }

    fn simulate(&self, mask: Mask, set: Jobs) -> Column {
        let admission = self.admit(mask, set)?;
        let evidence = admission
            .profile
            .evidence(mask.count_ones())
            .ok_or(Rejection::UnsupportedProfile)?;
        let (metrics, emissions) = replay::replay(self.jobs, set, evidence, self.config);
        let held_beyond_64ki = admission.profile != Profile::Q
            && indices(set)
                .any(|i| self.jobs[i].prompt + self.jobs[i].output - 1 > 64 * profile::K);
        Ok(Worker {
            mask,
            set,
            admission,
            metrics,
            emissions,
            evidence,
            held_beyond_64ki,
        })
    }

    pub fn column(&self, mask: Mask, set: Jobs) -> Result<&Worker, Rejection> {
        if !self.topology.legal(mask) {
            return Err(Rejection::IllegalMask);
        }
        if set == 0 || set > self.all {
            return Err(Rejection::InvalidSubset);
        }
        self.columns[mask as usize][set as usize]
            .get_or_init(|| self.simulate(mask, set))
            .as_ref()
            .map_err(|e| *e)
    }

    fn check_layout(&self, layout: &Layout) -> Result<(), Error> {
        if !self.layouts.contains(layout) {
            return Err(Error::Invalid(format!(
                "illegal layout {} {:?}",
                layout.name, layout.masks
            )));
        }
        Ok(())
    }

    /// Check a labeled assignment from scratch without using cached columns,
    /// solver peaks or the planner's partial scores. Omit idle workers.
    pub fn verify(&self, layout: &Layout, assignment: &[(Mask, Jobs)]) -> Result<Plan, Error> {
        self.check_layout(layout)?;
        let (mut dies, mut covered) = (0, 0);
        let mut metrics = Metrics::default();
        let mut workers = Vec::new();
        for &(mask, set) in assignment {
            if !layout.masks.contains(&mask) || dies & mask != 0 || covered & set != 0 {
                return Err(Error::Witness(format!(
                    "outside layout or overlap at mask {mask:x}, jobs {set:b}"
                )));
            }
            let worker = self
                .simulate(mask, set)
                .map_err(|e| Error::Witness(format!("mask {mask:x} jobs {set:b}: {e:?}")))?;
            metrics.merge(worker.metrics);
            workers.push(worker);
            covered |= set;
            dies |= mask;
        }
        if covered != self.all {
            return Err(Error::Witness(format!(
                "missing jobs {:?}",
                indices(self.all ^ covered)
                    .map(|i| i + 1)
                    .collect::<Vec<_>>()
            )));
        }
        workers.sort_by_key(|w| w.mask);
        let output_tps = self.jobs.iter().map(|j| j.output).sum::<usize>() as f64 / metrics.end_s;
        Ok(Plan {
            workers,
            metrics,
            score_s: metrics.score(self.config),
            output_tps,
        })
    }

    /// Enumerate labeled assignments independently of MILP. At most 4^8.
    /// Empty workers contribute zero to each maximum.
    pub fn exhaustive(&self, layout: &Layout) -> Result<Option<f64>, Error> {
        self.check_layout(layout)?;
        let radix = layout.masks.len();
        let mut optimum = f64::INFINITY;
        'next: for mut code in 0..radix.pow(self.jobs.len() as u32) {
            let mut sets = [0; 4];
            for i in 0..self.jobs.len() {
                sets[code % radix] |= 1 << i;
                code /= radix;
            }
            let mut metrics = Metrics::default();
            for (&mask, set) in layout.masks.iter().zip(sets) {
                if set == 0 {
                    continue;
                }
                let Ok(worker) = self.column(mask, set) else {
                    continue 'next;
                };
                metrics.merge(worker.metrics);
            }
            optimum = optimum.min(metrics.score(self.config));
        }
        Ok(optimum.is_finite().then_some(optimum))
    }

    pub fn solve(&self, layout: &Layout, policy: Policy) -> Result<Outcome, Error> {
        self.check_layout(layout)?;
        let mut attempts = Vec::new();
        let plan = match policy {
            Policy::Milp => {
                let candidate = self.milp(layout)?;
                // Near-integral solver values can perturb continuous peaks.
                // Certify the replayed witness, never substitute another plan.
                let score = candidate.as_ref().map(|p| p.score_s);
                let optimum = self.exhaustive(layout)?;
                if score != optimum
                    && !matches!((score,optimum), (Some(a),Some(b)) if (a-b).abs() <= 1e-5)
                {
                    return Err(Error::Witness(format!(
                        "MILP replay {score:?} vs exhaustive {optimum:?}"
                    )));
                }
                candidate
            }
            _ => self.greedy(layout, policy == Policy::Lookahead, &mut attempts)?,
        };
        let status = match (&plan, policy) {
            (Some(_), _) => Status::Modeled,
            (None, Policy::Milp) => Status::Infeasible,
            _ => Status::NoPlan,
        };
        Ok(Outcome {
            layout: layout.name,
            policy,
            status,
            plan,
            attempts,
        })
    }
}
