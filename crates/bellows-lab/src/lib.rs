//! Bounded offline planning for warm workers. All predictions are modeled.
pub mod adaptive;
mod admission;
mod input;
mod planner;
mod profile;
mod replay;
pub mod report;
mod topology;

pub use adaptive::{
    AdaptiveDiagnostics, AdaptiveReplay, BudgetPlan, CostModel, HardwareProfile, PendingStep,
    SchedulePolicy, SplitKind, StepController, Turns, replay_adaptive,
};
pub use admission::{Admission, Charge, Rejection};
pub use input::{Case, Config, Job, MAX_BYTES, parse};
pub use planner::{Attempt, Outcome, Plan, Planner, Policy, Status, Worker, best};
pub use profile::{Evidence, Profile, REFERENCE, quality};
pub use replay::{Emission, Metrics};
pub use topology::{Die, Layout, Topology};

use std::fmt;

/// Bit i denotes Metal index i in the supplied snapshot.
pub type Mask = u8;
/// Bit i denotes case-local job i+1.
pub type Jobs = u8;

pub fn indices(bits: u8) -> impl Iterator<Item = usize> {
    (0..8).filter(move |i| bits & (1 << i) != 0)
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Invalid(String),
    Limit(String),
    Solver(String),
    Witness(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => write!(f, "invalid input: {s}"),
            Self::Limit(s) => write!(f, "limit reached: {s}"),
            Self::Solver(s) => write!(f, "solver failure: {s}"),
            Self::Witness(s) => write!(f, "invalid witness: {s}"),
        }
    }
}

impl std::error::Error for Error {}
