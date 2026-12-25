use super::{Error, Layout, Plan, Planner, indices};
use good_lp::{
    Expression, ResolutionError, Solution, SolutionStatus, SolverModel, WithTimeLimit, microlp,
    variable, variables,
};

fn failure(e: ResolutionError) -> Error {
    match e {
        ResolutionError::Other(s) if s.starts_with("Time limit") => Error::Limit(s.into()),
        _ => Error::Solver(e.to_string()),
    }
}

fn check_status(status: SolutionStatus) -> Result<(), Error> {
    match status {
        SolutionStatus::Optimal => Ok(()),
        _ => Err(Error::Limit(format!(
            "microlp stopped at {status:?} without proving optimality"
        ))),
    }
}

impl Planner<'_> {
    pub(super) fn milp(&self, layout: &Layout) -> Result<Option<Plan>, Error> {
        let mut vars = variables!();
        let mut cols = Vec::new();
        for &mask in &layout.masks {
            for set in 1..=self.all {
                if let Ok(col) = self.column(mask, set) {
                    cols.push((col, vars.add(variable().binary())));
                }
            }
        }
        if indices(self.all).any(|i| !cols.iter().any(|(col, _)| col.set & (1 << i) != 0)) {
            return Ok(None);
        }
        let peaks = vars.add_vector(variable().min(0.), 3);
        let objective = peaks[0] + self.config.hol * (peaks[1] + peaks[2]);
        let mut lp = vars.minimise(objective).using(microlp).with_time_limit(60.);
        for i in indices(self.all) {
            let cover: Expression = cols
                .iter()
                .filter(|(x, _)| x.set & (1 << i) != 0)
                .map(|(_, v)| *v)
                .sum();
            lp = lp.with(cover.eq(1));
        }
        for &m in &layout.masks {
            let local: Vec<_> = cols.iter().filter(|(x, _)| x.mask == m).collect();
            if local.is_empty() {
                continue;
            }
            let active: Expression = local.iter().map(|(_, v)| *v).sum();
            lp = lp.with(active.leq(1));
            for (k, peak) in peaks.iter().enumerate() {
                let cost: Expression = local
                    .iter()
                    .map(|(x, v)| {
                        let s = x.metrics;
                        [s.end_s, s.max_ttft_s, s.max_gap_s][k] * *v
                    })
                    .sum();
                lp = lp.with(cost.leq(*peak));
            }
        }
        let sol = match lp.solve() {
            Ok(s) => s,
            Err(ResolutionError::Infeasible) => return Ok(None),
            Err(e) => return Err(failure(e)),
        };
        check_status(sol.status())?;
        let mut assignment = Vec::new();
        for (col, var) in cols {
            let value = sol.value(var);
            if (value - 1.).abs() <= 1e-6 {
                assignment.push((col.mask, col.set));
            } else if !value.is_finite() || value.abs() > 1e-6 {
                return Err(Error::Solver(format!("nonbinary value {value}")));
            }
        }
        self.verify(layout, &assignment).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failures_are_not_infeasibility() {
        assert!(matches!(
            failure(ResolutionError::Unbounded),
            Error::Solver(_)
        ));
        assert!(matches!(
            failure(ResolutionError::Other(
                "Time limit reached before finding a feasible solution"
            )),
            Error::Limit(_)
        ));
        for status in [SolutionStatus::TimeLimit, SolutionStatus::GapLimit] {
            assert!(matches!(check_status(status), Err(Error::Limit(_))));
        }
    }
}
