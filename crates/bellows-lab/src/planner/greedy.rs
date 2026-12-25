use super::{Attempt, Error, Jobs, Layout, Mask, Metrics, Plan, Planner, indices};
use std::cmp::Reverse;

// Indexed by layout position. Zero denotes an idle worker.
type Assignment = [Jobs; 4];

impl Planner<'_> {
    pub(super) fn greedy(
        &self,
        layout: &Layout,
        lookahead: bool,
        attempts: &mut Vec<Attempt>,
    ) -> Result<Option<Plan>, Error> {
        let masks = &layout.masks;
        let mut order: Vec<_> = indices(self.all).collect();
        order.sort_by_key(|&i| {
            (
                masks
                    .iter()
                    .filter(|&&m| self.admit(m, 1 << i).is_ok())
                    .count(),
                Reverse(self.jobs[i].prompt + self.jobs[i].cap),
            )
        });
        let mut sets = [0; 4];
        let mut repaired = false;
        for (pos, &i) in order.iter().enumerate() {
            let remaining = if lookahead { &order[pos + 1..] } else { &[] };
            let mut best = None;
            let mut consider = |partial: Assignment, relocation: Option<(usize, Mask, Mask)>| {
                for (k, &mask) in masks.iter().enumerate() {
                    let mut next = partial;
                    next[k] |= 1 << i;
                    let mut attempt = Attempt {
                        job: i + 1,
                        mask,
                        relocation,
                        rejection: None,
                        stranded_job: None,
                        score_s: None,
                        selected: false,
                    };
                    match self.partial_score(masks, next) {
                        Err(reason) => attempt.rejection = Some(reason),
                        Ok(score) => {
                            attempt.score_s = Some(score);
                            attempt.stranded_job = remaining
                                .iter()
                                .find(|&&j| {
                                    masks
                                        .iter()
                                        .enumerate()
                                        .all(|(w, &m)| self.admit(m, next[w] | (1 << j)).is_err())
                                })
                                .map(|j| j + 1);
                            if attempt.stranded_job.is_none()
                                && best.is_none_or(|(s, _, _)| score < s)
                            {
                                best = Some((score, next, attempts.len()));
                            }
                        }
                    }
                    attempts.push(attempt);
                }
                best.is_some()
            };
            let inserted = consider(sets, None);
            // Only repair a dead end. Try each already placed job at each
            // other worker, allowing at most one committed move per plan.
            if lookahead && !repaired && !inserted {
                repaired = true;
                for (src, &from) in masks.iter().enumerate() {
                    for j in indices(sets[src]) {
                        for (dst, &to) in masks.iter().enumerate().filter(|(_, m)| **m != from) {
                            let mut moved = sets;
                            moved[src] ^= 1 << j;
                            moved[dst] |= 1 << j;
                            consider(moved, Some((j + 1, from, to)));
                        }
                    }
                }
            }
            let Some((_, next, index)) = best else {
                return Ok(None);
            };
            attempts[index].selected = true;
            sets = next;
        }
        let assignment: Vec<_> = masks
            .iter()
            .copied()
            .zip(sets)
            .filter(|&(_, s)| s != 0)
            .collect();
        self.verify(layout, &assignment).map(Some)
    }

    fn partial_score(&self, masks: &[Mask], sets: Assignment) -> Result<f64, crate::Rejection> {
        let mut metrics = Metrics::default();
        for (&mask, set) in masks.iter().zip(sets) {
            if set != 0 {
                metrics.merge(self.column(mask, set)?.metrics);
            }
        }
        Ok(metrics.score(self.config))
    }
}
