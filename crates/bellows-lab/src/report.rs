//! Frozen CSV compatibility and structured diagnostics.
use crate::{Error, Layout, Outcome, Planner, Policy, REFERENCE, Status, indices};
use serde_json::{Value, json};

pub const HEADER: &str = "case,layout,policy,status,score_s,end_s,max_ttft_s,max_gap_s,output_tps,assignment_mask_jobs_pool_chargeGiB";

pub fn csv(name: &str, out: &Outcome) -> String {
    let policy = match out.policy {
        Policy::Greedy => "greedy",
        Policy::Milp => "milp",
        Policy::Lookahead => "lookahead",
    };
    let prefix = format!("{name},{},{policy}", out.layout);
    let Some(p) = &out.plan else {
        let status = if out.status == Status::NoPlan {
            "no_plan"
        } else {
            "infeasible"
        };
        return format!("{prefix},{status},,,,,,");
    };
    let mapping = p
        .workers
        .iter()
        .map(|w| {
            let ids = indices(w.set)
                .map(|i| (i + 1).to_string())
                .collect::<Vec<_>>()
                .join("+");
            format!(
                "{:x}:{}:{}:{:.3}",
                w.mask, ids, w.admission.pool_tokens, w.admission.charge_per_die_gib
            )
        })
        .collect::<Vec<_>>()
        .join("|");
    let s = p.metrics;
    format!(
        "{prefix},modeled,{:.6},{:.6},{:.6},{:.6},{:.6},{mapping}",
        p.score_s, s.end_s, s.max_ttft_s, s.max_gap_s, p.output_tps
    )
}

impl Planner<'_> {
    pub fn inspect(&self, name: &str, layout: &Layout) -> Result<Value, Error> {
        let mut outcomes = Vec::new();
        for policy in [Policy::Greedy, Policy::Milp, Policy::Lookahead] {
            outcomes.push(self.solve(layout, policy)?);
        }
        let mut rejected = Vec::new();
        for &mask in &layout.masks {
            for set in 1..=self.all {
                if let Err(reason) = self.admit(mask, set) {
                    let jobs: Vec<_> = indices(set).map(|i| i + 1).collect();
                    rejected.push(json!({"mask": mask, "jobs": jobs, "rejection": reason}));
                }
            }
        }
        Ok(json!({
            "reference": REFERENCE,
            "prediction": "modeled",
            "case": name,
            "jobs": self.jobs,
            "layout": layout,
            "topology": self.topology,
            "config": self.config,
            "evidence_source": "P1-4 and C10 measured AR anchors, N3 short code only",
            "assumptions": {
                "page_tokens": 256,
                "extra_slot_gib_per_die": 0.125,
                "quality": "fixed target relative to itself",
                "max_integration_window_tokens": 512,
                "round": "slowest token time * n^(1-beta)",
                "reservation": "all arrivals up front"
            },
            "outcomes": outcomes,
            "rejected_columns": rejected
        }))
    }
}
