//! L3+L4 offline replay validation comparing StockFixed, L2OneTurn, L3Budgeted, and L3L4Adaptive
//! across L2 smoke cases (burst 2048, nemo 4096) and full-depth 131072 traces on TP4.
use bellows_lab::{
    Config, CostModel, Job, SchedulePolicy, adaptive::DEFAULT_DEEP_CTX_THRESHOLD,
    adaptive::DEFAULT_SHORT_MAX_TOKENS, parse, replay_adaptive,
};
use std::error::Error;

fn run_suite(model: CostModel, label: &str) -> Result<(), Box<dyn Error>> {
    println!("=== L3+L4 Replay Validation ({label}) ===");
    println!(
        "{:<14} {:<16} {:>7} {:>7} {:>7} {:>7} {:>8} {:>4} {:>4} {:>4} {:>4}  rungs",
        "case", "arm", "F_ttft", "G_gap", "long_s", "end_s", "score", "dz", "pt", "ub", "mix"
    );
    let cases = parse(include_str!("../fixtures/cases.csv"))?;
    let cfg = Config::default();

    let scenarios: &[(&str, usize, Option<&[usize]>)] = &[
        ("burst", 2048, Some(&[64, 8, 16, 16])),
        ("burst", 131072, None),
        ("nemo", 4096, None),
        ("nemo", 131072, None),
        ("asym", 16384, None),
    ];

    for &(case_name, long_prompt, out_override) in scenarios {
        let mut jobs: Vec<Job> = cases
            .iter()
            .find(|c| c.name == case_name)
            .unwrap()
            .jobs
            .clone();
        if let Some(bg) = jobs.iter_mut().find(|j| !j.interactive) {
            bg.prompt = long_prompt;
        }
        if let Some(outs) = out_override {
            for (job, &o) in jobs.iter_mut().zip(outs) {
                job.output = o;
            }
        }
        let all = ((1usize << jobs.len()) - 1) as u8;
        let tag = format!("{case_name}-{long_prompt}");

        let arms: Vec<(&str, SchedulePolicy)> = vec![
            ("A_stock512", SchedulePolicy::StockFixed { chunk: 512 }),
            ("B_stock128", SchedulePolicy::StockFixed { chunk: 128 }),
            ("S64_stock64", SchedulePolicy::StockFixed { chunk: 64 }),
            (
                "E_l2_512",
                SchedulePolicy::L2OneTurn {
                    chunk: 512,
                    short_max: DEFAULT_SHORT_MAX_TOKENS,
                },
            ),
            (
                "F_l2_128",
                SchedulePolicy::L2OneTurn {
                    chunk: 128,
                    short_max: DEFAULT_SHORT_MAX_TOKENS,
                },
            ),
            (
                "P64_l2_64",
                SchedulePolicy::L2OneTurn {
                    chunk: 64,
                    short_max: DEFAULT_SHORT_MAX_TOKENS,
                },
            ),
            (
                "L3_only_450ms",
                SchedulePolicy::L3Budgeted {
                    budget_ms: 450.0,
                    short_max: DEFAULT_SHORT_MAX_TOKENS,
                    max_chunk: 512,
                },
            ),
            (
                "L3L4_450ms",
                SchedulePolicy::L3L4Adaptive {
                    budget_ms: 450.0,
                    short_max: DEFAULT_SHORT_MAX_TOKENS,
                    deep_ctx: DEFAULT_DEEP_CTX_THRESHOLD,
                    max_chunk: 512,
                    isolate_short: true,
                    shape_snap: true,
                },
            ),
            (
                "L3L4_420ms",
                SchedulePolicy::L3L4Adaptive {
                    budget_ms: 420.0,
                    short_max: DEFAULT_SHORT_MAX_TOKENS,
                    deep_ctx: DEFAULT_DEEP_CTX_THRESHOLD,
                    max_chunk: 512,
                    isolate_short: true,
                    shape_snap: true,
                },
            ),
        ];

        for (arm_name, policy) in arms {
            let res = replay_adaptive(&jobs, all, 4, &cfg, policy, model)?;
            let rungs = res
                .diagnostics
                .rung_counts
                .iter()
                .map(|(r, c)| format!("{r}:{c}"))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{:<14} {:<16} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>8.3} {:>4} {:>4} {:>4} {:>4}  {}",
                tag,
                arm_name,
                res.metrics.max_ttft_s,
                res.metrics.max_gap_s,
                res.diagnostics.long_elapsed_s.unwrap_or(0.0),
                res.metrics.end_s,
                res.score_s,
                res.diagnostics.dead_zone_steps,
                res.diagnostics.partial_tile_steps,
                res.diagnostics.extra_ubatch_splits,
                res.diagnostics.mixed_deep_batches,
                rungs
            );
        }
        println!();
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    run_suite(CostModel::HardwareCalibrated, "HardwareCalibrated")?;
    run_suite(CostModel::L1Pure, "L1Pure")?;
    Ok(())
}
