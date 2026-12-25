//! Release-only experiment harness. One cold planner per policy and case,
//! shared across the five layouts. Exclude parsing and formatting from timing.
use bellows_lab::{Config, Planner, Policy, Topology, best, parse, report};
use std::{error::Error, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let cases = parse(include_str!("../fixtures/cases.csv"))?;
    println!("variant,planning_ns_all_layouts,winner,{}", report::HEADER);
    for variant in [
        "base",
        "bypass",
        "no_chunks",
        "time_only",
        "batch_high",
        "dp_loss",
        "pair_loss",
        "low_reserve",
        "kv_double",
        "display",
        "single_slot",
        "discount3",
    ] {
        let mut c = Config::default();
        let mut dies = Topology::reference()?.dies().clone();
        match variant {
            "bypass" => c.bypass = true,
            "no_chunks" => c.chunk = 262144,
            "time_only" => c.hol = 0.,
            "batch_high" => c.beta = 0.8,
            "dp_loss" => c.dp_scale = 0.75,
            "pair_loss" => c.pair_scale = 0.8,
            "low_reserve" => c.reserve = 1.5,
            "kv_double" => c.kv_kib = 128.,
            "display" => dies[0].budget_gib = 27.,
            "single_slot" => c.slots = 1,
            "discount3" => c.discount = 0.03,
            _ => (),
        }
        let topology = Topology::new(dies)?;
        for case in &cases {
            for policy in [Policy::Greedy, Policy::Lookahead, Policy::Milp] {
                let start = Instant::now();
                let planner = Planner::new(&case.jobs, &topology, &c)?;
                let outcomes = planner
                    .layouts()
                    .iter()
                    .map(|l| planner.solve(l, policy))
                    .collect::<Result<Vec<_>, _>>()?;
                let winner = best(&outcomes).map(|o| o.layout);
                let ns = start.elapsed().as_nanos();
                for o in &outcomes {
                    println!(
                        "{variant},{ns},{},{}",
                        winner == Some(o.layout),
                        report::csv(&case.name, o)
                    );
                }
            }
        }
    }
    Ok(())
}
