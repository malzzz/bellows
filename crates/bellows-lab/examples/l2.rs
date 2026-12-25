//! Fixed placements for the live arms, including a single co-located TP2.
//! Keep replay and its priors independent of server measurements.
use bellows_lab::{Config, Planner, Topology, parse};
use serde_json::json;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mode = std::env::args().nth(1);
    let (lengths, extra): (&[usize], _) = match mode.as_deref() {
        None => (&[131072, 65536, 4096], None),
        Some("--smoke") => (&[2048], None),
        Some("--mid") => (&[4096], Some("P256")),
        Some("--fine") => (&[2048], Some("S64")),
        Some("--partial") => (&[2048], Some("P64")),
        _ => return Err("unknown L2 forecast".into()),
    };
    let topology = Topology::reference()?;
    for case in parse(include_str!("../fixtures/cases.csv"))? {
        if !matches!(case.name.as_str(), "burst" | "nemo") {
            continue;
        }
        for &n in lengths {
            let mut jobs = case.jobs.clone();
            jobs[1].prompt = n;
            if n == 2048 {
                for (job, limit) in jobs.iter_mut().zip([64, 8, 16, 16]) {
                    job.output = limit;
                }
            }
            let all = (1 << jobs.len()) - 1;
            for (arm, chunk, bypass) in [
                ("A", 512, false),
                ("B", 128, false),
                ("C", 512, false),
                ("D", 512, false),
                ("E", 512, true),
                ("F", 128, true),
                ("P256", 256, true),
                ("S64", 64, false),
                ("P64", 64, true),
            ] {
                if extra != (arm.len() > 1).then_some(arm) {
                    continue;
                }
                let config = Config {
                    chunk,
                    bypass,
                    ..Config::default()
                };
                let planner = Planner::new(&jobs, &topology, &config)?;
                let (layout, assignment) = match arm {
                    "C" => ("2TP2", vec![(3, all ^ 2), (12, 2)]),
                    "D" => ("2TP2", vec![(3, all)]),
                    _ => ("TP4", vec![(15, all)]),
                };
                let layout = planner.layouts().iter().find(|l| l.name == layout).unwrap();
                let plan = planner.verify(layout, &assignment)?;
                println!(
                    "{}",
                    json!({"case":case.name,"arm":arm,"jobs":jobs,"config":config,"plan":plan})
                );
            }
        }
    }
    Ok(())
}
