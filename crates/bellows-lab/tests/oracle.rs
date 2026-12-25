use bellows_lab::{
    Config, Job, Metrics, Planner, Policy, Profile, Rejection, Status, Topology, best, parse,
    quality,
};

const CASES: &str = include_str!("../fixtures/cases.csv");
const K: usize = 1024;

fn case(name: &str) -> Vec<Job> {
    parse(CASES)
        .unwrap()
        .into_iter()
        .find(|x| x.name == name)
        .unwrap()
        .jobs
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-5, "{actual} vs {expected}");
}

#[test]
fn topology() {
    let t = Topology::reference().unwrap();
    let c = Config::default();
    let j = case("solo");
    let p = Planner::new(&j, &t, &c).unwrap();
    assert_eq!(
        p.layouts()
            .iter()
            .map(|l| l.masks.clone())
            .collect::<Vec<_>>(),
        [
            vec![1, 2, 4, 8],
            vec![3, 12],
            vec![15],
            vec![3, 4, 8],
            vec![1, 2, 12]
        ]
    );
    for mask in 0..=255 {
        assert_eq!(
            p.column(mask, 1).is_ok(),
            [1, 2, 4, 8, 3, 12, 15].contains(&mask)
        );
    }
    for layout in p.layouts() {
        let mut seen = 0;
        for &m in &layout.masks {
            assert_eq!(seen & m, 0);
            seen |= m;
        }
        assert_eq!(seen, 15);
    }
}

#[test]
fn shuffled_snapshot_with_nonadjacent_hives() {
    let mut dies = Topology::reference().unwrap().dies().clone();
    dies[0].pci_registry = Some("123".into());
    dies[0].accelerator_registry = Some("456".into());
    dies[0].budget_gib = 11.;
    dies[1].metal = 2;
    dies[2].metal = 1;
    dies.reverse();
    let t = Topology::new(dies.clone()).unwrap();
    assert_eq!(t.layouts()[1].masks, [5, 10]);
    assert_eq!(t.dies()[0].pci_registry.as_deref(), Some("123"));
    assert_eq!(t.dies()[0].accelerator_registry.as_deref(), Some("456"));
    let j = case("solo");
    let c = Config::default();
    let p = Planner::new(&j, &t, &c).unwrap();
    assert!(matches!(
        p.admit(5, 1),
        Err(Rejection::LimitingDie { metal: 0, .. })
    ));
    assert!(p.admit(10, 1).is_ok());
    assert_eq!(p.admit(3, 1).unwrap_err(), Rejection::IllegalMask);
    dies[0].hive = None;
    let missing = Topology::new(dies.clone()).unwrap();
    assert!(!missing.legal(10));
    assert!(missing.layouts().iter().all(|l| l.name != "2TP2"));
    dies[0].metal = dies[1].metal;
    assert!(Topology::new(dies).is_err());
}

#[test]
fn limiting_die_and_growth() {
    let mut dies = Topology::reference().unwrap().dies().clone();
    dies[0].budget_gib = 11.;
    let t = Topology::new(dies).unwrap();
    let mut c = Config::default();
    let mut j = case("solo");
    let p = Planner::new(&j, &t, &c).unwrap();
    assert!(p.admit(3, 1).is_err());
    assert!(p.admit(12, 1).is_ok());
    j[0].cap = 200 * K;
    let p = Planner::new(&j, &t, &c).unwrap();
    assert!(p.admit(8, 1).is_err());
    assert!(p.admit(12, 1).is_ok());
    assert!(!quality(None, 1.) && !quality(Some(0.2), 0.1));
    c.slots = 17;
    assert!(Planner::new(&j, &t, &c).is_err());
}

#[test]
fn nemo_boundaries() {
    let t = Topology::reference().unwrap();
    let mut c = Config::default();
    let mut j = case("deep");
    j[0].cap = 1;
    j[0].output = 1;
    for (mask, ki, next) in [
        (3, 128, Some(256)),
        (3, 256, None),
        (15, 256, Some(512)),
        (15, 512, Some(1024)),
        (15, 1024, None),
    ] {
        j[0].prompt = ki * K - 1;
        assert_eq!(
            Planner::new(&j, &t, &c)
                .unwrap()
                .admit(mask, 1)
                .unwrap()
                .pool_tokens,
            ki * K
        );
        j[0].prompt += 1;
        assert_eq!(
            Planner::new(&j, &t, &c)
                .unwrap()
                .admit(mask, 1)
                .ok()
                .map(|a| a.pool_tokens / K),
            next
        );
    }
    for (name, index, reserve, expected) in [
        ("code", 1, 2., false),
        ("code", 1, 1.5, true),
        ("overflow", 2, 1.5, false),
    ] {
        c.reserve = reserve;
        let j = case(name);
        let p = Planner::new(&j, &t, &c).unwrap();
        assert_eq!(
            p.solve(&p.layouts()[index], Policy::Milp)
                .unwrap()
                .plan
                .is_some(),
            expected
        );
    }
    assert!(
        Planner::new(&case("deep"), &t, &c)
            .unwrap()
            .column(15, 1)
            .unwrap()
            .held_beyond_64ki
    );
}

#[test]
fn blocking() {
    let j = case("burst");
    let t = Topology::reference().unwrap();
    let mut c = Config::default();
    let metrics = |cfg: &Config| {
        Planner::new(&j, &t, cfg)
            .unwrap()
            .column(15, 15)
            .unwrap()
            .metrics
    };
    let base = metrics(&c);
    close(base.max_ttft_s, 384.140324);
    c.bypass = true;
    let bypass = metrics(&c);
    close(bypass.max_ttft_s, 0.916060);
    close(bypass.max_gap_s, 1.759699);
    let p = Planner::new(&j, &t, &c).unwrap();
    let pair = p.verify(&p.layouts()[1], &[(3, 2), (12, 13)]).unwrap();
    assert!(bypass.score(&c) < pair.score_s && pair.metrics.max_gap_s <= 0.5);
    c.chunk = 131072;
    assert!(metrics(&c).max_gap_s > base.max_gap_s);
}

#[test]
fn fragmentation() {
    let j = case("packing");
    let t = Topology::reference().unwrap();
    let c = Config::default();
    let p = Planner::new(&j, &t, &c).unwrap();
    let pairs = &p.layouts()[1];
    assert_eq!(
        p.solve(pairs, Policy::Greedy).unwrap().status,
        Status::NoPlan
    );
    for policy in [Policy::Milp, Policy::Lookahead] {
        let o = p.solve(pairs, policy).unwrap();
        let plan = o.plan.unwrap();
        close(plan.score_s, 122.834642);
        assert!(plan.workers.iter().any(|x| x.set == 3));
        assert!(plan.workers.iter().any(|x| x.set == 4));
        if policy == Policy::Lookahead {
            assert!(o.attempts.iter().any(|a| a.stranded_job == Some(3)));
        }
    }
}

#[test]
fn relocation_repairs_two_partially_filled_pairs() {
    // The first three jobs spread as (3+2,3) in units of 42 Ki.
    // A single move allows (3+3,2+2+2) instead of stranding the last 2.
    let mut jobs = Vec::new();
    for n in [3, 3, 2, 2, 2] {
        jobs.push(Job {
            profile: Profile::Q,
            arrival: 0.,
            prompt: n * 512,
            output: 1,
            cap: n * (42 * K - 512),
            interactive: true,
        });
    }
    let t = Topology::reference().unwrap();
    let c = Config::default();
    let p = Planner::new(&jobs, &t, &c).unwrap();
    let pairs = &p.layouts()[1];
    assert!(p.solve(pairs, Policy::Greedy).unwrap().plan.is_none());
    let o = p.solve(pairs, Policy::Lookahead).unwrap();
    assert!(o.plan.is_some());
    assert_eq!(
        o.attempts
            .iter()
            .filter(|a| a.selected && a.relocation.is_some())
            .count(),
        1
    );
}

#[test]
fn exhaustive() {
    let t = Topology::reference().unwrap();
    let c = Config::default();
    let mut cells = 0;
    let mut infeasible = 0;
    for case in parse(CASES).unwrap() {
        let p = Planner::new(&case.jobs, &t, &c).unwrap();
        let mut solutions = Vec::new();
        for l in p.layouts() {
            cells += 1;
            let opt = p.exhaustive(l).unwrap();
            infeasible += usize::from(opt.is_none());
            for policy in [Policy::Greedy, Policy::Lookahead, Policy::Milp] {
                let o = p.solve(l, policy).unwrap();
                if policy == Policy::Milp || policy == Policy::Lookahead {
                    assert_eq!(o.plan.is_some(), opt.is_some());
                }
                if let Some(plan) = &o.plan {
                    let mut seen = vec![0; case.jobs.len()];
                    let mut metrics = Metrics::default();
                    for worker in &plan.workers {
                        assert!(l.masks.contains(&worker.mask));
                        let col = p.column(worker.mask, worker.set).unwrap();
                        metrics.merge(col.metrics);
                        for e in &worker.emissions {
                            seen[e.job - 1] += 1;
                        }
                    }
                    assert!(seen.iter().all(|&n| n == 1));
                    close(metrics.score(&c), plan.score_s);
                    assert!(plan.score_s + 1e-5 >= opt.unwrap());
                    if policy == Policy::Milp {
                        close(plan.score_s, opt.unwrap());
                    }
                }
                if policy == Policy::Milp {
                    solutions.push(o);
                }
            }
        }
        let winner = best(&solutions);
        let expected = match case.name.as_str() {
            "solo" | "code" | "deep" => Some("TP4"),
            "agents" => Some("4DP1"),
            "dual" | "stagger" => Some("TP2+2DP1"),
            "overflow" => None,
            _ => Some("2TP2"),
        };
        assert_eq!(winner.map(|o| o.layout), expected, "{}", case.name);
        if case.name == "stagger" {
            close(winner.unwrap().plan.as_ref().unwrap().score_s, 33.987971);
        }
    }
    assert_eq!((cells, infeasible), (60, 18));
}

#[test]
fn time_only_still_reports_first_and_gap() {
    let j = case("solo");
    let t = Topology::reference().unwrap();
    let c = Config {
        hol: 0.,
        ..Default::default()
    };
    let p = Planner::new(&j, &t, &c).unwrap();
    let plan = p
        .solve(&p.layouts()[2], Policy::Milp)
        .unwrap()
        .plan
        .unwrap();
    close(plan.score_s, 3.041411);
    close(plan.metrics.max_ttft_s, 1.202312);
    close(plan.metrics.max_gap_s, 0.029195);
}

#[test]
fn agents_sensitivity() {
    let j = case("agents");
    let t = Topology::reference().unwrap();
    for c in [
        Config {
            beta: 0.8,
            ..Default::default()
        },
        Config {
            dp_scale: 0.75,
            ..Default::default()
        },
    ] {
        let p = Planner::new(&j, &t, &c).unwrap();
        let outcomes: Vec<_> = p
            .layouts()
            .iter()
            .map(|l| p.solve(l, Policy::Milp).unwrap())
            .collect();
        assert_eq!(best(&outcomes).unwrap().layout, "2TP2");
    }
}
