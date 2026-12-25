use bellows_lab::{Config, Error, Job, Metrics, Planner, Profile, Rejection, Topology, parse};
use std::process::Command;

fn jobs(input: &str) -> Vec<Job> {
    parse(input).unwrap().remove(0).jobs
}

#[test]
fn malformed_csv() {
    for input in [
        "# empty",
        "a,Q",
        ",Q,0,1,1,1,I",
        "a b,Q,0,1,1,1,I",
        "a,X,0,1,1,1,I",
        "a,Q,NaN,1,1,1,I",
        "a,Q,inf,1,1,1,I",
        "a,Q,-1,1,1,1,I",
        "a,Q,0,0,1,1,I",
        "a,Q,0,1,0,1,I",
        "a,Q,0,1,2,1,I",
        "a,Q,0,1,1,1,X",
        "a,Q,0,18446744073709551615,1,1,I",
        "a,Q,0,1,1,2097153,I",
    ] {
        assert!(matches!(parse(input), Err(Error::Invalid(_))), "{input}");
    }
    assert!(matches!(
        parse(&"x,Q,0,1,1,1,I\n".repeat(9)),
        Err(Error::Limit(_))
    ));
    assert!(matches!(parse(&" ".repeat(1048577)), Err(Error::Limit(_))));
}

#[test]
fn input_limits_precede_enumeration() {
    let t = Topology::reference().unwrap();
    for bad in [-1., 0., 32.001, f64::NAN, f64::INFINITY] {
        let mut d = t.dies().clone();
        d[2].budget_gib = bad;
        assert!(Topology::new(d).is_err());
    }
    let mut j = jobs("x,Q,0,1,1,1,I");
    for c in [
        Config {
            chunk: 0,
            ..Default::default()
        },
        Config {
            slots: 0,
            ..Default::default()
        },
        Config {
            pair_scale: f64::NAN,
            ..Default::default()
        },
        Config {
            hol: f64::INFINITY,
            ..Default::default()
        },
        Config {
            discount: 1.,
            ..Default::default()
        },
        Config {
            beta: -0.1,
            ..Default::default()
        },
    ] {
        assert!(Planner::new(&j, &t, &c).is_err());
    }
    let c = Config::default();
    for cap in [usize::MAX, usize::MAX - 1] {
        j[0].cap = cap;
        assert!(matches!(Planner::new(&j,&t,&c),Err(Error::Invalid(s)) if s.contains("overflow")));
    }
    let heavy = jobs(&"a,N,0,1,9000,9000,I\n".repeat(8));
    assert!(matches!(Planner::new(&heavy, &t, &c), Err(Error::Limit(_))));
    let light = jobs(&"a,Q,0,1,1,1,I\n".repeat(8));
    assert!(
        Planner::new(&light, &t, &c)
            .unwrap()
            .column(15, 255)
            .is_ok()
    );
}

#[test]
fn pages_slots_sequence_and_future_reservations() {
    let j = jobs("x,Q,0,255,1,1,I\nx,Q,900,255,1,2,B");
    let t = Topology::reference().unwrap();
    let mut c = Config::default();
    let p = Planner::new(&j, &t, &c).unwrap();
    let a = p.admit(1, 3).unwrap();
    assert_eq!((a.reserved_tokens, a.pool_tokens), (768, 768));
    assert_eq!(a.charge_per_die_gib, 19. + 768. / 16384. + 0.125);
    assert_eq!(a.members[0].headroom_gib, 30. - a.charge_per_die_gib);
    c.sequence_limit = Some(257);
    assert!(Planner::new(&j, &t, &c).unwrap().admit(1, 3).is_ok());
    c.sequence_limit = Some(256);
    assert!(matches!(
        Planner::new(&j, &t, &c).unwrap().admit(1, 3),
        Err(Rejection::SequenceLimit { job: 2, .. })
    ));
    c.slots = 1;
    assert!(matches!(
        Planner::new(&j, &t, &c).unwrap().admit(1, 3),
        Err(Rejection::SlotLimit { .. })
    ));
}

#[test]
fn reject_mixed_profiles_and_invalid_witnesses() {
    let j = jobs("x,Q,0,1,1,1,I\nx,N,1,1,1,1,I");
    let t = Topology::reference().unwrap();
    let c = Config::default();
    let p = Planner::new(&j, &t, &c).unwrap();
    assert_eq!(p.admit(3, 3).unwrap_err(), Rejection::MixedProfiles);
    assert_eq!(p.admit(1, 2).unwrap_err(), Rejection::UnsupportedProfile);
    let l = &p.layouts()[1];
    for invalid in [
        vec![(3, 1)],
        vec![(3, 1), (12, 1)],
        vec![(3, 1), (3, 2)],
        vec![(1, 1), (12, 2)],
        vec![(3, 4)],
        vec![(3, 0)],
        vec![(12, 3)],
    ] {
        assert!(p.verify(l, &invalid).is_err());
    }
    let mut overlap = l.clone();
    overlap.masks = vec![3, 3];
    assert!(p.verify(&overlap, &[(3, 1), (3, 2)]).is_err());
}

fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x} vs {y}");
}

#[test]
fn idle_arrivals_full_first_round_and_actual_output() {
    let j = jobs("x,Q,5,1,1,256,I\nx,Q,10,1,1,512,I");
    let c = Config {
        discount: 0.,
        ..Default::default()
    };
    let t = Topology::reference().unwrap();
    let p = Planner::new(&j, &t, &c).unwrap();
    let plan = p.verify(&p.layouts()[0], &[(1, 3)]).unwrap();
    let service = 1. / 178. + 1. / (25.63 * 0.8_f64.powf(1. / 65536.));
    near(plan.metrics.max_ttft_s, service);
    near(plan.metrics.end_s, 10. + service);
    near(plan.output_tps, 2. / (10. + service));
    near(plan.workers[0].emissions[0].first_s, 5. + service);
    near(plan.metrics.max_gap_s, 0.);
}

#[test]
fn simultaneous_arrivals_stable_order_and_slowest_round() {
    let j = jobs("x,Q,0,1,2,2,I\nx,Q,0,2,1,1,I");
    let c = Config {
        discount: 0.,
        beta: 0.,
        ..Default::default()
    };
    let t = Topology::reference().unwrap();
    let p = Planner::new(&j, &t, &c).unwrap();
    let w = p.column(1, 3).unwrap();
    let first = 1. / 178. + 1. / (25.63 * 0.8_f64.powf(1. / 65536.));
    let gap = 2. / 178. + 2. / (25.63 * 0.8_f64.powf(2. / 65536.));
    near(w.emissions[0].first_s, first);
    near(w.emissions[1].first_s, first + gap);
    near(w.metrics.max_gap_s, gap);
    near(w.metrics.max_ttft_s, first + gap);
}

#[test]
fn background_only_excludes_interactive_maxima() {
    let j = jobs("x,N,3,10,2,2,B");
    let c = Config::default();
    let t = Topology::reference().unwrap();
    let p = Planner::new(&j, &t, &c).unwrap();
    let w = p.column(3, 1).unwrap();
    assert!(w.emissions[0].max_gap_s > 0.);
    assert_eq!(
        w.metrics,
        Metrics {
            end_s: w.emissions[0].last_s,
            ..Default::default()
        }
    );
    assert_eq!(w.admission.profile, Profile::N);
}

#[test]
fn cli_json_and_bad_arguments() {
    let run = |command: &str, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bellows-lab"))
            .args([command, "fixtures/cases.csv"])
            .args(args)
            .output()
            .unwrap()
    };
    for args in [
        ["--chunk", "0"],
        ["--budgets", "1,2"],
        ["--beta", "NaN"],
        ["--other", "1"],
    ] {
        let r = run("replay", &args);
        assert!(!r.status.success() && r.stdout.is_empty());
        assert!(String::from_utf8_lossy(&r.stderr).starts_with("bellows-lab:"));
    }
    let r = run("inspect", &["--case", "packing", "--layout", "2TP2"]);
    assert!(r.status.success());
    let json: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(json["topology"]["dies"][3]["hive"], "9354473006829883129");
    assert_eq!(json["outcomes"][0]["status"], "no_plan");
    assert_eq!(json["outcomes"][2]["status"], "modeled");
    assert_eq!(
        json["rejected_columns"][0]["rejection"]["reason"],
        "mixed_profiles"
    );
}
