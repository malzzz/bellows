use bellows_ctl::{
    AdmissionChannel, AdmissionError, AdmissionRequest, CapacityConfig, CapacityPool,
    ControlChannel, ControlCommand, ControlEvent, ControlPriority, ENVELOPE_VERSION,
    ExpectedTarget, HttpWorkerClient, LLAMA_STATE_SEQ_FLAGS_NONE, LayoutGeometry, LeaseError,
    MockWorker, PowerThermalBudget, RequestClass, RestorePolicy, SaveEnvelopeMeta, SchedulerConfig,
    SessionPhase, StopReason, TelemetryDecision, ThermalStopPolicy, TransferReceipt,
    WorkerEndpoint, WorkerScheduler, ZERO_DIGEST, digest_to_hex, sha256_bytes,
};
use bellows_hw::{SafetyLimits, SmcTelemetry, VegaDieTelemetry};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::net::UnixListener;
use std::panic;
use std::thread;
use std::time::Duration;

fn healthy_smc(rail_w: f64, temp_c: f64) -> SmcTelemetry {
    SmcTelemetry {
        pdtr_w: Some(rail_w),
        pstr_w: Some(rail_w),
        pg0r_w: Some(rail_w * 0.4),
        pg2r_w: Some(rail_w * 0.4),
        tg0d_c: Some(temp_c),
        tg1d_c: Some(temp_c - 3.0),
        tg2d_c: None,
        tg3d_c: Some(temp_c - 1.0),
        tg4d_c: Some(temp_c - 4.0),
        tg2p_c: Some(temp_c - 2.0),
        tg3p_c: Some(temp_c - 2.0),
        tg4p_c: Some(temp_c - 2.0),
        tg6p_c: Some(temp_c - 2.0),
        f0ac_rpm: Some(900.0),
        f1ac_rpm: Some(900.0),
        f2ac_rpm: Some(900.0),
    }
}

fn healthy_dies(free_gib: u64) -> Vec<VegaDieTelemetry> {
    let free_bytes = free_gib * (1u64 << 30);
    [
        "0x0000000100000c47",
        "0x0000000100000c3e",
        "0x0000000100000c46",
        "0x0000000100000c41",
    ]
    .iter()
    .enumerate()
    .map(|(i, id)| VegaDieTelemetry {
        registry_id_dec: 0x100000c40 + i as u64,
        registry_id_hex: (*id).to_string(),
        in_use_vram_bytes: Some(8 * (1u64 << 30)),
        vram_free_bytes: Some(free_bytes),
        orphaned_reusable_vram_bytes: Some(0),
        device_utilization_pct: Some(50),
        core_clock_mhz: Some(0),
        mem_clock_mhz: Some(0),
        total_power_w: Some(0),
        temperature_c: Some(0),
        gpu_activity_pct: Some(50),
    })
    .collect()
}

fn mock_target(
    tp_width: u32,
    backend: &str,
    ckpt: &[u8],
    tok: &[u8],
    type_k: i32,
) -> ExpectedTarget {
    ExpectedTarget {
        checkpoint_sha256: sha256_bytes(ckpt),
        tokenizer_sha256: sha256_bytes(tok),
        geometry: LayoutGeometry {
            arch: "nemochonk".to_string(),
            backend_kind: backend.to_string(),
            n_layer: 40,
            n_embd: 3072,
            n_head: 24,
            n_head_kv: 4,
            n_embd_k_gqa: 512,
            n_embd_v_gqa: 512,
            n_ctx_train: 131072,
            n_ctx_slot: 16384,
            type_k,
            type_v: type_k,
            n_swa: 0,
            n_rs_seq: 0,
            n_state_cells: 0,
            source_tp_width: tp_width,
            state_flags: LLAMA_STATE_SEQ_FLAGS_NONE,
        },
        is_recurrent: false,
        is_hybrid: true,
        kv_unified: true,
        has_draft: false,
        n_vocab: 131072,
    }
}

fn make_request(
    session_id: u64,
    class: RequestClass,
    prompt_len: usize,
    max_tokens: u32,
    rng_seed: u32,
    preferred_worker: Option<&str>,
) -> AdmissionRequest {
    let prompt_tokens = (0..prompt_len)
        .map(|i| 100 + ((session_id as i32 * 31 + i as i32) % 1000))
        .collect();
    AdmissionRequest {
        session_id,
        branch_id: 0,
        class,
        prompt_tokens,
        max_tokens,
        rng_seed,
        sampler_config_sha256: sha256_bytes(b"temp=0.7"),
        estimated_power_watts: 180.0,
        preferred_worker: preferred_worker.map(str::to_string),
    }
}

fn cap_cfg(worker_id: &str, max_slots: u32, max_kv_pages: u32) -> CapacityConfig {
    CapacityConfig {
        worker_id: worker_id.to_string(),
        max_slots,
        max_kv_pages,
        page_size_tokens: 256,
        power_thermal: PowerThermalBudget::default(),
    }
}

#[test]
fn dual_channels_control_never_blocks_behind_full_admission() {
    let admission = AdmissionChannel::new(2);
    let control = ControlChannel::<ControlCommand>::new();

    // Saturate admission queue completely.
    assert!(
        admission
            .try_submit(make_request(1, RequestClass::Background, 64, 8, 1, None))
            .is_ok()
    );
    assert!(
        admission
            .try_submit(make_request(2, RequestClass::Background, 64, 8, 2, None))
            .is_ok()
    );
    assert!(admission.is_full());
    assert_eq!(
        admission
            .try_submit(make_request(3, RequestClass::Background, 64, 8, 3, None))
            .unwrap_err()
            .0,
        AdmissionError::QueueFull
    );

    // Control commands from a background thread MUST succeed immediately without blocking.
    let ctl_clone = control.clone();
    let handle = thread::spawn(move || {
        ctl_clone
            .send(ControlCommand::Resume {
                session_id: 9,
                target_worker: None,
                policy: None,
            })
            .expect("resume");
        ctl_clone
            .send(ControlCommand::Cancel {
                session_id: 2,
                reason: "client disconnect".to_string(),
            })
            .expect("cancel");
        ctl_clone
            .send(ControlCommand::ThermalPowerStop {
                reason: "TG0D=83C".to_string(),
                violations: Vec::new(),
            })
            .expect("thermal stop");
        ctl_clone.send(ControlCommand::Shutdown).expect("shutdown");
    });
    handle.join().expect("control thread must never block");

    let drained = control.drain_prioritized();
    assert_eq!(drained.len(), 4);
    assert!(matches!(drained[0], ControlCommand::Shutdown));
    assert!(matches!(
        drained[1],
        ControlCommand::ThermalPowerStop { .. }
    ));
    assert!(matches!(
        drained[2],
        ControlCommand::Cancel { session_id: 2, .. }
    ));
    assert!(matches!(
        drained[3],
        ControlCommand::Resume { session_id: 9, .. }
    ));
    assert!(ControlPriority::Shutdown > ControlPriority::ThermalPowerStop);
    assert!(ControlPriority::ThermalPowerStop > ControlPriority::Cancel);
}

#[test]
fn raii_lease_atomic_release_on_drop_panic_and_applesmc_hysteresis() {
    let pool = CapacityPool::new(CapacityConfig {
        worker_id: "w0".to_string(),
        max_slots: 2,
        max_kv_pages: 10,
        page_size_tokens: 256,
        power_thermal: PowerThermalBudget {
            hard_limits: SafetyLimits::default(),
            soft_admit_max_power_w: 1000.0,
            soft_admit_max_temp_c: 76.0,
            cool_resume_power_w: 750.0,
            cool_resume_temp_c: 68.0,
            max_reserved_power_w: 500.0,
        },
    });

    // Atomic failure when power exceeds budget leaves slots & KV untouched.
    assert!(matches!(
        pool.try_acquire(4, 600.0, None),
        Err(LeaseError::InsufficientPowerBudget { .. })
    ));
    assert_eq!(pool.snapshot().active_slots, 0);
    assert_eq!(pool.snapshot().reserved_kv_pages, 0);

    // Acquire and panic unwind -> Drop MUST release all resources cleanly.
    let pool_for_panic = pool.clone();
    let res = panic::catch_unwind(move || {
        let mut lease = pool_for_panic.try_acquire(3, 200.0, None).expect("acquire");
        lease.try_grow_kv_pages(2).expect("grow");
        assert_eq!(lease.kv_pages(), 5);
        assert_eq!(pool_for_panic.snapshot().active_slots, 1);
        panic!("simulated handler panic");
    });
    assert!(res.is_err());
    let snap = pool.snapshot();
    assert_eq!(snap.active_slots, 0);
    assert_eq!(snap.reserved_kv_pages, 0);
    assert!((snap.reserved_power_w - 0.0).abs() < 1e-6);
    assert_eq!(snap.peak_kv_pages, 5);

    // Soft throttle blocks new admissions without latching hard stop.
    assert!(matches!(
        pool.observe_telemetry(&healthy_smc(1050.0, 72.0), &healthy_dies(20)),
        TelemetryDecision::SoftThrottle { .. }
    ));
    assert!(matches!(
        pool.try_acquire(1, 100.0, None),
        Err(LeaseError::SoftThermalThrottle(_))
    ));
    assert_eq!(
        pool.observe_telemetry(&healthy_smc(600.0, 65.0), &healthy_dies(20)),
        TelemetryDecision::Healthy
    );
    let _ok = pool.try_acquire(1, 100.0, None).expect("healthy acquire");

    // Hard AppleSMC stop (83 C >= 82 C) latches until cooled below hysteresis (68 C / 750 W).
    assert!(matches!(
        pool.observe_telemetry(&healthy_smc(900.0, 83.0), &healthy_dies(20)),
        TelemetryDecision::HardStop { .. }
    ));
    assert!(matches!(
        pool.try_acquire(1, 100.0, None),
        Err(LeaseError::ThermalPowerStopped(_))
    ));
    // Still too warm (72 C > 68 C hysteresis ceiling) -> rejected.
    assert!(
        pool.try_clear_thermal_stop(&healthy_smc(500.0, 72.0), &healthy_dies(20))
            .is_err()
    );
    // Cooled below hysteresis (65 C, 500 W, >2.25 GiB free) -> clears cleanly.
    pool.try_clear_thermal_stop(&healthy_smc(500.0, 65.0), &healthy_dies(20))
        .expect("cooled resume");
    assert!(pool.try_acquire(1, 100.0, None).is_ok());
}

#[test]
fn suspend_to_ram_frees_slot_for_interactive_and_resumes_bit_exact() {
    let target = mock_target(4, "metal", b"ckpt-a", b"tok-a", 1);

    // Reference continuous run (session 10 runs uninterrupted to 8 decoded tokens).
    let mut ref_sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 128,
        ..SchedulerConfig::default()
    });
    ref_sched.register_worker(
        MockWorker::new("w-tp4", target.clone(), 1),
        cap_cfg("w-tp4", 1, 64),
    );
    ref_sched
        .submit_admission(make_request(
            10,
            RequestClass::Background,
            256,
            8,
            4242,
            None,
        ))
        .expect("submit ref");
    for _ in 0..16 {
        ref_sched.tick();
    }
    let ref_tokens = ref_sched.session(10).unwrap().decoded_tokens.clone();
    assert_eq!(ref_tokens.len(), 8);
    assert_eq!(
        ref_sched.session(10).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );

    // Candidate run with 1-slot worker:
    // - Session 10 starts prefill (2 chunks of 128 -> y0), decodes 2 more tokens (3 total).
    // - Interactive session 20 arrives while slot is occupied (deferred).
    // - Control command suspends session 10 to host RAM -> releases RAII slot/KV/power lease!
    // - Interactive session 20 immediately claims the freed slot and completes.
    // - Session 10 resumes from S1 host-RAM envelope and finishes all 8 tokens BIT-EXACT.
    let mut sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 128,
        ..SchedulerConfig::default()
    });
    sched.register_worker(MockWorker::new("w-tp4", target, 1), cap_cfg("w-tp4", 1, 64));
    sched
        .submit_admission(make_request(
            10,
            RequestClass::Background,
            256,
            8,
            4242,
            None,
        ))
        .expect("submit bg");
    // 2 prefill ticks (y0 emitted on tick 2) + 2 decode ticks = 3 decoded tokens.
    for _ in 0..4 {
        sched.tick();
    }
    assert_eq!(sched.session(10).unwrap().decoded_tokens.len(), 3);

    // Submit interactive request (cannot fit on 1-slot worker yet) and suspend session 10.
    sched
        .submit_admission(make_request(20, RequestClass::Interactive, 64, 4, 99, None))
        .expect("submit interactive");
    sched
        .send_control(ControlCommand::Suspend {
            session_id: 10,
            envelope_id: Some("bg-s10".to_string()),
        })
        .expect("suspend");
    sched.tick();

    assert!(matches!(
        sched.session(10).unwrap().phase,
        SessionPhase::Suspended { .. }
    ));
    assert!(sched.session(10).unwrap().lease.is_none());
    assert!(sched.session(20).unwrap().is_active());

    // Finish interactive session 20.
    for _ in 0..16 {
        sched.tick();
    }
    assert_eq!(
        sched.session(20).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
    assert_eq!(sched.capacity_snapshots()[0].active_slots, 0);

    // Resume session 10 from S1 envelope and complete remaining 5 tokens.
    sched
        .send_control(ControlCommand::Resume {
            session_id: 10,
            target_worker: Some("w-tp4".to_string()),
            policy: None,
        })
        .expect("resume");
    for _ in 0..10 {
        sched.tick();
    }

    let resumed_tokens = sched.session(10).unwrap().decoded_tokens.clone();
    assert_eq!(resumed_tokens, ref_tokens);
    assert_eq!(sched.counters().suspends_completed, 1);
    assert_eq!(sched.counters().resumes_completed, 1);
    assert_eq!(sched.capacity_snapshots()[0].active_slots, 0);
    assert_eq!(sched.capacity_snapshots()[0].reserved_kv_pages, 0);
}

#[test]
fn branching_replay_avoids_reprefill_and_diverges_by_seed() {
    let target = mock_target(4, "metal", b"ckpt-a", b"tok-a", 1);
    let mut sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 256,
        ..SchedulerConfig::default()
    });
    sched.register_worker(MockWorker::new("w0", target, 2), cap_cfg("w0", 2, 64));
    sched
        .submit_admission(make_request(
            1,
            RequestClass::Interactive,
            256,
            6,
            100,
            None,
        ))
        .expect("submit");
    sched.tick(); // 1 prefill call -> produces y0
    assert_eq!(sched.worker_client("w0").unwrap().prefill_calls, 1);

    sched
        .send_control(ControlCommand::Suspend {
            session_id: 1,
            envelope_id: Some("root-s1".to_string()),
        })
        .expect("suspend");
    sched.tick();

    // Branch two independent continuations from the single suspended prefix envelope.
    sched
        .send_control(ControlCommand::Branch {
            source_session_id: 1,
            new_session_id: 2,
            new_branch_id: 1,
            new_max_tokens: Some(6),
            new_rng_seed: Some(111),
        })
        .expect("branch 1");
    sched
        .send_control(ControlCommand::Branch {
            source_session_id: 1,
            new_session_id: 3,
            new_branch_id: 2,
            new_max_tokens: Some(6),
            new_rng_seed: Some(222),
        })
        .expect("branch 2");
    sched.tick();

    let events = sched.take_events();
    let parents: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            ControlEvent::Branched {
                parent_envelope_sha256,
                ..
            } => Some(*parent_envelope_sha256),
            _ => None,
        })
        .collect();
    assert_eq!(parents.len(), 2);
    assert_eq!(parents[0], parents[1]);
    assert_ne!(parents[0], ZERO_DIGEST);

    sched
        .send_control(ControlCommand::Resume {
            session_id: 2,
            target_worker: Some("w0".to_string()),
            policy: None,
        })
        .expect("resume b1");
    sched
        .send_control(ControlCommand::Resume {
            session_id: 3,
            target_worker: Some("w0".to_string()),
            policy: None,
        })
        .expect("resume b2");
    for _ in 0..10 {
        sched.tick();
    }

    // Zero additional prefill calls occurred for either branch!
    assert_eq!(sched.worker_client("w0").unwrap().prefill_calls, 1);
    let t2 = &sched.session(2).unwrap().decoded_tokens;
    let t3 = &sched.session(3).unwrap().decoded_tokens;
    assert_eq!(t2.len(), 6);
    assert_eq!(t3.len(), 6);
    assert_eq!(t2[0], t3[0]); // shared y0 from parent
    assert_ne!(t2[1..], t3[1..]); // diverged deterministically by seed
    assert_eq!(sched.counters().branches_created, 2);
}

#[test]
fn multi_worker_handoff_cross_tp_succeeds_and_incompatible_fails_closed() {
    let tgt_tp4 = mock_target(4, "metal", b"ckpt-nemo", b"tok-nemo", 1);
    let tgt_tp2 = mock_target(2, "metal", b"ckpt-nemo", b"tok-nemo", 1);
    let tgt_bad_ckpt = mock_target(2, "metal", b"ckpt-other", b"tok-nemo", 1);
    let tgt_bad_tok = mock_target(2, "metal", b"ckpt-nemo", b"tok-other", 1);
    let tgt_bad_kv = mock_target(2, "metal", b"ckpt-nemo", b"tok-nemo", 8);
    let tgt_bad_be = mock_target(2, "cpu", b"ckpt-nemo", b"tok-nemo", 1);

    let mut sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 128,
        ..SchedulerConfig::default()
    });
    sched.register_worker(
        MockWorker::new("w-tp4", tgt_tp4, 2),
        cap_cfg("w-tp4", 2, 64),
    );
    sched.register_worker(
        MockWorker::new("w-tp2", tgt_tp2, 2),
        cap_cfg("w-tp2", 2, 64),
    );
    sched.register_worker(
        MockWorker::new("w-bad-ckpt", tgt_bad_ckpt, 2),
        cap_cfg("w-bad-ckpt", 2, 64),
    );
    sched.register_worker(
        MockWorker::new("w-bad-tok", tgt_bad_tok, 2),
        cap_cfg("w-bad-tok", 2, 64),
    );
    sched.register_worker(
        MockWorker::new("w-bad-kv", tgt_bad_kv, 2),
        cap_cfg("w-bad-kv", 2, 64),
    );
    sched.register_worker(
        MockWorker::new("w-bad-be", tgt_bad_be, 2),
        cap_cfg("w-bad-be", 2, 64),
    );

    sched
        .submit_admission(make_request(
            5,
            RequestClass::Interactive,
            128,
            16,
            777,
            Some("w-tp4"),
        ))
        .expect("submit");
    sched.tick(); // prefill + y0 on w-tp4
    sched.tick(); // 1 decode on w-tp4
    assert_eq!(
        sched.session(5).unwrap().active_location(),
        Some(("w-tp4", 0))
    );

    // Every incompatible target must fail closed, preserving session 5 on w-tp4 untouched.
    for bad in ["w-bad-ckpt", "w-bad-tok", "w-bad-kv", "w-bad-be"] {
        sched
            .send_control(ControlCommand::Handoff {
                session_id: 5,
                target_worker: bad.to_string(),
                policy: None,
            })
            .expect("handoff bad");
        sched.tick();
        assert_eq!(
            sched.session(5).unwrap().active_location(),
            Some(("w-tp4", 0))
        );
        assert_eq!(sched.worker_client(bad).unwrap().restore_calls, 0);
    }
    assert_eq!(sched.counters().handoffs_failed_validation, 4);

    // Corrupt saved payload from source must also fail closed without mutating w-tp2.
    sched
        .worker_client_mut("w-tp4")
        .unwrap()
        .faults
        .corrupt_saved_payload = true;
    sched
        .send_control(ControlCommand::Handoff {
            session_id: 5,
            target_worker: "w-tp2".to_string(),
            policy: None,
        })
        .expect("corrupt handoff");
    sched.tick();
    assert_eq!(sched.worker_client("w-tp2").unwrap().restore_calls, 0);
    assert_eq!(sched.counters().handoffs_failed_validation, 5);
    sched
        .worker_client_mut("w-tp4")
        .unwrap()
        .faults
        .corrupt_saved_payload = false;

    // Clean TP4 -> TP2 handoff succeeds and releases w-tp4's RAII lease immediately.
    sched
        .send_control(ControlCommand::Handoff {
            session_id: 5,
            target_worker: "w-tp2".to_string(),
            policy: None,
        })
        .expect("good handoff");
    sched.tick();
    assert_eq!(
        sched.session(5).unwrap().active_location(),
        Some(("w-tp2", 0))
    );
    assert_eq!(sched.counters().handoffs_completed, 1);
    let snaps = sched.capacity_snapshots();
    let tp4_snap = snaps.iter().find(|s| s.worker_id == "w-tp4").unwrap();
    let tp2_snap = snaps.iter().find(|s| s.worker_id == "w-tp2").unwrap();
    assert_eq!(tp4_snap.active_slots, 0);
    assert_eq!(tp2_snap.active_slots, 1);

    for _ in 0..16 {
        sched.tick();
    }
    assert_eq!(
        sched.session(5).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
}

#[test]
fn applesmc_thermal_stop_suspends_behind_full_admission_and_resumes_after_cooldown() {
    let target = mock_target(4, "metal", b"ckpt-a", b"tok-a", 1);
    let mut sched = WorkerScheduler::new(SchedulerConfig {
        admission_capacity: 2,
        prefill_chunk_tokens: 128,
        thermal_stop_policy: ThermalStopPolicy::SuspendToRam,
        ..SchedulerConfig::default()
    });
    sched.register_worker(MockWorker::new("w0", target, 1), cap_cfg("w0", 1, 64));

    // Start session 1 active, then fill admission channel to capacity (sessions 2 & 3).
    sched
        .submit_admission(make_request(1, RequestClass::Background, 128, 6, 11, None))
        .expect("s1");
    sched.tick();
    sched.tick();
    assert!(sched.session(1).unwrap().is_active());

    sched
        .submit_admission(make_request(2, RequestClass::Background, 64, 4, 22, None))
        .expect("s2");
    sched
        .submit_admission(make_request(3, RequestClass::Background, 64, 4, 33, None))
        .expect("s3");
    assert!(sched.admission_channel().is_full());
    assert!(
        sched
            .submit_admission(make_request(4, RequestClass::Background, 64, 4, 44, None))
            .is_err()
    );

    // Cancel queued session 3 AND inject an 83.5 C / 1140 W AppleSMC violation behind full queue.
    sched
        .send_control(ControlCommand::Cancel {
            session_id: 3,
            reason: "user cancel behind full queue".to_string(),
        })
        .expect("cancel s3");
    let dec = sched.observe_telemetry(&healthy_smc(1140.0, 83.5), &healthy_dies(20));
    assert!(matches!(dec, TelemetryDecision::HardStop { .. }));

    sched.tick();
    assert!(sched.is_thermal_stopped());
    assert!(matches!(
        sched.session(1).unwrap().phase,
        SessionPhase::Suspended { .. }
    ));
    assert_eq!(sched.capacity_snapshots()[0].active_slots, 0);
    assert_eq!(sched.capacity_snapshots()[0].reserved_kv_pages, 0);
    assert_eq!(sched.counters().thermal_stops_triggered, 1);
    assert_eq!(sched.counters().cancellations_queued, 1);

    // Premature resume at 75 C rejected.
    sched
        .send_control(ControlCommand::ThermalPowerResume {
            smc: healthy_smc(600.0, 75.0),
            dies: healthy_dies(20),
        })
        .expect("warm resume");
    sched.tick();
    assert!(sched.is_thermal_stopped());

    // Cooled resume at 64 C / 360 W succeeds, then resume session 1 and drain session 2.
    sched
        .send_control(ControlCommand::ThermalPowerResume {
            smc: healthy_smc(360.0, 64.0),
            dies: healthy_dies(20),
        })
        .expect("cool resume");
    sched
        .send_control(ControlCommand::Resume {
            session_id: 1,
            target_worker: Some("w0".to_string()),
            policy: None,
        })
        .expect("resume s1");
    for _ in 0..16 {
        sched.tick();
    }
    assert!(!sched.is_thermal_stopped());
    assert_eq!(
        sched.session(1).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
    assert_eq!(
        sched.session(2).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
    assert!(sched.session(3).is_none()); // cancelled while queued!
}

fn serve_one_http(mut stream: impl Read + Write, response_json: &str) {
    let mut reader = BufReader::new(&mut stream);
    let mut req_line = String::new();
    let _ = reader.read_line(&mut req_line);
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap_or(0);
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    if content_len > 0 {
        let mut body = vec![0u8; content_len];
        let _ = reader.read_exact(&mut body);
    }
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        response_json.len(),
        response_json
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

#[test]
fn http_worker_client_tcp_and_unix_socket_discovery_and_s1_roundtrip() {
    let ckpt = digest_to_hex(&sha256_bytes(b"ckpt-http"));
    let tok = digest_to_hex(&sha256_bytes(b"tok-http"));
    let env_sha = digest_to_hex(&sha256_bytes(b"env-bytes"));
    let prompt_dig = digest_to_hex(&sha256_bytes(b"prompt-toks"));

    let props_json = serde_json::json!({
        "total_slots": 4,
        "s1_target": {
            "version": ENVELOPE_VERSION,
            "checkpoint_sha256": ckpt,
            "tokenizer_sha256": tok,
            "arch": "nemochonk",
            "backend_kind": "metal",
            "n_layer": 40,
            "n_embd": 3072,
            "n_head": 24,
            "n_head_kv": 4,
            "n_embd_k_gqa": 512,
            "n_embd_v_gqa": 512,
            "n_ctx_train": 131072,
            "n_ctx_slot": 16384,
            "type_k": 1,
            "type_v": 1,
            "n_swa": 0,
            "n_rs_seq": 0,
            "source_tp_width": 4,
            "is_recurrent": false,
            "is_hybrid": true,
            "kv_unified": true,
            "has_draft": false,
            "n_vocab": 131072
        }
    })
    .to_string();
    let health_json = r#"{"status":"ok","slots_idle":3,"slots_processing":1}"#.to_string();
    let save_json = serde_json::json!({
        "id_slot": 0,
        "filename": "env-ram-1",
        "n_saved": 64,
        "n_written": 4096,
        "s1": {
            "envelope_id": "env-ram-1",
            "envelope_sha256": env_sha,
            "prompt_token_digest": prompt_dig
        }
    })
    .to_string();
    let restore_json = serde_json::json!({
        "id_slot": 0,
        "filename": "env-ram-1",
        "n_restored": 64,
        "n_read": 4096,
        "s1": {
            "envelope_id": "env-ram-1",
            "envelope_sha256": env_sha,
            "prompt_token_digest": prompt_dig
        }
    })
    .to_string();
    let erase_json = r#"{"id_slot":0,"n_erased":64}"#.to_string();

    // 1) TCP loopback test
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap().to_string();
    let responses = vec![
        props_json.clone(),
        health_json.clone(),
        save_json,
        restore_json,
        erase_json,
    ];
    let srv = thread::spawn(move || {
        for body in responses {
            let (stream, _) = listener.accept().expect("accept");
            serve_one_http(stream, &body);
        }
    });

    let client =
        HttpWorkerClient::discover("tcp-w", WorkerEndpoint::Tcp(addr), Duration::from_secs(5))
            .expect("discover tcp");
    assert_eq!(client.expected_target().geometry.arch, "nemochonk");
    assert_eq!(client.expected_target().geometry.source_tp_width, 4);

    let health = client.check_health().expect("health");
    assert!(health.ready);
    assert_eq!(health.slots_idle, 3);

    let meta = SaveEnvelopeMeta {
        receipt: TransferReceipt {
            session_id: 1,
            branch_id: 0,
            n_prompt_tokens: 64,
            n_decoded_tokens: 0,
            pos_next: 64,
            y0: -1,
            stop_reason: StopReason::None,
            rng_seed: 42,
            rng_step: 0,
            sampler_config_sha256: ZERO_DIGEST,
        },
        has_y0: false,
        finished: false,
        parent_envelope_sha256: ZERO_DIGEST,
    };
    let saved = client
        .save_slot_s1(0, true, "env-ram-1", &meta)
        .expect("save s1");
    assert_eq!(saved.n_tokens, 64);
    assert_eq!(saved.envelope_sha256, env_sha);

    let restored = client
        .restore_slot_s1(0, true, "env-ram-1", &RestorePolicy::default())
        .expect("restore s1");
    assert_eq!(restored.n_tokens, 64);
    client.erase_slot_s1(0).expect("erase s1");
    srv.join().expect("tcp server join");

    // 2) Unix domain socket test
    #[cfg(unix)]
    {
        let sock_path =
            std::env::temp_dir().join(format!("bellows-ctl-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        let ulistener = UnixListener::bind(&sock_path).expect("bind unix");
        let p_json = props_json;
        let h_json = health_json;
        let usrv = thread::spawn(move || {
            for body in [p_json, h_json] {
                let (stream, _) = ulistener.accept().expect("accept unix");
                serve_one_http(stream, &body);
            }
        });

        let uclient = HttpWorkerClient::discover(
            "unix-w",
            WorkerEndpoint::Unix(sock_path.clone()),
            Duration::from_secs(5),
        )
        .expect("discover unix");
        assert_eq!(uclient.expected_target().geometry.backend_kind, "metal");
        assert!(uclient.check_health().expect("unix health").ready);
        usrv.join().expect("unix server join");
        let _ = std::fs::remove_file(&sock_path);
    }
}

#[test]
fn mid_prefill_suspend_resume_handoff_and_thermal_stop_stay_bit_exact() {
    let tgt_tp4 = mock_target(4, "metal", b"ckpt-mid", b"tok-mid", 1);
    let tgt_tp2 = mock_target(2, "metal", b"ckpt-mid", b"tok-mid", 1);

    // Reference continuous run: 384-token prompt in 128-token chunks -> 6 decoded tokens.
    let mut ref_sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 128,
        ..SchedulerConfig::default()
    });
    ref_sched.register_worker(
        MockWorker::new("w-tp4", tgt_tp4.clone(), 1),
        cap_cfg("w-tp4", 1, 64),
    );
    ref_sched
        .submit_admission(make_request(
            1,
            RequestClass::Background,
            384,
            6,
            9001,
            None,
        ))
        .expect("ref submit");
    for _ in 0..16 {
        ref_sched.tick();
    }
    let ref_tokens = ref_sched.session(1).unwrap().decoded_tokens.clone();
    assert_eq!(ref_tokens.len(), 6);

    // Candidate run:
    // 1) Tick 1: prefill first 128/384 tokens on w-tp4.
    // 2) ThermalPowerStop mid-prefill -> suspends at 128/384 into RAM!
    // 3) Cooldown -> Resume onto w-tp2 (cross-TP mid-prefill resume!).
    // 4) Tick: prefill second 128/384 (256/384) on w-tp2.
    // 5) Mid-prefill live Handoff w-tp2 -> w-tp4 at 256/384!
    // 6) Finish final 128 prefill + 6 decoded tokens -> MUST match ref_tokens bit-exact!
    let mut sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 128,
        thermal_stop_policy: ThermalStopPolicy::SuspendToRam,
        ..SchedulerConfig::default()
    });
    sched.register_worker(
        MockWorker::new("w-tp4", tgt_tp4, 1),
        cap_cfg("w-tp4", 1, 64),
    );
    sched.register_worker(
        MockWorker::new("w-tp2", tgt_tp2, 1),
        cap_cfg("w-tp2", 1, 64),
    );

    sched
        .submit_admission(make_request(
            1,
            RequestClass::Background,
            384,
            6,
            9001,
            Some("w-tp4"),
        ))
        .expect("submit");
    sched.tick(); // 128/384 prefilled
    assert_eq!(sched.session(1).unwrap().prompt_processed, 128);

    // Thermal stop mid-prefill!
    let dec = sched.observe_telemetry(&healthy_smc(1150.0, 84.0), &healthy_dies(20));
    assert!(matches!(dec, TelemetryDecision::HardStop { .. }));
    sched.tick();
    assert!(matches!(
        sched.session(1).unwrap().phase,
        SessionPhase::Suspended { .. }
    ));

    // Cooldown and resume onto w-tp2 mid-prefill.
    sched
        .send_control(ControlCommand::ThermalPowerResume {
            smc: healthy_smc(350.0, 62.0),
            dies: healthy_dies(20),
        })
        .expect("cool resume");
    sched
        .send_control(ControlCommand::Resume {
            session_id: 1,
            target_worker: Some("w-tp2".to_string()),
            policy: None,
        })
        .expect("resume mid-prefill");
    sched.tick(); // resumes on w-tp2 and prefills chunk 2 (256/384)
    assert_eq!(
        sched.session(1).unwrap().active_location(),
        Some(("w-tp2", 0))
    );
    assert_eq!(sched.session(1).unwrap().prompt_processed, 256);

    // Live mid-prefill handoff w-tp2 -> w-tp4.
    sched
        .send_control(ControlCommand::Handoff {
            session_id: 1,
            target_worker: "w-tp4".to_string(),
            policy: None,
        })
        .expect("mid-prefill handoff");
    for _ in 0..16 {
        sched.tick();
    }
    assert_eq!(
        sched.session(1).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
    assert_eq!(sched.session(1).unwrap().decoded_tokens, ref_tokens);
}

#[test]
fn multi_worker_resume_fallback_fifo_draining_and_atomic_thermal_resume() {
    let target = mock_target(2, "metal", b"ckpt-mw", b"tok-mw", 1);
    let mut sched = WorkerScheduler::new(SchedulerConfig {
        prefill_chunk_tokens: 128,
        ..SchedulerConfig::default()
    });
    // w0 has stricter cool_resume_temp (70C), w1 has stricter cool_resume_temp (65C).
    let mut cfg0 = cap_cfg("w0", 1, 64);
    cfg0.power_thermal.cool_resume_temp_c = 70.0;
    let mut cfg1 = cap_cfg("w1", 1, 64);
    cfg1.power_thermal.cool_resume_temp_c = 65.0;
    sched.register_worker(MockWorker::new("w0", target.clone(), 1), cfg0);
    sched.register_worker(MockWorker::new("w1", target, 1), cfg1);

    // 1) FIFO order within same RequestClass: submit id=200 BEFORE id=100 while only w0 is non-draining.
    sched
        .send_control(ControlCommand::DrainWorker {
            worker_id: "w1".to_string(),
            draining: true,
        })
        .expect("drain w1");
    sched
        .submit_admission(make_request(
            200,
            RequestClass::Interactive,
            128,
            4,
            1,
            None,
        ))
        .expect("s200");
    sched
        .submit_admission(make_request(
            100,
            RequestClass::Interactive,
            128,
            4,
            2,
            None,
        ))
        .expect("s100");
    sched.tick();
    // Session 200 MUST be admitted first (true FIFO, not sorted by session_id!).
    assert!(sched.session(200).unwrap().is_active());
    assert!(sched.session(100).is_none());

    // 2) Handoff to draining w1 MUST fail closed without disturbing s200 on w0.
    sched
        .send_control(ControlCommand::Handoff {
            session_id: 200,
            target_worker: "w1".to_string(),
            policy: None,
        })
        .expect("handoff to draining");
    sched.tick();
    assert_eq!(
        sched.session(200).unwrap().active_location(),
        Some(("w0", 0))
    );
    assert!(sched.take_events().iter().any(|e| matches!(
        e,
        ControlEvent::HandoffRejected {
            session_id: 200,
            ..
        }
    )));

    // 3) Suspend s200, un-drain w1, let s100 take w0, then Resume s200 with target_worker=None -> MUST land on idle w1!
    sched
        .send_control(ControlCommand::Suspend {
            session_id: 200,
            envelope_id: Some("s200-ram".to_string()),
        })
        .expect("suspend s200");
    sched.tick(); // s200 suspended, s100 takes w0!
    assert_eq!(
        sched.session(100).unwrap().active_location(),
        Some(("w0", 0))
    );
    sched
        .send_control(ControlCommand::DrainWorker {
            worker_id: "w1".to_string(),
            draining: false,
        })
        .expect("undrain w1");
    sched
        .send_control(ControlCommand::Resume {
            session_id: 200,
            target_worker: None,
            policy: None,
        })
        .expect("resume fallback");
    sched.tick();
    assert_eq!(
        sched.session(200).unwrap().active_location(),
        Some(("w1", 0))
    );

    // 4) Atomic multi-worker ThermalPowerResume: latch stop at 84 C, attempt resume at 68 C (passes w0<=70, fails w1<=65).
    sched.observe_telemetry(&healthy_smc(1140.0, 84.0), &healthy_dies(20));
    sched.tick();
    assert!(sched.is_thermal_stopped());
    // Observing warm-but-below-hard telemetry (74 C) while latched MUST NOT report Healthy.
    assert!(matches!(
        sched.observe_telemetry(&healthy_smc(500.0, 74.0), &healthy_dies(20)),
        TelemetryDecision::SoftThrottle { .. }
    ));
    sched
        .send_control(ControlCommand::ThermalPowerResume {
            smc: healthy_smc(400.0, 68.0),
            dies: healthy_dies(20),
        })
        .expect("partial cool resume");
    sched.tick();
    assert!(sched.is_thermal_stopped());
    // Both w0 and w1 MUST still be thermally stopped (atomic check prevented clearing w0 alone!).
    for snap in sched.capacity_snapshots() {
        assert!(
            snap.thermal_power_tripped,
            "worker {} cleared non-atomically",
            snap.worker_id
        );
    }

    // 5) Empty prompt fails cleanly without leaking lease; max_tokens=0 completes with 0 tokens; Shutdown frees RAM store.
    sched
        .send_control(ControlCommand::ThermalPowerResume {
            smc: healthy_smc(350.0, 62.0),
            dies: healthy_dies(20),
        })
        .expect("full cool resume");
    sched
        .submit_admission(make_request(300, RequestClass::Interactive, 0, 4, 1, None))
        .expect("empty prompt");
    sched
        .submit_admission(make_request(301, RequestClass::Interactive, 64, 0, 1, None))
        .expect("zero max_tokens");
    sched.tick();
    assert!(matches!(
        sched.session(300).unwrap().phase,
        SessionPhase::Failed { .. }
    ));
    assert_eq!(
        sched.session(301).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
    assert!(sched.session(301).unwrap().decoded_tokens.is_empty());

    assert!(sched.envelope_store_len() > 0);
    sched
        .send_control(ControlCommand::Shutdown)
        .expect("shutdown");
    sched.tick();
    assert!(sched.is_shutdown());
    assert_eq!(sched.envelope_store_len(), 0);
    assert_eq!(sched.counters().envelope_store_bytes, 0);
}

#[test]
fn telemetry_hard_stop_enforced_with_zero_registered_workers_and_cli_inspect() {
    let mut sched = WorkerScheduler::<MockWorker>::new(SchedulerConfig::default());
    let dec = sched.observe_telemetry(&healthy_smc(1160.0, 84.0), &healthy_dies(20));
    assert!(matches!(dec, TelemetryDecision::HardStop { .. }));
    sched.tick();
    assert!(sched.is_thermal_stopped());

    // Subprocess CLI smoke test on bellows-ctl inspect-envelope (valid & corrupted).
    let bin = env!("CARGO_BIN_EXE_bellows-ctl");
    let target = mock_target(4, "metal", b"ckpt-cli", b"tok-cli", 1);
    let mut env = bellows_ctl::StateEnvelope {
        header: bellows_ctl::StateEnvelopeHeader {
            version: ENVELOPE_VERSION,
            flags: bellows_ctl::FLAG_HYBRID | bellows_ctl::FLAG_KV_UNIFIED,
            checkpoint_sha256: target.checkpoint_sha256,
            tokenizer_sha256: target.tokenizer_sha256,
            prompt_token_digest: ZERO_DIGEST,
            all_tokens_digest: ZERO_DIGEST,
            parent_envelope_sha256: ZERO_DIGEST,
            geometry: bellows_ctl::LayoutGeometry {
                n_state_cells: 3,
                ..target.geometry
            },
            receipt: TransferReceipt {
                session_id: 9,
                branch_id: 0,
                n_prompt_tokens: 3,
                n_decoded_tokens: 0,
                pos_next: 3,
                y0: -1,
                stop_reason: StopReason::None,
                rng_seed: 7,
                rng_step: 0,
                sampler_config_sha256: ZERO_DIGEST,
            },
            payload_sha256: ZERO_DIGEST,
        },
        tokens: vec![1, 2, 3],
        target_state: vec![9, 8, 7, 6],
        draft_state: Vec::new(),
        spec_state: Vec::new(),
        rng_state: Vec::new(),
    };
    let bytes = env.to_bytes().expect("to_bytes");
    let tmp_ok =
        std::env::temp_dir().join(format!("bellows-ctl-cli-ok-{}.bllw", std::process::id()));
    let tmp_bad =
        std::env::temp_dir().join(format!("bellows-ctl-cli-bad-{}.bllw", std::process::id()));
    std::fs::write(&tmp_ok, &bytes).expect("write ok");
    let mut bad = bytes;
    *bad.last_mut().unwrap() ^= 0x01;
    std::fs::write(&tmp_bad, &bad).expect("write bad");

    let out_ok = std::process::Command::new(bin)
        .args(["inspect-envelope", tmp_ok.to_str().unwrap()])
        .output()
        .expect("run cli ok");
    assert!(out_ok.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&out_ok.stdout).expect("valid cli json");
    assert_eq!(parsed["valid"], true);
    assert_eq!(parsed["n_tokens"], 3);

    let out_bad = std::process::Command::new(bin)
        .args(["inspect-envelope", tmp_bad.to_str().unwrap()])
        .output()
        .expect("run cli bad");
    assert!(!out_bad.status.success());

    let _ = std::fs::remove_file(&tmp_ok);
    let _ = std::fs::remove_file(&tmp_bad);
}
