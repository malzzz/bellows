use bellows_lab::{
    Config, CostModel, HardwareProfile, Job, PendingStep, Profile, SchedulePolicy, StepController,
    Turns,
    adaptive::{DEFAULT_DEEP_CTX_THRESHOLD, DEFAULT_SHORT_MAX_TOKENS},
    parse, replay_adaptive,
};
use std::process::Command;

const CASES: &str = include_str!("../fixtures/cases.csv");

fn case(name: &str) -> Vec<Job> {
    parse(CASES)
        .unwrap()
        .into_iter()
        .find(|x| x.name == name)
        .unwrap()
        .jobs
}

#[test]
fn ladder_and_dead_zone_pruning_across_models() {
    // NemoChonk TP4: n_embd=3072, f32_oneshot=true, peer_min_elems=327680 -> pmr=107 -> prunes 64.
    let nemo_tp4 = HardwareProfile::for_profile(Profile::N, 4);
    assert_eq!(nemo_tp4.peer_min_rows(), 107);
    assert!(nemo_tp4.in_f32_oneshot_dead_zone(64));
    assert!(!nemo_tp4.in_f32_oneshot_dead_zone(32));
    assert!(!nemo_tp4.in_f32_oneshot_dead_zone(128));
    assert_eq!(nemo_tp4.build_ladder(), vec![32, 128, 192, 256, 384, 512]);

    // NemoChonk TP2: bridged XGMI pair (peer_min_batch=32), no TP4 F32 dead zone.
    let nemo_tp2 = HardwareProfile::for_profile(Profile::N, 2);
    assert_eq!(nemo_tp2.peer_min_rows(), 32);
    assert!(!nemo_tp2.in_f32_oneshot_dead_zone(64));
    assert_eq!(
        nemo_tp2.build_ladder(),
        vec![32, 64, 128, 192, 256, 384, 512]
    );

    // Qwen3.8-27B TP4: n_embd=5120 -> pmr=64, auto-F16 -> keeps 64.
    let qwen_tp4 = HardwareProfile::for_profile(Profile::Q, 4);
    assert_eq!(qwen_tp4.peer_min_rows(), 64);
    assert!(!qwen_tp4.in_f32_oneshot_dead_zone(64));
    assert_eq!(
        qwen_tp4.build_ladder(),
        vec![32, 64, 128, 192, 256, 384, 512]
    );

    // Qwen4-35B-A3B (n_embd=2048) TP4: auto-F16 keeps 64/128, forced F32 prunes 64 and 128 (pmr=160).
    let mut qwen4 = HardwareProfile::for_profile(Profile::Q, 4);
    qwen4.n_embd = 2048;
    assert_eq!(qwen4.peer_min_rows(), 160);
    assert_eq!(qwen4.build_ladder(), vec![32, 64, 128, 192, 256, 384, 512]);
    qwen4.f32_oneshot = true;
    assert_eq!(qwen4.build_ladder(), vec![32, 192, 256, 384, 512]);

    // Disabling shape_snap keeps 64 even on NemoChonk TP4 (L3-only ablation).
    let mut nemo_nosnap = HardwareProfile::for_profile(Profile::N, 4);
    nemo_nosnap.shape_snap = false;
    assert_eq!(
        nemo_nosnap.build_ladder(),
        vec![32, 64, 128, 192, 256, 384, 512]
    );

    // Edge cases: tiny n_ubatch=16 and non-multiple max_chunk=100 never yield empty ladder.
    let mut tiny = HardwareProfile::for_profile(Profile::N, 4);
    tiny.n_ubatch = 16;
    tiny.max_chunk = 16;
    assert_eq!(tiny.build_ladder(), vec![16]);

    let mut odd = HardwareProfile::for_profile(Profile::Q, 4);
    odd.max_chunk = 100;
    assert_eq!(odd.build_ladder(), vec![32, 64]);
}

#[test]
fn prompt_budget_alignment_hybrid_and_pure_attention() {
    // Hybrid/recurrent split_equal: +1 compensates for the 1 token peeled into decode ubatch 1.
    let hyb = HardwareProfile::for_profile(Profile::Q, 4);
    let ladder = hyb.build_ladder();
    assert_eq!(hyb.prompt_budget(&ladder, 64, 1, true), 65);
    assert_eq!(hyb.prompt_budget(&ladder, 128, 1, true), 129);
    assert_eq!(hyb.prompt_budget(&ladder, 512, 1, true), 513);
    // Pure prefill (n_decode=0) or speculative verify (decode_unit_rows=false): no +1.
    assert_eq!(hyb.prompt_budget(&ladder, 128, 0, false), 128);
    assert_eq!(hyb.prompt_budget(&ladder, 128, 4, false), 128);
    // Respect n_batch room limit.
    assert_eq!(hyb.prompt_budget(&ladder, 512, 1024, true), 0);
    assert_eq!(hyb.prompt_budget(&ladder, 512, 1000, true), 24);

    // Pure attention split_simple: align total batch.size() = n_decode + prompt_budget to rung.
    let mut attn = HardwareProfile::for_profile(Profile::Q, 4);
    attn.hybrid_or_rec = false;
    let ladder = attn.build_ladder();
    assert_eq!(attn.prompt_budget(&ladder, 512, 1, true), 511);
    assert_eq!(attn.prompt_budget(&ladder, 128, 3, true), 125);
    assert_eq!(attn.prompt_budget(&ladder, 64, 1, true), 63);
    assert_eq!(attn.prompt_budget(&ladder, 128, 0, false), 128);
    // When active decoders >= rung (e.g. 32 decoders at rung 32), snap up to next rung 64 -> 32 prompt,
    // AND attribute the budget plan to rung 64 (rung_idx = 1), not rung 32.
    let snap = attn.plan_prompt_budget(&ladder, 0, 32, true, false);
    assert_eq!(snap.prompt_tokens, 32);
    assert_eq!(snap.rung_idx, 1);
    assert_eq!(snap.target_rung, 64);

    // Non-unified KV (!kv_unified) on pure-attention uses split_equal(sequential=true):
    // peel +1 ONLY when seq_peel is true, never subtract n_decode.
    let mut non_kvu = attn.clone();
    non_kvu.kv_unified = false;
    assert_eq!(
        non_kvu.effective_split_kind(),
        bellows_lab::SplitKind::EqualSequential
    );
    assert_eq!(
        non_kvu
            .plan_prompt_budget(&ladder, 2, 2, true, true)
            .prompt_tokens,
        129
    );
    assert_eq!(
        non_kvu
            .plan_prompt_budget(&ladder, 2, 2, true, false)
            .prompt_tokens,
        128
    );

    // Recurrent model always uses sequential split_equal: no +1 when seq_peel is false.
    let mut rec = HardwareProfile::for_profile(Profile::Q, 4);
    rec.is_recurrent = true;
    assert_eq!(
        rec.effective_split_kind(),
        bellows_lab::SplitKind::EqualSequential
    );
    assert_eq!(
        rec.plan_prompt_budget(&ladder, 6, 1, true, false)
            .prompt_tokens,
        512
    );
    assert_eq!(
        rec.plan_prompt_budget(&ladder, 6, 1, true, true)
            .prompt_tokens,
        513
    );

    // Hybrid with n_batch == n_ubatch (e.g. -b 512 -ub 512): room=511 cannot fit 512+1,
    // so step down to 384+1=385 instead of landing Ubatch 2 on 510 (partial tile).
    let mut tight = HardwareProfile::for_profile(Profile::Q, 4);
    tight.n_batch = 512;
    tight.n_ubatch = 512;
    let tight_plan = tight.plan_prompt_budget(&ladder, 6, 1, true, false);
    assert_eq!(tight_plan.target_rung, 384);
    assert_eq!(tight_plan.prompt_tokens, 385);
}

#[test]
fn bounded_turns_fix_p64_starvation_and_preserve_background_fairness() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Slot {
        id: i32,
        eligible: bool,
        done: usize,
        total: usize,
    }

    // Replicate L2 P64: slot 0 decoding, slot 1 long (2048), slot 2 continuing short (64/96), slot 3 fresh short (0/64).
    let make_slots = || {
        vec![
            Slot {
                id: 0,
                eligible: true,
                done: 64,
                total: 64,
            },
            Slot {
                id: 1,
                eligible: true,
                done: 256,
                total: 2048,
            },
            Slot {
                id: 2,
                eligible: true,
                done: 64,
                total: 96,
            },
            Slot {
                id: 3,
                eligible: true,
                done: 0,
                total: 64,
            },
        ]
    };

    // L2 order_l2 ignores continuing slot 2 and promotes fresh slot 3 instead (the P64 bug).
    let mut l2 = Turns::default();
    let mut s_l2 = make_slots();
    assert!(l2.order_l2(
        &mut s_l2,
        |s| s.eligible,
        |s| s.done < s.total,
        |s| s.done == 0 && s.total <= 128,
    ));
    assert_eq!(s_l2[1].id, 3);

    // L3 order_bounded prefers continuing short slot 2 before fresh short slot 3.
    let mut l3 = Turns::default();
    let mut s_l3 = make_slots();
    assert!(l3.order_bounded(
        &mut s_l3,
        |s| s.eligible,
        |s| s.done < s.total,
        |s| s.done > 0 && s.done < s.total && s.total <= 128,
        |s| s.done == 0 && s.total <= 128,
    ));
    assert_eq!(s_l3[1].id, 2);
    assert!(l3.owed);

    // Next turn MUST give oldest background prompt (slot 1) its guaranteed ordinary turn.
    let mut s_next = make_slots();
    assert!(!l3.order_bounded(
        &mut s_next,
        |s| s.eligible,
        |s| s.done < s.total,
        |s| s.done > 0 && s.done < s.total && s.total <= 128,
        |s| s.done == 0 && s.total <= 128,
    ));
    assert_eq!(s_next[1].id, 1);
    assert!(!l3.owed);

    // Under a 100-turn flood of fresh shorts, background prompt gets exactly 50 turns (strict 50% floor).
    let mut flood = Turns::default();
    let mut bg_turns = 0usize;
    for k in 0..100 {
        let mut s = vec![
            Slot {
                id: 0,
                eligible: true,
                done: 10,
                total: 10,
            },
            Slot {
                id: 1,
                eligible: true,
                done: 100,
                total: 10000,
            },
            Slot {
                id: 10 + k,
                eligible: true,
                done: 0,
                total: 64,
            },
        ];
        flood.order_bounded(
            &mut s,
            |x| x.eligible,
            |x| x.done < x.total,
            |x| x.done > 0 && x.done < x.total && x.total <= 128,
            |x| x.done == 0 && x.total <= 128,
        );
        if s[1].id == 1 {
            bg_turns += 1;
        }
    }
    assert_eq!(bg_turns, 50);

    // Ineligible slot disables promotion and clears owed.
    let mut inelig = Turns { owed: true };
    let mut s = make_slots();
    s[2].eligible = false;
    assert!(!inelig.order_bounded(
        &mut s,
        |x| x.eligible,
        |x| x.done < x.total,
        |x| x.done > 0 && x.done < x.total && x.total <= 128,
        |x| x.done == 0 && x.total <= 128,
    ));
    assert!(!inelig.owed);
    assert_eq!(s[1].id, 1);
}

#[test]
fn controller_convergence_depth_drift_reset_and_filters() {
    let hw = HardwareProfile::for_profile(Profile::N, 4);
    let mut ctrl = StepController::new(hw, 450.0);
    // Starts at 128 on [32, 128, 192, 256, 384, 512].
    assert_eq!(ctrl.current_rung(), 128);

    let step = |ctrl: &StepController, n_prompt: usize, pos: usize, isolated: bool| PendingStep {
        active: true,
        rung_idx: ctrl.rung_idx,
        target_rung: ctrl.current_rung(),
        expected_prompt: ctrl.current_rung(),
        n_decode: 1,
        n_prompt,
        prompt_pos: Some(pos),
        isolated,
    };

    // Async step (has_output=false) MUST NOT update EWMA, and poisons the immediately following sync drain.
    assert!(!ctrl.observe_step(step(&ctrl, 128, 0, false), false, 2.0));
    assert!(ctrl.had_unsynced_prev);
    assert_eq!(ctrl.rung_ms[ctrl.rung_idx], 0.0);
    assert!(!ctrl.observe_step(step(&ctrl, 128, 128, true), true, 900.0));
    assert!(!ctrl.had_unsynced_prev);
    assert_eq!(ctrl.current_rung(), 128);

    // Isolated short turn and tiny prompt tail MUST NOT perturb EWMA or last_prompt_pos.
    assert!(ctrl.observe_step(step(&ctrl, 64, 0, true), true, 120.0));
    assert!(ctrl.observe_step(step(&ctrl, 10, 4999, false), true, 50.0));
    assert_eq!(ctrl.rung_ms[ctrl.rung_idx], 0.0);
    assert_eq!(ctrl.last_prompt_pos, None);

    // Sub-linear Nemo timing: 128->290ms, 192->350ms, 256->415ms (sweet spot!), 384->530ms.
    for k in 0..3 {
        ctrl.observe_step(step(&ctrl, 128, k * 128, false), true, 290.0);
    }
    assert_eq!(ctrl.current_rung(), 192);

    for k in 0..3 {
        ctrl.observe_step(step(&ctrl, 192, 512 + k * 192, false), true, 350.0);
    }
    assert_eq!(ctrl.current_rung(), 256);

    // At 256 (415ms), in sweet spot [382.5, 450] AND secant predicts 384 at ~535ms > 450 -> stays locked at 256.
    for k in 0..10 {
        ctrl.observe_step(step(&ctrl, 256, 2048 + k * 256, false), true, 415.0);
        assert_eq!(ctrl.current_rung(), 256);
    }

    // Depth drift pushes 256 over 450ms -> immediate step-down to 192.
    ctrl.observe_step(step(&ctrl, 256, 96000, false), true, 520.0);
    assert_eq!(ctrl.current_rung(), 192);

    // At pos=96000, rung 192's old pos=896 EMA (350ms) is depth-stale -> a single 470ms violation
    // immediately re-seeds rung_ms[192]=470ms > 450ms and drops to 128 on step 1 (not after 5 steps!).
    ctrl.observe_step(step(&ctrl, 192, 96256, false), true, 470.0);
    assert_eq!(ctrl.current_rung(), 128);

    // Extreme overshoot (>1.8x budget = 810ms) drops 128 -> 32 (clamped at index 0).
    ctrl.observe_step(step(&ctrl, 128, 96512, false), true, 860.0);
    assert_eq!(ctrl.current_rung(), 32);

    // Depth reset: new shallow prompt at pos=0 clears ALL stale rung_ms + cooldown and recovers to 128.
    ctrl.observe_step(step(&ctrl, 32, 0, false), true, 180.0);
    assert_eq!(ctrl.up_cooldown, 0);
    assert_eq!(ctrl.rung_ms[1], 0.0);
    assert_eq!(ctrl.rung_ms[2], 0.0);
    for _ in 0..2 {
        ctrl.observe_step(step(&ctrl, 32, 64, false), true, 180.0);
    }
    assert_eq!(ctrl.current_rung(), 128);

    // High decode concurrency on pure-attention split_simple: n_decode=20 at rung 32 leaves
    // expected_prompt=12 (< 32/2=16), yet full 32-token batches MUST still be observed and climb to 64.
    let mut attn = HardwareProfile::for_profile(Profile::Q, 1);
    attn.hybrid_or_rec = false;
    let mut attn_ctrl = StepController::new(attn, 450.0);
    attn_ctrl.rung_idx = 0; // rung 32
    for i in 0..3 {
        let plan = attn_ctrl.plan_prompt_budget(20, true, false);
        assert_eq!(plan.prompt_tokens, 12);
        assert_eq!(plan.target_rung, 32);
        let st = PendingStep {
            active: true,
            rung_idx: plan.rung_idx,
            target_rung: plan.target_rung,
            expected_prompt: plan.prompt_tokens,
            n_decode: 20,
            n_prompt: 12,
            prompt_pos: Some(i * 12),
            isolated: false,
        };
        assert!(attn_ctrl.observe_step(st, true, 90.0));
    }
    assert_eq!(attn_ctrl.current_rung(), 64);
}

#[test]
fn replay_fixes_l2_p64_starvation_and_controls_depth_gap() {
    let cfg = Config::default();

    // 1. Reproduce L2 burst-2048 P64 starvation and prove L3+L4 eliminates it with 0 partial tiles / 0 mixed batches.
    let mut burst2k = case("burst");
    burst2k[1].prompt = 2048;
    for (job, out) in burst2k.iter_mut().zip([64, 8, 16, 16]) {
        job.output = out;
    }
    let p64 = replay_adaptive(
        &burst2k,
        15,
        4,
        &cfg,
        SchedulePolicy::L2OneTurn {
            chunk: 64,
            short_max: DEFAULT_SHORT_MAX_TOKENS,
        },
        CostModel::HardwareCalibrated,
    )
    .unwrap();
    let l34_q = replay_adaptive(
        &burst2k,
        15,
        4,
        &cfg,
        SchedulePolicy::L3L4Adaptive {
            budget_ms: 450.0,
            short_max: DEFAULT_SHORT_MAX_TOKENS,
            deep_ctx: DEFAULT_DEEP_CTX_THRESHOLD,
            max_chunk: 512,
            isolate_short: true,
            shape_snap: true,
        },
        CostModel::HardwareCalibrated,
    )
    .unwrap();
    assert!(p64.metrics.max_ttft_s > 10.0, "expected P64 starvation");
    assert!(
        l34_q.metrics.max_ttft_s < 2.0,
        "L3+L4 TTFT too high: {}",
        l34_q.metrics.max_ttft_s
    );
    assert!(
        l34_q.metrics.max_gap_s < 0.50,
        "L3+L4 gap exceeded 0.5s: {}",
        l34_q.metrics.max_gap_s
    );
    assert!(l34_q.diagnostics.short_continuations >= 1);
    assert_eq!(l34_q.diagnostics.partial_tile_steps, 0);
    assert_eq!(l34_q.diagnostics.mixed_deep_batches, 0);
    assert_eq!(l34_q.diagnostics.extra_ubatch_splits, 0);

    // 2. Full-depth Nemo 131072 TP4: L3+L4 maintains gap < 0.5s, beats F_128 on long_s and score,
    //    and executes zero 64-row F32 one-shot dead-zone steps.
    let nemo131k = case("nemo");
    let f128 = replay_adaptive(
        &nemo131k,
        7,
        4,
        &cfg,
        SchedulePolicy::L2OneTurn {
            chunk: 128,
            short_max: DEFAULT_SHORT_MAX_TOKENS,
        },
        CostModel::HardwareCalibrated,
    )
    .unwrap();
    let l34_n = replay_adaptive(
        &nemo131k,
        7,
        4,
        &cfg,
        SchedulePolicy::L3L4Adaptive {
            budget_ms: 450.0,
            short_max: DEFAULT_SHORT_MAX_TOKENS,
            deep_ctx: DEFAULT_DEEP_CTX_THRESHOLD,
            max_chunk: 512,
            isolate_short: true,
            shape_snap: true,
        },
        CostModel::HardwareCalibrated,
    )
    .unwrap();
    assert!(l34_n.metrics.max_gap_s < 0.50);
    assert!(l34_n.metrics.max_ttft_s < 0.50);
    assert!(l34_n.score_s < f128.score_s);
    assert!(l34_n.diagnostics.long_elapsed_s.unwrap() < f128.diagnostics.long_elapsed_s.unwrap());
    assert_eq!(l34_n.diagnostics.dead_zone_steps, 0);
    assert_eq!(l34_n.diagnostics.partial_tile_steps, 0);
    assert_eq!(l34_n.diagnostics.mixed_deep_batches, 0);
    assert!(!l34_n.diagnostics.rung_counts.contains_key(&64));
}

#[test]
fn cli_adaptive_subcommand_json_output() {
    let out = Command::new(env!("CARGO_BIN_EXE_bellows-lab"))
        .args([
            "adaptive",
            "fixtures/cases.csv",
            "--case",
            "nemo",
            "--width",
            "4",
            "--budget-ms",
            "450",
            "--cost-model",
            "hw",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        json["ladder"],
        serde_json::json!([32, 128, 192, 256, 384, 512])
    );
    assert!(json["metrics"]["max_gap_s"].as_f64().unwrap() < 0.50);
    assert_eq!(json["diagnostics"]["dead_zone_steps"].as_u64(), Some(0));
    assert_eq!(json["diagnostics"]["partial_tile_steps"].as_u64(), Some(0));

    // Ablation check: --shape-snap false --isolate-short true must still enforce short isolation.
    let ablate = Command::new(env!("CARGO_BIN_EXE_bellows-lab"))
        .args([
            "adaptive",
            "fixtures/cases.csv",
            "--case",
            "burst",
            "--width",
            "4",
            "--budget-ms",
            "450",
            "--shape-snap",
            "false",
            "--isolate-short",
            "true",
        ])
        .output()
        .unwrap();
    assert!(
        ablate.status.success(),
        "{}",
        String::from_utf8_lossy(&ablate.stderr)
    );
    let ablate_json: serde_json::Value = serde_json::from_slice(&ablate.stdout).unwrap();
    assert_eq!(
        ablate_json["diagnostics"]["mixed_deep_batches"].as_u64(),
        Some(0)
    );

    // Library validation rejects >8 jobs and zero-token jobs cleanly without panic.
    let cfg = Config::default();
    let base = case("nemo");
    let mut too_many = Vec::new();
    for _ in 0..9 {
        too_many.push(base[0].clone());
    }
    assert!(
        replay_adaptive(
            &too_many,
            1,
            4,
            &cfg,
            SchedulePolicy::StockFixed { chunk: 128 },
            CostModel::HardwareCalibrated,
        )
        .is_err()
    );
    let mut zero_prompt = vec![base[0].clone()];
    zero_prompt[0].prompt = 0;
    assert!(
        replay_adaptive(
            &zero_prompt,
            1,
            4,
            &cfg,
            SchedulePolicy::StockFixed { chunk: 128 },
            CostModel::HardwareCalibrated,
        )
        .is_err()
    );
}
