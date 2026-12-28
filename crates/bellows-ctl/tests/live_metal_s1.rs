//! Live MacPro7,1 Metal hardware verification tests for `bellows-ctl` + `bellows-llama`:
//! 1. Live SSE `/completion`, cross-thread mid-generation cancel, `WorkerScheduler<HttpWorkerClient>`
//!    RAM suspend/resume, cross-process Infire PD handoff (greedy + stochastic RNG alignment),
//!    and `TOSH_S1_DISABLE=1` fallback over Unix domain sockets (`MiniCPM5-2B`).
//! 2. Live single-die DSpark speculative draft-state S1 (`Inkling-2-Mini` + `dspark`,
//!    `ctx_dft`, `allow_drop_draft=false|true`) with `MTL_DEBUG_LAYER=1`.
//! 3. Live 2-die TP2 hybrid Mamba/GDN + MTP speculative draft+spec state S1
//!    (`NemoChonk-Nano-95B` + `mtp-NemoChonk-Nano-95B` on headless Duo B `--dies 2,3`,
//!    `ctx_tgt` + `ctx_dft` + `spec_state`, `allow_drop_draft=false|true`) with `MTL_DEBUG_LAYER=1`.
//!
//! Run strictly sequentially under `tools/bellows-gpu-run` with `-- --ignored --test-threads=1`.

#![cfg(unix)]

use bellows_ctl::{
    AdmissionRequest, CapacityConfig, CompletionRequest, CompletionSampling, ControlCommand,
    HttpWorkerClient, PowerThermalBudget, RequestClass, RestorePolicy, SaveEnvelopeMeta,
    SchedulerConfig, SessionPhase, SseCompletionEvent, StopReason, TransferReceipt, WorkerClient,
    WorkerEndpoint, WorkerScheduler, ZERO_DIGEST,
};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct ManagedLlamaServer {
    child: Child,
    sock_path: PathBuf,
    stderr_path: PathBuf,
}

impl ManagedLlamaServer {
    fn spawn(
        tag: &str,
        args: &[String],
        extra_env: &[(&str, &str)],
        ready_timeout: Duration,
    ) -> Self {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let bin = repo_root.join("bellows-llama/build/bin/llama-server");
        assert!(
            bin.exists(),
            "missing llama-server binary at {}",
            bin.display()
        );

        let pid = std::process::id();
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // macOS AF_UNIX sun_path is capped at 104 bytes; keep socket path short under /tmp.
        let short_tag: String = tag.chars().take(16).collect();
        let sock_path = PathBuf::from(format!("/tmp/blw-{short_tag}-{pid}-{seq}.sock"));
        let stderr_path = PathBuf::from(format!("/tmp/blw-{short_tag}-{pid}-{seq}.stderr.log"));
        let _ = fs::remove_file(&sock_path);
        let _ = fs::remove_file(&stderr_path);

        let stderr_file = File::create(&stderr_path).expect("create stderr log");
        let mut cmd = Command::new(&bin);
        cmd.arg("--host")
            .arg(&sock_path)
            .arg("--no-webui")
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(stderr_file));

        // Always enforce MTL_DEBUG_LAYER=1 unless caller explicitly overrides it.
        cmd.env("MTL_DEBUG_LAYER", "1");
        for (k, v) in extra_env {
            cmd.env(k, v);
        }

        let mut child = cmd.spawn().expect("spawn llama-server");

        // Poll /health over Unix socket until ready (or early exit).
        let deadline = Instant::now() + ready_timeout;
        let endpoint = WorkerEndpoint::Unix(sock_path.clone());
        let dummy_probe = HttpWorkerClient::new(
            tag,
            endpoint,
            bellows_ctl::ExpectedTarget {
                checkpoint_sha256: ZERO_DIGEST,
                tokenizer_sha256: ZERO_DIGEST,
                geometry: bellows_ctl::LayoutGeometry {
                    arch: "probe".to_string(),
                    backend_kind: "metal".to_string(),
                    n_layer: 1,
                    n_embd: 1,
                    n_head: 1,
                    n_head_kv: 1,
                    n_embd_k_gqa: 1,
                    n_embd_v_gqa: 1,
                    n_ctx_train: 1,
                    n_ctx_slot: 1,
                    type_k: 1,
                    type_v: 1,
                    n_swa: 0,
                    n_rs_seq: 0,
                    n_state_cells: 0,
                    source_tp_width: 1,
                    state_flags: 0,
                },
                is_recurrent: false,
                is_hybrid: false,
                kv_unified: true,
                has_draft: false,
                n_vocab: 1,
            },
            Duration::from_secs(2),
        );

        loop {
            if let Some(status) = child.try_wait().expect("try_wait") {
                let logs = fs::read_to_string(&stderr_path).unwrap_or_default();
                let _ = fs::remove_file(&sock_path);
                let _ = fs::remove_file(&stderr_path);
                panic!("llama-server ({tag}) exited early with {status}\n--- stderr ---\n{logs}");
            }
            if sock_path.exists()
                && let Ok(h) = dummy_probe.check_health()
                && h.ready
            {
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                let logs = fs::read_to_string(&stderr_path).unwrap_or_default();
                let _ = fs::remove_file(&sock_path);
                let _ = fs::remove_file(&stderr_path);
                panic!(
                    "timed out waiting for llama-server ({tag}) readiness\n--- stderr ---\n{logs}"
                );
            }
            thread::sleep(Duration::from_millis(100));
        }

        Self {
            child,
            sock_path,
            stderr_path,
        }
    }

    fn endpoint(&self) -> WorkerEndpoint {
        WorkerEndpoint::Unix(self.sock_path.clone())
    }

    fn read_logs(&self) -> String {
        fs::read_to_string(&self.stderr_path).unwrap_or_default()
    }

    /// Stop server cleanly and return its full stderr log while asserting ZERO Metal debug layer warnings.
    fn stop_and_assert_clean_metal(mut self) -> String {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let logs = fs::read_to_string(&self.stderr_path).unwrap_or_default();
        let _ = fs::remove_file(&self.sock_path);
        let _ = fs::remove_file(&self.stderr_path);

        for needle in [
            "MTLDebug",
            "Metal Validation",
            "validateWithDevice",
            "failed assertion",
            "Execution of the command buffer was aborted",
        ] {
            assert!(
                !logs.contains(needle),
                "Metal validation/debug warning ({needle}) detected in llama-server stderr:\n{logs}"
            );
        }
        logs
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.sock_path);
        let _ = fs::remove_file(&self.stderr_path);
    }
}

fn home_models(rel: &str) -> PathBuf {
    let home = std::env::var("HOME").expect("HOME env var");
    let p = PathBuf::from(home).join("models").join(rel);
    assert!(p.exists(), "required test model not found: {}", p.display());
    p
}

#[test]
#[ignore = "GPU test: run sequentially via tools/bellows-gpu-run run --profile llama --dies 3 -- cargo test -p bellows-ctl --test live_metal_s1 --locked --offline gpu_live_sse_cancel_suspend_resume_and_pd_handoff_unix_socket -- --ignored --nocapture --test-threads=1"]
fn gpu_live_sse_cancel_suspend_resume_and_pd_handoff_unix_socket() {
    let model = home_models("MiniCPM5-2B-heretic-abliterated-Q8_0.gguf");
    let base_args: Vec<String> = vec![
        "-m".into(),
        model.to_string_lossy().into_owned(),
        "-ngl".into(),
        "99".into(),
        "-fa".into(),
        "1".into(),
        "-np".into(),
        "2".into(),
        "-c".into(),
        "4096".into(),
    ];

    // ------------------------------------------------------------------
    // Phase 1: Daemon A (live SSE, cancel, WorkerScheduler suspend/resume, PD prefill)
    // ------------------------------------------------------------------
    let srv_a = ManagedLlamaServer::spawn("minicpm-a", &base_args, &[], Duration::from_secs(60));
    let mut client_a =
        HttpWorkerClient::discover("metal-a", srv_a.endpoint(), Duration::from_secs(60))
            .expect("discover daemon A");
    assert_eq!(client_a.expected_target().geometry.backend_kind, "metal");
    assert_eq!(client_a.expected_target().geometry.source_tp_width, 1);
    assert!(!client_a.expected_target().has_draft);

    // Subprocess CLI smoke test: `bellows-ctl worker-probe unix://...`
    let bin = env!("CARGO_BIN_EXE_bellows-ctl");
    let probe_ep = format!("unix://{}", srv_a.sock_path.display());
    let probe_out = Command::new(bin)
        .args(["worker-probe", &probe_ep])
        .output()
        .expect("run worker-probe");
    assert!(
        probe_out.status.success(),
        "worker-probe failed: {}",
        String::from_utf8_lossy(&probe_out.stderr)
    );
    let probe_val: serde_json::Value =
        serde_json::from_slice(&probe_out.stdout).expect("probe json");
    assert_eq!(probe_val["health"]["ready"], true);

    let prompt_text = "Write a short technical summary of how HBM2 memory bandwidth affects autoregressive LLM decoding on AMD Vega GPUs:";
    let prompt_toks = client_a
        .tokenize(prompt_text, true, false)
        .expect("tokenize prompt");
    assert!(prompt_toks.len() >= 10);

    // Continuous greedy baseline (12 tokens)
    let greedy = CompletionSampling::greedy();
    let mut base_greedy_req = CompletionRequest::from_tokens(prompt_toks.clone(), 12);
    base_greedy_req.id_slot = Some(0);
    base_greedy_req.sampling = greedy.clone();
    let base_greedy = client_a
        .start_completion_stream(&base_greedy_req)
        .expect("greedy stream")
        .collect_all()
        .expect("greedy collect");
    assert_eq!(base_greedy.tokens.len(), 12);
    client_a.erase_slot(0).expect("erase after greedy base");

    // Continuous stochastic baseline (temp=0.7, seed=4242, 12 tokens)
    let stoch = CompletionSampling::seeded_dist(4242, 0.7, 40, 0.95);
    let mut base_stoch_req = CompletionRequest::from_tokens(prompt_toks.clone(), 12);
    base_stoch_req.id_slot = Some(0);
    base_stoch_req.sampling = stoch.clone();
    let base_stoch = client_a
        .start_completion_stream(&base_stoch_req)
        .expect("stoch stream")
        .collect_all()
        .expect("stoch collect");
    assert_eq!(base_stoch.tokens.len(), 12);
    client_a.erase_slot(0).expect("erase after stoch base");

    // Real mid-generation cancellation over live Unix socket + slot idle wait + S1 capture
    {
        let mut cancel_req = CompletionRequest::from_tokens(prompt_toks.clone(), 256);
        cancel_req.id_slot = Some(0);
        cancel_req.ignore_eos = true;
        cancel_req.sampling = greedy.clone();
        let mut stream = client_a
            .start_completion_stream(&cancel_req)
            .expect("open cancel stream");

        let mut received = Vec::new();
        while received.len() < 4 {
            match stream.next_event().expect("read pre-cancel token") {
                Some(SseCompletionEvent::Token(t)) => received.extend(t.tokens),
                Some(SseCompletionEvent::Ping | SseCompletionEvent::PromptProgress(_)) => {}
                other => panic!("unexpected event before 4 tokens: {other:?}"),
            }
        }
        assert_eq!(&received[..4], &base_greedy.tokens[..4]);

        let ctl = client_a.clone();
        let cancel_t = thread::spawn(move || {
            assert!(ctl.cancel_active_slot(0));
        });
        let mut saw_cancel = false;
        while let Some(ev) = stream.next_event().expect("drain cancel") {
            if ev == SseCompletionEvent::Cancelled {
                saw_cancel = true;
                break;
            }
        }
        cancel_t.join().expect("cancel join");
        drop(stream);
        assert!(saw_cancel, "expected Cancelled event on mid-gen cancel");

        let idle_slot = client_a
            .wait_slot_idle(0, Duration::from_secs(10))
            .expect("slot 0 idle after cancel");
        assert!(!idle_slot.is_processing);

        // Save S1 from the cancelled slot (auto-populates pos_next from slot.prompt.tokens!)
        let meta = SaveEnvelopeMeta {
            receipt: TransferReceipt {
                session_id: 500,
                branch_id: 0,
                n_prompt_tokens: prompt_toks.len() as u32,
                n_decoded_tokens: 0,
                pos_next: 0,
                y0: -1,
                stop_reason: StopReason::None,
                rng_seed: 0,
                rng_step: 0,
                sampler_config_sha256: ZERO_DIGEST,
            },
            has_y0: false,
            finished: false,
            parent_envelope_sha256: ZERO_DIGEST,
        };
        let (cancelled_env, _) = client_a
            .save_slot_envelope_bytes(0, &meta)
            .expect("save S1 after live cancel");
        assert!(
            cancelled_env.tokens.len() >= prompt_toks.len(),
            "cancelled slot must retain prompt KV state"
        );
        eprintln!(
            "[live MiniCPM] mid-gen cancel ok: retained {} tokens in KV, S1 target_state={} bytes",
            cancelled_env.tokens.len(),
            cancelled_env.target_state.len()
        );
        client_a.erase_slot(0).expect("erase cancelled slot");
    }

    // Real WorkerScheduler<HttpWorkerClient> driving live Metal llama-server:
    // chunked prefill -> 3 decode tokens -> RAM suspend -> resume -> finish 12 tokens BIT-EXACT!
    {
        let mut sched = WorkerScheduler::new(SchedulerConfig {
            prefill_chunk_tokens: 12,
            ..SchedulerConfig::default()
        });
        sched.register_worker(
            client_a.clone(),
            CapacityConfig {
                worker_id: "metal-a".to_string(),
                max_slots: 1,
                max_kv_pages: 64,
                page_size_tokens: 64,
                power_thermal: PowerThermalBudget::default(),
            },
        );
        sched
            .submit_admission(AdmissionRequest {
                session_id: 1,
                branch_id: 0,
                class: RequestClass::Interactive,
                prompt_tokens: prompt_toks.clone(),
                max_tokens: 12,
                rng_seed: 0,
                sampler_config_sha256: ZERO_DIGEST,
                estimated_power_watts: 120.0,
                preferred_worker: Some("metal-a".to_string()),
            })
            .expect("submit sched");

        // Run until 3 tokens decoded
        for _ in 0..16 {
            sched.tick();
            if sched
                .session(1)
                .map(|s| s.decoded_tokens.len())
                .unwrap_or(0)
                >= 3
            {
                break;
            }
        }
        assert_eq!(sched.session(1).unwrap().decoded_tokens.len(), 3);

        // Suspend to HostEnvelopeStore RAM (target=bytes) -> erases GPU slot 0!
        sched
            .send_control(ControlCommand::Suspend {
                session_id: 1,
                envelope_id: Some("live-metal-s1".to_string()),
            })
            .expect("suspend");
        sched.tick();
        assert!(matches!(
            sched.session(1).unwrap().phase,
            SessionPhase::Suspended { .. }
        ));
        assert_eq!(sched.capacity_snapshots()[0].active_slots, 0);

        // Resume onto Metal slot 0 and finish remaining 9 tokens!
        sched
            .send_control(ControlCommand::Resume {
                session_id: 1,
                target_worker: Some("metal-a".to_string()),
                policy: None,
            })
            .expect("resume");
        for _ in 0..20 {
            sched.tick();
            if sched.session(1).unwrap().is_terminal() {
                break;
            }
        }
        assert_eq!(
            sched.session(1).unwrap().phase,
            SessionPhase::Completed {
                stop_reason: StopReason::LimitToken
            }
        );
        assert_eq!(sched.session(1).unwrap().decoded_tokens, base_greedy.tokens);
        eprintln!(
            "[live MiniCPM] WorkerScheduler<HttpWorkerClient> greedy suspend/resume bit-exact: 12/12 tokens matched, saved {} bytes",
            sched.counters().envelope_bytes_saved
        );
        client_a.erase_slot(0).expect("erase after greedy sched");
    }

    // Real WorkerScheduler<HttpWorkerClient> stochastic (temp=0.7, seed=4242):
    // proves per-step s1_rng_step + RAM suspend/resume matches continuous stochastic 12/12 BIT-EXACT!
    // (Uses single-chunk prefill >= prompt_toks.len() so prefill GEMM tiling matches base_stoch.)
    {
        let mut sched = WorkerScheduler::new(SchedulerConfig {
            prefill_chunk_tokens: 64,
            ..SchedulerConfig::default()
        });
        sched.register_worker(
            client_a.clone().with_sampling(stoch.clone()),
            CapacityConfig {
                worker_id: "metal-a".to_string(),
                max_slots: 1,
                max_kv_pages: 64,
                page_size_tokens: 64,
                power_thermal: PowerThermalBudget::default(),
            },
        );
        sched
            .submit_admission(AdmissionRequest {
                session_id: 2,
                branch_id: 0,
                class: RequestClass::Interactive,
                prompt_tokens: prompt_toks.clone(),
                max_tokens: 12,
                rng_seed: 4242,
                sampler_config_sha256: ZERO_DIGEST,
                estimated_power_watts: 120.0,
                preferred_worker: Some("metal-a".to_string()),
            })
            .expect("submit stoch sched");

        for _ in 0..16 {
            sched.tick();
            if sched
                .session(2)
                .map(|s| s.decoded_tokens.len())
                .unwrap_or(0)
                >= 3
            {
                break;
            }
        }
        assert_eq!(
            sched.session(2).unwrap().decoded_tokens,
            base_stoch.tokens[..3]
        );

        sched
            .send_control(ControlCommand::Suspend {
                session_id: 2,
                envelope_id: Some("live-metal-stoch-s1".to_string()),
            })
            .expect("suspend stoch");
        sched.tick();
        assert!(matches!(
            sched.session(2).unwrap().phase,
            SessionPhase::Suspended { .. }
        ));

        sched
            .send_control(ControlCommand::Resume {
                session_id: 2,
                target_worker: Some("metal-a".to_string()),
                policy: None,
            })
            .expect("resume stoch");
        for _ in 0..20 {
            sched.tick();
            if sched.session(2).unwrap().is_terminal() {
                break;
            }
        }
        assert_eq!(sched.session(2).unwrap().decoded_tokens, base_stoch.tokens);
        eprintln!(
            "[live MiniCPM] WorkerScheduler<HttpWorkerClient> stochastic (temp=0.7, seed=4242) suspend/resume bit-exact: 12/12 tokens matched"
        );
    }

    // Export both greedy and stochastic PD prefill S1 envelopes from Daemon A!
    let pd_greedy = client_a
        .prefill_to_s1_envelope(0, 100, 0, &prompt_toks, &greedy, ZERO_DIGEST, 12, true)
        .expect("pd prefill greedy");
    assert_eq!(pd_greedy.y0, Some(base_greedy.tokens[0]));
    let pd_stoch = client_a
        .prefill_to_s1_envelope(0, 101, 0, &prompt_toks, &stoch, ZERO_DIGEST, 12, true)
        .expect("pd prefill stoch");
    assert_eq!(pd_stoch.y0, Some(base_stoch.tokens[0]));

    // Stop Daemon A cleanly BEFORE starting Daemon B (strictly sequential GPU!).
    let _logs_a = srv_a.stop_and_assert_clean_metal();

    // ------------------------------------------------------------------
    // Phase 2: Fresh Daemon B (cross-process S1 PD decode, greedy + stochastic RNG alignment)
    // ------------------------------------------------------------------
    let srv_b = ManagedLlamaServer::spawn("minicpm-b", &base_args, &[], Duration::from_secs(60));
    let mut client_b =
        HttpWorkerClient::discover("metal-b", srv_b.endpoint(), Duration::from_secs(60))
            .expect("discover daemon B");

    // Server-side fail-closed check on corrupted binary S1 payload
    let mut corrupt = pd_greedy.raw_bytes.clone();
    *corrupt.last_mut().unwrap() ^= 0x01;
    assert!(
        client_b
            .restore_slot_envelope_bytes_unchecked(0, &corrupt, &RestorePolicy::default())
            .is_err(),
        "corrupted S1 binary restore must fail closed on llama-server"
    );

    // Greedy PD decode on Daemon B: zero prompt re-prefill, 12/12 bit-exact!
    {
        let dec = client_b
            .decode_from_s1_envelope(
                0,
                &pd_greedy.envelope,
                &pd_greedy.raw_bytes,
                &RestorePolicy::default(),
                11,
                &greedy,
            )
            .expect("decode greedy from S1")
            .collect_all()
            .expect("collect greedy decode");
        let fin = dec.final_chunk.expect("greedy final");
        assert_eq!(fin.cache_n, Some(prompt_toks.len() as u32));
        assert_eq!(fin.prompt_n, Some(1));
        let mut combined = vec![pd_greedy.y0.unwrap()];
        combined.extend_from_slice(&dec.tokens);
        assert_eq!(combined, base_greedy.tokens);
        eprintln!(
            "[live MiniCPM] cross-process PD greedy bit-exact: 12/12, cache_n={:?}, prompt_n={:?}",
            fin.cache_n, fin.prompt_n
        );
        client_b.erase_slot(0).expect("erase B");
    }

    // Stochastic PD decode on Daemon B (temp=0.7, seed=4242): proves live Metal dist RNG alignment!
    {
        let dec = client_b
            .decode_from_s1_envelope(
                0,
                &pd_stoch.envelope,
                &pd_stoch.raw_bytes,
                &RestorePolicy::default(),
                11,
                &stoch,
            )
            .expect("decode stoch from S1")
            .collect_all()
            .expect("collect stoch decode");
        let fin = dec.final_chunk.expect("stoch final");
        assert_eq!(fin.cache_n, Some(prompt_toks.len() as u32));
        assert_eq!(fin.prompt_n, Some(1));
        let mut combined = vec![pd_stoch.y0.unwrap()];
        combined.extend_from_slice(&dec.tokens);
        assert_eq!(combined, base_stoch.tokens);
        eprintln!(
            "[live MiniCPM] cross-process PD stochastic (temp=0.7, seed=4242) bit-exact: 12/12, cache_n={:?}, prompt_n={:?}",
            fin.cache_n, fin.prompt_n
        );
    }

    let _logs_b = srv_b.stop_and_assert_clean_metal();

    // ------------------------------------------------------------------
    // Phase 3: TOSH_S1_DISABLE=1 reversible toggle verification
    // ------------------------------------------------------------------
    let srv_off = ManagedLlamaServer::spawn(
        "minicpm-s1off",
        &base_args,
        &[("TOSH_S1_DISABLE", "1")],
        Duration::from_secs(60),
    );
    assert!(
        HttpWorkerClient::discover("metal-off", srv_off.endpoint(), Duration::from_secs(10))
            .is_err(),
        "discover must fail when TOSH_S1_DISABLE=1 omits s1_target from /props"
    );
    // Also verify TOSH_S1_DISABLE=1 blocks S1 erase bypass when --slot-save-path is unset!
    let client_off = HttpWorkerClient::new(
        "metal-off",
        srv_off.endpoint(),
        client_b.expected_target().clone(),
        Duration::from_secs(10),
    );
    assert!(
        client_off.erase_slot_s1(0).is_err(),
        "POST /slots/0?action=erase with format=bellows_s1 must fail when TOSH_S1_DISABLE=1"
    );
    let _logs_off = srv_off.stop_and_assert_clean_metal();
}

fn run_speculative_s1_verification(
    tag: &str,
    with_draft_args: &[String],
    without_draft_args: &[String],
    expected_arch: Option<&str>,
    expected_tp_width: u32,
    expect_spec_state: bool,
    ready_timeout: Duration,
) {
    let prompt_text = "Explain in clear engineering steps how KV cache paging, prefix reuse, and speculative draft verification interact in a local LLM server:";
    let greedy = CompletionSampling::greedy();

    // ------------------------------------------------------------------
    // Phase 1: Draft/speculative-enabled server (same-process slot 0 -> slot 1 restore)
    // ------------------------------------------------------------------
    let srv_dft =
        ManagedLlamaServer::spawn(&format!("{tag}-dft"), with_draft_args, &[], ready_timeout);
    let mut client_dft = HttpWorkerClient::discover(
        format!("{tag}-dft"),
        srv_dft.endpoint(),
        Duration::from_secs(120),
    )
    .expect("discover draft-enabled server");
    let tgt = client_dft.expected_target().clone();
    if let Some(arch) = expected_arch {
        assert_eq!(tgt.geometry.arch, arch);
    } else {
        assert!(!tgt.geometry.arch.is_empty());
    }
    assert_eq!(tgt.geometry.backend_kind, "metal");
    assert_eq!(tgt.geometry.source_tp_width, expected_tp_width);
    assert!(tgt.has_draft, "expected has_draft=true on {tag}-dft");
    eprintln!(
        "[live {tag}] discovered draft server: arch={}, tp={}, hybrid={}, recurrent={}, n_rs_seq={}",
        tgt.geometry.arch,
        tgt.geometry.source_tp_width,
        tgt.is_hybrid,
        tgt.is_recurrent,
        tgt.geometry.n_rs_seq
    );

    let prompt_toks = client_dft
        .tokenize(prompt_text, true, false)
        .expect("tokenize");
    assert!(prompt_toks.len() >= 10);

    // Continuous speculative greedy baseline (20 tokens)
    let mut base_req = CompletionRequest::from_tokens(prompt_toks.clone(), 20);
    base_req.id_slot = Some(0);
    base_req.sampling = greedy.clone();
    let baseline = client_dft
        .start_completion_stream(&base_req)
        .expect("baseline spec stream")
        .collect_all()
        .expect("baseline spec collect");
    assert_eq!(baseline.tokens.len(), 20);
    client_dft.erase_slot(0).expect("erase slot 0");

    // Prefix + 8 generated tokens on slot 0 -> capture S1 envelope with active ctx_dft + spec_state!
    let mut part1_req = CompletionRequest::from_tokens(prompt_toks.clone(), 8);
    part1_req.id_slot = Some(0);
    part1_req.sampling = greedy.clone();
    let part1 = client_dft
        .start_completion_stream(&part1_req)
        .expect("part1 spec stream")
        .collect_all()
        .expect("part1 spec collect");
    assert_eq!(part1.tokens, baseline.tokens[..8]);
    let y0 = part1.tokens[7];

    let meta = SaveEnvelopeMeta {
        receipt: TransferReceipt {
            session_id: 700,
            branch_id: 0,
            n_prompt_tokens: prompt_toks.len() as u32,
            n_decoded_tokens: 8,
            pos_next: (prompt_toks.len() + 7) as i32,
            y0,
            stop_reason: StopReason::None,
            rng_seed: 0,
            rng_step: 0,
            sampler_config_sha256: ZERO_DIGEST,
        },
        has_y0: true,
        finished: false,
        parent_envelope_sha256: ZERO_DIGEST,
    };
    let (env, raw_bytes) = client_dft
        .save_slot_envelope_bytes(0, &meta)
        .expect("save speculative S1 envelope");

    assert!(env.has_draft(), "S1 envelope must set FLAG_HAS_DRAFT");
    assert!(!env.target_state.is_empty());
    assert!(!env.draft_state.is_empty());
    if expect_spec_state {
        assert!(env.has_spec(), "S1 envelope must set FLAG_HAS_SPEC");
        assert!(
            !env.spec_state.is_empty(),
            "S1 envelope must contain non-empty spec_state"
        );
    }
    eprintln!(
        "[live {tag}] captured S1: n_tokens={}, target_state={} B, draft_state={} B, spec_state={} B (has_draft={}, has_spec={})",
        env.tokens.len(),
        env.target_state.len(),
        env.draft_state.len(),
        env.spec_state.len(),
        env.has_draft(),
        env.has_spec()
    );

    let sentinel = &prompt_toks[..4];
    let sent_meta = SaveEnvelopeMeta {
        receipt: TransferReceipt {
            session_id: 701,
            branch_id: 0,
            n_prompt_tokens: sentinel.len() as u32,
            n_decoded_tokens: 0,
            pos_next: sentinel.len() as i32,
            y0: -1,
            stop_reason: StopReason::None,
            rng_seed: 0,
            rng_step: 0,
            sampler_config_sha256: ZERO_DIGEST,
        },
        has_y0: false,
        finished: false,
        parent_envelope_sha256: ZERO_DIGEST,
    };

    // If spec_state is present, prove server-side fail-closed rejection on wrong-size spec_state
    // BEFORE mutating GPU state (existing sentinel in slot 1 MUST remain completely intact)!
    if expect_spec_state {
        let mut s1_sent_req = CompletionRequest::from_tokens(sentinel.to_vec(), 1);
        s1_sent_req.id_slot = Some(1);
        s1_sent_req.sampling = greedy.clone();
        let _ = client_dft
            .start_completion_stream(&s1_sent_req)
            .expect("slot 1 sentinel stream")
            .collect_all()
            .expect("slot 1 sentinel collect");

        let mut bad_spec = env.clone();
        bad_spec.spec_state.truncate(4);
        let bad_bytes = bad_spec.to_bytes().expect("reserialize bad_spec");
        assert!(
            client_dft
                .restore_slot_envelope_bytes_unchecked(1, &bad_bytes, &RestorePolicy::default())
                .is_err(),
            "wrong-size spec_state must fail closed on destination speculator"
        );
        let (slot1_sentinel_check, _) = client_dft
            .save_slot_envelope_bytes(1, &sent_meta)
            .expect("slot 1 sentinel must stay intact after rejected bad_spec restore");
        assert_eq!(slot1_sentinel_check.tokens, sentinel);
        eprintln!(
            "[live {tag}] bad spec_state rejected fail-closed BEFORE GPU mutation (slot 1 sentinel intact)"
        );
    }

    // Restore exact S1 (target + draft + spec) into slot 1 on draft-enabled server & finish 12 tokens!
    let resp_slot1 = client_dft
        .restore_slot_envelope_bytes(1, &raw_bytes, &RestorePolicy::default())
        .expect("restore S1 with draft onto slot 1");
    assert!(resp_slot1.has_draft);
    assert_eq!(resp_slot1.draft_state_bytes, env.draft_state.len());
    assert_eq!(resp_slot1.spec_state_bytes, env.spec_state.len());

    let mut cont_prompt = env.tokens.clone();
    cont_prompt.push(y0);
    let mut part2_req = CompletionRequest::from_tokens(cont_prompt, 12);
    part2_req.id_slot = Some(1);
    part2_req.sampling = greedy.clone();
    let part2 = client_dft
        .start_completion_stream(&part2_req)
        .expect("part2 spec stream")
        .collect_all()
        .expect("part2 spec collect");
    let fin2 = part2.final_chunk.expect("part2 final");
    assert_eq!(fin2.cache_n, Some(env.tokens.len() as u32));
    assert_eq!(fin2.prompt_n, Some(1));
    let mut combined_dft = part1.tokens.clone();
    combined_dft.extend_from_slice(&part2.tokens);
    assert_eq!(
        combined_dft, baseline.tokens,
        "{tag}: restored draft+spec slot 1 continuation must match continuous speculative baseline"
    );
    eprintln!(
        "[live {tag}] slot 0 -> slot 1 draft+spec restore bit-exact: 20/20, cache_n={:?}, prompt_n={:?}",
        fin2.cache_n, fin2.prompt_n
    );

    // Stop draft-enabled server BEFORE starting non-draft server (strictly sequential GPU!).
    let _logs_dft = srv_dft.stop_and_assert_clean_metal();

    // ------------------------------------------------------------------
    // Phase 2a: On hybrid/recurrent models with n_rs_seq > 0, verify that a non-draft
    //           server WITHOUT matching TOSH_N_RS_SEQ fails closed (client AND server)
    //           even when allow_drop_draft=true, without clobbering sentinel slot 0.
    // ------------------------------------------------------------------
    if (tgt.is_hybrid || tgt.is_recurrent) && tgt.geometry.n_rs_seq > 0 {
        let srv_mismatch = ManagedLlamaServer::spawn(
            &format!("{tag}-nrs0"),
            without_draft_args,
            &[],
            ready_timeout,
        );
        let client_mismatch = HttpWorkerClient::discover(
            format!("{tag}-nrs0"),
            srv_mismatch.endpoint(),
            Duration::from_secs(120),
        )
        .expect("discover non-draft n_rs_seq=0 server");
        assert!(!client_mismatch.expected_target().has_draft);
        assert_eq!(client_mismatch.expected_target().geometry.n_rs_seq, 0);

        let mut sent_req = CompletionRequest::from_tokens(sentinel.to_vec(), 1);
        sent_req.id_slot = Some(0);
        sent_req.sampling = greedy.clone();
        let _ = client_mismatch
            .start_completion_stream(&sent_req)
            .expect("mismatch sentinel stream")
            .collect_all()
            .expect("mismatch sentinel collect");

        let drop_policy = RestorePolicy {
            allow_drop_draft: true,
            ..RestorePolicy::default()
        };
        assert!(
            client_mismatch
                .restore_slot_envelope_bytes(0, &raw_bytes, &drop_policy)
                .is_err(),
            "client must reject n_rs_seq mismatch on hybrid/recurrent target even with allow_drop_draft=true"
        );
        assert!(
            client_mismatch
                .restore_slot_envelope_bytes_unchecked(0, &raw_bytes, &drop_policy)
                .is_err(),
            "server must reject n_rs_seq mismatch on hybrid/recurrent target even with allow_drop_draft=true"
        );
        let (sentinel_check, _) = client_mismatch
            .save_slot_envelope_bytes(0, &sent_meta)
            .expect("sentinel still intact after n_rs_seq reject");
        assert_eq!(sentinel_check.tokens, sentinel);
        eprintln!(
            "[live {tag}] n_rs_seq layout mismatch ({} -> 0) fail-closed on client+server, sentinel intact",
            tgt.geometry.n_rs_seq
        );
        let _logs_mm = srv_mismatch.stop_and_assert_clean_metal();
    }

    // ------------------------------------------------------------------
    // Phase 2b: Same target model WITHOUT draft, with matching TOSH_N_RS_SEQ
    //           (`allow_drop_draft=false` fail-closed vs `true` 20/20 bit-exact)
    // ------------------------------------------------------------------
    let n_rs_str = tgt.geometry.n_rs_seq.to_string();
    let extra_env: Vec<(&str, &str)> = if tgt.geometry.n_rs_seq > 0 {
        vec![("TOSH_N_RS_SEQ", n_rs_str.as_str())]
    } else {
        Vec::new()
    };
    let srv_nodft = ManagedLlamaServer::spawn(
        &format!("{tag}-nodft"),
        without_draft_args,
        &extra_env,
        ready_timeout,
    );
    let mut client_nodft = HttpWorkerClient::discover(
        format!("{tag}-nodft"),
        srv_nodft.endpoint(),
        Duration::from_secs(120),
    )
    .expect("discover non-draft server");
    assert!(!client_nodft.expected_target().has_draft);
    assert_eq!(
        client_nodft.expected_target().geometry.n_rs_seq,
        tgt.geometry.n_rs_seq
    );

    // Seed slot 0 with a short sentinel prompt so we verify fail-closed restore does not clobber slot 0.
    let mut sent_req = CompletionRequest::from_tokens(sentinel.to_vec(), 1);
    sent_req.id_slot = Some(0);
    sent_req.sampling = greedy.clone();
    let _ = client_nodft
        .start_completion_stream(&sent_req)
        .expect("sentinel stream")
        .collect_all()
        .expect("sentinel collect");

    // 1) allow_drop_draft=false MUST fail closed on BOTH client and server!
    let strict_policy = RestorePolicy {
        allow_drop_draft: false,
        ..RestorePolicy::default()
    };
    assert!(
        client_nodft
            .restore_slot_envelope_bytes(0, &raw_bytes, &strict_policy)
            .is_err(),
        "client-side restore with allow_drop_draft=false must reject draft envelope on non-draft target"
    );
    assert!(
        client_nodft
            .restore_slot_envelope_bytes_unchecked(0, &raw_bytes, &strict_policy)
            .is_err(),
        "server-side restore with allow_drop_draft=false must reject draft envelope on non-draft target"
    );

    // Confirm sentinel KV in slot 0 was NOT mutated by the rejected restore!
    let (sentinel_check, _) = client_nodft
        .save_slot_envelope_bytes(0, &sent_meta)
        .expect("sentinel still intact");
    assert_eq!(sentinel_check.tokens, sentinel);

    // 2) allow_drop_draft=true MUST succeed and continue 20/20 bit-exact without draft!
    let drop_policy = RestorePolicy {
        allow_drop_draft: true,
        ..RestorePolicy::default()
    };
    let resp_drop = client_nodft
        .restore_slot_envelope_bytes(0, &raw_bytes, &drop_policy)
        .unwrap_or_else(|err| {
            panic!(
                "restore with allow_drop_draft=true failed: {err:?}\n--- server stderr ---\n{}",
                srv_nodft.read_logs()
            )
        });
    assert_eq!(resp_drop.n_tokens, env.tokens.len());

    let mut cont_nodft = env.tokens.clone();
    cont_nodft.push(y0);
    let mut part2_nodft_req = CompletionRequest::from_tokens(cont_nodft, 12);
    part2_nodft_req.id_slot = Some(0);
    part2_nodft_req.sampling = greedy.clone();
    let part2_nodft = client_nodft
        .start_completion_stream(&part2_nodft_req)
        .expect("part2 nodft stream")
        .collect_all()
        .expect("part2 nodft collect");
    let fin_nodft = part2_nodft.final_chunk.expect("nodft final");
    assert_eq!(fin_nodft.cache_n, Some(env.tokens.len() as u32));
    assert_eq!(fin_nodft.prompt_n, Some(1));
    let mut combined_nodft = part1.tokens;
    combined_nodft.extend_from_slice(&part2_nodft.tokens);
    assert_eq!(
        combined_nodft, baseline.tokens,
        "{tag}: allow_drop_draft=true continuation must match baseline greedy tokens"
    );
    eprintln!(
        "[live {tag}] allow_drop_draft=false rejected (slot intact) & allow_drop_draft=true bit-exact: 20/20, cache_n={:?}, prompt_n={:?}",
        fin_nodft.cache_n, fin_nodft.prompt_n
    );

    // Also capture a non-draft prefill S1 envelope (has_draft=false, has_spec=false, TOSH_N_RS_SEQ matched)
    // to verify the exact S2 PD handoff direction: non-draft prefill -> draft/speculative decode!
    client_nodft
        .erase_slot(0)
        .expect("erase nodft before S2 prefill");
    let s2_prefill = client_nodft
        .prefill_to_s1_envelope(0, 702, 0, &prompt_toks, &greedy, ZERO_DIGEST, 20, true)
        .expect("non-draft S2 prefill_to_s1_envelope");
    assert!(!s2_prefill.envelope.has_draft());
    assert!(!s2_prefill.envelope.has_spec());
    assert_eq!(s2_prefill.y0, Some(baseline.tokens[0]));
    eprintln!(
        "[live {tag}] captured S2 non-draft prefill S1: n_tokens={}, target_state={} B, y0={:?}",
        s2_prefill.envelope.tokens.len(),
        s2_prefill.envelope.target_state.len(),
        s2_prefill.y0
    );

    let _logs_nodft = srv_nodft.stop_and_assert_clean_metal();

    // ------------------------------------------------------------------
    // Phase 3: S2 PD Handoff direction (non-draft prefill with TOSH_N_RS_SEQ ->
    //          fresh draft/speculative decode server!) with MTL_DEBUG_LAYER=1
    // ------------------------------------------------------------------
    let srv_s2_dec =
        ManagedLlamaServer::spawn(&format!("{tag}-s2dec"), with_draft_args, &[], ready_timeout);
    let mut client_s2_dec = HttpWorkerClient::discover(
        format!("{tag}-s2dec"),
        srv_s2_dec.endpoint(),
        Duration::from_secs(120),
    )
    .expect("discover S2 decode draft server");
    assert!(client_s2_dec.expected_target().has_draft);

    let s2_dec = client_s2_dec
        .decode_from_s1_envelope(
            0,
            &s2_prefill.envelope,
            &s2_prefill.raw_bytes,
            &RestorePolicy::default(),
            19,
            &greedy,
        )
        .expect("S2 decode_from_s1_envelope onto draft server")
        .collect_all()
        .expect("S2 decode collect");
    let s2_fin = s2_dec.final_chunk.expect("S2 decode final");
    assert_eq!(s2_fin.cache_n, Some(prompt_toks.len() as u32));
    assert_eq!(s2_fin.prompt_n, Some(1));
    let mut combined_s2 = vec![s2_prefill.y0.unwrap()];
    combined_s2.extend_from_slice(&s2_dec.tokens);
    assert_eq!(
        combined_s2, baseline.tokens,
        "{tag}: S2 non-draft prefill -> draft/spec decode must match continuous baseline 20/20"
    );
    eprintln!(
        "[live {tag}] S2 PD handoff (non-draft prefill -> draft/spec decode) bit-exact: 20/20, cache_n={:?}, prompt_n={:?}",
        s2_fin.cache_n, s2_fin.prompt_n
    );

    let _logs_s2 = srv_s2_dec.stop_and_assert_clean_metal();
}

#[test]
#[ignore = "GPU test: run sequentially via tools/bellows-gpu-run run --profile llama --dies 3 -- cargo test -p bellows-ctl --test live_metal_s1 --locked --offline gpu_live_speculative_dspark_s1_metal -- --ignored --nocapture --test-threads=1"]
fn gpu_live_speculative_dspark_s1_metal() {
    let tgt = home_models("Inkling-2-Mini-IQ4_NL.gguf");
    let dft = home_models("dspark-Inkling-2-Mini-Q8_0.gguf");

    let with_draft = vec![
        "-m".into(),
        tgt.to_string_lossy().into_owned(),
        "-md".into(),
        dft.to_string_lossy().into_owned(),
        "--spec-type".into(),
        "draft-dspark".into(),
        "--spec-draft-n-max".into(),
        "3".into(),
        "-ngl".into(),
        "99".into(),
        "-fa".into(),
        "1".into(),
        "-np".into(),
        "2".into(),
        "-c".into(),
        "4096".into(),
    ];
    let without_draft = vec![
        "-m".into(),
        tgt.to_string_lossy().into_owned(),
        "-ngl".into(),
        "99".into(),
        "-fa".into(),
        "1".into(),
        "-np".into(),
        "1".into(),
        "-c".into(),
        "2048".into(),
    ];

    run_speculative_s1_verification(
        "inkling-dspark",
        &with_draft,
        &without_draft,
        None,
        1,
        true,
        Duration::from_secs(120),
    );
}

#[test]
#[ignore = "GPU test: run sequentially via tools/bellows-gpu-run run --profile llama --dies 2,3 -- cargo test -p bellows-ctl --test live_metal_s1 --locked --offline gpu_live_nemochonk_mtp_tp2_s1_metal -- --ignored --nocapture --test-threads=1"]
fn gpu_live_nemochonk_mtp_tp2_s1_metal() {
    let tgt = home_models(
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
    );
    let mtp = home_models(
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    );

    let with_mtp = vec![
        "-m".into(),
        tgt.to_string_lossy().into_owned(),
        "-md".into(),
        mtp.to_string_lossy().into_owned(),
        "--spec-type".into(),
        "draft-mtp".into(),
        "--spec-draft-n-max".into(),
        "3".into(),
        "-sm".into(),
        "tensor".into(),
        "-ngl".into(),
        "99".into(),
        "-fa".into(),
        "1".into(),
        "-np".into(),
        "2".into(),
        "-c".into(),
        "4096".into(),
    ];
    let without_mtp = vec![
        "-m".into(),
        tgt.to_string_lossy().into_owned(),
        "-sm".into(),
        "tensor".into(),
        "-ngl".into(),
        "99".into(),
        "-fa".into(),
        "1".into(),
        "-np".into(),
        "1".into(),
        "-c".into(),
        "2048".into(),
    ];

    run_speculative_s1_verification(
        "nemochonk-tp2-mtp",
        &with_mtp,
        &without_mtp,
        Some("nemochonk"),
        2,
        true,
        Duration::from_secs(180),
    );
}
