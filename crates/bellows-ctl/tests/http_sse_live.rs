use bellows_ctl::{
    AdmissionRequest, CapacityConfig, CompletionRequest, CompletionSampling, ControlCommand,
    ENVELOPE_VERSION, ExpectedTarget, HttpWorkerClient, LLAMA_STATE_SEQ_FLAGS_NONE, LayoutGeometry,
    MockWorker, PowerThermalBudget, RequestClass, RestorePolicy, SessionPhase, SseCompletionEvent,
    StateEnvelope, StopReason, TransferReceipt, WorkerClient, WorkerEndpoint, WorkerError,
    WorkerScheduler, ZERO_DIGEST, digest_to_hex, sha256_bytes,
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::net::UnixListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct ParsedHttpReq {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_http_req<R: Read>(reader: &mut BufReader<R>) -> Option<ParsedHttpReq> {
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).ok()?;
    if n == 0 {
        return None;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = HashMap::new();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let ln = reader.read_line(&mut line).ok()?;
        if ln == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_len = val.parse().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some(ParsedHttpReq {
        method,
        path,
        headers,
        body,
    })
}

fn write_chunk(stream: &mut impl Write, data: &[u8]) -> std::io::Result<()> {
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn write_chunked_eof(stream: &mut impl Write) -> std::io::Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn write_http_bytes(stream: &mut impl Write, status: u16, content_type: &str, body: &[u8]) {
    let reason = if status == 200 { "OK" } else { "ERROR" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn dummy_target(tp_width: u32, ckpt: &[u8], tok: &[u8]) -> ExpectedTarget {
    ExpectedTarget {
        checkpoint_sha256: sha256_bytes(ckpt),
        tokenizer_sha256: sha256_bytes(tok),
        geometry: LayoutGeometry {
            arch: "nemochonk".to_string(),
            backend_kind: "metal".to_string(),
            n_layer: 40,
            n_embd: 3072,
            n_head: 24,
            n_head_kv: 4,
            n_embd_k_gqa: 512,
            n_embd_v_gqa: 512,
            n_ctx_train: 131072,
            n_ctx_slot: 16384,
            type_k: 1,
            type_v: 1,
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

fn s1_target_props_json(target: &ExpectedTarget, total_slots: u32) -> String {
    serde_json::json!({
        "total_slots": total_slots,
        "s1_target": {
            "version": ENVELOPE_VERSION,
            "checkpoint_sha256": digest_to_hex(&target.checkpoint_sha256),
            "tokenizer_sha256": digest_to_hex(&target.tokenizer_sha256),
            "arch": target.geometry.arch,
            "backend_kind": target.geometry.backend_kind,
            "n_layer": target.geometry.n_layer,
            "n_embd": target.geometry.n_embd,
            "n_head": target.geometry.n_head,
            "n_head_kv": target.geometry.n_head_kv,
            "n_embd_k_gqa": target.geometry.n_embd_k_gqa,
            "n_embd_v_gqa": target.geometry.n_embd_v_gqa,
            "n_ctx_train": target.geometry.n_ctx_train,
            "n_ctx_slot": target.geometry.n_ctx_slot,
            "type_k": target.geometry.type_k,
            "type_v": target.geometry.type_v,
            "n_swa": target.geometry.n_swa,
            "n_rs_seq": target.geometry.n_rs_seq,
            "source_tp_width": target.geometry.source_tp_width,
            "is_recurrent": target.is_recurrent,
            "is_hybrid": target.is_hybrid,
            "kv_unified": target.kv_unified,
            "has_draft": target.has_draft,
            "n_vocab": target.n_vocab
        }
    })
    .to_string()
}

#[test]
fn sse_chunked_streaming_split_frames_pings_progress_and_eof_fail_closed() {
    let target = dummy_target(2, b"ckpt-sse", b"tok-sse");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap().to_string();

    let srv = thread::spawn(move || {
        // Conn 1: split chunks + ping + progress + multi-token + final with timings
        {
            let (mut s, _) = listener.accept().expect("accept 1");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let req = read_http_req(&mut br).expect("req 1");
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/completion");
            let parsed: serde_json::Value = serde_json::from_slice(&req.body).expect("json");
            assert_eq!(parsed["stream"], true);
            assert_eq!(parsed["return_tokens"], true);

            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            // Ping + progress in one chunk
            write_chunk(
                &mut s,
                b":\n\ndata: {\"index\":0,\"content\":\"\",\"tokens\":[],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":0,\"tokens_evaluated\":3,\"prompt_progress\":{\"total\":3,\"cache\":0,\"processed\":3,\"time_ms\":7}}\n\n",
            )
            .unwrap();
            // Split a single SSE event right through the middle of JSON across two HTTP chunks
            let split_ev = "data: {\"index\":0,\"content\":\"Hel\",\"tokens\":[101],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":1,\"tokens_evaluated\":3}\n\n";
            write_chunk(&mut s, &split_ev.as_bytes()[..35]).unwrap();
            write_chunk(&mut s, &split_ev.as_bytes()[35..]).unwrap();
            // Second token + final stop chunk with trailing flushed incomplete-UTF8 token
            let ev2_and_final = concat!(
                "data: {\"index\":0,\"content\":\"lo\",\"tokens\":[102],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":2,\"tokens_evaluated\":3}\n\n",
                "data: {\"index\":0,\"content\":\"\",\"tokens\":[103],\"stop\":true,\"id_slot\":0,\"tokens_predicted\":3,\"tokens_evaluated\":3,\"tokens_cached\":5,\"stop_type\":\"limit\",\"truncated\":false,\"stopping_word\":\"\",\"timings\":{\"prompt_n\":3,\"cache_n\":0,\"predicted_n\":3,\"prompt_ms\":4.5,\"predicted_ms\":12.0}}\n\n"
            );
            write_chunk(&mut s, ev2_and_final.as_bytes()).unwrap();
            write_chunked_eof(&mut s).unwrap();
        }

        // Conn 2: Unexpected EOF before stop:true -> must fail closed!
        {
            let (mut s, _) = listener.accept().expect("accept 2");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 2");
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            write_chunk(
                &mut s,
                b"data: {\"index\":0,\"content\":\"ab\",\"tokens\":[55],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":1,\"tokens_evaluated\":2}\n\n",
            )
            .unwrap();
            write_chunked_eof(&mut s).unwrap();
        }

        // Conn 3: Mid-stream SSE error -> must report Error / fail collect_all!
        {
            let (mut s, _) = listener.accept().expect("accept 3");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 3");
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            write_chunk(
                &mut s,
                b"data: {\"error\":{\"message\":\"context exceeded\",\"type\":\"exceed_context_size_error\"}}\n\n",
            )
            .unwrap();
            write_chunked_eof(&mut s).unwrap();
        }

        // Conn 4: Non-200 HTTP 503 error -> must fail start_completion_stream!
        {
            let (mut s, _) = listener.accept().expect("accept 4");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 4");
            write_http_bytes(
                &mut s,
                503,
                "application/json",
                br#"{"error":{"message":"loading model"}}"#,
            );
        }
    });

    let client = HttpWorkerClient::new(
        "w-sse",
        WorkerEndpoint::Tcp(addr),
        target,
        Duration::from_secs(5),
    );

    // 1) Clean chunked stream with pings, progress, split JSON, and trailing final token
    let mut req = CompletionRequest::from_tokens(vec![10, 20, 30], 3);
    req.id_slot = Some(0);
    req.return_progress = true;
    let mut stream = client.start_completion_stream(&req).expect("stream 1");
    assert!(matches!(
        stream.next_event().expect("ping"),
        Some(SseCompletionEvent::Ping)
    ));
    let collected = stream.collect_all().expect("collect 1");
    assert!(!collected.cancelled);
    assert_eq!(collected.content, "Hello");
    assert_eq!(collected.tokens, vec![101, 102, 103]);
    assert_eq!(collected.progress_events.len(), 1);
    assert_eq!(collected.progress_events[0].processed, 3);
    let fin = collected.final_chunk.expect("final");
    assert_eq!(fin.stop_reason, StopReason::LimitToken);
    assert_eq!(fin.prompt_n, Some(3));
    assert_eq!(fin.cache_n, Some(0));
    assert_eq!(fin.predicted_n, Some(3));

    // 2) Truncated SSE stream without stop:true fails closed
    let mut stream2 = client.start_completion_stream(&req).expect("stream 2");
    assert!(matches!(
        stream2.collect_all(),
        Err(WorkerError::Transport(_))
    ));

    // 3) Mid-stream SSE error fails closed
    let mut stream3 = client.start_completion_stream(&req).expect("stream 3");
    assert!(matches!(
        stream3.collect_all(),
        Err(WorkerError::Protocol(_))
    ));

    // 4) HTTP 503 fails closed on start
    assert!(matches!(
        client.start_completion_stream(&req),
        Err(WorkerError::Protocol(_))
    ));

    srv.join().expect("server join");
}

#[test]
fn sse_mid_generation_cancel_via_slot_handle_tcp_and_unix() {
    fn run_cancel_case(
        endpoint: WorkerEndpoint,
        serve: impl FnOnce(Arc<AtomicBool>) + Send + 'static,
    ) {
        let server_saw_disconnect = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&server_saw_disconnect);
        let srv = thread::spawn(move || serve(flag));

        let target = dummy_target(2, b"ckpt-c", b"tok-c");
        let client = HttpWorkerClient::new("w-cancel", endpoint, target, Duration::from_secs(5));
        let mut req = CompletionRequest::from_tokens(vec![1, 2, 3], 100);
        req.id_slot = Some(0);

        let mut stream = client.start_completion_stream(&req).expect("open stream");
        assert!(client.cancel_handle_for_slot(0).is_some());

        // Read first 2 tokens cleanly
        let mut got = Vec::new();
        for _ in 0..2 {
            match stream.next_event().expect("ev") {
                Some(SseCompletionEvent::Token(t)) => got.extend(t.tokens),
                other => panic!("expected token, got {other:?}"),
            }
        }
        assert_eq!(got, vec![201, 202]);

        // Trigger cross-thread cancel via HttpWorkerClient::cancel_active_slot(0) while stream runs!
        let client_ctl = client.clone();
        let t0 = Instant::now();
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(35));
            assert!(client_ctl.cancel_active_slot(0));
        });

        let mut saw_cancelled = false;
        let mut extra_tokens = 0usize;
        while let Some(ev) = stream.next_event().expect("next event until cancel") {
            match ev {
                SseCompletionEvent::Cancelled => {
                    saw_cancelled = true;
                    break;
                }
                SseCompletionEvent::Token(_) => {
                    extra_tokens += 1;
                    assert!(
                        extra_tokens < 20,
                        "cancel did not interrupt stream promptly"
                    );
                }
                other => panic!("unexpected event during cancel: {other:?}"),
            }
        }
        let elapsed = t0.elapsed();
        assert!(saw_cancelled, "must observe SseCompletionEvent::Cancelled");
        assert_eq!(stream.next_event().expect("after cancel"), None);
        assert!(
            elapsed < Duration::from_secs(2),
            "cancel wakeup took too long: {elapsed:?}"
        );
        cancel_thread.join().expect("cancel thread");
        drop(stream);
        assert!(client.cancel_handle_for_slot(0).is_none());

        srv.join().expect("srv join");
        assert!(
            server_saw_disconnect.load(Ordering::SeqCst),
            "server must observe client disconnect on cancel"
        );
    }

    fn serve_blocking_sse(mut s: impl Read + Write, disconnect_flag: Arc<AtomicBool>) {
        let mut br = BufReader::new(&mut s);
        let _ = read_http_req(&mut br).expect("req");
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        let _ = s.write_all(head.as_bytes());
        let _ = write_chunk(
            &mut s,
            b"data: {\"index\":0,\"content\":\"a\",\"tokens\":[201],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":1,\"tokens_evaluated\":3}\n\n",
        );
        let _ = write_chunk(
            &mut s,
            b"data: {\"index\":0,\"content\":\"b\",\"tokens\":[202],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":2,\"tokens_evaluated\":3}\n\n",
        );
        // Drip tokens slowly until the client closes the socket.
        for i in 3..200 {
            thread::sleep(Duration::from_millis(20));
            let line = format!(
                "data: {{\"index\":0,\"content\":\"x\",\"tokens\":[{}],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":{i},\"tokens_evaluated\":3}}\n\n",
                200 + i
            );
            if write_chunk(&mut s, line.as_bytes()).is_err() {
                disconnect_flag.store(true, Ordering::SeqCst);
                return;
            }
        }
    }

    // 1) TCP cancel test
    let tcp_listener = TcpListener::bind("127.0.0.1:0").expect("bind tcp");
    let tcp_addr = tcp_listener.local_addr().unwrap().to_string();
    run_cancel_case(WorkerEndpoint::Tcp(tcp_addr), move |flag| {
        let (s, _) = tcp_listener.accept().expect("accept tcp");
        serve_blocking_sse(s, flag);
    });

    // 2) Unix domain socket cancel test
    #[cfg(unix)]
    {
        let sock_path =
            std::env::temp_dir().join(format!("bellows-ctl-cancel-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        let ulistener = UnixListener::bind(&sock_path).expect("bind unix");
        let ep = WorkerEndpoint::Unix(sock_path.clone());
        run_cancel_case(ep, move |flag| {
            let (s, _) = ulistener.accept().expect("accept unix");
            serve_blocking_sse(s, flag);
        });
        let _ = std::fs::remove_file(&sock_path);
    }
}

/// Stateful mock `llama-server` over Unix domain socket backed by `MockWorker` so we can
/// drive `WorkerScheduler<HttpWorkerClient>` and S2 PD handoff primitives end-to-end.
#[cfg(unix)]
struct MockUnixLlamaDaemon {
    sock_path: std::path::PathBuf,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    state: Arc<Mutex<MockWorker>>,
}

#[cfg(unix)]
struct MockDaemonShared {
    worker: MockWorker,
    s1_rng_step: HashMap<u32, u64>,
}

#[cfg(unix)]
impl MockUnixLlamaDaemon {
    fn start(name: &str, target: ExpectedTarget, max_slots: u32) -> Self {
        let sock_path = std::env::temp_dir().join(format!(
            "bellows-ctl-daemon-{}-{}.sock",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).expect("bind unix daemon");
        listener
            .set_nonblocking(true)
            .expect("nonblocking unix listener");

        let state = Arc::new(Mutex::new(MockWorker::new(name, target.clone(), max_slots)));
        let shared = Arc::new(Mutex::new(MockDaemonShared {
            worker: MockWorker::new(name, target.clone(), max_slots),
            s1_rng_step: HashMap::new(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let state_bg = Arc::clone(&state);
        let shared_bg = Arc::clone(&shared);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut br = BufReader::new(stream.try_clone().unwrap());
                        let Some(req) = read_http_req(&mut br) else {
                            continue;
                        };
                        handle_mock_daemon_req(
                            &mut stream,
                            &req,
                            &shared_bg,
                            &state_bg,
                            &target,
                            max_slots,
                        );
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            sock_path,
            stop,
            handle: Some(handle),
            state,
        }
    }

    fn endpoint(&self) -> WorkerEndpoint {
        WorkerEndpoint::Unix(self.sock_path.clone())
    }
}

#[cfg(unix)]
impl Drop for MockUnixLlamaDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.sock_path);
    }
}

#[cfg(unix)]
fn parse_query_map(path: &str) -> (&str, HashMap<String, String>) {
    let Some((base, q)) = path.split_once('?') else {
        return (path, HashMap::new());
    };
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    (base, map)
}

#[cfg(unix)]
fn handle_mock_daemon_req(
    stream: &mut impl Write,
    req: &ParsedHttpReq,
    shared_mu: &Arc<Mutex<MockDaemonShared>>,
    mirror_mu: &Arc<Mutex<MockWorker>>,
    target: &ExpectedTarget,
    max_slots: u32,
) {
    let (base, query) = parse_query_map(&req.path);
    match (req.method.as_str(), base) {
        ("GET", "/props") => {
            let body = s1_target_props_json(target, max_slots);
            write_http_bytes(stream, 200, "application/json", body.as_bytes());
        }
        ("GET", "/health") => {
            let h = shared_mu.lock().unwrap().worker.health().unwrap();
            let body = serde_json::json!({
                "status": if h.ready { "ok" } else { "loading" },
                "slots_idle": h.slots_idle,
                "slots_processing": h.slots_processing
            })
            .to_string();
            write_http_bytes(stream, 200, "application/json", body.as_bytes());
        }
        ("GET", "/slots") => {
            let slots: Vec<_> = (0..max_slots)
                .map(|id| {
                    serde_json::json!({
                        "id": id,
                        "is_processing": false,
                        "n_ctx": target.geometry.n_ctx_slot,
                        "id_task": -1
                    })
                })
                .collect();
            let body = serde_json::Value::Array(slots).to_string();
            write_http_bytes(stream, 200, "application/json", body.as_bytes());
        }
        ("POST", "/tokenize") => {
            let val: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let text = val["content"].as_str().unwrap_or("");
            let toks: Vec<i32> = text.bytes().map(|b| 100 + b as i32).collect();
            let body = serde_json::json!({ "tokens": toks }).to_string();
            write_http_bytes(stream, 200, "application/json", body.as_bytes());
        }
        ("POST", "/completion") => {
            let val: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let slot_id = val.get("id_slot").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let n_predict = val.get("n_predict").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
            let seed = val.get("seed").and_then(|v| v.as_u64()).unwrap_or(42) as u32;
            let temp = val
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let greedy = temp <= 0.0;
            let prompt: Vec<i32> = val["prompt"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();

            let mut shared = shared_mu.lock().unwrap();
            let req_s1_rng_step = val.get("s1_rng_step").and_then(|v| v.as_u64()).unwrap_or(0);
            let restored_step = shared.s1_rng_step.remove(&slot_id).unwrap_or(0);
            let mut rng_step = if greedy {
                0
            } else if restored_step > 0 {
                restored_step
            } else {
                req_s1_rng_step
            };
            let w = &mut shared.worker;
            let cached = w
                .slot_tokens(slot_id)
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let mut common = 0usize;
            while common < cached.len() && common < prompt.len() && cached[common] == prompt[common]
            {
                common += 1;
            }
            if common < cached.len() {
                w.erase_slot(slot_id).unwrap();
                common = 0;
                rng_step = 0;
            }
            let new_tokens = prompt[common..].to_vec();
            let prompt_n = new_tokens.len();
            let cache_n = common;

            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head.as_bytes());

            let mut gen_tokens = Vec::new();
            if n_predict == 0 {
                if !new_tokens.is_empty() {
                    let _ = w
                        .step_slot(
                            slot_id,
                            &bellows_ctl::WorkerStepRequest::PrefillChunk {
                                tokens: new_tokens,
                                pos_start: common as i32,
                                sample_y0: false,
                                rng_seed: seed,
                                rng_step,
                                max_tokens: 0,
                            },
                        )
                        .unwrap();
                }
            } else {
                let first = w
                    .step_slot(
                        slot_id,
                        &bellows_ctl::WorkerStepRequest::PrefillChunk {
                            tokens: new_tokens,
                            pos_start: common as i32,
                            sample_y0: true,
                            rng_seed: if greedy { 0 } else { seed },
                            rng_step: if greedy { 0 } else { rng_step },
                            max_tokens: n_predict as u32,
                        },
                    )
                    .unwrap();
                let mut prev_tok = first.sampled_token.unwrap();
                gen_tokens.push(prev_tok);
                rng_step += 1;
                let ev = format!(
                    "data: {{\"index\":0,\"content\":\"t{prev_tok} \",\"tokens\":[{prev_tok}],\"stop\":false,\"id_slot\":{slot_id},\"tokens_predicted\":1,\"tokens_evaluated\":{}}}\n\n",
                    prompt.len()
                );
                let _ = write_chunk(stream, ev.as_bytes());

                for step in 1..n_predict {
                    let pos = w.slot_tokens(slot_id).map(|s| s.len()).unwrap_or(0) as i32;
                    let dec = w
                        .step_slot(
                            slot_id,
                            &bellows_ctl::WorkerStepRequest::DecodeToken {
                                input_token: prev_tok,
                                pos,
                                rng_seed: if greedy { 0 } else { seed },
                                rng_step: if greedy { 0 } else { rng_step },
                                decoded_so_far: step as u32,
                                max_tokens: n_predict as u32,
                            },
                        )
                        .unwrap();
                    let next_tok = dec.sampled_token.unwrap();
                    gen_tokens.push(next_tok);
                    prev_tok = next_tok;
                    rng_step += 1;
                    let ev = format!(
                        "data: {{\"index\":0,\"content\":\"t{next_tok} \",\"tokens\":[{next_tok}],\"stop\":false,\"id_slot\":{slot_id},\"tokens_predicted\":{},\"tokens_evaluated\":{}}}\n\n",
                        step + 1,
                        prompt.len()
                    );
                    let _ = write_chunk(stream, ev.as_bytes());
                }
            }
            let cached_after = w.slot_tokens(slot_id).map(|s| s.len()).unwrap_or(0);
            *mirror_mu.lock().unwrap() = w.clone();
            let fin = serde_json::json!({
                "index": 0,
                "content": "",
                "tokens": [],
                "stop": true,
                "id_slot": slot_id,
                "tokens_predicted": gen_tokens.len(),
                "tokens_evaluated": prompt.len(),
                "tokens_cached": cached_after,
                "stop_type": "limit",
                "truncated": false,
                "stopping_word": "",
                "timings": {
                    "prompt_n": prompt_n,
                    "cache_n": cache_n,
                    "predicted_n": gen_tokens.len(),
                    "prompt_ms": 1.0,
                    "predicted_ms": 2.0
                }
            });
            let fin_ev = format!("data: {fin}\n\n");
            let _ = write_chunk(stream, fin_ev.as_bytes());
            let _ = write_chunked_eof(stream);
        }
        ("POST", p) if p.starts_with("/slots/") => {
            let slot_id: u32 = p.trim_start_matches("/slots/").parse().unwrap_or(0);
            let action = query.get("action").map(String::as_str).unwrap_or("");
            match action {
                "save" => {
                    let val: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    let mut shared = shared_mu.lock().unwrap();
                    let n_tok = shared
                        .worker
                        .slot_tokens(slot_id)
                        .map(|s| s.len())
                        .unwrap_or(0);
                    let n_p = val["n_prompt_tokens"].as_u64().unwrap_or(0) as usize;
                    let has_y0 = val["has_y0"].as_bool().unwrap_or(false);
                    let meta = bellows_ctl::SaveEnvelopeMeta {
                        receipt: TransferReceipt {
                            session_id: val["session_id"].as_u64().unwrap_or(0),
                            branch_id: val["branch_id"].as_u64().unwrap_or(0),
                            n_prompt_tokens: n_p as u32,
                            n_decoded_tokens: (n_tok.saturating_sub(n_p) + usize::from(has_y0))
                                as u32,
                            pos_next: n_tok as i32,
                            y0: val["y0"].as_i64().unwrap_or(-1) as i32,
                            stop_reason: StopReason::from_u32(
                                val["stop_reason"].as_u64().unwrap_or(0) as u32,
                            )
                            .unwrap_or(StopReason::None),
                            rng_seed: val["rng_seed"].as_u64().unwrap_or(0) as u32,
                            rng_step: val["rng_step"].as_u64().unwrap_or(0),
                            sampler_config_sha256: bellows_ctl::digest_from_hex(
                                val["sampler_config_sha256"].as_str().unwrap_or(""),
                            )
                            .unwrap_or(ZERO_DIGEST),
                        },
                        has_y0,
                        finished: val["finished"].as_bool().unwrap_or(false),
                        parent_envelope_sha256: bellows_ctl::digest_from_hex(
                            val["parent_envelope_sha256"].as_str().unwrap_or(""),
                        )
                        .unwrap_or(ZERO_DIGEST),
                    };
                    let mut env = shared.worker.save_slot_envelope(slot_id, &meta).unwrap();
                    *mirror_mu.lock().unwrap() = shared.worker.clone();
                    let raw = env.to_bytes().unwrap();
                    write_http_bytes(stream, 200, "application/octet-stream", &raw);
                }
                "restore" => {
                    assert_eq!(
                        req.headers.get("content-type").map(String::as_str),
                        Some("application/octet-stream")
                    );
                    assert_eq!(query.get("format").map(String::as_str), Some("bellows_s1"));
                    let policy = RestorePolicy {
                        require_same_backend: query
                            .get("require_same_backend")
                            .map(|v| v == "1")
                            .unwrap_or(true),
                        require_same_tp_width: query
                            .get("require_same_tp_width")
                            .map(|v| v == "1")
                            .unwrap_or(false),
                        allow_compact: query
                            .get("allow_compact")
                            .map(|v| v == "1")
                            .unwrap_or(false),
                        allow_partial_only: query
                            .get("allow_partial_only")
                            .map(|v| v == "1")
                            .unwrap_or(false),
                        allow_drop_draft: query
                            .get("allow_drop_draft")
                            .map(|v| v == "1")
                            .unwrap_or(false),
                        allow_finished: query
                            .get("allow_finished")
                            .map(|v| v == "1")
                            .unwrap_or(true),
                        expected_prompt_digest: query
                            .get("expected_prompt_digest")
                            .and_then(|h| bellows_ctl::digest_from_hex(h).ok()),
                        expected_rng_seed: query
                            .get("expected_rng_seed")
                            .and_then(|s| s.parse().ok()),
                        expected_sampler_config: query
                            .get("expected_sampler_config")
                            .and_then(|h| bellows_ctl::digest_from_hex(h).ok()),
                    };
                    match StateEnvelope::from_bytes(&req.body) {
                        Ok(env) => {
                            let mut shared = shared_mu.lock().unwrap();
                            let res = shared.worker.restore_slot_envelope(slot_id, &env, &policy);
                            match res {
                                Ok(()) => {
                                    // Mirror llama-server's S1 RNG step alignment on restore!
                                    shared
                                        .s1_rng_step
                                        .insert(slot_id, env.header.receipt.rng_step);
                                    *mirror_mu.lock().unwrap() = shared.worker.clone();
                                    let sha = digest_to_hex(&sha256_bytes(&req.body));
                                    let resp = serde_json::json!({
                                        "id_slot": slot_id,
                                        "filename": sha,
                                        "n_restored": env.tokens.len(),
                                        "n_read": req.body.len(),
                                        "s1": {
                                            "envelope_id": sha,
                                            "envelope_sha256": sha,
                                            "prompt_token_digest": digest_to_hex(&env.header.prompt_token_digest),
                                            "flags": env.header.flags,
                                            "has_draft": env.has_draft(),
                                            "has_spec": env.has_spec(),
                                            "target_state_bytes": env.target_state.len(),
                                            "draft_state_bytes": env.draft_state.len(),
                                            "spec_state_bytes": env.spec_state.len(),
                                        }
                                    })
                                    .to_string();
                                    write_http_bytes(
                                        stream,
                                        200,
                                        "application/json",
                                        resp.as_bytes(),
                                    );
                                }
                                Err(err) => {
                                    let resp =
                                        serde_json::json!({"error": {"message": err.to_string()}})
                                            .to_string();
                                    write_http_bytes(
                                        stream,
                                        400,
                                        "application/json",
                                        resp.as_bytes(),
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            let resp = serde_json::json!({"error": {"message": err.to_string()}})
                                .to_string();
                            write_http_bytes(stream, 400, "application/json", resp.as_bytes());
                        }
                    }
                }
                "erase" => {
                    let mut shared = shared_mu.lock().unwrap();
                    shared.worker.erase_slot(slot_id).unwrap();
                    shared.s1_rng_step.remove(&slot_id);
                    *mirror_mu.lock().unwrap() = shared.worker.clone();
                    let resp = serde_json::json!({"id_slot": slot_id, "n_erased": 0}).to_string();
                    write_http_bytes(stream, 200, "application/json", resp.as_bytes());
                }
                _ => write_http_bytes(stream, 400, "application/json", b"{}"),
            }
        }
        _ => write_http_bytes(stream, 404, "application/json", b"{}"),
    }
}

#[cfg(unix)]
#[test]
fn worker_scheduler_drives_two_http_workers_suspend_resume_and_s1_handoff() {
    let target_a = dummy_target(2, b"ckpt-s2", b"tok-s2");
    let target_b = dummy_target(2, b"ckpt-s2", b"tok-s2");
    let daemon_a = MockUnixLlamaDaemon::start("duo-a", target_a, 2);
    let daemon_b = MockUnixLlamaDaemon::start("duo-b", target_b, 2);

    let client_a = HttpWorkerClient::discover("duo-a", daemon_a.endpoint(), Duration::from_secs(5))
        .expect("discover duo-a");
    let client_b = HttpWorkerClient::discover("duo-b", daemon_b.endpoint(), Duration::from_secs(5))
        .expect("discover duo-b");

    // Tokenize check over Unix socket
    let prompt_toks = client_a
        .tokenize("hello s2 world", false, false)
        .expect("tokenize");
    assert_eq!(prompt_toks.len(), "hello s2 world".len());

    // Reference uninterrupted run on duo-a
    let mut ref_sched = WorkerScheduler::new(bellows_ctl::SchedulerConfig {
        prefill_chunk_tokens: 7,
        ..bellows_ctl::SchedulerConfig::default()
    });
    ref_sched.register_worker(
        client_a.clone(),
        CapacityConfig {
            worker_id: "duo-a".to_string(),
            max_slots: 2,
            max_kv_pages: 64,
            page_size_tokens: 16,
            power_thermal: PowerThermalBudget::default(),
        },
    );
    ref_sched
        .submit_admission(AdmissionRequest {
            session_id: 1,
            branch_id: 0,
            class: RequestClass::Interactive,
            prompt_tokens: prompt_toks.clone(),
            max_tokens: 6,
            rng_seed: 77,
            sampler_config_sha256: ZERO_DIGEST,
            estimated_power_watts: 150.0,
            preferred_worker: Some("duo-a".to_string()),
        })
        .expect("submit ref");
    for _ in 0..16 {
        ref_sched.tick();
    }
    let ref_tokens = ref_sched.session(1).unwrap().decoded_tokens.clone();
    assert_eq!(ref_tokens.len(), 6);

    // Candidate run across TWO live HTTP/Unix workers driven by WorkerScheduler<HttpWorkerClient>:
    // - Prefill chunks + 2 decode tokens on duo-a
    // - Suspend to HostEnvelopeStore RAM (target=bytes) -> frees slot on duo-a
    // - Resume onto duo-a -> 1 more decode token
    // - Cross-worker S1 handoff duo-a -> duo-b over Unix sockets!
    // - Finish remaining tokens on duo-b -> BIT-EXACT match with ref_tokens!
    let mut sched = WorkerScheduler::new(bellows_ctl::SchedulerConfig {
        prefill_chunk_tokens: 7,
        ..bellows_ctl::SchedulerConfig::default()
    });
    sched.register_worker(
        client_a,
        CapacityConfig {
            worker_id: "duo-a".to_string(),
            max_slots: 2,
            max_kv_pages: 64,
            page_size_tokens: 16,
            power_thermal: PowerThermalBudget::default(),
        },
    );
    sched.register_worker(
        client_b,
        CapacityConfig {
            worker_id: "duo-b".to_string(),
            max_slots: 2,
            max_kv_pages: 64,
            page_size_tokens: 16,
            power_thermal: PowerThermalBudget::default(),
        },
    );
    sched
        .submit_admission(AdmissionRequest {
            session_id: 10,
            branch_id: 0,
            class: RequestClass::Interactive,
            prompt_tokens: prompt_toks,
            max_tokens: 6,
            rng_seed: 77,
            sampler_config_sha256: ZERO_DIGEST,
            estimated_power_watts: 150.0,
            preferred_worker: Some("duo-a".to_string()),
        })
        .expect("submit cand");

    // 2 prefill ticks (14 tokens / 7 = 2 chunks, y0 emitted on tick 2) + 1 decode tick = 2 decoded
    for _ in 0..3 {
        sched.tick();
    }
    assert_eq!(sched.session(10).unwrap().decoded_tokens.len(), 2);

    // Suspend to host RAM over Unix socket binary S1!
    sched
        .send_control(ControlCommand::Suspend {
            session_id: 10,
            envelope_id: Some("http-ram-s10".to_string()),
        })
        .expect("suspend");
    sched.tick();
    assert!(matches!(
        sched.session(10).unwrap().phase,
        SessionPhase::Suspended { .. }
    ));

    // Resume on duo-a, decode 1 token, then handoff duo-a -> duo-b!
    sched
        .send_control(ControlCommand::Resume {
            session_id: 10,
            target_worker: Some("duo-a".to_string()),
            policy: None,
        })
        .expect("resume");
    sched.tick();
    assert_eq!(
        sched.session(10).unwrap().active_location(),
        Some(("duo-a", 0))
    );

    sched
        .send_control(ControlCommand::Handoff {
            session_id: 10,
            target_worker: "duo-b".to_string(),
            policy: None,
        })
        .expect("handoff");
    for _ in 0..10 {
        sched.tick();
    }
    assert_eq!(
        sched.session(10).unwrap().phase,
        SessionPhase::Completed {
            stop_reason: StopReason::LimitToken
        }
    );
    assert_eq!(sched.session(10).unwrap().decoded_tokens, ref_tokens);
    assert_eq!(sched.counters().suspends_completed, 1);
    assert_eq!(sched.counters().resumes_completed, 1);
    assert_eq!(sched.counters().handoffs_completed, 1);
    assert!(daemon_b.state.lock().unwrap().restore_calls >= 1);
}

#[cfg(unix)]
#[test]
fn infire_pd_handoff_primitives_and_worker_probe_cli() {
    let target_a = dummy_target(2, b"ckpt-pd", b"tok-pd");
    let target_b = dummy_target(2, b"ckpt-pd", b"tok-pd");
    let daemon_a = MockUnixLlamaDaemon::start("pd-prefill", target_a, 1);
    let daemon_b = MockUnixLlamaDaemon::start("pd-decode", target_b, 1);

    let mut client_a =
        HttpWorkerClient::discover("pd-prefill", daemon_a.endpoint(), Duration::from_secs(5))
            .expect("discover A");
    let mut client_b =
        HttpWorkerClient::discover("pd-decode", daemon_b.endpoint(), Duration::from_secs(5))
            .expect("discover B");

    // Verify `bellows-ctl worker-probe unix://...` CLI works against the Unix daemon.
    let bin = env!("CARGO_BIN_EXE_bellows-ctl");
    let ep_str = format!("unix://{}", daemon_a.sock_path.display());
    let probe_out = std::process::Command::new(bin)
        .args(["worker-probe", &ep_str])
        .output()
        .expect("run worker-probe");
    assert!(probe_out.status.success());
    let probe_json: serde_json::Value =
        serde_json::from_slice(&probe_out.stdout).expect("probe json");
    assert_eq!(probe_json["health"]["ready"], true);
    assert_eq!(probe_json["s1_target"]["geometry"]["source_tp_width"], 2);

    // Run continuous stochastic baseline on A (prompt + 6 tokens, temp=0.7, seed=1234).
    let prompt = vec![101, 102, 103, 104, 105, 106, 107, 108];
    let sampling = CompletionSampling::seeded_dist(1234, 0.7, 40, 0.95);
    let mut base_req = CompletionRequest::from_tokens(prompt.clone(), 6);
    base_req.id_slot = Some(0);
    base_req.sampling = sampling.clone();
    let baseline = client_a
        .start_completion_stream(&base_req)
        .expect("base stream")
        .collect_all()
        .expect("base collect");
    assert_eq!(baseline.tokens.len(), 6);
    client_a.erase_slot(0).expect("erase A");

    // Infire PD handoff: A prefills + captures y0 & raw BLLWST01 bytes -> B restores & decodes remaining 5 tokens!
    let prefill = client_a
        .prefill_to_s1_envelope(
            0,
            42,
            0,
            &prompt,
            &sampling,
            ZERO_DIGEST,
            6,
            /* erase_source_slot = */ true,
        )
        .expect("prefill_to_s1");
    let y0 = prefill.y0.expect("y0 present");
    assert!(!prefill.finished);
    assert_eq!(y0, baseline.tokens[0]);
    assert!(daemon_a.state.lock().unwrap().slot_tokens(0).is_none());

    // Corrupted raw bytes MUST fail closed on BOTH client-side and server-side!
    let mut corrupt = prefill.raw_bytes.clone();
    *corrupt.last_mut().unwrap() ^= 0x01;
    assert!(
        client_b
            .restore_slot_envelope_bytes(0, &corrupt, &RestorePolicy::default())
            .is_err()
    );
    assert!(
        client_b
            .restore_slot_envelope_bytes_unchecked(0, &corrupt, &RestorePolicy::default())
            .is_err()
    );

    // Mismatched (envelope, raw_bytes) MUST fail closed on decode_from_s1_envelope!
    let mut mismatched_env = prefill.envelope.clone();
    mismatched_env.header.receipt.y0 += 1;
    assert!(
        client_b
            .decode_from_s1_envelope(
                0,
                &mismatched_env,
                &prefill.raw_bytes,
                &RestorePolicy::default(),
                5,
                &sampling,
            )
            .is_err()
    );

    // Greedy prefill_to_s1_envelope must keep rng_step=0 (no spurious RNG align on greedy)
    let greedy_pf = client_a
        .prefill_to_s1_envelope(
            0,
            43,
            0,
            &prompt,
            &CompletionSampling::greedy(),
            ZERO_DIGEST,
            6,
            true,
        )
        .expect("greedy prefill");
    assert_eq!(greedy_pf.envelope.header.receipt.rng_step, 0);
    assert_eq!(greedy_pf.envelope.header.receipt.rng_seed, 0);

    // Valid PD handoff onto B: zero prompt re-prefill (cache_n == prompt.len(), prompt_n == 1 for y0)!
    let mut dec_stream = client_b
        .decode_from_s1_envelope(
            0,
            &prefill.envelope,
            &prefill.raw_bytes,
            &RestorePolicy::default(),
            5,
            &sampling,
        )
        .expect("decode_from_s1");
    let dec = dec_stream.collect_all().expect("decode collect");
    let fin = dec.final_chunk.expect("decode final");
    assert_eq!(fin.cache_n, Some(prompt.len() as u32));
    assert_eq!(fin.prompt_n, Some(1));

    let mut combined = vec![y0];
    combined.extend_from_slice(&dec.tokens);
    assert_eq!(combined, baseline.tokens);
}

#[test]
fn http_chunked_extensions_trailers_fixed_truncation_and_endpoint_parse() {
    // WorkerEndpoint::parse validation
    assert!(WorkerEndpoint::parse("https://127.0.0.1:8080").is_err());
    assert!(WorkerEndpoint::parse("http://127.0.0.1:8080/v1").is_err());
    assert!(WorkerEndpoint::parse("127.0.0.1:8080 bad").is_err());
    assert!(WorkerEndpoint::parse("unix://").is_err());
    assert_eq!(
        WorkerEndpoint::parse("http://127.0.0.1:8080/").expect("valid http"),
        WorkerEndpoint::Tcp("127.0.0.1:8080".to_string())
    );

    let target = dummy_target(1, b"ckpt-http", b"tok-http");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap().to_string();

    let srv = thread::spawn(move || {
        // Conn 1: Chunked with BWS before ';ext=val', uppercase hex, and trailers after 0\r\n
        {
            let (mut s, _) = listener.accept().expect("accept 1");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 1");
            let ev = "data: {\"index\":0,\"content\":\"ok\",\"tokens\":[77],\"stop\":true,\"id_slot\":0,\"tokens_predicted\":1,\"tokens_evaluated\":1,\"tokens_cached\":1,\"stop_type\":\"limit\",\"truncated\":false,\"stopping_word\":\"\"}\n\n";
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            // Send chunk size in UPPERCASE hex with BWS before extension + trailer after 0\r\n
            let chunk_hdr = format!("{:X} ;ext=1;foo=\"bar\"\r\n", ev.len());
            s.write_all(chunk_hdr.as_bytes()).unwrap();
            s.write_all(ev.as_bytes()).unwrap();
            s.write_all(b"\r\n0 ;final=true\r\nX-Trailer: done\r\n\r\n")
                .unwrap();
            s.flush().unwrap();
        }
        // Conn 2: FixedLength Content-Length truncated before EOF -> MUST fail closed!
        {
            let (mut s, _) = listener.accept().expect("accept 2");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 2");
            let partial = b"{\"status\":\"ok\"";
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                partial.len() + 20
            );
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(partial).unwrap();
            s.flush().unwrap();
        }
        // Conn 3: Truncated chunk trailer (EOF before blank line) -> MUST fail closed!
        {
            let (mut s, _) = listener.accept().expect("accept 3");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 3");
            let ev = "data: {\"index\":0,\"content\":\"ok\",\"tokens\":[77],\"stop\":true,\"id_slot\":0,\"tokens_predicted\":1,\"tokens_evaluated\":1,\"tokens_cached\":1,\"stop_type\":\"limit\",\"truncated\":false,\"stopping_word\":\"\"}\n\n";
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            write_chunk(&mut s, ev.as_bytes()).unwrap();
            s.write_all(b"0\r\nX-Trailer: truncated").unwrap();
            s.flush().unwrap();
        }
        // Conn 4: Cancel while blocked before HTTP response headers arrive
        {
            let (mut s, _) = listener.accept().expect("accept 4");
            let mut br = BufReader::new(s.try_clone().unwrap());
            let _ = read_http_req(&mut br).expect("req 4");
            // Hold connection open without sending headers until client cancels
            let mut buf = [0u8; 16];
            let _ = s.read(&mut buf);
        }
    });

    let client = HttpWorkerClient::new(
        "w-http",
        WorkerEndpoint::Tcp(addr),
        target,
        Duration::from_secs(5),
    );
    let mut req = CompletionRequest::from_tokens(vec![1], 1);
    req.id_slot = Some(0);

    // 1) Uppercase hex + BWS chunk-ext + trailers succeeds cleanly
    let col = client
        .start_completion_stream(&req)
        .expect("stream 1")
        .collect_all()
        .expect("collect 1");
    assert_eq!(col.content, "ok");
    assert_eq!(col.tokens, vec![77]);

    // 2) Truncated FixedLength response fails closed with Transport error
    assert!(matches!(
        client.check_health(),
        Err(WorkerError::Transport(_))
    ));

    // 3) Truncated chunk trailer fails closed on stream finish
    let mut s3 = client.start_completion_stream(&req).expect("stream 3");
    assert!(matches!(s3.collect_all(), Err(WorkerError::Transport(_))));

    // 4) Cancel while waiting for response headers reports Transport (cancelled), not Protocol
    let ctl = client.clone();
    let cancel_t = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctl.cancel_active_slot(0) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
    });
    let res4 = client.start_completion_stream(&req);
    cancel_t.join().expect("cancel join");
    assert!(matches!(res4, Err(WorkerError::Transport(_))));

    srv.join().expect("srv join");
}

#[cfg(unix)]
#[test]
fn worker_scheduler_stochastic_s1_rng_step_and_branch_seed_isolation() {
    let target = dummy_target(2, b"ckpt-stoch", b"tok-stoch");
    let daemon_a = MockUnixLlamaDaemon::start("stoch-a", target.clone(), 2);
    let daemon_b = MockUnixLlamaDaemon::start("stoch-b", target, 2);

    let sampling = CompletionSampling::seeded_dist(4242, 0.7, 40, 0.95);
    let client_a =
        HttpWorkerClient::discover("stoch-a", daemon_a.endpoint(), Duration::from_secs(5))
            .expect("discover A")
            .with_sampling(sampling.clone());
    let client_b =
        HttpWorkerClient::discover("stoch-b", daemon_b.endpoint(), Duration::from_secs(5))
            .expect("discover B")
            .with_sampling(sampling.clone());

    let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80];

    // Continuous stochastic baseline on daemon_a (seed=4242, 6 tokens)
    let mut base_req = CompletionRequest::from_tokens(prompt.clone(), 6);
    base_req.id_slot = Some(0);
    base_req.sampling = sampling.clone();
    let base_4242 = client_a
        .start_completion_stream(&base_req)
        .expect("base stream")
        .collect_all()
        .expect("base collect")
        .tokens;
    assert_eq!(base_4242.len(), 6);
    client_a.erase_slot_s1(0).expect("erase A");

    // Continuous stochastic baseline for branched seed=9999 after first 2 tokens
    let mut sched = WorkerScheduler::new(bellows_ctl::SchedulerConfig {
        prefill_chunk_tokens: 4,
        ..bellows_ctl::SchedulerConfig::default()
    });
    sched.register_worker(
        client_a,
        CapacityConfig {
            worker_id: "stoch-a".to_string(),
            max_slots: 2,
            max_kv_pages: 64,
            page_size_tokens: 16,
            power_thermal: PowerThermalBudget::default(),
        },
    );
    sched.register_worker(
        client_b,
        CapacityConfig {
            worker_id: "stoch-b".to_string(),
            max_slots: 2,
            max_kv_pages: 64,
            page_size_tokens: 16,
            power_thermal: PowerThermalBudget::default(),
        },
    );
    sched
        .submit_admission(AdmissionRequest {
            session_id: 1,
            branch_id: 0,
            class: RequestClass::Interactive,
            prompt_tokens: prompt,
            max_tokens: 6,
            rng_seed: 4242,
            sampler_config_sha256: ZERO_DIGEST,
            estimated_power_watts: 150.0,
            preferred_worker: Some("stoch-a".to_string()),
        })
        .expect("submit");

    // 2 prefill ticks + 1 decode tick = 2 decoded tokens (rng_step advances 0 -> 1 -> 2!)
    for _ in 0..3 {
        sched.tick();
    }
    assert_eq!(sched.session(1).unwrap().decoded_tokens, base_4242[..2]);

    // Suspend -> branch session 2 with DIFFERENT rng_seed=9999 -> resume session 1 on stoch-b, session 2 on stoch-a
    sched
        .send_control(ControlCommand::Suspend {
            session_id: 1,
            envelope_id: Some("stoch-ram".to_string()),
        })
        .expect("suspend");
    sched.tick();
    sched
        .send_control(ControlCommand::Branch {
            source_session_id: 1,
            new_session_id: 2,
            new_branch_id: 1,
            new_max_tokens: Some(6),
            new_rng_seed: Some(9999),
        })
        .expect("branch");
    sched
        .send_control(ControlCommand::Resume {
            session_id: 1,
            target_worker: Some("stoch-b".to_string()),
            policy: None,
        })
        .expect("resume 1");
    sched
        .send_control(ControlCommand::Resume {
            session_id: 2,
            target_worker: Some("stoch-a".to_string()),
            policy: None,
        })
        .expect("resume 2");

    for _ in 0..16 {
        sched.tick();
    }
    assert_eq!(sched.session(1).unwrap().decoded_tokens, base_4242);
    let branch_toks = &sched.session(2).unwrap().decoded_tokens;
    assert_eq!(branch_toks.len(), 6);
    assert_eq!(&branch_toks[..2], &base_4242[..2]);
    assert_ne!(
        &branch_toks[2..],
        &base_4242[2..],
        "branch with new_rng_seed=9999 must use its own seed rather than HttpWorkerClient default"
    );
}

#[test]
fn cancel_active_slot_aborts_overlapping_streams_on_same_slot() {
    let target = dummy_target(1, b"ckpt-ovl", b"tok-ovl");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap().to_string();

    let srv = thread::spawn(move || {
        let mut handlers = Vec::new();
        for _ in 0..2 {
            let (mut s, _) = listener.accept().expect("accept");
            handlers.push(thread::spawn(move || {
                let mut br = BufReader::new(s.try_clone().unwrap());
                let _ = read_http_req(&mut br).expect("req");
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                let _ = s.write_all(head.as_bytes());
                let _ = write_chunk(
                    &mut s,
                    b"data: {\"index\":0,\"content\":\"a\",\"tokens\":[1],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":1,\"tokens_evaluated\":1}\n\n",
                );
                for _ in 0..100 {
                    thread::sleep(Duration::from_millis(20));
                    if write_chunk(
                        &mut s,
                        b"data: {\"index\":0,\"content\":\"x\",\"tokens\":[2],\"stop\":false,\"id_slot\":0,\"tokens_predicted\":2,\"tokens_evaluated\":1}\n\n",
                    )
                    .is_err()
                    {
                        break;
                    }
                }
            }));
        }
        for h in handlers {
            h.join().expect("handler join");
        }
    });

    let client = HttpWorkerClient::new(
        "w-ovl",
        WorkerEndpoint::Tcp(addr),
        target,
        Duration::from_secs(5),
    );
    let mut req = CompletionRequest::from_tokens(vec![1], 100);
    req.id_slot = Some(0);

    let mut s1 = client.start_completion_stream(&req).expect("s1");
    let mut s2 = client.start_completion_stream(&req).expect("s2");
    assert!(matches!(
        s1.next_event().expect("s1 tok"),
        Some(SseCompletionEvent::Token(_))
    ));
    assert!(matches!(
        s2.next_event().expect("s2 tok"),
        Some(SseCompletionEvent::Token(_))
    ));

    // A single cancel_active_slot(0) MUST abort BOTH overlapping streams without orphaning s1!
    assert!(client.cancel_active_slot(0));
    let mut s1_cancelled = false;
    while let Some(ev) = s1.next_event().expect("s1 drain") {
        if ev == SseCompletionEvent::Cancelled {
            s1_cancelled = true;
            break;
        }
    }
    let mut s2_cancelled = false;
    while let Some(ev) = s2.next_event().expect("s2 drain") {
        if ev == SseCompletionEvent::Cancelled {
            s2_cancelled = true;
            break;
        }
    }
    assert!(s1_cancelled, "first stream must not be orphaned on cancel");
    assert!(s2_cancelled, "second stream must be cancelled");
    drop(s1);
    drop(s2);
    assert!(client.cancel_handle_for_slot(0).is_none());

    srv.join().expect("srv join");
}
