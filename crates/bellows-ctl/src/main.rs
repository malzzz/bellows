use bellows_ctl::{HttpWorkerClient, StateEnvelope, WorkerEndpoint, digest_to_hex, sha256_bytes};
use bellows_hw::{SafetyLimits, evaluate_safety, query_macos_applesmc, query_macos_vega_telemetry};
use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Duration;

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  bellows-ctl inspect-envelope <path>");
    eprintln!("  bellows-ctl hw-status");
    eprintln!("  bellows-ctl worker-probe <tcp://host:port|unix:///path.sock>");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inspect-envelope") => {
            let Some(path) = args.get(1) else {
                print_usage();
                return ExitCode::from(2);
            };
            let bytes = match fs::read(path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read {path}: {e}");
                    return ExitCode::from(1);
                }
            };
            match StateEnvelope::from_bytes(&bytes) {
                Ok(env) => {
                    let out = serde_json::json!({
                        "valid": true,
                        "bytes": bytes.len(),
                        "envelope_sha256": digest_to_hex(&sha256_bytes(&bytes)),
                        "version": env.header.version,
                        "flags": env.header.flags,
                        "checkpoint_sha256": digest_to_hex(&env.header.checkpoint_sha256),
                        "tokenizer_sha256": digest_to_hex(&env.header.tokenizer_sha256),
                        "prompt_token_digest": digest_to_hex(&env.header.prompt_token_digest),
                        "all_tokens_digest": digest_to_hex(&env.header.all_tokens_digest),
                        "parent_envelope_sha256": digest_to_hex(&env.header.parent_envelope_sha256),
                        "payload_sha256": digest_to_hex(&env.header.payload_sha256),
                        "geometry": env.header.geometry,
                        "receipt": env.header.receipt,
                        "n_tokens": env.tokens.len(),
                        "target_state_bytes": env.target_state.len(),
                        "draft_state_bytes": env.draft_state.len(),
                        "spec_state_bytes": env.spec_state.len(),
                        "rng_state_bytes": env.rng_state.len(),
                    });
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out).expect("json serialize")
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("invalid S1 envelope {path}: {err}");
                    ExitCode::from(1)
                }
            }
        }
        Some("hw-status") => {
            let smc = query_macos_applesmc();
            let dies = query_macos_vega_telemetry();
            let safety = smc
                .as_ref()
                .map(|s| evaluate_safety(s, &dies, &SafetyLimits::default()));
            let out = serde_json::json!({
                "smc": smc,
                "dies": dies,
                "safety_ok": matches!(safety, Some(Ok(()))),
                "violations": match safety {
                    Some(Err(v)) => v,
                    _ => Vec::new(),
                },
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).expect("json serialize")
            );
            ExitCode::SUCCESS
        }
        Some("worker-probe") => {
            let Some(raw_ep) = args.get(1) else {
                print_usage();
                return ExitCode::from(2);
            };
            let ep = match WorkerEndpoint::parse(raw_ep) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("invalid worker endpoint {raw_ep}: {err}");
                    return ExitCode::from(2);
                }
            };
            let client = match HttpWorkerClient::discover("probe", ep, Duration::from_secs(10)) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("worker discovery failed: {err}");
                    return ExitCode::from(1);
                }
            };
            let health = match client.check_health() {
                Ok(h) => h,
                Err(err) => {
                    eprintln!("worker health failed: {err}");
                    return ExitCode::from(1);
                }
            };
            let slots = client.slots_status().unwrap_or_default();
            let out = serde_json::json!({
                "worker_id": client.worker_id(),
                "health": health,
                "s1_target": client.expected_target(),
                "slots": slots,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).expect("json serialize")
            );
            ExitCode::SUCCESS
        }
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}
