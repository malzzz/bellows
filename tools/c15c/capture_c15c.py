"""C15-C.0 live telemetry capture for GLM-5.4 + MTP3 on 4x Vega II Duo."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from tools.c15.capture import parse_moe_cache_log

MODEL_PATH = "/Users/malzzz/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2-00001-of-00019.gguf"
DRAFT_PATH = "/Users/malzzz/GLM-5.4-LoopAware-IQ2/mtp-GLM-5.4-Q3_K_S.gguf"
SERVER_BIN = "./bellows-llama/build/bin/llama-server"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0).read())
            if r.get("status") == "ok":
                return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError("llama-server health timeout")


def _stream_req(
    port: int,
    body: Dict[str, Any],
    cancel_after_tokens: Optional[int] = None,
    timeout: float = 900.0,
) -> Dict[str, Any]:
    payload = dict(body)
    payload["stream"] = True
    payload["return_tokens"] = True
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    tok_times: List[float] = []
    tokens: List[int] = []
    content_parts: List[str] = []
    timings: Dict[str, Any] = {}
    cancelled = False
    error_msg = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                js_str = line[5:].strip()
                if not js_str:
                    continue
                ev = json.loads(js_str)
                now = time.monotonic()
                if ev.get("error"):
                    error_msg = str(ev["error"])
                    break
                ev_toks = ev.get("tokens")
                if isinstance(ev_toks, list) and ev_toks:
                    for tok in ev_toks:
                        tokens.append(int(tok))
                        tok_times.append(now)
                if ev.get("content"):
                    content_parts.append(ev["content"])
                if cancel_after_tokens is not None and len(tokens) >= cancel_after_tokens:
                    cancelled = True
                    break
                if ev.get("stop"):
                    timings = ev.get("timings", {})
                    break
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    t1 = time.monotonic()
    ttft_ms = (tok_times[0] - t0) * 1000.0 if tok_times else (t1 - t0) * 1000.0
    itl_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    return {
        "wall_s": round(t1 - t0, 4),
        "ttft_ms": round(ttft_ms, 2),
        "n_tokens": len(tokens),
        "tokens": tokens,
        "content": "".join(content_parts),
        "itl_ms": [round(x, 2) for x in itl_ms],
        "timings": timings,
        "cancelled": cancelled,
        "error": error_msg,
    }


def _make_filler_block(tag: str, n_repeats: int) -> str:
    """Deterministic technical code/log prose (~85 tokens per repeat) for growing session turns."""
    unit = (
        f"// Module {tag}: lock-free ring segment and Metal command buffer residency audit.\n"
        "struct SegmentLease {\n"
        "    uint64_t generation_id;\n"
        "    uint32_t die_mask;\n"
        "    uint32_t kv_pages_reserved;\n"
        "    uint32_t moe_slots_released;\n"
        "    float    expected_miss_delta_mib;\n"
        "};\n"
        "/* Verify draining of prior command buffers before transferring ownership across pools. */\n"
    )
    return "".join(unit.replace(tag, f"{tag}_{i}") for i in range(n_repeats))


def build_growing_session_turns() -> List[Dict[str, Any]]:
    """4-turn growing conversation with exact prefix reuse (cache_prompt=true).

    Cumulative prompt sizes: ~280 -> ~820 -> ~1,900 -> ~3,980 tokens.
    """
    base = (
        "You are an expert GPU systems engineer auditing KV cache and MoE expert cache residency "
        "on a 4-die AMD Radeon Pro Vega II Duo MacPro7,1 server. Keep answers concise and technical.\n\n"
    )
    turns: List[Dict[str, Any]] = []
    # Turn 1: ~190 tokens (stage: plan)
    t1_add = (
        "Turn 1 (plan): Review the initial memory layout below and outline the 3 main invariants "
        "for safe buffer ownership transitions.\n"
        + _make_filler_block("t1_plan", 1)
        + "\nAnswer concisely:\n"
    )
    turns.append({"turn": 1, "req_id": 1001, "stage": "plan", "delta": base + t1_add, "n_predict": 32})

    # Turn 2: +~290 tokens -> ~510 cumulative (stage: code_edit)
    t2_add = (
        "\nTurn 2 (code_edit): Extend the lease structure with rollback verification for the "
        "following segment definitions.\n"
        + _make_filler_block("t2_code", 3)
        + "\nProvide the C++ helper signature:\n"
    )
    turns.append({"turn": 2, "req_id": 1002, "stage": "code_edit", "delta": t2_add, "n_predict": 32})

    # Turn 3: +~470 tokens -> ~1,010 cumulative (stage: debug_log)
    t3_add = (
        "\nTurn 3 (debug_log): Diagnose the asymmetric die headroom across MTL0..MTL3 from these "
        "trace excerpts and identify the limiting die.\n"
        + _make_filler_block("t3_dbg", 5)
        + "\nRoot cause summary:\n"
    )
    turns.append({"turn": 3, "req_id": 1003, "stage": "debug_log", "delta": t3_add, "n_predict": 32})

    # Turn 4: +~970 tokens -> ~2,010 cumulative (stage: prose_doc)
    t4_add = (
        "\nTurn 4 (prose_doc): Summarize the operational trade-off between static splits and "
        "dynamic borrowing given the telemetry blocks below.\n"
        + _make_filler_block("t4_doc", 11)
        + "\nExecutive conclusion:\n"
    )
    turns.append({"turn": 4, "req_id": 1004, "stage": "prose_doc", "delta": t4_add, "n_predict": 32})
    return turns


def run_growing_arm(
    arm_name: str,
    n_ctx: int,
    moe_cache_mib: int,
    die_mib_env: Optional[str],
    out_dir: Path,
    ts: str = "27,22,28,23",
    n_ubatch: int = 512,
    ctk: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    log_path = out_dir / f"{arm_name}.server.log"
    trace_path = out_dir / f"{arm_name}.c15c.jsonl"
    res_path = out_dir / f"{arm_name}.result.json"

    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "-md", DRAFT_PATH,
        "--spec-draft-n-max", "3",
        "-sm", "layer",
        "-ts", ts,
        "-ngl", "999",
        "-cmoe",
        "--moe-cache-mib", str(moe_cache_mib),
        "-c", str(n_ctx),
        "-b", "512",
        "-ub", str(n_ubatch),
        "-np", "1",
        "-fa", "on",
        "-fit", "off",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", "4",
    ]
    if ctk:
        cmd += ["-ctk", ctk, "-ctv", ctk]

    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "4"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["TOSH_C15C_TRACE"] = str(trace_path)
    if die_mib_env:
        env["TOSH_MOE_CACHE_DIE_MIB"] = die_mib_env
    else:
        env.pop("TOSH_MOE_CACHE_DIE_MIB", None)

    turns = build_growing_session_turns()
    turn_results: List[Dict[str, Any]] = []
    prompt_so_far = ""
    t_wall0 = time.monotonic()

    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            ready_s = _wait_health(port, proc, timeout=240.0)
            print(f"[c15c] {arm_name} ready in {ready_s:.2f}s (c={n_ctx}, die_mib={die_mib_env or moe_cache_mib})", flush=True)
            for td in turns:
                prompt_so_far += td["delta"]
                body = {
                    "prompt": prompt_so_far,
                    "n_predict": td["n_predict"],
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": True,
                    "ignore_eos": True,
                    "trace_stage": td["stage"],
                    "trace_session": 300,
                    "trace_request": td["req_id"],
                }
                r = _stream_req(port, body)
                # Append deterministic continuation so prefix matches cleanly on next turn
                prompt_so_far += r["content"]
                tim = r["timings"]
                rec = {
                    "turn": td["turn"],
                    "req_id": td["req_id"],
                    "stage": td["stage"],
                    **r,
                }
                turn_results.append(rec)
                print(
                    f"  [turn {td['turn']}] pp_n={tim.get('prompt_n')} cached={tim.get('cache_n')} "
                    f"ttft={r['ttft_ms']:.1f}ms tg={r['n_tokens']} ({tim.get('predicted_per_second', 0.0):.3f} t/s) "
                    f"wall={r['wall_s']:.2f}s err={r['error']}",
                    flush=True,
                )
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=60.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30.0)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    cache_stats = parse_moe_cache_log(log_text)
    summary = {
        "arm": arm_name,
        "n_ctx": n_ctx,
        "moe_cache_mib": moe_cache_mib,
        "die_mib_env": die_mib_env,
        "ts": ts,
        "n_ubatch": n_ubatch,
        "ctk": ctk or "f16",
        "total_wall_s": round(time.monotonic() - t_wall0, 3),
        "moe_cache_stats": cache_stats,
        "trace_path": str(trace_path),
        "log_path": str(log_path),
        "turns": turn_results,
    }
    res_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[c15c] {arm_name} done -> {res_path} | cache={cache_stats}", flush=True)
    return summary


def run_multi_request_probe(out_dir: Path) -> Dict[str, Any]:
    """Live -np 4 --kv-unified probe exercising short arrival during long prefill, cancel, prefix reuse, and idle purge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    arm_name = "multi_np4_c2048"
    log_path = out_dir / f"{arm_name}.server.log"
    trace_path = out_dir / f"{arm_name}.c15c.jsonl"
    res_path = out_dir / f"{arm_name}.result.json"

    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "-md", DRAFT_PATH,
        "--spec-draft-n-max", "3",
        "-sm", "layer",
        "-ts", "27,22,28,23",
        "-ngl", "999",
        "-cmoe",
        "--moe-cache-mib", "73728",
        "-c", "2048",
        "-b", "512",
        "-ub", "512",
        "-np", "4",
        "--kv-unified",
        "-fa", "on",
        "-fit", "off",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", "4",
    ]
    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "4"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["TOSH_C15C_TRACE"] = str(trace_path)
    env["TOSH_MOE_CACHE_DIE_MIB"] = "19000,18000,20800,16000"

    shared_sys = "System architecture specification:\n" + _make_filler_block("sys_shared", 4) + "\n"
    long_prompt = shared_sys + "Long analysis prompt:\n" + _make_filler_block("long_req", 8) + "\nSummary:\n"
    short_prompt = shared_sys + "Short question: list two invariants for Metal residency.\nAnswer:\n"
    cancel_prompt = shared_sys + "Verbose checklist:\n" + _make_filler_block("cancel_req", 5) + "\nDetails:\n"

    results: Dict[str, Any] = {}
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            ready_s = _wait_health(port, proc, timeout=240.0)
            print(f"[c15c-multi] ready in {ready_s:.2f}s", flush=True)

            # 1) Seed idle slot with shared prefix (~380 tokens)
            results["seed_prefix"] = _stream_req(port, {
                "prompt": shared_sys + "Seed turn: confirm ready.\n",
                "n_predict": 8,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "plan",
                "trace_session": 400,
                "trace_request": 2001,
            })
            print(f"  [seed] ttft={results['seed_prefix']['ttft_ms']}ms wall={results['seed_prefix']['wall_s']}s", flush=True)

            # 2) Launch long prompt (~1050 tok) + short arrival 1.5s later + cancellable req 3.0s later
            def call_req(name: str, delay_s: float, body: Dict[str, Any], cancel_after: Optional[int] = None):
                if delay_s > 0:
                    time.sleep(delay_s)
                r = _stream_req(port, body, cancel_after_tokens=cancel_after)
                print(
                    f"  [{name}] ttft={r['ttft_ms']:.1f}ms n_tok={r['n_tokens']} wall={r['wall_s']:.2f}s "
                    f"cancelled={r['cancelled']} err={r['error']}",
                    flush=True,
                )
                return name, r

            with ThreadPoolExecutor(max_workers=3) as ex:
                futs = [
                    ex.submit(call_req, "long_bg", 0.0, {
                        "prompt": long_prompt,
                        "n_predict": 16,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                        "ignore_eos": True,
                        "trace_stage": "code_edit",
                        "trace_session": 401,
                        "trace_request": 2002,
                    }),
                    ex.submit(call_req, "short_late", 1.5, {
                        "prompt": short_prompt,
                        "n_predict": 12,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                        "ignore_eos": True,
                        "trace_stage": "plan",
                        "trace_session": 402,
                        "trace_request": 2003,
                    }),
                    ex.submit(call_req, "cancel_mid", 3.0, {
                        "prompt": cancel_prompt,
                        "n_predict": 48,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                        "ignore_eos": True,
                        "trace_stage": "debug_log",
                        "trace_session": 403,
                        "trace_request": 2004,
                    }, 4),
                ]
                for fut in futs:
                    k, v = fut.result()
                    results[k] = v
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=60.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30.0)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    summary = {
        "arm": arm_name,
        "trace_path": str(trace_path),
        "log_path": str(log_path),
        "moe_cache_stats": parse_moe_cache_log(log_text),
        "requests": results,
    }
    res_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[c15c-multi] wrote {res_path}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("growing_compare", "multi_request", "parity_probe"), required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/c15c/live_cal"))
    args = ap.parse_args()

    if args.mode == "growing_compare":
        # Equal per-die total VRAM budget (preserving >= 2.4 GiB free on all 4 dies incl. MTL1 display jitter):
        # 128K optimal static per-die: 19000,18000,20800,16000 = 73,800 MiB (72.07 GiB)
        # 8K optimal static per-die  : 22200,21000,24600,19200 = 87,000 MiB (84.96 GiB)  (+12.89 GiB lent!)
        r_128k = run_growing_arm(
            "static_128k_opt",
            n_ctx=131072,
            moe_cache_mib=73800,
            die_mib_env="19000,18000,20800,16000",
            out_dir=args.out_dir,
        )
        time.sleep(3.0)
        r_8k = run_growing_arm(
            "static_8k_opt",
            n_ctx=8192,
            moe_cache_mib=87000,
            die_mib_env="22200,21000,24600,19200",
            out_dir=args.out_dir,
        )
        # Verify exact greedy parity across arms!
        parity = []
        for t1, t2 in zip(r_128k["turns"], r_8k["turns"]):
            eq = (t1["tokens"] == t2["tokens"]) and (len(t1["tokens"]) > 0)
            parity.append({"turn": t1["turn"], "n_tok": len(t1["tokens"]), "exact_parity": eq})
        comp = {"parity": parity, "all_parity": all(p["exact_parity"] for p in parity)}
        (args.out_dir / "growing_compare_summary.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
        print(f"[c15c] growing_compare parity: {comp}", flush=True)
    elif args.mode == "parity_probe":
        # Isolate n_ctx (8K vs 128K) at identical MoE cache budget (19000,18000,20800,16000)
        r_8k_same = run_growing_arm(
            "static_8k_same_moe",
            n_ctx=8192,
            moe_cache_mib=73800,
            die_mib_env="19000,18000,20800,16000",
            out_dir=args.out_dir,
        )
        p128 = args.out_dir / "static_128k_opt.result.json"
        p8 = args.out_dir / "static_8k_opt.result.json"
        comp: Dict[str, Any] = {}
        if p128.exists() and p8.exists():
            r128 = json.loads(p128.read_text(encoding="utf-8"))
            r8 = json.loads(p8.read_text(encoding="utf-8"))
            rows = []
            for t128, t8, tsame in zip(r128["turns"], r8["turns"], r_8k_same["turns"]):
                rows.append({
                    "turn": tsame["turn"],
                    "eq_128k_same_moe": tsame["tokens"] == t128["tokens"],
                    "eq_8k_larger_moe": tsame["tokens"] == t8["tokens"],
                    "first_diff_vs_128k": next((i for i, (a, b) in enumerate(zip(tsame["tokens"], t128["tokens"])) if a != b), None),
                    "first_diff_vs_8k": next((i for i, (a, b) in enumerate(zip(tsame["tokens"], t8["tokens"])) if a != b), None),
                })
            comp = {"turns": rows}
            (args.out_dir / "parity_probe_summary.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
            print(f"[c15c] parity_probe summary: {json.dumps(comp)}", flush=True)
    else:
        run_multi_request_probe(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
