"""Export train-only stage-protection tables and run matched live llama-server A/B validation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tools.c15.cache_sim import count_ubatch_freqs
from tools.c15.capture import parse_moe_cache_log
from tools.c15.trace_v2 import read_trace_v2
from tools.c15.workloads import PromptSpec, build_glm_c15ab_workload


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(port: int, proc: subprocess.Popen, timeout: float = 600.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            st = _http_json(f"http://127.0.0.1:{port}/health", timeout=5.0)
            if st.get("status") == "ok":
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout}s")


def parse_stage_prot_log(log_text: str) -> dict:
    """Parse stage_prot initialization and exit counters from llama-server log."""
    res: dict = {
        "disabled": False,
        "enabled_line": None,
        "switches": 0,
        "fallback_switches": 0,
        "prot_hits": 0,
        "prot_fills": 0,
    }
    if "stage_prot disabled via TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1" in log_text:
        res["disabled"] = True
    m = re.search(r"(llama_moe_cache: stage_prot enabled from .*)", log_text)
    if m:
        res["enabled_line"] = m.group(1).strip()
    m = re.search(
        r"llama_moe_cache: stage_prot: switches = (\d+) \(fallback = (\d+)\), prot_hits = (\d+), prot_fills = (\d+)",
        log_text,
    )
    if m:
        res["switches"] = int(m.group(1))
        res["fallback_switches"] = int(m.group(2))
        res["prot_hits"] = int(m.group(3))
        res["prot_fills"] = int(m.group(4))
    return res


def export_prot_tables(
    trace_path: Path,
    manifest_path: Path,
    out_dir: Path,
    stage_rho: float = 0.75,
    global_rho: float = 0.50,
    fallback_rho: float = 0.50,
) -> dict:
    """Export strictly train-split MOECACHE_STAGE_PROT_V1 tables for global and stage arms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = read_trace_v2(trace_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_reqs = {r["req_id"] for r in manifest["requests"] if r["split"] == "train"}
    train_sessions = sorted({r["session_id"] for r in manifest["requests"] if r["split"] == "train"})
    test_sessions = sorted({r["session_id"] for r in manifest["requests"] if r["split"] == "test"})
    assert set(train_sessions).isdisjoint(set(test_sessions)), "train/test session leakage detected"

    train_routes = [r for r in trace.routes if r.req_id in train_reqs]
    freqs = count_ubatch_freqs(train_routes, stage_names=trace.stages)
    n_expert = trace.header.n_expert
    phys_layers = sorted({l.phys_layer for l in trace.header.layers if l.expert_bytes > 0})

    def write_stage_section(
        fp,
        stage_name: str,
        rho: float,
        counts: Dict[Tuple[int, int], float],
        fallback_counts: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> None:
        fp.write(f"STAGE {stage_name} {rho:.6f}\n")
        # Write exact rank order matching rank_group_pooled (primary count desc, fallback desc, phys asc, expert asc).
        # Combine primary + tiny scaled fallback into a strictly order-preserving score so C++ sorting is exact.
        max_fb = max(fallback_counts.values(), default=0.0) if fallback_counts else 0.0
        fb_scale = 1.0 / (max_fb + 10.0) if max_fb > 0.0 else 0.0
        rows = []
        for pil in phys_layers:
            for e in range(n_expert):
                c = counts.get((pil, e), 0.0)
                fb = fallback_counts.get((pil, e), 0.0) if fallback_counts else 0.0
                score = c + fb * fb_scale
                rows.append((score, -pil, -e, pil, e))
        rows.sort(reverse=True)
        for score, _, _, pil, e in rows:
            fp.write(f"{pil} {e} {score:.8f}\n")

    global_path = out_dir / f"glm54_global_rho{int(round(global_rho * 100))}.prot"
    with open(global_path, "w", encoding="utf-8") as fp:
        fp.write("MOECACHE_STAGE_PROT_V1\n")
        fp.write(f"# Train-only global frequency table (sessions={train_sessions}, reqs={len(train_reqs)})\n")
        write_stage_section(fp, "__default__", global_rho, freqs["global"])

    stage_path = out_dir / f"glm54_stage_rho{int(round(stage_rho * 100))}.prot"
    stages = sorted(freqs["stage"].keys())
    with open(stage_path, "w", encoding="utf-8") as fp:
        fp.write("MOECACHE_STAGE_PROT_V1\n")
        fp.write(f"# Train-only stage frequency table (sessions={train_sessions}, reqs={len(train_reqs)})\n")
        write_stage_section(fp, "__default__", fallback_rho, freqs["global"])
        for st in stages:
            write_stage_section(fp, st, stage_rho, freqs["stage"][st], fallback_counts=freqs["global"])

    meta = {
        "train_sessions": train_sessions,
        "test_sessions": test_sessions,
        "n_train_reqs": len(train_reqs),
        "stages": stages,
        "stage_rho": stage_rho,
        "global_rho": global_rho,
        "fallback_rho": fallback_rho,
        "global_prot_path": str(global_path),
        "stage_prot_path": str(stage_path),
    }
    meta_path = out_dir / "prot_export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[c15-live] exported train-only .prot tables -> {global_path}, {stage_path}", flush=True)
    return meta


def _stream_completion(port: int, body: dict, timeout: float = 900.0) -> dict:
    """Send streaming /completion request and record exact per-token and per-burst timestamps."""
    payload = dict(body)
    payload["stream"] = True
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.monotonic()
    tok_times: List[float] = []
    tokens: List[int] = []
    content_parts: List[str] = []
    final_timings: dict = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            js_str = line[5:].strip()
            if not js_str:
                continue
            ev = json.loads(js_str)
            now = time.monotonic()
            ev_toks = ev.get("tokens")
            if isinstance(ev_toks, list) and ev_toks:
                for t in ev_toks:
                    tokens.append(int(t))
                    tok_times.append(now)
            elif ev.get("content"):
                # fallback if token array omitted on intermediate chunk
                tok_times.append(now)
            if ev.get("content"):
                content_parts.append(ev["content"])
            if ev.get("stop"):
                final_timings = ev.get("timings", {})
                break

    t_end = time.monotonic()
    ttft_ms = (tok_times[0] - t_start) * 1000.0 if tok_times else (t_end - t_start) * 1000.0
    itl_all_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    # With MTP speculative decoding, multiple accepted tokens in one verify step arrive in a sub-5ms burst.
    # Track both raw per-token ITL and step-burst gaps (> 5 ms between SSE events) so tail stalls are transparent.
    itl_burst_ms = [g for g in itl_all_ms if g >= 5.0]
    return {
        "wall_s": round(t_end - t_start, 4),
        "ttft_ms": round(ttft_ms, 2),
        "itl_all_ms": [round(x, 2) for x in itl_all_ms],
        "itl_burst_ms": [round(x, 2) for x in itl_burst_ms],
        "tokens": tokens,
        "content_prefix": "".join(content_parts)[:120],
        "timings": final_timings,
    }


def _pct_summary(vals: Sequence[float]) -> dict:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": round(float(arr.max()), 2),
    }


def build_live_heldout_specs(sessions: Sequence[int], include_missing: int = 1, n_predict: int = 32) -> List[PromptSpec]:
    """Select strictly held-out test sessions (and optional unlabeled requests) from the canonical GLM workload."""
    full = build_glm_c15ab_workload(n_predict=n_predict)
    sess_set = set(sessions)
    selected = [sp for sp in full if sp.split == "test" and sp.session_id in sess_set]
    if include_missing > 0:
        missing = [sp for sp in full if sp.split == "missing_label"][:include_missing]
        selected.extend(missing)
    return selected


def run_live_arm(
    arm_name: str,
    server_cmd: List[str],
    specs: List[PromptSpec],
    out_dir: Path,
    prot_path: Optional[Path] = None,
    prot_disable: bool = False,
    capture_trace: bool = False,
) -> dict:
    """Run one live llama-server arm over held-out specs with SSE TTFT/ITL capture."""
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    log_path = out_dir / f"{arm_name}.server.log"
    res_path = out_dir / f"{arm_name}.result.json"
    trace_path = out_dir / f"{arm_name}.mt02"

    env = dict(os.environ)
    env.pop("TOSH_MOE_CACHE_STAGE_PROT_PATH", None)
    env.pop("TOSH_MOE_CACHE_STAGE_PROT_DISABLE", None)
    env.pop("TOSH_MOE_TRACE_V2", None)
    if prot_path is not None:
        env["TOSH_MOE_CACHE_STAGE_PROT_PATH"] = str(prot_path)
    if prot_disable:
        env["TOSH_MOE_CACHE_STAGE_PROT_DISABLE"] = "1"
    if capture_trace:
        env["TOSH_MOE_TRACE_V2"] = str(trace_path)

    cmd = list(server_cmd) + ["--host", "127.0.0.1", "--port", str(port), "-lv", "4"]
    req_rows: List[dict] = []
    t_wall0 = time.monotonic()

    with open(log_path, "w", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
        try:
            _wait_health(port, proc, timeout=600.0)
            t_ready = time.monotonic() - t_wall0
            print(f"[c15-live:{arm_name}] ready on port {port} in {t_ready:.2f}s (n_reqs={len(specs)})", flush=True)

            for idx, sp in enumerate(specs):
                body = {
                    "prompt": sp.prompt,
                    "n_predict": sp.n_predict,
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": False,
                    "ignore_eos": True,
                    "return_tokens": True,
                    "trace_stage": sp.stage,
                    "trace_session": sp.session_id,
                    "trace_request": sp.req_id,
                }
                sr = _stream_completion(port, body, timeout=900.0)
                timings = sr["timings"]
                row = {
                    **asdict(sp),
                    "wall_s": sr["wall_s"],
                    "ttft_ms": sr["ttft_ms"],
                    "prompt_n": timings.get("prompt_n", 0),
                    "prompt_ms": timings.get("prompt_ms", 0.0),
                    "prompt_per_second": timings.get("prompt_per_second", 0.0),
                    "predicted_n": timings.get("predicted_n", 0),
                    "predicted_ms": timings.get("predicted_ms", 0.0),
                    "predicted_per_second": timings.get("predicted_per_second", 0.0),
                    "draft_n": timings.get("draft_n", 0),
                    "draft_n_accepted": timings.get("draft_n_accepted", 0),
                    "itl_all_summary": _pct_summary(sr["itl_all_ms"]),
                    "itl_burst_summary": _pct_summary(sr["itl_burst_ms"]),
                    "itl_all_ms": sr["itl_all_ms"],
                    "itl_burst_ms": sr["itl_burst_ms"],
                    "tokens": sr["tokens"],
                    "content_prefix": sr["content_prefix"],
                }
                req_rows.append(row)
                print(
                    f"[c15-live:{arm_name}] {idx + 1}/{len(specs)} req={sp.req_id} sess={sp.session_id} "
                    f"st={sp.stage or '<empty>'} ttft={row['ttft_ms']:.0f}ms "
                    f"tg={row['predicted_n']} ({row['predicted_per_second']:.2f} t/s) "
                    f"itl_p95={row['itl_all_summary']['p95']:.0f}ms burst_p95={row['itl_burst_summary']['p95']:.0f}ms",
                    flush=True,
                )
        finally:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=120.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30.0)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    cache_stats = parse_moe_cache_log(log_text)
    prot_stats = parse_stage_prot_log(log_text)

    # Aggregate latency metrics overall and by stage
    all_ttft = [r["ttft_ms"] for r in req_rows]
    all_itl = [x for r in req_rows for x in r["itl_all_ms"]]
    all_burst = [x for r in req_rows for x in r["itl_burst_ms"]]
    tot_pred_n = sum(r["predicted_n"] for r in req_rows)
    tot_pred_ms = sum(r["predicted_ms"] for r in req_rows)
    tot_prompt_n = sum(r["prompt_n"] for r in req_rows)
    tot_prompt_ms = sum(r["prompt_ms"] for r in req_rows)

    by_stage: Dict[str, dict] = {}
    for st in sorted({r["stage"] or "<empty>" for r in req_rows}):
        srows = [r for r in req_rows if (r["stage"] or "<empty>") == st]
        sp_n = sum(r["predicted_n"] for r in srows)
        sp_ms = sum(r["predicted_ms"] for r in srows)
        by_stage[st] = {
            "n_reqs": len(srows),
            "ttft_ms": _pct_summary([r["ttft_ms"] for r in srows]),
            "itl_all_ms": _pct_summary([x for r in srows for x in r["itl_all_ms"]]),
            "itl_burst_ms": _pct_summary([x for r in srows for x in r["itl_burst_ms"]]),
            "decode_tps": round(sp_n / (sp_ms / 1000.0), 3) if sp_ms > 0 else 0.0,
        }

    result = {
        "arm_name": arm_name,
        "prot_path": str(prot_path) if prot_path else None,
        "prot_disable": prot_disable,
        "trace_path": str(trace_path) if capture_trace else None,
        "server_log": str(log_path),
        "total_wall_s": round(time.monotonic() - t_wall0, 3),
        "moe_cache_stats": cache_stats,
        "stage_prot_stats": prot_stats,
        "summary": {
            "n_reqs": len(req_rows),
            "total_prompt_tokens": tot_prompt_n,
            "total_predicted_tokens": tot_pred_n,
            "agg_prompt_tps": round(tot_prompt_n / (tot_prompt_ms / 1000.0), 3) if tot_prompt_ms > 0 else 0.0,
            "agg_decode_tps": round(tot_pred_n / (tot_pred_ms / 1000.0), 3) if tot_pred_ms > 0 else 0.0,
            "total_predicted_s": round(tot_pred_ms / 1000.0, 3),
            "ttft_ms": _pct_summary(all_ttft),
            "itl_all_ms": _pct_summary(all_itl),
            "itl_burst_ms": _pct_summary(all_burst),
        },
        "by_stage": by_stage,
        "requests": req_rows,
    }
    res_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[c15-live:{arm_name}] cache={cache_stats}", flush=True)
    print(f"[c15-live:{arm_name}] stage_prot={prot_stats}", flush=True)
    print(f"[c15-live:{arm_name}] summary={result['summary']}", flush=True)
    return result


def compare_live_arms(result_paths: Sequence[Path], out_path: Path) -> dict:
    """Compare live arms on greedy parity, live uploaded MiB, TTFT, p95 ITL, and decode tok/s."""
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in result_paths]
    ref = arms[0]
    ref_tokens = {r["req_id"]: r["tokens"] for r in ref["requests"]}
    parity_checks = {}
    for arm in arms:
        exact_reqs = 0
        exact_toks = 0
        tot_toks = 0
        mismatches = []
        for r in arm["requests"]:
            rt = ref_tokens[r["req_id"]]
            ct = r["tokens"]
            tot_toks += max(len(rt), len(ct))
            if rt == ct:
                exact_reqs += 1
                exact_toks += len(rt)
            else:
                first_diff = next((i for i in range(min(len(rt), len(ct))) if rt[i] != ct[i]), min(len(rt), len(ct)))
                exact_toks += first_diff
                mismatches.append({"req_id": r["req_id"], "first_diff": first_diff, "ref_len": len(rt), "cand_len": len(ct)})
        parity_checks[arm["arm_name"]] = {
            "exact_reqs": f"{exact_reqs}/{len(arm['requests'])}",
            "exact_tokens": f"{exact_toks}/{tot_toks}",
            "all_exact": len(mismatches) == 0,
            "mismatches": mismatches,
        }

    report = {
        "ref_arm": ref["arm_name"],
        "parity": parity_checks,
        "arms": [
            {
                "arm_name": a["arm_name"],
                "prot_path": a["prot_path"],
                "prot_disable": a["prot_disable"],
                "total_wall_s": a["total_wall_s"],
                "moe_cache_stats": a["moe_cache_stats"],
                "stage_prot_stats": a["stage_prot_stats"],
                "summary": a["summary"],
                "by_stage": a["by_stage"],
            }
            for a in arms
        ],
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="C15-A live stage-protection export and A/B validator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_exp = sub.add_parser("export", help="Export train-only MOECACHE_STAGE_PROT_V1 tables.")
    sp_exp.add_argument("--trace", type=Path, required=True)
    sp_exp.add_argument("--manifest", type=Path, required=True)
    sp_exp.add_argument("--out-dir", type=Path, required=True)
    sp_exp.add_argument("--stage-rho", type=float, default=0.75)
    sp_exp.add_argument("--global-rho", type=float, default=0.50)
    sp_exp.add_argument("--fallback-rho", type=float, default=0.50)

    sp_run = sub.add_parser("run-arm", help="Run one live llama-server arm.")
    sp_run.add_argument("--arm-name", required=True)
    sp_run.add_argument("--out-dir", type=Path, required=True)
    sp_run.add_argument("--sessions", default="200,201")
    sp_run.add_argument("--include-missing", type=int, default=1)
    sp_run.add_argument("--n-predict", type=int, default=32)
    sp_run.add_argument("--prot-path", type=Path, default=None)
    sp_run.add_argument("--prot-disable", action="store_true")
    sp_run.add_argument("--capture-trace", action="store_true")
    sp_run.add_argument("server_cmd", nargs=argparse.REMAINDER)

    sp_cmp = sub.add_parser("compare", help="Compare live arm JSON results.")
    sp_cmp.add_argument("--out", type=Path, required=True)
    sp_cmp.add_argument("results", nargs="+", type=Path)

    args = ap.parse_args()
    if args.cmd == "export":
        export_prot_tables(
            args.trace, args.manifest, args.out_dir,
            stage_rho=args.stage_rho, global_rho=args.global_rho, fallback_rho=args.fallback_rho,
        )
        return 0
    if args.cmd == "run-arm":
        cmd = args.server_cmd[1:] if args.server_cmd[:1] == ["--"] else args.server_cmd
        if not cmd:
            ap.error("pass llama-server command after --")
        sessions = [int(x) for x in args.sessions.split(",") if x.strip()]
        specs = build_live_heldout_specs(sessions, include_missing=args.include_missing, n_predict=args.n_predict)
        run_live_arm(
            args.arm_name, cmd, specs, args.out_dir,
            prot_path=args.prot_path, prot_disable=args.prot_disable, capture_trace=args.capture_trace,
        )
        return 0
    if args.cmd == "compare":
        rep = compare_live_arms(args.results, args.out)
        print(json.dumps(rep["parity"], indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
