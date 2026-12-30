"""Capture MOETRC02 traces from llama-server under bellows-gpu-run."""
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

from tools.c15.workloads import (
    PromptSpec,
    build_glm_c15ab_workload,
    build_inkling_c15b_workload,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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


def parse_moe_cache_log(log_text: str) -> dict:
    """Parse llama_moe_cache exit stats from llama-server -lv 4 log."""
    res: dict = {"ubatch_le8": None, "ubatch_gt8": None, "large_copy": None, "dio_mib": None}
    for key, pat in [
        (
            "ubatch_le8",
            r"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB",
        ),
        (
            "ubatch_gt8",
            r"llama_moe_cache: ubatch\s+> 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB",
        ),
    ]:
        m = re.search(pat, log_text)
        if m:
            res[key] = {
                "hits": int(m.group(1)),
                "misses": int(m.group(2)),
                "cpu": int(m.group(3)),
                "hit_rate_pct": float(m.group(4)),
                "uploaded_mib": float(m.group(5)),
            }
    m = re.search(r"llama_moe_cache: large batches: (\d+) experts copied from the cache, ([0-9.]+) MiB", log_text)
    if m:
        res["large_copy"] = {"experts": int(m.group(1)), "mib": float(m.group(2))}
    m = re.search(r"llama_moe_cache: direct I/O: ([0-9.]+) MiB read", log_text)
    if m:
        res["dio_mib"] = float(m.group(1))
    return res


def run_capture(
    server_cmd: list[str],
    specs: list[PromptSpec],
    out_dir: Path,
    trace_name: str,
    enable_trace: bool = True,
    reasoning_budget: int | None = None,
    ignore_eos: bool = True,
) -> dict:
    """Launch llama-server, run workload specs sequentially, and collect trace + responses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    trace_path = out_dir / trace_name
    log_path = out_dir / f"{Path(trace_name).stem}.server.log"
    meta_path = out_dir / f"{Path(trace_name).stem}.manifest.json"

    env = dict(os.environ)
    if enable_trace:
        env["TOSH_MOE_TRACE_V2"] = str(trace_path)
    else:
        env.pop("TOSH_MOE_TRACE_V2", None)

    cmd = list(server_cmd) + ["--host", "127.0.0.1", "--port", str(port), "-lv", "4"]
    results: list[dict] = []
    t_wall0 = time.monotonic()

    with open(log_path, "w", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
        try:
            _wait_health(port, proc, timeout=600.0)
            t_ready = time.monotonic() - t_wall0
            print(f"[c15-capture] server ready on port {port} in {t_ready:.2f}s (n_specs={len(specs)})", flush=True)

            for idx, sp in enumerate(specs):
                body = {
                    "prompt": sp.prompt,
                    "n_predict": sp.n_predict,
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": False,
                    "ignore_eos": ignore_eos,
                    "return_tokens": True,
                    "trace_stage": sp.stage,
                    "trace_session": sp.session_id,
                    "trace_request": sp.req_id,
                }
                if reasoning_budget is not None:
                    body["reasoning_budget_tokens"] = reasoning_budget
                t0 = time.monotonic()
                resp = _http_json(f"http://127.0.0.1:{port}/completion", body, timeout=900.0)
                dt = time.monotonic() - t0
                timings = resp.get("timings", {})
                toks = resp.get("tokens", [])
                rec = {
                    **asdict(sp),
                    "wall_s": round(dt, 4),
                    "prompt_n": timings.get("prompt_n", 0),
                    "prompt_ms": timings.get("prompt_ms", 0.0),
                    "prompt_per_second": timings.get("prompt_per_second", 0.0),
                    "predicted_n": timings.get("predicted_n", 0),
                    "predicted_ms": timings.get("predicted_ms", 0.0),
                    "predicted_per_second": timings.get("predicted_per_second", 0.0),
                    "draft_n": timings.get("draft_n", 0),
                    "draft_n_accepted": timings.get("draft_n_accepted", 0),
                    "tokens": toks,
                    "content_prefix": resp.get("content", "")[:120],
                }
                results.append(rec)
                if (idx + 1) % 4 == 0 or idx + 1 == len(specs):
                    print(
                        f"[c15-capture] {idx + 1}/{len(specs)} req={sp.req_id} split={sp.split} "
                        f"stage={sp.stage or '<empty>'} pp={rec['prompt_n']} ({rec['prompt_per_second']:.1f} t/s) "
                        f"tg={rec['predicted_n']} ({rec['predicted_per_second']:.2f} t/s) wall={dt:.2f}s",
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
    manifest = {
        "trace_path": str(trace_path) if enable_trace else None,
        "server_log": str(log_path),
        "server_cmd": cmd,
        "enable_trace": enable_trace,
        "total_wall_s": round(time.monotonic() - t_wall0, 3),
        "moe_cache_stats": cache_stats,
        "requests": results,
    }
    meta_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[c15-capture] wrote manifest -> {meta_path}", flush=True)
    if cache_stats["ubatch_le8"] is not None:
        print(f"[c15-capture] live llama_moe_cache stats: {cache_stats}", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture C15-A/C15-B MOETRC02 routing traces from llama-server.")
    ap.add_argument("--workload", choices=("inkling_c15b", "glm_c15ab", "glm_smoke", "inkling_parity"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--trace-name", default="trace.mt02")
    ap.add_argument("--n-predict", type=int, default=None)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--reasoning-budget", type=int, default=None)
    ap.add_argument("server_cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.server_cmd[1:] if args.server_cmd[:1] == ["--"] else args.server_cmd
    if not cmd:
        ap.error("pass llama-server command after --")

    if args.workload == "inkling_c15b":
        specs = build_inkling_c15b_workload(n_predict=args.n_predict or 64)
    elif args.workload == "inkling_parity":
        specs = build_inkling_c15b_workload(n_predict=args.n_predict or 32)[:4]
    elif args.workload == "glm_c15ab":
        specs = build_glm_c15ab_workload(n_predict=args.n_predict or 32)
    elif args.workload == "glm_smoke":
        specs = build_glm_c15ab_workload(n_predict=args.n_predict or 16)[:6]
    else:
        raise ValueError(args.workload)

    run_capture(
        server_cmd=cmd,
        specs=specs,
        out_dir=args.out_dir,
        trace_name=args.trace_name,
        enable_trace=not args.no_trace,
        reasoning_budget=args.reasoning_budget,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
