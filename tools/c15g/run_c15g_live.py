"""C15-G live 4-die GLM-5.4 + MTP3 validation harness: ABBA, 128K, elastic refill, eviction/fail, KL, and UBC control."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tools.c15.capture import parse_moe_cache_log
from tools.c15c.bench_elastic_live import _get_props, _parse_c15c_resizes
from tools.c15c.capture_c15c import (
    DRAFT_PATH,
    MODEL_PATH,
    SERVER_BIN,
    _free_port,
    _make_filler_block,
    _stream_req,
    _wait_health,
)
from tools.c15e.run_c15e import (
    _build_c15e_workload_turns,
    _parse_server_compute_and_splits,
    _stop_server,
)
from tools.c15g.macos_vm_mon import (
    VMGuardMonitor,
    glm54_shard_paths,
    measure_files_ubc_gib,
    query_vm_snapshot,
)

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

# Matched-headroom budgets from C15-E (>= 2.5 GiB free VRAM/die with C15-E owner prefill ON)
MOE_8K_HEADROOM_MIB = "20400,20400,22400,17400"
MOE_128K_HEADROOM_MIB = "16800,17400,19200,14400"
ELASTIC_MIN_MIB = "19200,19600,20800,15800"
ELASTIC_MAX_MIB = "16800,17400,18000,13200"


def _parse_kv_list(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected KEY=VAL, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def parse_host_tier_log(log_text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "policy": None,
        "budget_mib": 0.0,
        "headroom_mib": 0.0,
        "used_mib": 0.0,
        "peak_used_mib": 0.0,
        "shadow_mib": 0.0,
        "hits": 0,
        "hit_mib": 0.0,
        "hit_pct": 0.0,
        "cold_misses": 0,
        "cold_miss_mib": 0.0,
        "cap_misses": 0,
        "cap_miss_mib": 0.0,
        "evictions": 0,
        "shadow_evictions": 0,
        "failed_fills": 0,
        "pressure_pauses": 0,
        "chunks_rebalanced": 0,
        "chunks_shed": 0,
        "dio_read_mib": 0.0,
        "dio_disabled_after_fail": False,
        "startup_line": None,
    }
    for line in log_text.splitlines():
        if "C15-G bounded host_tier enabled" in line or "C15-G host tier enabled:" in line:
            out["enabled"] = True
            out["startup_line"] = line.strip()
        m_dio = re.search(r"llama_moe_cache:\s+direct I/O:\s+([0-9.]+)\s+MiB read(.*)", line)
        if m_dio:
            out["dio_read_mib"] = float(m_dio.group(1))
            if "disabled after a failed read" in m_dio.group(2):
                out["dio_disabled_after_fail"] = True
        m = re.search(
            r"llama_moe_cache:\s+host_tier\s+\(policy=([a-z_]+)\):\s+"
            r"budget = ([0-9.]+) MiB \(headroom = ([0-9.]+) MiB\),\s+"
            r"used = ([0-9.]+) MiB \(peak = ([0-9.]+) MiB, shadow = ([0-9.]+) MiB\),\s+"
            r"hits = (\d+) \(([0-9.]+) MiB, ([0-9.]+)%\),\s+"
            r"cold = (\d+) \(([0-9.]+) MiB\),\s+"
            r"cap = (\d+) \(([0-9.]+) MiB\),\s+"
            r"evict = (\d+) \(shadow = (\d+)\),\s+"
            r"failed = (\d+),\s+pressure_pauses = (\d+)"
            r"(?:,\s+rebal = (\d+),\s+shed = (\d+))?",
            line,
        )
        if m:
            out["enabled"] = True
            out["policy"] = m.group(1)
            out["budget_mib"] = float(m.group(2))
            out["headroom_mib"] = float(m.group(3))
            out["used_mib"] = float(m.group(4))
            out["peak_used_mib"] = float(m.group(5))
            out["shadow_mib"] = float(m.group(6))
            out["hits"] = int(m.group(7))
            out["hit_mib"] = float(m.group(8))
            out["hit_pct"] = float(m.group(9))
            out["cold_misses"] = int(m.group(10))
            out["cold_miss_mib"] = float(m.group(11))
            out["cap_misses"] = int(m.group(12))
            out["cap_miss_mib"] = float(m.group(13))
            out["evictions"] = int(m.group(14))
            out["shadow_evictions"] = int(m.group(15))
            out["failed_fills"] = int(m.group(16))
            out["pressure_pauses"] = int(m.group(17))
            if m.group(18) is not None:
                out["chunks_rebalanced"] = int(m.group(18))
            if m.group(19) is not None:
                out["chunks_shed"] = int(m.group(19))
    return out


def summarize_c15c_trace(trace_path: Optional[Path]) -> Dict[str, Any]:
    if trace_path is None or not trace_path.exists():
        return {}
    steps = []
    min_free = [999.0, 999.0, 999.0, 999.0]
    miss_b = [0, 0, 0, 0]
    lcopy_b = [0, 0, 0, 0]
    ldio_b = [0, 0, 0, 0]
    host_hit_b = [0, 0, 0, 0]
    hbm_filled_max = [0, 0, 0, 0]
    hbm_reserved = [0, 0, 0, 0]
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != "step":
            continue
        dies = rec.get("dies", [])
        if len(dies) < 4:
            continue
        for i in range(4):
            d = dies[i]
            min_free[i] = min(min_free[i], float(d.get("vram_free", d.get("vram_free_bytes", 0))) / GIB)
            miss_b[i] += int(d.get("moe_miss_bytes", 0))
            lcopy_b[i] += int(d.get("moe_lcopy_bytes", 0))
            ldio_b[i] += int(d.get("moe_ldio_bytes", 0))
            host_hit_b[i] += int(d.get("moe_host_hit_bytes", 0))
            hbm_filled_max[i] = max(hbm_filled_max[i], int(d.get("moe_live", d.get("moe_filled_bytes", 0))))
            hbm_reserved[i] = int(d.get("moe_reserved", d.get("moe_reserved_bytes", 0)))
        steps.append(rec)
    return {
        "n_steps": len(steps),
        "min_vram_free_gib": [round(x, 2) for x in min_free] if steps else [],
        "hbm_reserved_gib": [round(x / GIB, 3) for x in hbm_reserved],
        "hbm_filled_peak_gib": [round(x / GIB, 3) for x in hbm_filled_max],
        "decode_miss_gib_by_die": [round(x / GIB, 3) for x in miss_b],
        "lcopy_gib_by_die": [round(x / GIB, 3) for x in lcopy_b],
        "ldio_gib_by_die": [round(x / GIB, 3) for x in ldio_b],
        "host_hit_gib_by_die": [round(x / GIB, 3) for x in host_hit_b],
        "total_decode_miss_gib": round(sum(miss_b) / GIB, 3),
        "total_lcopy_gib": round(sum(lcopy_b) / GIB, 3),
        "total_ldio_gib": round(sum(ldio_b) / GIB, 3),
        "total_host_hit_gib": round(sum(host_hit_b) / GIB, 3),
    }


def summarize_c15e_miss_sources(trace_path: Optional[Path]) -> Dict[str, Any]:
    """Compute exact measured miss-source distribution for C15-F and OPT1."""
    if trace_path is None or not trace_path.exists():
        return {}
    buckets = {
        "decode_slot": collections.Counter(),
        "prefill_large": collections.Counter(),
        "total": collections.Counter(),
    }
    by_die = {i: collections.Counter() for i in range(4)}
    by_phys_layer = collections.defaultdict(collections.Counter)
    eval_list = []
    cur_eval: Dict[int, Dict[str, Any]] = {}

    records: List[Dict[str, Any]] = []
    eb_by_pil: Dict[int, int] = {}
    proj_eb_by_pil: Dict[int, Dict[str, int]] = collections.defaultdict(dict)
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rt = rec.get("type")
        if rt not in ("slot_cache", "proj"):
            continue
        records.append(rec)
        pil = int(rec.get("phys_il", -1))
        if pil < 0:
            continue
        if rt == "slot_cache":
            eb = int(rec.get("expert_bytes", 0))
            if eb > 0:
                eb_by_pil[pil] = eb
            elif pil not in eb_by_pil:
                gpu_fills = int(rec.get("cold_misses", 0)) - int(rec.get("cpu_misses", 0))
                up_b = int(rec.get("upload_bytes", 0))
                if gpu_fills > 0 and up_b > 0:
                    eb_by_pil[pil] = up_b // gpu_fills
        else:
            p_eb = int(rec.get("expert_bytes", 0))
            pname = str(rec.get("proj", rec.get("tensor", "")))
            if p_eb > 0 and pname:
                proj_eb_by_pil[pil][pname] = p_eb
    for pil, pmap in proj_eb_by_pil.items():
        if pil not in eb_by_pil and pmap:
            eb_by_pil[pil] = sum(pmap.values())

    for rec in records:
        rt = rec.get("type")
        eseq = int(rec.get("eval_seq", 0))
        ntok = int(rec.get("n_tokens", 0))
        owner = int(rec.get("owner", 0))
        pil = int(rec.get("phys_il", -1))
        ev_b = cur_eval.setdefault(eseq, {
            "eval_seq": eseq,
            "n_tokens": ntok,
            "path": "prefill_large" if rt == "proj" else "decode_slot",
            "hbm_hit_bytes": 0,
            "host_hit_bytes": 0,
            "dio_bytes": 0,
            "mmap_bytes": 0,
            "total_us": 0,
            "reload_or_dio_us": 0,
        })

        if rt == "slot_cache":
            # In slot_cache, upload_bytes = total HBM miss upload bytes (host_hit + dio + mmap).
            up_b = int(rec.get("upload_bytes", 0))
            hh_b = int(rec.get("host_hit_bytes", 0))
            dio_b = int(rec.get("dio_bytes", 0))
            mm_b = int(rec.get("mmap_bytes", 0))
            lh = int(rec.get("local_hits", 0))
            cm = int(rec.get("cold_misses", 0))
            gpu_fills = cm - int(rec.get("cpu_misses", 0))
            exp_b = int(rec.get("expert_bytes", 0))
            if exp_b <= 0:
                exp_b = eb_by_pil.get(pil, (up_b // gpu_fills) if gpu_fills > 0 else 0)
            hbm_b = lh * exp_b
            bname = "decode_slot"
            us_wait = int(rec.get("reload_us", 0))
            us_tot = int(rec.get("total_us", 0))
        else:
            hbm_b = int(rec.get("lcopy_bytes", 0))
            hh_b = int(rec.get("host_hit_bytes", 0))
            dio_b = int(rec.get("dio_bytes", 0))
            mm_b = int(rec.get("mmap_bytes", 0))
            up_b = hh_b + dio_b + mm_b
            lh = int(rec.get("local_hits", 0))
            cm = int(rec.get("cold_misses", 0)) + int(rec.get("remote_hits", 0))
            bname = "prefill_large"
            us_wait = int(rec.get("dio_us", 0)) + int(rec.get("mmap_us", 0))
            us_tot = int(rec.get("total_us", 0))

        for b in (buckets[bname], buckets["total"]):
            b["events"] += 1
            b["local_hits"] += lh
            b["hbm_misses"] += cm
            b["hbm_hit_bytes"] += hbm_b
            b["host_hit_bytes"] += hh_b
            b["dio_bytes"] += dio_b
            b["mmap_bytes"] += mm_b
            b["h2d_upload_bytes"] += up_b
            b["wait_us"] += us_wait
            b["total_us"] += us_tot
        if 0 <= owner < 4:
            by_die[owner]["events"] += 1
            by_die[owner]["hbm_hit_bytes"] += hbm_b
            by_die[owner]["host_hit_bytes"] += hh_b
            by_die[owner]["dio_bytes"] += dio_b
            by_die[owner]["mmap_bytes"] += mm_b
            by_die[owner]["h2d_upload_bytes"] += up_b
            by_die[owner]["wait_us"] += us_wait
            by_die[owner]["total_us"] += us_tot
        if pil >= 0:
            by_phys_layer[pil]["events"] += 1
            by_phys_layer[pil]["host_hit_bytes"] += hh_b
            by_phys_layer[pil]["dio_bytes"] += dio_b
            by_phys_layer[pil]["mmap_bytes"] += mm_b
            by_phys_layer[pil]["hbm_hit_bytes"] += hbm_b
            by_phys_layer[pil]["h2d_upload_bytes"] += up_b
            by_phys_layer[pil]["wait_us"] += us_wait
            by_phys_layer[pil]["total_us"] += us_tot
        ev_b["hbm_hit_bytes"] += hbm_b
        ev_b["host_hit_bytes"] += hh_b
        ev_b["dio_bytes"] += dio_b
        ev_b["mmap_bytes"] += mm_b
        ev_b["total_us"] += us_tot
        ev_b["reload_or_dio_us"] += us_wait

    def _fmt(c: collections.Counter) -> Dict[str, Any]:
        miss_tot = c["host_hit_bytes"] + c["dio_bytes"] + c["mmap_bytes"]
        dem_tot = c["hbm_hit_bytes"] + miss_tot
        return {
            "events": int(c["events"]),
            "hbm_hit_gib": round(c["hbm_hit_bytes"] / GIB, 3),
            "host_hit_gib": round(c["host_hit_bytes"] / GIB, 3),
            "dio_nvme_gib": round(c["dio_bytes"] / GIB, 3),
            "mmap_fallback_gib": round(c["mmap_bytes"] / GIB, 3),
            "h2d_upload_gib": round(c["h2d_upload_bytes"] / GIB, 3),
            "miss_host_share_pct": round(100.0 * c["host_hit_bytes"] / max(1, miss_tot), 2),
            "miss_dio_share_pct": round(100.0 * c["dio_bytes"] / max(1, miss_tot), 2),
            "miss_mmap_share_pct": round(100.0 * c["mmap_bytes"] / max(1, miss_tot), 2),
            "all_demand_hbm_pct": round(100.0 * c["hbm_hit_bytes"] / max(1, dem_tot), 2),
            "all_demand_host_pct": round(100.0 * c["host_hit_bytes"] / max(1, dem_tot), 2),
            "all_demand_nvme_pct": round(100.0 * (c["dio_bytes"] + c["mmap_bytes"]) / max(1, dem_tot), 2),
            "wait_s": round(c["wait_us"] / 1e6, 3),
            "total_s": round(c["total_us"] / 1e6, 3),
        }

    # Summarize looped layers (26..53) vs non-looped layers
    looped = collections.Counter()
    non_looped = collections.Counter()
    for pil, cnt in by_phys_layer.items():
        tgt = looped if 26 <= pil <= 53 else non_looped
        tgt.update(cnt)

    for k in sorted(cur_eval.keys()):
        e = cur_eval[k]
        if e["n_tokens"] > 8:
            eval_list.append({
                "eval_seq": e["eval_seq"],
                "n_tokens": e["n_tokens"],
                "hbm_hit_gib": round(e["hbm_hit_bytes"] / GIB, 3),
                "host_hit_gib": round(e["host_hit_bytes"] / GIB, 3),
                "dio_gib": round(e["dio_bytes"] / GIB, 3),
                "mmap_gib": round(e["mmap_bytes"] / GIB, 3),
                "wait_s": round(e["reload_or_dio_us"] / 1e6, 3),
            })

    return {
        "decode_slot": _fmt(buckets["decode_slot"]),
        "prefill_large": _fmt(buckets["prefill_large"]),
        "total": _fmt(buckets["total"]),
        "by_die": {f"MTL{i}": _fmt(by_die[i]) for i in range(4)},
        "looped_26_53": _fmt(looped),
        "non_looped": _fmt(non_looped),
        "large_prefill_evals": eval_list,
    }


def _launch_server_c15g(
    n_ctx: int,
    moe_cache_mib: int,
    die_mib: str,
    log_path: Path,
    c15c_trace: Optional[Path],
    c15e_trace: Optional[Path],
    extra_env: Dict[str, str],
    direct_io: int = 1,
    n_batch: int = 512,
    n_ubatch: int = 512,
    ts: str = "27,22,28,23",
    use_draft: bool = True,
    lv: int = 4,
) -> Tuple[subprocess.Popen, int, Any, float]:
    port = _free_port()
    cmd = [SERVER_BIN, "-m", MODEL_PATH]
    if use_draft:
        cmd += ["-md", DRAFT_PATH, "--spec-draft-n-max", "3"]
    cmd += [
        "-sm", "layer",
        "-ts", ts,
        "-ngl", "999",
        "-cmoe",
        "--moe-cache-mib", str(moe_cache_mib),
        "-c", str(n_ctx),
        "-b", str(n_batch),
        "-ub", str(n_ubatch),
        "-np", "1",
        "-fa", "on",
        "-fit", "off",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", str(lv),
    ]
    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "4"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = str(direct_io)
    env["TOSH_MOE_CACHE_DIE_MIB"] = die_mib
    if c15c_trace is not None:
        env["TOSH_C15C_TRACE"] = str(c15c_trace)
    else:
        env.pop("TOSH_C15C_TRACE", None)
    if c15e_trace is not None:
        env["TOSH_C15E_TRACE"] = str(c15e_trace)
    else:
        env.pop("TOSH_C15E_TRACE", None)
    for k, v in extra_env.items():
        if v == "":
            env.pop(k, None)
        else:
            env[k] = v

    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    ready_s = _wait_health(port, proc, timeout=240.0)
    return proc, port, lf, ready_s


def _stream_req_with_timeout(port: int, payload: Dict[str, Any], timeout_s: float = 900.0) -> Dict[str, Any]:
    import urllib.request

    payload = dict(payload)
    payload["stream"] = True
    payload["return_tokens"] = True
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first: Optional[float] = None
    prev_t: Optional[float] = None
    itl_ms: List[float] = []
    tokens: List[int] = []
    content_parts: List[str] = []
    timings: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            evt = json.loads(body)
            now = time.monotonic()
            toks = evt.get("tokens")
            if toks:
                if t_first is None:
                    t_first = now
                elif prev_t is not None:
                    itl_ms.append((now - prev_t) * 1000.0)
                prev_t = now
                tokens.extend(int(t) for t in toks)
            if evt.get("content"):
                content_parts.append(evt["content"])
            if evt.get("timings"):
                timings = evt["timings"]
            if evt.get("stop"):
                break
    t_end = time.monotonic()
    return {
        "wall_s": round(t_end - t0, 4),
        "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 2),
        "itl_ms": [round(x, 2) for x in itl_ms],
        "n_tokens": len(tokens),
        "tokens": tokens,
        "content": "".join(content_parts),
        "timings": timings,
    }


def run_arm(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_name = args.arm_name
    extra_env = _parse_kv_list(args.extra_env)

    # Default to C15-E owner prefill ON + deterministic RMS_MUL control unless overridden
    extra_env.setdefault("TOSH_C15E_OWNER_PREFILL", "1")
    extra_env.setdefault("TOSH_ADD_RMS_MUL_DISABLE", "1")

    shards = glm54_shard_paths()
    ubc_before = measure_files_ubc_gib(shards)
    vm_before = query_vm_snapshot()

    log_p = out_dir / f"{arm_name}.server.log"
    c15c_p = (out_dir / f"{arm_name}.c15c.jsonl") if args.c15c_trace else None
    c15e_p = (out_dir / f"{arm_name}.c15e.jsonl") if args.c15e_trace else None
    vm_p = out_dir / f"{arm_name}.vm.jsonl"

    print(
        f"[c15g:{arm_name}] start ubc_before={ubc_before['resident_gib']:.3f} GiB ({ubc_before['resident_pct']:.3f}%) "
        f"mem_avail={vm_before['mem_avail_gib']:.2f} GiB dio={args.direct_io} die_mib={args.die_mib}",
        flush=True,
    )

    proc, port, lf, ready_s = _launch_server_c15g(
        n_ctx=args.n_ctx,
        moe_cache_mib=args.moe_mib,
        die_mib=args.die_mib,
        log_path=log_p,
        c15c_trace=c15c_p,
        c15e_trace=c15e_p,
        extra_env=extra_env,
        direct_io=args.direct_io,
        use_draft=not args.no_draft,
    )

    tripped: List[str] = []

    def _on_trip(reason: str) -> None:
        tripped.append(reason)
        print(f"[c15g:{arm_name}] VM SAFETY TRIP: {reason} -> terminating server!", flush=True)
        try:
            proc.send_signal(signal.SIGTERM)
        except Exception:
            pass

    vm_mon = VMGuardMonitor(
        pid=proc.pid,
        out_jsonl=vm_p,
        interval_s=1.0,
        max_pressure=args.max_pressure,
        max_swap_mib=args.max_swap_mib,
        max_compressor_gib=args.max_compressor_gib,
        on_trip=_on_trip,
    )
    vm_mon.start()

    turns = _build_c15e_workload_turns()
    if args.max_turns > 0:
        turns = turns[: args.max_turns]
    turn_res: List[Dict[str, Any]] = []
    session_hist = ""
    err_msg: Optional[str] = None
    t_arm0 = time.monotonic()
    try:
        for t in turns:
            if tripped:
                break
            if t["new_session"]:
                full_prompt = t["prompt"]
                cache_p = False
            else:
                full_prompt = session_hist + t["prompt"]
                cache_p = True
            n_pred = args.n_predict if args.n_predict > 0 else t["n_predict"]
            r = _stream_req_with_timeout(
                port,
                {
                    "prompt": full_prompt,
                    "n_predict": n_pred,
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": cache_p,
                    "ignore_eos": True,
                    "trace_stage": t["stage"],
                    "trace_session": t["session_id"],
                    "trace_request": t["req_id"],
                },
                timeout_s=args.turn_timeout,
            )
            session_hist = full_prompt + r["content"]
            r["req_id"] = t["req_id"]
            r["kind"] = t["kind"]
            r["stage"] = t["stage"]
            turn_res.append(r)
            tm = r["timings"]
            print(
                f"[c15g:{arm_name}] {t['kind']:18s} wall={r['wall_s']:6.2f}s "
                f"ttft={r['ttft_ms']:8.1f}ms p_n={tm.get('prompt_n', 0):3d} cache_n={tm.get('cache_n', 0):3d} "
                f"dec={tm.get('predicted_per_second', 0):.3f} t/s draft={tm.get('draft_n_accepted', 0)}/{tm.get('draft_n', 0)}",
                flush=True,
            )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[c15g:{arm_name}] ERROR: {err_msg}", flush=True)
    finally:
        vm_summary = vm_mon.stop()
        _stop_server(proc, lf)

    arm_wall_s = time.monotonic() - t_arm0
    ubc_after = measure_files_ubc_gib(shards)
    log_txt = log_p.read_text(encoding="utf-8", errors="replace")

    tot_tok = sum(r["n_tokens"] for r in turn_res)
    tot_dec_ms = sum(float(r["timings"].get("predicted_ms", 0.0)) for r in turn_res)
    all_itl = [x for r in turn_res for x in r["itl_ms"]]
    all_itl_sorted = sorted(all_itl)
    itl_p95 = all_itl_sorted[int(0.95 * (len(all_itl_sorted) - 1))] if all_itl_sorted else 0.0

    host_stats = parse_host_tier_log(log_txt)
    c15c_sum = summarize_c15c_trace(c15c_p)
    c15e_sum = summarize_c15e_miss_sources(c15e_p)

    res = {
        "arm_name": arm_name,
        "n_ctx": args.n_ctx,
        "moe_mib": args.moe_mib,
        "die_mib": args.die_mib,
        "direct_io": args.direct_io,
        "extra_env": extra_env,
        "ready_s": round(ready_s, 3),
        "arm_wall_s": round(arm_wall_s, 3),
        "error": err_msg,
        "vm_trip_reason": vm_summary.get("trip_reason"),
        "total_tokens": tot_tok,
        "e2e_tok_s": round(tot_tok / arm_wall_s, 4) if arm_wall_s > 0 else 0.0,
        "active_decode_tok_s": round(tot_tok / (tot_dec_ms / 1000.0), 4) if tot_dec_ms > 0 else 0.0,
        "itl_p95_ms": round(itl_p95, 2),
        "cold_ttft_ms": turn_res[0]["ttft_ms"] if turn_res else 0.0,
        "warm_ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in turn_res[1:]), 2) if len(turn_res) > 1 else 0.0,
        "warm_wall_sum_s": round(sum(r["wall_s"] for r in turn_res[1:]), 3) if len(turn_res) > 1 else 0.0,
        "ubc_before": ubc_before,
        "ubc_after": ubc_after,
        "vm_summary": vm_summary,
        "host_tier_stats": host_stats,
        "moe_cache_stats": parse_moe_cache_log(log_txt),
        "server_meta": _parse_server_compute_and_splits(log_txt),
        "c15c_summary": c15c_sum,
        "c15e_miss_sources": c15e_sum,
        "turns": turn_res,
    }
    out_p = out_dir / f"{arm_name}.arm.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[c15g:{arm_name}] SUMMARY wall={arm_wall_s:.2f}s e2e={res['e2e_tok_s']:.4f} t/s "
        f"dec={res['active_decode_tok_s']:.4f} t/s cold_ttft={res['cold_ttft_ms']/1000:.2f}s "
        f"warm_ttft={res['warm_ttft_mean_ms']/1000:.2f}s "
        f"diskio={vm_summary['proc_diskio_read_gib']:.2f} GiB "
        f"host_hits={host_stats['hits']} ({host_stats['hit_mib']/1024.0:.2f} GiB, {host_stats['hit_pct']:.1f}%) "
        f"peak_rss={vm_summary['proc_peak_rss_mib']/1024.0:.2f} GiB "
        f"swap={vm_summary['max_swap_used_mib']:.1f} MiB comp={vm_summary['max_compressor_gib']:.2f} GiB "
        f"press={vm_summary['max_pressure_level']} ubc_after={ubc_after['resident_gib']:.3f} GiB",
        flush=True,
    )
    return res


def compare_abba(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out)
    off_arms = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.off]
    on_arms = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.on]
    ref = off_arms[0]

    parity: Dict[str, Any] = {}
    tot_match = 0
    tot_checked = 0
    for a in off_arms[1:] + on_arms:
        per_t = []
        for rt, ct in zip(ref["turns"], a["turns"]):
            eq = rt["tokens"] == ct["tokens"]
            m = sum(1 for x, y in zip(rt["tokens"], ct["tokens"]) if x == y)
            tot_match += m
            tot_checked += len(rt["tokens"])
            per_t.append({
                "kind": rt["kind"],
                "exact": eq,
                "matched": m,
                "total": len(rt["tokens"]),
                "draft_ref": [rt["timings"].get("draft_n_accepted", 0), rt["timings"].get("draft_n", 0)],
                "draft_cand": [ct["timings"].get("draft_n_accepted", 0), ct["timings"].get("draft_n", 0)],
            })
        parity[a["arm_name"]] = per_t

    def _m(arms: List[Dict[str, Any]], fn) -> float:
        return statistics.mean(fn(a) for a in arms)

    def _pct(off_v: float, on_v: float) -> float:
        return round(100.0 * (on_v - off_v) / off_v, 2) if off_v else 0.0

    off_wall = _m(off_arms, lambda a: a["arm_wall_s"])
    on_wall = _m(on_arms, lambda a: a["arm_wall_s"])
    off_e2e = _m(off_arms, lambda a: a["e2e_tok_s"])
    on_e2e = _m(on_arms, lambda a: a["e2e_tok_s"])
    off_dec = _m(off_arms, lambda a: a["active_decode_tok_s"])
    on_dec = _m(on_arms, lambda a: a["active_decode_tok_s"])
    off_cold = _m(off_arms, lambda a: a["cold_ttft_ms"])
    on_cold = _m(on_arms, lambda a: a["cold_ttft_ms"])
    off_warm = _m(off_arms, lambda a: a["warm_ttft_mean_ms"])
    on_warm = _m(on_arms, lambda a: a["warm_ttft_mean_ms"])
    off_itl = _m(off_arms, lambda a: a["itl_p95_ms"])
    on_itl = _m(on_arms, lambda a: a["itl_p95_ms"])
    off_disk = _m(off_arms, lambda a: a["vm_summary"]["proc_diskio_read_gib"])
    on_disk = _m(on_arms, lambda a: a["vm_summary"]["proc_diskio_read_gib"])
    off_dio = _m(off_arms, lambda a: a["host_tier_stats"]["dio_read_mib"] / 1024.0)
    on_dio = _m(on_arms, lambda a: a["host_tier_stats"]["dio_read_mib"] / 1024.0)

    agg = {
        "off_arms": [a["arm_name"] for a in off_arms],
        "on_arms": [a["arm_name"] for a in on_arms],
        "off_wall_s": round(off_wall, 3),
        "on_wall_s": round(on_wall, 3),
        "wall_delta_pct": _pct(off_wall, on_wall),
        "off_e2e_tok_s": round(off_e2e, 4),
        "on_e2e_tok_s": round(on_e2e, 4),
        "e2e_delta_pct": _pct(off_e2e, on_e2e),
        "off_decode_tok_s": round(off_dec, 4),
        "on_decode_tok_s": round(on_dec, 4),
        "decode_delta_pct": _pct(off_dec, on_dec),
        "off_itl_p95_ms": round(off_itl, 2),
        "on_itl_p95_ms": round(on_itl, 2),
        "itl_p95_delta_pct": _pct(off_itl, on_itl),
        "off_cold_ttft_ms": round(off_cold, 2),
        "on_cold_ttft_ms": round(on_cold, 2),
        "cold_ttft_delta_pct": _pct(off_cold, on_cold),
        "off_warm_ttft_mean_ms": round(off_warm, 2),
        "on_warm_ttft_mean_ms": round(on_warm, 2),
        "warm_ttft_delta_pct": _pct(off_warm, on_warm),
        "off_proc_diskio_gib": round(off_disk, 3),
        "on_proc_diskio_gib": round(on_disk, 3),
        "proc_diskio_delta_pct": _pct(off_disk, on_disk),
        "off_dio_read_gib": round(off_dio, 3),
        "on_dio_read_gib": round(on_dio, 3),
        "dio_read_delta_pct": _pct(off_dio, on_dio),
        "on_host_hit_gib_mean": round(_m(on_arms, lambda a: a["host_tier_stats"]["hit_mib"] / 1024.0), 3),
        "on_host_hit_pct_mean": round(_m(on_arms, lambda a: a["host_tier_stats"]["hit_pct"]), 2),
        "on_host_peak_used_gib_mean": round(_m(on_arms, lambda a: a["host_tier_stats"]["peak_used_mib"] / 1024.0), 3),
        "on_host_shadow_gib_mean": round(_m(on_arms, lambda a: a["host_tier_stats"]["shadow_mib"] / 1024.0), 3),
        "on_peak_rss_gib_max": round(max(a["vm_summary"]["proc_peak_rss_mib"] / 1024.0 for a in on_arms), 3),
        "on_max_swap_mib": max(a["vm_summary"]["max_swap_used_mib"] for a in on_arms),
        "on_max_compressor_gib": max(a["vm_summary"]["max_compressor_gib"] for a in on_arms),
        "on_max_pressure_level": max(a["vm_summary"]["max_pressure_level"] for a in on_arms),
        "parity_tokens_matched": tot_match,
        "parity_tokens_total": tot_checked,
    }
    summary = {"label": args.label, "aggregate": agg, "parity": parity}
    out_p = out_dir / f"{args.label}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2), flush=True)
    return summary


def run_elastic_arm(args: argparse.Namespace) -> Dict[str, Any]:
    """Live C15-C 5-rung elastic resize + post-resize refill measurement (with or without C15-G host tier)."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_name = args.arm_name
    extra_env = _parse_kv_list(args.extra_env)
    extra_env.setdefault("TOSH_C15E_OWNER_PREFILL", "1")
    extra_env.setdefault("TOSH_ADD_RMS_MUL_DISABLE", "1")
    extra_env.setdefault("TOSH_C15C_ELASTIC", "1")
    extra_env.setdefault("TOSH_C15C_ELASTIC_MIN_CTX", "8192")
    extra_env.setdefault("TOSH_C15C_ELASTIC_MAX_CTX", "131072")
    extra_env.setdefault("TOSH_C15C_ELASTIC_MOE_MIN", ELASTIC_MIN_MIB)
    extra_env.setdefault("TOSH_C15C_ELASTIC_MOE_MAX", ELASTIC_MAX_MIB)
    extra_env.setdefault("TOSH_C15C_ELASTIC_PRESERVE_HOT", "1")
    extra_env.setdefault("TOSH_C15C_ELASTIC_MIN_FREE_MIB", "2304")
    extra_env.setdefault("TOSH_C15C_BENCH_RUNGS", "16384,32768,65536,131072,8192")

    shards = glm54_shard_paths()
    ubc_before = measure_files_ubc_gib(shards)
    log_p = out_dir / f"{arm_name}.server.log"
    c15c_p = out_dir / f"{arm_name}.c15c.jsonl"
    c15e_p = out_dir / f"{arm_name}.c15e.jsonl"
    vm_p = out_dir / f"{arm_name}.vm.jsonl"

    proc, port, lf, ready_s = _launch_server_c15g(
        n_ctx=8192,
        moe_cache_mib=87000,
        die_mib=ELASTIC_MIN_MIB,
        log_path=log_p,
        c15c_trace=c15c_p,
        c15e_trace=c15e_p,
        extra_env=extra_env,
        direct_io=1,
        use_draft=True,
    )
    vm_mon = VMGuardMonitor(pid=proc.pid, out_jsonl=vm_p, interval_s=1.0)
    vm_mon.start()

    p1 = (
        "You are a systems architect reviewing Metal HBM2 + Host RAM residency across elastic resizes.\n"
        + _make_filler_block("c15g_rz_t1", 3)
        + "\nSummarize the three safety invariants for multi-tier buffer ownership:\n"
    )
    p2_delta = (
        "\nFollow-up after 5 elastic KV resizes: Explain why clean host shadows eliminate PCIe D2H "
        "refill stalls when HBM2 grows back after session compaction:\n"
        + _make_filler_block("c15g_rz_t2", 3)
        + "\nDetail the exact post-resize reload sequence:\n"
    )
    p3 = (
        "Unseen project post-resize check (storage telemetry): Analyze NVMe F_NOCACHE queue depth "
        "and page-aligned slab pools.\n"
        + _make_filler_block("c15g_rz_t3", 3)
        + "\nProvide the quantitative remediation plan:\n"
    )

    turn_res = []
    t0 = time.monotonic()
    try:
        props = _get_props(port)
        adv_ctx = int(props.get("default_generation_settings", {}).get("n_ctx", -1))
        r1 = _stream_req_with_timeout(port, {
            "prompt": p1, "n_predict": 48, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True,
            "trace_stage": "plan", "trace_session": 810, "trace_request": 8101,
        })
        r1["kind"] = "pre_resize_t1"
        turn_res.append(r1)
        print(f"[elastic:{arm_name}] t1 wall={r1['wall_s']:.2f}s ttft={r1['ttft_ms']:.1f}ms dec={r1['timings'].get('predicted_per_second', 0):.3f}", flush=True)

        # Turn 2 triggers TOSH_C15C_BENCH_RUNGS (5 live resizes: 16K,32K,64K,128K,8K) + continuation decode!
        r2 = _stream_req_with_timeout(port, {
            "prompt": p1 + r1["content"] + p2_delta, "n_predict": 48, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True,
            "trace_stage": "code_edit", "trace_session": 810, "trace_request": 8102,
        })
        r2["kind"] = "post_resize_t2"
        turn_res.append(r2)
        print(f"[elastic:{arm_name}] t2 (with 5 resizes) wall={r2['wall_s']:.2f}s ttft={r2['ttft_ms']:.1f}ms dec={r2['timings'].get('predicted_per_second', 0):.3f}", flush=True)

        # Turn 3 exercises post-resize HBM2 refill on fresh prompt!
        r3 = _stream_req_with_timeout(port, {
            "prompt": p3, "n_predict": 48, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "ignore_eos": True,
            "trace_stage": "debug_log", "trace_session": 820, "trace_request": 8201,
        })
        r3["kind"] = "post_resize_refill_t3"
        turn_res.append(r3)
        print(f"[elastic:{arm_name}] t3 (refill) wall={r3['wall_s']:.2f}s ttft={r3['ttft_ms']:.1f}ms dec={r3['timings'].get('predicted_per_second', 0):.3f}", flush=True)
    finally:
        vm_summary = vm_mon.stop()
        _stop_server(proc, lf)

    wall_s = time.monotonic() - t0
    ubc_after = measure_files_ubc_gib(shards)
    log_txt = log_p.read_text(encoding="utf-8", errors="replace")
    resizes = _parse_c15c_resizes(c15c_p)
    host_stats = parse_host_tier_log(log_txt)
    res = {
        "arm_name": arm_name,
        "ready_s": round(ready_s, 3),
        "wall_s": round(wall_s, 3),
        "advertised_n_ctx": adv_ctx,
        "n_resizes": len(resizes),
        "n_resizes_ok": sum(1 for r in resizes if r.get("status") in (0, "ok")),
        "resizes": resizes,
        "ubc_before": ubc_before,
        "ubc_after": ubc_after,
        "vm_summary": vm_summary,
        "host_tier_stats": host_stats,
        "c15c_summary": summarize_c15c_trace(c15c_p),
        "c15e_miss_sources": summarize_c15e_miss_sources(c15e_p),
        "turns": turn_res,
    }
    out_p = out_dir / f"{arm_name}.elastic.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[elastic:{arm_name}] DONE resizes={res['n_resizes_ok']}/{res['n_resizes']} wall={wall_s:.2f}s "
        f"diskio={vm_summary['proc_diskio_read_gib']:.2f} GiB host_hits={host_stats['hits']} ({host_stats['hit_mib']/1024:.2f} GiB)",
        flush=True,
    )
    return res


def run_kl_audit(args: argparse.Namespace) -> Dict[str, Any]:
    """Run tools/kl/kl_check.py (record, score, extend, align, xtf) comparing OFF vs C15-G ON."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [
        {
            "id": "c15g_raft_200",
            "prompt": (
                "Distributed systems specification: Raft log compaction and snapshot transfer.\n"
                + _make_filler_block("kl_raft", 2)
                + "\nExplain the exact safety invariant for log truncation:\n"
            ),
        },
        {
            "id": "c15g_vgpr_200",
            "prompt": (
                "GPU compiler architecture note: wave64 VGPR occupancy and LDS bank swizzling.\n"
                + _make_filler_block("kl_vgpr", 2)
                + "\nSummarize how register live-range splitting prevents spills:\n"
            ),
        },
    ]
    prompts_p = out_dir / "prompts.json"
    prompts_p.write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")

    def _run_kl(kl_args: List[str]) -> Dict[str, Any]:
        cp = subprocess.run([sys.executable, "tools/kl/kl_check.py"] + kl_args, capture_output=True, text=True)
        print(cp.stdout.strip(), flush=True)
        if cp.stderr.strip():
            print(cp.stderr.strip(), flush=True)
        return {"rc": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}

    base_env = {
        "TOSH_C15E_OWNER_PREFILL": "1",
        "TOSH_ADD_RMS_MUL_DISABLE": "1",
    }
    off_env = dict(base_env, TOSH_C15G_HOST_CACHE_DISABLE="1", TOSH_C15G_HOST_CACHE_MIB="")
    on_env = dict(
        base_env,
        TOSH_C15G_HOST_CACHE_DISABLE="",
        TOSH_C15G_HOST_CACHE_MIB=str(args.host_mib),
        TOSH_C15G_HOST_HEADROOM_MIB="32768",
        TOSH_C15G_HOST_POLICY="shadow_hot",
    )

    ref_p = out_dir / "ref.json"
    score_p = out_dir / "score_decode.json"
    ext_p = out_dir / "score_extend.json"
    cand_p = out_dir / "cand_free.json"
    align_p = out_dir / "align.json"
    xtf_p = out_dir / "xtf.json"

    # 1. Baseline OFF: record reference
    proc, port, lf, _ = _launch_server_c15g(8192, 87000, MOE_8K_HEADROOM_MIB, out_dir / "off.server.log", None, None, off_env, use_draft=not args.no_draft)
    try:
        base_url = f"http://127.0.0.1:{port}"
        rec_res = _run_kl([
            "record", "--base-url", base_url, "--prompts", str(prompts_p),
            "--n-predict", str(args.n_predict), "--top-k", "20", "--timeout", "600", "--out", str(ref_p),
        ])
    finally:
        _stop_server(proc, lf)

    # 2. Candidate ON: score, extend, record free, align
    proc, port, lf, _ = _launch_server_c15g(8192, 87000, MOE_8K_HEADROOM_MIB, out_dir / "on.server.log", None, None, on_env, use_draft=not args.no_draft)
    try:
        base_url = f"http://127.0.0.1:{port}"
        score_res = _run_kl([
            "score", "--base-url", base_url, "--ref", str(ref_p), "--timeout", "600", "--out", str(score_p),
        ])
        ext_res = _run_kl([
            "score", "--mode", "extend", "--base-url", base_url, "--ref", str(ref_p),
            "--extend-stride", "4", "--timeout", "600", "--out", str(ext_p),
        ])
        _ = _run_kl([
            "record", "--base-url", base_url, "--prompts", str(prompts_p),
            "--n-predict", str(args.n_predict), "--top-k", "20", "--timeout", "600", "--out", str(cand_p),
        ])
        align_res = _run_kl(["align", "--ref", str(ref_p), "--cand", str(cand_p), "--out", str(align_p)])
    finally:
        _stop_server(proc, lf)

    # 3. Baseline OFF scores candidate free trace (xtf)
    proc, port, lf, _ = _launch_server_c15g(8192, 87000, MOE_8K_HEADROOM_MIB, out_dir / "off_xtf.server.log", None, None, off_env, use_draft=not args.no_draft)
    try:
        base_url = f"http://127.0.0.1:{port}"
        xtf_res = _run_kl(["xtf", "--base-url", base_url, "--cand", str(cand_p), "--timeout", "600", "--out", str(xtf_p)])
    finally:
        _stop_server(proc, lf)

    on_host_stats = parse_host_tier_log((out_dir / "on.server.log").read_text(encoding="utf-8", errors="replace"))
    summary = {
        "host_mib": args.host_mib,
        "n_predict": args.n_predict,
        "on_host_stats": on_host_stats,
        "rc": {
            "record": rec_res["rc"],
            "score": score_res["rc"],
            "extend": ext_res["rc"],
            "align": align_res["rc"],
            "xtf": xtf_res["rc"],
        },
        "score": json.loads(score_p.read_text(encoding="utf-8")) if score_p.exists() else {},
        "extend": json.loads(ext_p.read_text(encoding="utf-8")) if ext_p.exists() else {},
        "align": json.loads(align_p.read_text(encoding="utf-8")) if align_p.exists() else {},
        "xtf": json.loads(xtf_p.read_text(encoding="utf-8")) if xtf_p.exists() else {},
    }
    (out_dir / "kl_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[c15g:kl_audit] rc={summary['rc']} on_host_hits={on_host_stats['hits']} ({on_host_stats['hit_mib']/1024:.2f} GiB)", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_arm = sub.add_parser("run_arm")
    p_arm.add_argument("--out", required=True)
    p_arm.add_argument("--arm-name", required=True)
    p_arm.add_argument("--n-ctx", type=int, default=8192)
    p_arm.add_argument("--moe-mib", type=int, default=87000)
    p_arm.add_argument("--die-mib", default=MOE_8K_HEADROOM_MIB)
    p_arm.add_argument("--direct-io", type=int, default=1)
    p_arm.add_argument("--n-predict", type=int, default=0)
    p_arm.add_argument("--max-turns", type=int, default=0)
    p_arm.add_argument("--turn-timeout", type=float, default=900.0)
    p_arm.add_argument("--max-pressure", type=int, default=2)
    p_arm.add_argument("--max-swap-mib", type=float, default=512.0)
    p_arm.add_argument("--max-compressor-gib", type=float, default=8.0)
    p_arm.add_argument("--c15c-trace", action="store_true")
    p_arm.add_argument("--c15e-trace", action="store_true")
    p_arm.add_argument("--no-draft", action="store_true")
    p_arm.add_argument("--extra-env", action="append", default=[])

    p_cmp = sub.add_parser("compare_abba")
    p_cmp.add_argument("--out", required=True)
    p_cmp.add_argument("--label", required=True)
    p_cmp.add_argument("--off", action="append", required=True)
    p_cmp.add_argument("--on", action="append", required=True)

    p_el = sub.add_parser("elastic_arm")
    p_el.add_argument("--out", required=True)
    p_el.add_argument("--arm-name", required=True)
    p_el.add_argument("--extra-env", action="append", default=[])

    p_kl = sub.add_parser("kl_audit")
    p_kl.add_argument("--out", required=True)
    p_kl.add_argument("--host-mib", type=int, default=122880)
    p_kl.add_argument("--n-predict", type=int, default=32)
    p_kl.add_argument("--no-draft", action="store_true")

    args = ap.parse_args()
    if args.cmd == "run_arm":
        run_arm(args)
    elif args.cmd == "compare_abba":
        compare_abba(args)
    elif args.cmd == "elastic_arm":
        run_elastic_arm(args)
    elif args.cmd == "kl_audit":
        run_kl_audit(args)


if __name__ == "__main__":
    main()
