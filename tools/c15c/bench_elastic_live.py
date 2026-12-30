"""C15-C.3 live transition-cost benchmark and C15-C.4 paired ABBA live validation on GLM-5.4 + MTP3."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from tools.c15.capture import parse_moe_cache_log
from tools.c15c.capture_c15c import (
    DRAFT_PATH,
    MODEL_PATH,
    SERVER_BIN,
    _free_port,
    _make_filler_block,
    _stream_req,
    _wait_health,
)

# Per-die MoE cache MiB budgets accounting for MTL0's ~1.44 GiB post-prefill DIO staging buffer,
# MTL1's ~3.0 GiB macOS display framebuffer, and MTL3's 5.0 GiB MTP3 draft head (>=2.7 GiB free/die).
MOE_8K_MIB = "20400,20800,24000,18600"
MOE_128K_MIB = "17400,18000,20400,15600"


def _get_props(port: int) -> Dict[str, Any]:
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10.0).read())


def _parse_c15c_resizes(trace_path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not trace_path.exists():
        return out
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "elastic_resize":
            out.append(rec)
    return out


def _launch_server(
    n_ctx: int,
    moe_cache_mib: int,
    die_mib: str,
    log_path: Path,
    trace_path: Path,
    extra_env: Dict[str, str],
    n_ubatch: int = 512,
    ts: str = "27,22,28,23",
) -> Tuple[subprocess.Popen, int, Any, float]:
    port = _free_port()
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
    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "4"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["TOSH_C15C_TRACE"] = str(trace_path)
    env["TOSH_MOE_CACHE_DIE_MIB"] = die_mib
    for k, v in extra_env.items():
        if v == "":
            env.pop(k, None)
        else:
            env[k] = v

    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    ready_s = _wait_health(port, proc, timeout=240.0)
    return proc, port, lf, ready_s


def _stop_server(proc: subprocess.Popen, lf: Any) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    lf.close()


def run_c3_rungs(out_dir: Path) -> Dict[str, Any]:
    """Measure live C15-C.3 transition costs across 8K->16K->32K->64K->128K->8K with live KV + hot MoE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = (
        "You are a systems architect reviewing Metal HBM2 residency transitions on 4x Vega II Duo.\n"
        + _make_filler_block("c3_warm", 5)
        + "\nSummarize the three key safety invariants for buffer ownership transfer:\n"
    )
    p2_delta = (
        "\nFollow-up: Using the exact buffer bounds above, explain why generation-tagged leases "
        "prevent stale graph execution across 4 GPU dies:\n"
    )

    arms_cfg = [
        ("c3_static_ref_8k", 8192, 87000, MOE_8K_MIB, {
            "TOSH_C15C_ELASTIC": "",
            "TOSH_C15C_ELASTIC_DISABLE": "1",
        }),
        ("c3_hot_preserve", 8192, 87000, MOE_8K_MIB, {
            "TOSH_C15C_ELASTIC": "1",
            "TOSH_C15C_ELASTIC_DISABLE": "",
            "TOSH_C15C_ELASTIC_MIN_CTX": "8192",
            "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
            "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
            "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
            "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
            "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2304",
            "TOSH_C15C_BENCH_RUNGS": "16384,32768,65536,131072,8192",
        }),
        ("c3_cold_drop", 8192, 87000, MOE_8K_MIB, {
            "TOSH_C15C_ELASTIC": "1",
            "TOSH_C15C_ELASTIC_DISABLE": "",
            "TOSH_C15C_ELASTIC_MIN_CTX": "8192",
            "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
            "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
            "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
            "TOSH_C15C_ELASTIC_PRESERVE_HOT": "0",
            "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2304",
            "TOSH_C15C_BENCH_RUNGS": "16384,32768,65536,131072,8192",
        }),
    ]

    results: Dict[str, Any] = {}
    for name, n_ctx, moe_mib, die_mib, extra_env in arms_cfg:
        log_p = out_dir / f"{name}.server.log"
        tr_p = out_dir / f"{name}.c15c.jsonl"
        proc, port, lf, ready_s = _launch_server(n_ctx, moe_mib, die_mib, log_p, tr_p, extra_env)
        try:
            props = _get_props(port)
            adv_ctx = int(props.get("default_generation_settings", {}).get("n_ctx", -1))
            print(f"[c3] {name} ready in {ready_s:.2f}s advertised_n_ctx={adv_ctx}", flush=True)
            r1 = _stream_req(port, {
                "prompt": p1,
                "n_predict": 32,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "plan",
                "trace_session": 700,
                "trace_request": 7001,
            })
            print(
                f"  [t1] wall={r1['wall_s']:.2f}s ttft={r1['ttft_ms']:.1f}ms "
                f"dec={r1['timings'].get('predicted_per_second', 0):.3f} t/s n={r1['n_tokens']}",
                flush=True,
            )
            r2 = _stream_req(port, {
                "prompt": p1 + r1["content"] + p2_delta,
                "n_predict": 32,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "code_edit",
                "trace_session": 700,
                "trace_request": 7002,
            })
            print(
                f"  [t2] wall={r2['wall_s']:.2f}s ttft={r2['ttft_ms']:.1f}ms "
                f"cache_n={r2['timings'].get('cache_n', 0)} "
                f"dec={r2['timings'].get('predicted_per_second', 0):.3f} t/s n={r2['n_tokens']}",
                flush=True,
            )
        finally:
            _stop_server(proc, lf)

        resizes = _parse_c15c_resizes(tr_p)
        for rz in resizes:
            vf_gib = [round(b / (1024**3), 2) for b in rz.get("vram_free_after", [])]
            print(
                f"  [resize] {rz['old_kv_cells']}->{rz['new_kv_cells']} status={rz['status']} gen={rz['lease_gen']} "
                f"total={rz['total_ms']:.1f}ms (drain={rz['drain_sync_ms']:.1f} moe={rz['moe_resize_ms']:.1f} "
                f"kv={rz['kv_resize_ms']:.1f} sched={rz['sched_reserve_ms']:.1f}) "
                f"d2d={rz['moe_d2d_bytes']/(1024**3):.2f}G pcie={rz['moe_pcie_bytes']/(1024**3):.2f}G free={vf_gib}",
                flush=True,
            )
        results[name] = {
            "ready_s": round(ready_s, 3),
            "advertised_n_ctx": adv_ctx,
            "turn1": r1,
            "turn2": r2,
            "resizes": resizes,
            "moe_cache_stats": parse_moe_cache_log(log_p.read_text(encoding="utf-8", errors="replace")),
        }

    # Check greedy parity across all 3 arms (Turn 1 AND Turn 2 after 5 live KV+MoE resizes!)
    ref1 = results["c3_static_ref_8k"]["turn1"]["tokens"]
    ref2 = results["c3_static_ref_8k"]["turn2"]["tokens"]
    parity = {}
    for name in ("c3_hot_preserve", "c3_cold_drop"):
        t1_eq = results[name]["turn1"]["tokens"] == ref1
        t2_eq = results[name]["turn2"]["tokens"] == ref2
        parity[name] = {"turn1_exact": t1_eq, "turn2_exact_after_5_resizes": t2_eq}
    summary = {"arms": results, "parity": parity}
    out_p = out_dir / "c3_rungs_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[c3] parity:", parity, flush=True)
    print(f"[c3] wrote {out_p}", flush=True)
    return summary


def _build_heldout_short_agent_turns() -> List[Dict[str, Any]]:
    """Held-out 4-turn interactive coding workflow (distinct prompts from C15-A/B dev and C15-C.0)."""
    return [
        {
            "req_id": 8101,
            "session_id": 810,
            "stage": "plan",
            "new_session": True,
            "prompt": (
                "Held-out coding task A (storage engine): Outline a lock-free write-ahead log "
                "ring buffer with 4 KiB direct-IO alignment and CRC32C frame headers.\n"
                + _make_filler_block("wal_ring", 2)
                + "\nList the exact struct fields and flush ordering:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 8102,
            "session_id": 810,
            "stage": "code_edit",
            "new_session": False,
            "delta": (
                "\nTurn 2 (code_edit): Now write the C++20 append() function that handles wrap-around "
                "without partial sector writes and returns the committed LSN:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 8103,
            "session_id": 811,
            "stage": "debug_log",
            "new_session": True,
            "prompt": (
                "Held-out coding task B (Metal profiler): Analyze why a command buffer blit "
                "encoder stalls when interleaved with compute encoders on discrete Vega20 GPUs.\n"
                + _make_filler_block("mtl_blit", 2)
                + "\nDiagnose the synchronization bottleneck and fix:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 8104,
            "session_id": 811,
            "stage": "prose_doc",
            "new_session": False,
            "delta": (
                "\nTurn 2 (prose_doc): Summarize the benchmark protocol for validating the fix "
                "under alternating ABBA runs with thermal cooldown:\n"
            ),
            "n_predict": 64,
        },
    ]


def _run_short_agent_arm(arm_label: str, elastic_on: bool, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = out_dir / f"{arm_label}.server.log"
    tr_p = out_dir / f"{arm_label}.c15c.jsonl"

    if elastic_on:
        n_ctx = 8192
        moe_mib = 87000
        die_mib = MOE_8K_MIB
        extra_env = {
            "TOSH_C15C_ELASTIC": "1",
            "TOSH_C15C_ELASTIC_DISABLE": "",
            "TOSH_C15C_ELASTIC_MIN_CTX": "8192",
            "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
            "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
            "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
            "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
            "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2304",
            "TOSH_C15C_BENCH_RUNGS": "",
        }
    else:
        n_ctx = 131072
        moe_mib = 73800
        die_mib = MOE_128K_MIB
        extra_env = {
            "TOSH_C15C_ELASTIC": "",
            "TOSH_C15C_ELASTIC_DISABLE": "1",
            "TOSH_C15C_BENCH_RUNGS": "",
        }

    turns = _build_heldout_short_agent_turns()
    turn_res: List[Dict[str, Any]] = []
    prompt_buf = ""
    t0 = time.monotonic()

    proc, port, lf, ready_s = _launch_server(n_ctx, moe_mib, die_mib, log_p, tr_p, extra_env)
    try:
        props = _get_props(port)
        adv_ctx = int(props.get("default_generation_settings", {}).get("n_ctx", -1))
        print(f"[c4-abba] {arm_label} (elastic={elastic_on}) ready={ready_s:.2f}s adv_ctx={adv_ctx}", flush=True)
        for td in turns:
            if td["new_session"]:
                prompt_buf = td["prompt"]
            else:
                prompt_buf += td["delta"]
            r = _stream_req(port, {
                "prompt": prompt_buf,
                "n_predict": td["n_predict"],
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": td["stage"],
                "trace_session": td["session_id"],
                "trace_request": td["req_id"],
            })
            prompt_buf += r["content"]
            tim = r["timings"]
            print(
                f"  req={td['req_id']} ({td['stage']}) wall={r['wall_s']:.2f}s ttft={r['ttft_ms']:.1f}ms "
                f"cache_n={tim.get('cache_n', 0)} dec={tim.get('predicted_per_second', 0):.3f} t/s "
                f"acc={tim.get('draft_n_accepted', 0)}/{tim.get('draft_n', 0)}",
                flush=True,
            )
            turn_res.append({"req_id": td["req_id"], "stage": td["stage"], **r})
    finally:
        _stop_server(proc, lf)

    total_wall = sum(t["wall_s"] for t in turn_res)
    total_toks = sum(t["n_tokens"] for t in turn_res)
    total_dec_ms = sum(float(t["timings"].get("predicted_ms", 0.0)) for t in turn_res)
    all_itl = [x for t in turn_res for x in t["itl_ms"]]
    all_ttft = [t["ttft_ms"] for t in turn_res]
    all_itl_sorted = sorted(all_itl)
    itl_p95 = all_itl_sorted[int(0.95 * (len(all_itl_sorted) - 1))] if all_itl_sorted else 0.0

    rec = {
        "arm": arm_label,
        "elastic_on": elastic_on,
        "advertised_n_ctx": adv_ctx,
        "ready_s": round(ready_s, 3),
        "total_wall_s": round(total_wall, 3),
        "total_committed_tokens": total_toks,
        "e2e_committed_tps": round(total_toks / max(1e-6, total_wall), 4),
        "active_decode_tps": round(total_toks / max(1e-6, total_dec_ms / 1000.0), 4),
        "ttft_p95_ms": round(max(all_ttft), 2) if all_ttft else 0.0,
        "itl_p95_ms": round(itl_p95, 2),
        "turns": turn_res,
        "resizes": _parse_c15c_resizes(tr_p),
        "moe_cache_stats": parse_moe_cache_log(log_p.read_text(encoding="utf-8", errors="replace")),
    }
    (out_dir / f"{arm_label}.result.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def run_c4_abba(out_dir: Path) -> Dict[str, Any]:
    """Paired alternating ABBA (OFF_1, ON_1, ON_2, OFF_2) on held-out short agent workload."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = [
        ("off_1", False),
        ("on_1", True),
        ("on_2", True),
        ("off_2", False),
    ]
    arms = []
    for label, is_on in seq:
        arms.append(_run_short_agent_arm(label, is_on, out_dir))
        time.sleep(5.0)

    off_arms = [a for a in arms if not a["elastic_on"]]
    on_arms = [a for a in arms if a["elastic_on"]]
    off_e2e = statistics.mean(a["e2e_committed_tps"] for a in off_arms)
    on_e2e = statistics.mean(a["e2e_committed_tps"] for a in on_arms)
    off_dec = statistics.mean(a["active_decode_tps"] for a in off_arms)
    on_dec = statistics.mean(a["active_decode_tps"] for a in on_arms)
    off_ttft = statistics.mean(a["ttft_p95_ms"] for a in off_arms)
    on_ttft = statistics.mean(a["ttft_p95_ms"] for a in on_arms)
    off_itl = statistics.mean(a["itl_p95_ms"] for a in off_arms)
    on_itl = statistics.mean(a["itl_p95_ms"] for a in on_arms)

    # Check greedy parity across all 4 arms and all 4 turns
    ref_toks = [t["tokens"] for t in arms[0]["turns"]]
    parity = {}
    for a in arms:
        matches = [t["tokens"] == ref_toks[i] for i, t in enumerate(a["turns"])]
        parity[a["arm"]] = {"all_turns_exact": all(matches), "per_turn": matches}

    summary = {
        "protocol": "ABBA (OFF_1 -> ON_1 -> ON_2 -> OFF_2), same binary via TOSH_C15C_ELASTIC_DISABLE=1",
        "advertised_n_ctx_all_128k": all(a["advertised_n_ctx"] == 131072 for a in arms),
        "off_mean_e2e_tps": round(off_e2e, 4),
        "on_mean_e2e_tps": round(on_e2e, 4),
        "delta_e2e_pct": round((on_e2e / max(1e-9, off_e2e) - 1.0) * 100.0, 2),
        "off_mean_decode_tps": round(off_dec, 4),
        "on_mean_decode_tps": round(on_dec, 4),
        "delta_decode_pct": round((on_dec / max(1e-9, off_dec) - 1.0) * 100.0, 2),
        "off_mean_ttft_p95_ms": round(off_ttft, 2),
        "on_mean_ttft_p95_ms": round(on_ttft, 2),
        "delta_ttft_p95_pct": round((on_ttft / max(1e-9, off_ttft) - 1.0) * 100.0, 2),
        "off_mean_itl_p95_ms": round(off_itl, 2),
        "on_mean_itl_p95_ms": round(on_itl, 2),
        "delta_itl_p95_pct": round((on_itl / max(1e-9, off_itl) - 1.0) * 100.0, 2),
        "parity": parity,
        "arms": arms,
    }
    out_p = out_dir / "c4_abba_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[c4-abba] SUMMARY: e2e {off_e2e:.4f} -> {on_e2e:.4f} ({summary['delta_e2e_pct']:+.2f}%) | "
        f"dec {off_dec:.4f} -> {on_dec:.4f} ({summary['delta_decode_pct']:+.2f}%) | "
        f"ttft_p95 {summary['delta_ttft_p95_pct']:+.2f}% | itl_p95 {summary['delta_itl_p95_pct']:+.2f}% | "
        f"parity={parity}",
        flush=True,
    )
    return summary


def run_c4_lifecycle(out_dir: Path) -> Dict[str, Any]:
    """Live automatic prompt_grow (2048->4096 with live KV), session_shrink (4096->2048), adverse, and headroom refusal."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Prompts crafted to cross 2048 -> 4096 cleanly (~550 tok -> ~2,200 tok -> new short ~320 tok)
    sess_c_t1 = (
        "Lifecycle test C1: Analyze multi-die KV compaction across Vega20 HBM2 stacks.\n"
        + _make_filler_block("lc_c1", 5)
        + "\nInitial summary:\n"
    )
    sess_c_t2_delta = (
        "\nLifecycle test C2 (crosses 2048->4096 boundary with live KV preservation!):\n"
        + _make_filler_block("lc_c2", 19)
        + "\nUpdated residency decision:\n"
    )
    sess_d_short = (
        "Lifecycle test D (independent short session triggering 4096->2048 session_shrink):\n"
        + _make_filler_block("lc_d", 2)
        + "\nConcise answer:\n"
    )

    # 1. Static control at 128K (OFF)
    def run_seq(arm_name: str, n_ctx: int, moe_mib: int, die_mib: str, extra_env: Dict[str, str]) -> Dict[str, Any]:
        log_p = out_dir / f"{arm_name}.server.log"
        tr_p = out_dir / f"{arm_name}.c15c.jsonl"
        proc, port, lf, ready_s = _launch_server(n_ctx, moe_mib, die_mib, log_p, tr_p, extra_env)
        try:
            props = _get_props(port)
            adv_ctx = int(props.get("default_generation_settings", {}).get("n_ctx", -1))
            r_c1 = _stream_req(port, {
                "prompt": sess_c_t1, "n_predict": 24, "temperature": 0.0, "seed": 42,
                "cache_prompt": True, "ignore_eos": True, "trace_stage": "plan", "trace_session": 900, "trace_request": 9001,
            })
            r_c2 = _stream_req(port, {
                "prompt": sess_c_t1 + r_c1["content"] + sess_c_t2_delta, "n_predict": 24, "temperature": 0.0, "seed": 42,
                "cache_prompt": True, "ignore_eos": True, "trace_stage": "debug_log", "trace_session": 900, "trace_request": 9002,
            })
            r_d = _stream_req(port, {
                "prompt": sess_d_short, "n_predict": 24, "temperature": 0.0, "seed": 42,
                "cache_prompt": True, "ignore_eos": True, "trace_stage": "code_edit", "trace_session": 901, "trace_request": 9003,
            })
            print(
                f"[c4-lc] {arm_name} adv_ctx={adv_ctx} "
                f"C1(wall={r_c1['wall_s']:.1f}s dec={r_c1['timings'].get('predicted_per_second',0):.2f}) "
                f"C2(wall={r_c2['wall_s']:.1f}s cache_n={r_c2['timings'].get('cache_n',0)} dec={r_c2['timings'].get('predicted_per_second',0):.2f}) "
                f"D(wall={r_d['wall_s']:.1f}s dec={r_d['timings'].get('predicted_per_second',0):.2f})",
                flush=True,
            )
        finally:
            _stop_server(proc, lf)
        return {
            "arm": arm_name,
            "advertised_n_ctx": adv_ctx,
            "ready_s": round(ready_s, 3),
            "c1": r_c1,
            "c2": r_c2,
            "d": r_d,
            "resizes": _parse_c15c_resizes(tr_p),
            "moe_cache_stats": parse_moe_cache_log(log_p.read_text(encoding="utf-8", errors="replace")),
        }

    off_lc = run_seq("lc_static_128k", 131072, 73800, MOE_128K_MIB, {
        "TOSH_C15C_ELASTIC": "", "TOSH_C15C_ELASTIC_DISABLE": "1",
    })
    on_lc = run_seq("lc_elastic_live", 2048, 87000, MOE_8K_MIB, {
        "TOSH_C15C_ELASTIC": "1",
        "TOSH_C15C_ELASTIC_DISABLE": "",
        "TOSH_C15C_ELASTIC_MIN_CTX": "2048",
        "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
        "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
        "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
        "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
        "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2048",
    })

    # 2. Headroom-refusal safety probe: impossible floor (99999 MiB) tests BOTH:
    #    (a) a <2048 prompt whose predictive grow is refused ONCE (no per-ubatch spam!) and still completes,
    #    (b) a >2048 prompt that MUST be cleanly refused with HTTP error (0 tokens, status=2, lease_gen=0),
    #    (c) subsequent short <=2048 request recovers cleanly with exact parity!
    log_p = out_dir / "lc_headroom_refusal.server.log"
    tr_p = out_dir / "lc_headroom_refusal.c15c.jsonl"
    proc, port, lf, _ = _launch_server(2048, 87000, MOE_8K_MIB, log_p, tr_p, {
        "TOSH_C15C_ELASTIC": "1",
        "TOSH_C15C_ELASTIC_DISABLE": "",
        "TOSH_C15C_ELASTIC_MIN_CTX": "2048",
        "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
        "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
        "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
        "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
        "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "99999",
    })
    sess_overflow = sess_c_t1 + sess_c_t2_delta + _make_filler_block("lc_ovf", 5) + "\nOver-cap prompt:\n"
    try:
        r_fit_refused = _stream_req(port, {
            "prompt": sess_c_t1 + sess_c_t2_delta, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "ignore_eos": True, "trace_request": 9101,
        })
        r_refused = _stream_req(port, {
            "prompt": sess_overflow, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "ignore_eos": True, "trace_request": 9102,
        })
        r_healthy = _stream_req(port, {
            "prompt": sess_d_short, "n_predict": 24, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True, "trace_request": 9103,
        })
    finally:
        _stop_server(proc, lf)
    hr_resizes = _parse_c15c_resizes(tr_p)
    print(
        f"[c4-lc] headroom_refusal: fit_toks={r_fit_refused['n_tokens']} "
        f"overflow_err={r_refused['error']} overflow_toks={r_refused['n_tokens']} "
        f"post_recovery_ok={r_healthy['error'] is None and r_healthy['tokens'] == on_lc['d']['tokens']} "
        f"resizes={[(r['status'], r['lease_gen'], r['live_kv_cells']) for r in hr_resizes]}",
        flush=True,
    )

    summary = {
        "static_128k": off_lc,
        "elastic_live": on_lc,
        "parity": {
            "c1_exact": off_lc["c1"]["tokens"] == on_lc["c1"]["tokens"],
            "c2_exact_across_live_grow": off_lc["c2"]["tokens"] == on_lc["c2"]["tokens"],
            "d_exact_after_session_shrink": off_lc["d"]["tokens"] == on_lc["d"]["tokens"],
        },
        "headroom_refusal": {
            "fit_refused_n_tokens": r_fit_refused["n_tokens"],
            "refused_error": r_refused["error"],
            "refused_n_tokens": r_refused["n_tokens"],
            "post_recovery_ok": r_healthy["error"] is None and r_healthy["tokens"] == on_lc["d"]["tokens"],
            "resizes": hr_resizes,
        },
    }
    out_p = out_dir / "c4_lifecycle_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[c4-lc] parity:", summary["parity"], flush=True)
    return summary


def run_c4_edge_probe(out_dir: Path) -> Dict[str, Any]:
    """Live 4-die probe targeting previously untested edge cases:
    1) Forced zero-overlap KV host-staging (TOSH_C15C_FORCE_KV_HOST_STAGE=1) across live prompt_grow (2048->4096)
    2) Real >2048 headroom refusal (HTTP error, 0 tokens, status=2, lease_gen=0, no per-ubatch spam) + recovery
    3) Live mid-generation decode_grow crossing 1024->2048 with MTP3 ctx_dft + common_suffix_drafter!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    # Part A: Live 4-die decode_grow (1024 -> 2048) with MTP3 + forced KV host-staging!
    # Prompt ~500 tokens + n_predict=-1 -> prompt_grow reserves 512 -> 500+512 = 1012 <= 1024 (NO prompt_grow!).
    # During generation, at ~460 generated tokens (500 + 460 + 64 = 1024), decode_grow triggers mid-generation!
    # Wait: to keep runtime fast (~60-90s), we start at MIN_CTX=1024, prompt ~500 tokens, stop after 480 tokens?
    # Even faster: start at MIN_CTX=1024, Turn 1 prompt ~490 tok + 24 gen (514 live KV), Turn 2 prompt = Turn 1 + 440 tok
    # with n_predict=-1? Wait: if Turn 2 has prompt ~954 tok, prompt_grow checks 954 + 512 = 1466 > 1024 -> prompt_grow!
    # So to hit decode_grow naturally without prompt_grow: n_predict=192 -> pred_rsv = clamp(192+64, 256, 2048) = 256.
    # For MIN_CTX=1024, prompt = 768 -> 768 + 256 = 1024 (NO prompt_grow!). At decode token 192: 768 + 192 + 64 = 1024!
    # With n_predict = -1 (pred_rsv = 512) and MIN_CTX = 1024, prompt ~500 -> decode_grow fires at token ~460 (takes ~3 min).
    # Let's check exact token count using a 500-token prompt with n_predict=-1 and cancel_after_tokens=475?
    # Better: use MIN_CTX=2048, prompt ~1530 tokens, n_predict=-1, cancel_after_tokens=470 -> wait, ~470 tok @ 1.8 t/s ~ 260s.
    # Or prompt ~500 tokens at MIN_CTX=1024, n_predict=-1, cancel_after_tokens=475 (less prefill time: ~80s prefill + ~220s decode = ~5 min total)!
    dg_prompt = (
        "Live mid-generation decode_grow validation: write a detailed, numbered technical checklist "
        "(items 1 through 80, no stopping early) covering every Metal buffer residency and KV compaction "
        "invariant on 4x Vega II Duo.\n"
        + _make_filler_block("dg_ctx", 5)
        + "\nBegin numbered technical checklist (1 to 80):\n1. "
    )
    log_dg = out_dir / "edge_decode_grow.server.log"
    tr_dg = out_dir / "edge_decode_grow.c15c.jsonl"
    proc, port, lf, ready_s = _launch_server(1024, 87000, MOE_8K_MIB, log_dg, tr_dg, {
        "TOSH_C15C_ELASTIC": "1",
        "TOSH_C15C_ELASTIC_DISABLE": "",
        "TOSH_C15C_ELASTIC_MIN_CTX": "1024",
        "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
        "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
        "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
        "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
        "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2048",
        "TOSH_C15C_FORCE_KV_HOST_STAGE": "1",
    })
    try:
        r_dg = _stream_req(
            port,
            {
                "prompt": dg_prompt,
                "n_predict": -1,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "code_edit",
                "trace_session": 950,
                "trace_request": 9501,
            },
            cancel_after_tokens=520,
            timeout=900.0,
        )
        # Follow-up short turn on resized KV to confirm slot & MTP3 stay healthy after mid-decode grow + cancel
        r_dg_post = _stream_req(
            port,
            {
                "prompt": "Post-decode-grow health check: list 3 invariants for Vega20 HBM2.\n1. ",
                "n_predict": 24,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "plan",
                "trace_session": 951,
                "trace_request": 9502,
            },
        )
    finally:
        _stop_server(proc, lf)
    dg_resizes = _parse_c15c_resizes(tr_dg)
    print(
        f"[c4-edge] decode_grow+host_stage: ready={ready_s:.1f}s n_tok={r_dg['n_tokens']} wall={r_dg['wall_s']:.1f}s "
        f"err={r_dg['error']} post_toks={r_dg_post['n_tokens']} post_err={r_dg_post['error']} "
        f"resizes={[(r['reason'], r['old_kv_cells'], r['new_kv_cells'], r['live_kv_cells'], r['status'], round(r['total_ms'],1)) for r in dg_resizes]}",
        flush=True,
    )
    results["decode_grow_host_stage"] = {
        "req": r_dg,
        "post_req": r_dg_post,
        "resizes": dg_resizes,
    }

    # Part B: True >2048 headroom refusal + no-spam check + recovery
    sess_fit = "Refusal fit test:\n" + _make_filler_block("rf_fit", 22) + "\nSummary:\n"
    sess_ovf = sess_fit + _make_filler_block("rf_ovf", 6) + "\nOverflow summary:\n"
    sess_short = "Post-refusal recovery test:\n" + _make_filler_block("rf_ok", 2) + "\nConcise answer:\n"
    log_rf = out_dir / "edge_refusal.server.log"
    tr_rf = out_dir / "edge_refusal.c15c.jsonl"
    proc, port, lf, _ = _launch_server(2048, 87000, MOE_8K_MIB, log_rf, tr_rf, {
        "TOSH_C15C_ELASTIC": "1",
        "TOSH_C15C_ELASTIC_DISABLE": "",
        "TOSH_C15C_ELASTIC_MIN_CTX": "2048",
        "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
        "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
        "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
        "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
        "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "99999",
    })
    try:
        r_fit = _stream_req(port, {
            "prompt": sess_fit, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "ignore_eos": True, "trace_request": 9601,
        })
        r_ovf = _stream_req(port, {
            "prompt": sess_ovf, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "ignore_eos": True, "trace_request": 9602,
        })
        r_ok = _stream_req(port, {
            "prompt": sess_short, "n_predict": 24, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True, "trace_request": 9603,
        })
    finally:
        _stop_server(proc, lf)
    rf_resizes = _parse_c15c_resizes(tr_rf)
    print(
        f"[c4-edge] refusal: fit_toks={r_fit['n_tokens']} fit_err={r_fit['error']} "
        f"ovf_toks={r_ovf['n_tokens']} ovf_err={r_ovf['error']} "
        f"ok_toks={r_ok['n_tokens']} ok_err={r_ok['error']} "
        f"n_resize_events={len(rf_resizes)} resizes={[(r['reason'], r['status'], r['lease_gen'], r['live_kv_cells']) for r in rf_resizes]}",
        flush=True,
    )
    results["refusal_and_nospam"] = {
        "fit": r_fit,
        "overflow": r_ovf,
        "recovery": r_ok,
        "resizes": rf_resizes,
    }

    # Part C: prompt_cache (--cache-ram) elastic capacity + grow-before-load verification
    # Session A (~2,150 tok) grows 2048->4096 -> saved to prompt_cache when Session B (~200 tok)
    # triggers session_shrink 4096->2048 -> Session A2 (~2,180 tok) must trigger prompt_cache_grow
    # 2048->4096 BEFORE prompt_load and hit cache_n > 2000 instead of wiping the prefix cache!
    pc_a1 = "Prompt cache elastic test A1:\n" + _make_filler_block("pc_a", 25) + "\nSummary A1:\n"
    pc_b  = "Prompt cache elastic test B (short):\n" + _make_filler_block("pc_b", 2) + "\nSummary B:\n"
    pc_a2_delta = "\nFollow-up A2 on the exact prefix above:\n"
    log_pc = out_dir / "edge_prompt_cache.server.log"
    tr_pc = out_dir / "edge_prompt_cache.c15c.jsonl"
    proc, port, lf, _ = _launch_server(2048, 87000, MOE_8K_MIB, log_pc, tr_pc, {
        "TOSH_C15C_ELASTIC": "1",
        "TOSH_C15C_ELASTIC_DISABLE": "",
        "TOSH_C15C_ELASTIC_MIN_CTX": "2048",
        "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
        "TOSH_C15C_ELASTIC_MOE_MIN": MOE_8K_MIB,
        "TOSH_C15C_ELASTIC_MOE_MAX": MOE_128K_MIB,
        "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
        "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2048",
    })
    try:
        r_a1 = _stream_req(port, {
            "prompt": pc_a1, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True, "trace_request": 9701,
        })
        r_b = _stream_req(port, {
            "prompt": pc_b, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True, "trace_request": 9702,
        })
        r_a2 = _stream_req(port, {
            "prompt": pc_a1 + r_a1["content"] + pc_a2_delta, "n_predict": 8, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True, "trace_request": 9703,
        })
    finally:
        _stop_server(proc, lf)
    pc_resizes = _parse_c15c_resizes(tr_pc)
    print(
        f"[c4-edge] prompt_cache: a1_pp={r_a1['timings'].get('prompt_n')} "
        f"b_pp={r_b['timings'].get('prompt_n')} "
        f"a2_cache_n={r_a2['timings'].get('cache_n')} a2_pp={r_a2['timings'].get('prompt_n')} "
        f"resizes={[(r['reason'], r['old_kv_cells'], r['new_kv_cells'], r['status'], round(r['total_ms'],1)) for r in pc_resizes]}",
        flush=True,
    )
    results["prompt_cache_grow"] = {
        "a1": r_a1,
        "b": r_b,
        "a2": r_a2,
        "resizes": pc_resizes,
    }

    out_p = out_dir / "c4_edge_probe_summary.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[c4-edge] wrote {out_p}", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["c3_rungs", "c4_abba", "c4_lifecycle", "c4_edge_probe"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/c15c/live_elastic"))
    args = ap.parse_args()
    if args.mode == "c3_rungs":
        run_c3_rungs(args.out_dir)
    elif args.mode == "c4_abba":
        run_c4_abba(args.out_dir)
    elif args.mode == "c4_lifecycle":
        run_c4_lifecycle(args.out_dir)
    elif args.mode == "c4_edge_probe":
        run_c4_edge_probe(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
