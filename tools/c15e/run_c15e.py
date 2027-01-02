"""C15-E live 4-die GLM-5.4 + MTP3 probes, paired ABBA benchmarks, and KL/resize checks."""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from tools.c15.capture import parse_moe_cache_log
from tools.c15c.bench_elastic_live import MOE_8K_MIB, MOE_128K_MIB, _get_props, _parse_c15c_resizes
from tools.c15c.capture_c15c import (
    DRAFT_PATH,
    MODEL_PATH,
    SERVER_BIN,
    _free_port,
    _make_filler_block,
    _stream_req,
    _wait_health,
)


def _tokenize(port: int, text: str) -> List[int]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=json.dumps({"content": text, "add_special": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    res = json.loads(urllib.request.urlopen(req, timeout=30.0).read())
    return [int(t) for t in res["tokens"]]


def _req_probs(port: int, prompt: Any, n_predict: int = 1, cache_prompt: bool = False, n_probs: int = 20) -> Dict[str, Any]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
        "n_probs": n_probs,
        "return_tokens": True,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    res = json.loads(urllib.request.urlopen(req, timeout=900.0).read())
    wall_s = time.monotonic() - t0
    res["_wall_s"] = round(wall_s, 4)
    return res


def _launch_server(
    n_ctx: int,
    moe_cache_mib: int,
    die_mib: str,
    log_path: Path,
    c15c_trace: Optional[Path],
    c15e_trace: Optional[Path],
    extra_env: Dict[str, str],
    n_batch: int = 512,
    n_ubatch: int = 512,
    ts: str = "27,22,28,23",
    use_draft: bool = True,
    lv: int = 4,
    n_parallel: int = 1,
    kv_unified: bool = False,
) -> Tuple[subprocess.Popen, int, Any, float]:
    port = _free_port()
    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
    ]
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
        "-np", str(n_parallel),
        "-fa", "on",
        "-fit", "off",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", str(lv),
    ]
    if kv_unified:
        cmd.append("--kv-unified")
    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "4"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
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


def _stop_server(proc: subprocess.Popen, lf: Any) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    lf.close()


def _parse_server_compute_and_splits(log_text: str) -> Dict[str, Any]:
    comp_trunk: Dict[str, float] = {}
    splits = None
    owner_enabled = "C15-E owner prefill placement enabled" in log_text
    # Capture the FIRST sched_reserve block (trunk context, before draft model)
    in_trunk = True
    for line in log_text.splitlines():
        if "common_speculative_init_result: loading draft model" in line:
            in_trunk = False
        if not in_trunk:
            continue
        m = re.search(r"sched_reserve:\s+(MTL\d+_Private|CPU)\s+compute buffer size\s*=\s*([0-9.]+)\s+MiB", line)
        if m:
            comp_trunk[m.group(1)] = float(m.group(2))
        m2 = re.search(r"sched_reserve: graph \(pp bs=(\d+), tg bs=(\d+)\): nodes = (\d+) / (\d+), splits = (\d+) / (\d+)", line)
        if m2:
            splits = {
                "pp_bs": int(m2.group(1)),
                "tg_bs": int(m2.group(2)),
                "nodes_pp": int(m2.group(3)),
                "nodes_tg": int(m2.group(4)),
                "splits_pp": int(m2.group(5)),
                "splits_tg": int(m2.group(6)),
            }
    return {
        "owner_prefill_log": owner_enabled,
        "trunk_compute_mib": comp_trunk,
        "trunk_graph": splits,
    }


def _topk_kl_tv(ref_probs: List[Dict[str, Any]], cand_probs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute truncated top-K KL(ref || cand), TV, top-1 match, and max abs logprob delta."""
    rmap: Dict[int, float] = {}
    cmap: Dict[int, float] = {}
    for item in ref_probs:
        tok = int(item.get("id", -1))
        lp = item.get("logprob")
        if lp is None and "prob" in item and item["prob"] > 0:
            lp = math.log(float(item["prob"]))
        if tok >= 0 and lp is not None:
            rmap[tok] = float(lp)
    for item in cand_probs:
        tok = int(item.get("id", -1))
        lp = item.get("logprob")
        if lp is None and "prob" in item and item["prob"] > 0:
            lp = math.log(float(item["prob"]))
        if tok >= 0 and lp is not None:
            cmap[tok] = float(lp)
    if not rmap or not cmap:
        return {"valid": False}

    r_top1 = max(rmap.items(), key=lambda kv: kv[1])[0]
    c_top1 = max(cmap.items(), key=lambda kv: kv[1])[0]
    common = set(rmap.keys()) & set(cmap.keys())
    kl = 0.0
    tv = 0.0
    max_dlp = 0.0
    mass_ref = sum(math.exp(v) for v in rmap.values())
    floor_lp = min(cmap.values()) - 10.0
    for tok, rlp in rmap.items():
        rp = math.exp(rlp)
        clp = cmap.get(tok, floor_lp)
        cp = math.exp(clp) if tok in cmap else 0.0
        kl += rp * max(0.0, rlp - clp)
        tv += 0.5 * abs(rp - cp)
        if tok in cmap:
            max_dlp = max(max_dlp, abs(rlp - clp))
    for tok, clp in cmap.items():
        if tok not in rmap:
            tv += 0.5 * math.exp(clp)
    return {
        "valid": True,
        "top1_match": r_top1 == c_top1,
        "ref_top1": r_top1,
        "cand_top1": c_top1,
        "overlap": len(common),
        "mass_ref": round(mass_ref, 6),
        "kl_lb": round(kl, 9),
        "tv_lb": round(tv, 9),
        "max_abs_dlogprob": round(max_dlp, 7),
    }


def _summarize_c15e_trace(trace_path: Path) -> Dict[str, Any]:
    """Summarize per-eval_seq placement, hits, remote misses, bytes, waits, splits, and layer waits."""
    header: Dict[str, Any] = {}
    by_eval: Dict[int, Dict[str, Any]] = {}
    eval_summaries: Dict[int, Dict[str, Any]] = {}

    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rtype = rec.get("type")
        if rtype == "header":
            header = rec
            continue
        eseq = int(rec.get("eval_seq", 0))
        if rtype == "eval_summary":
            eval_summaries[eseq] = rec
            continue
        bucket = by_eval.setdefault(eseq, {
            "n_tokens": int(rec.get("n_tokens", 0)),
            "paths": collections.Counter(),
            "proj_count": 0,
            "slot_count": 0,
            "owner_eq_exec": 0,
            "owner_ne_exec": 0,
            "exec_counts": collections.Counter(),
            "owner_counts": collections.Counter(),
            "local_hits_by_die": [0, 0, 0, 0],
            "remote_hits_by_owner": [0, 0, 0, 0],
            "cold_misses_by_owner": [0, 0, 0, 0],
            "lcopy_bytes_by_exec": [0, 0, 0, 0],
            "dio_bytes_by_exec": [0, 0, 0, 0],
            "mmap_bytes_by_exec": [0, 0, 0, 0],
            "ids_sync_us": 0,
            "lcopy_us": 0,
            "dio_us": 0,
            "mmap_us": 0,
            "total_copy_us": 0,
            "unique_ids_per_pass": [],
            "layer_waits": {},
        })
        path = rec.get("path", "")
        bucket["paths"][path] += 1
        owner = int(rec.get("owner", -1))
        ex = int(rec.get("exec", -1))
        if 0 <= owner < 4:
            bucket["owner_counts"][owner] += 1
        if 0 <= ex < 4:
            bucket["exec_counts"][ex] += 1
        if owner == ex and owner >= 0:
            bucket["owner_eq_exec"] += 1
        else:
            bucket["owner_ne_exec"] += 1

        if rtype == "proj":
            bucket["proj_count"] += 1
            if 0 <= ex < 4:
                bucket["local_hits_by_die"][ex] += int(rec["local_hits"])
                bucket["lcopy_bytes_by_exec"][ex] += int(rec["lcopy_bytes"])
                bucket["dio_bytes_by_exec"][ex] += int(rec["dio_bytes"])
                bucket["mmap_bytes_by_exec"][ex] += int(rec["mmap_bytes"])
            if 0 <= owner < 4:
                bucket["remote_hits_by_owner"][owner] += int(rec["remote_hits"])
                bucket["cold_misses_by_owner"][owner] += int(rec["cold_misses"])
            bucket["ids_sync_us"] += int(rec["ids_sync_us"])
            bucket["lcopy_us"] += int(rec["lcopy_us"])
            bucket["dio_us"] += int(rec["dio_us"])
            bucket["mmap_us"] += int(rec["mmap_us"])
            bucket["total_copy_us"] += int(rec["total_us"])
            if rec.get("proj") in ("up", "gate_up"):
                bucket["unique_ids_per_pass"].append(int(rec["n_unique"]))
            lkey = f"L{rec['phys_il']:02d}_p{rec['pass_idx']}"
            lw = bucket["layer_waits"].setdefault(lkey, {
                "phys_il": int(rec["phys_il"]),
                "pass_idx": int(rec["pass_idx"]),
                "owner": owner,
                "exec": ex,
                "n_unique": int(rec["n_unique"]),
                "local_hits": 0,
                "remote_hits": 0,
                "cold_misses": 0,
                "lcopy_bytes": 0,
                "dio_bytes": 0,
                "ids_sync_us": 0,
                "dio_us": 0,
                "total_us": 0,
            })
            if rec.get("proj") in ("up", "gate_up"):
                lw["local_hits"] = int(rec["local_hits"])
                lw["remote_hits"] = int(rec["remote_hits"])
                lw["cold_misses"] = int(rec["cold_misses"])
            lw["lcopy_bytes"] += int(rec["lcopy_bytes"])
            lw["dio_bytes"] += int(rec["dio_bytes"])
            lw["ids_sync_us"] += int(rec["ids_sync_us"])
            lw["dio_us"] += int(rec["dio_us"])
            lw["total_us"] += int(rec["total_us"])
        elif rtype == "slot_cache":
            bucket["slot_count"] += 1
            if 0 <= ex < 4:
                bucket["local_hits_by_die"][ex] += int(rec["local_hits"])
                bucket["dio_bytes_by_exec"][ex] += int(rec["dio_bytes"])
                bucket["mmap_bytes_by_exec"][ex] += int(rec["mmap_bytes"])
            if 0 <= owner < 4:
                bucket["cold_misses_by_owner"][owner] += int(rec["cold_misses"])
            bucket["ids_sync_us"] += int(rec["ids_sync_us"])
            bucket["dio_us"] += int(rec["reload_us"])
            bucket["total_copy_us"] += int(rec["total_us"])
            bucket["unique_ids_per_pass"].append(int(rec["n_unique"]))

    evals_out: List[Dict[str, Any]] = []
    for eseq in sorted(set(by_eval.keys()) | set(eval_summaries.keys())):
        b = by_eval.get(eseq, {})
        es = eval_summaries.get(eseq, {})
        uniqs = b.get("unique_ids_per_pass", [])
        rec_out = {
            "eval_seq": eseq,
            "n_tokens": es.get("n_tokens", b.get("n_tokens", 0)),
            "step_wall_ms": round(es.get("step_wall_us", 0) / 1000.0, 2),
            "n_splits": es.get("n_splits", 0),
            "n_act_crossings": es.get("n_act_crossings", 0),
            "act_crossing_mib": round(es.get("act_crossing_bytes", 0) / (1024.0 ** 2), 2),
            "n_reallocs": {
                "same": es.get("n_reallocs_same", 0),
                "diff": es.get("n_reallocs_diff", 0),
                "backend": es.get("n_reallocs_backend", 0),
            },
            "cpu_mmid_layers": es.get("cpu_mmid_layers", []),
            "paths": dict(b.get("paths", {})),
            "owner_eq_exec": b.get("owner_eq_exec", 0),
            "owner_ne_exec": b.get("owner_ne_exec", 0),
            "exec_counts": dict(b.get("exec_counts", {})),
            "local_hits_by_die": b.get("local_hits_by_die", [0, 0, 0, 0]),
            "remote_hits_by_owner": b.get("remote_hits_by_owner", [0, 0, 0, 0]),
            "cold_misses_by_owner": b.get("cold_misses_by_owner", [0, 0, 0, 0]),
            "lcopy_gib_by_exec": [round(x / (1024.0 ** 3), 3) for x in b.get("lcopy_bytes_by_exec", [0, 0, 0, 0])],
            "dio_gib_by_exec": [round(x / (1024.0 ** 3), 3) for x in b.get("dio_bytes_by_exec", [0, 0, 0, 0])],
            "mmap_gib_by_exec": [round(x / (1024.0 ** 3), 3) for x in b.get("mmap_bytes_by_exec", [0, 0, 0, 0])],
            "lcopy_bytes_total": sum(b.get("lcopy_bytes_by_exec", [0, 0, 0, 0])),
            "dio_bytes_total": sum(b.get("dio_bytes_by_exec", [0, 0, 0, 0])),
            "waits_ms": {
                "ids_sync": round(b.get("ids_sync_us", 0) / 1000.0, 2),
                "lcopy": round(b.get("lcopy_us", 0) / 1000.0, 2),
                "dio": round(b.get("dio_us", 0) / 1000.0, 2),
                "mmap": round(b.get("mmap_us", 0) / 1000.0, 2),
                "total_copy": round(b.get("total_copy_us", 0) / 1000.0, 2),
            },
            "mean_unique_experts": round(sum(uniqs) / len(uniqs), 2) if uniqs else 0.0,
            "mean_active_frac": round(sum(uniqs) / (len(uniqs) * 256.0), 4) if uniqs else 0.0,
            "backends": es.get("backends", []),
            "layer_waits": b.get("layer_waits", {}),
        }
        evals_out.append(rec_out)
    return {"header": header, "evals": evals_out}


def _summarize_c15c_steps(trace_path: Path) -> List[Dict[str, Any]]:
    steps = []
    if not trace_path.exists():
        return steps
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "step":
            steps.append({
                "step_idx": rec["step_idx"],
                "req_id": rec.get("req_id", -1),
                "stage": rec.get("stage", ""),
                "n_tokens": rec["n_tokens"],
                "wall_ms": round(rec["step_wall_us"] / 1000.0, 2),
                "vram_free_gib": [round(d["vram_free"] / (1024.0 ** 3), 2) for d in rec["dies"]],
                "moe_live_gib": [round(d["moe_live"] / (1024.0 ** 3), 2) for d in rec["dies"]],
                "lcopy_bytes_die": [int(d["moe_lcopy_bytes"]) for d in rec["dies"]],
                "ldio_bytes_die": [int(d["moe_ldio_bytes"]) for d in rec["dies"]],
                "miss_bytes_die": [int(d["moe_miss_bytes"]) for d in rec["dies"]],
                "reload_ms_die": [round(d["moe_reload_us"] / 1000.0, 2) for d in rec["dies"]],
                "sync_ms_die": [round(d["moe_sync_us"] / 1000.0, 2) for d in rec["dies"]],
            })
    return steps


def run_vram_check(out_dir: Path, die_mib_8k: str, die_mib_128k: str) -> Dict[str, Any]:
    """Quick startup-only VRAM & sched_reserve check for OFF vs ON at 8K and 128K."""
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        ("vram_8k_off", 8192, 87000, die_mib_8k, {"TOSH_C15E_OWNER_PREFILL": "", "TOSH_C15E_OWNER_PREFILL_DISABLE": "1"}),
        ("vram_8k_on", 8192, 87000, die_mib_8k, {"TOSH_C15E_OWNER_PREFILL": "1", "TOSH_C15E_OWNER_PREFILL_DISABLE": ""}),
        ("vram_128k_off", 131072, 74000, die_mib_128k, {"TOSH_C15E_OWNER_PREFILL": "", "TOSH_C15E_OWNER_PREFILL_DISABLE": "1"}),
        ("vram_128k_on", 131072, 74000, die_mib_128k, {"TOSH_C15E_OWNER_PREFILL": "1", "TOSH_C15E_OWNER_PREFILL_DISABLE": ""}),
    ]
    out: Dict[str, Any] = {}
    for name, n_ctx, moe_mib, dmib, extra in configs:
        log_p = out_dir / f"{name}.server.log"
        c15c_p = out_dir / f"{name}.c15c.jsonl"
        proc, port, lf, ready_s = _launch_server(n_ctx, moe_mib, dmib, log_p, c15c_p, None, extra)
        try:
            _ = _get_props(port)
        finally:
            _stop_server(proc, lf)
        hdr = {}
        if c15c_p.exists():
            first = c15c_p.read_text(encoding="utf-8").splitlines()[0]
            hdr = json.loads(first)
        parsed = _parse_server_compute_and_splits(log_p.read_text(encoding="utf-8", errors="replace"))
        vfree = [round(d["vram_free_bytes"] / (1024.0 ** 3), 2) for d in hdr.get("dies", [])]
        comp = [round(d["compute_bytes"] / (1024.0 ** 2), 1) for d in hdr.get("dies", [])]
        print(
            f"[vram] {name:14s} ready={ready_s:.1f}s owner={parsed['owner_prefill_log']} "
            f"splits_pp={parsed['trunk_graph']['splits_pp'] if parsed['trunk_graph'] else -1} "
            f"trunk_comp_mib={parsed['trunk_compute_mib']} vram_free_gib={vfree} hdr_comp_mib={comp}",
            flush=True,
        )
        out[name] = {
            "ready_s": round(ready_s, 3),
            "parsed": parsed,
            "vram_free_gib": vfree,
            "header_compute_mib": comp,
            "dies_header": hdr.get("dies", []),
        }
    (out_dir / "vram_check_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _parse_extra_env(items: Optional[List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in (items or []):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
        else:
            out[item] = "1"
    return out


def _extract_top_probs(res: Dict[str, Any], step_idx: int = 0) -> List[Dict[str, Any]]:
    cp = res.get("completion_probabilities") or []
    if step_idx >= len(cp):
        return []
    entry = cp[step_idx]
    return entry.get("top_logprobs") or entry.get("probs") or []


def run_probe_rows(
    out_dir: Path,
    n_ctx: int,
    moe_mib: int,
    die_mib: str,
    rows: List[int],
    elastic_env: Optional[Dict[str, str]] = None,
    warm_tokens: int = 32,
    use_draft: bool = True,
    mtp_pad: bool = False,
    lv: int = 4,
    n_ubatch: int = 512,
) -> Dict[str, Any]:
    """Step 2 & 3 boundary probe (31, 32, 33, 195, 265, 512) for OFF vs ON with full per-layer trace."""
    out_dir.mkdir(parents=True, exist_ok=True)
    warm_prompt = (
        "You are an expert GPU systems engineer inspecting multi-die Vega II Metal scheduling.\n"
        + _make_filler_block("c15e_warm", 2)
        + "\nSummarize the three critical invariants for read-only expert cache reuse:\n"
    )
    long_source = (
        "Technical architecture specification for heterogeneous MoE prefill placement across four Vega II dies.\n"
        + _make_filler_block("c15e_probe_a", 4)
        + "\nAdditional lock-free buffer residency trace excerpts and scheduler split audits:\n"
        + _make_filler_block("c15e_probe_b", 6)
        + "\nConclusion on HBM2 locality versus cross-die PCIe staging:\n"
    )

    arm_cfgs = [
        ("off", {"TOSH_C15E_OWNER_PREFILL": "", "TOSH_C15E_OWNER_PREFILL_DISABLE": "1"}),
        ("on", {"TOSH_C15E_OWNER_PREFILL": "1", "TOSH_C15E_OWNER_PREFILL_DISABLE": ""}),
    ]
    results: Dict[str, Any] = {}
    probe_token_lists: Dict[int, List[int]] = {}
    pad = 4 if (mtp_pad and use_draft) else 0
    eff_ub = max(n_ubatch, (max(rows) + pad) if rows else n_ubatch)

    for arm_name, arm_env in arm_cfgs:
        env = dict(arm_env)
        env["TOSH_C15E_TRACE_IDS"] = "1"
        if elastic_env:
            env.update(elastic_env)
        log_p = out_dir / f"{arm_name}.server.log"
        c15c_p = out_dir / f"{arm_name}.c15c.jsonl"
        c15e_p = out_dir / f"{arm_name}.c15e.jsonl"
        proc, port, lf, ready_s = _launch_server(
            n_ctx, moe_mib, die_mib, log_p, c15c_p, c15e_p, env,
            n_batch=eff_ub, n_ubatch=eff_ub, use_draft=use_draft, lv=lv
        )
        arm_probes: Dict[str, Any] = {}
        try:
            if rows and not probe_token_lists:
                all_toks = _tokenize(port, long_source)
                need = max(rows) + pad if rows else 0
                assert len(all_toks) >= need, f"need >= {need} tokens, got {len(all_toks)}"
                for r in rows:
                    probe_token_lists[r] = all_toks[: (r + pad)]
                print(
                    f"[probe] tokenized prompt slices (mtp_pad={pad}): "
                    f"{ {r: len(v) for r, v in probe_token_lists.items()} }",
                    flush=True,
                )

            # Warm the cache across all 4 dies using normal decode steps (with top-20 logprobs for drift audit)
            wres = _req_probs(port, warm_prompt, n_predict=warm_tokens, cache_prompt=True, n_probs=20)
            wtm = wres.get("timings", {})
            print(
                f"[probe:{arm_name}] warm done wall={wres['_wall_s']:.2f}s prompt_ms={wtm.get('prompt_ms', 0):.1f}ms "
                f"n_tok={len(wres.get('tokens', []))} dec={wtm.get('predicted_per_second', 0):.3f} t/s",
                flush=True,
            )

            for r in rows:
                res = _req_probs(port, probe_token_lists[r], n_predict=1, cache_prompt=False, n_probs=20)
                probs = _extract_top_probs(res, 0)
                toks = res.get("tokens", [])
                arm_probes[str(r)] = {
                    "target_main_rows": r,
                    "n_prompt_tokens": len(probe_token_lists[r]),
                    "wall_s": res["_wall_s"],
                    "tokens": toks,
                    "content": res.get("content", ""),
                    "timings": res.get("timings", {}),
                    "top20_probs": probs,
                }
                print(
                    f"  [probe:{arm_name}] rows={r:3d} (prompt={len(probe_token_lists[r]):3d}) wall={res['_wall_s']:.3f}s "
                    f"prompt_ms={res.get('timings', {}).get('prompt_ms', 0):.1f}ms tok={toks}",
                    flush=True,
                )
        finally:
            _stop_server(proc, lf)

        log_txt = log_p.read_text(encoding="utf-8", errors="replace")
        c15e_sum = _summarize_c15e_trace(c15e_p)
        c15c_steps = _summarize_c15c_steps(c15c_p)
        warm_cp = wres.get("completion_probabilities") or []
        warm_top20 = [e.get("top_logprobs") or e.get("probs") or [] for e in warm_cp]
        results[arm_name] = {
            "ready_s": round(ready_s, 3),
            "server_meta": _parse_server_compute_and_splits(log_txt),
            "moe_cache_stats": parse_moe_cache_log(log_txt),
            "warm": {
                "wall_s": wres["_wall_s"],
                "ttft_ms": round(float(wtm.get("prompt_ms", 0.0)), 2),
                "n_tokens": len(wres.get("tokens", [])),
                "tokens": wres.get("tokens", []),
                "content": wres.get("content", ""),
                "timings": wtm,
                "top20_probs_steps": warm_top20,
            },
            "probes": arm_probes,
            "c15e_evals": c15e_sum["evals"],
            "c15c_steps": c15c_steps,
        }

    # Pairwise parity & KL check across warm steps and every probed row count
    parity: Dict[str, Any] = {}
    off_wt = results["off"]["warm"]["tokens"]
    on_wt = results["on"]["warm"]["tokens"]
    first_wdiff = next((i for i, (a, b) in enumerate(zip(off_wt, on_wt)) if a != b), None)
    warm_step_kls = []
    for i, (rp, cp) in enumerate(zip(results["off"]["warm"]["top20_probs_steps"], results["on"]["warm"]["top20_probs_steps"])):
        k = _topk_kl_tv(rp, cp)
        k["step"] = i
        warm_step_kls.append(k)
    parity["warm_exact"] = (off_wt == on_wt)
    parity["warm_first_diff_step"] = first_wdiff
    parity["warm_step_kl_before_diff"] = [k for k in warm_step_kls if first_wdiff is None or k["step"] <= first_wdiff]
    for r in rows:
        rs = str(r)
        p_off = results["off"]["probes"][rs]
        p_on = results["on"]["probes"][rs]
        kl = _topk_kl_tv(p_off["top20_probs"], p_on["top20_probs"])
        parity[rs] = {
            "token_exact": p_off["tokens"] == p_on["tokens"],
            "off_tok": p_off["tokens"],
            "on_tok": p_on["tokens"],
            "off_wall_s": p_off["wall_s"],
            "on_wall_s": p_on["wall_s"],
            "speedup": round(p_off["wall_s"] / p_on["wall_s"], 4) if p_on["wall_s"] > 0 else 0.0,
            "kl": kl,
        }
        print(
            f"[probe:cmp] rows={r:3d} off={p_off['wall_s']:.2f}s on={p_on['wall_s']:.2f}s "
            f"speedup={parity[rs]['speedup']:.3f}x exact={parity[rs]['token_exact']} "
            f"kl={kl.get('kl_lb')} tv={kl.get('tv_lb')} max_dlp={kl.get('max_abs_dlogprob')}",
            flush=True,
        )

    summary = {
        "n_ctx": n_ctx,
        "moe_mib": moe_mib,
        "die_mib": die_mib,
        "use_draft": use_draft,
        "mtp_pad": mtp_pad,
        "extra_env": elastic_env or {},
        "rows": rows,
        "parity": parity,
        "arms": results,
    }
    out_p = out_dir / "probe_rows_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[probe] wrote {out_p}", flush=True)
    return summary


def _build_c15e_workload_turns() -> List[Dict[str, Any]]:
    """5-turn workload testing cold start, growing conversation, and warm unseen projects.

    - Turn 1 (cold start, session 910, plan, ~215 tok, n_predict=64): cold cache baseline.
    - Turn 2 (growing conversation, session 910, code_edit, +~265 new tok with cache_prompt=True, n_predict=64): warm growing turn.
    - Turn 3 (growing conversation, session 910, debug_log, +~430 new tok with cache_prompt=True, n_predict=64): deeper warm growing turn.
    - Turn 4 (unseen project A, session 920, new_session=True, ~350 tok, n_predict=64): warm cache, zero KV reuse.
    - Turn 5 (unseen project B, session 930, new_session=True, ~195 tok, n_predict=64): warm cache, matches C15-C 195-tok debug_log shape.
    """
    return [
        {
            "req_id": 9101,
            "session_id": 910,
            "stage": "plan",
            "kind": "cold_start",
            "new_session": True,
            "prompt": (
                "Unseen project Alpha (distributed consensus): Design a Raft log compaction "
                "and snapshot transfer protocol with bounded memory queues.\n"
                + _make_filler_block("raft_snap", 2)
                + "\nSpecify the exact RPC state transitions and durability barriers:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 9102,
            "session_id": 910,
            "stage": "code_edit",
            "kind": "warm_growing_1",
            "new_session": False,
            "prompt": (
                "\nFollow-up (code_edit): Implement the follower snapshot installation state machine "
                "covering the log segment descriptors below, preserving idempotent chunk retries.\n"
                + _make_filler_block("raft_chunk", 3)
                + "\nWrite the C++ chunk verification and atomic manifest swap:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 9103,
            "session_id": 910,
            "stage": "debug_log",
            "kind": "warm_growing_2",
            "new_session": False,
            "prompt": (
                "\nFollow-up (debug_log): Inspect the multi-node election timeout and disk stall "
                "traces below and diagnose why leadership ping-ponged during snapshot installation.\n"
                + _make_filler_block("raft_stall", 5)
                + "\nIdentify the root cause and fix:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 9201,
            "session_id": 920,
            "stage": "code_edit",
            "kind": "warm_unseen_proj_a",
            "new_session": True,
            "prompt": (
                "Unseen project Beta (compiler backend): Write a register allocation live-range "
                "splitting pass for wave64 GPU shaders with 64-VGPR occupancy cliffs.\n"
                + _make_filler_block("vgpr_split", 4)
                + "\nDetail the interference graph cost model and spill-insertion heuristic:\n"
            ),
            "n_predict": 64,
        },
        {
            "req_id": 9301,
            "session_id": 930,
            "stage": "debug_log",
            "kind": "warm_unseen_proj_b",
            "new_session": True,
            "prompt": (
                "Unseen project Gamma (NVMe telemetry): Analyze the direct-IO queue depth "
                "saturation and page-cache bypass counters recorded below.\n"
                + _make_filler_block("nvme_dio", 2)
                + "\nProvide a prioritized bottleneck remediation plan:\n"
            ),
            "n_predict": 64,
        },
    ]


def run_abba(
    out_dir: Path,
    n_ctx: int,
    moe_mib: int,
    die_mib: str,
    label: str,
    arm_order: List[Tuple[str, bool]],
    elastic_env: Optional[Dict[str, str]] = None,
    enable_c15c_trace: bool = True,
    inter_arm_sleep_s: float = 0.0,
    off_die_mib: Optional[str] = None,
    on_die_mib: Optional[str] = None,
    use_draft: bool = True,
) -> Dict[str, Any]:
    """Paired alternating ABBA live 4-die benchmark (equal capacity or matched VRAM headroom)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    turns = _build_c15e_workload_turns()
    arms_out: Dict[str, Any] = {}

    for arm_idx, (arm_name, owner_on) in enumerate(arm_order):
        if arm_idx > 0 and inter_arm_sleep_s > 0.0:
            time.sleep(inter_arm_sleep_s)
        extra: Dict[str, str] = {}
        if elastic_env:
            extra.update(elastic_env)
        if owner_on:
            extra["TOSH_C15E_OWNER_PREFILL"] = "1"
            extra["TOSH_C15E_OWNER_PREFILL_DISABLE"] = ""
            arm_die_mib = on_die_mib or die_mib
        else:
            extra["TOSH_C15E_OWNER_PREFILL"] = ""
            extra["TOSH_C15E_OWNER_PREFILL_DISABLE"] = "1"
            arm_die_mib = off_die_mib or die_mib

        log_p = out_dir / f"{arm_name}.server.log"
        c15c_p = (out_dir / f"{arm_name}.c15c.jsonl") if enable_c15c_trace else None
        proc, port, lf, ready_s = _launch_server(
            n_ctx, moe_mib, arm_die_mib, log_p, c15c_p, None, extra, use_draft=use_draft
        )
        turn_res: List[Dict[str, Any]] = []
        session_hist = ""
        t_arm0 = time.monotonic()
        try:
            for t in turns:
                if t["new_session"]:
                    full_prompt = t["prompt"]
                    cache_p = False
                else:
                    full_prompt = session_hist + t["prompt"]
                    cache_p = True
                r = _stream_req(port, {
                    "prompt": full_prompt,
                    "n_predict": t["n_predict"],
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": cache_p,
                    "ignore_eos": True,
                    "trace_stage": t["stage"],
                    "trace_session": t["session_id"],
                    "trace_request": t["req_id"],
                })
                session_hist = full_prompt + r["content"]
                r["req_id"] = t["req_id"]
                r["kind"] = t["kind"]
                r["stage"] = t["stage"]
                turn_res.append(r)
                tm = r["timings"]
                print(
                    f"[abba:{label}:{arm_name}] {t['kind']:18s} wall={r['wall_s']:6.2f}s "
                    f"ttft={r['ttft_ms']:8.1f}ms p_n={tm.get('prompt_n', 0):3d} cache_n={tm.get('cache_n', 0):3d} "
                    f"dec={tm.get('predicted_per_second', 0):.3f} t/s draft={tm.get('draft_n_accepted', 0)}/{tm.get('draft_n', 0)}",
                    flush=True,
                )
        finally:
            _stop_server(proc, lf)

        arm_wall_s = time.monotonic() - t_arm0
        tot_tok = sum(r["n_tokens"] for r in turn_res)
        tot_dec_ms = sum(float(r["timings"].get("predicted_ms", 0.0)) for r in turn_res)
        all_itl = [x for r in turn_res for x in r["itl_ms"]]
        all_itl_sorted = sorted(all_itl)
        itl_p95 = all_itl_sorted[int(0.95 * (len(all_itl_sorted) - 1))] if all_itl_sorted else 0.0

        log_txt = log_p.read_text(encoding="utf-8", errors="replace")
        c15c_steps = _summarize_c15c_steps(c15c_p) if c15c_p is not None else []
        min_vram_free = [999.0, 999.0, 999.0, 999.0]
        tot_lcopy_die = [0, 0, 0, 0]
        tot_ldio_die = [0, 0, 0, 0]
        tot_dec_miss_bytes = 0
        for st in c15c_steps:
            for di in range(4):
                min_vram_free[di] = min(min_vram_free[di], st["vram_free_gib"][di])
                tot_lcopy_die[di] += st["lcopy_bytes_die"][di]
                tot_ldio_die[di] += st["ldio_bytes_die"][di]
                tot_dec_miss_bytes += st["miss_bytes_die"][di]

        arms_out[arm_name] = {
            "owner_on": owner_on,
            "ready_s": round(ready_s, 3),
            "arm_wall_s": round(arm_wall_s, 3),
            "total_tokens": tot_tok,
            "e2e_tok_s": round(tot_tok / arm_wall_s, 4) if arm_wall_s > 0 else 0.0,
            "active_decode_tok_s": round(tot_tok / (tot_dec_ms / 1000.0), 4) if tot_dec_ms > 0 else 0.0,
            "itl_p95_ms": round(itl_p95, 2),
            "cold_ttft_ms": turn_res[0]["ttft_ms"],
            "warm_ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in turn_res[1:]), 2),
            "warm_wall_sum_s": round(sum(r["wall_s"] for r in turn_res[1:]), 3),
            "min_vram_free_gib": [round(x, 2) for x in min_vram_free] if c15c_steps else [],
            "lcopy_gib_by_die": [round(x / (1024.0 ** 3), 3) for x in tot_lcopy_die],
            "ldio_gib_by_die": [round(x / (1024.0 ** 3), 3) for x in tot_ldio_die],
            "decode_miss_gib": round(tot_dec_miss_bytes / (1024.0 ** 3), 3),
            "server_meta": _parse_server_compute_and_splits(log_txt),
            "moe_cache_stats": parse_moe_cache_log(log_txt),
            "turns": turn_res,
            "c15c_steps": c15c_steps,
        }
        print(
            f"[abba:{label}:{arm_name}] SUMMARY wall={arm_wall_s:.2f}s e2e={arms_out[arm_name]['e2e_tok_s']:.4f} t/s "
            f"dec={arms_out[arm_name]['active_decode_tok_s']:.4f} t/s itl_p95={itl_p95:.1f}ms "
            f"cold_ttft={turn_res[0]['ttft_ms']/1000:.2f}s warm_ttft_mean={arms_out[arm_name]['warm_ttft_mean_ms']/1000:.2f}s "
            f"lcopy={arms_out[arm_name]['lcopy_gib_by_die']} ldio={arms_out[arm_name]['ldio_gib_by_die']} "
            f"min_free={arms_out[arm_name]['min_vram_free_gib']}",
            flush=True,
        )

    # Compute exact parity and aggregate OFF vs ON deltas
    off_names = [n for n, on in arm_order if not on]
    on_names = [n for n, on in arm_order if on]
    ref_arm = arms_out[off_names[0]]
    parity_turns = {}
    tot_match = 0
    tot_checked = 0
    for arm_name, a in arms_out.items():
        if arm_name == off_names[0]:
            continue
        per_t = []
        for rt, ct in zip(ref_arm["turns"], a["turns"]):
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
        parity_turns[arm_name] = per_t

    def _mean(names: List[str], fn) -> float:
        return statistics.mean(fn(arms_out[n]) for n in names)

    off_wall = _mean(off_names, lambda a: a["arm_wall_s"])
    on_wall = _mean(on_names, lambda a: a["arm_wall_s"])
    off_e2e = _mean(off_names, lambda a: a["e2e_tok_s"])
    on_e2e = _mean(on_names, lambda a: a["e2e_tok_s"])
    off_dec = _mean(off_names, lambda a: a["active_decode_tok_s"])
    on_dec = _mean(on_names, lambda a: a["active_decode_tok_s"])
    off_cold = _mean(off_names, lambda a: a["cold_ttft_ms"])
    on_cold = _mean(on_names, lambda a: a["cold_ttft_ms"])
    off_warm = _mean(off_names, lambda a: a["warm_ttft_mean_ms"])
    on_warm = _mean(on_names, lambda a: a["warm_ttft_mean_ms"])
    off_itl = _mean(off_names, lambda a: a["itl_p95_ms"])
    on_itl = _mean(on_names, lambda a: a["itl_p95_ms"])

    agg = {
        "off_wall_s": round(off_wall, 3),
        "on_wall_s": round(on_wall, 3),
        "wall_delta_pct": round(100.0 * (on_wall - off_wall) / off_wall, 2),
        "off_e2e_tok_s": round(off_e2e, 4),
        "on_e2e_tok_s": round(on_e2e, 4),
        "e2e_delta_pct": round(100.0 * (on_e2e - off_e2e) / off_e2e, 2),
        "off_decode_tok_s": round(off_dec, 4),
        "on_decode_tok_s": round(on_dec, 4),
        "decode_delta_pct": round(100.0 * (on_dec - off_dec) / off_dec, 2),
        "off_itl_p95_ms": round(off_itl, 2),
        "on_itl_p95_ms": round(on_itl, 2),
        "itl_p95_delta_pct": round(100.0 * (on_itl - off_itl) / off_itl, 2),
        "off_cold_ttft_ms": round(off_cold, 2),
        "on_cold_ttft_ms": round(on_cold, 2),
        "cold_ttft_delta_pct": round(100.0 * (on_cold - off_cold) / off_cold, 2),
        "off_warm_ttft_mean_ms": round(off_warm, 2),
        "on_warm_ttft_mean_ms": round(on_warm, 2),
        "warm_ttft_delta_pct": round(100.0 * (on_warm - off_warm) / off_warm, 2),
        "parity_tokens_matched": tot_match,
        "parity_tokens_total": tot_checked,
    }
    print(f"[abba:{label}] AGGREGATE: {json.dumps(agg)}", flush=True)

    summary = {
        "label": label,
        "n_ctx": n_ctx,
        "moe_mib": moe_mib,
        "die_mib": die_mib,
        "off_die_mib": off_die_mib or die_mib,
        "on_die_mib": on_die_mib or die_mib,
        "enable_c15c_trace": enable_c15c_trace,
        "extra_env": elastic_env or {},
        "aggregate": agg,
        "parity_turns": parity_turns,
        "arms": arms_out,
    }
    out_p = out_dir / f"{label}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[abba:{label}] wrote {out_p}", flush=True)
    return summary


def run_post_resize_check(
    out_dir: Path,
    die_mib_8k: str,
    die_mib_128k: str,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Verify C15-E ON across live C15-C 5-rung resizes (8K->16K->32K->64K->128K->8K) + warm prefill."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = (
        "You are a systems architect auditing C15-E + C15-C interaction on 4x Vega II Duo.\n"
        + _make_filler_block("c15e_rz_warm", 2)
        + "\nList the three invariants preserved across KV+MoE partition transitions:\n"
    )
    p2_delta = (
        "\nFollow-up (new large prefill after 5 live resizes): Audit the updated buffer residency "
        "and confirm read-only cache reuse on all four dies:\n"
        + _make_filler_block("c15e_rz_post", 2)
        + "\nConcise technical verdict:\n"
    )

    arms_cfg = [
        ("rz_off", {
            "TOSH_C15C_ELASTIC": "1",
            "TOSH_C15C_ELASTIC_DISABLE": "",
            "TOSH_C15C_ELASTIC_MIN_CTX": "8192",
            "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
            "TOSH_C15C_ELASTIC_MOE_MIN": die_mib_8k,
            "TOSH_C15C_ELASTIC_MOE_MAX": die_mib_128k,
            "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
            "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2304",
            "TOSH_C15C_BENCH_RUNGS": "16384,32768,65536,131072,8192",
            "TOSH_C15E_OWNER_PREFILL": "",
            "TOSH_C15E_OWNER_PREFILL_DISABLE": "1",
        }),
        ("rz_on", {
            "TOSH_C15C_ELASTIC": "1",
            "TOSH_C15C_ELASTIC_DISABLE": "",
            "TOSH_C15C_ELASTIC_MIN_CTX": "8192",
            "TOSH_C15C_ELASTIC_MAX_CTX": "131072",
            "TOSH_C15C_ELASTIC_MOE_MIN": die_mib_8k,
            "TOSH_C15C_ELASTIC_MOE_MAX": die_mib_128k,
            "TOSH_C15C_ELASTIC_PRESERVE_HOT": "1",
            "TOSH_C15C_ELASTIC_MIN_FREE_MIB": "2304",
            "TOSH_C15C_BENCH_RUNGS": "16384,32768,65536,131072,8192",
            "TOSH_C15E_OWNER_PREFILL": "1",
            "TOSH_C15E_OWNER_PREFILL_DISABLE": "",
        }),
    ]
    out: Dict[str, Any] = {}
    for name, env in arms_cfg:
        arm_env = dict(env)
        if extra_env:
            arm_env.update(extra_env)
        log_p = out_dir / f"{name}.server.log"
        c15c_p = out_dir / f"{name}.c15c.jsonl"
        c15e_p = out_dir / f"{name}.c15e.jsonl"
        proc, port, lf, ready_s = _launch_server(8192, 87000, die_mib_8k, log_p, c15c_p, c15e_p, arm_env)
        try:
            r1 = _stream_req(port, {
                "prompt": p1,
                "n_predict": 32,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "plan",
                "trace_session": 950,
                "trace_request": 9501,
            })
            r2 = _stream_req(port, {
                "prompt": p1 + r1["content"] + p2_delta,
                "n_predict": 32,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": True,
                "ignore_eos": True,
                "trace_stage": "code_edit",
                "trace_session": 950,
                "trace_request": 9502,
            })
        finally:
            _stop_server(proc, lf)
        resizes = _parse_c15c_resizes(c15c_p)
        c15e_sum = _summarize_c15e_trace(c15e_p)
        print(
            f"[rz:{name}] t1_wall={r1['wall_s']:.2f}s t2_wall={r2['wall_s']:.2f}s "
            f"t2_ttft={r2['ttft_ms']:.1f}ms t2_cache_n={r2['timings'].get('cache_n', 0)} "
            f"resizes={len(resizes)} ok={all(z['status']==0 for z in resizes)}",
            flush=True,
        )
        out[name] = {
            "ready_s": round(ready_s, 3),
            "turn1": r1,
            "turn2": r2,
            "resizes": resizes,
            "c15e_evals": c15e_sum["evals"],
            "c15c_steps": _summarize_c15c_steps(c15c_p),
        }

    parity = {
        "turn1_exact": out["rz_off"]["turn1"]["tokens"] == out["rz_on"]["turn1"]["tokens"],
        "turn2_exact_after_5_resizes": out["rz_off"]["turn2"]["tokens"] == out["rz_on"]["turn2"]["tokens"],
        "t2_cache_n_off": out["rz_off"]["turn2"]["timings"].get("cache_n", 0),
        "t2_cache_n_on": out["rz_on"]["turn2"]["timings"].get("cache_n", 0),
        "t2_ttft_off_ms": out["rz_off"]["turn2"]["ttft_ms"],
        "t2_ttft_on_ms": out["rz_on"]["turn2"]["ttft_ms"],
    }
    print(f"[rz] parity: {parity}", flush=True)
    summary = {"parity": parity, "arms": out}
    (out_dir / "post_resize_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_kl_audit(
    out_dir: Path,
    n_ctx: int,
    moe_mib: int,
    die_mib: str,
    n_predict: int = 16,
    extra_env: Optional[Dict[str, str]] = None,
    use_draft: bool = True,
) -> Dict[str, Any]:
    """Run tools/kl/kl_check.py (record, score, extend, align, xtf) on >=195-token prompts (OFF vs ON)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [
        {
            "id": "c15e_raft_200",
            "prompt": (
                "Distributed systems specification: Raft log compaction and snapshot transfer.\n"
                + _make_filler_block("kl_raft", 2)
                + "\nExplain the exact safety invariant for log truncation:\n"
            ),
        },
        {
            "id": "c15e_vgpr_200",
            "prompt": (
                "GPU compiler architecture note: wave64 VGPR occupancy and LDS bank swizzling.\n"
                + _make_filler_block("kl_vgpr", 2)
                + "\nSummarize how register live-range splitting prevents spills:\n"
            ),
        },
    ]
    prompts_p = out_dir / "prompts.json"
    prompts_p.write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")

    def _run_kl(args: List[str]) -> Dict[str, Any]:
        cmd = [sys.executable, "tools/kl/kl_check.py"] + args
        cp = subprocess.run(cmd, capture_output=True, text=True)
        print(cp.stdout.strip(), flush=True)
        if cp.stderr.strip():
            print(cp.stderr.strip(), flush=True)
        return {"rc": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}

    ref_p = out_dir / "ref.json"
    off_env = {"TOSH_C15E_OWNER_PREFILL": "", "TOSH_C15E_OWNER_PREFILL_DISABLE": "1"}
    on_env = {"TOSH_C15E_OWNER_PREFILL": "1", "TOSH_C15E_OWNER_PREFILL_DISABLE": ""}
    if extra_env:
        off_env.update(extra_env)
        on_env.update(extra_env)

    # 1. Baseline OFF: record reference
    proc, port, lf, _ = _launch_server(n_ctx, moe_mib, die_mib, out_dir / "off.server.log", None, None, off_env, use_draft=use_draft)
    try:
        base_url = f"http://127.0.0.1:{port}"
        rec_res = _run_kl([
            "record", "--base-url", base_url, "--prompts", str(prompts_p),
            "--n-predict", str(n_predict), "--top-k", "20", "--timeout", "600",
            "--out", str(ref_p),
        ])
    finally:
        _stop_server(proc, lf)

    # 2. Candidate ON: score (decode), score --mode extend, align
    score_p = out_dir / "score_decode.json"
    ext_p = out_dir / "score_extend.json"
    align_p = out_dir / "align.json"
    cand_ref_p = out_dir / "cand_free.json"
    proc, port, lf, _ = _launch_server(n_ctx, moe_mib, die_mib, out_dir / "on.server.log", None, None, on_env, use_draft=use_draft)
    try:
        base_url = f"http://127.0.0.1:{port}"
        score_res = _run_kl([
            "score", "--base-url", base_url, "--ref", str(ref_p), "--timeout", "600",
            "--out", str(score_p),
        ])
        ext_res = _run_kl([
            "score", "--mode", "extend", "--base-url", base_url, "--ref", str(ref_p),
            "--extend-stride", "4", "--timeout", "600", "--out", str(ext_p),
        ])
        # Record candidate free trace for offline align and xtf
        _ = _run_kl([
            "record", "--base-url", base_url, "--prompts", str(prompts_p),
            "--n-predict", str(n_predict), "--top-k", "20", "--timeout", "600",
            "--out", str(cand_ref_p),
        ])
        align_res = _run_kl([
            "align", "--ref", str(ref_p), "--cand", str(cand_ref_p),
            "--out", str(align_p),
        ])
    finally:
        _stop_server(proc, lf)

    # 3. Baseline OFF scores candidate free trace (xtf)
    xtf_p = out_dir / "xtf.json"
    proc, port, lf, _ = _launch_server(n_ctx, moe_mib, die_mib, out_dir / "off_xtf.server.log", None, None, off_env, use_draft=use_draft)
    try:
        base_url = f"http://127.0.0.1:{port}"
        xtf_res = _run_kl([
            "xtf", "--base-url", base_url, "--cand", str(cand_ref_p), "--timeout", "600",
            "--out", str(xtf_p),
        ])
    finally:
        _stop_server(proc, lf)

    summary = {
        "n_ctx": n_ctx,
        "die_mib": die_mib,
        "n_predict": n_predict,
        "extra_env": extra_env or {},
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
    print(f"[kl_audit] rc={summary['rc']} wrote {out_dir / 'kl_audit_summary.json'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_v = sub.add_parser("vram_check")
    p_v.add_argument("--out", required=True)
    p_v.add_argument("--die-mib-8k", default=MOE_8K_MIB)
    p_v.add_argument("--die-mib-128k", default=MOE_128K_MIB)

    p_p = sub.add_parser("probe_rows")
    p_p.add_argument("--out", required=True)
    p_p.add_argument("--n-ctx", type=int, default=8192)
    p_p.add_argument("--moe-mib", type=int, default=87000)
    p_p.add_argument("--die-mib", default=MOE_8K_MIB)
    p_p.add_argument("--rows", default="31,32,33,195,265,512")
    p_p.add_argument("--warm-tokens", type=int, default=32)
    p_p.add_argument("--no-draft", action="store_true")
    p_p.add_argument("--mtp-pad", action="store_true")
    p_p.add_argument("--n-ubatch", type=int, default=512)
    p_p.add_argument("--lv", type=int, default=4)
    p_p.add_argument("--extra-env", action="append", default=[])

    p_a = sub.add_parser("abba")
    p_a.add_argument("--out", required=True)
    p_a.add_argument("--label", default="abba_8k")
    p_a.add_argument("--n-ctx", type=int, default=8192)
    p_a.add_argument("--moe-mib", type=int, default=87000)
    p_a.add_argument("--die-mib", default=MOE_8K_MIB)
    p_a.add_argument("--off-die-mib", default=None)
    p_a.add_argument("--on-die-mib", default=None)
    p_a.add_argument("--order", default="off_1:0,on_1:1,on_2:1,off_2:0")
    p_a.add_argument("--no-c15c-trace", action="store_true")
    p_a.add_argument("--no-draft", action="store_true")
    p_a.add_argument("--inter-arm-sleep", type=float, default=0.0)
    p_a.add_argument("--extra-env", action="append", default=[])

    p_r = sub.add_parser("post_resize")
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--die-mib-8k", default=MOE_8K_MIB)
    p_r.add_argument("--die-mib-128k", default=MOE_128K_MIB)
    p_r.add_argument("--extra-env", action="append", default=[])

    p_k = sub.add_parser("kl_audit")
    p_k.add_argument("--out", required=True)
    p_k.add_argument("--n-ctx", type=int, default=8192)
    p_k.add_argument("--moe-mib", type=int, default=80000)
    p_k.add_argument("--die-mib", default="19200,19600,22400,17400")
    p_k.add_argument("--n-predict", type=int, default=16)
    p_k.add_argument("--no-draft", action="store_true")
    p_k.add_argument("--extra-env", action="append", default=[])

    args = ap.parse_args()
    if args.cmd == "vram_check":
        run_vram_check(Path(args.out), args.die_mib_8k, args.die_mib_128k)
    elif args.cmd == "probe_rows":
        rows = [int(x) for x in args.rows.split(",") if x.strip()]
        run_probe_rows(
            Path(args.out),
            args.n_ctx,
            args.moe_mib,
            args.die_mib,
            rows,
            elastic_env=_parse_extra_env(args.extra_env),
            warm_tokens=args.warm_tokens,
            use_draft=not args.no_draft,
            mtp_pad=args.mtp_pad,
            lv=args.lv,
            n_ubatch=args.n_ubatch,
        )
    elif args.cmd == "abba":
        order = []
        for tok in args.order.split(","):
            name, flag = tok.split(":")
            order.append((name, int(flag) != 0))
        run_abba(
            Path(args.out),
            args.n_ctx,
            args.moe_mib,
            args.die_mib,
            args.label,
            order,
            elastic_env=_parse_extra_env(args.extra_env),
            enable_c15c_trace=not args.no_c15c_trace,
            inter_arm_sleep_s=args.inter_arm_sleep,
            off_die_mib=args.off_die_mib,
            on_die_mib=args.on_die_mib,
            use_draft=not args.no_draft,
        )
    elif args.cmd == "post_resize":
        run_post_resize_check(
            Path(args.out), args.die_mib_8k, args.die_mib_128k, extra_env=_parse_extra_env(args.extra_env)
        )
    elif args.cmd == "kl_audit":
        run_kl_audit(
            Path(args.out), args.n_ctx, args.moe_mib, args.die_mib,
            n_predict=args.n_predict, extra_env=_parse_extra_env(args.extra_env),
            use_draft=not args.no_draft,
        )


if __name__ == "__main__":
    main()
