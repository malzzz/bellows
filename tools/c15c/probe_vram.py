"""C15-C.0 hardware VRAM and feasibility sweep for GLM-5.4 + MTP3 on 4x Vega II Duo."""
from __future__ import annotations

import argparse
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
from typing import Any, Dict, List


MODEL_PATH = "/Users/malzzz/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2-00001-of-00019.gguf"
DRAFT_PATH = "/Users/malzzz/GLM-5.4-LoopAware-IQ2/mtp-GLM-5.4-Q3_K_S.gguf"
SERVER_BIN = "./bellows-llama/build/bin/llama-server"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gpu_status_vram() -> Dict[str, Dict[str, float]]:
    out = subprocess.check_output(["./tools/bellows-gpu-run", "status"], text=True)
    res: Dict[str, Dict[str, float]] = {}
    for m in re.finditer(
        r"die (0x[0-9a-fA-F]+):\s+util=\s*(\d+)%\s+inUse=\s*([0-9.]+)\s*GiB\s+free=\s*([0-9.]+)\s*GiB",
        out,
    ):
        res[m.group(1)] = {
            "util_pct": float(m.group(2)),
            "in_use_gib": float(m.group(3)),
            "free_gib": float(m.group(4)),
        }
    return res


def parse_server_memory_log(text: str) -> Dict[str, Any]:
    """Extract exact per-die model, KV, MoE cache, compute, and breakdown numbers from -lv 4 log."""
    res: Dict[str, Any] = {
        "model_mib": {},
        "mtp_model_mib": {},
        "kv_main_mib": {},
        "kv_lid_mib": {},
        "kv_swa_mib": {},
        "kv_mtp_mib": {},
        "rot_mib": {},
        "moe_cache_mib": {},
        "moe_groups": [],
        "compute_trunk_mib": {},
        "compute_mtp_mib": {},
        "breakdown_exit": {},
        "errors": [],
    }

    section = "trunk"
    kv_phase = "none"
    for line in text.splitlines():
        if "loading draft model" in line:
            section = "mtp"
            kv_phase = "none"
        if "llama_kv_cache_dsa: creating main KV cache" in line:
            kv_phase = "main"
        elif "llama_kv_cache_dsa: creating indexer KV cache" in line:
            kv_phase = "lid"
        elif "llama_kv_cache_dsa_iswa: creating SWA KV cache" in line:
            kv_phase = "swa"
        elif section == "mtp" and "llama_kv_cache:" in line and "KV buffer size" in line:
            kv_phase = "mtp"

        m = re.search(r"load_tensors:\s+(MTL\d+)_Private model buffer size =\s+([0-9.]+) MiB", line)
        if m:
            if section == "trunk":
                res["model_mib"][m.group(1)] = float(m.group(2))
            else:
                res["mtp_model_mib"][m.group(1)] = float(m.group(2))

        m = re.search(r"llama_kv_cache:\s+(MTL\d+)_Private KV buffer size =\s+([0-9.]+) MiB", line)
        if m:
            target = {
                "main": "kv_main_mib",
                "lid": "kv_lid_mib",
                "swa": "kv_swa_mib",
                "mtp": "kv_mtp_mib",
            }.get(kv_phase)
            if target:
                res[target][m.group(1)] = float(m.group(2))

        m = re.search(r"init_rotation:\s+(MTL\d+)_Private rotation buffer size =\s+([0-9.]+) MiB", line)
        if m:
            res["rot_mib"][m.group(1)] = float(m.group(2))

        m = re.search(
            r"impl:\s+(MTL\d+)_Private MoE cache size =\s+([0-9.]+) MiB for\s+([0-9.]+) MiB of host experts",
            line,
        )
        if m:
            res["moe_cache_mib"][m.group(1)] = {
                "cache_mib": float(m.group(2)),
                "host_mib": float(m.group(3)),
            }

        m = re.search(
            r"sched_reserve:\s+(MTL\d+)_Private compute buffer size =\s+([0-9.]+) MiB",
            line,
        )
        if m:
            if section == "trunk":
                res["compute_trunk_mib"][m.group(1)] = float(m.group(2))
            else:
                res["compute_mtp_mib"][m.group(1)] = float(m.group(2))

        m = re.search(
            r"common_memory_breakdown_print: \|   - (MTL\d+) .*?\|\s*(\d+) =\s*(\d+) \+ \(\s*(\d+) =\s*(\d+) \+\s*(\d+) \+\s*(\d+)\) \+\s*(-?\d+)",
            line,
        )
        if m:
            res["breakdown_exit"][m.group(1)] = {
                "total_mib": int(m.group(2)),
                "free_mib": int(m.group(3)),
                "self_mib": int(m.group(4)),
                "model_mib": int(m.group(5)),
                "context_mib": int(m.group(6)),
                "compute_mib": int(m.group(7)),
                "unaccounted_mib": int(m.group(8)),
            }

        if "error:" in line.lower() or "failed to allocate" in line.lower() or "out of memory" in line.lower():
            res["errors"].append(line.strip())

    # Compute exact per-die totals
    per_die: Dict[str, Dict[str, float]] = {}
    for die in ("MTL0", "MTL1", "MTL2", "MTL3"):
        kv_tot = (
            res["kv_main_mib"].get(die, 0.0)
            + res["kv_lid_mib"].get(die, 0.0)
            + res["kv_swa_mib"].get(die, 0.0)
            + res["kv_mtp_mib"].get(die, 0.0)
            + res["rot_mib"].get(die, 0.0)
        )
        model_tot = res["model_mib"].get(die, 0.0) + res["mtp_model_mib"].get(die, 0.0)
        comp_tot = res["compute_trunk_mib"].get(die, 0.0) + res["compute_mtp_mib"].get(die, 0.0)
        moe_tot = res["moe_cache_mib"].get(die, {}).get("cache_mib", 0.0)
        per_die[die] = {
            "model_plus_mtp_mib": round(model_tot, 2),
            "kv_total_mib": round(kv_tot, 2),
            "kv_main_mib": round(res["kv_main_mib"].get(die, 0.0), 2),
            "kv_lid_mib": round(res["kv_lid_mib"].get(die, 0.0), 2),
            "kv_swa_mib": round(res["kv_swa_mib"].get(die, 0.0), 2),
            "kv_mtp_mib": round(res["kv_mtp_mib"].get(die, 0.0), 2),
            "compute_total_mib": round(comp_tot, 2),
            "compute_trunk_mib": round(res["compute_trunk_mib"].get(die, 0.0), 2),
            "compute_mtp_mib": round(res["compute_mtp_mib"].get(die, 0.0), 2),
            "moe_cache_mib": round(moe_tot, 2),
            "non_moe_mib": round(model_tot + kv_tot + comp_tot, 2),
            "accounted_total_mib": round(model_tot + kv_tot + comp_tot + moe_tot, 2),
        }
    res["per_die"] = per_die
    return res


def run_probe(cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    name = cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    log_path = out_dir / f"{name}.server.log"

    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "-md", DRAFT_PATH,
        "--spec-draft-n-max", str(cfg.get("draft_n_max", 3)),
        "-sm", "layer",
        "-ts", cfg["ts"],
        "-ngl", "999",
        "-cmoe",
        "--moe-cache-mib", str(cfg["moe_cache_mib"]),
        "-c", str(cfg["n_ctx"]),
        "-b", str(cfg.get("n_batch", 512)),
        "-ub", str(cfg.get("n_ubatch", 512)),
        "-np", str(cfg.get("n_parallel", 1)),
        "-fa", "on",
        "-fit", "off",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", "4",
    ]
    if cfg.get("kv_unified", False):
        cmd.append("--kv-unified")
    if cfg.get("ctk"):
        cmd += ["-ctk", cfg["ctk"]]
    if cfg.get("ctv"):
        cmd += ["-ctv", cfg["ctv"]]

    env = dict(os.environ)
    env["GGML_METAL_DEVICES"] = "4"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"

    vram_before = _gpu_status_vram()
    t0 = time.monotonic()
    status = "unknown"
    ready_s = None
    vram_loaded = {}
    smoke_tok_s = None
    rc = None

    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            while time.monotonic() - t0 < 240.0:
                if proc.poll() is not None:
                    rc = proc.returncode
                    status = f"exited_early_{rc}"
                    break
                try:
                    resp = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0).read())
                    if resp.get("status") == "ok":
                        ready_s = round(time.monotonic() - t0, 3)
                        status = "ok"
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            if status == "ok":
                if cfg.get("smoke_decode", False):
                    body = json.dumps({
                        "prompt": "Explain why KV cache sizing affects MoE cache residency.",
                        "n_predict": 4,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": False,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/completion",
                        data=body,
                        headers={"Content-Type": "application/json"},
                    )
                    r = json.loads(urllib.request.urlopen(req, timeout=180.0).read())
                    smoke_tok_s = r.get("timings", {}).get("predicted_per_second")
                vram_loaded = _gpu_status_vram()
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    rc = proc.wait(timeout=60.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=30.0)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_server_memory_log(log_text)
    result = {
        "config": cfg,
        "status": status,
        "rc": rc,
        "ready_s": ready_s,
        "smoke_tok_s": smoke_tok_s,
        "vram_before": vram_before,
        "vram_loaded": vram_loaded,
        "parsed": parsed,
        "log_path": str(log_path),
    }
    print(
        f"[probe] {name}: status={status} ready={ready_s}s "
        f"kv_tot={sum(d['kv_total_mib'] for d in parsed['per_die'].values()):.1f}MiB "
        f"comp_tot={sum(d['compute_total_mib'] for d in parsed['per_die'].values()):.1f}MiB "
        f"moe_tot={sum(d['moe_cache_mib'] for d in parsed['per_die'].values()):.1f}MiB",
        flush=True,
    )
    if vram_loaded:
        # Map registry IDs to MTL indices
        reg_to_mtl = {
            "0x0000000100000c47": "MTL0",
            "0x0000000100000c3e": "MTL1(DISP)",
            "0x0000000100000c46": "MTL2",
            "0x0000000100000c41": "MTL3",
        }
        parts = []
        for reg, label in reg_to_mtl.items():
            if reg in vram_loaded:
                parts.append(f"{label}:free={vram_loaded[reg]['free_gib']:.2f}GiB")
        print(f"        loaded VRAM: {', '.join(parts)}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("runs/c15c/vram_sweep"))
    ap.add_argument("--suite", choices=("scaling", "max_static"), default="scaling")
    args = ap.parse_args()

    if args.suite == "scaling":
        configs = [
            {"name": "c8k_ub512_f16", "n_ctx": 8192, "n_ubatch": 512, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536},
            {"name": "c32k_ub512_f16", "n_ctx": 32768, "n_ubatch": 512, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536},
            {"name": "c64k_ub512_f16", "n_ctx": 65536, "n_ubatch": 512, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536},
            {"name": "c128k_ub512_f16", "n_ctx": 131072, "n_ubatch": 512, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536, "smoke_decode": True},
            {"name": "c128k_ub256_f16", "n_ctx": 131072, "n_ubatch": 256, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536},
            {"name": "c128k_np4_uni_ub512_f16", "n_ctx": 131072, "n_ubatch": 512, "n_parallel": 4, "kv_unified": True, "ts": "27,22,28,23", "moe_cache_mib": 65536},
            {"name": "c256k_np4_uni_ub512_f16", "n_ctx": 262144, "n_ubatch": 512, "n_parallel": 4, "kv_unified": True, "ts": "27,22,28,23", "moe_cache_mib": 51200},
            {"name": "c128k_ub512_q8_0", "n_ctx": 131072, "n_ubatch": 512, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536, "ctk": "q8_0", "ctv": "q8_0"},
            {"name": "c128k_ub512_turbo4", "n_ctx": 131072, "n_ubatch": 512, "n_parallel": 1, "ts": "27,22,28,23", "moe_cache_mib": 65536, "ctk": "turbo4", "ctv": "turbo4"},
        ]
    else:
        configs = [
            {"name": "max_c8k_ts25252822", "n_ctx": 8192, "n_ubatch": 512, "n_parallel": 1, "ts": "25,25,28,22", "moe_cache_mib": 88064, "smoke_decode": True},
            {"name": "max_c128k_ts26242822", "n_ctx": 131072, "n_ubatch": 512, "n_parallel": 1, "ts": "26,24,28,22", "moe_cache_mib": 73728, "smoke_decode": True},
        ]

    results = []
    for cfg in configs:
        results.append(run_probe(cfg, args.out_dir))
        time.sleep(2.0)

    out_json = args.out_dir / f"summary_{args.suite}.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[probe] wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
