#!/usr/bin/env python3
"""Frozen staged Metal micro-judge for NemoChonk LIGHTNING_INDEXER (DK=128, K=F16).

Stages:
  1. Static / Build / PSO Audit (wave64, th_max, static LDS <= 64 KiB)
  2. Smoke Correctness with MTL_DEBUG_LAYER=1 (zero Metal validation warnings)
  3. Stress & Edge Cases (tails, multi-stream, mask broadcast, padded strides, ReLU=0, all-masked, NH=32/64)
  4. Hidden Holdout + Fresh-Seed Perturbed Replay (anti-memorization / anti-state-leak)
  5. A-B-A Hardware Timing (GPUEndTime - GPUStartTime on HBM2 Private buffers) + Append-Only ledger.csv
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
from typing import Any


JUDGE_DIR = Path(__file__).resolve().parent
HARNESS_SRC = JUDGE_DIR / "judge_harness.m"
BASELINE_MSL = JUDGE_DIR / "baseline.metal"

LEDGER_HEADER = [
    "submission_id",
    "timestamp_utc",
    "candidate_file",
    "candidate_sha256",
    "judge_sha256",
    "stage_reached",
    "status",
    "th_max",
    "th_max_nh4",
    "th_max_nh64",
    "th_width",
    "worst_nmse",
    "baseline_ms_64k",
    "candidate_ms_64k",
    "speedup_64k",
    "speedup_geomean",
    "max_a_drift_pct",
    "max_power_w",
    "max_temp_c",
    "notes",
]

SMOKE_CASES = [
    {"name": "smoke_nemo_small", "nh": 4, "nkv": 256, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 101},
    {"name": "smoke_dsa_small", "nh": 64, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 102},
    {"name": "smoke_tail", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 103},
]

STRESS_CASES = [
    {"name": "stress_single_row", "nh": 4, "nkv": 65, "nbatch": 1, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 201},
    {"name": "stress_odd_nb_nk", "nh": 4, "nkv": 1027, "nbatch": 131, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 202},
    {"name": "stress_multistream_bcast", "nh": 4, "nkv": 193, "nbatch": 73, "nstream": 3, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 203},
    {"name": "stress_multistream_full", "nh": 8, "nkv": 193, "nbatch": 73, "nstream": 3, "mask_ne3": 3, "pad": 0, "pattern": "normal", "seed": 204},
    {"name": "stress_padded_strides", "nh": 4, "nkv": 130, "nbatch": 66, "nstream": 2, "mask_ne3": 2, "pad": 64, "pattern": "normal", "seed": 205},
    {"name": "stress_all_neg_relu", "nh": 4, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "all_neg", "seed": 206},
    {"name": "stress_cancelling", "nh": 4, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "cancelling", "seed": 207},
    {"name": "stress_all_masked", "nh": 4, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "all_masked", "seed": 208},
    {"name": "stress_nh32", "nh": 32, "nkv": 197, "nbatch": 69, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 209},
    {"name": "stress_nh64_tail", "nh": 64, "nkv": 197, "nbatch": 69, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 210},
    {"name": "stress_nh1", "nh": 1, "nkv": 133, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 16, "pattern": "normal", "seed": 211},
    {"name": "stress_high_mag", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "high_mag", "seed": 212},
    {"name": "stress_small_mag", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "small_mag", "seed": 213},
    {"name": "stress_extreme_q", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "extreme_q", "seed": 214},
    {"name": "stress_extreme_qk", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "extreme_qk", "seed": 215},
    {"name": "stress_mixed_q_scale", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "mixed_q_scale", "seed": 216},
    {"name": "stress_mixed_k_scale", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "mixed_k_scale", "seed": 217},
    {"name": "stress_tiny_qk", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "tiny_qk", "seed": 218},
]

HOLDOUT_CASES = [
    {"name": "holdout_nemo_prime", "nh": 4, "nkv": 773, "nbatch": 97, "nstream": 2, "mask_ne3": 1, "pad": 32, "pattern": "normal", "seed": 9001},
    {"name": "holdout_nh16_causal", "nh": 16, "nkv": 521, "nbatch": 113, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "causal_half", "seed": 9002},
]

BENCH_SHAPES = [
    {"name": "nemo_64k_pp512_active", "nh": 4, "nkv": 65536, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pattern": "suffix", "warmup": 3, "reps": 6},
    {"name": "nemo_64k_pp512_causal", "nh": 4, "nkv": 65536, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pattern": "causal_half", "warmup": 3, "reps": 6},
    {"name": "nemo_16k_pp512_active", "nh": 4, "nkv": 16384, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pattern": "suffix", "warmup": 3, "reps": 10},
    {"name": "nemo_64k_pp64_active", "nh": 4, "nkv": 65536, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pattern": "suffix", "warmup": 3, "reps": 10},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_judge_fingerprint() -> str:
    """Deterministic SHA-256 over all frozen judge sources (judge.py + judge_harness.m + baseline.metal)."""
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), HARNESS_SRC, BASELINE_MSL):
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def ensure_harness_binary(cache_dir: Path | None = None) -> Path:
    digest = sha256_file(HARNESS_SRC)[:12]
    root = cache_dir or (
        Path(os.environ.get("BELLOWS_CACHE_DIR", tempfile.gettempdir()))
        / f"bellows-bin-{os.getuid()}"
    )
    root.mkdir(parents=True, exist_ok=True)
    binary = root / f"bellows-li-judge-{digest}"
    if binary.exists() and os.access(binary, os.X_OK):
        return binary

    tmp = root / f".bellows-li-judge-{digest}.{os.getpid()}.tmp"
    cmd = [
        "xcrun",
        "clang",
        "-fobjc-arc",
        "-O3",
        "-Wall",
        "-Wextra",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-framework",
        "CoreGraphics",
        str(HARNESS_SRC),
        "-o",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, binary)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return binary


def _run_harness(
    harness_bin: Path,
    args: list[str],
    *,
    debug_layer: bool = False,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any], str]:
    env = dict(os.environ)
    if debug_layer:
        env["MTL_DEBUG_LAYER"] = "1"
        env["MTL_SHADER_VALIDATION"] = "1"
    else:
        env.pop("MTL_DEBUG_LAYER", None)
        env.pop("MTL_SHADER_VALIDATION", None)
    proc = subprocess.run(
        [str(harness_bin), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    out = proc.stdout.strip().splitlines()
    payload: dict[str, Any] = {"ok": False, "error": f"no JSON output (rc={proc.returncode})"}
    if out:
        try:
            payload = json.loads(out[-1])
        except json.JSONDecodeError:
            payload = {"ok": False, "error": f"malformed JSON: {out[-1][:200]}"}
    return proc.returncode, payload, proc.stderr.strip()


def _check_static(cand_path: Path) -> list[str]:
    errs: list[str] = []
    if not cand_path.exists():
        return [f"candidate file not found: {cand_path}"]
    text = cand_path.read_text(encoding="utf-8", errors="replace")
    if "kernel_lightning_indexer_f16" not in text:
        errs.append("missing required entrypoint 'kernel_lightning_indexer_f16'")
    if "FC_lightning_indexer_amd_nh" not in text:
        errs.append("missing required function constant 'FC_lightning_indexer_amd_nh'")
    if not text.isascii():
        errs.append("candidate source contains non-ASCII characters")
    # Input buffers 1..4 (q, k, w, m) must remain read-only (`device const`).
    for idx in (1, 2, 3, 4):
        m = re.search(rf"device\s+([^,\)\n]+?)\[\[buffer\({idx}\)\]\]", text)
        if m and not re.search(r"\bconst\b", m.group(1)):
            errs.append(f"input buffer({idx}) must be declared const")
    return errs


def append_ledger_row(ledger_path: Path, row: dict[str, Any]) -> None:
    """Append a single immutable row to ledger.csv (creating header if absent)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ledger_path.exists() or ledger_path.stat().st_size == 0
    with ledger_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LEDGER_HEADER})
        f.flush()
        os.fsync(f.fileno())


def _summarize_power_log(power_log: Path | None) -> tuple[float | None, float | None]:
    if power_log is None or not power_log.exists():
        return None, None
    max_w: float | None = None
    max_t: float | None = None
    thermal_keys = ("TG0D", "TG1D", "TG2D", "TG3D", "TG4D", "TG2P", "TG3P", "TG4P", "TG6P")
    try:
        lines = power_log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # Tolerate a partially flushed trailing line while bellows-gpu-run is still active.
            continue
        for k in ("PDTR", "PSTR"):
            v = obj.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                max_w = float(v) if max_w is None else max(max_w, float(v))
        for k in thermal_keys:
            v = obj.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                max_t = float(v) if max_t is None else max(max_t, float(v))
    return max_w, max_t


def evaluate_candidate(
    cand_path: Path,
    *,
    submission_id: str,
    ledger_path: Path | None = None,
    registry_id: str | None = None,
    skip_bench: bool = False,
    max_nmse: float = 1e-6,
    power_w: float | None = None,
    temp_c: float | None = None,
    power_log: Path | None = None,
    notes: str = "",
) -> dict[str, Any]:
    cand_path = cand_path.resolve()
    judge_sha = compute_judge_fingerprint()
    cand_sha = sha256_file(cand_path) if cand_path.exists() else ""
    reg_args = ["--registry-id", registry_id] if registry_id else []

    verdict: dict[str, Any] = {
        "schema_version": "bellows.judge_verdict.v1",
        "submission_id": submission_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_file": str(cand_path),
        "candidate_sha256": cand_sha,
        "judge_sha256": judge_sha,
        "status": "fail",
        "stage_reached": 0,
        "stages": {},
        "th_max_nh4": 0,
        "th_max_nh64": 0,
        "th_width": 0,
        "worst_nmse": None,
        "baseline_ms_64k": None,
        "candidate_ms_64k": None,
        "speedup_64k": None,
        "speedup_geomean": None,
        "max_a_drift_pct": None,
        "error": None,
    }

    def finalize() -> dict[str, Any]:
        log_w, log_t = _summarize_power_log(power_log)
        eff_w = power_w if power_w is not None else log_w
        eff_t = temp_c if temp_c is not None else log_t
        verdict["max_power_w"] = eff_w
        verdict["max_temp_c"] = eff_t
        if ledger_path is not None:
            th_min = min(verdict["th_max_nh4"], verdict["th_max_nh64"]) if verdict["th_max_nh4"] and verdict["th_max_nh64"] else verdict["th_max_nh4"]
            append_ledger_row(
                ledger_path,
                {
                    "submission_id": submission_id,
                    "timestamp_utc": verdict["timestamp_utc"],
                    "candidate_file": str(cand_path),
                    "candidate_sha256": cand_sha,
                    "judge_sha256": judge_sha,
                    "stage_reached": verdict["stage_reached"],
                    "status": verdict["status"],
                    "th_max": th_min,
                    "th_max_nh4": verdict["th_max_nh4"],
                    "th_max_nh64": verdict["th_max_nh64"],
                    "th_width": verdict["th_width"],
                    "worst_nmse": f"{verdict['worst_nmse']:.3e}" if verdict["worst_nmse"] is not None else "",
                    "baseline_ms_64k": f"{verdict['baseline_ms_64k']:.4f}" if verdict["baseline_ms_64k"] is not None else "",
                    "candidate_ms_64k": f"{verdict['candidate_ms_64k']:.4f}" if verdict["candidate_ms_64k"] is not None else "",
                    "speedup_64k": f"{verdict['speedup_64k']:.4f}" if verdict["speedup_64k"] is not None else "",
                    "speedup_geomean": f"{verdict['speedup_geomean']:.4f}" if verdict["speedup_geomean"] is not None else "",
                    "max_a_drift_pct": f"{verdict['max_a_drift_pct']:.3f}" if verdict["max_a_drift_pct"] is not None else "",
                    "max_power_w": f"{eff_w:.1f}" if eff_w is not None else "",
                    "max_temp_c": f"{eff_t:.1f}" if eff_t is not None else "",
                    "notes": notes or (verdict["error"] or ""),
                },
            )
        return verdict

    # Stage 1: Static + Build + PSO Audit (NH=4 and NH=64)
    static_errs = _check_static(cand_path)
    if static_errs:
        verdict["stages"]["stage1_static_pso"] = {"passed": False, "errors": static_errs}
        verdict["error"] = "; ".join(static_errs)
        return finalize()

    harness = ensure_harness_binary()
    audits = {}
    for nh in (4, 64):
        rc, res, stderr = _run_harness(
            harness, ["--mode", "audit", "--candidate", str(cand_path), "--nh", str(nh), *reg_args]
        )
        audits[f"nh{nh}"] = res
        if rc != 0 or not res.get("ok"):
            verdict["stages"]["stage1_static_pso"] = {"passed": False, "audits": audits, "stderr": stderr}
            verdict["error"] = f"Stage 1 audit failed (NH={nh}): {res.get('error', stderr)}"
            return finalize()

    verdict["th_max_nh4"] = int(audits["nh4"]["th_max"])
    verdict["th_max_nh64"] = int(audits["nh64"]["th_max"])
    verdict["th_width"] = int(audits["nh4"]["th_width"])
    verdict["stages"]["stage1_static_pso"] = {"passed": True, "audits": audits}
    verdict["stage_reached"] = 1

    worst_nmse = 0.0

    def run_verify_suite(stage_key: str, stage_num: int, cases: list[dict[str, Any]], debug_layer: bool) -> bool:
        nonlocal worst_nmse
        results = []
        for c in cases:
            cmd_args = [
                "--mode", "verify",
                "--candidate", str(cand_path),
                "--nh", str(c["nh"]),
                "--nkv", str(c["nkv"]),
                "--nbatch", str(c["nbatch"]),
                "--nstream", str(c["nstream"]),
                "--mask-ne3", str(c["mask_ne3"]),
                "--pad-bytes", str(c["pad"]),
                "--pattern", str(c["pattern"]),
                "--seed", str(c["seed"]),
                "--max-nmse", str(max_nmse),
                *reg_args,
            ]
            rc, res, stderr = _run_harness(harness, cmd_args, debug_layer=debug_layer)
            mtl_warn_lines = []
            if debug_layer and stderr:
                for line in stderr.splitlines():
                    s_line = line.strip()
                    if not s_line:
                        continue
                    # macOS prints these startup banners when MTL_DEBUG_LAYER/SHADER_VALIDATION are active.
                    if s_line.endswith("Metal API Validation Enabled") or s_line.endswith(
                        "Metal GPU Validation Enabled"
                    ):
                        continue
                    mtl_warn_lines.append(s_line)
            mtl_warn = bool(mtl_warn_lines)
            entry = {"case": c["name"], **res}
            if mtl_warn_lines:
                entry["stderr"] = "\n".join(mtl_warn_lines)[:400]
            results.append(entry)
            if "nmse" in res and isinstance(res["nmse"], (int, float)):
                worst_nmse = max(worst_nmse, float(res["nmse"]))
            if rc != 0 or not res.get("ok") or mtl_warn:
                verdict["stages"][stage_key] = {"passed": False, "cases": results}
                verdict["worst_nmse"] = worst_nmse
                reason = (
                    f"MTL_DEBUG_LAYER warning: {' | '.join(mtl_warn_lines)[:200]}"
                    if mtl_warn
                    else str(res)
                )
                verdict["error"] = f"{stage_key} failed on {c['name']}: {reason}"
                return False
        verdict["stages"][stage_key] = {"passed": True, "cases": results}
        verdict["worst_nmse"] = worst_nmse
        verdict["stage_reached"] = stage_num
        return True

    # Stage 2: Smoke + MTL_DEBUG_LAYER=1
    if not run_verify_suite("stage2_smoke_debug", 2, SMOKE_CASES, debug_layer=True):
        return finalize()

    # Stage 3: Stress & Edge Cases
    if not run_verify_suite("stage3_stress", 3, STRESS_CASES, debug_layer=False):
        return finalize()

    # Stage 4: Hidden Holdout + Fresh-Seed Perturbed Replay
    fresh_seed_a = secrets.randbits(63) or 1
    fresh_seed_b = (fresh_seed_a ^ 0x5a5a5a5a5a5a5a5a) or 2
    stage4_cases = [
        *HOLDOUT_CASES,
        {"name": "perturbed_replay_a", "nh": 4, "nkv": 317, "nbatch": 71, "nstream": 1, "mask_ne3": 1, "pad": 16, "pattern": "normal", "seed": fresh_seed_a},
        {"name": "perturbed_replay_b", "nh": 8, "nkv": 263, "nbatch": 83, "nstream": 2, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": fresh_seed_b},
    ]
    if not run_verify_suite("stage4_holdout_perturbed", 4, stage4_cases, debug_layer=False):
        return finalize()

    if skip_bench:
        verdict["status"] = "pass"
        verdict["speedup_geomean"] = 1.0
        return finalize()

    # Stage 5: A-B-A Hardware Timing (GPUEndTime - GPUStartTime) + full post-bench output verification
    bench_results = []
    speedups: list[float] = []
    max_drift = 0.0
    max_allowed_drift_pct = 5.0
    for s in BENCH_SHAPES:
        cmd_args = [
            "--mode", "bench",
            "--baseline", str(BASELINE_MSL),
            "--candidate", str(cand_path),
            "--nh", str(s["nh"]),
            "--nkv", str(s["nkv"]),
            "--nbatch", str(s["nbatch"]),
            "--nstream", str(s["nstream"]),
            "--mask-ne3", str(s["mask_ne3"]),
            "--pattern", str(s["pattern"]),
            "--warmup", str(s["warmup"]),
            "--reps", str(s["reps"]),
            "--max-nmse", str(max_nmse),
            *reg_args,
        ]
        rc, res, stderr = _run_harness(harness, cmd_args, debug_layer=False, timeout=180.0)
        if rc == 0 and res.get("ok") and float(res.get("drift_pct", 0.0)) > max_allowed_drift_pct:
            # Retry once on transient A-B-A baseline drift > 5%.
            rc, res, stderr = _run_harness(harness, cmd_args, debug_layer=False, timeout=180.0)
        entry = {"shape": s["name"], **res}
        bench_results.append(entry)
        if rc != 0 or not res.get("ok") or not res.get("bench_verify_ok", False):
            verdict["stages"]["stage5_bench_aba"] = {"passed": False, "shapes": bench_results, "stderr": stderr}
            verdict["error"] = f"Stage 5 bench failed on {s['name']}: {res.get('error', res)}"
            return finalize()
        drift = float(res["drift_pct"])
        if drift > max_allowed_drift_pct:
            verdict["stages"]["stage5_bench_aba"] = {"passed": False, "shapes": bench_results, "stderr": stderr}
            verdict["error"] = (
                f"Stage 5 noisy A-B-A timing on {s['name']}: drift={drift:.2f}% > {max_allowed_drift_pct:.1f}%"
            )
            return finalize()
        if "bench_nmse" in res and isinstance(res["bench_nmse"], (int, float)):
            worst_nmse = max(worst_nmse, float(res["bench_nmse"]))
            verdict["worst_nmse"] = worst_nmse
        speedups.append(float(res["speedup"]))
        max_drift = max(max_drift, drift)
        if s["name"] == "nemo_64k_pp512_active":
            verdict["baseline_ms_64k"] = float(res["base_ms"])
            verdict["candidate_ms_64k"] = float(res["b_ms"])
            verdict["speedup_64k"] = float(res["speedup"])

    geomean = math.exp(sum(math.log(max(x, 1e-9)) for x in speedups) / len(speedups))
    verdict["speedup_geomean"] = geomean
    verdict["max_a_drift_pct"] = max_drift
    verdict["stages"]["stage5_bench_aba"] = {"passed": True, "shapes": bench_results}
    verdict["stage_reached"] = 5
    verdict["status"] = "pass"
    return finalize()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="judge.py",
        description="Frozen 5-stage Metal micro-judge for NemoChonk LIGHTNING_INDEXER.",
    )
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--submission-id", default=None)
    p.add_argument("--ledger", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--registry-id", default=None)
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--max-nmse", type=float, default=1e-6)
    p.add_argument("--power-log", type=Path, default=None)
    p.add_argument("--notes", default="")
    p.add_argument("--print-fingerprint", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    if argv is not None and "--print-fingerprint" in argv:
        print(compute_judge_fingerprint())
        return 0
    if argv is None and "--print-fingerprint" in sys.argv[1:]:
        print(compute_judge_fingerprint())
        return 0

    args = build_parser().parse_args(argv)
    sub_id = args.submission_id or f"sub_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{args.candidate.stem}"
    verdict = evaluate_candidate(
        args.candidate,
        submission_id=sub_id,
        ledger_path=args.ledger,
        registry_id=args.registry_id,
        skip_bench=args.skip_bench,
        max_nmse=args.max_nmse,
        power_log=args.power_log,
        notes=args.notes,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if verdict["status"] == "pass":
        print(
            f"[judge] PASS sub={sub_id} stage={verdict['stage_reached']} "
            f"th_max=({verdict['th_max_nh4']},{verdict['th_max_nh64']}) "
            f"worst_nmse={verdict['worst_nmse']:.2e} "
            f"64k_active={verdict['baseline_ms_64k'] or 0:.3f}->{verdict['candidate_ms_64k'] or 0:.3f}ms "
            f"({verdict['speedup_64k'] or 1.0:.3f}x) geomean={verdict['speedup_geomean'] or 1.0:.3f}x "
            f"drift={verdict['max_a_drift_pct'] or 0:.2f}%"
        )
        return 0
    print(
        f"[judge] FAIL sub={sub_id} stage={verdict['stage_reached']} err={verdict['error']}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
