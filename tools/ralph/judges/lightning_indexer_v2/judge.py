#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen v2 selection-aware staged Metal micro-judge for NemoChonk LIGHTNING_INDEXER (DK=128, K=F16).

Stages:
  1. Static / Build / PSO Audit (wave64, th_max, static LDS <= 64 KiB, const input buffers)
  2. Smoke Correctness with MTL_DEBUG_LAYER=1 (zero Metal validation warnings)
  3. Stress & Selection Edge Cases (v1 stress + underfilled, all-masked, tails/multistream,
     mixed-slice guard, late Q outlier, signs/cancellation, multiscale near-ties)
  4. Mandatory Deterministic Strict Selection Fixtures (rank_flip 64K q64/q512/suffix/permuted,
     exact_boundary_tie): HARD GATE requiring zero non-tied substitutions, zero mask/memory
     violations, exact selector parity, and NMSE <= 1e-6 (no post hoc epsilon).
  5. Holdout + Fresh-Seed Perturbed Replay + Optional External Private Fixtures (kept outside
     proposer-visible tree; sanitized feedback emits pass/fail only for private cases).
  6. A-B-A Hardware Timing (GPUEndTime - GPUStartTime on HBM2 Private buffers; never runs if
     Stages 1-5 fail; keeps normal suffix shapes separate from synthetic causal_half skip shape).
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
METRICS_PY = JUDGE_DIR / "selection_metrics.py"

JUDGE_VERSION = "v2"

# Frozen pre-declared acceptance criteria (hashed into judge_v2_sha256).
FROZEN_CRITERIA_V2: dict[str, Any] = {
    "judge_version": JUDGE_VERSION,
    "max_nmse": 1e-6,
    "top_k": 2048,
    "strict_fixtures_max_non_tied_substitutions": 0,
    "max_duplicates": 0,
    "max_invalid_ids": 0,
    "max_masked_leaks": 0,
    "max_forbidden_mask_leaks": 0,
    "max_mask_mismatch": 0,
    "max_selector_parity_mismatch": 0,
    "max_aba_drift_pct": 5.0,
    "min_th_max": 256,
    "required_th_width": 64,
    "max_static_lds_bytes": 65536,
    "real_workload_qualification_status": "open_pending_justified_stock_noise_floor",
}

LEDGER_HEADER_V2 = [
    "submission_id",
    "timestamp_utc",
    "judge_version",
    "candidate_file",
    "candidate_sha256",
    "judge_sha256",
    "baseline_sha256",
    "device_registry_id",
    "stage_reached",
    "status",
    "timing_state",
    "th_max",
    "th_max_nh4",
    "th_max_nh64",
    "th_width",
    "worst_nmse",
    "strict_non_tied_subs",
    "strict_min_tie_recall",
    "strict_max_changed_row_frac",
    "strict_max_regret",
    "mask_violations",
    "selector_parity_mismatches",
    "baseline_ms_64k",
    "candidate_ms_64k",
    "speedup_64k",
    "speedup_active_geomean",
    "speedup_causal_half",
    "speedup_geomean",
    "max_a_drift_pct",
    "max_power_w",
    "max_temp_c",
    "notes",
]

SMOKE_CASES = [
    {"name": "smoke_nemo_small", "nh": 4, "nkv": 256, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 101, "top_k": 64},
    {"name": "smoke_dsa_small", "nh": 64, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 102, "top_k": 32},
    {"name": "smoke_tail", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 103, "top_k": 32},
]

STRESS_CASES = [
    {"name": "stress_single_row", "nh": 4, "nkv": 65, "nbatch": 1, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 201, "top_k": 32},
    {"name": "stress_odd_nb_nk", "nh": 4, "nkv": 1027, "nbatch": 131, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 202, "top_k": 256},
    {"name": "stress_multistream_bcast", "nh": 4, "nkv": 193, "nbatch": 73, "nstream": 3, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 203, "top_k": 64},
    {"name": "stress_multistream_full", "nh": 8, "nkv": 193, "nbatch": 73, "nstream": 3, "mask_ne3": 3, "pad": 0, "pattern": "normal", "seed": 204, "top_k": 64},
    {"name": "stress_padded_strides", "nh": 4, "nkv": 130, "nbatch": 66, "nstream": 2, "mask_ne3": 2, "pad": 64, "pattern": "normal", "seed": 205, "top_k": 64},
    {"name": "stress_all_neg_relu", "nh": 4, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "all_neg", "seed": 206, "top_k": 64},
    {"name": "stress_cancelling", "nh": 4, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "cancelling", "seed": 207, "top_k": 64},
    {"name": "stress_all_masked", "nh": 4, "nkv": 128, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "all_masked", "seed": 208, "top_k": 64},
    {"name": "stress_nh32", "nh": 32, "nkv": 197, "nbatch": 69, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 209, "top_k": 64},
    {"name": "stress_nh64_tail", "nh": 64, "nkv": 197, "nbatch": 69, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": 210, "top_k": 64},
    {"name": "stress_nh1", "nh": 1, "nkv": 133, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 16, "pattern": "normal", "seed": 211, "top_k": 64},
    {"name": "stress_high_mag", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "high_mag", "seed": 212, "top_k": 64},
    {"name": "stress_small_mag", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "small_mag", "seed": 213, "top_k": 64},
    {"name": "stress_extreme_q", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "extreme_q", "seed": 214, "top_k": 64},
    {"name": "stress_extreme_qk", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "extreme_qk", "seed": 215, "top_k": 64},
    {"name": "stress_mixed_q_scale", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "mixed_q_scale", "seed": 216, "top_k": 64},
    {"name": "stress_mixed_k_scale", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "mixed_k_scale", "seed": 217, "top_k": 64},
    {"name": "stress_tiny_qk", "nh": 4, "nkv": 131, "nbatch": 67, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "tiny_qk", "seed": 218, "top_k": 64},
    # KDA-1 selection-focused stress & edge cases
    {"name": "sel_underfilled_rows", "nh": 4, "nkv": 3072, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "underfilled", "seed": 301, "top_k": 2048},
    {"name": "sel_all_masked_rows", "nh": 4, "nkv": 2112, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "all_masked", "seed": 302, "top_k": 2048},
    {"name": "sel_tails_multistream", "nh": 4, "nkv": 2117, "nbatch": 71, "nstream": 3, "mask_ne3": 1, "pad": 32, "pattern": "normal", "seed": 303, "top_k": 2048},
    {"name": "sel_mixed_slice_guard", "nh": 4, "nkv": 4096, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "mixed_slice_guard", "seed": 304, "top_k": 2048},
    {"name": "sel_late_q_outlier", "nh": 4, "nkv": 4096, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "late_q_outlier", "seed": 305, "top_k": 2048},
    {"name": "sel_signs_cancellation", "nh": 4, "nkv": 4096, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "signs_cancellation", "seed": 306, "top_k": 2048},
    {"name": "sel_near_ties_multiscale", "nh": 4, "nkv": 4096, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "near_ties_multiscale", "seed": 307, "top_k": 2048},
]

# Mandatory deterministic strict selection fixtures (HARD GATE: 0 non-tied substitutions).
STRICT_SELECTION_FIXTURES = [
    {"name": "rank_flip_64k_q64", "nh": 4, "nkv": 65536, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "rank_flip", "seed": 400, "top_k": 2048},
    {"name": "rank_flip_64k_q512", "nh": 4, "nkv": 65536, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "rank_flip", "seed": 400, "top_k": 2048},
    {"name": "rank_flip_64k_suffix", "nh": 4, "nkv": 65536, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "rank_flip_suffix", "seed": 400, "top_k": 2048},
    {"name": "rank_flip_permuted_leaders", "nh": 4, "nkv": 65536, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "rank_flip_permuted", "seed": 401, "top_k": 2048},
    {"name": "sel_exact_boundary_tie", "nh": 4, "nkv": 4096, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "exact_boundary_tie", "seed": 402, "top_k": 2048},
]

HOLDOUT_CASES = [
    {"name": "holdout_nemo_prime", "nh": 4, "nkv": 773, "nbatch": 97, "nstream": 2, "mask_ne3": 1, "pad": 32, "pattern": "normal", "seed": 9001, "top_k": 256},
    {"name": "holdout_nh16_causal", "nh": 16, "nkv": 521, "nbatch": 113, "nstream": 1, "mask_ne3": 1, "pad": 0, "pattern": "causal_half", "seed": 9002, "top_k": 256},
]

BENCH_SHAPES = [
    {"name": "nemo_64k_pp512_active", "nh": 4, "nkv": 65536, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pattern": "suffix", "warmup": 3, "reps": 6, "active": True},
    {"name": "nemo_16k_pp512_active", "nh": 4, "nkv": 16384, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pattern": "suffix", "warmup": 3, "reps": 10, "active": True},
    {"name": "nemo_64k_pp64_active", "nh": 4, "nkv": 65536, "nbatch": 64, "nstream": 1, "mask_ne3": 1, "pattern": "suffix", "warmup": 3, "reps": 10, "active": True},
    {"name": "nemo_64k_pp512_causal", "nh": 4, "nkv": 65536, "nbatch": 512, "nstream": 1, "mask_ne3": 1, "pattern": "causal_half", "warmup": 3, "reps": 6, "active": False},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_judge_fingerprint() -> str:
    """Deterministic SHA-256 over all frozen v2 judge sources."""
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), HARNESS_SRC, BASELINE_MSL, METRICS_PY):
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
    binary = root / f"bellows-li-judge-v2-{digest}"
    if binary.exists() and os.access(binary, os.X_OK):
        return binary

    tmp = root / f".bellows-li-judge-v2-{digest}.{os.getpid()}.tmp"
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
    timeout: float = 180.0,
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
    for idx in (1, 2, 3, 4):
        m = re.search(rf"device\s+([^,\)\n]+?)\[\[buffer\({idx}\)\]\]", text)
        if m and not re.search(r"\bconst\b", m.group(1)):
            errs.append(f"input buffer({idx}) must be declared const")
    return errs


def append_ledger_row(ledger_path: Path, row: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ledger_path.exists() or ledger_path.stat().st_size == 0
    with ledger_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_HEADER_V2)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LEDGER_HEADER_V2})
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


def _load_private_cases(private_dir: Path | None) -> list[dict[str, Any]]:
    if private_dir is None:
        return []
    manifest = private_dir / "cases.json"
    if not manifest.exists():
        raise FileNotFoundError(f"private fixtures manifest not found: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("private fixtures cases.json must be a JSON list")
    return data


def _check_selection_invariants(res: dict[str, Any], *, require_zero_non_tied: bool) -> list[str]:
    errs: list[str] = []
    sel = res.get("cand_vs_oracle")
    if not isinstance(sel, dict):
        return errs
    for key in ("duplicates", "invalid_ids", "masked_leaks", "forbidden_mask_leaks", "mask_mismatch"):
        val = int(sel.get(key, 0))
        if val != 0:
            errs.append(f"{key}={val} != 0")
    parity = res.get("selector_parity", {})
    for key in ("cand_metal_vs_cpu_mismatch", "ref32_metal_vs_cpu_mismatch"):
        val = int(parity.get(key, 0))
        if val != 0:
            errs.append(f"selector_parity.{key}={val} != 0")
    if require_zero_non_tied:
        nt = int(sel.get("non_tied_substitutions", 0))
        if nt != 0:
            errs.append(
                f"non_tied_substitutions={nt} > 0 "
                f"(min_tie_aware_recall={sel.get('min_tie_aware_recall')}, "
                f"changed_row_fraction={sel.get('changed_row_fraction')}, "
                f"max_regret={sel.get('max_regret')})"
            )
    return errs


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
    private_fixtures_dir: Path | None = None,
    math_safe: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    cand_path = cand_path.resolve()
    judge_sha = compute_judge_fingerprint()
    baseline_sha = sha256_file(BASELINE_MSL)
    cand_sha = sha256_file(cand_path) if cand_path.exists() else ""
    reg_args = ["--registry-id", registry_id] if registry_id else []
    math_args = ["--math-safe"] if math_safe else []

    verdict: dict[str, Any] = {
        "schema_version": "bellows.judge_verdict.v2",
        "judge_version": JUDGE_VERSION,
        "frozen_criteria": FROZEN_CRITERIA_V2,
        "submission_id": submission_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_file": str(cand_path),
        "candidate_sha256": cand_sha,
        "judge_sha256": judge_sha,
        "baseline_sha256": baseline_sha,
        "device_registry_id": "",
        "math_mode": "safe" if math_safe else "fast",
        "status": "fail",
        "timing_state": "failed",
        "stage_reached": 0,
        "stages": {},
        "th_max_nh4": 0,
        "th_max_nh64": 0,
        "th_width": 0,
        "worst_nmse": None,
        "selection_summary": {
            "strict_non_tied_substitutions": None,
            "strict_min_tie_aware_recall": None,
            "strict_max_changed_row_fraction": None,
            "strict_max_regret": None,
            "mask_violations": 0,
            "selector_parity_mismatches": 0,
            "base_vs_oracle_strict_non_tied_substitutions": None,
        },
        "private_summary": {"configured": private_fixtures_dir is not None, "passed": None, "case_count": 0},
        "baseline_ms_64k": None,
        "candidate_ms_64k": None,
        "speedup_64k": None,
        "speedup_active_geomean": None,
        "speedup_causal_half": None,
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
        sel_s = verdict["selection_summary"]
        if ledger_path is not None:
            th_min = (
                min(verdict["th_max_nh4"], verdict["th_max_nh64"])
                if verdict["th_max_nh4"] and verdict["th_max_nh64"]
                else verdict["th_max_nh4"]
            )
            append_ledger_row(
                ledger_path,
                {
                    "submission_id": submission_id,
                    "timestamp_utc": verdict["timestamp_utc"],
                    "judge_version": JUDGE_VERSION,
                    "candidate_file": str(cand_path),
                    "candidate_sha256": cand_sha,
                    "judge_sha256": judge_sha,
                    "baseline_sha256": baseline_sha,
                    "device_registry_id": verdict["device_registry_id"],
                    "stage_reached": verdict["stage_reached"],
                    "status": verdict["status"],
                    "timing_state": verdict["timing_state"],
                    "th_max": th_min,
                    "th_max_nh4": verdict["th_max_nh4"],
                    "th_max_nh64": verdict["th_max_nh64"],
                    "th_width": verdict["th_width"],
                    "worst_nmse": f"{verdict['worst_nmse']:.3e}" if verdict["worst_nmse"] is not None else "",
                    "strict_non_tied_subs": "" if sel_s["strict_non_tied_substitutions"] is None else str(sel_s["strict_non_tied_substitutions"]),
                    "strict_min_tie_recall": f"{sel_s['strict_min_tie_aware_recall']:.6f}" if sel_s["strict_min_tie_aware_recall"] is not None else "",
                    "strict_max_changed_row_frac": f"{sel_s['strict_max_changed_row_fraction']:.6f}" if sel_s["strict_max_changed_row_fraction"] is not None else "",
                    "strict_max_regret": f"{sel_s['strict_max_regret']:.3e}" if sel_s["strict_max_regret"] is not None else "",
                    "mask_violations": str(sel_s["mask_violations"]),
                    "selector_parity_mismatches": str(sel_s["selector_parity_mismatches"]),
                    "baseline_ms_64k": f"{verdict['baseline_ms_64k']:.4f}" if verdict["baseline_ms_64k"] is not None else "",
                    "candidate_ms_64k": f"{verdict['candidate_ms_64k']:.4f}" if verdict["candidate_ms_64k"] is not None else "",
                    "speedup_64k": f"{verdict['speedup_64k']:.4f}" if verdict["speedup_64k"] is not None else "",
                    "speedup_active_geomean": f"{verdict['speedup_active_geomean']:.4f}" if verdict["speedup_active_geomean"] is not None else "",
                    "speedup_causal_half": f"{verdict['speedup_causal_half']:.4f}" if verdict["speedup_causal_half"] is not None else "",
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
            harness, ["--mode", "audit", "--candidate", str(cand_path), "--nh", str(nh), *reg_args, *math_args]
        )
        audits[f"nh{nh}"] = res
        if rc != 0 or not res.get("ok"):
            verdict["stages"]["stage1_static_pso"] = {"passed": False, "audits": audits, "stderr": stderr}
            verdict["error"] = f"Stage 1 audit failed (NH={nh}): {res.get('error', stderr)}"
            return finalize()

    verdict["device_registry_id"] = str(audits["nh4"].get("registry_id", ""))
    verdict["th_max_nh4"] = int(audits["nh4"]["th_max"])
    verdict["th_max_nh64"] = int(audits["nh64"]["th_max"])
    verdict["th_width"] = int(audits["nh4"]["th_width"])
    verdict["stages"]["stage1_static_pso"] = {"passed": True, "audits": audits}
    verdict["stage_reached"] = 1

    worst_nmse = 0.0
    total_mask_violations = 0
    total_parity_mismatches = 0

    def run_verify_suite(
        stage_key: str,
        stage_num: int,
        cases: list[dict[str, Any]],
        *,
        debug_layer: bool,
        include_baseline: bool,
        require_zero_non_tied: bool,
        collect_strict_summary: bool = False,
        continue_all_on_fail: bool = False,
    ) -> bool:
        nonlocal worst_nmse, total_mask_violations, total_parity_mismatches
        results = []
        stage_errs: list[str] = []
        strict_nt_sum = 0
        strict_base_nt_sum = 0
        strict_min_recall = 1.0
        strict_max_changed = 0.0
        strict_max_regret = 0.0

        for c in cases:
            cmd_args = [
                "--mode", "verify",
                "--candidate", str(cand_path),
                "--nh", str(c["nh"]),
                "--nkv", str(c["nkv"]),
                "--nbatch", str(c["nbatch"]),
                "--nstream", str(c.get("nstream", 1)),
                "--mask-ne3", str(c.get("mask_ne3", 1)),
                "--pad-bytes", str(c.get("pad", 0)),
                "--pattern", str(c["pattern"]),
                "--seed", str(c.get("seed", 1)),
                "--top-k", str(c.get("top_k", 2048)),
                "--max-nmse", str(max_nmse),
                *reg_args,
                *math_args,
            ]
            if include_baseline:
                cmd_args.extend(["--baseline", str(BASELINE_MSL)])

            rc, res, stderr = _run_harness(harness, cmd_args, debug_layer=debug_layer, timeout=240.0)
            mtl_warn_lines = []
            if debug_layer and stderr:
                for line in stderr.splitlines():
                    s_line = line.strip()
                    if not s_line:
                        continue
                    if s_line.endswith("Metal API Validation Enabled") or s_line.endswith("Metal GPU Validation Enabled"):
                        continue
                    mtl_warn_lines.append(s_line)
            mtl_warn = bool(mtl_warn_lines)

            if "nmse" in res and isinstance(res["nmse"], (int, float)):
                worst_nmse = max(worst_nmse, float(res["nmse"]))

            sel = res.get("cand_vs_oracle")
            if isinstance(sel, dict):
                total_mask_violations += (
                    int(sel.get("duplicates", 0))
                    + int(sel.get("invalid_ids", 0))
                    + int(sel.get("masked_leaks", 0))
                    + int(sel.get("forbidden_mask_leaks", 0))
                    + int(sel.get("mask_mismatch", 0))
                )
                if collect_strict_summary:
                    strict_nt_sum += int(sel.get("non_tied_substitutions", 0))
                    strict_min_recall = min(strict_min_recall, float(sel.get("min_tie_aware_recall", 1.0)))
                    strict_max_changed = max(strict_max_changed, float(sel.get("changed_row_fraction", 0.0)))
                    strict_max_regret = max(strict_max_regret, float(sel.get("max_regret", 0.0)))
            base_sel = res.get("base_vs_oracle")
            if collect_strict_summary and isinstance(base_sel, dict):
                strict_base_nt_sum += int(base_sel.get("non_tied_substitutions", 0))
            parity = res.get("selector_parity")
            if isinstance(parity, dict):
                total_parity_mismatches += (
                    int(parity.get("cand_metal_vs_cpu_mismatch", 0))
                    + int(parity.get("ref32_metal_vs_cpu_mismatch", 0))
                )

            sel_errs = _check_selection_invariants(res, require_zero_non_tied=require_zero_non_tied)
            case_ok = (rc == 0 and bool(res.get("ok")) and not mtl_warn and not sel_errs)
            entry = {"case": c["name"], "case_passed": case_ok, **res}
            if mtl_warn_lines:
                entry["stderr"] = "\n".join(mtl_warn_lines)[:400]
            if sel_errs:
                entry["selection_errors"] = sel_errs
            results.append(entry)

            if not case_ok:
                if mtl_warn:
                    reason = f"MTL_DEBUG_LAYER warning: {' | '.join(mtl_warn_lines)[:200]}"
                elif sel_errs:
                    reason = "selection gate failed: " + "; ".join(sel_errs)
                else:
                    reason = f"nmse={res.get('nmse')} inf_mismatch={res.get('inf_mismatch')} nan={res.get('nan_count')} oob={res.get('oob_corrupt')} err={res.get('error')}"
                stage_errs.append(f"{c['name']}: {reason}")
                if not continue_all_on_fail:
                    break

        verdict["worst_nmse"] = worst_nmse
        verdict["selection_summary"]["mask_violations"] = total_mask_violations
        verdict["selection_summary"]["selector_parity_mismatches"] = total_parity_mismatches
        if collect_strict_summary:
            verdict["selection_summary"]["strict_non_tied_substitutions"] = strict_nt_sum
            verdict["selection_summary"]["strict_min_tie_aware_recall"] = strict_min_recall
            verdict["selection_summary"]["strict_max_changed_row_fraction"] = strict_max_changed
            verdict["selection_summary"]["strict_max_regret"] = strict_max_regret
            verdict["selection_summary"]["base_vs_oracle_strict_non_tied_substitutions"] = strict_base_nt_sum

        if stage_errs:
            verdict["stages"][stage_key] = {"passed": False, "cases": results}
            verdict["error"] = f"{stage_key} failed: " + " | ".join(stage_errs[:3])
            return False

        verdict["stages"][stage_key] = {"passed": True, "cases": results}
        verdict["stage_reached"] = stage_num
        return True

    # Stage 2: Smoke + MTL_DEBUG_LAYER=1
    if not run_verify_suite("stage2_smoke_debug", 2, SMOKE_CASES, debug_layer=True, include_baseline=False, require_zero_non_tied=False):
        return finalize()

    # Stage 3: Stress & Selection Edge Cases
    if not run_verify_suite("stage3_stress", 3, STRESS_CASES, debug_layer=False, include_baseline=True, require_zero_non_tied=False):
        return finalize()

    # Stage 4: Mandatory Deterministic Strict Selection Fixtures (run all 5 to capture full diagnostic evidence even on failure!)
    if not run_verify_suite(
        "stage4_selection_fixtures",
        4,
        STRICT_SELECTION_FIXTURES,
        debug_layer=False,
        include_baseline=True,
        require_zero_non_tied=True,
        collect_strict_summary=True,
        continue_all_on_fail=True,
    ):
        return finalize()

    # Stage 5: Holdout + Fresh-Seed Perturbed Replay + Optional External Private Fixtures
    fresh_seed_a = secrets.randbits(63) or 1
    fresh_seed_b = (fresh_seed_a ^ 0x5A5A5A5A5A5A5A5A) or 2
    stage5_public = [
        *HOLDOUT_CASES,
        {"name": "perturbed_replay_a", "nh": 4, "nkv": 317, "nbatch": 71, "nstream": 1, "mask_ne3": 1, "pad": 16, "pattern": "normal", "seed": fresh_seed_a, "top_k": 128},
        {"name": "perturbed_replay_b", "nh": 8, "nkv": 263, "nbatch": 83, "nstream": 2, "mask_ne3": 1, "pad": 0, "pattern": "normal", "seed": fresh_seed_b, "top_k": 128},
    ]
    if not run_verify_suite(
        "stage5_holdout_perturbed",
        4 if private_fixtures_dir is not None else 5,
        stage5_public,
        debug_layer=False,
        include_baseline=True,
        require_zero_non_tied=False,
    ):
        return finalize()

    if private_fixtures_dir is not None:
        priv_cases = _load_private_cases(private_fixtures_dir)
        verdict["private_summary"]["case_count"] = len(priv_cases)
        priv_ok = run_verify_suite(
            "stage5_private_fixtures",
            5,
            priv_cases,
            debug_layer=False,
            include_baseline=True,
            require_zero_non_tied=True,
        )
        verdict["private_summary"]["passed"] = priv_ok
        if not priv_ok:
            # Redact raw private error detail in top-level error string (details remain in private verdict stage).
            verdict["error"] = "stage5_private_fixtures failed (private details withheld from proposer feedback)"
            return finalize()

    if skip_bench:
        verdict["status"] = "pass"
        verdict["timing_state"] = "untimed_pass"
        verdict["speedup_geomean"] = None
        return finalize()

    # Stage 6: A-B-A Hardware Timing (never reached by failed candidates)
    bench_results = []
    all_speedups: list[float] = []
    active_speedups: list[float] = []
    max_drift = 0.0
    max_allowed_drift_pct = float(FROZEN_CRITERIA_V2["max_aba_drift_pct"])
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
            *math_args,
        ]
        rc, res, stderr = _run_harness(harness, cmd_args, debug_layer=False, timeout=240.0)
        if rc == 0 and res.get("ok") and float(res.get("drift_pct", 0.0)) > max_allowed_drift_pct:
            rc, res, stderr = _run_harness(harness, cmd_args, debug_layer=False, timeout=240.0)
        entry = {"shape": s["name"], "active_suffix_shape": bool(s["active"]), **res}
        bench_results.append(entry)
        if rc != 0 or not res.get("ok") or not res.get("bench_verify_ok", False):
            verdict["stages"]["stage6_bench_aba"] = {"passed": False, "shapes": bench_results, "stderr": stderr}
            verdict["error"] = f"Stage 6 bench failed on {s['name']}: {res.get('error', res)}"
            return finalize()
        drift = float(res["drift_pct"])
        if drift > max_allowed_drift_pct:
            verdict["stages"]["stage6_bench_aba"] = {"passed": False, "shapes": bench_results, "stderr": stderr}
            verdict["error"] = f"Stage 6 noisy A-B-A timing on {s['name']}: drift={drift:.2f}% > {max_allowed_drift_pct:.1f}%"
            return finalize()
        if "bench_nmse" in res and isinstance(res["bench_nmse"], (int, float)):
            worst_nmse = max(worst_nmse, float(res["bench_nmse"]))
            verdict["worst_nmse"] = worst_nmse
        sp = float(res["speedup"])
        all_speedups.append(sp)
        if s["active"]:
            active_speedups.append(sp)
        max_drift = max(max_drift, drift)
        if s["name"] == "nemo_64k_pp512_active":
            verdict["baseline_ms_64k"] = float(res["base_ms"])
            verdict["candidate_ms_64k"] = float(res["b_ms"])
            verdict["speedup_64k"] = sp
        elif s["name"] == "nemo_64k_pp512_causal":
            verdict["speedup_causal_half"] = sp

    verdict["speedup_active_geomean"] = math.exp(sum(math.log(max(x, 1e-9)) for x in active_speedups) / len(active_speedups))
    verdict["speedup_geomean"] = math.exp(sum(math.log(max(x, 1e-9)) for x in all_speedups) / len(all_speedups))
    verdict["max_a_drift_pct"] = max_drift
    verdict["stages"]["stage6_bench_aba"] = {"passed": True, "shapes": bench_results}
    verdict["stage_reached"] = 6
    verdict["status"] = "pass"
    verdict["timing_state"] = "timed_pass"
    return finalize()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="judge.py",
        description="Frozen v2 selection-aware Metal micro-judge for NemoChonk LIGHTNING_INDEXER.",
    )
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--submission-id", default=None)
    p.add_argument("--ledger", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--registry-id", default=None)
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--max-nmse", type=float, default=1e-6)
    p.add_argument("--power-log", type=Path, default=None)
    p.add_argument("--private-fixtures-dir", type=Path, default=None)
    p.add_argument("--math-safe", action="store_true")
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
        private_fixtures_dir=args.private_fixtures_dir,
        math_safe=args.math_safe,
        notes=args.notes,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sel = verdict["selection_summary"]
    if verdict["status"] == "pass":
        print(
            f"[judge_v2] PASS ({verdict['timing_state']}) sub={sub_id} stage={verdict['stage_reached']}/6 "
            f"th_max=({verdict['th_max_nh4']},{verdict['th_max_nh64']}) "
            f"worst_nmse={verdict['worst_nmse']:.2e} "
            f"strict_non_tied_subs={sel['strict_non_tied_substitutions']} "
            f"64k_active={verdict['baseline_ms_64k'] or 0:.3f}->{verdict['candidate_ms_64k'] or 0:.3f}ms "
            f"({verdict['speedup_64k'] or 0:.3f}x) active_gm={verdict['speedup_active_geomean'] or 0:.3f}x"
        )
        return 0
    print(
        f"[judge_v2] FAIL sub={sub_id} stage={verdict['stage_reached']}/6 "
        f"strict_non_tied_subs={sel['strict_non_tied_substitutions']} err={verdict['error']}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
