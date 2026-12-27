#!/usr/bin/env python3
"""Standalone falsifiable pilot runner for wave64 sparse-index-list prefill FA.

Executes all GPU stages strictly sequentially via tools/bellows-gpu-run on headless
Vega II die 3 (MTL3, 0x0000000100000c41), verifying:
  - PSO th_max / th_width==64 / static LDS audit
  - Adversarial leak, OOB, NaN-poison, tail-shape, and immutability suite under MTL_DEBUG_LAYER=1
  - Captured NemoChonk main_d65024 (64K) and val_d16384 (16K) layers 3, 17, 27, 36
    at n_batch=512 and n_batch=64 (4 Q heads/die TP4 + 16 Q heads 1-die check)
  - Causal-leak mutation check proving the adversarial suite kills a broken causal guard
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PILOT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "fa_sparse_prefill_pilot"
CAPTURE_ROOT = REPO_ROOT / "runs" / "kda_20261226" / "kda2_capture"
GPU_RUN = REPO_ROOT / "tools" / "bellows-gpu-run"
SHADER_PATH = PILOT_DIR / "fa_prefill_sparse_w64.metal"
HEADER_PATH = PILOT_DIR / "fa_prefill_sparse_kargs.h"
HARNESS_SRC = PILOT_DIR / "pilot_harness.mm"

GATE_MAX_REL_L2 = 2.0e-3
GATE_MAX_MS_PER_LAYER = 12.0
GATE_MAX_ABA_DRIFT_PCT = 3.0
GATE_MAX_POWER_W = 1120.0
GATE_MAX_TEMP_C = 82.0
GATE_MAX_CAP_STOCK_DIE0_REL_L2 = 1.0e-6
GATE_MAX_CAP_STOCK_ALL_REL_L2 = 1.0e-3
EXPECTED_REGISTRY_ID = "0x0000000100000c41"
REQUIRED_LAYERS = (3, 17, 27, 36)


def build_harness(out_bin: pathlib.Path) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang++",
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-fobjc-arc",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        f"-I{REPO_ROOT / 'bellows-llama' / 'ggml' / 'src' / 'ggml-metal'}",
        f"-I{PILOT_DIR}",
        str(HARNESS_SRC),
        "-o",
        str(out_bin),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed compiling pilot_harness:\n{proc.stderr}")


def metal_debug_banner_seen(stderr_text: str) -> bool:
    """Return True if Metal API Validation banner actually appeared in stderr."""
    return any("Metal API Validation Enabled" in line for line in stderr_text.splitlines())


def check_metal_debug_stderr(stderr_text: str) -> List[str]:
    """Return any Metal API validation warning/error lines (excluding the enabled banner)."""
    bad: List[str] = []
    for raw in stderr_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "Metal API Validation Enabled" in line:
            continue
        if line.startswith("[bellows-gpu-run]"):
            continue
        low = line.lower()
        if any(tok in low for tok in ("validation", "mtl", "error", "warning", "assert", "fatal", "fault")):
            bad.append(line)
    return bad


def run_gpu_step(
    tag: str,
    harness_args: List[str],
    out_dir: pathlib.Path,
    *,
    debug_layer: bool = False,
    cool_to: Optional[float] = None,
    expect_rc: Optional[int] = 0,
) -> Tuple[int, Dict[str, Any], str, Dict[str, Any]]:
    power_log = out_dir / f"{tag}_power.jsonl"
    gpu_summary = out_dir / f"{tag}_gpu_summary.json"
    out_json = out_dir / f"{tag}.json"
    err_log = out_dir / f"{tag}.stderr.log"

    cmd: List[str] = [
        str(GPU_RUN),
        "run",
        "--profile",
        "metal",
        "--dies",
        "3",
        "--power-log",
        str(power_log),
        "--summary-json",
        str(gpu_summary),
    ]
    if cool_to is not None:
        cmd.extend(["--cool-to", str(cool_to)])
    cmd.append("--")
    if debug_layer:
        cmd.extend(["env", "MTL_DEBUG_LAYER=1"])
    cmd.extend(harness_args)

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    out_json.write_text(proc.stdout, encoding="utf-8")
    err_log.write_text(proc.stderr, encoding="utf-8")

    parsed: Dict[str, Any] = {}
    stdout_str = proc.stdout.strip()
    if stdout_str:
        # Handle any leading non-JSON lines if present
        json_start = stdout_str.find("{")
        if json_start >= 0:
            parsed = json.loads(stdout_str[json_start:])

    telemetry: Dict[str, Any] = {}
    if gpu_summary.exists():
        raw_tel = json.loads(gpu_summary.read_text(encoding="utf-8"))
        telemetry = {
            "tag": tag,
            "status": raw_tel.get("status"),
            "exit_code": raw_tel.get("exit_code"),
            "child_exit_code": raw_tel.get("child_exit_code"),
            "guard_failure": raw_tel.get("guard_failure"),
            "released_ok": raw_tel.get("released_ok"),
            "peak_power_w": raw_tel.get("peak_power_w"),
            "peak_temp_c": raw_tel.get("peak_temp_c"),
            "selected_dies": raw_tel.get("selected_dies"),
            "selected_registry_ids": raw_tel.get("selected_registry_ids"),
            "wall_secs": raw_tel.get("wall_secs"),
        }

    # Never silently continue past a hardware guard abort or unreleased GPU, even when expect_rc is None.
    if telemetry.get("guard_failure") or telemetry.get("status") == "guard_abort" or telemetry.get("released_ok") is False:
        raise RuntimeError(
            f"Step {tag} tripped hardware safety guard: {telemetry}\nstderr:\n{proc.stderr[:800]}"
        )

    if expect_rc is not None and proc.returncode != expect_rc:
        raise RuntimeError(
            f"Step {tag} returned rc={proc.returncode} (expected {expect_rc}).\n"
            f"stderr:\n{proc.stderr[:800]}\nstdout:\n{proc.stdout[:800]}"
        )
    return proc.returncode, parsed, proc.stderr, telemetry


def make_causal_leak_mutant(src_shader: pathlib.Path, dst_shader: pathlib.Path) -> None:
    text = src_shader.read_text(encoding="utf-8")
    target = "if (i11 <= causal_lim) {"
    count = text.count(target)
    if count != 4:
        raise RuntimeError(f"Expected 4 causal guards `{target}` in {src_shader}, found {count}")
    mutated = text.replace(target, "if (true) { // MUTANT: broken causal guard")
    dst_shader.write_text(mutated, encoding="utf-8")


def make_base_mask_leak_mutant(src_shader: pathlib.Path, dst_shader: pathlib.Path) -> None:
    text = src_shader.read_text(encoding="utf-8")
    t_shared_load = "if (isfinite(mv) && mv > -1e30f) {"
    t_per_head = "ok_my = isfinite(mv_my) && (mv_my > -1e30f);"
    t_shared_use = "ok_my = ok_my && isfinite(mv_my) && (mv_my > -1e30f);"
    if text.count(t_shared_load) != 4 or text.count(t_per_head) != 2 or text.count(t_shared_use) != 2:
        raise RuntimeError(
            f"Unexpected base-mask guard counts in {src_shader}: "
            f"shared_load={text.count(t_shared_load)}, per_head={text.count(t_per_head)}, shared_use={text.count(t_shared_use)}"
        )
    mutated = text.replace(t_shared_load, "if (true) { // MUTANT: broken shared base-mask guard")
    mutated = mutated.replace(t_per_head, "mv_my = isfinite(mv_my) ? mv_my : 0.0f; ok_my = true; // MUTANT: broken per-head mask guard")
    mutated = mutated.replace(t_shared_use, "mv_my = isfinite(mv_my) ? mv_my : 0.0f; // MUTANT: broken shared mask guard")
    dst_shader.write_text(mutated, encoding="utf-8")


def evaluate_pilot_gates(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate Section 6 falsifiable pilot gates over collected results."""
    errors: List[str] = []

    audit = summary.get("audit", {})
    if not audit.get("ok"):
        errors.append("Stage 1 PSO audit failed")
    if audit.get("registry_id") and audit.get("registry_id") != EXPECTED_REGISTRY_ID:
        errors.append(f"Stage 1 audit ran on unexpected registry_id={audit.get('registry_id')}")

    adv = summary.get("adversarial_debug", {})
    if not adv.get("ok") or adv.get("failed_checks", 1) != 0 or int(adv.get("total_checks", 0)) <= 0:
        errors.append(
            f"Stage 2 adversarial suite failed (total={adv.get('total_checks')}, failed={adv.get('failed_checks')})"
        )
    if not adv.get("metal_debug_active"):
        errors.append("Stage 2 MTL_DEBUG_LAYER banner was NOT observed in stderr")
    if adv.get("metal_debug_warnings"):
        errors.append(f"Stage 2 MTL_DEBUG_LAYER warnings: {adv['metal_debug_warnings']}")

    for dbg_key in ("replay_debug_b512", "replay_debug_b64"):
        dbg = summary.get(dbg_key, {})
        if not dbg.get("ok"):
            errors.append(f"Stage 3 {dbg_key} failed")
        if not dbg.get("metal_debug_active"):
            errors.append(f"Stage 3 {dbg_key} MTL_DEBUG_LAYER banner was NOT observed in stderr")
        if dbg.get("metal_debug_warnings"):
            errors.append(f"Stage 3 {dbg_key} MTL_DEBUG_LAYER warnings: {dbg['metal_debug_warnings']}")

    mut = summary.get("mutant_causal_leak", {})
    if not mut.get("killed") or int(mut.get("adv_causal_poison_failures", 0)) <= 0:
        errors.append("Stage 6a causal-leak mutant was NOT killed")
    elif (
        "adv_causal_poison_total" in mut
        and int(mut["adv_causal_poison_failures"]) < int(mut["adv_causal_poison_total"])
    ):
        errors.append(
            f"Stage 6a causal-leak mutant only killed {mut['adv_causal_poison_failures']}/{mut['adv_causal_poison_total']} checks"
        )

    mut_bm = summary.get("mutant_base_mask_leak", {})
    if not mut_bm.get("killed") or int(mut_bm.get("mask_poison_failures", 0)) <= 0:
        errors.append("Stage 6b base-mask leak mutant was NOT killed")
    elif (
        "mask_poison_total" in mut_bm
        and int(mut_bm["mask_poison_failures"]) < int(mut_bm["mask_poison_total"])
    ):
        errors.append(
            f"Stage 6b base-mask leak mutant only killed {mut_bm['mask_poison_failures']}/{mut_bm['mask_poison_total']} checks"
        )

    # Validate hardware safety telemetry across every GPU step
    gpu_steps = summary.get("gpu_telemetry", [])
    if not gpu_steps:
        errors.append("Missing gpu_telemetry records from bellows-gpu-run")
    max_power_all = 0.0
    max_temp_all = 0.0
    for tel in gpu_steps:
        tag = tel.get("tag", "<unknown>")
        status = tel.get("status")
        if status not in ("ok", "child_failed") or tel.get("guard_failure") is not None:
            errors.append(f"GPU step {tag} unsafe status={status} guard_failure={tel.get('guard_failure')}")
        if tel.get("released_ok") is not True:
            errors.append(f"GPU step {tag} released_ok={tel.get('released_ok')}")
        pw = tel.get("peak_power_w")
        tp = tel.get("peak_temp_c")
        if pw is None or float(pw) >= GATE_MAX_POWER_W:
            errors.append(f"GPU step {tag} peak_power_w={pw} >= {GATE_MAX_POWER_W}")
        else:
            max_power_all = max(max_power_all, float(pw))
        if tp is None or float(tp) >= GATE_MAX_TEMP_C:
            errors.append(f"GPU step {tag} peak_temp_c={tp} >= {GATE_MAX_TEMP_C}")
        else:
            max_temp_all = max(max_temp_all, float(tp))
        if tel.get("selected_dies") != [3] or tel.get("selected_registry_ids") != [EXPECTED_REGISTRY_ID]:
            errors.append(
                f"GPU step {tag} ran on unexpected die dies={tel.get('selected_dies')} reg={tel.get('selected_registry_ids')}"
            )

    # Select best candidate across main_d65024 layers for (n_batch=512, n_head=4) and (n_batch=64, n_head=4)
    replays = summary.get("replays", {})
    for tag, rep in replays.items():
        if not rep.get("ok"):
            errors.append(f"Replay {tag} reported ok=false")
        if rep.get("registry_id") and rep.get("registry_id") != EXPECTED_REGISTRY_ID:
            errors.append(f"Replay {tag} ran on unexpected registry_id={rep.get('registry_id')}")
        if rep.get("causal_mask_valid") is False:
            errors.append(f"Replay {tag} reported causal_mask_valid=false")
        cap = rep.get("captured_attn_out", {})
        if cap.get("present") and rep.get("stock_pf_w64", {}).get("mean_ms", 0.0) > 0.0:
            n_head_q = int(rep.get("n_head_q", 4))
            all_tol = GATE_MAX_CAP_STOCK_DIE0_REL_L2 if n_head_q <= 4 else GATE_MAX_CAP_STOCK_ALL_REL_L2
            die0_rel = float(cap.get("vs_stock_pf_die0_rel_l2", cap.get("vs_stock_pf_rel_l2", 1.0)))
            all_rel = float(cap.get("vs_stock_pf_rel_l2", 1.0))
            if int(cap.get("nan_inf", 0)) != 0 or die0_rel > GATE_MAX_CAP_STOCK_DIE0_REL_L2 or all_rel > all_tol:
                errors.append(
                    f"Replay {tag} captured attn_out.bin mismatch vs stock_pf_w64: "
                    f"die0_rel_l2={die0_rel}, all_rel_l2={all_rel}, nan_inf={cap.get('nan_inf')}"
                )
        drift = rep.get("stock_pf_w64", {}).get("aba_drift_pct", 0.0)
        if drift > GATE_MAX_ABA_DRIFT_PCT:
            errors.append(f"Replay {tag} A-B-A drift {drift:.2f}% > {GATE_MAX_ABA_DRIFT_PCT}%")

    req_b512_keys = [f"main_d65024_L{layer}_b512_h4" for layer in REQUIRED_LAYERS]
    req_b64_keys = [f"main_d65024_L{layer}_b64_h4" for layer in REQUIRED_LAYERS]
    missing_512 = [k for k in req_b512_keys if k not in replays]
    missing_64 = [k for k in req_b64_keys if k not in replays]
    if missing_512:
        errors.append(f"Missing required main_d65024 b512_h4 layers: {missing_512}")
    if missing_64:
        errors.append(f"Missing required main_d65024 b64_h4 layers: {missing_64}")

    main_b512 = [replays[k] for k in req_b512_keys if k in replays]
    main_b64 = [replays[k] for k in req_b64_keys if k in replays]
    val_b512 = [replays[k] for k in (f"val_d16384_L{l}_b512_h4" for l in REQUIRED_LAYERS) if k in replays]
    val_b64 = [replays[k] for k in (f"val_d16384_L{l}_b64_h4" for l in REQUIRED_LAYERS) if k in replays]
    main_b512_h16 = [v for k, v in replays.items() if k.startswith("main_d65024_L") and k.endswith("_b512_h16")]
    main_b64_h16 = [v for k, v in replays.items() if k.startswith("main_d65024_L") and k.endswith("_b64_h16")]

    best_by_mode: Dict[str, Dict[str, Any]] = {}
    groups = [
        ("main_b512_h4", main_b512, True),
        ("main_b64_h4", main_b64, True),
        ("val_b512_h4", val_b512, False),
        ("val_b64_h4", val_b64, False),
        ("main_b512_h16", main_b512_h16, False),
        ("main_b64_h16", main_b64_h16, False),
    ]
    for split_label, group, required in groups:
        if not group:
            continue
        # Aggregate per (name, mask_mode, nwg), requiring full layer coverage
        agg: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        for rep in group:
            for c in rep.get("candidates", []):
                key = (c["name"], c["mask_mode"], int(c["nwg"]))
                e = agg.setdefault(
                    key,
                    {
                        "name": c["name"],
                        "mask_mode": c["mask_mode"],
                        "nwg": int(c["nwg"]),
                        "th_max": int(c["th_max"]),
                        "ms_list": [],
                        "stock_ms_list": [],
                        "max_rel_l2": 0.0,
                        "max_worst_row_rel_l2": 0.0,
                        "nan_inf": 0,
                    },
                )
                e["ms_list"].append(float(c["ms"]))
                e["stock_ms_list"].append(float(rep["stock_pf_w64"]["mean_ms"]))
                e["max_rel_l2"] = max(e["max_rel_l2"], float(c["rel_l2"]))
                e["max_worst_row_rel_l2"] = max(e["max_worst_row_rel_l2"], float(c["worst_row_rel_l2"]))
                e["nan_inf"] += int(c["nan_inf"])

        passing = []
        for e in agg.values():
            if len(e["ms_list"]) != len(group):
                continue
            mean_ms = sum(e["ms_list"]) / len(e["ms_list"])
            max_ms = max(e["ms_list"])
            mean_stock = sum(e["stock_ms_list"]) / len(e["stock_ms_list"])
            e["mean_ms"] = mean_ms
            e["max_ms"] = max_ms
            e["mean_stock_ms"] = mean_stock
            e["mean_speedup"] = mean_stock / mean_ms if mean_ms > 0 else 0.0
            e["passes_accuracy"] = (e["nan_inf"] == 0) and (e["max_rel_l2"] <= GATE_MAX_REL_L2)
            e["passes_speed"] = max_ms <= GATE_MAX_MS_PER_LAYER
            if e["passes_accuracy"] and (e["passes_speed"] or not required):
                passing.append(e)

        if required and not passing:
            errors.append(f"No candidate passed both accuracy (<= {GATE_MAX_REL_L2}) and speed (<= {GATE_MAX_MS_PER_LAYER} ms) on {split_label}")
        elif passing:
            passing.sort(key=lambda x: x["mean_ms"])
            best_f32_causal = next((x for x in passing if "_f32" in x["name"] and x["mask_mode"] == "causal_only"), None)
            best_f32_mask = next((x for x in passing if "_f32" in x["name"] and x["mask_mode"] == "base_mask"), None)
            if required and best_f32_causal is None:
                errors.append(f"No strict-FP32 causal_only candidate passed on {split_label}")
            if required and best_f32_mask is None:
                errors.append(f"No strict-FP32 base_mask candidate passed on {split_label}")
            best_by_mode[split_label] = {
                "fastest_overall": passing[0],
                "fastest_f32_causal": best_f32_causal,
                "fastest_f32_base_mask": best_f32_mask,
                "passing_count": len(passing),
            }

    return {
        "pilot_passed": len(errors) == 0,
        "gate_max_rel_l2": GATE_MAX_REL_L2,
        "gate_max_ms_per_layer": GATE_MAX_MS_PER_LAYER,
        "gate_max_aba_drift_pct": GATE_MAX_ABA_DRIFT_PCT,
        "gate_max_power_w": GATE_MAX_POWER_W,
        "gate_max_temp_c": GATE_MAX_TEMP_C,
        "observed_max_power_w": max_power_all,
        "observed_max_temp_c": max_temp_all,
        "gpu_step_count": len(gpu_steps),
        "errors": errors,
        "best_by_split": best_by_mode,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run standalone FA sparse-index-list prefill pilot")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cool-to", type=float, default=62.0)
    ap.add_argument("--skip-val", action="store_true", help="Skip val_d16384 secondary split")
    args = ap.parse_args()

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    harness_bin = out_dir / "pilot_harness"

    print("[pilot] Building standalone Metal harness...", flush=True)
    build_harness(harness_bin)

    summary: Dict[str, Any] = {
        "shader": str(SHADER_PATH.relative_to(REPO_ROOT)),
        "header": str(HEADER_PATH.relative_to(REPO_ROOT)),
        "reps": args.reps,
        "warmup": args.warmup,
        "gpu_telemetry": [],
        "replays": {},
    }

    # Stage 1: Full PSO audit
    print("[pilot] Stage 1: PSO audit (th_max, th_width==64, static LDS)...", flush=True)
    _, audit_data, _, tel = run_gpu_step(
        "stage1_audit",
        [str(harness_bin), "--mode", "audit"],
        out_dir,
        cool_to=args.cool_to,
    )
    summary["gpu_telemetry"].append(tel)
    summary["audit"] = audit_data

    # Stage 2: Adversarial suite under MTL_DEBUG_LAYER=1
    print("[pilot] Stage 2: Adversarial & leak suite under MTL_DEBUG_LAYER=1...", flush=True)
    _, adv_data, adv_err, tel = run_gpu_step(
        "stage2_adversarial_debug",
        [str(harness_bin), "--mode", "adversarial"],
        out_dir,
        debug_layer=True,
    )
    summary["gpu_telemetry"].append(tel)
    adv_data["metal_debug_active"] = metal_debug_banner_seen(adv_err)
    adv_data["metal_debug_warnings"] = check_metal_debug_stderr(adv_err)
    summary["adversarial_debug"] = adv_data

    # Stage 3: Real 64K capture under MTL_DEBUG_LAYER=1 (--skip-timing)
    l3_main = str(CAPTURE_ROOT / "main_d65024" / "layer_3")
    print("[pilot] Stage 3a: Captured main_d65024 L3 b512 under MTL_DEBUG_LAYER=1...", flush=True)
    _, dbg512, dbg512_err, tel = run_gpu_step(
        "stage3_replay_debug_b512",
        [
            str(harness_bin), "--mode", "replay",
            "--replay-dir", l3_main,
            "--n-kv", "65536", "--full-batch", "512", "--n-batch", "512",
            "--q-offset", "0", "--n-head", "4", "--top-k", "2048",
            "--skip-timing", "--skip-stock",
        ],
        out_dir,
        debug_layer=True,
    )
    summary["gpu_telemetry"].append(tel)
    dbg512["metal_debug_active"] = metal_debug_banner_seen(dbg512_err)
    dbg512["metal_debug_warnings"] = check_metal_debug_stderr(dbg512_err)
    summary["replay_debug_b512"] = dbg512

    print("[pilot] Stage 3b: Captured main_d65024 L3 b64 (nwg=1,4,8) under MTL_DEBUG_LAYER=1...", flush=True)
    _, dbg64, dbg64_err, tel = run_gpu_step(
        "stage3_replay_debug_b64",
        [
            str(harness_bin), "--mode", "replay",
            "--replay-dir", l3_main,
            "--n-kv", "65536", "--full-batch", "512", "--n-batch", "64",
            "--q-offset", "448", "--n-head", "4", "--top-k", "2048",
            "--skip-timing", "--skip-stock",
        ],
        out_dir,
        debug_layer=True,
    )
    summary["gpu_telemetry"].append(tel)
    dbg64["metal_debug_active"] = metal_debug_banner_seen(dbg64_err)
    dbg64["metal_debug_warnings"] = check_metal_debug_stderr(dbg64_err)
    summary["replay_debug_b64"] = dbg64

    # Stage 4: Main 64K A-B-A benchmark across layers 3, 17, 27, 36 (pp512 + pp64, plus 1-die 16h on L3)
    jobs: List[Tuple[str, str, int, int, int, int]] = []
    for layer in (3, 17, 27, 36):
        ldir = str(CAPTURE_ROOT / "main_d65024" / f"layer_{layer}")
        jobs.append((f"main_d65024_L{layer}_b512_h4", ldir, 65536, 512, 0, 4))
        jobs.append((f"main_d65024_L{layer}_b64_h4", ldir, 65536, 64, 448, 4))
    # 1-die 16-head check on L3
    jobs.append(("main_d65024_L3_b512_h16", l3_main, 65536, 512, 0, 16))
    jobs.append(("main_d65024_L3_b64_h16", l3_main, 65536, 64, 448, 16))

    if not args.skip_val:
        for layer in (3, 17, 27, 36):
            ldir = str(CAPTURE_ROOT / "val_d16384" / f"layer_{layer}")
            jobs.append((f"val_d16384_L{layer}_b512_h4", ldir, 16896, 512, 0, 4))
            jobs.append((f"val_d16384_L{layer}_b64_h4", ldir, 16896, 64, 448, 4))

    for tag, ldir, nkv, nb, qoff, nh in jobs:
        heavy_1die = (nh >= 16 and nb >= 512)
        job_reps = min(args.reps, 3) if heavy_1die else args.reps
        job_warmup = min(args.warmup, 2) if heavy_1die else args.warmup
        job_cool = min(args.cool_to, 61.0) if heavy_1die else args.cool_to
        print(
            f"[pilot] Stage 4/5 replay: {tag} (n_kv={nkv}, n_batch={nb}, n_head={nh}, reps={job_reps}, cool_to={job_cool})...",
            flush=True,
        )
        _, rep_data, _, tel = run_gpu_step(
            f"replay_{tag}",
            [
                str(harness_bin), "--mode", "replay",
                "--replay-dir", ldir,
                "--n-kv", str(nkv), "--full-batch", "512",
                "--n-batch", str(nb), "--q-offset", str(qoff),
                "--n-head", str(nh), "--top-k", "2048",
                "--warmup", str(job_warmup), "--reps", str(job_reps),
            ],
            out_dir,
            cool_to=job_cool,
        )
        summary["gpu_telemetry"].append(tel)
        summary["replays"][tag] = rep_data

    # Stage 6a: Causal-leak mutation check (must FAIL all adv_causal_poison checks)
    print("[pilot] Stage 6a: Causal-leak mutation check (must FAIL adv_causal_poison)...", flush=True)
    mutant_shader = out_dir / "mutated_causal_leak.metal"
    make_causal_leak_mutant(SHADER_PATH, mutant_shader)
    mut_rc, mut_data, _, tel = run_gpu_step(
        "stage6a_mutant_causal_leak",
        [str(harness_bin), "--mode", "adversarial", "--shader", str(mutant_shader)],
        out_dir,
        expect_rc=None,
    )
    summary["gpu_telemetry"].append(tel)
    causal_all = [r for r in mut_data.get("results", []) if r.get("case") == "adv_causal_poison"]
    causal_fails = [r for r in causal_all if not r.get("passed")]
    summary["mutant_causal_leak"] = {
        "rc": mut_rc,
        "killed": (mut_rc != 0) and (len(causal_all) > 0) and (len(causal_fails) == len(causal_all)),
        "adv_causal_poison_failures": len(causal_fails),
        "adv_causal_poison_total": len(causal_all),
        "total_failures": mut_data.get("failed_checks", 0),
    }

    # Stage 6b: Base-mask leak mutation check (must FAIL shared + per-head mask poison cases)
    print("[pilot] Stage 6b: Base-mask leak mutation check (must FAIL mask-poison cases)...", flush=True)
    mutant_bm_shader = out_dir / "mutated_base_mask_leak.metal"
    make_base_mask_leak_mutant(SHADER_PATH, mutant_bm_shader)
    mut_bm_rc, mut_bm_data, _, tel = run_gpu_step(
        "stage6b_mutant_base_mask_leak",
        [str(harness_bin), "--mode", "adversarial", "--shader", str(mutant_bm_shader)],
        out_dir,
        expect_rc=None,
    )
    summary["gpu_telemetry"].append(tel)
    mask_cases = {"adv_mask_poison_multislot", "adv_mask_pinf_nan_poison", "adv_per_head_mask_nan_poison"}
    mask_all = [r for r in mut_bm_data.get("results", []) if r.get("case") in mask_cases]
    mask_fails = [r for r in mask_all if not r.get("passed")]
    summary["mutant_base_mask_leak"] = {
        "rc": mut_bm_rc,
        "killed": (mut_bm_rc != 0) and (len(mask_all) > 0) and (len(mask_fails) == len(mask_all)),
        "mask_poison_failures": len(mask_fails),
        "mask_poison_total": len(mask_all),
        "total_failures": mut_bm_data.get("failed_checks", 0),
    }

    # Evaluate gates & save summary
    summary["gates"] = evaluate_pilot_gates(summary)
    summary_path = out_dir / "pilot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print concise report
    g = summary["gates"]
    print("\n=== SPARSE-INDEX-LIST PREFILL PILOT SUMMARY ===")
    print(f"Pilot passed: {g['pilot_passed']} (errors={g['errors']})")
    print(
        f"Adversarial MTL_DEBUG_LAYER=1: active={adv_data.get('metal_debug_active')}, "
        f"{adv_data.get('total_checks')} checks, {adv_data.get('failed_checks')} failed, "
        f"{len(adv_data.get('metal_debug_warnings', []))} Metal warnings"
    )
    print(
        f"Mutants killed: causal={summary['mutant_causal_leak']['killed']} "
        f"({summary['mutant_causal_leak']['adv_causal_poison_failures']}/{summary['mutant_causal_leak']['adv_causal_poison_total']}), "
        f"base_mask={summary['mutant_base_mask_leak']['killed']} "
        f"({summary['mutant_base_mask_leak']['mask_poison_failures']}/{summary['mutant_base_mask_leak']['mask_poison_total']})"
    )
    print(
        f"GPU safety ({g['gpu_step_count']} runs): max_power={g['observed_max_power_w']:.1f} W, "
        f"max_temp={g['observed_max_temp_c']:.1f} C"
    )

    for split_key, info in g.get("best_by_split", {}).items():
        print(f"\n[{split_key}] (passing variants: {info['passing_count']})")
        for label in ("fastest_overall", "fastest_f32_causal", "fastest_f32_base_mask"):
            row = info.get(label)
            if not row:
                continue
            print(
                "  %-22s: %-26s %-11s nwg=%d th=%3d | mean=%.3f ms (max=%.3f ms) vs stock=%.3f ms (%.2fx) | max_rel_l2=%.3e"
                % (
                    label,
                    row["name"],
                    row["mask_mode"],
                    row["nwg"],
                    row["th_max"],
                    row["mean_ms"],
                    row["max_ms"],
                    row["mean_stock_ms"],
                    row["mean_speedup"],
                    row["max_rel_l2"],
                )
            )
    print(f"\nFull JSON written to: {summary_path}")
    return 0 if g["pilot_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
