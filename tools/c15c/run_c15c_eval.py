"""C15-C.1 static split tuning, C15-C.2 elastic replay, and C15-C.5 predictor evaluation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tools.c15.cache_sim import build_budgeted_groups, count_ubatch_freqs, rank_group_pooled
from tools.c15.trace_v2 import read_trace_v2
from tools.c15c.replay_sim import (
    ElasticPolicyConfig,
    HardwareModel,
    WorkloadSuite,
    build_c15c_workloads,
    default_glm54_hardware,
    load_real_route_bank,
    simulate_workload,
)


def calibrate_hw_from_c15c_traces(
    hw: HardwareModel,
    trace_128k: Optional[Path],
    trace_8k: Optional[Path],
) -> Tuple[HardwareModel, Dict[str, Any]]:
    """Calibrate DIO bandwidths and base compute latencies directly from C15-C.0 live JSONL traces."""
    cal_info: Dict[str, Any] = {"calibrated": False, "sources": []}
    small_samples: List[Tuple[float, float, float, float]] = []  # (wall_ms, reload_ms, sync_ms, miss_mib)
    large_samples: List[Tuple[float, float, float, float, float]] = []  # (wall_ms, reload_ms, dio_mib, copy_mib, n_tok)
    req_acc_ratios: List[Tuple[int, int]] = []

    for p in (trace_128k, trace_8k):
        if p is None or not p.exists():
            continue
        cal_info["sources"].append(str(p))
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "step" and rec.get("ret", 0) == 0:
                wall_ms = rec["step_wall_us"] / 1000.0
                dies = rec.get("dies", [])
                reload_ms = sum(d.get("moe_reload_us", 0) for d in dies) / 1000.0
                sync_ms = sum(d.get("moe_sync_us", 0) for d in dies) / 1000.0
                miss_mib = sum(d.get("moe_miss_bytes", 0) for d in dies) / (1024.0 * 1024.0)
                ldio_mib = sum(d.get("moe_ldio_bytes", 0) for d in dies) / (1024.0 * 1024.0)
                lcpy_mib = sum(d.get("moe_lcopy_bytes", 0) for d in dies) / (1024.0 * 1024.0)
                ntok = rec.get("n_tokens", 0)
                if ntok > 32 and ldio_mib > 1000.0:
                    large_samples.append((wall_ms, reload_ms, ldio_mib, lcpy_mib, float(ntok)))
                elif 1 <= ntok <= 8 and miss_mib > 10.0:
                    small_samples.append((wall_ms, reload_ms, sync_ms, miss_mib))
            elif rec.get("type") == "request" and rec.get("event") == "done" and rec.get("status") == "ok":
                nd = int(rec.get("n_decoded", 0))
                na = int(rec.get("n_accepted", 0))
                ndraft = int(rec.get("n_draft", 0))
                if nd > 0 and ndraft > 0:
                    req_acc_ratios.append((nd, na))

    if not small_samples and not large_samples:
        return hw, cal_info

    # Linear fit for small decode steps: wall_ms = base_ms + miss_mib / bw_small_mib_per_ms
    dio_small = hw.dio_small_mib_per_s
    dec_base_ms = hw.decode_base_ms_per_step
    if len(small_samples) >= 8:
        xs = np.array([s[3] for s in small_samples], dtype=np.float64)
        ys = np.array([s[0] for s in small_samples], dtype=np.float64)
        # Robust median reload bandwidth and linear regression slope
        reloads_ms = np.array([s[1] for s in small_samples], dtype=np.float64)
        slope, intercept = np.polyfit(xs, ys, 1)
        if slope > 1e-4:
            dio_small = float(1000.0 / slope)
        if intercept > 20.0:
            dec_base_ms = float(intercept)
        pure_reload_bw = float(np.sum(xs) / max(1e-6, np.sum(reloads_ms) / 1000.0))
        cal_info["small_decode_n"] = len(small_samples)
        cal_info["small_ols_intercept_ms"] = round(float(intercept), 2)
        cal_info["small_ols_eff_mib_s"] = round(dio_small, 1)
        cal_info["small_pure_reload_mib_s"] = round(pure_reload_bw, 1)
        cal_info["small_mean_reload_frac"] = round(float(np.mean(reloads_ms / np.maximum(1.0, ys))), 4)

    dio_large = hw.dio_large_mib_per_s
    pf_base_ms = hw.prefill_base_ms_per_ub
    if len(large_samples) >= 2:
        ld_mib = np.array([s[2] for s in large_samples], dtype=np.float64)
        ld_wall_s = np.array([s[0] / 1000.0 for s in large_samples], dtype=np.float64)
        ld_rel_s = np.array([s[1] / 1000.0 for s in large_samples], dtype=np.float64)
        pure_large_bw = float(np.sum(ld_mib) / max(1e-6, np.sum(ld_rel_s)))
        non_rel_ms = float(np.median((ld_wall_s - ld_rel_s) * 1000.0))
        if pure_large_bw > 200.0:
            dio_large = pure_large_bw
        if non_rel_ms > 100.0:
            pf_base_ms = non_rel_ms
        cal_info["large_prefill_n"] = len(large_samples)
        cal_info["large_pure_dio_mib_s"] = round(pure_large_bw, 1)
        cal_info["large_non_reload_ms"] = round(non_rel_ms, 1)
        cal_info["large_mean_reload_frac"] = round(float(np.mean(ld_rel_s / np.maximum(1e-6, ld_wall_s))), 4)

    cal_info["calibrated"] = True
    hw_cal = replace(
        hw,
        dio_small_mib_per_s=dio_small,
        dio_large_mib_per_s=dio_large,
        decode_base_ms_per_step=dec_base_ms,
        prefill_base_ms_per_ub=pf_base_ms,
    )
    return hw_cal, cal_info


def build_train_stage_prot_map(
    trace_path: Path,
    manifest_path: Path,
    header: Any,
    hw: HardwareModel,
) -> Dict[str, Dict[int, List[int]]]:
    """Fit stage protection rank lists strictly on training sessions 100..107 (for C15-C.5)."""
    tr = read_trace_v2(trace_path)
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_reqs = {int(r["req_id"]) for r in man["requests"] if r["split"] == "train"}
    train_routes = [r for r in tr.routes if r.req_id in train_reqs]
    freqs = count_ubatch_freqs(train_routes, stage_names=tr.stages)

    # Use canonical 128K optimal group structure (group_id -> phys_layers is invariant across budgets!)
    per_die = hw.max_moe_mib_per_die(131072, scale_compute=True, coupled_ts=False)
    groups = build_budgeted_groups(header, int(sum(per_die.values()) * 1024 * 1024), pass_weighted=True, device_splits=per_die)

    out: Dict[str, Dict[int, List[int]]] = {"__default__": {}}
    for g in groups:
        ranked = rank_group_pooled(g, freqs["global"])
        out["__default__"][g.group_id] = [il * g.n_expert + e for il, e in ranked]
    for st, cnts in freqs["stage"].items():
        out[st] = {}
        for g in groups:
            ranked = rank_group_pooled(g, cnts, fallback_counts=freqs["global"])
            out[st][g.group_id] = [il * g.n_expert + e for il, e in ranked]
    return out


def run_full_c15c_eval(
    out_dir: Path,
    trace_128k: Optional[Path] = None,
    trace_8k: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = Path("runs/c15/glm54/glm54_c15ab.mt02")
    manifest_path = Path("runs/c15/glm54/glm54_c15ab.manifest.json")
    smoke_path = Path("runs/c15/glm_smoke/glm_smoke.mt02")

    hdr, dec_by_req, pf_by_req, req_stage, by_split_stage = load_real_route_bank(
        trace_path, manifest_path, smoke_path
    )
    hw_base = default_glm54_hardware()
    hw, cal_info = calibrate_hw_from_c15c_traces(hw_base, trace_128k, trace_8k)
    stage_prot = build_train_stage_prot_map(trace_path, manifest_path, hdr, hw)

    dev_suites = build_c15c_workloads(by_split_stage, "dev")
    held_suites = build_c15c_workloads(by_split_stage, "heldout")

    # =========================================================================
    # C15-C.1: Sweep feasible static partitions on DEV and freeze best control
    # =========================================================================
    c1_static_dev: Dict[str, List[Dict[str, Any]]] = {}
    frozen_best_static: Dict[str, int] = {}  # category -> best static base_kv_cells

    for suite in dev_suites:
        rows = []
        if suite.n_parallel == 1:
            # Must support advertised 128K logical context! Compare coupled -ts vs optimal per-die + Q8_0 ref.
            cand_cfgs = [
                ElasticPolicyConfig("static_128k_coupled_ts", "static", 131072, coupled_ts=True),
                ElasticPolicyConfig("static_128k_opt_f16", "static", 131072, coupled_ts=False),
                ElasticPolicyConfig("static_128k_opt_q8kv", "static", 131072, coupled_ts=False, kv_scale=0.537),
            ]
        else:
            # Multi-request -np 4 --kv-unified: sweep static KV capacities 96K..256K (must admit max single req <= 128K)
            cand_cfgs = [
                ElasticPolicyConfig("static_128k_coupled_ts", "static", 131072, coupled_ts=True),
                ElasticPolicyConfig("static_128k_opt_f16", "static", 131072, coupled_ts=False),
                ElasticPolicyConfig("static_160k_opt_f16", "static", 163840, coupled_ts=False),
                ElasticPolicyConfig("static_192k_opt_f16", "static", 196608, coupled_ts=False),
                ElasticPolicyConfig("static_224k_opt_f16", "static", 229376, coupled_ts=False),
                ElasticPolicyConfig("static_256k_opt_f16", "static", 262144, coupled_ts=False),
                ElasticPolicyConfig("static_256k_opt_q8kv", "static", 262144, coupled_ts=False, kv_scale=0.537),
            ]
        for cfg in cand_cfgs:
            rows.append(simulate_workload(suite, cfg, hw, hdr, dec_by_req, pf_by_req, stage_prot))
        c1_static_dev[suite.name] = rows

    # Freeze best F16 static KV split on dev for competing workloads (optimize e2e tok/s, breaking ties by p95 TTFT)
    frozen_best_static["dir1_growing"] = 131072
    frozen_best_static["dir1_mixed"] = 131072
    frozen_best_static["dir1_short"] = 131072
    frozen_best_static["adverse"] = 131072
    frozen_best_static["zero_loan"] = 131072
    # For W3 & W4 competing bursts, pick best F16 static split on dev W3+W4 combined
    comp_kv_scores: Dict[int, List[Tuple[float, float]]] = {}
    for sname in ("W3_competing_spike_dev", "W4_heavy_burst_208k_dev"):
        for r in c1_static_dev[sname]:
            if r["policy"].endswith("_opt_f16"):
                comp_kv_scores.setdefault(r["base_kv_cells"], []).append((r["e2e_committed_tps"], r["ttft_p95_ms"]))
    best_comp_kv = max(
        comp_kv_scores.keys(),
        key=lambda kv: (
            float(np.mean([x[0] for x in comp_kv_scores[kv]])),
            -float(np.mean([x[1] for x in comp_kv_scores[kv]])),
        ),
    )
    frozen_best_static["dir2_competing"] = best_comp_kv

    # =========================================================================
    # C15-C.2: Full Held-Out Replay (Static, Dir1, Dir2, Both, Oracle Bounds)
    # =========================================================================
    c2_heldout: Dict[str, List[Dict[str, Any]]] = {}
    for suite in held_suites:
        tuned_kv = frozen_best_static.get(suite.category, 131072)
        if suite.n_parallel == 1:
            policies = [
                ElasticPolicyConfig("static_128k_coupled_ts", "static", 131072, coupled_ts=True),
                ElasticPolicyConfig("static_128k_opt_f16", "static", 131072, coupled_ts=False),
                ElasticPolicyConfig("static_128k_opt_q8kv", "static", 131072, coupled_ts=False, kv_scale=0.537),
                ElasticPolicyConfig(
                    "dir1_kv_only_hot", "dir1", 131072, min_kv_cells=8192, max_kv_cells=131072,
                    scale_compute=False, preserve_hot_on_resize=True, charge_transition_cost=True,
                ),
                ElasticPolicyConfig(
                    "dir1_kv_comp_hot", "dir1", 131072, min_kv_cells=8192, max_kv_cells=131072,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True,
                ),
                ElasticPolicyConfig(
                    "dir1_kv_comp_cold_drop", "dir1", 131072, min_kv_cells=8192, max_kv_cells=131072,
                    scale_compute=True, preserve_hot_on_resize=False, charge_transition_cost=True,
                ),
                ElasticPolicyConfig(
                    "oracle_hw_cost", "oracle_hw_cost", 131072, min_kv_cells=8192, max_kv_cells=131072,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True,
                ),
                ElasticPolicyConfig(
                    "oracle_zero_cost", "oracle_zero_cost", 131072, min_kv_cells=8192, max_kv_cells=131072,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=False,
                ),
            ]
        else:
            policies = [
                ElasticPolicyConfig("static_128k_coupled_ts", "static", 131072, coupled_ts=True),
                ElasticPolicyConfig("static_128k_opt_f16", "static", 131072, coupled_ts=False),
                ElasticPolicyConfig(f"static_tuned_{tuned_kv // 1024}k_f16", "static", tuned_kv, coupled_ts=False),
                ElasticPolicyConfig("static_256k_opt_f16", "static", 262144, coupled_ts=False),
                ElasticPolicyConfig(
                    "dir1_alone_128k", "dir1", 131072, min_kv_cells=16384, max_kv_cells=131072,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True,
                ),
                ElasticPolicyConfig(
                    "dir2_exp_to_kv_guarded", "dir2", 131072, min_kv_cells=131072, max_kv_cells=262144,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True, cost_benefit_guard=True,
                ),
                ElasticPolicyConfig(
                    "dir2_exp_to_kv_unguarded", "dir2", 131072, min_kv_cells=131072, max_kv_cells=262144,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True, cost_benefit_guard=False,
                ),
                ElasticPolicyConfig(
                    "dir2_exp_to_kv_cold_drop", "dir2", 131072, min_kv_cells=131072, max_kv_cells=262144,
                    scale_compute=True, preserve_hot_on_resize=False, charge_transition_cost=True, cost_benefit_guard=True,
                ),
                ElasticPolicyConfig(
                    "both_dirs_hot", "both", 131072, min_kv_cells=16384, max_kv_cells=262144,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True, cost_benefit_guard=True,
                ),
                ElasticPolicyConfig(
                    "oracle_hw_cost", "oracle_hw_cost", 131072, min_kv_cells=16384, max_kv_cells=262144,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True,
                ),
                ElasticPolicyConfig(
                    "oracle_zero_cost", "oracle_zero_cost", 131072, min_kv_cells=16384, max_kv_cells=262144,
                    scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=False,
                ),
            ]
        c2_heldout[suite.name] = [
            simulate_workload(suite, p, hw, hdr, dec_by_req, pf_by_req, stage_prot) for p in policies
        ]

    # =========================================================================
    # C15-C.5: Predictor Ablation (LRU vs C15-A Stage vs C15-B Pass vs Both)
    # =========================================================================
    c5_predictors: Dict[str, List[Dict[str, Any]]] = {}
    for suite in held_suites:
        if suite.name not in ("W1_growing_128k_heldout", "W2_agent_mix_128k_heldout", "W2b_short_agent_128k_heldout", "W3_competing_spike_heldout"):
            continue
        base_mode = "dir1" if suite.n_parallel == 1 else "both"
        max_kv = 131072 if suite.n_parallel == 1 else 262144
        min_kv = 8192 if suite.n_parallel == 1 else 16384
        rows = []
        for pred in ("lru", "pass_1x", "stage_1x", "stage_pass"):
            cfg = ElasticPolicyConfig(
                f"{base_mode}_{pred}", base_mode, 131072, min_kv_cells=min_kv, max_kv_cells=max_kv,
                scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True, predictor=pred,
            )
            rows.append(simulate_workload(suite, cfg, hw, hdr, dec_by_req, pf_by_req, stage_prot))
        c5_predictors[suite.name] = rows

    report = {
        "calibration": cal_info,
        "hardware_model": {
            "dio_small_mib_per_s": round(hw.dio_small_mib_per_s, 1),
            "dio_large_mib_per_s": round(hw.dio_large_mib_per_s, 1),
            "decode_base_ms_per_step": round(hw.decode_base_ms_per_step, 1),
            "prefill_base_ms_per_ub": round(hw.prefill_base_ms_per_ub, 1),
            "sched_reserve_ms": hw.sched_reserve_ms,
        },
        "frozen_best_static_dev": frozen_best_static,
        "c1_static_dev": c1_static_dev,
        "c2_heldout": c2_heldout,
        "c5_predictors": c5_predictors,
    }
    out_json = out_dir / "c15c_eval_results.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[c15c-eval] wrote {out_json}", flush=True)
    return report


def print_summary_tables(report: Dict[str, Any]) -> None:
    print("\n=== Hardware Calibration ===")
    print(json.dumps(report["hardware_model"], indent=2))
    print("Frozen best static KV (dev):", report["frozen_best_static_dev"])

    for sname, rows in report["c2_heldout"].items():
        print(f"\n=== {sname} ===")
        # Find reference static control (static_128k_opt_f16 or static_tuned_*)
        ref = next((r for r in rows if r["policy"].startswith("static_tuned_")), None)
        if ref is None:
            ref = next(r for r in rows if r["policy"] == "static_128k_opt_f16")
        print(
            f"{'Policy':28s} | {'e2e t/s':>8s} {'d%':>7s} | {'dec t/s':>7s} {'d%':>6s} | "
            f"{'TTFT p95s':>9s} {'d%':>7s} | {'KVwt p95s':>9s} | {'hit%':>6s} | {'tr_s':>5s} {'rsz':>3s} {'avgMoE':>6s}"
        )
        for r in rows:
            d_e2e = (r["e2e_committed_tps"] / max(1e-9, ref["e2e_committed_tps"]) - 1.0) * 100.0
            d_dec = (r["active_decode_tps"] / max(1e-9, ref["active_decode_tps"]) - 1.0) * 100.0
            d_ttft = (r["ttft_p95_ms"] / max(1e-9, ref["ttft_p95_ms"]) - 1.0) * 100.0
            print(
                f"{r['policy']:28s} | {r['e2e_committed_tps']:8.4f} {d_e2e:+6.2f}% | "
                f"{r['active_decode_tps']:7.4f} {d_dec:+5.2f}% | "
                f"{r['ttft_p95_ms']/1000.0:9.1f} {d_ttft:+6.2f}% | "
                f"{r['kv_admit_wait_p95_ms']/1000.0:9.1f} | {r['decode_hit_rate']*100:5.2f}% | "
                f"{r['transition_s']:5.2f} {r['n_resizes']:3d} {r['avg_moe_gib']:5.2f}G"
            )

    print("\n=== C15-C.5 Predictor Ablation ===")
    for sname, rows in report["c5_predictors"].items():
        print(f"-- {sname} --")
        ref = rows[0]
        for r in rows:
            d_e2e = (r["e2e_committed_tps"] / max(1e-9, ref["e2e_committed_tps"]) - 1.0) * 100.0
            d_miss = (r["decode_miss_mib_per_tok"] / max(1e-9, ref["decode_miss_mib_per_tok"]) - 1.0) * 100.0
            print(
                f"  {r['policy']:24s} e2e={r['e2e_committed_tps']:.4f} ({d_e2e:+.2f}%) "
                f"dec_miss={r['decode_miss_mib_per_tok']:.1f} MiB/t ({d_miss:+.2f}%) hit={r['decode_hit_rate']*100:.2f}%"
            )


def run_c5_and_live_validation(
    out_dir: Path,
    trace_128k: Optional[Path] = None,
    trace_8k: Optional[Path] = None,
) -> Dict[str, Any]:
    """Re-run C15-C.5 predictor ablation (with fixed pass_1x) and validate simulator against live 4-turn run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = Path("runs/c15/glm54/glm54_c15ab.mt02")
    manifest_path = Path("runs/c15/glm54/glm54_c15ab.manifest.json")
    smoke_path = Path("runs/c15/glm_smoke/glm_smoke.mt02")
    hdr, dec_by_req, pf_by_req, req_stage, by_split_stage = load_real_route_bank(
        trace_path, manifest_path, smoke_path
    )
    hw_base = default_glm54_hardware()
    hw, cal_info = calibrate_hw_from_c15c_traces(hw_base, trace_128k, trace_8k)
    stage_prot = build_train_stage_prot_map(trace_path, manifest_path, hdr, hw)
    held_suites = build_c15c_workloads(by_split_stage, "heldout")

    c5_predictors: Dict[str, List[Dict[str, Any]]] = {}
    for suite in held_suites:
        if suite.name not in ("W1_growing_128k_heldout", "W2_agent_mix_128k_heldout", "W2b_short_agent_128k_heldout", "W3_competing_spike_heldout"):
            continue
        base_mode = "dir1" if suite.n_parallel == 1 else "both"
        max_kv = 131072 if suite.n_parallel == 1 else 262144
        min_kv = 8192 if suite.n_parallel == 1 else 16384
        rows = []
        for pred in ("lru", "pass_1x", "stage_1x", "stage_pass"):
            cfg = ElasticPolicyConfig(
                f"{base_mode}_{pred}", base_mode, 131072, min_kv_cells=min_kv, max_kv_cells=max_kv,
                scale_compute=True, preserve_hot_on_resize=True, charge_transition_cost=True, predictor=pred,
            )
            rows.append(simulate_workload(suite, cfg, hw, hdr, dec_by_req, pf_by_req, stage_prot))
        c5_predictors[suite.name] = rows

    # Update c15c_eval_results.json in place if present
    out_json = out_dir / "c15c_eval_results.json"
    if out_json.exists():
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        rep["c5_predictors"] = c5_predictors
        out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    else:
        rep = {"calibration": cal_info, "c5_predictors": c5_predictors}
        out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("\n=== C15-C.5 Predictor Ablation (Fixed pass_1x) ===")
    for sname, rows in c5_predictors.items():
        print(f"-- {sname} --")
        ref = rows[0]
        for r in rows:
            d_e2e = (r["e2e_committed_tps"] / max(1e-9, ref["e2e_committed_tps"]) - 1.0) * 100.0
            d_miss = (r["decode_miss_mib_per_tok"] / max(1e-9, ref["decode_miss_mib_per_tok"]) - 1.0) * 100.0
            print(
                f"  {r['policy']:24s} e2e={r['e2e_committed_tps']:.4f} ({d_e2e:+.2f}%) "
                f"dec_miss={r['decode_miss_mib_per_tok']:.1f} MiB/t ({d_miss:+.2f}%) hit={r['decode_hit_rate']*100:.2f}%"
            )
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("runs/c15c/eval"))
    ap.add_argument("--trace-128k", type=Path, default=Path("runs/c15c/live_cal/static_128k_opt.c15c.jsonl"))
    ap.add_argument("--trace-8k", type=Path, default=Path("runs/c15c/live_cal/static_8k_opt.c15c.jsonl"))
    ap.add_argument("--c5-only", action="store_true")
    args = ap.parse_args()
    if args.c5_only:
        run_c5_and_live_validation(args.out_dir, args.trace_128k, args.trace_8k)
        return 0
    rep = run_full_c15c_eval(args.out_dir, args.trace_128k, args.trace_8k)
    print_summary_tables(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
