"""Full C15-A, C15-B, and 2x2 Factorial offline analysis and replay runner."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tools.c15.analyze_c15b import (
    _top_k_set,
    analyze_loop_passes,
    verify_identical_prefixes,
    write_heatmap_svg,
)
from tools.c15.cache_sim import (
    CacheGroupSpec,
    ReplayMetrics,
    build_budgeted_groups,
    build_exact_trace_groups,
    count_ubatch_freqs,
    rank_group_pass_max,
    rank_group_pass_rr,
    rank_group_pooled,
    rank_layer_single_pass,
    replay_policy,
)
from tools.c15.trace_v2 import RouteRecord, TraceV2, read_trace_v2, verify_layer_map


def _committed_for_reqs(trace: TraceV2, req_ids: set[int]) -> int:
    c = sum(r.n_committed for r in trace.commits if r.req_id in req_ids)
    if c > 0:
        return c
    # Fallback for CLI traces without MT02CMIT
    return sum(s.n_tokens for s in trace.steps if s.req_id in req_ids and s.phase in (1, 2))


def compute_stage_jaccard(
    trace: TraceV2,
    req_stage_map: Dict[int, str],
    top_k: int = 32,
    phase_filter: Optional[set[int]] = None,
) -> dict:
    """Compute Kim et al.-style within-stage vs cross-stage hot-set Jaccard similarity."""
    n_expert = trace.header.n_expert
    moe_phys = sorted({l.phys_layer for l in trace.header.layers if l.is_moe})
    reqs = sorted(rid for rid, st in req_stage_map.items() if st)

    # hist[req_id][phys] = counts[n_expert]
    hist: Dict[int, Dict[int, np.ndarray]] = {}
    for r in trace.routes:
        if r.req_id not in req_stage_map or not req_stage_map[r.req_id]:
            continue
        if phase_filter is not None and r.phase not in phase_filter:
            continue
        d = hist.setdefault(r.req_id, {})
        arr = d.get(r.phys_layer)
        if arr is None:
            arr = np.zeros(n_expert, dtype=np.float64)
            d[r.phys_layer] = arr
        np.add.at(arr, r.ids.ravel(), 1.0)

    # Per-request top-K sets per layer
    topsets: Dict[int, Dict[int, set[int]]] = {}
    for rid in reqs:
        if rid not in hist:
            continue
        topsets[rid] = {p: _top_k_set(hist[rid][p], top_k) for p in moe_phys if p in hist[rid]}

    active_reqs = sorted(topsets.keys())
    within_vals: List[float] = []
    cross_vals: List[float] = []
    by_stage_within: Dict[str, List[float]] = defaultdict(list)

    for i in range(len(active_reqs)):
        ri = active_reqs[i]
        si = req_stage_map[ri]
        for j in range(i + 1, len(active_reqs)):
            rj = active_reqs[j]
            sj = req_stage_map[rj]
            layer_js = []
            for p in moe_phys:
                a = topsets[ri].get(p)
                b = topsets[rj].get(p)
                if not a or not b:
                    continue
                layer_js.append(len(a & b) / max(1, len(a | b)))
            if not layer_js:
                continue
            med_j = float(np.median(layer_js))
            if si == sj:
                within_vals.append(med_j)
                by_stage_within[si].append(med_j)
            else:
                cross_vals.append(med_j)

    # Also compute stage-pooled top-K overlap across stages (train vs test split check handled separately)
    def stats(xs: List[float]) -> dict:
        if not xs:
            return {"n_pairs": 0, "mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0}
        a = np.asarray(xs, dtype=np.float64)
        return {
            "n_pairs": int(a.size),
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
        }

    return {
        "top_k": top_k,
        "within_stage": stats(within_vals),
        "cross_stage": stats(cross_vals),
        "within_by_stage": {k: stats(v) for k, v in sorted(by_stage_within.items())},
    }


def _avg_metrics(name: str, ms: Sequence[ReplayMetrics]) -> dict:
    """Average key scalar metrics across multi-seed shuffled negative controls."""
    d0 = asdict(ms[0])
    d0["policy"] = name
    d0["n_seeds"] = len(ms)
    scalar_keys = [
        "hits_small",
        "misses_small",
        "hit_rate_small",
        "cold_fill_bytes",
        "demand_evict_fill_bytes",
        "bypass_miss_bytes",
        "transition_bytes",
        "prefill_miss_bytes",
        "duplicate_transfer_bytes",
        "evictions",
        "decode_miss_bytes_per_committed_tok",
        "total_miss_bytes_per_committed_tok",
    ]
    for k in scalar_keys:
        vals = [float(getattr(m, k)) for m in ms]
        d0[k] = float(np.mean(vals))
        d0[f"{k}_std"] = float(np.std(vals))
    return d0


def run_c15b_replay_suite(
    trace: TraceV2,
    train_reqs: set[int],
    test_reqs: set[int],
    groups_pw: List[CacheGroupSpec],
    groups_1x: List[CacheGroupSpec],
    label: str,
    rhos: Sequence[float] = (0.25, 0.50, 0.75),
    n_shuffle_seeds: int = 5,
    cpu_share: float = 0.0,
    include_train: bool = True,
) -> dict:
    """Run C15-B equal-capacity pass-residency replay suite on held-out (and train) splits."""
    train_routes = [r for r in trace.routes if r.req_id in train_reqs]
    test_routes = [r for r in trace.routes if r.req_id in test_reqs]
    test_committed = _committed_for_reqs(trace, test_reqs)
    train_committed = _committed_for_reqs(trace, train_reqs)

    n_passes_by_phys = {l.phys_layer: l.n_passes for l in trace.header.layers if l.is_moe}

    # Fit on train ONLY
    freqs_train = count_ubatch_freqs(train_routes, stage_names=trace.stages)
    pooled_rank = {g.group_id: rank_group_pooled(g, freqs_train["global"]) for g in groups_pw}
    pass_rr_rank = {g.group_id: rank_group_pass_rr(g, freqs_train["pass"]) for g in groups_pw}
    pass_max_rank = {g.group_id: rank_group_pass_max(g, freqs_train["pass"]) for g in groups_pw}
    single_pass_rank: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for g in groups_pw:
        for phys in g.phys_layers:
            for p in range(n_passes_by_phys.get(phys, 1)):
                single_pass_rank[(phys, p)] = rank_layer_single_pass(phys, p, g.n_expert, freqs_train["pass"])

    # Shuffled pass-label controls on train
    shuf_rr_ranks = []
    shuf_max_ranks = []
    for s in range(n_shuffle_seeds):
        f_sh = count_ubatch_freqs(
            train_routes,
            stage_names=trace.stages,
            pass_shuffle_seed=1000 + s,
            n_passes_by_phys=n_passes_by_phys,
        )
        shuf_rr_ranks.append({g.group_id: rank_group_pass_rr(g, f_sh["pass"]) for g in groups_pw})
        shuf_max_ranks.append({g.group_id: rank_group_pass_max(g, f_sh["pass"]) for g in groups_pw})

    def eval_split(routes: List[RouteRecord], committed: int) -> List[dict]:
        rows: List[dict] = []
        rows.append(
            asdict(
                replay_policy(
                    "class_lru_pw",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="lru",
                    use_pass_weight=True,
                    cpu_share=cpu_share,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "class_lru_1x",
                    groups_1x,
                    routes,
                    committed,
                    trace.stages,
                    mode="lru",
                    use_pass_weight=False,
                    cpu_share=cpu_share,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "pooled_freq_static_bypass",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="static_bypass",
                    rho=1.0,
                    global_rank=pooled_rank,
                    cold_preload=True,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "pass_rr_static_bypass",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="static_bypass",
                    rho=1.0,
                    global_rank=pass_rr_rank,
                    cold_preload=True,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "pass_max_static_bypass",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="static_bypass",
                    rho=1.0,
                    global_rank=pass_max_rank,
                    cold_preload=True,
                )
            )
        )
        for rho in rhos:
            tag = f"rho{int(round(rho * 100))}"
            rows.append(
                asdict(
                    replay_policy(
                        f"pooled_prot_lru_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_lazy",
                        rho=rho,
                        global_rank=pooled_rank,
                        cpu_share=cpu_share,
                    )
                )
            )
            rows.append(
                asdict(
                    replay_policy(
                        f"pass_rr_prot_lru_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_lazy",
                        rho=rho,
                        global_rank=pass_rr_rank,
                        cpu_share=cpu_share,
                    )
                )
            )
            rows.append(
                asdict(
                    replay_policy(
                        f"pass_max_prot_lru_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_lazy",
                        rho=rho,
                        global_rank=pass_max_rank,
                        cpu_share=cpu_share,
                    )
                )
            )
            sh_rr = [
                replay_policy(
                    f"pass_shuf_rr_{tag}_s{s}",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="prot_lru_lazy",
                    rho=rho,
                    global_rank=shuf_rr_ranks[s],
                    cpu_share=cpu_share,
                )
                for s in range(n_shuffle_seeds)
            ]
            rows.append(_avg_metrics(f"pass_shuffled_rr_prot_lru_{tag}", sh_rr))
            sh_mx = [
                replay_policy(
                    f"pass_shuf_max_{tag}_s{s}",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="prot_lru_lazy",
                    rho=rho,
                    global_rank=shuf_max_ranks[s],
                    cpu_share=cpu_share,
                )
                for s in range(n_shuffle_seeds)
            ]
            rows.append(_avg_metrics(f"pass_shuffled_max_prot_lru_{tag}", sh_mx))

        # Active pass-swapping (explicitly exposes transition cost + duplicate transfers)
        rows.append(
            asdict(
                replay_policy(
                    "pass_swap_eager_lru_rho50",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="pass_swap_eager",
                    rho=0.50,
                    pass_rank=single_pass_rank,
                    cpu_share=cpu_share,
                )
            )
        )
        return rows

    return {
        "label": label,
        "budget_bytes_pw": sum(g.budget_bytes for g in groups_pw),
        "total_slots_pw": sum(g.n_slots for g in groups_pw),
        "budget_bytes_1x": sum(g.budget_bytes for g in groups_1x),
        "total_slots_1x": sum(g.n_slots for g in groups_1x),
        "held_out": eval_split(test_routes, test_committed),
        "train": eval_split(train_routes, train_committed) if include_train else None,
    }


def run_c15a_and_factorial(
    trace: TraceV2,
    manifest: dict,
    groups_pw: List[CacheGroupSpec],
    groups_1x: List[CacheGroupSpec],
    budget_label: str,
    rhos: Sequence[float] = (0.25, 0.50, 0.75),
    n_shuffle_seeds: int = 5,
    cpu_share: float = 0.0,
    include_train: bool = True,
) -> dict:
    """Run C15-A workflow-stage replay + missing-label fallback + shuffled control + 2x2 factorial."""
    reqs = manifest["requests"]
    train_reqs = {r["req_id"] for r in reqs if r["split"] == "train"}
    test_reqs = {r["req_id"] for r in reqs if r["split"] == "test"}
    missing_reqs = {r["req_id"] for r in reqs if r["split"] == "missing_label"}
    test_plus_missing = test_reqs | missing_reqs

    # Verify strict session disjointness before fitting
    train_sessions = {r["session_id"] for r in reqs if r["split"] == "train"}
    test_sessions = {r["session_id"] for r in reqs if r["split"] in ("test", "missing_label")}
    assert train_sessions.isdisjoint(test_sessions), "DATA LEAK: train and test share session_id!"

    train_routes = [r for r in trace.routes if r.req_id in train_reqs]
    test_routes = [r for r in trace.routes if r.req_id in test_reqs]
    test_plus_missing_routes = [r for r in trace.routes if r.req_id in test_plus_missing]
    missing_routes = [r for r in trace.routes if r.req_id in missing_reqs]

    train_committed = _committed_for_reqs(trace, train_reqs)
    test_committed = _committed_for_reqs(trace, test_reqs)
    test_plus_missing_committed = _committed_for_reqs(trace, test_plus_missing)
    missing_committed = _committed_for_reqs(trace, missing_reqs)

    # Fit strictly on training sessions
    freqs_train = count_ubatch_freqs(train_routes, stage_names=trace.stages)
    glob_pooled = {g.group_id: rank_group_pooled(g, freqs_train["global"]) for g in groups_pw}
    glob_pass_rr = {g.group_id: rank_group_pass_rr(g, freqs_train["pass"]) for g in groups_pw}
    glob_pass_max = {g.group_id: rank_group_pass_max(g, freqs_train["pass"]) for g in groups_pw}

    stage_pooled: Dict[str, Dict[int, List[Tuple[int, int]]]] = {}
    stage_pass_rr: Dict[str, Dict[int, List[Tuple[int, int]]]] = {}
    stage_pass_max: Dict[str, Dict[int, List[Tuple[int, int]]]] = {}
    for st in sorted(freqs_train["stage"].keys()):
        stage_pooled[st] = {
            g.group_id: rank_group_pooled(g, freqs_train["stage"][st], freqs_train["global"])
            for g in groups_pw
        }
        stage_pass_rr[st] = {
            g.group_id: rank_group_pass_rr(g, freqs_train["stage_pass"][st], freqs_train["pass"])
            for g in groups_pw
        }
        stage_pass_max[st] = {
            g.group_id: rank_group_pass_max(g, freqs_train["stage_pass"][st], freqs_train["pass"])
            for g in groups_pw
        }

    # Build shuffled-stage controls (permute stage labels across requests in train AND test)
    train_req_list = sorted(train_reqs)
    test_req_list = sorted(test_reqs)
    req_to_stage = {r["req_id"]: r["stage"] for r in reqs}
    shuffled_packs = []
    for s in range(n_shuffle_seeds):
        rng = random.Random(2000 + s)
        tr_labels = [req_to_stage[rid] for rid in train_req_list]
        te_labels = [req_to_stage[rid] for rid in test_req_list]
        rng.shuffle(tr_labels)
        rng.shuffle(te_labels)
        tr_ov = dict(zip(train_req_list, tr_labels))
        te_ov = dict(zip(test_req_list, te_labels))
        # Preserve empty stage on missing_reqs
        for rid in missing_reqs:
            te_ov[rid] = ""
        f_sh = count_ubatch_freqs(train_routes, stage_override=tr_ov)
        st_sh = {
            st: {g.group_id: rank_group_pooled(g, cnt, f_sh["global"]) for g in groups_pw}
            for st, cnt in f_sh["stage"].items()
        }
        shuffled_packs.append((tr_ov, te_ov, st_sh))

    def eval_c15a_split(routes: List[RouteRecord], committed: int, is_test: bool) -> List[dict]:
        rows: List[dict] = []
        rows.append(
            asdict(
                replay_policy(
                    "class_lru_pw",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="lru",
                    use_pass_weight=True,
                    cpu_share=cpu_share,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "class_lru_1x",
                    groups_1x,
                    routes,
                    committed,
                    trace.stages,
                    mode="lru",
                    use_pass_weight=False,
                    cpu_share=cpu_share,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "global_freq_static_bypass",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="static_bypass",
                    rho=1.0,
                    global_rank=glob_pooled,
                    cold_preload=True,
                )
            )
        )
        rows.append(
            asdict(
                replay_policy(
                    "stage_static_bypass",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="stage_static_bypass",
                    rho=1.0,
                    global_rank=glob_pooled,
                    stage_rank=stage_pooled,
                )
            )
        )
        sh_static = [
            replay_policy(
                f"stage_shuf_static_s{s}",
                groups_pw,
                routes,
                committed,
                trace.stages,
                mode="stage_static_bypass",
                rho=1.0,
                global_rank=glob_pooled,
                stage_rank=shuffled_packs[s][2],
                stage_override=shuffled_packs[s][1] if is_test else shuffled_packs[s][0],
            )
            for s in range(n_shuffle_seeds)
        ]
        rows.append(_avg_metrics("stage_shuffled_static_bypass", sh_static))

        for rho in rhos:
            tag = f"rho{int(round(rho * 100))}"
            rows.append(
                asdict(
                    replay_policy(
                        f"global_prot_lru_lazy_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_lazy",
                        rho=rho,
                        global_rank=glob_pooled,
                        cpu_share=cpu_share,
                    )
                )
            )
            rows.append(
                asdict(
                    replay_policy(
                        f"global_prot_lru_preload_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_lazy",
                        rho=rho,
                        global_rank=glob_pooled,
                        cold_preload=True,
                        cpu_share=cpu_share,
                    )
                )
            )
            rows.append(
                asdict(
                    replay_policy(
                        f"stage_prot_lru_lazy_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_lazy",
                        rho=rho,
                        global_rank=glob_pooled,
                        stage_rank=stage_pooled,
                        cpu_share=cpu_share,
                    )
                )
            )
            rows.append(
                asdict(
                    replay_policy(
                        f"stage_prot_lru_eager_{tag}",
                        groups_pw,
                        routes,
                        committed,
                        trace.stages,
                        mode="prot_lru_eager",
                        rho=rho,
                        global_rank=glob_pooled,
                        stage_rank=stage_pooled,
                        cpu_share=cpu_share,
                    )
                )
            )
            sh_lazy = [
                replay_policy(
                    f"stage_shuf_lazy_{tag}_s{s}",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="prot_lru_lazy",
                    rho=rho,
                    global_rank=glob_pooled,
                    stage_rank=shuffled_packs[s][2],
                    stage_override=shuffled_packs[s][1] if is_test else shuffled_packs[s][0],
                    cpu_share=cpu_share,
                )
                for s in range(n_shuffle_seeds)
            ]
            rows.append(_avg_metrics(f"stage_shuffled_prot_lru_lazy_{tag}", sh_lazy))
            sh_eager = [
                replay_policy(
                    f"stage_shuf_eager_{tag}_s{s}",
                    groups_pw,
                    routes,
                    committed,
                    trace.stages,
                    mode="prot_lru_eager",
                    rho=rho,
                    global_rank=glob_pooled,
                    stage_rank=shuffled_packs[s][2],
                    stage_override=shuffled_packs[s][1] if is_test else shuffled_packs[s][0],
                    cpu_share=cpu_share,
                )
                for s in range(n_shuffle_seeds)
            ]
            rows.append(_avg_metrics(f"stage_shuffled_prot_lru_eager_{tag}", sh_eager))
        return rows

    # 2x2 Factorial on held-out test sessions (Stage OFF/ON x Pass OFF/ON) across rhos and modes
    factorial_rows: List[dict] = []
    for rho in rhos:
        tag = f"rho{int(round(rho * 100))}"
        for mode_label, mode_name in [("lazy", "prot_lru_lazy"), ("eager", "prot_lru_eager")]:
            # (Stage=OFF, Pass=OFF)
            m00 = replay_policy(
                f"F00_stageOFF_passOFF_{mode_label}_{tag}",
                groups_pw,
                test_routes,
                test_committed,
                trace.stages,
                mode="prot_lru_lazy",
                rho=rho,
                global_rank=glob_pooled,
                cold_preload=(mode_label == "eager"),
                cpu_share=cpu_share,
            )
            # (Stage=ON, Pass=OFF)
            m10 = replay_policy(
                f"F10_stageON_passOFF_{mode_label}_{tag}",
                groups_pw,
                test_routes,
                test_committed,
                trace.stages,
                mode=mode_name,
                rho=rho,
                global_rank=glob_pooled,
                stage_rank=stage_pooled,
                cpu_share=cpu_share,
            )
            # (Stage=OFF, Pass=ON_rr)
            m01 = replay_policy(
                f"F01_stageOFF_passONrr_{mode_label}_{tag}",
                groups_pw,
                test_routes,
                test_committed,
                trace.stages,
                mode="prot_lru_lazy",
                rho=rho,
                global_rank=glob_pass_rr,
                cold_preload=(mode_label == "eager"),
                cpu_share=cpu_share,
            )
            # (Stage=ON, Pass=ON_rr)
            m11 = replay_policy(
                f"F11_stageON_passONrr_{mode_label}_{tag}",
                groups_pw,
                test_routes,
                test_committed,
                trace.stages,
                mode=mode_name,
                rho=rho,
                global_rank=glob_pass_rr,
                stage_rank=stage_pass_rr,
                cpu_share=cpu_share,
            )
            # (Stage=OFF, Pass=ON_max) & (Stage=ON, Pass=ON_max)
            m01m = replay_policy(
                f"F01_stageOFF_passONmax_{mode_label}_{tag}",
                groups_pw,
                test_routes,
                test_committed,
                trace.stages,
                mode="prot_lru_lazy",
                rho=rho,
                global_rank=glob_pass_max,
                cold_preload=(mode_label == "eager"),
                cpu_share=cpu_share,
            )
            m11m = replay_policy(
                f"F11_stageON_passONmax_{mode_label}_{tag}",
                groups_pw,
                test_routes,
                test_committed,
                trace.stages,
                mode=mode_name,
                rho=rho,
                global_rank=glob_pass_max,
                stage_rank=stage_pass_max,
                cpu_share=cpu_share,
            )
            factorial_rows.extend([asdict(x) for x in (m00, m10, m01, m11, m01m, m11m)])

    # Missing-label fallback explicit evaluation (test_plus_missing and missing_only)
    missing_eval = [
        asdict(
            replay_policy(
                "missing_only_class_lru_pw",
                groups_pw,
                missing_routes,
                missing_committed,
                trace.stages,
                mode="lru",
                use_pass_weight=True,
                cpu_share=cpu_share,
            )
        ),
        asdict(
            replay_policy(
                "missing_only_stage_lazy_rho50_fallback_global",
                groups_pw,
                missing_routes,
                missing_committed,
                trace.stages,
                mode="prot_lru_lazy",
                rho=0.50,
                global_rank=glob_pooled,
                stage_rank=stage_pooled,
                cpu_share=cpu_share,
            )
        ),
        asdict(
            replay_policy(
                "missing_only_stage_eager_rho50_fallback_global",
                groups_pw,
                missing_routes,
                missing_committed,
                trace.stages,
                mode="prot_lru_eager",
                rho=0.50,
                global_rank=glob_pooled,
                stage_rank=stage_pooled,
                cpu_share=cpu_share,
            )
        ),
        asdict(
            replay_policy(
                "test_plus_missing_class_lru_pw",
                groups_pw,
                test_plus_missing_routes,
                test_plus_missing_committed,
                trace.stages,
                mode="lru",
                use_pass_weight=True,
                cpu_share=cpu_share,
            )
        ),
        asdict(
            replay_policy(
                "test_plus_missing_stage_lazy_rho50",
                groups_pw,
                test_plus_missing_routes,
                test_plus_missing_committed,
                trace.stages,
                mode="prot_lru_lazy",
                rho=0.50,
                global_rank=glob_pooled,
                stage_rank=stage_pooled,
                cpu_share=cpu_share,
            )
        ),
        asdict(
            replay_policy(
                "test_plus_missing_stage_eager_rho50",
                groups_pw,
                test_plus_missing_routes,
                test_plus_missing_committed,
                trace.stages,
                mode="prot_lru_eager",
                rho=0.50,
                global_rank=glob_pooled,
                stage_rank=stage_pooled,
                cpu_share=cpu_share,
            )
        ),
    ]

    return {
        "budget_label": budget_label,
        "budget_bytes_pw": sum(g.budget_bytes for g in groups_pw),
        "total_slots_pw": sum(g.n_slots for g in groups_pw),
        "budget_bytes_1x": sum(g.budget_bytes for g in groups_1x),
        "total_slots_1x": sum(g.n_slots for g in groups_1x),
        "train_sessions": sorted(train_sessions),
        "test_sessions": sorted(test_sessions),
        "held_out": eval_c15a_split(test_routes, test_committed, is_test=True),
        "train": eval_c15a_split(train_routes, train_committed, is_test=False),
        "missing_label_eval": missing_eval,
        "factorial_2x2": factorial_rows,
    }


def evaluate_inkling(trace_path: Path, manifest_path: Path, out_dir: Path, n_boot: int = 1000) -> dict:
    """Run complete C15-B evaluation on Inkling-2-Mini."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = read_trace_v2(trace_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reqs = manifest["requests"]

    lmap = verify_layer_map(trace)
    pref_check = verify_identical_prefixes(trace, [(1, 2), (3, 4)])

    train_all = {r["req_id"] for r in reqs if r["split"] == "train"}
    test_all = {r["req_id"] for r in reqs if r["split"] == "test"}
    test_code = {r["req_id"] for r in reqs if r["split"] == "test" and r["domain"] == "code"}
    test_prose = {r["req_id"] for r in reqs if r["split"] == "test" and r["domain"] == "prose"}

    ana_all = analyze_loop_passes(trace, sorted(test_all), n_boot=n_boot, seed=42)
    ana_code = analyze_loop_passes(trace, sorted(test_code), n_boot=n_boot, seed=43)
    ana_prose = analyze_loop_passes(trace, sorted(test_prose), n_boot=n_boot, seed=44)
    ana_prefill = analyze_loop_passes(trace, sorted(test_all), n_boot=n_boot, seed=45, phase_filter={0})
    ana_decode = analyze_loop_passes(trace, sorted(test_all), n_boot=n_boot, seed=46, phase_filter={1, 2})

    write_heatmap_svg(ana_all, out_dir / "inkling_loop_heatmap_heldout.svg", "Inkling-2-Mini Held-Out Loop Overlap (12 Prompts: Code + Prose)")
    write_heatmap_svg(ana_code, out_dir / "inkling_loop_heatmap_code.svg", "Inkling-2-Mini Held-Out Loop Overlap (6 Code Prompts)")
    write_heatmap_svg(ana_prose, out_dir / "inkling_loop_heatmap_prose.svg", "Inkling-2-Mini Held-Out Loop Overlap (6 Prose Prompts)")

    # Total physical expert weight bytes (counting shared physical weights ONCE!)
    phys_bytes = {}
    for l in trace.header.layers:
        if l.is_moe and l.phys_layer not in phys_bytes:
            phys_bytes[l.phys_layer] = l.expert_bytes * trace.header.n_expert
    total_phys_bytes = sum(phys_bytes.values())

    replays = {}
    for frac in (0.25, 0.35, 0.50, 0.65):
        b_bytes = int(total_phys_bytes * frac)
        g_pw = build_budgeted_groups(trace.header, b_bytes, pass_weighted=True)
        g_1x = build_budgeted_groups(trace.header, b_bytes, pass_weighted=False)
        key = f"cov_{int(round(frac * 100))}pct"
        replays[key] = {
            "all": run_c15b_replay_suite(trace, train_all, test_all, g_pw, g_1x, f"{key}_all", include_train=True),
            "code": run_c15b_replay_suite(trace, train_all, test_code, g_pw, g_1x, f"{key}_code", include_train=False),
            "prose": run_c15b_replay_suite(trace, train_all, test_prose, g_pw, g_1x, f"{key}_prose", include_train=False),
        }

    result = {
        "model": "Inkling-2-Mini-IQ4_NL",
        "trace_path": str(trace_path),
        "total_phys_expert_bytes": total_phys_bytes,
        "layer_map": lmap,
        "identical_prefix_check": pref_check,
        "loop_analysis_heldout_all": ana_all,
        "loop_analysis_heldout_code": ana_code,
        "loop_analysis_heldout_prose": ana_prose,
        "loop_analysis_heldout_prefill": ana_prefill,
        "loop_analysis_heldout_decode": ana_decode,
        "replays": replays,
    }
    out_json = out_dir / "inkling_c15b_results.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[c15-eval] wrote Inkling-2-Mini C15-B results -> {out_json}", flush=True)
    return result


def evaluate_glm(
    trace_path: Path,
    manifest_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    cmoe_layout_trace: Optional[Path] = None,
    cmoe_layout_manifest: Optional[Path] = None,
) -> dict:
    """Run complete C15-A + C15-B + 2x2 Factorial + live-cache verification on GLM-5.4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = read_trace_v2(trace_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reqs = manifest["requests"]

    lmap = verify_layer_map(trace)
    pref_check = verify_identical_prefixes(trace, [(1, 2), (3, 4)])

    # Optional external live -cmoe layout trace (provides exact 4-die -sm layer device map & live cache verification)
    layout_header = trace.header
    live_log_stats = manifest.get("moe_cache_stats")
    full_sim = None
    cross_mode_agreement = None

    if cmoe_layout_trace is not None:
        lt = read_trace_v2(cmoe_layout_trace, skip_warmup=False)
        layout_header = lt.header
        # Verify identical model geometry & expert_bytes across all virtual layers
        assert layout_header.n_layer_virt == trace.header.n_layer_virt
        assert layout_header.n_layer_phys == trace.header.n_layer_phys
        assert layout_header.n_expert == trace.header.n_expert
        for a, b in zip(layout_header.layers, trace.header.layers):
            assert (a.virt_layer, a.phys_layer, a.pass_idx, a.n_passes, a.expert_bytes) == (
                b.virt_layer, b.phys_layer, b.pass_idx, b.n_passes, b.expert_bytes
            ), f"layout mismatch at virt={a.virt_layer}"
        if cmoe_layout_manifest is not None:
            lman = json.loads(cmoe_layout_manifest.read_text(encoding="utf-8"))
            live_log_stats = lman.get("moe_cache_stats")
        # Deduplicate any pre-fix cont/reshaped duplicates in smoke trace for exact live verification
        seen_k = set()
        lt_dedup = []
        for r in lt.routes:
            k = (r.eval_seq, r.virt_layer)
            if k not in seen_k:
                seen_k.add(k)
                lt_dedup.append(r)
        exact_groups = build_exact_trace_groups(layout_header, use_pass_weight=True)
        if exact_groups:
            full_sim = asdict(
                replay_policy(
                    "live_exact_class_lru_pw",
                    exact_groups,
                    lt_dedup,
                    max(1, sum(c.n_committed for c in lt.commits)),
                    lt.stages,
                    mode="lru",
                    use_pass_weight=True,
                    cpu_share=layout_header.moe_cache_cpu_share,
                    exact_f32=True,
                )
            )
        # Cross-mode routing parity on req 1..4 prefill (identical prompts between -sm layer -cmoe and -sm tensor)
        by_req_lt: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
        by_req_tr: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
        for r in lt_dedup:
            if r.req_id in (1, 2, 3, 4) and r.phase == 0 and r.virt_layer not in by_req_lt[r.req_id]:
                by_req_lt[r.req_id][r.virt_layer] = r.ids
        for r in trace.routes:
            if r.req_id in (1, 2, 3, 4) and r.phase == 0 and r.virt_layer not in by_req_tr[r.req_id]:
                by_req_tr[r.req_id][r.virt_layer] = r.ids
        jacc_vals = []
        exact_tok_slots = 0
        total_tok_slots = 0
        for rid in (1, 2, 3, 4):
            for vl, a_ids in by_req_lt.get(rid, {}).items():
                b_ids = by_req_tr.get(rid, {}).get(vl)
                if b_ids is None or a_ids.shape != b_ids.shape:
                    continue
                for ti in range(a_ids.shape[0]):
                    sa = set(int(x) for x in a_ids[ti])
                    sb = set(int(x) for x in b_ids[ti])
                    jacc_vals.append(len(sa & sb) / max(1, len(sa | sb)))
                    exact_tok_slots += len(sa & sb)
                    total_tok_slots += len(sa)
        cross_mode_agreement = {
            "n_token_layers": len(jacc_vals),
            "mean_top8_jaccard": float(np.mean(jacc_vals)) if jacc_vals else 0.0,
            "top8_overlap_frac": (exact_tok_slots / max(1, total_tok_slots)),
        }
    else:
        exact_groups = build_exact_trace_groups(layout_header, use_pass_weight=True)
        if exact_groups:
            full_committed = _committed_for_reqs(trace, {r["req_id"] for r in reqs})
            full_sim = asdict(
                replay_policy(
                    "live_exact_class_lru_pw",
                    exact_groups,
                    trace.routes,
                    full_committed,
                    trace.stages,
                    mode="lru",
                    use_pass_weight=True,
                    cpu_share=layout_header.moe_cache_cpu_share,
                    exact_f32=True,
                )
            )

    # 2. C15-A within-stage vs cross-stage Jaccard on held-out test requests
    test_stage_map = {r["req_id"]: r["stage"] for r in reqs if r["split"] == "test"}
    train_stage_map = {r["req_id"]: r["stage"] for r in reqs if r["split"] == "train"}
    jacc_test_32 = compute_stage_jaccard(trace, test_stage_map, top_k=32)
    jacc_test_16 = compute_stage_jaccard(trace, test_stage_map, top_k=16)
    jacc_test_dec_32 = compute_stage_jaccard(trace, test_stage_map, top_k=32, phase_filter={1, 2})
    jacc_train_32 = compute_stage_jaccard(trace, train_stage_map, top_k=32)

    # 3. C15-B independent loop-pass analysis on GLM-5.4 (2x loop over blk.26..53)
    train_all = {r["req_id"] for r in reqs if r["split"] == "train"}
    test_all = {r["req_id"] for r in reqs if r["split"] == "test"}
    test_code = {r["req_id"] for r in reqs if r["split"] == "test" and r["domain"] == "code"}
    test_prose = {r["req_id"] for r in reqs if r["split"] == "test" and r["domain"] == "prose"}

    ana_all = analyze_loop_passes(trace, sorted(test_all), n_boot=n_boot, seed=142)
    ana_code = analyze_loop_passes(trace, sorted(test_code), n_boot=n_boot, seed=143)
    ana_prose = analyze_loop_passes(trace, sorted(test_prose), n_boot=n_boot, seed=144)
    ana_prefill = analyze_loop_passes(trace, sorted(test_all), n_boot=n_boot, seed=145, phase_filter={0})
    ana_decode = analyze_loop_passes(trace, sorted(test_all), n_boot=n_boot, seed=146, phase_filter={1, 2})

    write_heatmap_svg(ana_all, out_dir / "glm54_loop_heatmap_heldout.svg", "GLM-5.4 Held-Out Loop Overlap (32 Agent Requests, 2x Loop blk.26..53)")
    write_heatmap_svg(ana_code, out_dir / "glm54_loop_heatmap_code.svg", "GLM-5.4 Held-Out Loop Overlap (8 Code Requests)")
    write_heatmap_svg(ana_prose, out_dir / "glm54_loop_heatmap_prose.svg", "GLM-5.4 Held-Out Loop Overlap (8 Prose Requests)")

    # 4. C15-A + C15-B + 2x2 Factorial replays at equal per-die byte budgets
    # Use exact MacPro7,1 4-die split (27:22:28:23 matching live -cmoe 78 GiB, and 25:26:27:22 for 94 GiB)
    dev_splits_78 = {0: 27.0, 1: 22.0, 2: 28.0, 3: 23.0}
    dev_splits_94 = {0: 25.0, 1: 26.0, 2: 27.0, 3: 22.0}
    c15a_budgets = {}
    c15b_replays = {}

    budget_specs = []
    if exact_groups:
        live_gib = int(round(layout_header.moe_cache_budget_bytes / (1 << 30)))
        exact_1x = build_budgeted_groups(
            layout_header,
            layout_header.moe_cache_budget_bytes,
            pass_weighted=False,
            cpu_share=layout_header.moe_cache_cpu_share,
            device_splits=dev_splits_78,
        )
        budget_specs.append((f"live_{live_gib}gib", exact_groups, exact_1x))
    for gib, splits in [(50, dev_splits_78), (70, dev_splits_78), (94, dev_splits_94)]:
        b_bytes = gib * (1 << 30)
        g_pw = build_budgeted_groups(layout_header, b_bytes, pass_weighted=True, device_splits=splits)
        g_1x = build_budgeted_groups(layout_header, b_bytes, pass_weighted=False, device_splits=splits)
        budget_specs.append((f"{gib}gib", g_pw, g_1x))

    for blabel, g_pw, g_1x in budget_specs:
        c15a_budgets[blabel] = run_c15a_and_factorial(
            trace,
            manifest,
            g_pw,
            g_1x,
            blabel,
            cpu_share=0.0,
        )
        c15b_replays[blabel] = {
            "all": run_c15b_replay_suite(trace, train_all, test_all, g_pw, g_1x, f"{blabel}_all", include_train=True),
            "code": run_c15b_replay_suite(trace, train_all, test_code, g_pw, g_1x, f"{blabel}_code", include_train=False),
            "prose": run_c15b_replay_suite(trace, train_all, test_prose, g_pw, g_1x, f"{blabel}_prose", include_train=False),
        }

    # Measure empirical step ms vs simulated upload GiB from MT02STEP for latency calibration
    step_ms_by_phase: Dict[int, List[float]] = defaultdict(list)
    for st in trace.steps:
        if st.t_end_ns > st.t_start_ns:
            step_ms_by_phase[st.phase].append((st.t_end_ns - st.t_start_ns) / 1e6)

    result = {
        "model": "GLM-5.4-LoopAware-IQ2 + mtp-Q3_K_S",
        "trace_path": str(trace_path),
        "layer_map": lmap,
        "identical_prefix_check": pref_check,
        "cross_mode_routing_agreement": cross_mode_agreement,
        "live_moe_cache_log": live_log_stats,
        "live_simulator_verification": full_sim,
        "stage_jaccard": {
            "held_out_top32": jacc_test_32,
            "held_out_top16": jacc_test_16,
            "held_out_decode_top32": jacc_test_dec_32,
            "train_top32": jacc_train_32,
        },
        "loop_analysis_heldout_all": ana_all,
        "loop_analysis_heldout_code": ana_code,
        "loop_analysis_heldout_prose": ana_prose,
        "loop_analysis_heldout_prefill": ana_prefill,
        "loop_analysis_heldout_decode": ana_decode,
        "c15a_and_factorial": c15a_budgets,
        "c15b_replays": c15b_replays,
        "empirical_step_ms": {
            str(k): {
                "count": len(v),
                "mean_ms": float(np.mean(v)) if v else 0.0,
                "p50_ms": float(np.percentile(v, 50)) if v else 0.0,
                "p95_ms": float(np.percentile(v, 95)) if v else 0.0,
            }
            for k, v in sorted(step_ms_by_phase.items())
        },
    }
    out_json = out_dir / "glm54_c15ab_results.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[c15-eval] wrote GLM-5.4 C15-A/B/Factorial results -> {out_json}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Run offline C15-A / C15-B / Factorial evaluations.")
    ap.add_argument("--mode", choices=("inkling", "glm"), required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cmoe-layout-trace", type=Path, default=None)
    ap.add_argument("--cmoe-layout-manifest", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "inkling":
        evaluate_inkling(args.trace, args.manifest, args.out_dir, n_boot=args.n_boot)
    else:
        evaluate_glm(
            args.trace,
            args.manifest,
            args.out_dir,
            n_boot=args.n_boot,
            cmoe_layout_trace=args.cmoe_layout_trace,
            cmoe_layout_manifest=args.cmoe_layout_manifest,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
