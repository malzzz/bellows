"""C15-B loop-pass expert overlap, drift, unique bytes, bootstrap CIs, and SVG heatmaps."""
from __future__ import annotations

from collections import defaultdict
import html
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from tools.c15.trace_v2 import RouteRecord, TraceV2, verify_layer_map


def _top_k_set(counts: np.ndarray, k: int) -> set[int]:
    """Deterministic top-k active expert indices (count > 0; ties broken by smaller expert id)."""
    nz = np.where(counts > 0)[0]
    if nz.size == 0:
        return set()
    order = np.lexsort((nz, -counts[nz]))
    return set(int(nz[i]) for i in order[:k])


def _rankdata_2d(x: np.ndarray) -> np.ndarray:
    """Compute exact average ranks for ties row-wise on a 2D array of shape (B, N)."""
    b, n = x.shape
    if b == 0 or n == 0:
        return np.empty_like(x, dtype=np.float64)
    order = np.argsort(x, axis=1, kind="mergesort")
    rows = np.arange(b)[:, None]
    s = x[rows, order]
    idx = np.broadcast_to(np.arange(n, dtype=np.int64), (b, n))
    is_start = np.empty((b, n), dtype=bool)
    is_start[:, 0] = True
    is_start[:, 1:] = s[:, 1:] != s[:, :-1]
    is_end = np.empty((b, n), dtype=bool)
    is_end[:, -1] = True
    is_end[:, :-1] = s[:, :-1] != s[:, 1:]
    starts = np.maximum.accumulate(np.where(is_start, idx, 0), axis=1)
    ends = np.minimum.accumulate(np.where(is_end, idx, n - 1)[:, ::-1], axis=1)[:, ::-1]
    ranks = np.empty((b, n), dtype=np.float64)
    ranks[rows, order] = 0.5 * (starts + ends)
    return ranks


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Spearman rank correlation with average ranks for ties."""
    ra = _rankdata_2d(np.asarray(a, dtype=np.float64)[None, :])[0]
    rb = _rankdata_2d(np.asarray(b, dtype=np.float64)[None, :])[0]
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(ra, rb) / denom)


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0..1)."""
    sp = float(p.sum())
    sq = float(q.sum())
    if sp <= 0.0 or sq <= 0.0:
        return 0.0
    pn = p / sp
    qn = q / sq
    m = 0.5 * (pn + qn)
    div = 0.0
    for dist in (pn, qn):
        mask = dist > 0.0
        div += 0.5 * float(np.sum(dist[mask] * np.log2(dist[mask] / m[mask])))
    return div


def _tvd(p: np.ndarray, q: np.ndarray) -> float:
    sp = float(p.sum())
    sq = float(q.sum())
    if sp <= 0.0 or sq <= 0.0:
        return 0.0
    return 0.5 * float(np.sum(np.abs(p / sp - q / sq)))


def verify_identical_prefixes(trace: TraceV2, pair_req_ids: Sequence[Tuple[int, int]]) -> dict:
    """Verify bit-exact routing across repeated runs of identical prompts across all physical blocks and passes."""
    by_req: Dict[int, List[RouteRecord]] = defaultdict(list)
    for r in trace.routes:
        by_req[r.req_id].append(r)

    checks = []
    all_exact = True
    for r1, r2 in pair_req_ids:
        seq1 = by_req.get(r1, [])
        seq2 = by_req.get(r2, [])
        matched = 0
        total = min(len(seq1), len(seq2))
        first_diff = None
        for idx in range(total):
            a, b = seq1[idx], seq2[idx]
            same = (
                a.virt_layer == b.virt_layer
                and a.phys_layer == b.phys_layer
                and a.pass_idx == b.pass_idx
                and a.ids.shape == b.ids.shape
                and np.array_equal(a.ids, b.ids)
            )
            if same:
                matched += 1
            elif first_diff is None:
                first_diff = {"idx": idx, "virt": a.virt_layer, "phys": a.phys_layer, "pass": a.pass_idx}
        exact = len(seq1) == len(seq2) and matched == len(seq1) and len(seq1) > 0
        all_exact &= exact
        checks.append(
            {
                "req_a": r1,
                "req_b": r2,
                "n_records_a": len(seq1),
                "n_records_b": len(seq2),
                "matched_records": matched,
                "exact": exact,
                "first_diff": first_diff,
            }
        )
    return {"all_exact": all_exact, "pairs": checks}


def _collect_per_prompt_hist(
    routes: Sequence[RouteRecord],
    n_expert: int,
    req_ids: Sequence[int],
    phase_filter: set[int] | None = None,
) -> Dict[int, Dict[int, Dict[int, np.ndarray]]]:
    """Return hist[req_id][phys_layer][pass_idx] = float64[n_expert] token-level expert counts."""
    req_set = set(req_ids)
    hist: Dict[int, Dict[int, Dict[int, np.ndarray]]] = {}
    for r in routes:
        if r.req_id not in req_set:
            continue
        if phase_filter is not None and r.phase not in phase_filter:
            continue
        d_req = hist.setdefault(r.req_id, {})
        d_phys = d_req.setdefault(r.phys_layer, {})
        arr = d_phys.get(r.pass_idx)
        if arr is None:
            arr = np.zeros(n_expert, dtype=np.float64)
            d_phys[r.pass_idx] = arr
        np.add.at(arr, r.ids.ravel(), 1.0)
    return hist


def analyze_loop_passes(
    trace: TraceV2,
    req_ids: Sequence[int],
    n_boot: int = 1000,
    seed: int = 42,
    phase_filter: set[int] | None = None,
) -> dict:
    """Compute per-physical-layer, per-pass overlap, drift, unique bytes, and prompt-bootstrap CIs."""
    hdr = trace.header
    lmap = verify_layer_map(trace)
    n_expert = hdr.n_expert

    phys_info: Dict[int, Tuple[int, int]] = {}  # phys -> (n_passes, expert_bytes)
    for l in hdr.layers:
        if l.is_moe and l.phys_layer not in phys_info:
            phys_info[l.phys_layer] = (l.n_passes, l.expert_bytes)

    looped_phys = sorted(p for p, (np_l, _) in phys_info.items() if np_l > 1)
    if not looped_phys:
        return {"layer_map": lmap, "looped_phys": [], "layers": {}, "regions": {}}

    max_p = max(phys_info[p][0] for p in looped_phys)
    pass_pairs = [(a, b) for a in range(max_p) for b in range(a + 1, max_p)]

    req_list = sorted(set(req_ids))
    per_prompt = _collect_per_prompt_hist(trace.routes, n_expert, req_list, phase_filter=phase_filter)
    active_reqs = [rid for rid in req_list if rid in per_prompt]
    n_prompts = len(active_reqs)

    # Pre-stack per-prompt counts into dense arrays: mat[phys][p] shape (n_prompts, n_expert)
    mat: Dict[int, Dict[int, np.ndarray]] = {}
    for phys in looped_phys:
        np_l = phys_info[phys][0]
        mat[phys] = {}
        for p in range(np_l):
            m = np.zeros((n_prompts, n_expert), dtype=np.float64)
            for i, rid in enumerate(active_reqs):
                arr = per_prompt[rid].get(phys, {}).get(p)
                if arr is not None:
                    m[i] = arr
            mat[phys][p] = m

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_prompts, size=(n_boot, n_prompts)) if n_prompts > 0 else np.zeros((0, 0), dtype=np.int64)

    def _pair_metrics(ca: np.ndarray, cb: np.ndarray) -> dict:
        t8a, t8b = _top_k_set(ca, 8), _top_k_set(cb, 8)
        t16a, t16b = _top_k_set(ca, 16), _top_k_set(cb, 16)
        t32a, t32b = _top_k_set(ca, 32), _top_k_set(cb, 32)
        return {
            "top8_shared": len(t8a & t8b),
            "top16_shared": len(t16a & t16b),
            "top32_shared": len(t32a & t32b),
            "top32_jaccard": len(t32a & t32b) / max(1, len(t32a | t32b)),
            "spearman": _spearman_rho(ca, cb),
            "tvd": _tvd(ca, cb),
            "jsd_bits": _jsd_bits(ca, cb),
        }

    layer_results: Dict[int, dict] = {}
    for phys in looped_phys:
        np_l, eb = phys_info[phys]
        pooled_by_pass = {p: mat[phys][p].sum(axis=0) for p in range(np_l)}
        pair_res = {}
        for a, b in pass_pairs:
            if b >= np_l:
                continue
            pt = _pair_metrics(pooled_by_pass[a], pooled_by_pass[b])
            # Bootstrap by prompt
            b_top32 = []
            b_jacc = []
            b_jsd = []
            b_tvd = []
            b_rho = []
            if n_prompts >= 2:
                # Vectorized bootstrap across all n_boot draws at once (identical tie-breaking to _top_k_set)
                ma = mat[phys][a]  # (n_prompts, n_expert)
                mb = mat[phys][b]
                # boot_indices: (n_boot, n_prompts) -> sums: (n_boot, n_expert)
                sa = ma[boot_indices].sum(axis=1)
                sb = mb[boot_indices].sum(axis=1)
                # TVD and JSD vectorized
                sum_a = np.maximum(sa.sum(axis=1, keepdims=True), 1e-30)
                sum_b = np.maximum(sb.sum(axis=1, keepdims=True), 1e-30)
                pa = sa / sum_a
                pb = sb / sum_b
                b_tvd = (0.5 * np.abs(pa - pb).sum(axis=1)).tolist()
                pm = 0.5 * (pa + pb)
                with np.errstate(divide="ignore", invalid="ignore"):
                    la = np.where(pa > 0.0, pa * np.log2(np.where(pa > 0.0, pa / pm, 1.0)), 0.0)
                    lb = np.where(pb > 0.0, pb * np.log2(np.where(pb > 0.0, pb / pm, 1.0)), 0.0)
                b_jsd = (0.5 * (la.sum(axis=1) + lb.sum(axis=1))).tolist()
                # Exact top-32 overlap & Spearman per bootstrap draw
                eps_tie = np.arange(n_expert, dtype=np.float64) * 1e-9
                sa_key = np.where(sa > 0.0, sa - eps_tie, -1.0)
                sb_key = np.where(sb > 0.0, sb - eps_tie, -1.0)
                top_a = np.argpartition(-sa_key, min(32, n_expert - 1), axis=1)[:, :32]
                top_b = np.argpartition(-sb_key, min(32, n_expert - 1), axis=1)[:, :32]
                for b_idx in range(n_boot):
                    ta = {int(x) for x in top_a[b_idx] if sa[b_idx, x] > 0.0}
                    tb = {int(x) for x in top_b[b_idx] if sb[b_idx, x] > 0.0}
                    sh = len(ta & tb)
                    b_top32.append(sh)
                    b_jacc.append(sh / max(1, len(ta | tb)))
                # Exact average-rank Spearman across all n_boot draws
                ra = _rankdata_2d(sa)
                rb = _rankdata_2d(sb)
                ra -= ra.mean(axis=1, keepdims=True)
                rb -= rb.mean(axis=1, keepdims=True)
                denom = np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)
                b_rho = np.where(denom > 0.0, (ra * rb).sum(axis=1) / np.maximum(denom, 1e-30), 0.0).tolist()
            def ci(vals: List[float]) -> Tuple[float, float]:
                if not vals:
                    return (0.0, 0.0)
                return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
            pair_res[f"p{a}_p{b}"] = {
                **pt,
                "top32_shared_ci95": ci(b_top32),
                "top32_jaccard_ci95": ci(b_jacc),
                "jsd_bits_ci95": ci(b_jsd),
                "tvd_ci95": ci(b_tvd),
                "spearman_ci95": ci(b_rho),
            }

        # Unique experts & unique bytes across passes (top-32 union & active experts)
        top32_sets = [_top_k_set(pooled_by_pass[p], 32) for p in range(np_l)]
        top32_union = set().union(*top32_sets)
        top32_inter = set.intersection(*top32_sets)
        active_sets = [set(int(i) for i in np.where(pooled_by_pass[p] > 0)[0]) for p in range(np_l)]
        active_union = set().union(*active_sets)
        # Bootstrap top-32 union unique bytes ratio
        b_union = []
        if n_prompts >= 2:
            eps_tie = np.arange(n_expert, dtype=np.float64) * 1e-9
            tops_by_p = []
            sums_by_p = []
            for p in range(np_l):
                sp = mat[phys][p][boot_indices].sum(axis=1)
                sp_key = np.where(sp > 0.0, sp - eps_tie, -1.0)
                tops_by_p.append(np.argpartition(-sp_key, min(32, n_expert - 1), axis=1)[:, :32])
                sums_by_p.append(sp)
            for b_idx in range(n_boot):
                u = set()
                for p in range(np_l):
                    sp = sums_by_p[p]
                    for x in tops_by_p[p][b_idx]:
                        if sp[b_idx, x] > 0.0:
                            u.add(int(x))
                b_union.append(len(u))
        layer_results[phys] = {
            "phys_layer": phys,
            "n_passes": np_l,
            "expert_bytes": eb,
            "pairs": pair_res,
            "top32_union_experts": len(top32_union),
            "top32_union_ci95": (
                (float(np.percentile(b_union, 2.5)), float(np.percentile(b_union, 97.5))) if b_union else (0.0, 0.0)
            ),
            "top32_inter_all_passes": len(top32_inter),
            "top32_union_mib": len(top32_union) * eb / (1024.0 * 1024.0),
            "top32_single_pass_mib": 32 * eb / (1024.0 * 1024.0),
            "top32_unique_bytes_expansion": len(top32_union) / 32.0,
            "active_experts_by_pass": [len(s) for s in active_sets],
            "active_union_experts": len(active_union),
            "active_union_mib": len(active_union) * eb / (1024.0 * 1024.0),
            "active_sum_pass_mib": sum(len(s) for s in active_sets) * eb / (1024.0 * 1024.0),
        }

    # Region summary: entrance (first 1 and first 2 looped layers), interior, exit (last 1 and last 2)
    lo, hi = looped_phys[0], looped_phys[-1]
    region_defs = {
        "entrance_first1": [lo],
        "entrance_first2": [p for p in looped_phys[:2]],
        "interior": [p for p in looped_phys[1:-1]],
        "exit_last2": [p for p in looped_phys[-2:]],
        "exit_last1": [hi],
        "all_looped": list(looped_phys),
    }
    first_last_key = f"p0_p{max_p - 1}"
    regions: Dict[str, dict] = {}
    for rname, rlayers in region_defs.items():
        if not rlayers:
            continue
        regions[rname] = {
            "layers": rlayers,
            "mean_top32_first_last": float(np.mean([layer_results[p]["pairs"][first_last_key]["top32_shared"] for p in rlayers])),
            "mean_top32_jacc_first_last": float(np.mean([layer_results[p]["pairs"][first_last_key]["top32_jaccard"] for p in rlayers])),
            "mean_jsd_first_last": float(np.mean([layer_results[p]["pairs"][first_last_key]["jsd_bits"] for p in rlayers])),
            "mean_tvd_first_last": float(np.mean([layer_results[p]["pairs"][first_last_key]["tvd"] for p in rlayers])),
            "mean_spearman_first_last": float(np.mean([layer_results[p]["pairs"][first_last_key]["spearman"] for p in rlayers])),
            "mean_top32_union": float(np.mean([layer_results[p]["top32_union_experts"] for p in rlayers])),
            "mean_top32_expansion": float(np.mean([layer_results[p]["top32_unique_bytes_expansion"] for p in rlayers])),
        }

    return {
        "layer_map": lmap,
        "n_prompts": n_prompts,
        "n_boot": n_boot,
        "looped_phys": looped_phys,
        "pass_pairs": [f"p{a}_p{b}" for a, b in pass_pairs],
        "layers": layer_results,
        "regions": regions,
    }


def write_heatmap_svg(analysis: dict, out_svg: Path, title: str) -> None:
    """Write a clean, dependency-free SVG layer-by-pass overlap & drift heatmap."""
    looped = analysis["looped_phys"]
    if not looped:
        return
    pairs = analysis["pass_pairs"]
    cols = []
    for pk in pairs:
        cols.append((f"{pk} top32", pk, "top32_shared", 32.0, False))
    for pk in pairs:
        cols.append((f"{pk} JSD", pk, "jsd_bits", 0.5, True))
    cols.append(("Union32", None, "top32_union_experts", 32.0 * analysis["layer_map"]["max_passes"], True))

    cell_w = 88
    cell_h = 26
    left_m = 72
    top_m = 62
    title_x = 16
    grid_w = left_m + len(cols) * cell_w + 24
    title_w = title_x + int(math.ceil(len(title) * 8.8)) + 24
    width = max(grid_w, title_w)
    height = top_m + len(looped) * cell_h + 36
    safe_title = html.escape(title)

    def color_for(val: float, vmax: float, invert: bool) -> str:
        t = max(0.0, min(1.0, val / max(1e-9, vmax)))
        if invert:
            # light cream -> deep red/orange for higher divergence
            r = int(252 - 55 * t)
            g = int(244 - 180 * t)
            b = int(225 - 185 * t)
        else:
            # low overlap warm coral -> high overlap deep teal
            r = int(240 - 205 * t)
            g = int(120 + 60 * t)
            b = int(95 + 85 * t)
        return f"rgb({r},{g},{b})"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{title_x}" y="26" font-family="monospace" font-size="14" font-weight="bold" fill="#111111">{safe_title}</text>',
    ]
    for ci, (cname, _, _, _, _) in enumerate(cols):
        cx = left_m + ci * cell_w + cell_w // 2
        lines.append(
            f'<text x="{cx}" y="48" text-anchor="middle" font-family="monospace" font-size="11" fill="#222222">{cname}</text>'
        )

    for ri, phys in enumerate(looped):
        ry = top_m + ri * cell_h
        ld = analysis["layers"][phys]
        lines.append(
            f'<text x="{left_m - 8}" y="{ry + 17}" text-anchor="end" font-family="monospace" font-size="11" fill="#111111">blk.{phys}</text>'
        )
        for ci, (_, pk, metric, vmax, invert) in enumerate(cols):
            cx = left_m + ci * cell_w
            val = float(ld["pairs"][pk][metric]) if pk is not None else float(ld[metric])
            fill = color_for(val, vmax, invert)
            txt = f"{val:.3f}" if metric == "jsd_bits" else f"{int(round(val))}"
            lines.append(f'<rect x="{cx}" y="{ry}" width="{cell_w - 2}" height="{cell_h - 2}" fill="{fill}" stroke="#ffffff" stroke-width="1"/>')
            lines.append(
                f'<text x="{cx + cell_w // 2}" y="{ry + 17}" text-anchor="middle" font-family="monospace" font-size="11" fill="#111111">{txt}</text>'
            )

    lines.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines) + "\n", encoding="utf-8")
