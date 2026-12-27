#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Selection-aware metrics and deterministic reference fixtures for LIGHTNING_INDEXER v2."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from struct import pack, unpack
from typing import Any, Sequence


def f16_round(x: float) -> float:
    """Round a Python float to IEEE-754 binary16 (round-to-nearest-even)."""
    return unpack("<e", pack("<e", float(x)))[0]


def f32_round(x: float) -> float:
    """Round a Python float to IEEE-754 binary32 (round-to-nearest-even)."""
    return unpack("<f", pack("<f", float(x)))[0]


def ggml_top_k_f2ui(x: float) -> int:
    """Exact Python equivalent of ggml_top_k_f2ui() in bellows-llama argsort.metal."""
    f32 = f32_round(x)
    y = unpack("<I", pack("<f", f32))[0]
    ax = y & 0x7FFFFFFF
    if ax > 0x7F800000:
        return 0  # NaN sorts below -INFINITY
    if ax == 0:
        return 0x80000000  # canonicalize -0.0f to +0.0f
    if (y & 0x80000000) != 0:
        return y ^ 0xFFFFFFFF
    return y | 0x80000000


def stable_cpu_top_k(scores: Sequence[float], k: int, *, use_f32_key: bool = True) -> list[int]:
    """Deterministic stable top-K matching ggml_top_k (descending score, lowest index breaks ties)."""
    n = len(scores)
    if k <= 0 or n == 0:
        return []
    k_take = min(k, n)
    if use_f32_key:
        order = sorted(range(n), key=lambda i: (-ggml_top_k_f2ui(scores[i]), i))
    else:
        def _fp64_key(i: int) -> tuple[int, float, int]:
            v = float(scores[i])
            if math.isnan(v):
                return (1, 0.0, i)
            return (0, -(0.0 if v == 0.0 else v), i)
        order = sorted(range(n), key=_fp64_key)
    return order[:k_take]


def build_combined_mask(base_mask: Sequence[float], selected_ids: Sequence[int]) -> list[float]:
    """Exact model of kernel_top_k_mask_fill + kernel_top_k_mask (misc.metal)."""
    n_kv = len(base_mask)
    out = [float("-inf")] * n_kv
    for idx in selected_ids:
        if 0 <= idx < n_kv:
            out[idx] = float(base_mask[idx])
    return out


def _is_neg_inf(x: float) -> bool:
    return math.isinf(x) and x < 0.0


@dataclass(frozen=True)
class RowSelectionMetrics:
    valid_count: int
    k_eff: int
    row_kind: str  # "empty", "underfilled", "full"
    strict_overlap: float
    tie_aware_recall: float
    non_tied_substitutions: int
    tie_only_changed: bool
    non_tied_changed: bool
    changed: bool
    unique_dropped: int
    unique_added: int
    regret: float
    boundary_gap: float | None
    duplicates: int
    invalid_ids: int
    masked_leaks: int
    forbidden_mask_leaks: int


def evaluate_row_selection(
    ref_scores: Sequence[float],
    base_mask: Sequence[float],
    cand_selected_ids: Sequence[int],
    k: int,
    *,
    cand_combined_mask: Sequence[float] | None = None,
) -> RowSelectionMetrics:
    """Evaluate a single row's top-K selection against exact reference scores on valid keys."""
    n_kv = len(ref_scores)
    if len(base_mask) != n_kv:
        raise ValueError(f"mask length {len(base_mask)} != score length {n_kv}")

    valid_indices = [i for i in range(n_kv) if not _is_neg_inf(float(base_mask[i]))]
    valid_set = set(valid_indices)
    valid_count = len(valid_indices)
    k_eff = min(k, valid_count)

    if valid_count == 0:
        row_kind = "empty"
    elif valid_count < k:
        row_kind = "underfilled"
    else:
        row_kind = "full"

    # Audit candidate IDs for bounds, duplicates, excess slots, and masked leaks
    k_slot_limit = min(k, n_kv) if k > 0 else 0
    seen: set[int] = set()
    duplicates = 0
    invalid_ids = max(0, len(cand_selected_ids) - k_slot_limit)
    masked_in_sel = 0
    cand_valid_list: list[int] = []
    for raw_id in cand_selected_ids[:k_slot_limit]:
        idx = int(raw_id)
        if idx < 0 or idx >= n_kv:
            invalid_ids += 1
            continue
        if idx in seen:
            duplicates += 1
            continue
        seen.add(idx)
        if idx in valid_set:
            cand_valid_list.append(idx)
        else:
            masked_in_sel += 1

    # When valid_count >= k, selecting any masked key wastes a top-K slot (masked leak).
    # When valid_count < k, ggml_top_k still emits min(k, n_kv) indices, so up to (min(k, n_kv) - valid_count)
    # masked positions may appear in the raw index vector as long as they remain -inf in the combined mask.
    expected_masked_slots = max(0, min(k, n_kv) - valid_count)
    masked_leaks = max(0, masked_in_sel - expected_masked_slots)

    # Verify combined mask keeps all forbidden (-inf) positions hidden
    eff_mask = (
        list(cand_combined_mask)
        if cand_combined_mask is not None
        else build_combined_mask(base_mask, cand_selected_ids)
    )
    forbidden_mask_leaks = 0
    for i in range(n_kv):
        if _is_neg_inf(float(base_mask[i])) and not _is_neg_inf(float(eff_mask[i])):
            forbidden_mask_leaks += 1

    if k_eff == 0:
        return RowSelectionMetrics(
            valid_count=0,
            k_eff=0,
            row_kind=row_kind,
            strict_overlap=1.0,
            tie_aware_recall=1.0,
            non_tied_substitutions=0,
            tie_only_changed=False,
            non_tied_changed=False,
            changed=False,
            unique_dropped=0,
            unique_added=0,
            regret=0.0,
            boundary_gap=None,
            duplicates=duplicates,
            invalid_ids=invalid_ids,
            masked_leaks=masked_leaks,
            forbidden_mask_leaks=forbidden_mask_leaks,
        )

    # Sort valid keys by exact reference score descending (NaN sorts below -inf), lowest index breaks ties
    def _ref_desc_key(i: int) -> tuple[int, float, int]:
        v = float(ref_scores[i])
        if math.isnan(v):
            return (1, 0.0, i)
        return (0, -(0.0 if v == 0.0 else v), i)

    valid_sorted = sorted(valid_indices, key=_ref_desc_key)
    ref_canon_list = valid_sorted[:k_eff]
    ref_canon_set = set(ref_canon_list)
    cutoff_val = float(ref_scores[valid_sorted[k_eff - 1]])
    boundary_gap: float | None = (
        float(ref_scores[valid_sorted[k_eff - 1]]) - float(ref_scores[valid_sorted[k_eff]])
        if valid_count > k_eff
        else None
    )

    strict_above = {
        i for i in valid_indices if not math.isnan(float(ref_scores[i])) and (math.isnan(cutoff_val) or float(ref_scores[i]) > cutoff_val)
    }
    tied_set = {
        i for i in valid_indices if (math.isnan(cutoff_val) and math.isnan(float(ref_scores[i]))) or (not math.isnan(cutoff_val) and float(ref_scores[i]) == cutoff_val)
    }

    cand_valid_set = set(cand_valid_list[:k_eff]) if len(cand_valid_list) > k_eff else set(cand_valid_list)

    strict_overlap = len(cand_valid_set & ref_canon_set) / float(k_eff)
    tie_slots = k_eff - len(strict_above)
    tie_aware_hits = len(cand_valid_set & strict_above) + min(tie_slots, len(cand_valid_set & tied_set))
    tie_aware_recall = tie_aware_hits / float(k_eff)
    non_tied_substitutions = k_eff - tie_aware_hits

    dropped = ref_canon_set - cand_valid_set
    added = cand_valid_set - ref_canon_set
    changed = bool(dropped or added)
    non_tied_changed = non_tied_substitutions > 0
    tie_only_changed = changed and not non_tied_changed

    if not dropped and not added:
        regret = 0.0
    else:
        dropped_mass = sum(float(ref_scores[i]) for i in dropped if not math.isnan(float(ref_scores[i])))
        added_mass = sum(float(ref_scores[i]) for i in added if not math.isnan(float(ref_scores[i])))
        regret = max(0.0, dropped_mass - added_mass)

    return RowSelectionMetrics(
        valid_count=valid_count,
        k_eff=k_eff,
        row_kind=row_kind,
        strict_overlap=strict_overlap,
        tie_aware_recall=tie_aware_recall,
        non_tied_substitutions=non_tied_substitutions,
        tie_only_changed=tie_only_changed,
        non_tied_changed=non_tied_changed,
        changed=changed,
        unique_dropped=len(dropped),
        unique_added=len(added),
        regret=regret,
        boundary_gap=boundary_gap,
        duplicates=duplicates,
        invalid_ids=invalid_ids,
        masked_leaks=masked_leaks,
        forbidden_mask_leaks=forbidden_mask_leaks,
    )


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def aggregate_row_metrics(rows: Sequence[RowSelectionMetrics]) -> dict[str, Any]:
    """Aggregate per-row selection metrics into a judge-compatible summary dictionary."""
    n = len(rows)
    if n == 0:
        raise ValueError("empty row metrics list")

    empty_rows = sum(1 for r in rows if r.row_kind == "empty")
    underfilled_rows = sum(1 for r in rows if r.row_kind == "underfilled")
    full_rows = sum(1 for r in rows if r.row_kind == "full")
    active_rows = [r for r in rows if r.k_eff > 0]

    gaps = sorted(r.boundary_gap for r in rows if r.boundary_gap is not None)
    near_tie_bins = {
        "eq_0": sum(1 for g in gaps if g == 0.0),
        "le_1e6": sum(1 for g in gaps if 0.0 < g <= 1e-6),
        "le_1e4": sum(1 for g in gaps if 1e-6 < g <= 1e-4),
        "le_1e2": sum(1 for g in gaps if 1e-4 < g <= 1e-2),
        "gt_1e2": sum(1 for g in gaps if g > 1e-2),
    }
    gap_summary = (
        {
            "count": len(gaps),
            "min": gaps[0],
            "p10": _quantile(gaps, 0.10),
            "median": _quantile(gaps, 0.50),
            "p90": _quantile(gaps, 0.90),
            "max": gaps[-1],
        }
        if gaps
        else {"count": 0, "min": None, "p10": None, "median": None, "p90": None, "max": None}
    )

    non_tied_rows = sum(1 for r in rows if r.non_tied_changed)
    tie_only_rows = sum(1 for r in rows if r.tie_only_changed)
    changed_rows = sum(1 for r in rows if r.changed)

    denom = float(len(active_rows)) if active_rows else 1.0
    return {
        "rows_total": n,
        "empty_rows": empty_rows,
        "underfilled_rows": underfilled_rows,
        "full_rows": full_rows,
        "min_strict_overlap": min((r.strict_overlap for r in active_rows), default=1.0),
        "mean_strict_overlap": sum(r.strict_overlap for r in active_rows) / denom if active_rows else 1.0,
        "min_tie_aware_recall": min((r.tie_aware_recall for r in active_rows), default=1.0),
        "mean_tie_aware_recall": sum(r.tie_aware_recall for r in active_rows) / denom if active_rows else 1.0,
        "non_tied_substitutions": sum(r.non_tied_substitutions for r in rows),
        "rows_with_non_tied_sub": non_tied_rows,
        "non_tied_changed_row_fraction": non_tied_rows / float(n),
        "tie_only_changed_row_fraction": tie_only_rows / float(n),
        "changed_row_fraction": changed_rows / float(n),
        "total_unique_dropped": sum(r.unique_dropped for r in rows),
        "total_unique_added": sum(r.unique_added for r in rows),
        "mean_regret": sum(r.regret for r in active_rows) / denom if active_rows else 0.0,
        "max_regret": max((r.regret for r in active_rows), default=0.0),
        "boundary_gap": gap_summary,
        "near_tie_bins": near_tie_bins,
        "duplicates": sum(r.duplicates for r in rows),
        "invalid_ids": sum(r.invalid_ids for r in rows),
        "masked_leaks": sum(r.masked_leaks for r in rows),
        "forbidden_mask_leaks": sum(r.forbidden_mask_leaks for r in rows),
    }


def build_rank_flip_cpu_vectors() -> dict[str, list[float]]:
    """Mandatory KDA-1 public counterexample vectors (DK=128, exact in both FP16 and FP32)."""
    q = [33.0 / 32.0] + [1.0] * 7 + [0.0] * 120
    key_a = [129.0 / 128.0] + [0.0] * 127
    key_b = [0.0, 133.0 / 128.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 8192.0] + [0.0] * 121
    leader = [0.0, 2.0] + [0.0] * 126
    return {"q": q, "a": key_a, "b": key_b, "leader": leader}


def cpu_reference_dot(q: Sequence[float], key: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(q, key))


def cpu_packed_c05_dot(q: Sequence[float], key: Sequence[float]) -> float:
    """CPU model of candidate 05's 3-half2 (6-element) packed half2 FMA + FP32 flush loop."""
    total = 0.0
    for chunk in range(4):
        base = chunk * 32
        for start in range(base, base + 30, 6):
            lanes = [0.0, 0.0]
            for i in range(start, start + 6):
                j = i % 2
                lanes[j] = f16_round(f16_round(q[i]) * f16_round(key[i]) + lanes[j])
            total = f32_round(total + f16_round(lanes[0] + lanes[1]))
        # Final 2 elements (half2 s=15) of each 32-element chunk
        p0 = f16_round(f16_round(q[base + 30]) * f16_round(key[base + 30]))
        p1 = f16_round(f16_round(q[base + 31]) * f16_round(key[base + 31]))
        total = f32_round(total + f16_round(p0 + p1))
    return total


def run_rank_flip_cpu_model_check(n_kv: int = 65536, top_k: int = 2048) -> dict[str, Any]:
    """Run the full 65,536-key single-row CPU model for the mandatory rank-flip fixture."""
    vecs = build_rank_flip_cpu_vectors()
    q, key_a, key_b, leader = vecs["q"], vecs["a"], vecs["b"], vecs["leader"]
    ref_leader = cpu_reference_dot(q, leader)
    ref_a = cpu_reference_dot(q, key_a)
    ref_b = cpu_reference_dot(q, key_b)
    pk_leader = cpu_packed_c05_dot(q, leader)
    pk_a = cpu_packed_c05_dot(q, key_a)
    pk_b = cpu_packed_c05_dot(q, key_b)

    ref_scores = [0.0] * n_kv
    pk_scores = [0.0] * n_kv
    for i in range(top_k - 1):
        ref_scores[i] = ref_leader
        pk_scores[i] = pk_leader
    ref_scores[top_k - 1] = ref_a
    pk_scores[top_k - 1] = pk_a
    ref_scores[top_k] = ref_b
    pk_scores[top_k] = pk_b

    mask = [0.0] * n_kv
    ref_ids = stable_cpu_top_k(ref_scores, top_k, use_f32_key=True)
    pk_ids = stable_cpu_top_k(pk_scores, top_k, use_f32_key=True)

    err_sq = (pk_a - ref_a) ** 2 + (pk_b - ref_b) ** 2
    ref_sq = (top_k - 1) * (ref_leader ** 2) + ref_a ** 2 + ref_b ** 2
    nmse = err_sq / ref_sq

    row_m = evaluate_row_selection(ref_scores, mask, pk_ids, top_k)
    return {
        "ref_leader": ref_leader,
        "ref_a": ref_a,
        "ref_b": ref_b,
        "packed_leader": pk_leader,
        "packed_a": pk_a,
        "packed_b": pk_b,
        "nmse": nmse,
        "ref_has_a": (top_k - 1) in ref_ids,
        "ref_has_b": top_k in ref_ids,
        "packed_has_a": (top_k - 1) in pk_ids,
        "packed_has_b": top_k in pk_ids,
        "selection": asdict(row_m),
    }
