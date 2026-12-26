# SPDX-License-Identifier: Apache-2.0
# Adapted from NVlabs/kda (engine/skills/engine-checklist/tools/kllib.py)
# for bellows llama-server top-K logprob validation.
"""Top-K coarse KL divergence, JS divergence, and TV lower bounds for LLM logit audits."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


EPS_TAIL = 1e-12
EPS_UNBOUNDED_WARN = 1e-5
MAX_SIMPLEX_EXCESS = 1.01
ZERO_LOGPROB = -1e9
LOGPROB_DIFF_FLOOR = -1e6


@dataclass(frozen=True)
class TokenDist:
    """Single-position top-K logprob distribution from llama-server or OpenAI API."""

    chosen_key: str
    chosen_id: int | None
    chosen_token: str
    chosen_logprob: float | None
    top_logprobs: dict[str, float]


@dataclass(frozen=True)
class StepDivergence:
    step: int
    kl_pq: float
    kl_qp: float
    js: float
    tv: float
    tv_union_lb: float
    top1_match: bool
    chosen_match: bool
    ref_top1: str
    cand_top1: str
    overlap_count: int
    overlap_ratio: float
    mass_p_inter: float
    mass_q_inter: float
    max_abs_logprob_diff: float | None
    unbounded_tail: bool


@dataclass(frozen=True)
class SequenceReport:
    prompt_id: str
    n_steps: int
    compared_steps: int
    step_count_mismatch: bool
    mean_kl: float
    median_kl: float
    p95_kl: float
    p99_kl: float
    max_kl: float
    mean_kl_qp: float
    mean_js: float
    mean_tv: float
    max_tv: float
    max_tv_union_lb: float
    top1_match_rate: float
    chosen_match_rate: float
    first_top1_mismatch: int | None
    first_chosen_mismatch: int | None
    min_mass_covered: float
    max_abs_logprob_diff: float | None
    unbounded_tail_steps: int
    steps: list[StepDivergence]

    def to_dict(self, include_steps: bool = True) -> dict[str, Any]:
        d = asdict(self)
        if not include_steps:
            d.pop("steps", None)
        return d


@dataclass(frozen=True)
class KlThresholds:
    max_mean_kl: float = 0.005
    max_p99_kl: float = 0.05
    max_kl: float = 0.25
    max_tv: float = 0.05
    min_top1_match: float = 0.90


@dataclass(frozen=True)
class XtfStepMetrics:
    """Single-step cross-teacher-forcing metrics: baseline scoring candidate's generated token."""

    step: int
    cand_key: str
    base_top1: str
    top1_hit: bool
    in_base_topk: bool
    base_nll: float
    nll_is_lower_bound: bool
    cand_self_nll: float | None
    nll_delta: float | None
    regret_nll: float


def canonical_token_key(entry: dict[str, Any]) -> tuple[str, int | None, str]:
    """Use exact llama-server integer token ID when available to avoid UTF-8/BPE collisions."""
    tok_id = entry.get("id")
    tok_str = str(entry.get("token", ""))
    if tok_id is not None and isinstance(tok_id, int) and not isinstance(tok_id, bool):
        return f"id:{tok_id}", tok_id, tok_str
    return f"tok:{tok_str}", None, tok_str


def _parse_logprob_value(raw: Any, key: str) -> float:
    """Parse a logprob value; treat JSON null or -inf as zero-probability floor, reject NaN/+inf."""
    if raw is None:
        return ZERO_LOGPROB
    lp = float(raw)
    if math.isnan(lp) or (math.isinf(lp) and lp > 0.0):
        raise ValueError(f"invalid logprob for {key}: {lp}")
    if math.isinf(lp) and lp < 0.0:
        return ZERO_LOGPROB
    return lp


def _parse_prob_list(items: list[dict[str, Any]]) -> list[TokenDist]:
    out: list[TokenDist] = []
    for item in items:
        ckey, cid, ctok = canonical_token_key(item)
        clogp: float | None = None
        if "logprob" in item:
            clogp = _parse_logprob_value(item.get("logprob"), ckey)
        elif "prob" in item and item.get("prob") is not None:
            p = float(item["prob"])
            if not math.isfinite(p) or p < 0.0:
                raise ValueError(f"invalid prob for {ckey}: {p}")
            clogp = math.log(p) if p > 0.0 else ZERO_LOGPROB

        top_raw = item.get("top_logprobs")
        use_prob = False
        if top_raw is None and "top_probs" in item:
            top_raw = item["top_probs"]
            use_prob = True

        top_map: dict[str, float] = {}
        if isinstance(top_raw, list):
            for entry in top_raw:
                k, _eid, _etok = canonical_token_key(entry)
                if use_prob:
                    val = float(entry["prob"])
                    if not math.isfinite(val) or val < 0.0:
                        raise ValueError(f"invalid prob for {k}: {val}")
                    lp = math.log(val) if val > 0.0 else ZERO_LOGPROB
                else:
                    lp = _parse_logprob_value(entry.get("logprob"), k)
                # Keep largest logprob if duplicate token string appears in non-ID mode.
                if k not in top_map or lp > top_map[k]:
                    top_map[k] = lp
        elif isinstance(top_raw, dict):
            # Legacy OpenAI text completions format: {token_str: logprob}
            for k_str, lp_val in top_raw.items():
                lp = _parse_logprob_value(lp_val, k_str)
                top_map[f"tok:{k_str}"] = lp

        if not top_map and clogp is not None:
            top_map[ckey] = clogp

        out.append(
            TokenDist(
                chosen_key=ckey,
                chosen_id=cid,
                chosen_token=ctok,
                chosen_logprob=clogp,
                top_logprobs=top_map,
            )
        )
    return out


def extract_llama_completion_steps(response: dict[str, Any]) -> list[TokenDist]:
    """Extract per-step TokenDist list from llama-server /completion or OpenAI response JSON."""
    if "completion_probabilities" in response and isinstance(response["completion_probabilities"], list):
        return _parse_prob_list(response["completion_probabilities"])

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        lp_obj = choices[0].get("logprobs")
        if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
            return _parse_prob_list(lp_obj["content"])
        if isinstance(lp_obj, dict) and isinstance(lp_obj.get("top_logprobs"), list):
            tokens = lp_obj.get("tokens", [])
            tok_lps = lp_obj.get("token_logprobs", [])
            items = []
            for idx, top_d in enumerate(lp_obj["top_logprobs"]):
                items.append(
                    {
                        "token": tokens[idx] if idx < len(tokens) else "",
                        "logprob": tok_lps[idx] if idx < len(tok_lps) else None,
                        "top_logprobs": top_d or {},
                    }
                )
            return _parse_prob_list(items)

    raise ValueError("response contains no completion_probabilities or choices[0].logprobs")


def _top1_key(top_logprobs: dict[str, float]) -> str:
    if not top_logprobs:
        raise ValueError("empty top_logprobs distribution")
    return max(top_logprobs.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _probs_from_logprobs(top_logprobs: dict[str, float]) -> dict[str, float]:
    probs: dict[str, float] = {}
    total = 0.0
    for k, lp in top_logprobs.items():
        if not math.isfinite(lp):
            raise ValueError(f"non-finite logprob for {k}")
        if lp > 1e-3:
            raise ValueError(f"positive logprob > 1e-3 for {k}: {lp}")
        p = math.exp(min(0.0, lp))
        probs[k] = p
        total += p
    if total > MAX_SIMPLEX_EXCESS:
        raise ValueError(f"top-K probabilities sum to {total:.6f} > {MAX_SIMPLEX_EXCESS}")
    if total > 1.0:
        inv = 1.0 / total
        probs = {k: v * inv for k, v in probs.items()}
    return probs


def _kl_term(p: float, q: float) -> tuple[float, bool]:
    if p <= EPS_TAIL:
        return 0.0, False
    if q <= EPS_TAIL:
        return p * math.log(p / EPS_TAIL), (p > EPS_UNBOUNDED_WARN)
    return p * math.log(p / q), False


def compare_step(step: int, ref: TokenDist, cand: TokenDist) -> StepDivergence:
    """Compute exact data-processing coarse KL/JS/TV lower bounds over I union {OTHER}."""
    p_all = _probs_from_logprobs(ref.top_logprobs)
    q_all = _probs_from_logprobs(cand.top_logprobs)

    inter = sorted(set(p_all.keys()) & set(q_all.keys()))
    union = set(p_all.keys()) | set(q_all.keys())

    mass_p = sum(p_all[k] for k in inter)
    mass_q = sum(q_all[k] for k in inter)
    p_other = max(0.0, 1.0 - mass_p)
    q_other = max(0.0, 1.0 - mass_q)

    # Exact simplex buckets on partition I U {OTHER}
    p_vec = [p_all[k] for k in inter] + [p_other]
    q_vec = [q_all[k] for k in inter] + [q_other]

    kl_pq = 0.0
    kl_qp = 0.0
    js = 0.0
    tv_sum = 0.0
    unbounded = False

    for pv, qv in zip(p_vec, q_vec):
        t_pq, ub_pq = _kl_term(pv, qv)
        t_qp, ub_qp = _kl_term(qv, pv)
        kl_pq += t_pq
        kl_qp += t_qp
        unbounded = unbounded or ub_pq or ub_qp
        mv = 0.5 * (pv + qv)
        if mv > EPS_TAIL:
            if pv > EPS_TAIL:
                js += 0.5 * pv * math.log(pv / mv)
            if qv > EPS_TAIL:
                js += 0.5 * qv * math.log(qv / mv)
        tv_sum += abs(pv - qv)

    kl_pq = max(0.0, kl_pq)
    kl_qp = max(0.0, kl_qp)
    js = max(0.0, js)
    tv = 0.5 * tv_sum

    # Tighter TV lower bound using omitted-token K-th probability cap:
    # Any token outside S_Q has q(t) <= min_{u in S_Q} q(u) = q_min, and vice versa.
    p_min = min(p_all.values()) if p_all else 0.0
    q_min = min(q_all.values()) if q_all else 0.0
    l1_union_lb = 0.0
    for k in union:
        in_p = k in p_all
        in_q = k in q_all
        if in_p and in_q:
            l1_union_lb += abs(p_all[k] - q_all[k])
        elif in_p:
            l1_union_lb += max(0.0, p_all[k] - q_min)
        else:
            l1_union_lb += max(0.0, q_all[k] - p_min)
    tv_union_lb = max(tv, 0.5 * l1_union_lb)

    # Pinsker's inequality: D_KL(P||Q) >= 2 * TV(P, Q)^2 >= 2 * tv_union_lb^2 (in nats).
    # Guarantees even disjoint top-K distributions yield a strictly positive KL lower bound.
    pinsker_lb = 2.0 * tv_union_lb * tv_union_lb
    kl_pq = max(kl_pq, pinsker_lb)
    kl_qp = max(kl_qp, pinsker_lb)

    ref_top1 = _top1_key(ref.top_logprobs)
    cand_top1 = _top1_key(cand.top_logprobs)
    denom = min(len(p_all), len(q_all))
    overlap_ratio = (len(inter) / denom) if denom > 0 else 0.0
    max_lp_diff: float | None = (
        max(
            abs(
                max(ref.top_logprobs[k], LOGPROB_DIFF_FLOOR)
                - max(cand.top_logprobs[k], LOGPROB_DIFF_FLOOR)
            )
            for k in inter
        )
        if inter
        else None
    )

    return StepDivergence(
        step=step,
        kl_pq=kl_pq,
        kl_qp=kl_qp,
        js=js,
        tv=tv,
        tv_union_lb=tv_union_lb,
        top1_match=(ref_top1 == cand_top1),
        chosen_match=(ref.chosen_key == cand.chosen_key),
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        overlap_count=len(inter),
        overlap_ratio=overlap_ratio,
        mass_p_inter=mass_p,
        mass_q_inter=mass_q,
        max_abs_logprob_diff=max_lp_diff,
        unbounded_tail=unbounded,
    )


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def compare_sequence(
    prompt_id: str,
    ref_steps: list[TokenDist],
    cand_steps: list[TokenDist],
    *,
    stop_on_mismatch: bool = False,
) -> SequenceReport:
    n_common = min(len(ref_steps), len(cand_steps))
    if n_common == 0:
        raise ValueError(f"prompt {prompt_id}: zero steps to compare")

    divs: list[StepDivergence] = []
    first_top1_mismatch: int | None = None
    first_chosen_mismatch: int | None = None

    for idx in range(n_common):
        d = compare_step(idx, ref_steps[idx], cand_steps[idx])
        divs.append(d)
        if not d.top1_match and first_top1_mismatch is None:
            first_top1_mismatch = idx
        if not d.chosen_match and first_chosen_mismatch is None:
            first_chosen_mismatch = idx
        if stop_on_mismatch and not d.chosen_match:
            break

    kls = sorted(d.kl_pq for d in divs)
    n = len(divs)
    median = kls[n // 2] if n % 2 == 1 else 0.5 * (kls[n // 2 - 1] + kls[n // 2])
    finite_lp_diffs = [
        d.max_abs_logprob_diff
        for d in divs
        if d.max_abs_logprob_diff is not None and math.isfinite(d.max_abs_logprob_diff)
    ]
    step_count_mismatch = (
        (len(cand_steps) < len(ref_steps) and first_chosen_mismatch is None)
        if stop_on_mismatch
        else (len(ref_steps) != len(cand_steps))
    )

    return SequenceReport(
        prompt_id=prompt_id,
        n_steps=max(len(ref_steps), len(cand_steps)),
        compared_steps=n,
        step_count_mismatch=step_count_mismatch,
        mean_kl=sum(d.kl_pq for d in divs) / n,
        median_kl=median,
        p95_kl=_quantile(kls, 0.95),
        p99_kl=_quantile(kls, 0.99),
        max_kl=kls[-1],
        mean_kl_qp=sum(d.kl_qp for d in divs) / n,
        mean_js=sum(d.js for d in divs) / n,
        mean_tv=sum(d.tv for d in divs) / n,
        max_tv=max(d.tv for d in divs),
        max_tv_union_lb=max(d.tv_union_lb for d in divs),
        top1_match_rate=sum(1 for d in divs if d.top1_match) / n,
        chosen_match_rate=sum(1 for d in divs if d.chosen_match) / n,
        first_top1_mismatch=first_top1_mismatch,
        first_chosen_mismatch=first_chosen_mismatch,
        min_mass_covered=min(min(d.mass_p_inter, d.mass_q_inter) for d in divs),
        max_abs_logprob_diff=max(finite_lp_diffs) if finite_lp_diffs else None,
        unbounded_tail_steps=sum(1 for d in divs if d.unbounded_tail),
        steps=divs,
    )


def evaluate_xtf_step(step: int, base: TokenDist, cand: TokenDist) -> XtfStepMetrics:
    """Score candidate's chosen token under baseline's top-K distribution at the same prefix."""
    p_all = _probs_from_logprobs(base.top_logprobs)
    base_top1 = _top1_key(base.top_logprobs)
    ckey = cand.chosen_key
    top1_hit = ckey == base_top1
    in_base_topk = ckey in base.top_logprobs

    base_top1_lp = min(0.0, float(base.top_logprobs[base_top1]))
    base_top1_nll = max(0.0, -base_top1_lp)

    if in_base_topk:
        base_lp = min(0.0, float(base.top_logprobs[ckey]))
        base_nll = max(0.0, -base_lp)
        nll_is_lb = False
    else:
        p_min = min(p_all.values())
        p_rem = max(0.0, 1.0 - sum(p_all.values()))
        p_ub = max(EPS_TAIL, min(p_min, p_rem))
        base_nll = -math.log(p_ub)
        nll_is_lb = True

    cand_lp = cand.chosen_logprob if cand.chosen_logprob is not None else cand.top_logprobs.get(ckey)
    cand_self_nll: float | None = None
    nll_delta: float | None = None
    if cand_lp is not None and math.isfinite(float(cand_lp)):
        cand_self_nll = max(0.0, -min(0.0, float(cand_lp)))
        nll_delta = base_nll - cand_self_nll

    regret_nll = max(0.0, base_nll - base_top1_nll)
    return XtfStepMetrics(
        step=step,
        cand_key=ckey,
        base_top1=base_top1,
        top1_hit=top1_hit,
        in_base_topk=in_base_topk,
        base_nll=base_nll,
        nll_is_lower_bound=nll_is_lb,
        cand_self_nll=cand_self_nll,
        nll_delta=nll_delta,
        regret_nll=regret_nll,
    )


def quantile(sorted_vals: list[float], q: float) -> float:
    return _quantile(sorted_vals, q)


def aggregate_reports(
    reports: list[SequenceReport],
    thresholds: KlThresholds = KlThresholds(),
) -> dict[str, Any]:
    if not reports:
        raise ValueError("cannot aggregate empty report list")
    all_steps = [s for r in reports for s in r.steps]
    kls = sorted(s.kl_pq for s in all_steps)
    n = len(all_steps)
    mean_kl = sum(s.kl_pq for s in all_steps) / n
    p95_kl = _quantile(kls, 0.95)
    p99_kl = _quantile(kls, 0.99)
    max_kl = kls[-1]
    mean_tv = sum(s.tv for s in all_steps) / n
    max_tv = max(s.tv for s in all_steps)
    max_tv_union_lb = max(s.tv_union_lb for s in all_steps)
    top1_match_rate = sum(1 for s in all_steps if s.top1_match) / n
    chosen_match_rate = sum(1 for s in all_steps if s.chosen_match) / n
    min_mass_covered = min(min(s.mass_p_inter, s.mass_q_inter) for s in all_steps)

    failures: list[str] = []
    for r in reports:
        if r.step_count_mismatch:
            failures.append(
                f"prompt {r.prompt_id}: step count mismatch "
                f"(compared_steps={r.compared_steps} != n_steps={r.n_steps})"
            )
    if mean_kl > thresholds.max_mean_kl:
        failures.append(f"mean_kl={mean_kl:.6f} > {thresholds.max_mean_kl}")
    if p99_kl > thresholds.max_p99_kl:
        failures.append(f"p99_kl={p99_kl:.6f} > {thresholds.max_p99_kl}")
    if max_kl > thresholds.max_kl:
        failures.append(f"max_kl={max_kl:.6f} > {thresholds.max_kl}")
    eff_max_tv = max(max_tv, max_tv_union_lb)
    if eff_max_tv > thresholds.max_tv:
        failures.append(
            f"max_tv_lb={eff_max_tv:.6f} (coarse={max_tv:.6f}, union_lb={max_tv_union_lb:.6f}) "
            f"> {thresholds.max_tv}"
        )
    if top1_match_rate < thresholds.min_top1_match:
        failures.append(f"top1_match_rate={top1_match_rate:.4f} < {thresholds.min_top1_match}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "n_prompts": len(reports),
        "total_steps": n,
        "mean_kl": mean_kl,
        "p95_kl": p95_kl,
        "p99_kl": p99_kl,
        "max_kl": max_kl,
        "mean_tv": mean_tv,
        "max_tv": max_tv,
        "max_tv_union_lb": max_tv_union_lb,
        "top1_match_rate": top1_match_rate,
        "chosen_match_rate": chosen_match_rate,
        "min_mass_covered": min_mass_covered,
        "thresholds": asdict(thresholds),
        "prompts": [r.to_dict(include_steps=False) for r in reports],
    }
