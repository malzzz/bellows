#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Adapted from NVlabs/kda (engine/skills/engine-checklist/tools/kl_check.py)
# for bellows llama-server native /completion + /tokenize top-K KL validation.
"""Automated lossless top-K KL validation CLI for llama-server."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import http.client
import json
import math
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlparse

KL_DIR = Path(__file__).resolve().parent
if str(KL_DIR) not in sys.path:
    sys.path.insert(0, str(KL_DIR))

from kllib import (  # noqa: E402
    KlThresholds,
    TokenDist,
    XtfStepMetrics,
    aggregate_reports,
    compare_sequence,
    evaluate_xtf_step,
    extract_llama_completion_steps,
    quantile,
)


DEFAULT_PROMPTS = [
    {
        "id": "code_lru",
        "prompt": (
            "Write a concise C++17 LRU cache with O(1) get and put using std::list and "
            "std::unordered_map, explaining edge cases for capacity == 0.\n\n"
        ),
    },
    {
        "id": "math_proof",
        "prompt": (
            "Prove by induction that the sum of the first n odd positive integers equals n^2, "
            "and verify the base case and inductive step explicitly.\n\n"
        ),
    },
    {
        "id": "systems_tcp",
        "prompt": (
            "Explain why TCP uses a 3-way handshake and how TIME_WAIT prevents delayed duplicate "
            "segments from corrupting a subsequent connection on the same 4-tuple.\n\n"
        ),
    },
]


class LlamaServerClient:
    """Zero-dependency HTTP client for llama-server /props, /tokenize, and /completion."""

    def __init__(self, base_url: str, timeout: float = 120.0, api_key: str | None = None) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid base_url: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.prefix = parsed.path.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        conn_cls = (
            http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        )
        conn = conn_cls(self.host, self.port, timeout=self.timeout)
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
            conn.request(method, self.prefix + path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(
                    f"llama-server {method} {path} returned HTTP {resp.status}: "
                    f"{raw.decode('utf-8', 'replace')[:400]}"
                )
            return json.loads(raw)
        finally:
            conn.close()

    def props(self) -> dict[str, Any]:
        try:
            return self._request("GET", "/props")
        except Exception:
            return {}

    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = False) -> list[int]:
        res = self._request(
            "POST",
            "/tokenize",
            {"content": text, "add_special": add_special, "parse_special": parse_special},
        )
        toks = res.get("tokens")
        if not isinstance(toks, list) or not toks:
            raise RuntimeError(f"invalid /tokenize response: {res}")
        return [int(t) for t in toks]

    def complete(
        self,
        prompt: list[int] | str,
        *,
        n_predict: int,
        top_k_probs: int,
        seed: int = 42,
        cache_prompt: bool = False,
        ignore_eos: bool = True,
        id_slot: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "n_probs": top_k_probs,
            "post_sampling_probs": False,
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "seed": seed,
            "cache_prompt": cache_prompt,
            "ignore_eos": ignore_eos,
            "return_tokens": True,
            "stream": False,
        }
        if id_slot is not None:
            payload["id_slot"] = id_slot
        return self._request("POST", "/completion", payload)


def _serialize_step(d: TokenDist) -> dict[str, Any]:
    return asdict(d)


def _deserialize_step(obj: dict[str, Any]) -> TokenDist:
    return TokenDist(
        chosen_key=str(obj["chosen_key"]),
        chosen_id=obj.get("chosen_id"),
        chosen_token=str(obj.get("chosen_token", "")),
        chosen_logprob=obj.get("chosen_logprob"),
        top_logprobs={str(k): float(v) for k, v in obj["top_logprobs"].items()},
    )


def load_prompts(prompts_path: Path | None, inline_prompt: str | None) -> list[dict[str, Any]]:
    if inline_prompt is not None:
        return [{"id": "inline_0", "prompt": inline_prompt}]
    if prompts_path is None:
        return list(DEFAULT_PROMPTS)
    raw = json.loads(prompts_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        out = []
        for idx, item in enumerate(raw):
            if isinstance(item, str):
                out.append({"id": f"p{idx}", "prompt": item})
            elif isinstance(item, dict) and ("prompt" in item or "prompt_ids" in item):
                out.append({"id": str(item.get("id", f"p{idx}")), **item})
            else:
                raise ValueError(f"invalid prompt entry at index {idx}")
        return out
    raise ValueError("prompts JSON must be a list of strings or {id, prompt} objects")


def record_reference(
    client: LlamaServerClient,
    prompts: list[dict[str, Any]],
    *,
    n_predict: int,
    top_k_probs: int,
    seed: int = 42,
    add_special: bool = True,
) -> dict[str, Any]:
    if n_predict < 1:
        raise ValueError(f"n_predict must be >= 1, got {n_predict}")
    if top_k_probs < 1:
        raise ValueError(f"top_k_probs must be >= 1, got {top_k_probs}")
    if not prompts:
        raise ValueError("prompts list must be non-empty")
    props = client.props()
    traces: list[dict[str, Any]] = []
    for item in prompts:
        pid = str(item["id"])
        if "prompt_ids" in item:
            prompt_ids = [int(t) for t in item["prompt_ids"]]
        else:
            prompt_ids = client.tokenize(str(item["prompt"]), add_special=add_special)

        resp = client.complete(
            prompt_ids,
            n_predict=n_predict,
            top_k_probs=top_k_probs,
            seed=seed,
            cache_prompt=False,
            ignore_eos=True,
        )
        steps = extract_llama_completion_steps(resp)
        if not steps:
            raise RuntimeError(f"prompt {pid}: server returned 0 completion steps")
        gen_ids = [int(t) for t in resp.get("tokens", [])]
        if not gen_ids:
            gen_ids = [s.chosen_id for s in steps if s.chosen_id is not None]
        if len(gen_ids) != len(steps):
            raise RuntimeError(
                f"prompt {pid}: token count ({len(gen_ids)}) != completion_probabilities ({len(steps)})"
            )
        traces.append(
            {
                "id": pid,
                "prompt_ids": prompt_ids,
                "generated_ids": gen_ids,
                "steps": [_serialize_step(s) for s in steps],
                "timings": resp.get("timings", {}),
            }
        )

    return {
        "schema_version": "bellows.kl_trace.v1",
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_predict": n_predict,
        "top_k": top_k_probs,
        "seed": seed,
        "server_model": props.get("model_path") or props.get("model_alias") or "unknown",
        "traces": traces,
    }


def score_candidate(
    client: LlamaServerClient,
    ref_doc: dict[str, Any],
    *,
    mode: str = "decode",
    top_k_probs: int | None = None,
    extend_stride: int | None = None,
    id_slot: int | None = 0,
    thresholds: KlThresholds = KlThresholds(),
    include_steps: bool = False,
) -> dict[str, Any]:
    """Score a candidate llama-server against a recorded reference trace.

    Modes:
    - decode: teacher-forced prefix-stepped n_predict=1 with cache_prompt=true (tests prefill at
      step 0 and 1-token KV-cached decode at steps 1..N-1 with zero autoregressive drift).
    - extend: teacher-forced prefill/extend probes with cache_prompt=false at strided positions.
    - free: unconstrained greedy decode (n_predict=N, cache_prompt=false), reporting both full
      aligned comparison and exact-prefix divergence up to the first mismatch.
    """
    k_probs = int(ref_doc.get("top_k", 20) if top_k_probs is None else top_k_probs)
    if k_probs < 1:
        raise ValueError(f"top_k_probs must be >= 1, got {k_probs}")
    traces = ref_doc.get("traces")
    if not isinstance(traces, list) or not traces:
        raise ValueError("reference trace document contains no traces")
    seed = int(ref_doc.get("seed", 42))
    reports = []
    prefix_reports = []
    cache_reuse_hits = 0
    cache_reuse_checks = 0

    for trace in traces:
        pid = str(trace["id"])
        prompt_ids = [int(t) for t in trace["prompt_ids"]]
        gen_ids = [int(t) for t in trace["generated_ids"]]
        ref_steps = [_deserialize_step(s) for s in trace["steps"]]
        n = len(ref_steps)

        if mode == "decode":
            cand_steps: list[TokenDist] = []
            for idx in range(n):
                prefix = prompt_ids + gen_ids[:idx]
                resp = client.complete(
                    prefix,
                    n_predict=1,
                    top_k_probs=k_probs,
                    seed=seed,
                    cache_prompt=(idx > 0),
                    ignore_eos=True,
                    id_slot=id_slot,
                )
                if idx > 0:
                    cache_reuse_checks += 1
                    timings = resp.get("timings", {})
                    if int(timings.get("cache_n", 0)) >= len(prefix) - 1:
                        cache_reuse_hits += 1
                step_list = extract_llama_completion_steps(resp)
                if not step_list:
                    raise RuntimeError(f"prompt {pid} step {idx}: empty completion_probabilities")
                cand_steps.append(step_list[0])
            reports.append(compare_sequence(pid, ref_steps, cand_steps))

        elif mode == "extend":
            stride = extend_stride if extend_stride and extend_stride > 0 else max(1, n // 4)
            positions = sorted(set(list(range(0, n, stride)) + [n - 1]))
            sub_ref = [ref_steps[i] for i in positions]
            sub_cand: list[TokenDist] = []
            for pos in positions:
                prefix = prompt_ids + gen_ids[:pos]
                resp = client.complete(
                    prefix,
                    n_predict=1,
                    top_k_probs=k_probs,
                    seed=seed,
                    cache_prompt=False,
                    ignore_eos=True,
                    id_slot=id_slot,
                )
                step_list = extract_llama_completion_steps(resp)
                if not step_list:
                    raise RuntimeError(f"prompt {pid} extend pos {pos}: empty completion_probabilities")
                sub_cand.append(step_list[0])
            reports.append(compare_sequence(pid, sub_ref, sub_cand))

        elif mode == "free":
            resp = client.complete(
                prompt_ids,
                n_predict=n,
                top_k_probs=k_probs,
                seed=seed,
                cache_prompt=False,
                ignore_eos=True,
                id_slot=id_slot,
            )
            cand_steps = extract_llama_completion_steps(resp)
            reports.append(compare_sequence(pid, ref_steps, cand_steps))
            prefix_reports.append(compare_sequence(pid, ref_steps, cand_steps, stop_on_mismatch=True))
        else:
            raise ValueError(f"unsupported score mode: {mode!r}")

    agg = aggregate_reports(reports, thresholds=thresholds)
    agg["schema_version"] = "bellows.kl_score.v1"
    agg["scored_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    agg["mode"] = mode
    agg["top_k"] = k_probs
    agg["ref_model"] = ref_doc.get("server_model", "unknown")
    agg["cand_model"] = client.props().get("model_path") or "unknown"
    if mode == "decode" and cache_reuse_checks > 0:
        agg["kv_cache_reuse_rate"] = cache_reuse_hits / cache_reuse_checks
    if prefix_reports:
        agg["exact_prefix_summary"] = aggregate_reports(prefix_reports, thresholds=thresholds)
    if include_steps:
        agg["prompt_steps"] = {r.prompt_id: [asdict(s) for s in r.steps] for r in reports}
    return agg


def align_traces(
    ref_doc: dict[str, Any],
    cand_doc: dict[str, Any],
    *,
    stop_on_mismatch: bool = False,
    thresholds: KlThresholds = KlThresholds(),
) -> dict[str, Any]:
    cand_by_id = {str(t["id"]): t for t in cand_doc["traces"]}
    reports = []
    for ref_t in ref_doc["traces"]:
        pid = str(ref_t["id"])
        if pid not in cand_by_id:
            raise ValueError(f"prompt {pid!r} missing from candidate trace")
        cand_t = cand_by_id[pid]
        if ref_t.get("prompt_ids") != cand_t.get("prompt_ids"):
            raise ValueError(f"prompt {pid!r}: prompt_ids differ between ref and cand")
        ref_steps = [_deserialize_step(s) for s in ref_t["steps"]]
        cand_steps = [_deserialize_step(s) for s in cand_t["steps"]]
        reports.append(
            compare_sequence(pid, ref_steps, cand_steps, stop_on_mismatch=stop_on_mismatch)
        )
    agg = aggregate_reports(reports, thresholds=thresholds)
    agg["schema_version"] = "bellows.kl_align.v1"
    agg["stop_on_mismatch"] = stop_on_mismatch
    return agg


def xtf_score_candidate(
    base_client: LlamaServerClient,
    cand_doc: dict[str, Any],
    *,
    top_k_probs: int | None = None,
    cache_prompt: bool = True,
    id_slot: int | None = 0,
    thresholds: KlThresholds = KlThresholds(),
    max_mean_nll: float | None = None,
    include_steps: bool = False,
) -> dict[str, Any]:
    """Cross-teacher-forcing: baseline scores candidate's free-decoded tokens.

    Distinguishes benign 1-ULP greedy tie-breaks from genuine logit corruption:
    candidate generates its free trace, and baseline teacher-forces over candidate's
    exact token prefixes to report top-1 hit rate, mean NLL (and NLL regret/delta),
    and top-K KL/TV divergence.
    """
    k_probs = int(cand_doc.get("top_k", 20) if top_k_probs is None else top_k_probs)
    if k_probs < 1:
        raise ValueError(f"top_k_probs must be >= 1, got {k_probs}")
    traces = cand_doc.get("traces")
    if not isinstance(traces, list) or not traces:
        raise ValueError("candidate trace document contains no traces")
    seed = int(cand_doc.get("seed", 42))

    reports = []
    xtf_by_prompt: dict[str, list[XtfStepMetrics]] = {}
    all_xtf: list[XtfStepMetrics] = []
    cache_reuse_hits = 0
    cache_reuse_checks = 0

    for trace in traces:
        pid = str(trace["id"])
        prompt_ids = [int(t) for t in trace["prompt_ids"]]
        if not prompt_ids:
            raise ValueError(f"prompt {pid}: empty prompt_ids in candidate trace")
        cand_gen_ids = [int(t) for t in trace["generated_ids"]]
        cand_steps = [_deserialize_step(s) for s in trace["steps"]]
        if len(cand_gen_ids) != len(cand_steps) or not cand_steps:
            raise ValueError(
                f"prompt {pid}: invalid candidate trace (generated_ids={len(cand_gen_ids)}, steps={len(cand_steps)})"
            )
        for idx, (gid, cstep) in enumerate(zip(cand_gen_ids, cand_steps)):
            if cstep.chosen_id is not None and cstep.chosen_id != gid:
                raise ValueError(
                    f"prompt {pid} step {idx}: generated_ids[{idx}]={gid} != steps[{idx}].chosen_id={cstep.chosen_id}"
                )

        base_steps: list[TokenDist] = []
        prompt_xtf: list[XtfStepMetrics] = []
        for idx in range(len(cand_steps)):
            prefix = prompt_ids + cand_gen_ids[:idx]
            resp = base_client.complete(
                prefix,
                n_predict=1,
                top_k_probs=k_probs,
                seed=seed,
                cache_prompt=(cache_prompt and idx > 0),
                ignore_eos=True,
                id_slot=id_slot,
            )
            if cache_prompt and idx > 0:
                cache_reuse_checks += 1
                timings = resp.get("timings", {})
                if int(timings.get("cache_n", 0)) >= len(prefix) - 1:
                    cache_reuse_hits += 1
            step_list = extract_llama_completion_steps(resp)
            if not step_list:
                raise RuntimeError(f"prompt {pid} xtf step {idx}: empty completion_probabilities")
            base_step = step_list[0]
            base_steps.append(base_step)
            m = evaluate_xtf_step(idx, base_step, cand_steps[idx])
            prompt_xtf.append(m)
            all_xtf.append(m)

        reports.append(compare_sequence(pid, base_steps, cand_steps))
        xtf_by_prompt[pid] = prompt_xtf

    agg = aggregate_reports(reports, thresholds=thresholds)
    n_tot = len(all_xtf)
    nlls = sorted(m.base_nll for m in all_xtf)
    mean_nll = sum(m.base_nll for m in all_xtf) / n_tot
    p99_nll = quantile(nlls, 0.99)
    max_nll = nlls[-1]
    top1_hit_rate = sum(1 for m in all_xtf if m.top1_hit) / n_tot
    in_topk_rate = sum(1 for m in all_xtf if m.in_base_topk) / n_tot
    missing_steps = sum(1 for m in all_xtf if m.nll_is_lower_bound)
    mean_regret_nll = sum(m.regret_nll for m in all_xtf) / n_tot
    max_regret_nll = max(m.regret_nll for m in all_xtf)
    self_nlls = [m.cand_self_nll for m in all_xtf if m.cand_self_nll is not None]
    nll_deltas = [m.nll_delta for m in all_xtf if m.nll_delta is not None]

    if top1_hit_rate < thresholds.min_top1_match:
        agg["failures"].append(
            f"top1_hit_rate={top1_hit_rate:.4f} < {thresholds.min_top1_match}"
        )
        agg["passed"] = False
    if max_mean_nll is not None and mean_nll > max_mean_nll:
        agg["failures"].append(f"mean_nll={mean_nll:.6f} > {max_mean_nll}")
        agg["passed"] = False

    for p_entry in agg["prompts"]:
        pm = xtf_by_prompt[p_entry["prompt_id"]]
        pn = len(pm)
        p_mean_nll = sum(m.base_nll for m in pm) / pn
        p_entry["top1_hit_rate"] = sum(1 for m in pm if m.top1_hit) / pn
        p_entry["cand_in_base_topk_rate"] = sum(1 for m in pm if m.in_base_topk) / pn
        p_entry["nll_missing_steps"] = sum(1 for m in pm if m.nll_is_lower_bound)
        p_entry["mean_nll"] = p_mean_nll
        p_entry["max_nll"] = max(m.base_nll for m in pm)
        p_entry["perplexity"] = math.exp(min(p_mean_nll, 50.0))
        p_entry["mean_regret_nll"] = sum(m.regret_nll for m in pm) / pn
        p_entry["max_regret_nll"] = max(m.regret_nll for m in pm)

    agg["schema_version"] = "bellows.kl_xtf.v1"
    agg["scored_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    agg["mode"] = "xtf"
    agg["top_k"] = k_probs
    agg["base_model"] = base_client.props().get("model_path") or "unknown"
    agg["cand_model"] = cand_doc.get("server_model", "unknown")
    agg["top1_hit_rate"] = top1_hit_rate
    agg["cand_in_base_topk_rate"] = in_topk_rate
    agg["nll_missing_steps"] = missing_steps
    agg["mean_nll"] = mean_nll
    agg["p99_nll"] = p99_nll
    agg["max_nll"] = max_nll
    agg["perplexity"] = math.exp(min(mean_nll, 50.0))
    agg["mean_cand_self_nll"] = (sum(self_nlls) / len(self_nlls)) if self_nlls else None
    agg["mean_nll_delta"] = (sum(nll_deltas) / len(nll_deltas)) if nll_deltas else None
    agg["mean_regret_nll"] = mean_regret_nll
    agg["max_regret_nll"] = max_regret_nll
    agg["max_mean_nll_threshold"] = max_mean_nll
    if cache_prompt and cache_reuse_checks > 0:
        agg["kv_cache_reuse_rate"] = cache_reuse_hits / cache_reuse_checks
    if include_steps:
        agg["prompt_steps"] = {
            r.prompt_id: [
                {**asdict(s), "xtf": asdict(m)}
                for s, m in zip(r.steps, xtf_by_prompt[r.prompt_id])
            ]
            for r in reports
        }
    return agg


def _print_summary(agg: dict[str, Any]) -> None:
    status = "PASS" if agg["passed"] else "FAIL"
    extra = ""
    if "mean_nll" in agg:
        miss = int(agg.get("nll_missing_steps", 0))
        miss_str = f" missing_topk={miss}" if miss > 0 else ""
        extra = (
            f" top1_hit={agg['top1_hit_rate'] * 100:.2f}% "
            f"mean_nll={agg['mean_nll']:.4f} ppl={agg['perplexity']:.3f}{miss_str}"
        )
    print(
        f"[kl_check] {status} prompts={agg['n_prompts']} steps={agg['total_steps']} "
        f"mean_kl={agg['mean_kl']:.6g} p99_kl={agg['p99_kl']:.6g} max_kl={agg['max_kl']:.6g} "
        f"max_tv={agg['max_tv']:.6g} top1_match={agg['top1_match_rate'] * 100:.2f}% "
        f"min_mass={agg['min_mass_covered']:.4f}{extra}"
    )
    if agg["failures"]:
        for f in agg["failures"]:
            print(f"  FAILURE: {f}", file=sys.stderr)


def _add_threshold_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-mean-kl", type=float, default=0.005)
    p.add_argument("--max-p99-kl", type=float, default=0.05)
    p.add_argument("--max-kl", type=float, default=0.25)
    p.add_argument("--max-tv", type=float, default=0.05)
    p.add_argument("--min-top1-match", type=float, default=0.90)


def _thresholds_from_args(args: argparse.Namespace) -> KlThresholds:
    return KlThresholds(
        max_mean_kl=args.max_mean_kl,
        max_p99_kl=args.max_p99_kl,
        max_kl=args.max_kl,
        max_tv=args.max_tv,
        min_top1_match=args.min_top1_match,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kl_check.py",
        description="Automated top-K KL lossless validation for bellows llama-server.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record reference top-K logprob traces from llama-server.")
    p_rec.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_rec.add_argument("--api-key", default=None)
    p_rec.add_argument("--timeout", type=float, default=120.0)
    p_rec.add_argument("--prompts", type=Path, default=None)
    p_rec.add_argument("--prompt", default=None, help="Single inline prompt string.")
    p_rec.add_argument("--n-predict", type=int, default=64)
    p_rec.add_argument("--top-k", type=int, default=20)
    p_rec.add_argument("--seed", type=int, default=42)
    p_rec.add_argument("--no-add-special", action="store_true")
    p_rec.add_argument("--out", type=Path, required=True)

    p_score = sub.add_parser("score", help="Teacher-forced or free KL scoring against a ref trace.")
    p_score.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_score.add_argument("--api-key", default=None)
    p_score.add_argument("--timeout", type=float, default=120.0)
    p_score.add_argument("--ref", type=Path, required=True)
    p_score.add_argument("--mode", choices=("decode", "extend", "free"), default="decode")
    p_score.add_argument("--top-k", type=int, default=None)
    p_score.add_argument("--extend-stride", type=int, default=None)
    p_score.add_argument("--slot", type=int, default=0)
    p_score.add_argument("--include-steps", action="store_true")
    p_score.add_argument("--out", type=Path, default=None)
    _add_threshold_args(p_score)

    p_align = sub.add_parser("align", help="Offline KL comparison of two recorded traces.")
    p_align.add_argument("--ref", type=Path, required=True)
    p_align.add_argument("--cand", type=Path, required=True)
    p_align.add_argument("--stop-on-mismatch", action="store_true")
    p_align.add_argument("--out", type=Path, default=None)
    _add_threshold_args(p_align)

    p_xtf = sub.add_parser(
        "xtf",
        help="Cross-teacher-forcing: baseline scores candidate's free-decoded tokens.",
    )
    p_xtf.add_argument("--base-url", default="http://127.0.0.1:8080", help="Baseline llama-server URL.")
    p_xtf.add_argument("--api-key", default=None)
    p_xtf.add_argument("--timeout", type=float, default=120.0)
    p_xtf.add_argument(
        "--cand",
        type=Path,
        default=None,
        help="Recorded candidate free trace JSON (preferred for sequential single-GPU runs).",
    )
    p_xtf.add_argument(
        "--cand-url",
        default=None,
        help="Optional live candidate server URL to generate free trace before baseline scoring.",
    )
    p_xtf.add_argument("--cand-api-key", default=None)
    p_xtf.add_argument("--prompts", type=Path, default=None)
    p_xtf.add_argument("--prompt", default=None, help="Single inline prompt string (used with --cand-url).")
    p_xtf.add_argument("--n-predict", type=int, default=64)
    p_xtf.add_argument("--top-k", type=int, default=None)
    p_xtf.add_argument("--seed", type=int, default=42)
    p_xtf.add_argument("--no-add-special", action="store_true")
    p_xtf.add_argument("--no-cache-prompt", action="store_true")
    p_xtf.add_argument("--slot", type=int, default=0)
    p_xtf.add_argument("--max-mean-nll", type=float, default=None)
    p_xtf.add_argument("--include-steps", action="store_true")
    p_xtf.add_argument("--out", type=Path, default=None)
    _add_threshold_args(p_xtf)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "record":
        client = LlamaServerClient(args.base_url, timeout=args.timeout, api_key=args.api_key)
        prompts = load_prompts(args.prompts, args.prompt)
        doc = record_reference(
            client,
            prompts,
            n_predict=args.n_predict,
            top_k_probs=args.top_k,
            seed=args.seed,
            add_special=not args.no_add_special,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(
            f"[kl_check] recorded {len(doc['traces'])} prompts x {args.n_predict} tokens "
            f"(top_k={args.top_k}) -> {args.out}"
        )
        return 0

    if args.cmd == "score":
        client = LlamaServerClient(args.base_url, timeout=args.timeout, api_key=args.api_key)
        ref_doc = json.loads(args.ref.read_text(encoding="utf-8"))
        agg = score_candidate(
            client,
            ref_doc,
            mode=args.mode,
            top_k_probs=args.top_k,
            extend_stride=args.extend_stride,
            id_slot=args.slot,
            thresholds=_thresholds_from_args(args),
            include_steps=args.include_steps,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(agg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
            )
        _print_summary(agg)
        return 0 if agg["passed"] else 1

    if args.cmd == "align":
        ref_doc = json.loads(args.ref.read_text(encoding="utf-8"))
        cand_doc = json.loads(args.cand.read_text(encoding="utf-8"))
        agg = align_traces(
            ref_doc,
            cand_doc,
            stop_on_mismatch=args.stop_on_mismatch,
            thresholds=_thresholds_from_args(args),
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(agg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
            )
        _print_summary(agg)
        return 0 if agg["passed"] else 1

    if args.cmd == "xtf":
        if (args.cand is None) == (args.cand_url is None):
            print("[kl_check] ERROR: xtf requires exactly one of --cand or --cand-url", file=sys.stderr)
            return 2
        if args.cand is not None:
            cand_doc = json.loads(args.cand.read_text(encoding="utf-8"))
        else:
            cand_client = LlamaServerClient(
                args.cand_url, timeout=args.timeout, api_key=args.cand_api_key
            )
            prompts = load_prompts(args.prompts, args.prompt)
            cand_doc = record_reference(
                cand_client,
                prompts,
                n_predict=args.n_predict,
                top_k_probs=20 if args.top_k is None else args.top_k,
                seed=args.seed,
                add_special=not args.no_add_special,
            )
        base_client = LlamaServerClient(args.base_url, timeout=args.timeout, api_key=args.api_key)
        agg = xtf_score_candidate(
            base_client,
            cand_doc,
            top_k_probs=args.top_k,
            cache_prompt=not args.no_cache_prompt,
            id_slot=args.slot,
            thresholds=_thresholds_from_args(args),
            max_mean_nll=args.max_mean_nll,
            include_steps=args.include_steps,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(agg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
            )
        _print_summary(agg)
        return 0 if agg["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
