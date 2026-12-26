"""Unit and mock llama-server end-to-end tests for kllib.py and kl_check.py."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from kl.kllib import (  # noqa: E402
    KlThresholds,
    TokenDist,
    aggregate_reports,
    compare_sequence,
    compare_step,
    evaluate_xtf_step,
    extract_llama_completion_steps,
)
from kl.kl_check import (  # noqa: E402
    LlamaServerClient,
    align_traces,
    main as kl_main,
    record_reference,
    score_candidate,
    xtf_score_candidate,
)


def _dist(probs: dict[int, float], chosen_id: int | None = None) -> TokenDist:
    cid = chosen_id if chosen_id is not None else max(probs.items(), key=lambda kv: kv[1])[0]
    top_lp = {f"id:{k}": math.log(v) for k, v in probs.items()}
    return TokenDist(
        chosen_key=f"id:{cid}",
        chosen_id=cid,
        chosen_token=f"t{cid}",
        chosen_logprob=top_lp[f"id:{cid}"],
        top_logprobs=top_lp,
    )


class TestKlMath(unittest.TestCase):
    def test_identical_distributions_zero_divergence(self):
        d = _dist({10: 0.7, 20: 0.2, 30: 0.05})
        res = compare_step(0, d, d)
        self.assertAlmostEqual(res.kl_pq, 0.0, places=12)
        self.assertAlmostEqual(res.kl_qp, 0.0, places=12)
        self.assertAlmostEqual(res.js, 0.0, places=12)
        self.assertAlmostEqual(res.tv, 0.0, places=12)
        self.assertTrue(res.top1_match)
        self.assertTrue(res.chosen_match)
        self.assertFalse(res.unbounded_tail)
        self.assertAlmostEqual(res.mass_p_inter, 0.95, places=12)

    def test_coarse_kl_lower_bound_matches_analytic(self):
        # Full vocab {1, 2, 3, 4}: P=(0.5, 0.3, 0.15, 0.05), Q=(0.4, 0.35, 0.1, 0.15)
        # Top-2 of P = {1, 2}, Top-2 of Q = {1, 2} -> I={1,2}, OTHER has p=0.20, q=0.25.
        p = _dist({1: 0.5, 2: 0.3})
        q = _dist({1: 0.4, 2: 0.35})
        res = compare_step(0, p, q)
        expected_kl = (
            0.5 * math.log(0.5 / 0.4)
            + 0.3 * math.log(0.3 / 0.35)
            + 0.2 * math.log(0.2 / 0.25)
        )
        expected_tv = 0.5 * (abs(0.5 - 0.4) + abs(0.3 - 0.35) + abs(0.2 - 0.25))
        self.assertAlmostEqual(res.kl_pq, expected_kl, places=10)
        self.assertAlmostEqual(res.tv, expected_tv, places=10)
        # Full-vocab KL must be >= coarse KL (data processing inequality)
        full_kl = (
            0.5 * math.log(0.5 / 0.4)
            + 0.3 * math.log(0.3 / 0.35)
            + 0.15 * math.log(0.15 / 0.1)
            + 0.05 * math.log(0.05 / 0.15)
        )
        self.assertGreaterEqual(full_kl, res.kl_pq)

    def test_disjoint_topk_uses_union_tv_lower_bound(self):
        # P top-2 = {1: 0.6, 2: 0.3}, Q top-2 = {3: 0.7, 4: 0.2} -> I is empty
        p = _dist({1: 0.6, 2: 0.3})
        q = _dist({3: 0.7, 4: 0.2})
        res = compare_step(0, p, q)
        self.assertFalse(res.top1_match)
        self.assertEqual(res.overlap_count, 0)
        # Coarse partition {OTHER} has tv=0, but union lower bound catches mass shift!
        # q_min=0.2 -> |p(1)-q(1)| >= 0.4, |p(2)-q(2)| >= 0.1; p_min=0.3 -> |q(3)-p(3)| >= 0.4
        self.assertAlmostEqual(res.tv_union_lb, 0.5 * (0.4 + 0.1 + 0.4), places=10)

    def test_fp32_rounding_simplex_excess_handled_and_corrupt_rejected(self):
        # Slightly over 1.0 due to FP32 serialization rounding (sum=1.0002) should normalize cleanly
        p = TokenDist(
            chosen_key="id:1",
            chosen_id=1,
            chosen_token="a",
            chosen_logprob=math.log(0.6001),
            top_logprobs={"id:1": math.log(0.6001), "id:2": math.log(0.4001)},
        )
        res = compare_step(0, p, p)
        self.assertAlmostEqual(res.kl_pq, 0.0, places=12)

        # Genuinely broken probs summing to 1.2 must fail loudly
        bad = TokenDist(
            chosen_key="id:1",
            chosen_id=1,
            chosen_token="a",
            chosen_logprob=math.log(0.6),
            top_logprobs={"id:1": math.log(0.6), "id:2": math.log(0.6)},
        )
        with self.assertRaises(ValueError):
            compare_step(0, bad, bad)

    def test_extract_native_and_openai_formats(self):
        native = {
            "completion_probabilities": [
                {
                    "id": 42,
                    "token": " hello",
                    "logprob": -0.1,
                    "top_logprobs": [
                        {"id": 42, "token": " hello", "logprob": -0.1},
                        {"id": 99, "token": " world", "logprob": -2.5},
                    ],
                }
            ]
        }
        steps = extract_llama_completion_steps(native)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].chosen_key, "id:42")
        self.assertIn("id:99", steps[0].top_logprobs)

        oai = {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": " hi",
                                "logprob": -0.2,
                                "top_logprobs": [
                                    {"token": " hi", "logprob": -0.2},
                                    {"token": " yo", "logprob": -2.0},
                                ],
                            }
                        ]
                    }
                }
            ]
        }
        oai_steps = extract_llama_completion_steps(oai)
        self.assertEqual(oai_steps[0].chosen_key, "tok: hi")

    def test_sequence_stop_on_mismatch_and_thresholds(self):
        r0, r1, r2 = _dist({1: 0.9, 2: 0.08}), _dist({3: 0.51, 4: 0.45}), _dist({5: 0.8, 6: 0.15})
        c0, c1, c2 = _dist({1: 0.89, 2: 0.09}), _dist({4: 0.52, 3: 0.44}), _dist({6: 0.8, 5: 0.15})
        rep_full = compare_sequence("p0", [r0, r1, r2], [c0, c1, c2], stop_on_mismatch=False)
        rep_pref = compare_sequence("p0", [r0, r1, r2], [c0, c1, c2], stop_on_mismatch=True)
        self.assertEqual(rep_full.compared_steps, 3)
        self.assertEqual(rep_pref.compared_steps, 2)
        self.assertEqual(rep_full.first_chosen_mismatch, 1)
        agg = aggregate_reports([rep_full], KlThresholds(max_mean_kl=0.01))
        self.assertFalse(agg["passed"])

    def test_disjoint_corruption_null_logprobs_extreme_lowest_and_truncation(self):
        # 19 identical steps + 1 catastrophically disjoint step (5%) MUST fail the gate
        good = [_dist({1: 0.9, 2: 0.05}) for _ in range(19)]
        bad_ref = _dist({1: 0.9, 2: 0.05})
        bad_cand = _dist({99: 0.9, 100: 0.05})
        rep = compare_sequence("corrupt_5pct", good + [bad_ref], good + [bad_cand])
        agg = aggregate_reports([rep], KlThresholds())
        self.assertFalse(agg["passed"])
        self.assertGreater(agg["max_tv_union_lb"], 0.8)
        self.assertGreater(agg["max_kl"], 1.0)
        # Must be valid RFC 8259 strict JSON (no Infinity/NaN)
        json.dumps(rep.to_dict(), allow_nan=False)
        json.dumps(agg, allow_nan=False)

        # llama-server FLT_LOWEST (-3.4028235e38) and JSON null/-inf logprobs parse cleanly
        resp = {
            "completion_probabilities": [
                {
                    "id": 1,
                    "token": "a",
                    "logprob": -0.05,
                    "top_logprobs": [
                        {"id": 1, "token": "a", "logprob": -0.05},
                        {"id": 2, "token": "b", "logprob": -3.4028235e38},
                        {"id": 3, "token": "c", "logprob": None},
                    ],
                }
            ]
        }
        steps = extract_llama_completion_steps(resp)
        self.assertEqual(len(steps), 1)
        st = compare_step(0, steps[0], steps[0])
        self.assertAlmostEqual(st.kl_pq, 0.0, places=12)

        # Truncated candidate (1 step vs 20 steps) MUST fail aggregate gate
        rep_trunc = compare_sequence("trunc", good + [bad_ref], good[:1])
        self.assertTrue(rep_trunc.step_count_mismatch)
        agg_trunc = aggregate_reports([rep_trunc], KlThresholds())
        self.assertFalse(agg_trunc["passed"])
        self.assertTrue(any("step count mismatch" in f for f in agg_trunc["failures"]))


class _MockLlamaServer:
    """In-process mock llama-server speaking /props, /tokenize, and /completion."""

    def __init__(self, logit_perturbation: float = 0.0, tie_step_prefix_len: int | None = None) -> None:
        self.logit_perturbation = logit_perturbation
        self.tie_step_prefix_len = tie_step_prefix_len
        self.last_prefix: list[int] = []
        self.requests_seen: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

            def _send_json(self, obj: dict, code: int = 200) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/props":
                    self._send_json({"model_path": "mock-model.gguf", "total_slots": 1})
                else:
                    self._send_json({"error": "not found"}, 404)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                outer.requests_seen.append({"path": self.path, "body": body})
                if self.path == "/tokenize":
                    words = body["content"].split()
                    ids = [100 + (abs(hash(w)) % 50) for w in words]
                    self._send_json({"tokens": ids})
                    return
                if self.path == "/completion":
                    prompt_ids = list(body["prompt"])
                    n_predict = int(body["n_predict"])
                    n_probs = int(body.get("n_probs", 5))
                    cache_prompt = bool(body.get("cache_prompt", False))
                    cached = 0
                    if cache_prompt and outer.last_prefix:
                        while (
                            cached < len(outer.last_prefix)
                            and cached < len(prompt_ids)
                            and outer.last_prefix[cached] == prompt_ids[cached]
                        ):
                            cached += 1
                    outer.last_prefix = list(prompt_ids)
                    cur = list(prompt_ids)
                    out_tokens = []
                    out_probs = []
                    for _ in range(n_predict):
                        state = sum((i + 1) * tok for i, tok in enumerate(cur))
                        if outer.tie_step_prefix_len is not None and len(cur) == outer.tie_step_prefix_len:
                            # Near-exact 1-ULP tie between rank-0 and rank-1 logits
                            logits = [
                                2.5,
                                2.4995 + outer.logit_perturbation,
                                *[1.0 - 0.5 * k for k in range(max(n_probs, 6) - 2)],
                            ]
                        else:
                            logits = [
                                2.5 - 0.5 * k + (outer.logit_perturbation if k == 1 else 0.0)
                                for k in range(max(n_probs, 6))
                            ]
                        # Shift token IDs deterministically from prefix state
                        base_id = (state % 200) + 10
                        max_l = max(logits)
                        exps = [math.exp(x - max_l) for x in logits]
                        denom = sum(exps)
                        pairs = sorted(
                            [(base_id + k, exps[k] / denom) for k in range(len(logits))],
                            key=lambda kv: (-kv[1], kv[0]),
                        )
                        chosen_id, chosen_p = pairs[0]
                        out_tokens.append(chosen_id)
                        out_probs.append(
                            {
                                "id": chosen_id,
                                "token": f"tok_{chosen_id}",
                                "logprob": math.log(chosen_p),
                                "top_logprobs": [
                                    {
                                        "id": tid,
                                        "token": f"tok_{tid}",
                                        "logprob": math.log(prob),
                                    }
                                    for tid, prob in pairs[:n_probs]
                                ],
                            }
                        )
                        cur.append(chosen_id)
                    self._send_json(
                        {
                            "tokens": out_tokens,
                            "completion_probabilities": out_probs,
                            "timings": {"cache_n": cached, "prompt_n": len(prompt_ids) - cached},
                        }
                    )
                    return
                self._send_json({"error": "not found"}, 404)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockLlamaServer":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestMockLlamaServerKlFlow(unittest.TestCase):
    def test_record_score_decode_extend_free_and_perturbed_fail(self):
        prompts = [{"id": "p1", "prompt": "alpha beta gamma"}, {"id": "p2", "prompt": "delta epsilon"}]
        with _MockLlamaServer(logit_perturbation=0.0) as ref_srv:
            ref_client = LlamaServerClient(f"http://127.0.0.1:{ref_srv.port}")
            ref_doc = record_reference(ref_client, prompts, n_predict=6, top_k_probs=5)
            self.assertEqual(len(ref_doc["traces"]), 2)
            self.assertEqual(len(ref_doc["traces"][0]["generated_ids"]), 6)

            # Identical server must achieve 0.0 KL across decode, extend, and free modes
            dec = score_candidate(ref_client, ref_doc, mode="decode")
            self.assertTrue(dec["passed"])
            self.assertAlmostEqual(dec["mean_kl"], 0.0, places=12)
            self.assertEqual(dec["top1_match_rate"], 1.0)
            self.assertGreater(dec["kv_cache_reuse_rate"], 0.99)

            ext = score_candidate(ref_client, ref_doc, mode="extend", extend_stride=2)
            self.assertTrue(ext["passed"])
            self.assertAlmostEqual(ext["mean_kl"], 0.0, places=12)

            free = score_candidate(ref_client, ref_doc, mode="free")
            self.assertTrue(free["passed"])
            self.assertAlmostEqual(free["mean_kl"], 0.0, places=12)

        # Tiny perturbation passes; huge perturbation (flips top-1) must FAIL!
        with _MockLlamaServer(logit_perturbation=0.02) as near_srv:
            near_client = LlamaServerClient(f"http://127.0.0.1:{near_srv.port}")
            near = score_candidate(near_client, ref_doc, mode="decode")
            self.assertTrue(near["passed"])
            self.assertGreater(near["mean_kl"], 0.0)
            self.assertLess(near["mean_kl"], 0.001)

        with _MockLlamaServer(logit_perturbation=1.5) as bad_srv:
            bad_client = LlamaServerClient(f"http://127.0.0.1:{bad_srv.port}")
            bad = score_candidate(bad_client, ref_doc, mode="decode")
            self.assertFalse(bad["passed"])
            self.assertGreater(bad["mean_kl"], 0.05)

            # Test CLI record + score + align end-to-end
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                ref_path = td_p / "ref.json"
                cand_path = td_p / "cand.json"
                prompts_path = td_p / "prompts.json"
                prompts_path.write_text(json.dumps(prompts), encoding="utf-8")
                ref_path.write_text(json.dumps(ref_doc), encoding="utf-8")

                rc_rec = kl_main(
                    [
                        "record",
                        "--base-url",
                        f"http://127.0.0.1:{bad_srv.port}",
                        "--prompts",
                        str(prompts_path),
                        "--n-predict",
                        "6",
                        "--top-k",
                        "5",
                        "--out",
                        str(cand_path),
                    ]
                )
                self.assertEqual(rc_rec, 0)

                # Offline align between ref and perturbed cand must fail with exit code 1
                rc_align = kl_main(["align", "--ref", str(ref_path), "--cand", str(cand_path)])
                self.assertEqual(rc_align, 1)

                # Align ref against itself must pass with exit code 0
                rc_self = kl_main(["align", "--ref", str(ref_path), "--cand", str(ref_path)])
                self.assertEqual(rc_self, 0)
                aligned = align_traces(ref_doc, ref_doc)
                self.assertTrue(aligned["passed"])

    def test_xtf_audits_tie_break_and_catches_corruption(self):
        # Unit-check evaluate_xtf_step when candidate's chosen token is outside baseline top-K
        base_d = _dist({1: 0.70, 2: 0.25})
        cand_miss = _dist({99: 0.80, 100: 0.15}, chosen_id=99)
        m_miss = evaluate_xtf_step(0, base_d, cand_miss)
        self.assertFalse(m_miss.top1_hit)
        self.assertFalse(m_miss.in_base_topk)
        self.assertTrue(m_miss.nll_is_lower_bound)
        # Remaining baseline mass is 0.05 < p_min (0.25) -> p_ub = 0.05 -> NLL >= -log(0.05)
        self.assertAlmostEqual(m_miss.base_nll, -math.log(0.05), places=8)
        self.assertGreater(m_miss.regret_nll, 2.5)

        # Prompt has 3 tokens -> step 1 has prefix length 4 (tie step)
        prompts = [{"id": "tie_p", "prompt": "one two three"}]
        with (
            _MockLlamaServer(logit_perturbation=0.0, tie_step_prefix_len=4) as base_srv,
            _MockLlamaServer(logit_perturbation=0.001, tie_step_prefix_len=4) as tie_cand_srv,
            _MockLlamaServer(logit_perturbation=1.5) as bad_cand_srv,
        ):
            base_client = LlamaServerClient(f"http://127.0.0.1:{base_srv.port}")
            tie_client = LlamaServerClient(f"http://127.0.0.1:{tie_cand_srv.port}")
            bad_client = LlamaServerClient(f"http://127.0.0.1:{bad_cand_srv.port}")

            # Record free traces from baseline and tie-breaking candidate (12 tokens)
            base_doc = record_reference(base_client, prompts, n_predict=12, top_k_probs=5)
            tie_doc = record_reference(tie_client, prompts, n_predict=12, top_k_probs=5)
            bad_doc = record_reference(bad_client, prompts, n_predict=12, top_k_probs=5)

            # Free-decode alignment FAILS because the 1-ULP tie-break at step 1 diverges all later prefixes!
            aligned_tie = align_traces(base_doc, tie_doc)
            self.assertFalse(aligned_tie["passed"])
            self.assertEqual(aligned_tie["prompts"][0]["first_chosen_mismatch"], 1)

            # Cross-teacher-forcing (xtf) PROVES candidate is lossless: baseline agrees on 11/12 tokens
            # with near-zero KL, near-zero TV, and tiny regret NLL at the single tie-break!
            xtf_tie = xtf_score_candidate(base_client, tie_doc, include_steps=True)
            self.assertTrue(xtf_tie["passed"], f"failures={xtf_tie['failures']}")
            self.assertEqual(xtf_tie["schema_version"], "bellows.kl_xtf.v1")
            self.assertAlmostEqual(xtf_tie["top1_hit_rate"], 11.0 / 12.0, places=6)
            self.assertEqual(xtf_tie["cand_in_base_topk_rate"], 1.0)
            self.assertEqual(xtf_tie["nll_missing_steps"], 0)
            self.assertLess(xtf_tie["mean_kl"], 1e-4)
            self.assertLess(xtf_tie["max_tv"], 1e-3)
            self.assertLess(xtf_tie["max_regret_nll"], 1e-2)
            self.assertGreater(xtf_tie["kv_cache_reuse_rate"], 0.99)
            self.assertEqual(len(xtf_tie["prompt_steps"]["tie_p"]), 12)
            json.dumps(xtf_tie, allow_nan=False)

            # Corrupted candidate MUST FAIL xtf
            xtf_bad = xtf_score_candidate(base_client, bad_doc)
            self.assertFalse(xtf_bad["passed"])
            self.assertEqual(xtf_bad["top1_hit_rate"], 0.0)
            self.assertGreater(xtf_bad["mean_kl"], 0.05)
            self.assertGreater(xtf_bad["mean_regret_nll"], 0.4)

            # Strict --max-mean-nll gate must reject when threshold is below observed NLL
            xtf_nll_fail = xtf_score_candidate(base_client, tie_doc, max_mean_nll=0.01)
            self.assertFalse(xtf_nll_fail["passed"])
            self.assertTrue(any("mean_nll" in f for f in xtf_nll_fail["failures"]))

            # CLI end-to-end: --cand file, --cand-url live, and mutually exclusive argument error
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                cand_path = td_p / "tie_cand.json"
                bad_path = td_p / "bad_cand.json"
                out_path = td_p / "xtf_out.json"
                cand_path.write_text(json.dumps(tie_doc), encoding="utf-8")
                bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")

                rc_ok = kl_main(
                    [
                        "xtf",
                        "--base-url",
                        f"http://127.0.0.1:{base_srv.port}",
                        "--cand",
                        str(cand_path),
                        "--out",
                        str(out_path),
                    ]
                )
                self.assertEqual(rc_ok, 0)
                saved = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertTrue(saved["passed"])
                self.assertEqual(saved["mode"], "xtf")

                rc_live = kl_main(
                    [
                        "xtf",
                        "--base-url",
                        f"http://127.0.0.1:{base_srv.port}",
                        "--cand-url",
                        f"http://127.0.0.1:{tie_cand_srv.port}",
                        "--prompt",
                        "one two three",
                        "--n-predict",
                        "12",
                        "--top-k",
                        "5",
                    ]
                )
                self.assertEqual(rc_live, 0)

                rc_bad = kl_main(
                    [
                        "xtf",
                        "--base-url",
                        f"http://127.0.0.1:{base_srv.port}",
                        "--cand",
                        str(bad_path),
                    ]
                )
                self.assertEqual(rc_bad, 1)

                rc_err = kl_main(["xtf", "--base-url", f"http://127.0.0.1:{base_srv.port}"])
                self.assertEqual(rc_err, 2)

            # Edge-case guards: top_k_probs=0, empty prompt_ids, and mismatched generated_ids/chosen_id
            with self.assertRaises(ValueError):
                score_candidate(base_client, base_doc, top_k_probs=0)
            with self.assertRaises(ValueError):
                xtf_score_candidate(base_client, tie_doc, top_k_probs=0)

            empty_prompt_doc = json.loads(json.dumps(tie_doc))
            empty_prompt_doc["traces"][0]["prompt_ids"] = []
            with self.assertRaises(ValueError):
                xtf_score_candidate(base_client, empty_prompt_doc)

            mismatch_id_doc = json.loads(json.dumps(tie_doc))
            mismatch_id_doc["traces"][0]["generated_ids"][0] += 999
            with self.assertRaises(ValueError):
                xtf_score_candidate(base_client, mismatch_id_doc)


if __name__ == "__main__":
    unittest.main()
