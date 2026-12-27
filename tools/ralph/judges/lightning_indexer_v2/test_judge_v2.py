"""CPU unit and regression tests for tools/ralph/judges/lightning_indexer_v2."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

V2_DIR = Path(__file__).resolve().parent
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

import judge as judge_v2  # noqa: E402
from selection_metrics import (  # noqa: E402
    aggregate_row_metrics,
    build_combined_mask,
    build_rank_flip_cpu_vectors,
    cpu_packed_c05_dot,
    cpu_reference_dot,
    evaluate_row_selection,
    f16_round,
    ggml_top_k_f2ui,
    run_rank_flip_cpu_model_check,
    stable_cpu_top_k,
)


class TestSelectionMetricsAndFixtures(unittest.TestCase):
    def test_mandatory_rank_flip_cpu_model_reproduces_counterexample(self):
        vecs = build_rank_flip_cpu_vectors()
        for row in vecs.values():
            self.assertEqual(len(row), 128)
            self.assertTrue(all(f16_round(x) == x for x in row))

        res = run_rank_flip_cpu_model_check(n_kv=65536, top_k=2048)
        self.assertEqual(res["ref_leader"], 2.0)
        self.assertEqual(res["packed_leader"], 2.0)
        self.assertEqual(res["ref_a"], 1.039306640625)
        self.assertEqual(res["packed_a"], 1.0390625)
        self.assertEqual(res["ref_b"], 1.0391845703125)
        self.assertEqual(res["packed_b"], 1.0391845703125)
        self.assertAlmostEqual(res["ref_a"] - res["ref_b"], 2.0 ** -13, places=15)
        self.assertAlmostEqual(res["packed_b"] - res["packed_a"], 2.0 ** -13, places=15)

        # Passes legacy NMSE <= 1e-6 by 5 orders of magnitude, yet flips A <-> B!
        self.assertLess(res["nmse"], 1e-11)
        self.assertAlmostEqual(res["nmse"], 7.277592173766e-12, places=18)
        self.assertTrue(res["ref_has_a"] and not res["ref_has_b"])
        self.assertTrue(res["packed_has_b"] and not res["packed_has_a"])

        sel = res["selection"]
        self.assertEqual(sel["non_tied_substitutions"], 1)
        self.assertAlmostEqual(sel["tie_aware_recall"], 2047.0 / 2048.0, places=12)
        self.assertAlmostEqual(sel["strict_overlap"], 2047.0 / 2048.0, places=12)
        self.assertAlmostEqual(sel["regret"], 2.0 ** -13, places=15)
        self.assertTrue(sel["non_tied_changed"])
        self.assertFalse(sel["tie_only_changed"])
        self.assertEqual(sel["duplicates"], 0)
        self.assertEqual(sel["invalid_ids"], 0)
        self.assertEqual(sel["masked_leaks"], 0)
        self.assertEqual(sel["forbidden_mask_leaks"], 0)

    def test_positive_and_negative_controls_and_permuted_leaders(self):
        # Compact deterministic fixture (n_kv=64, K=16) with permuted leaders, A, B
        vecs = build_rank_flip_cpu_vectors()
        ref_l = cpu_reference_dot(vecs["q"], vecs["leader"])
        ref_a = cpu_reference_dot(vecs["q"], vecs["a"])
        ref_b = cpu_reference_dot(vecs["q"], vecs["b"])
        pk_a = cpu_packed_c05_dot(vecs["q"], vecs["a"])
        pk_b = cpu_packed_c05_dot(vecs["q"], vecs["b"])

        rng = random.Random(401)
        perm = list(range(64))
        rng.shuffle(perm)
        ref_scores = [0.0] * 64
        neg_scores = [0.0] * 64
        for r in range(15):
            ref_scores[perm[r]] = ref_l
            neg_scores[perm[r]] = ref_l
        pos_a, pos_b = perm[15], perm[16]
        ref_scores[pos_a] = ref_a
        ref_scores[pos_b] = ref_b
        neg_scores[pos_a] = pk_a
        neg_scores[pos_b] = pk_b
        mask = [0.0] * 64

        # Positive control: unchanged reference scores pass both NMSE and selection gate
        pos_ids = stable_cpu_top_k(ref_scores, 16)
        m_pos = evaluate_row_selection(ref_scores, mask, pos_ids, 16)
        self.assertEqual(m_pos.non_tied_substitutions, 0)
        self.assertEqual(m_pos.tie_aware_recall, 1.0)
        self.assertEqual(m_pos.strict_overlap, 1.0)
        self.assertFalse(m_pos.changed)

        # Negative control: swaps last valid member A <-> B; passes legacy NMSE <= 1e-6, FAILS v2 gate!
        err_sq = sum((a - b) ** 2 for a, b in zip(neg_scores, ref_scores))
        ref_sq = sum(x * x for x in ref_scores)
        nmse = err_sq / ref_sq
        self.assertLess(nmse, 1e-6)
        neg_ids = stable_cpu_top_k(neg_scores, 16)
        m_neg = evaluate_row_selection(ref_scores, mask, neg_ids, 16)
        self.assertEqual(m_neg.non_tied_substitutions, 1)
        self.assertLess(m_neg.tie_aware_recall, 1.0)
        self.assertTrue(m_neg.non_tied_changed)
        self.assertAlmostEqual(m_neg.regret, 2.0 ** -13, places=15)

    def test_exact_boundary_ties_empty_underfilled_and_violations(self):
        # 6 strictly higher (3.0), 6 tied at cutoff (1.5), 4 lower (0.5); K=8 -> need all 6 strict + any 2 of 6 tied
        ref = [3.0] * 6 + [1.5] * 6 + [0.5] * 4
        mask = [0.0] * 16

        # Valid alternate tie choice: all 6 strict + tied indices 10, 11 (instead of canonical 6, 7)
        alt_tie_ids = [0, 1, 2, 3, 4, 5, 10, 11]
        m_tie = evaluate_row_selection(ref, mask, alt_tie_ids, 8)
        self.assertEqual(m_tie.non_tied_substitutions, 0)
        self.assertEqual(m_tie.tie_aware_recall, 1.0)
        self.assertAlmostEqual(m_tie.strict_overlap, 6.0 / 8.0, places=12)
        self.assertTrue(m_tie.tie_only_changed)
        self.assertFalse(m_tie.non_tied_changed)
        self.assertEqual(m_tie.regret, 0.0)
        self.assertEqual(m_tie.boundary_gap, 0.0)

        # Dropping 1 strictly higher key for an extra tied key MUST fail (non_tied_substitutions == 1)
        bad_drop_strict = [0, 1, 2, 3, 4, 6, 7, 8]
        m_bad = evaluate_row_selection(ref, mask, bad_drop_strict, 8)
        self.assertEqual(m_bad.non_tied_substitutions, 1)
        self.assertTrue(m_bad.non_tied_changed)
        self.assertAlmostEqual(m_bad.regret, 1.5, places=12)

        # Empty (all-masked) row and underfilled row
        ninf = float("-inf")
        all_masked = [ninf] * 16
        m_empty = evaluate_row_selection(all_masked, all_masked, list(range(8)), 8)
        self.assertEqual(m_empty.row_kind, "empty")
        self.assertEqual(m_empty.k_eff, 0)
        self.assertEqual(m_empty.forbidden_mask_leaks, 0)
        self.assertEqual(m_empty.masked_leaks, 0)

        # Corrupt combined mask leaking a forbidden -inf position MUST be caught
        corrupt_mask = [0.0] + [ninf] * 15
        m_leak = evaluate_row_selection(all_masked, all_masked, list(range(8)), 8, cand_combined_mask=corrupt_mask)
        self.assertEqual(m_leak.forbidden_mask_leaks, 1)

        # Underfilled row (4 valid keys < K=8): selecting all 4 valid + 4 masked indices preserves valid set and mask
        under_mask = [0.0] * 4 + [ninf] * 12
        under_ref = [2.0, 1.0, 4.0, 3.0] + [ninf] * 12
        under_ids = stable_cpu_top_k(under_ref, 8)
        comb = build_combined_mask(under_mask, under_ids)
        m_under = evaluate_row_selection(under_ref, under_mask, under_ids, 8, cand_combined_mask=comb)
        self.assertEqual(m_under.row_kind, "underfilled")
        self.assertEqual(m_under.k_eff, 4)
        self.assertEqual(m_under.non_tied_substitutions, 0)
        self.assertEqual(m_under.masked_leaks, 0)
        self.assertEqual(m_under.forbidden_mask_leaks, 0)

        # Duplicates and invalid IDs caught
        m_dup = evaluate_row_selection(ref, mask, [0, 0, 1, 2, 3, 4, 5, 99], 8)
        self.assertEqual(m_dup.duplicates, 1)
        self.assertEqual(m_dup.invalid_ids, 1)

        agg = aggregate_row_metrics([m_tie, m_empty, m_under])
        self.assertEqual(agg["empty_rows"], 1)
        self.assertEqual(agg["underfilled_rows"], 1)
        self.assertEqual(agg["full_rows"], 1)
        self.assertEqual(agg["near_tie_bins"]["eq_0"], 1)

    def test_f2ui_ordering_and_v2_fingerprint_distinct_from_v1(self):
        # NaN < -inf < -1.0 < -0.0 == +0.0 < +1.0 < +inf
        self.assertLess(ggml_top_k_f2ui(float("nan")), ggml_top_k_f2ui(float("-inf")))
        self.assertLess(ggml_top_k_f2ui(float("-inf")), ggml_top_k_f2ui(-1.0))
        self.assertLess(ggml_top_k_f2ui(-1.0), ggml_top_k_f2ui(-0.0))
        self.assertEqual(ggml_top_k_f2ui(-0.0), ggml_top_k_f2ui(0.0))
        self.assertLess(ggml_top_k_f2ui(0.0), ggml_top_k_f2ui(1.0))
        self.assertLess(ggml_top_k_f2ui(1.0), ggml_top_k_f2ui(float("inf")))

        v2_fp = judge_v2.compute_judge_fingerprint()
        self.assertEqual(len(v2_fp), 64)
        self.assertNotEqual(
            v2_fp,
            "73e1d26fc46006c4d0d35bd16da98ff46665e57be9427346bcaa0540b6221f4d",
        )

    def test_symmetric_difference_regret_nan_ordering_excess_ids_and_private_stage_reached(self):
        # 1. Identical set in reversed order with large dynamic range has EXACT 0.0 regret (no FP64 sum drift)
        ref = [1e6 + 0.1 * i for i in range(64)] + [1e-4 * i for i in range(64)]
        mask = [0.0] * 128
        canon_ids = stable_cpu_top_k(ref, 64, use_f32_key=False)
        rev_ids = list(reversed(canon_ids))
        m_same = evaluate_row_selection(ref, mask, rev_ids, 64)
        self.assertEqual(m_same.non_tied_substitutions, 0)
        self.assertEqual(m_same.regret, 0.0)
        self.assertFalse(m_same.changed)

        # 2. NaN in ref_scores sorts cleanly below finite values without breaking total order
        nan_ref = [float("nan"), 2.0, -5.0, float("nan"), 1.0, 0.5]
        nan_mask = [0.0] * 6
        m_nan = evaluate_row_selection(nan_ref, nan_mask, [1, 4, 5], 3)
        self.assertEqual(m_nan.non_tied_substitutions, 0)
        self.assertEqual(m_nan.regret, 0.0)

        # 3. Excess candidate IDs (> k) cannot cheat recall and are flagged in invalid_ids
        m_excess = evaluate_row_selection([5.0, 4.0, 3.0, 2.0], [0.0] * 4, [2, 3, 0, 1], 2)
        self.assertEqual(m_excess.invalid_ids, 2)
        self.assertEqual(m_excess.non_tied_substitutions, 2)

        # 4. Failing stage5_private_fixtures must keep stage_reached == 4 (not 5)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cand = td_p / "cand.metal"
            cand.write_text(
                "// kernel_lightning_indexer_f16 FC_lightning_indexer_amd_nh\n",
                encoding="utf-8",
            )
            priv_dir = td_p / "priv"
            priv_dir.mkdir()
            (priv_dir / "cases.json").write_text(
                json.dumps([{"name": "priv_1", "nh": 4, "nkv": 64, "nbatch": 4, "pattern": "rank_flip", "seed": 9, "top_k": 8}]),
                encoding="utf-8",
            )

            def fake_run(_bin, args, debug_layer=False, timeout=180.0):
                del debug_layer, timeout
                mode = args[args.index("--mode") + 1]
                if mode == "audit":
                    return 0, {"ok": True, "registry_id": "0x1", "th_max": 768, "th_width": 64}, ""
                seed = args[args.index("--seed") + 1]
                nt = 1 if seed == "9" else 0
                return 0, {
                    "ok": True,
                    "nmse": 1e-12,
                    "cand_vs_oracle": {
                        "non_tied_substitutions": nt,
                        "min_tie_aware_recall": 1.0 if nt == 0 else 0.99,
                        "changed_row_fraction": 0.0 if nt == 0 else 1.0,
                        "max_regret": 0.0,
                        "duplicates": 0,
                        "invalid_ids": 0,
                        "masked_leaks": 0,
                        "forbidden_mask_leaks": 0,
                        "mask_mismatch": 0,
                    },
                    "base_vs_oracle": {"non_tied_substitutions": 0},
                    "selector_parity": {"cand_metal_vs_cpu_mismatch": 0, "ref32_metal_vs_cpu_mismatch": 0},
                }, ""

            with mock.patch.object(judge_v2, "ensure_harness_binary", return_value=Path("/bin/true")), mock.patch.object(
                judge_v2, "_run_harness", side_effect=fake_run
            ):
                verdict = judge_v2.evaluate_candidate(
                    cand,
                    submission_id="test_priv_fail",
                    private_fixtures_dir=priv_dir,
                    skip_bench=True,
                )
            self.assertEqual(verdict["status"], "fail")
            self.assertEqual(verdict["stage_reached"], 4)
            self.assertFalse(verdict["private_summary"]["passed"])
            self.assertIn("stage5_private_fixtures failed", verdict["error"])


if __name__ == "__main__":
    unittest.main()
