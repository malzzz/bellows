"""Unit and adversarial schema tests for tools/handoff/handoff_check.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from handoff.handoff_check import (  # noqa: E402
    build_index,
    main as handoff_main,
    sha256_file,
    validate_compare,
    validate_intake,
    validate_pilot,
)


def _write_json(path: Path, obj: dict) -> Path:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return path


class TestHandoffWorkflow(unittest.TestCase):
    def _fixture(self, td: Path) -> tuple[Path, Path, Path, Path, Path]:
        sol_dir = td / "solutions"
        sol_dir.mkdir()
        sol_a = sol_dir / "cand_a.metal"
        sol_a.write_text("// kernel a\n", encoding="utf-8")
        sol_b = sol_dir / "cand_b.metal"
        sol_b.write_text("// kernel b\n", encoding="utf-8")

        sha_a = sha256_file(sol_a)
        sha_b = sha256_file(sol_b)
        judge_sha = "a" * 64

        ledger = td / "ledger.csv"
        with ledger.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "submission_id",
                    "candidate_file",
                    "candidate_sha256",
                    "judge_sha256",
                    "status",
                    "speedup_geomean",
                    "th_max",
                ]
            )
            w.writerow(["sub_001", "cand_a.metal", sha_a, judge_sha, "pass", "1.42", "512"])
            w.writerow(["sub_002", "cand_b.metal", sha_b, judge_sha, "fail", "0.0", "256"])

        intake = _write_json(
            td / "INTAKE.json",
            {
                "schema_version": "bellows.intake.v1",
                "target_engine": "bellows-llama",
                "ledger_sha256": sha256_file(ledger),
                "candidates": [
                    {
                        "id": "li_packed_h2",
                        "submission_id": "sub_001",
                        "solution_file": "cand_a.metal",
                        "solution_sha256": sha_a,
                        "toggle_env": "TOSH_LI_W64_DISABLE",
                        "contract": {
                            "precision_class": "fp16_accum_f32_flush",
                            "wave64_verified": True,
                            "th_max": 512,
                            "alignment_guards": "DK=128, F16 K, arbitrary n_kv/n_batch",
                            "fallback_rule": "fallback to kernel_lightning_indexer_amd_mm on toggle",
                        },
                    }
                ],
                "excluded": [
                    {"id": "sub_002", "reason": "failed Stage 2 smoke correctness"}
                ],
            },
        )

        pilot = _write_json(
            td / "PILOT.json",
            {
                "schema_version": "bellows.pilot.v1",
                "intake_sha256": sha256_file(intake),
                "ready": [
                    {
                        "id": "li_packed_h2",
                        "toggle_env": "TOSH_LI_W64_DISABLE",
                        "toggle_off_verified": True,
                        "mtl_debug_layer_clean": True,
                        "dispatch_hits": 8,
                        "unexpected_fallbacks": 0,
                        "th_max_audit": {"passed": True, "th_width": 64, "th_max": 512},
                        "mutation_check": {
                            "passed": True,
                            "mutant_description": "skipped ReLU clamp in inner head loop",
                            "failing_test": "test-backend-ops -o LIGHTNING_INDEXER",
                        },
                        "tests": [
                            {"name": "test-backend-ops LIGHTNING_INDEXER", "passed": 48, "failed": 0},
                            {"name": "test-llama-archs nemochonk", "passed": 7, "failed": 0},
                        ],
                    }
                ],
                "excluded": [],
            },
        )

        kl_rep = _write_json(td / "kl_report.json", {"passed": True, "mean_kl": 0.0001, "max_tv": 0.002})
        compare = _write_json(
            td / "COMPARE.json",
            {
                "schema_version": "bellows.compare.v1",
                "target_engine": "bellows-llama",
                "pilot_sha256": sha256_file(pilot),
                "results": [
                    {
                        "id": "li_packed_h2",
                        "decision": "accept",
                        "same_binary_toggle": True,
                        "paired_rounds": 2,
                        "primary_speedup": 1.38,
                        "decode_regression_pct": 0.0,
                        "safety": {"max_power_w": 640.0, "max_temp_c": 71.0, "guard_trips": 0},
                        "quality": {
                            "kl_check": {
                                "passed": True,
                                "mean_kl": 0.0001,
                                "max_tv": 0.002,
                                "report_path": str(kl_rep),
                                "report_sha256": sha256_file(kl_rep),
                            }
                        },
                    }
                ],
            },
        )
        return ledger, sol_dir, intake, pilot, compare

    def test_full_valid_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            ledger, sol_dir, intake, pilot, compare = self._fixture(Path(td))
            idx = build_index(ledger, sol_dir)
            self.assertTrue(idx["valid"])
            self.assertEqual(len(idx["passing_candidates"]), 1)
            self.assertEqual(validate_intake(intake, ledger, solutions_root=sol_dir), [])
            self.assertEqual(validate_pilot(pilot, intake), [])
            self.assertEqual(validate_compare(compare, pilot), [])
            self.assertEqual(
                handoff_main(["compare", "--compare", str(compare), "--pilot", str(pilot)]), 0
            )

    def test_rejects_tampered_solution_and_failed_ledger_entry(self):
        with tempfile.TemporaryDirectory() as td:
            ledger, sol_dir, intake, _, _ = self._fixture(Path(td))
            (sol_dir / "cand_a.metal").write_text("// tampered\n", encoding="utf-8")
            idx = build_index(ledger, sol_dir)
            self.assertFalse(idx["valid"])
            errs = validate_intake(intake, ledger, solutions_root=sol_dir)
            self.assertTrue(any("on-disk SHA-256 mismatch" in e for e in errs))

    def test_rejects_zero_hits_missing_mutation_and_unsafe_accept(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            _, _, intake, pilot, compare = self._fixture(td_p)

            # Break hits > 0 and mutation_check in pilot
            p_doc = json.loads(pilot.read_text(encoding="utf-8"))
            p_doc["ready"][0]["dispatch_hits"] = 0
            p_doc["ready"][0]["mutation_check"]["passed"] = False
            bad_pilot = _write_json(td_p / "PILOT_bad.json", p_doc)
            errs = validate_pilot(bad_pilot, intake)
            self.assertTrue(any("dispatch_hits" in e for e in errs))
            self.assertTrue(any("mutation_check" in e for e in errs))

            # Break safety rail (>= 1120W) and KL quality in compare while keeping decision="accept"
            c_doc = json.loads(compare.read_text(encoding="utf-8"))
            c_doc["results"][0]["safety"]["max_power_w"] = 1150.0
            c_doc["results"][0]["quality"]["kl_check"]["passed"] = False
            bad_comp = _write_json(td_p / "COMPARE_bad.json", c_doc)
            c_errs = validate_compare(bad_comp, pilot)
            self.assertTrue(any("unsafe run" in e for e in c_errs))
            self.assertTrue(any("quality gate" in e for e in c_errs))
            self.assertEqual(
                handoff_main(["compare", "--compare", str(bad_comp), "--pilot", str(pilot)]), 1
            )

    def test_rejects_missing_solution_forged_kl_report_and_zero_smc(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ledger, sol_dir, intake, pilot, compare = self._fixture(td_p)

            # Delete solution file on disk: intake MUST fail, never silently skip
            (sol_dir / "cand_a.metal").unlink()
            in_errs = validate_intake(intake, ledger, solutions_root=sol_dir)
            self.assertTrue(any("not found on disk" in e for e in in_errs))

            # Forge COMPARE.json: claim passed=True while pointing at a failing kl_report.json,
            # and set max_power_w=0.0 (unmeasured SMC sensor).
            bad_kl = _write_json(td_p / "bad_kl.json", {"passed": False, "mean_kl": 0.9, "max_tv": 0.8})
            c_doc = json.loads(compare.read_text(encoding="utf-8"))
            c_doc["results"][0]["safety"]["max_power_w"] = 0.0
            c_doc["results"][0]["quality"]["kl_check"]["report_path"] = str(bad_kl)
            c_doc["results"][0]["quality"]["kl_check"]["report_sha256"] = sha256_file(bad_kl)
            forged = _write_json(td_p / "COMPARE_forged.json", c_doc)
            c_errs = validate_compare(forged, pilot)
            self.assertTrue(any("unsafe run" in e for e in c_errs))
            self.assertTrue(any("does not match report file passed" in e for e in c_errs))

            # Pointing to a missing KL report file MUST also fail
            c_doc["results"][0]["quality"]["kl_check"]["report_path"] = str(td_p / "missing_kl.json")
            missing_kl = _write_json(td_p / "COMPARE_missing_kl.json", c_doc)
            m_errs = validate_compare(missing_kl, pilot)
            self.assertTrue(any("file not found" in e for e in m_errs))


if __name__ == "__main__":
    unittest.main()
