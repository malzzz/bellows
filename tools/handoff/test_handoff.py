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

    def test_path_map_relocation_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            orig_root = td_p / "orig_repo"
            reloc_root = td_p / "reloc_repo"
            (orig_root / "subs").mkdir(parents=True)
            (reloc_root / "subs").mkdir(parents=True)

            cand = orig_root / "subs" / "r01.metal"
            cand.write_text("// baseline kernel\n", encoding="utf-8")
            reloc_cand = reloc_root / "subs" / "r01.metal"
            reloc_cand.write_text("// baseline kernel\n", encoding="utf-8")
            sha = sha256_file(cand)

            ledger = reloc_root / "ledger.csv"
            with ledger.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    ["submission_id", "candidate_file", "candidate_sha256", "judge_sha256", "status", "speedup_geomean", "th_max"]
                )
                # Recorded path points to original root (unmodified provenance)
                w.writerow(["r01", str(cand), sha, "b" * 64, "pass", "1.0", "768"])

            # Delete original file so only relocated copy exists!
            cand.unlink()
            idx_unmapped = build_index(ledger, reloc_root / "subs")
            self.assertFalse(idx_unmapped["valid"])

            idx_mapped = build_index(
                ledger,
                reloc_root / "subs",
                path_maps=[(str(orig_root), str(reloc_root))],
            )
            self.assertTrue(idx_mapped["valid"], idx_mapped["errors"])
            self.assertEqual(idx_mapped["passing_candidates"][0]["recorded_candidate_file"], str(cand))
            self.assertEqual(idx_mapped["passing_candidates"][0]["candidate_file"], str(reloc_cand))

    def test_v2_selection_aware_handoff_and_negative_controls(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sol_dir = td_p / "solutions"
            sol_dir.mkdir()
            sol_ok = sol_dir / "cand_ok.metal"
            sol_ok.write_text("// exact kernel\n", encoding="utf-8")
            sha_ok = sha256_file(sol_ok)
            judge_sha = "c" * 64
            base_sha = "d" * 64
            dev_rid = "0x0000000100000c41"

            verdict_ok = _write_json(
                td_p / "verdict_ok.json",
                {
                    "schema_version": "bellows.judge_verdict.v2",
                    "judge_version": "v2",
                    "submission_id": "v2_sub_01",
                    "candidate_sha256": sha_ok,
                    "judge_sha256": judge_sha,
                    "baseline_sha256": base_sha,
                    "device_registry_id": dev_rid,
                    "status": "pass",
                    "timing_state": "timed_pass",
                    "stage_reached": 6,
                    "worst_nmse": 1.1e-7,
                    "selection_summary": {
                        "strict_non_tied_substitutions": 0,
                        "strict_min_tie_aware_recall": 1.0,
                        "mask_violations": 0,
                        "selector_parity_mismatches": 0,
                    },
                    "stages": {
                        "stage1_static_pso": {"passed": True},
                        "stage2_smoke_debug": {"passed": True},
                        "stage3_stress": {"passed": True},
                        "stage4_selection_fixtures": {"passed": True},
                        "stage5_holdout_perturbed": {"passed": True},
                        "stage6_bench_aba": {"passed": True},
                    },
                },
            )
            ledger_v2 = td_p / "ledger_v2.csv"
            with ledger_v2.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "submission_id", "judge_version", "candidate_file", "candidate_sha256",
                        "judge_sha256", "status", "timing_state", "strict_non_tied_subs",
                        "mask_violations", "selector_parity_mismatches",
                        "speedup_active_geomean", "speedup_geomean", "th_max",
                    ]
                )
                w.writerow([
                    "v2_sub_01", "v2", "cand_ok.metal", sha_ok, judge_sha, "pass",
                    "timed_pass", "0", "0", "0", "1.15", "1.18", "768",
                ])

            intake_v2 = _write_json(
                td_p / "INTAKE_v2.json",
                {
                    "schema_version": "bellows.intake.v2",
                    "target_engine": "bellows-llama",
                    "ledger_sha256": sha256_file(ledger_v2),
                    "candidates": [
                        {
                            "id": "li_exact_v2",
                            "operator": "lightning_indexer",
                            "submission_id": "v2_sub_01",
                            "run_id": "run_20261226_01",
                            "workload_id": "nemochonk_64k_pp512_nh4_k2048",
                            "solution_file": "cand_ok.metal",
                            "solution_sha256": sha_ok,
                            "judge_sha256": judge_sha,
                            "baseline_sha256": base_sha,
                            "device_registry_id": dev_rid,
                            "timing_state": "timed_pass",
                            "verdict_file": str(verdict_ok),
                            "verdict_sha256": sha256_file(verdict_ok),
                            "toggle_env": "TOSH_LI_W64_DISABLE",
                            "contract": {
                                "precision_class": "strict_fp32_accum",
                                "wave64_verified": True,
                                "th_max": 768,
                                "alignment_guards": "DK=128 F16 K arbitrary shapes",
                                "fallback_rule": "TOSH_LI_W64_DISABLE=1 reverts to baseline",
                            },
                        }
                    ],
                    "excluded": [],
                },
            )
            pilot_v2 = _write_json(
                td_p / "PILOT_v2.json",
                {
                    "schema_version": "bellows.pilot.v2",
                    "target_engine": "bellows-llama",
                    "intake_sha256": sha256_file(intake_v2),
                    "ready": [
                        {
                            "id": "li_exact_v2",
                            "run_id": "run_20261226_01",
                            "solution_sha256": sha_ok,
                            "judge_sha256": judge_sha,
                            "baseline_sha256": base_sha,
                            "workload_id": "nemochonk_64k_pp512_nh4_k2048",
                            "device_registry_id": dev_rid,
                            "toggle_env": "TOSH_LI_W64_DISABLE",
                            "toggle_off_verified": True,
                            "mtl_debug_layer_clean": True,
                            "dispatch_hits": 8,
                            "unexpected_fallbacks": 0,
                            "th_max_audit": {"passed": True, "th_width": 64, "th_max": 768},
                            "mutation_check": {
                                "passed": True,
                                "mutant_description": "swapped key 2047/2048 by 2^-13",
                                "failing_test": "judge_v2 stage4_selection_fixtures",
                            },
                            "indexer_selection_check": {
                                "passed": True,
                                "top_k": 2048,
                                "non_tied_substitutions": 0,
                                "mask_violations": 0,
                                "report_path": str(verdict_ok),
                                "report_sha256": sha256_file(verdict_ok),
                            },
                            "tests": [{"name": "test-backend-ops LIGHTNING_INDEXER", "passed": 32, "failed": 0}],
                        }
                    ],
                    "excluded": [],
                },
            )
            kl_rep = _write_json(td_p / "kl_v2.json", {"passed": True, "mean_kl": 0.0001, "max_tv": 0.001})
            compare_v2 = _write_json(
                td_p / "COMPARE_v2.json",
                {
                    "schema_version": "bellows.compare.v2",
                    "target_engine": "bellows-llama",
                    "pilot_sha256": sha256_file(pilot_v2),
                    "results": [
                        {
                            "id": "li_exact_v2",
                            "run_id": "run_20261226_01",
                            "solution_sha256": sha_ok,
                            "judge_sha256": judge_sha,
                            "baseline_sha256": base_sha,
                            "workload_id": "nemochonk_64k_pp512_nh4_k2048",
                            "device_registry_id": dev_rid,
                            "timing_state": "timed_pass",
                            "decision": "accept",
                            "same_binary_toggle": True,
                            "paired_rounds": 3,
                            "primary_speedup": 1.12,
                            "decode_regression_pct": 0.0,
                            "safety": {"max_power_w": 680.0, "max_temp_c": 70.0, "guard_trips": 0},
                            "quality": {
                                "kl_check": {
                                    "passed": True,
                                    "mean_kl": 0.0001,
                                    "max_tv": 0.001,
                                    "truncated_lower_bound_only": True,
                                    "report_path": str(kl_rep),
                                    "report_sha256": sha256_file(kl_rep),
                                },
                                "indexer_selection_check": {
                                    "passed": True,
                                    "non_tied_substitutions": 0,
                                    "mask_violations": 0,
                                    "report_path": str(verdict_ok),
                                    "report_sha256": sha256_file(verdict_ok),
                                },
                            },
                        }
                    ],
                },
            )

            # Control passes full v2 chain
            self.assertTrue(build_index(ledger_v2, sol_dir, require_v2=True)["valid"])
            self.assertEqual(validate_intake(intake_v2, ledger_v2, solutions_root=sol_dir, require_v2=True), [])
            self.assertEqual(validate_pilot(pilot_v2, intake_v2, require_v2=True), [])
            self.assertEqual(validate_compare(compare_v2, pilot_v2, require_v2=True), [])

            # v1 artifacts MUST NOT qualify as v2
            ledger_v1, sol_v1, intake_v1, pilot_v1, compare_v1 = self._fixture(td_p / "v1" if not (td_p / "v1").mkdir() else td_p / "v1")
            self.assertFalse(build_index(ledger_v1, sol_v1, require_v2=True)["valid"])
            self.assertTrue(validate_intake(intake_v1, ledger_v1, solutions_root=sol_v1, require_v2=True))
            self.assertTrue(validate_pilot(pilot_v1, intake_v1, require_v2=True))
            self.assertTrue(validate_compare(compare_v1, pilot_v1, require_v2=True))

            # Mutant 1: verdict with non_tied_substitutions=1 (like candidate 05) MUST fail intake v2
            mut_v = json.loads(verdict_ok.read_text(encoding="utf-8"))
            mut_v["selection_summary"]["strict_non_tied_substitutions"] = 1
            verdict_mut = _write_json(td_p / "verdict_mut.json", mut_v)
            in_mut_doc = json.loads(intake_v2.read_text(encoding="utf-8"))
            in_mut_doc["candidates"][0]["verdict_file"] = str(verdict_mut)
            in_mut_doc["candidates"][0]["verdict_sha256"] = sha256_file(verdict_mut)
            in_mut = _write_json(td_p / "INTAKE_mut.json", in_mut_doc)
            errs_mut = validate_intake(in_mut, ledger_v2, solutions_root=sol_dir, require_v2=True)
            self.assertTrue(any("strict_non_tied_substitutions" in e for e in errs_mut))

            # Mutant 2: truncated verdict JSON MUST fail
            trunc_v = td_p / "verdict_trunc.json"
            trunc_v.write_text('{"schema_version": "bellows.judge_verdict.v2"', encoding="utf-8")
            in_tr_doc = json.loads(intake_v2.read_text(encoding="utf-8"))
            in_tr_doc["candidates"][0]["verdict_file"] = str(trunc_v)
            in_tr_doc["candidates"][0]["verdict_sha256"] = sha256_file(trunc_v)
            in_tr = _write_json(td_p / "INTAKE_trunc.json", in_tr_doc)
            errs_tr = validate_intake(in_tr, ledger_v2, solutions_root=sol_dir, require_v2=True)
            self.assertTrue(any("truncated JSON" in e for e in errs_tr))

            # Mutant 3: untimed_pass in COMPARE v2 MUST fail decision='accept'
            c_un_doc = json.loads(compare_v2.read_text(encoding="utf-8"))
            c_un_doc["results"][0]["timing_state"] = "untimed_pass"
            c_un_doc["results"][0]["quality"]["kl_check"]["truncated_lower_bound_only"] = False
            c_un = _write_json(td_p / "COMPARE_untimed.json", c_un_doc)
            errs_un = validate_compare(c_un, pilot_v2, require_v2=True)
            self.assertTrue(any("timing_state" in e for e in errs_un))
            self.assertTrue(any("truncated_lower_bound_only" in e for e in errs_un))

            # Mutant 4: PILOT_v2 / COMPARE_v2 binding a DIFFERENT candidate's passing verdict or a stub JSON MUST fail!
            other_v = json.loads(verdict_ok.read_text(encoding="utf-8"))
            other_v["candidate_sha256"] = "f" * 64
            verdict_other = _write_json(td_p / "verdict_other.json", other_v)
            p_other_doc = json.loads(pilot_v2.read_text(encoding="utf-8"))
            p_other_doc["ready"][0]["indexer_selection_check"]["report_path"] = str(verdict_other)
            p_other_doc["ready"][0]["indexer_selection_check"]["report_sha256"] = sha256_file(verdict_other)
            p_other_doc["ready"][0]["run_id"] = "run_wrong_99"
            p_other = _write_json(td_p / "PILOT_other.json", p_other_doc)
            errs_po = validate_pilot(p_other, intake_v2, require_v2=True)
            self.assertTrue(any("candidate_sha256" in e for e in errs_po), errs_po)
            self.assertTrue(any("run_id" in e for e in errs_po), errs_po)

            stub_v = _write_json(td_p / "verdict_stub.json", {"passed": True, "non_tied_substitutions": 0})
            c_stub_doc = json.loads(compare_v2.read_text(encoding="utf-8"))
            c_stub_doc["results"][0]["quality"]["indexer_selection_check"]["report_path"] = str(stub_v)
            c_stub_doc["results"][0]["quality"]["indexer_selection_check"]["report_sha256"] = sha256_file(stub_v)
            c_stub = _write_json(td_p / "COMPARE_stub.json", c_stub_doc)
            errs_cs = validate_compare(c_stub, pilot_v2, require_v2=True)
            self.assertTrue(any("bellows.judge_verdict.v2" in e for e in errs_cs), errs_cs)

            # Mutant 5: INTAKE_v2 verdict missing stage2_smoke_debug (incomplete evidence) or active_gm < 1.0 MUST fail!
            inc_v = json.loads(verdict_ok.read_text(encoding="utf-8"))
            del inc_v["stages"]["stage2_smoke_debug"]
            verdict_inc = _write_json(td_p / "verdict_inc.json", inc_v)
            in_inc_doc = json.loads(intake_v2.read_text(encoding="utf-8"))
            in_inc_doc["candidates"][0]["verdict_file"] = str(verdict_inc)
            in_inc_doc["candidates"][0]["verdict_sha256"] = sha256_file(verdict_inc)
            in_inc = _write_json(td_p / "INTAKE_inc.json", in_inc_doc)
            errs_inc = validate_intake(in_inc, ledger_v2, solutions_root=sol_dir, require_v2=True)
            self.assertTrue(any("stage2_smoke_debug" in e for e in errs_inc), errs_inc)

            # Mutant 6: v2 ledger row with strict_non_tied_subs=1 MUST fail build_index(require_v2=True)
            bad_ledger = td_p / "ledger_v2_bad.csv"
            bad_ledger.write_text(
                ledger_v2.read_text(encoding="utf-8").replace(",timed_pass,0,0,0,", ",timed_pass,1,0,0,"),
                encoding="utf-8",
            )
            idx_bad = build_index(bad_ledger, sol_dir, require_v2=True)
            self.assertFalse(idx_bad["valid"])
            self.assertTrue(any("strict_non_tied_subs=0" in e for e in idx_bad["errors"]))
            self.assertEqual(idx_bad["timing_state_counts"]["timed_pass"], 1)

            # Mutant 7: longest-prefix-first path_map resolution
            from handoff.handoff_check import apply_path_map

            self.assertEqual(
                apply_path_map("/a/b/file.metal", [("/a", "/x"), ("/a/b", "/y")]),
                "/y/file.metal",
            )

    def test_v2_rejects_inconsistent_timing_state_bool_zero_truncated_report_and_engine_switch(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sol_dir = td_p / "solutions"
            sol_dir.mkdir()
            sol = sol_dir / "cand.metal"
            sol.write_text("// ok\n", encoding="utf-8")
            sha = sha256_file(sol)
            judge_sha = "c" * 64
            base_sha = "d" * 64
            dev_rid = "0x0000000100000c41"

            # 1. Ledger row with status=pass + timing_state=failed (or status=fail + timing_state=timed_pass) MUST fail
            for bad_status, bad_ts in (("pass", "failed"), ("pass", "skipped"), ("fail", "timed_pass")):
                bad_l = td_p / f"ledger_{bad_status}_{bad_ts}.csv"
                with bad_l.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        [
                            "submission_id", "judge_version", "candidate_file", "candidate_sha256",
                            "judge_sha256", "status", "timing_state", "strict_non_tied_subs",
                            "mask_violations", "selector_parity_mismatches",
                            "speedup_active_geomean", "speedup_geomean", "th_max",
                        ]
                    )
                    w.writerow(["s1", "v2", "cand.metal", sha, judge_sha, bad_status, bad_ts, "0", "0", "0", "", "", "768"])
                idx = build_index(bad_l, sol_dir, require_v2=True)
                self.assertFalse(idx["valid"], (bad_status, bad_ts, idx))
                self.assertTrue(any("contradicts timing_state" in e for e in idx["errors"]), idx["errors"])

            # 2. Bound report using JSON bool false == 0, missing stages/nmse, or untimed_pass MUST fail PILOT_v2 & COMPARE_v2
            bad_v = _write_json(
                td_p / "verdict_bool_trunc.json",
                {
                    "schema_version": "bellows.judge_verdict.v2",
                    "judge_version": "v2",
                    "status": "pass",
                    "timing_state": "untimed_pass",
                    "candidate_sha256": sha,
                    "judge_sha256": judge_sha,
                    "baseline_sha256": base_sha,
                    "device_registry_id": dev_rid,
                    "stages": {"stage4_selection_fixtures": {"passed": True}},
                    "selection_summary": {
                        "strict_non_tied_substitutions": False,
                        "mask_violations": False,
                        "selector_parity_mismatches": False,
                    },
                },
            )
            intake = _write_json(
                td_p / "INTAKE_v2.json",
                {
                    "schema_version": "bellows.intake.v2",
                    "target_engine": "bellows-llama",
                    "candidates": [
                        {
                            "id": "c1",
                            "operator": "lightning_indexer",
                            "run_id": "r1",
                            "solution_sha256": sha,
                            "judge_sha256": judge_sha,
                            "baseline_sha256": base_sha,
                            "workload_id": "w1",
                            "device_registry_id": dev_rid,
                            "timing_state": "timed_pass",
                            "toggle_env": "TOSH_X_DISABLE",
                        }
                    ],
                },
            )
            # PILOT_v2 omitting target_engine AND binding bool/truncated/untimed report MUST fail on all counts
            pilot = _write_json(
                td_p / "PILOT_v2_bad.json",
                {
                    "schema_version": "bellows.pilot.v2",
                    "intake_sha256": sha256_file(intake),
                    "ready": [
                        {
                            "id": "c1",
                            "run_id": "r1",
                            "solution_sha256": sha,
                            "judge_sha256": judge_sha,
                            "baseline_sha256": base_sha,
                            "workload_id": "w1",
                            "device_registry_id": dev_rid,
                            "toggle_env": "TOSH_X_DISABLE",
                            "toggle_off_verified": True,
                            "mtl_debug_layer_clean": True,
                            "dispatch_hits": 8,
                            "unexpected_fallbacks": 0,
                            "th_max_audit": {"passed": True, "th_width": 64, "th_max": 768},
                            "mutation_check": {"passed": True, "mutant_description": "m", "failing_test": "t"},
                            "indexer_selection_check": {
                                "passed": True,
                                "top_k": 2048,
                                "non_tied_substitutions": 0,
                                "mask_violations": 0,
                                "report_path": str(bad_v),
                                "report_sha256": sha256_file(bad_v),
                            },
                            "tests": [{"name": "t", "passed": 1, "failed": 0}],
                        }
                    ],
                    "excluded": [],
                },
            )
            p_errs = validate_pilot(pilot, intake, require_v2=True)
            self.assertTrue(any("pilot.target_engine" in e for e in p_errs), p_errs)
            self.assertTrue(any("worst_nmse" in e for e in p_errs), p_errs)
            self.assertTrue(any("stage2_smoke_debug" in e for e in p_errs), p_errs)
            self.assertTrue(any("timing_state" in e for e in p_errs), p_errs)
            self.assertTrue(any("strict_non_tied_substitutions" in e for e in p_errs), p_errs)

            # 3. COMPARE_v2 switching target_engine to bellows-train against a PILOT_v2 missing target_engine MUST fail
            comp = _write_json(
                td_p / "COMPARE_v2_switch.json",
                {
                    "schema_version": "bellows.compare.v2",
                    "target_engine": "bellows-train",
                    "pilot_sha256": sha256_file(pilot),
                    "results": [
                        {
                            "id": "c1",
                            "run_id": "r1",
                            "solution_sha256": sha,
                            "judge_sha256": judge_sha,
                            "baseline_sha256": base_sha,
                            "workload_id": "w1",
                            "device_registry_id": dev_rid,
                            "timing_state": "timed_pass",
                            "decision": "accept",
                            "same_binary_toggle": True,
                            "paired_rounds": 2,
                            "primary_speedup": 1.2,
                            "decode_regression_pct": 0.0,
                            "safety": {"max_power_w": 500.0, "max_temp_c": 65.0, "guard_trips": 0},
                            "quality": {"checks_1_to_4_passed": True, "fp64_fd_passed": True},
                        }
                    ],
                },
            )
            c_errs = validate_compare(comp, pilot, require_v2=True)
            self.assertTrue(any("compare.target_engine" in e for e in c_errs), c_errs)


if __name__ == "__main__":
    unittest.main()
