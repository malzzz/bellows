#!/usr/bin/env python3
"""Unit tests for tools/fa_sparse_prefill_pilot/run_pilot.py."""

import pathlib
import sys
import tempfile
import unittest

PILOT_DIR = pathlib.Path(__file__).resolve().parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import run_pilot  # noqa: E402


def _make_replay(layer: int, n_batch: int, stock_ms: float, cand_ms: float, rel_l2: float, drift: float = 0.4):
    return {
        "ok": True,
        "registry_id": run_pilot.EXPECTED_REGISTRY_ID,
        "replay_dir": f"main_d65024/layer_{layer}",
        "n_batch": n_batch,
        "causal_mask_valid": True,
        "captured_attn_out": {
            "present": True,
            "vs_fp64_rel_l2": 1.3e-3,
            "vs_stock_pf_rel_l2": 0.0,
            "vs_stock_pf_max_abs": 0.0,
            "vs_stock_pf_die0_rel_l2": 0.0,
            "vs_stock_pf_die0_max_abs": 0.0,
            "nan_inf": 0,
        },
        "stock_pf_w64": {
            "a1_ms": stock_ms,
            "a2_ms": stock_ms * (1.0 + drift / 100.0),
            "mean_ms": stock_ms,
            "aba_drift_pct": drift,
        },
        "candidates": [
            {
                "name": "kernel_fa_sp_1w_q4_k8_f32",
                "mask_mode": "causal_only",
                "nwg": 1,
                "th_max": 512,
                "ms": cand_ms,
                "rel_l2": rel_l2,
                "worst_row_rel_l2": rel_l2 * 2.0,
                "nan_inf": 0,
            },
            {
                "name": "kernel_fa_sp_1w_q4_k8_f32",
                "mask_mode": "base_mask",
                "nwg": 1,
                "th_max": 512,
                "ms": cand_ms + 0.08,
                "rel_l2": rel_l2,
                "worst_row_rel_l2": rel_l2 * 2.0,
                "nan_inf": 0,
            },
        ],
    }


def _make_tel(tag: str, status: str = "ok", power: float = 420.0, temp: float = 72.0):
    return {
        "tag": tag,
        "status": status,
        "exit_code": 0 if status == "ok" else 1,
        "child_exit_code": 0 if status == "ok" else 1,
        "guard_failure": None,
        "released_ok": True,
        "peak_power_w": power,
        "peak_temp_c": temp,
        "selected_dies": [3],
        "selected_registry_ids": [run_pilot.EXPECTED_REGISTRY_ID],
        "wall_secs": 1.5,
    }


def _make_valid_summary():
    replays = {}
    for layer in (3, 17, 27, 36):
        replays[f"main_d65024_L{layer}_b512_h4"] = _make_replay(layer, 512, 38.0, 1.85, 6.0e-7)
        replays[f"main_d65024_L{layer}_b64_h4"] = _make_replay(layer, 64, 33.0, 0.45, 6.0e-7)
    return {
        "audit": {"ok": True, "registry_id": run_pilot.EXPECTED_REGISTRY_ID},
        "adversarial_debug": {
            "ok": True,
            "total_checks": 400,
            "failed_checks": 0,
            "metal_debug_active": True,
            "metal_debug_warnings": [],
        },
        "replay_debug_b512": {"ok": True, "metal_debug_active": True, "metal_debug_warnings": []},
        "replay_debug_b64": {"ok": True, "metal_debug_active": True, "metal_debug_warnings": []},
        "mutant_causal_leak": {
            "rc": 1,
            "killed": True,
            "adv_causal_poison_failures": 24,
            "adv_causal_poison_total": 24,
        },
        "mutant_base_mask_leak": {
            "rc": 1,
            "killed": True,
            "mask_poison_failures": 72,
            "mask_poison_total": 72,
        },
        "gpu_telemetry": [_make_tel("stage1_audit"), _make_tel("stage6a_mutant_causal_leak", status="child_failed")],
        "replays": replays,
    }


class PilotUnitTests(unittest.TestCase):
    def test_metal_debug_stderr_ignores_banner_and_catches_warnings(self):
        clean = (
            "2026-12-26 18:59:05.880 pilot_harness[1:2] Metal API Validation Enabled\n"
            "[bellows-gpu-run] done status=ok rc=0 profile=metal dies=[3]\n"
        )
        self.assertTrue(run_pilot.metal_debug_banner_seen(clean))
        self.assertEqual(run_pilot.check_metal_debug_stderr(clean), [])
        self.assertFalse(run_pilot.metal_debug_banner_seen("[bellows-gpu-run] done status=ok\n"))

        dirty = clean + "MTLDebugComputeCommandEncoder: buffer out of bounds warning\n"
        found = run_pilot.check_metal_debug_stderr(dirty)
        self.assertEqual(len(found), 1)
        self.assertIn("out of bounds", found[0])

    def test_make_causal_and_base_mask_leak_mutants_replace_all_guards(self):
        with tempfile.TemporaryDirectory() as td:
            dst_causal = pathlib.Path(td) / "mutant_causal.metal"
            run_pilot.make_causal_leak_mutant(run_pilot.SHADER_PATH, dst_causal)
            text_c = dst_causal.read_text(encoding="utf-8")
            self.assertNotIn("if (i11 <= causal_lim) {", text_c)
            self.assertEqual(text_c.count("MUTANT: broken causal guard"), 4)

            dst_mask = pathlib.Path(td) / "mutant_mask.metal"
            run_pilot.make_base_mask_leak_mutant(run_pilot.SHADER_PATH, dst_mask)
            text_m = dst_mask.read_text(encoding="utf-8")
            self.assertNotIn("if (isfinite(mv) && mv > -1e30f) {", text_m)
            self.assertNotIn("ok_my = isfinite(mv_my) && (mv_my > -1e30f);", text_m)
            self.assertNotIn("ok_my = ok_my && isfinite(mv_my) && (mv_my > -1e30f);", text_m)
            self.assertEqual(text_m.count("MUTANT: broken shared base-mask guard"), 4)

    def test_evaluate_gates_passes_valid_summary(self):
        res = run_pilot.evaluate_pilot_gates(_make_valid_summary())
        self.assertTrue(res["pilot_passed"], res["errors"])
        self.assertEqual(res["errors"], [])
        self.assertIn("main_b512_h4", res["best_by_split"])
        self.assertIn("main_b64_h4", res["best_by_split"])
        best512 = res["best_by_split"]["main_b512_h4"]["fastest_f32_causal"]
        self.assertAlmostEqual(best512["mean_ms"], 1.85, places=6)
        self.assertAlmostEqual(res["observed_max_power_w"], 420.0, places=3)
        self.assertAlmostEqual(res["observed_max_temp_c"], 72.0, places=3)

    def test_evaluate_gates_rejects_slow_or_inaccurate_or_noisy_or_unkilled(self):
        # 1. Slow candidate (> 12 ms/layer)
        s = _make_valid_summary()
        for layer in (3, 17, 27, 36):
            s["replays"][f"main_d65024_L{layer}_b512_h4"] = _make_replay(layer, 512, 38.0, 12.5, 6.0e-7)
        res = run_pilot.evaluate_pilot_gates(s)
        self.assertFalse(res["pilot_passed"])

        # 2. Inaccurate candidate (rel_l2 > 2e-3)
        s = _make_valid_summary()
        for layer in (3, 17, 27, 36):
            s["replays"][f"main_d65024_L{layer}_b512_h4"] = _make_replay(layer, 512, 38.0, 1.8, 3.0e-3)
        res = run_pilot.evaluate_pilot_gates(s)
        self.assertFalse(res["pilot_passed"])

        # 3. High A-B-A drift (> 3%)
        s = _make_valid_summary()
        s["replays"]["main_d65024_L3_b512_h4"] = _make_replay(3, 512, 38.0, 1.8, 6.0e-7, drift=4.2)
        res = run_pilot.evaluate_pilot_gates(s)
        self.assertFalse(res["pilot_passed"])

        # 4. Mutant not killed or only partially killed
        s = _make_valid_summary()
        s["mutant_causal_leak"]["killed"] = False
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["mutant_causal_leak"]["adv_causal_poison_failures"] = 12
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["mutant_base_mask_leak"]["killed"] = False
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        # 5. Metal debug warning present or validation banner missing
        s = _make_valid_summary()
        s["replay_debug_b512"]["metal_debug_warnings"] = ["MTLDebug error"]
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["adversarial_debug"]["metal_debug_active"] = False
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        # 6. Unsafe GPU telemetry (power >= 1120W, temp >= 82C, wrong die, or guard abort)
        s = _make_valid_summary()
        s["gpu_telemetry"][0]["peak_power_w"] = 1125.0
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["gpu_telemetry"][0]["peak_temp_c"] = 82.5
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["gpu_telemetry"][0]["selected_registry_ids"] = ["0x0000000100000c3e"]
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["gpu_telemetry"][0]["status"] = "guard_abort"
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        # 7. Missing required layer or partial candidate coverage across layers
        s = _make_valid_summary()
        del s["replays"]["main_d65024_L36_b512_h4"]
        s["replays"]["main_d65024_L99_b512_h4"] = _make_replay(99, 512, 38.0, 1.85, 6.0e-7)
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        s = _make_valid_summary()
        s["replays"]["main_d65024_L36_b512_h4"]["candidates"] = [
            c for c in s["replays"]["main_d65024_L36_b512_h4"]["candidates"] if c["mask_mode"] != "base_mask"
        ]
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])

        # 8. Captured attn_out.bin mismatch vs stock_pf_w64
        s = _make_valid_summary()
        s["replays"]["main_d65024_L3_b512_h4"]["captured_attn_out"]["vs_stock_pf_rel_l2"] = 5.0e-3
        self.assertFalse(run_pilot.evaluate_pilot_gates(s)["pilot_passed"])


if __name__ == "__main__":
    unittest.main()
