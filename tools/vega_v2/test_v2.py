#!/usr/bin/env python3
"""Unit and full-artifact integrity tests for Bellows V2 harness and outputs."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_v2  # noqa: E402
import run_v2  # noqa: E402


class TestV2Helpers(unittest.TestCase):
    def test_parse_allreduce_perf_output(self) -> None:
        sample = """
Group [MTL2,MTL3]:
  native   f32  ne=     4096 (  16.00 KiB):    2100 runs -     118.45 us/run -     0.14 GB/s alg -     0.14 GB/s bus
  native   f32  ne= 16777216 (  64.00 MiB):     120 runs -    2050.10 us/run -    32.73 GB/s alg -    32.73 GB/s bus
"""
        rows = run_v2.parse_allreduce_perf_output(sample)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["group"], "[MTL2,MTL3]")
        self.assertEqual(rows[0]["ne"], 4096)
        self.assertAlmostEqual(rows[0]["us_per_run"], 118.45, places=2)
        self.assertEqual(rows[1]["ne"], 16777216)
        self.assertAlmostEqual(rows[1]["bus_gbps"], 32.73, places=2)

    def test_parse_xdev_counts(self) -> None:
        stderr_trace = (
            "ggml_metal: one-shot all-reduce enabled for 2-card groups (dedicated 2-slot ring, f16)\n"
            "TOSH_XDEV  events=12  peer=340  generic=0\n"
            "  oneshot collectives   18\n"
        )
        got = run_v2.parse_xdev_counts(stderr_trace)
        self.assertEqual(
            got,
            {
                "xdev_events": 12,
                "xdev_peer": 340,
                "xdev_generic": 0,
                "trace_oneshot": 18,
                "oneshot_banner_cards": 2,
                "oneshot_banner_mode": "f16",
            },
        )

        stderr_perf_os = (
            "ggml_metal: one-shot all-reduce enabled for 4-card groups (dedicated 2-slot ring, f32)\n"
        )
        got_os = run_v2.parse_xdev_counts(stderr_perf_os)
        self.assertEqual(got_os, {"oneshot_banner_cards": 4, "oneshot_banner_mode": "f32"})

        stderr_hier = (
            "ggml_metal: Infinity Fabric peer transfer enabled: A -> B\n"
            "ggml_metal: Infinity Fabric peer transfer enabled: C -> D\n"
            "ggml_metal_xdev_link_reserve: cross-device hand-off via shared events and host staging (TOSH_MGPU_EVENTS)\n"
            "TOSH_XDEV  events=0  peer=66  generic=0\n"
        )
        got_h = run_v2.parse_xdev_counts(stderr_hier)
        self.assertEqual(got_h["peer_banner_count"], 2)
        self.assertEqual(got_h["host_stage_banner_count"], 1)
        self.assertEqual(got_h["xdev_peer"], 66)

    def test_lookup_device_ids(self) -> None:
        topo = {
            "devices": [
                {"metal_index": 0, "peer_group_id": 111, "xgmi_hive_id": 111},
                {"metal_index": 2, "peer_group_id": 222, "xgmi_hive_id": 222},
            ]
        }
        self.assertEqual(run_v2.lookup_device_ids(topo, 2), (222, 222))
        self.assertEqual(run_v2.lookup_device_ids(topo, 9), (0, 0))

    def test_assert_zero_verify_failures_catches_every_section(self) -> None:
        run_v2.assert_zero_verify_failures({"cells": [{"verify_fail": 0}]}, "clean")
        with self.assertRaises(RuntimeError):
            run_v2.assert_zero_verify_failures({"all_pass": False}, "selftest_fail")
        with self.assertRaises(RuntimeError):
            run_v2.assert_zero_verify_failures({"cells": [{"verify_fail": 1, "first_fail": "STALE_DATA"}]}, "serial")
        with self.assertRaises(RuntimeError):
            run_v2.assert_zero_verify_failures({"cells": [{"verify_fail": 0, "batched_1cb": {"verify_fail": 2}}]}, "b1cb")
        with self.assertRaises(RuntimeError):
            run_v2.assert_zero_verify_failures({"cells": [{"verify_fail": 0, "batched_pipelined": {"verify_fail": 1}}]}, "bpipe")
        with self.assertRaises(RuntimeError):
            run_v2.assert_zero_verify_failures({"results": [{"schedule": "x", "serial_verify_fail": 1, "pipe_verify_fail": 0}]}, "ex")
        with self.assertRaises(RuntimeError):
            run_v2.assert_zero_verify_failures({"arms": [{"arm": "a", "verify_fail": 1}]}, "iso")

    def test_flatten_matrix_preserves_unavailable_peer_explicitly(self) -> None:
        cells = [
            {
                "path": "peer_blit_handoff", "src": 0, "dst": 2, "topology": "cross_duo",
                "src_reg": "0x1", "dst_reg": "0x2", "size": 16384,
                "status": "unavailable", "reason": "ineligible_peer_group",
            },
            {
                "path": "peer_blit_handoff", "src": 2, "dst": 3, "topology": "intra_duo_headless",
                "src_reg": "0x3", "dst_reg": "0x4", "size": 16384,
                "status": "unavailable", "reason": "view_creation_failed",
            },
            {
                "path": "peer_blit_handoff", "src": 2, "dst": 3, "topology": "intra_duo_headless",
                "src_reg": "0x3", "dst_reg": "0x4", "size": 16384,
                "status": "ok", "verify_pass": 117, "verify_fail": 0,
                "setup": {"cold_first_transfer_us": 120.5},
                "serial": {
                    "wall_us": {"n": 100, "p50": 88.0, "p95": 115.0},
                    "encode_commit_us": {"p50": 18.0},
                    "src_gpu_us": {"n": 100, "p50": 2.5},
                    "dst_gpu_us": {"n": 100, "p50": 5.4},
                    "src_kernel_us": {"n": 100, "p50": 3.0},
                    "dst_kernel_us": {"n": 100, "p50": 9.5},
                    "useful_gbps_wall_p50": 0.1862,
                    "useful_gbps_dst_gpu_p50": 3.0341,
                },
                "batched_1cb": {
                    "k": 32,
                    "us_per_copy_wall": {"p50": 6.5},
                    "us_per_copy_dst_gpu": {"p50": 1.95},
                    "useful_gbps_wall": {"p50": 2.52},
                    "useful_gbps_dst_gpu": {"p50": 8.40},
                },
                "batched_pipelined": None,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.csv"
            run_v2.flatten_matrix_to_csv(cells, p)
            with p.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["status"], "unavailable")
            self.assertEqual(rows[0]["topology"], "cross_duo")
            self.assertEqual(rows[0]["reason"], "ineligible_peer_group")
            self.assertEqual(rows[0]["serial_wall_p50_us"], "")
            self.assertEqual(rows[1]["status"], "unavailable")
            self.assertEqual(rows[1]["topology"], "intra_duo_headless")
            self.assertEqual(rows[1]["reason"], "view_creation_failed")
            self.assertEqual(rows[2]["status"], "ok")
            self.assertEqual(rows[2]["serial_wall_p50_us"], "88.0")
            self.assertEqual(rows[2]["batched_1cb_gbps_dst_gpu_p50"], "8.4")

    def test_analyze_v2_offline_summaries(self) -> None:
        st = {"n": 10, "mean": 10.0, "min": 8.0, "p50": 10.0, "p95": 15.0, "p99": 18.0, "max": 20.0, "stdev": 2.0}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "setup_all.json").write_text(json.dumps({
                "pairs": {
                    "2->3": {
                        "same_peer_group": True,
                        "entries": [{
                            "size": 16384,
                            "first_priv_alloc_us": 25.0,
                            "first_remote_view_us": 16.0,
                            "warm_remote_view_us": st,
                            "first_host_stage_alloc_us": 30.0,
                            "warm_host_stage_alloc_us": st,
                        }],
                    }
                }
            }), encoding="utf-8")
            cell_ok = {
                "path": "peer_blit_handoff", "src": 2, "dst": 3, "topology": "intra_duo_headless",
                "size": 16384, "status": "ok", "verify_pass": 10, "verify_fail": 0,
                "setup": {"cold_first_transfer_us": 100.0},
                "serial": {
                    "wall_us": st, "encode_commit_us": st, "src_gpu_us": st,
                    "dst_gpu_us": st, "src_kernel_us": st, "dst_kernel_us": st,
                    "useful_gbps_wall_p50": 1.6, "useful_gbps_dst_gpu_p50": 3.0,
                },
                "serial_b2b": {"wall_us": st, "verify_pass": 10, "verify_fail": 0},
                "batched_1cb": {
                    "k": 32, "verify_pass": 32, "verify_fail": 0,
                    "us_per_copy_wall": st, "us_per_copy_dst_gpu": st,
                    "useful_gbps_wall": st, "useful_gbps_dst_gpu": st,
                },
                "batched_pipelined": None,
            }
            (d / "v2_macos_copy_matrix.json").write_text(json.dumps({"cells": [cell_ok]}), encoding="utf-8")
            (d / "decomp16k_2_3.json").write_text(json.dumps({"src": 2, "dst": 3, "cells": [cell_ok]}), encoding="utf-8")
            (d / "v4_handoff_trace.jsonl").write_text(json.dumps({
                "op": "peer_blit_handoff", "size": 16384, "verified_ok": True,
                "wall_us": 82.0, "encode_commit_us": 15.0,
                "t_iter_start_ns": 1000, "t_dst_commit_end_ns": 16000,
                "t_dst_sched_cb_ns": 41000, "t_dst_done_cb_ns": 75000,
                "t_wait_return_ns": 83000, "dst_kernel_us": 7.5, "dst_gpu_us": 5.4,
            }) + "\n", encoding="utf-8")
            (d / "bidir_iso_16k_duo_b.json").write_text(json.dumps({
                "dev_a": 2, "dev_b": 3, "size": 16384,
                "arms": [{
                    "arm": "4_bidir_blit_only_no_evdone", "verify_pass": 10, "verify_fail": 0,
                    "agg_useful_gbps_wall_p50": 0.02,
                    "wall_us": st, "a_gpu_us": st, "b_gpu_us": st,
                    "a_kernel_us": st, "b_kernel_us": st,
                }],
            }), encoding="utf-8")
            (d / "exchange_duo_b.json").write_text(json.dumps({
                "dev_a": 2, "dev_b": 3, "same_peer_group": True,
                "results": [{
                    "schedule": "oneshot_f16_1cb", "ne": 4096, "wire_bytes": 8192,
                    "status": "ok", "serial_wall_us": st, "pipelined_us_per_round": st,
                    "max_abs_err": 0.0,
                }],
            }), encoding="utf-8")
            (d / "allreduce_abba.json").write_text(json.dumps({
                "tests": {"duo_b": {"oneshot_f16": {"passed": True, "dispatch": {"trace_oneshot": 18}}}},
                "perf_abba": {"duo_b": [{"order": 0, "arm": "oneshot_f16", "dispatch": {"oneshot_banner_mode": "f16"},
                                         "rows": [{"ne": 4096, "us_per_run": 130.0, "bus_gbps": 0.12}]}]},
            }), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                analyze_v2.summarize_setup(json.loads((d / "setup_all.json").read_text(encoding="utf-8")))
                analyze_v2.summarize_matrix(json.loads((d / "v2_macos_copy_matrix.json").read_text(encoding="utf-8")))
                analyze_v2.summarize_decomp(d)
                analyze_v2.summarize_trace_timeline(d)
                analyze_v2.summarize_bidir(d)
                analyze_v2.summarize_exchange(d)
                analyze_v2.summarize_allreduce(d)
            out = buf.getvalue()
            self.assertIn("FIRST-USE SETUP SUMMARY", out)
            self.assertIn("MATRIX SUMMARY (1 cells)", out)
            self.assertIn("V4 TRACE HOST TIMELINE BREAKDOWN", out)
            self.assertIn("4_bidir_blit_only_no_evdone", out)
            self.assertIn("oneshot_f16_1cb", out)
            self.assertIn("Perf ABBA [duo_b]", out)


def validate_v2_artifacts(v2_dir: Path) -> None:
    topo = json.loads((v2_dir / "topology.json").read_text(encoding="utf-8"))
    assert topo["device_count"] == 4, f"expected 4 devices, got {topo['device_count']}"
    assert all(d.get("peer_group_matches_xgmi_hive") is True for d in topo["devices"])
    assert len(topo["pair_eligibility"]) == 12
    avail = [p for p in topo["pair_eligibility"] if p["peer_view_status"] == "available"]
    unavail = [p for p in topo["pair_eligibility"] if p["peer_view_status"] == "unavailable"]
    assert len(avail) == 4 and len(unavail) == 8, f"avail={len(avail)} unavail={len(unavail)}"

    selftest = json.loads((v2_dir / "selftest_duo_b.json").read_text(encoding="utf-8"))
    assert selftest["all_pass"] is True and len(selftest["cases"]) == 7

    setup = json.loads((v2_dir / "setup_all.json").read_text(encoding="utf-8"))
    assert len(setup["pairs"]) == 6
    for pair, pdata in setup["pairs"].items():
        assert len(pdata["entries"]) == 4, f"setup {pair}: expected 4 sizes"

    mat = json.loads((v2_dir / "v2_macos_copy_matrix.json").read_text(encoding="utf-8"))
    run_v2.assert_zero_verify_failures(mat, "v2_macos_copy_matrix")
    cells = mat["cells"]
    assert len(cells) == 576, f"expected 576 cells, got {len(cells)}"
    for c in cells:
        assert c.get("topology"), f"cell missing topology: {c}"
        assert c.get("src_reg") and c.get("dst_reg"), f"cell missing registry IDs: {c}"
    for sz in run_v2.CORE_SIZES:
        ev_pairs = {(c["src"], c["dst"]) for c in cells if c["path"] == "host_stage_event" and c["size"] == sz and c["status"] == "ok"}
        assert len(ev_pairs) == 12, f"size {sz}: expected 12 host_stage_event pairs, got {len(ev_pairs)}"
        sd_dies = {c["src"] for c in cells if c["path"] == "same_dev_blit" and c["size"] == sz and c["status"] == "ok"}
        assert sd_dies == {0, 1, 2, 3}, f"size {sz}: missing same_dev_blit dies {sd_dies}"
        peer_ok = {(c["src"], c["dst"]) for c in cells if c["path"] == "peer_blit_handoff" and c["size"] == sz and c["status"] == "ok"}
        peer_un = [c for c in cells if c["path"] == "peer_blit_handoff" and c["size"] == sz and c["status"] == "unavailable"]
        assert peer_ok == {(0, 1), (1, 0), (2, 3), (3, 2)}, f"size {sz}: bad peer_ok {peer_ok}"
        assert len(peer_un) == 8 and all(c["topology"] == "cross_duo" for c in peer_un)

    csv_raw = (v2_dir / "v2_macos_copy_matrix.csv").read_bytes()
    with (v2_dir / "v2_macos_copy_matrix.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 576
    ver_csv = run_v2.ROOT / "docs" / "reports" / "V2_vega_macos_copy_matrix.csv"
    assert ver_csv.exists(), f"missing versioned matrix CSV {ver_csv}"
    assert ver_csv.read_bytes() == csv_raw, "versioned matrix CSV out of sync with runs/vega/V2/v2_macos_copy_matrix.csv"

    manifest = json.loads((v2_dir / "v4_handoff_manifest.json").read_text(encoding="utf-8"))
    pg_id, hive_id = run_v2.lookup_device_ids(topo, int(manifest["primary_pair"]["src_metal_index"]))
    assert manifest["primary_pair"]["peer_group_id"] == pg_id
    assert manifest["primary_pair"]["xgmi_hive_id"] == hive_id
    trace_path = run_v2.ROOT / manifest["trace_file"]
    summary_path = run_v2.ROOT / manifest["summary_file"]
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == manifest["trace_sha256"], "trace SHA-256 mismatch"
    assert hashlib.sha256(summary_path.read_bytes()).hexdigest() == manifest["summary_sha256"], "summary SHA-256 mismatch"
    n_lines = 0
    for line in trace_path.open("r", encoding="utf-8"):
        ev = json.loads(line)
        assert ev["verified_ok"] is True
        assert ev["t_iter_start_ns"] <= ev["t_wait_return_ns"]
        if ev["t_dst_commit_end_ns"] > 0 and ev["t_dst_sched_cb_ns"] > 0:
            assert ev["t_dst_commit_end_ns"] <= ev["t_dst_sched_cb_ns"]
        if ev["t_dst_sched_cb_ns"] > 0 and ev["t_dst_done_cb_ns"] > 0:
            assert ev["t_dst_sched_cb_ns"] <= ev["t_dst_done_cb_ns"] <= ev["t_wait_return_ns"]
        n_lines += 1
    assert n_lines == manifest["trace_line_count"] and n_lines > 2000

    for tag in ("decomp16k_2_3", "decomp16k_3_2", "decomp16k_0_1", "decomp16k_2_0"):
        d = json.loads((v2_dir / f"{tag}.json").read_text(encoding="utf-8"))
        run_v2.assert_zero_verify_failures(d, tag)
        for c in d["cells"]:
            assert c.get("topology"), f"{tag}: cell missing topology"
            if c["status"] == "ok" and c["size"] == 0:
                assert c["verify_pass"] == 0, f"{tag}: 0-byte op {c['path']} should have verify_pass=0"

    for tag in ("bidir_iso_16k_duo_b", "bidir_iso_16k_duo_a", "bidir_iso_64m_duo_b"):
        b = json.loads((v2_dir / f"{tag}.json").read_text(encoding="utf-8"))
        run_v2.assert_zero_verify_failures(b, tag)
        assert len(b["arms"]) == 11
        for a in b["arms"]:
            if "event_only" in a["arm"]:
                assert a["verify_pass"] == 0
            else:
                assert a["verify_pass"] > 0

    for tag in ("exchange_duo_b", "exchange_duo_a", "exchange_cross"):
        ex = json.loads((v2_dir / f"{tag}.json").read_text(encoding="utf-8"))
        run_v2.assert_zero_verify_failures(ex, tag)
        for r in ex["results"]:
            if r["status"] == "ok":
                assert r["max_abs_err"] == 0.0, f"{tag}: nonzero max_abs_err in {r['schedule']}"

    ar = json.loads((v2_dir / "allreduce_abba.json").read_text(encoding="utf-8"))
    for grp, tmap in ar["tests"].items():
        for aname, info in tmap.items():
            assert info["passed"] is True
            disp = info["dispatch"]
            assert disp, f"allreduce test {grp}/{aname} missing dispatch proof"
            if aname.startswith("oneshot_"):
                assert disp.get("trace_oneshot", 0) > 0 and disp.get("oneshot_banner_mode")
            elif aname.startswith("peer_"):
                assert disp.get("xdev_peer", 0) > 0
            elif aname.startswith("host_"):
                assert disp.get("xdev_events", 0) > 0
    for grp, runs in ar["perf_abba"].items():
        for r in runs:
            disp = r["dispatch"]
            aname = r["arm"]
            assert disp, f"allreduce perf {grp}/{aname} order={r['order']} missing dispatch proof"
            if aname.startswith("oneshot_"):
                assert disp.get("oneshot_banner_mode")
            elif aname.startswith("peer_"):
                assert disp.get("xdev_peer", 0) > 0
            elif aname.startswith("host_"):
                assert disp.get("xdev_events", 0) > 0

    meta = json.loads((v2_dir / "v2_run_meta.json").read_text(encoding="utf-8"))
    gs = meta["guard_summaries"]
    assert len(gs) == 51, f"expected 51 guard summaries, got {len(gs)}"
    for k, v in gs.items():
        assert v.get("status") == "ok" and v.get("guard_failure") is None, f"guard summary failed for {k}: {v}"

    print(
        f"ARTIFACT INTEGRITY PASS: {len(cells)} matrix cells (CSV+versioned matched), "
        f"{n_lines} verified trace lines (trace+summary SHA-256 matched), "
        f"3 bidir_iso + 3 exchange + 4 decomp16k + 51/51 guard summaries + allreduce dispatch verified."
    )


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--validate-artifacts":
        validate_v2_artifacts(run_v2.ROOT / "runs" / "vega" / "V2")
        raise SystemExit(0)
    unittest.main()
