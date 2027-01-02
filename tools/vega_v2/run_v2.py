#!/usr/bin/env python3
"""Reproducible Bellows V2 runner: MacPro7,1 4x Vega II Duo copy matrix, 16 KiB
latency decomposition, V4 replayable trace handoff, and One-Shot F16 comparison.

All GPU executions are strictly serialized through tools/bellows-gpu-run.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROBE_SRC = ROOT / "tools" / "vega_v2" / "vega_v2_probe.mm"
GPU_RUN = ROOT / "tools" / "bellows-gpu-run"
ALLREDUCE_BIN = ROOT / "bellows-llama" / "build" / "bin" / "test-backend-allreduce"

CORE_SIZES = [4096, 16384, 24576, 98304, 262144, 1048576, 3637248, 11304960, 67108864]
SIZE_LABELS = {
    4096: "4 KiB",
    16384: "16 KiB",
    24576: "24 KiB (GLM-5.4 B=1 act)",
    98304: "96 KiB (GLM-5.4 B=4 act)",
    262144: "256 KiB",
    1048576: "1 MiB",
    3637248: "3.47 MiB (GLM-5.4 1-proj)",
    11304960: "10.78 MiB (GLM-5.4 1-expert)",
    67108864: "64 MiB",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compile_probe(out_bin: Path) -> Path:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang++", "-std=c++17", "-fobjc-arc", "-O2", "-Wall", "-Wextra",
        "-framework", "Metal",
        "-framework", "Foundation",
        "-framework", "CoreGraphics",
        "-framework", "IOKit",
        "-framework", "QuartzCore",
        str(PROBE_SRC), "-o", str(out_bin),
    ]
    print(f"[v2] compiling {PROBE_SRC.relative_to(ROOT)} -> {out_bin}", flush=True)
    subprocess.run(cmd, check=True)
    return out_bin


def run_guarded(
    cmd: list[str],
    *,
    profile: str,
    dies: str,
    out_dir: Path,
    tag: str,
    strict_isolation: bool = False,
    cool_to: float = 62.0,
    env_extra: dict[str, str] | None = None,
    capture_stdout: Path | None = None,
    capture_stderr: Path | None = None,
) -> dict[str, Any]:
    power_log = out_dir / f"power_{tag}.jsonl"
    summary_json = out_dir / f"summary_{tag}.json"
    full_cmd = [
        str(GPU_RUN), "run",
        "--profile", profile,
        "--dies", dies,
        "--cool-to", str(cool_to),
        "--power-log", str(power_log),
        "--summary-json", str(summary_json),
    ]
    if strict_isolation:
        full_cmd.append("--strict-die-isolation")
    full_cmd.append("--")
    if env_extra:
        full_cmd.append("env")
        for k, v in sorted(env_extra.items()):
            full_cmd.append(f"{k}={v}")
    full_cmd.extend(cmd)

    print(f"[v2] running [{tag}]: {' '.join(cmd[:6])} ...", flush=True)
    stdout_f = capture_stdout.open("w", encoding="utf-8") if capture_stdout else None
    stderr_f = capture_stderr.open("w", encoding="utf-8") if capture_stderr else None
    try:
        proc = subprocess.run(full_cmd, stdout=stdout_f, stderr=stderr_f, check=False)
    finally:
        if stdout_f:
            stdout_f.close()
        if stderr_f:
            stderr_f.close()

    if proc.returncode != 0:
        raise RuntimeError(f"guarded command [{tag}] failed with rc={proc.returncode}")
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    if summary.get("status") != "ok":
        raise RuntimeError(f"guarded command [{tag}] status={summary.get('status')} guard={summary.get('guard_failure')}")
    return summary


def assert_zero_verify_failures(data: dict[str, Any], label: str) -> None:
    if "all_pass" in data and not data["all_pass"]:
        raise RuntimeError(f"{label}: selftest all_pass=false")
    for cell in data.get("cells", []):
        if cell.get("verify_fail", 0) != 0:
            raise RuntimeError(f"{label}: cell verify_fail={cell['verify_fail']} ({cell.get('first_fail')})")
        for subkey in ("serial_b2b", "batched_1cb", "batched_pipelined"):
            sub = cell.get(subkey)
            if isinstance(sub, dict) and sub.get("verify_fail", 0) != 0:
                raise RuntimeError(f"{label}: {subkey} verify_fail={sub['verify_fail']}")
    for row in data.get("results", []):
        if row.get("serial_verify_fail", 0) != 0 or row.get("pipe_verify_fail", 0) != 0:
            raise RuntimeError(f"{label}: exchange verify_fail in {row.get('schedule')}")
    for arm in data.get("arms", []):
        if arm.get("verify_fail", 0) != 0:
            raise RuntimeError(f"{label}: bidir_iso verify_fail in {arm.get('arm')}")


def parse_allreduce_perf_output(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cur_group = ""
    pat = re.compile(
        r"^\s*(\S+)\s+(\S+)\s+ne=\s*(\d+)\s*\(([^)]+)\):\s*(\d+)\s+runs\s*-\s*([\d.]+)\s+us/run\s*-\s*([\d.]+)\s+GB/s alg\s*-\s*([\d.]+)\s+GB/s bus"
    )
    for line in text.splitlines():
        m_grp = re.match(r"^Group\s+(\[[^\]]+\]):", line.strip())
        if m_grp:
            cur_group = m_grp.group(1)
            continue
        m = pat.match(line)
        if m:
            rows.append({
                "group": cur_group,
                "method": m.group(1),
                "dtype": m.group(2),
                "ne": int(m.group(3)),
                "size_str": m.group(4).strip(),
                "n_runs": int(m.group(5)),
                "us_per_run": float(m.group(6)),
                "alg_gbps": float(m.group(7)),
                "bus_gbps": float(m.group(8)),
            })
    return rows


def parse_xdev_counts(stderr_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m = re.search(r"TOSH_XDEV\s+events=(\d+)\s+peer=(\d+)\s+generic=(\d+)", stderr_text)
    if m:
        out["xdev_events"] = int(m.group(1))
        out["xdev_peer"] = int(m.group(2))
        out["xdev_generic"] = int(m.group(3))
    m2 = re.search(r"oneshot(?:\s+collectives\s+|=)(\d+)", stderr_text)
    if m2:
        out["trace_oneshot"] = int(m2.group(1))
    m3 = re.search(
        r"one-shot all-reduce enabled for (\d+)-card groups \([^,]+,\s*([^)]+)\)",
        stderr_text,
    )
    if m3:
        out["oneshot_banner_cards"] = int(m3.group(1))
        out["oneshot_banner_mode"] = m3.group(2).strip()
    peer_banners = re.findall(r"Infinity Fabric peer transfer enabled:", stderr_text)
    if peer_banners:
        out["peer_banner_count"] = len(peer_banners)
    host_banners = re.findall(r"cross-device hand-off via shared events and host staging", stderr_text)
    if host_banners:
        out["host_stage_banner_count"] = len(host_banners)
    return out


def lookup_device_ids(topo_data: dict[str, Any], dev_idx: int) -> tuple[int, int]:
    for d in topo_data.get("devices", []):
        if int(d.get("metal_index", -1)) == dev_idx:
            return int(d.get("peer_group_id", 0)), int(d.get("xgmi_hive_id", 0))
    return 0, 0


def flatten_matrix_to_csv(cells: list[dict[str, Any]], csv_path: Path) -> None:
    fields = [
        "path", "topology", "src", "dst", "src_reg", "dst_reg", "size_bytes", "size_label",
        "status", "reason", "verify_pass", "verify_fail",
        "cold_first_us", "serial_n", "serial_wall_p50_us", "serial_wall_p95_us",
        "serial_enc_p50_us", "serial_src_gpu_p50_us", "serial_dst_gpu_p50_us",
        "serial_src_kern_p50_us", "serial_dst_kern_p50_us",
        "serial_gbps_wall_p50", "serial_gbps_dst_gpu_p50",
        "b2b_wall_p50_us", "b2b_wall_p95_us",
        "batched_1cb_k", "batched_1cb_us_per_copy_wall_p50", "batched_1cb_us_per_copy_dst_gpu_p50",
        "batched_1cb_gbps_wall_p50", "batched_1cb_gbps_dst_gpu_p50",
        "batched_pipe_k", "batched_pipe_us_per_copy_wall_p50", "batched_pipe_gbps_wall_p50",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in cells:
            sz = int(c["size"])
            topo = c.get("topology")
            if not topo:
                topo = "cross_duo" if c.get("reason") == "ineligible_peer_group" else ""
            row: dict[str, Any] = {
                "path": c["path"],
                "topology": topo,
                "src": c["src"],
                "dst": c["dst"],
                "src_reg": c.get("src_reg", ""),
                "dst_reg": c.get("dst_reg", ""),
                "size_bytes": sz,
                "size_label": SIZE_LABELS.get(sz, str(sz)),
                "status": c["status"],
                "reason": c.get("reason", ""),
                "verify_pass": c.get("verify_pass", 0),
                "verify_fail": c.get("verify_fail", 0),
            }
            if c["status"] == "ok":
                ser = c["serial"]
                setup = c["setup"]
                row.update({
                    "cold_first_us": setup["cold_first_transfer_us"],
                    "serial_n": ser["wall_us"]["n"],
                    "serial_wall_p50_us": ser["wall_us"]["p50"],
                    "serial_wall_p95_us": ser["wall_us"]["p95"],
                    "serial_enc_p50_us": ser["encode_commit_us"]["p50"],
                    "serial_src_gpu_p50_us": ser["src_gpu_us"]["p50"] if ser["src_gpu_us"]["n"] else "",
                    "serial_dst_gpu_p50_us": ser["dst_gpu_us"]["p50"] if ser["dst_gpu_us"]["n"] else "",
                    "serial_src_kern_p50_us": ser["src_kernel_us"]["p50"] if ser["src_kernel_us"]["n"] else "",
                    "serial_dst_kern_p50_us": ser["dst_kernel_us"]["p50"] if ser["dst_kernel_us"]["n"] else "",
                    "serial_gbps_wall_p50": ser["useful_gbps_wall_p50"],
                    "serial_gbps_dst_gpu_p50": ser["useful_gbps_dst_gpu_p50"],
                })
                b2b = c.get("serial_b2b")
                if isinstance(b2b, dict):
                    row["b2b_wall_p50_us"] = b2b["wall_us"]["p50"]
                    row["b2b_wall_p95_us"] = b2b["wall_us"]["p95"]
                b1 = c.get("batched_1cb")
                if isinstance(b1, dict):
                    row["batched_1cb_k"] = b1["k"]
                    row["batched_1cb_us_per_copy_wall_p50"] = b1["us_per_copy_wall"]["p50"]
                    row["batched_1cb_us_per_copy_dst_gpu_p50"] = b1["us_per_copy_dst_gpu"]["p50"]
                    row["batched_1cb_gbps_wall_p50"] = b1["useful_gbps_wall"]["p50"]
                    row["batched_1cb_gbps_dst_gpu_p50"] = b1["useful_gbps_dst_gpu"]["p50"]
                bp = c.get("batched_pipelined")
                if isinstance(bp, dict):
                    row["batched_pipe_k"] = bp["k"]
                    row["batched_pipe_us_per_copy_wall_p50"] = bp["us_per_copy_wall"]["p50"]
                    row["batched_pipe_gbps_wall_p50"] = bp["useful_gbps_wall"]["p50"]
            w.writerow(row)


def run_all(out_dir: Path, phases: set[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_bin = compile_probe(out_dir / "vega_v2_probe")
    sizes_arg = ",".join(str(s) for s in CORE_SIZES)

    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sw_vers = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    sw_build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    clang_v = subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0]

    run_meta: dict[str, Any] = {
        "schema": "bellows.v2.run_meta.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": git_rev,
        "macos_version": sw_vers,
        "macos_build": sw_build,
        "toolchain": clang_v,
        "sizes_bytes": CORE_SIZES,
        "guard_summaries": {},
    }

    if "topology" in phases:
        topo_json = out_dir / "topology.json"
        run_meta["guard_summaries"]["topology"] = run_guarded(
            [str(probe_bin), "--mode", "topology", "--out", str(topo_json)],
            profile="raw", dies="0,1,2,3", out_dir=out_dir, tag="topology",
        )
        selftest_json = out_dir / "selftest_duo_b.json"
        run_meta["guard_summaries"]["selftest"] = run_guarded(
            [str(probe_bin), "--mode", "selftest", "--src", "2", "--dst", "3", "--out", str(selftest_json)],
            profile="metal", dies="2,3", strict_isolation=True, out_dir=out_dir, tag="selftest",
            env_extra={"MTL_DEBUG_LAYER": "1"},
        )
        assert_zero_verify_failures(json.loads(selftest_json.read_text(encoding="utf-8")), "selftest")

    if "setup" in phases:
        setup_pairs = [
            ("2_3", 2, 3, "metal", "2,3", True),
            ("3_2", 3, 2, "metal", "2,3", True),
            ("0_1", 0, 1, "metal", "0,1", True),
            ("1_0", 1, 0, "metal", "0,1", True),
            ("2_0", 2, 0, "metal", "0,2", True),
            ("0_2", 0, 2, "metal", "0,2", True),
        ]
        setup_all: dict[str, Any] = {"schema": "bellows.v2.setup.v1", "pairs": {}}
        for label, s, d, prof, dies, iso in setup_pairs:
            p_out = out_dir / f"setup_{label}.json"
            run_meta["guard_summaries"][f"setup_{label}"] = run_guarded(
                [str(probe_bin), "--mode", "setup", "--src", str(s), "--dst", str(d), "--out", str(p_out)],
                profile=prof, dies=dies, strict_isolation=iso, out_dir=out_dir, tag=f"setup_{label}",
            )
            setup_all["pairs"][f"{s}->{d}"] = json.loads(p_out.read_text(encoding="utf-8"))
        (out_dir / "setup_all.json").write_text(json.dumps(setup_all, indent=2) + "\n", encoding="utf-8")

    if "matrix" in phases:
        paths_all = "same_dev_blit,peer_blit_nosig,peer_blit_handoff,host_stage_event,host_stage_cpu,host_stage_memcpy"
        # Chunk A: Headless Duo B (MTL2, MTL3) first!
        mat_b = out_dir / "matrix_duo_b.json"
        run_meta["guard_summaries"]["matrix_duo_b"] = run_guarded(
            [
                str(probe_bin), "--mode", "matrix",
                "--pairs", "3:3,2:2,2:3,3:2",
                "--sizes", sizes_arg, "--paths", paths_all,
                "--with-b2b", "--warmup", "16", "--iters", "100", "--batch-reps", "12",
                "--out", str(mat_b),
            ],
            profile="metal", dies="2,3", strict_isolation=True, out_dir=out_dir, tag="matrix_duo_b",
        )
        data_b = json.loads(mat_b.read_text(encoding="utf-8"))
        assert_zero_verify_failures(data_b, "matrix_duo_b")

        # Chunk B: Display-bearing Duo A (MTL0, MTL1)
        mat_a = out_dir / "matrix_duo_a.json"
        run_meta["guard_summaries"]["matrix_duo_a"] = run_guarded(
            [
                str(probe_bin), "--mode", "matrix",
                "--pairs", "0:0,1:1,0:1,1:0",
                "--sizes", sizes_arg, "--paths", paths_all,
                "--with-b2b", "--warmup", "16", "--iters", "100", "--batch-reps", "12",
                "--out", str(mat_a),
            ],
            profile="metal", dies="0,1", strict_isolation=True, out_dir=out_dir, tag="matrix_duo_a",
        )
        data_a = json.loads(mat_a.read_text(encoding="utf-8"))
        assert_zero_verify_failures(data_a, "matrix_duo_a")

        # Chunk C: All 8 Cross-Duo pairs (explicit peer unavailable + host staging)
        mat_x = out_dir / "matrix_cross_duo.json"
        run_meta["guard_summaries"]["matrix_cross_duo"] = run_guarded(
            [
                str(probe_bin), "--mode", "matrix",
                "--pairs", "0:2,0:3,1:2,1:3,2:0,2:1,3:0,3:1",
                "--sizes", sizes_arg, "--paths", paths_all,
                "--with-b2b", "--warmup", "16", "--iters", "100", "--batch-reps", "12",
                "--out", str(mat_x),
            ],
            profile="raw", dies="0,1,2,3", strict_isolation=False, out_dir=out_dir, tag="matrix_cross_duo",
        )
        data_x = json.loads(mat_x.read_text(encoding="utf-8"))
        assert_zero_verify_failures(data_x, "matrix_cross_duo")

        merged_cells = data_b["cells"] + data_a["cells"] + data_x["cells"]
        topo_data = json.loads((out_dir / "topology.json").read_text(encoding="utf-8")) if (out_dir / "topology.json").exists() else {}
        merged = {
            "schema": "bellows.v2.macos_copy_matrix.v1",
            "git_rev": git_rev,
            "macos_version": sw_vers,
            "macos_build": sw_build,
            "toolchain": clang_v,
            "timing_definitions": {
                "wall_us": "Single monotonic host clock (mach_absolute_time -> us) from iter start (pre-encode) to waitUntilCompleted return; validation and payload upload happen strictly outside timer.",
                "encode_commit_us": "Host clock from iter start to final [cb commit] return (for host_stage_cpu/memcpy includes cb_src wait).",
                "src_gpu_us": "Same-device (cb_src.GPUEndTime - cb_src.GPUStartTime) * 1e6; never subtracted across devices.",
                "dst_gpu_us": "Same-device (cb_dst.GPUEndTime - cb_dst.GPUStartTime) * 1e6; never subtracted across devices.",
                "src_kernel_us": "Same-device (cb_src.kernelEndTime - cb_src.kernelStartTime) * 1e6 (macOS IOAccelerator driver scheduling interval).",
                "dst_kernel_us": "Same-device (cb_dst.kernelEndTime - cb_dst.kernelStartTime) * 1e6 (macOS IOAccelerator driver scheduling interval).",
                "useful_gbps": "One-way useful payload bytes / (seconds * 1e9) [SI decimal GB/s]; counts logical payload once even for 2-hop host staging.",
            },
            "topology": topo_data,
            "cells": merged_cells,
        }
        (out_dir / "v2_macos_copy_matrix.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        flatten_matrix_to_csv(merged_cells, out_dir / "v2_macos_copy_matrix.csv")
        flatten_matrix_to_csv(merged_cells, ROOT / "docs" / "reports" / "V2_vega_macos_copy_matrix.csv")

    if "decomp16k" in phases:
        # Primary V4 replayable trace on confirmed headless Duo B (MTL2 -> MTL3)
        v4_trace = out_dir / "v4_handoff_trace.jsonl"
        d_23 = out_dir / "decomp16k_2_3.json"
        run_meta["guard_summaries"]["decomp16k_2_3"] = run_guarded(
            [
                str(probe_bin), "--mode", "decomp16k", "--src", "2", "--dst", "3",
                "--with-b2b", "--warmup", "32", "--iters", "300", "--batch-reps", "16",
                "--out", str(d_23), "--trace", str(v4_trace),
            ],
            profile="metal", dies="2,3", strict_isolation=True, out_dir=out_dir, tag="decomp16k_2_3",
        )
        assert_zero_verify_failures(json.loads(d_23.read_text(encoding="utf-8")), "decomp16k_2_3")

        # Symmetry + Display + Cross-Duo controls
        for tag, s, d, prof, dies, iso in [
            ("decomp16k_3_2", 3, 2, "metal", "2,3", True),
            ("decomp16k_0_1", 0, 1, "metal", "0,1", True),
            ("decomp16k_2_0", 2, 0, "metal", "0,2", True),
        ]:
            p_out = out_dir / f"{tag}.json"
            run_meta["guard_summaries"][tag] = run_guarded(
                [
                    str(probe_bin), "--mode", "decomp16k", "--src", str(s), "--dst", str(d),
                    "--with-b2b", "--warmup", "24", "--iters", "200", "--batch-reps", "12",
                    "--out", str(p_out),
                ],
                profile=prof, dies=dies, strict_isolation=iso, out_dir=out_dir, tag=tag,
            )
            assert_zero_verify_failures(json.loads(p_out.read_text(encoding="utf-8")), tag)

        # Bidirectional stall isolation at 16 KiB (Duo B & Duo A) and 64 MiB (Duo B)
        for tag, s, d, sz, iters, prof, dies in [
            ("bidir_iso_16k_duo_b", 2, 3, 16384, 100, "metal", "2,3"),
            ("bidir_iso_16k_duo_a", 0, 1, 16384, 100, "metal", "0,1"),
            ("bidir_iso_64m_duo_b", 2, 3, 67108864, 20, "metal", "2,3"),
        ]:
            p_out = out_dir / f"{tag}.json"
            run_meta["guard_summaries"][tag] = run_guarded(
                [
                    str(probe_bin), "--mode", "bidir_iso", "--src", str(s), "--dst", str(d),
                    "--sizes", str(sz), "--warmup", "8" if sz >= 67108864 else "16",
                    "--iters", str(iters), "--out", str(p_out),
                ],
                profile=prof, dies=dies, strict_isolation=True, out_dir=out_dir, tag=tag,
            )
            assert_zero_verify_failures(json.loads(p_out.read_text(encoding="utf-8")), tag)

        # Build V4 handoff manifest with SHA-256 + exact replay instructions
        trace_lines = sum(1 for _ in v4_trace.open("r", encoding="utf-8"))
        d23_data = json.loads(d_23.read_text(encoding="utf-8"))
        topo_data = json.loads((out_dir / "topology.json").read_text(encoding="utf-8")) if (out_dir / "topology.json").exists() else {}
        pg_id, hive_id = lookup_device_ids(topo_data, 2)
        v4_manifest = {
            "schema": "bellows.v2_to_v4.handoff.v1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_rev": git_rev,
            "macos_version": sw_vers,
            "macos_build": sw_build,
            "toolchain": clang_v,
            "primary_pair": {
                "src_metal_index": 2,
                "dst_metal_index": 3,
                "src_registry_id": d23_data["src_reg"],
                "dst_registry_id": d23_data["dst_reg"],
                "topology": "intra_duo_headless",
                "peer_group_id": pg_id,
                "xgmi_hive_id": hive_id,
            },
            "trace_file": str(v4_trace.resolve().relative_to(ROOT)),
            "trace_sha256": sha256_file(v4_trace),
            "trace_line_count": trace_lines,
            "summary_file": str(d_23.resolve().relative_to(ROOT)),
            "summary_sha256": sha256_file(d_23),
            "payload_policy": {
                "primary_size_bytes": 16384,
                "bandwidth_control_bytes": 67108864,
                "guard_bytes_each_side": 4096,
                "slot_reuse_count": 2,
                "validation": "100% payload bytes + 4 KiB head/tail guards verified outside timing every iteration",
                "staging_policy": "explicit page-aligned host allocation via newBufferWithBytesNoCopy (2-slot ring); never automatic fallback for peer paths",
            },
            "clock_policy": "All t_*_ns fields share one monotonic host clock (mach_absolute_time -> ns). src_gpu_us/dst_gpu_us and src_kernel_us/dst_kernel_us are strictly same-device intervals; never subtract timestamps across devices.",
            "replay_command": (
                "tools/bellows-gpu-run run --profile metal --dies 2,3 --strict-die-isolation --cool-to 62 -- "
                "runs/vega/V2/vega_v2_probe --mode decomp16k --src 2 --dst 3 --with-b2b --warmup 32 --iters 300 "
                "--batch-reps 16 --out runs/vega/V2/decomp16k_2_3.json --trace runs/vega/V2/v4_handoff_trace.jsonl"
            ),
        }
        (out_dir / "v4_handoff_manifest.json").write_text(json.dumps(v4_manifest, indent=2) + "\n", encoding="utf-8")

    if "exchange" in phases:
        # 5A: Standalone checked decode-size exchange (identical F16-wire & F32-wire precision)
        ex_ne = "4096,6144,8192,16384"
        for tag, a, b, prof, dies in [
            ("exchange_duo_b", 2, 3, "metal", "2,3"),
            ("exchange_duo_a", 0, 1, "metal", "0,1"),
            ("exchange_cross", 2, 0, "metal", "0,2"),
        ]:
            p_out = out_dir / f"{tag}.json"
            run_meta["guard_summaries"][tag] = run_guarded(
                [
                    str(probe_bin), "--mode", "exchange", "--src", str(a), "--dst", str(b),
                    "--sizes", ex_ne, "--warmup", "24", "--iters", "150", "--pipe-k", "9",
                    "--out", str(p_out),
                ],
                profile=prof, dies=dies, strict_isolation=True, out_dir=out_dir, tag=tag,
            )
            assert_zero_verify_failures(json.loads(p_out.read_text(encoding="utf-8")), tag)

        # 5B: Live bellows-llama test-backend-allreduce (test + paired ABBA perf)
        ar_sizes = "4096,6144,8192,16384,65536,262144,1048576,16777216"
        ar_results: dict[str, Any] = {"schema": "bellows.v2.allreduce_compare.v1", "tests": {}, "perf_abba": {}}

        arms_env = {
            "oneshot_f16": {
                "TOSH_MGPU_ONESHOT": "1",
                "TOSH_MGPU_ONESHOT_F16": "1",
                "TOSH_MGPU_ONESHOT_F32": "0",
                "TOSH_MGPU_PEER_MIN_BATCH": "1048576",
                "TOSH_MGPU_PEER_MIN_ELEMS": "67108864",
                "TOSH_MGPU_XDEV_COUNT": "1",
                "TOSH_MGPU_TRACE": "1",
            },
            "peer_f16": {
                "TOSH_MGPU_ONESHOT": "0",
                "TOSH_MGPU_PEER": "1",
                "TOSH_MGPU_EVENTS": "1",
                "TOSH_MGPU_STAGE_F16": "1",
                "TOSH_MGPU_PEER_MIN_BATCH": "0",
                "TOSH_MGPU_PEER_MIN_ELEMS": "0",
                "TOSH_MGPU_XDEV_COUNT": "1",
                "TOSH_MGPU_TRACE": "1",
            },
            "host_f16": {
                "TOSH_MGPU_ONESHOT": "0",
                "TOSH_MGPU_PEER": "0",
                "TOSH_MGPU_EVENTS": "1",
                "TOSH_MGPU_STAGE_F16": "1",
                "TOSH_MGPU_PEER_MIN_BATCH": "0",
                "TOSH_MGPU_PEER_MIN_ELEMS": "0",
                "TOSH_MGPU_XDEV_COUNT": "1",
                "TOSH_MGPU_TRACE": "1",
            },
            "oneshot_f32": {
                "TOSH_MGPU_ONESHOT": "1",
                "TOSH_MGPU_ONESHOT_F32": "1",
                "TOSH_MGPU_PEER_MIN_BATCH": "1048576",
                "TOSH_MGPU_PEER_MIN_ELEMS": "67108864",
                "TOSH_MGPU_XDEV_COUNT": "1",
                "TOSH_MGPU_TRACE": "1",
            },
            "peer_f32": {
                "TOSH_MGPU_ONESHOT": "0",
                "TOSH_MGPU_PEER": "1",
                "TOSH_MGPU_EVENTS": "1",
                "TOSH_MGPU_STAGE_F16": "0",
                "TOSH_MGPU_PEER_MIN_BATCH": "0",
                "TOSH_MGPU_PEER_MIN_ELEMS": "0",
                "TOSH_MGPU_XDEV_COUNT": "1",
                "TOSH_MGPU_TRACE": "1",
            },
        }
        # Strip trace overhead for timing arms (keep XDEV_COUNT for dispatch verification)
        perf_arms_env = {
            k: {ek: ev for ek, ev in v.items() if ek != "TOSH_MGPU_TRACE"}
            for k, v in arms_env.items()
        }

        # Correctness tests first on Duo B (MTL2,MTL3) and TP4 (0,1,2,3)
        for grp_tag, dies, grp_n, test_arm_names in [
            ("duo_b", "2,3", "2", ["oneshot_f16", "peer_f16", "host_f16", "oneshot_f32", "peer_f32"]),
            ("cross_02", "0,2", "2", ["oneshot_f16", "host_f16"]),
            ("tp4", "0,1,2,3", "4", ["oneshot_f16", "peer_f16", "oneshot_f32"]),
        ]:
            ar_results["tests"][grp_tag] = {}
            for aname in test_arm_names:
                out_txt = out_dir / f"ar_test_{grp_tag}_{aname}.stdout.txt"
                err_txt = out_dir / f"ar_test_{grp_tag}_{aname}.stderr.txt"
                run_meta["guard_summaries"][f"ar_test_{grp_tag}_{aname}"] = run_guarded(
                    [str(ALLREDUCE_BIN), "test", "-m", "native", "-n", grp_n, "-t", "f32", "-s", "4096,6144,8192,16384,65536,262144"],
                    profile="llama", dies=dies, strict_isolation=(grp_n == "2"),
                    out_dir=out_dir, tag=f"ar_test_{grp_tag}_{aname}",
                    env_extra=arms_env[aname],
                    capture_stdout=out_txt, capture_stderr=err_txt,
                )
                ar_results["tests"][grp_tag][aname] = {
                    "passed": True,
                    "dispatch": parse_xdev_counts(err_txt.read_text(encoding="utf-8")),
                    "stdout_tail": out_txt.read_text(encoding="utf-8").splitlines()[-4:],
                }

        # Paired ABBA perf on Duo B (2,3), Cross-Duo (0,2), and TP4 (0,1,2,3)
        abba_plans = [
            ("duo_b", "2,3", "2", ["oneshot_f16", "peer_f16", "host_f16", "oneshot_f32", "peer_f32",
                                   "peer_f32", "oneshot_f32", "host_f16", "peer_f16", "oneshot_f16"]),
            ("cross_02", "0,2", "2", ["oneshot_f16", "host_f16", "host_f16", "oneshot_f16"]),
            ("tp4", "0,1,2,3", "4", ["oneshot_f16", "peer_f16", "oneshot_f32",
                                     "oneshot_f32", "peer_f16", "oneshot_f16"]),
        ]
        for grp_tag, dies, grp_n, seq_arms in abba_plans:
            ar_results["perf_abba"][grp_tag] = []
            for idx_run, aname in enumerate(seq_arms):
                tag = f"ar_perf_{grp_tag}_{idx_run}_{aname}"
                out_txt = out_dir / f"{tag}.stdout.txt"
                err_txt = out_dir / f"{tag}.stderr.txt"
                run_meta["guard_summaries"][tag] = run_guarded(
                    [str(ALLREDUCE_BIN), "perf", "-m", "native", "-n", grp_n, "-t", "f32", "-s", ar_sizes, "--perf-time", "250"],
                    profile="llama", dies=dies, strict_isolation=(grp_n == "2"),
                    out_dir=out_dir, tag=tag,
                    env_extra=perf_arms_env[aname],
                    capture_stdout=out_txt, capture_stderr=err_txt,
                )
                ar_results["perf_abba"][grp_tag].append({
                    "order": idx_run,
                    "arm": aname,
                    "dispatch": parse_xdev_counts(err_txt.read_text(encoding="utf-8")),
                    "rows": parse_allreduce_perf_output(out_txt.read_text(encoding="utf-8")),
                })
        (out_dir / "allreduce_abba.json").write_text(json.dumps(ar_results, indent=2) + "\n", encoding="utf-8")

    meta_path = out_dir / "v2_run_meta.json"
    if meta_path.exists():
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        prev.setdefault("guard_summaries", {}).update(run_meta["guard_summaries"])
        run_meta["guard_summaries"] = prev["guard_summaries"]
    meta_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[v2] completed phases {sorted(phases)} -> {out_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Bellows V2 Vega II Duo copy matrix and 16 KiB analysis.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "vega" / "V2")
    ap.add_argument(
        "--phases",
        default="topology,setup,matrix,decomp16k,exchange",
        help="Comma-separated phases: topology,setup,matrix,decomp16k,exchange",
    )
    args = ap.parse_args()
    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    run_all(args.out_dir, phases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
