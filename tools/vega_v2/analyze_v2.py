#!/usr/bin/env python3
"""Offline analysis & table printer for Bellows V2 artifacts under runs/vega/V2/."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "runs" / "vega" / "V2"

SIZE_NAMES = {
    4096: "4 KiB",
    16384: "16 KiB",
    24576: "24 KiB",
    98304: "96 KiB",
    262144: "256 KiB",
    1048576: "1 MiB",
    3637248: "3.47 MiB",
    11304960: "10.78 MiB",
    67108864: "64 MiB",
}


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_matrix(mat: dict[str, Any]) -> None:
    cells = mat["cells"]
    print(f"=== MATRIX SUMMARY ({len(cells)} cells) ===")
    total_vp = sum(c.get("verify_pass", 0) for c in cells)
    total_vf = sum(c.get("verify_fail", 0) for c in cells)
    for c in cells:
        for k in ("serial_b2b", "batched_1cb", "batched_pipelined"):
            sub = c.get(k)
            if isinstance(sub, dict):
                total_vp += sub.get("verify_pass", 0)
                total_vf += sub.get("verify_fail", 0)
    print(f"Total verified transfers (incl. b2b & batched): pass={total_vp}, fail={total_vf}\n")

    # Group by (topology, path, size)
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for c in cells:
        if c["status"] != "ok":
            continue
        key = (c["topology"], c["path"], int(c["size"]))
        groups.setdefault(key, []).append(c)

    print("--- By Topology x Path x Size (median across pairs in topology) ---")
    order_topos = ["same_dev", "intra_duo_headless", "intra_duo_display", "cross_duo"]
    order_paths = ["same_dev_blit", "peer_blit_nosig", "peer_blit_handoff", "host_stage_event", "host_stage_cpu", "host_stage_memcpy"]
    for topo in order_topos:
        for path in order_paths:
            rows = [(sz, groups[(topo, path, sz)]) for sz in sorted(SIZE_NAMES) if (topo, path, sz) in groups]
            if not rows:
                continue
            print(f"\n[{topo}] {path} ({len(rows[0][1])} pairs):")
            print(f"  {'Size':>10} | {'Cold1':>7} | {'Ser p50':>8} | {'Ser p95':>8} | {'B2B p50':>8} | {'srcGPU':>7} | {'dstGPU':>7} | {'dstKrn':>7} | {'SerGB/s':>7} | {'1CB us':>8} | {'1CB_GPU':>8} | {'1CB GB/s':>8} | {'Pipe us':>8} | {'PipeGB/s':>8}")
            for sz, clist in rows:
                cold = statistics.median(c["setup"]["cold_first_transfer_us"] for c in clist)
                sp50 = statistics.median(c["serial"]["wall_us"]["p50"] for c in clist)
                sp95 = statistics.median(c["serial"]["wall_us"]["p95"] for c in clist)
                sgpu_vals = [c["serial"]["src_gpu_us"]["p50"] for c in clist if c["serial"]["src_gpu_us"]["n"] > 0]
                sgpu = statistics.median(sgpu_vals) if sgpu_vals else -1.0
                dgpu = statistics.median(c["serial"]["dst_gpu_us"]["p50"] for c in clist)
                dkrn = statistics.median(c["serial"]["dst_kernel_us"]["p50"] for c in clist)
                sgbps = statistics.median(c["serial"]["useful_gbps_wall_p50"] for c in clist)
                b2b_vals = [c["serial_b2b"]["wall_us"]["p50"] for c in clist if isinstance(c.get("serial_b2b"), dict)]
                b2b = f"{statistics.median(b2b_vals):8.2f}" if b2b_vals else f"{'-':>8}"
                b1_vals = [c["batched_1cb"] for c in clist if isinstance(c.get("batched_1cb"), dict)]
                if b1_vals:
                    b1_u = f"{statistics.median(x['us_per_copy_wall']['p50'] for x in b1_vals):8.2f}"
                    b1_g = f"{statistics.median(x['us_per_copy_dst_gpu']['p50'] for x in b1_vals):8.2f}"
                    b1_bw = f"{statistics.median(x['useful_gbps_dst_gpu']['p50'] for x in b1_vals):8.2f}"
                else:
                    b1_u = b1_g = b1_bw = f"{'-':>8}"
                bp_vals = [c["batched_pipelined"] for c in clist if isinstance(c.get("batched_pipelined"), dict)]
                if bp_vals:
                    bp_u = f"{statistics.median(x['us_per_copy_wall']['p50'] for x in bp_vals):8.2f}"
                    bp_bw = f"{statistics.median(x['useful_gbps_wall']['p50'] for x in bp_vals):8.2f}"
                else:
                    bp_u = bp_bw = f"{'-':>8}"
                sg_s = f"{sgpu:7.2f}" if sgpu >= 0 else f"{'-':>7}"
                print(f"  {SIZE_NAMES[sz]:>10} | {cold:7.1f} | {sp50:8.2f} | {sp95:8.2f} | {b2b} | {sg_s} | {dgpu:7.2f} | {dkrn:7.2f} | {sgbps:7.3f} | {b1_u} | {b1_g} | {b1_bw} | {bp_u} | {bp_bw}")

    print("\n--- All 12 Ordered Pairs + 4 Self at Core Sizes (4K, 16K, 256K, 1M, 10.78M, 64M) ---")
    for sz in (4096, 16384, 262144, 1048576, 11304960, 67108864):
        print(f"\nSize = {SIZE_NAMES[sz]} ({sz} B):")
        by_pair: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        for c in cells:
            if int(c["size"]) == sz:
                by_pair.setdefault((c["src"], c["dst"]), {})[c["path"]] = c
        for (s, d) in sorted(by_pair):
            p = by_pair[(s, d)]
            parts = []
            for pname in ("same_dev_blit", "peer_blit_nosig", "peer_blit_handoff", "host_stage_event", "host_stage_cpu"):
                if pname not in p:
                    continue
                c = p[pname]
                if c["status"] != "ok":
                    parts.append(f"{pname}=UNAVAIL({c.get('reason')})")
                else:
                    ser_p50 = c["serial"]["wall_us"]["p50"]
                    ser_p95 = c["serial"]["wall_us"]["p95"]
                    dgpu = c["serial"]["dst_gpu_us"]["p50"]
                    b1 = c.get("batched_1cb")
                    bp = c.get("batched_pipelined")
                    bw_str = ""
                    if isinstance(b1, dict):
                        bw_str = f" 1cb={b1['useful_gbps_dst_gpu']['p50']:.2f}GB/s(w={b1['useful_gbps_wall']['p50']:.2f})"
                    elif isinstance(bp, dict):
                        bw_str = f" pipe={bp['useful_gbps_wall']['p50']:.2f}GB/s"
                    parts.append(f"{pname}={ser_p50:.1f}/{ser_p95:.1f}us(gpu={dgpu:.1f}{bw_str})")
            print(f"  {s}->{d}: " + " | ".join(parts))


def summarize_setup(setup: dict[str, Any]) -> None:
    print("\n=== FIRST-USE SETUP SUMMARY ===")
    for pair, d in setup.get("pairs", {}).items():
        print(f"Pair {pair} (same_pg={d['same_peer_group']}):")
        for e in d["entries"]:
            sz = SIZE_NAMES.get(int(e["size"]), str(e["size"]))
            wv = e["warm_remote_view_us"]
            wh = e["warm_host_stage_alloc_us"]
            print(
                f"  {sz:>10}: priv_alloc={e['first_priv_alloc_us']:7.1f}us | "
                f"rv_first={e['first_remote_view_us']:6.1f}us rv_warm={wv['p50']:5.1f}/{wv['p95']:5.1f}us (n={wv['n']}) | "
                f"host_first={e['first_host_stage_alloc_us']:7.1f}us host_warm={wh['p50']:7.1f}/{wh['p95']:7.1f}us (n={wh['n']})"
            )


def summarize_decomp(v2_dir: Path) -> None:
    for tag in ("decomp16k_2_3", "decomp16k_3_2", "decomp16k_0_1", "decomp16k_2_0"):
        d = load_json(v2_dir / f"{tag}.json")
        if not d:
            continue
        print(f"\n=== {tag} (src={d['src']} -> dst={d['dst']}) ===")
        print(f"  {'Op':<22} | {'Size':>8} | {'Status':>7} | {'Wall p50':>8} | {'Wall p95':>8} | {'Enc p50':>7} | {'srcGPU':>7} | {'dstGPU':>7} | {'srcKrn':>7} | {'dstKrn':>7} | {'B2B p50':>8} | {'1CB/Pipe':>14}")
        for c in d["cells"]:
            sz = SIZE_NAMES.get(int(c["size"]), f"{c['size']}B")
            if c["status"] != "ok":
                print(f"  {c['path']:<22} | {sz:>8} | UNAVAIL | ({c.get('reason')})")
                continue
            ser = c["serial"]
            sg = f"{ser['src_gpu_us']['p50']:7.2f}" if ser["src_gpu_us"]["n"] else f"{'-':>7}"
            dg = f"{ser['dst_gpu_us']['p50']:7.2f}" if ser["dst_gpu_us"]["n"] else f"{'-':>7}"
            sk = f"{ser['src_kernel_us']['p50']:7.2f}" if ser["src_kernel_us"]["n"] else f"{'-':>7}"
            dk = f"{ser['dst_kernel_us']['p50']:7.2f}" if ser["dst_kernel_us"]["n"] else f"{'-':>7}"
            b2b = f"{c['serial_b2b']['wall_us']['p50']:8.2f}" if isinstance(c.get("serial_b2b"), dict) else f"{'-':>8}"
            binfo = "-"
            if isinstance(c.get("batched_1cb"), dict):
                binfo = f"1cb:{c['batched_1cb']['us_per_copy_dst_gpu']['p50']:.2f}us/{c['batched_1cb']['useful_gbps_dst_gpu']['p50']:.1f}G"
            elif isinstance(c.get("batched_pipelined"), dict):
                binfo = f"pip:{c['batched_pipelined']['us_per_copy_wall']['p50']:.1f}us/{c['batched_pipelined']['useful_gbps_wall']['p50']:.2f}G"
            print(
                f"  {c['path']:<22} | {sz:>8} | {'ok':>7} | {ser['wall_us']['p50']:8.2f} | {ser['wall_us']['p95']:8.2f} | "
                f"{ser['encode_commit_us']['p50']:7.2f} | {sg} | {dg} | {sk} | {dk} | {b2b} | {binfo:>14}"
            )


def summarize_bidir(v2_dir: Path) -> None:
    for tag in ("bidir_iso_16k_duo_b", "bidir_iso_16k_duo_a", "bidir_iso_64m_duo_b"):
        d = load_json(v2_dir / f"{tag}.json")
        if not d:
            continue
        print(f"\n=== {tag} (dev_a={d['dev_a']}, dev_b={d['dev_b']}, size={d['size']}) ===")
        print(f"  {'Arm':<33} | {'Wall p50':>9} | {'Wall p95':>9} | {'Wall max':>9} | {'AggGB/s':>7} | {'a_gpu':>7} | {'b_gpu':>7} | {'a_krn50/95':>15} | {'b_krn50/95':>15}")
        for a in d["arms"]:
            print(
                f"  {a['arm']:<33} | {a['wall_us']['p50']:9.2f} | {a['wall_us']['p95']:9.2f} | {a['wall_us']['max']:9.2f} | "
                f"{a.get('agg_useful_gbps_wall_p50', 0.0):7.2f} | "
                f"{a['a_gpu_us']['p50']:7.2f} | {a['b_gpu_us']['p50']:7.2f} | "
                f"{a['a_kernel_us']['p50']:7.1f}/{a['a_kernel_us']['p95']:7.1f} | "
                f"{a['b_kernel_us']['p50']:7.1f}/{a['b_kernel_us']['p95']:7.1f}"
            )


def summarize_exchange(v2_dir: Path) -> None:
    for tag in ("exchange_duo_b", "exchange_duo_a", "exchange_cross"):
        d = load_json(v2_dir / f"{tag}.json")
        if not d:
            continue
        print(f"\n=== {tag} ({d['dev_a']}<->{d['dev_b']}, same_pg={d['same_peer_group']}) ===")
        print(f"  {'Schedule':<20} | {'ne':>6} | {'Wire':>7} | {'Ser p50':>8} | {'Ser p95':>8} | {'Pipe p50':>8} | {'Pipe p95':>8} | {'MaxErr':>8}")
        for r in d["results"]:
            if r["status"] != "ok":
                print(f"  {r['schedule']:<20} | {r['ne']:6d} | {r['wire_bytes']:7d} | UNAVAIL ({r.get('reason')})")
                continue
            print(
                f"  {r['schedule']:<20} | {r['ne']:6d} | {r['wire_bytes']:7d} | "
                f"{r['serial_wall_us']['p50']:8.2f} | {r['serial_wall_us']['p95']:8.2f} | "
                f"{r['pipelined_us_per_round']['p50']:8.2f} | {r['pipelined_us_per_round']['p95']:8.2f} | {r['max_abs_err']:8.1e}"
            )


def summarize_allreduce(v2_dir: Path) -> None:
    d = load_json(v2_dir / "allreduce_abba.json")
    if not d:
        return
    print("\n=== LIVE test-backend-allreduce PAIRED ABBA ===")
    for grp, tmap in d.get("tests", {}).items():
        print(f"  Tests [{grp}]: " + ", ".join(f"{k}=PASS({v['dispatch']})" for k, v in tmap.items()))
    for grp, runs in d.get("perf_abba", {}).items():
        print(f"\n  Perf ABBA [{grp}]:")
        # Group by (arm, ne)
        by_arm_ne: dict[tuple[str, int], list[dict[str, Any]]] = {}
        arms_seen: list[str] = []
        nes_seen: set[int] = set()
        for run in runs:
            arm = run["arm"]
            if arm not in arms_seen:
                arms_seen.append(arm)
            for r in run["rows"]:
                by_arm_ne.setdefault((arm, r["ne"]), []).append(r)
                nes_seen.add(r["ne"])
        hdr = f"  {'ne (F32 bytes)':>18}" + "".join(f" | {a:>22}" for a in arms_seen)
        print(hdr)
        for ne in sorted(nes_seen):
            sz_b = ne * 4
            lbl = f"{ne} ({sz_b//1024}K)" if sz_b < 1048576 else f"{ne} ({sz_b//1048576}M)"
            cols = []
            for a in arms_seen:
                rs = by_arm_ne.get((a, ne), [])
                if not rs:
                    cols.append(f"{'-':>22}")
                else:
                    us_vals = [x["us_per_run"] for x in rs]
                    bus_vals = [x["bus_gbps"] for x in rs]
                    mean_u = statistics.mean(us_vals)
                    drift = (abs(us_vals[-1] - us_vals[0]) / min(us_vals[0], us_vals[-1]) * 100.0) if len(us_vals) >= 2 else 0.0
                    cols.append(f"{mean_u:7.1f}us/{statistics.mean(bus_vals):5.2f}G ({drift:3.1f}%)")
            print(f"  {lbl:>18}" + "".join(f" | {c:>22}" for c in cols))


def summarize_trace_timeline(v2_dir: Path) -> None:
    tp = v2_dir / "v4_handoff_trace.jsonl"
    if not tp.exists():
        return
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with tp.open("r", encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            by_key.setdefault((ev["op"], int(ev["size"])), []).append(ev)
    print("\n=== V4 TRACE HOST TIMELINE BREAKDOWN (MTL2 -> MTL3, single host clock) ===")
    print(
        f"  {'Op':<22} | {'Size':>8} | {'N':>4} | {'Wall p50':>8} | {'EncCom':>7} | {'Com->DstSch':>11} | "
        f"{'DstSch->Don':>11} | {'Don->Wake':>9} | {'dstKrn50/95':>13} | {'dstGPU50':>8} | {'Tail>250us':>10}"
    )
    for (op, sz), evs in by_key.items():
        walls = [e["wall_us"] for e in evs]
        encs = [e["encode_commit_us"] for e in evs]
        c2s = [
            (e["t_dst_sched_cb_ns"] - e["t_dst_commit_end_ns"]) / 1000.0
            for e in evs
            if e["t_dst_sched_cb_ns"] > 0 and e["t_dst_commit_end_ns"] > 0
        ]
        s2d = [
            (e["t_dst_done_cb_ns"] - e["t_dst_sched_cb_ns"]) / 1000.0
            for e in evs
            if e["t_dst_done_cb_ns"] > 0 and e["t_dst_sched_cb_ns"] > 0
        ]
        d2w = [
            (e["t_wait_return_ns"] - e["t_dst_done_cb_ns"]) / 1000.0
            for e in evs
            if e["t_dst_done_cb_ns"] > 0
        ]
        dkrn = sorted(e["dst_kernel_us"] for e in evs if e["dst_kernel_us"] >= 0)
        dgpu = [e["dst_gpu_us"] for e in evs if e["dst_gpu_us"] >= 0]
        tail_cnt = sum(1 for w in walls if w > 250.0) if sz <= 16384 else 0
        sz_s = SIZE_NAMES.get(sz, f"{sz}B")
        k50 = statistics.median(dkrn) if dkrn else -1.0
        k95 = dkrn[int(0.95 * (len(dkrn) - 1))] if dkrn else -1.0
        print(
            f"  {op:<22} | {sz_s:>8} | {len(evs):4d} | {statistics.median(walls):8.2f} | "
            f"{statistics.median(encs):7.2f} | "
            f"{(statistics.median(c2s) if c2s else -1.0):11.2f} | "
            f"{(statistics.median(s2d) if s2d else -1.0):11.2f} | "
            f"{(statistics.median(d2w) if d2w else -1.0):9.2f} | "
            f"{k50:6.1f}/{k95:6.1f} | {(statistics.median(dgpu) if dgpu else -1.0):8.2f} | "
            f"{(f'{tail_cnt}/{len(evs)}' if sz <= 16384 else '-'):>10}"
        )


def main() -> int:
    v2_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else V2_DIR
    setup = load_json(v2_dir / "setup_all.json")
    if setup:
        summarize_setup(setup)
    mat = load_json(v2_dir / "v2_macos_copy_matrix.json")
    if mat:
        summarize_matrix(mat)
    summarize_decomp(v2_dir)
    summarize_trace_timeline(v2_dir)
    summarize_bidir(v2_dir)
    summarize_exchange(v2_dir)
    summarize_allreduce(v2_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
