"""Unit and invariant tests for C15-A / C15-B trace reader, simulator, and loop analyzer."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools.c15.analyze_c15b import (
    _rankdata_2d,
    _spearman_rho,
    analyze_loop_passes,
    verify_identical_prefixes,
    write_heatmap_svg,
)
from tools.c15.cache_sim import (
    ExactClassLRUGroup,
    build_budgeted_groups,
    count_ubatch_freqs,
    rank_group_pass_max,
    rank_group_pass_rr,
    rank_group_pooled,
    replay_policy,
)
from tools.c15.live_validate import export_prot_tables, parse_stage_prot_log
from tools.c15.trace_v2 import (
    CMIT_FMT,
    HDR_FMT,
    LAYER_FMT,
    ROUT_FMT,
    STAG_FMT,
    STEP_FMT,
    read_trace_v2,
    verify_layer_map,
)


def _write_synthetic_trace(path: Path) -> None:
    """Write a synthetic 2-physical-layer (1 looped 3x, 1 non-looped) MOETRC02 trace."""
    arch = b"inkling2_loop"
    n_virt = 4
    n_phys = 2
    n_expert = 32
    n_used = 4
    eb = 4096
    with open(path, "wb") as f:
        f.write(struct.pack(HDR_FMT, b"MT02HDR0", 2, len(arch), n_virt, n_phys, n_expert, n_used, 0, 0.0, 0))
        f.write(arch)
        # virt 0 -> phys 0 pass 0 (n_passes=1)
        # virt 1 -> phys 1 pass 0 (n_passes=3)
        # virt 2 -> phys 1 pass 1 (n_passes=3)
        # virt 3 -> phys 1 pass 2 (n_passes=3)
        specs = [
            (0, 0, 0, 1),
            (1, 1, 0, 3),
            (2, 1, 1, 3),
            (3, 1, 2, 3),
        ]
        for vl, pl, pi, np_l in specs:
            f.write(struct.pack(LAYER_FMT, vl, pl, pi, np_l, 1, 0, -1, 0, 0, 0, eb, 256, 0, 0, 0))

        # Stages: 1 = stage_a, 2 = stage_b
        for sid, name in [(1, b"stage_a"), (2, b"stage_b")]:
            f.write(struct.pack(STAG_FMT, b"MT02STAG", sid, len(name)))
            f.write(name)

        # Warmup record (req_id = -1) must be skipped by skip_warmup=True
        f.write(struct.pack(ROUT_FMT, b"MT02ROUT", 1, 100, -1, -1, 0, 1, 0, 0, 0, n_used, 1, 0, 0, 0, eb))
        f.write(np.array([0, 1, 2, 3], dtype="<i4").tobytes())

        # Eval seq 2..17: req 1 (stage_a) uses experts 0..3 on pass 0, 4..7 on pass 1, 8..11 on pass 2
        # req 2 (stage_b) uses experts 16..19 on pass 0, 20..23 on pass 1, 24..27 on pass 2
        seq = 2
        for req_id, sess_id, stage_id, base in [(1, 10, 1, 0), (2, 11, 2, 16), (3, 20, 1, 0), (4, 21, 2, 16)]:
            for step in range(4):
                for vl, pl, pi, _ in specs:
                    ids = np.array([base + pi * 4 + k for k in range(n_used)], dtype="<i4")
                    f.write(
                        struct.pack(
                            ROUT_FMT,
                            b"MT02ROUT",
                            seq,
                            seq * 1000,
                            req_id,
                            sess_id,
                            stage_id,
                            1,
                            vl,
                            pl,
                            pi,
                            n_used,
                            1,
                            step,
                            step,
                            0,
                            eb,
                        )
                    )
                    f.write(ids.tobytes())
                f.write(struct.pack(STEP_FMT, b"MT02STEP", seq, seq * 1000, seq * 1000 + 500, req_id, sess_id, stage_id, 1, 1, 1, step, step))
                f.write(struct.pack(CMIT_FMT, b"MT02CMIT", seq, seq * 1000 + 500, req_id, sess_id, stage_id, 0, 0, 1))
                seq += 1


class TestC15Toolkit(unittest.TestCase):
    def test_trace_roundtrip_and_layer_map(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mt02"
            _write_synthetic_trace(p)
            tr = read_trace_v2(p, skip_warmup=True)
            info = verify_layer_map(tr)
            self.assertTrue(info["verified"])
            self.assertEqual(info["n_layer_virt"], 4)
            self.assertEqual(info["n_layer_phys"], 2)
            self.assertEqual(info["n_looped_phys"], 1)
            self.assertEqual(info["max_passes"], 3)
            self.assertEqual(tr.stage_name(0), "")
            self.assertEqual(tr.stage_name(1), "stage_a")
            self.assertEqual(tr.stage_name(2), "stage_b")
            # Warmup record skipped
            self.assertTrue(all(r.req_id >= 0 for r in tr.routes))
            self.assertEqual(sum(c.n_committed for c in tr.commits), 16)

    def test_shared_physical_weight_single_counted_and_stage_transition_charged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mt02"
            _write_synthetic_trace(p)
            tr = read_trace_v2(p, skip_warmup=True)

            # Budget for 16 total slots (phys 0 + phys 1 share 1 group because equal expert_bytes=4096)
            # 16 + 1 pad slot = 17 * 4096 = 69632 bytes
            groups = build_budgeted_groups(tr.header, total_budget_bytes=17 * 4096, pass_weighted=True)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].n_slots, 16)
            # Physical layer 1 appears 3x in virt layers, must appear ONCE in phys_layers
            self.assertEqual(groups[0].phys_layers, (0, 1))
            self.assertEqual(groups[0].layer_passes, {0: 1, 1: 3})

            train_routes = [r for r in tr.routes if r.req_id in (1, 2)]
            test_routes = [r for r in tr.routes if r.req_id in (3, 4)]
            freqs = count_ubatch_freqs(train_routes, stage_names=tr.stages)
            g_rank = {g.group_id: rank_group_pooled(g, freqs["global"]) for g in groups}
            s_rank = {
                st: {g.group_id: rank_group_pooled(g, cnt, freqs["global"]) for g in groups}
                for st, cnt in freqs["stage"].items()
            }

            m_eager = replay_policy(
                "stage_eager",
                groups,
                test_routes,
                committed_tokens=8,
                stage_names=tr.stages,
                mode="prot_lru_eager",
                rho=1.0,
                global_rank=g_rank,
                stage_rank=s_rank,
            )
            # Stage switches once (stage_a -> stage_b): eager transition MUST charge nonzero transition_bytes!
            self.assertEqual(m_eager.stage_transitions, 1)
            self.assertGreater(m_eager.transition_bytes, 0)
            self.assertGreater(m_eager.cold_fill_bytes, 0)
            # After eager fill of all 16 stage experts (4 in phys 0 + 12 in phys 1), hit rate should be 100%!
            self.assertAlmostEqual(m_eager.hit_rate_small, 1.0, places=6)

            # Static bypass must have 0 evictions and 0 demand_evict_fill_bytes
            m_static = replay_policy(
                "global_static",
                groups,
                test_routes,
                committed_tokens=8,
                stage_names=tr.stages,
                mode="static_bypass",
                rho=1.0,
                global_rank=g_rank,
                cold_preload=True,
            )
            self.assertEqual(m_static.evictions, 0)
            self.assertEqual(m_static.demand_evict_fill_bytes, 0)
            self.assertGreater(m_static.bypass_miss_bytes, 0)

    def test_pass_stratified_deduplication_and_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mt02"
            _write_synthetic_trace(p)
            tr = read_trace_v2(p, skip_warmup=True)
            # Identical prefix check: req 1 and req 3 have identical routes
            pref = verify_identical_prefixes(tr, [(1, 3), (2, 4)])
            self.assertTrue(pref["all_exact"])

            # Pass overlap on req 1+3: pass 0 uses 0..3, pass 1 uses 4..7, pass 2 uses 8..11 -> disjoint top-4!
            ana = analyze_loop_passes(tr, req_ids=[1, 3], n_boot=50, seed=7)
            self.assertEqual(ana["looped_phys"], [1])
            p02 = ana["layers"][1]["pairs"]["p0_p2"]
            self.assertEqual(p02["top8_shared"], 0)
            self.assertAlmostEqual(p02["tvd"], 1.0, places=6)
            self.assertAlmostEqual(p02["jsd_bits"], 1.0, places=6)

            # Deduplication check in pass-stratified rankings
            groups = build_budgeted_groups(tr.header, total_budget_bytes=20 * 4096, pass_weighted=True)
            freqs = count_ubatch_freqs(tr.routes, stage_names=tr.stages)
            rr = rank_group_pass_rr(groups[0], freqs["pass"])
            mx = rank_group_pass_max(groups[0], freqs["pass"])
            self.assertEqual(len(rr), len(set(rr)))
            self.assertEqual(len(mx), len(set(mx)))
            self.assertEqual(len(rr), 2 * tr.header.n_expert)

    def test_missing_label_fallback_and_duplicate_record_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mt02"
            _write_synthetic_trace(p)
            tr = read_trace_v2(p, skip_warmup=True)
            groups = build_budgeted_groups(tr.header, total_budget_bytes=17 * 4096, pass_weighted=True)
            train_routes = [r for r in tr.routes if r.req_id in (1, 2)]
            test_routes = [r for r in tr.routes if r.req_id in (3, 4)]
            freqs = count_ubatch_freqs(train_routes, stage_names=tr.stages)
            g_rank = {g.group_id: rank_group_pooled(g, freqs["global"]) for g in groups}
            s_rank = {
                st: {g.group_id: rank_group_pooled(g, cnt, freqs["global"]) for g in groups}
                for st, cnt in freqs["stage"].items()
            }
            # Missing label override (stage="") must cleanly fall back to global_rank with 0 stage transitions
            m_miss = replay_policy(
                "missing_fallback",
                groups,
                test_routes,
                committed_tokens=8,
                stage_names=tr.stages,
                mode="prot_lru_lazy",
                rho=0.5,
                global_rank=g_rank,
                stage_rank=s_rank,
                stage_override={3: "", 4: ""},
            )
            self.assertEqual(m_miss.stage_transitions, 0)
            self.assertIn("<missing>", m_miss.tail_stalls_mib_by_stage)

            # Duplicate (eval_seq, virt_layer) mutation MUST be rejected by verify_layer_map
            tr.routes.append(tr.routes[0])
            with self.assertRaises(AssertionError):
                verify_layer_map(tr)

    def test_export_prot_tables_and_oldest_first_demotion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tr_path = td_p / "synth.mt02"
            _write_synthetic_trace(tr_path)
            manifest_path = td_p / "manifest.json"
            manifest = {
                "requests": [
                    {"req_id": 1, "session_id": 10, "split": "train", "stage": "stage_a"},
                    {"req_id": 2, "session_id": 11, "split": "train", "stage": "stage_b"},
                    {"req_id": 3, "session_id": 20, "split": "test", "stage": "stage_a"},
                    {"req_id": 4, "session_id": 21, "split": "test", "stage": "stage_b"},
                ]
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            meta = export_prot_tables(tr_path, manifest_path, td_p / "out", stage_rho=0.75, global_rho=0.50, fallback_rho=0.50)
            self.assertEqual(meta["train_sessions"], [10, 11])
            self.assertEqual(meta["test_sessions"], [20, 21])
            st_text = Path(meta["stage_prot_path"]).read_text(encoding="utf-8")
            self.assertIn("MOECACHE_STAGE_PROT_V1", st_text)
            self.assertIn("STAGE __default__ 0.500000", st_text)
            self.assertIn("STAGE stage_a 0.750000", st_text)
            self.assertIn("STAGE stage_b 0.750000", st_text)

            # Verify log parser catches both enabled stats and disable kill-switch
            st_on = parse_stage_prot_log(
                "llama_moe_cache: stage_prot enabled from 'x.prot' (2 stages across 1 groups; protected slots: a=10)\n"
                "llama_moe_cache: stage_prot: switches = 4 (fallback = 1), prot_hits = 123, prot_fills = 45\n"
            )
            self.assertFalse(st_on["disabled"])
            self.assertEqual(st_on["switches"], 4)
            self.assertEqual(st_on["fallback_switches"], 1)
            self.assertEqual(st_on["prot_hits"], 123)
            self.assertEqual(st_on["prot_fills"], 45)
            st_dis = parse_stage_prot_log("llama_moe_cache: stage_prot disabled via TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1\n")
            self.assertTrue(st_dis["disabled"])

            # Verify age-merged demotion puts stale protected slot AHEAD of fresher unprotected slot in list[0],
            # and uses normalized token age across mixed-pass layers (phys 0 is 1x, phys 1 is 3x)!
            tr = read_trace_v2(tr_path, skip_warmup=True)
            groups = build_budgeted_groups(tr.header, total_budget_bytes=17 * 4096, pass_weighted=True)
            sg = ExactClassLRUGroup(groups[0], use_pass_weight=True, exact_f32=True)
            sg.set_protected_lazy([(0, 1), (0, 2), (1, 10)])
            sg.plan(0, np.array([[1, 2, 3, 4]], dtype=np.int32))  # clock[0]: 0->1; (0,1) & (0,2) last_use=0
            sg.plan(1, np.array([[10, 11, 12, 13]], dtype=np.int32))  # clock[1]: 0->1; (1,10) last_use=0
            # Advance phys 1 by 3 passes (= 1 token) and phys 0 by 1 token; use unprotected (0,5) freshly
            for _ in range(3):
                sg.plan(1, np.array([[14, 15, 16, 17]], dtype=np.int32))  # clock[1] -> 4 (age of (1,10) = 4/3 = 1.333)
            sg.plan(0, np.array([[2, 5, 6, 7]], dtype=np.int32))  # clock[0]: 1->2; (0,2) & (0,5) last_use=1 (age=1.0), (0,1) age=2.0
            k_old = sg.make_key(0, 1)    # age = (2 - 0) / 1 = 2.0 (oldest)
            k_mid = sg.make_key(1, 10)   # age = (4 - 0) / 3 = 1.333 (middle, despite last_use=0 == k_old!)
            k_new = sg.make_key(0, 2)    # age = (2 - 1) / 1 = 1.0 (newest protected)
            k_unp = sg.make_key(0, 5)    # unprotected in list 0, age = (2 - 1) / 1 = 1.0
            for k in (k_old, k_mid, k_new, k_unp):
                sg.crf[k] = 1.0
            sg.set_protected_lazy([])  # demote all three via normalized-age merge
            s_old = sg.slot_map[0][1]
            s_mid = sg.slot_map[1][10]
            s_new = sg.slot_map[0][2]
            s_unp = sg.slot_map[0][5]
            order = []
            cur = sg.head[0]
            while cur >= 0:
                order.append(cur)
                cur = sg.next[cur]
            # Stale demoted slots (age 2.0, 1.333) MUST precede fresher unprotected slot (age 1.0) in list 0!
            self.assertLess(order.index(s_old), order.index(s_mid))
            self.assertLess(order.index(s_mid), order.index(s_unp))
            self.assertLess(order.index(s_unp), order.index(s_new))

    def test_rho1_prot_class_fallback_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mt02"
            _write_synthetic_trace(p)
            tr = read_trace_v2(p, skip_warmup=True)
            # Tiny 8-slot cache where ALL 8 slots are protected (rho=1.0)
            groups = build_budgeted_groups(tr.header, total_budget_bytes=9 * 4096, pass_weighted=True)
            self.assertEqual(groups[0].n_slots, 8)
            sg = ExactClassLRUGroup(groups[0], use_pass_weight=True, exact_f32=True)
            sg.set_protected_lazy([(0, e) for e in range(8)])
            # Fill all 8 slots with protected keys 0..7
            sg.plan(0, np.array([[0, 1, 2, 3]], dtype=np.int32))
            sg.plan(0, np.array([[4, 5, 6, 7]], dtype=np.int32))
            self.assertEqual(sg.n_filled, 8)
            self.assertEqual(sg.head[0], -1)
            # Next miss (unprotected experts 8..11) MUST evict LRU from PROT_CLASS (0..3) without crashing
            h, cf, ef, cm, ev, dl = sg.plan(0, np.array([[8, 9, 10, 11]], dtype=np.int32))
            self.assertEqual((h, cf, ef, ev), (0, 0, 4, 4))
            for e in range(4):
                self.assertFalse(sg.is_resident(0, e))
            for e in range(4, 12):
                self.assertTrue(sg.is_resident(0, e))

            # Verify replay_policy mirrors C++ get_slot_map bypass when min(n_tokens*n_used, n_expert) > n_slots
            # Here n_slots=8, n_used=4: a 3-token ubatch has 3*4=12 > 8 so it must take the large-batch path
            from tools.c15.trace_v2 import RouteRecord
            big_route = RouteRecord(
                eval_seq=99, t_ns=1, req_id=1, session_id=1, stage_id=0, phase=0,
                virt_layer=0, phys_layer=0, pass_idx=0, n_expert_used=4, n_tokens=3,
                pos_min=0, pos_max=2, expert_bytes=4096,
                ids=np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32),
            )
            m = replay_policy("slot_cap_bypass", groups, [big_route], 1, tr.stages, mode="lru")
            self.assertEqual(m.hits_small, 0)
            self.assertEqual(m.misses_small, 0)
            self.assertEqual(m.prefill_miss_experts, 4)

    def test_vectorized_spearman_ties_svg_width_and_trace_bounds(self) -> None:
        # 1. Vectorized average-rank Spearman matches scalar reference on zero-heavy tied arrays
        rng = np.random.default_rng(123)
        a = rng.integers(0, 4, size=(25, 64)).astype(np.float64)
        b = rng.integers(0, 4, size=(25, 64)).astype(np.float64)
        a[0] = 0.0  # all-tied edge case
        ra = _rankdata_2d(a)
        rb = _rankdata_2d(b)
        ra -= ra.mean(axis=1, keepdims=True)
        rb -= rb.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)
        vec = np.where(denom > 0.0, (ra * rb).sum(axis=1) / np.maximum(denom, 1e-30), 0.0)
        for i in range(a.shape[0]):
            self.assertAlmostEqual(float(vec[i]), _spearman_rho(a[i], b[i]), places=12)

        # 2. SVG heatmap width accommodates long titles and XML-escapes special chars
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mt02"
            _write_synthetic_trace(p)
            tr = read_trace_v2(p, skip_warmup=True)
            ana = analyze_loop_passes(tr, req_ids=[1, 3], n_boot=20, seed=7)
            svg_path = Path(td) / "long_title.svg"
            long_title = "GLM-5.4 Held-Out Loop Overlap (32 Agent Requests, 2x Loop blk.26..53) <A & B>"
            write_heatmap_svg(ana, svg_path, long_title)
            txt = svg_path.read_text(encoding="utf-8")
            self.assertIn("&lt;A &amp; B&gt;", txt)
            import xml.etree.ElementTree as ET
            root = ET.fromstring(txt)
            self.assertGreaterEqual(int(root.attrib["width"]), 16 + int(len(long_title) * 8.8))

            # 3. Binary reader rejects truncated arch_len, truncated stage name, negative shape, and duplicate header
            p_arch = Path(td) / "trunc_arch.mt02"
            p_arch.write_bytes(struct.pack(HDR_FMT, b"MT02HDR0", 2, 100, 0, 0, 8, 2, 0, 0.0, 0) + b"short")
            with self.assertRaises(ValueError):
                read_trace_v2(p_arch)

            p_stag = Path(td) / "trunc_stag.mt02"
            p_stag.write_bytes(
                struct.pack(HDR_FMT, b"MT02HDR0", 2, 4, 0, 0, 8, 2, 0, 0.0, 0) + b"test"
                + struct.pack(STAG_FMT, b"MT02STAG", 1, 50) + b"abc"
            )
            with self.assertRaises(ValueError):
                read_trace_v2(p_stag)

            p_neg = Path(td) / "neg_rout.mt02"
            p_neg.write_bytes(
                struct.pack(HDR_FMT, b"MT02HDR0", 2, 4, 0, 0, 8, 2, 0, 0.0, 0) + b"test"
                + struct.pack(ROUT_FMT, b"MT02ROUT", 1, 0, 1, 1, 0, 1, 0, 0, 0, -2, -2, 0, 0, 0, 1024) + b"\x00" * 16
            )
            with self.assertRaises(ValueError):
                read_trace_v2(p_neg)

            p_dup = Path(td) / "dup_hdr.mt02"
            hdr_bytes = struct.pack(HDR_FMT, b"MT02HDR0", 2, 4, 0, 0, 8, 2, 0, 0.0, 0) + b"test"
            p_dup.write_bytes(hdr_bytes + hdr_bytes)
            with self.assertRaises(ValueError):
                read_trace_v2(p_dup)


if __name__ == "__main__":
    unittest.main()
