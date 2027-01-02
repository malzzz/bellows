"""Unit tests for C15-G multi-tier inventory and replay invariants."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from tools.c15.cache_sim import CacheGroupSpec
from tools.c15c.replay_sim import ResizableClassLRUGroup
from tools.c15g.run_c15g_live import parse_host_tier_log, summarize_c15e_miss_sources
from tools.c15g.tier_replay import (
    GIB,
    HostPolicySpec,
    HostTierCache,
    TransferCostModel,
    step_hbm_with_evict_hook,
)


class TestC15GTierReplay(unittest.TestCase):
    def _make_group(self, n_slots: int = 8) -> ResizableClassLRUGroup:
        spec = CacheGroupSpec(
            group_id=0,
            dev_id=0,
            phys_layers=(0, 1),
            layer_passes={0: 2, 1: 1},
            n_expert=16,
            n_expert_used=2,
            expert_bytes=1024 * 1024,
            n_slots=n_slots,
            n_zero=0,
            alignment=32,
            budget_bytes=n_slots * 1024 * 1024,
            host_bytes=32 * 1024 * 1024,
            weight_bytes=48 * 1024 * 1024,
        )
        return ResizableClassLRUGroup(spec, use_pass_weight=True)

    def test_step_hbm_with_evict_hook_matches_step_small(self) -> None:
        g1 = self._make_group(n_slots=6)
        g2 = self._make_group(n_slots=6)
        rng = np.random.default_rng(7)
        for step in range(40):
            pil = step % 2
            ids = rng.choice(16, size=(2, 2), replace=False).astype(np.int32)
            h1, m1, _ = g1.step_small(pil, ids, 2)
            hits_e, misses_e, evicted = step_hbm_with_evict_hook(g2, pil, ids, 2, 2)
            self.assertEqual(h1, len(hits_e))
            self.assertEqual(m1, len(misses_e))
            self.assertEqual(g1.key_of, g2.key_of)
            self.assertEqual(g1.slot_map, g2.slot_map)
            self.assertEqual(g1.list_of, g2.list_of)
            # Evicted count must equal misses once full
            if g2.n_filled == 6 and step > 4:
                self.assertLessEqual(len(evicted), len(misses_e))

    def test_unique_bytes_conservation_and_modes(self) -> None:
        eb = {0: 1024 * 1024 * 1024, 1: 1024 * 1024 * 1024}  # 1 GiB/expert for easy math
        passes = {0: 2, 1: 1}
        hbm_crf = {(0, 0): 7, (0, 1): 0, (1, 0): 6}

        def crf_fn(il: int, e: int) -> int:
            return hbm_crf.get((il, e), -1)

        # Shadow-hottest evicts highest-CRF shadow duplicate first when host is full
        pol = HostPolicySpec("test_shadow", "excl_shadow_hottest", host_budget_gib=3.0)
        hc = HostTierCache(pol, eb, passes)
        # Promote (0, 0) [CRF=7], (0, 1) [CRF=0], (1, 0) [CRF=6] into HBM2 -> all 3 enter shadow_lru
        for il, e in [(0, 0), (0, 1), (1, 0)]:
            src = hc.access_on_hbm_miss(il, e, is_large_prefill=False, promoting_to_hbm=True, hbm_crf_fn=crf_fn)
            self.assertEqual(src, "nvme_cold")
        self.assertEqual(hc.used_bytes, int(3 * GIB))
        # Now a 4th expert (1, 2) arrives (large prefill, not in HBM2) -> must evict (0, 0) [CRF=7, hottest in HBM2]!
        src = hc.access_on_hbm_miss(1, 2, is_large_prefill=True, promoting_to_hbm=False, hbm_crf_fn=crf_fn)
        self.assertEqual(src, "nvme_cold")
        self.assertFalse(hc.has((0, 0)))  # Hottest HBM2 resident dropped from host shadow
        self.assertTrue(hc.has((0, 1)))   # Coldest HBM2 frontier resident RETAINED in host!
        self.assertTrue(hc.has((1, 2)))
        self.assertEqual(hc.used_bytes, int(3 * GIB))

        # When (0, 1) is later evicted from HBM2, it promotes from shadow_lru -> main_lru at ZERO D2H cost!
        d2h = hc.on_hbm_evict(0, 1, crf_fn)
        self.assertEqual(d2h, 0)
        self.assertIn((0, 1), hc.main_lru)
        self.assertNotIn((0, 1), hc.shadow_lru)

        # Unique byte accounting never double-counts replicated keys
        snap = hc.snapshot_unique_bytes({(0, 0), (1, 0)})
        # HBM-only: (0,0)=1G; Host-only: (0,1),(1,2)=2G; Replicated: (1,0)=1G; Unique=4G
        self.assertAlmostEqual(snap["hbm_only_gib"], 1.0, places=3)
        self.assertAlmostEqual(snap["host_only_gib"], 2.0, places=3)
        self.assertAlmostEqual(snap["replicated_gib"], 1.0, places=3)
        self.assertAlmostEqual(snap["unique_in_ram_plus_hbm_gib"], 4.0, places=3)

    def test_strict_exclusive_d2h_zero_duplication(self) -> None:
        eb = {0: 1024 * 1024 * 1024}
        passes = {0: 1}
        pol = HostPolicySpec("test_d2h", "excl_strict_d2h_serial", host_budget_gib=2.0)
        hc = HostTierCache(pol, eb, passes)
        # Cold miss promoted to HBM2 -> NOT stored in Host RAM
        src = hc.access_on_hbm_miss(0, 0, False, True, lambda il, e: 1)
        self.assertEqual(src, "nvme_cold")
        self.assertEqual(hc.used_bytes, 0)
        # Evicted from HBM2 -> written back via D2H into Host RAM
        d2h = hc.on_hbm_evict(0, 0, lambda il, e: -1)
        self.assertEqual(d2h, int(GIB))
        self.assertEqual(hc.used_bytes, int(GIB))
        self.assertTrue(hc.has((0, 0)))
        # Re-promoted to HBM2 -> host hit AND removed from Host RAM (strictly exclusive)
        src2 = hc.access_on_hbm_miss(0, 0, False, True, lambda il, e: 1)
        self.assertEqual(src2, "host")
        self.assertEqual(hc.used_bytes, 0)
        snap = hc.snapshot_unique_bytes({(0, 0)})
        self.assertAlmostEqual(snap["replicated_gib"], 0.0, places=3)

    def test_loop_dedup_host_hit_between_pass0_and_pass1(self) -> None:
        eb = {26: 10 * 1024 * 1024}
        passes = {26: 2}
        pol = HostPolicySpec("test_loop", "excl_shadow_hottest", host_budget_gib=1.0, admit_large_prefill=True)
        hc = HostTierCache(pol, eb, passes)
        # Pass 0 large prefill miss on phys_layer 26, expert 5 -> NVMe cold read -> inserted in host
        s0 = hc.access_on_hbm_miss(26, 5, is_large_prefill=True, promoting_to_hbm=False, hbm_crf_fn=lambda i, e: -1)
        self.assertEqual(s0, "nvme_cold")
        # Pass 1 large prefill on SAME phys_layer 26, expert 5 -> HOST HIT!
        s1 = hc.access_on_hbm_miss(26, 5, is_large_prefill=True, promoting_to_hbm=False, hbm_crf_fn=lambda i, e: -1)
        self.assertEqual(s1, "host")
        self.assertEqual(hc.nvme_cold_count, 1)
        self.assertEqual(hc.host_hit_count, 1)

    def test_summarize_c15e_miss_sources_preserves_zero_miss_hbm_hits(self) -> None:
        eb = 10 * 1024 * 1024  # 10 MiB per expert
        lines = [
            # Event 1: 2 hits, 2 misses (1 cpu miss, 1 gpu fill -> upload_bytes = 1 * eb)
            json.dumps({
                "type": "slot_cache", "eval_seq": 1, "n_tokens": 1, "phys_il": 26, "owner": 1,
                "local_hits": 2, "cold_misses": 2, "cpu_misses": 1,
                "upload_bytes": eb, "host_hit_bytes": eb, "dio_bytes": 0, "mmap_bytes": 0,
                "reload_us": 500, "total_us": 600,
            }),
            # Event 2: 100% HBM2 hit (cold_misses == 0) - must NOT drop 4 * eb of HBM2 hits!
            json.dumps({
                "type": "slot_cache", "eval_seq": 2, "n_tokens": 1, "phys_il": 26, "owner": 1,
                "local_hits": 4, "cold_misses": 0, "cpu_misses": 0,
                "upload_bytes": 0, "host_hit_bytes": 0, "dio_bytes": 0, "mmap_bytes": 0,
                "reload_us": 10, "total_us": 20,
            }),
            # Event 3: non-looped layer with explicit expert_bytes and 100% HBM2 hit
            json.dumps({
                "type": "slot_cache", "eval_seq": 3, "n_tokens": 1, "phys_il": 5, "owner": 0,
                "local_hits": 3, "cold_misses": 0, "cpu_misses": 0, "expert_bytes": eb,
                "upload_bytes": 0, "host_hit_bytes": 0, "dio_bytes": 0, "mmap_bytes": 0,
                "reload_us": 5, "total_us": 10,
            }),
        ]
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "trace.jsonl"
            tp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            s = summarize_c15e_miss_sources(tp)
        # Expected HBM2 hits: (2 + 4 + 3) * 10 MiB = 90 MiB
        self.assertAlmostEqual(s["decode_slot"]["hbm_hit_gib"], 90.0 / 1024.0, places=3)
        self.assertEqual(s["by_die"]["MTL1"]["events"], 2)
        self.assertGreater(s["by_die"]["MTL1"]["wait_s"], 0.0)
        self.assertEqual(s["looped_26_53"]["events"], 2)
        self.assertEqual(s["non_looped"]["events"], 1)
        self.assertAlmostEqual(s["non_looped"]["hbm_hit_gib"], 30.0 / 1024.0, places=3)

    def test_parse_host_tier_log_startup_and_rebal(self) -> None:
        log = (
            "0.11.048 I llama_moe_cache: C15-G bounded host_tier enabled (policy=shadow_hot, admit_large=1): "
            "119.46 GiB across 4 dynamic pools (225 physical tensors, 181.34 GiB unique), mem_avail=151.46 GiB, headroom=32.00 GiB\n"
            "4.06.475 I llama_moe_cache: direct I/O: 335000.00 MiB read\n"
            "4.06.476 I llama_moe_cache: host_tier (policy=shadow_hot): budget = 122325.19 MiB (headroom = 32768.00 MiB), "
            "used = 122325.19 MiB (peak = 122325.19 MiB, shadow = 32423.25 MiB), hits = 265000 (871000.00 MiB, 72.10%), "
            "cold = 56000 (180500.00 MiB), cap = 48000 (154500.00 MiB), evict = 94000 (shadow = 35000), "
            "failed = 0, pressure_pauses = 3, rebal = 131, shed = 4\n"
        )
        p = parse_host_tier_log(log)
        self.assertTrue(p["enabled"])
        self.assertIsNotNone(p["startup_line"])
        self.assertEqual(p["policy"], "shadow_hot")
        self.assertEqual(p["pressure_pauses"], 3)
        self.assertEqual(p["chunks_rebalanced"], 131)
        self.assertEqual(p["chunks_shed"], 4)


if __name__ == "__main__":
    unittest.main()
