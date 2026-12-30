"""Unit tests for C15-C elastic KV/MoE residency simulator and trace validator."""
from __future__ import annotations

import math
import unittest
import numpy as np

from tools.c15.cache_sim import CacheGroupSpec, ExactClassLRUGroup
from tools.c15.trace_v2 import LayerInfo, TraceHeader
from tools.c15c.replay_sim import (
    DynamicMoECacheCluster,
    ElasticPolicyConfig,
    HardwareModel,
    ResizableClassLRUGroup,
    WorkloadRequest,
    WorkloadSuite,
    default_glm54_hardware,
    _transition_cost_s,
    _step_kv_cap,
)


class TestC15CSimulator(unittest.TestCase):
    def _make_spec(self, n_slots: int = 24) -> CacheGroupSpec:
        return CacheGroupSpec(
            group_id=0,
            dev_id=0,
            phys_layers=(10, 11),
            layer_passes={10: 2, 11: 1},
            n_expert=64,
            n_expert_used=4,
            expert_bytes=1024 * 1024,
            n_slots=n_slots,
            n_zero=0,
            alignment=256,
            budget_bytes=n_slots * 1024 * 1024,
            host_bytes=2 * 64 * 1024 * 1024,
            weight_bytes=3 * 64 * 1024 * 1024,
        )

    def test_exact_parity_with_c15ab_class_lru(self) -> None:
        """ResizableClassLRUGroup without resizes must match ExactClassLRUGroup 100%."""
        spec = self._make_spec(20)
        ref = ExactClassLRUGroup(spec, use_pass_weight=True)
        dut = ResizableClassLRUGroup(spec, use_pass_weight=True)
        rng = np.random.default_rng(12345)
        for step in range(40):
            il = 10 if (step % 3 != 0) else 11
            ids = rng.choice(64, size=(2, 4), replace=False).astype(np.int32)
            # Ref plan
            h_r, cf_r, ef_r, cpu_r, _, _ = ref.plan(il, ids, share_q=0)
            m_r = cf_r + ef_r + cpu_r
            h_d, m_d, _ = dut.step_small(il, ids, 2)
            self.assertEqual(h_r, h_d, f"step {step} hits mismatch")
            self.assertEqual(m_r, m_d, f"step {step} misses mismatch")

    def test_hot_preserving_shrink_evicts_coldest_only(self) -> None:
        spec = self._make_spec(16)
        g = ResizableClassLRUGroup(spec, use_pass_weight=True)
        # Warm up 4 hot experts on layer 10 repeatedly
        hot = np.array([[0, 1, 2, 3]], dtype=np.int32)
        for _ in range(10):
            g.step_small(10, hot, 1)
        # Fill remaining 12 slots with one-shot cold experts
        for base in (4, 8, 12):
            cold = np.array([[base, base + 1, base + 2, base + 3]], dtype=np.int32)
            g.step_small(10, cold, 1)
        self.assertEqual(g.n_filled, 16)

        evicted, copied_b = g.resize_slots(8, preserve_hot=True)
        self.assertEqual(evicted, 8)
        self.assertEqual(copied_b, 8 * spec.expert_bytes)
        self.assertEqual(g.n_slots, 8)
        self.assertEqual(g.n_filled, 8)
        # All 4 hot experts must survive shrink!
        for e in (0, 1, 2, 3):
            self.assertTrue(g.is_resident(10, e), f"hot expert {e} wrongly evicted")

    def test_cold_drop_shrink_clears_all_resident(self) -> None:
        spec = self._make_spec(16)
        g = ResizableClassLRUGroup(spec, use_pass_weight=True)
        for base in (0, 4, 8, 12):
            g.step_small(10, np.array([[base, base + 1, base + 2, base + 3]], dtype=np.int32), 1)
        evicted, copied_b = g.resize_slots(12, preserve_hot=False)
        self.assertEqual(evicted, 16)
        self.assertEqual(copied_b, 0)
        self.assertEqual(g.n_filled, 0)
        self.assertEqual(g.n_slots, 12)

    def test_hardware_vram_conservation_and_limiting_die(self) -> None:
        hw = default_glm54_hardware()
        moe_8k = hw.max_moe_mib_per_die(8192, scale_compute=True, coupled_ts=False)
        moe_128k = hw.max_moe_mib_per_die(131072, scale_compute=True, coupled_ts=False)
        moe_128k_ts = hw.max_moe_mib_per_die(131072, scale_compute=True, coupled_ts=True)
        # Optimal per-die split must strictly dominate coupled -ts 27,22,28,23
        self.assertGreater(sum(moe_128k.values()), sum(moe_128k_ts.values()) + 4000.0)
        # 8K lends ~12.8 GiB over 128K across 4 dies
        delta_gib = (sum(moe_8k.values()) - sum(moe_128k.values())) / 1024.0
        self.assertGreater(delta_gib, 11.5)
        self.assertLess(delta_gib, 14.0)
        # MTL3 (hosting MTP3) has the tightest per-die MoE headroom at 128K
        self.assertEqual(min(moe_128k, key=moe_128k.get), 3)

    def test_step_kv_cap_and_transition_cost_positive(self) -> None:
        hw = default_glm54_hardware()
        self.assertEqual(_step_kv_cap(5000, 8192, 131072), 8192)
        self.assertEqual(_step_kv_cap(10000, 8192, 131072), 16384)
        self.assertEqual(_step_kv_cap(120000, 8192, 131072), 131072)
        self.assertEqual(_transition_cost_s(hw, 8192, 8192, 4000, 0, True), 0.0)
        t_hot = _transition_cost_s(hw, 8192, 16384, 8000, 80 * (1024**3), True)
        self.assertGreater(t_hot, 0.05)
        self.assertLess(t_hot, 10.0)

    def test_step_small_overflow_falls_back_readonly(self) -> None:
        """When unique experts in a batch exceed n_slots, step_small falls back to read-only."""
        spec = self._make_spec(8)
        g = ResizableClassLRUGroup(spec, use_pass_weight=True)
        # Warm up 4 experts first
        g.step_small(10, np.array([[0, 1, 2, 3]], dtype=np.int32), 1)
        # Now pass 12 unique experts (> n_slots=8)
        big = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.int32)
        h, m, b = g.step_small(10, big, 3)
        self.assertEqual(h, 4)
        self.assertEqual(m, 8)
        self.assertEqual(b, 8 * spec.expert_bytes)
        # Read-only fallback must not mutate resident slots
        self.assertEqual(g.n_filled, 4)
        for e in (0, 1, 2, 3):
            self.assertTrue(g.is_resident(10, e))

    def test_prefill_chunk_charges_true_physical_passes_under_pass_1x(self) -> None:
        """Disabling pass weighting (pass_1x) must NOT reduce physical prefill pass count."""
        layers = (
            LayerInfo(
                virt_layer=0, phys_layer=10, pass_idx=0, n_passes=2, is_moe=True,
                dev_id=0, cache_group_id=0, cache_group_slots=16, cache_group_n_zero=0,
                expert_bytes=1024 * 1024, cache_group_align=256,
                cache_group_budget=16 * 1024 * 1024, cache_group_host_bytes=64 * 1024 * 1024,
                cache_group_weight_bytes=128 * 1024 * 1024,
            ),
            LayerInfo(
                virt_layer=1, phys_layer=10, pass_idx=1, n_passes=2, is_moe=True,
                dev_id=0, cache_group_id=0, cache_group_slots=16, cache_group_n_zero=0,
                expert_bytes=1024 * 1024, cache_group_align=256,
                cache_group_budget=16 * 1024 * 1024, cache_group_host_bytes=64 * 1024 * 1024,
                cache_group_weight_bytes=128 * 1024 * 1024,
            ),
        )
        hdr = TraceHeader(
            version=2, arch="glm-loop", n_layer_virt=2, n_layer_phys=1,
            n_expert=64, n_expert_used=4, moe_cache_budget_bytes=16 * 1024 * 1024,
            moe_cache_cpu_share=0.0, n_groups=1, layers=layers,
        )
        c2x = DynamicMoECacheCluster(hdr, {0: 16.0}, use_pass_weight=True)
        c1x = DynamicMoECacheCluster(hdr, {0: 16.0}, use_pass_weight=False)
        h2, m2, b2 = c2x.replay_prefill_chunk([], chunk_tokens=512)
        h1, m1, b1 = c1x.replay_prefill_chunk([], chunk_tokens=512)
        self.assertEqual((h2, m2, b2), (h1, m1, b1))
        self.assertGreater(m1, 64)  # must reflect 2 physical passes * 64 experts, not 1 pass

    def test_c5_predictor_2x2_factorial_is_distinct(self) -> None:
        """All 4 C15-C.5 predictor labels must map to the 4 distinct (pass_weight, stage) cells."""
        from tools.c15c.replay_sim import DieProfile, simulate_workload
        from tools.c15.trace_v2 import RouteRecord

        layers = (
            LayerInfo(
                virt_layer=0, phys_layer=10, pass_idx=0, n_passes=2, is_moe=True,
                dev_id=0, cache_group_id=0, cache_group_slots=12, cache_group_n_zero=0,
                expert_bytes=1024 * 1024, cache_group_align=256,
                cache_group_budget=12 * 1024 * 1024, cache_group_host_bytes=64 * 1024 * 1024,
                cache_group_weight_bytes=128 * 1024 * 1024,
            ),
            LayerInfo(
                virt_layer=1, phys_layer=10, pass_idx=1, n_passes=2, is_moe=True,
                dev_id=0, cache_group_id=0, cache_group_slots=12, cache_group_n_zero=0,
                expert_bytes=1024 * 1024, cache_group_align=256,
                cache_group_budget=12 * 1024 * 1024, cache_group_host_bytes=64 * 1024 * 1024,
                cache_group_weight_bytes=128 * 1024 * 1024,
            ),
            LayerInfo(
                virt_layer=2, phys_layer=11, pass_idx=0, n_passes=1, is_moe=True,
                dev_id=0, cache_group_id=0, cache_group_slots=12, cache_group_n_zero=0,
                expert_bytes=1024 * 1024, cache_group_align=256,
                cache_group_budget=12 * 1024 * 1024, cache_group_host_bytes=64 * 1024 * 1024,
                cache_group_weight_bytes=64 * 1024 * 1024,
            ),
        )
        hdr = TraceHeader(
            version=2, arch="glm-loop", n_layer_virt=3, n_layer_phys=2,
            n_expert=32, n_expert_used=4, moe_cache_budget_bytes=12 * 1024 * 1024,
            moe_cache_cpu_share=0.0, n_groups=1, layers=layers,
        )
        rng = np.random.default_rng(77)
        steps = []
        for s in range(60):
            # Repeatedly touch experts 0..3 on phys 10 (2 passes) and 0..3 on phys 11 (1 pass) with cold churn
            cold10 = rng.choice(np.arange(4, 32), size=(1, 4), replace=False).astype(np.int32)
            cold11 = rng.choice(np.arange(4, 32), size=(1, 4), replace=False).astype(np.int32)
            hot = np.array([[0, 1, 2, 3]], dtype=np.int32)
            r10 = RouteRecord(eval_seq=s, t_ns=s, req_id=1, session_id=1, stage_id=1, phase=1, virt_layer=0, phys_layer=10, pass_idx=0, n_expert_used=4, n_tokens=1, pos_min=s, pos_max=s, expert_bytes=1024 * 1024, ids=hot if s % 3 == 0 else cold10)
            r10b = RouteRecord(eval_seq=s, t_ns=s, req_id=1, session_id=1, stage_id=1, phase=1, virt_layer=1, phys_layer=10, pass_idx=1, n_expert_used=4, n_tokens=1, pos_min=s, pos_max=s, expert_bytes=1024 * 1024, ids=hot if s % 3 == 0 else cold10)
            r11 = RouteRecord(eval_seq=s, t_ns=s, req_id=1, session_id=1, stage_id=1, phase=1, virt_layer=2, phys_layer=11, pass_idx=0, n_expert_used=4, n_tokens=1, pos_min=s, pos_max=s, expert_bytes=1024 * 1024, ids=hot if s % 2 == 0 else cold11)
            steps.append([r10, r10b, r11])
        suite = WorkloadSuite(
            name="unit_c5", split="heldout", category="single", n_parallel=1, advertised_ctx=8192,
            requests=[WorkloadRequest(req_id=1, session_id=1, turn_idx=0, arrive_s=0.0, prompt_tokens=16, shared_prefix_tokens=0, prefix_key="", output_tokens=60, cancel_after_tokens=None, stage="plan", route_source_req=1)],
        )
        import dataclasses
        hw = dataclasses.replace(
            default_glm54_hardware(),
            dies=(DieProfile(dev_id=0, name="MTL0", is_display=False, vram_usable_mib=13.0, model_plus_mtp_mib=0.0, compute_base_mib=0.0, kv_fixed_mib=0.0, kv_kib_per_tok=0.0, compute_kib_per_tok=0.0, ts_weight=100.0),),
        )
        # Protect 2 experts on phys 11 so the remaining unprotected slots depend on pass-weight!
        stage_prot = {"plan": {0: [11 * 32 + 0, 11 * 32 + 1]}}
        seen = {}
        for pred in ("pass_1x", "lru", "stage_1x", "stage_pass"):
            cfg = ElasticPolicyConfig(f"p_{pred}", "static", 8192, predictor=pred)
            res = simulate_workload(suite, cfg, hw, hdr, {1: steps}, {1: []}, stage_prot)
            seen[pred] = res["decode_miss_mib_per_tok"]
        # Verify BOTH axes have an observable effect (stage_1x != stage_pass and stage != non-stage)
        self.assertNotEqual(seen["lru"], seen["stage_pass"], f"stage had no effect: {seen}")
        self.assertNotEqual(seen["pass_1x"], seen["stage_1x"], f"stage_1x had no effect: {seen}")
        self.assertNotEqual(seen["stage_1x"], seen["stage_pass"], f"stage_1x collapsed into stage_pass: {seen}")


if __name__ == "__main__":
    unittest.main()
