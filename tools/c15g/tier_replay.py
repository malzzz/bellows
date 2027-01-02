"""C15-G Steps 2 & 3: Hardware-Calibrated Multi-Tier (HBM2 + Host RAM + NVMe) Replay Simulator.

Evaluates expert residency across HBM2, bounded Host RAM, macOS page cache (mmap/UBC),
and NVMe Direct I/O on real GLM-5.4-LoopAware-IQ2 MOETRC02 traces (held-out sessions 200-207).

Controls:
  - Identical per-die HBM2 budgets & exact ResizableClassLRUGroup (deduplicated physical layers).
  - Large-prefill placement held constant within every comparison (both Base MTL0 and C15-E Owner-Die).
  - Both Static 128K (66.21 GiB HBM2) and C15-E 8K (78.71 GiB HBM2), plus Growing Elastic (8K<->128K).
  - Real MacPro7,1 measured rates from runs/c15g/pcie_probe & cold mmap probes:
      NVMe F_NOCACHE DIO (8T): 3.21 GiB/s (3.28 ms / 10.78 MiB expert)
      Host RAM -> HBM2 (H2D stage4T): 9.70 GiB/s (1.11 ms / 10.78 MiB expert)
      HBM2 -> Host RAM (D2H stage1 serial): 6.72 GiB/s (1.60 ms / 10.78 MiB expert)
      HBM2 -> Host RAM (D2H bidir overlapped extra tax): +0.25 ms / 10.78 MiB (effective 8.9 GiB/s bidir)
      Cold mmap MADV_NORMAL (4T stage_memcpy): 0.66 GiB/s (16.3 ms / 10.78 MiB expert)
      Warm mmap UBC hit -> HBM2: 9.70 GiB/s (H2D limited)
      HBM2 D2D local copy: 240.0 GiB/s
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import concurrent.futures
from dataclasses import dataclass, replace
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tools.c15.cache_sim import CacheGroupSpec, MAX_BATCH, build_exact_trace_groups
from tools.c15.trace_v2 import RouteRecord, TraceHeader, TraceV2, read_trace_v2
from tools.c15c.replay_sim import ResizableClassLRUGroup

MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0


@dataclass(frozen=True)
class TransferCostModel:
    """Measured MacPro7,1 transfer and compute rates (GiB/s and ms)."""
    nvme_dio_gib_s: float = 3.21          # 8T F_NOCACHE pread + pipelined H2D (measured 3.21-3.23 GiB/s)
    host_h2d_gib_s: float = 9.65          # Metal stage_set 4T memcpy + blit (measured 9.12-10.26 GiB/s)
    vram_d2h_serial_gib_s: float = 6.72   # Unbatched sync D2H stage_get (measured 6.62-6.81 GiB/s)
    vram_d2h_bidir_tax_s_per_gib: float = 0.023  # Overlapped full-duplex extra wall time over H2D-only
    mmap_cold_gib_s: float = 0.66         # Measured macOS MADV_NORMAL 4T cold mmap fault rate
    mmap_warm_h2d_gib_s: float = 9.65     # Warm UBC page -> Metal H2D
    hbm_d2d_gib_s: float = 240.0          # Measured HBM2 D2D copy (200-310 GB/s)
    host_copy_gib_s: float = 19.20        # Measured 4T RAM memcpy (overlapped with NVMe DIO on fill)
    decode_base_ms_per_step: float = 382.1   # Calibrated C15-C.0 non-reload decode step time (MTP3 B=4)
    prefill_base_ms_per_step: float = 5100.0 # Calibrated C15-E non-DIO large prefill time (compute+sync)
    mean_toks_per_decode_step: float = 2.25  # MTP3 mean committed tokens per decode step
    resize_hybrid_ms: float = 290.0       # Measured C15-C/C15-E Hybrid 1-drop + N-D2D resize wall time


@dataclass(frozen=True)
class HostPolicySpec:
    name: str
    mode: str  # "dio", "mmap", "inclusive", "excl_drop_tail", "excl_shadow_hottest", "selective_rep", "excl_strict_d2h_serial", "excl_strict_d2h_bidir"
    host_budget_gib: float = 0.0
    admit_large_prefill: bool = True
    # For selective_rep: keep host copy for looped layers & HBM2 CRF <= frontier_crf_max; drop non-looped CRF > frontier_crf_max
    frontier_crf_max: int = 1


class HostTierCache:
    """Exact expert-granular bounded host RAM tier (deduplicated by (phys_il, expert_id))."""

    def __init__(
        self,
        spec: HostPolicySpec,
        expert_bytes_by_layer: Dict[int, int],
        layer_passes: Dict[int, int],
    ) -> None:
        self.spec = spec
        self.budget_bytes = int(round(spec.host_budget_gib * GIB))
        self.expert_bytes_by_layer = expert_bytes_by_layer
        self.layer_passes = layer_passes
        self.used_bytes = 0
        self.peak_bytes = 0

        # OrderedDict preserves recency (oldest at front, newest at back).
        # Key = (phys_il, expert_id) -> nbytes
        self.main_lru: OrderedDict[Tuple[int, int], int] = OrderedDict()
        # Shadow/duplicate pool for mostly-exclusive policies (entries currently resident in HBM2)
        self.shadow_lru: OrderedDict[Tuple[int, int], int] = OrderedDict()

        # Track whether a key was EVER loaded from disk (to separate cold first-touch vs capacity miss)
        self.ever_seen: Set[Tuple[int, int]] = set()

        # Counters
        self.host_evictions = 0
        self.shadow_evictions = 0
        self.d2h_bytes = 0
        self.d2h_count = 0
        self.nvme_cold_bytes = 0
        self.nvme_cap_bytes = 0
        self.nvme_cold_count = 0
        self.nvme_cap_count = 0
        self.host_hit_bytes = 0
        self.host_hit_count = 0
        self.transient_dup_peak_bytes = 0

    def has(self, key: Tuple[int, int]) -> bool:
        return key in self.main_lru or key in self.shadow_lru

    def _remove_key(self, key: Tuple[int, int]) -> int:
        if key in self.main_lru:
            b = self.main_lru.pop(key)
            self.used_bytes -= b
            return b
        if key in self.shadow_lru:
            b = self.shadow_lru.pop(key)
            self.used_bytes -= b
            return b
        return 0

    def _evict_one(self, hbm_crf_fn) -> bool:
        """Evict one expert from Host RAM according to policy."""
        mode = self.spec.mode
        if mode in (
            "excl_drop_tail",
            "excl_shadow_hottest",
            "selective_rep",
            "hybrid_shadow_d2h_serial",
            "hybrid_shadow_d2h_bidir",
        ):
            if self.shadow_lru:
                if mode == "excl_drop_tail":
                    # Oldest shadow entry (tosh_hostcache_drop pushes to tail -> evicts first)
                    _, b = self.shadow_lru.popitem(last=False)
                else:
                    best_k = self._pop_best_shadow(hbm_crf_fn)
                    if best_k is not None:
                        b = self.shadow_lru.pop(best_k)
                    else:
                        _, b = self.shadow_lru.popitem(last=False)
                self.used_bytes -= b
                self.host_evictions += 1
                self.shadow_evictions += 1
                return True
        if self.main_lru:
            _, b = self.main_lru.popitem(last=False)
            self.used_bytes -= b
            self.host_evictions += 1
            return True
        if self.shadow_lru:
            _, b = self.shadow_lru.popitem(last=False)
            self.used_bytes -= b
            self.host_evictions += 1
            self.shadow_evictions += 1
            return True
        return False

    def _pop_best_shadow(self, hbm_crf_fn) -> Optional[Tuple[int, int]]:
        """Pick shadow victim with highest HBM2 residency safety (sampled window of 32 for speed, exact if <=32)."""
        n = len(self.shadow_lru)
        if n == 0:
            return None
        is_sel = self.spec.mode == "selective_rep"
        # Scan up to 32 candidates from front of shadow_lru (O(1) bounded work, mirrors C++ sampling)
        best_k = None
        best_score = -1e18
        for idx, k in enumerate(self.shadow_lru):
            if idx >= 32:
                break
            crf_cls = hbm_crf_fn(k[0], k[1])  # 0..7 or -1 if not in HBM2
            # If not actually in HBM2 anymore, don't prefer evicting it as shadow
            if crf_cls < 0:
                score = -100.0
            else:
                # Higher CRF class = safer in HBM2 -> better shadow eviction victim!
                # Under selective_rep, strongly prefer dropping non-looped (passes==1) high-CRF copies first,
                # and protect frontier (crf_cls <= frontier_crf_max).
                passes = self.layer_passes.get(k[0], 1)
                score = float(crf_cls) * 10.0
                if is_sel:
                    if passes == 1:
                        score += 5.0
                    if crf_cls <= self.spec.frontier_crf_max:
                        score -= 50.0
            if score > best_score:
                best_score = score
                best_k = k
        return best_k

    def _ensure_space(self, need_bytes: int, hbm_crf_fn) -> bool:
        if self.budget_bytes < need_bytes:
            return False
        while self.used_bytes + need_bytes > self.budget_bytes:
            if not self._evict_one(hbm_crf_fn):
                return False
        return True

    def access_on_hbm_miss(
        self,
        il: int,
        e: int,
        is_large_prefill: bool,
        promoting_to_hbm: bool,
        hbm_crf_fn,
    ) -> str:
        """Serve an HBM2 miss from Host RAM or NVMe. Returns 'host', 'nvme_cold', or 'nvme_cap'."""
        key = (il, e)
        nbytes = self.expert_bytes_by_layer[il]
        mode = self.spec.mode

        if mode == "dio":
            first = key not in self.ever_seen
            self.ever_seen.add(key)
            if first:
                self.nvme_cold_bytes += nbytes
                self.nvme_cold_count += 1
                return "nvme_cold"
            else:
                self.nvme_cap_bytes += nbytes
                self.nvme_cap_count += 1
                return "nvme_cap"

        # Check host hit
        in_main = key in self.main_lru
        in_shadow = key in self.shadow_lru
        if in_main or in_shadow:
            self.host_hit_bytes += nbytes
            self.host_hit_count += 1
            if mode in ("excl_strict_d2h_serial", "excl_strict_d2h_bidir") and promoting_to_hbm:
                # Strict exclusive: promoting to HBM2 frees the host slot immediately!
                self._remove_key(key)
            elif (
                mode
                in (
                    "excl_drop_tail",
                    "excl_shadow_hottest",
                    "selective_rep",
                    "hybrid_shadow_d2h_serial",
                    "hybrid_shadow_d2h_bidir",
                )
                and promoting_to_hbm
            ):
                # Move to shadow pool (eligible for shadow-first eviction while resident in HBM2)
                self._remove_key(key)
                self.shadow_lru[key] = nbytes
                self.used_bytes += nbytes
            else:
                # Refresh recency in main_lru
                if in_shadow:
                    self._remove_key(key)
                    self.main_lru[key] = nbytes
                    self.used_bytes += nbytes
                else:
                    self.main_lru.move_to_end(key)
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
            return "host"

        # Host miss -> read from NVMe (or mmap cold fault)
        first = key not in self.ever_seen
        self.ever_seen.add(key)
        if first:
            self.nvme_cold_bytes += nbytes
            self.nvme_cold_count += 1
            src = "nvme_cold"
        else:
            self.nvme_cap_bytes += nbytes
            self.nvme_cap_count += 1
            src = "nvme_cap"

        # Decide whether to insert into host tier
        if is_large_prefill and not self.spec.admit_large_prefill:
            return src
        if mode in ("excl_strict_d2h_serial", "excl_strict_d2h_bidir") and promoting_to_hbm:
            # Strict exclusive: NVMe -> HBM2 directly, do not duplicate in Host RAM
            return src

        if self._ensure_space(nbytes, hbm_crf_fn):
            if (
                mode
                in (
                    "excl_drop_tail",
                    "excl_shadow_hottest",
                    "selective_rep",
                    "hybrid_shadow_d2h_serial",
                    "hybrid_shadow_d2h_bidir",
                )
                and promoting_to_hbm
            ):
                self.shadow_lru[key] = nbytes
            else:
                self.main_lru[key] = nbytes
            self.used_bytes += nbytes
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        return src

    def on_hbm_evict(self, il: int, e: int, hbm_crf_fn) -> int:
        """Called whenever HBM2 evicts (il, e). Returns D2H bytes written back (if strict/hybrid exclusive)."""
        mode = self.spec.mode
        if mode in ("dio", "mmap", "inclusive"):
            return 0
        key = (il, e)
        nbytes = self.expert_bytes_by_layer[il]
        if mode in ("excl_drop_tail", "excl_shadow_hottest", "selective_rep"):
            # If the shadow copy survived in host RAM, promote it to main_lru (MRU) - FREE demotion!
            if key in self.shadow_lru:
                b = self.shadow_lru.pop(key)
                self.main_lru[key] = b
            # If its shadow copy was already evicted earlier, do NOT bounce over PCIe; clean file-backed reread later
            return 0
        if mode in ("hybrid_shadow_d2h_serial", "hybrid_shadow_d2h_bidir"):
            # FREE demotion if shadow copy survived; D2H writeback ONLY if shadow copy was evicted earlier!
            if key in self.shadow_lru:
                b = self.shadow_lru.pop(key)
                self.main_lru[key] = b
                return 0
            if key in self.main_lru:
                self.main_lru.move_to_end(key)
                return 0
            if self._ensure_space(nbytes, hbm_crf_fn):
                self.main_lru[key] = nbytes
                self.used_bytes += nbytes
                self.peak_bytes = max(self.peak_bytes, self.used_bytes)
                self.d2h_bytes += nbytes
                self.d2h_count += 1
                return nbytes
            return 0
        if mode in ("excl_strict_d2h_serial", "excl_strict_d2h_bidir"):
            if key in self.main_lru:
                self.main_lru.move_to_end(key)
                return 0
            if self._ensure_space(nbytes, hbm_crf_fn):
                self.main_lru[key] = nbytes
                self.used_bytes += nbytes
                self.peak_bytes = max(self.peak_bytes, self.used_bytes)
                self.d2h_bytes += nbytes
                self.d2h_count += 1
                return nbytes
        return 0

    def snapshot_unique_bytes(self, hbm_keys: Set[Tuple[int, int]]) -> Dict[str, float]:
        host_keys = set(self.main_lru.keys()) | set(self.shadow_lru.keys())
        both = hbm_keys & host_keys
        hbm_only = hbm_keys - host_keys
        host_only = host_keys - hbm_keys
        b_hbm_only = sum(self.expert_bytes_by_layer[k[0]] for k in hbm_only)
        b_host_only = sum(self.expert_bytes_by_layer[k[0]] for k in host_only)
        b_both = sum(self.expert_bytes_by_layer[k[0]] for k in both)
        b_total = sum(self.expert_bytes_by_layer[il] * 256 for il in self.expert_bytes_by_layer)
        b_disk_only = max(0, b_total - b_hbm_only - b_host_only - b_both)
        self.transient_dup_peak_bytes = max(self.transient_dup_peak_bytes, b_both)
        return {
            "hbm_only_gib": round(b_hbm_only / GIB, 3),
            "host_only_gib": round(b_host_only / GIB, 3),
            "replicated_gib": round(b_both / GIB, 3),
            "unique_in_ram_plus_hbm_gib": round((b_hbm_only + b_host_only + b_both) / GIB, 3),
            "disk_only_gib": round(b_disk_only / GIB, 3),
            "host_used_gib": round(self.used_bytes / GIB, 3),
        }


def build_calibrated_groups(
    sm_header: TraceHeader,
    per_die_mib: Sequence[int],
    elastic_13: bool = False,
) -> Tuple[List[CacheGroupSpec], Dict[int, int], Dict[int, int]]:
    """Build exact GLM-5.4 physical cache groups matching live llama-server water-filling."""
    specs = build_exact_trace_groups(sm_header)
    if elastic_13:
        # Match C15-C/C15-E 13-group layout when MTL2 exceeds 21 GiB (3-way split on blk.39..53)
        assert specs[6].phys_layers + specs[7].phys_layers == tuple(range(39, 54))
        specs = (
            specs[:6]
            + [
                replace(
                    specs[6],
                    phys_layers=tuple(range(j, j + 5)),
                    layer_passes={l: 2 for l in range(j, j + 5)},
                )
                for j in (39, 44, 49)
            ]
            + specs[8:]
        )
    # Water-fill slots per die matching llama_moe_cache
    out_specs: List[CacheGroupSpec] = []
    for gid, g in enumerate(specs):
        out_specs.append(replace(g, group_id=gid))

    for dev_id in range(4):
        budget_b = int(per_die_mib[dev_id] * MIB)
        dev_gs = [g for g in out_specs if g.dev_id == dev_id]
        # Weight = sum(layer_bytes * passes)
        weights = [
            sum(g.expert_bytes * g.n_expert * g.layer_passes[l] for l in g.phys_layers)
            for g in dev_gs
        ]
        w_sum = sum(weights)
        for g, w in zip(dev_gs, weights):
            gb = int(budget_b * (w / w_sum))
            # Reserve 1 pad slot matching llama_moe_cache
            cap = len(g.phys_layers) * g.n_expert
            n_slots = min(cap, max(8, gb // g.expert_bytes - 1))
            out_specs[g.group_id] = replace(g, n_slots=n_slots)

    expert_bytes_by_layer = {l: g.expert_bytes for g in out_specs for l in g.phys_layers}
    layer_passes = {l: g.layer_passes[l] for g in out_specs for l in g.phys_layers}
    return out_specs, expert_bytes_by_layer, layer_passes


def step_hbm_with_evict_hook(
    grp: ResizableClassLRUGroup,
    pil: int,
    ids_flat: np.ndarray,
    n_tokens: int,
    n_used: int,
) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
    """Run exact ResizableClassLRUGroup.step_small while capturing evicted (il, e) pairs in O(misses)."""
    del n_used
    uniq_ids = [int(x) for x in dict.fromkeys(ids_flat.ravel().tolist())]
    if grp.n_slots <= 0 or len(uniq_ids) > grp.n_slots:
        smap = grp.slot_map[pil]
        hits_e = [e for e in uniq_ids if grp.n_slots > 0 and smap[e] < grp.n_slots]
        misses_e = [e for e in uniq_ids if not (grp.n_slots > 0 and smap[e] < grp.n_slots)]
        return hits_e, misses_e, []
    sel_set = set(uniq_ids)
    smap = grp.slot_map[pil]
    hits_e: List[int] = []
    misses_e: List[int] = []
    for e in uniq_ids:
        k = grp.make_key(pil, e)
        grp._use(pil, k)
        s = smap[e]
        if s < grp.n_slots:
            hits_e.append(e)
            grp._move(s, grp.PROT_CLASS if k in grp.protected_keys else grp._class_of(k))
        else:
            misses_e.append(e)

    misses_e.sort()
    evicted: List[Tuple[int, int]] = []
    for e in misses_e:
        s = grp._pick_victim(pil, sel_set)
        old_k = grp.key_of[s]
        if old_k >= 0:
            ev_il = grp.key_layer(old_k)
            ev_e = grp.key_expert(old_k)
            grp.slot_map[ev_il][ev_e] = grp.n_slots
            evicted.append((ev_il, ev_e))
        else:
            grp.n_filled += 1
        k = grp.make_key(pil, e)
        grp.key_of[s] = k
        smap[e] = s
        grp._move(s, grp.PROT_CLASS if k in grp.protected_keys else grp._class_of(k))

    grp.clock[pil] += n_tokens
    return hits_e, misses_e, evicted


def run_workload_replay(
    steps_by_session: Dict[int, List[List[RouteRecord]]],
    sm_header: TraceHeader,
    workload: str,  # "cold", "continuous", "growing", "alternating"
    per_die_mib: Sequence[int],
    owner_prefill: bool,
    policy: HostPolicySpec,
    cost: TransferCostModel,
    elastic_13: bool = False,
    grow_per_die_mib: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Replay one (workload, placement, HBM2 budget, host policy) cell."""
    sessions = [200, 201, 202, 203, 204, 205, 206, 207]
    specs, eb_by_layer, layer_passes = build_calibrated_groups(sm_header, per_die_mib, elastic_13=elastic_13)

    # Build ordered step sequence for each workload
    # Each element: (session_id, reset_before, resize_event_or_None, step_routes)
    plan: List[Tuple[int, bool, Optional[str], List[RouteRecord]]] = []

    if workload == "cold":
        for sid in sessions:
            for idx, rs in enumerate(steps_by_session[sid]):
                plan.append((sid, idx == 0, None, rs))
    elif workload == "continuous":
        for sid in sessions:
            for rs in steps_by_session[sid]:
                plan.append((sid, False, None, rs))
    elif workload == "alternating":
        # Interleave requests across disjoint sessions to maximize domain-switching thrash
        # Group each session's steps by req_id
        reqs_by_sess: Dict[int, List[List[List[RouteRecord]]]] = {}
        for sid in sessions:
            by_req: List[List[List[RouteRecord]]] = []
            for _, grp_it in itertools.groupby(steps_by_session[sid], lambda st: st[0].req_id):
                by_req.append(list(grp_it))
            reqs_by_sess[sid] = by_req
        order = [200, 204, 201, 205, 202, 206, 203, 207]
        max_turns = max(len(reqs_by_sess[s]) for s in order)
        for t in range(max_turns):
            for sid in order:
                if t < len(reqs_by_sess[sid]):
                    for rs in reqs_by_sess[sid][t]:
                        plan.append((sid, False, None, rs))
    elif workload == "growing":
        # Growing session across 4 sessions (16 turns) with live C15-C Hybrid 1-drop+N-D2D resizes:
        # Turn 2: 8K->32K shrink, Turn 5: 32K->128K shrink, Turn 8: 128K->8K grow, Turn 11: 8K->128K shrink, Turn 14: 128K->8K grow
        turns: List[Tuple[int, List[List[RouteRecord]]]] = []
        for sid in sessions[:4]:
            for _, grp_it in itertools.groupby(steps_by_session[sid], lambda st: st[0].req_id):
                turns.append((sid, list(grp_it)))
        resize_at = {2: "shrink_mid", 5: "shrink_128k", 8: "grow_8k", 11: "shrink_128k", 14: "grow_8k"}
        for ti, (sid, req_steps) in enumerate(turns):
            for si, rs in enumerate(req_steps):
                rz = resize_at.get(ti) if si == 0 else None
                plan.append((sid, False, rz, rs))
    else:
        raise ValueError(f"Unknown workload: {workload}")

    # Helper to construct fresh HBM2 + Host state
    def make_state(cur_specs: List[CacheGroupSpec]):
        groups = {g.group_id: ResizableClassLRUGroup(g, use_pass_weight=True) for g in cur_specs}
        l2g = {l: g.group_id for g in cur_specs for l in g.phys_layers}
        host = HostTierCache(policy, eb_by_layer, layer_passes)
        return groups, l2g, host

    groups, l2g, host = make_state(specs)
    specs_128k = None
    specs_mid = None
    if workload == "growing":
        die_128k = grow_per_die_mib or [16800, 17400, 19200, 14400]
        die_mid = [(a + b) // 2 for a, b in zip(per_die_mib, die_128k)]
        specs_128k, _, _ = build_calibrated_groups(sm_header, die_128k, elastic_13=elastic_13)
        specs_mid, _, _ = build_calibrated_groups(sm_header, die_mid, elastic_13=elastic_13)

    def hbm_crf_fn(il: int, e: int) -> int:
        g = groups[l2g[il]]
        s = g.slot_map[il][e]
        if s >= g.n_slots:
            return -1
        return int(g.list_of[s])

    def current_hbm_keys() -> Set[Tuple[int, int]]:
        ks: Set[Tuple[int, int]] = set()
        for g in groups.values():
            for k in g.key_of:
                if k >= 0:
                    ks.add((g.key_layer(k), g.key_expert(k)))
        return ks

    # Aggregate counters
    hbm_hit_decode_b = 0
    hbm_hit_prefill_b = 0
    host_hit_decode_b = 0
    host_hit_prefill_b = 0
    nvme_cold_decode_b = 0
    nvme_cap_decode_b = 0
    nvme_cold_prefill_b = 0
    nvme_cap_prefill_b = 0
    d2h_total_b = 0
    h2d_total_b = 0
    d2d_total_b = 0
    resize_count = 0
    resize_ms_total = 0.0
    resize_evicted_vram_b = 0
    resize_refill_nvme_b = 0
    resize_refill_host_b = 0
    dropped_by_resize: Set[Tuple[int, int]] = set()

    # Timing breakdown
    prefill_wall_s = 0.0
    decode_wall_s = 0.0
    prefill_wait_s = 0.0
    decode_wait_s = 0.0
    n_prefill_steps = 0
    n_decode_steps = 0
    prefill_ttfts_s: List[float] = []
    decode_tokens = 0
    cold_ttfts_s: List[float] = []
    warm_ttfts_s: List[float] = []

    is_mmap = policy.mode == "mmap"
    is_d2h_serial = policy.mode in ("excl_strict_d2h_serial", "hybrid_shadow_d2h_serial")
    is_d2h_bidir = policy.mode in ("excl_strict_d2h_bidir", "hybrid_shadow_d2h_bidir")

    seen_sess_prompts = 0

    for sid, reset_before, rz_ev, rs in plan:
        if reset_before:
            groups, l2g, host = make_state(specs)
            dropped_by_resize.clear()
            seen_sess_prompts = 0

        if rz_ev is not None:
            # Hybrid 1-drop + N-D2D elastic resize matching C15-C/C15-E live engine:
            # On each die, drop the smallest qualifying group completely (cold-drop) and
            # shrink/grow remaining groups preserving top hot slots via D2D!
            target_sp = specs_128k if rz_ev == "shrink_128k" else (specs_mid if rz_ev == "shrink_mid" else specs)
            assert target_sp is not None
            for dev_id in range(4):
                dev_gids = [gid for gid, g in groups.items() if g.spec.dev_id == dev_id]
                # Smallest group on die is victim (cold-dropped to create headroom)
                victim_gid = min(dev_gids, key=lambda gid: groups[gid].n_slots * groups[gid].expert_bytes)
                for gid in dev_gids:
                    g = groups[gid]
                    new_n = target_sp[gid].n_slots
                    before_k = {(g.key_layer(k), g.key_expert(k)) for k in g.key_of if k >= 0}
                    if gid == victim_gid:
                        g.resize_slots(new_n, preserve_hot=False)
                    else:
                        g.resize_slots(new_n, preserve_hot=True)
                    after_k = {(g.key_layer(k), g.key_expert(k)) for k in g.key_of if k >= 0}
                    ev_set = before_k - after_k
                    for il_ev, e_ev in ev_set:
                        resize_evicted_vram_b += eb_by_layer[il_ev]
                        dropped_by_resize.add((il_ev, e_ev))
                        # Note: on C15-C Hybrid 1-drop, victim group is cold-dropped without PCIe D2H!
                        # Only shadow-to-main promotion (free, zero PCIe) applies if host still holds it!
                        if policy.mode in (
                            "excl_drop_tail",
                            "excl_shadow_hottest",
                            "selective_rep",
                            "hybrid_shadow_d2h_serial",
                            "hybrid_shadow_d2h_bidir",
                        ):
                            # During Hybrid 1-drop resize, only promote surviving shadow copies (no PCIe D2H)
                            key_ev = (il_ev, e_ev)
                            if key_ev in host.shadow_lru:
                                b_ev = host.shadow_lru.pop(key_ev)
                                host.main_lru[key_ev] = b_ev
            resize_count += 1
            resize_ms_total += cost.resize_hybrid_ms

        nt = rs[0].n_tokens
        if nt <= MAX_BATCH:
            n_decode_steps += 1
            decode_tokens += int(round(cost.mean_toks_per_decode_step))
            step_nvme_b = 0
            step_host_b = 0
            step_d2h_b = 0
            for q in rs:
                pil = q.phys_layer
                g = groups[l2g[pil]]
                hits_e, misses_e, evicted = step_hbm_with_evict_hook(
                    g, pil, q.ids, q.n_tokens, q.n_expert_used
                )
                eb = eb_by_layer[pil]
                hbm_hit_decode_b += len(hits_e) * eb

                # Price evictions (demotions HBM2 -> Host)
                for il_ev, e_ev in evicted:
                    d2h_b = host.on_hbm_evict(il_ev, e_ev, hbm_crf_fn)
                    step_d2h_b += d2h_b
                    d2h_total_b += d2h_b

                # Price misses (promotions Host/NVMe -> HBM2)
                for e in misses_e:
                    src = host.access_on_hbm_miss(pil, e, is_large_prefill=False, promoting_to_hbm=True, hbm_crf_fn=hbm_crf_fn)
                    h2d_total_b += eb
                    if (pil, e) in dropped_by_resize:
                        dropped_by_resize.discard((pil, e))
                        if src == "host":
                            resize_refill_host_b += eb
                        else:
                            resize_refill_nvme_b += eb
                    if src == "host":
                        host_hit_decode_b += eb
                        step_host_b += eb
                    elif src == "nvme_cold":
                        nvme_cold_decode_b += eb
                        step_nvme_b += eb
                    else:
                        nvme_cap_decode_b += eb
                        step_nvme_b += eb

            nvme_rate = cost.mmap_cold_gib_s if is_mmap else cost.nvme_dio_gib_s
            h2d_rate = cost.mmap_warm_h2d_gib_s if is_mmap else cost.host_h2d_gib_s
            t_nvme = (step_nvme_b / GIB) / nvme_rate
            t_host = (step_host_b / GIB) / h2d_rate
            t_d2h = 0.0
            if step_d2h_b > 0:
                if is_d2h_serial:
                    t_d2h = (step_d2h_b / GIB) / cost.vram_d2h_serial_gib_s
                elif is_d2h_bidir:
                    t_d2h = (step_d2h_b / GIB) * cost.vram_d2h_bidir_tax_s_per_gib
            t_wait = t_nvme + t_host + t_d2h
            decode_wait_s += t_wait
            decode_wall_s += (cost.decode_base_ms_per_step / 1000.0) + t_wait
        else:
            # Large prefill step (read-only on HBM2; owner_prefill=True checks owning die, False checks MTL0 only)
            n_prefill_steps += 1
            seen_sess_prompts += 1
            step_nvme_b = 0
            step_host_b = 0
            step_lcopy_b = 0
            for q in rs:
                pil = q.phys_layer
                g = groups[l2g[pil]]
                eb = eb_by_layer[pil]
                can_check_hbm = owner_prefill or (g.spec.dev_id == 0)
                uniq = np.unique(q.ids)
                for e_val in uniq:
                    e = int(e_val)
                    if can_check_hbm and g.is_resident(pil, e):
                        hbm_hit_prefill_b += eb
                        d2d_total_b += eb
                        step_lcopy_b += eb
                    else:
                        src = host.access_on_hbm_miss(
                            pil, e, is_large_prefill=True, promoting_to_hbm=False, hbm_crf_fn=hbm_crf_fn
                        )
                        h2d_total_b += eb
                        if (pil, e) in dropped_by_resize:
                            dropped_by_resize.discard((pil, e))
                            if src == "host":
                                resize_refill_host_b += eb
                            else:
                                resize_refill_nvme_b += eb
                        if src == "host":
                            host_hit_prefill_b += eb
                            step_host_b += eb
                        elif src == "nvme_cold":
                            nvme_cold_prefill_b += eb
                            step_nvme_b += eb
                        else:
                            nvme_cap_prefill_b += eb
                            step_nvme_b += eb

            nvme_rate = cost.mmap_cold_gib_s if is_mmap else cost.nvme_dio_gib_s
            h2d_rate = cost.mmap_warm_h2d_gib_s if is_mmap else cost.host_h2d_gib_s
            t_nvme = (step_nvme_b / GIB) / nvme_rate
            t_host = (step_host_b / GIB) / h2d_rate
            t_d2d = (step_lcopy_b / GIB) / cost.hbm_d2d_gib_s
            # Scale non-DIO base mildly by nt/195
            t_comp = (cost.prefill_base_ms_per_step / 1000.0) * (0.45 + 0.55 * (nt / 195.0))
            t_wait = t_nvme + t_host + t_d2d
            t_step = t_comp + t_wait
            prefill_wait_s += t_wait
            prefill_wall_s += t_step
            prefill_ttfts_s.append(t_step)
            if seen_sess_prompts == 1:
                cold_ttfts_s.append(t_step)
            else:
                warm_ttfts_s.append(t_step)

    tier_snap = host.snapshot_unique_bytes(current_hbm_keys())
    total_wall_s = prefill_wall_s + decode_wall_s + (resize_ms_total / 1000.0)
    total_nvme_b = nvme_cold_decode_b + nvme_cap_decode_b + nvme_cold_prefill_b + nvme_cap_prefill_b
    total_host_b = host_hit_decode_b + host_hit_prefill_b
    total_hbm_b = hbm_hit_decode_b + hbm_hit_prefill_b
    total_demanded_b = total_nvme_b + total_host_b + total_hbm_b
    total_miss_b = total_nvme_b + total_host_b

    return {
        "workload": workload,
        "owner_prefill": owner_prefill,
        "policy": policy.name,
        "mode": policy.mode,
        "host_budget_gib": policy.host_budget_gib,
        "admit_large_prefill": policy.admit_large_prefill,
        "n_prefill_steps": n_prefill_steps,
        "n_decode_steps": n_decode_steps,
        "committed_tokens": decode_tokens,
        "total_wall_s": round(total_wall_s, 2),
        "prefill_wall_s": round(prefill_wall_s, 2),
        "decode_wall_s": round(decode_wall_s, 2),
        "prefill_wait_s": round(prefill_wait_s, 2),
        "decode_wait_s": round(decode_wait_s, 2),
        "exposed_wait_total_s": round(prefill_wait_s + decode_wait_s, 2),
        "cold_ttft_mean_s": round(float(np.mean(cold_ttfts_s)), 2) if cold_ttfts_s else 0.0,
        "warm_ttft_mean_s": round(float(np.mean(warm_ttfts_s)), 2) if warm_ttfts_s else 0.0,
        "ttft_mean_s": round(float(np.mean(prefill_ttfts_s)), 2) if prefill_ttfts_s else 0.0,
        "e2e_committed_tps": round(decode_tokens / total_wall_s, 4) if total_wall_s > 0 else 0.0,
        "active_decode_tps": round(decode_tokens / decode_wall_s, 4) if decode_wall_s > 0 else 0.0,
        "bytes_gib": {
            "total_demanded": round(total_demanded_b / GIB, 2),
            "hbm_hit_decode": round(hbm_hit_decode_b / GIB, 2),
            "hbm_hit_prefill": round(hbm_hit_prefill_b / GIB, 2),
            "host_hit_decode": round(host_hit_decode_b / GIB, 2),
            "host_hit_prefill": round(host_hit_prefill_b / GIB, 2),
            "nvme_cold_decode": round(nvme_cold_decode_b / GIB, 2),
            "nvme_cap_decode": round(nvme_cap_decode_b / GIB, 2),
            "nvme_cold_prefill": round(nvme_cold_prefill_b / GIB, 2),
            "nvme_cap_prefill": round(nvme_cap_prefill_b / GIB, 2),
            "nvme_total": round(total_nvme_b / GIB, 2),
            "pcie_h2d_total": round(h2d_total_b / GIB, 2),
            "pcie_d2h_total": round(d2h_total_b / GIB, 2),
            "hbm_d2d_total": round(d2d_total_b / GIB, 2),
        },
        "miss_source_dist_pct": {
            "decode_hbm_hit_pct": round(100.0 * hbm_hit_decode_b / max(1, hbm_hit_decode_b + host_hit_decode_b + nvme_cold_decode_b + nvme_cap_decode_b), 2),
            "decode_miss_from_host_pct": round(100.0 * host_hit_decode_b / max(1, host_hit_decode_b + nvme_cold_decode_b + nvme_cap_decode_b), 2),
            "decode_miss_from_nvme_cold_pct": round(100.0 * nvme_cold_decode_b / max(1, host_hit_decode_b + nvme_cold_decode_b + nvme_cap_decode_b), 2),
            "decode_miss_from_nvme_cap_pct": round(100.0 * nvme_cap_decode_b / max(1, host_hit_decode_b + nvme_cold_decode_b + nvme_cap_decode_b), 2),
            "prefill_hbm_hit_pct": round(100.0 * hbm_hit_prefill_b / max(1, hbm_hit_prefill_b + host_hit_prefill_b + nvme_cold_prefill_b + nvme_cap_prefill_b), 2),
            "prefill_miss_from_host_pct": round(100.0 * host_hit_prefill_b / max(1, host_hit_prefill_b + nvme_cold_prefill_b + nvme_cap_prefill_b), 2),
            "all_miss_from_host_pct": round(100.0 * total_host_b / max(1, total_miss_b), 2),
            "all_miss_from_nvme_pct": round(100.0 * total_nvme_b / max(1, total_miss_b), 2),
        },
        "tier_state_end": tier_snap,
        "host_peak_used_gib": round(host.peak_bytes / GIB, 3),
        "host_evictions": host.host_evictions,
        "shadow_evictions": host.shadow_evictions,
        "resize_stats": {
            "count": resize_count,
            "resize_ms_total": round(resize_ms_total, 1),
            "vram_evicted_gib": round(resize_evicted_vram_b / GIB, 2),
            "refill_from_host_gib": round(resize_refill_host_b / GIB, 2),
            "refill_from_nvme_gib": round(resize_refill_nvme_b / GIB, 2),
        },
    }


def _run_combo_worker(args: Tuple[Any, ...]) -> Tuple[str, str, List[Dict[str, Any]]]:
    cfg_name, die_mib, owner_pf, el13, wl, policies, cost = args
    tr = read_trace_v2("runs/c15/glm54/glm54_c15ab.mt02")
    sm = read_trace_v2("runs/c15/glm_smoke/glm_smoke.mt02")
    ds = {l.phys_layer: l.dev_id for l in sm.header.layers if l.is_moe}
    tr.header = replace(
        tr.header,
        layers=tuple(replace(l, dev_id=ds.get(l.phys_layer, l.dev_id)) for l in tr.header.layers),
    )
    seq = [list(rs) for _, rs in itertools.groupby(tr.routes, lambda r: r.eval_seq)]
    steps_by_sess: Dict[int, List[List[RouteRecord]]] = {}
    for rs in seq:
        sid = rs[0].session_id
        if 200 <= sid <= 207:
            steps_by_sess.setdefault(sid, []).append(rs)

    out: List[Dict[str, Any]] = []
    base_res = None
    for pol in policies:
        r = run_workload_replay(
            steps_by_sess, sm.header, wl, die_mib, owner_pf, pol, cost, elastic_13=el13
        )
        r["config"] = cfg_name
        r["per_die_mib"] = list(die_mib)
        if base_res is None:
            base_res = r
        de2e = 100.0 * (r["e2e_committed_tps"] / base_res["e2e_committed_tps"] - 1.0)
        r["delta_e2e_vs_dio_pct"] = round(de2e, 2)
        r["delta_nvme_vs_dio_pct"] = round(
            100.0 * (r["bytes_gib"]["nvme_total"] / max(1e-6, base_res["bytes_gib"]["nvme_total"]) - 1.0), 2
        )
        out.append(r)
    return cfg_name, wl, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/c15g/replay/c15g_replay_results.json")
    args = ap.parse_args()
    cost = TransferCostModel()

    policies = [
        HostPolicySpec("dio_stock", "dio", 0.0),
        HostPolicySpec("mmap_ubc_145g", "mmap", 145.0),
        HostPolicySpec("inclusive_64g", "inclusive", 64.0),
        HostPolicySpec("inclusive_96g", "inclusive", 96.0),
        HostPolicySpec("inclusive_120g", "inclusive", 120.0),
        HostPolicySpec("excl_drop_tail_96g", "excl_drop_tail", 96.0),
        HostPolicySpec("excl_drop_tail_120g", "excl_drop_tail", 120.0),
        HostPolicySpec("excl_shadow_hot_96g", "excl_shadow_hottest", 96.0),
        HostPolicySpec("excl_shadow_hot_112g", "excl_shadow_hottest", 112.0),
        HostPolicySpec("excl_shadow_hot_120g", "excl_shadow_hottest", 120.0),
        HostPolicySpec("excl_shadow_hot_128g", "excl_shadow_hottest", 128.0),
        HostPolicySpec("excl_shadow_hot_120g_nopf", "excl_shadow_hottest", 120.0, admit_large_prefill=False),
        HostPolicySpec("selective_rep_120g", "selective_rep", 120.0),
        HostPolicySpec("hybrid_d2h_serial_120g", "hybrid_shadow_d2h_serial", 120.0),
        HostPolicySpec("hybrid_d2h_bidir_120g", "hybrid_shadow_d2h_bidir", 120.0),
        HostPolicySpec("excl_d2h_serial_120g", "excl_strict_d2h_serial", 120.0),
        HostPolicySpec("excl_d2h_bidir_120g", "excl_strict_d2h_bidir", 120.0),
    ]

    configs = [
        ("8k_c15e_owner", [20400, 20400, 22400, 17400], True, True),
        ("8k_base_mtl0", [20400, 20400, 22400, 17400], False, True),
        ("128k_c15e_owner", [16800, 17400, 19200, 14400], True, False),
        ("128k_base_mtl0", [16800, 17400, 19200, 14400], False, False),
    ]
    workloads = ["cold", "continuous", "growing", "alternating"]

    jobs = [
        (cfg_name, die_mib, owner_pf, el13, wl, policies, cost)
        for cfg_name, die_mib, owner_pf, el13 in configs
        for wl in workloads
    ]

    results: Dict[str, Any] = {"cost_model": cost.__dict__, "cells": []}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for cfg_name, wl, out in ex.map(_run_combo_worker, jobs):
            print(f"\n=== Config: {cfg_name} | Workload: {wl} ===")
            print(
                f"{'Policy':26s} {'NVMe_G':>8s} {'Host_G':>8s} {'D2H_G':>7s} {'ColdTTFT':>8s} {'WarmTTFT':>8s} "
                f"{'E2E_tps':>8s} {'Dec_tps':>8s} {'dE2E%':>7s} {'Uniq_G':>7s} {'Rep_G':>6s} {'HostHit%':>8s}"
            )
            for r in out:
                results["cells"].append(r)
                bg = r["bytes_gib"]
                ts = r["tier_state_end"]
                ms = r["miss_source_dist_pct"]
                print(
                    f"{r['policy']:26s} {bg['nvme_total']:8.1f} {bg['host_hit_decode']+bg['host_hit_prefill']:8.1f} "
                    f"{bg['pcie_d2h_total']:7.1f} {r['cold_ttft_mean_s']:8.2f} {r['warm_ttft_mean_s']:8.2f} "
                    f"{r['e2e_committed_tps']:8.4f} {r['active_decode_tps']:8.4f} {r['delta_e2e_vs_dio_pct']:+7.2f} "
                    f"{ts['unique_in_ram_plus_hbm_gib']:7.1f} {ts['replicated_gib']:6.1f} {ms['all_miss_from_host_pct']:8.1f}"
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} ({len(results['cells'])} cells)")


if __name__ == "__main__":
    main()
