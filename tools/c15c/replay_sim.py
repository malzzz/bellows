"""C15-C.1 and C15-C.2 Hardware-Calibrated Elastic KV/MoE Residency Simulator.

Models 4x Vega II Duo (MacPro7,1) running GLM-5.4-LoopAware-IQ2 + MTP3 (-sm layer -cmoe):
  - Exact per-die VRAM envelopes (MTL0, MTL1 DISPLAY, MTL2, MTL3+MTP, >= 2.25 GiB reserve).
  - Exact per-die KV bytes/token (MLA 78L + Indexer 21L + MTP 1L + fixed SWA 28L) and
    sched_reserve compute scaling with physical KV capacity.
  - Dynamic slot-level ClassLRU expert cache (with optional C15-A lazy stage protection and
    C15-B pass weighting) supporting real slot shrinking (evicting coldest slots), slot
    expansion, locality recovery tracking, and cold-drop vs hot-preserving transitions.
  - Discrete-event serving scheduler separating slot-queue scheduling wait, KV admission
    wait, prefill execution, decode/MTP verification, prefix reuse, cancellation, and
    preemptions.
  - Evaluates C15-C.1 static splits and C15-C.2 Direction 1 (Idle KV -> Experts),
    Direction 2 (Experts -> KV with private request blocks and drain recovery),
    combined, and perfect-foresight oracle bounds (zero-cost and hardware-cost).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tools.c15.cache_sim import (
    CacheGroupSpec,
    ExactClassLRUGroup,
    MAX_BATCH,
    build_budgeted_groups,
    count_ubatch_freqs,
    rank_group_pass_rr,
    rank_group_pooled,
)
from tools.c15.trace_v2 import LayerInfo, RouteRecord, TraceHeader, TraceV2, read_trace_v2


MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0
KIB = 1024.0


@dataclass(frozen=True)
class DieProfile:
    dev_id: int
    name: str
    is_display: bool
    vram_usable_mib: float          # idle free MiB minus 2304 MiB (2.25 GiB) safety floor
    model_plus_mtp_mib: float       # fixed non-MoE model + MTP weights
    compute_base_mib: float         # compute buffer at 8K context (-ub 512)
    kv_fixed_mib: float             # fixed SWA + rotation buffers
    kv_kib_per_tok: float           # MLA + LID + MTP KV KiB per logical cell (F16)
    compute_kib_per_tok: float      # extra sched_reserve compute KiB per cell above 8K
    ts_weight: float                # -ts 27,22,28,23 coupled weight


@dataclass(frozen=True)
class HardwareModel:
    """Empirically measured MacPro7,1 4x Vega II Duo GLM-5.4 + MTP3 parameters."""
    dies: Tuple[DieProfile, ...]
    # Measured NVMe DIO + H2D + compute timing model (calibrated from C15-C.0 live traces)
    dio_small_mib_per_s: float = 2850.0     # effective reload bandwidth on small-ubatch decode misses
    dio_large_mib_per_s: float = 2650.0     # effective streaming DIO bandwidth on large-ubatch prefill
    decode_base_ms_per_step: float = 185.0  # non-MoE GPU+CPU step time (MTP3 verify step) at d=0
    decode_attn_ms_per_1k_kv: float = 0.35  # incremental DSA indexer scan per 1K live KV tokens per step
    prefill_base_ms_per_ub: float = 850.0   # non-MoE GPU+CPU compute per 512-tok prefill ubatch
    prefill_attn_ms_per_1k_kv: float = 18.0 # incremental indexer+FA compute per 1K KV per 512-tok prefill
    mean_acc_tokens_per_step: float = 2.25  # mean committed tokens per MTP3 verify step
    moe_host_total_mib: float = 185688.0    # 181.34 GiB total physical host MoE weights
    # Measured transition costs (ms / GB/s, calibrated from C15-C.0 & C15-C.3)
    gpu_drain_sync_ms: float = 1.5          # 4-die ggml_backend_synchronize
    kv_alloc_ms_per_gib: float = 3.8        # Metal private buffer alloc + zero-clear (45ms / 11.8 GiB)
    kv_d2d_copy_gb_s: float = 400.0         # conservative HBM2 D2D copy per die (885 GB/s peak)
    sched_reserve_ms: float = 45.0          # hot sched_reserve() graph rebuild (36.2ms measured)
    moe_bank_alloc_ms_per_gib: float = 5.7  # Metal bank alloc + clear (367ms / 64 GiB)
    moe_d2h_h2d_gb_s: float = 10.5          # PCIe 3.0 x16 staging bandwidth for hot-preserving bank resize
    kv_quantum_cells: int = 8192            # minimum KV step / quantum (8K cells = 753 MiB total)

    def kv_bytes_per_die(self, n_cells: int, kv_scale: float = 1.0) -> Dict[int, float]:
        """Return KV MiB per die for n_cells (kv_scale=1.0 for F16, ~0.537 for Q8_0)."""
        out: Dict[int, float] = {}
        for d in self.dies:
            out[d.dev_id] = d.kv_fixed_mib + (n_cells * d.kv_kib_per_tok * kv_scale) / 1024.0
        return out

    def compute_bytes_per_die(self, n_cells: int, scale_compute: bool = True) -> Dict[int, float]:
        """Return compute MiB per die when sched_reserve is sized for n_cells."""
        eff_cells = max(8192, n_cells) if scale_compute else 131072
        extra = max(0, eff_cells - 8192)
        out: Dict[int, float] = {}
        for d in self.dies:
            out[d.dev_id] = d.compute_base_mib + (extra * d.compute_kib_per_tok) / 1024.0
        return out

    def max_moe_mib_per_die(
        self,
        kv_cells: int,
        scale_compute: bool = True,
        kv_scale: float = 1.0,
        coupled_ts: bool = False,
    ) -> Dict[int, float]:
        """Compute exact feasible per-die MoE cache MiB at equal hardware VRAM budgets."""
        kv_m = self.kv_bytes_per_die(kv_cells, kv_scale=kv_scale)
        comp_m = self.compute_bytes_per_die(kv_cells, scale_compute=scale_compute)
        raw: Dict[int, float] = {}
        for d in self.dies:
            avail = d.vram_usable_mib - d.model_plus_mtp_mib - comp_m[d.dev_id] - kv_m[d.dev_id]
            raw[d.dev_id] = max(0.0, avail)
        if not coupled_ts:
            return raw
        # Under coupled -ts, total budget is limited by min_d(raw[d] / ts_weight[d]).
        ts_sum = sum(d.ts_weight for d in self.dies)
        max_tot = min(raw[d.dev_id] / (d.ts_weight / ts_sum) for d in self.dies)
        return {d.dev_id: max_tot * (d.ts_weight / ts_sum) for d in self.dies}


def default_glm54_hardware() -> HardwareModel:
    """Measured 4x Vega II Duo profile from runs/c15c/vram_sweep/summary_scaling.json."""
    # Exact per-die usable MiB above 2.25 GiB safety reserve (conservatively using measured
    # idle free minus 2304 MiB, with MTL1 display die anchored at 28,200 MiB free -> 25,896 MiB usable).
    dies = (
        DieProfile(
            dev_id=0, name="MTL0", is_display=False,
            vram_usable_mib=29813.0, model_plus_mtp_mib=5279.49, compute_base_mib=1884.50,
            kv_fixed_mib=0.44, kv_kib_per_tok=26.500, compute_kib_per_tok=0.000, ts_weight=27.0,
        ),
        DieProfile(
            dev_id=1, name="MTL1", is_display=True,
            vram_usable_mib=26102.0, model_plus_mtp_mib=3646.05, compute_base_mib=456.72,
            kv_fixed_mib=11.28, kv_kib_per_tok=20.375, compute_kib_per_tok=4.114, ts_weight=22.0,
        ),
        DieProfile(
            dev_id=2, name="MTL2", is_display=False,
            vram_usable_mib=30186.0, model_plus_mtp_mib=4703.65, compute_base_mib=448.72,
            kv_fixed_mib=12.97, kv_kib_per_tok=26.000, compute_kib_per_tok=5.381, ts_weight=28.0,
        ),
        DieProfile(
            dev_id=3, name="MTL3", is_display=False,
            vram_usable_mib=30191.0, model_plus_mtp_mib=9602.85, compute_base_mib=957.45,
            kv_fixed_mib=0.25, kv_kib_per_tok=21.250, compute_kib_per_tok=5.936, ts_weight=23.0,
        ),
    )
    return HardwareModel(dies=dies)


class ResizableClassLRUGroup:
    """Exact ClassLRU MoE cache group supporting dynamic slot shrink/grow and locality tracking."""

    N_CLASS = 8
    PROT_CLASS = 8
    N_LISTS = 9
    CRF_HALF_LIFE = 128.0

    def __init__(self, spec: CacheGroupSpec, use_pass_weight: bool = True) -> None:
        self.spec = spec
        self.n_expert = spec.n_expert
        self.expert_bytes = spec.expert_bytes
        self.phys_layers = spec.phys_layers
        self.layer_passes = {
            il: (max(1, spec.layer_passes[il]) if use_pass_weight else 1)
            for il in spec.phys_layers
        }
        self.n_slots = spec.n_slots
        self.slot_map: Dict[int, List[int]] = {
            il: [self.n_slots] * self.n_expert for il in self.phys_layers
        }
        self.key_of: List[int] = [-1] * self.n_slots
        self.prev: List[int] = [s - 1 for s in range(self.n_slots)]
        self.next: List[int] = [s + 1 if s + 1 < self.n_slots else -1 for s in range(self.n_slots)]
        self.head: List[int] = [0] + [-1] * (self.N_LISTS - 1) if self.n_slots > 0 else [-1] * self.N_LISTS
        self.tail: List[int] = [self.n_slots - 1] + [-1] * (self.N_LISTS - 1) if self.n_slots > 0 else [-1] * self.N_LISTS
        self.list_of: List[int] = [0] * self.n_slots
        self.n_filled = 0

        self.crf: Dict[int, float] = {}
        self.last_use: Dict[int, int] = {}
        self.clock: Dict[int, int] = {il: 0 for il in self.phys_layers}
        self.protected_keys: set[int] = set()

    def make_key(self, il: int, e: int) -> int:
        return il * self.n_expert + e

    def key_layer(self, key: int) -> int:
        return key // self.n_expert

    def key_expert(self, key: int) -> int:
        return key % self.n_expert

    def is_resident(self, il: int, e: int) -> bool:
        return self.n_slots > 0 and self.slot_map[il][e] < self.n_slots

    def _unlink(self, s: int) -> None:
        frm = self.list_of[s]
        if self.prev[s] >= 0:
            self.next[self.prev[s]] = self.next[s]
        else:
            self.head[frm] = self.next[s]
        if self.next[s] >= 0:
            self.prev[self.next[s]] = self.prev[s]
        else:
            self.tail[frm] = self.prev[s]
        self.prev[s] = -1
        self.next[s] = -1

    def _move(self, s: int, c: int) -> None:
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        self._unlink(s)
        self.prev[s] = self.tail[c]
        self.next[s] = -1
        if self.tail[c] >= 0:
            self.next[self.tail[c]] = s
        else:
            self.head[c] = s
        self.tail[c] = s
        self.list_of[s] = c

    def _class_of(self, key: int) -> int:
        val = self.crf.get(key, 1.0)
        if val <= 1.0:
            return 0
        c = int(math.log2(val))
        return 7 if c >= 7 else c

    def _norm_age(self, key: int) -> float:
        il = self.key_layer(key)
        return (self.clock[il] - self.last_use.get(key, 0)) / float(self.layer_passes[il])

    def _evict_score(self, s: int) -> float:
        key = self.key_of[s]
        if key < 0:
            return float("inf")
        c = self.list_of[s]
        if c == self.PROT_CLASS:
            return -1e9 + self._norm_age(key)
        il = self.key_layer(key)
        pw = float(self.layer_passes[il])
        age = (self.clock[il] - self.last_use.get(key, 0)) / pw
        return math.ldexp(age, -c) / pw

    def set_protected_keys(self, new_keys: Sequence[int]) -> None:
        new_set = set(new_keys)
        leaving = self.protected_keys - new_set
        entering = new_set - self.protected_keys
        self.protected_keys = new_set
        if self.n_slots <= 0:
            return
        # Demote leaving resident slots using normalized-age linear merge
        by_cls: List[List[Tuple[float, int, int]]] = [[] for _ in range(self.N_CLASS)]
        for k in leaving:
            il = self.key_layer(k)
            e = self.key_expert(k)
            if il in self.slot_map:
                s = self.slot_map[il][e]
                if 0 <= s < self.n_slots:
                    by_cls[self._class_of(k)].append((self._norm_age(k), k, s))
        for c in range(self.N_CLASS):
            dl = by_cls[c]
            if not dl:
                continue
            dl.sort(key=lambda x: (-x[0], x[1]))
            for _, _, s in dl:
                self._unlink(s)
                self.list_of[s] = c
            cur = self.head[c]
            for age_item, _, s in dl:
                while cur >= 0 and (self.key_of[cur] < 0 or self._norm_age(self.key_of[cur]) >= age_item):
                    cur = self.next[cur]
                if cur < 0:
                    self.prev[s] = self.tail[c]
                    self.next[s] = -1
                    if self.tail[c] >= 0:
                        self.next[self.tail[c]] = s
                    else:
                        self.head[c] = s
                    self.tail[c] = s
                else:
                    p = self.prev[cur]
                    self.prev[s] = p
                    self.next[s] = cur
                    self.prev[cur] = s
                    if p >= 0:
                        self.next[p] = s
                    else:
                        self.head[c] = s
        # Promote entering resident slots oldest-first
        prom: List[Tuple[float, int, int]] = []
        for k in entering:
            il = self.key_layer(k)
            e = self.key_expert(k)
            if il in self.slot_map:
                s = self.slot_map[il][e]
                if 0 <= s < self.n_slots and self.list_of[s] != self.PROT_CLASS:
                    prom.append((self._norm_age(k), k, s))
        prom.sort(key=lambda x: (-x[0], x[1]))
        for _, _, s in prom:
            self._move(s, self.PROT_CLASS)

    def _rebuild_from_survivors(self, new_n_slots: int, survivors: List[Tuple[int, int]]) -> None:
        """Rebuild doubly-linked lists cleanly for new_n_slots keeping (key, cls) survivors."""
        self.n_slots = new_n_slots
        for il in self.phys_layers:
            self.slot_map[il] = [new_n_slots] * self.n_expert
        self.key_of = [-1] * new_n_slots
        self.prev = [-1] * new_n_slots
        self.next = [-1] * new_n_slots
        self.head = [-1] * self.N_LISTS
        self.tail = [-1] * self.N_LISTS
        self.list_of = [0] * new_n_slots
        self.n_filled = 0

        def push_tail(s: int, c: int) -> None:
            self.list_of[s] = c
            self.prev[s] = self.tail[c]
            self.next[s] = -1
            if self.tail[c] >= 0:
                self.next[self.tail[c]] = s
            else:
                self.head[c] = s
            self.tail[c] = s

        # Place empty slots first in class 0 head so victim() picks them first
        n_keep = min(len(survivors), new_n_slots)
        n_empty = new_n_slots - n_keep
        for s in range(n_empty):
            push_tail(s, 0)

        # Group survivors by class, ordered oldest-first so head is LRU
        by_cls: List[List[Tuple[float, int]]] = [[] for _ in range(self.N_LISTS)]
        for k, c in survivors[:n_keep]:
            by_cls[c].append((self._norm_age(k), k))
        slot_idx = n_empty
        for c in range(self.N_LISTS):
            by_cls[c].sort(key=lambda x: (-x[0], x[1]))
            for _, k in by_cls[c]:
                il = self.key_layer(k)
                e = self.key_expert(k)
                self.key_of[slot_idx] = k
                self.slot_map[il][e] = slot_idx
                push_tail(slot_idx, c)
                slot_idx += 1
                self.n_filled += 1

    def resize_slots(self, new_n_slots: int, preserve_hot: bool = True) -> Tuple[int, int]:
        """Resize bank to new_n_slots.

        Returns (evicted_resident_slots, copied_survivor_bytes).
        If preserve_hot=False (naive full bank realloc), all resident experts are dropped.
        If preserve_hot=True (slab/hot-preserving shrink or grow), coldest slots are evicted
        on shrink and all surviving hot experts remain resident.
        """
        new_n_slots = max(self.spec.n_expert_used, new_n_slots)
        if new_n_slots == self.n_slots:
            return 0, 0
        if not preserve_hot:
            evicted = self.n_filled
            self._rebuild_from_survivors(new_n_slots, [])
            return evicted, 0

        # Collect all resident entries with eviction priority
        resident: List[Tuple[float, int, int]] = []
        for s in range(self.n_slots):
            k = self.key_of[s]
            if k >= 0:
                resident.append((self._evict_score(s), k, self.list_of[s]))
        if len(resident) <= new_n_slots:
            survivors = [(k, c) for _, k, c in resident]
            self._rebuild_from_survivors(new_n_slots, survivors)
            return 0, len(survivors) * self.expert_bytes
        # Keep the lowest-evict-score (hottest/protected) slots
        resident.sort(key=lambda x: x[0])
        keep = resident[:new_n_slots]
        evicted = len(resident) - new_n_slots
        survivors = [(k, c) for _, k, c in keep]
        self._rebuild_from_survivors(new_n_slots, survivors)
        return evicted, len(survivors) * self.expert_bytes

    def step_small(self, il: int, expert_ids: np.ndarray, n_tokens: int) -> Tuple[int, int, int]:
        """Execute one exact ClassLRU step on physical layer il (matches llama_moe_cache::plan).

        Returns (n_hits, n_misses, uploaded_bytes).
        Falls back to step_large_readonly if uniq selected experts exceed n_slots
        (mirroring llama_moe_cache::get_slot_map returning nullptr).
        """
        if self.n_slots <= 0:
            uniq = np.unique(expert_ids)
            return 0, int(uniq.size), int(uniq.size) * self.expert_bytes
        uniq_ids = [int(x) for x in dict.fromkeys(expert_ids.ravel().tolist())]
        if len(uniq_ids) > self.n_slots:
            return self.step_large_readonly(il, expert_ids)
        sel_set = set(uniq_ids)
        smap = self.slot_map[il]
        n_hits = 0
        misses: List[int] = []
        for e in uniq_ids:
            k = self.make_key(il, e)
            self._use(il, k)
            s = smap[e]
            if s < self.n_slots:
                n_hits += 1
                self._move(s, self.PROT_CLASS if k in self.protected_keys else self._class_of(k))
            else:
                misses.append(e)

        misses.sort()
        for e in misses:
            s = self._pick_victim(il, sel_set)
            old_k = self.key_of[s]
            if old_k >= 0:
                self.slot_map[self.key_layer(old_k)][self.key_expert(old_k)] = self.n_slots
            else:
                self.n_filled += 1
            k = self.make_key(il, e)
            self.key_of[s] = k
            smap[e] = s
            self._move(s, self.PROT_CLASS if k in self.protected_keys else self._class_of(k))

        self.clock[il] += n_tokens
        return n_hits, len(misses), len(misses) * self.expert_bytes

    def step_large_readonly(self, il: int, expert_ids: np.ndarray) -> Tuple[int, int, int]:
        """Large-ubatch (>32 tok) read-only cache check (copies resident experts, DIO-reads misses)."""
        uniq_ids = [int(x) for x in dict.fromkeys(expert_ids.ravel().tolist())]
        if self.n_slots <= 0:
            return 0, len(uniq_ids), len(uniq_ids) * self.expert_bytes
        smap = self.slot_map[il]
        hits = sum(1 for e in uniq_ids if smap[e] < self.n_slots)
        misses = len(uniq_ids) - hits
        return hits, misses, misses * self.expert_bytes

    def _use(self, il: int, key: int) -> None:
        prev_u = self.last_use.get(key)
        if prev_u is None:
            self.crf[key] = 1.0
        else:
            age = (self.clock[il] - prev_u) / float(self.layer_passes[il])
            self.crf[key] = self.crf[key] * (2.0 ** (-age / self.CRF_HALF_LIFE)) + 1.0
        self.last_use[key] = self.clock[il]

    def _pick_victim(self, il: int, sel_set: set[int]) -> int:
        best_s = -1
        best_score = -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0:
                k = self.key_of[s]
                if k < 0:
                    return s
                if self.key_layer(k) != il or self.key_expert(k) not in sel_set:
                    break
                s = self.next[s]
            if s < 0:
                continue
            k = self.key_of[s]
            kl = self.key_layer(k)
            pw = float(self.layer_passes[kl])
            age = (self.clock[kl] - self.last_use.get(k, 0)) / pw
            score = math.ldexp(age, -c) / pw
            if score > best_score:
                best_score = score
                best_s = s
        if best_s >= 0:
            return best_s
        # Fallback to prot_class
        s = self.head[self.PROT_CLASS]
        while s >= 0:
            k = self.key_of[s]
            if k < 0 or self.key_layer(k) != il or self.key_expert(k) not in sel_set:
                return s
            s = self.next[s]
        raise RuntimeError("No MoE cache victim available")


class DynamicMoECacheCluster:
    """4-die resizable MoE cache cluster backed by real GLM-5.4 MOETRC02 route records."""

    def __init__(
        self,
        header: TraceHeader,
        per_die_mib: Dict[int, float],
        use_pass_weight: bool = True,
        stage_prot_map: Optional[Dict[str, Dict[int, List[int]]]] = None,
        stage_rho: float = 0.75,
        default_rho: float = 0.50,
    ) -> None:
        self.header = header
        self.use_pass_weight = use_pass_weight
        self.stage_prot_map = stage_prot_map
        self.stage_rho = stage_rho
        self.default_rho = default_rho
        self.cur_stage = ""
        self.per_die_mib = dict(per_die_mib)
        self.phys_passes: Dict[int, int] = {}
        for li in header.layers:
            if li.is_moe:
                self.phys_passes[li.phys_layer] = max(self.phys_passes.get(li.phys_layer, 1), int(li.n_passes))
        tot_b = int(sum(per_die_mib.values()) * MIB)
        specs = build_budgeted_groups(header, tot_b, pass_weighted=use_pass_weight, device_splits=per_die_mib)
        self.groups: Dict[int, ResizableClassLRUGroup] = {
            g.group_id: ResizableClassLRUGroup(g, use_pass_weight=use_pass_weight) for g in specs
        }
        self.layer_to_gid: Dict[int, int] = {}
        for g in specs:
            for pil in g.phys_layers:
                self.layer_to_gid[pil] = g.group_id
        self._apply_stage_prot("")

    def total_slots(self) -> int:
        return sum(g.n_slots for g in self.groups.values())

    def total_budget_mib(self) -> float:
        return sum(self.per_die_mib.values())

    def set_stage(self, stage: str) -> None:
        if not self.stage_prot_map or stage == self.cur_stage:
            return
        self.cur_stage = stage
        self._apply_stage_prot(stage)

    def _apply_stage_prot(self, stage: str) -> None:
        if not self.stage_prot_map:
            return
        use_stage = stage if stage in self.stage_prot_map else "__default__"
        rho = self.stage_rho if (stage in self.stage_prot_map and stage != "__default__") else self.default_rho
        rank_by_gid = self.stage_prot_map.get(use_stage, {})
        for gid, grp in self.groups.items():
            ranked = rank_by_gid.get(gid, [])
            k_tgt = max(0, min(grp.n_slots, int(round(rho * grp.n_slots))))
            grp.set_protected_keys(ranked[:k_tgt])

    def resize_per_die(self, new_per_die_mib: Dict[int, float], preserve_hot: bool = True) -> Tuple[int, int]:
        """Resize every group across all 4 dies to match new_per_die_mib.

        Returns (total_evicted_experts, total_copied_survivor_bytes).
        """
        self.per_die_mib = dict(new_per_die_mib)
        tot_b = int(sum(new_per_die_mib.values()) * MIB)
        new_specs = build_budgeted_groups(
            self.header, tot_b, pass_weighted=self.use_pass_weight, device_splits=new_per_die_mib
        )
        evicted_tot = 0
        copied_tot = 0
        for ns in new_specs:
            grp = self.groups[ns.group_id]
            ev, cp = grp.resize_slots(ns.n_slots, preserve_hot=preserve_hot)
            evicted_tot += ev
            copied_tot += cp
        self._apply_stage_prot(self.cur_stage)
        return evicted_tot, copied_tot

    def replay_decode_step(self, step_routes: Sequence[RouteRecord], n_tokens: int) -> Tuple[int, int, int]:
        """Replay one decode/verify step across all 103 MoE passes."""
        hits_tot = 0
        misses_tot = 0
        bytes_tot = 0
        for r in step_routes:
            gid = self.layer_to_gid.get(r.phys_layer)
            if gid is None:
                continue
            ids_use = r.ids[:n_tokens] if (r.ids.ndim == 2 and r.ids.shape[0] > n_tokens) else r.ids
            h, m, b = self.groups[gid].step_small(r.phys_layer, ids_use, n_tokens)
            hits_tot += h
            misses_tot += m
            bytes_tot += b
        return hits_tot, misses_tot, bytes_tot

    def replay_prefill_chunk(self, chunk_routes: Sequence[RouteRecord], chunk_tokens: int = 512) -> Tuple[int, int, int]:
        """Replay one large-ubatch (>32 tok) prefill chunk read-only against cache.

        Matches real bellows-llama 4-die -cmoe behavior measured in C15-C.0 live traces:
        large-batch (>32 tok) MUL_MAT_ID executes on MTL0 (dev_id == 0), so only MTL0's
        resident experts are copied D2D from VRAM via copy_experts(), while MTL1..MTL3
        stream all active experts across their virtual passes via NVMe DIO.
        """
        if chunk_tokens >= 256:
            hits_tot = 0
            misses_tot = 0
            bytes_tot = 0
            # Calibrated active fraction under real skewed GLM-5.4 routing:
            # live traces show ~90% of experts touched at ub=508, ~84% at ub=265.
            p_active = min(0.92, 1.0 - ((256.0 - 8.0) / 256.0) ** (chunk_tokens * 0.68))
            for grp in self.groups.values():
                # Weight by TRUE physical virtual passes from header.layers (invariant to pass_1x LRU ablation)
                n_phys = len(grp.phys_layers)
                tot_passes = sum(self.phys_passes.get(il, 1) for il in grp.phys_layers)
                avg_pass = tot_passes / max(1, n_phys)
                tot_exps = tot_passes * grp.n_expert
                if grp.spec.dev_id == 0:
                    res_exps = int(round(grp.n_filled * avg_pass))
                else:
                    res_exps = 0
                act_res = int(round(res_exps * p_active))
                act_miss = int(round(max(0, tot_exps - res_exps) * p_active))
                hits_tot += act_res
                misses_tot += act_miss
                bytes_tot += act_miss * grp.expert_bytes
            return hits_tot, misses_tot, bytes_tot

        hits_tot = 0
        misses_tot = 0
        bytes_tot = 0
        for r in chunk_routes:
            gid = self.layer_to_gid.get(r.phys_layer)
            if gid is None:
                continue
            grp = self.groups[gid]
            if grp.spec.dev_id == 0:
                h, m, b = grp.step_large_readonly(r.phys_layer, r.ids)
            else:
                uniq = int(np.unique(r.ids).size)
                h, m, b = 0, uniq, uniq * grp.expert_bytes
            hits_tot += h
            misses_tot += m
            bytes_tot += b
        return hits_tot, misses_tot, bytes_tot


@dataclass(frozen=True)
class WorkloadRequest:
    req_id: int
    session_id: int
    turn_idx: int
    arrive_s: float
    prompt_tokens: int
    shared_prefix_tokens: int      # prefix reusable if session/system KV stays cached
    prefix_key: str                # identifies prefix group for reuse check
    output_tokens: int
    cancel_after_tokens: Optional[int]  # if set, client cancels mid-generation
    stage: str                     # workflow stage ("plan", "code_edit", "debug_log", "prose_doc", "")
    is_continuation: bool = False  # True if extends previous turn of same session
    route_source_req: int = -1     # real GLM-5.4 trace request ID supplying expert routing
    prewarmed_kv_tokens: int = 0   # KV cells already restored from session RAM/disk cache (0 prefill DIO)


@dataclass(frozen=True)
class WorkloadSuite:
    name: str
    split: str                     # "dev" or "heldout"
    category: str                  # "dir1_growing", "dir1_mixed", "dir2_competing", "zero_loan", "adverse"
    advertised_ctx: int            # logical advertised context per sequence (e.g. 131072)
    n_parallel: int                # max concurrent active slots
    requests: Tuple[WorkloadRequest, ...]
    description: str = ""


def load_real_route_bank(
    trace_path: Path,
    manifest_path: Path,
    smoke_trace_path: Path,
) -> Tuple[TraceHeader, Dict[int, List[List[RouteRecord]]], Dict[int, List[RouteRecord]], Dict[int, str], Dict[str, List[int]]]:
    """Load real GLM-5.4 route steps grouped by req_id and train/test split."""
    tr = read_trace_v2(trace_path)
    smoke = read_trace_v2(smoke_trace_path)
    man = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Patch -sm layer per-die mapping from glm_smoke into header
    dev_by_phys = {l.phys_layer: l.dev_id for l in smoke.header.layers if l.is_moe}
    new_layers = tuple(replace(l, dev_id=dev_by_phys.get(l.phys_layer, l.dev_id)) for l in tr.header.layers)
    hdr = replace(tr.header, layers=new_layers)

    req_split: Dict[int, str] = {}
    req_stage: Dict[int, str] = {}
    by_split_stage: Dict[str, List[int]] = {}
    for r in man["requests"]:
        rid = int(r["req_id"])
        sp = str(r["split"])
        st = str(r.get("stage", ""))
        req_split[rid] = sp
        req_stage[rid] = st
        by_split_stage.setdefault(f"{sp}:{st}", []).append(rid)

    # Group routes by (req_id, eval_seq) preserving exact 103-pass step order
    by_req_seq: Dict[int, Dict[int, List[RouteRecord]]] = {}
    for rec in tr.routes:
        by_req_seq.setdefault(rec.req_id, {}).setdefault(rec.eval_seq, []).append(rec)

    decode_steps_by_req: Dict[int, List[List[RouteRecord]]] = {}
    prefill_routes_by_req: Dict[int, List[RouteRecord]] = {}
    for rid, seq_map in by_req_seq.items():
        dec_steps: List[List[RouteRecord]] = []
        pf_routes: List[RouteRecord] = []
        for eseq in sorted(seq_map):
            recs = seq_map[eseq]
            if recs[0].n_tokens > MAX_BATCH:
                pf_routes = recs
            else:
                dec_steps.append(recs)
        decode_steps_by_req[rid] = dec_steps
        # If no >32 prefill chunk, use first step's routes as fallback
        prefill_routes_by_req[rid] = pf_routes if pf_routes else (dec_steps[0] if dec_steps else [])

    return hdr, decode_steps_by_req, prefill_routes_by_req, req_stage, by_split_stage


def build_c15c_workloads(
    by_split_stage: Dict[str, List[int]],
    split: str,
) -> List[WorkloadSuite]:
    """Construct deterministic, strictly disjoint dev vs heldout C15-C workload suites.

    Uses train-split GLM-5.4 routes for 'dev' and unseen test-split routes for 'heldout'.
    """
    route_split = "train" if split == "dev" else "test"
    stages = ("plan", "code_edit", "debug_log", "prose_doc")
    pools = {st: list(by_split_stage.get(f"{route_split}:{st}", [])) for st in stages}
    # Deterministic offset so dev and heldout differ structurally as well as in routing
    seed_off = 0 if split == "dev" else 17

    def pick_route(st: str, idx: int) -> int:
        p = pools[st]
        return p[(idx + seed_off) % len(p)]

    suites: List[WorkloadSuite] = []

    # W1: Single growing conversation ramping from 2K -> 124K over 12 turns (Direction 1 primary)
    w1_reqs: List[WorkloadRequest] = []
    cum = 0
    deltas = (
        [2048, 2048, 4096, 4096, 6144, 6144, 8192, 12288, 16384, 16384, 20480, 24576]
        if split == "dev"
        else [1536, 2560, 4096, 6144, 6144, 8192, 10240, 12288, 16384, 18432, 18432, 20480]
    )
    outs = (
        [96, 128, 96, 128, 96, 128, 96, 128, 96, 128, 96, 128]
        if split == "dev"
        else [128, 96, 128, 96, 128, 96, 128, 96, 128, 96, 128, 96]
    )
    for ti, (d_tok, o_tok) in enumerate(zip(deltas, outs)):
        st = stages[ti % 4]
        prompt_n = cum + d_tok
        w1_reqs.append(
            WorkloadRequest(
                req_id=100 + ti,
                session_id=1,
                turn_idx=ti,
                arrive_s=0.0,  # sequential multi-turn (starts immediately after prior turn completes)
                prompt_tokens=prompt_n,
                shared_prefix_tokens=cum,
                prefix_key="sess_1",
                output_tokens=o_tok,
                cancel_after_tokens=None,
                stage=st,
                is_continuation=(ti > 0),
                route_source_req=pick_route(st, ti),
            )
        )
        cum = prompt_n + o_tok
    suites.append(
        WorkloadSuite(
            name=f"W1_growing_128k_{split}",
            split=split,
            category="dir1_growing",
            advertised_ctx=131072,
            n_parallel=1,
            requests=tuple(w1_reqs),
            description="Single growing conversation 2K -> 124K over 12 turns with prefix reuse",
        )
    )

    # W2: Realistic agent session mix under 128K advertised limit (8 short <=8K, 1 med ~24K, 1 deep ~104K)
    # Realistic interactive coding outputs (192-256 tok/turn) mixed with multi-turn prompt deltas.
    w2_reqs: List[WorkloadRequest] = []
    rid = 200
    session_profiles = (
        [
            (1, [1024, 1024, 1024], [256, 256, 256]),
            (2, [1536, 1536, 1536], [192, 256, 192]),
            (3, [2048, 2048], [256, 256]),
            (4, [1536, 2048], [256, 256]),
            (5, [4096, 8192, 12288], [256, 256, 256]),           # med 25K
            (6, [1024, 1536], [256, 256]),
            (7, [1536, 2048], [256, 256]),
            (8, [8192, 16384, 32768, 40960], [256, 256, 256, 256]),  # deep 99K
            (9, [1024, 1536], [256, 256]),
            (10, [1536, 2048], [192, 256]),
        ]
        if split == "dev"
        else [
            (1, [1024, 1536, 1024], [256, 256, 256]),
            (2, [1536, 1536, 1536], [256, 192, 256]),
            (3, [2048, 2048], [256, 256]),
            (4, [1536, 2048], [256, 256]),
            (5, [4096, 10240, 12288], [256, 256, 256]),          # med 27K
            (6, [1024, 1536], [256, 256]),
            (7, [1536, 1536], [256, 256]),
            (8, [8192, 16384, 32768, 45056], [256, 256, 256, 256]),  # deep 103K
            (9, [1536, 1536], [256, 256]),
            (10, [1024, 2048], [256, 256]),
        ]
    )
    for sid, d_list, o_list in session_profiles:
        c_tok = 0
        for ti, (dt, ot) in enumerate(zip(d_list, o_list)):
            st = stages[(sid + ti) % 4]
            w2_reqs.append(
                WorkloadRequest(
                    req_id=rid,
                    session_id=sid,
                    turn_idx=ti,
                    arrive_s=0.0,
                    prompt_tokens=c_tok + dt,
                    shared_prefix_tokens=c_tok,
                    prefix_key=f"w2_s{sid}",
                    output_tokens=ot,
                    cancel_after_tokens=None,
                    stage=st,
                    is_continuation=(ti > 0),
                    route_source_req=pick_route(st, rid),
                )
            )
            c_tok += dt + ot
            rid += 1
    suites.append(
        WorkloadSuite(
            name=f"W2_agent_mix_128k_{split}",
            split=split,
            category="dir1_mixed",
            advertised_ctx=131072,
            n_parallel=1,
            requests=tuple(w2_reqs),
            description="10-session agent mix (8 short <=6K, 1 med ~27K, 1 deep ~103K) at 128K limit",
        )
    )

    # W2b: Interactive short-turn coding sessions (<= 8K each) under 128K advertised ceiling
    # (Measures Direction 1 pure ceiling on typical interactive coding turns with 256-384 output tok)
    w2b_reqs: List[WorkloadRequest] = []
    rid2 = 250
    for sid in range(1, 7):
        c_tok = 0
        for ti in range(3):
            dt = 512 if (ti > 0) else (1024 if split == "dev" else 768)
            ot = 320 if (ti % 2 == 0) else 256
            st = stages[(sid + ti) % 4]
            w2b_reqs.append(
                WorkloadRequest(
                    req_id=rid2,
                    session_id=sid,
                    turn_idx=ti,
                    arrive_s=0.0,
                    prompt_tokens=c_tok + dt,
                    shared_prefix_tokens=c_tok,
                    prefix_key=f"w2b_s{sid}",
                    output_tokens=ot,
                    cancel_after_tokens=None,
                    stage=st,
                    is_continuation=(ti > 0),
                    route_source_req=pick_route(st, rid2),
                )
            )
            c_tok += dt + ot
            rid2 += 1
    suites.append(
        WorkloadSuite(
            name=f"W2b_short_agent_128k_{split}",
            split=split,
            category="dir1_short",
            advertised_ctx=131072,
            n_parallel=1,
            requests=tuple(w2b_reqs),
            description="6 interactive coding sessions (<= 4K KV each, 256-320 dec tok) under 128K limit",
        )
    )

    # W3: Competing requests (-np 4, unified KV): resumed multi-turn coding sessions holding
    # 44K-52K KV each + short arrival during prefill + mid-gen cancel + post-drain locality recovery,
    # peaking at ~156K aggregate KV (> 128K static!). Gives Direction 2 its fairest realistic test.
    w3_specs = (
        # (arrive_s, sess, prompt, shared_pfx, prewarmed_kv, pfx_key, out_tok, cancel_at, stage)
        [
            (0.0,   1, 49152, 0,    47104, "sys_a", 256, None, "code_edit"),  # 48K session (+2K new turn)
            (10.0,  2, 4096,  2048, 2048,  "sys_a", 128, None, "plan"),       # short arrival during prefill
            (25.0,  3, 49152, 2048, 47104, "sys_a", 256, None, "debug_log"),  # 2nd 48K session -> ~100K active
            (40.0,  4, 49152, 0,    47104, "sys_b", 224, 64,   "prose_doc"),  # 3rd 48K -> ~149K spike (>128K!), cancels at 64 tok
            (60.0,  5, 6144,  2048, 4096,  "sys_a", 128, None, "plan"),       # short arrival during spike
            (700.0, 6, 4096,  2048, 2048,  "sys_a", 160, None, "code_edit"),  # post-drain locality recovery
            (850.0, 7, 8192,  2048, 6144,  "sys_a", 160, None, "debug_log"),
            (1000.0, 8, 4096, 0,    2048,  "sys_c", 160, None, "prose_doc"),
        ]
        if split == "dev"
        else [
            (0.0,   1, 53248, 0,    51200, "sys_a", 256, None, "code_edit"),  # 52K session (+2K new)
            (12.0,  2, 4096,  2048, 2048,  "sys_a", 128, None, "plan"),       # short arrival during prefill
            (22.0,  3, 49152, 2048, 47104, "sys_a", 256, None, "debug_log"),  # +48K -> ~104K
            (38.0,  4, 53248, 0,    51200, "sys_b", 224, 56,   "prose_doc"),  # +52K -> ~158K spike, cancels mid-gen
            (55.0,  5, 5120,  2048, 3072,  "sys_a", 128, None, "plan"),       # short arrival during spike
            (750.0, 6, 4096,  2048, 2048,  "sys_a", 160, None, "code_edit"),  # post-drain recovery
            (900.0, 7, 8192,  2048, 6144,  "sys_a", 160, None, "debug_log"),
            (1050.0, 8, 4096, 0,    2048,  "sys_c", 160, None, "prose_doc"),
        ]
    )
    w3_reqs = [
        WorkloadRequest(
            req_id=300 + i, session_id=s, turn_idx=0, arrive_s=arr, prompt_tokens=pt,
            shared_prefix_tokens=sp, prefix_key=pk, output_tokens=ot, cancel_after_tokens=can,
            stage=st, is_continuation=False, route_source_req=pick_route(st, 300 + i),
            prewarmed_kv_tokens=pw,
        )
        for i, (arr, s, pt, sp, pw, pk, ot, can, st) in enumerate(w3_specs)
    ]
    suites.append(
        WorkloadSuite(
            name=f"W3_competing_spike_{split}",
            split=split,
            category="dir2_competing",
            advertised_ctx=131072,
            n_parallel=4,
            requests=tuple(w3_reqs),
            description="Competing -np 4 multi-turn sessions peaking at ~158K KV with short arrival and cancel",
        )
    )

    # W4: Heavy competing burst peaking at ~208K aggregate KV followed by steady short turns
    w4_specs = (
        [
            (0.0,    1, 65536, 0,    63488, "sys_h", 256, None, "code_edit"),
            (8.0,    2, 65536, 4096, 63488, "sys_h", 256, None, "debug_log"),
            (16.0,   3, 65536, 4096, 63488, "sys_h", 256, None, "prose_doc"),
            (24.0,   4, 8192,  4096, 6144,  "sys_h", 160, None, "plan"),       # ~200K peak
            (900.0,  5, 6144,  4096, 4096,  "sys_h", 256, None, "plan"),       # steady short post-burst
            (1100.0, 6, 6144,  4096, 4096,  "sys_h", 256, None, "code_edit"),
            (1300.0, 7, 6144,  4096, 4096,  "sys_h", 256, None, "debug_log"),
            (1500.0, 8, 6144,  4096, 4096,  "sys_h", 256, None, "prose_doc"),
        ]
        if split == "dev"
        else [
            (0.0,    1, 65536, 0,    63488, "sys_h", 256, None, "code_edit"),
            (10.0,   2, 69632, 4096, 67584, "sys_h", 256, None, "debug_log"),
            (20.0,   3, 65536, 4096, 63488, "sys_h", 256, None, "prose_doc"),
            (30.0,   4, 8192,  4096, 6144,  "sys_h", 160, None, "plan"),       # ~204K peak
            (950.0,  5, 6144,  4096, 4096,  "sys_h", 256, None, "plan"),
            (1150.0, 6, 6144,  4096, 4096,  "sys_h", 256, None, "code_edit"),
            (1350.0, 7, 6144,  4096, 4096,  "sys_h", 256, None, "debug_log"),
            (1550.0, 8, 6144,  4096, 4096,  "sys_h", 256, None, "prose_doc"),
        ]
    )
    w4_reqs = [
        WorkloadRequest(
            req_id=400 + i, session_id=s, turn_idx=0, arrive_s=arr, prompt_tokens=pt,
            shared_prefix_tokens=sp, prefix_key=pk, output_tokens=ot, cancel_after_tokens=can,
            stage=st, is_continuation=False, route_source_req=pick_route(st, 400 + i),
            prewarmed_kv_tokens=pw,
        )
        for i, (arr, s, pt, sp, pw, pk, ot, can, st) in enumerate(w4_specs)
    ]
    suites.append(
        WorkloadSuite(
            name=f"W4_heavy_burst_208k_{split}",
            split=split,
            category="dir2_competing",
            advertised_ctx=131072,
            n_parallel=4,
            requests=tuple(w4_reqs),
            description="Heavy 4-way concurrent burst peaking at ~204K KV followed by steady short turns",
        )
    )

    # W5: Zero-loan control (-np 4, peak KV ~32K < 128K static -> Dir2 never borrows)
    w5_reqs = [
        WorkloadRequest(
            req_id=500 + i, session_id=i + 1, turn_idx=0, arrive_s=i * 15.0,
            prompt_tokens=8192 if i % 2 == 0 else 4096,
            shared_prefix_tokens=2048 if i > 0 else 0,
            prefix_key="sys_z", output_tokens=160, cancel_after_tokens=None,
            stage=stages[i % 4], is_continuation=False, route_source_req=pick_route(stages[i % 4], 500 + i),
            prewarmed_kv_tokens=6144 if i % 2 == 0 else 2560,
        )
        for i in range(8)
    ]
    suites.append(
        WorkloadSuite(
            name=f"W5_zero_loan_{split}",
            split=split,
            category="zero_loan",
            advertised_ctx=131072,
            n_parallel=4,
            requests=tuple(w5_reqs),
            description="Zero-loan control: peak aggregate KV <= 32K (never triggers Experts->KV borrow)",
        )
    )

    # W6: Adverse thrash case - rapid alternating brief spikes near 128K boundary with very short outputs
    w6_reqs = []
    for i in range(10):
        arr = i * 45.0
        pt = 49152 if (i % 2 == 0) else 4096
        pw = 47104 if (i % 2 == 0) else 2048
        ot = 24  # very short outputs so transition cost outweighs short wait savings!
        st = stages[i % 4]
        w6_reqs.append(
            WorkloadRequest(
                req_id=600 + i, session_id=i + 1, turn_idx=0, arrive_s=arr,
                prompt_tokens=pt, shared_prefix_tokens=0, prefix_key=f"thrash_{i}",
                output_tokens=ot, cancel_after_tokens=None, stage=st,
                is_continuation=False, route_source_req=pick_route(st, 600 + i),
                prewarmed_kv_tokens=pw,
            )
        )
    suites.append(
        WorkloadSuite(
            name=f"W6_adverse_thrash_{split}",
            split=split,
            category="adverse",
            advertised_ctx=131072,
            n_parallel=4,
            requests=tuple(w6_reqs),
            description="Adverse brief-spike oscillation testing cost-benefit guard against thrashing",
        )
    )

    # W7: Adverse immediate-120K prompt (zero short turns -> Dir1 starts small and must immediately grow!)
    w7_reqs = [
        WorkloadRequest(
            req_id=700, session_id=1, turn_idx=0, arrive_s=0.0,
            prompt_tokens=122880, shared_prefix_tokens=0, prefix_key="imm120k",
            output_tokens=128, cancel_after_tokens=None, stage="code_edit",
            is_continuation=False, route_source_req=pick_route("code_edit", 700),
        ),
        WorkloadRequest(
            req_id=701, session_id=1, turn_idx=1, arrive_s=0.0,
            prompt_tokens=126976, shared_prefix_tokens=123008, prefix_key="imm120k",
            output_tokens=128, cancel_after_tokens=None, stage="debug_log",
            is_continuation=True, route_source_req=pick_route("debug_log", 701),
        ),
    ]
    suites.append(
        WorkloadSuite(
            name=f"W7_adverse_imm120k_{split}",
            split=split,
            category="adverse",
            advertised_ctx=131072,
            n_parallel=1,
            requests=tuple(w7_reqs),
            description="Adverse case: Turn 1 immediately arrives with 120K prompt (no short turns to amortize)",
        )
    )

    return suites


@dataclass
class ElasticPolicyConfig:
    name: str
    mode: str                     # "static", "dir1", "dir2", "both", "oracle_zero_cost", "oracle_hw_cost"
    base_kv_cells: int            # initial / baseline physical KV capacity
    min_kv_cells: int = 8192      # minimum KV floor for Dir1 lending
    max_kv_cells: int = 262144    # max KV ceiling for Dir2 borrowing
    coupled_ts: bool = False      # True = un-tuned -ts 27,22,28,23; False = optimal per-die budget
    scale_compute: bool = True    # True = sched_reserve scales with active physical kv_cells
    kv_scale: float = 1.0         # 1.0 = F16 KV, 0.537 = Q8_0 KV
    preserve_hot_on_resize: bool = True  # True = hot-preserving bank resize; False = cold-drop realloc
    charge_transition_cost: bool = True
    cost_benefit_guard: bool = True      # borrow only when expected savings > displaced + transition cost
    min_loan_gain_ratio: float = 1.15    # require >= 15% safety margin on expected savings/cost
    kv_reserve_cells: int = 1024         # verification + scratch + next-prefill-chunk reserve
    predictor: str = "lru"               # "lru" (2x pw), "pass_1x" (1x), "stage_1x" (stage+1x), "stage_pass" (stage+2x)


def _transition_cost_s(
    hw: HardwareModel,
    old_kv_cells: int,
    new_kv_cells: int,
    live_kv_cells: int,
    copied_moe_bytes: int,
    preserve_hot: bool,
    kv_scale: float = 1.0,
) -> float:
    """Compute realistic measured hardware transition time (seconds) for KV/MoE resize."""
    if old_kv_cells == new_kv_cells:
        return 0.0
    # 1) Drain all 4 GPU queues
    t_ms = hw.gpu_drain_sync_ms
    # 2) KV buffer allocation + zero-clear + live KV D2D copy
    new_kv_gib = sum(hw.kv_bytes_per_die(new_kv_cells, kv_scale=kv_scale).values()) / 1024.0
    t_ms += new_kv_gib * hw.kv_alloc_ms_per_gib
    live_kv_gib = sum(hw.kv_bytes_per_die(live_kv_cells, kv_scale=kv_scale).values()) / 1024.0
    # 4 dies copy in parallel at HBM2 D2D bandwidth
    t_ms += (live_kv_gib / 4.0) / hw.kv_d2d_copy_gb_s * 1000.0
    # 3) MoE bank resize:
    #    - If preserve_hot=True: D2H+H2D staging of ONLY the resized delta-bearing group(s)
    #      (conservatively charging full copied_moe_bytes across 2 PCIe roots = 2 * moe_d2h_h2d_gb_s
    #      for shrink/grow of bank buffers, plus Metal bank alloc).
    #      Note: if only 1 of 3 groups per die is resized (slab mode), copied fraction is ~1/3.
    #      Here we charge slab-localized resize = min(copied_moe_bytes, 1/3 total) if delta < 25%, else full.
    if preserve_hot and copied_moe_bytes > 0:
        # Realistic partial-group resize: resize only the groups whose slot count changed,
        # and each die's D2H+H2D shares 2 PCIe Gen3 x16 links (~21 GB/s bidirectional total).
        delta_frac = abs(new_kv_cells - old_kv_cells) / max(1.0, float(max(old_kv_cells, new_kv_cells)))
        # With per-group buffers (3 groups/die), shrinking by <= 15% can touch 1 group/die;
        # we conservatively charge 0.35x for small deltas and 1.0x for large deltas.
        touch_frac = 0.35 if delta_frac <= 0.35 else 1.0
        move_gb = (copied_moe_bytes * touch_frac) / 1e9
        # D2H + H2D round-trip over 2 PCIe roots (2 * 10.5 GB/s = 21 GB/s)
        t_ms += (2.0 * move_gb / (2.0 * hw.moe_d2h_h2d_gb_s)) * 1000.0
        t_ms += (move_gb / 1.073741824) * hw.moe_bank_alloc_ms_per_gib
    elif not preserve_hot:
        new_moe_gib = sum(hw.max_moe_mib_per_die(new_kv_cells, kv_scale=kv_scale).values()) / 1024.0
        t_ms += new_moe_gib * hw.moe_bank_alloc_ms_per_gib
    # 4) Graph rebuild (sched_reserve)
    t_ms += hw.sched_reserve_ms
    return t_ms / 1000.0


def _step_kv_cap(need_cells: int, min_cells: int, max_cells: int, quantum: int = 8192) -> int:
    """Snap physical KV capacity to clean power-of-2 / quantum ladder (8K, 16K, 32K, 64K, 96K, 128K, ...)."""
    ladder = (8192, 16384, 32768, 49152, 65536, 98304, 131072, 163840, 196608, 229376, 262144)
    target = max(min_cells, need_cells)
    for rung in ladder:
        if rung >= target and rung <= max_cells:
            return rung
    snapped = ((target + quantum - 1) // quantum) * quantum
    return min(max_cells, max(min_cells, snapped))


def simulate_workload(
    suite: WorkloadSuite,
    policy: ElasticPolicyConfig,
    hw: HardwareModel,
    header: TraceHeader,
    decode_steps_by_req: Dict[int, List[List[RouteRecord]]],
    prefill_routes_by_req: Dict[int, List[RouteRecord]],
    stage_prot_map: Optional[Dict[str, Dict[int, List[int]]]] = None,
) -> Dict[str, Any]:
    """Run exact event-driven simulation of suite under policy on calibrated 4x Vega II Duo."""
    use_pw = policy.predictor not in ("pass_1x", "stage_1x")
    use_stage = policy.predictor in ("stage", "stage_1x", "stage_pass")
    pmap = stage_prot_map if use_stage else None

    # Determine initial physical KV capacity
    if policy.mode in ("dir1", "both"):
        kv_cap = _step_kv_cap(policy.min_kv_cells, policy.min_kv_cells, policy.max_kv_cells)
    elif policy.mode in ("oracle_zero_cost", "oracle_hw_cost"):
        first_need = suite.requests[0].prompt_tokens + suite.requests[0].output_tokens + policy.kv_reserve_cells
        if suite.n_parallel == 1 and first_need < policy.base_kv_cells:
            kv_cap = _step_kv_cap(first_need, policy.min_kv_cells, policy.max_kv_cells)
        else:
            kv_cap = _step_kv_cap(
                min(policy.base_kv_cells, max(policy.min_kv_cells, first_need)),
                policy.min_kv_cells,
                policy.max_kv_cells,
            )
    else:
        kv_cap = policy.base_kv_cells

    per_die_moe = hw.max_moe_mib_per_die(
        kv_cap, scale_compute=policy.scale_compute, kv_scale=policy.kv_scale, coupled_ts=policy.coupled_ts
    )
    cache = DynamicMoECacheCluster(
        header, per_die_moe, use_pass_weight=use_pw, stage_prot_map=pmap
    )

    # Track per-request state
    @dataclass
    class ActiveReq:
        spec: WorkloadRequest
        t_arrive: float
        t_slot_avail: float
        t_admit: float
        t_first_tok: float = -1.0
        t_done: float = -1.0
        kv_cells_held: int = 0
        kv_cells_committed: int = 0
        private_borrowed_cells: int = 0
        prefill_rem: int = 0
        decode_done: int = 0
        decode_target: int = 0
        decode_step_cursor: int = 0
        itl_gaps_ms: List[float] = field(default_factory=list)
        last_tok_t: float = -1.0
        reused_prefix: int = 0

    # Idle prefix cache: prefix_key -> (cells, last_used_t)
    idle_prefixes: Dict[str, Tuple[int, float]] = {}

    now_s = 0.0
    pending: deque[WorkloadRequest] = deque(suite.requests)
    # (req, t_arrived, t_first_slot_open_or_None)
    waiting: List[List[Any]] = []
    active: List[ActiveReq] = []
    completed: List[ActiveReq] = []
    decode_interleave_budget = 0

    # Counters
    total_committed_tokens = 0
    total_decode_miss_bytes = 0
    total_prefill_dio_bytes = 0
    total_decode_hits = 0
    total_decode_misses = 0
    total_transition_s = 0.0
    total_evicted_on_resize = 0
    n_resizes = 0
    n_dir1_loans = 0
    n_dir2_loans = 0
    n_dir2_refused_guard = 0
    n_idle_prefix_purges = 0
    n_live_evictions = 0
    loan_active_s = 0.0
    peak_kv_used = 0
    kv_cap_time_weighted = 0.0
    moe_mib_time_weighted = 0.0
    t_last_integ = 0.0

    # Locality recovery tracking after Dir2 returns capacity
    recovery_tracking: Optional[Dict[str, Any]] = None
    recovery_samples: List[Dict[str, Any]] = []
    pre_loan_hit_rate_ema = 0.78

    def integrate_time(t_new: float) -> None:
        nonlocal t_last_integ, kv_cap_time_weighted, moe_mib_time_weighted, loan_active_s
        dt = max(0.0, t_new - t_last_integ)
        kv_cap_time_weighted += kv_cap * dt
        moe_mib_time_weighted += cache.total_budget_mib() * dt
        if kv_cap != policy.base_kv_cells:
            loan_active_s += dt
        t_last_integ = t_new

    def total_kv_active() -> int:
        return sum(a.kv_cells_held for a in active)

    def total_kv_committed_active() -> int:
        return sum(a.kv_cells_committed for a in active)

    def total_kv_idle() -> int:
        return sum(v[0] for v in idle_prefixes.values())

    def do_resize(target_kv: int, reason: str) -> float:
        nonlocal kv_cap, total_transition_s, total_evicted_on_resize, n_resizes, recovery_tracking
        target_kv = max(policy.min_kv_cells, min(policy.max_kv_cells, target_kv))
        if target_kv == kv_cap:
            return 0.0
        old_kv = kv_cap
        live_cells = total_kv_active() + total_kv_idle()
        new_moe = hw.max_moe_mib_per_die(
            target_kv, scale_compute=policy.scale_compute, kv_scale=policy.kv_scale, coupled_ts=policy.coupled_ts
        )
        evicted, copied_b = cache.resize_per_die(new_moe, preserve_hot=policy.preserve_hot_on_resize)
        dt_tr = (
            _transition_cost_s(
                hw, old_kv, target_kv, live_cells, copied_b, policy.preserve_hot_on_resize, kv_scale=policy.kv_scale
            )
            if policy.charge_transition_cost
            else 0.0
        )
        kv_cap = target_kv
        total_transition_s += dt_tr
        total_evicted_on_resize += evicted
        n_resizes += 1
        # If returning capacity from Dir2 back to experts, start locality recovery tracker
        if reason == "dir2_return" and target_kv < old_kv:
            recovery_tracking = {
                "t_return": now_s + dt_tr,
                "steps_after": 0,
                "tokens_after": 0,
                "target_hit_rate": pre_loan_hit_rate_ema - 0.01,
                "recovered_steps": None,
                "recovered_tokens": None,
                "initial_hit_rate": None,
            }
        return dt_tr

    def purge_idle_to_fit(need_free: int, protect_key: Optional[str] = None) -> None:
        nonlocal n_idle_prefix_purges
        # Evict oldest UNRELATED idle prefixes until enough free KV or only protected prefix remains
        while (kv_cap - total_kv_committed_active() - total_kv_idle()) < need_free:
            cands = [(k, v) for k, v in idle_prefixes.items() if k != protect_key]
            if not cands:
                break
            oldest_k = min(cands, key=lambda kv: kv[1][1])[0]
            idle_prefixes.pop(oldest_k)
            n_idle_prefix_purges += 1

    def estimate_borrow_worthwhile(req: WorkloadRequest, target_kv: int, deficit_cells: int) -> bool:
        """Cost-benefit gate for Experts -> KV borrowing (C15-C.2)."""
        if not policy.cost_benefit_guard or policy.mode in ("oracle_zero_cost",):
            return True
        if not active:
            return True
        # Estimate earliest wait time until enough active KV drains to cover deficit_cells
        rem_list = []
        avg_pf_chunk_s = (
            hw.prefill_base_ms_per_ub / 1000.0
            + max(0.0, hw.moe_host_total_mib - cache.total_budget_mib() * 0.25) / hw.dio_large_mib_per_s
        )
        for a in active:
            rem_pf_s = (a.prefill_rem / 512.0) * avg_pf_chunk_s
            rem_dec_s = (max(0, a.decode_target - a.decode_done) / hw.mean_acc_tokens_per_step) * 0.90
            rem_list.append((rem_pf_s + rem_dec_s, a.kv_cells_committed))
        rem_list.sort(key=lambda x: x[0])
        freed = 0
        est_wait_saved_s = 0.0
        for rem_s, cells_rel in rem_list:
            freed += cells_rel
            est_wait_saved_s = rem_s
            if freed >= deficit_cells:
                break
        # Expected displaced expert cost: extra decode + prefill DIO bytes while borrowed
        delta_kv_gib = max(0.0, (target_kv - kv_cap) * 94.125 / (1024.0 * 1024.0))
        extra_miss_mib_per_tok = delta_kv_gib * 38.0
        req_tok = req.cancel_after_tokens if req.cancel_after_tokens is not None else req.output_tokens
        active_tok_during_loan = sum(max(0, a.decode_target - a.decode_done) for a in active) + req_tok
        displaced_dec_s = (extra_miss_mib_per_tok * active_tok_during_loan) / hw.dio_small_mib_per_s
        rem_pf_chunks = (sum(a.prefill_rem for a in active) + max(0, req.prompt_tokens - max(req.shared_prefix_tokens, req.prewarmed_kv_tokens))) / 512.0
        # Only MTL0's ~25% share of lent VRAM affects large prefill DIO
        displaced_pf_s = (delta_kv_gib * 0.25 * 1024.0 * rem_pf_chunks) / hw.dio_large_mib_per_s
        # Charge round-trip transition (borrow + return)
        cur_moe_b = int(cache.total_budget_mib() * MIB)
        tr_rt_s = 2.0 * _transition_cost_s(
            hw, kv_cap, target_kv, total_kv_active(), cur_moe_b, policy.preserve_hot_on_resize, kv_scale=policy.kv_scale
        )
        total_cost_s = displaced_dec_s + displaced_pf_s + tr_rt_s
        return est_wait_saved_s >= policy.min_loan_gain_ratio * total_cost_s

    def try_admit_waiting() -> None:
        nonlocal now_s, n_dir1_loans, n_dir2_loans, n_dir2_refused_guard
        i = 0
        while i < len(waiting) and len(active) < suite.n_parallel:
            entry = waiting[i]
            req: WorkloadRequest = entry[0]
            t_arr: float = entry[1]
            if entry[2] is None:
                entry[2] = now_s
            t_slot_open: float = entry[2]

            # In single-slot mode (-np 1), starting a new non-continuation session clears the single slot
            if suite.n_parallel == 1 and not req.is_continuation:
                idle_prefixes.clear()

            # Check prefix reuse (never double-count shared prefix already held by an active slot)
            shared_with_active = (
                req.shared_prefix_tokens > 0 and any(a.spec.prefix_key == req.prefix_key for a in active)
            )
            idle_held_by_self = idle_prefixes[req.prefix_key][0] if req.prefix_key in idle_prefixes else 0
            reused_from_idle = min(req.shared_prefix_tokens, idle_held_by_self) if req.shared_prefix_tokens > 0 else 0
            reused = req.shared_prefix_tokens if shared_with_active else reused_from_idle
            # Private committed KV cells this request adds on top of currently active requests
            req_private_commit = (req.prompt_tokens - (req.shared_prefix_tokens if shared_with_active else 0)) + req.output_tokens
            need_from_cap = total_kv_committed_active() + req_private_commit + policy.kv_reserve_cells

            # Check if KV fits or needs expansion / borrowing
            if need_from_cap > kv_cap:
                if policy.mode in ("dir1", "both", "oracle_zero_cost", "oracle_hw_cost") and need_from_cap <= suite.advertised_ctx:
                    # Direction 1 reclamation ahead of growth step
                    tgt = _step_kv_cap(need_from_cap, policy.min_kv_cells, suite.advertised_ctx)
                    dt_tr = do_resize(tgt, "dir1_reclaim")
                    integrate_time(now_s + dt_tr)
                    now_s += dt_tr
                    n_dir1_loans += 1
                elif policy.mode in ("dir2", "both", "oracle_zero_cost", "oracle_hw_cost") and need_from_cap <= policy.max_kv_cells:
                    # Direction 2: temporarily retire cold experts to admit competing request
                    tgt = _step_kv_cap(need_from_cap, kv_cap, policy.max_kv_cells)
                    if estimate_borrow_worthwhile(req, tgt, need_from_cap - kv_cap):
                        dt_tr = do_resize(tgt, "dir2_borrow")
                        integrate_time(now_s + dt_tr)
                        now_s += dt_tr
                        n_dir2_loans += 1
                    else:
                        n_dir2_refused_guard += 1
                        i += 1
                        continue
                else:
                    # Cannot admit yet - KV admission wait!
                    i += 1
                    continue

            # Purge UNRELATED idle prefixes if needed to keep total <= kv_cap (never evict own prefix!)
            if total_kv_committed_active() + (total_kv_idle() - idle_held_by_self) + req_private_commit > kv_cap:
                purge_idle_to_fit(req_private_commit, protect_key=req.prefix_key)

            # Re-check exact prefix reuse after any purge
            if req.prefix_key in idle_prefixes:
                reused = min(req.shared_prefix_tokens, idle_prefixes.pop(req.prefix_key)[0])
            elif shared_with_active:
                reused = req.shared_prefix_tokens
            else:
                reused = 0

            # Prewarmed session KV (e.g. restored from prompt-cache RAM) skips DIO prefill for prewarmed prefix
            effective_cached = max(reused, req.prewarmed_kv_tokens)
            waiting.pop(i)
            eff_target = req.cancel_after_tokens if req.cancel_after_tokens is not None else req.output_tokens
            ar = ActiveReq(
                spec=req,
                t_arrive=t_arr,
                t_slot_avail=t_slot_open,
                t_admit=now_s,
                kv_cells_held=effective_cached,
                kv_cells_committed=req_private_commit,
                private_borrowed_cells=max(0, need_from_cap - policy.base_kv_cells),
                prefill_rem=max(1, req.prompt_tokens - effective_cached),
                decode_done=0,
                decode_target=eff_target,
                reused_prefix=effective_cached,
            )
            active.append(ar)

    # Main event loop
    max_iters = 500000
    iters = 0
    while (pending or waiting or active) and iters < max_iters:
        iters += 1
        # Enqueue arrivals up to now_s (for sequential single-session continuations, arrive when active is empty)
        while pending:
            nxt = pending[0]
            if suite.n_parallel == 1 and (active or waiting):
                break
            arr_t = now_s if (suite.n_parallel == 1) else nxt.arrive_s
            if arr_t <= now_s + 1e-9:
                pending.popleft()
                waiting.append([nxt, max(now_s, arr_t), None])
            else:
                break

        try_admit_waiting()

        if not active:
            if pending:
                nxt_t = pending[0].arrive_s
                if nxt_t > now_s:
                    # Idle gap between sessions: Dir1 can shrink KV back down to lend to experts!
                    if policy.mode in ("dir1", "both", "oracle_zero_cost", "oracle_hw_cost") and kv_cap > policy.min_kv_cells:
                        # Check if next session starts short
                        if pending[0].prompt_tokens + pending[0].output_tokens + policy.kv_reserve_cells <= policy.min_kv_cells:
                            idle_prefixes.clear()
                            dt_tr = do_resize(policy.min_kv_cells, "dir1_idle_lend")
                            integrate_time(now_s + dt_tr)
                            now_s += dt_tr
                    integrate_time(nxt_t)
                    now_s = nxt_t
                continue
            elif waiting:
                # Deadlock guard: single request exceeds max_kv_cells
                raise RuntimeError(f"Unadmittable request in {suite.name} under {policy.name} (kv_cap={kv_cap})")
            break

        # Advance ONE execution step:
        # Interleave chunked prefill (shortest-remaining-prefill-first so short arrivals aren't HoL blocked)
        # with decode batches (up to 4 decode steps per 512-tok prefill chunk in continuous batching).
        prefill_cands = [a for a in active if a.prefill_rem > 0]
        decode_cands = [a for a in active if a.prefill_rem == 0]
        run_prefill = bool(prefill_cands) and (not decode_cands or decode_interleave_budget <= 0)
        if run_prefill:
            # Shortest remaining prefill first (avoids 2-hour HoL blocking of short arrivals!)
            ar = min(prefill_cands, key=lambda a: (a.prefill_rem, a.t_arrive))
            chunk = min(512, ar.prefill_rem)
            pf_routes = prefill_routes_by_req[ar.spec.route_source_req]
            if chunk > MAX_BATCH:
                _, _, dio_b = cache.replay_prefill_chunk(pf_routes, chunk_tokens=chunk)
                total_prefill_dio_bytes += dio_b
                kv_depth_k = (ar.kv_cells_held + chunk * 0.5) / 1024.0
                step_s = (
                    (hw.prefill_base_ms_per_ub * (chunk / 512.0) + hw.prefill_attn_ms_per_1k_kv * kv_depth_k) / 1000.0
                    + (dio_b / MIB) / hw.dio_large_mib_per_s
                )
            else:
                cache.set_stage(ar.spec.stage)
                h, m, miss_b = cache.replay_decode_step(pf_routes, chunk)
                total_decode_hits += h
                total_decode_misses += m
                total_decode_miss_bytes += miss_b
                kv_depth_k = (ar.kv_cells_held + chunk * 0.5) / 1024.0
                step_s = (
                    (hw.decode_base_ms_per_step + hw.decode_attn_ms_per_1k_kv * kv_depth_k) / 1000.0
                    + (miss_b / MIB) / hw.dio_small_mib_per_s
                )
            integrate_time(now_s + step_s)
            now_s += step_s
            ar.prefill_rem -= chunk
            ar.kv_cells_held += chunk
            peak_kv_used = max(peak_kv_used, total_kv_active() + total_kv_idle())
            if ar.prefill_rem == 0:
                ar.t_first_tok = now_s
                ar.last_tok_t = now_s
                ar.decode_done = 1
                total_committed_tokens += 1
            if decode_cands:
                decode_interleave_budget = 4
        else:
            # Continuous-batched decode/MTP step across all decode-ready active slots
            if decode_interleave_budget > 0:
                decode_interleave_budget -= 1
            stages_act = {a.spec.stage for a in decode_cands}
            cache.set_stage(next(iter(stages_act)) if len(stages_act) == 1 else "")

            n_batched_tok = len(decode_cands) * 4  # MTP3 verify batch = 4 tokens/slot
            rep_ar = decode_cands[0]
            steps_list = decode_steps_by_req[rep_ar.spec.route_source_req]
            step_routes = steps_list[rep_ar.decode_step_cursor % len(steps_list)]
            rep_ar.decode_step_cursor += 1
            h, m, miss_b = cache.replay_decode_step(step_routes, min(MAX_BATCH, n_batched_tok))
            total_decode_hits += h
            total_decode_misses += m
            total_decode_miss_bytes += miss_b

            step_hr = h / max(1, h + m)
            if kv_cap == policy.base_kv_cells:
                pre_loan_hit_rate_ema = 0.9 * pre_loan_hit_rate_ema + 0.1 * step_hr

            avg_kv_k = sum(a.kv_cells_held for a in decode_cands) / (1024.0 * max(1, len(decode_cands)))
            step_s = (
                (hw.decode_base_ms_per_step * (1.0 + 0.15 * (len(decode_cands) - 1)) + hw.decode_attn_ms_per_1k_kv * avg_kv_k) / 1000.0
                + (miss_b / MIB) / hw.dio_small_mib_per_s
            )
            integrate_time(now_s + step_s)
            now_s += step_s

            # Advance all decode-ready active slots
            done_this_step: List[ActiveReq] = []
            step_committed = 0
            for a in decode_cands:
                tok_gain = min(a.decode_target - a.decode_done, int(round(hw.mean_acc_tokens_per_step)))
                tok_gain = max(1, tok_gain)
                gap_ms = (now_s - a.last_tok_t) * 1000.0
                a.itl_gaps_ms.append(gap_ms)
                a.last_tok_t = now_s
                a.decode_done += tok_gain
                a.kv_cells_held += tok_gain
                total_committed_tokens += tok_gain
                step_committed += tok_gain
                if a.decode_done >= a.decode_target:
                    a.t_done = now_s
                    done_this_step.append(a)
            peak_kv_used = max(peak_kv_used, total_kv_active() + total_kv_idle())

            # Locality recovery tracking
            if recovery_tracking is not None:
                recovery_tracking["steps_after"] += 1
                recovery_tracking["tokens_after"] += step_committed
                if recovery_tracking["initial_hit_rate"] is None:
                    recovery_tracking["initial_hit_rate"] = step_hr
                if step_hr >= recovery_tracking["target_hit_rate"]:
                    recovery_tracking["recovered_steps"] = recovery_tracking["steps_after"]
                    recovery_tracking["recovered_tokens"] = recovery_tracking["tokens_after"]
                    recovery_samples.append(recovery_tracking)
                    recovery_tracking = None

            if done_this_step:
                for a in done_this_step:
                    active.remove(a)
                    completed.append(a)
                    # Retain completed session prefix in idle_prefixes if room (unless cancelled)
                    if a.spec.cancel_after_tokens is None:
                        idle_prefixes[a.spec.prefix_key] = (a.kv_cells_held, now_s)

                # If Dir2 borrowed KV and all borrowing requests drained, return capacity to experts!
                if policy.mode in ("dir2", "both", "oracle_zero_cost", "oracle_hw_cost") and kv_cap > policy.base_kv_cells:
                    need_now = total_kv_committed_active() + policy.kv_reserve_cells
                    if need_now <= policy.base_kv_cells:
                        # Shrink idle prefixes if needed to fit back into base_kv_cells
                        while total_kv_committed_active() + total_kv_idle() > policy.base_kv_cells and idle_prefixes:
                            oldest_k = min(idle_prefixes.items(), key=lambda kv: kv[1][1])[0]
                            idle_prefixes.pop(oldest_k)
                        dt_tr = do_resize(policy.base_kv_cells, "dir2_return")
                        integrate_time(now_s + dt_tr)
                        now_s += dt_tr

                # For Dir1 between independent sessions (next request is NOT a continuation):
                if (
                    policy.mode in ("dir1", "both", "oracle_zero_cost", "oracle_hw_cost")
                    and not active
                    and pending
                    and not pending[0].is_continuation
                    and kv_cap > policy.min_kv_cells
                ):
                    nxt_need = pending[0].prompt_tokens + pending[0].output_tokens + policy.kv_reserve_cells
                    if nxt_need < kv_cap:
                        idle_prefixes.clear()
                        tgt = _step_kv_cap(nxt_need, policy.min_kv_cells, suite.advertised_ctx)
                        dt_tr = do_resize(tgt, "dir1_session_shrink")
                        integrate_time(now_s + dt_tr)
                        now_s += dt_tr

    # Flush unrecovered tracking if simulation ended before full recovery
    if recovery_tracking is not None:
        recovery_samples.append(recovery_tracking)

    # Aggregate metrics
    ttfts_ms = [(a.t_first_tok - a.t_arrive) * 1000.0 for a in completed if a.t_first_tok >= 0]
    kv_admit_waits_ms = [(a.t_admit - a.t_slot_avail) * 1000.0 for a in completed]
    sched_waits_ms = [(a.t_slot_avail - a.t_arrive) * 1000.0 for a in completed]
    all_itl_ms = [g for a in completed for g in a.itl_gaps_ms]
    decode_times_s = [max(1e-6, a.t_done - a.t_first_tok) for a in completed if a.t_first_tok >= 0 and a.t_done > a.t_first_tok]
    decode_toks = [max(0, a.decode_done - 1) for a in completed if a.t_first_tok >= 0 and a.t_done > a.t_first_tok]

    wall_s = max(1e-6, now_s)
    e2e_committed_tps = total_committed_tokens / wall_s
    active_decode_tps = sum(decode_toks) / max(1e-6, sum(decode_times_s))

    return {
        "suite": suite.name,
        "split": suite.split,
        "category": suite.category,
        "policy": policy.name,
        "mode": policy.mode,
        "base_kv_cells": policy.base_kv_cells,
        "n_requests": len(completed),
        "committed_tokens": total_committed_tokens,
        "wall_s": round(wall_s, 3),
        "e2e_committed_tps": round(e2e_committed_tps, 4),
        "active_decode_tps": round(active_decode_tps, 4),
        "ttft_p50_ms": round(float(np.percentile(ttfts_ms, 50)) if ttfts_ms else 0.0, 1),
        "ttft_p95_ms": round(float(np.percentile(ttfts_ms, 95)) if ttfts_ms else 0.0, 1),
        "ttft_mean_ms": round(float(np.mean(ttfts_ms)) if ttfts_ms else 0.0, 1),
        "kv_admit_wait_p95_ms": round(float(np.percentile(kv_admit_waits_ms, 95)) if kv_admit_waits_ms else 0.0, 1),
        "kv_admit_wait_mean_ms": round(float(np.mean(kv_admit_waits_ms)) if kv_admit_waits_ms else 0.0, 1),
        "sched_wait_mean_ms": round(float(np.mean(sched_waits_ms)) if sched_waits_ms else 0.0, 1),
        "itl_p50_ms": round(float(np.percentile(all_itl_ms, 50)) if all_itl_ms else 0.0, 1),
        "itl_p95_ms": round(float(np.percentile(all_itl_ms, 95)) if all_itl_ms else 0.0, 1),
        "decode_hit_rate": round(total_decode_hits / max(1, total_decode_hits + total_decode_misses), 5),
        "decode_miss_mib_per_tok": round((total_decode_miss_bytes / MIB) / max(1, total_committed_tokens), 2),
        "prefill_dio_gib": round(total_prefill_dio_bytes / GIB, 2),
        "transition_s": round(total_transition_s, 3),
        "n_resizes": n_resizes,
        "evicted_on_resize": total_evicted_on_resize,
        "n_dir1_loans": n_dir1_loans,
        "n_dir2_loans": n_dir2_loans,
        "n_dir2_refused_guard": n_dir2_refused_guard,
        "n_idle_prefix_purges": n_idle_prefix_purges,
        "n_live_evictions": n_live_evictions,
        "peak_kv_used": peak_kv_used,
        "avg_kv_cap": round(kv_cap_time_weighted / wall_s, 1),
        "avg_moe_gib": round((moe_mib_time_weighted / wall_s) / 1024.0, 2),
        "loan_active_frac": round(loan_active_s / wall_s, 4),
        "locality_recovery": recovery_samples,
    }
