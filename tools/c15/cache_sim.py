"""Exact multi-policy MoE residency simulator for C15-A, C15-B, and 2x2 factorial studies.

Mirrors bellows-llama/src/llama-moe-cache.cpp (ClassLRU, float32 CRF decay, pass-weighted
water-filling, max_batch=32 prefill read-only bypass, and exact shared physical expert
single-counting) and compares LRU, global frequency, stage-aware, pass-aware, static+bypass,
shuffled controls, and missing-label fallback policies at strictly equal per-die byte budgets.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import random
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from tools.c15.trace_v2 import LayerInfo, RouteRecord, TraceHeader, TraceV2

MAX_BATCH = 32  # llama_moe_cache::impl::max_batch


_F32 = struct.Struct("<f")


def f32(x: float) -> float:
    return _F32.unpack(_F32.pack(float(x)))[0]


def pad_align(x: int, align: int) -> int:
    if align <= 1:
        return x
    return (x + align - 1) // align * align


@dataclass(frozen=True)
class CacheGroupSpec:
    group_id: int
    dev_id: int
    phys_layers: Tuple[int, ...]
    layer_passes: Dict[int, int]
    n_expert: int
    n_expert_used: int
    expert_bytes: int
    n_slots: int
    n_zero: int
    alignment: int
    budget_bytes: int
    host_bytes: int
    weight_bytes: int


def build_exact_trace_groups(header: TraceHeader, use_pass_weight: bool = True) -> List[CacheGroupSpec]:
    """Reconstruct exact live llama_moe_cache groups directly from MT02HDR0."""
    by_gid: Dict[int, List[LayerInfo]] = defaultdict(list)
    seen_phys: Set[int] = set()
    for l in header.layers:
        if l.cache_group_id < 0 or l.phys_layer in seen_phys:
            continue
        seen_phys.add(l.phys_layer)
        by_gid[l.cache_group_id].append(l)
    if not by_gid:
        return []

    groups: List[CacheGroupSpec] = []
    for gid in sorted(by_gid):
        ls = sorted(by_gid[gid], key=lambda x: x.phys_layer)
        l0 = ls[0]
        passes = {l.phys_layer: (l.n_passes if use_pass_weight else 1) for l in ls}
        groups.append(
            CacheGroupSpec(
                group_id=gid,
                dev_id=l0.dev_id,
                phys_layers=tuple(l.phys_layer for l in ls),
                layer_passes=passes,
                n_expert=header.n_expert,
                n_expert_used=header.n_expert_used,
                expert_bytes=l0.expert_bytes,
                n_slots=l0.cache_group_slots,
                n_zero=l0.cache_group_n_zero,
                alignment=max(1, l0.cache_group_align),
                budget_bytes=l0.cache_group_budget,
                host_bytes=l0.cache_group_host_bytes,
                weight_bytes=l0.cache_group_weight_bytes,
            )
        )
    return groups


def build_budgeted_groups(
    header: TraceHeader,
    total_budget_bytes: int,
    pass_weighted: bool = True,
    cpu_share: float = 0.0,
    device_splits: Optional[Dict[int, float]] = None,
    alignment: int = 256,
) -> List[CacheGroupSpec]:
    """Build equal-budget cache groups via llama_moe_cache water-filling.

    Each physical MoE layer is deduplicated across loop passes (shared physical weights
    counted ONCE). Groups merge physical layers on the same device with equal expert_bytes.
    """
    phys_map: Dict[int, LayerInfo] = {}
    for l in header.layers:
        if l.is_moe and l.phys_layer not in phys_map:
            phys_map[l.phys_layer] = l

    if not phys_map:
        return []

    # Group by (dev_id, expert_bytes) matching llama_moe_cache layout grouping
    raw_groups: List[dict] = []
    by_key: Dict[Tuple[int, int], List[LayerInfo]] = defaultdict(list)
    for p in sorted(phys_map):
        li = phys_map[p]
        dev = li.dev_id if li.dev_id >= 0 else 0
        by_key[(dev, li.expert_bytes)].append(li)

    dev_host: Dict[int, int] = defaultdict(int)
    for (dev, eb), ls in sorted(by_key.items()):
        hb = sum(li.expert_bytes * header.n_expert for li in ls)
        wb = sum(li.expert_bytes * header.n_expert * (li.n_passes if pass_weighted else 1) for li in ls)
        dev_host[dev] += hb
        raw_groups.append(
            {
                "dev_id": dev,
                "layers": ls,
                "expert_bytes": eb,
                "host_bytes": hb,
                "weight_bytes": wb,
                "budget": 0,
            }
        )

    devs = sorted(dev_host.keys())
    if device_splits is None:
        splits = {d: float(dev_host[d]) for d in devs}
    else:
        splits = {d: float(device_splits.get(d, 1.0)) for d in devs}
    split_sum = sum(splits.values()) or 1.0

    n_zero_cpu = min(header.n_expert_used, 64) if f32(cpu_share) > 0.0 else 0

    def alloc_size(eb: int, n_slots: int, n_zero: int) -> int:
        return pad_align(eb * (n_slots + n_zero + 1), alignment)

    # Water-filling per device (mirrors llama-moe-cache.cpp assign_group_budgets)
    for d in devs:
        rem = float(total_budget_bytes) * splits[d] / split_sum
        active = [g for g in raw_groups if g["dev_id"] == d and g["weight_bytes"] > 0]
        max_b = []
        for g in active:
            cap = len(g["layers"]) * header.n_expert
            max_b.append(alloc_size(g["expert_bytes"], cap, 0))
        while active and rem > 0.0:
            w_sum = sum(float(g["weight_bytes"]) for g in active)
            if w_sum <= 0.0:
                break
            any_capped = False
            next_a = []
            next_m = []
            for g, mb in zip(active, max_b):
                share = rem * (float(g["weight_bytes"]) / w_sum)
                if share >= float(mb):
                    g["budget"] = mb
                    rem -= float(mb)
                    any_capped = True
                else:
                    next_a.append(g)
                    next_m.append(mb)
            if not any_capped:
                for g in next_a:
                    g["budget"] = int(rem * (float(g["weight_bytes"]) / w_sum))
                break
            active, max_b = next_a, next_m

    out: List[CacheGroupSpec] = []
    for gid, g in enumerate(raw_groups):
        ls = g["layers"]
        eb = g["expert_bytes"]
        cap = len(ls) * header.n_expert
        if n_zero_cpu > 0 and alloc_size(eb, cap, 0) <= g["budget"]:
            n_zero = 0
            n_slots = cap
        else:
            n_zero = n_zero_cpu
            lo, hi = 0, cap
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if alloc_size(eb, mid, n_zero) <= g["budget"]:
                    lo = mid
                else:
                    hi = mid - 1
            n_slots = lo if lo >= header.n_expert_used else 0
        passes = {li.phys_layer: (li.n_passes if pass_weighted else 1) for li in ls}
        out.append(
            CacheGroupSpec(
                group_id=gid,
                dev_id=g["dev_id"],
                phys_layers=tuple(li.phys_layer for li in ls),
                layer_passes=passes,
                n_expert=header.n_expert,
                n_expert_used=header.n_expert_used,
                expert_bytes=eb,
                n_slots=n_slots,
                n_zero=n_zero,
                alignment=alignment,
                budget_bytes=g["budget"],
                host_bytes=g["host_bytes"],
                weight_bytes=g["weight_bytes"],
            )
        )
    return out


class ExactClassLRUGroup:
    """Exact replica of llama_moe_cache::moe_cache_lru with O(1) slot protection list."""

    N_CLASS = 8
    PROT_CLASS = 8  # separate list for eviction-shielded slots so victim() stays O(1)
    N_LISTS = 9
    CRF_HALF_LIFE = 128.0

    def __init__(self, spec: CacheGroupSpec, use_pass_weight: bool = True, exact_f32: bool = False) -> None:
        self.spec = spec
        self.n_expert = spec.n_expert
        self.n_slots = spec.n_slots
        self.n_zero = spec.n_zero
        self.expert_bytes = spec.expert_bytes
        self.use_pass_weight = use_pass_weight
        self.exact_f32 = exact_f32
        self.layer_passes = {
            il: (max(1, spec.layer_passes[il]) if use_pass_weight else 1)
            for il in spec.phys_layers
        }

        self.slot_map: Dict[int, List[int]] = {
            il: [self.n_slots] * self.n_expert for il in spec.phys_layers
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
        self.clock: Dict[int, int] = {il: 0 for il in spec.phys_layers}
        self.cpu_acc: Dict[int, int] = {il: 0 for il in spec.phys_layers}

        self.seen_gen = 0
        self.seen_arr: List[int] = [0] * self.n_expert
        self.seen_ever: Set[int] = set()  # keys ever loaded into VRAM (for duplicate transfer tracking)
        self.protected_keys: Set[int] = set()  # encoded keys il*n_expert + e shielded from eviction
        self.protected_by_layer: Dict[int, Set[int]] = {il: set() for il in spec.phys_layers}

    def make_key(self, il: int, e: int) -> int:
        return il * self.n_expert + e

    def is_resident(self, il: int, e: int) -> bool:
        return self.n_slots > 0 and self.slot_map[il][e] < self.n_slots

    def _move(self, s: int, c: int) -> None:
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        if self.prev[s] >= 0:
            self.next[self.prev[s]] = self.next[s]
        else:
            self.head[frm] = self.next[s]
        if self.next[s] >= 0:
            self.prev[self.next[s]] = self.prev[s]
        else:
            self.tail[frm] = self.prev[s]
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
        if self.exact_f32:
            return min(self.N_CLASS - 1, int(f32(math.log2(val))))
        c = int(math.log2(val))
        return 7 if c >= 7 else c

    def _target_list(self, key: int) -> int:
        if key in self.protected_keys:
            return self.PROT_CLASS
        return self._class_of(key)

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

    def _norm_age_of(self, key: int) -> float:
        il = key // self.n_expert
        return float(self.clock[il] - self.last_use.get(key, -1)) / float(self.layer_passes[il])

    def _reconcile_protection(self, new_prot: Set[int]) -> None:
        old_prot = self.protected_keys
        self.protected_keys = new_prot

        # Demote resident slots leaving protection via age-ordered linear merge into each class list
        # so ClassLRU's head-is-oldest-age invariant holds across existing and demoted slots.
        by_class: List[List[Tuple[float, int, int]]] = [[] for _ in range(self.N_CLASS)]
        for k in old_prot - new_prot:
            il = k // self.n_expert
            e = k % self.n_expert
            self.protected_by_layer[il].discard(k)
            s = self.slot_map[il][e]
            if 0 <= s < self.n_slots:
                c = self._class_of(k)
                by_class[c].append((-self._norm_age_of(k), k, s))

        for c in range(self.N_CLASS):
            dlist = by_class[c]
            if not dlist:
                continue
            dlist.sort()  # (-age asc => oldest first, key asc)
            for _, _, s in dlist:
                self._unlink(s)
                self.list_of[s] = c
            cur = self.head[c]
            for neg_age, _, s in dlist:
                age_s = -neg_age
                while cur >= 0 and (self.key_of[cur] < 0 or self._norm_age_of(self.key_of[cur]) >= age_s):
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

        # Promote already-resident slots entering protection in oldest-first order for LRU-consistent fallback
        promote: List[Tuple[float, int, int]] = []
        for k in new_prot - old_prot:
            il = k // self.n_expert
            e = k % self.n_expert
            self.protected_by_layer[il].add(k)
            s = self.slot_map[il][e]
            if 0 <= s < self.n_slots and self.list_of[s] != self.PROT_CLASS:
                promote.append((-self._norm_age_of(k), k, s))
        promote.sort()
        for _, _, s in promote:
            self._move(s, self.PROT_CLASS)

    def apply_layer_protected_eager(self, il: int, experts: Sequence[int]) -> Tuple[int, int, int, int]:
        """O(|experts|) eager protected swap for ONE physical layer il (used by pass_swap_eager)."""
        if il not in self.slot_map:
            return 0, 0, 0, 0
        old_layer = self.protected_by_layer[il]
        new_layer_list: List[Tuple[int, int]] = []
        new_layer_set: Set[int] = set()
        for e in experts:
            k = self.make_key(il, e)
            if k in new_layer_set:
                continue
            new_layer_set.add(k)
            new_layer_list.append((e, k))

        # Demote removed keys of this layer only
        for k in old_layer - new_layer_set:
            self.protected_keys.discard(k)
            e = k % self.n_expert
            s = self.slot_map[il][e]
            if s < self.n_slots:
                self._move(s, self._class_of(k))
        # Promote newly protected resident keys of this layer only
        for k in new_layer_set - old_layer:
            self.protected_keys.add(k)
            e = k % self.n_expert
            s = self.slot_map[il][e]
            if s < self.n_slots:
                self._move(s, self.PROT_CLASS)
        self.protected_by_layer[il] = new_layer_set

        cold_fills = 0
        evict_fills = 0
        evictions = 0
        dup_loads = 0
        slots = self.slot_map[il]
        for e, k in new_layer_list:
            if slots[e] < self.n_slots:
                continue
            s = self._pick_victim(il, set(), self.protected_keys)
            old_k = self.key_of[s]
            if old_k >= 0:
                self.slot_map[old_k // self.n_expert][old_k % self.n_expert] = self.n_slots
                evict_fills += 1
                evictions += 1
            else:
                self.n_filled += 1
                cold_fills += 1
            if k in self.seen_ever:
                dup_loads += 1
            else:
                self.seen_ever.add(k)
            self.key_of[s] = k
            slots[e] = s
            if k not in self.last_use:
                self.crf[k] = 1.0
                self.last_use[k] = self.clock[il]
            self._move(s, self.PROT_CLASS)
        return cold_fills, evict_fills, evictions, dup_loads

    def _decayed_crf(self, il: int, key: int) -> float:
        crf = self.crf.get(key, 0.0)
        if crf == 0.0:
            return 0.0
        pw = float(self.layer_passes[il])
        if self.exact_f32:
            age = f32(f32(float(self.clock[il] - self.last_use[key])) / f32(pw))
            x = f32(f32(-age) / f32(self.CRF_HALF_LIFE))
            return f32(crf * f32(2.0 ** x))
        age = (self.clock[il] - self.last_use[key]) / pw
        return crf * (2.0 ** (-age / 128.0))

    def _use(self, il: int, key: int) -> None:
        val = self._decayed_crf(il, key) + 1.0
        self.crf[key] = f32(val) if self.exact_f32 else val
        self.last_use[key] = self.clock[il]

    def _pick_victim(self, il: int, selected_set: Set[int], avoid_keys: Set[int]) -> int:
        """Select O(1) ClassLRU victim from unprotected lists 0..7, falling back to PROT_CLASS only if needed."""
        res = -1
        res_score = -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0:
                k = self.key_of[s]
                if k < 0:
                    return s
                kl = k // self.n_expert
                ke = k % self.n_expert
                if kl == il and ke in selected_set:
                    s = self.next[s]
                    continue
                break
            if s < 0:
                continue
            k = self.key_of[s]
            if k < 0:
                return s
            kl = k // self.n_expert
            pw = float(self.layer_passes[kl])
            age = float(self.clock[kl] - self.last_use[k]) / pw
            score = math.ldexp(age, -c) / pw
            if score > res_score:
                res = s
                res_score = score
        if res >= 0:
            return res
        # Fallback: evict LRU slot from PROT_CLASS not in selected_set
        s = self.head[self.PROT_CLASS]
        while s >= 0:
            k = self.key_of[s]
            if k < 0:
                return s
            kl = k // self.n_expert
            ke = k % self.n_expert
            if not (kl == il and ke in selected_set):
                return s
            s = self.next[s]
        raise RuntimeError(f"no MoE cache victim in group {self.spec.group_id}")

    def set_protected_lazy(self, keys: Iterable[Tuple[int, int]]) -> None:
        """Update eviction-shielded keys without speculative prefetch (0 transition bytes)."""
        encoded = set()
        for il, e in keys:
            if il in self.slot_map and len(encoded) < self.n_slots:
                encoded.add(self.make_key(il, e))
        self._reconcile_protection(encoded)

    def apply_protected_eager(self, keys: Sequence[Tuple[int, int]]) -> Tuple[int, int, int, int]:
        """Eagerly ensure keys are resident, charging transition fills, evictions, and duplicate loads.

        Returns (cold_fills, evict_fills, evictions, duplicate_loads).
        """
        target_list: List[Tuple[int, int, int]] = []
        target_set: Set[int] = set()
        for il, e in keys:
            if il not in self.slot_map:
                continue
            k = self.make_key(il, e)
            if k in target_set:
                continue
            if len(target_list) >= self.n_slots:
                break
            target_set.add(k)
            target_list.append((il, e, k))

        self._reconcile_protection(target_set)
        cold_fills = 0
        evict_fills = 0
        evictions = 0
        dup_loads = 0

        for il, e, k in target_list:
            if self.slot_map[il][e] < self.n_slots:
                continue  # already resident -> 0 transfer bytes
            s = self._pick_victim(il, set(), target_set)
            old_k = self.key_of[s]
            if old_k >= 0:
                self.slot_map[old_k // self.n_expert][old_k % self.n_expert] = self.n_slots
                evict_fills += 1
                evictions += 1
            else:
                self.n_filled += 1
                cold_fills += 1
            if k in self.seen_ever:
                dup_loads += 1
            else:
                self.seen_ever.add(k)
            self.key_of[s] = k
            self.slot_map[il][e] = s
            if k not in self.last_use:
                self.crf[k] = 1.0
                self.last_use[k] = self.clock[il]
            self._move(s, self._target_list(k))
        return cold_fills, evict_fills, evictions, dup_loads

    def access_large_batch(self, il: int, uniq: Sequence[int]) -> Tuple[int, int]:
        """Large batch (n_tokens > MAX_BATCH): read-only cache copy, uncached experts transferred."""
        if self.n_slots == 0:
            return 0, len(uniq)
        slots = self.slot_map[il]
        hits = sum(1 for e in uniq if slots[e] < self.n_slots)
        return hits, len(uniq) - hits

    def access_static_bypass(self, il: int, uniq: Sequence[int]) -> Tuple[int, int]:
        """Static hot set with bypass on misses: zero evictions, zero admissions."""
        if self.n_slots == 0:
            return 0, len(uniq)
        slots = self.slot_map[il]
        hits = sum(1 for e in uniq if slots[e] < self.n_slots)
        return hits, len(uniq) - hits

    def plan(
        self,
        il: int,
        ids_2d: np.ndarray,
        share_q: int = 0,
    ) -> Tuple[int, int, int, int, int, int]:
        """Execute one exact ClassLRU lookup+update on physical layer il.

        Returns (hits, cold_fills, evict_fills, cpu_misses, evictions, dup_loads).
        """
        n_tokens, n_used = ids_2d.shape
        flat = ids_2d.ravel().tolist()
        seen_local: Set[int] = set()
        uniq: List[int] = []
        for e in flat:
            if e not in seen_local:
                seen_local.add(e)
                uniq.append(e)

        if self.n_slots == 0 or len(uniq) > self.n_slots:
            return 0, 0, 0, len(uniq), 0, 0

        slots = self.slot_map[il]
        hits = 0
        misses: List[int] = []
        for e in uniq:
            k = self.make_key(il, e)
            self._use(il, k)
            if slots[e] < self.n_slots:
                self._move(slots[e], self._target_list(k))
                hits += 1
            else:
                misses.append(e)

        cpu_done = 0
        eff_share_q = share_q if (self.n_zero > 0 and self.n_filled == self.n_slots) else 0
        if eff_share_q > 0 and misses:
            acc = len(misses) * eff_share_q + self.cpu_acc[il]
            self.cpu_acc[il] = acc & 0xFFFF
            n_c = min(acc >> 16, len(misses))
            if n_c > 0:
                misses.sort(key=lambda e: (self.crf[self.make_key(il, e)], e))
                token_zero = [0] * n_tokens
                n_keep = n_c
                i = 0
                while i < n_keep:
                    e = misses[i]
                    toks = [it for it in range(n_tokens) if e in ids_2d[it]]
                    used_mask = 0
                    for it in toks:
                        used_mask |= token_zero[it]
                    z = ((~used_mask) & (used_mask + 1)).bit_length() - 1
                    if z >= self.n_zero:
                        n_keep -= 1
                        misses[i], misses[n_keep] = misses[n_keep], misses[i]
                        continue
                    for it in toks:
                        token_zero[it] |= 1 << z
                    slots[e] = self.n_slots + z
                    cpu_done += 1
                    i += 1
                del misses[:n_keep]

        cold_fills = 0
        evict_fills = 0
        evictions = 0
        dup_loads = 0
        misses.sort()
        for e in misses:
            s = self._pick_victim(il, seen_local, self.protected_keys)
            old_k = self.key_of[s]
            if old_k >= 0:
                self.slot_map[old_k // self.n_expert][old_k % self.n_expert] = self.n_slots
                evict_fills += 1
                evictions += 1
            else:
                self.n_filled += 1
                cold_fills += 1
            k = self.make_key(il, e)
            if k in self.seen_ever:
                dup_loads += 1
            else:
                self.seen_ever.add(k)
            self.key_of[s] = k
            slots[e] = s
            self._move(s, self._target_list(k))

        self.clock[il] += n_tokens
        return hits, cold_fills, evict_fills, cpu_done, evictions, dup_loads


# ---------------------------------------------------------------------------
# Frequency fitting strictly on training routes (zero leakage into held-out)
# ---------------------------------------------------------------------------

def count_ubatch_freqs(
    routes: Sequence[RouteRecord],
    stage_override: Optional[Dict[int, str]] = None,
    stage_names: Optional[Dict[int, str]] = None,
    pass_shuffle_seed: Optional[int] = None,
    n_passes_by_phys: Optional[Dict[int, int]] = None,
    phase_filter: Optional[Set[int]] = None,
) -> dict:
    """Count distinct-per-ubatch expert appearances globally, per stage, per pass, and per (stage, pass)."""
    rng = random.Random(pass_shuffle_seed) if pass_shuffle_seed is not None else None

    glob_cnt: Dict[Tuple[int, int], float] = defaultdict(float)
    stage_cnt: Dict[str, Dict[Tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
    pass_cnt: Dict[int, Dict[int, Dict[int, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    stage_pass_cnt: Dict[str, Dict[int, Dict[int, Dict[int, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    )

    for r in routes:
        if phase_filter is not None and r.phase not in phase_filter:
            continue
        uniq = np.unique(r.ids).tolist()
        if stage_override is not None:
            st = stage_override.get(r.req_id, "")
        elif stage_names is not None:
            st = stage_names.get(r.stage_id, "")
        else:
            st = ""
        p = r.pass_idx
        if rng is not None and n_passes_by_phys is not None:
            np_phys = n_passes_by_phys.get(r.phys_layer, 1)
            if np_phys > 1:
                p = rng.randrange(np_phys)

        phys = r.phys_layer
        for e in uniq:
            glob_cnt[(phys, e)] += 1.0
            if st:
                stage_cnt[st][(phys, e)] += 1.0
            pass_cnt[phys][p][e] += 1.0
            if st:
                stage_pass_cnt[st][phys][p][e] += 1.0

    return {
        "global": glob_cnt,
        "stage": stage_cnt,
        "pass": pass_cnt,
        "stage_pass": stage_pass_cnt,
    }


def rank_group_pooled(
    group: CacheGroupSpec,
    counts: Dict[Tuple[int, int], float],
    fallback_counts: Optional[Dict[Tuple[int, int], float]] = None,
) -> List[Tuple[int, int]]:
    """Rank all physical (phys, e) in a group by pooled frequency (desc)."""
    scored: List[Tuple[float, float, int, int]] = []
    for phys in group.phys_layers:
        for e in range(group.n_expert):
            c = counts.get((phys, e), 0.0)
            fb = fallback_counts.get((phys, e), 0.0) if fallback_counts else 0.0
            scored.append((c, fb, -phys, -e))
    scored.sort(reverse=True)
    return [(-p, -e) for _, _, p, e in scored]


def rank_group_pass_rr(
    group: CacheGroupSpec,
    pass_counts: Dict[int, Dict[int, Dict[int, float]]],
    fallback_pass_counts: Optional[Dict[int, Dict[int, Dict[int, float]]]] = None,
) -> List[Tuple[int, int]]:
    """Pass-stratified round-robin ranking across passes, deduplicating shared physical weights.

    Allocates rank order so every pass of every looped layer gets balanced protection,
    counting each shared physical (phys, e) weight ONCE. Across multiple layers in a group,
    normalized pass share * layer_passes orders priority cleanly.
    """
    # Compute per-pass normalized probability q(phys, p, e) and per-pass ranks
    pass_lists: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
    pass_totals: Dict[Tuple[int, int], float] = {}
    for phys in group.phys_layers:
        np_l = max(1, group.layer_passes.get(phys, 1))
        for p in range(np_l):
            d = pass_counts.get(phys, {}).get(p, {})
            tot = sum(d.values())
            if tot <= 0.0 and fallback_pass_counts is not None:
                d = fallback_pass_counts.get(phys, {}).get(p, {})
                tot = sum(d.values())
            pass_totals[(phys, p)] = tot
            items = [(d.get(e, 0.0) / tot if tot > 0 else 0.0, e) for e in range(group.n_expert)]
            items.sort(key=lambda x: (-x[0], x[1]))
            pass_lists[(phys, p)] = items

    # Interleave rank k=0, 1, ..., n_expert-1 across (phys, p) weighted by per-pass mass
    # At each rank k, sort candidate (phys, p) by (q_rank_k * n_passes_of_phys, q_rank_k)
    chosen: List[Tuple[int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    for rank_k in range(group.n_expert):
        tier: List[Tuple[float, int, int, int]] = []
        for (phys, p), items in pass_lists.items():
            q, e = items[rank_k]
            # Scale by number of passes so looped layers compete fairly against single-pass layers
            score = q * float(max(1, group.layer_passes.get(phys, 1)))
            tier.append((score, -p, -phys, e))
        tier.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        for _, _, neg_phys, e in tier:
            key = (-neg_phys, e)
            if key not in seen:
                seen.add(key)
                chosen.append(key)
    return chosen


def rank_group_pass_max(
    group: CacheGroupSpec,
    pass_counts: Dict[int, Dict[int, Dict[int, float]]],
    fallback_pass_counts: Optional[Dict[int, Dict[int, Dict[int, float]]]] = None,
) -> List[Tuple[int, int]]:
    """Score each physical (phys, e) by passes * max_p q(phys, p, e) (shared physical weight counted ONCE)."""
    scored: List[Tuple[float, float, int, int]] = []
    for phys in group.phys_layers:
        np_l = max(1, group.layer_passes.get(phys, 1))
        qs = []
        for p in range(np_l):
            d = pass_counts.get(phys, {}).get(p, {})
            tot = sum(d.values())
            if tot <= 0.0 and fallback_pass_counts is not None:
                d = fallback_pass_counts.get(phys, {}).get(p, {})
                tot = sum(d.values())
            qs.append((d, tot))
        for e in range(group.n_expert):
            p_vals = [d.get(e, 0.0) / tot if tot > 0 else 0.0 for d, tot in qs]
            max_q = max(p_vals) if p_vals else 0.0
            sum_q = sum(p_vals)
            # Preserves experts essential in at least one pass without losing ties on multi-pass experts
            scored.append((max_q * np_l, sum_q, -phys, -e))
    scored.sort(reverse=True)
    return [(-p, -e) for _, _, p, e in scored]


def rank_layer_single_pass(
    phys: int,
    p: int,
    n_expert: int,
    pass_counts: Dict[int, Dict[int, Dict[int, float]]],
) -> List[Tuple[int, int]]:
    """Rank experts for ONE specific (phys, pass) (used by active pass-swapping policy)."""
    d = pass_counts.get(phys, {}).get(p, {})
    items = [(d.get(e, 0.0), -e) for e in range(n_expert)]
    items.sort(reverse=True)
    return [(phys, -e) for _, e in items]


# ---------------------------------------------------------------------------
# Replay runner & detailed metrics
# ---------------------------------------------------------------------------

@dataclass
class ReplayMetrics:
    policy: str
    total_budget_bytes: int
    total_slots: int
    committed_tokens: int
    decode_verify_tokens: int
    prefill_tokens: int
    hits_small: int
    misses_small: int
    hit_rate_small: float
    cold_fill_bytes: int
    demand_evict_fill_bytes: int
    bypass_miss_bytes: int
    transition_bytes: int
    prefill_miss_bytes: int
    prefill_hit_experts: int
    prefill_miss_experts: int
    duplicate_transfer_bytes: int
    evictions: int
    decode_miss_bytes_per_committed_tok: float
    total_miss_bytes_per_committed_tok: float
    tail_stalls_mib_by_stage: Dict[str, Dict[str, float]]
    overall_step_miss_mib: Dict[str, float]
    stage_transitions: int


def _quantiles(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def replay_policy(
    policy_name: str,
    groups: Sequence[CacheGroupSpec],
    eval_routes: Sequence[RouteRecord],
    committed_tokens: int,
    stage_names: Dict[int, str],
    mode: str = "lru",
    # mode in {"lru", "static_bypass", "prot_lru_lazy", "prot_lru_eager", "stage_static_bypass", "pass_swap_eager"}
    use_pass_weight: bool = True,
    cpu_share: float = 0.0,
    rho: float = 0.5,
    # Pre-ranked keys per group: global_rank[gid], stage_rank[stage][gid], pass_rank[(phys, p)]
    global_rank: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    stage_rank: Optional[Dict[str, Dict[int, List[Tuple[int, int]]]]] = None,
    pass_rank: Optional[Dict[Tuple[int, int], List[Tuple[int, int]]]] = None,
    stage_override: Optional[Dict[int, str]] = None,
    cold_preload: bool = False,
    exact_f32: bool = False,
) -> ReplayMetrics:
    """Replay routing trace under a specific residency policy with complete transfer accounting."""
    share_q = int(math.floor(f32(f32(cpu_share) * 65536.0) + 0.5))
    sim_groups = [ExactClassLRUGroup(g, use_pass_weight=use_pass_weight, exact_f32=exact_f32) for g in groups]
    phys_to_gid: Dict[int, int] = {}
    for g in groups:
        for p in g.phys_layers:
            phys_to_gid[p] = g.group_id

    hits_small = 0
    misses_small = 0
    cold_fill_bytes = 0
    demand_evict_fill_bytes = 0
    bypass_miss_bytes = 0
    transition_bytes = 0
    prefill_miss_bytes = 0
    prefill_hit_experts = 0
    prefill_miss_experts = 0
    duplicate_transfer_bytes = 0
    evictions = 0
    decode_verify_tokens = 0
    prefill_tokens = 0
    stage_transitions = 0

    def prot_count(g: CacheGroupSpec) -> int:
        if mode in ("static_bypass", "stage_static_bypass"):
            return g.n_slots
        return max(0, min(g.n_slots, int(round(rho * g.n_slots))))

    # Optional initial preload (always charged to cold_fill_bytes so cold cost is never hidden!)
    if cold_preload and global_rank is not None:
        for sg in sim_groups:
            k = prot_count(sg.spec)
            if k <= 0:
                continue
            cf, ef, ev, dl = sg.apply_protected_eager(global_rank[sg.spec.group_id][:k])
            cold_fill_bytes += cf * sg.expert_bytes
            demand_evict_fill_bytes += ef * sg.expert_bytes
            evictions += ev
            duplicate_transfer_bytes += dl * sg.expert_bytes
    elif mode == "prot_lru_lazy" and stage_rank is None and global_rank is not None:
        for sg in sim_groups:
            k = prot_count(sg.spec)
            if k > 0:
                sg.set_protected_lazy(global_rank[sg.spec.group_id][:k])

    # Group routes by eval_seq in exact chronological order so per-step tail stalls are exact
    steps_order: List[int] = []
    routes_by_step: Dict[int, List[RouteRecord]] = defaultdict(list)
    for r in eval_routes:
        if r.eval_seq not in routes_by_step:
            steps_order.append(r.eval_seq)
        routes_by_step[r.eval_seq].append(r)

    cur_stage: Optional[str] = None
    last_pass_of_phys: Dict[int, int] = {}
    step_miss_mib_all: List[float] = []
    step_miss_mib_by_stage: Dict[str, List[float]] = defaultdict(list)
    pending_transition_bytes = 0

    for seq in steps_order:
        step_routes = routes_by_step[seq]
        r0 = step_routes[0]
        if stage_override is not None:
            st = stage_override.get(r0.req_id, "")
        else:
            st = stage_names.get(r0.stage_id, "")
        st_label = st if st else "<missing>"
        is_small = r0.n_tokens <= MAX_BATCH
        if is_small:
            decode_verify_tokens += r0.n_tokens
        else:
            prefill_tokens += r0.n_tokens

        step_bytes = 0
        step_trans_bytes = 0

        # Handle stage change at request/step arrival (known stage metadata only!)
        if stage_rank is not None and st != cur_stage:
            if cur_stage is not None:
                stage_transitions += 1
            cur_stage = st
            chosen_map = stage_rank.get(st) if (st and st in stage_rank) else global_rank
            if chosen_map is not None:
                for sg in sim_groups:
                    k = prot_count(sg.spec)
                    keys = chosen_map[sg.spec.group_id][:k]
                    if mode in ("prot_lru_eager", "stage_static_bypass"):
                        cf, ef, ev, dl = sg.apply_protected_eager(keys)
                        cold_fill_bytes += cf * sg.expert_bytes
                        # Eager swap after initial fill is charged to transition_bytes
                        transition_bytes += ef * sg.expert_bytes
                        evictions += ev
                        duplicate_transfer_bytes += dl * sg.expert_bytes
                        step_trans_bytes += (cf + ef) * sg.expert_bytes
                    elif mode == "prot_lru_lazy":
                        sg.set_protected_lazy(keys)

        if is_small:
            step_bytes += step_trans_bytes + pending_transition_bytes
            pending_transition_bytes = 0
        else:
            pending_transition_bytes += step_trans_bytes

        for r in step_routes:
            gid = phys_to_gid.get(r.phys_layer, -1)
            if gid < 0:
                continue
            sg = sim_groups[gid]
            eb = sg.expert_bytes

            # Active pass-swapping policy (C15-B transition cost & duplicate transfer measurement)
            if mode == "pass_swap_eager" and pass_rank is not None and r.n_tokens <= MAX_BATCH:
                prev_p = last_pass_of_phys.get(r.phys_layer)
                if prev_p != r.pass_idx and (r.phys_layer, r.pass_idx) in pass_rank:
                    last_pass_of_phys[r.phys_layer] = r.pass_idx
                    n_layers_in_g = max(1, len(sg.spec.phys_layers))
                    per_layer_k = max(1, int(round(rho * sg.n_slots / n_layers_in_g)))
                    layer_exps = [e for _, e in pass_rank[(r.phys_layer, r.pass_idx)][:per_layer_k]]
                    cf, ef, ev, dl = sg.apply_layer_protected_eager(r.phys_layer, layer_exps)
                    cold_fill_bytes += cf * eb
                    transition_bytes += ef * eb
                    evictions += ev
                    duplicate_transfer_bytes += dl * eb
                    step_bytes += (cf + ef) * eb

            if r.n_tokens > MAX_BATCH or min(r.n_tokens * r.n_expert_used, sg.n_expert) > sg.n_slots:
                uniq = np.unique(r.ids).tolist()
                h, m = sg.access_large_batch(r.phys_layer, uniq)
                prefill_hit_experts += h
                prefill_miss_experts += m
                prefill_miss_bytes += m * eb
                continue

            if mode in ("static_bypass", "stage_static_bypass"):
                uniq = np.unique(r.ids).tolist()
                h, m = sg.access_static_bypass(r.phys_layer, uniq)
                hits_small += h
                misses_small += m
                bypass_miss_bytes += m * eb
                step_bytes += m * eb
                continue

            h, cf, ef, cpu_m, ev, dl = sg.plan(r.phys_layer, r.ids, share_q=share_q)
            hits_small += h
            misses_small += cf + ef + cpu_m
            cold_fill_bytes += cf * eb
            demand_evict_fill_bytes += ef * eb
            bypass_miss_bytes += cpu_m * eb
            evictions += ev
            duplicate_transfer_bytes += dl * eb
            step_bytes += (cf + ef + cpu_m) * eb

        if is_small:
            mib = step_bytes / (1024.0 * 1024.0)
            step_miss_mib_all.append(mib)
            step_miss_mib_by_stage[st_label].append(mib)

    denom_tok = max(1, committed_tokens)
    decode_miss_bytes = cold_fill_bytes + demand_evict_fill_bytes + bypass_miss_bytes + transition_bytes
    total_miss_bytes = decode_miss_bytes + prefill_miss_bytes
    tot_small = hits_small + misses_small
    hit_rate = (hits_small / tot_small) if tot_small > 0 else 0.0

    return ReplayMetrics(
        policy=policy_name,
        total_budget_bytes=sum(g.budget_bytes for g in groups),
        total_slots=sum(g.n_slots for g in groups),
        committed_tokens=committed_tokens,
        decode_verify_tokens=decode_verify_tokens,
        prefill_tokens=prefill_tokens,
        hits_small=hits_small,
        misses_small=misses_small,
        hit_rate_small=hit_rate,
        cold_fill_bytes=cold_fill_bytes,
        demand_evict_fill_bytes=demand_evict_fill_bytes,
        bypass_miss_bytes=bypass_miss_bytes,
        transition_bytes=transition_bytes,
        prefill_miss_bytes=prefill_miss_bytes,
        prefill_hit_experts=prefill_hit_experts,
        prefill_miss_experts=prefill_miss_experts,
        duplicate_transfer_bytes=duplicate_transfer_bytes,
        evictions=evictions,
        decode_miss_bytes_per_committed_tok=decode_miss_bytes / denom_tok,
        total_miss_bytes_per_committed_tok=total_miss_bytes / denom_tok,
        tail_stalls_mib_by_stage={k: _quantiles(v) for k, v in sorted(step_miss_mib_by_stage.items())},
        overall_step_miss_mib=_quantiles(step_miss_mib_all),
        stage_transitions=stage_transitions,
    )
