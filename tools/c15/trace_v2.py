"""Binary reader and validator for MOETRC02 (C15-A / C15-B shared MoE routing trace v2)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Dict, List, Tuple

import numpy as np


HDR_FMT = "<8s6IQfI"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 48 bytes

LAYER_FMT = "<10i5Q"
LAYER_SIZE = struct.calcsize(LAYER_FMT)  # 80 bytes

STAG_FMT = "<8s2I"
STAG_SIZE = struct.calcsize(STAG_FMT)  # 16 bytes

ROUT_FMT = "<8s2Q2qI9iQ"
ROUT_SIZE = struct.calcsize(ROUT_FMT)  # 88 bytes

STEP_FMT = "<8s3Q2qI5i"
STEP_SIZE = struct.calcsize(STEP_FMT)  # 72 bytes

CMIT_FMT = "<8s2Q2qI3i"
CMIT_SIZE = struct.calcsize(CMIT_FMT)  # 56 bytes

PHASE_NAMES = {
    -1: "unknown",
    0: "prefill",
    1: "decode",
    2: "verify",
    3: "mixed",
}


@dataclass(frozen=True)
class LayerInfo:
    virt_layer: int
    phys_layer: int
    pass_idx: int
    n_passes: int
    is_moe: bool
    dev_id: int
    cache_group_id: int
    cache_group_slots: int
    cache_group_n_zero: int
    expert_bytes: int
    cache_group_align: int
    cache_group_budget: int
    cache_group_host_bytes: int
    cache_group_weight_bytes: int


@dataclass(frozen=True)
class TraceHeader:
    version: int
    arch: str
    n_layer_virt: int
    n_layer_phys: int
    n_expert: int
    n_expert_used: int
    moe_cache_budget_bytes: int
    moe_cache_cpu_share: float
    n_groups: int
    layers: Tuple[LayerInfo, ...]


@dataclass(frozen=True)
class RouteRecord:
    eval_seq: int
    t_ns: int
    req_id: int
    session_id: int
    stage_id: int
    phase: int
    virt_layer: int
    phys_layer: int
    pass_idx: int
    n_expert_used: int
    n_tokens: int
    pos_min: int
    pos_max: int
    expert_bytes: int
    ids: np.ndarray  # int32 shape (n_tokens, n_expert_used)


@dataclass(frozen=True)
class StepRecord:
    eval_seq: int
    t_start_ns: int
    t_end_ns: int
    req_id: int
    session_id: int
    stage_id: int
    phase: int
    n_tokens: int
    n_outputs: int
    pos_min: int
    pos_max: int


@dataclass(frozen=True)
class CommitRecord:
    eval_seq: int
    t_ns: int
    req_id: int
    session_id: int
    stage_id: int
    n_draft: int
    n_accepted: int
    n_committed: int


@dataclass
class TraceV2:
    header: TraceHeader
    stages: Dict[int, str]
    routes: List[RouteRecord]
    steps: List[StepRecord]
    commits: List[CommitRecord]

    def stage_name(self, stage_id: int) -> str:
        return self.stages.get(stage_id, "")


def read_trace_v2(path: str | Path, skip_warmup: bool = True) -> TraceV2:
    """Read and validate a MOETRC02 binary trace file."""
    data = Path(path).read_bytes()
    n = len(data)
    pos = 0
    header: TraceHeader | None = None
    stages: Dict[int, str] = {0: ""}
    routes: List[RouteRecord] = []
    steps: List[StepRecord] = []
    commits: List[CommitRecord] = []

    while pos < n:
        if pos + 8 > n:
            raise ValueError(f"truncated record magic at offset {pos}/{n}")
        magic = data[pos : pos + 8]
        if magic == b"MT02HDR0":
            if header is not None:
                raise ValueError(f"duplicate MT02HDR0 header at offset {pos}")
            if pos + HDR_SIZE > n:
                raise ValueError("truncated MT02HDR0 header")
            (
                _m,
                version,
                arch_len,
                n_layer_virt,
                n_layer_phys,
                n_expert,
                n_expert_used,
                budget_bytes,
                cpu_share,
                n_groups,
            ) = struct.unpack_from(HDR_FMT, data, pos)
            pos += HDR_SIZE
            if version != 2:
                raise ValueError(f"unsupported MOETRC02 version: {version}")
            if pos + arch_len > n:
                raise ValueError("truncated arch name in MT02HDR0")
            arch = data[pos : pos + arch_len].decode("ascii", errors="replace")
            pos += arch_len
            layers: List[LayerInfo] = []
            for _ in range(n_layer_virt):
                if pos + LAYER_SIZE > n:
                    raise ValueError("truncated layer info table in MT02HDR0")
                (
                    virt_layer,
                    phys_layer,
                    pass_idx,
                    n_passes,
                    is_moe,
                    dev_id,
                    cg_id,
                    cg_slots,
                    cg_n_zero,
                    _pad0,
                    expert_bytes,
                    cg_align,
                    cg_budget,
                    cg_host,
                    cg_weight,
                ) = struct.unpack_from(LAYER_FMT, data, pos)
                pos += LAYER_SIZE
                layers.append(
                    LayerInfo(
                        virt_layer=virt_layer,
                        phys_layer=phys_layer,
                        pass_idx=pass_idx,
                        n_passes=n_passes,
                        is_moe=bool(is_moe),
                        dev_id=dev_id,
                        cache_group_id=cg_id,
                        cache_group_slots=cg_slots,
                        cache_group_n_zero=cg_n_zero,
                        expert_bytes=expert_bytes,
                        cache_group_align=cg_align,
                        cache_group_budget=cg_budget,
                        cache_group_host_bytes=cg_host,
                        cache_group_weight_bytes=cg_weight,
                    )
                )
            header = TraceHeader(
                version=version,
                arch=arch,
                n_layer_virt=n_layer_virt,
                n_layer_phys=n_layer_phys,
                n_expert=n_expert,
                n_expert_used=n_expert_used,
                moe_cache_budget_bytes=budget_bytes,
                moe_cache_cpu_share=cpu_share,
                n_groups=n_groups,
                layers=tuple(layers),
            )
        elif magic == b"MT02STAG":
            if pos + STAG_SIZE > n:
                raise ValueError("truncated MT02STAG record")
            _m, stage_id, name_len = struct.unpack_from(STAG_FMT, data, pos)
            pos += STAG_SIZE
            if pos + name_len > n:
                raise ValueError("truncated stage name in MT02STAG")
            name = data[pos : pos + name_len].decode("utf-8", errors="replace")
            pos += name_len
            stages[stage_id] = name
        elif magic == b"MT02ROUT":
            if pos + ROUT_SIZE > n:
                raise ValueError("truncated MT02ROUT record")
            (
                _m,
                eval_seq,
                t_ns,
                req_id,
                session_id,
                stage_id,
                phase,
                virt_layer,
                phys_layer,
                pass_idx,
                n_expert_used,
                n_tokens,
                pos_min,
                pos_max,
                _pad0,
                expert_bytes,
            ) = struct.unpack_from(ROUT_FMT, data, pos)
            pos += ROUT_SIZE
            if n_tokens < 0 or n_expert_used < 0:
                raise ValueError(f"invalid negative MT02ROUT shape ({n_tokens}, {n_expert_used})")
            count = n_tokens * n_expert_used
            byte_len = count * 4
            if pos + byte_len > n:
                raise ValueError("truncated MT02ROUT payload")
            ids = np.frombuffer(data, dtype="<i4", count=count, offset=pos).copy().reshape(n_tokens, n_expert_used)
            pos += byte_len
            if skip_warmup and req_id < 0:
                continue
            routes.append(
                RouteRecord(
                    eval_seq=eval_seq,
                    t_ns=t_ns,
                    req_id=req_id,
                    session_id=session_id,
                    stage_id=stage_id,
                    phase=phase,
                    virt_layer=virt_layer,
                    phys_layer=phys_layer,
                    pass_idx=pass_idx,
                    n_expert_used=n_expert_used,
                    n_tokens=n_tokens,
                    pos_min=pos_min,
                    pos_max=pos_max,
                    expert_bytes=expert_bytes,
                    ids=ids,
                )
            )
        elif magic == b"MT02STEP":
            if pos + STEP_SIZE > n:
                raise ValueError("truncated MT02STEP record")
            (
                _m,
                eval_seq,
                t_start_ns,
                t_end_ns,
                req_id,
                session_id,
                stage_id,
                phase,
                n_tokens,
                n_outputs,
                pos_min,
                pos_max,
            ) = struct.unpack_from(STEP_FMT, data, pos)
            pos += STEP_SIZE
            if skip_warmup and req_id < 0:
                continue
            steps.append(
                StepRecord(
                    eval_seq=eval_seq,
                    t_start_ns=t_start_ns,
                    t_end_ns=t_end_ns,
                    req_id=req_id,
                    session_id=session_id,
                    stage_id=stage_id,
                    phase=phase,
                    n_tokens=n_tokens,
                    n_outputs=n_outputs,
                    pos_min=pos_min,
                    pos_max=pos_max,
                )
            )
        elif magic == b"MT02CMIT":
            if pos + CMIT_SIZE > n:
                raise ValueError("truncated MT02CMIT record")
            (
                _m,
                eval_seq,
                t_ns,
                req_id,
                session_id,
                stage_id,
                n_draft,
                n_accepted,
                n_committed,
            ) = struct.unpack_from(CMIT_FMT, data, pos)
            pos += CMIT_SIZE
            if skip_warmup and req_id < 0:
                continue
            commits.append(
                CommitRecord(
                    eval_seq=eval_seq,
                    t_ns=t_ns,
                    req_id=req_id,
                    session_id=session_id,
                    stage_id=stage_id,
                    n_draft=n_draft,
                    n_accepted=n_accepted,
                    n_committed=n_committed,
                )
            )
        else:
            raise ValueError(f"unknown MOETRC02 record magic {magic!r} at offset {pos}")

    if header is None:
        raise ValueError(f"{path}: missing MT02HDR0 header")
    return TraceV2(header=header, stages=stages, routes=routes, steps=steps, commits=commits)


def verify_layer_map(trace: TraceV2) -> dict:
    """Verify virtual-to-physical layer mapping invariants across header and route records."""
    hdr = trace.header
    virt_to_info = {l.virt_layer: l for l in hdr.layers}
    if len(virt_to_info) != hdr.n_layer_virt:
        raise AssertionError("duplicate or missing virt_layer in MT02HDR0")

    # Verify pass numbering consistency in header
    phys_to_virts: Dict[int, List[int]] = {}
    for l in hdr.layers:
        phys_to_virts.setdefault(l.phys_layer, []).append(l.virt_layer)
    for phys, virts in phys_to_virts.items():
        for expected_pass, vl in enumerate(virts):
            li = virt_to_info[vl]
            if li.pass_idx != expected_pass or li.n_passes != len(virts):
                raise AssertionError(
                    f"layer map mismatch at virt={vl} phys={phys}: "
                    f"pass_idx={li.pass_idx} expected={expected_pass}, n_passes={li.n_passes} expected={len(virts)}"
                )
            if li.expert_bytes != virt_to_info[virts[0]].expert_bytes:
                raise AssertionError(
                    f"physical expert_bytes mismatch across passes for phys={phys}: "
                    f"virt={vl} has {li.expert_bytes} vs virt={virts[0]} has {virt_to_info[virts[0]].expert_bytes}"
                )

    # Verify every routing record matches header metadata, expert bounds, and uniqueness per (eval_seq, virt_layer)
    seen_virts = set()
    seen_pairs = set()
    dup_pairs = 0
    for r in trace.routes:
        key = (r.eval_seq, r.virt_layer)
        if key in seen_pairs:
            dup_pairs += 1
        seen_pairs.add(key)
        li = virt_to_info[r.virt_layer]
        if r.phys_layer != li.phys_layer or r.pass_idx != li.pass_idx:
            raise AssertionError(
                f"route record mismatch at eval={r.eval_seq} virt={r.virt_layer}: "
                f"got (phys={r.phys_layer}, pass={r.pass_idx}) expected ({li.phys_layer}, {li.pass_idx})"
            )
        if r.expert_bytes != li.expert_bytes:
            raise AssertionError(
                f"expert_bytes mismatch at virt={r.virt_layer}: {r.expert_bytes} vs {li.expert_bytes}"
            )
        if r.ids.size > 0:
            mn = int(r.ids.min())
            mx = int(r.ids.max())
            if mn < 0 or mx >= hdr.n_expert:
                raise AssertionError(f"expert id out of bounds [{mn}, {mx}] for n_expert={hdr.n_expert}")
        seen_virts.add(r.virt_layer)

    if dup_pairs > 0:
        raise AssertionError(f"found {dup_pairs} duplicate (eval_seq, virt_layer) records")
    looped_phys = sorted(p for p, vs in phys_to_virts.items() if len(vs) > 1)
    moe_phys = sorted(p for p, vs in phys_to_virts.items() if virt_to_info[vs[0]].is_moe)
    return {
        "arch": hdr.arch,
        "n_layer_virt": hdr.n_layer_virt,
        "n_layer_phys": hdr.n_layer_phys,
        "n_moe_phys": len(moe_phys),
        "n_looped_phys": len(looped_phys),
        "looped_phys_range": [looped_phys[0], looped_phys[-1]] if looped_phys else None,
        "max_passes": max((len(vs) for vs in phys_to_virts.values()), default=1),
        "n_expert": hdr.n_expert,
        "n_expert_used": hdr.n_expert_used,
        "n_routes": len(trace.routes),
        "n_steps": len(trace.steps),
        "n_commits": len(trace.commits),
        "seen_virt_layers": len(seen_virts),
        "verified": True,
    }
