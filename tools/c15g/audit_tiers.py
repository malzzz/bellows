"""C15-G Step 1: Exact GGUF physical weight range inventory and multi-tier memory audit.

Parses all 19 GGUF v3 shards of GLM-5.4-LoopAware-IQ2 and mtp-GLM-5.4-Q3_K_S.gguf
without reading tensor payloads, cross-checks against live llama-server logs,
deduplicates looped virtual layers (blk.26..53), and computes exact tier budgets
and OS headroom on MacPro7,1 (176 GiB DDR4 + 4x 32 GiB HBM2).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any, Dict, List, Tuple

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

# GGML type block sizes and byte sizes per block (subset + fallback)
GGML_TYPE_INFO: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

GGUF_VAL_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_val(f, vtype: int) -> None:
    if vtype in GGUF_VAL_SIZES:
        f.seek(GGUF_VAL_SIZES[vtype], os.SEEK_CUR)
    elif vtype == 8:  # STRING
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        etype = _read_u32(f)
        cnt = _read_u64(f)
        if etype in GGUF_VAL_SIZES:
            f.seek(cnt * GGUF_VAL_SIZES[etype], os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_val(f, etype)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf_tensors(path: str) -> Dict[str, Any]:
    """Read only GGUF v3 header + tensor metadata (fast, zero tensor payload I/O)."""
    fsize = os.path.getsize(path)
    tensors = []
    align = 32
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic in {path}: {magic!r}"
        version = _read_u32(f)
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == 4:
                align = _read_u32(f)
            else:
                _skip_val(f, vtype)
        for _ in range(n_tensors):
            name = _read_str(f)
            ndims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(ndims)]
            ttype = _read_u32(f)
            offset = _read_u64(f)
            tname, blck, tsz = GGML_TYPE_INFO[ttype]
            ne0 = dims[0] if dims else 1
            nrows = 1
            for d in dims[1:]:
                nrows *= d
            assert ne0 % blck == 0, f"{name}: ne0={ne0} not div by {blck}"
            nbytes = (ne0 // blck) * tsz * nrows
            tensors.append({
                "name": name,
                "dims": dims,
                "type": tname,
                "rel_offset": offset,
                "nbytes": nbytes,
            })
        hdr_end = f.tell()
        data_offset = (hdr_end + align - 1) // align * align
        for t in tensors:
            t["file_offset"] = data_offset + t["rel_offset"]
            t["file"] = os.path.basename(path)
            t["align4k_ok"] = (t["file_offset"] % 4096) == 0
    return {
        "file": os.path.basename(path),
        "file_size": fsize,
        "version": version,
        "alignment": align,
        "data_offset": data_offset,
        "n_tensors": len(tensors),
        "tensors": tensors,
    }


def query_macos_vm() -> Dict[str, Any]:
    """Query live macOS VM counters matching llama_moe_cache_mem_available()."""
    memsize = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    pressure = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip())
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode().strip()
    vm_out = subprocess.check_output(["vm_stat"]).decode()
    m_ps = re.search(r"page size of (\d+) bytes", vm_out)
    page_size = int(m_ps.group(1)) if m_ps else 4096
    stats: Dict[str, int] = {}
    for line in vm_out.splitlines()[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip().rstrip(".")
        if v.isdigit():
            stats[k.strip()] = int(v)
    wire = stats.get("Pages wired down", 0)
    internal = stats.get("Anonymous pages", 0)
    purgeable = stats.get("Pages purgeable", 0)
    compressor = stats.get("Pages occupied by compressor", 0)
    file_backed = stats.get("File-backed pages", 0)
    free_pages = stats.get("Pages free", 0)
    non_purgeable_internal = max(0, internal - purgeable)
    non_file_bytes = (wire + non_purgeable_internal + compressor) * page_size
    mem_avail_llama = max(0, memsize - non_file_bytes)
    return {
        "hw_memsize_bytes": memsize,
        "hw_memsize_gib": round(memsize / GIB, 3),
        "page_size": page_size,
        "pressure_level": pressure,
        "swapusage": swap,
        "wired_gib": round(wire * page_size / GIB, 3),
        "anonymous_gib": round(internal * page_size / GIB, 3),
        "purgeable_gib": round(purgeable * page_size / GIB, 3),
        "compressor_gib": round(compressor * page_size / GIB, 3),
        "file_backed_ubc_gib": round(file_backed * page_size / GIB, 3),
        "free_gib": round(free_pages * page_size / GIB, 3),
        "llama_mem_available_gib": round(mem_avail_llama / GIB, 3),
        "pageins": stats.get("Pageins", 0),
        "pageouts": stats.get("Pageouts", 0),
        "swapins": stats.get("Swapins", 0),
        "swapouts": stats.get("Swapouts", 0),
        "compressions": stats.get("Compressions", 0),
        "decompressions": stats.get("Decompressions", 0),
    }


def parse_server_log_buffers(log_path: str) -> Dict[str, Any]:
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    target_cpu_mapped: List[float] = []
    draft_cpu_mapped: List[float] = []
    target_mtl: Dict[str, float] = {}
    draft_mtl: Dict[str, float] = {}
    in_draft = False
    for line in text.splitlines():
        if "common_speculative_init_result: loading draft model" in line:
            in_draft = True
        m_cpu = re.search(r"load_tensors:\s+CPU_Mapped model buffer size\s*=\s*([0-9.]+)\s+MiB", line)
        if m_cpu:
            (draft_cpu_mapped if in_draft else target_cpu_mapped).append(float(m_cpu.group(1)))
        m_mtl = re.search(r"load_tensors:\s+(MTL\d+_Private) model buffer size\s*=\s*([0-9.]+)\s+MiB", line)
        if m_mtl:
            dst = draft_mtl if in_draft else target_mtl
            dst[m_mtl.group(1)] = dst.get(m_mtl.group(1), 0.0) + float(m_mtl.group(2))
    m_dio = re.search(
        r"impl:\s+([0-9.]+)\s+GiB of (unpinned )?mmap'd host experts,\s+([0-9.]+)\s+GiB of memory available,\s+direct I/O (\w+)",
        text,
    )
    moe_cache_dies: Dict[str, Tuple[float, float]] = {}
    for m in re.finditer(
        r"impl:\s+(MTL\d+_Private) MoE cache size\s*=\s*([0-9.]+)\s+MiB for\s+([0-9.]+)\s+MiB of host experts",
        text,
    ):
        moe_cache_dies[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return {
        "target_cpu_mapped_count": len(target_cpu_mapped),
        "target_cpu_mapped_sum_mib": round(sum(target_cpu_mapped), 2),
        "target_cpu_mapped_token_embd_mib": target_cpu_mapped[0] if target_cpu_mapped else 0.0,
        "target_cpu_mapped_moe_sum_mib": round(sum(target_cpu_mapped[1:]), 2) if len(target_cpu_mapped) > 1 else 0.0,
        "draft_cpu_mapped_count": len(draft_cpu_mapped),
        "draft_cpu_mapped_sum_mib": round(sum(draft_cpu_mapped), 2),
        "target_mtl_model_mib": {k: round(v, 2) for k, v in sorted(target_mtl.items())},
        "draft_mtl_model_mib": {k: round(v, 2) for k, v in sorted(draft_mtl.items())},
        "moe_cache_dies_mib": {
            k: {"cache_mib": v[0], "host_experts_mib": v[1]}
            for k, v in sorted(moe_cache_dies.items())
        },
        "dio_line": {
            "mapped_gib": float(m_dio.group(1)),
            "unpinned": bool(m_dio.group(2)),
            "mem_avail_gib": float(m_dio.group(3)),
            "direct_io": m_dio.group(4),
        } if m_dio else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/c15g/audit/tier_inventory.json")
    args = ap.parse_args()
    target_shards = sorted(glob.glob("/Users/malzzz/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2-*.gguf"))
    draft_path = "/Users/malzzz/GLM-5.4-LoopAware-IQ2/mtp-GLM-5.4-Q3_K_S.gguf"
    assert len(target_shards) == 19, f"Expected 19 shards, found {len(target_shards)}"

    shard_infos = [parse_gguf_tensors(p) for p in target_shards]
    draft_info = parse_gguf_tensors(draft_path)

    all_tensors = [t for s in shard_infos for t in s["tensors"]]
    total_disk_bytes = sum(s["file_size"] for s in shard_infos)
    total_tensor_bytes = sum(t["nbytes"] for t in all_tensors)

    # Categorize tensors: MoE host experts vs token_embd vs GPU-offloaded non-MoE
    moe_re = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
    by_phys_layer: Dict[int, Dict[str, Any]] = collections.defaultdict(lambda: {"projs": {}, "total_bytes": 0})
    non_moe_gpu_bytes = 0
    token_embd_bytes = 0
    other_tensors = []

    # Check overlapping or duplicate physical file ranges
    seen_ranges = set()
    dup_ranges = 0
    moe_tensors_count = 0
    moe_align4k_bad = 0
    moe_expert_sizes_by_layer = {}
    moe_expert_align_by_proj = collections.Counter()

    for t in all_tensors:
        key = (t["file"], t["file_offset"], t["nbytes"])
        if key in seen_ranges:
            dup_ranges += 1
        seen_ranges.add(key)

        m = moe_re.match(t["name"])
        if m:
            il = int(m.group(1))
            proj = m.group(2)
            moe_tensors_count += 1
            if not t["align4k_ok"]:
                moe_align4k_bad += 1
            n_exp = t["dims"][2]
            assert t["nbytes"] % n_exp == 0
            exp_b = t["nbytes"] // n_exp
            moe_expert_align_by_proj[exp_b % 4096] += 1
            by_phys_layer[il]["projs"][proj] = {
                "type": t["type"],
                "nbytes": t["nbytes"],
                "n_expert": n_exp,
                "expert_bytes": exp_b,
                "file": t["file"],
                "file_offset": t["file_offset"],
            }
            by_phys_layer[il]["total_bytes"] += t["nbytes"]
        elif t["name"] == "token_embd.weight":
            token_embd_bytes += t["nbytes"]
        else:
            non_moe_gpu_bytes += t["nbytes"]
            other_tensors.append(t["name"])

    # Compute physical vs virtual (looped blk.26..53 x2) volumes
    phys_moe_bytes = sum(v["total_bytes"] for v in by_phys_layer.values())
    loop_start, loop_end = 26, 54
    virt_moe_bytes = 0
    size_classes: Dict[int, List[int]] = collections.defaultdict(list)
    for il in sorted(by_phys_layer):
        passes = 2 if loop_start <= il < loop_end else 1
        eb_sum = sum(p["expert_bytes"] for p in by_phys_layer[il]["projs"].values())
        moe_expert_sizes_by_layer[il] = eb_sum
        size_classes[eb_sum].append(il)
        virt_moe_bytes += by_phys_layer[il]["total_bytes"] * passes

    # Map to 4-die -ts 27,22,28,23 layer ranges (verified from C15-E / on_1.server.log)
    die_layer_ranges = {
        0: list(range(3, 22)),
        1: list(range(22, 39)),
        2: list(range(39, 61)),
        3: list(range(61, 78)),
    }
    die_summary = {}
    for did, ls in die_layer_ranges.items():
        p_bytes = sum(by_phys_layer[il]["total_bytes"] for il in ls)
        v_bytes = sum(by_phys_layer[il]["total_bytes"] * (2 if loop_start <= il < loop_end else 1) for il in ls)
        n_loop = sum(1 for il in ls if loop_start <= il < loop_end)
        die_summary[f"MTL{did}"] = {
            "phys_layers": f"blk.{ls[0]}..{ls[-1]} ({len(ls)} phys, {n_loop} looped 2x -> {len(ls)+n_loop} virt)",
            "unique_phys_mib": round(p_bytes / MIB, 2),
            "unique_phys_gib": round(p_bytes / GIB, 3),
            "virtual_pass_gib": round(v_bytes / GIB, 3),
        }

    # Draft model breakdown
    draft_total_bytes = sum(t["nbytes"] for t in draft_info["tensors"])
    draft_embd_bytes = sum(t["nbytes"] for t in draft_info["tensors"] if "embd" in t["name"] or "output.weight" in t["name"])

    # Cross-check live server logs
    log_c15e = parse_server_log_buffers("runs/c15e/abba_8k_headroom_uninst/on_1.server.log")
    log_c15c = parse_server_log_buffers("runs/c15c/c4_abba/on_1.server.log")
    vm_live = query_macos_vm()

    # Exact fit math across HBM2 + Host RAM
    hbm_8k_c15e = 20382.28 + 20386.12 + 22389.19 + 17378.25  # MiB actual from on_1.server.log
    hbm_128k = 16800 + 17400 + 19200 + 14400  # MiB nominal static 128K C15-E
    hbm_8k_c15c = 20400 + 20800 + 24000 + 18600  # MiB nominal elastic 8K C15-C
    phys_moe_mib = phys_moe_bytes / MIB

    report = {
        "target_model": {
            "shards": len(target_shards),
            "disk_bytes": total_disk_bytes,
            "disk_gib": round(total_disk_bytes / GIB, 3),
            "tensor_bytes": total_tensor_bytes,
            "tensor_gib": round(total_tensor_bytes / GIB, 3),
            "gguf_metadata_and_pad_mib": round((total_disk_bytes - total_tensor_bytes) / MIB, 2),
            "duplicate_physical_file_ranges": dup_ranges,
            "n_tensors_total": len(all_tensors),
            "n_moe_phys_layers": len(by_phys_layer),
            "n_moe_virt_passes": sum(2 if loop_start <= il < loop_end else 1 for il in by_phys_layer),
            "n_moe_weight_tensors": moe_tensors_count,
            "n_unique_physical_experts": len(by_phys_layer) * 256,
            "unique_moe_phys_mib": round(phys_moe_mib, 2),
            "unique_moe_phys_gib": round(phys_moe_bytes / GIB, 3),
            "virtual_moe_pass_gib": round(virt_moe_bytes / GIB, 3),
            "loop_alias_duplication_ratio": round(virt_moe_bytes / phys_moe_bytes, 4),
            "token_embd_mib": round(token_embd_bytes / MIB, 2),
            "non_moe_gpu_weights_mib": round(non_moe_gpu_bytes / MIB, 2),
            "non_moe_gpu_weights_gib": round(non_moe_gpu_bytes / GIB, 3),
            "moe_tensors_non_4k_aligned": moe_align4k_bad,
            "moe_expert_stride_mod_4k": dict(moe_expert_align_by_proj),
            "expert_size_classes_mib": {
                f"{eb / MIB:.4f} MiB ({eb} B)": {
                    "n_phys_layers": len(ls),
                    "layers": f"{ls[0]}..{ls[-1]}" if ls == list(range(ls[0], ls[-1] + 1)) else str(ls),
                    "total_gib": round(len(ls) * 256 * eb / GIB, 3),
                }
                for eb, ls in sorted(size_classes.items())
            },
            "per_die": die_summary,
        },
        "draft_model": {
            "file": draft_info["file"],
            "disk_gib": round(draft_info["file_size"] / GIB, 3),
            "tensor_gib": round(draft_total_bytes / GIB, 3),
            "n_tensors": draft_info["n_tensors"],
            "embd_or_output_mib": round(draft_embd_bytes / MIB, 2),
        },
        "live_log_verification": {
            "c15e_8k_on_1": log_c15e,
            "c15c_8k_on_1": log_c15c,
            "cpu_mapped_matches_gguf_exact": abs(log_c15e["target_cpu_mapped_moe_sum_mib"] - phys_moe_mib) < 0.01,
            "cpu_mapped_first_matches_token_embd": abs(log_c15e["target_cpu_mapped_token_embd_mib"] - token_embd_bytes / MIB) < 0.05,
        },
        "live_macos_vm": vm_live,
        "tier_fit_analysis_gib": {
            "unique_moe_phys_gib": round(phys_moe_bytes / GIB, 3),
            "host_ram_total_gib": vm_live["hw_memsize_gib"],
            "host_ram_avail_at_load_gib": log_c15e["dio_line"]["mem_avail_gib"] if log_c15e["dio_line"] else None,
            "hbm2_8k_c15e_gib": round(hbm_8k_c15e / 1024.0, 3),
            "hbm2_128k_c15e_gib": round(hbm_128k / 1024.0, 3),
            "hbm2_8k_c15c_gib": round(hbm_8k_c15c / 1024.0, 3),
            "remainder_not_in_hbm2_8k_c15e_gib": round((phys_moe_mib - hbm_8k_c15e) / 1024.0, 3),
            "remainder_not_in_hbm2_128k_c15e_gib": round((phys_moe_mib - hbm_128k) / 1024.0, 3),
            "remainder_not_in_hbm2_8k_c15c_gib": round((phys_moe_mib - hbm_8k_c15c) / 1024.0, 3),
            "safe_host_tier_budget_24gib_reserve": round((log_c15e["dio_line"]["mem_avail_gib"] if log_c15e["dio_line"] else 152.0) - 24.0, 2),
            "safe_host_tier_budget_32gib_reserve": round((log_c15e["dio_line"]["mem_avail_gib"] if log_c15e["dio_line"] else 152.0) - 32.0, 2),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
