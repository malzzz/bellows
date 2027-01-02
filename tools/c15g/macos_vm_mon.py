"""macOS VM, UBC mincore, and per-process proc_pid_rusage telemetry with safety guard."""
from __future__ import annotations

import ctypes
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0

_LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
_LIBC.mmap.restype = ctypes.c_void_p
_LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LIBC.munmap.restype = ctypes.c_int
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
_LIBC.mincore.restype = ctypes.c_int


class RusageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def proc_rusage(pid: int) -> Optional[Dict[str, Any]]:
    ri = RusageInfoV4()
    rc = _LIBC.proc_pid_rusage(int(pid), 4, ctypes.byref(ri))
    if rc != 0:
        return None
    return {
        "rss_mib": round(ri.ri_resident_size / MIB, 2),
        "phys_footprint_mib": round(ri.ri_phys_footprint / MIB, 2),
        "max_phys_footprint_mib": round(ri.ri_lifetime_max_phys_footprint / MIB, 2),
        "wired_mib": round(ri.ri_wired_size / MIB, 2),
        "pageins": int(ri.ri_pageins),
        "diskio_read_bytes": int(ri.ri_diskio_bytesread),
        "diskio_read_gib": round(ri.ri_diskio_bytesread / GIB, 3),
        "diskio_write_bytes": int(ri.ri_diskio_byteswritten),
    }


def query_vm_snapshot() -> Dict[str, Any]:
    memsize = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    pressure = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip())
    swap_s = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode().strip()
    m_sw = re.search(r"used\s*=\s*([0-9.]+)([MG])", swap_s)
    swap_used_mib = 0.0
    if m_sw:
        swap_used_mib = float(m_sw.group(1)) * (1024.0 if m_sw.group(2) == "G" else 1.0)
    vm_out = subprocess.check_output(["vm_stat"]).decode()
    m_ps = re.search(r"page size of (\d+) bytes", vm_out)
    ps = int(m_ps.group(1)) if m_ps else 4096
    st: Dict[str, int] = {}
    for line in vm_out.splitlines()[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip().rstrip(".")
        if v.isdigit():
            st[k.strip()] = int(v)
    wire = st.get("Pages wired down", 0)
    anon = st.get("Anonymous pages", 0)
    purg = st.get("Pages purgeable", 0)
    comp = st.get("Pages occupied by compressor", 0)
    comp_stored = st.get("Pages stored in compressor", 0)
    ubc = st.get("File-backed pages", 0)
    free_p = st.get("Pages free", 0)
    inact = st.get("Pages inactive", 0)
    act = st.get("Pages active", 0)
    non_purg_anon = max(0, anon - purg)
    non_file_b = (wire + non_purg_anon + comp) * ps
    avail_b = max(0, memsize - non_file_b)
    return {
        "t": round(time.time(), 3),
        "pressure_level": pressure,
        "swap_used_mib": round(swap_used_mib, 2),
        "free_gib": round(free_p * ps / GIB, 3),
        "active_gib": round(act * ps / GIB, 3),
        "inactive_gib": round(inact * ps / GIB, 3),
        "wired_gib": round(wire * ps / GIB, 3),
        "anon_gib": round(anon * ps / GIB, 3),
        "ubc_gib": round(ubc * ps / GIB, 3),
        "compressor_gib": round(comp * ps / GIB, 3),
        "compressor_stored_gib": round(comp_stored * ps / GIB, 3),
        "mem_avail_gib": round(avail_b / GIB, 3),
        "compressions": st.get("Compressions", 0),
        "decompressions": st.get("Decompressions", 0),
        "pageins": st.get("Pageins", 0),
        "pageouts": st.get("Pageouts", 0),
        "swapins": st.get("Swapins", 0),
        "swapouts": st.get("Swapouts", 0),
        "faults": st.get('"Translation faults"', 0),
    }


def measure_files_ubc_gib(paths: List[str]) -> Dict[str, Any]:
    """Read-only mincore() scan of resident UBC pages (zero faults / zero disk I/O)."""
    ps = os.sysconf("SC_PAGESIZE")
    chunk = 256 * 1024 * 1024
    vec = np.empty(chunk // ps, dtype=np.uint8)
    tot_p = 0
    res_p = 0
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            sz = os.fstat(fd).st_size
            addr = _LIBC.mmap(0, sz, 1, 1, fd, 0)
            if not addr or addr == ctypes.c_void_p(-1).value:
                continue
            try:
                for off in range(0, sz, chunk):
                    clen = min(chunk, sz - off)
                    npages = (clen + ps - 1) // ps
                    if _LIBC.mincore(addr + off, clen, vec.ctypes.data) == 0:
                        res_p += int((vec[:npages] & 1).sum())
                    tot_p += npages
            finally:
                _LIBC.munmap(addr, sz)
        finally:
            os.close(fd)
    return {
        "resident_gib": round(res_p * ps / GIB, 3),
        "total_gib": round(tot_p * ps / GIB, 3),
        "resident_pct": round(100.0 * res_p / max(1, tot_p), 3),
    }


def glm54_shard_paths() -> List[str]:
    return sorted(glob.glob("/Users/malzzz/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2/GLM-5.4-LoopAware-IQ2-*.gguf"))


class VMGuardMonitor:
    """Background macOS VM + rusage sampler with hard safety stop on memory pressure/swap."""

    def __init__(
        self,
        pid: int,
        out_jsonl: Path,
        interval_s: float = 1.0,
        max_pressure: int = 2,
        max_swap_mib: float = 512.0,
        max_compressor_gib: float = 8.0,
        on_trip: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.pid = pid
        self.out_jsonl = out_jsonl
        self.interval_s = interval_s
        self.max_pressure = max_pressure
        self.max_swap_mib = max_swap_mib
        self.max_compressor_gib = max_compressor_gib
        self.on_trip = on_trip
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, Any]] = []
        self.trip_reason: Optional[str] = None
        self.base_vm: Optional[Dict[str, Any]] = None

    def start(self) -> None:
        self.base_vm = query_vm_snapshot()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        with open(self.out_jsonl, "w", encoding="utf-8") as fp:
            while not self._stop.is_set():
                try:
                    vm = query_vm_snapshot()
                    ru = proc_rusage(self.pid)
                    rec = {"vm": vm, "proc": ru}
                    self.samples.append(rec)
                    fp.write(json.dumps(rec) + "\n")
                    fp.flush()
                    if self.trip_reason is None:
                        if vm["pressure_level"] >= self.max_pressure:
                            self.trip_reason = f"pressure_level={vm['pressure_level']} >= {self.max_pressure}"
                        elif vm["swap_used_mib"] > self.max_swap_mib:
                            self.trip_reason = f"swap_used_mib={vm['swap_used_mib']} > {self.max_swap_mib}"
                        elif vm["compressor_gib"] > self.max_compressor_gib:
                            self.trip_reason = f"compressor_gib={vm['compressor_gib']} > {self.max_compressor_gib}"
                        if self.trip_reason is not None and self.on_trip is not None:
                            self.on_trip(self.trip_reason)
                except Exception:
                    pass
                self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        end_vm = query_vm_snapshot()
        base = self.base_vm or end_vm
        max_p = max((s["vm"]["pressure_level"] for s in self.samples), default=end_vm["pressure_level"])
        max_sw = max((s["vm"]["swap_used_mib"] for s in self.samples), default=end_vm["swap_used_mib"])
        max_comp = max((s["vm"]["compressor_gib"] for s in self.samples), default=end_vm["compressor_gib"])
        max_ubc = max((s["vm"]["ubc_gib"] for s in self.samples), default=end_vm["ubc_gib"])
        min_free = min((s["vm"]["free_gib"] for s in self.samples), default=end_vm["free_gib"])
        min_avail = min((s["vm"]["mem_avail_gib"] for s in self.samples), default=end_vm["mem_avail_gib"])
        proc_samples = [s["proc"] for s in self.samples if s.get("proc")]
        max_rss = max((p["rss_mib"] for p in proc_samples), default=0.0)
        max_phys = max((p["max_phys_footprint_mib"] for p in proc_samples), default=0.0)
        last_disk_gib = proc_samples[-1]["diskio_read_gib"] if proc_samples else 0.0
        last_pageins = proc_samples[-1]["pageins"] if proc_samples else 0
        return {
            "n_samples": len(self.samples),
            "trip_reason": self.trip_reason,
            "max_pressure_level": max_p,
            "max_swap_used_mib": max_sw,
            "max_compressor_gib": max_comp,
            "max_ubc_gib": max_ubc,
            "min_free_gib": min_free,
            "min_mem_avail_gib": min_avail,
            "delta_compressions": end_vm["compressions"] - base["compressions"],
            "delta_decompressions": end_vm["decompressions"] - base["decompressions"],
            "delta_pageins": end_vm["pageins"] - base["pageins"],
            "delta_pageouts": end_vm["pageouts"] - base["pageouts"],
            "delta_swapins": end_vm["swapins"] - base["swapins"],
            "delta_swapouts": end_vm["swapouts"] - base["swapouts"],
            "proc_peak_rss_mib": max_rss,
            "proc_peak_phys_footprint_mib": max_phys,
            "proc_diskio_read_gib": last_disk_gib,
            "proc_pageins": last_pageins,
        }
