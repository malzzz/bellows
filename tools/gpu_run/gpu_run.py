#!/usr/bin/env python3
"""Standalone MacPro7,1 GPU runner with shared host flock, AppleSMC watchdog, and auto-pinning.

Extracted and generalized from crates/bellows-lab/live/guard.py + monitor.m so multiple
agent sessions and worktrees can safely share the 4x Vega II Duo MacPro7,1 without
stepping on each other or tripping the 1228 W chassis SMC 1000 MHz clock clamp.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable


GIB = 1 << 30
DEFAULT_LOCK_PATH = Path(os.environ.get("BELLOWS_GPU_LOCK", "/tmp/bellows-gpu.lock"))
REQUIRED_THERMAL = ("TG0D", "TG1D", "TG3D", "TG4D", "TG2P", "TG3P", "TG4P", "TG6P")
ALL_THERMAL = (*REQUIRED_THERMAL, "TG2D")
REQUIRED_SMC = ("PDTR", "PSTR", "PG0R", "PG2R", *REQUIRED_THERMAL, "F0Ac", "F1Ac", "F2Ac")
GPU_WORKLOAD_RE = re.compile(
    r"^(bellows-(train|metal|server|llama|lab)|llama-|mps_linear|metal_gpu_tests|"
    r"test-(metal|backend|moe|llama|speculative)|"
    r"bench-gemm|judge_harness|ollama|mlx_|tosh-|train$|blender|lm studio)",
    re.I,
)
GUARD_EXIT_CODE = 86


class _SigTermInterrupt(BaseException):
    """Internal signal exception so SIGTERM unwinds HostGpuLock cleanly."""


class GuardError(RuntimeError):
    """Raised when a hardware safety, exclusivity, or topology invariant fails."""


class LockBusyError(RuntimeError):
    """Raised when the host GPU lockfile is held and --no-wait or timeout expires."""


@dataclass(frozen=True)
class SafetyConfig:
    min_rail_w: float = 100.0
    max_rail_w: float = 1120.0
    max_temp_c: float = 82.0
    min_vram_free_bytes: int = int(2.25 * GIB)
    max_sample_gap_ns: int = 2_000_000_000
    release_max_power_w: float = 500.0
    release_max_vram_delta_bytes: int = int(0.35 * GIB)


def _now_ns() -> int:
    return time.monotonic_ns()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise GuardError(message)


def _owner_path(lock_path: Path) -> Path:
    return Path(str(lock_path) + ".owner.json")


def read_lock_owner(lock_path: Path) -> dict[str, Any] | None:
    path = _owner_path(lock_path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class HostGpuLock:
    """Host-wide exclusive flock across worktrees and agent sessions (never unlinks lockfile)."""

    def __init__(
        self,
        lock_path: Path = DEFAULT_LOCK_PATH,
        wait_timeout: float = 3600.0,
        no_wait: bool = False,
        owner_meta: dict[str, Any] | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.wait_timeout = wait_timeout
        self.no_wait = no_wait
        self.owner_meta = dict(owner_meta or {})
        self.log_fn = log_fn or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self._fd: int | None = None
        self.wait_secs: float = 0.0

    def __enter__(self) -> "HostGpuLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o666)
        start = time.monotonic()
        deadline = start + max(0.0, self.wait_timeout)
        last_notice = -100.0
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    holder = read_lock_owner(self.lock_path)
                    holder_desc = (
                        f"pid={holder.get('pid')} profile={holder.get('profile')} "
                        f"cmd={holder.get('cmd')} since={holder.get('started_utc')}"
                        if holder
                        else "unknown holder"
                    )
                    if self.no_wait:
                        raise LockBusyError(f"GPU lock {self.lock_path} busy ({holder_desc})")
                    now = time.monotonic()
                    if now >= deadline:
                        raise LockBusyError(
                            f"Timed out after {self.wait_timeout:.1f}s waiting for GPU lock "
                            f"{self.lock_path} ({holder_desc})"
                        )
                    if now - last_notice >= 15.0:
                        self.log_fn(
                            f"[bellows-gpu-run] waiting for GPU lock {self.lock_path} ({holder_desc})..."
                        )
                        last_notice = now
                    time.sleep(min(0.25, max(0.02, deadline - now)))
        except BaseException:
            os.close(fd)
            raise

        self._fd = fd
        self.wait_secs = time.monotonic() - start
        self.owner_meta.update(
            {
                "pid": os.getpid(),
                "user": os.environ.get("USER", "unknown"),
                "cwd": os.getcwd(),
                "started_utc": _utc_now(),
            }
        )
        try:
            _write_atomic_json(_owner_path(self.lock_path), self.owner_meta)
        except OSError:
            pass
        return self

    def __exit__(self, *_: Any) -> None:
        if self._fd is None:
            return
        try:
            owner = read_lock_owner(self.lock_path)
            if owner and owner.get("pid") == os.getpid():
                _owner_path(self.lock_path).unlink(missing_ok=True)
        except OSError:
            pass
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


def probe_lock_status(lock_path: Path = DEFAULT_LOCK_PATH) -> dict[str, Any]:
    """Non-destructively inspect whether lock_path is currently held."""
    if not lock_path.exists():
        return {"lock_path": str(lock_path), "locked": False, "owner": None}
    fd = os.open(str(lock_path), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return {"lock_path": str(lock_path), "locked": False, "owner": None}
        except BlockingIOError:
            return {
                "lock_path": str(lock_path),
                "locked": True,
                "owner": read_lock_owner(lock_path),
            }
    finally:
        os.close(fd)


def ensure_monitor_binary(monitor_src: Path | None = None, cache_dir: Path | None = None) -> Path:
    """Compile tools/gpu_run/monitor.m into a content-hashed temp cache atomically."""
    src = monitor_src or (Path(__file__).resolve().parent / "monitor.m")
    if not src.exists():
        raise FileNotFoundError(f"monitor.m not found at {src}")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    root = cache_dir or (
        Path(os.environ.get("BELLOWS_CACHE_DIR", tempfile.gettempdir()))
        / f"bellows-bin-{os.getuid()}"
    )
    root.mkdir(parents=True, exist_ok=True)
    binary = root / f"bellows-monitor-{digest}"
    if binary.exists() and os.access(binary, os.X_OK):
        return binary

    tmp = root / f".bellows-monitor-{digest}.{os.getpid()}.tmp"
    cmd = [
        "clang",
        "-fobjc-arc",
        "-O2",
        "-Wall",
        "-Wextra",
        "-framework",
        "Metal",
        "-framework",
        "IOKit",
        "-framework",
        "Foundation",
        "-framework",
        "CoreGraphics",
        str(src),
        "-o",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, binary)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return binary


def _run_text(cmd: list[str], timeout: float = 4.0) -> str:
    return subprocess.check_output(cmd, text=True, timeout=timeout)


def parse_topology(ioreg_gfx0_text: str, monitor_map_text: str, expected_dies: int | None = 4) -> list[dict[str, Any]]:
    """Join ioreg GFX0 XGMI hive data with `monitor map` Metal device enumeration."""
    pci: dict[int, tuple[str, int]] = {}
    for block in ioreg_gfx0_text.split("+-o GFX0@0")[1:]:
        hive = re.search(r'"XGMI_HiveID" = <(\w+)>', block)
        ids = set(re.findall(r"AMDVega20GraphicsAccelerator, id (0x\w+)", block))
        pci_match = re.search(r"id (0x\w+)", block)
        if hive and len(ids) == 1 and '"XGMI_HiveSize" = 2' in block and pci_match:
            acc_id = int(ids.pop(), 16)
            pci[acc_id] = (
                pci_match.group(1),
                int.from_bytes(bytes.fromhex(hive.group(1)), "little"),
            )

    mapping: list[dict[str, Any]] = []
    for idx, line in enumerate(monitor_map_text.splitlines()):
        line = line.strip()
        if not line:
            continue
        rid_str, peer_str, disp_str, budget_str, name = line.split(maxsplit=4)
        rid_int = int(rid_str)
        peer_int = int(peer_str)
        slot, hive_id = pci.get(rid_int, ("unknown", peer_int))
        if rid_int in pci:
            _check(peer_int == hive_id and hive_id != 0, f"XGMI hive mismatch on {line}")
        elif expected_dies == 4 and name == "AMD Radeon Pro Vega II Duo":
            raise GuardError(f"missing ioreg GFX0 XGMI entry for Vega II die {rid_str}")
        mapping.append(
            {
                "metal_index": idx,
                "id": rid_str,
                "id_int": rid_int,
                "id_hex": f"0x{rid_int:016x}",
                "peer": peer_int,
                "pci": slot,
                "display": int(disp_str),
                "budget": int(budget_str),
                "name": name,
            }
        )

    _check(len(mapping) > 0, "no Metal devices reported by monitor map")
    _check(len(mapping) == len({d["id"] for d in mapping}), "ambiguous Metal registry IDs")
    if expected_dies is not None:
        _check(
            len(mapping) == expected_dies,
            f"expected {expected_dies} Metal devices, found {len(mapping)}",
        )
    return mapping


def query_topology(monitor_bin: Path, expected_dies: int | None = 4) -> list[dict[str, Any]]:
    ioreg_out = _run_text(["ioreg", "-r", "-l", "-w", "0", "-n", "GFX0"], timeout=8.0)
    map_out = _run_text([str(monitor_bin), "map"], timeout=8.0)
    return parse_topology(ioreg_out, map_out, expected_dies=expected_dies)


def query_sample(monitor_bin: Path) -> dict[str, Any]:
    s = json.loads(_run_text([str(monitor_bin)], timeout=2.0))
    s["t"] = _now_ns()
    return s


def max_sample_temp(sample: dict[str, Any]) -> float:
    vals = [
        float(sample[k])
        for k in ALL_THERMAL
        if k in sample and math.isfinite(float(sample[k])) and float(sample[k]) > 0.0
    ]
    if not vals:
        raise GuardError("no finite positive thermal sensor readings")
    return max(vals)


def check_safety(sample: dict[str, Any], cfg: SafetyConfig = SafetyConfig()) -> None:
    """Validate AppleSMC rails, temperatures, fans, and per-die VRAM free floors."""
    for key in REQUIRED_SMC:
        val = sample.get(key)
        _check(
            val is not None and math.isfinite(float(val)) and float(val) > 0.0,
            f"missing or non-positive SMC sensor {key}={val}",
        )
    pdtr = float(sample["PDTR"])
    pstr = float(sample["PSTR"])
    _check(
        cfg.min_rail_w < min(pdtr, pstr) and max(pdtr, pstr) < cfg.max_rail_w,
        f"rail guard: PDTR={pdtr:.1f}W PSTR={pstr:.1f}W outside ({cfg.min_rail_w:.0f}, {cfg.max_rail_w:.0f})W",
    )
    for key in ALL_THERMAL:
        val = sample.get(key)
        if val is not None:
            fval = float(val)
            _check(math.isfinite(fval), f"non-finite thermal sensor {key}={val}")
            if fval >= cfg.max_temp_c:
                raise GuardError(f"temperature guard: {key}={fval:.1f}C >= {cfg.max_temp_c:.1f}C")
    dies = sample.get("dies", {})
    _check(isinstance(dies, dict) and len(dies) > 0, "missing ioreg dies map")
    for rid, d in dies.items():
        vram_free = int(d.get("vramFreeBytes", -1))
        in_use = int(d.get("inUseVidMemoryBytes", -1))
        util = int(d.get("Device Utilization %", -1))
        _check(
            vram_free >= cfg.min_vram_free_bytes,
            f"VRAM guard: die {rid} free={vram_free / GIB:.2f} GiB < {cfg.min_vram_free_bytes / GIB:.2f} GiB",
        )
        _check(
            in_use >= 0 and util >= 0,
            f"missing ioreg stats on die {rid}: inUse={in_use} util={util}",
        )


def parse_ps_table(ps_text: str) -> list[tuple[int, int, str]]:
    rows: list[tuple[int, int, str]] = []
    for line in ps_text.splitlines():
        parts = line.strip().split(maxsplit=2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        rows.append((pid, ppid, parts[2]))
    return rows


def collect_descendant_pids(rows: list[tuple[int, int, str]], roots: set[int]) -> set[int]:
    children_map: dict[int, list[int]] = {}
    for pid, ppid, _ in rows:
        children_map.setdefault(ppid, []).append(pid)
    owned = set(roots)
    stack = list(roots)
    while stack:
        cur = stack.pop()
        for nxt in children_map.get(cur, ()):
            if nxt not in owned:
                owned.add(nxt)
                stack.append(nxt)
    return owned


def check_exclusive(
    owned_roots: set[int],
    ps_text: str | None = None,
) -> None:
    """Verify no external GPU workloads outside owned_roots and their descendants are running."""
    text = ps_text if ps_text is not None else _run_text(["ps", "-axo", "pid=,ppid=,comm="], timeout=2.0)
    rows = parse_ps_table(text)
    owned = collect_descendant_pids(rows, owned_roots)
    for pid, _ppid, comm in rows:
        if pid in owned:
            continue
        base = Path(comm).name
        if GPU_WORKLOAD_RE.search(base):
            raise GuardError(f"other GPU workload running: pid={pid} comm={comm}")


def detect_profile(cmd: list[str]) -> str:
    # Skip leading `env` wrapper, its flags, and KEY=VALUE assignments to inspect the target command.
    idx = 0
    if cmd and Path(cmd[0]).name == "env":
        idx = 1
        while idx < len(cmd):
            tok = cmd[idx]
            if tok in ("-u", "-C", "-P"):
                idx += 2
            elif tok.startswith("-") or "=" in tok:
                idx += 1
            else:
                break
    relevant = cmd[idx : idx + 4] if idx < len(cmd) else cmd
    joined = " ".join(Path(tok).name for tok in relevant).lower()
    if "bellows-train" in joined or "mps_linear" in joined or "metal_gpu_tests" in joined:
        return "train"
    if "judge_harness" in joined or "bench-gemm" in joined or "bellows-metal" in joined:
        return "metal"
    return "llama"


def parse_dies_arg(dies_str: str | None) -> list[int] | None:
    if not dies_str:
        return None
    dies = [int(x.strip()) for x in dies_str.split(",") if x.strip()]
    if not dies or len(dies) != len(set(dies)):
        raise GuardError(f"invalid --dies specification: {dies_str!r}")
    return dies


def resolve_pinning(
    profile: str,
    topology: list[dict[str, Any]],
    cmd: list[str],
    dies_override: list[int] | None = None,
    registry_override: str | None = None,
    allow_display: bool = False,
) -> tuple[str, list[int], dict[str, str], list[str]]:
    """Compute effective profile, selected die indices, env additions, and env keys to unset."""
    eff_profile = detect_profile(cmd) if profile == "auto" else profile
    n_dev = len(topology)
    display_hives = {d["peer"] for d in topology if d["display"]}

    env_set: dict[str, str] = {"BELLOWS_GPU_PROFILE": eff_profile, "BELLOWS_GPU_RUN_LOCKED": "1"}
    env_unset: list[str] = []

    if eff_profile == "raw":
        selected = dies_override if dies_override is not None else list(range(n_dev))
        return eff_profile, selected, env_set, env_unset

    if registry_override is not None:
        want = int(registry_override, 0)
        matches = [d["metal_index"] for d in topology if d["id_int"] == want]
        _check(len(matches) == 1, f"registry ID {registry_override} not found in topology")
        selected = matches
    elif dies_override is not None:
        for i in dies_override:
            _check(0 <= i < n_dev, f"die index {i} out of range 0..{n_dev - 1}")
        selected = list(dies_override)
    elif eff_profile == "train":
        # Burn/wgpu DiscreteGpu(0) maps to the first headless die (0x100000c47 on MacPro7,1).
        headless = [d["metal_index"] for d in topology if not d["display"]]
        _check(len(headless) > 0, "no headless Vega II die available for train profile")
        selected = [headless[0]]
    else:
        # llama / metal single-die: prefer highest-index die on a non-display XGMI hive (MTL3 on MacPro7,1).
        non_display_hive = [
            d["metal_index"]
            for d in topology
            if not d["display"] and d["peer"] not in display_hives
        ]
        headless = [d["metal_index"] for d in topology if not d["display"]]
        pool = non_display_hive or headless
        _check(len(pool) > 0, "no headless Vega II die available")
        selected = [pool[-1]]

    if len(selected) == 1 and topology[selected[0]]["display"] and not allow_display:
        d = topology[selected[0]]
        raise GuardError(
            f"refusing to pin single-die {eff_profile} workload to display die "
            f"MTL{d['metal_index']} ({d['id_hex']}); pass --allow-display to override"
        )

    reg_hexes = [topology[i]["id_hex"] for i in selected]
    env_set["BELLOWS_GPU_DIES"] = ",".join(str(i) for i in selected)
    env_set["BELLOWS_GPU_REGISTRY_ID"] = reg_hexes[0]
    env_set["BELLOWS_GPU_REGISTRY_IDS"] = ",".join(reg_hexes)

    if eff_profile == "llama":
        if len(selected) == 1:
            env_set["GGML_METAL_DEVICE_INDEX"] = str(selected[0])
            env_unset.extend(["GGML_METAL_DEVICE_LIST", "GGML_METAL_DEVICES"])
        elif len(selected) == n_dev and selected == list(range(n_dev)):
            env_set["GGML_METAL_DEVICES"] = str(n_dev)
            env_unset.extend(["GGML_METAL_DEVICE_INDEX", "GGML_METAL_DEVICE_LIST"])
        else:
            env_set["GGML_METAL_DEVICE_LIST"] = ",".join(str(i) for i in selected)
            env_unset.extend(["GGML_METAL_DEVICE_INDEX", "GGML_METAL_DEVICES"])
    elif eff_profile == "train":
        env_set["BELLOWS_TRAIN_GPU_INDEX"] = str(selected[0])
        env_set["BELLOWS_GPU_INDEX"] = str(selected[0])
    elif eff_profile == "metal":
        env_set["BELLOWS_METAL_REGISTRY_ID"] = reg_hexes[0]
        if len(selected) == 1:
            env_set["GGML_METAL_DEVICE_INDEX"] = str(selected[0])
            env_unset.extend(["GGML_METAL_DEVICE_LIST", "GGML_METAL_DEVICES"])

    return eff_profile, selected, env_set, env_unset


def wait_for_cooldown(
    monitor_bin: Path,
    cool_to_c: float,
    timeout_s: float = 300.0,
    cfg: SafetyConfig = SafetyConfig(),
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    log = log_fn or (lambda msg: print(msg, file=sys.stderr, flush=True))
    start = time.monotonic()
    deadline = start + max(0.0, timeout_s)
    last_print = -100.0
    while True:
        s = query_sample(monitor_bin)
        check_safety(s, cfg)
        peak_t = max_sample_temp(s)
        if peak_t <= cool_to_c:
            return s
        now = time.monotonic()
        if now >= deadline:
            raise GuardError(
                f"cooldown timeout after {timeout_s:.0f}s: max temp {peak_t:.1f}C > target {cool_to_c:.1f}C"
            )
        if now - last_print >= 10.0:
            log(
                f"[bellows-gpu-run] cooling: max_temp={peak_t:.1f}C -> target {cool_to_c:.1f}C "
                f"(PDTR={s['PDTR']:.0f}W)"
            )
            last_print = now
        time.sleep(min(1.0, max(0.05, deadline - now)))


def run_guarded_command(
    cmd: list[str],
    *,
    profile: str = "auto",
    dies_override: list[int] | None = None,
    registry_override: str | None = None,
    allow_display: bool = False,
    lock_path: Path = DEFAULT_LOCK_PATH,
    wait_timeout: float = 3600.0,
    no_wait: bool = False,
    cool_to: float | None = None,
    cool_timeout: float = 300.0,
    idle_samples: int = 1,
    skip_idle_check: bool = False,
    allow_existing_gpu: bool = False,
    strict_die_isolation: bool = False,
    poll_interval: float = 0.35,
    release_timeout: float = 30.0,
    expected_dies: int | None = 4,
    safety_cfg: SafetyConfig = SafetyConfig(),
    power_log: Path | None = None,
    summary_json: Path | None = None,
    monitor_bin: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run `cmd` under exclusive host flock + AppleSMC watchdog + automatic device pinning."""
    if not cmd:
        raise ValueError("empty command")

    mon = monitor_bin or ensure_monitor_binary()
    owner_meta = {"profile": profile, "cmd": " ".join(cmd[:6])}

    with HostGpuLock(
        lock_path=lock_path,
        wait_timeout=wait_timeout,
        no_wait=no_wait,
        owner_meta=owner_meta,
    ) as gpu_lock:
        if not allow_existing_gpu:
            check_exclusive({os.getpid()})

        topo = query_topology(mon, expected_dies=expected_dies)
        eff_profile, selected_dies, env_set, env_unset = resolve_pinning(
            profile=profile,
            topology=topo,
            cmd=cmd,
            dies_override=dies_override,
            registry_override=registry_override,
            allow_display=allow_display,
        )

        # Refresh owner file with resolved profile & dies
        gpu_lock.owner_meta["profile"] = eff_profile
        gpu_lock.owner_meta["dies"] = selected_dies
        try:
            _write_atomic_json(_owner_path(lock_path), gpu_lock.owner_meta)
        except OSError:
            pass

        if cool_to is not None:
            wait_for_cooldown(mon, cool_to, timeout_s=cool_timeout, cfg=safety_cfg)

        idle_sample: dict[str, Any] = {}
        n_idle = max(1, idle_samples)
        for i in range(n_idle):
            idle_sample = query_sample(mon)
            check_safety(idle_sample, safety_cfg)
            for d in topo:
                _check(
                    d["id"] in idle_sample["dies"],
                    f"die {d['id_hex']} missing from monitor sample",
                )
            if not skip_idle_check:
                for d in topo:
                    stat = idle_sample["dies"][d["id"]]
                    util_limit = 15 if d["display"] else 5
                    vram_limit = (3.5 if d["display"] else 0.75) * GIB
                    _check(
                        stat["Device Utilization %"] <= util_limit,
                        f"GPU die {d['id_hex']} busy before launch "
                        f"(util={stat['Device Utilization %']}% > {util_limit}%)",
                    )
                    _check(
                        stat["inUseVidMemoryBytes"] < vram_limit,
                        f"GPU die {d['id_hex']} occupied before launch "
                        f"(inUse={stat['inUseVidMemoryBytes'] / GIB:.2f} GiB)",
                    )
            if i + 1 < n_idle:
                time.sleep(0.35)

        child_env = dict(os.environ)
        for k in env_unset:
            child_env.pop(k, None)
        child_env.update(env_set)

        stop_event = threading.Event()
        child_done = threading.Event()
        guard_failure: list[str] = []
        peak_power_w = max(float(idle_sample["PDTR"]), float(idle_sample["PSTR"]))
        peak_temp_c = max_sample_temp(idle_sample)
        idle_used = {d["id"]: int(idle_sample["dies"][d["id"]]["inUseVidMemoryBytes"]) for d in topo}
        peak_vram_delta = {d["id_hex"]: 0 for d in topo}
        samples_count = 0
        allowed_set = set(selected_dies)

        log_fp = None
        if power_log is not None:
            power_log.parent.mkdir(parents=True, exist_ok=True)
            log_fp = power_log.open("a", encoding="utf-8", buffering=1)
            print(json.dumps(idle_sample), file=log_fp)

        proc: subprocess.Popen[bytes] | None = None
        child_pgid: int | None = None

        def _signal_pgid(pgid: int | None, sig: int) -> None:
            if pgid is None:
                return
            try:
                os.killpg(pgid, sig)
            except (ProcessLookupError, PermissionError):
                pass

        def kill_child_group() -> None:
            pgid = child_pgid
            if pgid is None or child_done.is_set():
                return
            _signal_pgid(pgid, signal.SIGTERM)
            if not child_done.wait(timeout=3.0):
                _signal_pgid(pgid, signal.SIGKILL)

        def watchdog() -> None:
            nonlocal peak_power_w, peak_temp_c, samples_count
            last_t = _now_ns()
            try:
                while not stop_event.is_set():
                    s = query_sample(mon)
                    samples_count += 1
                    if log_fp is not None:
                        print(json.dumps(s), file=log_fp)
                    if math.isfinite(float(s.get("PDTR", -1.0))) and math.isfinite(float(s.get("PSTR", -1.0))):
                        peak_power_w = max(peak_power_w, float(s["PDTR"]), float(s["PSTR"]))
                    try:
                        peak_temp_c = max(peak_temp_c, max_sample_temp(s))
                    except GuardError:
                        pass
                    check_safety(s, safety_cfg)
                    _check(
                        s["t"] - last_t < safety_cfg.max_sample_gap_ns,
                        f"sampling gap {(s['t'] - last_t) / 1e9:.2f}s >= "
                        f"{safety_cfg.max_sample_gap_ns / 1e9:.2f}s",
                    )
                    last_t = s["t"]
                    for d in topo:
                        _check(d["id"] in s["dies"], f"die {d['id_hex']} missing during run")
                        delta = int(s["dies"][d["id"]]["inUseVidMemoryBytes"]) - idle_used[d["id"]]
                        if delta > peak_vram_delta[d["id_hex"]]:
                            peak_vram_delta[d["id_hex"]] = delta
                        if strict_die_isolation and d["metal_index"] not in allowed_set:
                            _check(
                                delta < safety_cfg.release_max_vram_delta_bytes,
                                f"unexpected VRAM growth on unallowed die MTL{d['metal_index']} "
                                f"({d['id_hex']}): +{delta / GIB:.2f} GiB",
                            )
                    if not allow_existing_gpu:
                        roots = {os.getpid()} | ({child_pgid} if child_pgid is not None else set())
                        check_exclusive(roots)
                    stop_event.wait(poll_interval)
            except Exception as exc:
                guard_failure.append(str(exc))
                kill_child_group()

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        interrupted_sig: list[int] = []

        def _handle_signal(signum: int, _frame: Any) -> None:
            # Signal-safe: never acquire locks, poll subprocess, or sleep here.
            interrupted_sig.append(signum)
            _signal_pgid(child_pgid, signal.SIGTERM)

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        watch_thread = threading.Thread(target=watchdog, daemon=True)
        t_start = time.monotonic()
        child_rc = -1
        released_ok = True
        release_sample: dict[str, Any] | None = None
        last_rel_delta = 0
        last_rel_rail = 0.0

        try:
            proc = subprocess.Popen(cmd, env=child_env, start_new_session=True)
            child_pgid = proc.pid
            watch_thread.start()
            while True:
                try:
                    child_rc = proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if interrupted_sig:
                        break
                except KeyboardInterrupt:
                    interrupted_sig.append(signal.SIGINT)
                    _signal_pgid(child_pgid, signal.SIGTERM)
                    break
            if proc.poll() is not None:
                child_done.set()
        finally:
            if proc is not None and not child_done.is_set():
                _signal_pgid(child_pgid, signal.SIGTERM)
                try:
                    child_rc = proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    _signal_pgid(child_pgid, signal.SIGKILL)
                    child_rc = proc.wait()
                child_done.set()
            # Ensure any lingering background grandchildren in the child session are terminated.
            _signal_pgid(child_pgid, signal.SIGTERM)
            stop_event.set()
            if watch_thread.is_alive():
                watch_thread.join(timeout=4.0)
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
            if log_fp is not None:
                log_fp.close()

        wall_secs = time.monotonic() - t_start

        if release_timeout > 0.0:
            rel_deadline = time.monotonic() + release_timeout
            released_ok = False
            while True:
                release_sample = query_sample(mon)
                last_rel_delta = max(
                    (
                        int(release_sample["dies"][d["id"]]["inUseVidMemoryBytes"]) - idle_used[d["id"]]
                        for d in topo
                        if d["id"] in release_sample.get("dies", {})
                    ),
                    default=0,
                )
                last_rel_rail = max(float(release_sample["PDTR"]), float(release_sample["PSTR"]))
                if (
                    last_rel_delta < safety_cfg.release_max_vram_delta_bytes
                    and last_rel_rail < safety_cfg.release_max_power_w
                ):
                    released_ok = True
                    break
                if time.monotonic() >= rel_deadline:
                    break
                time.sleep(0.5)
            if not released_ok:
                guard_failure.append(
                    f"memory/power did not recover after child exit "
                    f"(vram_delta={last_rel_delta / GIB:.2f} GiB, rail={last_rel_rail:.1f}W)"
                )

        if guard_failure:
            exit_code = GUARD_EXIT_CODE
        elif interrupted_sig:
            exit_code = 128 + interrupted_sig[0]
        else:
            exit_code = child_rc

        summary: dict[str, Any] = {
            "status": (
                "quarantine"
                if guard_failure
                else ("interrupted" if interrupted_sig else ("ok" if exit_code == 0 else "child_failed"))
            ),
            "exit_code": exit_code,
            "child_exit_code": child_rc,
            "guard_failure": guard_failure[0] if guard_failure else None,
            "released_ok": released_ok,
            "lock_path": str(lock_path),
            "lock_wait_secs": round(gpu_lock.wait_secs, 3),
            "wall_secs": round(wall_secs, 3),
            "profile": eff_profile,
            "selected_dies": selected_dies,
            "selected_registry_ids": [topo[i]["id_hex"] for i in selected_dies],
            "env_injected": env_set,
            "peak_power_w": round(peak_power_w, 2),
            "peak_temp_c": round(peak_temp_c, 2),
            "peak_vram_delta_mib": {
                k: round(v / (1024 * 1024), 2) for k, v in peak_vram_delta.items()
            },
            "watchdog_samples": samples_count,
            "cmd": cmd,
        }

        if summary_json is not None:
            _write_atomic_json(summary_json, summary)

        if guard_failure:
            print(
                f"[bellows-gpu-run] GUARD TRIPPED: {guard_failure[0]} "
                f"(peak_power={peak_power_w:.1f}W peak_temp={peak_temp_c:.1f}C)",
                file=sys.stderr,
                flush=True,
            )

        return exit_code, summary


def _cmd_status(args: argparse.Namespace) -> int:
    mon = ensure_monitor_binary()
    s = query_sample(mon)
    lock_info = probe_lock_status(Path(args.lock_file))
    cfg = SafetyConfig(
        max_rail_w=args.max_power_w,
        max_temp_c=args.max_temp_c,
        min_vram_free_bytes=int(args.min_vram_free_gib * GIB),
    )
    safety_err = None
    try:
        check_safety(s, cfg)
    except GuardError as exc:
        safety_err = str(exc)

    try:
        max_temp: float | None = round(max_sample_temp(s), 2)
    except GuardError:
        max_temp = None
    pdtr_v = float(s.get("PDTR", -1.0))
    pstr_v = float(s.get("PSTR", -1.0))
    max_power: float | None = (
        round(max(pdtr_v, pstr_v), 2)
        if math.isfinite(pdtr_v) and math.isfinite(pstr_v) and max(pdtr_v, pstr_v) > 0.0
        else None
    )

    payload = {
        "lock": lock_info,
        "safety_ok": safety_err is None,
        "safety_error": safety_err,
        "max_power_w": max_power,
        "max_temp_c": max_temp,
        "sample": s,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Lock: {'LOCKED' if lock_info['locked'] else 'FREE'} ({lock_info['lock_path']})"
            + (f" owner={lock_info['owner']}" if lock_info["owner"] else "")
        )
        temp_str = f"{max_temp:.1f}C" if max_temp is not None else "N/A"
        print(
            f"SMC: PDTR={pdtr_v:.1f}W PSTR={pstr_v:.1f}W PG0R={float(s.get('PG0R', -1.0)):.1f}W "
            f"PG2R={float(s.get('PG2R', -1.0)):.1f}W max_temp={temp_str} "
            f"fans={float(s.get('F0Ac', -1.0)):.0f}/{float(s.get('F1Ac', -1.0)):.0f}/{float(s.get('F2Ac', -1.0)):.0f} RPM"
        )
        for rid, d in sorted(s["dies"].items(), key=lambda kv: int(kv[0])):
            print(
                f"  die 0x{int(rid):016x}: util={d['Device Utilization %']:3d}% "
                f"inUse={d['inUseVidMemoryBytes'] / GIB:5.2f} GiB "
                f"free={d['vramFreeBytes'] / GIB:5.2f} GiB"
            )
        print(f"Safety: {'OK' if safety_err is None else 'FAIL: ' + safety_err}")
    return 0 if safety_err is None else 1


def _cmd_map(args: argparse.Namespace) -> int:
    mon = ensure_monitor_binary()
    with HostGpuLock(
        lock_path=Path(args.lock_file),
        wait_timeout=args.wait_timeout,
        no_wait=args.no_wait,
        owner_meta={"profile": "map", "cmd": "bellows-gpu-run map"},
    ):
        topo = query_topology(mon, expected_dies=args.expected_dies)
    if args.json:
        print(json.dumps(topo, indent=2, sort_keys=True))
    else:
        for d in topo:
            role = "DISPLAY" if d["display"] else "headless"
            print(
                f"MTL{d['metal_index']}: id={d['id_hex']} pci={d['pci']} "
                f"hive={d['peer']} role={role:8s} budget={d['budget'] / GIB:.1f} GiB ({d['name']})"
            )
    return 0


def _cmd_wait_cool(args: argparse.Namespace) -> int:
    mon = ensure_monitor_binary()
    with HostGpuLock(
        lock_path=Path(args.lock_file),
        wait_timeout=args.wait_timeout,
        no_wait=args.no_wait,
        owner_meta={"profile": "wait-cool", "cmd": f"wait-cool {args.cool_to}"},
    ):
        s = wait_for_cooldown(mon, args.cool_to, timeout_s=args.timeout)
    print(f"Cooled: max_temp={max_sample_temp(s):.1f}C <= {args.cool_to:.1f}C (PDTR={s['PDTR']:.1f}W)")
    return 0


def _cmd_check_monitor(_args: argparse.Namespace) -> int:
    mon = ensure_monitor_binary()
    s = query_sample(mon)
    print(f"monitor={mon} dies={len(s.get('dies', {}))} PDTR={s['PDTR']:.1f}W max_temp={max_sample_temp(s):.1f}C")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("error: missing command after --", file=sys.stderr)
        return 2

    cfg = SafetyConfig(
        max_rail_w=args.max_power_w,
        max_temp_c=args.max_temp_c,
        min_vram_free_bytes=int(args.min_vram_free_gib * GIB),
    )
    rc, summary = run_guarded_command(
        cmd,
        profile=args.profile,
        dies_override=parse_dies_arg(args.dies),
        registry_override=args.registry_id,
        allow_display=args.allow_display,
        lock_path=Path(args.lock_file),
        wait_timeout=args.wait_timeout,
        no_wait=args.no_wait,
        cool_to=args.cool_to,
        cool_timeout=args.cool_timeout,
        idle_samples=args.idle_samples,
        skip_idle_check=args.skip_idle_check,
        allow_existing_gpu=args.allow_existing_gpu,
        strict_die_isolation=args.strict_die_isolation,
        poll_interval=args.poll_interval,
        release_timeout=args.release_timeout,
        expected_dies=args.expected_dies,
        safety_cfg=cfg,
        power_log=Path(args.power_log) if args.power_log else None,
        summary_json=Path(args.summary_json) if args.summary_json else None,
    )
    if not args.quiet:
        print(
            f"[bellows-gpu-run] done status={summary['status']} rc={rc} "
            f"profile={summary['profile']} dies={summary['selected_dies']} "
            f"wall={summary['wall_secs']:.2f}s peak_power={summary['peak_power_w']:.1f}W "
            f"peak_temp={summary['peak_temp_c']:.1f}C",
            file=sys.stderr,
            flush=True,
        )
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bellows-gpu-run",
        description="MacPro7,1 shared GPU lockfile + AppleSMC safety guard + headless device pinner.",
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Run a command under exclusive host GPU lock and SMC watchdog.")
    p_run.add_argument("--profile", choices=("auto", "llama", "train", "metal", "raw"), default="auto")
    p_run.add_argument("--dies", help="Comma-separated Metal die indices (e.g., 3 or 2,3 or 0,1,2,3).")
    p_run.add_argument("--registry-id", help="Pin to an exact IORegistryEntryID (hex or decimal).")
    p_run.add_argument("--allow-display", action="store_true", help="Allow pinning single-die work to display die.")
    p_run.add_argument("--lock-file", default=str(DEFAULT_LOCK_PATH))
    p_run.add_argument("--wait-timeout", type=float, default=3600.0)
    p_run.add_argument("--no-wait", action="store_true")
    p_run.add_argument("--cool-to", type=float, default=None, help="Wait for max die temp <= C before launch.")
    p_run.add_argument("--cool-timeout", type=float, default=300.0)
    p_run.add_argument("--idle-samples", type=int, default=1)
    p_run.add_argument("--skip-idle-check", action="store_true")
    p_run.add_argument("--allow-existing-gpu", action="store_true")
    p_run.add_argument("--strict-die-isolation", action="store_true")
    p_run.add_argument("--poll-interval", type=float, default=0.35)
    p_run.add_argument("--release-timeout", type=float, default=30.0)
    p_run.add_argument("--expected-dies", type=int, default=4)
    p_run.add_argument("--max-power-w", type=float, default=1120.0)
    p_run.add_argument("--max-temp-c", type=float, default=82.0)
    p_run.add_argument("--min-vram-free-gib", type=float, default=2.25)
    p_run.add_argument("--power-log", help="Optional JSONL path for live SMC/VRAM samples.")
    p_run.add_argument("--summary-json", help="Optional JSON path for structured run summary.")
    p_run.add_argument("--quiet", action="store_true")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)
    p_run.set_defaults(func=_cmd_run)

    p_st = sub.add_parser("status", help="Read-only SMC/IORegistry/lock status (never enumerates Metal).")
    p_st.add_argument("--lock-file", default=str(DEFAULT_LOCK_PATH))
    p_st.add_argument("--max-power-w", type=float, default=1120.0)
    p_st.add_argument("--max-temp-c", type=float, default=82.0)
    p_st.add_argument("--min-vram-free-gib", type=float, default=2.25)
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    p_map = sub.add_parser("map", help="Show verified Metal <-> IORegistry <-> XGMI hive map (acquires lock).")
    p_map.add_argument("--lock-file", default=str(DEFAULT_LOCK_PATH))
    p_map.add_argument("--wait-timeout", type=float, default=30.0)
    p_map.add_argument("--no-wait", action="store_true")
    p_map.add_argument("--expected-dies", type=int, default=4)
    p_map.add_argument("--json", action="store_true")
    p_map.set_defaults(func=_cmd_map)

    p_cool = sub.add_parser("wait-cool", help="Acquire lock and wait for thermal cooldown.")
    p_cool.add_argument("--cool-to", type=float, default=62.0)
    p_cool.add_argument("--timeout", type=float, default=300.0)
    p_cool.add_argument("--lock-file", default=str(DEFAULT_LOCK_PATH))
    p_cool.add_argument("--wait-timeout", type=float, default=3600.0)
    p_cool.add_argument("--no-wait", action="store_true")
    p_cool.set_defaults(func=_cmd_wait_cool)

    p_chk = sub.add_parser("check-monitor", help="Build and verify the AppleSMC monitor helper.")
    p_chk.set_defaults(func=_cmd_check_monitor)
    return p


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in ("run", "status", "map", "wait-cool", "check-monitor", "-h", "--help"):
        raw = ["run", *raw]
    args = build_parser().parse_args(raw)

    prev_term = signal.getsignal(signal.SIGTERM)

    def _top_sigterm(_signum: int, _frame: Any) -> None:
        raise _SigTermInterrupt()

    signal.signal(signal.SIGTERM, _top_sigterm)
    try:
        return int(args.func(args))
    except _SigTermInterrupt:
        return 128 + signal.SIGTERM
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
    except FileNotFoundError as exc:
        print(f"[bellows-gpu-run] ERROR: {exc}", file=sys.stderr, flush=True)
        return 127
    except (
        GuardError,
        LockBusyError,
        ValueError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"[bellows-gpu-run] ERROR: {exc}", file=sys.stderr, flush=True)
        return GUARD_EXIT_CODE if isinstance(exc, (GuardError, subprocess.TimeoutExpired)) else 2
    finally:
        signal.signal(signal.SIGTERM, prev_term)


if __name__ == "__main__":
    raise SystemExit(main())
