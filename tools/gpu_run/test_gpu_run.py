"""Unit and integration tests for tools/gpu_run/gpu_run.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from gpu_run.gpu_run import (  # noqa: E402
    GIB,
    GUARD_EXIT_CODE,
    GuardError,
    HostGpuLock,
    LockBusyError,
    SafetyConfig,
    check_exclusive,
    check_safety,
    detect_profile,
    parse_topology,
    probe_lock_status,
    resolve_pinning,
    run_guarded_command,
)


def _sample_healthy() -> dict:
    return {
        "PDTR": 380.0,
        "PSTR": 375.0,
        "PG0R": 95.0,
        "PG2R": 96.0,
        "TG0D": 52.0,
        "TG1D": 50.0,
        "TG2D": -1.0,
        "TG3D": 54.0,
        "TG4D": 51.0,
        "TG2P": 50.0,
        "TG3P": 51.0,
        "TG4P": 52.0,
        "TG6P": 53.0,
        "F0Ac": 500.0,
        "F1Ac": 520.0,
        "F2Ac": 510.0,
        "dies": {
            "4294970439": {
                "vramFreeBytes": 30 * GIB,
                "inUseVidMemoryBytes": 200_000_000,
                "Device Utilization %": 0,
            }
        },
    }


def _mock_topology() -> list[dict]:
    # Matches live MacPro7,1 L2 map: MTL0=0xc47 (headless, hive A), MTL1=0xc3e (display, hive A),
    # MTL2=0xc46 (headless, hive B), MTL3=0xc41 (headless, hive B).
    return [
        {
            "metal_index": 0,
            "id": str(0x100000C47),
            "id_int": 0x100000C47,
            "id_hex": "0x0000000100000c47",
            "peer": 4647982285908506405,
            "pci": "0x100000716",
            "display": 0,
            "budget": 32 * GIB,
            "name": "AMD Radeon Pro Vega II Duo",
        },
        {
            "metal_index": 1,
            "id": str(0x100000C3E),
            "id_int": 0x100000C3E,
            "id_hex": "0x0000000100000c3e",
            "peer": 4647982285908506405,
            "pci": "0x10000071a",
            "display": 1,
            "budget": 32 * GIB,
            "name": "AMD Radeon Pro Vega II Duo",
        },
        {
            "metal_index": 2,
            "id": str(0x100000C46),
            "id_int": 0x100000C46,
            "id_hex": "0x0000000100000c46",
            "peer": 9354473006829883129,
            "pci": "0x10000066a",
            "display": 0,
            "budget": 32 * GIB,
            "name": "AMD Radeon Pro Vega II Duo",
        },
        {
            "metal_index": 3,
            "id": str(0x100000C41),
            "id_int": 0x100000C41,
            "id_hex": "0x0000000100000c41",
            "peer": 9354473006829883129,
            "pci": "0x100000666",
            "display": 0,
            "budget": 32 * GIB,
            "name": "AMD Radeon Pro Vega II Duo",
        },
    ]


class TestSafetyAndTopology(unittest.TestCase):
    def test_safety_limits(self):
        base = _sample_healthy()
        check_safety(base)
        for bad in [
            {"PDTR": 1120.0},
            {"PSTR": 99.0},
            {"TG1D": 82.0},
            {"TG2D": 83.0},
            {"TG6P": 84.0},
            {"TG0D": -1.0},
            {"TG2D": float("nan")},
            {"F0Ac": 0.0},
        ]:
            with self.assertRaises(GuardError):
                check_safety({**base, **bad})

        low_vram = _sample_healthy()
        low_vram["dies"]["4294970439"]["vramFreeBytes"] = 2 * GIB
        with self.assertRaises(GuardError):
            check_safety(low_vram)

    def test_parse_topology_join_and_mismatch(self):
        hive_a_hex = (4647982285908506405).to_bytes(8, "little").hex()
        hive_b_hex = (9354473006829883129).to_bytes(8, "little").hex()
        ioreg = f"""
+-o GFX0@0  <class IOPCIDevice, id 0x100000716>
  "XGMI_HiveID" = <{hive_a_hex}>
  "XGMI_HiveSize" = 2
  +-o AMDRadeonX5000_AMDVega20GraphicsAccelerator, id 0x100000c47
+-o GFX0@0  <class IOPCIDevice, id 0x100000666>
  "XGMI_HiveID" = <{hive_b_hex}>
  "XGMI_HiveSize" = 2
  +-o AMDRadeonX5000_AMDVega20GraphicsAccelerator, id 0x100000c41
"""
        mon_map = (
            f"{0x100000C47} 4647982285908506405 0 {32 * GIB} AMD Radeon Pro Vega II Duo\n"
            f"{0x100000C41} 9354473006829883129 0 {32 * GIB} AMD Radeon Pro Vega II Duo\n"
        )
        topo = parse_topology(ioreg, mon_map, expected_dies=2)
        self.assertEqual(len(topo), 2)
        self.assertEqual(topo[0]["pci"], "0x100000716")
        self.assertEqual(topo[1]["id_hex"], "0x0000000100000c41")

        bad_map = f"{0x100000C47} 12345 0 {32 * GIB} AMD Radeon Pro Vega II Duo\n"
        with self.assertRaises(GuardError):
            parse_topology(ioreg, bad_map, expected_dies=1)

    def test_exclusive_descendants_allowed_external_blocked(self):
        ps_ok = """
  100   1 /usr/bin/python3
  200 100 /opt/bellows/llama-server
  300 200 /usr/bin/helper
  400   1 /sbin/launchd
"""
        check_exclusive({100}, ps_text=ps_ok)

        ps_bad = ps_ok + "  500   1 /Users/malzzz/repos/bellows/target/release/bellows-train\n"
        with self.assertRaises(GuardError):
            check_exclusive({100}, ps_text=ps_bad)

    def test_resolve_pinning_profiles_and_display_guard(self):
        topo = _mock_topology()

        self.assertEqual(detect_profile(["./target/release/bellows-train", "bench"]), "train")
        self.assertEqual(
            detect_profile(["env", "A=1", "B=2", "C=3", "D=4", "./target/release/bellows-train", "bench"]),
            "train",
        )
        self.assertEqual(detect_profile(["bellows-llama/build/bin/llama-bench"]), "llama")
        self.assertEqual(detect_profile(["/tmp/judge_harness"]), "metal")

        # llama single-die pins to non-display hive MTL3 (0xc41)
        prof, dies, env_set, env_unset = resolve_pinning("auto", topo, ["llama-bench"])
        self.assertEqual(prof, "llama")
        self.assertEqual(dies, [3])
        self.assertEqual(env_set["GGML_METAL_DEVICE_INDEX"], "3")
        self.assertEqual(env_set["BELLOWS_GPU_REGISTRY_ID"], "0x0000000100000c41")
        self.assertIn("GGML_METAL_DEVICES", env_unset)

        # llama TP2 and TP4
        _, dies2, env2, _ = resolve_pinning("llama", topo, ["llama-server"], dies_override=[2, 3])
        self.assertEqual(dies2, [2, 3])
        self.assertEqual(env2["GGML_METAL_DEVICE_LIST"], "2,3")

        _, dies4, env4, _ = resolve_pinning("llama", topo, ["llama-server"], dies_override=[0, 1, 2, 3])
        self.assertEqual(dies4, [0, 1, 2, 3])
        self.assertEqual(env4["GGML_METAL_DEVICES"], "4")

        # train single-die pins to headless DiscreteGpu(0) = 0xc47
        prof_t, dies_t, env_t, _ = resolve_pinning("auto", topo, ["bellows-train", "bench"])
        self.assertEqual(prof_t, "train")
        self.assertEqual(dies_t, [0])
        self.assertEqual(env_t["BELLOWS_TRAIN_GPU_INDEX"], "0")
        self.assertEqual(env_t["BELLOWS_GPU_REGISTRY_ID"], "0x0000000100000c47")

        # Refuse single-die pin to display die unless --allow-display
        with self.assertRaises(GuardError):
            resolve_pinning("llama", topo, ["llama-bench"], dies_override=[1], allow_display=False)
        _, dies_disp, _, _ = resolve_pinning(
            "llama", topo, ["llama-bench"], dies_override=[1], allow_display=True
        )
        self.assertEqual(dies_disp, [1])

        # Exact registry ID override
        _, dies_reg, env_reg, _ = resolve_pinning(
            "metal", topo, ["judge_harness"], registry_override="0x0000000100000c46"
        )
        self.assertEqual(dies_reg, [2])
        self.assertEqual(env_reg["BELLOWS_METAL_REGISTRY_ID"], "0x0000000100000c46")


class TestHostLockAndWatchdog(unittest.TestCase):
    def test_cross_process_flock_contention_and_queueing(self):
        with tempfile.TemporaryDirectory() as td:
            lock_file = Path(td) / "test-gpu.lock"
            # Spawn a child process that holds the flock for 1.0s
            holder_code = (
                "import sys, time; from pathlib import Path; "
                f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
                "from gpu_run.gpu_run import HostGpuLock; "
                f"lock = HostGpuLock(Path({str(lock_file)!r}), owner_meta={{'profile': 'test', 'cmd': 'sleep'}}); "
                "lock.__enter__(); print('LOCKED', flush=True); time.sleep(0.8); lock.__exit__(None, None, None)"
            )
            p = subprocess.Popen(
                [sys.executable, "-c", holder_code],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                assert p.stdout is not None
                line = p.stdout.readline().strip()
                self.assertEqual(line, "LOCKED")

                st = probe_lock_status(lock_file)
                self.assertTrue(st["locked"])
                self.assertEqual(st["owner"]["profile"], "test")

                # Non-blocking acquisition must fail immediately
                with self.assertRaises(LockBusyError) as ctx:
                    with HostGpuLock(lock_file, no_wait=True):
                        pass
                self.assertIn("profile=test", str(ctx.exception))

                # Blocking acquisition must wait cleanly until child releases
                t0 = time.monotonic()
                with HostGpuLock(lock_file, wait_timeout=5.0, log_fn=lambda _: None) as lk:
                    self.assertGreaterEqual(lk.wait_secs, 0.2)
                self.assertLess(time.monotonic() - t0, 4.0)
            finally:
                if p.stdout is not None:
                    p.stdout.close()
                p.wait(timeout=5)

            self.assertFalse(probe_lock_status(lock_file)["locked"])

    def test_watchdog_kills_child_on_mock_safety_trip(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Build a mock monitor script that reports healthy idle first, then trips thermal 85 C!
            state_file = td_path / "count.txt"
            state_file.write_text("0", encoding="utf-8")
            fake_mon = td_path / "fake_monitor"
            fake_mon.write_text(
                f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
if len(sys.argv) == 2 and sys.argv[1] == "map":
    print("{0x100000C41} 9354473006829883129 0 {32 * GIB} AMD Radeon Pro Vega II Duo")
    sys.exit(0)
p = Path({str(state_file)!r})
n = int(p.read_text()) + 1
p.write_text(str(n))
temp = 55.0 if n <= 2 else 86.0
sample = {{
    "PDTR": 350.0, "PSTR": 350.0, "PG0R": 90.0, "PG2R": 90.0,
    "TG0D": temp, "TG1D": 50.0, "TG2D": -1.0, "TG3D": 52.0, "TG4D": 51.0,
    "TG2P": 50.0, "TG3P": 51.0, "TG4P": 52.0, "TG6P": 53.0,
    "F0Ac": 500.0, "F1Ac": 500.0, "F2Ac": 500.0,
    "dies": {{"{0x100000C41}": {{"vramFreeBytes": {30 * GIB}, "inUseVidMemoryBytes": 100000000, "Device Utilization %": 0}}}}
}}
print(json.dumps(sample))
""",
                encoding="utf-8",
            )
            os.chmod(fake_mon, 0o755)

            summary_path = td_path / "summary.json"
            rc, summary = run_guarded_command(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                profile="llama",
                lock_path=td_path / "gpu.lock",
                expected_dies=1,
                poll_interval=0.1,
                release_timeout=0.0,
                allow_existing_gpu=True,
                summary_json=summary_path,
                monitor_bin=fake_mon,
                safety_cfg=SafetyConfig(max_temp_c=82.0),
            )
            self.assertEqual(rc, GUARD_EXIT_CODE)
            self.assertEqual(summary["status"], "quarantine")
            self.assertIn("temperature guard", summary["guard_failure"])
            self.assertGreaterEqual(summary["peak_temp_c"], 86.0)
            saved = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["exit_code"], GUARD_EXIT_CODE)

    def test_unrecovered_release_quarantines_run(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            state = td_path / "n.txt"
            state.write_text("0", encoding="utf-8")
            fake_mon = td_path / "fake_monitor"
            fake_mon.write_text(
                f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
if len(sys.argv) == 2 and sys.argv[1] == "map":
    print("{0x100000C41} 9354473006829883129 0 {32 * GIB} AMD Radeon Pro Vega II Duo")
    sys.exit(0)
p = Path({str(state)!r})
n = int(p.read_text()) + 1
p.write_text(str(n))
in_use = 100_000_000 if n == 1 else 4 * {GIB}
pwr = 350.0 if n == 1 else 620.0
print(json.dumps({{
    "PDTR": pwr, "PSTR": pwr, "PG0R": 90.0, "PG2R": 90.0,
    "TG0D": 55.0, "TG1D": 55.0, "TG2D": -1.0, "TG3D": 55.0, "TG4D": 55.0,
    "TG2P": 55.0, "TG3P": 55.0, "TG4P": 55.0, "TG6P": 55.0,
    "F0Ac": 500.0, "F1Ac": 500.0, "F2Ac": 500.0,
    "dies": {{"{0x100000C41}": {{"vramFreeBytes": {28 * GIB}, "inUseVidMemoryBytes": in_use, "Device Utilization %": 0}}}}
}}))
""",
                encoding="utf-8",
            )
            os.chmod(fake_mon, 0o755)
            rc, summary = run_guarded_command(
                [sys.executable, "-c", "pass"],
                profile="llama",
                lock_path=td_path / "gpu.lock",
                expected_dies=1,
                poll_interval=0.1,
                release_timeout=0.3,
                allow_existing_gpu=True,
                monitor_bin=fake_mon,
            )
            self.assertEqual(rc, GUARD_EXIT_CODE)
            self.assertEqual(summary["status"], "quarantine")
            self.assertFalse(summary["released_ok"])
            self.assertIn("did not recover", summary["guard_failure"])

    def test_sigterm_mid_run_kills_process_group_and_cleans_owner(self):
        import signal as sig_mod

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_file = td_path / "shared.lock"
            gpid_file = td_path / "gpid.txt"
            summary_file = td_path / "summary.json"
            fake_mon = td_path / "fake_monitor"
            fake_mon.write_text(
                f"""#!/usr/bin/env python3
import json, sys
if len(sys.argv) == 2 and sys.argv[1] == "map":
    print("{0x100000C41} 9354473006829883129 0 {32 * GIB} AMD Radeon Pro Vega II Duo")
    sys.exit(0)
print(json.dumps({{
    "PDTR": 350.0, "PSTR": 350.0, "PG0R": 90.0, "PG2R": 90.0,
    "TG0D": 55.0, "TG1D": 55.0, "TG2D": -1.0, "TG3D": 55.0, "TG4D": 55.0,
    "TG2P": 55.0, "TG3P": 55.0, "TG4P": 55.0, "TG6P": 55.0,
    "F0Ac": 500.0, "F1Ac": 500.0, "F2Ac": 500.0,
    "dies": {{"{0x100000C41}": {{"vramFreeBytes": {28 * GIB}, "inUseVidMemoryBytes": 100000000, "Device Utilization %": 0}}}}
}}))
""",
                encoding="utf-8",
            )
            os.chmod(fake_mon, 0o755)
            runner_code = (
                "import sys; from pathlib import Path; "
                f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
                "from gpu_run.gpu_run import run_guarded_command; "
                "rc, _ = run_guarded_command("
                f"['/bin/sh', '-c', 'sleep 30 & echo $! > {gpid_file}; wait'], "
                f"profile='llama', lock_path=Path({str(lock_file)!r}), expected_dies=1, "
                f"poll_interval=0.1, release_timeout=0.0, allow_existing_gpu=True, "
                f"summary_json=Path({str(summary_file)!r}), monitor_bin=Path({str(fake_mon)!r})); "
                "sys.exit(rc)"
            )
            proc = subprocess.Popen([sys.executable, "-c", runner_code], stderr=subprocess.PIPE, text=True)
            try:
                t0 = time.monotonic()
                while not gpid_file.exists() and time.monotonic() - t0 < 5.0:
                    time.sleep(0.05)
                self.assertTrue(gpid_file.exists())
                gpid = int(gpid_file.read_text(encoding="utf-8").strip())

                t_sig = time.monotonic()
                proc.send_signal(sig_mod.SIGTERM)
                rc = proc.wait(timeout=5.0)
                dt = time.monotonic() - t_sig
                stderr = proc.stderr.read() if proc.stderr else ""
                self.assertEqual(rc, 128 + sig_mod.SIGTERM, f"unexpected rc={rc} stderr={stderr}")
                self.assertLess(dt, 2.0, f"SIGTERM handler stalled {dt:.2f}s")
                self.assertTrue(summary_file.exists())
                saved_sum = json.loads(summary_file.read_text(encoding="utf-8"))
                self.assertEqual(saved_sum["status"], "interrupted")
                self.assertFalse(Path(str(lock_file) + ".owner.json").exists())
                self.assertFalse(probe_lock_status(lock_file)["locked"])

                time.sleep(0.1)
                with self.assertRaises(ProcessLookupError):
                    os.kill(gpid, 0)
            finally:
                if proc.stderr is not None:
                    proc.stderr.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_wait_cool_timeout_and_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_file = td_path / "cool.lock"
            hot_mon = td_path / "hot_monitor"
            hot_mon.write_text(
                f"""#!/usr/bin/env python3
import json
print(json.dumps({{
    "PDTR": 340.0, "PSTR": 340.0, "PG0R": 90.0, "PG2R": 90.0,
    "TG0D": 72.0, "TG1D": 65.0, "TG2D": -1.0, "TG3D": 64.0, "TG4D": 63.0,
    "TG2P": 60.0, "TG3P": 61.0, "TG4P": 62.0, "TG6P": 63.0,
    "F0Ac": 600.0, "F1Ac": 600.0, "F2Ac": 600.0,
    "dies": {{"{0x100000C41}": {{"vramFreeBytes": {28 * GIB}, "inUseVidMemoryBytes": 100000000, "Device Utilization %": 0}}}}
}}))
""",
                encoding="utf-8",
            )
            os.chmod(hot_mon, 0o755)

            cli_code = (
                "import sys; from pathlib import Path; "
                f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
                "import gpu_run.gpu_run as gr; "
                f"gr.ensure_monitor_binary = lambda *a, **k: Path({str(hot_mon)!r}); "
                f"sys.exit(gr.main(['wait-cool', '--cool-to', '62.0', '--timeout', '0.25', '--lock-file', {str(lock_file)!r}]))"
            )
            res = subprocess.run(
                [sys.executable, "-c", cli_code],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            self.assertEqual(res.returncode, GUARD_EXIT_CODE, f"stderr={res.stderr}")
            self.assertIn("cooldown timeout", res.stderr)
            self.assertFalse(Path(str(lock_file) + ".owner.json").exists())
            self.assertFalse(probe_lock_status(lock_file)["locked"])

            # Cooling monitor that drops from 70 C on sample 1 to 58 C on sample 2 must succeed cleanly.
            state_file = td_path / "cool_n.txt"
            state_file.write_text("0", encoding="utf-8")
            cooling_mon = td_path / "cooling_monitor"
            cooling_mon.write_text(
                f"""#!/usr/bin/env python3
import json
from pathlib import Path
p = Path({str(state_file)!r})
n = int(p.read_text()) + 1
p.write_text(str(n))
temp = 70.0 if n == 1 else 58.0
print(json.dumps({{
    "PDTR": 300.0, "PSTR": 300.0, "PG0R": 85.0, "PG2R": 85.0,
    "TG0D": temp, "TG1D": 55.0, "TG2D": -1.0, "TG3D": 55.0, "TG4D": 55.0,
    "TG2P": 55.0, "TG3P": 55.0, "TG4P": 55.0, "TG6P": 55.0,
    "F0Ac": 550.0, "F1Ac": 550.0, "F2Ac": 550.0,
    "dies": {{"{0x100000C41}": {{"vramFreeBytes": {28 * GIB}, "inUseVidMemoryBytes": 100000000, "Device Utilization %": 0}}}}
}}))
""",
                encoding="utf-8",
            )
            os.chmod(cooling_mon, 0o755)
            cli_ok = (
                "import sys; from pathlib import Path; "
                f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
                "import gpu_run.gpu_run as gr; "
                f"gr.ensure_monitor_binary = lambda *a, **k: Path({str(cooling_mon)!r}); "
                f"sys.exit(gr.main(['wait-cool', '--cool-to', '62.0', '--timeout', '5.0', '--lock-file', {str(lock_file)!r}]))"
            )
            res_ok = subprocess.run(
                [sys.executable, "-c", cli_ok],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            self.assertEqual(res_ok.returncode, 0, f"stderr={res_ok.stderr}")
            self.assertIn("Cooled:", res_ok.stdout)
            self.assertFalse(Path(str(lock_file) + ".owner.json").exists())
            self.assertFalse(probe_lock_status(lock_file)["locked"])

    def test_wait_cool_sigterm_cleans_owner_and_exits_143(self):
        import signal as sig_mod

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_file = td_path / "cool_sig.lock"
            owner_file = Path(str(lock_file) + ".owner.json")
            hot_mon = td_path / "hot_monitor"
            hot_mon.write_text(
                f"""#!/usr/bin/env python3
import json
print(json.dumps({{
    "PDTR": 340.0, "PSTR": 340.0, "PG0R": 90.0, "PG2R": 90.0,
    "TG0D": 74.0, "TG1D": 65.0, "TG2D": -1.0, "TG3D": 64.0, "TG4D": 63.0,
    "TG2P": 60.0, "TG3P": 61.0, "TG4P": 62.0, "TG6P": 63.0,
    "F0Ac": 600.0, "F1Ac": 600.0, "F2Ac": 600.0,
    "dies": {{"{0x100000C41}": {{"vramFreeBytes": {28 * GIB}, "inUseVidMemoryBytes": 100000000, "Device Utilization %": 0}}}}
}}))
""",
                encoding="utf-8",
            )
            os.chmod(hot_mon, 0o755)

            cli_code = (
                "import sys; from pathlib import Path; "
                f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
                "import gpu_run.gpu_run as gr; "
                f"gr.ensure_monitor_binary = lambda *a, **k: Path({str(hot_mon)!r}); "
                f"sys.exit(gr.main(['wait-cool', '--cool-to', '62.0', '--timeout', '30.0', '--lock-file', {str(lock_file)!r}]))"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", cli_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                t0 = time.monotonic()
                while not owner_file.exists() and time.monotonic() - t0 < 5.0:
                    time.sleep(0.05)
                self.assertTrue(owner_file.exists(), "wait-cool did not acquire lock / create .owner.json")
                st = probe_lock_status(lock_file)
                self.assertTrue(st["locked"])
                self.assertEqual(st["owner"]["profile"], "wait-cool")

                # Wait briefly so wait-cool is inside the cooldown loop, then send SIGTERM.
                time.sleep(0.15)
                t_sig = time.monotonic()
                proc.send_signal(sig_mod.SIGTERM)
                rc = proc.wait(timeout=5.0)
                dt = time.monotonic() - t_sig
                stderr = proc.stderr.read() if proc.stderr else ""
                self.assertEqual(rc, 128 + sig_mod.SIGTERM, f"expected 143, got rc={rc} stderr={stderr}")
                self.assertLess(dt, 2.0, f"SIGTERM during wait-cool stalled {dt:.2f}s")
                self.assertFalse(owner_file.exists(), ".owner.json leaked after SIGTERM in wait-cool")
                self.assertFalse(probe_lock_status(lock_file)["locked"])
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_sigterm_while_waiting_for_busy_lock_exits_143_and_preserves_holder(self):
        import signal as sig_mod

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_file = td_path / "busy.lock"
            owner_file = Path(str(lock_file) + ".owner.json")
            with HostGpuLock(lock_file, owner_meta={"profile": "holder", "cmd": "hold"}):
                # Short wait_timeout must return quickly without oversleeping.
                t_short = time.monotonic()
                with self.assertRaises(LockBusyError):
                    with HostGpuLock(lock_file, wait_timeout=0.05, log_fn=lambda _: None):
                        pass
                self.assertLess(time.monotonic() - t_short, 0.25)

                # Spawn a waiter via CLI wait-cool and send SIGTERM while blocked on flock.
                cli_code = (
                    "import sys; from pathlib import Path; "
                    f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
                    "import gpu_run.gpu_run as gr; "
                    "gr.ensure_monitor_binary = lambda *a, **k: Path('/bin/true'); "
                    f"sys.exit(gr.main(['wait-cool', '--cool-to', '62.0', '--wait-timeout', '30.0', '--lock-file', {str(lock_file)!r}]))"
                )
                proc = subprocess.Popen(
                    [sys.executable, "-c", cli_code],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    time.sleep(0.25)
                    t_sig = time.monotonic()
                    proc.send_signal(sig_mod.SIGTERM)
                    rc = proc.wait(timeout=5.0)
                    dt = time.monotonic() - t_sig
                    self.assertEqual(rc, 128 + sig_mod.SIGTERM)
                    self.assertLess(dt, 2.0)
                    # Original holder's owner metadata must remain intact.
                    self.assertTrue(owner_file.exists())
                    st = probe_lock_status(lock_file)
                    self.assertTrue(st["locked"])
                    self.assertEqual(st["owner"]["profile"], "holder")
                finally:
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    unittest.main()
