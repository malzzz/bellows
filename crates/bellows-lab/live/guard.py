"""One MacPro7,1 cell. Sampling never enumerates Metal while workers are up."""
import http.client
import fcntl
import signal
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time

ROOT = Path("runs/l2")
MON = ROOT / "monitor"
SERVER = ROOT / "build/bin/llama-server"
GIB = 1 << 30
now = time.monotonic_ns
THERMAL = ("TG0D", "TG1D", "TG3D", "TG4D", "TG2P", "TG3P", "TG4P", "TG6P")


def lock():
    file = (ROOT/"lock").open("a")
    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    return file


def check(test, message):
    if not test:
        raise ValueError(message)


def write(file, obj):
    file.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read(cmd, timeout=2):
    return subprocess.check_output(cmd, text=True, timeout=timeout)


def topology():
    pci = {}
    for block in read(["ioreg", "-r", "-l", "-w", "0", "-n", "GFX0"], 8).split("+-o GFX0@0")[1:]:
        hive = re.search(r'"XGMI_HiveID" = <(\w+)>', block)
        ids = set(re.findall(r'AMDVega20GraphicsAccelerator, id (0x\w+)', block))
        if hive and len(ids) == 1 and '"XGMI_HiveSize" = 2' in block:
            pci[int(ids.pop(), 16)] = (re.search(r'id (0x\w+)', block)[1],
                                      int.from_bytes(bytes.fromhex(hive[1]), "little"))
    mapping = []
    for line in read([MON, "map"], 8).splitlines():
        rid, peer, display, budget, name = line.split(maxsplit=4)
        slot, hive = pci[int(rid)]
        check(name == "AMD Radeon Pro Vega II Duo" and int(peer) == hive != 0, line)
        mapping.append(dict(id=rid, peer=int(peer), pci=slot, display=int(display), budget=int(budget)))
    check(len(mapping) == len({d["id"] for d in mapping}) == 4, "ambiguous devices")
    a, b, c, d = [x["peer"] for x in mapping]
    check(a == b != c == d and sum(x["display"] for x in mapping) == 1, "unexpected hives/display")
    return mapping


def sample():
    s = json.loads(read([MON], 1))
    s["t"] = now()
    return s


def safety(s):
    for k in ("PDTR", "PSTR", "PG0R", "PG2R", *THERMAL, "F0Ac", "F1Ac", "F2Ac"):
        check(math.isfinite(s[k]) and s[k] > 0, f"missing {k}")
    check(100 < min(s["PDTR"], s["PSTR"]) and max(s["PDTR"], s["PSTR"]) < 1120, "rail guard")
    check(max(s[k] for k in (*THERMAL, "TG2D")) < 82, "temperature guard")
    for d in s["dies"].values():
        check(d["vramFreeBytes"] >= 2.25 * GIB, "VRAM guard")
        check(d["inUseVidMemoryBytes"] >= 0 and d["Device Utilization %"] >= 0, "missing ioreg")


def exclusive(children):
    owned = {p.pid for p in children}
    for line in read(["ps", "-axo", "pid=,comm="]).splitlines():
        pid, proc = line.split(maxsplit=1)
        if int(pid) not in owned:
            check(not re.search(r"^(bellows-|llama-|test-(metal|backend)|ollama|mlx_|tosh-|train$|blender|lm studio)", Path(proc).name, re.I),
                  "other workload " + proc)


def request(port, url, payload=None, timeout=3):
    with_connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        start = now()
        with_connection.request("GET" if body is None else "POST", url, body, {"Content-Type": "application/json"})
        response = with_connection.getresponse()
        result = response.read()
        end = now()
        if response.status == 503:
            raise ConnectionRefusedError()
        check(response.status == 200, f"{url} HTTP {response.status}")
        return json.loads(result), (start, int(response.getheader("X-Lab-Ns", 0)), end)
    finally:
        with_connection.close()


def sync(port, trace):
    times = [request(port, "/health")[1] for _ in range(5)]
    if trace:
        check(all(a <= b <= c for a, b, c in times), "different clock epochs")
        check(min(c - a for a, _, c in times) < 5_000_000, "clock bracket too wide")
    return times


class Guard:
    def __init__(self, folder, meta):
        self.folder, self.meta = folder, meta
        self.children = []
        self.launch_lock = threading.Lock()
        self.allowed = set()
        self.stop = threading.Event()
        self.failure = None
        self.watch = threading.Thread(target=self.monitor, daemon=True)

    def used(self, s):
        return [s["dies"][d["id"]]["inUseVidMemoryBytes"] for d in self.map]

    def delta(self, s):
        return [b - a for a, b in zip(self.used(self.idle), self.used(s))]

    def __enter__(self):
        exclusive([])
        self.map = self.meta["devices"] = topology()
        for _ in range(3):
            self.idle = self.meta["idle"] = sample()
            safety(self.idle)
            for i, d in enumerate(self.map):
                stat = self.idle["dies"][d["id"]]
                check(stat["Device Utilization %"] <= (15 if d["display"] else 3), "GPU busy")
                check(self.used(self.idle)[i] < (3 if d["display"] else 0.75)*GIB, "GPU occupied")
            time.sleep(.5)
        self.watch.start()
        return self

    def monitor(self):
        try:
            last = now()
            with (self.folder / "power.jsonl").open("x", buffering=1) as log:
                while not self.stop.is_set():
                    s = sample()
                    print(json.dumps(s), file=log)
                    safety(s)
                    check(s["t"] - last < 2_000_000_000, "sampling gap")
                    last = s["t"]
                    with self.launch_lock:
                        exclusive(self.children)
                        for worker in self.meta.get("workers", []):
                            if "pid" not in worker or "sync" in worker:
                                continue
                            log_path = self.folder / (worker["name"] + ".log")
                            with log_path.open("rb") as f:
                                lines = re.findall(rb"LAB_REGISTRY (\d+) (\d+)\n", f.read(65536))
                            expected = [self.map[i]["id"] for i in worker["dies"]]
                            for j, (logical, rid) in enumerate(lines):
                                check(int(logical) == j and rid.decode() == expected[j], "startup registry mismatch")
                    for i, diff in enumerate(self.delta(s)):
                        if i not in self.allowed:
                            check(diff < .35*GIB, "unexpected die use")
                    self.stop.wait(.35)
        except Exception as e:
            self.failure = str(e)
            for p in self.children:
                if p.poll() is None:
                    p.kill()

    def verify(self):
        check(not self.failure and self.watch.is_alive(), self.failure or "monitor stopped")
        s = sample()
        safety(s)
        for p, worker in zip(self.children, self.meta["workers"]):
            check(p.poll() is None, "worker exited")
            text = (self.folder / (worker["name"] + ".log")).read_text(errors="replace")
            actual = re.findall(r'LAB_REGISTRY (\d+) (\d+)', text)
            expected = [(str(j), self.map[i]["id"]) for j, i in enumerate(worker["dies"])]
            check(actual == expected, f"registry {actual} != {expected}")
            check(all(self.delta(s)[i] > 2*GIB for i in worker["dies"]), "missing VRAM delta")
            check(not re.search("fell back to the generic butterfly|failed to find free space", text), "backend retry")
        for i, diff in enumerate(self.delta(s)):
            check(i in self.allowed or diff < .35*GIB, "unexpected mapping")
        self.meta.setdefault("verified", []).append(s)

    def launch(self, name, dies, slots, ctx, model, share, priority, trace, timeout, extra_env=None):
        check(dies in ([0, 1], [2, 3], [0, 1, 2, 3]), "unsupported layout")
        check(not self.allowed.intersection(dies), "overlap")
        if self.children:
            check(self.meta["arm"] == "C" and len(self.children) == 1, "isolation only")
            self.verify()
        exclusive(self.children)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = dict(TOSH_PREFILL_SHARE=str(share), TOSH_PREFIX_COPY="0", TOSH_LAB_REGISTRY="1",
                   TOSH_LAB_PRIORITY=str(int(priority)), TOSH_MGPU_TRACE="1", TOSH_MOE_PROFILE="1")
        if extra_env:
            env.update({str(k): str(v) for k, v in extra_env.items()})
        if trace:
            env["TOSH_LAB_TRACE"] = str(self.folder / (name + ".csv"))
        if len(dies) == 4:
            env["GGML_METAL_DEVICES"] = "4"
        else:
            env["GGML_METAL_DEVICE_LIST"] = ",".join(map(str, dies))
        cmd = [str(SERVER), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "-sm", "tensor", "-ts", ",".join(["1"]*len(dies)), "-ngl", "99", "-fa", "1",
               "-ctxcp", "0", "-np", str(slots), "-c", str(ctx), "-b", "1024", "-ub", "512",
               "-ctk", "f16", "-ctv", "f16", "-cb", "-kvu", "--cache-ram", "0", "-sps", "0",
               "--cache-reuse", "0", "--no-context-shift", "--no-mmproj", "--spec-type", "none",
               "--threads-http", "8", "-t", "6", "--fit", "off", "--timeout", str(timeout)]
        if name == "diagnostic":
            env["GGML_SCHED_DEBUG"] = "1"
            cmd += ["-lv", "4"]
        log = self.folder / (name + ".log")
        w = dict(name=name, dies=dies, port=port, cmd=cmd, env=env, slots=slots, ctx=ctx)
        self.meta.setdefault("workers", []).append(w)
        self.allowed.update(dies)
        with self.launch_lock, log.open("xb") as out:
            check(not self.failure and self.watch.is_alive(), self.failure or "monitor stopped")
            p = subprocess.Popen(cmd, env={k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR") if k in os.environ} | env,
                                 stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.children.append(p)
            w["pid"] = p.pid
        write(self.folder / "manifest.json", self.meta)
        start = time.monotonic()
        while True:
            check(not self.failure and p.poll() is None, self.failure or f"startup {p.returncode}")
            check(time.monotonic() - start < 300, "load deadline")
            try:
                w["sync"] = sync(port, trace)
                break
            except (ConnectionError, TimeoutError):
                time.sleep(.2)
        self.verify()
        props, _ = request(port, "/props")
        w["limit"] = props["default_generation_settings"]["n_ctx"]
        check(props["total_slots"] == slots, "slots")
        check(len(request(port, "/slots")[0]) == slots, "slot count")
        return w

    def __exit__(self, *_):
        for p in reversed(self.children):
            if p.poll() is None:
                p.terminate()
        for p in self.children:
            try:
                p.wait(12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self.stop.set()
        self.watch.join(4)
        self.meta["exit"] = [p.returncode for p in self.children]
        for _ in range(45):
            time.sleep(1)
            s = self.meta["released"] = sample()
            if max(self.delta(s)) < .35*GIB and max(s["PSTR"], s["PDTR"]) < 500:
                break
        else:
            self.failure = self.failure or "memory/power did not recover"
        if self.failure:
            self.meta["quarantine"] = self.failure
            raise RuntimeError(self.failure)
        check(all(p.returncode in (0, -15) for p in self.children), "worker exit")
