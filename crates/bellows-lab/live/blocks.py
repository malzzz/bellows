"""Execute selected warm blocks. Stop on any guard trip or invalid cell."""
import argparse
import time

from analyze import audit
from capture import lock, run
from compare import schedule
from guard import ROOT, check, sample, safety, write


def cooled(max_c=62):
    start = time.monotonic()
    check(0 < max_c <= 62, "cooldown target")
    while time.monotonic()-start < 1200:
        s = sample()
        safety(s)
        if max(s[k] for k in ("TG0D", "TG1D", "TG3D", "TG4D")) <= max_c and s["PDTR"] < (350 if max_c < 62 else 400):
            return time.monotonic()-start
        time.sleep(5)
    raise TimeoutError("cooldown")


def cell(name, case, arm, mode, n, block=0, swap=False, trace=True, trigger=False, max_c=62, short_warm=512, l34_opts=None):
    folder = ROOT/name
    check(not folder.exists(), "existing run")
    wait = cooled(max_c)
    print(time.asctime(), name, "cooldown", round(wait, 2), flush=True)
    try:
        run(folder, case, arm, mode, n, block, swap, trace, trigger, short_warm=short_warm, **(l34_opts or {}))
    finally:
        if (folder/"manifest.json").exists():
            write(folder/"cooldown.json", dict(seconds=wait, target=max_c))
            r = audit(folder)
            write(folder/"metrics.json", r)
            print(time.asctime(), {k: v for k, v in r.items() if k not in ("roles", "free")}, flush=True)
    check(r["status"] in ("valid", "off"), r["status"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["burst", "nemo"])
    p.add_argument("arms", help="subset of ABCDEF, filtered in seeded block order")
    p.add_argument("--blocks", default="123")
    p.add_argument("--n", default=131072, type=int, choices=[131072, 65536, 4096, 2048])
    p.add_argument("--trigger", action="store_true")
    p.add_argument("--cool-to", type=int, default=62)
    a = p.parse_args()
    check(bool(a.arms) and set(a.arms) <= set("ABCDEF") and set(a.blocks) <= set("123"), "bad plan")
    with lock():
        for r in schedule():
            if r["case"] == a.case and r["arm"] in a.arms and str(r["block"]) in a.blocks:
                label = f"{a.case[0]}{a.n}-{r['block']}{r['arm']}" + ("-trigger" if a.trigger else "")
                cell(label, mode="mixed", n=a.n, trigger=a.trigger, max_c=a.cool_to, **r)
