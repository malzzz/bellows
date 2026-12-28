"""One row per cell, paired raw differences and observed ranges. No token resampling."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from analyze import NS, audit, lines
from guard import ROOT, write

FIELDS = ["active", "gap", "late3", "late4", "long", "F", "G", "T", "goodput", "score"]


def schedule():
    import random
    from capture import SEED
    r = random.Random(SEED)
    for stage in ("ABC", "DEF"):
        for case in ("burst", "nemo"):
            order = r.sample(stage, 3)
            for block in range(3):
                for arm in order[block:]+order[:block]:
                    yield dict(case=case, arm=arm, block=block+1, swap=block == 1 and arm in "CD")


def difference(ids, other):
    return next((i for i, (a, b) in enumerate(zip(ids, other), 1) if a != b),
                0 if len(ids) == len(other) else min(len(ids), len(other))+1)


def flatten(result, forecasts):
    d = {k: v for k, v in result.items() if k not in ("roles", "worker_tps")}
    if "roles" not in result:
        return d
    for i, j in result["roles"].items():
        for k in ("slot", "jitter", "wait", "parse", "queue", "pending", "compute", "ttft", "client_ttft", "client_gap",
                  "gap", "arrival", "admission", "service", "prefill_end", "first", "kv_positions", "client_done", "wire_missing", "chunks", "pp", "end", "deferred", "worker"):
            d[f"{i}_{k}"] = j.get(k)
    if d["status"] != "valid":
        return d
    for key, tps in result["worker_tps"].items():
        d[key+"_tps"] = tps
    if d["mode"] == "mixed":
        d["gap"] = result["roles"][1]["gap"]
        for i in (3, 4):
            if i in result["roles"]:
                d[f"late{i}"] = result["roles"][i]["ttft"]
        if not d["trigger"]:
            row = forecasts.get((d["case"], d["arm"], d["n"]))
            if row is not None:
                plan = row["plan"]
                metrics = plan["metrics"]
                pred = dict(F=metrics["max_ttft_s"], G=metrics["max_gap_s"], T=metrics["end_s"],
                            score=plan["score_s"], goodput=plan["output_tps"])
                for w in plan["workers"]:
                    for e in w["emissions"]:
                        i = e["job"]
                        if i > 2:
                            pred[f"late{i}"] = e["first_s"] - row["jobs"][i-1]["arrival"]
                        elif i == 1:
                            pred["gap"] = e["max_gap_s"]
                        else:
                            pred["long"] = e["last_s"] - row["jobs"][i-1]["arrival"]
                for k, v in pred.items():
                    d[k+"_pred"] = v
                    d[k+"_resid"] = d[k] - v
    return d


def paired(results):
    by = defaultdict(dict)
    for r in results:
        if r["status"] == "valid" and r["mode"] == "mixed" and r["block"]:
            key = (r["case"], r["n"], r["trigger"], r["block"])
            if r["arm"] in by[key]:
                raise ValueError(f"duplicate {key} {r['arm']}")
            by[key][r["arm"]] = r
    for (case, n, trigger, block), arms in by.items():
        for a, b in ("BA", "CA", "CB", "CD", "DA", "EA", "FB", "FE", "FC", "EC",
                     ("P64", "S64"), ("L34", "A"), ("L34", "B"), ("L34", "E"),
                     ("L34", "F"), ("L34", "P64"), ("L34", "L3"),
                     ("L3", "A"), ("L3", "F"), ("L3", "P64")):
            if a in arms and b in arms:
                x, y = arms[a], arms[b]
                d = dict(case=case, n=n, trigger=trigger, block=block, effect=f"{a}-{b}", x=x["name"], y=y["name"])
                for k in FIELDS:
                    if k in x and k in y:
                        d[k] = x[k]-y[k]
                yield d


def save(file, rows):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def timeline(results):
    for r in results:
        if r["status"] != "valid":
            continue
        zero = r["t0"]
        emitted = []
        for i, role in r["roles"].items():
            for seq, (t, token) in enumerate(zip(role["commits"], role["ids"]), 1):
                emitted.append(dict(name=r["name"], job=i, worker=role["worker"], slot=role["slot"],
                                    seq=seq, token=token, host_ns=t, elapsed=(t-zero)/NS,
                                    gap=(t-role["commits"][seq-2])/NS if seq > 1 else None))
        yield from sorted(emitted, key=lambda e: e["host_ns"])


def compare(folders):
    forecasts = {}
    for source in ("arms", "smoke", "mid", "fine", "partial"):
        for row in lines(ROOT/f"{source}.jsonl"):
            forecasts[row["case"], row["arm"], row["jobs"][1]["prompt"]] = row
    results = []
    locations = {}
    builds = set()
    for folder in folders:
        m = json.loads((folder/"manifest.json").read_text())
        if m["arm"] == "map":
            continue
        builds.add((m["revision"], m["server"], m["seed"]))
        if len(builds) > 1:
            raise ValueError("compare only a single build and seed")
        if m["status"] == "running":
            raise ValueError(f"still running or interrupted: {folder}")
        r = audit(folder)
        results.append(r)
        locations[r["name"]] = folder
    results.sort(key=lambda r: r["utc"])
    released = None
    for r in results:
        folder = locations[r["name"]]
        meta = json.loads((folder/"manifest.json").read_text())
        if released and "idle" in meta:
            r["since_release"] = (meta["idle"]["t"]-released)/NS
        if "released" in meta:
            released = meta["released"]["t"]
        write(folder/"metrics.json", r)
    cells = [flatten(r, forecasts) for r in results]
    for i, cell in enumerate(cells):
        if cell["status"] != "valid" or cell["mode"] != "mixed":
            continue
        for other in results:
            if other["status"] != "valid" or cell["case"] != other["case"]:
                continue
            if other["mode"] == "mixed" and (cell["block"] != other["block"] or cell["trigger"] != other["trigger"]):
                continue
            if cell["n"] != other["n"] and (other["mode"] != "short" or 2048 in (cell["n"], other["n"])):
                continue
            name = other["name"]
            for j, role in other["roles"].items():
                here = results[i]["roles"][j]
                cell[f"div_{name}_{j}"] = difference(here["ids"], role["ids"])
                if other["mode"] == "short" and j > 2:
                    cell[f"delta_{name}_{j}"] = here["ttft"]-role["ttft"]
            if other["mode"] == "short":
                cell[f"delta_gap_{name}"] = cell["gap"]-other["roles"][1]["gap"]
            if other["mode"] == "long":
                cell[f"slowdown_{name}"] = cell["long"]/other["long"]-1
    save(ROOT/"cells.csv", cells)
    save(ROOT/"tokens.csv", list(timeline(results)))
    pairs = list(paired(cells))
    save(ROOT/"paired.csv", pairs)
    stats = defaultdict(list)
    for p in pairs:
        for k in FIELDS:
            if k in p:
                stats[p["case"], p["n"], p["trigger"], p["effect"], k].append(p[k])
    save(ROOT/"ranges.csv", [dict(case=c, n=n, trigger=t, effect=e, metric=k, blocks=len(v),
                                  low=min(v), median=median(v), high=max(v)) for (c,n,t,e,k),v in stats.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="*")
    p.add_argument("--all", action="store_true", help="audit all local measurements after workers exit")
    args = p.parse_args()
    if args.all:
        compare([p.parent for p in ROOT.glob("*/manifest.json")])
    elif args.folders:
        compare(args.folders)
    else:
        save(ROOT/"order.csv", list(schedule()))
