"""Audit raw native streams against server commits, then compare complete cells."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json
import math

from guard import GIB, THERMAL, check, write

NS = 1_000_000_000


def gaps(ts, lo=None, hi=None):
    # Retain the whole interval crossing either edge, without clipping.
    return max(((y-x)/NS for x, y in zip(ts, ts[1:])
                if lo is None or (x < hi and y > lo)), default=None)


def overlap(active, lo, hi, late):
    check(lo < hi and active[0] < lo < active[-1], "active overlap")
    check(all(lo < t < hi for t in late), "late overlap")
    return gaps(active, lo, hi)


def clock(samples):
    check(bool(samples) and all(a <= b <= c for a, b, c in samples), "clock offset")
    return min(c-a for a, b, c in samples)/NS


def _env_truthy(val):
    if val is None or val == "":
        return False
    return str(val).strip().lower() not in ("0", "false", "off", "no")


def _worker_l34_info(worker):
    env = worker.get("env", {})
    if _env_truthy(env.get("TOSH_LAB_L34_DISABLE")):
        return dict(active=False, budget_ms=0.0, shape_snap=False, isolate_short=False, priority=0)
    raw_budget = env.get("TOSH_LAB_BUDGET_MS", "")
    try:
        budget_ms = float(raw_budget) if raw_budget != "" else 0.0
    except ValueError:
        budget_ms = 0.0
    if not (math.isfinite(budget_ms) and budget_ms > 0.0):
        budget_ms = 0.0
    raw_prio = env.get("TOSH_LAB_PRIORITY", "")
    if raw_prio != "":
        try:
            prio = max(0, int(raw_prio))
        except ValueError:
            prio = 0
    else:
        prio = 2 if budget_ms > 0.0 else 0
    if env.get("TOSH_LAB_ISOLATE_SHORT", "") != "":
        isolate = _env_truthy(env["TOSH_LAB_ISOLATE_SHORT"])
    else:
        isolate = budget_ms > 0.0 or prio >= 2
    if env.get("TOSH_LAB_SHAPE_SNAP", "") != "":
        shape_snap = _env_truthy(env["TOSH_LAB_SHAPE_SNAP"])
    else:
        shape_snap = budget_ms > 0.0
    active = budget_ms > 0.0 or prio >= 2 or isolate
    return dict(active=active, budget_ms=budget_ms, shape_snap=shape_snap, isolate_short=isolate, priority=prio)


def read_server(file, worker, meta_out=None):
    arrivals, tasks, log = {}, {}, defaultdict(list)
    batch = None
    settings = capacity = False
    n_batch = int(worker.get("n_batch", 1024))
    n_ubatch = int(worker.get("n_ubatch", 512))
    share = int(worker["env"]["TOSH_PREFILL_SHARE"])
    max_chunk = min(n_batch, n_ubatch, share) if share > 0 else min(n_batch, n_ubatch)
    l34 = _worker_l34_info(worker)
    l34_init = None
    cur_rung = None
    l34_steps = []
    mixed_prompt_batches = 0
    for row in csv.reader(file):
        raw, event, task, slot, a, b = row
        t, task, slot, a, b = map(int, (raw, task, slot, a, b))
        if event == "settings":
            settings = True
            check((task, slot, a, b) == (n_batch, n_ubatch, share, 1), "effective settings")
        elif event == "capacity":
            capacity = True
            check((task, slot, b) == (worker["ctx"], worker["limit"], worker["slots"]) and slot <= a, "capacity")
        elif event == "l34_init":
            check(batch is None, "l34_init inside batch")
            check(l34["active"] and l34_init is None, "unexpected l34_init")
            expected_budget = int(math.floor(l34["budget_ms"] + 0.5))
            check(a == expected_budget and 0 < b <= max_chunk, "bad l34_init")
            l34_init = (t, a, b)
            cur_rung = b
        elif event == "l34_step":
            check(batch is None, "l34_step inside batch")
            check(l34["active"] and l34["budget_ms"] > 0.0 and l34_init is not None, "unexpected l34_step")
            check(a >= 0 and 0 < b <= max_chunk, "bad l34_step")
            l34_steps.append((t, a, b))
            cur_rung = b
        elif event == "arrival":
            check(a not in arrivals, "duplicate arrival")
            arrivals[a] = t
        elif event == "request":
            tasks[task] = a
            log[a].append(("arrival", arrivals[a], -1, 0, 0))
        elif event == "begin":
            check(batch is None, "nested batch")
            batch, start, rows = [], t, a
        elif event in ("prompt", "decode"):
            batch.append((task, event, slot, a, b))
        elif event == "end":
            check(a == 0 and sum(r[3] for r in batch) == rows <= n_batch, "batch failure")
            kinds = [r[1] for r in batch]
            check(kinds == sorted(kinds), "decode must precede prompt")
            prompt_rows = [r for r in batch if r[1] == "prompt"]
            if len({r[0] for r in prompt_rows}) > 1:
                mixed_prompt_batches += 1
            if len({r[0] for r in batch}) > 1:
                prompt_sum = sum(r[3] for r in prompt_rows)
                if l34["active"] and l34["budget_ms"] > 0.0:
                    check(cur_rung is not None, "missing l34_init")
                    decode_rows = [r for r in batch if r[1] == "decode"]
                    n_decode = sum(r[3] for r in decode_rows)
                    decode_unit_rows = bool(decode_rows) and all(r[3] == 1 for r in decode_rows)
                    check(cur_rung <= max_chunk, "rung exceeds max_chunk")
                    room = n_batch - n_decode
                    if l34["shape_snap"] and 0 < n_decode < n_ubatch:
                        peel_bound = cur_rung + 1 if decode_unit_rows else cur_rung
                        bound = peel_bound if cur_rung > n_decode else max(peel_bound, max_chunk - n_decode)
                        limit = min(room, max(0, bound))
                    else:
                        limit = min(room, cur_rung)
                    check(prompt_sum <= limit, "shared budget")
                else:
                    check(prompt_sum <= share, "shared budget")
            for k, kind, s, n, pos in batch:
                log[tasks[k]].append((kind, start, s, n, pos, t))
            batch = None
        elif task in tasks:
            log[tasks[task]].append((event, t, slot, a, b))
    check(settings and capacity, "missing settings")
    check(batch is None, "unfinished batch")
    if l34["active"]:
        check(l34_init is not None, "missing l34_init")
    else:
        check(l34_init is None and not l34_steps, "unexpected l34 events")
    if meta_out is not None and l34["active"]:
        meta_out["l34_init_budget_ms"] = l34_init[1]
        meta_out["l34_init_rung"] = l34_init[2]
        meta_out["l34_steps"] = len(l34_steps)
        meta_out["l34_rungs"] = dict(Counter(r for _, _, r in l34_steps))
        if l34_steps:
            meta_out["l34_step_ms_max"] = max(ms for _, ms, _ in l34_steps)
        meta_out["mixed_prompt_batches"] = mixed_prompt_batches
    return log


def client(rows, job):
    first, *events, last = rows
    final = events[-1]
    check("done" in last and final["stop"] and final["stop_type"] == "limit" and not final["truncated"], "partial stream")
    check(final["tokens_predicted"] == job["output"] and final["tokens_evaluated"] == job["prompt"], "length")
    check(final["timings"]["cache_n"] == 0 and final["timings"]["prompt_n"] == job["prompt"], "cache")
    chunks = [e for e in events if "prompt_progress" not in e and e.get("tokens")]
    check(bool(chunks), "no client tokens")
    return first, last, final, chunks


def role(log, job, rows, zero):
    first, last, final, chunks = client(rows, job)
    sent = first["sent"]
    data = dict(send=(sent-zero)/NS, jitter=(sent-first["schedule"])/NS,
                client_ttft=(chunks[0]["t"]-sent)/NS, client_done=(last["done"]-zero)/NS,
                client_chunks=len(chunks), client_gap=gaps([x["t"] for x in chunks]))
    if log is None:
        return data
    group = defaultdict(list)
    for r in log:
        group[r[0]].append(r)
    check(all(len(group[k]) == 1 for k in ("arrival", "queue", "admit")), "admission events")
    arr, q, admit = [group[k][0][1] for k in ("arrival", "queue", "admit")]
    p, c = group["prompt"], group["commit"]
    check(p and c, "empty trace")
    if group["select"]:
        check(group["select"][-1][2] == final["id_slot"], "selection mismatch")
    slot = final["id_slot"]
    check(all(r[2] == slot for r in p+c+group["admit"]+group["decode"]), "slot mismatch")
    check([r[3] for r in c] == list(range(1, 1+job["output"])), "missing commit")
    check(sum(r[3] for r in group["decode"]) == len(c)-1, "decode rows")
    n = 0
    for r in p:
        check(r[4] == n, "prompt offset")
        n += r[3]
    check(n == job["prompt"], "prompt rows")
    check(all(r[3] == 1 and r[4] == n+i for i, r in enumerate(group["decode"])), "decode positions")
    ids, times = [r[4] for r in c], [r[1] for r in c]
    check(all(a < b for a, b in zip(times, times[1:])), "nonmonotone")
    service, finish = p[0][1], p[-1][-1]
    check(sent <= arr <= q <= admit <= service <= finish <= times[0] <= times[-1] <= last["done"], "clock alignment")
    # UTF-8 buffering can omit an ID on the wire. Never invent receipts for it.
    delivered = []
    for e in chunks:
        end = e["tokens_predicted"]
        start = end - len(e["tokens"])
        check(0 <= start < end <= len(ids) and ids[start:end] == e["tokens"] and times[end-1] <= e["t"], "wire mismatch")
        delivered.extend(range(start, end))
    check(delivered == sorted(set(delivered)), "duplicate wire token")
    return dict(data, ids=ids, commits=times, slot=slot, worker=job["worker"], wire_missing=len(c)-len(delivered),
                kv_positions=max(x[3]+x[4] for x in p+group["decode"]), arrival_ns=arr,
                arrival=(arr-zero)/NS, admission=(admit-zero)/NS, service=(service-zero)/NS,
                prefill_end=(finish-zero)/NS, first=(times[0]-zero)/NS, end=(times[-1]-zero)/NS,
                ttft=(times[0]-arr)/NS, wait=(admit-arr)/NS, parse=(q-arr)/NS, queue=(admit-q)/NS,
                deferred=sum(r[2] == -1 for r in group["select"]), pending=(service-admit)/NS,
                compute=(times[0]-service)/NS, gap=gaps(times), pp=n*NS/(finish-service),
                chunks=dict(Counter(r[3] for r in p)), prefill_ns=[service, finish])


def summarize(roles, mode):
    end = max(j["end"] for j in roles.values())
    interactive = [j for k, j in roles.items() if k != 2]
    f = max((j["ttft"] for j in interactive), default=0)
    g = max((j["gap"] for j in interactive), default=0)
    out = dict(T=end, F=f, G=g, score=end+4*(f+g), goodput=sum(len(j["ids"]) for j in roles.values())/end)
    if 2 in roles:
        job = roles[2]
        out["long"] = job["end"] - job["arrival"]
    if mode == "mixed":
        lo, hi = job["prefill_ns"]
        active = roles[1]
        out["active"] = overlap(active["commits"], lo, hi, [r["arrival_ns"]
                                                           for i, r in roles.items() if i > 2])
    return out


def lines(file):
    return list(map(json.loads, file.read_text().splitlines()))


def audit(folder):
    m = json.loads((folder/"manifest.json").read_text())
    result = {k: m.get(k) for k in ("case", "arm", "n", "mode", "block", "status", "swap", "trigger", "error")}
    result["name"] = folder.name
    result["utc"] = m.get("utc")
    result["t0"] = m.get("t0")
    if (folder/"cooldown.json").exists():
        result["cooldown"] = json.loads((folder/"cooldown.json").read_text())["seconds"]
    extra = folder.with_suffix(".cool")
    if extra.exists():
        result["extra_cooldown"] = int(extra.read_text().splitlines()[-1].split()[0])
    if "idle" in m:
        result["idle_c"] = max(m["idle"].get(k, -1) for k in ("TG0D", "TG1D", "TG3D", "TG4D"))
    if "verified" in m:
        # Last check before warming up, after every worker was loaded.
        load = m["verified"][2 if m["arm"] == "C" and len(m["verified"]) >= 3 else 0]
        result["loaded_gib"] = [load["dies"][d["id"]]["inUseVidMemoryBytes"]/GIB for d in m["devices"]]
    if (folder/"power.jsonl").exists():
        power = lines(folder/"power.jsonl")
        if power:
            result["max_period"] = max(((b["t"]-a["t"])/NS for a,b in zip(power,power[1:])), default=0)
            result["watts"] = max(max(s["PDTR"], s["PSTR"]) for s in power)
            result["peak_gib"] = [max(s["dies"][d["id"]]["inUseVidMemoryBytes"] for s in power)/GIB for d in m["devices"]]
            result["temp"] = max(s.get(k, -1) for s in power for k in THERMAL)
            result["free"] = [min(s["dies"][d["id"]]["vramFreeBytes"] for s in power)/GIB for d in m["devices"]]
    if m["status"] != "captured":
        return result
    try:
        log, assigned = {}, {}
        for wi, w in enumerate(m["workers"]):
            if m["trace"]:
                result["bracket"] = max(result.get("bracket", 0), clock(w["sync"]), clock(w["after"]))
                worker_meta = {}
                with (folder/(w["name"]+".csv")).open() as file:
                    log[w["name"]] = read_server(file, w, worker_meta)
                if worker_meta:
                    result.setdefault("l34", {})[w["name"]] = worker_meta
                warm = w["warm"] | dict(worker=w["name"])
                role(log[w["name"]][-wi], warm, lines(folder/f"client{-wi}.jsonl"), m["t0"])
            assigned[w["name"]] = []
        roles = {}
        for k, job in m["jobs"].items():
            worker, i = job["worker"], int(k)
            assigned[worker].append(i)
            rows = lines(folder/f"client{k}.jsonl")
            roles[i] = role(log[worker][i] if m["trace"] else None, job, rows, m["t0"])
            if m["trace"]:
                check("commits" in roles[i], "missing server trace")
        result["roles"] = roles
        if m["mode"] == "mixed" and m["trace"]:
            for group in assigned.values():
                check(len({roles[i]["slot"] for i in group}) == len(group), "slot reused")
        result["client_T"] = max(j["client_done"] for j in roles.values())
        if not m["trace"]:
            return result | {"status": "off"}
        result.update(summarize(roles, m["mode"]))
        result["worker_tps"] = {key: sum(len(roles[i]["ids"]) for i in group) /
                                (max(roles[i]["end"] for i in group)-min(roles[i]["arrival"] for i in group))
                                for key, group in assigned.items() if group}
        result["status"] = "valid"
    except (ValueError, KeyError, TypeError, IndexError, OSError, AttributeError, ZeroDivisionError) as err:
        result.update(status="invalid_overlap" if "overlap" in str(err) else "incomplete", error=str(err))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        result = audit(folder)
        write(folder/"metrics.json", result)
        print(folder, {k: v for k, v in result.items() if k != "roles"})
