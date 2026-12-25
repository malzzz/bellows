"""Open-loop localhost native /completion. No prompt or generated text on disk."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import random
import threading
import time

from guard import Guard, ROOT, SERVER, check, lock, now, read, request, sync, write
from qualify import models

SEED = 20261224


def prompt(port, job, n):
    words = "river brick moon lamp oak floor light sound crown wave train wind road air spring day night lime trail valley".split()
    rng = random.Random(SEED + job)
    prefix = ["Warm", "Blue", "Green", "Red", "Black"][job]
    text = prefix + " " + " ".join(rng.choices(words, k=n + 32))
    result, _ = request(port, "/tokenize", dict(content=text, add_special=False, parse_special=False), 60)
    ids = result["tokens"][:n]
    check(len(ids) == n and min(ids) >= 0, "tokenization")
    return ids


def build(port, j, job):
    ids = prompt(port, j, job["prompt"])
    job["hash"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return ids[0], json.dumps(dict(prompt=ids, stream=True, return_tokens=True, cache_prompt=False,
                                   n_predict=job["output"], ignore_eos=True, seed=SEED, temperature=0,
                                   top_k=1, repeat_penalty=1, n_cache_reuse=0, return_progress=True),
                              separators=(",", ":")).encode()


def events(response):
    for line in response:
        t = now()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        check("error" not in obj, "SSE error")
        yield {"t": t, **{k: obj[k] for k in ("tokens", "tokens_predicted", "tokens_evaluated", "id_slot",
                                               "stop", "stop_type", "truncated", "timings", "prompt_progress") if k in obj}}


def stream(folder, j, port, payload, target, timeout, triggers=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    with (folder/f"client{j}.jsonl").open("x", buffering=1) as log:
        try:
            client.connect()
            if triggers and j > 1:
                check(triggers[j].wait(timeout), "trigger missed")
                target = now()
            time.sleep(max(0, (target-now())/1e9))
            sent = now()
            client.request("POST", f"/completion?lab={j}", payload, {"Content-Type": "application/json"})
            print(json.dumps(dict(schedule=target, sent=sent, posted=now())), file=log)
            r = client.getresponse()
            check(r.status == 200, f"completion HTTP {r.status}")
            final = False
            for e in events(r):
                print(json.dumps(e), file=log)
                if triggers:
                    if j == 1 and e.get("tokens") and "prompt_progress" not in e:
                        triggers[2].set()
                    if j == 2:
                        progress = e.get("prompt_progress", {}).get("processed", 0)
                        for k in range(3, len(triggers)):
                            if progress >= 512*(k-2):
                                triggers[k].set()
                final = e["stop"]
            check(final, "incomplete SSE")
            print(json.dumps(dict(done=now())), file=log)
        finally:
            client.close()


def select(case, arm, n, mode):
    source = {"P256": "mid", "S64": "fine", "P64": "partial"}.get(arm, "smoke" if n == 2048 else "arms")
    rows = [json.loads(s) for s in (ROOT/f"{source}.jsonl").read_text().splitlines()]
    jobs, = [r["jobs"] for r in rows if r["case"] == case and r["arm"] == arm and r["jobs"][1]["prompt"] == n]
    return {i: j for i, j in enumerate(jobs, 1)
            if not (mode == "short" and i == 2 or mode == "long" and i != 2)}


def qualify(w, jobs):
    reservations = [j["prompt"] + j["cap"] for j in jobs]
    check(len(jobs) <= w["slots"], "insufficient slots")
    check(all(n <= w["limit"] for n in reservations), "sequence cap")
    check(sum((n+255)//256*256 for n in reservations) <= w["ctx"], "pool cap")


def run(folder, case, arm, mode, n=131072, block=0, swap=False, trace=True, trigger=False, timeout=3600, short_warm=512):
    folder.mkdir()
    meta = dict(arm=arm, case=case, n=n, mode=mode, block=block, swap=swap, trace=trace, trigger=trigger,
                seed=SEED, short_warm=short_warm, status="running", timeout=timeout, revision=read(["git", "rev-parse", "HEAD"]).strip(),
                server=hashlib.sha256(SERVER.read_bytes()).hexdigest(), utc=time.strftime("%FT%TZ", time.gmtime()))
    try:
        jobs = meta["jobs"] = select(case, arm, n, mode)
        full = select(case, arm, n, "mixed")
        model = models()[int(case == "nemo")]
        share = {"P256": 256, "S64": 64, "P64": 64, "B": 128, "F": 128}.get(arm, 512)
        pair, other = ([2, 3], [0, 1]) if swap else ([0, 1], [2, 3])
        layout = [("all", [0, 1, 2, 3], len(full), 262144)]
        # Keep the larger pool on the long worker and allow extra display pressure on Nemo TP2.
        pair_ctx = 147456 if case == "nemo" else 262144
        if arm == "C":
            layout = [("short", pair, len(full)-1, 8192), ("long", other, 1, pair_ctx)]
        if arm == "D":
            layout = [("all", pair, len(full), pair_ctx)]
        with Guard(folder, meta) as g:
            for name, dies, slots, ctx in layout:
                if len(dies) == 2:
                    q = json.loads((ROOT/f"pair{dies[0]}"/"manifest.json").read_text())
                    check(q["status"] == "verified" and q["devices"] == g.map, "mapping not qualified")
                w = g.launch(name, dies, slots, ctx, model, share, arm in ("E", "F", "P256", "P64"), trace, timeout)
                qualify(w, [j for i, j in full.items() if name == "all" or (name == "long") == (i == 2)])
            g.verify()
            workers = meta["workers"]
            for k, w in enumerate(workers):
                warm = dict(prompt=short_warm if w["name"] == "short" else 512, output=8)
                first, data = build(w["port"], 0, warm)
                stream(folder, -k, w["port"], data, now(), timeout)
                w["warm"] = warm
            payload = {}
            heads = {first}
            for i, j in jobs.items():
                w = workers[int(i == 2 and arm == "C")]
                j["worker"] = w["name"]
                head, data = build(w["port"], i, j)
                check(head not in heads, "shared first token")
                heads.add(head)
                payload[i] = (w["port"], data)
            g.verify()
            triggers = [threading.Event() for _ in range(len(full)+1)] if trigger else None
            t0 = meta["t0"] = now() + 500_000_000
            write(folder/"manifest.json", meta)
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = [pool.submit(stream, folder, i, *payload[i], t0 + int(j["arrival"]*1e9), timeout, triggers)
                           for i, j in jobs.items()]
                try:
                    for future in futures:
                        future.result()
                except BaseException:
                    # Interrupt blocking reads before the executor waits for peers.
                    for child in g.children:
                        if child.poll() is None:
                            child.terminate()
                    for event in triggers or []:
                        event.set()
                    raise
            for w in workers:
                w["after"] = sync(w["port"], trace)
            g.verify()
        meta["status"] = "captured"
    except Exception as e:
        meta["error"] = str(e)
        meta["status"] = "quarantine" if "quarantine" in meta else "censored" if isinstance(e, TimeoutError) else "failed"
        raise
    finally:
        write(folder/"manifest.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("case", choices=["burst", "nemo"])
    p.add_argument("arm", choices=[*list("ABCDEF"), "P256", "S64", "P64"])
    p.add_argument("mode", choices=["mixed", "short", "long"])
    p.add_argument("--n", type=int, choices=[131072, 65536, 4096, 2048], default=131072)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--off", action="store_true")
    p.add_argument("--trigger", action="store_true")
    p.add_argument("--cool-to", type=int, default=62)
    p.add_argument("--short-warm", type=int, default=512, choices=[64, 512], help="arm C interactive worker only")
    args = p.parse_args()
    check(args.arm == "C" or args.short_warm == 512, "short worker only")
    check(Path(args.name).name == args.name and args.name not in (".", ".."), "bad name")
    check(not args.trigger or args.mode == "mixed", "trigger only mixed")
    check(args.arm != "P256" or args.n == 4096, "P256 at 4096 only")
    check(args.arm not in ("S64", "P64") or args.n == 2048, "64 at 2048 only")
    from blocks import cell
    with lock():
        cell(args.name, args.case, args.arm, args.mode, args.n, args.block, args.swap, not args.off,
             args.trigger, args.cool_to, args.short_warm)
