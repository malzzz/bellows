import io
import unittest
from capture import events, qualify
from guard import safety


class TestCapture(unittest.TestCase):
    def test_admission(self):
        jobs = [dict(prompt=n, cap=cap) for n, cap in [(64, 512), (131072, 256), (96, 512), (64, 512)]]
        self.assertEqual([j["cap"] for j in jobs], [512, 256, 512, 512])
        qualify(dict(slots=4, limit=262144, ctx=262144), jobs)
        for bad in [dict(slots=3), dict(limit=131072), dict(ctx=132000)]:
            with self.assertRaises(ValueError):
                qualify(dict(slots=4, limit=262144, ctx=262144) | bad, jobs)

    def test_chunks(self):
        stream = io.BytesIO(b': ping\n\ndata: {"tokens":[9,4],"content":"hidden","stop":false}\n\ndata: [DONE]\n')
        e, = events(stream)
        self.assertEqual(e["tokens"], [9, 4])
        self.assertNotIn("content", e)

    def test_rail(self):
        s = dict(PDTR=400, PSTR=400, PG0R=98, PG2R=97, TG0D=54, TG1D=50, TG2D=-1, TG3D=55, TG4D=50,
                 TG2P=50, TG3P=51, TG4P=52, TG6P=53,
                 F0Ac=500, F1Ac=600, F2Ac=550, dies={})
        safety(s)
        for bad in [dict(PDTR=1120), dict(PSTR=0), dict(TG1D=83), dict(TG4D=82), dict(TG6P=84), dict(TG0D=-1)]:
            with self.assertRaises(ValueError):
                safety(s | bad)


class TestEndpoints(unittest.TestCase):
    def test_edges(self):
        from analyze import NS, gaps, overlap
        ts = [0, NS, 4*NS, 5*NS, 11*NS]
        self.assertEqual(gaps(ts), 6)
        self.assertEqual(overlap(ts, 2*NS, 5*NS, [3*NS]), 3)
        self.assertEqual(overlap(ts, 4*NS, 6*NS, [5*NS]), 6)
        for arrival in (NS, 5*NS, 6*NS):
            with self.assertRaises(ValueError):
                overlap(ts, 2*NS, 5*NS, [arrival])
        with self.assertRaises(ValueError):
            overlap(ts, 0, 5*NS, [NS])

    def test_hand(self):
        from analyze import NS, role, summarize
        # Late request arrives at 2, joins queue at 3, admitted at 4,
        # starts at 7 and gets deliveries at 9, 10. One coalesced SSE.
        log = [("arrival", 2*NS, -1), ("queue", 3*NS, -1), ("admit", 4*NS, 0),
               ("prompt", 7*NS, 0, 2, 0, 8*NS), ("commit", 9*NS, 0, 1, 14),
               ("decode", 9*NS, 0, 1, 2, 10*NS), ("commit", 10*NS, 0, 2, 15)]
        job = dict(worker="all", output=2, prompt=2)
        rows = [dict(schedule=NS, sent=NS), dict(t=2*NS, prompt_progress={}, tokens=[0]),
                dict(t=11*NS, tokens=[14, 15], tokens_predicted=2),
                dict(t=12*NS, stop=True, stop_type="limit", truncated=False, id_slot=0,
                     timings=dict(cache_n=0, prompt_n=2), tokens_predicted=2, tokens_evaluated=2),
                dict(done=12*NS)]
        j = role(log, job, rows, 0)
        self.assertEqual((j["wait"], j["pending"], j["compute"], j["ttft"]), (2, 3, 2, 7))
        self.assertEqual((j["gap"], j["client_ttft"], j["client_gap"]), (1, 10, None))
        s = summarize({3: j}, "short")
        self.assertEqual((s["T"], s["goodput"], s["score"]), (10, .2, 42))
        for partial in (log[:-1], log[:-2], log[:4]+log[5:]):
            with self.assertRaises(ValueError):
                role(partial, job, rows, 0)
        with self.assertRaises(ValueError):
            role(log, job, rows[:-1], 0)

    def test_time(self):
        from analyze import clock
        self.assertEqual(clock([(100, 130, 150), (200, 220, 240)]), 40e-9)
        with self.assertRaises(ValueError):
            clock([(500, 100, 520)])

    def test_failed_pairs(self):
        from compare import paired, difference
        a = dict(case="nemo", mode="mixed", arm="A", n=4096, block=1, trigger=False, name="a", status="valid", active=1.5)
        b = a | dict(arm="B", active=.5, name="b")
        for status in ("failed", "quarantine", "censored", "invalid_overlap", "incomplete"):
            self.assertEqual(list(paired([a, b | dict(status=status)])), [])
        self.assertEqual(list(paired([a, b | dict(block=2)])), [])
        self.assertEqual(list(paired([a, b | dict(n=131072)])), [])
        row, = paired([a, b])
        self.assertEqual(row["active"], -1)
        self.assertEqual(difference([2, 4, 4], [2, 6, 4]), 2)
        with self.assertRaises(ValueError):
            list(paired([a, a, b]))

    def test_worker_timeline(self):
        from compare import timeline
        from analyze import NS
        a = dict(worker="short", slot=0, commits=[2*NS, 4*NS], ids=[11, 12])
        b = dict(worker="long", slot=0, commits=[3*NS], ids=[13])
        rows = list(timeline([dict(status="quarantine"),
                              dict(name="mixed", status="valid", t0=NS, roles={1: a, 2: b})]))
        self.assertEqual([(x["job"], x["elapsed"], x["gap"]) for x in rows],
                         [(1, 1, None), (2, 2, None), (1, 3, 2)])

    def test_batch(self):
        from analyze import read_server
        worker = dict(env={"TOSH_PREFILL_SHARE": "128"}, ctx=1024, limit=1024, slots=2)
        data = """1,settings,1024,512,128,1
2,capacity,1024,1024,2048,2
3,arrival,-1,-1,1,0
4,request,8,-1,1,0
5,arrival,-1,-1,2,0
6,request,9,-1,2,0
7,begin,-1,-1,129,1
8,decode,8,0,1,45
9,prompt,9,1,128,0
10,end,-1,-1,0,0
"""
        log = read_server(io.StringIO(data), worker)
        self.assertEqual(log[2][-1], ("prompt", 7, 1, 128, 0, 10))
        for bad in [data.replace(",129,", ",128,"),
                    data.replace(",129,", ",130,").replace(",128,0", ",129,0"),
                    data.replace("decode", "tmp").replace("prompt", "decode").replace("tmp", "prompt")]:
            with self.assertRaises(ValueError):
                read_server(io.StringIO(bad), worker)

    def test_l34_arm_env_and_audit(self):
        from analyze import read_server
        from capture import l34_env
        from compare import flatten, paired

        # Frozen L2 arms produce empty extra_env.
        for arm in ("A", "B", "C", "D", "E", "F", "P256", "S64", "P64"):
            self.assertEqual(l34_env(arm), {})

        # L34 defaults enable budget, bounded priority=2, isolate_short=1, shape_snap=1.
        env_l34 = l34_env("L34")
        self.assertEqual(env_l34, {
            "TOSH_LAB_BUDGET_MS": "450",
            "TOSH_LAB_PRIORITY": "2",
            "TOSH_LAB_ISOLATE_SHORT": "1",
            "TOSH_LAB_SHAPE_SNAP": "1",
        })
        # L3 ablation defaults disable isolate_short and shape_snap.
        env_l3 = l34_env("L3", budget_ms=300, short_max=96, deep_ctx=2048)
        self.assertEqual(env_l3, {
            "TOSH_LAB_BUDGET_MS": "300",
            "TOSH_LAB_PRIORITY": "2",
            "TOSH_LAB_ISOLATE_SHORT": "0",
            "TOSH_LAB_SHAPE_SNAP": "0",
            "TOSH_LAB_SHORT_MAX": "96",
            "TOSH_LAB_DEEP_CTX": "2048",
        })
        # Master disable toggle passes through cleanly.
        self.assertEqual(l34_env("L34", l34_disable=True)["TOSH_LAB_L34_DISABLE"], "1")

        # L34 trace with +1 peel compensation at rung 128 -> 129, then climbs to rung 512 -> 513 (> share=512).
        worker = dict(env={"TOSH_PREFILL_SHARE": "512", **env_l34}, ctx=2048, limit=2048, slots=2)
        trace = """1,settings,1024,512,512,1
2,capacity,2048,2048,4096,2
3,l34_init,-1,-1,450,128
4,arrival,-1,-1,1,0
5,request,8,-1,1,0
6,arrival,-1,-1,2,0
7,request,9,-1,2,0
8,begin,-1,-1,130,1
9,decode,8,0,1,45
10,prompt,9,1,129,0
11,end,-1,-1,0,0
12,l34_step,-1,-1,210,512
13,begin,-1,-1,514,1
14,decode,8,0,1,46
15,prompt,9,1,513,129
16,end,-1,-1,0,0
17,l34_step,-1,-1,410,512
"""
        meta = {}
        log = read_server(io.StringIO(trace), worker, meta)
        self.assertEqual(log[2][-1], ("prompt", 13, 1, 513, 129, 16))
        self.assertEqual(meta["l34_init_budget_ms"], 450)
        self.assertEqual(meta["l34_init_rung"], 128)
        self.assertEqual(meta["l34_steps"], 2)
        self.assertEqual(meta["l34_rungs"], {512: 2})
        self.assertEqual(meta["l34_step_ms_max"], 410)
        self.assertEqual(meta["mixed_prompt_batches"], 0)

        # +2 over rung (130 at rung 128) or +2 over max share (514 at rung 512) MUST fail.
        for bad in [
            trace.replace(",130,1", ",131,1").replace(",129,0", ",130,0"),
            trace.replace(",514,1", ",515,1").replace(",513,129", ",514,129"),
            # Missing l34_init on active L34 worker MUST fail.
            trace.replace("3,l34_init,-1,-1,450,128\n", ""),
        ]:
            with self.assertRaises(ValueError):
                read_server(io.StringIO(bad), worker)

        # Without shape_snap (L3 ablation), +1 peel compensation (129 at rung 128) MUST fail.
        worker_nosnap = dict(env={"TOSH_PREFILL_SHARE": "512", **l34_env("L3")}, ctx=2048, limit=2048, slots=2)
        with self.assertRaises(ValueError):
            read_server(io.StringIO(trace), worker_nosnap)

        # With n_decode == 0 (two prompt tasks sharing), +1 peel MUST fail even with shape_snap=1.
        no_decode = """1,settings,1024,512,512,1
2,capacity,2048,2048,4096,2
3,l34_init,-1,-1,450,128
4,arrival,-1,-1,1,0
5,request,8,-1,1,0
6,arrival,-1,-1,2,0
7,request,9,-1,2,0
8,begin,-1,-1,129,0
9,prompt,8,0,64,0
10,prompt,9,1,65,0
11,end,-1,-1,0,0
"""
        with self.assertRaises(ValueError):
            read_server(io.StringIO(no_decode), worker)

        # Master TOSH_LAB_L34_DISABLE=1 MUST reject any l34_init/l34_step events and enforce strict share.
        worker_off = dict(env={"TOSH_PREFILL_SHARE": "512", **l34_env("L34", l34_disable=True)},
                          ctx=2048, limit=2048, slots=2)
        with self.assertRaises(ValueError):
            read_server(io.StringIO(trace), worker_off)

        # n_decode >= n_ubatch disables +1 peel even when shape_snap=1.
        worker_small_ub = dict(env={"TOSH_PREFILL_SHARE": "32", **env_l34},
                               n_batch=128, n_ubatch=32, ctx=2048, limit=2048, slots=33)
        ge_ubatch_ok = """1,settings,128,32,32,1
2,capacity,2048,2048,4096,33
3,l34_init,-1,-1,450,32
4,arrival,-1,-1,1,0
5,request,8,-1,1,0
6,arrival,-1,-1,2,0
7,request,9,-1,2,0
8,begin,-1,-1,64,1
""" + "".join(f"{9+i},decode,8,{i},1,10\n" for i in range(32)) + """41,prompt,9,32,32,0
42,end,-1,-1,0,0
"""
        read_server(io.StringIO(ge_ubatch_ok), worker_small_ub)
        ge_ubatch_bad = ge_ubatch_ok.replace(",64,1", ",65,1").replace(",32,0", ",33,0")
        with self.assertRaises(ValueError):
            read_server(io.StringIO(ge_ubatch_bad), worker_small_ub)

        # Non-unit decode rows (e.g. speculative draft verification count=4) MUST NOT allow +1 peel.
        non_unit_dec = """1,settings,1024,512,512,1
2,capacity,2048,2048,4096,2
3,l34_init,-1,-1,450,128
4,arrival,-1,-1,1,0
5,request,8,-1,1,0
6,arrival,-1,-1,2,0
7,request,9,-1,2,0
8,begin,-1,-1,133,1
9,decode,8,0,4,45
10,prompt,9,1,129,0
11,end,-1,-1,0,0
"""
        with self.assertRaises(ValueError):
            read_server(io.StringIO(non_unit_dec), worker)

        # Out-of-range rung (> max_chunk) MUST fail even without a subsequent shared batch.
        bad_init_rung = """1,settings,1024,512,256,1
2,capacity,2048,2048,4096,2
3,l34_init,-1,-1,450,512
"""
        worker_256 = dict(env={"TOSH_PREFILL_SHARE": "256", **env_l34}, ctx=2048, limit=2048, slots=2)
        with self.assertRaises(ValueError):
            read_server(io.StringIO(bad_init_rung), worker_256)
        bad_step_rung = """1,settings,1024,512,256,1
2,capacity,2048,2048,4096,2
3,l34_init,-1,-1,450,128
4,l34_step,-1,-1,200,512
"""
        with self.assertRaises(ValueError):
            read_server(io.StringIO(bad_step_rung), worker_256)

        # l34_step inside an open begin..end batch MUST fail.
        mid_batch_step = """1,settings,1024,512,512,1
2,capacity,2048,2048,4096,2
3,l34_init,-1,-1,450,128
4,arrival,-1,-1,1,0
5,request,8,-1,1,0
6,arrival,-1,-1,2,0
7,request,9,-1,2,0
8,begin,-1,-1,130,1
9,decode,8,0,1,45
10,l34_step,-1,-1,100,256
11,prompt,9,1,129,0
12,end,-1,-1,0,0
"""
        with self.assertRaises(ValueError):
            read_server(io.StringIO(mid_batch_step), worker)

        # capture.validate_l34_args / run reject L34 kwargs on frozen L2 arms and bad L34 values up front.
        from pathlib import Path
        import tempfile
        from capture import run as capture_run, validate_l34_args

        self.assertEqual(validate_l34_args("A"), ({}, None))
        for bad_kw in [
            dict(budget_ms=450),
            dict(max_chunk=256),
            dict(isolate_short=False),
            dict(shape_snap=False),
            dict(short_max=64),
            dict(deep_ctx=0),
            dict(l34_disable=True),
        ]:
            with self.assertRaises(ValueError):
                validate_l34_args("A", **bad_kw)
        for bad_l34 in [
            dict(budget_ms=0),
            dict(budget_ms=-5),
            dict(budget_ms=float("nan")),
            dict(budget_ms=float("inf")),
            dict(max_chunk=0),
            dict(max_chunk=513),
            dict(short_max=0),
            dict(deep_ctx=-1),
        ]:
            with self.assertRaises(ValueError):
                validate_l34_args("L34", **bad_l34)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "should_not_exist"
            with self.assertRaises(ValueError):
                capture_run(target, "nemo", "A", "mixed", budget_ms=450)
            self.assertFalse(target.exists())

        # compare.py flatten/paired handles L3 and L34 without requiring a frozen L2 forecast entry.
        a = dict(case="nemo", mode="mixed", arm="A", n=4096, block=1, trigger=False, name="a", status="valid",
                 active=1.5, roles={1: dict(gap=1.5, ids=[1]), 2: dict(ids=[2])}, worker_tps={"all": 10.0})
        l3 = a | dict(arm="L3", active=0.6, name="l3")
        l34 = a | dict(arm="L34", active=0.4, name="l34")
        flat = flatten(l34, {})
        self.assertEqual(flat["gap"], 1.5)
        self.assertNotIn("T_pred", flat)
        effects = {r["effect"]: r["active"] for r in paired([a, l3, l34])}
        self.assertAlmostEqual(effects["L34-A"], -1.1)
        self.assertAlmostEqual(effects["L34-L3"], -0.2)
        self.assertAlmostEqual(effects["L3-A"], -0.9)
