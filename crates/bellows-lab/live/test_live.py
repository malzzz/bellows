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
