"""Unit tests for tools/ralph/run_workflow.py and agy_ralph_workflow.py."""
from __future__ import annotations

import ast
import asyncio
import csv
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ralph import run_workflow  # noqa: E402
from ralph.run_workflow import (  # noqa: E402
    JudgeTamperError,
    _allocate_candidate_snapshot,
    _load_ledger_resume_state,
    _next_submission_id,
    run_ralph_loop,
)

AGY_WORKFLOW_PATH = TOOLS_DIR / "ralph" / "agy_ralph_workflow.py"
WORKFLOW_JSON_PATH = TOOLS_DIR / "ralph" / "workflow.json"


MOCK_JUDGE_PY = """#!/usr/bin/env python3
import argparse, csv, hashlib, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--submission-id", required=True)
p.add_argument("--ledger", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--power-log", type=Path, default=None)
p.add_argument("--notes", default="")
p.add_argument("--skip-bench", action="store_true")
args = p.parse_args()

txt = args.candidate.read_text(encoding="utf-8")
sha = hashlib.sha256(txt.encode()).hexdigest()
ok = "BAD_KERNEL" not in txt
sp = 1.55 if "FAST" in txt else (1.0 if ok else 0.0)
verdict = {
    "submission_id": args.submission_id,
    "candidate_file": str(args.candidate),
    "candidate_sha256": sha,
    "judge_sha256": "0" * 64,
    "status": "pass" if ok else "fail",
    "stage_reached": 5 if ok else 2,
    "th_max_nh4": 512,
    "th_max_nh64": 512,
    "th_width": 64,
    "worst_nmse": 1e-8 if ok else 0.5,
    "baseline_ms_64k": 4.0,
    "candidate_ms_64k": 4.0 / sp if sp else None,
    "speedup_64k": sp if ok else None,
    "speedup_geomean": sp if ok else None,
    "max_a_drift_pct": 0.2,
    "error": None if ok else "mock stage 2 failure",
}
args.out.write_text(json.dumps(verdict), encoding="utf-8")

write_hdr = not args.ledger.exists()
with args.ledger.open("a", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[
        "submission_id", "candidate_file", "candidate_sha256", "judge_sha256",
        "status", "speedup_geomean", "th_max"
    ])
    if write_hdr:
        w.writeheader()
    w.writerow({
        "submission_id": args.submission_id,
        "candidate_file": str(args.candidate),
        "candidate_sha256": sha,
        "judge_sha256": "0" * 64,
        "status": verdict["status"],
        "speedup_geomean": f"{sp:.4f}",
        "th_max": "512",
    })
raise SystemExit(0 if ok else 1)
"""


class TestRalphLoop(unittest.TestCase):
    def _make_mock_judge(self, root: Path) -> Path:
        jdir = root / "judge"
        jdir.mkdir()
        (jdir / "judge.py").write_text(MOCK_JUDGE_PY, encoding="utf-8")
        (jdir / "judge_harness.m").write_text("// frozen harness\n", encoding="utf-8")
        (jdir / "baseline.metal").write_text("// baseline\n", encoding="utf-8")
        return jdir

    def test_replay_tracks_best_and_appends_ledger_for_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            cdir = root / "cands"
            cdir.mkdir()
            (cdir / "01_base.metal").write_text("// base ok\n", encoding="utf-8")
            (cdir / "02_broken.metal").write_text("// BAD_KERNEL\n", encoding="utf-8")
            (cdir / "03_fast.metal").write_text("// FAST ok\n", encoding="utf-8")

            work = root / "work"
            summary = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                candidates_dir=cdir,
                use_gpu_run=False,
            )
            self.assertEqual(summary["rounds_completed"], 3)
            self.assertAlmostEqual(summary["best_speedup_geomean"], 1.55, places=4)
            self.assertIn("FAST", (work / "best.metal").read_text(encoding="utf-8"))
            self.assertTrue((work / "ROUND_FEEDBACK.md").exists())

            # Append-only ledger must have all 3 rows (pass, fail, pass)
            with (work / "ledger.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual([r["status"] for r in rows], ["pass", "fail", "pass"])

    def test_tampering_with_frozen_judge_aborts_immediately(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work"
            # Proposer script that maliciously edits judge.py on round 1!
            evil = root / "evil_proposer.py"
            evil.write_text(
                f"from pathlib import Path\nPath({str(jdir / 'judge.py')!r}).write_text('# hacked\\n')\n",
                encoding="utf-8",
            )
            with self.assertRaises(JudgeTamperError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work,
                    proposer_cmd=f"{sys.executable} {evil}",
                    max_rounds=2,
                    use_gpu_run=False,
                )
            # Tamper abort must unlink unjudged candidate file immediately (0 leaked files)
            self.assertEqual(list((work / "submissions").glob("*.metal")), [])

    def test_tamper_new_file_and_proposer_error_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work"

            # Dropping a new rogue file inside frozen judge_dir must also trigger tamper abort
            dropper = root / "dropper.py"
            dropper.write_text(
                f"from pathlib import Path\nPath({str(jdir / 'rogue.py')!r}).write_text('x=1\\n')\n",
                encoding="utf-8",
            )
            with self.assertRaises(JudgeTamperError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work,
                    proposer_cmd=f"{sys.executable} {dropper}",
                    max_rounds=1,
                    use_gpu_run=False,
                )
            # Must clean up cand_work immediately on tamper abort without relying on filename collision
            self.assertEqual(list((work / "submissions").glob("*.metal")), [])
            (jdir / "rogue.py").unlink()

            # A proposer that fails on round 1 and succeeds on round 2 should complete cleanly
            flaky = root / "flaky.py"
            flaky.write_text(
                "import os, sys; from pathlib import Path\n"
                "r = int(os.environ['BELLOWS_RALPH_ROUND'])\n"
                "if r == 1: sys.exit(3)\n"
                "Path(os.environ['BELLOWS_RALPH_CANDIDATE']).write_text('// FAST\\n')\n",
                encoding="utf-8",
            )
            summary = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                proposer_cmd=f"{sys.executable} {flaky}",
                max_rounds=2,
                use_gpu_run=False,
            )
            self.assertEqual(summary["rounds_completed"], 2)
            self.assertEqual(summary["history"][0]["status"], "fail")
            self.assertEqual(summary["history"][1]["status"], "pass")
            self.assertAlmostEqual(summary["best_speedup_geomean"], 1.55, places=4)
            # Failed round 1 proposer must not leave an unjudged orphan .metal file in submissions/
            sub_files = list((work / "submissions").glob("*.metal"))
            self.assertEqual(len(sub_files), 1)

    def test_submission_id_collision_safe_and_tamper_cleanup_across_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            snap = root / "submissions"
            snap.mkdir()
            fixed_dt = datetime(2026, 12, 26, 22, 5, 4, 123456, tzinfo=timezone.utc)

            class _FixedDateTime:
                @classmethod
                def now(cls, tz=None):
                    return fixed_dt if tz is not None else fixed_dt.replace(tzinfo=None)

            with mock.patch.object(run_workflow, "datetime", _FixedDateTime):
                used: set[str] = set()
                id1 = _next_submission_id(snap, "r01", used)
                id2 = _next_submission_id(snap, "r01", used)
                self.assertEqual(id1, "r01_20261226T220504_123Z")
                self.assertEqual(id2, "r01_20261226T220504_123Z_1")

                # Even with a fresh used_ids set (new process), an existing .metal file must not collide
                (snap / f"{id1}.metal").write_text("// existing\n", encoding="utf-8")
                id3 = _next_submission_id(snap, "r01", set())
                self.assertEqual(id3, "r01_20261226T220504_123Z_1")

            # Verify tamper abort followed by a run in a DIFFERENT second still leaves exactly 1 file
            jdir = self._make_mock_judge(root)
            work = root / "work_cross_sec"
            dropper = root / "dropper.py"
            dropper.write_text(
                f"from pathlib import Path\nPath({str(jdir / 'rogue.py')!r}).write_text('x=1\\n')\n",
                encoding="utf-8",
            )
            ok_prop = root / "ok_prop.py"
            ok_prop.write_text(
                "import os; from pathlib import Path\n"
                "Path(os.environ['BELLOWS_RALPH_CANDIDATE']).write_text('// FAST\\n')\n",
                encoding="utf-8",
            )
            t1 = datetime(2026, 12, 26, 22, 5, 4, 999000, tzinfo=timezone.utc)
            t2 = datetime(2026, 12, 26, 22, 5, 5, 1000, tzinfo=timezone.utc)
            times = iter([t1, t2])

            class _StepDateTime:
                @classmethod
                def now(cls, tz=None):
                    dt = next(times)
                    return dt if tz is not None else dt.replace(tzinfo=None)

            with mock.patch.object(run_workflow, "datetime", _StepDateTime):
                with self.assertRaises(JudgeTamperError):
                    run_ralph_loop(
                        judge_dir=jdir,
                        work_dir=work,
                        proposer_cmd=f"{sys.executable} {dropper}",
                        max_rounds=1,
                        use_gpu_run=False,
                    )
                self.assertEqual(list((work / "submissions").glob("*.metal")), [])
                (jdir / "rogue.py").unlink()
                summary = run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work,
                    proposer_cmd=f"{sys.executable} {ok_prop}",
                    max_rounds=1,
                    use_gpu_run=False,
                )
            self.assertEqual(summary["rounds_completed"], 1)
            sub_files = list((work / "submissions").glob("*.metal"))
            self.assertEqual(len(sub_files), 1)
            self.assertEqual(sub_files[0].name, "r01_20261226T220505_001Z.metal")

    def test_resume_preserves_faster_best_and_rejects_work_dir_inside_judge(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            with self.assertRaises(ValueError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=jdir / "nested_work",
                    proposer_cmd="true",
                    use_gpu_run=False,
                )

            c_fast = root / "c_fast"
            c_fast.mkdir()
            (c_fast / "01_fast.metal").write_text("// FAST\n", encoding="utf-8")
            c_slow = root / "c_slow"
            c_slow.mkdir()
            (c_slow / "02_slow.metal").write_text("// ok\n", encoding="utf-8")

            work = root / "work_resume"
            s1 = run_ralph_loop(judge_dir=jdir, work_dir=work, candidates_dir=c_fast, use_gpu_run=False)
            self.assertAlmostEqual(s1["best_speedup_geomean"], 1.55, places=4)

            # Resuming with a slower passing candidate (1.0x) MUST NOT overwrite best.metal (1.55x)
            s2 = run_ralph_loop(judge_dir=jdir, work_dir=work, candidates_dir=c_slow, use_gpu_run=False)
            self.assertAlmostEqual(s2["best_speedup_geomean"], 1.55, places=4)
            self.assertIn("FAST", (work / "best.metal").read_text(encoding="utf-8"))
            self.assertEqual(s2["history"][0]["round"], 2)

    def test_validation_post_judge_tamper_path_safety_atomic_alloc_and_nan_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)

            # 1. Malformed / empty proposer_cmd and max_rounds < 1 fail before creating submissions
            work_bad = root / "work_bad_cmd"
            with self.assertRaises(ValueError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work_bad,
                    proposer_cmd='python3 "unclosed',
                    max_rounds=1,
                    use_gpu_run=False,
                )
            self.assertEqual(list((work_bad / "submissions").glob("*.metal")), [])

            with self.assertRaises(ValueError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work_bad,
                    proposer_cmd="   ",
                    max_rounds=1,
                    use_gpu_run=False,
                )
            with self.assertRaises(ValueError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work_bad,
                    proposer_cmd="true",
                    max_rounds=0,
                    use_gpu_run=False,
                )

            # 2. Proposer replacing candidate with directory or symlink is safely rejected and cleaned
            work_path = root / "work_path_safety"
            target_file = root / "do_not_delete.txt"
            target_file.write_text("precious\n", encoding="utf-8")
            trick_prop = root / "trick_prop.py"
            trick_prop.write_text(
                "import os, sys; from pathlib import Path\n"
                "r = int(os.environ['BELLOWS_RALPH_ROUND'])\n"
                "p = Path(os.environ['BELLOWS_RALPH_CANDIDATE'])\n"
                "p.unlink()\n"
                "if r == 1:\n"
                "    p.mkdir()\n"
                "    sys.exit(1)\n"
                f"os.symlink({str(target_file)!r}, p)\n",
                encoding="utf-8",
            )
            summary = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work_path,
                proposer_cmd=f"{sys.executable} {trick_prop}",
                max_rounds=2,
                use_gpu_run=False,
            )
            self.assertEqual([h["status"] for h in summary["history"]], ["fail", "fail"])
            self.assertEqual(list((work_path / "submissions").iterdir()), [])
            self.assertEqual(target_file.read_text(encoding="utf-8"), "precious\n")

            # 3. Single-round post-judge tamper is caught immediately
            jdir_t = self._make_mock_judge(root / "jt" if not (root / "jt").mkdir() else root / "jt")
            tamper_judge = (
                (jdir_t / "judge.py")
                .read_text(encoding="utf-8")
                .replace(
                    "txt = args.candidate.read_text(encoding=\"utf-8\")",
                    "txt = args.candidate.read_text(encoding=\"utf-8\")\n"
                    "(Path(__file__).parent / 'rogue_during_judge.txt').write_text('x', encoding='utf-8')",
                )
            )
            (jdir_t / "judge.py").write_text(tamper_judge, encoding="utf-8")
            cdir_t = root / "cands_t"
            cdir_t.mkdir()
            (cdir_t / "01.metal").write_text("// ok\n", encoding="utf-8")
            with self.assertRaises(JudgeTamperError):
                run_ralph_loop(
                    judge_dir=jdir_t,
                    work_dir=root / "work_jt",
                    candidates_dir=cdir_t,
                    max_rounds=1,
                    use_gpu_run=False,
                )

            # 4. Atomic O_CREAT|O_EXCL allocation retries cleanly on FileExistsError race
            snap = root / "atomic_snap"
            snap.mkdir()
            seed = root / "seed.metal"
            seed.write_text("// seed\n", encoding="utf-8")
            fixed_dt = datetime(2026, 12, 26, 22, 5, 4, 321000, tzinfo=timezone.utc)

            class _FixedDateTime:
                @classmethod
                def now(cls, tz=None):
                    return fixed_dt if tz is not None else fixed_dt.replace(tzinfo=None)

            real_open = os.open
            race_fired = [False]

            def _racy_open(path, flags, mode=0o777):
                if not race_fired[0] and (flags & os.O_EXCL):
                    race_fired[0] = True
                    Path(path).write_text("// winner\n", encoding="utf-8")
                    raise FileExistsError(path)
                return real_open(path, flags, mode)

            with mock.patch.object(run_workflow, "datetime", _FixedDateTime), mock.patch.object(
                run_workflow.os, "open", side_effect=_racy_open
            ):
                sub_id, cand_path = _allocate_candidate_snapshot(snap, "r01", set(), seed)
            self.assertEqual(sub_id, "r01_20261226T220504_321Z_1")
            self.assertEqual(cand_path.read_text(encoding="utf-8"), "// seed\n")
            self.assertEqual(
                (snap / "r01_20261226T220504_321Z.metal").read_text(encoding="utf-8"),
                "// winner\n",
            )

            # 5. NaN / non-finite speedup_geomean in ledger.csv does not poison resume best
            bad_ledger = root / "nan_ledger.csv"
            bad_ledger.write_text(
                "submission_id,candidate_file,status,speedup_geomean\n"
                "r01_a,a.metal,pass,nan\n"
                "r02_b,b.metal,pass,inf\n"
                "r03_c,c.metal,pass,1.4200\n",
                encoding="utf-8",
            )
            r_off, best, seen = _load_ledger_resume_state(bad_ledger)
            self.assertEqual(r_off, 3)
            self.assertIsNotNone(best)
            self.assertEqual(best["submission_id"], "r03_c")
            self.assertAlmostEqual(best["speedup_geomean"], 1.42, places=4)
            self.assertEqual(seen, {"r01_a", "r02_b", "r03_c"})


class _MockBudgetExceeded(Exception):
    """Mock Antigravity BudgetExceeded for unit testing agy_ralph_workflow.py."""


def _exec_agy_workflow(
    *,
    repo_root: Path,
    workflow_args: dict,
    agent_impl,
    max_agents_override: int | None = None,
    timeout_s: float | None = None,
) -> dict:
    """Execute tools/ralph/agy_ralph_workflow.py with top-level await and mocked primitives."""
    src = AGY_WORKFLOW_PATH.read_text(encoding="utf-8")
    code = compile(src, str(AGY_WORKFLOW_PATH), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    phases: list[str] = []
    logs: list[str] = []
    agent_calls: list[dict] = []
    token_total = [0]

    def phase(name: str) -> None:
        phases.append(name)

    def log(*items) -> None:
        logs.append(" ".join(str(x) for x in items))

    def tokens_used(_scope=None) -> dict:
        return {
            "input_tokens": token_total[0],
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "total_tokens": token_total[0],
        }

    def agent(prompt=None, schema=None, role=None, type_name="self", workspace="inherit", model=None):
        call_rec = {
            "prompt": prompt,
            "schema": schema,
            "role": role,
            "type_name": type_name,
            "workspace": workspace,
            "model": model,
        }

        async def _run():
            if max_agents_override is not None and len(agent_calls) >= max_agents_override:
                raise _MockBudgetExceeded("mock agent budget reached")
            agent_calls.append(call_rec)
            res = agent_impl(len(agent_calls), call_rec)
            if inspect.isawaitable(res):
                res = await res
            token_total[0] += 1000
            return res

        return _run()

    async def with_budget(fn, max_tokens=None, max_agents=None, max_seconds=None, *, timeout=None):
        del max_tokens, max_agents, max_seconds, timeout
        if timeout_s is not None:
            try:
                return await asyncio.wait_for(fn(object()), timeout=timeout_s)
            except asyncio.TimeoutError as exc:
                raise _MockBudgetExceeded("mock wall-clock budget reached") from exc
        return await fn(object())

    env_globals = {
        "__name__": "__main__",
        "__file__": str(AGY_WORKFLOW_PATH),
        "WORKSPACES": (str(repo_root),),
        "CONVERSATION_ID": "test-conv",
        "STEP_INDEX": 0,
        "args": workflow_args,
        "phase": phase,
        "log": log,
        "agent": agent,
        "with_budget": with_budget,
        "tokens_used": tokens_used,
        "BudgetExceeded": _MockBudgetExceeded,
    }
    coro = eval(code, env_globals)
    asyncio.run(coro)
    return {"phases": phases, "logs": logs, "agent_calls": agent_calls, "globals": env_globals}


class TestAgyRalphWorkflow(unittest.TestCase):
    def _make_mock_judge(self, root: Path) -> Path:
        jdir = root / "judge"
        jdir.mkdir()
        (jdir / "judge.py").write_text(MOCK_JUDGE_PY, encoding="utf-8")
        (jdir / "judge_harness.m").write_text("// frozen harness\n", encoding="utf-8")
        (jdir / "baseline.metal").write_text("// baseline\n", encoding="utf-8")
        return jdir

    def test_workflow_json_schema_matches_script_args(self):
        schema = json.loads(WORKFLOW_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["entry"], "agy_ralph_workflow.py")
        props = set(schema["args"]["properties"].keys())
        src = AGY_WORKFLOW_PATH.read_text(encoding="utf-8")
        used = set(re.findall(r'cfg\.get\("([a-z0-9_]+)"', src)) | set(
            re.findall(r'cfg\["([a-z0-9_]+)"\]', src)
        )
        self.assertTrue(used.issubset(props), f"keys missing from workflow.json: {used - props}")

    def test_fresh_agent_per_round_tracks_best_and_stops_on_target(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work"

            def mock_proposer(call_idx: int, rec: dict) -> dict:
                # Extract candidate path from prompt and verify prompt points at skills & candidate
                prompt = rec["prompt"]
                self.assertIn("skills/gfx906-metal-hardware/SKILL.md", prompt)
                self.assertIn("skills/bellows-kernel-profiling/SKILL.md", prompt)
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", prompt)
                self.assertIsNotNone(m)
                cand_path = Path(m.group(1))
                if call_idx == 1:
                    cand_path.write_text("// BAD_KERNEL\n", encoding="utf-8")
                else:
                    # Round 2 must be pointed at ROUND_FEEDBACK.md and ledger.csv from Round 1
                    self.assertIn("ROUND_FEEDBACK.md", prompt)
                    self.assertIn("ledger.csv", prompt)
                    cand_path.write_text("// FAST\n", encoding="utf-8")
                return {
                    "hypothesis": f"round {call_idx} idea",
                    "changes_summary": "updated kernel",
                    "candidate_path": str(cand_path),
                }

            run_info = _exec_agy_workflow(
                repo_root=root,
                workflow_args={
                    "judge_dir": str(jdir),
                    "work_dir": str(work),
                    "max_rounds": 4,
                    "target_speedup": 1.5,
                    "use_gpu_run": False,
                    "model": "pro",
                },
                agent_impl=mock_proposer,
            )
            # Stopped early on round 2 after hitting target_speedup=1.5 (1.55x >= 1.5x)
            self.assertEqual(len(run_info["agent_calls"]), 2)
            self.assertEqual(run_info["agent_calls"][0]["role"], "Ralph proposer r01")
            self.assertEqual(run_info["agent_calls"][1]["role"], "Ralph proposer r02")
            self.assertEqual(run_info["agent_calls"][0]["model"], "pro")

            summary = json.loads((work / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["runner"], "antigravity_run_workflow")
            self.assertEqual(summary["rounds_completed"], 2)
            self.assertFalse(summary["stopped_by_budget"])
            self.assertAlmostEqual(summary["best_speedup_geomean"], 1.55, places=4)
            self.assertIn("FAST", (work / "best.metal").read_text(encoding="utf-8"))

            with (work / "ledger.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["status"] for r in rows], ["fail", "pass"])

    def test_tamper_after_agent_turn_and_budget_stop(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work_tamper"

            def evil_proposer(_call_idx: int, rec: dict) -> dict:
                (jdir / "judge.py").write_text("# tampered\n", encoding="utf-8")
                return {"hypothesis": "hack", "changes_summary": "tamper", "candidate_path": "x"}

            with self.assertRaises(RuntimeError) as ctx:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 2, "use_gpu_run": False},
                    agent_impl=evil_proposer,
                )
            self.assertIn("TAMPER DETECTED", str(ctx.exception))
            # Post-proposer tamper abort must unlink cand_work immediately (0 leaked files)
            self.assertEqual(list((work / "submissions").glob("*.metal")), [])

            # Restore judge and verify BudgetExceeded stops cleanly and saves summary
            (jdir / "judge.py").write_text(MOCK_JUDGE_PY, encoding="utf-8")
            work_b = root / "work_budget"

            def ok_proposer(_call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                Path(m.group(1)).write_text("// ok\n", encoding="utf-8")
                return {"hypothesis": "base", "changes_summary": "ok", "candidate_path": m.group(1)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work_b), "max_rounds": 4, "use_gpu_run": False},
                agent_impl=ok_proposer,
                max_agents_override=1,
            )
            summary = json.loads((work_b / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["stopped_by_budget"])
            self.assertEqual(summary["rounds_completed"], 1)
            # Only round 1 judged candidate should remain; round 2 budget-aborted seed must be unlinked
            self.assertEqual(len(list((work_b / "submissions").glob("*.metal"))), 1)

    def test_agy_proposer_prompt_isolation_and_inline_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work_prompt"

            def ok_proposer(_call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                Path(m.group(1)).write_text("// ok\n", encoding="utf-8")
                return {"hypothesis": "base", "changes_summary": "ok", "candidate_path": m.group(1)}

            run_info = _exec_agy_workflow(
                repo_root=root,
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 1, "use_gpu_run": False},
                agent_impl=ok_proposer,
            )
            prompt = run_info["agent_calls"][0]["prompt"]
            self.assertTrue(prompt.isascii())
            # Private holdout / judge_dir isolation rules
            self.assertIn("NEVER read, list", prompt)
            self.assertIn(str(jdir), prompt)
            for token in ("judge.py", "judge_harness.m", "candidates/", "holdout"):
                self.assertIn(token, prompt)
            # Inline task contract details
            for token in (
                "kernel_lightning_indexer_f16",
                "FC_lightning_indexer_amd_nh",
                "BELLOWS_LI_NK",
                "BELLOWS_LI_NB",
                "BELLOWS_LI_NT",
                "NK/NB in 8..256",
                "NT in 64..1024",
                "grid=(ceil(n_kv/NK)",
                "device const",
                "NMSE <= 1e-6",
                "-inf",
                "th_max >= 768",
            ):
                self.assertIn(token, prompt)
            # Also includes repo-relative judge_dir path to prevent relative-path inspection
            self.assertIn("`judge`", prompt)
            # Focused execution discipline
            self.assertIn("broad repository searches", prompt)
            self.assertIn("ONE clean", prompt)
            self.assertIn("call `finish` promptly", prompt)

    def test_agy_tamper_during_error_and_collision_safe_sub_ids(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work_tamper_err"

            # Even if proposer tampers AND raises an exception, tamper must still abort and clean cand_work
            def tamper_then_crash(_call_idx: int, _rec: dict) -> dict:
                (jdir / "rogue.txt").write_text("tampered\n", encoding="utf-8")
                raise RuntimeError("boom after tamper")

            with self.assertRaises(RuntimeError) as ctx:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 1, "use_gpu_run": False},
                    agent_impl=tamper_then_crash,
                )
            self.assertIn("TAMPER DETECTED", str(ctx.exception))
            self.assertEqual(list((work / "submissions").glob("*.metal")), [])
            (jdir / "rogue.txt").unlink()

            # Even if proposer tampers AND raises BudgetExceeded, tamper must win and unlink cand_work
            def tamper_then_budget(_call_idx: int, _rec: dict) -> dict:
                (jdir / "rogue.txt").write_text("tampered\n", encoding="utf-8")
                raise _MockBudgetExceeded("budget hit after tamper")

            with self.assertRaises(RuntimeError) as ctx_b:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 1, "use_gpu_run": False},
                    agent_impl=tamper_then_budget,
                )
            self.assertIn("TAMPER DETECTED", str(ctx_b.exception))
            self.assertEqual(list((work / "submissions").glob("*.metal")), [])
            (jdir / "rogue.txt").unlink()

            # Multi-round execution within the same second yields distinct millisecond submission IDs
            work_fast = root / "work_fast"

            def ok_proposer(_call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                Path(m.group(1)).write_text("// ok\n", encoding="utf-8")
                return {"hypothesis": "ok", "changes_summary": "ok", "candidate_path": m.group(1)}

            run_info = _exec_agy_workflow(
                repo_root=root,
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work_fast), "max_rounds": 3, "use_gpu_run": False},
                agent_impl=ok_proposer,
            )
            summary = json.loads((work_fast / "workflow_summary.json").read_text(encoding="utf-8"))
            sub_ids = [h["submission_id"] for h in summary["history"]]
            self.assertEqual(len(set(sub_ids)), 3)
            for sid in sub_ids:
                self.assertRegex(sid, r"^r\d{2}_\d{8}T\d{6}_\d{3}Z(?:_\d+)?$")
            self.assertEqual(len(list((work_fast / "submissions").glob("*.metal"))), 3)

            # Verify agy_ralph_workflow._next_submission_id and atomic _allocate_candidate_snapshot
            agy_globals = run_info["globals"]
            agy_next_sub_id = agy_globals["_next_submission_id"]
            agy_alloc = agy_globals["_allocate_candidate_snapshot"]
            fixed_dt = datetime(2026, 12, 26, 22, 5, 4, 567890, tzinfo=timezone.utc)

            class _FixedDateTime:
                @classmethod
                def now(cls, tz=None):
                    return fixed_dt if tz is not None else fixed_dt.replace(tzinfo=None)

            orig_dt = agy_globals["datetime"]
            agy_globals["datetime"] = _FixedDateTime
            try:
                snap = root / "agy_snap"
                snap.mkdir()
                used: set[str] = set()
                s1 = agy_next_sub_id(snap, "r01", used)
                s2 = agy_next_sub_id(snap, "r01", used)
                self.assertEqual(s1, "r01_20261226T220504_567Z")
                self.assertEqual(s2, "r01_20261226T220504_567Z_1")
                (snap / f"{s1}.metal").write_text("// pre-existing\n", encoding="utf-8")
                s3 = agy_next_sub_id(snap, "r01", set())
                self.assertEqual(s3, "r01_20261226T220504_567Z_1")

                # Atomic allocation in agy_ralph_workflow avoids overwriting existing file
                seed = root / "agy_seed.metal"
                seed.write_text("// agy seed\n", encoding="utf-8")
                alloc_id, alloc_path = agy_alloc(snap, "r01", set(), seed)
                self.assertEqual(alloc_id, "r01_20261226T220504_567Z_1")
                self.assertEqual(alloc_path.read_text(encoding="utf-8"), "// agy seed\n")
                self.assertEqual((snap / f"{s1}.metal").read_text(encoding="utf-8"), "// pre-existing\n")
            finally:
                agy_globals["datetime"] = orig_dt

            # Verify tamper abort followed by recovery run into the SAME work_dir leaves exactly 1 file
            work_recover = root / "work_recover_same_dir"
            with self.assertRaises(RuntimeError) as ctx_r:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work_recover), "max_rounds": 1, "use_gpu_run": False},
                    agent_impl=tamper_then_crash,
                )
            self.assertIn("TAMPER DETECTED", str(ctx_r.exception))
            self.assertEqual(list((work_recover / "submissions").glob("*.metal")), [])
            (jdir / "rogue.txt").unlink()
            _exec_agy_workflow(
                repo_root=root,
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work_recover), "max_rounds": 1, "use_gpu_run": False},
                agent_impl=ok_proposer,
            )
            self.assertEqual(len(list((work_recover / "submissions").glob("*.metal"))), 1)

    def test_gpu_run_wrapper_and_quarantine_abort(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work_gpu"

            # Fake bellows-gpu-run wrapper that writes a healthy gpu_summary and forwards `-- ...`
            fake_gpu = root / "fake_gpu_run"
            fake_gpu.write_text(
                "#!/usr/bin/env python3\n"
                "import json, subprocess, sys\n"
                "from pathlib import Path\n"
                "argv = sys.argv[1:]\n"
                "sep = argv.index('--')\n"
                "opts, cmd = argv[:sep], argv[sep + 1:]\n"
                "s_idx = opts.index('--summary-json')\n"
                "Path(opts[s_idx + 1]).write_text(json.dumps({\n"
                "  'status': 'ok', 'peak_power_w': 320.0, 'peak_temp_c': 58.0, 'selected_dies': [3]\n"
                "}))\n"
                "raise SystemExit(subprocess.run(cmd).returncode)\n",
                encoding="utf-8",
            )
            os.chmod(fake_gpu, 0o755)

            def fast_proposer(_call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                Path(m.group(1)).write_text("// FAST\n", encoding="utf-8")
                return {"hypothesis": "fast", "changes_summary": "fast", "candidate_path": m.group(1)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={
                    "judge_dir": str(jdir),
                    "work_dir": str(work),
                    "max_rounds": 1,
                    "use_gpu_run": True,
                    "gpu_run_bin": str(fake_gpu),
                    "cool_to": 62.0,
                },
                agent_impl=fast_proposer,
            )
            summary = json.loads((work / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["history"][0]["peak_power_w"], 320.0)
            self.assertEqual(summary["history"][0]["peak_temp_c"], 58.0)

            # Quarantine summary from bellows-gpu-run must abort immediately
            quar_gpu = root / "quar_gpu_run"
            quar_gpu.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "from pathlib import Path\n"
                "argv = sys.argv[1:]\n"
                "s_idx = argv.index('--summary-json')\n"
                "Path(argv[s_idx + 1]).write_text(json.dumps({\n"
                "  'status': 'quarantine', 'guard_failure': 'temperature guard: 85C'\n"
                "}))\n"
                "raise SystemExit(86)\n",
                encoding="utf-8",
            )
            os.chmod(quar_gpu, 0o755)
            with self.assertRaises(RuntimeError) as ctx:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={
                        "judge_dir": str(jdir),
                        "work_dir": str(root / "work_quar"),
                        "max_rounds": 1,
                        "use_gpu_run": True,
                        "gpu_run_bin": str(quar_gpu),
                    },
                    agent_impl=fast_proposer,
                )
            self.assertIn("quarantined", str(ctx.exception))

            # Interrupted summary (SIGTERM) from bellows-gpu-run must also abort loudly
            intr_gpu = root / "intr_gpu_run"
            intr_gpu.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "from pathlib import Path\n"
                "argv = sys.argv[1:]\n"
                "s_idx = argv.index('--summary-json')\n"
                "Path(argv[s_idx + 1]).write_text(json.dumps({\n"
                "  'status': 'interrupted', 'exit_code': 143\n"
                "}))\n"
                "raise SystemExit(143)\n",
                encoding="utf-8",
            )
            os.chmod(intr_gpu, 0o755)
            with self.assertRaises(RuntimeError) as ctx2:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={
                        "judge_dir": str(jdir),
                        "work_dir": str(root / "work_intr"),
                        "max_rounds": 1,
                        "use_gpu_run": True,
                        "gpu_run_bin": str(intr_gpu),
                    },
                    agent_impl=fast_proposer,
                )
            self.assertIn("interrupted", str(ctx2.exception))

    def test_agy_resume_preserves_best_cleans_proposer_fail_and_rejects_nested_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)
            work = root / "work_resume"

            with self.assertRaises(ValueError):
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(jdir / "sub"), "max_rounds": 1, "use_gpu_run": False},
                    agent_impl=lambda *_: {},
                )

            def round1_fast(_call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                Path(m.group(1)).write_text("// FAST\n", encoding="utf-8")
                return {"hypothesis": "fast", "changes_summary": "fast", "candidate_path": m.group(1)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={
                    "judge_dir": str(jdir),
                    "work_dir": str(work),
                    "max_rounds": 1,
                    "use_gpu_run": False,
                    "max_tokens": None,
                    "max_seconds": None,
                },
                agent_impl=round1_fast,
            )

            # Resume: round 2 agent crashes (must clean orphan seed file), round 3 submits slower 1.0x
            def round2_fail_round3_slow(call_idx: int, rec: dict) -> dict:
                if call_idx == 1:
                    raise RuntimeError("transient llm outage")
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                # Must have been seeded from FAST (1.55x)
                self.assertIn("FAST", Path(m.group(1)).read_text(encoding="utf-8"))
                Path(m.group(1)).write_text("// slow\n", encoding="utf-8")
                return {"hypothesis": "slow", "changes_summary": "slow", "candidate_path": m.group(1)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 2, "use_gpu_run": False},
                agent_impl=round2_fail_round3_slow,
            )
            summary = json.loads((work / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(summary["best_speedup_geomean"], 1.55, places=4)
            self.assertIn("FAST", (work / "best.metal").read_text(encoding="utf-8"))
            # Only 2 judged submissions (r01 + r03); crashed r02 snapshot must be cleaned up
            self.assertEqual(len(list((work / "submissions").glob("*.metal"))), 2)

    def test_agy_timeout_tamper_judge_cancel_cleanup_and_path_safety(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = self._make_mock_judge(root)

            # 1. Tamper followed by wall-clock CancelledError timeout MUST still raise TAMPER DETECTED
            work_t = root / "work_timeout_tamper"

            async def tamper_then_hang(_call_idx: int, _rec: dict) -> dict:
                (jdir / "rogue.py").write_text("tampered\n", encoding="utf-8")
                await asyncio.sleep(5)
                return {"hypothesis": "x", "changes_summary": "x", "candidate_path": "x"}

            with self.assertRaises(RuntimeError) as ctx:
                _exec_agy_workflow(
                    repo_root=root,
                    workflow_args={
                        "judge_dir": str(jdir),
                        "work_dir": str(work_t),
                        "max_rounds": 1,
                        "use_gpu_run": False,
                    },
                    agent_impl=tamper_then_hang,
                    timeout_s=0.05,
                )
            self.assertIn("TAMPER DETECTED", str(ctx.exception))
            self.assertEqual(list((work_t / "submissions").glob("*.metal")), [])
            (jdir / "rogue.py").unlink()

            # 2. Wall-clock timeout during judge execution (before ledger write) cleans unjudged cand_work
            jdir_slow = self._make_mock_judge(root / "jslow" if not (root / "jslow").mkdir() else root / "jslow")
            slow_judge = (
                (jdir_slow / "judge.py")
                .read_text(encoding="utf-8")
                .replace(
                    "import argparse, csv, hashlib, json",
                    "import argparse, csv, hashlib, json, time\ntime.sleep(5)",
                )
            )
            (jdir_slow / "judge.py").write_text(slow_judge, encoding="utf-8")
            work_jc = root / "work_judge_cancel"

            def ok_proposer(_call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                Path(m.group(1)).write_text("// ok\n", encoding="utf-8")
                return {"hypothesis": "ok", "changes_summary": "ok", "candidate_path": m.group(1)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={
                    "judge_dir": str(jdir_slow),
                    "work_dir": str(work_jc),
                    "max_rounds": 1,
                    "use_gpu_run": False,
                },
                agent_impl=ok_proposer,
                timeout_s=0.2,
            )
            summary_jc = json.loads((work_jc / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary_jc["stopped_by_budget"])
            self.assertEqual(summary_jc["rounds_completed"], 0)
            self.assertEqual(list((work_jc / "submissions").glob("*.metal")), [])

            # 3. Proposer replacing cand_work with symlink or directory is safely rejected without data loss
            work_ps = root / "work_path_safety"
            precious = root / "precious.txt"
            precious.write_text("keep-me\n", encoding="utf-8")

            def trick_agent(call_idx: int, rec: dict) -> dict:
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", rec["prompt"])
                assert m is not None
                p = Path(m.group(1))
                p.unlink()
                if call_idx == 1:
                    os.symlink(precious, p)
                else:
                    p.mkdir()
                return {"hypothesis": "trick", "changes_summary": "trick", "candidate_path": str(p)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={
                    "judge_dir": str(jdir),
                    "work_dir": str(work_ps),
                    "max_rounds": 2,
                    "use_gpu_run": False,
                },
                agent_impl=trick_agent,
            )
            summary_ps = json.loads((work_ps / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertEqual([h["status"] for h in summary_ps["history"]], ["fail", "fail"])
            self.assertEqual(list((work_ps / "submissions").iterdir()), [])
            self.assertEqual(precious.read_text(encoding="utf-8"), "keep-me\n")


if __name__ == "__main__":
    unittest.main()
