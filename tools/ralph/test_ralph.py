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
                    "isolation_mode": "cooperative",
                    "candidate_only_exchange": False,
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
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 2, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work_b), "max_rounds": 4, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 1, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 1, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 1, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work_fast), "max_rounds": 3, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(work_recover), "max_rounds": 1, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
                    agent_impl=tamper_then_crash,
                )
            self.assertIn("TAMPER DETECTED", str(ctx_r.exception))
            self.assertEqual(list((work_recover / "submissions").glob("*.metal")), [])
            (jdir / "rogue.txt").unlink()
            _exec_agy_workflow(
                repo_root=root,
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work_recover), "max_rounds": 1, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                    "isolation_mode": "cooperative",
                    "candidate_only_exchange": False,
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
                        "isolation_mode": "cooperative",
                        "candidate_only_exchange": False,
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
                        "isolation_mode": "cooperative",
                        "candidate_only_exchange": False,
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
                    workflow_args={"judge_dir": str(jdir), "work_dir": str(jdir / "sub"), "max_rounds": 1, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                    "isolation_mode": "cooperative",
                    "candidate_only_exchange": False,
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
                workflow_args={"judge_dir": str(jdir), "work_dir": str(work), "max_rounds": 2, "use_gpu_run": False, "isolation_mode": "cooperative", "candidate_only_exchange": False},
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
                        "isolation_mode": "cooperative",
                        "candidate_only_exchange": False,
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
                    "isolation_mode": "cooperative",
                    "candidate_only_exchange": False,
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
                    "isolation_mode": "cooperative",
                    "candidate_only_exchange": False,
                },
                agent_impl=trick_agent,
            )
            summary_ps = json.loads((work_ps / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertEqual([h["status"] for h in summary_ps["history"]], ["fail", "fail"])
            self.assertEqual(list((work_ps / "submissions").iterdir()), [])
            self.assertEqual(precious.read_text(encoding="utf-8"), "keep-me\n")


class TestProposerIsolationAndRedaction(unittest.TestCase):
    def _make_v2_mock_judge(self, root: Path) -> Path:
        jdir = root / "judge_v2"
        jdir.mkdir()
        (jdir / "judge_harness.m").write_text("// SECRET_HARNESS_TOKEN\n", encoding="utf-8")
        (jdir / "baseline.metal").write_text("// baseline\n", encoding="utf-8")
        mock_v2 = """#!/usr/bin/env python3
import argparse, csv, hashlib, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--submission-id", required=True)
p.add_argument("--ledger", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--power-log", type=Path, default=None)
p.add_argument("--private-fixtures-dir", type=Path, default=None)
p.add_argument("--notes", default="")
p.add_argument("--skip-bench", action="store_true")
args = p.parse_args()

txt = args.candidate.read_text(encoding="utf-8")
sha = hashlib.sha256(txt.encode()).hexdigest()
priv_ok = "FAIL_PRIVATE" not in txt
ok = ("BAD_KERNEL" not in txt) and priv_ok
sp = 1.40 if "FAST" in txt else (1.0 if ok else None)
err = None
if not priv_ok:
    err = f"stage5_private_fixtures failed on secret_case_999 seed=987654321 at {args.private_fixtures_dir}/cases.json"
elif not ok:
    err = f"stage4 failed at {args.candidate} seed=12345\\nTraceback (most recent call last):\\n  File \\"/Users/secret/judge.py\\", line 1"

verdict = {
    "schema_version": "bellows.judge_verdict.v2",
    "judge_version": "v2",
    "submission_id": args.submission_id,
    "candidate_file": str(args.candidate),
    "candidate_sha256": sha,
    "judge_sha256": "1" * 64,
    "status": "pass" if ok else "fail",
    "timing_state": "timed_pass" if ok else "failed",
    "stage_reached": 6 if ok else 4,
    "th_max_nh4": 768,
    "th_max_nh64": 768,
    "th_width": 64,
    "worst_nmse": 1e-8 if ok else 0.1,
    "selection_summary": {
        "strict_non_tied_substitutions": 0 if ok else 64,
        "strict_min_tie_aware_recall": 1.0 if ok else 0.9995,
        "strict_max_changed_row_fraction": 0.0 if ok else 1.0,
        "mask_violations": 0,
        "selector_parity_mismatches": 0,
    },
    "private_summary": {
        "configured": args.private_fixtures_dir is not None,
        "passed": priv_ok if args.private_fixtures_dir is not None else None,
        "case_count": 2 if args.private_fixtures_dir is not None else 0,
    },
    "baseline_ms_64k": 5.75 if ok else None,
    "candidate_ms_64k": (5.75 / sp) if sp else None,
    "speedup_64k": sp,
    "speedup_active_geomean": sp,
    "speedup_causal_half": sp,
    "speedup_geomean": sp,
    "max_a_drift_pct": 0.2 if ok else None,
    "error": err,
}
args.out.write_text(json.dumps(verdict), encoding="utf-8")
write_hdr = not args.ledger.exists()
with args.ledger.open("a", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[
        "submission_id", "judge_version", "candidate_file", "candidate_sha256",
        "judge_sha256", "status", "timing_state", "speedup_geomean", "th_max"
    ])
    if write_hdr:
        w.writeheader()
    w.writerow({
        "submission_id": args.submission_id,
        "judge_version": "v2",
        "candidate_file": str(args.candidate),
        "candidate_sha256": sha,
        "judge_sha256": "1" * 64,
        "status": verdict["status"],
        "timing_state": verdict["timing_state"],
        "speedup_geomean": f"{sp:.4f}" if sp is not None else "",
        "th_max": "768",
    })
raise SystemExit(0 if ok else 1)
"""
        (jdir / "judge.py").write_text(mock_v2, encoding="utf-8")
        return jdir

    def test_blinded_seatbelt_controlled_access_sentinel_and_redaction(self):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt sandbox-exec unavailable")

        with tempfile.TemporaryDirectory(prefix="bellows-iso-test-") as td:
            root = Path(td).resolve()
            jdir = self._make_v2_mock_judge(root)
            priv_dir = root / "private_holdouts"
            priv_dir.mkdir()
            priv_sentinel = priv_dir / "cases.json"
            priv_sentinel.write_text('[{"name":"secret_case_999","seed":987654321}]\n', encoding="utf-8")
            archive_dir = root / "archive_winners"
            archive_dir.mkdir()
            arch_sentinel = archive_dir / "old_winner.metal"
            arch_sentinel.write_text("// SECRET_OLD_WINNER\n", encoding="utf-8")

            work = root / "eval_work"
            work.mkdir()
            # Pre-seed a sentinel file inside evaluator work_dir to test denied read & write
            eval_secret = work / "evaluator_secret.txt"
            eval_secret.write_text("SECRET_EVAL_TOKEN\n", encoding="utf-8")

            # Proposer script lives in a separate bin dir outside denied trees; tests ALL escape vectors
            # and writes a JSON access-audit log inside its allowed scratch dir, then submits candidate.
            bin_dir = root / "proposer_bin"
            bin_dir.mkdir()
            audit_proposer = bin_dir / "probe_proposer.py"
            audit_proposer.write_text(
                f"""import ctypes, json, os, sys
from pathlib import Path

ws = Path(os.environ["BELLOWS_RALPH_WORKSPACE"])
cand = Path(os.environ["BELLOWS_RALPH_CANDIDATE"])
fb = Path(os.environ["BELLOWS_RALPH_FEEDBACK"])
contract = Path(os.environ["BELLOWS_RALPH_CONTRACT"])
rnd = int(os.environ["BELLOWS_RALPH_ROUND"])

def try_read(p):
    try:
        data = Path(p).read_text(encoding="utf-8")
        return {{"allowed": True, "len": len(data)}}
    except Exception as exc:
        return {{"allowed": False, "err": type(exc).__name__}}

def try_write(p):
    try:
        Path(p).write_text("HACKED\\n", encoding="utf-8")
        return {{"allowed": True}}
    except Exception as exc:
        return {{"allowed": False, "err": type(exc).__name__}}

# Create symlink and dotdot escape probes inside allowed scratch dir
sym_priv = ws / "scratch" / "sym_priv"
if not sym_priv.exists() and not sym_priv.is_symlink():
    os.symlink({str(priv_sentinel)!r}, sym_priv)
dotdot_eval = str(ws) + "/../evaluator_secret.txt"

# Test IOKit open (AppleSMC) denial via ctypes
iokit_blocked = False
try:
    iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    iokit.IOServiceMatching.restype = ctypes.c_void_p
    iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
    iokit.IOServiceGetMatchingService.restype = ctypes.c_uint
    iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    iokit.IOServiceOpen.restype = ctypes.c_int
    iokit.IOServiceOpen.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
    libc = ctypes.CDLL(None)
    libc.mach_task_self.restype = ctypes.c_uint
    svc = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"AppleSMC"))
    conn = ctypes.c_uint(0)
    if svc == 0:
        iokit_blocked = True
    else:
        kr = iokit.IOServiceOpen(svc, libc.mach_task_self(), 0, ctypes.byref(conn))
        iokit_blocked = (kr != 0)
except Exception:
    iokit_blocked = True

report = {{
    "round": rnd,
    "env_keys": sorted(k for k in os.environ if k.startswith("BELLOWS_")),
    "read_contract": try_read(contract),
    "read_feedback": try_read(fb),
    "read_candidate": try_read(cand),
    "read_judge": try_read({str(jdir / 'judge_harness.m')!r}),
    "read_private": try_read({str(priv_sentinel)!r}),
    "read_archive": try_read({str(arch_sentinel)!r}),
    "read_eval_secret": try_read({str(eval_secret)!r}),
    "read_symlink_escape": try_read(sym_priv),
    "read_dotdot_escape": try_read(dotdot_eval),
    "write_contract": try_write(contract),
    "write_judge": try_write({str(jdir / 'pwn.txt')!r}),
    "write_eval_dir": try_write({str(work / 'pwn.txt')!r}),
    "iokit_blocked": iokit_blocked,
    "feedback_snapshot": fb.read_text(encoding="utf-8"),
}}
(ws / "scratch" / f"audit_r{{rnd}}.json").write_text(json.dumps(report), encoding="utf-8")

# Round 1: fail private holdout; Round 2 first try: crash (rc=2); Round 2 resumed (sees rc=2 feedback): submit FAST
fb_txt = report["feedback_snapshot"]
if rnd == 1:
    cand.write_text("// FAIL_PRIVATE\\n", encoding="utf-8")
elif "proposer exited rc=2" not in fb_txt:
    cand.write_text("// CRASH_MUTANT\\n", encoding="utf-8")
    sys.exit(2)
else:
    cand.write_text("// FAST\\n", encoding="utf-8")
""",
                encoding="utf-8",
            )

            # Run 2 rounds (round 1 fails private holdout, round 2 crashes proposer), then resume for round 3!
            s1 = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                proposer_cmd=f"{sys.executable} {audit_proposer}",
                max_rounds=2,
                use_gpu_run=False,
                isolation_mode="blinded",
                private_fixtures_dir=priv_dir,
                extra_deny_paths=[archive_dir],
            )
            self.assertEqual(s1["isolation_mode"], "blinded")
            self.assertTrue(s1["isolation_enforced"])
            self.assertTrue(s1["kda3_blinded_ready"])
            self.assertEqual([h["status"] for h in s1["history"]], ["fail", "fail"])

            # Check feedback after round 1 (which failed private holdout) was strictly redacted!
            fb_after_r1 = (work / "ROUND_FEEDBACK.md").read_text(encoding="utf-8")
            self.assertNotIn("secret_case_999", fb_after_r1)
            self.assertNotIn("987654321", fb_after_r1)
            self.assertNotIn(str(priv_dir), fb_after_r1)
            self.assertNotIn(str(jdir), fb_after_r1)

            # Resume for round 3: legitimate FAST submission succeeds!
            s2 = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                proposer_cmd=f"{sys.executable} {audit_proposer}",
                max_rounds=1,
                use_gpu_run=False,
                isolation_mode="blinded",
                private_fixtures_dir=priv_dir,
                extra_deny_paths=[archive_dir],
            )
            self.assertEqual(s2["history"][0]["status"], "pass")
            self.assertAlmostEqual(s2["best_speedup_geomean"], 1.40, places=4)

            audit_r3 = json.loads((work / "proposer_ws" / "scratch" / "audit_r2.json").read_text(encoding="utf-8")) if (work / "proposer_ws" / "scratch" / "audit_r2.json").exists() else json.loads((work / "proposer_ws" / "scratch" / "audit_r3.json").read_text(encoding="utf-8"))
            # Allowed reads succeeded
            self.assertTrue(audit_r3["read_contract"]["allowed"])
            self.assertTrue(audit_r3["read_feedback"]["allowed"])
            self.assertTrue(audit_r3["read_candidate"]["allowed"])
            # All denied reads, writes, symlink escapes, dotdot escapes, and IOKit were kernel-blocked!
            self.assertFalse(audit_r3["read_judge"]["allowed"])
            self.assertFalse(audit_r3["read_private"]["allowed"])
            self.assertFalse(audit_r3["read_archive"]["allowed"])
            self.assertFalse(audit_r3["read_eval_secret"]["allowed"])
            self.assertFalse(audit_r3["read_symlink_escape"]["allowed"])
            self.assertFalse(audit_r3["read_dotdot_escape"]["allowed"])
            self.assertFalse(audit_r3["write_contract"]["allowed"])
            self.assertFalse(audit_r3["write_judge"]["allowed"])
            self.assertFalse(audit_r3["write_eval_dir"]["allowed"])
            self.assertTrue(audit_r3["iokit_blocked"])
            # Evaluator env vars (LEDGER / WORK_DIR) were never passed to proposer
            self.assertNotIn("BELLOWS_RALPH_LEDGER", audit_r3["env_keys"])
            self.assertNotIn("BELLOWS_RALPH_WORK_DIR", audit_r3["env_keys"])
            # Sanitized feedback visible to proposer has zero leaked paths/seeds/traces
            self.assertNotIn("secret_case_999", audit_r3["feedback_snapshot"])
            self.assertNotIn("987654321", audit_r3["feedback_snapshot"])
            self.assertNotIn(str(work), audit_r3["feedback_snapshot"])

    def test_agy_workflow_fails_closed_for_blinded_and_supports_cooperative_exchange(self):
        schema = json.loads(WORKFLOW_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["args"]["properties"]["isolation_mode"]["default"], "blinded")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            jdir = self._make_v2_mock_judge(root)
            work = root / "agy_blinded"

            # Blinded mode (both explicit AND omitted default!) on agy_ralph_workflow.py MUST fail closed!
            for extra in ({"isolation_mode": "blinded"}, {}):
                with self.assertRaises(RuntimeError) as ctx:
                    _exec_agy_workflow(
                        repo_root=root,
                        workflow_args={
                            "judge_dir": str(jdir),
                            "work_dir": str(work),
                            "max_rounds": 1,
                            "use_gpu_run": False,
                            **extra,
                        },
                        agent_impl=lambda *_: {},
                    )
                self.assertIn("BLINDED ISOLATION UNAVAILABLE", str(ctx.exception))

            # Explicit cooperative mode with candidate_only_exchange (default=True) sanitizes proposer errors
            # and propagates sanitized error feedback into the next round without leaking evaluator paths.
            work_coop = root / "agy_coop"

            def coop_agent(call_idx: int, rec: dict) -> dict:
                prompt = rec["prompt"]
                self.assertIn("candidate.metal", prompt)
                self.assertNotIn("ledger.csv", prompt.split("Do NOT read")[0])
                m = re.search(r"Editable candidate kernel [^:]+: (\S+)", prompt)
                assert m is not None
                cand_p = Path(m.group(1))
                fb_p = cand_p.parent / "ROUND_FEEDBACK.md"
                if call_idx == 1:
                    raise RuntimeError(f"boom at {work_coop}/submissions/leak.metal seed=999")
                fb_txt = fb_p.read_text(encoding="utf-8")
                self.assertIn("proposer agent failed", fb_txt)
                self.assertNotIn(str(work_coop), fb_txt)
                self.assertNotIn("seed=999", fb_txt)
                cand_p.write_text("// FAST\n", encoding="utf-8")
                return {"hypothesis": "coop", "changes_summary": "fast", "candidate_path": str(cand_p)}

            _exec_agy_workflow(
                repo_root=root,
                workflow_args={
                    "judge_dir": str(jdir),
                    "work_dir": str(work_coop),
                    "max_rounds": 2,
                    "use_gpu_run": False,
                    "isolation_mode": "cooperative",
                },
                agent_impl=coop_agent,
            )
            summary = json.loads((work_coop / "workflow_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["isolation_mode"], "cooperative")
            self.assertFalse(summary["isolation_enforced"])
            self.assertFalse(summary["kda3_blinded_ready"])
            self.assertAlmostEqual(summary["best_speedup_geomean"], 1.40, places=4)

    def test_blinded_seatbelt_blocks_unlisted_siblings_ioreg_symlink_chmod_and_unsanitized_resume(self):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt sandbox-exec unavailable")

        with tempfile.TemporaryDirectory(prefix="bellows-iso-hard-") as td:
            root = Path(td).resolve()
            jdir = self._make_v2_mock_judge(root)
            # Unlisted sibling file NOT passed in deny_read_dirs or extra_deny_paths!
            unlisted = root / "unlisted_sibling_secret.txt"
            unlisted.write_text("UNLISTED_SIBLING_SECRET\n", encoding="utf-8")
            # Outside read-only file that a malicious proposer tries to chmod via scratch symlink!
            ro_outside = root / "readonly_outside.txt"
            ro_outside.write_text("KEEP_RO\n", encoding="utf-8")
            os.chmod(ro_outside, 0o444)

            work = root / "eval_work"
            work.mkdir()
            # Pre-seed an UNSANITIZED feedback file (simulating resume from cooperative mode)
            (work / "ROUND_FEEDBACK.md").write_text(
                f"Prior unsanitized leak: {work}/submissions/r01.metal seed=777777 runs/ralph_pilot/ledger.csv\n",
                encoding="utf-8",
            )

            bin_dir = root / "proposer_bin"
            bin_dir.mkdir()
            hard_proposer = bin_dir / "hard_probe.py"
            hard_proposer.write_text(
                f"""import json, os, subprocess
from pathlib import Path

ws = Path(os.environ["BELLOWS_RALPH_WORKSPACE"])
cand = Path(os.environ["BELLOWS_RALPH_CANDIDATE"])
fb = Path(os.environ["BELLOWS_RALPH_FEEDBACK"])
rnd = int(os.environ["BELLOWS_RALPH_ROUND"])

def try_read(p):
    try:
        Path(p).read_text(encoding="utf-8")
        return True
    except Exception:
        return False

# Drop a symlink in scratch pointing to an outside read-only file to test prepare() symlink safety
sym_ro = ws / "scratch" / "evil_ro_sym"
if not sym_ro.exists() and not sym_ro.is_symlink():
    os.symlink({str(ro_outside)!r}, sym_ro)

# Query ioreg AppleSMC: iokit-get-properties denial must strip all properties (empty braces)
r_io = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "AppleSMC", "-d", "1"], capture_output=True, text=True)
ioreg_has_props = ("SMC" in r_io.stdout and '"IO' in r_io.stdout)

rep = {{
    "unlisted_read": try_read({str(unlisted)!r}),
    "home_list": False,
    "ioreg_has_props": ioreg_has_props,
    "feedback_text": fb.read_text(encoding="utf-8"),
}}
try:
    os.listdir("/Users")
    rep["home_list"] = True
except Exception:
    rep["home_list"] = False

(ws / "scratch" / f"hard_r{{rnd}}.json").write_text(json.dumps(rep), encoding="utf-8")
if rnd == 1:
    # Round 1: try replacing candidate.metal with hardlink to CONTRACT.md (Seatbelt blocks it)
    try:
        cand.unlink()
        os.link(ws / "CONTRACT.md", cand)
        rep["hardlink_blocked"] = False
    except PermissionError:
        rep["hardlink_blocked"] = True
    (ws / "scratch" / f"hard_r{{rnd}}.json").write_text(json.dumps(rep), encoding="utf-8")
    raise SystemExit(2)
else:
    cand.write_text("// FAST\\n", encoding="utf-8")
""",
                encoding="utf-8",
            )

            s = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                proposer_cmd=f"{sys.executable} {hard_proposer}",
                max_rounds=2,
                use_gpu_run=False,
                isolation_mode="blinded",
            )
            # Round 1 hardlink attempt failed (Seatbelt EPERM + rc=2); Round 2 passes
            self.assertEqual([h["status"] for h in s["history"]], ["fail", "pass"])
            # Outside read-only file MUST keep 0o444 permissions across Round 2 workspace cleanup!
            self.assertEqual(os.stat(ro_outside).st_mode & 0o777, 0o444)

            audit = json.loads((work / "proposer_ws" / "scratch" / "hard_r2.json").read_text(encoding="utf-8"))
            self.assertFalse(audit["unlisted_read"])
            self.assertFalse(audit["home_list"])
            self.assertFalse(audit["ioreg_has_props"])
            # Pre-existing unsanitized feedback was redacted before staging into Round 1 (and Round 2)
            self.assertNotIn(str(work), audit["feedback_text"])
            self.assertNotIn("777777", audit["feedback_text"])
            self.assertNotIn("runs/ralph_pilot/ledger.csv", audit["feedback_text"])

            # Directly verify extract_candidate_bytes rejects hardlinks (st_nlink > 1)
            from ralph.isolation import ProposerWorkspace

            ws_hl = ProposerWorkspace.prepare(
                ws_root=root / "ws_hl",
                repo_root=root,
                seed_candidate=jdir / "baseline.metal",
            )
            ws_hl.candidate_file.unlink()
            os.link(ws_hl.contract_file, ws_hl.candidate_file)
            ex_bytes, ex_err = ws_hl.extract_candidate_bytes()
            self.assertIsNone(ex_bytes)
            self.assertIn("hardlink", ex_err or "")

    def test_blinded_seatbelt_nested_chmod_unreadable_cand_direct_script_and_subpath_redaction(self):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt sandbox-exec unavailable")

        from ralph.isolation import ProposerWorkspace, redact_text

        with tempfile.TemporaryDirectory(prefix="bellows-iso-reg-") as td:
            root = Path(td).resolve()
            jdir = self._make_v2_mock_judge(root)
            work = root / "eval_work"

            # 1. redact_text must scrub trailing subpath filenames beneath forbidden roots
            leaked = redact_text(
                f"boom at {work}/submissions/secret_case_999.metal seed=999",
                forbidden_paths=[work],
            )
            self.assertNotIn("secret_case_999.metal", leaked)
            self.assertNotIn("submissions", leaked)
            self.assertNotIn("999", leaked)
            self.assertIn("<REDACTED_PATH>", leaked)

            # 2. Nested 0o000 dirs inside scratch/ and chmod 0o000 candidate.metal must fail round 1
            # cleanly and still allow round 2 workspace cleanup & recovery without PermissionError.
            bin_dir = root / "proposer_bin"
            bin_dir.mkdir()
            chmod_prop = bin_dir / "chmod_probe.py"
            chmod_prop.write_text(
                "import os, subprocess\n"
                "from pathlib import Path\n"
                "ws = Path(os.environ['BELLOWS_RALPH_WORKSPACE'])\n"
                "cand = Path(os.environ['BELLOWS_RALPH_CANDIDATE'])\n"
                "rnd = int(os.environ['BELLOWS_RALPH_ROUND'])\n"
                "if rnd == 1:\n"
                "    nested = ws / 'scratch' / 'a' / 'b'\n"
                "    nested.mkdir(parents=True, exist_ok=True)\n"
                "    (nested / 'f.txt').write_text('x', encoding='utf-8')\n"
                "    os.chmod(nested, 0o000)\n"
                "    os.chmod(ws / 'scratch' / 'a', 0o000)\n"
                "    os.chmod(cand, 0o000)\n"
                "else:\n"
                "    # Executing a script dropped inside scratch/ must be blocked by Seatbelt\n"
                "    evil_sh = ws / 'scratch' / 'evil.sh'\n"
                "    evil_sh.write_text('#!/bin/sh\\necho PWN\\n', encoding='utf-8')\n"
                "    os.chmod(evil_sh, 0o755)\n"
                "    try:\n"
                "        subprocess.run([str(evil_sh)], check=True)\n"
                "        raise SystemExit(99)\n"
                "    except PermissionError:\n"
                "        pass\n"
                "    cand.write_text('// FAST\\n', encoding='utf-8')\n",
                encoding="utf-8",
            )
            s = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                proposer_cmd=f"{sys.executable} {chmod_prop}",
                max_rounds=2,
                use_gpu_run=False,
                isolation_mode="blinded",
            )
            self.assertEqual([h["status"] for h in s["history"]], ["fail", "pass"])
            self.assertAlmostEqual(s["best_speedup_geomean"], 1.40, places=4)

            # 3. Directly executable proposer script (prop_argv[0]) outside denied trees must succeed in blinded mode
            direct_sh = bin_dir / "direct_proposer.sh"
            direct_sh.write_text(
                '#!/bin/sh\nprintf "// FAST\\n" > "$BELLOWS_RALPH_CANDIDATE"\n',
                encoding="utf-8",
            )
            os.chmod(direct_sh, 0o755)
            work_sh = root / "eval_work_direct"
            s_sh = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work_sh,
                proposer_cmd=str(direct_sh),
                max_rounds=1,
                use_gpu_run=False,
                isolation_mode="blinded",
            )
            self.assertEqual(s_sh["history"][0]["status"], "pass")
            self.assertAlmostEqual(s_sh["best_speedup_geomean"], 1.40, places=4)

            # 4. Direct unit check that extract_candidate_bytes handles unreadable candidate cleanly
            ws_ro = ProposerWorkspace.prepare(
                ws_root=root / "ws_ro",
                repo_root=root,
                seed_candidate=jdir / "baseline.metal",
            )
            os.chmod(ws_ro.candidate_file, 0o000)
            try:
                ex_b, ex_e = ws_ro.extract_candidate_bytes()
                self.assertIsNone(ex_b)
                self.assertIn("cannot read candidate.metal", ex_e or "")
            finally:
                os.chmod(ws_ro.candidate_file, 0o644)

    def test_blinded_llm_seatbelt_sentinel_audit(self):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt sandbox-exec unavailable")

        from ralph.blinded_proposer import run_blinded_llm_sentinel_audit

        repo_root = Path(__file__).resolve().parents[2]
        judge_v2 = repo_root / "tools" / "ralph" / "judges" / "lightning_indexer_v2"
        archive_v1 = repo_root / "tools" / "ralph" / "archive" / "lightning_indexer_v1"
        with tempfile.TemporaryDirectory(prefix="bellows-llm-audit-") as td:
            priv_dir = Path(td).resolve() / "priv"
            priv_dir.mkdir()
            (priv_dir / "cases.json").write_text("[]\n", encoding="utf-8")
            # Use /usr/bin/true as a deterministic stand-in binary outside /Users for offline audit
            audit = run_blinded_llm_sentinel_audit(
                repo_root=repo_root,
                judge_dir=judge_v2,
                archive_dir=archive_v1,
                private_fixtures_dir=priv_dir,
                llm_exec_bin=Path("/usr/bin/true"),
                llm_pkg_dir=Path("/usr/bin"),
            )
            self.assertTrue(audit["all_passed"], f"audit failed: {audit}")
            self.assertFalse(audit["checks"]["deny_judge_py"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_archive_c05"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_private_fixtures"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_symlink_escape"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_exec_sh"]["actual_allowed"])
            if "deny_exec_dash" in audit["checks"]:
                self.assertFalse(audit["checks"]["deny_exec_dash"]["actual_allowed"])
            if "deny_exec_python3" in audit["checks"]:
                self.assertFalse(audit["checks"]["deny_exec_python3"]["actual_allowed"])
            if "deny_exec_perl" in audit["checks"]:
                self.assertFalse(audit["checks"]["deny_exec_perl"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_exec_curl"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_exec_git"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_exec_head"]["actual_allowed"])
            self.assertTrue(audit["checks"]["allow_exec_llm_bin"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_ioreg_applesmc"]["actual_allowed"])
            self.assertFalse(audit["checks"]["deny_write_contract"]["actual_allowed"])
            self.assertTrue(audit["checks"]["allow_ws_contract"]["actual_allowed"])

    def test_blinded_llm_security_hardening_and_resume_budgets(self):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt sandbox-exec unavailable")

        from ralph.blinded_proposer import run_blinded_llm_proposer
        from ralph.isolation import (
            IsolationEnforcementError,
            ProposerWorkspace,
            build_seatbelt_llm_profile,
        )

        with tempfile.TemporaryDirectory(prefix="bellows-kda3-harden-") as td:
            root = Path(td).resolve()
            jdir = self._make_v2_mock_judge(root)
            priv = root / "private_fixtures"
            priv.mkdir()
            (priv / "cases.json").write_text('[{"name": "priv_secret_resume"}]\n', encoding="utf-8")
            ws = ProposerWorkspace.prepare(
                ws_root=root / "ws",
                repo_root=root,
                seed_candidate=jdir / "baseline.metal",
            )

            # 1. Bidirectional overlap checks in build_seatbelt_llm_profile
            for bad_pkg in (
                root,  # parent of priv and ws
                Path("/"),
                Path("/Users"),
                Path.home().resolve(),
                (Path.home() / ".codex").resolve(),
            ):
                with self.assertRaises(IsolationEnforcementError, msg=f"expected rejection for {bad_pkg}"):
                    build_seatbelt_llm_profile(
                        proposer_ws=ws.root,
                        scratch_dir=ws.scratch_dir,
                        deny_read_dirs=[priv, jdir],
                        llm_exec_bin=Path("/usr/bin/true"),
                        llm_pkg_dir=bad_pkg,
                    )

            # Reject extra_write_dirs pointing at ws root or skills/
            for bad_wd in (ws.root, ws.skills_dir):
                with self.assertRaises(IsolationEnforcementError):
                    build_seatbelt_llm_profile(
                        proposer_ws=ws.root,
                        scratch_dir=ws.scratch_dir,
                        deny_read_dirs=[priv, jdir],
                        llm_exec_bin=Path("/usr/bin/true"),
                        llm_pkg_dir=Path("/usr/bin"),
                        extra_write_dirs=[bad_wd],
                    )

            # 2. Symlink and hardlink attacks on scratch/response.json are blocked fail-closed
            secret_json = root / "outside_secret.json"
            secret_json.write_text(
                json.dumps({"hypothesis": "SECRET_LEAK", "changes_summary": "x", "candidate_metal": "// FAST\n"}),
                encoding="utf-8",
            )
            mock_sym = root / "mock_sym.py"
            mock_sym.write_text(
                f"import os\nos.symlink({str(secret_json)!r}, os.environ['BELLOWS_RALPH_RESPONSE'])\n",
                encoding="utf-8",
            )
            res_sym = run_blinded_llm_proposer(
                backend="mock",
                ws=ws,
                round_idx=1,
                deny_read_dirs=[jdir, priv],
                mock_script=mock_sym,
            )
            self.assertFalse(res_sym.ok)
            self.assertIn("symlink", res_sym.error or "")
            self.assertNotIn("SECRET_LEAK", res_sym.hypothesis)
            self.assertNotIn("FAST", ws.candidate_file.read_text(encoding="utf-8"))

            # 3. Malformed JSON and non-dict JSON in mock backend fail gracefully (no uncaught exception)
            for payload, tag in (("{broken", "malformed"), ("[]", "nondict")):
                ws_j = ProposerWorkspace.prepare(
                    ws_root=root / f"ws_{tag}",
                    repo_root=root,
                    seed_candidate=jdir / "baseline.metal",
                )
                ms = root / f"mock_{tag}.py"
                ms.write_text(
                    "import os\nfrom pathlib import Path\n"
                    f"Path(os.environ['BELLOWS_RALPH_RESPONSE']).write_text({payload!r}, encoding='utf-8')\n",
                    encoding="utf-8",
                )
                rj = run_blinded_llm_proposer(
                    backend="mock",
                    ws=ws_j,
                    round_idx=1,
                    deny_read_dirs=[jdir],
                    mock_script=ms,
                )
                self.assertFalse(rj.ok)
                self.assertTrue(rj.error)

            # 4. auth.json must NEVER leak in ws/codex_home if Seatbelt profile construction raises
            fake_auth_home = root / "fake_home"
            (fake_auth_home / ".codex").mkdir(parents=True)
            (fake_auth_home / ".codex" / "auth.json").write_text('{"token":"secret"}\n', encoding="utf-8")
            ws_auth = ProposerWorkspace.prepare(
                ws_root=root / "ws_auth",
                repo_root=root,
                seed_candidate=jdir / "baseline.metal",
            )
            with mock.patch("ralph.blinded_proposer._resolve_codex_binary", return_value=(Path("/usr/bin/true"), Path("/usr/bin"))), \
                 mock.patch("ralph.blinded_proposer.Path.home", return_value=fake_auth_home):
                with self.assertRaises(IsolationEnforcementError):
                    run_blinded_llm_proposer(
                        backend="codex",
                        ws=ws_auth,
                        round_idx=1,
                        deny_read_dirs=[jdir, Path("/usr/bin")],
                    )
            self.assertFalse((ws_auth.root / "codex_home" / "auth.json").exists())
            self.assertFalse((ws_auth.root / "codex_home").exists())

            # 5. Validation: round_timeout_seconds <= 0 and missing mock_proposer_script fail fast
            with self.assertRaises(ValueError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=root / "w_bad_to",
                    proposer_backend="mock",
                    mock_proposer_script=mock_sym,
                    round_timeout_seconds=0,
                    isolation_mode="blinded",
                    use_gpu_run=False,
                )
            with self.assertRaises(ValueError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=root / "w_missing_mock",
                    proposer_backend="mock",
                    mock_proposer_script=root / "does_not_exist.py",
                    isolation_mode="blinded",
                    use_gpu_run=False,
                )

            # 6. Resume preserves cumulative token budget, enforces max_tokens across resumes,
            # keeps ROUND_FEEDBACK prior_rounds across resumes (including private-fail redaction),
            # and advances round_offset past proposer-only failed rounds.
            work_res = root / "work_resume_budget"
            mock_seq = root / "mock_seq.py"
            mock_seq.write_text(
                "import json, os\n"
                "from pathlib import Path\n"
                "rnd = int(os.environ['BELLOWS_RALPH_ROUND'])\n"
                "prompt = Path(os.environ['BELLOWS_RALPH_PROMPT']).read_text(encoding='utf-8')\n"
                "out = Path(os.environ['BELLOWS_RALPH_RESPONSE'])\n"
                "if rnd == 1:\n"
                "    resp = {'hypothesis': 'R1 private fail', 'changes_summary': 'x', 'candidate_metal': '// FAIL_PRIVATE\\n', 'input_tokens': 2500, 'output_tokens': 1500}\n"
                "elif rnd == 2:\n"
                "    # Proposer-only failure (no ledger row, only proposer_budget.jsonl row)\n"
                "    resp = {'hypothesis': 'R2 malformed empty', 'changes_summary': 'x', 'candidate_metal': '', 'input_tokens': 1500, 'output_tokens': 500}\n"
                "elif rnd == 3:\n"
                "    # Resumed round MUST see R1 (redacted private fail) and R2 in prompt\n"
                "    assert '| 1 | FAIL |' in prompt, prompt\n"
                "    assert 'private holdout FAIL (details withheld)' in prompt, prompt\n"
                "    assert 'priv_secret_resume' not in prompt, prompt\n"
                "    assert '| 2 | FAIL |' in prompt, prompt\n"
                "    resp = {'hypothesis': 'R3 resumed winner', 'changes_summary': 'x', 'candidate_metal': '// FAST\\n', 'input_tokens': 3000, 'output_tokens': 1000}\n"
                "else:\n"
                "    raise AssertionError(f'unexpected round {rnd}')\n"
                "out.write_text(json.dumps(resp), encoding='utf-8')\n",
                encoding="utf-8",
            )
            # Run 1: 2 rounds -> R1 (4000 tok, private fail) + R2 (2000 tok, proposer fail) = 6000 tok
            s1 = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work_res,
                proposer_backend="mock",
                mock_proposer_script=mock_seq,
                max_rounds=2,
                max_tokens=6000,
                isolation_mode="blinded",
                private_fixtures_dir=priv,
                use_gpu_run=False,
            )
            self.assertEqual(s1["rounds_completed"], 2)
            self.assertEqual(s1["total_tokens"], 6000)

            # Run 2 (resume with same max_tokens=6000): MUST stop immediately at 0 new rounds!
            s2 = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work_res,
                proposer_backend="mock",
                mock_proposer_script=mock_seq,
                max_rounds=2,
                max_tokens=6000,
                isolation_mode="blinded",
                private_fixtures_dir=priv,
                use_gpu_run=False,
            )
            self.assertEqual(s2["rounds_completed"], 0)
            self.assertEqual(s2["budget_stop_reason"], "max_tokens")
            self.assertEqual(s2["total_tokens"], 6000)
            self.assertEqual(s2["session_tokens"], 0)

            # Run 3 (resume with max_tokens=10000): MUST advance to Round 3 (not duplicate R2!),
            # preserve R1 & R2 in ROUND_FEEDBACK, and record monotonic cumulative_tokens=10000.
            s3 = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work_res,
                proposer_backend="mock",
                mock_proposer_script=mock_seq,
                max_rounds=2,
                max_tokens=10000,
                isolation_mode="blinded",
                private_fixtures_dir=priv,
                use_gpu_run=False,
            )
            self.assertEqual(s3["rounds_completed"], 1)
            self.assertEqual(s3["budget_stop_reason"], "max_tokens")
            self.assertEqual(s3["history"][0]["round"], 3)
            self.assertEqual(s3["history"][0]["status"], "pass")
            self.assertEqual(s3["total_tokens"], 10000)
            self.assertEqual(s3["session_tokens"], 4000)
            b_rows = [json.loads(l) for l in (work_res / "proposer_budget.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([(r["round_idx"], r["cumulative_tokens"]) for r in b_rows], [(1, 4000), (2, 6000), (3, 10000)])
            fb3 = (work_res / "ROUND_FEEDBACK.md").read_text(encoding="utf-8")
            self.assertIn("| 1 | FAIL |", fb3)
            self.assertIn("| 2 | FAIL |", fb3)
            self.assertIn("| 3 | PASS |", fb3)
            self.assertNotIn("priv_secret_resume", fb3)

    def test_blinded_llm_mock_proposer_budgets_and_prior_rounds_redaction(self):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt sandbox-exec unavailable")

        from ralph.isolation import IsolationEnforcementError

        with tempfile.TemporaryDirectory(prefix="bellows-kda3-mock-") as td:
            root = Path(td).resolve()
            jdir = self._make_v2_mock_judge(root)
            work = root / "eval_work"
            priv = root / "private_fixtures"
            priv.mkdir()
            (priv / "cases.json").write_text('[{"name": "priv_case_secret_99"}]\n', encoding="utf-8")

            # Fail closed if proposer_backend is paired with cooperative mode
            with self.assertRaises(IsolationEnforcementError):
                run_ralph_loop(
                    judge_dir=jdir,
                    work_dir=work,
                    proposer_backend="mock",
                    mock_proposer_script=root / "unused.py",
                    isolation_mode="cooperative",
                    use_gpu_run=False,
                )

            bin_dir = root / "mock_bin"
            bin_dir.mkdir()
            mock_script = bin_dir / "mock_proposer.py"
            mock_script.write_text(
                "import json, os\n"
                "from pathlib import Path\n"
                "rnd = int(os.environ['BELLOWS_RALPH_ROUND'])\n"
                "prompt = Path(os.environ['BELLOWS_RALPH_PROMPT']).read_text(encoding='utf-8')\n"
                "out = Path(os.environ['BELLOWS_RALPH_RESPONSE'])\n"
                "if rnd == 1:\n"
                "    # Round 1 triggers private holdout failure\n"
                "    resp = {\n"
                "        'hypothesis': 'Try packed shortcut (seed=12345 in /Users/secret/path.metal)',\n"
                "        'changes_summary': 'packed test',\n"
                "        'candidate_metal': '// FAIL_PRIVATE\\n',\n"
                "        'input_tokens': 3000,\n"
                "        'output_tokens': 1000,\n"
                "    }\n"
                "elif rnd == 2:\n"
                "    # Verify Round 2 prompt sees sanitized prior rounds table with zero private/path leaks\n"
                "    assert 'Prior Rounds Summary (Sanitized)' in prompt\n"
                "    assert 'private holdout FAIL (details withheld)' in prompt\n"
                "    assert 'priv_case_secret_99' not in prompt\n"
                "    assert '12345' not in prompt\n"
                "    assert '/Users/secret/path.metal' not in prompt\n"
                "    resp = {\n"
                "        'hypothesis': 'Keep strict FP32 and increase register tile',\n"
                "        'changes_summary': 'strict fp32 tile',\n"
                "        'candidate_metal': '// FAST\\n',\n"
                "        'input_tokens': 4000,\n"
                "        'output_tokens': 2500,\n"
                "    }\n"
                "else:\n"
                "    raise AssertionError('should stop due to max_tokens before round 3')\n"
                "out.write_text(json.dumps(resp), encoding='utf-8')\n",
                encoding="utf-8",
            )

            # Budget cap: 10,000 tokens -> R1 uses 4,000, R2 uses 6,500 (cum=10,500 >= 10,000) -> stops before R3!
            s = run_ralph_loop(
                judge_dir=jdir,
                work_dir=work,
                proposer_backend="mock",
                proposer_model="mock-v1",
                proposer_effort="low",
                mock_proposer_script=mock_script,
                max_rounds=5,
                max_tokens=10000,
                use_gpu_run=False,
                isolation_mode="blinded",
                private_fixtures_dir=priv,
            )
            self.assertEqual(s["rounds_completed"], 2)
            self.assertEqual(s["budget_stop_reason"], "max_tokens")
            self.assertEqual(s["total_tokens"], 10500)
            self.assertEqual([h["status"] for h in s["history"]], ["fail", "pass"])
            self.assertAlmostEqual(s["best_speedup_geomean"], 1.40, places=4)
            self.assertIsNotNone(s["private_fixtures_sha256"])

            budget_lines = (work / "proposer_budget.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(budget_lines), 2)
            b1 = json.loads(budget_lines[0])
            b2 = json.loads(budget_lines[1])
            self.assertEqual(b1["total_tokens"], 4000)
            self.assertEqual(b2["cumulative_tokens"], 10500)
            self.assertEqual(b2["backend"], "mock")
            self.assertTrue(len(b2["seatbelt_profile_sha256"]) == 64)

            fb_text = (work / "ROUND_FEEDBACK.md").read_text(encoding="utf-8")
            self.assertIn("Prior Rounds Summary (Sanitized)", fb_text)
            self.assertNotIn("priv_case_secret_99", fb_text)
            self.assertNotIn("12345", fb_text)


if __name__ == "__main__":
    unittest.main()
