#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ralph Loop workflow orchestrator for frozen Metal micro-judges in bellows.

Coordinates:
  - Frozen judge tamper detection (SHA-256 fingerprint verified before EVERY round)
  - Isolated workspace & candidate snapshots (never mutates frozen judge directory)
  - Safe hardware execution through tools/bellows-gpu-run (shared flock + AppleSMC guard)
  - Append-only ledger.csv + structured per-round feedback (ROUND_FEEDBACK.md)
  - Pluggable agent proposer (--proposer-cmd) or deterministic candidate replay (--candidates-dir)
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GPU_RUN = REPO_ROOT / "tools" / "bellows-gpu-run"


class JudgeTamperError(RuntimeError):
    """Raised when the frozen judge directory changes between rounds."""


def compute_dir_fingerprint(judge_dir: Path) -> str:
    """Hash all frozen files in judge_dir (excluding candidates/ and __pycache__/)."""
    h = hashlib.sha256()
    files: list[Path] = []
    for p in judge_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(judge_dir)
        parts = rel.parts
        if any(part in ("candidates", "__pycache__") or part.startswith(".") for part in parts):
            continue
        if p.suffix == ".pyc":
            continue
        files.append(p)
    for p in sorted(files, key=lambda x: x.relative_to(judge_dir).as_posix()):
        rel_str = p.relative_to(judge_dir).as_posix()
        h.update(rel_str.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _fmt_opt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def render_feedback(
    round_idx: int,
    verdict: dict[str, Any],
    best_verdict: dict[str, Any] | None,
    gpu_summary: dict[str, Any] | None,
) -> str:
    lines = [
        f"# Ralph Loop Feedback - Round {round_idx}",
        "",
        f"- Submission: `{verdict.get('submission_id')}`",
        f"- Status: **{verdict.get('status', 'unknown').upper()}** (reached Stage {verdict.get('stage_reached', 0)}/5)",
        f"- Candidate: `{verdict.get('candidate_file')}`",
        f"- PSO `th_max`: NH=4 `{_fmt_opt(verdict.get('th_max_nh4'))}`, NH=64 `{_fmt_opt(verdict.get('th_max_nh64'))}`, `th_width={_fmt_opt(verdict.get('th_width'))}`",
        f"- Worst NMSE: `{_fmt_opt(verdict.get('worst_nmse'))}`",
        f"- 64K Active (`pp512@64K`): baseline `{_fmt_opt(verdict.get('baseline_ms_64k'), ' ms')}` -> candidate `{_fmt_opt(verdict.get('candidate_ms_64k'), ' ms')}` (`{_fmt_opt(verdict.get('speedup_64k'), 'x')}`)",
        f"- Geomean speedup: `{_fmt_opt(verdict.get('speedup_geomean'), 'x')}` (max A-B-A drift `{_fmt_opt(verdict.get('max_a_drift_pct'), '%')}`)",
    ]
    if gpu_summary:
        lines.append(
            f"- SMC guard: status=`{gpu_summary.get('status')}` peak_power=`{gpu_summary.get('peak_power_w')}W` "
            f"peak_temp=`{gpu_summary.get('peak_temp_c')}C` dies=`{gpu_summary.get('selected_dies')}`"
        )
    if verdict.get("error"):
        lines.extend(["", "## Failure Detail", "", f"```\n{verdict['error']}\n```"])

    bench = verdict.get("stages", {}).get("stage5_bench_aba", {}).get("shapes", [])
    if bench:
        lines.extend(
            [
                "",
                "## Stage 5 A-B-A Shape Timings (`GPUEndTime - GPUStartTime`)",
                "",
                "| Shape | Base (ms) | Cand (ms) | Speedup | Base TF/s | Cand TF/s | Drift % |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in bench:
            if not s.get("ok"):
                continue
            lines.append(
                f"| `{s['shape']}` | {s['base_ms']:.4f} | {s['b_ms']:.4f} | "
                f"**{s['speedup']:.3f}x** | {s['base_tflops']:.2f} | {s['cand_tflops']:.2f} | "
                f"{s['drift_pct']:.2f}% |"
            )

    if best_verdict is not None:
        lines.extend(
            [
                "",
                "## Best Passing Candidate So Far",
                "",
                f"- `{best_verdict['submission_id']}`: geomean=`{best_verdict['speedup_geomean']:.4f}x`, "
                f"64K=`{best_verdict.get('speedup_64k') or 1.0:.4f}x`, file=`{best_verdict['candidate_file']}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _load_ledger_resume_state(ledger_path: Path) -> tuple[int, dict[str, Any] | None, set[str]]:
    """Return (round_offset, best_verdict_or_none, seen_submission_ids) from an existing ledger.csv."""
    if not ledger_path.exists():
        return 0, None, set()
    row_count = 0
    max_r = 0
    seen_ids: set[str] = set()
    best: dict[str, Any] | None = None
    best_sp = -1.0
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sub_id = (row.get("submission_id") or "").strip()
            if not sub_id:
                continue
            seen_ids.add(sub_id)
            row_count += 1
            m = re.match(r"^r(\d+)_", sub_id)
            if m:
                max_r = max(max_r, int(m.group(1)))
            if (row.get("status") or "").strip().lower() == "pass":
                try:
                    sp = float(row.get("speedup_geomean") or "0.0")
                except ValueError:
                    continue
                if not math.isfinite(sp):
                    continue
                if best is None or sp > best_sp:
                    best_sp = sp
                    sp64_raw = (row.get("speedup_64k") or "").strip()
                    try:
                        sp64: float | None = float(sp64_raw) if sp64_raw else None
                        if sp64 is not None and not math.isfinite(sp64):
                            sp64 = None
                    except ValueError:
                        sp64 = None
                    best = {
                        "submission_id": sub_id,
                        "candidate_file": (row.get("candidate_file") or "").strip(),
                        "status": "pass",
                        "speedup_geomean": sp,
                        "speedup_64k": sp64,
                    }
    return max(row_count, max_r), best, seen_ids


def _cleanup_candidate_path(path: Path) -> None:
    """Safely remove a candidate snapshot path (regular file, symlink, or directory)."""
    try:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _ledger_has_submission_id(ledger_path: Path, sub_id: str) -> bool:
    if not ledger_path.exists():
        return False
    try:
        with ledger_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if (row.get("submission_id") or "").strip() == sub_id:
                    return True
    except OSError:
        return False
    return False


def _next_submission_id(snap_dir: Path, round_tag: str, used_ids: set[str]) -> str:
    """Allocate a collision-safe submission_id with millisecond precision and suffix guard."""
    now = datetime.now(timezone.utc)
    base = f"{round_tag}_{now.strftime('%Y%m%dT%H%M%S')}_{now.microsecond // 1000:03d}Z"
    sub_id = base
    suffix = 1
    while sub_id in used_ids or (snap_dir / f"{sub_id}.metal").exists():
        sub_id = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(sub_id)
    return sub_id


def _allocate_candidate_snapshot(
    snap_dir: Path,
    round_tag: str,
    used_ids: set[str],
    seed_file: Path,
) -> tuple[str, Path]:
    """Atomically create and seed a collision-safe candidate snapshot via O_CREAT|O_EXCL."""
    seed_bytes = seed_file.read_bytes()
    while True:
        sub_id = _next_submission_id(snap_dir, round_tag, used_ids)
        cand_work = snap_dir / f"{sub_id}.metal"
        try:
            fd = os.open(str(cand_work), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(seed_bytes)
        except BaseException:
            _cleanup_candidate_path(cand_work)
            raise
        return sub_id, cand_work


def run_ralph_loop(
    *,
    judge_dir: Path,
    work_dir: Path,
    candidates_dir: Path | None = None,
    proposer_cmd: str | None = None,
    max_rounds: int = 5,
    target_speedup: float | None = None,
    use_gpu_run: bool = True,
    gpu_run_bin: Path = DEFAULT_GPU_RUN,
    cool_to: float | None = 62.0,
    profile: str = "metal",
    skip_bench: bool = False,
    lock_file: Path | None = None,
) -> dict[str, Any]:
    judge_dir = judge_dir.resolve()
    judge_py = judge_dir / "judge.py"
    if not judge_py.exists():
        raise FileNotFoundError(f"judge.py not found in {judge_dir}")
    if candidates_dir is None and not proposer_cmd:
        raise ValueError("specify either --candidates-dir or --proposer-cmd")
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")

    prop_argv: list[str] = []
    if candidates_dir is None:
        assert proposer_cmd is not None
        prop_argv = shlex.split(proposer_cmd)
        if not prop_argv:
            raise ValueError("proposer_cmd must not be empty")

    work_dir = work_dir.resolve()
    if work_dir == judge_dir or judge_dir in work_dir.parents:
        raise ValueError(f"work_dir ({work_dir}) must not be inside frozen judge_dir ({judge_dir})")
    work_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = work_dir / "submissions"
    snap_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = work_dir / "ledger.csv"
    feedback_path = work_dir / "ROUND_FEEDBACK.md"

    frozen_fp = compute_dir_fingerprint(judge_dir)
    # Resume safely without clobbering earlier round artifacts or best.metal.
    round_offset, best_verdict, used_submission_ids = _load_ledger_resume_state(ledger_path)
    history: list[dict[str, Any]] = []

    candidate_queue: list[Path] = []
    if candidates_dir is not None:
        candidate_queue = sorted(p for p in candidates_dir.resolve().glob("*.metal") if p.is_file())
        if not candidate_queue:
            raise ValueError(f"no .metal candidate files found in {candidates_dir}")
        max_rounds = min(max_rounds, len(candidate_queue))

    for step_i in range(1, max_rounds + 1):
        round_idx = round_offset + step_i
        # Verify frozen judge integrity before EVERY round.
        cur_fp = compute_dir_fingerprint(judge_dir)
        if cur_fp != frozen_fp:
            raise JudgeTamperError(
                f"frozen judge {judge_dir} modified mid-workflow "
                f"(expected={frozen_fp[:12]} actual={cur_fp[:12]})"
            )

        round_tag = f"r{round_idx:02d}"

        if candidate_queue:
            src_cand = candidate_queue[step_i - 1]
            sub_id, cand_work = _allocate_candidate_snapshot(
                snap_dir, round_tag, used_submission_ids, src_cand
            )
            notes = f"replay:{src_cand.name}"
        else:
            seed_file = (
                Path(best_verdict["candidate_file"])
                if best_verdict and best_verdict.get("candidate_file") and Path(best_verdict["candidate_file"]).exists()
                else ((work_dir / "best.metal") if (work_dir / "best.metal").exists() else (judge_dir / "baseline.metal"))
            )
            sub_id, cand_work = _allocate_candidate_snapshot(
                snap_dir, round_tag, used_submission_ids, seed_file
            )
            prop_env = dict(os.environ)
            prop_env.update(
                {
                    "BELLOWS_RALPH_ROUND": str(round_idx),
                    "BELLOWS_RALPH_CANDIDATE": str(cand_work),
                    "BELLOWS_RALPH_FEEDBACK": str(feedback_path),
                    "BELLOWS_RALPH_LEDGER": str(ledger_path),
                    "BELLOWS_RALPH_WORK_DIR": str(work_dir),
                }
            )
            try:
                prop_res = subprocess.run(prop_argv, env=prop_env, check=False)
                post_fp = compute_dir_fingerprint(judge_dir)
            except BaseException:
                _cleanup_candidate_path(cand_work)
                try:
                    abort_fp = compute_dir_fingerprint(judge_dir)
                except BaseException:
                    abort_fp = frozen_fp
                if abort_fp != frozen_fp:
                    raise JudgeTamperError(
                        f"frozen judge {judge_dir} modified by proposer in round {round_idx} "
                        f"(expected={frozen_fp[:12]} actual={abort_fp[:12]})"
                    )
                raise
            if post_fp != frozen_fp:
                _cleanup_candidate_path(cand_work)
                raise JudgeTamperError(
                    f"frozen judge {judge_dir} modified by proposer in round {round_idx} "
                    f"(expected={frozen_fp[:12]} actual={post_fp[:12]})"
                )
            is_sym = cand_work.is_symlink()
            is_reg = (not is_sym) and cand_work.is_file()
            if prop_res.returncode != 0 or not is_reg:
                _cleanup_candidate_path(cand_work)
                if prop_res.returncode != 0:
                    err_msg = f"proposer exited rc={prop_res.returncode}"
                elif is_sym:
                    err_msg = f"proposer replaced candidate with symlink {cand_work}"
                else:
                    err_msg = f"proposer removed or invalidated candidate file {cand_work}"
                verdict = {
                    "submission_id": sub_id,
                    "candidate_file": str(cand_work),
                    "status": "fail",
                    "stage_reached": 0,
                    "error": err_msg,
                }
                fb = render_feedback(round_idx, verdict, best_verdict, None)
                feedback_path.write_text(fb, encoding="utf-8")
                history.append(
                    {
                        "round": round_idx,
                        "submission_id": sub_id,
                        "source_notes": f"proposer:{round_tag}:rc={prop_res.returncode}",
                        "status": "fail",
                        "stage_reached": 0,
                        "th_max_nh4": None,
                        "worst_nmse": None,
                        "speedup_64k": None,
                        "speedup_geomean": None,
                        "peak_power_w": None,
                        "peak_temp_c": None,
                    }
                )
                continue
            notes = f"proposer:{round_tag}"

        verdict_path = work_dir / f"verdict_{round_tag}.json"
        gpu_summary_path = work_dir / f"gpu_summary_{round_tag}.json"
        power_log_path = work_dir / f"power_{round_tag}.jsonl"
        # Ensure fresh power log per round so stale samples never leak into judge summaries.
        power_log_path.unlink(missing_ok=True)
        gpu_summary_path.unlink(missing_ok=True)
        verdict_path.unlink(missing_ok=True)

        judge_cmd = [
            sys.executable,
            str(judge_py),
            "--candidate",
            str(cand_work),
            "--submission-id",
            sub_id,
            "--ledger",
            str(ledger_path),
            "--out",
            str(verdict_path),
            "--notes",
            notes,
        ]
        if use_gpu_run:
            judge_cmd.extend(["--power-log", str(power_log_path)])
        if skip_bench:
            judge_cmd.append("--skip-bench")

        if use_gpu_run:
            run_cmd = [
                str(gpu_run_bin),
                "run",
                "--profile",
                profile,
                "--power-log",
                str(power_log_path),
                "--summary-json",
                str(gpu_summary_path),
            ]
            if cool_to is not None:
                run_cmd.extend(["--cool-to", str(cool_to)])
            if lock_file is not None:
                run_cmd.extend(["--lock-file", str(lock_file)])
            run_cmd.extend(["--", *judge_cmd])
        else:
            run_cmd = judge_cmd

        try:
            proc = subprocess.run(run_cmd, check=False)
        except BaseException:
            if not _ledger_has_submission_id(ledger_path, sub_id):
                _cleanup_candidate_path(cand_work)
            raise

        post_judge_fp = compute_dir_fingerprint(judge_dir)
        if post_judge_fp != frozen_fp:
            if not _ledger_has_submission_id(ledger_path, sub_id):
                _cleanup_candidate_path(cand_work)
            raise JudgeTamperError(
                f"frozen judge {judge_dir} modified during judge step in round {round_idx} "
                f"(expected={frozen_fp[:12]} actual={post_judge_fp[:12]})"
            )

        gpu_summary = None
        if gpu_summary_path.exists():
            gpu_summary = json.loads(gpu_summary_path.read_text(encoding="utf-8"))
            gpu_status = gpu_summary.get("status")
            if gpu_status == "quarantine":
                raise RuntimeError(
                    f"Round {round_idx} quarantined by AppleSMC/safety guard: "
                    f"{gpu_summary.get('guard_failure')}"
                )
            if gpu_status == "interrupted" or (not verdict_path.exists() and proc.returncode >= 128):
                raise RuntimeError(
                    f"Round {round_idx} interrupted under bellows-gpu-run "
                    f"(rc={proc.returncode}, status={gpu_status})"
                )
        elif use_gpu_run and (proc.returncode == 86 or proc.returncode >= 128 or not verdict_path.exists()):
            raise RuntimeError(
                f"Round {round_idx} aborted by bellows-gpu-run before judge completion "
                f"(rc={proc.returncode}, no gpu_summary or verdict)"
            )

        if verdict_path.exists():
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        else:
            verdict = {
                "submission_id": sub_id,
                "candidate_file": str(cand_work),
                "status": "fail",
                "stage_reached": 0,
                "error": f"judge exited rc={proc.returncode} without writing verdict",
            }

        if verdict.get("status") == "pass":
            sp = float(verdict.get("speedup_geomean") or 0.0)
            if math.isfinite(sp) and (
                best_verdict is None or sp > float(best_verdict.get("speedup_geomean") or 0.0)
            ):
                best_verdict = verdict
                shutil.copyfile(cand_work, work_dir / "best.metal")

        fb = render_feedback(round_idx, verdict, best_verdict, gpu_summary)
        feedback_path.write_text(fb, encoding="utf-8")
        history.append(
            {
                "round": round_idx,
                "submission_id": sub_id,
                "source_notes": notes,
                "status": verdict.get("status"),
                "stage_reached": verdict.get("stage_reached"),
                "th_max_nh4": verdict.get("th_max_nh4"),
                "worst_nmse": verdict.get("worst_nmse"),
                "speedup_64k": verdict.get("speedup_64k"),
                "speedup_geomean": verdict.get("speedup_geomean"),
                "peak_power_w": gpu_summary.get("peak_power_w") if gpu_summary else None,
                "peak_temp_c": gpu_summary.get("peak_temp_c") if gpu_summary else None,
            }
        )

        if (
            target_speedup is not None
            and best_verdict is not None
            and float(best_verdict.get("speedup_geomean") or 0.0) >= target_speedup
        ):
            break

    summary = {
        "schema_version": "bellows.ralph_summary.v1",
        "judge_dir": str(judge_dir),
        "judge_sha256": frozen_fp,
        "work_dir": str(work_dir),
        "ledger_path": str(ledger_path),
        "rounds_completed": len(history),
        "best_submission_id": best_verdict["submission_id"] if best_verdict else None,
        "best_speedup_64k": best_verdict.get("speedup_64k") if best_verdict else None,
        "best_speedup_geomean": best_verdict.get("speedup_geomean") if best_verdict else None,
        "history": history,
    }
    (work_dir / "workflow_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_workflow.py",
        description="Ralph Loop orchestrator for frozen Metal micro-judges in bellows.",
    )
    p.add_argument("--judge-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--candidates-dir", type=Path, default=None)
    p.add_argument("--proposer-cmd", default=None)
    p.add_argument("--max-rounds", type=int, default=5)
    p.add_argument("--target-speedup", type=float, default=None)
    p.add_argument("--no-gpu-run", action="store_true", help="Invoke judge directly (for offline mock tests).")
    p.add_argument("--gpu-run-bin", type=Path, default=DEFAULT_GPU_RUN)
    p.add_argument("--cool-to", type=float, default=62.0)
    p.add_argument("--no-cool", action="store_true")
    p.add_argument("--profile", choices=("metal", "llama", "train", "raw"), default="metal")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--lock-file", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_ralph_loop(
        judge_dir=args.judge_dir,
        work_dir=args.work_dir,
        candidates_dir=args.candidates_dir,
        proposer_cmd=args.proposer_cmd,
        max_rounds=args.max_rounds,
        target_speedup=args.target_speedup,
        use_gpu_run=not args.no_gpu_run,
        gpu_run_bin=args.gpu_run_bin,
        cool_to=None if args.no_cool else args.cool_to,
        profile=args.profile,
        skip_bench=args.skip_bench,
        lock_file=args.lock_file,
    )
    print(
        f"[ralph] completed {summary['rounds_completed']} rounds | "
        f"best={summary['best_submission_id']} geomean={summary['best_speedup_geomean']}x "
        f"ledger={summary['ledger_path']}"
    )
    return 0 if summary["best_submission_id"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
