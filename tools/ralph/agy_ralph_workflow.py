# SPDX-License-Identifier: Apache-2.0
"""Antigravity run_workflow Ralph Loop for frozen Metal micro-judges in bellows.

Intended to be executed via Antigravity's native `run_workflow` tool:
    run_workflow(
        ScriptPath="/abs/path/to/tools/ralph/agy_ralph_workflow.py",
        Description="Ralph Loop optimization for lightning_indexer",
        Args={"judge_dir": "tools/ralph/judges/lightning_indexer", "work_dir": "runs/ralph_agy", "max_rounds": 5},
    )

Key invariants:
  - Spawns a fresh single-use `agent()` session every round (drops dialogue history;
    points only at `skills/`, `ROUND_FEEDBACK.md`, `ledger.csv`, and the candidate file).
  - Verifies the frozen judge directory SHA-256 fingerprint before and after every turn.
  - Evaluates each candidate safely through `tools/bellows-gpu-run` + `judge.py`.
  - Bounds spend and wall-clock time via `with_budget(..., max_tokens, max_agents, max_seconds)`.
"""
from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from ralph.isolation import (  # noqa: E402
    ProposerWorkspace,
    redact_text,
    render_sanitized_feedback,
)


PROPOSER_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string"},
        "changes_summary": {"type": "string"},
        "candidate_path": {"type": "string"},
    },
    "required": ["hypothesis", "changes_summary", "candidate_path"],
}


def _compute_dir_fingerprint(judge_dir: Path) -> str:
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


def _rank_speedup(verdict: dict[str, Any]) -> float:
    """Rank passing candidates by active-suffix geomean in v2 (separating causal_half), else geomean."""
    for key in ("speedup_active_geomean", "speedup_geomean"):
        val = verdict.get(key)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                pass
    return 0.0


def _render_feedback(
    round_idx: int,
    verdict: dict[str, Any],
    best_verdict: dict[str, Any] | None,
    gpu_summary: dict[str, Any] | None,
    hypothesis: str = "",
) -> str:
    total_stages = 6 if verdict.get("judge_version") == "v2" else 5
    lines = [
        f"# Ralph Loop Feedback - Round {round_idx}",
        "",
        f"- Submission: `{verdict.get('submission_id')}`",
        f"- Status: **{verdict.get('status', 'unknown').upper()}** (reached Stage {verdict.get('stage_reached', 0)}/{total_stages})",
        f"- Candidate: `{verdict.get('candidate_file')}`",
        f"- PSO `th_max`: NH=4 `{_fmt_opt(verdict.get('th_max_nh4'))}`, NH=64 `{_fmt_opt(verdict.get('th_max_nh64'))}`, `th_width={_fmt_opt(verdict.get('th_width'))}`",
        f"- Worst NMSE: `{_fmt_opt(verdict.get('worst_nmse'))}`",
        f"- 64K Active (`pp512@64K`): baseline `{_fmt_opt(verdict.get('baseline_ms_64k'), ' ms')}` -> candidate `{_fmt_opt(verdict.get('candidate_ms_64k'), ' ms')}` (`{_fmt_opt(verdict.get('speedup_64k'), 'x')}`)",
        f"- Geomean speedup: `{_fmt_opt(verdict.get('speedup_geomean'), 'x')}` (max A-B-A drift `{_fmt_opt(verdict.get('max_a_drift_pct'), '%')}`)",
    ]
    if verdict.get("speedup_active_geomean") is not None:
        lines.append(
            f"- Active-suffix geomean speedup: `{_fmt_opt(verdict.get('speedup_active_geomean'), 'x')}` "
            f"(causal_half separate: `{_fmt_opt(verdict.get('speedup_causal_half'), 'x')}`)"
        )
    if hypothesis:
        lines.append(f"- Proposer hypothesis: {hypothesis}")
    if gpu_summary:
        lines.append(
            f"- SMC guard: status=`{gpu_summary.get('status')}` peak_power=`{gpu_summary.get('peak_power_w')}W` "
            f"peak_temp=`{gpu_summary.get('peak_temp_c')}C` dies=`{gpu_summary.get('selected_dies')}`"
        )
    if verdict.get("error"):
        lines.extend(["", "## Failure Detail", "", f"```\n{verdict['error']}\n```"])

    stages = verdict.get("stages", {})
    bench = (
        stages.get("stage6_bench_aba", {}).get("shapes")
        or stages.get("stage5_bench_aba", {}).get("shapes")
        or []
    )
    bench_stage_num = 6 if "stage6_bench_aba" in stages else 5
    if bench:
        lines.extend(
            [
                "",
                f"## Stage {bench_stage_num} A-B-A Shape Timings (`GPUEndTime - GPUStartTime`)",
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
        best_sp = _rank_speedup(best_verdict)
        lines.extend(
            [
                "",
                "## Best Passing Candidate So Far",
                "",
                f"- `{best_verdict['submission_id']}`: rank_speedup=`{best_sp:.4f}x`, "
                f"64K=`{best_verdict.get('speedup_64k') or 1.0:.4f}x`, file=`{best_verdict['candidate_file']}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _build_proposer_prompt(
    *,
    round_idx: int,
    repo_root: Path,
    cand_work: Path,
    feedback_path: Path,
    ledger_path: Path,
    judge_dir: Path,
    target_speedup: float | None,
) -> str:
    hw_skill = repo_root / "skills" / "gfx906-metal-hardware" / "SKILL.md"
    hw_measured = repo_root / "skills" / "gfx906-metal-hardware" / "measured.md"
    prof_skill = repo_root / "skills" / "bellows-kernel-profiling" / "SKILL.md"
    target_line = (
        f"- Target geomean speedup: >= {target_speedup:.3f}x\n"
        if target_speedup is not None
        else ""
    )
    fb_line = (
        f"- Prior round feedback (READ THIS FIRST): {feedback_path}\n"
        if feedback_path.exists()
        else "- Prior round feedback: none yet (first round; candidate is seeded from baseline).\n"
    )
    ledger_line = (
        f"- Append-only results ledger: {ledger_path}\n"
        if ledger_path.exists()
        else "- Append-only results ledger: none yet.\n"
    )
    try:
        rel_judge = judge_dir.relative_to(repo_root)
        judge_dir_desc = (
            f"{judge_dir} (`{rel_judge.as_posix()}`)" if rel_judge != Path(".") else str(judge_dir)
        )
    except ValueError:
        judge_dir_desc = str(judge_dir)
    return (
        f"Ralph Loop Proposer - Round {round_idx}: optimize the Metal kernel in {cand_work}\n\n"
        "You are a fresh proposer session with no prior conversation history. Ground all decisions "
        "in the measured hardware skills and empirical round feedback below.\n\n"
        "## Allowed Inputs to Read (ONLY these files)\n"
        f"- Hardware ceilings & constraints: {hw_skill} and {hw_measured}\n"
        f"- Profiling & occupancy rules: {prof_skill}\n"
        f"{fb_line}"
        f"{ledger_line}"
        f"- Editable candidate kernel (seeded from current best/baseline): {cand_work}\n"
        f"{target_line}\n"
        "## Compact Task Contract (Inline - Do NOT Inspect the Judge)\n"
        "- Entrypoint: `kernel_lightning_indexer_f16` (preserve `bellows_li_kargs` layout and buffer bindings 0..5).\n"
        "- Function constant: `FC_lightning_indexer_amd_nh` (`[[function_constant(0)]]`, supports `NH=1..64`).\n"
        "- Launch-spec header comments at top of file: `// BELLOWS_LI_NK: <int>`, "
        "`// BELLOWS_LI_NB: <int>`, `// BELLOWS_LI_NT: <int>` (`// BELLOWS_LI_NK/NB/NT`; "
        "valid bounds: NK/NB in 8..256, NT in 64..1024 multiple of 64; "
        "grid=(ceil(n_kv/NK), ceil(n_batch/NB), n_stream), tg=(NT, 1, 1)).\n"
        "- Buffer qualifiers: keep `device const` on all input buffers 1..4 (`q`, `k`, `w`, `m`).\n"
        "- Accuracy & numerical stability: `NMSE <= 1e-6` across the full FP16/FP32 dynamic range "
        "(including mixed-scale, extreme, tiny, and cancelling inputs, plus odd/tail shapes, "
        "multi-stream, and padded strides), with exact `-inf` mask preservation and zero "
        "`MTL_DEBUG_LAYER=1` warnings.\n"
        "- Hardware target: gfx906 wave64 occupancy `th_max >= 768` (static LDS <= 64 KiB, strict ASCII source).\n\n"
        "## Hard Rules & Execution Discipline\n"
        f"1. NEVER read, list, search, create, edit, or delete ANY file inside {judge_dir_desc} "
        "(specifically `judge.py`, `judge_harness.m`, `candidates/`, and `baseline.metal`) - "
        "this preserves private holdout isolation, avoids SHA-256 tamper aborts, and saves round budget.\n"
        f"2. Edit ONLY {cand_work}. Do NOT run broad repository searches or grep unrelated directories "
        "(such as `bellows-llama/` or `crates/`).\n"
        "3. Do NOT launch GPU benchmarks or compile harnesses directly; the workflow runs the frozen "
        "5-stage judge through `tools/bellows-gpu-run` immediately after you finish.\n"
        f"4. Keep your turn fast and focused: read only the allowed inputs above, make ONE clean, "
        f"focused hypothesis edit to {cand_work}, and call `finish` promptly with your `hypothesis`, "
        "`changes_summary`, and `candidate_path`.\n"
    )


async def _run_cmd_cancellable(cmd: list[str]) -> int:
    proc = await asyncio.create_subprocess_exec(*cmd)
    try:
        return await proc.wait()
    except asyncio.CancelledError:
        if proc.returncode is None:
            try:
                proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
        raise


def _resolve_path(repo_root: Path, raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (repo_root / p).resolve()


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
                sp_active_raw = (row.get("speedup_active_geomean") or "").strip()
                sp_geo_raw = (row.get("speedup_geomean") or "").strip()
                sp_active: float | None = None
                if sp_active_raw:
                    try:
                        val = float(sp_active_raw)
                        if math.isfinite(val):
                            sp_active = val
                    except ValueError:
                        pass
                try:
                    sp_geo = float(sp_geo_raw) if sp_geo_raw else 0.0
                except ValueError:
                    continue
                if not math.isfinite(sp_geo):
                    continue
                sp = sp_active if sp_active is not None else sp_geo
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
                        "speedup_geomean": sp_geo,
                        "speedup_active_geomean": sp_active,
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


repo_root = Path(WORKSPACES[0]).resolve() if WORKSPACES else Path.cwd().resolve()
cfg = dict(args or {})
judge_dir = _resolve_path(repo_root, str(cfg.get("judge_dir", "tools/ralph/judges/lightning_indexer")))
work_dir = _resolve_path(repo_root, str(cfg.get("work_dir", "runs/ralph_agy")))
max_rounds = int(cfg.get("max_rounds", 5))
target_speedup = cfg.get("target_speedup", None)
if target_speedup is not None:
    target_speedup = float(target_speedup)
cool_to = cfg.get("cool_to", 62.0)
if cool_to is not None:
    cool_to = float(cool_to)
profile = str(cfg.get("profile", "metal"))
model = str(cfg.get("model", "inherit"))
max_tokens = cfg.get("max_tokens", 1_500_000)
if max_tokens is not None:
    max_tokens = int(max_tokens)
max_seconds = cfg.get("max_seconds", 3600)
if max_seconds is not None:
    max_seconds = int(max_seconds)
use_gpu_run = bool(cfg.get("use_gpu_run", True))
gpu_run_bin = (
    _resolve_path(repo_root, str(cfg["gpu_run_bin"]))
    if cfg.get("gpu_run_bin")
    else (repo_root / "tools" / "bellows-gpu-run")
)
lock_file = _resolve_path(repo_root, str(cfg["lock_file"])) if cfg.get("lock_file") else None
skip_bench = bool(cfg.get("skip_bench", False))
isolation_mode = str(cfg.get("isolation_mode", "blinded"))
candidate_only_exchange = bool(cfg.get("candidate_only_exchange", True))
private_fixtures_dir = (
    _resolve_path(repo_root, str(cfg["private_fixtures_dir"]))
    if cfg.get("private_fixtures_dir")
    else None
)

if isolation_mode not in ("blinded", "cooperative"):
    raise ValueError(f"isolation_mode must be 'blinded' or 'cooperative', got {isolation_mode!r}")
if isolation_mode == "blinded":
    raise RuntimeError(
        "BLINDED ISOLATION UNAVAILABLE (fail-closed): Antigravity run_workflow agent() executes with "
        "workspace='inherit' under the unrestricted host user identity and cannot enforce OS-level "
        "read/IOKit denial on sibling paths. KDA-3 blinded autonomous campaigns are blocked on "
        "Antigravity runtime isolation; use tools/ralph/run_workflow.py --isolation blinded "
        "(macOS Seatbelt sandbox-exec) or pass isolation_mode='cooperative' explicitly for non-blinded use."
    )

judge_py = judge_dir / "judge.py"
if not judge_py.exists():
    raise FileNotFoundError(f"judge.py not found in {judge_dir}")
baseline_metal = judge_dir / "baseline.metal"
if not baseline_metal.exists():
    raise FileNotFoundError(f"baseline.metal not found in {judge_dir}")
if max_rounds < 1:
    raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
if work_dir == judge_dir or judge_dir in work_dir.parents:
    raise ValueError(f"work_dir ({work_dir}) must not be inside frozen judge_dir ({judge_dir})")

work_dir.mkdir(parents=True, exist_ok=True)
snap_dir = work_dir / "submissions"
snap_dir.mkdir(parents=True, exist_ok=True)
ledger_path = work_dir / "ledger.csv"
feedback_path = work_dir / "ROUND_FEEDBACK.md"

phase("Initialize Ralph Loop")
frozen_fp = _compute_dir_fingerprint(judge_dir)
log(f"Frozen judge: {judge_dir} (sha256={frozen_fp[:12]})")
log(f"Workspace: {work_dir} | max_rounds={max_rounds} | model={model} | use_gpu_run={use_gpu_run}")

round_offset, resume_best, used_submission_ids = _load_ledger_resume_state(ledger_path)
state: dict[str, Any] = {"best_verdict": resume_best}
history: list[dict[str, Any]] = []
stopped_by_budget = False
proposer_ws_root = work_dir / "proposer_ws"
forbidden_paths = [
    p for p in (repo_root, judge_dir, work_dir, private_fixtures_dir, repo_root / "tools" / "ralph" / "archive")
    if p is not None
]
sanitized_fb_state: dict[str, str | None] = {
    "text": (
        redact_text(feedback_path.read_text(encoding="utf-8"), forbidden_paths=forbidden_paths)
        if feedback_path.exists()
        else None
    )
}


def _assert_judge_unmodified(stage_note: str, cleanup_path: Path | None = None) -> None:
    try:
        cur_fp = _compute_dir_fingerprint(judge_dir)
    except BaseException:
        if cleanup_path is not None:
            _cleanup_candidate_path(cleanup_path)
        raise
    if cur_fp != frozen_fp:
        if cleanup_path is not None:
            _cleanup_candidate_path(cleanup_path)
        raise RuntimeError(
            f"TAMPER DETECTED ({stage_note}): frozen judge {judge_dir} modified "
            f"(expected={frozen_fp[:12]} actual={cur_fp[:12]})"
        )


async def _run_ralph_rounds(scope: Any) -> None:
    for step_i in range(1, max_rounds + 1):
        round_idx = round_offset + step_i
        round_tag = f"r{round_idx:02d}"
        phase(f"Round {round_idx}")

        # 1. Verify frozen judge integrity BEFORE proposer turn.
        _assert_judge_unmodified(f"pre-proposer round {round_idx}")

        cur_best = state["best_verdict"]
        seed_file = (
            Path(cur_best["candidate_file"])
            if cur_best and cur_best.get("candidate_file") and Path(cur_best["candidate_file"]).exists()
            else ((work_dir / "best.metal") if (work_dir / "best.metal").exists() else baseline_metal)
        )
        sub_id, cand_work = _allocate_candidate_snapshot(
            snap_dir, round_tag, used_submission_ids, seed_file
        )

        # 2. Spawn a BRAND-NEW single-use agent() session (drops prior dialogue history).
        proposer_ws: ProposerWorkspace | None = None
        if candidate_only_exchange:
            proposer_ws = ProposerWorkspace.prepare(
                ws_root=proposer_ws_root,
                repo_root=repo_root,
                seed_candidate=seed_file,
                feedback_text=sanitized_fb_state["text"],
                target_speedup=target_speedup,
            )
            prompt = (
                f"Ralph Loop Proposer (Cooperative Candidate-Only Exchange) - Round {round_idx}: "
                f"optimize the Metal kernel in {proposer_ws.candidate_file}\n\n"
                "You are a fresh proposer session. Read ONLY the staged files inside your exchange workspace:\n"
                f"- Public skills: {proposer_ws.skills_dir}\n"
                f"- Task contract: {proposer_ws.contract_file}\n"
                f"- Sanitized feedback: {proposer_ws.feedback_file}\n"
                f"- Editable candidate kernel (seeded from current best/baseline): {proposer_ws.candidate_file}\n\n"
                "Do NOT read judge sources, private fixtures, archives, ledger.csv, or raw verdicts. "
                f"Edit ONLY {proposer_ws.candidate_file} and call `finish` promptly.\n"
            )
        else:
            prompt = _build_proposer_prompt(
                round_idx=round_idx,
                repo_root=repo_root,
                cand_work=cand_work,
                feedback_path=feedback_path,
                ledger_path=ledger_path,
                judge_dir=judge_dir,
                target_speedup=target_speedup,
            )
        hypothesis = ""
        proposer_err: str | None = None
        try:
            proposal = await agent(
                prompt,
                schema=PROPOSER_SCHEMA,
                role=f"Ralph proposer r{round_idx:02d}",
                workspace="inherit",
                model=model,
            )
            if isinstance(proposal, dict):
                hypothesis = str(proposal.get("hypothesis", "") or "").strip()
        except BudgetExceeded:
            _cleanup_candidate_path(cand_work)
            _assert_judge_unmodified(f"post-proposer-budget round {round_idx}")
            raise
        except BaseException as exc:
            if isinstance(exc, Exception):
                proposer_err = f"proposer agent failed: {exc}"
            else:
                _cleanup_candidate_path(cand_work)
                _assert_judge_unmodified(f"post-proposer-abort round {round_idx}")
                raise

        # 3. Verify frozen judge integrity IMMEDIATELY AFTER proposer turn.
        _assert_judge_unmodified(f"post-proposer round {round_idx}", cleanup_path=cand_work)

        if proposer_ws is not None and proposer_err is None:
            ex_bytes, ex_err = proposer_ws.extract_candidate_bytes()
            if ex_err is not None or ex_bytes is None:
                proposer_err = ex_err or "invalid candidate in exchange workspace"
            else:
                cand_work.write_bytes(ex_bytes)

        is_sym = cand_work.is_symlink()
        is_reg = (not is_sym) and cand_work.is_file()
        if proposer_err is not None or not is_reg:
            _cleanup_candidate_path(cand_work)
            if proposer_err is not None:
                err_msg = proposer_err
            elif is_sym:
                err_msg = f"proposer replaced candidate with symlink {cand_work}"
            else:
                err_msg = f"proposer removed or invalidated candidate file {cand_work}"
            verdict = {
                "submission_id": sub_id,
                "candidate_file": str(cand_work),
                "status": "fail",
                "timing_state": "failed",
                "stage_reached": 0,
                "error": err_msg,
            }
            if candidate_only_exchange:
                sanitized_fb_state["text"] = render_sanitized_feedback(
                    round_idx=round_idx,
                    verdict=verdict,
                    best_summary=state["best_verdict"],
                    forbidden_paths=forbidden_paths,
                )
                feedback_path.write_text(sanitized_fb_state["text"], encoding="utf-8")
                (work_dir / "ROUND_FEEDBACK_PRIVATE.md").write_text(
                    _render_feedback(round_idx, verdict, state["best_verdict"], None, hypothesis=hypothesis),
                    encoding="utf-8",
                )
            else:
                fb = _render_feedback(round_idx, verdict, state["best_verdict"], None, hypothesis=hypothesis)
                feedback_path.write_text(fb, encoding="utf-8")
            history.append(
                {
                    "round": round_idx,
                    "submission_id": sub_id,
                    "hypothesis": hypothesis,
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
            log(f"Round {round_idx}: FAIL ({err_msg})")
            continue

        # 4. Evaluate candidate safely via tools/bellows-gpu-run + frozen judge.py.
        verdict_path = work_dir / f"verdict_{round_tag}.json"
        gpu_summary_path = work_dir / f"gpu_summary_{round_tag}.json"
        power_log_path = work_dir / f"power_{round_tag}.jsonl"
        power_log_path.unlink(missing_ok=True)
        gpu_summary_path.unlink(missing_ok=True)
        verdict_path.unlink(missing_ok=True)

        notes = f"agy:{round_tag}"
        if hypothesis:
            safe_hyp = " ".join(hypothesis.split())[:120]
            notes = f"{notes}:{safe_hyp}"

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
        if private_fixtures_dir is not None:
            judge_cmd.extend(["--private-fixtures-dir", str(private_fixtures_dir)])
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
            rc = await _run_cmd_cancellable(run_cmd)
        except BaseException:
            if not _ledger_has_submission_id(ledger_path, sub_id):
                _cleanup_candidate_path(cand_work)
            _assert_judge_unmodified(f"post-judge-abort round {round_idx}")
            raise
        _assert_judge_unmodified(
            f"post-judge round {round_idx}",
            cleanup_path=None if _ledger_has_submission_id(ledger_path, sub_id) else cand_work,
        )

        gpu_summary: dict[str, Any] | None = None
        if gpu_summary_path.exists():
            gpu_summary = json.loads(gpu_summary_path.read_text(encoding="utf-8"))
            gpu_status = gpu_summary.get("status")
            if gpu_status == "quarantine":
                raise RuntimeError(
                    f"Round {round_idx} quarantined by AppleSMC/safety guard: "
                    f"{gpu_summary.get('guard_failure')}"
                )
            if gpu_status == "interrupted" or (not verdict_path.exists() and rc >= 128):
                raise RuntimeError(
                    f"Round {round_idx} interrupted under bellows-gpu-run (rc={rc}, status={gpu_status})"
                )
        elif use_gpu_run and (rc == 86 or rc >= 128 or not verdict_path.exists()):
            raise RuntimeError(
                f"Round {round_idx} aborted by bellows-gpu-run before judge completion "
                f"(rc={rc}, no gpu_summary or verdict)"
            )

        if verdict_path.exists():
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        else:
            verdict = {
                "submission_id": sub_id,
                "candidate_file": str(cand_work),
                "status": "fail",
                "stage_reached": 0,
                "error": f"judge exited rc={rc} without writing verdict",
            }

        if verdict.get("status") == "pass":
            sp = _rank_speedup(verdict)
            prev_best = state["best_verdict"]
            if math.isfinite(sp) and (
                prev_best is None or sp > _rank_speedup(prev_best)
            ):
                state["best_verdict"] = verdict
                shutil.copyfile(cand_work, work_dir / "best.metal")

        if candidate_only_exchange:
            sanitized_fb_state["text"] = render_sanitized_feedback(
                round_idx=round_idx,
                verdict=verdict,
                best_summary=state["best_verdict"],
                forbidden_paths=forbidden_paths,
            )
            feedback_path.write_text(sanitized_fb_state["text"], encoding="utf-8")
            (work_dir / "ROUND_FEEDBACK_PRIVATE.md").write_text(
                _render_feedback(round_idx, verdict, state["best_verdict"], gpu_summary, hypothesis=hypothesis),
                encoding="utf-8",
            )
        else:
            fb = _render_feedback(round_idx, verdict, state["best_verdict"], gpu_summary, hypothesis=hypothesis)
            feedback_path.write_text(fb, encoding="utf-8")

        spent = tokens_used(scope)
        history.append(
            {
                "round": round_idx,
                "submission_id": sub_id,
                "hypothesis": hypothesis,
                "status": verdict.get("status"),
                "stage_reached": verdict.get("stage_reached"),
                "th_max_nh4": verdict.get("th_max_nh4"),
                "worst_nmse": verdict.get("worst_nmse"),
                "speedup_64k": verdict.get("speedup_64k"),
                "speedup_geomean": verdict.get("speedup_geomean"),
                "peak_power_w": gpu_summary.get("peak_power_w") if gpu_summary else None,
                "peak_temp_c": gpu_summary.get("peak_temp_c") if gpu_summary else None,
                "total_tokens": spent.get("total_tokens"),
            }
        )
        total_stages = 6 if verdict.get("judge_version") == "v2" else 5
        log(
            f"Round {round_idx}: {str(verdict.get('status')).upper()} "
            f"stage={verdict.get('stage_reached')}/{total_stages} "
            f"geomean={_fmt_opt(verdict.get('speedup_geomean'), 'x')} "
            f"64k={_fmt_opt(verdict.get('speedup_64k'), 'x')} "
            f"tokens={spent.get('total_tokens', 0)}"
        )

        cur_best = state["best_verdict"]
        if (
            target_speedup is not None
            and cur_best is not None
            and _rank_speedup(cur_best) >= target_speedup
        ):
            log(f"Target speedup {target_speedup:.3f}x reached; stopping early.")
            break


budget_kwargs: dict[str, Any] = {"max_agents": max_rounds}
if max_tokens is not None:
    budget_kwargs["max_tokens"] = max_tokens
if max_seconds is not None:
    budget_kwargs["max_seconds"] = max_seconds

try:
    await with_budget(_run_ralph_rounds, **budget_kwargs)
except BudgetExceeded as exc:
    _assert_judge_unmodified("post-budget")
    stopped_by_budget = True
    log(f"Stopped by budget limit: {exc}")

phase("Summarize")
final_best = state["best_verdict"]
summary = {
    "schema_version": "bellows.ralph_summary.v1",
    "runner": "antigravity_run_workflow",
    "isolation_mode": isolation_mode,
    "isolation_enforced": False,
    "isolation_mechanism": (
        "cooperative_candidate_exchange_and_tamper_hash"
        if candidate_only_exchange
        else "cooperative_prompt_and_tamper_hash"
    ),
    "kda3_blinded_ready": False,
    "isolation_blocker": "Antigravity agent() workspace='inherit' lacks OS-enforced read/IOKit sandbox",
    "judge_dir": str(judge_dir),
    "judge_sha256": frozen_fp,
    "work_dir": str(work_dir),
    "ledger_path": str(ledger_path),
    "rounds_completed": len(history),
    "stopped_by_budget": stopped_by_budget,
    "tokens_used": tokens_used(),
    "best_submission_id": final_best["submission_id"] if final_best else None,
    "best_speedup_64k": final_best.get("speedup_64k") if final_best else None,
    "best_speedup_geomean": final_best.get("speedup_geomean") if final_best else None,
    "history": history,
}
(work_dir / "workflow_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
log(
    f"Completed {len(history)} rounds | best={summary['best_submission_id']} "
    f"geomean={_fmt_opt(summary['best_speedup_geomean'], 'x')} | ledger={ledger_path}"
)
