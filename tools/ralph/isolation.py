#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Proposer workspace isolation, feedback sanitization, and macOS Seatbelt enforcement.

Provides two explicit isolation modes for bellows Ralph Loop runners:
  - blinded (OS-enforced via macOS Seatbelt /usr/bin/sandbox-exec):
      Gives external proposer commands read-only access ONLY to staged public skills,
      an inline task contract, and sanitized feedback, plus write access ONLY to
      candidate.metal (and a local scratch dir). Denies reads of frozen judge sources,
      private fixtures/seeds, candidate archives, detailed verdicts, ledger.csv, and
      the repository tree, and denies IOKit/Metal GPU access and network access.
      Fails closed if sandbox-exec is unavailable or fails its pre-flight self-test.
  - cooperative (candidate-only exchange without OS enforcement):
      Uses the identical candidate-only exchange directory and sanitized feedback,
      combined with pre/post SHA-256 judge tamper detection, and explicitly marks
      isolation_enforced=False / kda3_blinded_ready=False.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Sequence


SANDBOX_EXEC_BIN = Path("/usr/bin/sandbox-exec")

PUBLIC_SKILL_RELPATHS = (
    Path("skills/gfx906-metal-hardware/SKILL.md"),
    Path("skills/gfx906-metal-hardware/measured.md"),
    Path("skills/bellows-kernel-profiling/SKILL.md"),
)

# Broad default-deny prefixes blocking sibling worktrees, home directories,
# external volumes, and shared temp/cache trees outside proposer_ws.
DEFAULT_DENY_READ_PREFIXES = (
    "/Users",
    "/Volumes",
    "/private/tmp",
    "/tmp",
    "/private/var/folders",
    "/var/folders",
)


# Sensitive state entries inside ~/.codex that must never reside under llm_pkg_dir.
CODEX_SENSITIVE_ENTRIES = (
    "auth.json",
    "config.toml",
    "sessions",
    "history.jsonl",
    "memories",
)


def _paths_overlap(a: Path, b: Path) -> bool:
    """Return True if resolved paths a and b are equal or one is an ancestor of the other."""
    return a == b or b in a.parents or a in b.parents


class IsolationEnforcementError(RuntimeError):
    """Raised when blinded isolation is requested but OS enforcement cannot be guaranteed."""


def _sb_escape(path: Path) -> str:
    """Escape a resolved filesystem path for a Seatbelt string literal."""
    s = str(path.resolve())
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _ancestors(path: Path) -> list[Path]:
    resolved = path.resolve()
    out: list[Path] = []
    cur = resolved.parent
    while True:
        out.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    return out


def build_seatbelt_profile(
    *,
    proposer_ws: Path,
    candidate_file: Path,
    scratch_dir: Path,
    deny_read_dirs: Sequence[Path],
    allow_read_files: Sequence[Path] = (),
    allow_exec_files: Sequence[Path] = (),
) -> str:
    """Build a macOS Seatbelt (.sb) profile isolating a proposer subprocess.

    Seatbelt evaluates rules with last-match precedence for matching operations:
    1. Start from `(allow default)` so system dyld/frameworks/compilers function.
    2. Deny IOKit opens and property queries (blocks Metal/GPU/SMC and ioreg leaks)
       and deny all network access.
    3. Deny all file-write* globally, re-allowing only /dev/null, /dev/tty, /dev/zero.
    4. Deny file-read* broadly across user/volume/temp trees (/Users, /Volumes,
       /private/tmp, /tmp, /private/var/folders, /var/folders) plus explicit sensitive
       trees (repo, judge, work_dir, private fixtures, candidate archive), and block
       process-exec under /Users, /Volumes, and proposer_ws.
    5. Re-allow metadata stat on ancestor dirs of proposer_ws so realpath() works without
       allowing directory reads or file contents outside proposer_ws.
    6. Re-allow file-read* strictly inside proposer_ws (and explicit allow_read_files /
       allow_exec_files that are guaranteed outside every explicit denied directory, plus
       Python runtime prefixes only if installed under a broad default-denied tree and
       outside explicit deny_read_dirs).
    7. Re-allow file-write* strictly on candidate_file and scratch_dir.
    """
    ws_res = proposer_ws.resolve()
    cand_res = candidate_file.resolve()
    scratch_res = scratch_dir.resolve()

    deny_resolved: list[Path] = []
    seen_deny: set[str] = set()
    for d in deny_read_dirs:
        if d is None:
            continue
        r = d.resolve()
        rs = str(r)
        if rs not in seen_deny:
            seen_deny.add(rs)
            deny_resolved.append(r)

    # Verify allow_read_files do not live inside any explicit denied directory except proposer_ws itself.
    safe_allow_files: list[Path] = []
    for af in allow_read_files:
        r = af.resolve()
        inside_denied = any(r == d or d in r.parents for d in deny_resolved)
        inside_ws = r == ws_res or ws_res in r.parents
        if inside_denied and not inside_ws:
            raise IsolationEnforcementError(
                f"refusing to allow proposer read of {r} inside denied boundary"
            )
        safe_allow_files.append(r)

    # Verify allow_exec_files live outside both explicit denied directories AND proposer_ws
    # (never allow executing proposer-writable files inside workspace/scratch).
    safe_exec_files: list[Path] = []
    for ef in allow_exec_files:
        r = ef.resolve()
        inside_denied = any(r == d or d in r.parents for d in deny_resolved)
        inside_ws = r == ws_res or ws_res in r.parents
        if inside_denied or inside_ws:
            raise IsolationEnforcementError(
                f"refusing to allow proposer exec of {r} inside denied or workspace boundary"
            )
        safe_exec_files.append(r)

    # If the active Python runtime itself lives under a default-denied prefix (e.g. pyenv/venv
    # under /Users), re-allow ONLY that runtime prefix provided it does not overlap explicit deny_read_dirs.
    py_runtime_dirs: list[Path] = []
    for candidate_prefix in (Path(sys.prefix), Path(sys.base_prefix)):
        pr = candidate_prefix.resolve()
        pr_str = str(pr)
        under_broad_deny = any(
            pr_str == pref or pr_str.startswith(pref + "/")
            for pref in DEFAULT_DENY_READ_PREFIXES
        )
        overlaps_explicit = any(
            pr == d or d in pr.parents or pr in d.parents
            for d in deny_resolved
        )
        if under_broad_deny and not overlaps_explicit and pr not in py_runtime_dirs:
            py_runtime_dirs.append(pr)

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny iokit-open)",
        "(deny iokit-get-properties)",
        "(deny network*)",
        # Block writing anywhere on disk outside the designated candidate file and scratch dir.
        '(deny file-write* (subpath "/"))',
        '(allow file-write* (literal "/dev/null") (literal "/dev/tty") (literal "/dev/zero"))',
        # Default-deny user data, sibling worktrees, external volumes, and temp/cache trees.
        '(deny process-exec (subpath "/Users") (subpath "/Volumes"))',
        f'(deny process-exec (subpath "{_sb_escape(ws_res)}"))',
    ]
    for pref in DEFAULT_DENY_READ_PREFIXES:
        lines.append(f'(deny file-read* (subpath "{pref}"))')

    for d in deny_resolved:
        esc = _sb_escape(d)
        lines.append(f'(deny file-read* (subpath "{esc}"))')
        lines.append(f'(deny file-write* (subpath "{esc}"))')

    # Also deny reading /tmp GPU lockfiles/owner files
    lines.append('(deny file-read* (regex #"^/(private/)?tmp/bellows-gpu\\.lock"))')

    for pr in py_runtime_dirs:
        for anc in _ancestors(pr):
            lines.append(f'(allow file-read-metadata (literal "{_sb_escape(anc)}"))')
        lines.append(f'(allow file-read* (subpath "{_sb_escape(pr)}"))')
        lines.append(f'(allow process-exec (subpath "{_sb_escape(pr)}"))')

    # Allow stat/metadata traversal along ancestor chain to proposer_ws without exposing contents
    for anc in _ancestors(ws_res):
        lines.append(f'(allow file-read-metadata (literal "{_sb_escape(anc)}"))')

    # Allow reading ONLY inside proposer_ws (public skills, contract, sanitized feedback, candidate)
    lines.append(f'(allow file-read* (subpath "{_sb_escape(ws_res)}"))')
    for af in safe_allow_files:
        for anc in _ancestors(af):
            lines.append(f'(allow file-read-metadata (literal "{_sb_escape(anc)}"))')
        lines.append(f'(allow file-read* (literal "{_sb_escape(af)}"))')
    for ef in safe_exec_files:
        for anc in _ancestors(ef):
            lines.append(f'(allow file-read-metadata (literal "{_sb_escape(anc)}"))')
        lines.append(f'(allow file-read* (literal "{_sb_escape(ef)}"))')
        lines.append(f'(allow process-exec (literal "{_sb_escape(ef)}"))')

    # Allow writing ONLY to candidate.metal (and atomic rename temps inside scratch_dir)
    lines.append(f'(allow file-write* (literal "{_sb_escape(cand_res)}"))')
    lines.append(f'(allow file-write* (subpath "{_sb_escape(scratch_res)}"))')
    lines.append("")
    return "\n".join(lines)


def build_seatbelt_llm_profile(
    *,
    proposer_ws: Path,
    scratch_dir: Path,
    deny_read_dirs: Sequence[Path],
    llm_exec_bin: Path,
    llm_pkg_dir: Path | None = None,
    extra_write_dirs: Sequence[Path] = (),
    audit_allow_exec_bins: Sequence[Path] = (),
) -> str:
    """Build a macOS Seatbelt (.sb) profile for an ephemeral zero-tool LLM CLI proposer.

    Maintains strict filesystem, IOKit, and write confinement while permitting ONLY
    outbound HTTPS (:443) + mDNSResponder DNS and default-deny process-exec (allowing
    ONLY llm_exec_bin; optional audit_allow_exec_bins is reserved for read/write/IOKit
    sentinel probes). All repo, judge, archive, private fixture, and user home trees
    (including ~/.codex history/sessions/config/auth) remain OS-denied (EPERM).
    """
    ws_res = proposer_ws.resolve()
    scratch_res = scratch_dir.resolve()
    exec_res = llm_exec_bin.resolve()
    pkg_res = llm_pkg_dir.resolve() if llm_pkg_dir is not None else exec_res.parent

    deny_resolved: list[Path] = []
    seen_deny: set[str] = set()
    for d in deny_read_dirs:
        if d is None:
            continue
        r = d.resolve()
        rs = str(r)
        if rs not in seen_deny:
            seen_deny.add(rs)
            deny_resolved.append(r)

    home_res = Path.home().resolve()
    user_codex_dir = (home_res / ".codex").resolve()
    default_deny_resolved = [Path(p).resolve() for p in DEFAULT_DENY_READ_PREFIXES]

    # Refuse if llm_exec_bin or llm_pkg_dir overlaps any sensitive boundary in EITHER direction.
    for path_label, check_path in (("llm_exec_bin", exec_res), ("llm_pkg_dir", pkg_res)):
        if _paths_overlap(check_path, ws_res):
            raise IsolationEnforcementError(
                f"refusing to allow {path_label} overlapping proposer workspace: {check_path}"
            )
        if any(_paths_overlap(check_path, d) for d in deny_resolved):
            raise IsolationEnforcementError(
                f"refusing to allow {path_label} overlapping denied boundary: {check_path}"
            )
        if check_path == home_res or check_path in home_res.parents:
            raise IsolationEnforcementError(
                f"refusing to allow {path_label} at or above user home: {check_path}"
            )
        if check_path == user_codex_dir or check_path in user_codex_dir.parents:
            raise IsolationEnforcementError(
                f"refusing to allow {path_label} at or above user codex dir: {check_path}"
            )
        if any(check_path == pref or check_path in pref.parents for pref in default_deny_resolved):
            raise IsolationEnforcementError(
                f"refusing to allow {path_label} at or above default-denied root: {check_path}"
            )
    if user_codex_dir in pkg_res.parents:
        for entry in CODEX_SENSITIVE_ENTRIES:
            if (pkg_res / entry).exists():
                raise IsolationEnforcementError(
                    f"refusing to allow llm_pkg_dir containing sensitive codex entry {entry}: {pkg_res}"
                )

    skills_res = (ws_res / "skills").resolve()
    cand_res = (ws_res / "candidate.metal").resolve()
    safe_write_dirs: list[Path] = []
    for wd in extra_write_dirs:
        wr = wd.resolve()
        if wr == ws_res or ws_res not in wr.parents:
            raise IsolationEnforcementError(
                f"extra_write_dir must be a strict subdirectory inside proposer_ws: {wr}"
            )
        if _paths_overlap(wr, skills_res) or _paths_overlap(wr, cand_res):
            raise IsolationEnforcementError(
                f"extra_write_dir must not overlap skills/ or candidate.metal: {wr}"
            )
        safe_write_dirs.append(wr)

    users_res = Path("/Users").resolve()
    volumes_res = Path("/Volumes").resolve()
    safe_audit_execs: list[Path] = []
    for ab in audit_allow_exec_bins:
        ar = ab.resolve()
        if (
            _paths_overlap(ar, ws_res)
            or any(_paths_overlap(ar, d) for d in deny_resolved)
            or ar == users_res
            or users_res in ar.parents
            or ar == volumes_res
            or volumes_res in ar.parents
            or _paths_overlap(ar, user_codex_dir)
        ):
            raise IsolationEnforcementError(
                f"refusing unsafe audit_allow_exec_bin: {ar}"
            )
        safe_audit_execs.append(ar)

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny iokit-open)",
        "(deny iokit-get-properties)",
        "(deny network*)",
        '(allow network-outbound (remote unix-socket (path-literal "/private/var/run/mDNSResponder")))',
        '(allow network-outbound (remote tcp "*:443"))',
        "(allow system-socket)",
        '(deny file-write* (subpath "/"))',
        '(allow file-write* (literal "/dev/null") (literal "/dev/tty") (literal "/dev/zero"))',
        "(deny process-exec)",
    ]

    for pref in DEFAULT_DENY_READ_PREFIXES:
        lines.append(f'(deny file-read* (subpath "{pref}"))')

    # Explicitly deny user ~/.codex history/sessions/config/auth before re-allowing immutable binary pkg_dir
    lines.append(f'(deny file-read* (subpath "{_sb_escape(user_codex_dir)}"))')
    lines.append(f'(deny file-write* (subpath "{_sb_escape(user_codex_dir)}"))')

    for d in deny_resolved:
        esc = _sb_escape(d)
        lines.append(f'(deny file-read* (subpath "{esc}"))')
        lines.append(f'(deny file-write* (subpath "{esc}"))')

    lines.append('(deny file-read* (regex #"^/(private/)?tmp/bellows-gpu\\.lock"))')

    for allow_dir in (pkg_res, ws_res):
        for anc in _ancestors(allow_dir):
            lines.append(f'(allow file-read-metadata (literal "{_sb_escape(anc)}"))')
        lines.append(f'(allow file-read* (subpath "{_sb_escape(allow_dir)}"))')

    for anc in _ancestors(exec_res):
        lines.append(f'(allow file-read-metadata (literal "{_sb_escape(anc)}"))')
    lines.append(f'(allow file-read* (literal "{_sb_escape(exec_res)}"))')
    lines.append(f'(allow process-exec (literal "{_sb_escape(exec_res)}"))')
    for ar in safe_audit_execs:
        lines.append(f'(allow process-exec (literal "{_sb_escape(ar)}"))')

    lines.append(f'(allow file-write* (subpath "{_sb_escape(scratch_res)}"))')
    for wr in safe_write_dirs:
        lines.append(f'(allow file-write* (subpath "{_sb_escape(wr)}"))')
    lines.append("")
    return "\n".join(lines)


def verify_seatbelt_llm_available(llm_exec_bin: Path, llm_pkg_dir: Path | None = None) -> None:
    """Self-test Seatbelt LLM profile on disposable sentinels; fail closed if ineffective."""
    if sys.platform != "darwin" or not SANDBOX_EXEC_BIN.exists():
        raise IsolationEnforcementError(
            f"blinded LLM isolation requires macOS Seatbelt ({SANDBOX_EXEC_BIN} unavailable)"
        )
    if not llm_exec_bin.exists():
        raise IsolationEnforcementError(f"LLM proposer binary not found: {llm_exec_bin}")
    with tempfile.TemporaryDirectory(prefix="bellows-sb-llm-selftest-") as td:
        root = Path(td).resolve()
        priv = root / "private"
        priv.mkdir()
        sentinel = priv / "sentinel.txt"
        sentinel.write_text("SECRET_SENTINEL\n", encoding="utf-8")
        ws = root / "ws"
        ws.mkdir()
        scratch = ws / "scratch"
        scratch.mkdir()
        ws_ok = ws / "ok.txt"
        ws_ok.write_text("WS_OK\n", encoding="utf-8")

        # 1. Production profile (default-deny process-exec): shells and interpreters MUST fail
        prod_profile = build_seatbelt_llm_profile(
            proposer_ws=ws,
            scratch_dir=scratch,
            deny_read_dirs=[priv],
            llm_exec_bin=llm_exec_bin,
            llm_pkg_dir=llm_pkg_dir,
        )
        for label, argv in (
            ("/bin/sh", ["/bin/sh", "-c", "echo BAD"]),
            ("/usr/bin/python3", ["/usr/bin/python3", "-c", "print(1)"]),
        ):
            if not Path(argv[0]).exists():
                continue
            r_exec = subprocess.run(
                [str(SANDBOX_EXEC_BIN), "-p", prod_profile, *argv],
                cwd=str(ws),
                capture_output=True,
                text=True,
                check=False,
            )
            if r_exec.returncode == 0:
                raise IsolationEnforcementError(
                    f"Seatbelt LLM self-test failed: {label} exec was not blocked"
                )

        # 2. Read-boundary check with identical file/IOKit rules and read-only /usr/bin/head probe
        read_profile = build_seatbelt_llm_profile(
            proposer_ws=ws,
            scratch_dir=scratch,
            deny_read_dirs=[priv],
            llm_exec_bin=llm_exec_bin,
            llm_pkg_dir=llm_pkg_dir,
            audit_allow_exec_bins=[Path("/usr/bin/head")],
        )
        r_deny = subprocess.run(
            [str(SANDBOX_EXEC_BIN), "-p", read_profile, "/usr/bin/head", "-n", "1", str(sentinel)],
            cwd=str(ws),
            capture_output=True,
            text=True,
            check=False,
        )
        if r_deny.returncode == 0:
            raise IsolationEnforcementError(
                "Seatbelt LLM self-test failed: denied sentinel read succeeded"
            )
        r_allow = subprocess.run(
            [str(SANDBOX_EXEC_BIN), "-p", read_profile, "/usr/bin/head", "-n", "1", str(ws_ok)],
            cwd=str(ws),
            capture_output=True,
            text=True,
            check=False,
        )
        if r_allow.returncode != 0 or "WS_OK" not in r_allow.stdout:
            raise IsolationEnforcementError(
                f"Seatbelt LLM self-test failed: allowed workspace read failed (rc={r_allow.returncode})"
            )


def verify_seatbelt_available() -> None:
    """Self-test /usr/bin/sandbox-exec on disposable temp files; fail closed if ineffective."""
    if sys.platform != "darwin" or not SANDBOX_EXEC_BIN.exists():
        raise IsolationEnforcementError(
            f"blinded isolation requires macOS Seatbelt ({SANDBOX_EXEC_BIN} unavailable)"
        )
    with tempfile.TemporaryDirectory(prefix="bellows-sb-selftest-") as td:
        root = Path(td).resolve()
        priv = root / "private"
        priv.mkdir()
        sentinel = priv / "sentinel.txt"
        sentinel.write_text("SECRET_SENTINEL\n", encoding="utf-8")
        unlisted = root / "unlisted_sibling.txt"
        unlisted.write_text("UNLISTED_SIBLING\n", encoding="utf-8")
        ws = root / "ws"
        ws.mkdir()
        scratch = ws / "scratch"
        scratch.mkdir()
        cand = ws / "candidate.metal"
        cand.write_text("// init\n", encoding="utf-8")

        profile = build_seatbelt_profile(
            proposer_ws=ws,
            candidate_file=cand,
            scratch_dir=scratch,
            deny_read_dirs=[priv],
        )
        # 1. Reading explicit sentinel AND unlisted sibling MUST fail with EPERM (non-zero exit)
        for target in (sentinel, unlisted):
            r_deny = subprocess.run(
                [str(SANDBOX_EXEC_BIN), "-p", profile, sys.executable, "-c", f"open({str(target)!r}).read()"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                check=False,
            )
            if r_deny.returncode == 0:
                raise IsolationEnforcementError(
                    f"Seatbelt self-test failed: denied read succeeded ({target.name})"
                )

        # 2. Reading and writing candidate MUST succeed
        r_ok = subprocess.run(
            [
                str(SANDBOX_EXEC_BIN),
                "-p",
                profile,
                sys.executable,
                "-c",
                f"p={str(cand)!r}; s=open(p).read(); open(p, 'w').write(s + '// ok\\n')",
            ],
            cwd=str(ws),
            capture_output=True,
            text=True,
            check=False,
        )
        if r_ok.returncode != 0 or "// ok" not in cand.read_text(encoding="utf-8"):
            raise IsolationEnforcementError(
                f"Seatbelt self-test failed: candidate read/write failed (rc={r_ok.returncode}, err={r_ok.stderr[:200]})"
            )


def render_task_contract_md(target_speedup: float | None = None) -> str:
    """Compact public task contract staged read-only into proposer_workspace/CONTRACT.md."""
    target_line = (
        f"- Target active-suffix geomean speedup: >= {target_speedup:.3f}x\n"
        if target_speedup is not None
        else ""
    )
    return (
        "# Bellows LIGHTNING_INDEXER Task Contract (Public)\n\n"
        "- Entrypoint: `kernel_lightning_indexer_f16` (preserve `bellows_li_kargs` layout and buffer bindings 0..5).\n"
        "- Function constant: `FC_lightning_indexer_amd_nh` (`[[function_constant(0)]]`, supports `NH=1..64`).\n"
        "- Launch-spec comments at top of file: `// BELLOWS_LI_NK: <int>`, `// BELLOWS_LI_NB: <int>`, "
        "`// BELLOWS_LI_NT: <int>` (bounds: NK/NB in 8..256, NT in 64..1024 multiple of 64; "
        "grid=(ceil(n_kv/NK), ceil(n_batch/NB), n_stream), tg=(NT, 1, 1)).\n"
        "- Buffer qualifiers: keep `device const` on all input buffers 1..4 (`q`, `k`, `w`, `m`).\n"
        "- Numerical & selection contract (Judge v2):\n"
        "  - `NMSE <= 1e-6` across the full FP32/FP16 dynamic range (including mixed-scale, extreme, tiny, and cancelling inputs).\n"
        "  - Exact `-inf` mask preservation, zero NaN/OOB/sentinel corruption, zero `MTL_DEBUG_LAYER=1` warnings.\n"
        "  - Zero non-tied top-2048 selection substitutions on deterministic strict selection fixtures (including 64K rank-flip and exact boundary ties).\n"
        "  - Hardware target: gfx906 wave64 (`th_width == 64`, `th_max >= max(nt, 256)`, static LDS <= 65536 B, strict ASCII source).\n"
        f"{target_line}\n"
        "Edit ONLY `candidate.metal` inside your workspace. Do not attempt to access evaluator files, "
        "judge sources, private holdouts, prior candidates, or GPU hardware directly.\n"
    )


def redact_text(text: str, forbidden_paths: Sequence[Path] = ()) -> str:
    """Redact absolute/sensitive paths, seeds, and raw tracebacks before surfacing feedback to proposers."""
    out = text
    variants: set[str] = set()
    for p in forbidden_paths:
        if p is None:
            continue
        for variant in (str(p), str(p.resolve())):
            v = variant.rstrip("/")
            if v and v != "/":
                variants.add(v)
    # Match longest prefix first and consume trailing subpath components so filenames under
    # forbidden roots (e.g. /submissions/secret.metal) are never leaked after <REDACTED_PATH>.
    for variant in sorted(variants, key=len, reverse=True):
        out = re.sub(
            re.escape(variant) + r"(?:/[^\s`'\"\\),;:]*)?",
            "<REDACTED_PATH>",
            out,
        )
    # Strip any remaining absolute macOS/Unix paths to user/volume/private/tmp/opt/home trees
    out = re.sub(
        r"/(?:Users|Volumes|private|var|tmp|home|opt|etc)/[^\s`'\"\\),;]+",
        "<REDACTED_PATH>",
        out,
    )
    # Strip repo-relative paths pointing into evaluator/judge/archive trees
    out = re.sub(
        r"\b(?:runs|tools/ralph/(?:judges|archive))/[^\s`'\"\\),;]+",
        "<REDACTED_PATH>",
        out,
    )
    # Strip explicit seed values
    out = re.sub(r"\bseed\s*[:=]\s*[-0-9xa-fA-F]+", "seed=<REDACTED>", out, flags=re.IGNORECASE)
    out = re.sub(r'"seed"\s*:\s*[-0-9]+', '"seed": "<REDACTED>"', out, flags=re.IGNORECASE)
    # Collapse Python tracebacks if any leaked into an error message
    if "Traceback (most recent call last):" in out:
        out = out.split("Traceback (most recent call last):")[0].rstrip() + " [traceback redacted]"
    return out


def render_sanitized_feedback(
    *,
    round_idx: int,
    verdict: dict[str, Any],
    best_summary: dict[str, Any] | None,
    forbidden_paths: Sequence[Path] = (),
    prior_rounds: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render proposer-visible ROUND_FEEDBACK.md with zero leaks of paths, seeds, traces, or private details."""

    def _fmt(val: Any, suffix: str = "") -> str:
        return "N/A" if val is None else f"{val}{suffix}"

    status = str(verdict.get("status", "unknown")).upper()
    stage_reached = verdict.get("stage_reached", 0)
    total_stages = 6 if verdict.get("judge_version") == "v2" else 5
    lines = [
        f"# Ralph Loop Feedback (Sanitized) - Round {round_idx}",
        "",
        f"- Status: **{status}** (reached Stage {stage_reached}/{total_stages})",
        f"- Timing state: `{verdict.get('timing_state', 'unknown')}`",
        f"- Editable file: `candidate.metal`",
        f"- PSO `th_max`: NH=4 `{_fmt(verdict.get('th_max_nh4'))}`, NH=64 `{_fmt(verdict.get('th_max_nh64'))}`, `th_width={_fmt(verdict.get('th_width'))}`",
        f"- Worst NMSE: `{_fmt(verdict.get('worst_nmse'))}`",
    ]

    sel = verdict.get("selection_summary")
    if isinstance(sel, dict):
        lines.extend(
            [
                f"- Strict selection non-tied substitutions: `{_fmt(sel.get('strict_non_tied_substitutions'))}`",
                f"- Strict selection min tie-aware recall: `{_fmt(sel.get('strict_min_tie_aware_recall'))}`",
                f"- Strict selection max changed-row fraction: `{_fmt(sel.get('strict_max_changed_row_fraction'))}`",
                f"- Mask violations: `{_fmt(sel.get('mask_violations'))}` | Selector parity mismatches: `{_fmt(sel.get('selector_parity_mismatches'))}`",
            ]
        )

    priv = verdict.get("private_summary")
    if isinstance(priv, dict) and priv.get("configured"):
        p_state = "PASS" if priv.get("passed") is True else ("FAIL" if priv.get("passed") is False else "SKIPPED")
        lines.append(f"- Private holdout suite: **{p_state}** (details withheld)")

    if verdict.get("speedup_64k") is not None:
        lines.append(
            f"- 64K Active (`pp512@64K`): baseline `{_fmt(verdict.get('baseline_ms_64k'), ' ms')}` -> "
            f"candidate `{_fmt(verdict.get('candidate_ms_64k'), ' ms')}` (`{_fmt(verdict.get('speedup_64k'), 'x')}`)"
        )
    if verdict.get("speedup_active_geomean") is not None:
        lines.append(
            f"- Active-suffix geomean speedup: `{_fmt(verdict.get('speedup_active_geomean'), 'x')}` "
            f"(synthetic causal_half kept separate: `{_fmt(verdict.get('speedup_causal_half'), 'x')}`)"
        )
    elif verdict.get("speedup_geomean") is not None:
        lines.append(
            f"- Geomean speedup: `{_fmt(verdict.get('speedup_geomean'), 'x')}` "
            f"(max A-B-A drift `{_fmt(verdict.get('max_a_drift_pct'), '%')}`)"
        )

    raw_err = verdict.get("error")
    if raw_err:
        priv_failed = isinstance(priv, dict) and priv.get("passed") is False
        if priv_failed or "stage5_private_fixtures" in str(raw_err):
            safe_err = "Private holdout suite: FAIL (per-case details withheld)"
        else:
            safe_err = redact_text(str(raw_err), forbidden_paths=forbidden_paths)[:300]
        lines.extend(["", "## Failure Summary (Sanitized)", "", f"```\n{safe_err}\n```"])

    if best_summary is not None:
        lines.extend(
            [
                "",
                "## Best Passing Metric So Far",
                "",
                f"- Best speedup (active/geomean): `{_fmt(best_summary.get('speedup_active_geomean') or best_summary.get('speedup_geomean'), 'x')}` "
                f"(64K active: `{_fmt(best_summary.get('speedup_64k'), 'x')}`)",
            ]
        )

    if prior_rounds:
        lines.extend(
            [
                "",
                "## Prior Rounds Summary (Sanitized)",
                "",
                "| Round | Status | Stage | th_max | Worst NMSE | Strict Subs | 64K Active | Active GM | Hypothesis / Note |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for pr in prior_rounds:
            r_num = pr.get("round", "?")
            r_st = str(pr.get("status", "unknown")).upper()
            r_stg = pr.get("stage_reached", 0)
            r_th = _fmt(pr.get("th_max_nh4"))
            nm = pr.get("worst_nmse")
            r_nmse = f"{float(nm):.2e}" if isinstance(nm, (int, float)) else "N/A"
            r_subs = _fmt(pr.get("strict_non_tied_subs"))
            sp64 = pr.get("speedup_64k")
            r_sp64 = f"{float(sp64):.3f}x" if isinstance(sp64, (int, float)) else "N/A"
            spag = pr.get("speedup_active_geomean") or pr.get("speedup_geomean")
            r_spag = f"{float(spag):.3f}x" if isinstance(spag, (int, float)) else "N/A"
            if pr.get("private_failed"):
                raw_note = "private holdout FAIL (details withheld)"
            else:
                raw_note = str(pr.get("hypothesis") or pr.get("note") or "")
            safe_note = redact_text(raw_note, forbidden_paths=forbidden_paths)
            safe_note = " ".join(safe_note.split()).replace("|", "/")[:140]
            lines.append(
                f"| {r_num} | {r_st} | {r_stg} | {r_th} | {r_nmse} | {r_subs} | {r_sp64} | {r_spag} | {safe_note} |"
            )

    lines.append("")
    return "\n".join(lines)


@dataclass
class ProposerWorkspace:
    """Evaluator-managed candidate-only exchange workspace."""

    root: Path
    candidate_file: Path
    feedback_file: Path
    contract_file: Path
    scratch_dir: Path
    skills_dir: Path

    @classmethod
    def prepare(
        cls,
        *,
        ws_root: Path,
        repo_root: Path,
        seed_candidate: Path,
        feedback_text: str | None = None,
        target_speedup: float | None = None,
    ) -> "ProposerWorkspace":
        if ws_root.is_symlink():
            raise IsolationEnforcementError(f"refusing to prepare symlinked proposer workspace: {ws_root}")
        ws_root = ws_root.resolve()
        if ws_root.exists():
            # Restore write permissions top-down without EVER following symlinks (defense against
            # both scratch symlink chmod and nested 0o000 directories inside scratch/).
            try:
                os.chmod(ws_root, 0o700)
            except OSError:
                pass
            for dirpath, dirnames, filenames in os.walk(ws_root, topdown=True, followlinks=False):
                dp = Path(dirpath)
                kept_dirs: list[str] = []
                for dn in dirnames:
                    sub = dp / dn
                    if sub.is_symlink():
                        sub.unlink(missing_ok=True)
                    else:
                        try:
                            os.chmod(sub, 0o700)
                        except OSError:
                            pass
                        kept_dirs.append(dn)
                dirnames[:] = kept_dirs
                for fn in filenames:
                    fp = dp / fn
                    if fp.is_symlink():
                        fp.unlink(missing_ok=True)
                    else:
                        try:
                            os.chmod(fp, 0o600)
                        except OSError:
                            pass
            shutil.rmtree(ws_root)
        ws_root.mkdir(parents=True, exist_ok=True)
        scratch_dir = ws_root / "scratch"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        skills_dir = ws_root / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)

        for rel in PUBLIC_SKILL_RELPATHS:
            src = repo_root / rel
            if src.exists():
                dst = ws_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                os.chmod(dst, 0o444)

        contract_file = ws_root / "CONTRACT.md"
        contract_file.write_text(render_task_contract_md(target_speedup), encoding="utf-8")
        os.chmod(contract_file, 0o444)

        feedback_file = ws_root / "ROUND_FEEDBACK.md"
        fb = feedback_text if feedback_text is not None else "# Ralph Loop Feedback\n\nNo prior round yet. Candidate is seeded from baseline.\n"
        feedback_file.write_text(fb, encoding="utf-8")
        os.chmod(feedback_file, 0o444)

        candidate_file = ws_root / "candidate.metal"
        shutil.copyfile(seed_candidate, candidate_file)
        os.chmod(candidate_file, 0o644)

        return cls(
            root=ws_root,
            candidate_file=candidate_file,
            feedback_file=feedback_file,
            contract_file=contract_file,
            scratch_dir=scratch_dir,
            skills_dir=skills_dir,
        )

    def extract_candidate_bytes(self) -> tuple[bytes | None, str | None]:
        """Validate candidate.metal is a regular, non-symlink, single-link file inside ws_root."""
        try:
            st = os.lstat(self.candidate_file)
        except OSError:
            return None, "proposer removed or invalidated candidate.metal"
        if stat.S_ISLNK(st.st_mode):
            return None, "proposer replaced candidate.metal with a symlink"
        if not stat.S_ISREG(st.st_mode):
            return None, "proposer replaced candidate.metal with a non-regular file"
        if st.st_nlink != 1:
            return None, f"proposer replaced candidate.metal with a hardlink (st_nlink={st.st_nlink})"
        try:
            resolved = self.candidate_file.resolve(strict=True)
        except OSError as exc:
            return None, f"cannot resolve candidate.metal: {exc}"
        if resolved != self.root / "candidate.metal":
            return None, "candidate.metal escaped proposer workspace"
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(resolved), open_flags)
        except OSError as exc:
            return None, f"cannot read candidate.metal: {exc}"
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                return None, "proposer replaced candidate.metal with a non-regular file"
            if fst.st_nlink != 1:
                return None, f"proposer replaced candidate.metal with a hardlink (st_nlink={fst.st_nlink})"
            with os.fdopen(fd, "rb") as f:
                fd = -1
                return f.read(), None
        except OSError as exc:
            return None, f"cannot read candidate.metal: {exc}"
        finally:
            if fd >= 0:
                os.close(fd)


def run_sandboxed_proposer(
    *,
    prop_argv: Sequence[str],
    ws: ProposerWorkspace,
    round_idx: int,
    deny_read_dirs: Sequence[Path],
    isolation_mode: str = "blinded",
    allow_read_files: Sequence[Path] = (),
    allow_exec_files: Sequence[Path] = (),
) -> subprocess.CompletedProcess[bytes]:
    """Execute proposer command inside Seatbelt sandbox (blinded) or cooperative mode."""
    if isolation_mode not in ("blinded", "cooperative"):
        raise ValueError(f"unsupported isolation_mode: {isolation_mode!r}")

    # Minimal sanitized environment: NEVER expose evaluator work_dir, ledger, judge_dir, or private paths.
    prop_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(ws.scratch_dir),
        "TMPDIR": str(ws.scratch_dir),
        "BELLOWS_RALPH_ROUND": str(round_idx),
        "BELLOWS_RALPH_CANDIDATE": str(ws.candidate_file),
        "BELLOWS_RALPH_FEEDBACK": str(ws.feedback_file),
        "BELLOWS_RALPH_CONTRACT": str(ws.contract_file),
        "BELLOWS_RALPH_WORKSPACE": str(ws.root),
        "BELLOWS_RALPH_ISOLATION": isolation_mode,
    }

    if isolation_mode == "blinded":
        verify_seatbelt_available()
        profile = build_seatbelt_profile(
            proposer_ws=ws.root,
            candidate_file=ws.candidate_file,
            scratch_dir=ws.scratch_dir,
            deny_read_dirs=deny_read_dirs,
            allow_read_files=allow_read_files,
            allow_exec_files=allow_exec_files,
        )
        cmd = [str(SANDBOX_EXEC_BIN), "-p", profile, *prop_argv]
    else:
        cmd = list(prop_argv)

    return subprocess.run(cmd, cwd=str(ws.root), env=prop_env, check=False)
