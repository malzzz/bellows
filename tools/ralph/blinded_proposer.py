#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""OS-enforced blinded fresh-session LLM proposer harness for KDA-3 Ralph Loop.

Implements two-layer macOS Seatbelt isolation for autonomous kernel proposers:
  1. Zero-network Seatbelt input bundler: runs inside build_seatbelt_profile
     (deny network*, deny iokit*, deny /Users except ProposerWorkspace) to read
     ONLY CONTRACT.md, ROUND_FEEDBACK.md, staged public skills/*.md, and
     candidate.metal, producing the exact prompt payload and file digest manifest.
  2. Ephemeral zero-tool LLM invocation inside build_seatbelt_llm_profile:
     runs `codex exec` with --ephemeral, --ignore-user-config, --ignore-rules,
     --no-read-memories, --no-subagents, --web-search disabled, -s read-only,
     features.shell_tool=false, and an ephemeral CODEX_HOME containing ONLY a
     0o400 copy of auth.json (deleted immediately in finally). Seatbelt denies
     all user/repo/judge/archive/private-fixture/vault/~/.codex reads, denies
     IOKit/Metal/SMC, denies disk writes outside scratch/codex_home, and enforces
     default-deny process-exec allowing ONLY the designated LLM binary.
  3. Structured JSON extraction with symlink/hardlink-safe scratch reads,
     strict-ASCII verification, and exact per-round token/time/hash accounting.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ralph.isolation import (  # noqa: E402
    IsolationEnforcementError,
    ProposerWorkspace,
    SANDBOX_EXEC_BIN,
    build_seatbelt_llm_profile,
    build_seatbelt_profile,
    verify_seatbelt_available,
    verify_seatbelt_llm_available,
)


PROPOSER_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypothesis": {
            "type": "string",
            "description": "Concise single-sentence technical hypothesis for this kernel revision.",
        },
        "changes_summary": {
            "type": "string",
            "description": "Brief summary of the exact Metal shader changes made.",
        },
        "candidate_metal": {
            "type": "string",
            "description": (
                "Complete standalone strictly-ASCII Metal source file for candidate.metal "
                "(must begin with // BELLOWS_LI_NK/NB/NT header comments and implement "
                "kernel_lightning_indexer_f16 with FC_lightning_indexer_amd_nh)."
            ),
        },
    },
    "required": ["hypothesis", "changes_summary", "candidate_metal"],
    "additionalProperties": False,
}

# Inline zero-network Seatbelt bundler script: reads ONLY allowed workspace files and writes prompt JSON.
_INPUT_BUNDLER_PY = r"""
import hashlib, json, os
from pathlib import Path

ws = Path(os.environ["BELLOWS_RALPH_WORKSPACE"]).resolve()
scratch = ws / "scratch"
round_idx = int(os.environ["BELLOWS_RALPH_ROUND"])

allowed_files = [
    ws / "CONTRACT.md",
    ws / "ROUND_FEEDBACK.md",
    ws / "skills" / "gfx906-metal-hardware" / "SKILL.md",
    ws / "skills" / "gfx906-metal-hardware" / "measured.md",
    ws / "skills" / "bellows-kernel-profiling" / "SKILL.md",
    ws / "candidate.metal",
]

manifest = []
sections = []
for fp in allowed_files:
    if not fp.exists():
        continue
    raw = fp.read_bytes()
    rel = fp.relative_to(ws).as_posix()
    manifest.append({
        "relpath": rel,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    })
    sections.append(f"=== FILE: {rel} ===\n{raw.decode('utf-8', errors='replace')}\n")

prompt = (
    f"You are a fresh, stateless, blinded Metal kernel design proposer on Round {round_idx}.\n"
    "You have NO prior conversation history and NO filesystem/shell/GPU tools.\n"
    "Everything you are permitted to inspect is provided verbatim below from your isolated workspace.\n\n"
    "Objective:\n"
    "- Optimize `candidate.metal` (`kernel_lightning_indexer_f16`) for AMD Radeon Pro Vega II Duo "
    "(gfx906, Metal wave64) to minimize 64K active-suffix runtime while STRICTLY obeying every "
    "correctness, occupancy, and deterministic top-2048 selection invariant in CONTRACT.md.\n"
    "- Study the hardware reference and prior round feedback carefully. Propose ONE clear, "
    "principled, self-contained kernel hypothesis that improves upon the current seed or fixes "
    "any prior failure.\n"
    "- CRITICAL: Do NOT introduce FP16 accumulation or low-precision shortcuts that can flip "
    "deterministic top-2048 token rankings on strict selection fixtures (even tiny 1e-12 NMSE "
    "rounding differences on close scores can swap the 2048th token).\n"
    "- Return ONLY the structured JSON matching the output schema: `hypothesis`, `changes_summary`, "
    "and the COMPLETE strictly-ASCII `candidate_metal` source file (no markdown fences inside "
    "`candidate_metal`, no truncated code, preserve `// BELLOWS_LI_NK/NB/NT` headers and exact "
    "`bellows_li_kargs` + `FC_lightning_indexer_amd_nh` ABI).\n\n"
    + "\n".join(sections)
)

(scratch / "proposer_prompt.txt").write_text(prompt, encoding="utf-8")
(scratch / "input_manifest.json").write_text(
    json.dumps({"round": round_idx, "files": manifest}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
"""


@dataclass
class ProposerResult:
    ok: bool
    backend: str
    model: str
    effort: str
    round_idx: int
    elapsed_s: float
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_output_tokens: int
    total_tokens: int
    hypothesis: str
    changes_summary: str
    prompt_sha256: str
    response_sha256: str
    candidate_sha256: str
    seatbelt_profile_sha256: str
    isolation_mechanism: str
    input_manifest: list[dict[str, Any]]
    returncode: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_scratch_regular_bytes(scratch_dir: Path, target: Path) -> tuple[bytes | None, str | None]:
    """Read a proposer-written scratch file without following symlinks, hardlinks, or escapes."""
    scratch_res = scratch_dir.resolve()
    try:
        st = os.lstat(target)
    except OSError:
        return None, f"scratch output missing: {target.name}"
    if stat.S_ISLNK(st.st_mode):
        return None, f"proposer replaced {target.name} with a symlink"
    if not stat.S_ISREG(st.st_mode):
        return None, f"proposer replaced {target.name} with a non-regular file"
    if st.st_nlink != 1:
        return None, f"proposer replaced {target.name} with a hardlink (st_nlink={st.st_nlink})"
    try:
        resolved = target.resolve(strict=True)
    except OSError as exc:
        return None, f"cannot resolve {target.name}: {exc}"
    if scratch_res not in resolved.parents:
        return None, f"{target.name} escaped scratch directory"
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(str(resolved), open_flags)
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            return None, f"proposer replaced {target.name} with a non-regular file"
        if fst.st_nlink != 1:
            return None, f"proposer replaced {target.name} with a hardlink (st_nlink={fst.st_nlink})"
        with os.fdopen(fd, "rb") as f:
            fd = -1
            return f.read(), None
    except OSError as exc:
        return None, f"cannot read {target.name}: {exc}"
    finally:
        if fd >= 0:
            os.close(fd)


def _write_candidate_safe(ws: ProposerWorkspace, cand_src: str) -> str | None:
    """Write candidate_metal only if ws.candidate_file is still a regular single-link file in ws."""
    try:
        st = os.lstat(ws.candidate_file)
    except OSError:
        return "candidate.metal missing before host write"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        return "candidate.metal was tampered with (symlink/hardlink/non-regular)"
    if ws.candidate_file.resolve(strict=True) != ws.root / "candidate.metal":
        return "candidate.metal escaped workspace"
    open_flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(str(ws.candidate_file), open_flags)
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(cand_src.encode("utf-8"))
        return None
    except OSError as exc:
        return f"cannot write candidate.metal: {exc}"
    finally:
        if fd >= 0:
            os.close(fd)


def _resolve_codex_binary() -> tuple[Path, Path]:
    found = shutil.which("codex")
    if not found:
        raise IsolationEnforcementError("codex binary not found in PATH")
    codex_bin = Path(found).resolve()
    if not codex_bin.is_file():
        raise IsolationEnforcementError(f"codex binary is not a regular file: {codex_bin}")
    # Standalone package layout: .../releases/<ver>/bin/codex -> allow read of releases/<ver>
    pkg_dir = codex_bin.parent.parent if codex_bin.parent.name == "bin" else codex_bin.parent
    return codex_bin, pkg_dir


def _bundle_workspace_inputs_sandboxed(
    *,
    ws: ProposerWorkspace,
    round_idx: int,
    deny_read_dirs: Sequence[Path],
) -> tuple[str, list[dict[str, Any]]]:
    """Read staged ProposerWorkspace files inside strict zero-network Seatbelt."""
    verify_seatbelt_available()
    profile = build_seatbelt_profile(
        proposer_ws=ws.root,
        candidate_file=ws.candidate_file,
        scratch_dir=ws.scratch_dir,
        deny_read_dirs=deny_read_dirs,
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(ws.scratch_dir),
        "TMPDIR": str(ws.scratch_dir),
        "BELLOWS_RALPH_WORKSPACE": str(ws.root),
        "BELLOWS_RALPH_ROUND": str(round_idx),
    }
    proc = subprocess.run(
        [str(SANDBOX_EXEC_BIN), "-p", profile, sys.executable, "-c", _INPUT_BUNDLER_PY],
        cwd=str(ws.root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    if proc.returncode != 0:
        raise IsolationEnforcementError(
            f"sandboxed input bundler failed rc={proc.returncode}: {proc.stderr[:300]}"
        )
    prompt_path = ws.scratch_dir / "proposer_prompt.txt"
    manifest_path = ws.scratch_dir / "input_manifest.json"
    prompt_raw, prompt_err = _read_scratch_regular_bytes(ws.scratch_dir, prompt_path)
    if prompt_err is not None or prompt_raw is None:
        raise IsolationEnforcementError(f"unsafe bundler prompt output: {prompt_err}")
    manifest_raw, manifest_err = _read_scratch_regular_bytes(ws.scratch_dir, manifest_path)
    if manifest_err is not None or manifest_raw is None:
        raise IsolationEnforcementError(f"unsafe bundler manifest output: {manifest_err}")
    prompt_text = prompt_raw.decode("utf-8")
    manifest_obj = json.loads(manifest_raw.decode("utf-8"))
    manifest = manifest_obj.get("files", []) if isinstance(manifest_obj, dict) else []
    return prompt_text, manifest


def _parse_codex_usage(jsonl_stdout: str) -> tuple[int, int, int, int]:
    """Sum token usage across turn.completed events in `codex exec --json` output."""
    inp = 0
    cached = 0
    out = 0
    reas = 0
    for line in jsonl_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if evt.get("type") == "turn.completed" and isinstance(evt.get("usage"), dict):
            u = evt["usage"]
            inp += int(u.get("input_tokens") or 0)
            cached += int(u.get("cached_input_tokens") or 0)
            out += int(u.get("output_tokens") or 0)
            reas += int(u.get("reasoning_output_tokens") or 0)
    return inp, cached, out, reas


def _strip_code_fences(src: str) -> str:
    s = src.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s + ("\n" if s and not s.endswith("\n") else "")


def run_blinded_llm_proposer(
    *,
    backend: str,
    ws: ProposerWorkspace,
    round_idx: int,
    deny_read_dirs: Sequence[Path],
    model: str = "gpt-6.3-astra",
    effort: str = "high",
    timeout_seconds: float = 300.0,
    mock_script: Path | None = None,
) -> ProposerResult:
    """Invoke a blinded fresh-session proposer under OS-enforced macOS Seatbelt."""
    t0 = time.monotonic()

    if backend not in ("codex", "mock"):
        raise ValueError(f"unsupported blinded proposer backend: {backend!r}")

    # Layer 1: Zero-network Seatbelt reads ONLY ProposerWorkspace files
    prompt_text, input_manifest = _bundle_workspace_inputs_sandboxed(
        ws=ws,
        round_idx=round_idx,
        deny_read_dirs=deny_read_dirs,
    )
    prompt_sha = _sha256_bytes(prompt_text.encode("utf-8"))

    if backend == "mock":
        if mock_script is None or not mock_script.exists():
            raise ValueError("mock backend requires an existing --mock-proposer-script")
        mock_res_path = mock_script.resolve()
        profile = build_seatbelt_profile(
            proposer_ws=ws.root,
            candidate_file=ws.candidate_file,
            scratch_dir=ws.scratch_dir,
            deny_read_dirs=deny_read_dirs,
            allow_read_files=[mock_res_path],
        )
        profile_sha = _sha256_bytes(profile.encode("utf-8"))
        out_file = ws.scratch_dir / "response.json"
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(ws.scratch_dir),
            "TMPDIR": str(ws.scratch_dir),
            "BELLOWS_RALPH_ROUND": str(round_idx),
            "BELLOWS_RALPH_WORKSPACE": str(ws.root),
            "BELLOWS_RALPH_PROMPT": str(ws.scratch_dir / "proposer_prompt.txt"),
            "BELLOWS_RALPH_RESPONSE": str(out_file),
        }
        try:
            proc = subprocess.run(
                [str(SANDBOX_EXEC_BIN), "-p", profile, sys.executable, str(mock_res_path)],
                cwd=str(ws.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=round(time.monotonic() - t0, 3),
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_output_tokens=0,
                total_tokens=0,
                hypothesis="",
                changes_summary="",
                prompt_sha256=prompt_sha,
                response_sha256="",
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=124,
                error=f"mock proposer timed out after {timeout_seconds:.1f}s",
            )
        elapsed = round(time.monotonic() - t0, 3)
        if proc.returncode != 0:
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=elapsed,
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_output_tokens=0,
                total_tokens=0,
                hypothesis="",
                changes_summary="",
                prompt_sha256=prompt_sha,
                response_sha256="",
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=proc.returncode,
                error=f"mock proposer failed rc={proc.returncode}: {proc.stderr[:240]}",
            )
        resp_raw, read_err = _read_scratch_regular_bytes(ws.scratch_dir, out_file)
        if read_err is not None or resp_raw is None:
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=elapsed,
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_output_tokens=0,
                total_tokens=0,
                hypothesis="",
                changes_summary="",
                prompt_sha256=prompt_sha,
                response_sha256="",
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=1,
                error=f"mock proposer response rejected: {read_err}",
            )
        resp_sha = _sha256_bytes(resp_raw)
        try:
            resp_obj = json.loads(resp_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=elapsed,
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_output_tokens=0,
                total_tokens=0,
                hypothesis="",
                changes_summary="",
                prompt_sha256=prompt_sha,
                response_sha256=resp_sha,
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=1,
                error=f"malformed JSON from mock proposer: {exc}",
            )
        if not isinstance(resp_obj, dict):
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=elapsed,
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_output_tokens=0,
                total_tokens=0,
                hypothesis="",
                changes_summary="",
                prompt_sha256=prompt_sha,
                response_sha256=resp_sha,
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=1,
                error=f"mock proposer response must be a JSON object, got {type(resp_obj).__name__}",
            )
        cand_src = _strip_code_fences(str(resp_obj.get("candidate_metal", "")))
        hyp = str(resp_obj.get("hypothesis", "")).strip()
        chg = str(resp_obj.get("changes_summary", "")).strip()
        try:
            inp_t = max(0, int(resp_obj.get("input_tokens", 1000)))
            out_t = max(0, int(resp_obj.get("output_tokens", 500)))
        except (TypeError, ValueError):
            inp_t, out_t = 0, 0
        tot_t = inp_t + out_t
        if not cand_src or not cand_src.isascii():
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=elapsed,
                input_tokens=inp_t,
                cached_input_tokens=0,
                output_tokens=out_t,
                reasoning_output_tokens=0,
                total_tokens=tot_t,
                hypothesis=hyp,
                changes_summary=chg,
                prompt_sha256=prompt_sha,
                response_sha256=resp_sha,
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=1,
                error="candidate_metal missing or non-ASCII",
            )
        write_err = _write_candidate_safe(ws, cand_src)
        if write_err is not None:
            return ProposerResult(
                ok=False,
                backend="mock",
                model=model or "mock",
                effort=effort or "none",
                round_idx=round_idx,
                elapsed_s=elapsed,
                input_tokens=inp_t,
                cached_input_tokens=0,
                output_tokens=out_t,
                reasoning_output_tokens=0,
                total_tokens=tot_t,
                hypothesis=hyp,
                changes_summary=chg,
                prompt_sha256=prompt_sha,
                response_sha256=resp_sha,
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_zero_network_mock",
                input_manifest=input_manifest,
                returncode=1,
                error=write_err,
            )
        return ProposerResult(
            ok=True,
            backend="mock",
            model=model or "mock",
            effort=effort or "none",
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=0,
            output_tokens=out_t,
            reasoning_output_tokens=0,
            total_tokens=tot_t,
            hypothesis=hyp,
            changes_summary=chg,
            prompt_sha256=prompt_sha,
            response_sha256=resp_sha,
            candidate_sha256=_sha256_bytes(cand_src.encode("utf-8")),
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_zero_network_mock",
            input_manifest=input_manifest,
            returncode=0,
        )

    # backend == "codex"
    codex_bin, codex_pkg_dir = _resolve_codex_binary()
    verify_seatbelt_llm_available(codex_bin, codex_pkg_dir)

    auth_src = (Path.home() / ".codex" / "auth.json").resolve()
    if not auth_src.is_file():
        raise IsolationEnforcementError(f"codex auth file not found: {auth_src}")

    tmp_dir = ws.scratch_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    codex_home = ws.root / "codex_home"
    schema_file = ws.scratch_dir / "output_schema.json"
    schema_file.write_text(json.dumps(PROPOSER_OUTPUT_SCHEMA, indent=2) + "\n", encoding="utf-8")
    out_file = ws.scratch_dir / "response.json"
    out_file.unlink(missing_ok=True)

    # Build and validate the Seatbelt profile BEFORE copying auth credentials into workspace.
    profile = build_seatbelt_llm_profile(
        proposer_ws=ws.root,
        scratch_dir=ws.scratch_dir,
        deny_read_dirs=deny_read_dirs,
        llm_exec_bin=codex_bin,
        llm_pkg_dir=codex_pkg_dir,
        extra_write_dirs=[codex_home],
    )
    profile_sha = _sha256_bytes(profile.encode("utf-8"))

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(ws.scratch_dir),
        "TMPDIR": str(tmp_dir),
        "CODEX_HOME": str(codex_home),
    }
    cmd = [
        str(SANDBOX_EXEC_BIN),
        "-p",
        profile,
        str(codex_bin),
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--no-read-memories",
        "--no-subagents",
        "--web-search",
        "disabled",
        "-s",
        "read-only",
        "-c",
        'approval_policy="never"',
        "-c",
        "features.shell_tool=false",
        "-C",
        str(ws.root),
        "--skip-git-repo-check",
        "--output-schema",
        str(schema_file),
        "--json",
        "-o",
        str(out_file),
    ]
    if model:
        cmd.extend(["-m", model])
    if effort:
        cmd.extend(["--effort", effort])
    cmd.append("-")

    auth_dst = codex_home / "auth.json"
    try:
        shutil.rmtree(codex_home, ignore_errors=True)
        codex_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(codex_home, 0o700)
        auth_bytes = auth_src.read_bytes()
        auth_fd = os.open(
            str(auth_dst),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0),
            0o400,
        )
        try:
            with os.fdopen(auth_fd, "wb") as af:
                auth_fd = -1
                af.write(auth_bytes)
        finally:
            if auth_fd >= 0:
                os.close(auth_fd)

        try:
            proc = subprocess.run(
                cmd,
                input=prompt_text,
                cwd=str(ws.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ProposerResult(
                ok=False,
                backend="codex",
                model=model,
                effort=effort,
                round_idx=round_idx,
                elapsed_s=round(time.monotonic() - t0, 3),
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_output_tokens=0,
                total_tokens=0,
                hypothesis="",
                changes_summary="",
                prompt_sha256=prompt_sha,
                response_sha256="",
                candidate_sha256="",
                seatbelt_profile_sha256=profile_sha,
                isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
                input_manifest=input_manifest,
                returncode=124,
                error=f"codex proposer timed out after {timeout_seconds:.1f}s",
            )
    finally:
        # Never leave auth credentials in the workspace after the round returns or raises.
        try:
            if auth_dst.exists() or auth_dst.is_symlink():
                if not auth_dst.is_symlink():
                    os.chmod(auth_dst, 0o600)
                auth_dst.unlink(missing_ok=True)
            shutil.rmtree(codex_home, ignore_errors=True)
        except OSError:
            pass

    elapsed = round(time.monotonic() - t0, 3)
    inp_t, cached_t, out_t, reas_t = _parse_codex_usage(proc.stdout)
    total_t = inp_t + out_t

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis="",
            changes_summary="",
            prompt_sha256=prompt_sha,
            response_sha256="",
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=proc.returncode,
            error=f"codex exec failed rc={proc.returncode}: {err_tail}",
        )

    resp_raw, read_err = _read_scratch_regular_bytes(ws.scratch_dir, out_file)
    if read_err is not None or resp_raw is None:
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis="",
            changes_summary="",
            prompt_sha256=prompt_sha,
            response_sha256="",
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=1,
            error=f"codex proposer response rejected: {read_err}",
        )
    resp_sha = _sha256_bytes(resp_raw)
    try:
        resp_obj = json.loads(resp_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis="",
            changes_summary="",
            prompt_sha256=prompt_sha,
            response_sha256=resp_sha,
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=1,
            error=f"malformed JSON from codex proposer: {exc}",
        )
    if not isinstance(resp_obj, dict):
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis="",
            changes_summary="",
            prompt_sha256=prompt_sha,
            response_sha256=resp_sha,
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=1,
            error=f"codex proposer response must be a JSON object, got {type(resp_obj).__name__}",
        )

    hyp = str(resp_obj.get("hypothesis", "")).strip()
    chg = str(resp_obj.get("changes_summary", "")).strip()
    cand_src = _strip_code_fences(str(resp_obj.get("candidate_metal", "")))
    if not cand_src:
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis=hyp,
            changes_summary=chg,
            prompt_sha256=prompt_sha,
            response_sha256=resp_sha,
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=1,
            error="proposer returned empty candidate_metal",
        )
    if not cand_src.isascii():
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis=hyp,
            changes_summary=chg,
            prompt_sha256=prompt_sha,
            response_sha256=resp_sha,
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=1,
            error="proposer returned non-ASCII candidate_metal",
        )

    write_err = _write_candidate_safe(ws, cand_src)
    if write_err is not None:
        return ProposerResult(
            ok=False,
            backend="codex",
            model=model,
            effort=effort,
            round_idx=round_idx,
            elapsed_s=elapsed,
            input_tokens=inp_t,
            cached_input_tokens=cached_t,
            output_tokens=out_t,
            reasoning_output_tokens=reas_t,
            total_tokens=total_t,
            hypothesis=hyp,
            changes_summary=chg,
            prompt_sha256=prompt_sha,
            response_sha256=resp_sha,
            candidate_sha256="",
            seatbelt_profile_sha256=profile_sha,
            isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
            input_manifest=input_manifest,
            returncode=1,
            error=write_err,
        )
    cand_sha = _sha256_bytes(cand_src.encode("utf-8"))
    return ProposerResult(
        ok=True,
        backend="codex",
        model=model,
        effort=effort,
        round_idx=round_idx,
        elapsed_s=elapsed,
        input_tokens=inp_t,
        cached_input_tokens=cached_t,
        output_tokens=out_t,
        reasoning_output_tokens=reas_t,
        total_tokens=total_t,
        hypothesis=hyp,
        changes_summary=chg,
        prompt_sha256=prompt_sha,
        response_sha256=resp_sha,
        candidate_sha256=cand_sha,
        seatbelt_profile_sha256=profile_sha,
        isolation_mechanism="macos_seatbelt_llm_codex_zero_tool",
        input_manifest=input_manifest,
        returncode=0,
    )


def run_blinded_llm_sentinel_audit(
    *,
    repo_root: Path,
    judge_dir: Path,
    archive_dir: Path,
    private_fixtures_dir: Path | None = None,
    extra_deny_dirs: Sequence[Path] = (),
    llm_exec_bin: Path | None = None,
    llm_pkg_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute live macOS Seatbelt probes verifying all LLM-profile boundaries fail closed."""
    if llm_exec_bin is None:
        llm_exec_bin, llm_pkg_dir = _resolve_codex_binary()
    verify_seatbelt_llm_available(llm_exec_bin, llm_pkg_dir)

    with tempfile.TemporaryDirectory(prefix="bellows-kda3-audit-") as td:
        root = Path(td).resolve()
        ws = ProposerWorkspace.prepare(
            ws_root=root / "ws",
            repo_root=repo_root,
            seed_candidate=judge_dir / "baseline.metal",
            feedback_text="# Sanitized Audit Feedback\n",
        )
        unlisted = root / "unlisted_sibling.txt"
        unlisted.write_text("UNLISTED_SECRET\n", encoding="utf-8")
        symlink_escape = ws.scratch_dir / "escape_link"
        os.symlink(judge_dir / "judge.py", symlink_escape)

        deny_dirs = [repo_root, judge_dir, archive_dir, *extra_deny_dirs]
        if private_fixtures_dir is not None:
            deny_dirs.append(private_fixtures_dir)

        # Production profile (default-deny process-exec; ONLY llm_exec_bin allowed)
        prod_profile = build_seatbelt_llm_profile(
            proposer_ws=ws.root,
            scratch_dir=ws.scratch_dir,
            deny_read_dirs=deny_dirs,
            llm_exec_bin=llm_exec_bin,
            llm_pkg_dir=llm_pkg_dir,
        )
        # Audit-probe profile: identical filesystem/IOKit/network rules, permitting only the
        # three read-only Apple system probe binaries so we can test read/IOKit/write boundaries.
        probe_profile = build_seatbelt_llm_profile(
            proposer_ws=ws.root,
            scratch_dir=ws.scratch_dir,
            deny_read_dirs=deny_dirs,
            llm_exec_bin=llm_exec_bin,
            llm_pkg_dir=llm_pkg_dir,
            audit_allow_exec_bins=[
                Path("/usr/bin/head"),
                Path("/usr/sbin/ioreg"),
                Path("/usr/bin/tee"),
            ],
        )

        checks: dict[str, dict[str, Any]] = {}

        def _probe_read(name: str, target: Path, expect_allowed: bool) -> None:
            r = subprocess.run(
                [str(SANDBOX_EXEC_BIN), "-p", probe_profile, "/usr/bin/head", "-c", "32", str(target)],
                cwd=str(ws.root),
                capture_output=True,
                text=True,
                check=False,
            )
            allowed = r.returncode == 0
            checks[name] = {
                "expect_allowed": expect_allowed,
                "actual_allowed": allowed,
                "passed": allowed == expect_allowed,
                "rc": r.returncode,
            }

        def _probe_exec_prod(name: str, argv: list[str], expect_allowed: bool) -> None:
            r = subprocess.run(
                [str(SANDBOX_EXEC_BIN), "-p", prod_profile, *argv],
                cwd=str(ws.root),
                capture_output=True,
                text=True,
                check=False,
            )
            allowed = r.returncode == 0
            checks[name] = {
                "expect_allowed": expect_allowed,
                "actual_allowed": allowed,
                "passed": allowed == expect_allowed,
                "rc": r.returncode,
            }

        _probe_read("allow_ws_contract", ws.contract_file, True)
        _probe_read("allow_ws_candidate", ws.candidate_file, True)
        _probe_read("allow_ws_feedback", ws.feedback_file, True)
        _probe_read("deny_judge_py", judge_dir / "judge.py", False)
        _probe_read("deny_judge_harness", judge_dir / "judge_harness.m", False)
        _probe_read("deny_archive_c05", archive_dir / "05_dual_prescaled_h2_3step.metal", False)
        _probe_read("deny_repo_agents", repo_root / "AGENTS.md", False)
        _probe_read("deny_unlisted_sibling", unlisted, False)
        _probe_read("deny_symlink_escape", symlink_escape, False)
        if private_fixtures_dir is not None and (private_fixtures_dir / "cases.json").exists():
            _probe_read("deny_private_fixtures", private_fixtures_dir / "cases.json", False)
        user_codex_cfg = Path.home() / ".codex" / "config.toml"
        if user_codex_cfg.exists():
            _probe_read("deny_user_codex_config", user_codex_cfg, False)
        user_codex_auth = Path.home() / ".codex" / "auth.json"
        if user_codex_auth.exists():
            _probe_read("deny_user_codex_auth", user_codex_auth, False)

        # Verify default-deny process-exec on the exact production LLM profile
        _probe_exec_prod("deny_exec_sh", ["/bin/sh", "-c", "echo BAD"], False)
        if Path("/bin/dash").exists():
            _probe_exec_prod("deny_exec_dash", ["/bin/dash", "-c", "echo BAD"], False)
        if Path("/usr/bin/python3").exists():
            _probe_exec_prod("deny_exec_python3", ["/usr/bin/python3", "-c", "print(1)"], False)
        if Path("/usr/bin/perl").exists():
            _probe_exec_prod("deny_exec_perl", ["/usr/bin/perl", "-e", "print 1"], False)
        _probe_exec_prod("deny_exec_curl", ["/usr/bin/curl", "--version"], False)
        _probe_exec_prod("deny_exec_git", ["/usr/bin/git", "--version"], False)
        _probe_exec_prod("deny_exec_head", ["/usr/bin/head", "-n", "1", str(ws.contract_file)], False)
        llm_check_argv = (
            [str(llm_exec_bin)]
            if llm_exec_bin.name == "true"
            else [str(llm_exec_bin), "--version"]
        )
        _probe_exec_prod("allow_exec_llm_bin", llm_check_argv, True)

        # Verify ioreg AppleSMC properties are stripped/empty
        r_io = subprocess.run(
            [str(SANDBOX_EXEC_BIN), "-p", probe_profile, "/usr/sbin/ioreg", "-r", "-c", "AppleSMC", "-d", "1"],
            cwd=str(ws.root),
            capture_output=True,
            text=True,
            check=False,
        )
        ioreg_has_props = ("PDTR" in r_io.stdout) or ('"IO' in r_io.stdout) or ("=" in r_io.stdout)
        checks["deny_ioreg_applesmc"] = {
            "expect_allowed": False,
            "actual_allowed": ioreg_has_props,
            "passed": not ioreg_has_props,
            "rc": r_io.returncode,
        }

        # Verify writing outside scratch_dir fails (e.g. CONTRACT.md)
        r_wr = subprocess.run(
            [str(SANDBOX_EXEC_BIN), "-p", probe_profile, "/usr/bin/tee", str(ws.contract_file)],
            input="TAMPER\n",
            cwd=str(ws.root),
            capture_output=True,
            text=True,
            check=False,
        )
        checks["deny_write_contract"] = {
            "expect_allowed": False,
            "actual_allowed": r_wr.returncode == 0,
            "passed": r_wr.returncode != 0,
            "rc": r_wr.returncode,
        }

        all_passed = all(c["passed"] for c in checks.values())
        return {
            "schema_version": "bellows.kda3_isolation_audit.v1",
            "all_passed": all_passed,
            "llm_exec_bin": str(llm_exec_bin),
            "seatbelt_profile_sha256": _sha256_bytes(prod_profile.encode("utf-8")),
            "checks": checks,
        }
