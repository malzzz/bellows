#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Modeled on NVlabs/kda (engine/workflows/kernel_to_engine/check.py)
# for bellows INTAKE -> PILOT -> COMPARE engine integration handoffs.
"""Schema-checked handoff verifier (v1 + v2 selection-aware) for kernel-to-engine promotion."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence


REQUIRED_LEDGER_COLS = (
    "submission_id",
    "candidate_file",
    "candidate_sha256",
    "judge_sha256",
    "status",
    "speedup_geomean",
)

VALID_ENGINES = ("bellows-llama", "bellows-train")
VALID_TIMING_STATES = ("skipped", "failed", "untimed_pass", "timed_pass")
MIN_RAIL_POWER_W = 100.0
MAX_RAIL_POWER_W = 1120.0
MAX_TEMP_C = 82.0


class HandoffValidationError(ValueError):
    """Raised when a handoff artifact violates schema, provenance, or policy invariants."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _is_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(re.fullmatch(r"[0-9a-f]{64}", val))


def _is_zero_int(val: Any) -> bool:
    """Return True only for exact integer 0 (explicitly rejecting bool False == 0)."""
    return not isinstance(val, bool) and isinstance(val, int) and val == 0


def _req_str(obj: dict[str, Any], key: str, ctx: str, errs: list[str]) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        errs.append(f"{ctx}.{key}: must be a non-empty string")
        return ""
    return val


def _req_bool(obj: dict[str, Any], key: str, ctx: str, errs: list[str]) -> bool | None:
    val = obj.get(key)
    if not isinstance(val, bool):
        errs.append(f"{ctx}.{key}: must be a boolean")
        return None
    return val


def _req_num(obj: dict[str, Any], key: str, ctx: str, errs: list[str]) -> float | None:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        errs.append(f"{ctx}.{key}: must be a finite number")
        return None
    fval = float(val)
    if not math.isfinite(fval):
        errs.append(f"{ctx}.{key}: must be finite (got {val!r})")
        return None
    return fval


def parse_path_maps(raw_maps: Sequence[str] | None) -> list[tuple[str, str]]:
    """Parse explicit OLD_PREFIX=NEW_PREFIX relocation mappings without mutating provenance."""
    out: list[tuple[str, str]] = []
    for item in raw_maps or ():
        if "=" not in item:
            raise HandoffValidationError(f"invalid --path-map {item!r} (expected OLD=NEW)")
        old_p, new_p = item.split("=", 1)
        if not old_p or not new_p:
            raise HandoffValidationError(f"invalid --path-map {item!r} (empty prefix)")
        out.append((old_p.rstrip("/"), new_p.rstrip("/")))
    return out


def apply_path_map(raw_path: str, path_maps: Sequence[tuple[str, str]] | None) -> str:
    """Apply explicit relocation prefix mapping (longest prefix first) to a provenance path."""
    if not path_maps:
        return raw_path
    for old_p, new_p in sorted(path_maps, key=lambda kv: len(kv[0]), reverse=True):
        if raw_path == old_p:
            return new_p
        if raw_path.startswith(old_p + "/"):
            return new_p + raw_path[len(old_p) :]
    return raw_path


def _resolve_mapped_path(
    raw_path: str,
    *,
    fallback_root: Path | None = None,
    secondary_root: Path | None = None,
    path_maps: Sequence[tuple[str, str]] | None = None,
) -> Path:
    mapped = apply_path_map(raw_path, path_maps)
    p = Path(mapped)
    if p.is_absolute():
        return p
    if fallback_root is not None:
        cand = fallback_root / p
        if cand.exists():
            return cand
    if secondary_root is not None:
        cand = secondary_root / p
        if cand.exists():
            return cand
    return (fallback_root / p) if fallback_root is not None else p


def _infer_timing_state(row: dict[str, str]) -> str:
    explicit = (row.get("timing_state") or "").strip().lower()
    if explicit in VALID_TIMING_STATES:
        return explicit
    status = (row.get("status") or "").strip().lower()
    if status == "skipped":
        return "skipped"
    if status != "pass":
        return "failed"
    b_ms = (row.get("baseline_ms_64k") or "").strip()
    c_ms = (row.get("candidate_ms_64k") or "").strip()
    if b_ms and c_ms:
        return "timed_pass"
    return "untimed_pass"


def load_ledger(ledger_path: Path) -> list[dict[str, str]]:
    if not ledger_path.exists():
        raise HandoffValidationError(f"ledger not found: {ledger_path}")
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise HandoffValidationError(f"ledger has no header row: {ledger_path}")
        missing = [c for c in REQUIRED_LEDGER_COLS if c not in reader.fieldnames]
        if missing:
            raise HandoffValidationError(f"ledger missing required columns: {missing}")
        return list(reader)


def build_index(
    ledger_path: Path,
    solutions_dir: Path,
    *,
    path_maps: Sequence[tuple[str, str]] | None = None,
    require_v2: bool = False,
) -> dict[str, Any]:
    """Verify candidate files under solutions_dir (or mapped paths) against passing ledger rows."""
    rows = load_ledger(ledger_path)
    errors: list[str] = []
    passing: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    judge_shas: set[str] = set()
    judge_versions: set[str] = set()
    timing_state_counts: dict[str, int] = {k: 0 for k in VALID_TIMING_STATES}

    for idx, row in enumerate(rows, start=2):
        sub_id = row["submission_id"].strip()
        if not sub_id:
            errors.append(f"ledger row {idx}: empty submission_id")
            continue
        if sub_id in seen_ids:
            errors.append(f"ledger row {idx}: duplicate submission_id {sub_id!r}")
            continue
        seen_ids.add(sub_id)
        status_norm = row["status"].strip().lower()
        explicit_ts = (row.get("timing_state") or "").strip().lower()
        if explicit_ts and explicit_ts not in VALID_TIMING_STATES:
            errors.append(f"submission {sub_id}: invalid timing_state {explicit_ts!r}")
            continue
        timing_state = _infer_timing_state(row)
        # Enforce status <-> timing_state consistency so malformed/forged rows never slip through.
        if status_norm == "pass" and timing_state not in ("timed_pass", "untimed_pass"):
            errors.append(
                f"submission {sub_id}: status='pass' contradicts timing_state={timing_state!r}"
            )
            continue
        if status_norm == "fail" and timing_state != "failed":
            errors.append(
                f"submission {sub_id}: status='fail' contradicts timing_state={timing_state!r}"
            )
            continue
        if status_norm == "skipped" and timing_state != "skipped":
            errors.append(
                f"submission {sub_id}: status='skipped' contradicts timing_state={timing_state!r}"
            )
            continue
        timing_state_counts[timing_state] = timing_state_counts.get(timing_state, 0) + 1
        if status_norm != "pass":
            continue

        j_ver = (row.get("judge_version") or "v1").strip().lower() or "v1"
        judge_versions.add(j_ver)
        if require_v2 and j_ver != "v2":
            errors.append(f"submission {sub_id}: judge_version={j_ver!r} does not qualify as v2")
            continue

        if require_v2:
            sel_cols_ok = True
            for sel_col in ("strict_non_tied_subs", "mask_violations", "selector_parity_mismatches"):
                raw_col = (row.get(sel_col) or "").strip()
                if raw_col != "0":
                    errors.append(
                        f"submission {sub_id}: v2 passing ledger row requires {sel_col}=0 (got {raw_col!r})"
                    )
                    sel_cols_ok = False
                    break
            if not sel_cols_ok:
                continue

        j_sha = row["judge_sha256"].strip()
        if not _is_sha256(j_sha):
            errors.append(f"submission {sub_id}: invalid judge_sha256 {j_sha!r}")
            continue
        judge_shas.add(j_sha)

        rel = row["candidate_file"].strip()
        expected_hash = row["candidate_sha256"].strip()
        if not _is_sha256(expected_hash):
            errors.append(f"submission {sub_id}: invalid candidate_sha256 {expected_hash!r}")
            continue
        cand_path = _resolve_mapped_path(
            rel,
            fallback_root=solutions_dir,
            secondary_root=Path("."),
            path_maps=path_maps,
        )

        if not cand_path.exists():
            errors.append(f"submission {sub_id}: candidate file not found ({cand_path})")
            continue
        actual_hash = sha256_file(cand_path)
        if actual_hash != expected_hash:
            errors.append(
                f"submission {sub_id}: sha256 mismatch for {cand_path} "
                f"(ledger={expected_hash[:12]} actual={actual_hash[:12]})"
            )
            continue

        sp_raw = (row.get("speedup_geomean") or "").strip()
        speedup: float | None = None
        if sp_raw:
            try:
                speedup = float(sp_raw)
                if not math.isfinite(speedup):
                    raise ValueError("non-finite")
            except ValueError:
                errors.append(f"submission {sub_id}: invalid speedup_geomean {sp_raw!r}")
                continue
        elif timing_state == "timed_pass":
            errors.append(f"submission {sub_id}: timed_pass missing speedup_geomean")
            continue

        if require_v2 and timing_state == "timed_pass" and "speedup_active_geomean" in row:
            sp_act_raw = (row.get("speedup_active_geomean") or "").strip()
            try:
                sp_act = float(sp_act_raw)
                if not math.isfinite(sp_act):
                    raise ValueError("non-finite")
            except ValueError:
                errors.append(f"submission {sub_id}: v2 timed_pass has invalid speedup_active_geomean {sp_act_raw!r}")
                continue

        passing.append(
            {
                "submission_id": sub_id,
                "judge_version": j_ver,
                "timing_state": timing_state,
                "recorded_candidate_file": rel,
                "candidate_file": str(cand_path),
                "candidate_sha256": actual_hash,
                "judge_sha256": j_sha,
                "speedup_geomean": speedup,
                "th_max": int(row["th_max"]) if row.get("th_max", "").strip().isdigit() else None,
            }
        )

    if len(judge_shas) > 1:
        errors.append(f"ledger mixes multiple judge_sha256 values across passing rows: {sorted(judge_shas)}")
    if len(judge_versions) > 1:
        errors.append(f"ledger mixes multiple judge_version values: {sorted(judge_versions)}")

    return {
        "schema_version": "bellows.index.v2" if require_v2 else "bellows.index.v1",
        "ledger_path": str(ledger_path),
        "ledger_sha256": sha256_file(ledger_path),
        "path_maps": [f"{a}={b}" for a, b in (path_maps or ())],
        "total_rows": len(rows),
        "timing_state_counts": timing_state_counts,
        "passing_candidates": passing,
        "errors": errors,
        "valid": len(errors) == 0,
    }


def _validate_bound_file_digest(
    raw_path: str,
    expected_sha: Any,
    ctx: str,
    errs: list[str],
    *,
    base_root: Path | None = None,
    path_maps: Sequence[tuple[str, str]] | None = None,
) -> Path | None:
    if not _is_sha256(expected_sha):
        errs.append(f"{ctx}_sha256: must be a 64-hex lowercase SHA-256")
        return None
    p = _resolve_mapped_path(raw_path, fallback_root=base_root, path_maps=path_maps)
    if not p.exists():
        errs.append(f"{ctx}: file not found on disk ({p})")
        return None
    actual = sha256_file(p)
    if actual != expected_sha:
        errs.append(f"{ctx}: on-disk SHA-256 mismatch for {p} (expected={expected_sha[:12]} actual={actual[:12]})")
        return None
    return p


def _validate_v2_selection_report_binding(
    sel_obj: dict[str, Any],
    *,
    expected_solution_sha: Any,
    expected_judge_sha: Any,
    expected_baseline_sha: Any,
    expected_device_rid: Any,
    ctx: str,
    errs: list[str],
    base_root: Path | None,
    path_maps: Sequence[tuple[str, str]] | None,
    require_timed_pass: bool = False,
) -> bool:
    """Strictly verify a bound Judge v2 selection report against candidate/judge/baseline/device digests."""
    rp_raw = _req_str(sel_obj, "report_path", ctx, errs)
    if not rp_raw:
        return False
    rp = _validate_bound_file_digest(
        rp_raw,
        sel_obj.get("report_sha256"),
        f"{ctx}.report_path",
        errs,
        base_root=base_root,
        path_maps=path_maps,
    )
    if rp is None:
        return False
    try:
        rdoc = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errs.append(f"{ctx}.report_path: unreadable or truncated JSON ({exc})")
        return False

    before = len(errs)
    if rdoc.get("schema_version") != "bellows.judge_verdict.v2" or rdoc.get("judge_version") != "v2":
        errs.append(
            f"{ctx}: bound report schema/version ({rdoc.get('schema_version')!r}/{rdoc.get('judge_version')!r}) "
            "must be bellows.judge_verdict.v2 / v2"
        )
    if rdoc.get("status") != "pass":
        errs.append(f"{ctx}: bound report status={rdoc.get('status')!r} != 'pass'")
    if expected_solution_sha and rdoc.get("candidate_sha256") != expected_solution_sha:
        errs.append(f"{ctx}: bound report candidate_sha256 does not match solution_sha256")
    if expected_judge_sha and rdoc.get("judge_sha256") != expected_judge_sha:
        errs.append(f"{ctx}: bound report judge_sha256 does not match judge_sha256")
    if expected_baseline_sha and rdoc.get("baseline_sha256") != expected_baseline_sha:
        errs.append(f"{ctx}: bound report baseline_sha256 does not match baseline_sha256")
    if expected_device_rid and rdoc.get("device_registry_id") != expected_device_rid:
        errs.append(f"{ctx}: bound report device_registry_id does not match device_registry_id")

    worst_nmse = rdoc.get("worst_nmse")
    if (
        isinstance(worst_nmse, bool)
        or not isinstance(worst_nmse, (int, float))
        or not math.isfinite(float(worst_nmse))
        or float(worst_nmse) > 1e-6
    ):
        errs.append(f"{ctx}: bound report worst_nmse={worst_nmse!r} exceeds 1e-6 or missing")

    stages = rdoc.get("stages")
    if not isinstance(stages, dict):
        errs.append(f"{ctx}: bound report missing stages object (truncated evidence)")
    else:
        for req_stage in (
            "stage1_static_pso",
            "stage2_smoke_debug",
            "stage3_stress",
            "stage4_selection_fixtures",
            "stage5_holdout_perturbed",
        ):
            st_obj = stages.get(req_stage)
            if not isinstance(st_obj, dict) or st_obj.get("passed") is not True:
                errs.append(f"{ctx}: bound report missing passing {req_stage}")
        priv_s = rdoc.get("private_summary")
        if isinstance(priv_s, dict) and priv_s.get("configured") is True:
            st_priv = stages.get("stage5_private_fixtures")
            if priv_s.get("passed") is not True or not isinstance(st_priv, dict) or st_priv.get("passed") is not True:
                errs.append(f"{ctx}: bound report configured stage5_private_fixtures did not pass")
        if require_timed_pass:
            if rdoc.get("timing_state") != "timed_pass":
                errs.append(f"{ctx}: bound report timing_state={rdoc.get('timing_state')!r} != 'timed_pass'")
            st6 = stages.get("stage6_bench_aba")
            if not isinstance(st6, dict) or st6.get("passed") is not True:
                errs.append(f"{ctx}: bound report missing passing stage6_bench_aba for timed_pass")

    ssum = rdoc.get("selection_summary")
    if not isinstance(ssum, dict):
        errs.append(f"{ctx}: bound report missing selection_summary")
    else:
        if not _is_zero_int(ssum.get("strict_non_tied_substitutions")):
            errs.append(
                f"{ctx}: bound report strict_non_tied_substitutions={ssum.get('strict_non_tied_substitutions')!r} != 0"
            )
        if not _is_zero_int(ssum.get("mask_violations")):
            errs.append(f"{ctx}: bound report mask_violations={ssum.get('mask_violations')!r} != 0")
        if not _is_zero_int(ssum.get("selector_parity_mismatches")):
            errs.append(
                f"{ctx}: bound report selector_parity_mismatches={ssum.get('selector_parity_mismatches')!r} != 0"
            )
    return len(errs) == before


def _validate_v2_verdict_binding(
    cand: dict[str, Any],
    row: dict[str, str] | None,
    ctx: str,
    errs: list[str],
    *,
    base_root: Path | None,
    path_maps: Sequence[tuple[str, str]] | None,
) -> None:
    verdict_raw = _req_str(cand, "verdict_file", ctx, errs)
    verdict_sha = cand.get("verdict_sha256")
    baseline_sha = cand.get("baseline_sha256")
    judge_sha = cand.get("judge_sha256")
    _req_str(cand, "workload_id", ctx, errs)
    dev_rid = _req_str(cand, "device_registry_id", ctx, errs)
    _req_str(cand, "run_id", ctx, errs)
    op_name = _req_str(cand, "operator", ctx, errs)

    if not _is_sha256(judge_sha):
        errs.append(f"{ctx}.judge_sha256: must be a 64-hex lowercase SHA-256")
    if not _is_sha256(baseline_sha):
        errs.append(f"{ctx}.baseline_sha256: must be a 64-hex lowercase SHA-256")

    timing_state = cand.get("timing_state")
    if timing_state not in VALID_TIMING_STATES:
        errs.append(f"{ctx}.timing_state: must be one of {VALID_TIMING_STATES}, got {timing_state!r}")
    elif timing_state != "timed_pass" and not cand.get("allow_untimed", False):
        errs.append(
            f"{ctx}.timing_state: {timing_state!r} is not eligible for promotion "
            "(require 'timed_pass' or explicit allow_untimed=true for non-competitive audit)"
        )

    if not verdict_raw:
        return
    vp = _validate_bound_file_digest(
        verdict_raw, verdict_sha, f"{ctx}.verdict_file", errs, base_root=base_root, path_maps=path_maps
    )
    if vp is None:
        return
    try:
        vdoc = json.loads(vp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errs.append(f"{ctx}.verdict_file: unreadable or truncated JSON ({exc})")
        return

    if vdoc.get("schema_version") != "bellows.judge_verdict.v2":
        errs.append(
            f"{ctx}.verdict_file: schema_version={vdoc.get('schema_version')!r} "
            "(v1 verdict cannot qualify as v2)"
        )
        return
    if vdoc.get("judge_version") != "v2":
        errs.append(f"{ctx}.verdict_file: judge_version={vdoc.get('judge_version')!r} != 'v2'")
    if vdoc.get("status") != "pass":
        errs.append(f"{ctx}.verdict_file: verdict status={vdoc.get('status')!r} != 'pass'")
    if vdoc.get("timing_state") != timing_state:
        errs.append(
            f"{ctx}.timing_state ({timing_state!r}) != verdict file timing_state ({vdoc.get('timing_state')!r})"
        )
    if vdoc.get("submission_id") != cand.get("submission_id"):
        errs.append(f"{ctx}.submission_id does not match verdict file submission_id")
    if vdoc.get("candidate_sha256") != cand.get("solution_sha256"):
        errs.append(f"{ctx}.solution_sha256 does not match verdict file candidate_sha256")
    if vdoc.get("judge_sha256") != judge_sha:
        errs.append(f"{ctx}.judge_sha256 does not match verdict file judge_sha256")
    if vdoc.get("baseline_sha256") != baseline_sha:
        errs.append(f"{ctx}.baseline_sha256 does not match verdict file baseline_sha256")
    if dev_rid and vdoc.get("device_registry_id") != dev_rid:
        errs.append(
            f"{ctx}.device_registry_id ({dev_rid!r}) != verdict file ({vdoc.get('device_registry_id')!r})"
        )
    if row is not None:
        row_jver = (row.get("judge_version") or "v1").strip().lower()
        if row_jver != "v2":
            errs.append(f"{ctx}: ledger row judge_version={row_jver!r} (v1 row cannot qualify as v2)")
        if row.get("judge_sha256", "").strip() != judge_sha:
            errs.append(f"{ctx}.judge_sha256 does not match ledger judge_sha256")
        row_ts = _infer_timing_state(row)
        if row_ts != timing_state:
            errs.append(f"{ctx}.timing_state ({timing_state!r}) != ledger timing_state ({row_ts!r})")

    if op_name == "lightning_indexer":
        worst_nmse = vdoc.get("worst_nmse")
        if isinstance(worst_nmse, bool) or not isinstance(worst_nmse, (int, float)) or not math.isfinite(float(worst_nmse)) or float(worst_nmse) > 1e-6:
            errs.append(f"{ctx}.verdict_file: worst_nmse={worst_nmse!r} exceeds 1e-6 or missing")
        stages = vdoc.get("stages")
        if not isinstance(stages, dict):
            errs.append(f"{ctx}.verdict_file: missing stages object (truncated evidence)")
            return
        for req_stage in (
            "stage1_static_pso",
            "stage2_smoke_debug",
            "stage3_stress",
            "stage4_selection_fixtures",
            "stage5_holdout_perturbed",
        ):
            st_obj = stages.get(req_stage)
            if not isinstance(st_obj, dict) or st_obj.get("passed") is not True:
                errs.append(f"{ctx}.verdict_file: {req_stage} missing or did not pass (truncated/incomplete evidence)")
        priv_s = vdoc.get("private_summary")
        if isinstance(priv_s, dict) and priv_s.get("configured") is True:
            st_priv = stages.get("stage5_private_fixtures")
            if priv_s.get("passed") is not True or not isinstance(st_priv, dict) or st_priv.get("passed") is not True:
                errs.append(f"{ctx}.verdict_file: configured stage5_private_fixtures did not pass")
        sel = vdoc.get("selection_summary")
        if not isinstance(sel, dict):
            errs.append(f"{ctx}.verdict_file: missing selection_summary")
        else:
            if not _is_zero_int(sel.get("strict_non_tied_substitutions")):
                errs.append(
                    f"{ctx}.verdict_file: strict_non_tied_substitutions={sel.get('strict_non_tied_substitutions')!r} != 0"
                )
            if not _is_zero_int(sel.get("mask_violations")):
                errs.append(f"{ctx}.verdict_file: mask_violations={sel.get('mask_violations')!r} != 0")
            if not _is_zero_int(sel.get("selector_parity_mismatches")):
                errs.append(
                    f"{ctx}.verdict_file: selector_parity_mismatches={sel.get('selector_parity_mismatches')!r} != 0"
                )
        if timing_state == "timed_pass":
            st6 = stages.get("stage6_bench_aba")
            if not isinstance(st6, dict) or st6.get("passed") is not True:
                errs.append(f"{ctx}.verdict_file: timed_pass requires stage6_bench_aba.passed == true")
            if not cand.get("allow_neutral", False) and "speedup_active_geomean" in vdoc:
                sp_act = vdoc.get("speedup_active_geomean")
                if (
                    isinstance(sp_act, bool)
                    or not isinstance(sp_act, (int, float))
                    or not math.isfinite(float(sp_act))
                    or float(sp_act) < 1.0
                ):
                    errs.append(
                        f"{ctx}.verdict_file: speedup_active_geomean={sp_act!r} < 1.0 "
                        "(synthetic causal_half cannot override active-suffix regression)"
                    )


def validate_intake(
    intake_path: Path,
    ledger_path: Path,
    solutions_root: Path | None = None,
    *,
    path_maps: Sequence[tuple[str, str]] | None = None,
    require_v2: bool = False,
) -> list[str]:
    errs: list[str] = []
    doc = json.loads(intake_path.read_text(encoding="utf-8"))
    rows = load_ledger(ledger_path)
    rows_by_id: dict[str, dict[str, str]] = {}
    for idx, r in enumerate(rows, start=2):
        sid = r["submission_id"].strip()
        if sid in rows_by_id:
            errs.append(f"ledger row {idx}: duplicate submission_id {sid!r}")
        elif sid:
            rows_by_id[sid] = r

    schema_ver = doc.get("schema_version")
    if schema_ver not in ("bellows.intake.v1", "bellows.intake.v2"):
        errs.append(f"intake.schema_version: expected 'bellows.intake.v1' or 'bellows.intake.v2', got {schema_ver!r}")
    is_v2 = schema_ver == "bellows.intake.v2"
    if require_v2 and not is_v2:
        errs.append(f"intake.schema_version: {schema_ver!r} cannot qualify when v2 is required")

    engine = doc.get("target_engine")
    if engine not in VALID_ENGINES:
        errs.append(f"intake.target_engine: must be one of {VALID_ENGINES}, got {engine!r}")

    actual_ledger_sha = sha256_file(ledger_path)
    if doc.get("ledger_sha256") != actual_ledger_sha:
        errs.append(
            f"intake.ledger_sha256 mismatch: artifact={doc.get('ledger_sha256')} "
            f"actual={actual_ledger_sha}"
        )

    candidates = doc.get("candidates")
    excluded = doc.get("excluded", [])
    if not isinstance(candidates, list):
        errs.append("intake.candidates: must be a list")
        candidates = []
    if not isinstance(excluded, list):
        errs.append("intake.excluded: must be a list")
        excluded = []

    cand_ids: set[str] = set()
    for i, c in enumerate(candidates):
        ctx = f"intake.candidates[{i}]"
        if not isinstance(c, dict):
            errs.append(f"{ctx}: must be an object")
            continue
        cid = _req_str(c, "id", ctx, errs)
        if cid in cand_ids:
            errs.append(f"{ctx}.id: duplicate candidate id {cid!r}")
        cand_ids.add(cid)

        sub_id = _req_str(c, "submission_id", ctx, errs)
        row = rows_by_id.get(sub_id)
        if row is None:
            errs.append(f"{ctx}.submission_id: {sub_id!r} not found in ledger")
        else:
            if row["status"].strip().lower() != "pass":
                errs.append(f"{ctx}.submission_id: ledger status for {sub_id!r} is {row['status']!r}, not 'pass'")
            if not _is_sha256(row["judge_sha256"].strip()):
                errs.append(f"{ctx}.submission_id: invalid ledger judge_sha256 for {sub_id!r}")
            if c.get("solution_sha256") != row["candidate_sha256"].strip():
                errs.append(f"{ctx}.solution_sha256 does not match ledger candidate_sha256")
            if not c.get("allow_neutral", False) and not (is_v2 and c.get("allow_untimed", False)):
                sp_col = (
                    "speedup_active_geomean"
                    if is_v2 and (row.get("speedup_active_geomean") or "").strip()
                    else "speedup_geomean"
                )
                try:
                    sp_val = float(row[sp_col])
                    if not math.isfinite(sp_val) or sp_val < 1.0:
                        errs.append(
                            f"{ctx}: ledger {sp_col}={row[sp_col]} < 1.0 "
                            "(set allow_neutral=true if intentional)"
                        )
                except ValueError:
                    errs.append(f"{ctx}: invalid ledger {sp_col}")

        if not _is_sha256(c.get("solution_sha256")):
            errs.append(f"{ctx}.solution_sha256: must be a 64-hex lowercase SHA-256")

        sol_file = _req_str(c, "solution_file", ctx, errs)
        if sol_file:
            p = _resolve_mapped_path(
                sol_file,
                fallback_root=solutions_root,
                secondary_root=ledger_path.parent,
                path_maps=path_maps,
            )
            if not p.exists():
                errs.append(f"{ctx}.solution_file: file not found on disk ({p})")
            else:
                actual_sol_sha = sha256_file(p)
                if actual_sol_sha != c.get("solution_sha256"):
                    errs.append(f"{ctx}.solution_file: on-disk SHA-256 mismatch for {p}")

        toggle = _req_str(c, "toggle_env", ctx, errs)
        if engine == "bellows-llama" and toggle and not toggle.startswith("TOSH_"):
            errs.append(f"{ctx}.toggle_env: bellows-llama toggle must start with 'TOSH_' (got {toggle!r})")
        if engine == "bellows-train" and toggle and not (
            toggle.startswith("BELLOWS_") or toggle.startswith("--")
        ):
            errs.append(f"{ctx}.toggle_env: bellows-train toggle must start with 'BELLOWS_' or '--'")

        contract = c.get("contract")
        if not isinstance(contract, dict):
            errs.append(f"{ctx}.contract: must be an object")
        else:
            _req_str(contract, "precision_class", f"{ctx}.contract", errs)
            if _req_bool(contract, "wave64_verified", f"{ctx}.contract", errs) is not True:
                errs.append(f"{ctx}.contract.wave64_verified: must be true")
            th_max = _req_num(contract, "th_max", f"{ctx}.contract", errs)
            if th_max is not None and th_max < 256:
                errs.append(f"{ctx}.contract.th_max: {th_max} < 256 (VGPR spill cliff)")
            _req_str(contract, "alignment_guards", f"{ctx}.contract", errs)
            _req_str(contract, "fallback_rule", f"{ctx}.contract", errs)

        if is_v2:
            _validate_v2_verdict_binding(
                c,
                row,
                ctx,
                errs,
                base_root=intake_path.parent,
                path_maps=path_maps,
            )

    excl_ids: set[str] = set()
    for i, e in enumerate(excluded):
        ctx = f"intake.excluded[{i}]"
        if not isinstance(e, dict):
            errs.append(f"{ctx}: must be an object")
            continue
        eid = _req_str(e, "id", ctx, errs)
        _req_str(e, "reason", ctx, errs)
        if eid in cand_ids:
            errs.append(f"{ctx}.id: {eid!r} appears in both candidates and excluded")
        if eid in excl_ids:
            errs.append(f"{ctx}.id: duplicate excluded id {eid!r}")
        excl_ids.add(eid)

    return errs


def validate_pilot(
    pilot_path: Path,
    intake_path: Path,
    *,
    path_maps: Sequence[tuple[str, str]] | None = None,
    require_v2: bool = False,
) -> list[str]:
    errs: list[str] = []
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    intake = json.loads(intake_path.read_text(encoding="utf-8"))

    schema_ver = pilot.get("schema_version")
    if schema_ver not in ("bellows.pilot.v1", "bellows.pilot.v2"):
        errs.append(f"pilot.schema_version: expected 'bellows.pilot.v1' or 'bellows.pilot.v2', got {schema_ver!r}")
    is_v2 = schema_ver == "bellows.pilot.v2"
    if require_v2 and not is_v2:
        errs.append(f"pilot.schema_version: {schema_ver!r} cannot qualify when v2 is required")
    if is_v2 and intake.get("schema_version") != "bellows.intake.v2":
        errs.append(
            f"pilot v2 requires intake schema 'bellows.intake.v2', got {intake.get('schema_version')!r}"
        )

    actual_intake_sha = sha256_file(intake_path)
    if pilot.get("intake_sha256") != actual_intake_sha:
        errs.append("pilot.intake_sha256 does not match INTAKE.json on disk")
    if is_v2:
        if pilot.get("target_engine") != intake.get("target_engine"):
            errs.append(
                f"pilot.target_engine ({pilot.get('target_engine')!r}) must be present and equal "
                f"intake.target_engine ({intake.get('target_engine')!r}) in pilot v2"
            )
    elif "target_engine" in pilot and pilot.get("target_engine") != intake.get("target_engine"):
        errs.append(
            f"pilot.target_engine ({pilot.get('target_engine')!r}) != "
            f"intake.target_engine ({intake.get('target_engine')!r})"
        )

    intake_cands = {c["id"]: c for c in intake.get("candidates", []) if isinstance(c, dict) and "id" in c}
    ready = pilot.get("ready")
    excluded = pilot.get("excluded", [])
    if not isinstance(ready, list):
        errs.append("pilot.ready: must be a list")
        ready = []
    if not isinstance(excluded, list):
        errs.append("pilot.excluded: must be a list")
        excluded = []

    ready_ids: set[str] = set()
    for i, r in enumerate(ready):
        ctx = f"pilot.ready[{i}]"
        if not isinstance(r, dict):
            errs.append(f"{ctx}: must be an object")
            continue
        cid = _req_str(r, "id", ctx, errs)
        if cid in ready_ids:
            errs.append(f"{ctx}.id: duplicate id {cid!r}")
        ready_ids.add(cid)

        in_cand = intake_cands.get(cid)
        if in_cand is not None:
            expected_toggle = in_cand.get("toggle_env")
            if r.get("toggle_env") != expected_toggle:
                errs.append(f"{ctx}.toggle_env: {r.get('toggle_env')!r} != intake {expected_toggle!r}")

        if _req_bool(r, "toggle_off_verified", ctx, errs) is not True:
            errs.append(f"{ctx}.toggle_off_verified: must be true")
        if _req_bool(r, "mtl_debug_layer_clean", ctx, errs) is not True:
            errs.append(f"{ctx}.mtl_debug_layer_clean: must be true (zero MTL_DEBUG_LAYER warnings)")

        hits = _req_num(r, "dispatch_hits", ctx, errs)
        if hits is not None and hits <= 0:
            errs.append(f"{ctx}.dispatch_hits: must be > 0 (hits > 0 proof required)")

        fb = _req_num(r, "unexpected_fallbacks", ctx, errs)
        if fb is not None and fb != 0:
            errs.append(f"{ctx}.unexpected_fallbacks: expected 0, got {fb}")

        pso = r.get("th_max_audit")
        if not isinstance(pso, dict):
            errs.append(f"{ctx}.th_max_audit: must be an object")
        else:
            if _req_bool(pso, "passed", f"{ctx}.th_max_audit", errs) is not True:
                errs.append(f"{ctx}.th_max_audit.passed: must be true")
            if _req_num(pso, "th_width", f"{ctx}.th_max_audit", errs) != 64:
                errs.append(f"{ctx}.th_max_audit.th_width: must equal 64 (gfx906 wave64)")
            th_max = _req_num(pso, "th_max", f"{ctx}.th_max_audit", errs)
            if th_max is not None and th_max < 256:
                errs.append(f"{ctx}.th_max_audit.th_max: {th_max} < 256")

        mut = r.get("mutation_check")
        if not isinstance(mut, dict):
            errs.append(f"{ctx}.mutation_check: must be an object")
        else:
            if _req_bool(mut, "passed", f"{ctx}.mutation_check", errs) is not True:
                errs.append(f"{ctx}.mutation_check.passed: must be true")
            _req_str(mut, "mutant_description", f"{ctx}.mutation_check", errs)
            _req_str(mut, "failing_test", f"{ctx}.mutation_check", errs)

        tests = r.get("tests")
        if not isinstance(tests, list) or not tests:
            errs.append(f"{ctx}.tests: must be a non-empty list of test runs")
        else:
            for j, t in enumerate(tests):
                tctx = f"{ctx}.tests[{j}]"
                if not isinstance(t, dict):
                    errs.append(f"{tctx}: must be an object")
                    continue
                _req_str(t, "name", tctx, errs)
                passed = _req_num(t, "passed", tctx, errs)
                failed = _req_num(t, "failed", tctx, errs)
                if passed is not None and passed <= 0:
                    errs.append(f"{tctx}.passed: must be > 0")
                if failed is not None and failed != 0:
                    errs.append(f"{tctx}.failed: must be 0")

        if is_v2 and in_cand is not None:
            # Bind candidate, judge, baseline, device, workload, run_id, and selection report in pilot v2
            for field in ("run_id", "solution_sha256", "judge_sha256", "baseline_sha256", "workload_id", "device_registry_id"):
                if r.get(field) != in_cand.get(field):
                    errs.append(f"{ctx}.{field}: {r.get(field)!r} != intake {in_cand.get(field)!r}")
            if in_cand.get("operator") == "lightning_indexer":
                sel = r.get("indexer_selection_check")
                if not isinstance(sel, dict):
                    errs.append(f"{ctx}.indexer_selection_check: required for lightning_indexer in pilot v2")
                else:
                    if _req_bool(sel, "passed", f"{ctx}.indexer_selection_check", errs) is not True:
                        errs.append(f"{ctx}.indexer_selection_check.passed: must be true")
                    if _req_num(sel, "top_k", f"{ctx}.indexer_selection_check", errs) != 2048:
                        errs.append(f"{ctx}.indexer_selection_check.top_k: must equal 2048")
                    if _req_num(sel, "non_tied_substitutions", f"{ctx}.indexer_selection_check", errs) != 0:
                        errs.append(f"{ctx}.indexer_selection_check.non_tied_substitutions: must equal 0")
                    if _req_num(sel, "mask_violations", f"{ctx}.indexer_selection_check", errs) != 0:
                        errs.append(f"{ctx}.indexer_selection_check.mask_violations: must equal 0")
                    _validate_v2_selection_report_binding(
                        sel,
                        expected_solution_sha=in_cand.get("solution_sha256"),
                        expected_judge_sha=in_cand.get("judge_sha256"),
                        expected_baseline_sha=in_cand.get("baseline_sha256"),
                        expected_device_rid=in_cand.get("device_registry_id"),
                        ctx=f"{ctx}.indexer_selection_check",
                        errs=errs,
                        base_root=pilot_path.parent,
                        path_maps=path_maps,
                        require_timed_pass=(in_cand.get("timing_state") == "timed_pass"),
                    )

    excl_ids: set[str] = set()
    for i, e in enumerate(excluded):
        ctx = f"pilot.excluded[{i}]"
        if not isinstance(e, dict):
            errs.append(f"{ctx}: must be an object")
            continue
        eid = _req_str(e, "id", ctx, errs)
        _req_str(e, "reason", ctx, errs)
        if eid in ready_ids:
            errs.append(f"{ctx}.id: {eid!r} in both ready and excluded")
        if eid in excl_ids:
            errs.append(f"{ctx}.id: duplicate excluded id {eid!r}")
        excl_ids.add(eid)

    accounted = ready_ids | excl_ids
    missing = sorted(set(intake_cands.keys()) - accounted)
    extra = sorted(accounted - set(intake_cands.keys()))
    if missing:
        errs.append(f"pilot partition incomplete: missing intake candidates {missing}")
    if extra:
        errs.append(f"pilot contains candidates not in intake: {extra}")

    return errs


def validate_compare(
    compare_path: Path,
    pilot_path: Path,
    *,
    path_maps: Sequence[tuple[str, str]] | None = None,
    require_v2: bool = False,
) -> list[str]:
    errs: list[str] = []
    comp = json.loads(compare_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))

    schema_ver = comp.get("schema_version")
    if schema_ver not in ("bellows.compare.v1", "bellows.compare.v2"):
        errs.append(
            f"compare.schema_version: expected 'bellows.compare.v1' or 'bellows.compare.v2', got {schema_ver!r}"
        )
    is_v2 = schema_ver == "bellows.compare.v2"
    if require_v2 and not is_v2:
        errs.append(f"compare.schema_version: {schema_ver!r} cannot qualify when v2 is required")
    if is_v2 and pilot.get("schema_version") != "bellows.pilot.v2":
        errs.append(
            f"compare v2 requires pilot schema 'bellows.pilot.v2', got {pilot.get('schema_version')!r}"
        )

    actual_pilot_sha = sha256_file(pilot_path)
    if comp.get("pilot_sha256") != actual_pilot_sha:
        errs.append("compare.pilot_sha256 does not match PILOT.json on disk")

    engine = comp.get("target_engine")
    if engine not in VALID_ENGINES:
        errs.append(f"compare.target_engine: must be one of {VALID_ENGINES}, got {engine!r}")
    if is_v2:
        if pilot.get("target_engine") != engine:
            errs.append(
                f"compare.target_engine ({engine!r}) != pilot.target_engine ({pilot.get('target_engine')!r})"
            )
    elif "target_engine" in pilot and pilot.get("target_engine") != engine:
        errs.append(
            f"compare.target_engine ({engine!r}) != pilot.target_engine ({pilot.get('target_engine')!r})"
        )

    ready_by_id = {r["id"]: r for r in pilot.get("ready", []) if isinstance(r, dict) and "id" in r}
    ready_ids = set(ready_by_id.keys())
    results = comp.get("results")
    if not isinstance(results, list):
        errs.append("compare.results: must be a list")
        results = []

    seen_ids: set[str] = set()
    for i, r in enumerate(results):
        ctx = f"compare.results[{i}]"
        if not isinstance(r, dict):
            errs.append(f"{ctx}: must be an object")
            continue
        cid = _req_str(r, "id", ctx, errs)
        if cid in seen_ids:
            errs.append(f"{ctx}.id: duplicate id {cid!r}")
        seen_ids.add(cid)

        decision = r.get("decision")
        if decision not in ("accept", "reject", "defer"):
            errs.append(f"{ctx}.decision: must be 'accept', 'reject', or 'defer'")

        same_bin = _req_bool(r, "same_binary_toggle", ctx, errs)
        rounds = _req_num(r, "paired_rounds", ctx, errs)
        speedup = _req_num(r, "primary_speedup", ctx, errs)
        dec_reg = _req_num(r, "decode_regression_pct", ctx, errs)

        timing_state = r.get("timing_state")
        if is_v2:
            if timing_state not in VALID_TIMING_STATES:
                errs.append(f"{ctx}.timing_state: must be one of {VALID_TIMING_STATES}, got {timing_state!r}")
            elif decision == "accept" and timing_state != "timed_pass":
                errs.append(f"{ctx}: cannot accept with timing_state={timing_state!r} (must be 'timed_pass')")
            _req_str(r, "run_id", ctx, errs)
            p_cand = ready_by_id.get(cid)
            if p_cand is not None:
                for field in ("run_id", "solution_sha256", "judge_sha256", "baseline_sha256", "workload_id", "device_registry_id"):
                    if r.get(field) != p_cand.get(field):
                        errs.append(f"{ctx}.{field}: {r.get(field)!r} != pilot {p_cand.get(field)!r}")

        safety = r.get("safety")
        safety_ok = False
        if not isinstance(safety, dict):
            errs.append(f"{ctx}.safety: must be an object")
        else:
            pw = _req_num(safety, "max_power_w", f"{ctx}.safety", errs)
            tc = _req_num(safety, "max_temp_c", f"{ctx}.safety", errs)
            trips = _req_num(safety, "guard_trips", f"{ctx}.safety", errs)
            safety_ok = (
                pw is not None
                and MIN_RAIL_POWER_W < pw < MAX_RAIL_POWER_W
                and tc is not None
                and 0.0 < tc < MAX_TEMP_C
                and trips == 0
            )
            if decision == "accept" and not safety_ok:
                errs.append(
                    f"{ctx}: cannot accept with unsafe run (or unmeasured sensors: "
                    f"max_power_w={pw}, max_temp_c={tc}, guard_trips={trips})"
                )

        quality = r.get("quality")
        quality_ok = False
        if not isinstance(quality, dict):
            errs.append(f"{ctx}.quality: must be an object")
        elif engine == "bellows-llama":
            kl = quality.get("kl_check")
            if not isinstance(kl, dict):
                errs.append(f"{ctx}.quality.kl_check: required for bellows-llama")
            else:
                kl_pass = _req_bool(kl, "passed", f"{ctx}.quality.kl_check", errs)
                mean_kl = _req_num(kl, "mean_kl", f"{ctx}.quality.kl_check", errs)
                max_tv = _req_num(kl, "max_tv", f"{ctx}.quality.kl_check", errs)
                quality_ok = kl_pass is True and mean_kl is not None and max_tv is not None
                if is_v2:
                    # Truncated top-K KL/TV lower bounds cannot certify full-distribution equality;
                    # keep vocabulary KL explicitly labeled and separated from attention top-2048 selection.
                    if kl.get("truncated_lower_bound_only") is not True:
                        errs.append(
                            f"{ctx}.quality.kl_check.truncated_lower_bound_only: must be true in v2 "
                            "(truncated top-K KL/TV lower bounds cannot certify full-distribution equality)"
                        )
                        quality_ok = False
                has_rp = "report_path" in kl
                has_rs = "report_sha256" in kl
                if has_rp != has_rs or (is_v2 and not has_rp):
                    errs.append(
                        f"{ctx}.quality.kl_check: report_path and report_sha256 must be provided together"
                    )
                    quality_ok = False
                elif has_rp and has_rs:
                    rp = _resolve_mapped_path(str(kl["report_path"]), fallback_root=compare_path.parent, path_maps=path_maps)
                    if not rp.exists():
                        errs.append(f"{ctx}.quality.kl_check.report_path: file not found ({rp})")
                        quality_ok = False
                    elif sha256_file(rp) != kl["report_sha256"]:
                        errs.append(f"{ctx}.quality.kl_check.report_sha256 mismatch on {rp}")
                        quality_ok = False
                    else:
                        try:
                            rep_doc = json.loads(rp.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError) as exc:
                            errs.append(f"{ctx}.quality.kl_check.report_path: unreadable JSON ({exc})")
                            quality_ok = False
                        else:
                            if rep_doc.get("passed") is not kl_pass:
                                errs.append(
                                    f"{ctx}.quality.kl_check.passed ({kl_pass}) does not match "
                                    f"report file passed ({rep_doc.get('passed')})"
                                )
                                quality_ok = False
                            if (
                                mean_kl is not None
                                and not isinstance(rep_doc.get("mean_kl"), bool)
                                and isinstance(rep_doc.get("mean_kl"), (int, float))
                            ):
                                if abs(float(rep_doc["mean_kl"]) - mean_kl) > 1e-6:
                                    errs.append(
                                        f"{ctx}.quality.kl_check.mean_kl ({mean_kl}) != report ({rep_doc['mean_kl']})"
                                    )
                                    quality_ok = False
                            if (
                                max_tv is not None
                                and not isinstance(rep_doc.get("max_tv"), bool)
                                and isinstance(rep_doc.get("max_tv"), (int, float))
                            ):
                                rep_tv = float(rep_doc["max_tv"])
                                raw_tv_u = rep_doc.get("max_tv_union_lb", rep_tv)
                                rep_tv_u = (
                                    float(raw_tv_u)
                                    if (not isinstance(raw_tv_u, bool) and isinstance(raw_tv_u, (int, float)))
                                    else rep_tv
                                )
                                if abs(rep_tv - max_tv) > 1e-6 and abs(rep_tv_u - max_tv) > 1e-6:
                                    errs.append(
                                        f"{ctx}.quality.kl_check.max_tv ({max_tv}) != report ({rep_tv})"
                                    )
                                    quality_ok = False

            # Separate top-2048 attention selection evidence required in compare v2 for indexer candidates
            if is_v2 and "indexer_selection_check" in ready_by_id.get(cid, {}):
                isel = quality.get("indexer_selection_check")
                if not isinstance(isel, dict):
                    errs.append(f"{ctx}.quality.indexer_selection_check: required separately from kl_check in v2")
                    quality_ok = False
                else:
                    isel_pass = _req_bool(isel, "passed", f"{ctx}.quality.indexer_selection_check", errs)
                    nt = _req_num(isel, "non_tied_substitutions", f"{ctx}.quality.indexer_selection_check", errs)
                    mv = _req_num(isel, "mask_violations", f"{ctx}.quality.indexer_selection_check", errs)
                    if isel_pass is True and (nt != 0 or mv != 0):
                        errs.append(
                            f"{ctx}.quality.indexer_selection_check: passed=true contradicts "
                            f"non_tied_substitutions={nt}, mask_violations={mv}"
                        )
                    p_cand = ready_by_id.get(cid, {})
                    rp_ok = _validate_v2_selection_report_binding(
                        isel,
                        expected_solution_sha=p_cand.get("solution_sha256"),
                        expected_judge_sha=p_cand.get("judge_sha256"),
                        expected_baseline_sha=p_cand.get("baseline_sha256"),
                        expected_device_rid=p_cand.get("device_registry_id"),
                        ctx=f"{ctx}.quality.indexer_selection_check",
                        errs=errs,
                        base_root=compare_path.parent,
                        path_maps=path_maps,
                        require_timed_pass=(decision == "accept"),
                    )
                    if isel_pass is not True or nt != 0 or mv != 0 or not rp_ok:
                        quality_ok = False
        elif engine == "bellows-train":
            c14 = _req_bool(quality, "checks_1_to_4_passed", f"{ctx}.quality", errs)
            fd = _req_bool(quality, "fp64_fd_passed", f"{ctx}.quality", errs)
            quality_ok = (c14 is True) and (fd is True)

        if decision == "accept":
            if same_bin is not True:
                errs.append(f"{ctx}: cannot accept without same_binary_toggle == true")
            if rounds is None or rounds < 2:
                errs.append(f"{ctx}: cannot accept with paired_rounds < 2 (got {rounds})")
            if not quality_ok:
                errs.append(f"{ctx}: cannot accept when quality gate did not pass")
            if speedup is None or speedup < 1.0:
                errs.append(f"{ctx}: cannot accept with primary_speedup < 1.0 (got {speedup})")
            if dec_reg is not None and dec_reg > 1.0:
                errs.append(
                    f"{ctx}: cannot accept with decode_regression_pct={dec_reg} > 1.0%"
                )

    missing = sorted(ready_ids - seen_ids)
    extra = sorted(seen_ids - ready_ids)
    if missing:
        errs.append(f"compare missing PILOT ready candidates: {missing}")
    if extra:
        errs.append(f"compare contains candidates not ready in PILOT: {extra}")

    return errs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="handoff_check.py",
        description="Schema-checked index / intake / pilot / compare handoff verifier (v1 + v2).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Verify candidate solution hashes against ledger.csv.")
    p_idx.add_argument("--ledger", type=Path, required=True)
    p_idx.add_argument("--solutions", type=Path, required=True)
    p_idx.add_argument("--path-map", action="append", default=[], help="Explicit relocation map OLD_PREFIX=NEW_PREFIX.")
    p_idx.add_argument("--require-v2", action="store_true")
    p_idx.add_argument("--out", type=Path, default=None)

    p_in = sub.add_parser("intake", help="Validate INTAKE.json against ledger.csv and solution files.")
    p_in.add_argument("--intake", type=Path, required=True)
    p_in.add_argument("--ledger", type=Path, required=True)
    p_in.add_argument("--solutions-root", type=Path, default=None)
    p_in.add_argument("--path-map", action="append", default=[])
    p_in.add_argument("--require-v2", action="store_true")

    p_pi = sub.add_parser("pilot", help="Validate PILOT.json against INTAKE.json.")
    p_pi.add_argument("--pilot", type=Path, required=True)
    p_pi.add_argument("--intake", type=Path, required=True)
    p_pi.add_argument("--path-map", action="append", default=[])
    p_pi.add_argument("--require-v2", action="store_true")

    p_co = sub.add_parser("compare", help="Validate COMPARE.json against PILOT.json.")
    p_co.add_argument("--compare", type=Path, required=True)
    p_co.add_argument("--pilot", type=Path, required=True)
    p_co.add_argument("--path-map", action="append", default=[])
    p_co.add_argument("--require-v2", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        path_maps = parse_path_maps(getattr(args, "path_map", []))
        if args.cmd == "index":
            idx = build_index(
                args.ledger,
                args.solutions,
                path_maps=path_maps,
                require_v2=args.require_v2,
            )
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(idx, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                print(json.dumps(idx, indent=2, sort_keys=True))
            if not idx["valid"]:
                for e in idx["errors"]:
                    print(f"ERROR: {e}", file=sys.stderr)
                return 1
            return 0

        if args.cmd == "intake":
            errs = validate_intake(
                args.intake,
                args.ledger,
                solutions_root=args.solutions_root,
                path_maps=path_maps,
                require_v2=args.require_v2,
            )
        elif args.cmd == "pilot":
            errs = validate_pilot(
                args.pilot,
                args.intake,
                path_maps=path_maps,
                require_v2=args.require_v2,
            )
        elif args.cmd == "compare":
            errs = validate_compare(
                args.compare,
                args.pilot,
                path_maps=path_maps,
                require_v2=args.require_v2,
            )
        else:
            return 2
    except (HandoffValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"[handoff_check] ERROR: {exc}", file=sys.stderr)
        return 1

    if errs:
        print(f"[handoff_check] FAIL ({len(errs)} errors):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"[handoff_check] PASS ({args.cmd})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
