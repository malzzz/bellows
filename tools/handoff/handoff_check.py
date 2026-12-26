#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Modeled on NVlabs/kda (engine/workflows/kernel_to_engine/check.py)
# for bellows INTAKE -> PILOT -> COMPARE engine integration handoffs.
"""Schema-checked handoff verifier for kernel-to-engine promotion in bellows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


REQUIRED_LEDGER_COLS = (
    "submission_id",
    "candidate_file",
    "candidate_sha256",
    "judge_sha256",
    "status",
    "speedup_geomean",
)

VALID_ENGINES = ("bellows-llama", "bellows-train")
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


def build_index(ledger_path: Path, solutions_dir: Path) -> dict[str, Any]:
    """Verify candidate files under solutions_dir against passing rows in ledger.csv."""
    rows = load_ledger(ledger_path)
    errors: list[str] = []
    passing: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    judge_shas: set[str] = set()

    for idx, row in enumerate(rows, start=2):
        sub_id = row["submission_id"].strip()
        if not sub_id:
            errors.append(f"ledger row {idx}: empty submission_id")
            continue
        if sub_id in seen_ids:
            errors.append(f"ledger row {idx}: duplicate submission_id {sub_id!r}")
            continue
        seen_ids.add(sub_id)
        if row["status"].strip().lower() != "pass":
            continue

        j_sha = row["judge_sha256"].strip()
        if not _is_sha256(j_sha):
            errors.append(f"submission {sub_id}: invalid judge_sha256 {j_sha!r}")
            continue
        judge_shas.add(j_sha)

        rel = row["candidate_file"].strip()
        expected_hash = row["candidate_sha256"].strip()
        cand_path = Path(rel)
        if not cand_path.is_absolute():
            cand_path = solutions_dir / rel
            if not cand_path.exists():
                cand_path = Path(rel)

        if not cand_path.exists():
            errors.append(f"submission {sub_id}: candidate file not found ({rel})")
            continue
        actual_hash = sha256_file(cand_path)
        if actual_hash != expected_hash:
            errors.append(
                f"submission {sub_id}: sha256 mismatch for {cand_path} "
                f"(ledger={expected_hash[:12]} actual={actual_hash[:12]})"
            )
            continue

        try:
            speedup = float(row["speedup_geomean"])
        except ValueError:
            errors.append(f"submission {sub_id}: invalid speedup_geomean {row['speedup_geomean']!r}")
            continue

        passing.append(
            {
                "submission_id": sub_id,
                "candidate_file": str(cand_path),
                "candidate_sha256": actual_hash,
                "judge_sha256": j_sha,
                "speedup_geomean": speedup,
                "th_max": int(row["th_max"]) if row.get("th_max", "").strip().isdigit() else None,
            }
        )

    if len(judge_shas) > 1:
        errors.append(f"ledger mixes multiple judge_sha256 values across passing rows: {sorted(judge_shas)}")

    return {
        "schema_version": "bellows.index.v1",
        "ledger_path": str(ledger_path),
        "ledger_sha256": sha256_file(ledger_path),
        "total_rows": len(rows),
        "passing_candidates": passing,
        "errors": errors,
        "valid": len(errors) == 0,
    }


def validate_intake(
    intake_path: Path,
    ledger_path: Path,
    solutions_root: Path | None = None,
) -> list[str]:
    errs: list[str] = []
    doc = json.loads(intake_path.read_text(encoding="utf-8"))
    rows = load_ledger(ledger_path)
    rows_by_id = {r["submission_id"].strip(): r for r in rows}

    if doc.get("schema_version") != "bellows.intake.v1":
        errs.append(f"intake.schema_version: expected 'bellows.intake.v1', got {doc.get('schema_version')!r}")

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
            if not c.get("allow_neutral", False):
                try:
                    if float(row["speedup_geomean"]) < 1.0:
                        errs.append(
                            f"{ctx}: ledger speedup_geomean={row['speedup_geomean']} < 1.0 "
                            "(set allow_neutral=true if intentional)"
                        )
                except ValueError:
                    errs.append(f"{ctx}: invalid ledger speedup_geomean")

        if not _is_sha256(c.get("solution_sha256")):
            errs.append(f"{ctx}.solution_sha256: must be a 64-hex lowercase SHA-256")

        sol_file = _req_str(c, "solution_file", ctx, errs)
        if sol_file:
            p = Path(sol_file)
            if not p.is_absolute():
                if solutions_root is not None:
                    p = solutions_root / p
                elif (ledger_path.parent / p).exists():
                    p = ledger_path.parent / p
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


def validate_pilot(pilot_path: Path, intake_path: Path) -> list[str]:
    errs: list[str] = []
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    intake = json.loads(intake_path.read_text(encoding="utf-8"))

    if pilot.get("schema_version") != "bellows.pilot.v1":
        errs.append(f"pilot.schema_version: expected 'bellows.pilot.v1', got {pilot.get('schema_version')!r}")

    actual_intake_sha = sha256_file(intake_path)
    if pilot.get("intake_sha256") != actual_intake_sha:
        errs.append("pilot.intake_sha256 does not match INTAKE.json on disk")
    if "target_engine" in pilot and pilot.get("target_engine") != intake.get("target_engine"):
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

        if cid in intake_cands:
            expected_toggle = intake_cands[cid].get("toggle_env")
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


def validate_compare(compare_path: Path, pilot_path: Path) -> list[str]:
    errs: list[str] = []
    comp = json.loads(compare_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))

    if comp.get("schema_version") != "bellows.compare.v1":
        errs.append(
            f"compare.schema_version: expected 'bellows.compare.v1', got {comp.get('schema_version')!r}"
        )

    actual_pilot_sha = sha256_file(pilot_path)
    if comp.get("pilot_sha256") != actual_pilot_sha:
        errs.append("compare.pilot_sha256 does not match PILOT.json on disk")

    engine = comp.get("target_engine")
    if engine not in VALID_ENGINES:
        errs.append(f"compare.target_engine: must be one of {VALID_ENGINES}, got {engine!r}")
    if "target_engine" in pilot and pilot.get("target_engine") != engine:
        errs.append(
            f"compare.target_engine ({engine!r}) != pilot.target_engine ({pilot.get('target_engine')!r})"
        )

    ready_ids = {r["id"] for r in pilot.get("ready", []) if isinstance(r, dict) and "id" in r}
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
                has_rp = "report_path" in kl
                has_rs = "report_sha256" in kl
                if has_rp != has_rs:
                    errs.append(
                        f"{ctx}.quality.kl_check: report_path and report_sha256 must be provided together"
                    )
                    quality_ok = False
                elif has_rp and has_rs:
                    rp = Path(str(kl["report_path"]))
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
                            if mean_kl is not None and isinstance(rep_doc.get("mean_kl"), (int, float)):
                                if abs(float(rep_doc["mean_kl"]) - mean_kl) > 1e-6:
                                    errs.append(
                                        f"{ctx}.quality.kl_check.mean_kl ({mean_kl}) != report ({rep_doc['mean_kl']})"
                                    )
                                    quality_ok = False
                            if max_tv is not None and isinstance(rep_doc.get("max_tv"), (int, float)):
                                rep_tv = float(rep_doc["max_tv"])
                                rep_tv_u = float(rep_doc.get("max_tv_union_lb", rep_tv))
                                if abs(rep_tv - max_tv) > 1e-6 and abs(rep_tv_u - max_tv) > 1e-6:
                                    errs.append(
                                        f"{ctx}.quality.kl_check.max_tv ({max_tv}) != report ({rep_tv})"
                                    )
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
        description="Schema-checked index / intake / pilot / compare handoff verifier for bellows.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Verify candidate solution hashes against ledger.csv.")
    p_idx.add_argument("--ledger", type=Path, required=True)
    p_idx.add_argument("--solutions", type=Path, required=True)
    p_idx.add_argument("--out", type=Path, default=None)

    p_in = sub.add_parser("intake", help="Validate INTAKE.json against ledger.csv and solution files.")
    p_in.add_argument("--intake", type=Path, required=True)
    p_in.add_argument("--ledger", type=Path, required=True)
    p_in.add_argument("--solutions-root", type=Path, default=None)

    p_pi = sub.add_parser("pilot", help="Validate PILOT.json against INTAKE.json.")
    p_pi.add_argument("--pilot", type=Path, required=True)
    p_pi.add_argument("--intake", type=Path, required=True)

    p_co = sub.add_parser("compare", help="Validate COMPARE.json against PILOT.json.")
    p_co.add_argument("--compare", type=Path, required=True)
    p_co.add_argument("--pilot", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "index":
            idx = build_index(args.ledger, args.solutions)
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
            errs = validate_intake(args.intake, args.ledger, solutions_root=args.solutions_root)
        elif args.cmd == "pilot":
            errs = validate_pilot(args.pilot, args.intake)
        elif args.cmd == "compare":
            errs = validate_compare(args.compare, args.pilot)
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
