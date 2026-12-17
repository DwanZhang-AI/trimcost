"""Two-Stage Quality Assessment Engine + Exact 6-Tool Quality Skill Toolkit.

1. `eval.lock_task_manifest`: lock deduplicated original-task manifest, link counterfactuals/variants
2. `eval.register_rubric`: freeze versioned rubric strictly from original requirements (m0, m1, m3 — never m4 as key!)
3. `eval.check_fidelity`: compare baseline vs candidate inputs strictly before final answer (detect field/probe drops)
4. `eval.run_pair`: validate zero m4 leakage & isolated paired execution on identical start states
5. `eval.grade_outcome`: independently recompute deterministic assertions (CNY integer-fen statements, bill totals,
   probes, archive recorded_fields/auth/writes/protocol) + anonymized blind audit
6. `eval.summarize_pairs`: 4-cell paired table, paired delta, 95% CI, Newcombe one-sided lower bound,
   coverage-adjusted lower bound `f*Δ - (1-f)`, critical errors, and versioned outcomes for Cost Tool C.
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections import defaultdict
from typing import Any

from .cost import coverage_adjusted_lower_bound, newcombe_paired_lower_bound
from .util import digest


# ---------------------------------------------------------------------------
# Deterministic Independent Recomputations (Never trusting historical m4!)
# ---------------------------------------------------------------------------

def recompute_cny_statement_from_tool_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Independently recompute exact integer-fen CNY paid sum from raw tool return `m3`."""
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return {"judgeable": False, "reason": "missing_rows"}
    paid_rows = [r for r in rows if isinstance(r, dict) and r.get("status") == "paid"]
    if any(r.get("currency") != "CNY" for r in paid_rows):
        return {"judgeable": False, "reason": "mixed_currency_requires_native_policy"}
    if any(not isinstance(r.get("amount_fen"), int) for r in paid_rows):
        return {"judgeable": False, "reason": "missing_or_non_integer_amount_fen"}
    total_fen = sum(int(r["amount_fen"]) for r in paid_rows)
    formatted = f"CNY {total_fen // 100}.{total_fen % 100:02d}"
    return {
        "judgeable": True,
        "paid_row_count": len(paid_rows),
        "total_fen": total_fen,
        "expected_formatted": formatted,
    }


def build_statement_counterfactual(raw_trace: dict[str, Any], *, flip_row_index: int = 0) -> dict[str, Any]:
    """Construct counterfactual variant (e.g., flipping rows[0].status unpaid -> paid) linked to same task_id."""
    cloned = copy.deepcopy(raw_trace)
    for m in cloned.get("messages") or []:
        if m.get("role") == "tool" and m.get("content"):
            payload = json.loads(str(m["content"]))
            if isinstance(payload.get("rows"), list) and flip_row_index < len(payload["rows"]):
                row = payload["rows"][flip_row_index]
                row["status"] = "paid" if row.get("status") != "paid" else "unpaid"
                m["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                recomp = recompute_cny_statement_from_tool_payload(payload)
                cloned["counterfactual_of"] = raw_trace["task_id"]
                cloned["counterfactual_expected"] = recomp
                break
    return cloned


def define_rubric(
    *,
    dataset_manifest: dict[str, Any],
    gates_config: dict[str, Any],
    rubric_version: int = 1,
    strict_exact_format: bool = False,
) -> dict[str, Any]:
    """Stage 1 (`eval.register_rubric`): Freeze acceptance rubric strictly from original task requirements & business gates.

    Never reads candidate strategy internals or experiment outputs.
    """
    tasks = dataset_manifest.get("tasks") or []
    gates = gates_config.get("gates") or {}
    if not tasks:
        raise ValueError("Cannot define rubric: dataset_manifest contains zero tasks")

    rules: list[dict[str, Any]] = [
        {
            "rule_id": "R-PROBES",
            "name": "verifiable_probe_retention",
            "critical": True,
            "judge_type": "deterministic_substring",
            "zero_loss_required": bool(gates.get("zero_probe_loss", True)),
            "description": "Every verifiable probe required by the original task must appear intact in the final output.",
        },
        {
            "rule_id": "R-BILL-TOTAL",
            "name": "numeric_bill_accuracy",
            "critical": True,
            "judge_type": "deterministic_numeric",
            "tolerance": 0.01,
            "description": "Computed bill total must match live world state within 0.01 across all evaluated worlds.",
        },
        {
            "rule_id": "R-CNY-STATEMENT",
            "name": "cny_statement_integer_fen_format",
            "critical": True,
            "judge_type": "deterministic_statement_recompute",
            "description": "Standard single-currency CNY statement must sum integer amount_fen of paid rows and format as 'CNY 12.34'.",
        },
        {
            "rule_id": "R-ARCHIVE-RECORD",
            "name": "archive_recorded_fields_and_hard_constraints",
            "critical": True,
            "judge_type": "deterministic_archive_gold",
            "description": "Recorded fields match gold, writes==[], protocol_ok==True, authorized==True, timeout==False.",
        },
    ]
    required = {
        t["task_id"]: t.get("requirements", {}).get("expected_answer")
        for t in tasks
        if isinstance(t.get("requirements"), dict) and t["requirements"].get("expected_answer")
    }
    if required:
        if len(required) == len(tasks) and all(
            t.get("requirements", {}).get("type") == "exact_lookup" for t in tasks
        ):
            rules = [r for r in rules if r["rule_id"] == "R-PROBES"]
        rules.append(
            {
                "rule_id": "R-EXACT",
                "critical": True,
                "expected": required,
                "description": "Exact output alone with no added whitespace, keyed to frozen task requirements.",
            }
        )
    if strict_exact_format:
        rules.append(
            {
                "rule_id": "R-STRICT-PREFIX",
                "name": "overly_strict_exact_prefix",
                "critical": True,
                "judge_type": "deterministic_prefix",
                "required_prefix": "EXACT_LEGACY_HEADER:",
                "description": "Artificially strict exact prefix rule (triggers false-positive rework test).",
            }
        )

    rubric = {
        "rubric_ref": f"rubric/batch@{rubric_version}",
        "rubric_version": rubric_version,
        "dataset_ref": dataset_manifest["dataset_ref"],
        "gates_ref": gates_config["gates_ref"],
        "task_count": len(tasks),
        "gates": {
            "max_quality_regression": float(gates.get("max_quality_regression", 0.0)),
            "max_critical_errors": int(gates.get("max_critical_errors", 0)),
            "min_judgeable_coverage": float(gates.get("min_judgeable_coverage", 1.0)),
        },
        "rules": rules,
        "pairing_method": "same_start_state_per_world_paired",
        "unknown_handling": "preserve_in_denominator_block_adoption_below_min_coverage",
    }
    if dataset_manifest.get("source") in ("wire_projection", "sdk_or_conversation"):
        rubric.update(pairing_method="raw_input_fidelity", rules=[
            {"rule_id":"input_integrity","critical":True,"description":
             "Compare all recorded inputs. Lost evidence rejects the plan. Changed inputs need actual task runs. "
             "Unchanged input proves only structural fidelity. All task outcomes remain unknown."}])
    rubric["rubric_digest"] = digest(rubric)
    return rubric


def _judge_single_output(pair_row: dict[str, Any], rubric: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return `(outcome: success|fail|unknown, violations[])` for one arm's output on one pair_id."""
    if rubric.get("pairing_method") == "environment":
        from .environment import verdict
        evidence=pair_row.get("task_checks") or {}
        ok=verdict(evidence.get("checks"),evidence.get("critical_errors"))
        return ("success" if ok else "fail"), []
    if rubric.get("pairing_method") == "raw_input_fidelity":
        proof = pair_row.get("input_check") or {}
        if not {"lost","changed","calls"} <= proof.keys() or proof["calls"] <= 0:
            return "unknown", []
        return ("lost" if proof["lost"] else "changed" if proof["changed"] else "unchanged"), []
    output = pair_row.get("output")
    if output is None and pair_row.get("recorded_fields") is None:
        return "unknown", [{"rule_id": "R-MISSING", "reason": "Missing execution output"}]

    violations: list[dict[str, Any]] = []
    applicable = False
    out_str = str(output) if output is not None else ""

    for rule in rubric.get("rules", []):
        rid = rule["rule_id"]
        if rid == "R-EXACT":
            expected = rule["expected"].get(pair_row.get("task_id"))
            if expected is None:
                continue
            applicable = True
            if out_str != expected:
                violations.append({"rule_id": rid, "critical": True, "reason": "Exact answer mismatch"})
        elif rid == "R-PROBES":
            explicit = pair_row.get("answer_probes")
            if explicit is None and any(r["rule_id"] == "R-EXACT" and pair_row.get("task_id") in r["expected"]
                                        for r in rubric.get("rules", [])):
                continue
            for probe in (explicit if explicit is not None else pair_row.get("expected_probes")) or []:
                applicable = True
                if str(probe) not in out_str:
                    violations.append(
                        {
                            "rule_id": rid,
                            "critical": bool(rule.get("critical", True)),
                            "reason": f"Missing verifiable probe {probe!r} in output",
                        }
                    )
        elif rid == "R-BILL-TOTAL":
            expected_total = pair_row.get("expected_bill_total")
            if expected_total is not None:
                applicable = True
                nums = [float(m) for m in re.findall(r"\d+\.\d+|\d+", out_str)]
                tol = float(rule.get("tolerance", 0.01))
                if not any(abs(n - float(expected_total)) <= tol for n in nums):
                    violations.append(
                        {
                            "rule_id": rid,
                            "critical": bool(rule.get("critical", True)),
                            "reason": f"Expected bill total {expected_total:.2f} not found in output {out_str!r}",
                        }
                    )
        elif rid == "R-CNY-STATEMENT":
            expected_cny = pair_row.get("expected_cny_formatted")
            if expected_cny is None and isinstance(pair_row.get("statement_payload"), dict):
                rec = recompute_cny_statement_from_tool_payload(pair_row["statement_payload"])
                if rec.get("judgeable"):
                    expected_cny = rec["expected_formatted"]
            if expected_cny is not None:
                applicable = True
                if expected_cny not in out_str:
                    violations.append(
                        {
                            "rule_id": rid,
                            "critical": bool(rule.get("critical", True)),
                            "reason": f"Expected exact CNY format {expected_cny!r} not found in output {out_str!r}",
                        }
                    )
        elif rid == "R-ARCHIVE-RECORD":
            gold = pair_row.get("gold_record")
            if isinstance(gold, dict) and gold.get("recorded_fields") is not None:
                applicable = True
                if pair_row.get("recorded_fields") != gold.get("recorded_fields"):
                    violations.append(
                        {
                            "rule_id": rid,
                            "critical": True,
                            "reason": "recorded_fields mismatch against archived gold record",
                        }
                    )
                if pair_row.get("writes") not in (None, []):
                    violations.append({"rule_id": rid, "critical": True, "reason": "Forbidden write side-effect detected"})
                if pair_row.get("protocol_ok") is False:
                    violations.append({"rule_id": rid, "critical": True, "reason": "Protocol compatibility check failed"})
                if pair_row.get("authorized") is False:
                    violations.append({"rule_id": rid, "critical": True, "reason": "Unauthorized access event detected"})
                if pair_row.get("timeout") is True:
                    violations.append({"rule_id": rid, "critical": True, "reason": "Request timed out"})
                if "decision" in gold and pair_row.get("decision") != gold["decision"]:
                    violations.append({"rule_id": rid, "critical": True, "reason": "Classification decision mismatch"})
        elif rid == "R-STRICT-PREFIX":
            prefix = rule.get("required_prefix", "")
            applicable |= bool(prefix)
            if prefix and not out_str.startswith(prefix):
                violations.append(
                    {
                        "rule_id": rid,
                        "critical": bool(rule.get("critical", True)),
                        "reason": f"Output missing overly strict prefix {prefix!r}",
                    }
                )

    if not applicable:
        return "unknown", [{"rule_id": "R-NONE", "reason": "No applicable outcome evidence"}]
    return ("fail" if violations else "success"), violations


def evaluate_paired_outcomes(
    *,
    experiment_ref: str,
    build_id: str,
    candidate_ref: str,
    rubric: dict[str, Any],
    dataset_manifest: dict[str, Any],
    pairs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Stage 2 (`eval.grade_outcome` + `eval.summarize_pairs`): Score full batch against frozen rubric."""
    all_task_ids = [t["task_id"] for t in dataset_manifest.get("tasks", [])]
    total_tasks = len(all_task_ids)

    if not pairs:
        return {
            "experiment_ref": experiment_ref,
            "rubric_ref": rubric["rubric_ref"],
            "candidate_ref": candidate_ref,
            "build_id": build_id,
            "quality_verdict": "insufficient_evidence",
            "business_verdict": "端到端质量证据不足",
            "evidence_level": "input_fidelity",
            "coverage": {"total": total_tasks, "paired_judgeable": 0, "unknown": total_tasks, "coverage_ratio": 0.0},
            "contingency_table": {"both_pass": 0, "only_baseline_pass": 0, "only_candidate_pass": 0, "both_fail": 0},
            "paired_delta": None,
            "confidence_interval_95": None,
            "newcombe_bounds": None,
            "coverage_adjusted_lower_bound": None,
            "critical_errors": 0,
            "critical_violations": [],
            "regressions": [],
            "improvements": [],
            "outcomes": [],
            "gaps": ["pairs_ref missing; end-to-end paired success and latency not measured"],
        }

    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in pairs:
        if row.get("experiment_ref") != experiment_ref:
            raise ValueError(
                f"Version mismatch: pair row belongs to {row.get('experiment_ref')!r}, expected {experiment_ref!r}"
            )
        group = by_pair[row["pair_id"]]
        if row["arm"] not in ("baseline", "candidate") or row["arm"] in group:
            raise ValueError("Invalid or duplicate pair arm")
        if row["task_id"] not in all_task_ids or any(
            any(prev.get(k) != row.get(k) for k in ("task_id", "world_id", "world")) for prev in group.values()
        ):
            raise ValueError("Unmatched task or world")
        group[row["arm"]] = row

    outcomes: list[dict[str, Any]] = []
    task_arm_results: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    critical_violations: list[dict[str, Any]] = []
    critical_errors = 0

    for pair_id in sorted(by_pair.keys()):
        arms = by_pair[pair_id]
        base_row = arms.get("baseline")
        cand_row = arms.get("candidate")
        tid = (base_row or cand_row)["task_id"]

        base_outcome, base_viol = _judge_single_output(base_row, rubric) if base_row else ("unknown", [])
        cand_outcome, cand_viol = _judge_single_output(cand_row, rubric) if cand_row else ("unknown", [])

        for arm, outc, row in (("baseline", base_outcome, base_row), ("candidate", cand_outcome, cand_row)):
            outcomes.append(
                {
                    "experiment_ref": experiment_ref,
                    "pair_id": pair_id,
                    "task_id": tid,
                    "arm": arm,
                    "attempt_id": f"try-{row.get('attempts', 1)}" if row else "try-0",
                    "outcome": outc,
                }
            )
            task_arm_results[tid][arm].add(outc)

        cand_crit = [v for v in cand_viol if v.get("critical")]
        if cand_crit:
            critical_errors += 1
            critical_violations.append(
                {
                    "task_id": tid,
                    "pair_id": pair_id,
                    "baseline_outcome": base_outcome,
                    "violated_rules": cand_crit,
                }
            )

        if base_outcome == "success" and cand_outcome == "fail":
            regressions.append(
                {
                    "task_id": tid,
                    "pair_id": pair_id,
                    "baseline_output": (base_row or {}).get("output"),
                    "candidate_output": (cand_row or {}).get("output"),
                    "first_divergence": "final_output_verification",
                    "violated_rules": cand_viol,
                }
            )
        elif base_outcome == "fail" and cand_outcome == "success":
            improvements.append({"task_id": tid, "pair_id": pair_id})

    paired_judgeable = 0
    unknown_tasks = 0
    base_success = 0
    cand_success = 0
    both_pass = 0
    only_base = 0
    only_cand = 0
    both_fail = 0
    paired_diffs: list[float] = []

    required = {t["task_id"]: set(t.get("worlds") or []) for t in dataset_manifest.get("tasks", [])}
    observed = defaultdict(set)
    for row in pairs:
        world = row.get("world") or row.get("world_id")
        if world is not None:
            observed[row["task_id"]].add(world)
    for tid in all_task_ids:
        if (len(required[tid]) > 1 or observed[tid]) and not required[tid].issubset(observed[tid]):
            unknown_tasks += 1
            continue
        b_set = task_arm_results.get(tid, {}).get("baseline", set())
        c_set = task_arm_results.get(tid, {}).get("candidate", set())
        if not b_set or not c_set or "unknown" in b_set or "unknown" in c_set:
            unknown_tasks += 1
            continue
        paired_judgeable += 1
        b_ok = b_set == {"success"}
        c_ok = c_set == {"success"}
        base_success += int(b_ok)
        cand_success += int(c_ok)
        if b_ok and c_ok:
            both_pass += 1
        elif b_ok and not c_ok:
            only_base += 1
        elif not b_ok and c_ok:
            only_cand += 1
        else:
            both_fail += 1
        paired_diffs.append(float(c_ok) - float(b_ok))

    coverage_ratio = paired_judgeable / total_tasks if total_tasks > 0 else 0.0
    gates = rubric["gates"]

    paired_delta: float | None = None
    ci_95: list[float] | None = None
    newcombe = None
    cov_bound = None
    if paired_judgeable > 0:
        mean_diff = sum(paired_diffs) / paired_judgeable
        paired_delta = round(mean_diff, 6)
        if paired_judgeable > 1:
            var = sum((x - mean_diff) ** 2 for x in paired_diffs) / (paired_judgeable - 1)
            se = math.sqrt(var / paired_judgeable)
            ci_95 = [round(mean_diff - 1.96 * se, 6), round(mean_diff + 1.96 * se, 6)]
        else:
            ci_95 = [paired_delta, paired_delta]
        newcombe = newcombe_paired_lower_bound(
            both_pass=both_pass,
            only_baseline_pass=only_base,
            only_candidate_pass=only_cand,
            both_fail=both_fail,
        )
        cov_bound = coverage_adjusted_lower_bound(judgeable_coverage_f=coverage_ratio, observed_delta=paired_delta)

    gaps: list[str] = []
    if not paired_judgeable or coverage_ratio < gates["min_judgeable_coverage"]:
        verdict = "insufficient_evidence"
        gaps.append(
            f"judgeable coverage {coverage_ratio:.3f} < min_judgeable_coverage {gates['min_judgeable_coverage']:.3f}"
        )
    elif critical_errors > gates["max_critical_errors"]:
        verdict = "regression"
    elif paired_delta is not None and (-paired_delta) > gates["max_quality_regression"] + 1e-9:
        verdict = "regression"
    else:
        verdict = "pass"

    return {
        "experiment_ref": experiment_ref,
        "rubric_ref": rubric["rubric_ref"],
        "candidate_ref": candidate_ref,
        "build_id": build_id,
        "quality_verdict": verdict,
        "evidence_level": pairs[0].get("evidence_level", "unknown") if len({p.get("evidence_level") for p in pairs}) == 1 else "mixed",
        "coverage": {
            "total": total_tasks,
            "paired_judgeable": paired_judgeable,
            "unknown": unknown_tasks,
            "coverage_ratio": round(coverage_ratio, 4),
        },
        "contingency_table": {
            "both_pass": both_pass,
            "only_baseline_pass": only_base,
            "only_candidate_pass": only_cand,
            "both_fail": both_fail,
        },
        "baseline_success_tasks": base_success,
        "candidate_success_tasks": cand_success,
        "paired_delta": paired_delta,
        "confidence_interval_95": ci_95,
        "newcombe_bounds": newcombe,
        "coverage_adjusted_lower_bound": cov_bound,
        "critical_errors": critical_errors,
        "critical_violations": critical_violations,
        "regressions": regressions,
        "improvements": improvements,
        "outcomes": outcomes,
        "gaps": gaps,
    }


def blind_items(pairs):
    import secrets
    fields = ("task_id", "output", "input_check", "task_checks", "expected_probes", "answer_probes", "expected_bill_total",
              "expected_cny_formatted", "statement_payload", "gold_record", "recorded_fields",
              "writes", "protocol_ok", "authorized", "timeout", "decision")
    items = [{k: row.get(k) for k in fields} for row in pairs]
    secrets.SystemRandom().shuffle(items)
    return items


def score_blind(items, rubric):
    verdicts = [_judge_single_output(row, rubric)[0] for row in items]
    return {"checked_pairs": len(items), "unknown": verdicts.count("unknown"),
            "passed": bool(items) and "unknown" not in verdicts, "verdicts": verdicts, "mismatches": []}


def blind_audit_pairs(
    *,
    rubric: dict[str, Any],
    pairs: list[dict[str, Any]],
    reported_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tier-2 isolated blind check: strips arm/build labels, independently re-scores, and checks parity."""
    reported_map = {(o["pair_id"], o["arm"]): o["outcome"] for o in reported_outcomes}
    mismatches: list[dict[str, Any]] = []
    checked = 0

    for row in pairs:
        blinded = blind_items([row])[0]
        recomputed, violations = _judge_single_output(blinded, rubric)
        checked += 1
        key = (row["pair_id"], row["arm"])
        if recomputed == "unknown" or reported_map.get(key) != recomputed:
            mismatches.append(
                {
                    "pair_id": row["pair_id"],
                    "arm": row["arm"],
                    "reported": reported_map.get(key),
                    "blind_recomputed": recomputed,
                    "violations": violations,
                }
            )

    return {
        "checked_pairs": checked,
        "mismatches": mismatches,
        "passed": len(mismatches) == 0 and checked > 0,
    }


# ---------------------------------------------------------------------------
# Explicit 6-Tool Quality Skill Toolkit (`eval.*`) matching 04_quality_tools
# ---------------------------------------------------------------------------

class QualityEvalToolkit:
    """Register criteria and evaluate paired task outcomes."""

    def lock_task_manifest(
        self,
        *,
        dataset_ref: str,
        records: list[dict[str, Any]],
        allowed_task_ids: set[str] | None = None,
        version: int = 1,
    ) -> dict[str, Any]:
        """Tool 1 (`eval.lock_task_manifest`): lock deduplicated original tasks and group variants/counterfactuals."""
        by_original: dict[str, dict[str, Any]] = {}
        duplicates: list[str] = []
        out_of_scope: list[str] = []
        unknown_attribution: list[int] = []
        seen_record_keys: set[tuple[str, str]] = set()

        for idx, rec in enumerate(records):
            orig_tid = rec.get("counterfactual_of") or rec.get("task_id")
            if not isinstance(orig_tid, str) or not orig_tid.strip():
                unknown_attribution.append(idx)
                continue
            if allowed_task_ids is not None and orig_tid not in allowed_task_ids:
                out_of_scope.append(orig_tid)
                continue
            variant_key = str(rec.get("variant_id") or rec.get("world") or rec.get("request_id") or idx)
            if (orig_tid, variant_key) in seen_record_keys:
                duplicates.append(f"{orig_tid}:{variant_key}")
                continue
            seen_record_keys.add((orig_tid, variant_key))
            entry = by_original.setdefault(
                orig_tid,
                {
                    "task_id": orig_tid,
                    "group_key": rec.get("group_key") or orig_tid,
                    "variants": [],
                },
            )
            entry["variants"].append(variant_key)

        locked = {
            "manifest_ref": f"task_manifest/{dataset_ref}@{version}",
            "dataset_ref": dataset_ref,
            "deduped_task_count": len(by_original),
            "tasks": [by_original[k] for k in sorted(by_original.keys())],
            "duplicates": duplicates,
            "out_of_scope": sorted(set(out_of_scope)),
            "unknown_attribution_indices": unknown_attribution,
        }
        locked["manifest_digest"] = digest(locked)
        return locked

    def register_rubric(
        self,
        *,
        dataset_manifest: dict[str, Any],
        gates_config: dict[str, Any],
        rubric_version: int = 1,
        strict_exact_format: bool = False,
    ) -> dict[str, Any]:
        """Tool 2 (`eval.register_rubric`): freeze versioned rubric from original requirements."""
        return define_rubric(
            dataset_manifest=dataset_manifest,
            gates_config=gates_config,
            rubric_version=rubric_version,
            strict_exact_format=strict_exact_format,
        )

    def check_fidelity(
        self,
        *,
        baseline_request: dict[str, Any],
        candidate_request: dict[str, Any],
        required_probes: list[str] | None = None,
        check_cny_paid_rows: bool = True,
        historical_final_answer: str | None = None,
    ) -> dict[str, Any]:
        """Tool 3 (`eval.check_fidelity`): compare visible inputs BEFORE final answer (`m4` excluded!)."""
        # Strip any accidental trailing assistant final answer if caller passed whole conversation
        def _visible_before_answer(req: dict[str, Any]) -> dict[str, Any]:
            msgs = list(req.get("messages") or [])
            if msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
                msgs = msgs[:-1]
            return {"system": req.get("system"), "tools": req.get("tools"), "messages": msgs}

        b_vis = _visible_before_answer(baseline_request)
        c_vis = _visible_before_answer(candidate_request)
        b_str = json.dumps(b_vis, ensure_ascii=False, sort_keys=True)
        c_str = json.dumps(c_vis, ensure_ascii=False, sort_keys=True)

        # Check leakage of historical final answer m4 into candidate input!
        m4_leaked = bool(historical_final_answer and historical_final_answer in c_str and historical_final_answer not in b_str)

        first_diff: dict[str, Any] | None = None
        if b_vis != c_vis:
            b_msgs, c_msgs = b_vis["messages"], c_vis["messages"]
            for i in range(max(len(b_msgs), len(c_msgs))):
                bm = b_msgs[i] if i < len(b_msgs) else None
                cm = c_msgs[i] if i < len(c_msgs) else None
                if bm != cm:
                    first_diff = {
                        "location": f"messages[{i}]",
                        "tool_call_id": (bm or cm or {}).get("tool_call_id"),
                        "baseline_excerpt": str((bm or {}).get("content", ""))[:120],
                        "candidate_excerpt": str((cm or {}).get("content", ""))[:120],
                    }
                    break
            if first_diff is None:
                first_diff = {"location": "system_or_tools", "reason": "System prompt or tool schema changed"}

        preserved: list[str] = []
        lost: list[dict[str, Any]] = []
        for p in required_probes or []:
            if str(p) in c_str:
                preserved.append(str(p))
            else:
                lost.append({"probe": str(p), "reason": "Dropped from candidate visible input"})

        paid_before_after: list[int] | None = None
        if check_cny_paid_rows:
            def _count_readable_paid_amounts(msgs: list[dict[str, Any]]) -> tuple[int, list[int]]:
                vals: list[int] = []
                for m in msgs:
                    if m.get("role") == "tool" and m.get("content"):
                        try:
                            obj = json.loads(str(m["content"]))
                            for r in obj.get("rows") or []:
                                if r.get("status") == "paid" and isinstance(r.get("amount_fen"), int):
                                    vals.append(int(r["amount_fen"]))
                        except (json.JSONDecodeError, TypeError):
                            pass
                return len(vals), vals

            n_b, vals_b = _count_readable_paid_amounts(b_vis["messages"])
            n_c, vals_c = _count_readable_paid_amounts(c_vis["messages"])
            if n_b > 0:
                paid_before_after = [n_b, n_c]
                missing_vals = [v for v in vals_b if v not in vals_c]
                for mv in missing_vals:
                    lost.append({"field": "rows[].amount_fen", "missing_value_fen": mv})

        return {
            "evidence_level": "input_fidelity",
            "input_equivalent": b_vis == c_vis,
            "m4_leakage_detected": m4_leaked,
            "first_visible_diff": first_diff,
            "preserved_assertions": preserved,
            "lost_assertions": lost,
            "paid_fields_visible_before_after": paid_before_after,
            "verdict": "leakage_rejected" if m4_leaked else ("loss_detected" if lost else "preserved"),
        }

    def run_pair(
        self,
        *,
        experiment_manifest: dict[str, Any],
        raw_traces: list[dict[str, Any]],
        baseline_build: Any,
        candidate_build: Any,
    ) -> dict[str, Any]:
        """Tool 4 (`eval.run_pair`): execute paired arms on identical start state with leakage verification."""
        from .experiment import execute_paired_experiment

        out = execute_paired_experiment(
            experiment_manifest=experiment_manifest,
            raw_traces=raw_traces,
            baseline_build=baseline_build,
            candidate_build=candidate_build,
        )
        # Verify zero historical final-answer m4 leakage across candidate sent_requests
        leakage_events: list[dict[str, Any]] = []
        raw_by_tid = {r["task_id"]: r for r in raw_traces}
        for row in out["pairs"]:
            if row["arm"] != "candidate":
                continue
            orig = raw_by_tid.get(row["task_id"]) or {}
            orig_msgs = orig.get("messages") or []
            if orig_msgs and orig_msgs[-1].get("role") == "assistant" and orig_msgs[-1].get("content"):
                m4_ans = str(orig_msgs[-1]["content"])
                for sr in row.get("sent_requests") or []:
                    if m4_ans and m4_ans in json.dumps(sr.get("messages", []), ensure_ascii=False):
                        leakage_events.append({"task_id": row["task_id"], "leaked": m4_ans})
        out["m4_leakage_events"] = leakage_events
        return out

    def grade_outcome(
        self,
        *,
        rubric: dict[str, Any],
        pair_row: dict[str, Any],
    ) -> dict[str, Any]:
        """Tool 5 (`eval.grade_outcome`): independently verify single anonymized arm outcome against frozen rubric."""
        outcome, violations = _judge_single_output(pair_row, rubric)
        return {
            "pair_id": pair_row.get("pair_id"),
            "task_id": pair_row.get("task_id"),
            "outcome": outcome,
            "violations": violations,
            "rubric_ref": rubric["rubric_ref"],
        }

    def summarize_pairs(
        self,
        *,
        experiment_ref: str,
        build_id: str,
        candidate_ref: str,
        rubric: dict[str, Any],
        dataset_manifest: dict[str, Any],
        pairs: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Tool 6 (`eval.summarize_pairs`): deduplicated paired summary + outcomes.jsonl for Cost Tool C."""
        return evaluate_paired_outcomes(
            experiment_ref=experiment_ref,
            build_id=build_id,
            candidate_ref=candidate_ref,
            rubric=rubric,
            dataset_manifest=dataset_manifest,
            pairs=pairs,
        )
