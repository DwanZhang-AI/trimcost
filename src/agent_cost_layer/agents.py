"""Complete domain implementations of all 5 Work Agents, 5 Shared Reviewers, and 3 Tier-2 Isolated Reviewers.

Every agent operates strictly inside its `ScopedWorkspace`, communicates exclusively via `workflow.*`
tools enforced by `CostLayerOrchestrator`, maintains persistent thread history, and executes real
deterministic tools (7 trace tools, offline replay/ablation, live HTTP/SSE SDK black-box suite,
two-stage rubric/paired/blind quality evaluator, and root-cause triage probe).
"""
from __future__ import annotations
from .actions import common_capabilities

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from .actions import ACTION_CATALOG, validate_action_composition, validate_trigger_rule
from .builder_artifacts import package_build_artifact, verify_build_artifact
from .contracts import TWO_STAGE_REPORTS, current_inputs
from . import batch_flow as batch
from .experiment import (
    BuildRuntimeConfig,
    ReplaySearch,
    run_cache_aa_control,
    run_offline_replay,
)
from .limits import CircuitBreakerTripped, TerminalOutcome, detect_pareto_oscillation
from .orchestrator import RoleHandler, TurnContext
from .proxy import ActiveLayerPolicy, run_sdk_blackbox_compatibility_suite
from .quality_tools import QualityEvalToolkit, blind_audit_pairs, define_rubric, evaluate_paired_outcomes
from .decisions import decide, choose_projection, check_fallback
from .trace_tools import ReadOnlyTraceTools
from .util import read_jsonl, write_jsonl


@dataclass
class AgentBehaviorConfig:
    """Optional fault-injection & scenario knobs for deterministic end-to-end & rework verification."""

    # Builder fault injections (cleared automatically on rework round >= fix_on_round)
    builder_initial_protocol_bug: str | None = None
    builder_initial_impl_bug: str | None = None  # "corrupt_latest_tool_result" | "cache_key_drift"
    builder_initial_extra_proxy_latency_ms: float = 12.0
    builder_fail_capability_gap: bool = False  # Simulates Builder returning needs_assistance before E!
    builder_fix_on_rework: bool = True

    # Optimizer behavior knobs
    optimizer_force_aggressive_compaction_first: bool = False
    optimizer_initial_strategy_latency_ms: float = 0.0
    optimizer_force_negative_roi: bool = False
    optimizer_misroute_test_suspect_optimizer_first: bool = False
    optimizer_pareto_oscillate: bool = False

    # Quality behavior knobs
    quality_strict_false_positive_rubric_first: bool = False
    quality_missing_gates_or_fixture: bool = False

    # Trace reviewer / internal review cap test
    force_internal_review_reject_forever: str | None = None  # e.g. "optimizer_review"
    force_reviewer_error_once: bool = False

    # Track internal state across persistent turns
    state_flags: dict[str, Any] = field(default_factory=dict)


def build_default_handlers(cfg: AgentBehaviorConfig | None = None) -> dict[str, RoleHandler]:
    """Build complete handler registry for all 13 roles (Hub + 4 producers + 5 shared + 3 isolated reviewers)."""
    c = cfg or AgentBehaviorConfig()

    # ==================================================================
    # 1. TRACE ANALYST & TRACE REVIEWER
    # ==================================================================
    async def trace_analyst(ctx: TurnContext) -> dict[str, Any]:
        if ctx.orchestrator.execution_mode == "raw_batch":
            opps_data = batch.analyze(ctx)
            opportunities = opps_data["opportunities"]
            await decide(ctx, "scan", "Check trace coverage and signal reporting. An empty scan or a host-only signal is "
                         "a valid observation. Later stages decide whether simulation is possible.", batch.profile(opps_data))
            ctx.workspace.write_json(batch.TRACE, opps_data)
        else:
            tools = ReadOnlyTraceTools(ctx.workspace)
            recon = tools.read_task_and_reconstruct_requests()
            opps_data = tools.match_actions_and_build_opportunities()
            workload = tools.summarize_workload_and_costs()
            timing = tools.reconstruct_timing_and_attempts()

            opportunities = opps_data["opportunities"]
            await decide(ctx,"scan","Identify a grounded savings opportunity, cite its trace evidence, and check the denominator before proposing projection tests.",opps_data)
            ctx.workspace.write_json(
                "/agents/trace_analyst/work/opportunities.json",
                {
                    "dataset_ref": opps_data["dataset_ref"],
                    "examined_tasks": opps_data["examined_tasks"],
                    "opportunities": opportunities,
                    "workload_summary": workload,
                    "timing_summary": {
                        "total_requests": timing["total_requests"],
                        "retries": len(timing["retries"]),
                        "cancellations": len(timing["cancellations"]),
                    },
                    "gaps": opps_data["gaps"],
                },
            )
            ctx.workspace.write_json(
                "/agents/trace_analyst/records/reconstruct.json",
                {"examined_tasks": recon["examined_tasks"], "missing_fields": recon["missing_fields"]},
            )
        # Submit to paired Trace Reviewer
        review = await ctx.call_tool(
            "send_peer",
            {
                "to": "trace_review",
                "message": json.dumps(
                    {
                        "review_stage": "default",
                        "subject_ref": opps_data["dataset_ref"],
                        "no_seed_claim": len(opportunities) == 0,
                    },
                    ensure_ascii=False,
                ),
            },
        )
        if not review["passed"]:
            return {
                "schema_version": "2",
                "role": "trace_analyst",
                "status": "unfinished",
                "summary": "Trace review did not pass",
                "artifacts": ["/agents/trace_analyst/work/opportunities.json"],
                "issues": [{"problem": "Trace review failed", "evidence": [review["report"]], "impact": "Blocked"}],
                "review": {"report": review["report"]},
            }

        if not opportunities:
            return {
                "schema_version": "2",
                "role": "trace_analyst",
                "status": "unfinished",
                "disposition": "no_seed",
                "summary": "No supported opportunity detected within the current scan scope",
                "artifacts": ["/agents/trace_analyst/work/opportunities.json"],
                "issues": [],
                "review": {"report": review["report"]},
            }

        return {
            "schema_version": "2",
            "role": "trace_analyst",
            "status": "completed",
            "summary": f"Identified {len(opportunities)} opportunities for evaluation across {opps_data['examined_tasks']} tasks",
            "artifacts": ["/agents/trace_analyst/work/opportunities.json"],
            "input_fingerprints": current_inputs(ctx.raw_workspace, "trace_analyst"),
            "issues": [],
            "review": {"report": review["report"]},
        }

    async def trace_review(ctx: TurnContext) -> dict[str, Any]:
        opps = ctx.workspace.read_json("/agents/trace_analyst/work/opportunities.json")
        if ctx.orchestrator.execution_mode == "raw_batch":
            recomputed = batch.analyze(ctx)
            await decide(ctx, "trace_review", "Audit the scan. The host compared the submitted scan to an independent "
                         "rescan of the same inputs. Agreement between the two scans says nothing about "
                         "whether individual requests are identical. The configured baseline may be unknown. "
                         "A signal only requests investigation.",
                         {"submitted":batch.profile(opps), "submitted_scan_matches_rescan":opps == recomputed})
        else:
            tools = ReadOnlyTraceTools(ctx.workspace)
            recomputed = tools.match_actions_and_build_opportunities()
            await decide(
                ctx,
                "trace_review",
                "Audit the opportunity evidence and independent task count, including counterexamples.",
                {"submitted": opps["opportunities"], "recomputed": recomputed},
            )
        issues: list[dict[str, Any]] = []
        if ctx.orchestrator.execution_mode == "raw_batch" and opps != recomputed:
            issues.append(dict(location="batch", issue="Projection mismatch", impact="Reject scan"))
        if opps["examined_tasks"] != recomputed["examined_tasks"]:
            issues.append(
                {
                    "location": "opportunities.json#examined_tasks",
                    "issue": f"Denominator mismatch: reported {opps['examined_tasks']}, recomputed {recomputed['examined_tasks']}",
                    "impact": "Invalid coverage ratio",
                }
            )
        if opps.get("opportunities") != recomputed["opportunities"]:
            issues.append(dict(location="opportunities.json", issue="Mismatch against raw evidence",
                               impact="Omitted or unsupported action"))
        for opp in opps.get("opportunities", []):
            if not opp.get("evidence_refs"):
                issues.append(
                    {
                        "location": opp.get("opportunity_id", "unknown"),
                        "issue": "Opportunity missing traceable evidence_refs",
                        "impact": "Unverifiable claim",
                    }
                )

        ev_path = f"/agents/trace_review/work/recompute_{ctx.request_id}.json"
        ctx.workspace.write_json(ev_path, recomputed)
        passed = len(issues) == 0
        report_path = f"/agents/trace_review/work/trace_review_{ctx.request_id}.json"
        ctx.workspace.write_json(
            report_path,
            {
                "report_schema": "review.v2",
                "owner_role": "trace_analyst",
                "review_stage": "default",
                "review_tier": "shared",
                "subject_ref": opps["dataset_ref"],
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("trace_review", {}),
                "status": "completed",
                "passed": passed,
                "review_status": "pass" if passed else "return_for_revision",
                "checked_scope": "raw trace evidence refs, task deduplication denominator, and counterexamples",
                "summary": "Recomputed trace opportunities match raw evidence" if passed else "Trace discrepancies found",
                "issues": issues,
                "evidence": [ev_path],
            },
        )
        return {"report": report_path}

    # ==================================================================
    # 2. OPTIMIZER & OPTIMIZER REVIEWER (+ ISOLATED TIER-2)
    # ==================================================================
    async def optimizer(ctx: TurnContext) -> dict[str, Any]:
        req_msg = json.loads(ctx.message) if ctx.message.startswith("{") else {}
        rework_round = int(req_msg.get("rework_round", 0))
        rework_reason = req_msg.get("root_cause_class")

        opps_doc = ctx.workspace.read_json("/agents/trace_analyst/work/opportunities.json")
        meta = ctx.workspace.read_json("/input/meta.json")
        gates = ctx.workspace.read_json("/input/gates.json")
        raw_traces = read_jsonl(ctx.raw_workspace.resolve("/input/raw_traces.jsonl"))

        if ctx.orchestrator.execution_mode == "raw_batch":
            selected = await batch.optimize(ctx, req_msg)
            if isinstance(selected, dict):
                return selected
            cand, comp = selected
            return await submit_candidate(ctx, cand["candidate_ref"], comp["net_savings_ratio"], rework_round)

        # Handle Re-triage Rejection: if Optimizer was blamed for quality regression, reproduce canonically!
        if rework_reason == "quality_regression_suspect_optimizer":
            cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
            replay_check = run_offline_replay(raw_traces, cand["ordered_actions"])
            pairs = read_jsonl(ctx.raw_workspace.resolve("/experiments/current/pairs.jsonl"))
            # Check if wire messages diverged from canonical optimizer spec!
            wire_corrupted = any(
                "[BUGGY_TRUNCATED]" in json.dumps(p.get("sent_requests", []))
                for p in pairs
                if p.get("arm") == "candidate"
            )
            if replay_check["tasks_with_probe_loss"] == 0 and wire_corrupted:
                diff_path = f"/agents/optimizer/records/retriage_diff_{ctx.request_id}.json"
                ctx.workspace.write_json(
                    diff_path,
                    {
                        "canonical_probe_loss": 0,
                        "wire_bug_detected": True,
                        "conclusion": "Canonical optimizer transform preserves all probes; wire corruption originates in Builder build_id.",
                    },
                )
                return {
                    "schema_version": "2",
                    "role": "optimizer",
                    "status": "needs_assistance",
                    "summary": "Canonical replay passes with zero probe loss; regression caused by Builder implementation bug. Requesting re-triage to builder.",
                    "artifacts": ["/agents/optimizer/work/candidate.json"],
                    "rework_round": rework_round,
                    "issues": [
                        {
                            "problem": "Builder wire request diverges from canonical ordered_actions spec",
                            "evidence": [diff_path],
                            "impact": "Causes quality regression mis-attributed to optimizer",
                            "suspected_owner": "builder",
                            "root_cause_class": "implementation_bug",
                        }
                    ],
                }

        capabilities = common_capabilities(meta)

        if c.optimizer_force_negative_roi:
            ctx.workspace.write_json(
                "/agents/optimizer/work/candidate.json",
                {
                    "candidate_ref": "policy/none@0",
                    "scope": "none",
                    "trigger": {"match": {}},
                    "ordered_actions": [{"action_id": "00", "params": {}}],
                    "fallback_ref": "policy/00@1",
                },
            )
            ctx.workspace.write_json(
                "/agents/optimizer/work/replay_comparison.json",
                {"net_savings_ratio": -0.05, "reason": "All tested combinations yield negative net savings"},
            )
            return {
                "schema_version": "2",
                "role": "optimizer",
                "status": "unfinished",
                "disposition": TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value,
                "summary": "Offline replay shows no positive-ROI candidate; recommending early stop to keep baseline",
                "artifacts": ["/agents/optimizer/work/candidate.json", "/agents/optimizer/work/replay_comparison.json"],
                "issues": [],
            }

        # Select ordered actions based on verified opportunities & rework feedback
        avail_action_ids = {aid for opp in opps_doc["opportunities"] for aid in opp["action_ids"]}
        excluded_actions = set(req_msg.get("exclude_actions") or [])
        avail_action_ids -= excluded_actions

        ordered: list[dict[str, Any]] = []
        cand_version = rework_round + 1
        strategy_latency = c.optimizer_initial_strategy_latency_ms
        trigger = {"match": {}}
        if ctx.orchestrator.decision_gateway is not None:
            trigger = {"match": {"protocol": "openai_responses", "has_tools": True,
                                 "model": ctx.orchestrator.decision_gateway.endpoint.model}}
        search = ReplaySearch(raw_traces, capabilities, trigger, weights=meta.get("offline_weights"),
                              baseline=meta.get("baseline_actions"))

        if ctx.orchestrator.decision_gateway is not None:
            ordered = await choose_projection(ctx, raw_traces, opps_doc["opportunities"], capabilities)
        elif c.optimizer_pareto_oscillate:
            # Oscillates between:
            # - even rounds: prefix cache + history compaction 15 (saves cost, loses probe -> cost=True, quality=False)
            # - odd rounds: passthrough 00 (passes quality 100%, zero savings -> quality=True, cost=False)
            if rework_round % 2 == 0:
                ordered = [
                    {"action_id": "15", "params": {"threshold_tokens": 50, "head_tokens": 5, "tail_tokens": 5, "keep_latest_non_empty": True}},
                    {"action_id": "03", "params": {"exact_prefix": True}},
                ]
            else:
                ordered = [{"action_id": "00", "params": {}}]
        elif "19" in avail_action_ids:
            ordered = [
                {"action_id": "19", "params": {"tool_name": "read_current_statement", "auto_resolve_from_world_state": True}},
            ]
        elif avail_action_ids & {"03", "09", "13", "15"}:
            if c.optimizer_force_aggressive_compaction_first and rework_round == 0 and "15" in avail_action_ids:
                ordered = [
                    {"action_id": "15", "params": {"threshold_tokens": 10, "head_tokens": 2, "tail_tokens": 2, "keep_latest_non_empty": False}},
                    {"action_id": "03", "params": {"exact_prefix": True}},
                ]
            else:
                ranking = search.rank(avail_action_ids)
                strict = [r for r in ranking if not r["requires_task_test"] and r["savings"] > 0]
                viable = [r for r in ranking if r["savings"] > 0]
                if not viable:
                    return {"schema_version":"2", "role":"optimizer", "status":"unfinished",
                            "disposition":TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value,
                            "summary":"No positive improvement over the configured baseline",
                            "artifacts":[], "issues":[]}
                ordered = (strict or viable)[0]["actions"]
                if rework_reason == "strategy_latency_regression":
                    strategy_latency = 0.0
        else:
            return {
                "schema_version": "2",
                "role": "optimizer",
                "status": "unfinished",
                "disposition": TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value,
                "summary": "No supported optimization actions remain after exclusions",
                "artifacts": [],
                "issues": [],
            }

        comparison = search.comparison(ordered)
        savings_ratio = comparison["net_savings_ratio"]
        candidate_ref = f"policy/opt@{cand_version}"
        candidate_doc = {
            "candidate_ref": candidate_ref,
            "scope": "same_deployment_same_isolation_domain",
            "trigger": {"match": {}},
            "ordered_actions": ordered,
            "priority": 100,
            "fallback_ref": "policy/00@1",
            "strategy_latency_ms": strategy_latency,
            "opportunity_refs": [o["opportunity_id"] for o in opps_doc["opportunities"]],
        }
        if ctx.orchestrator.decision_gateway is not None:
            candidate_doc["trigger"] = trigger
            candidate_doc["scope"] = "synthetic_lookup_batch_only"
        validate_trigger_rule(candidate_doc["trigger"])
        ctx.workspace.write_json("/agents/optimizer/work/candidate.json", candidate_doc)
        ctx.workspace.write_json(
            "/agents/optimizer/work/replay_comparison.json",
            {
                "candidate_ref": candidate_ref,
                "baseline_ref": meta["baseline_ref"],
                **comparison, "unique_replays": len(search.results),
                "cost_evidence": "scenario_estimate" if meta.get("pricing") else "proxy_only",
            },
        )

        return await submit_candidate(ctx, candidate_ref, savings_ratio, rework_round)

    async def submit_candidate(ctx, candidate_ref, savings_ratio, rework_round):
        # Internal review loop with Level-1 circuit breaker protection!
        while True:
            rev = await ctx.call_tool(
                "send_peer",
                {
                    "to": "optimizer_review",
                    "message": json.dumps(
                        {"review_stage": "default", "candidate_ref": candidate_ref},
                        ensure_ascii=False,
                    ),
                },
            )
            if rev["passed"]:
                return {
                    "schema_version": "2",
                    "role": "optimizer",
                    "status": "completed",
                    "summary": (f"Bounded live trial {candidate_ref}" if savings_ratio is None else f"Delivered verified candidate {candidate_ref} (offline savings={savings_ratio*100:.1f}%)"),
                    "artifacts": [
                        "/agents/optimizer/work/candidate.json",
                        "/agents/optimizer/work/replay_comparison.json",
                    ],
                    "input_fingerprints": current_inputs(ctx.raw_workspace, "optimizer"),
                    "rework_round": rework_round,
                    "issues": [],
                    "review": {"report": rev["report"]},
                }
            if rev.get("internal_review_cap_reached"):
                return {
                    "schema_version": "2",
                    "role": "optimizer",
                    "status": "needs_assistance",
                    "summary": "Level-1 internal review round cap reached for optimizer; escalating to Hub",
                    "artifacts": ["/agents/optimizer/work/candidate.json"],
                    "rework_round": rework_round,
                    "issues": [
                        {
                            "problem": f"Optimizer failed internal review {rev['internal_review_rounds']} consecutive times",
                            "evidence": [rev["report"]],
                            "impact": "Escalated to Decision Hub by Level-1 breaker",
                            "suspected_owner": "decision_hub",
                            "root_cause_class": "internal_review_cap",
                        }
                    ],
                    "review": {"report": rev["report"]},
                }
            # Otherwise adjust and retry once inside internal loop (or return if reviewer says escalate)
            if rev.get("review_status") == "escalate_to_hub":
                return {
                    "schema_version": "2",
                    "role": "optimizer",
                    "status": "needs_assistance",
                    "summary": "Optimizer Reviewer escalated upstream issue to Hub",
                    "artifacts": ["/agents/optimizer/work/candidate.json"],
                    "issues": [{"problem": "Upstream issue flagged by optimizer_review", "evidence": [rev["report"]], "impact": "Requires Hub triage"}],
                    "review": {"report": rev["report"]},
                }
            # Loop back to re-submit (will hit Level-1 cap if reviewer rejects forever)
            continue

    async def optimizer_review(ctx: TurnContext) -> dict[str, Any]:
        cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
        shared_path = f"/agents/optimizer_review/work/shared_review_{ctx.request_id}.json"
        if ctx.orchestrator.execution_mode == "raw_batch":
            comp = ctx.workspace.read_json(batch.COMPARISON)
            evidence = batch.short_comparison(comp)
            if ctx.orchestrator.trials:
                from .optimization import memory
                evidence["already_tested"] = memory(ctx.orchestrator)
                evidence["scope"] = ("Evaluate a distinct untested combination. Previously tried policies are "
                                     "excluded even when their projections were cheaper. This is not a final ranking.")
            await decide(ctx, "strategy_review", "Check action order, cost, and whether a controlled trial "
                         "is warranted. All candidates are sandbox trials only. probe_only=true permits a trial "
                         "without passing the projection threshold. False means the price simulation passed, "
                         "even when the platform or actual savings are unknown. Test on measured receipts "
                         "before accepting. The final reward gate remains mandatory.", evidence)
        else:
            await decide(
                ctx,
                "strategy_review",
                "Audit the proposed transformation and estimated savings for this lookup-only test. Check risk of deleting the required field.",
                {
                    "candidate": cand,
                    "replay": ctx.workspace.read_json("/agents/optimizer/work/replay_comparison.json"),
                },
            )
        issues: list[dict[str, Any]] = []
        if c.force_internal_review_reject_forever == "optimizer_review":
            issues.append(
                {
                    "location": "candidate.json#ordered_actions",
                    "issue": "Injected persistent review failure to verify Level-1 internal review cap",
                    "impact": "Blocks approval",
                }
            )
        try:
            validate_trigger_rule(cand.get("trigger") or {})
        except ValueError as exc:
            issues.append({"location": "candidate.json#trigger", "issue": str(exc), "impact": "Offline-only field in trigger"})
        for act in cand.get("ordered_actions") or []:
            if str(act.get("action_id")) not in ACTION_CATALOG:
                issues.append({"location": "ordered_actions", "issue": f"Unknown action {act}", "impact": "Invalid catalog ref"})

        shared_passed = len(issues) == 0
        ctx.workspace.write_json(
            shared_path,
            {
                "report_schema": "review.v2",
                "owner_role": "optimizer",
                "review_stage": "default",
                "review_tier": "shared",
                "subject_ref": cand["candidate_ref"],
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("optimizer_review", {}),
                "status": "completed",
                "passed": shared_passed,
                "review_status": "pass" if shared_passed else "return_for_revision",
                "checked_scope": "action catalog validity, trigger online visibility, fallback rule",
                "summary": "Shared optimizer review passed" if shared_passed else "Shared optimizer review failed",
                "issues": issues,
                "evidence": ["/agents/optimizer/work/candidate.json"],
            },
        )
        if not shared_passed:
            return {"report": shared_path}

        # Tier-2 isolated independent replay & ablation recomputation!
        iso = await ctx.call_tool(
            "request_isolated_review",
            {
                "shared_report": shared_path,
                "focus": "Independently replay candidate ordered_actions and verify net savings reproducibility",
            },
        )
        summary_path = f"/agents/optimizer_review/work/summary_review_{ctx.request_id}.json"
        ctx.workspace.write_json(
            summary_path,
            {
                "report_schema": "review.v2",
                "owner_role": "optimizer",
                "review_stage": "default",
                "review_tier": "shared_summary",
                "subject_ref": cand["candidate_ref"],
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("optimizer_review", {}),
                "status": "completed",
                "passed": bool(iso["passed"]),
                "review_status": "pass" if iso["passed"] else "return_for_revision",
                "checked_scope": "shared rules + independent clean-sandbox replay recomputation",
                "summary": "Independent replay matched reported savings" if iso["passed"] else "Independent replay mismatch",
                "issues": [] if iso["passed"] else [{"location": "replay", "issue": "Independent replay failed", "impact": "Unreproducible savings"}],
                "evidence": [],
                "reports": [shared_path, iso["report"]],
            },
        )
        return {"report": summary_path}

    async def optimizer_review_isolated(ctx: TurnContext) -> dict[str, Any]:
        assert ctx.review_root is not None
        cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
        reported = ctx.workspace.read_json("/agents/optimizer/work/replay_comparison.json")
        if ctx.orchestrator.execution_mode == "raw_batch":
            matches, recomputed = batch.recheck(ctx, cand, reported)
            ev_path = f"{ctx.review_root}/evidence/isolated_replay.json"
            ctx.workspace.write_json(ev_path, recomputed)
            # Exact equality over the entire report, including unrounded ratios, is enforced by code.
            if matches and recomputed["selected"].get("live_actions"):
                await decide(ctx,"recompute",
                             "Check the order and scope of a bounded measurement. The verifier reproduced the "
                             "eligible handlers. Static savings are deliberately unknown. This does not authorize release.",
                             {"matches":matches,"plan":cand["plan"],"actions":cand["ordered_actions"]})
            elif matches:
                session_tariff = recomputed["reference"]["prices"]["basis"] == "virtual_prefix_byte"
                proof = {}
                if session_tariff:
                    from .session_cache import session_choice
                    rules = recomputed["selected"]["rules"]
                    decoded = {name: session_choice(cand["ordered_actions"], name) for name in rules}
                    if decoded != rules:
                        raise ValueError("Session policy differs from decoded cache actions")
                    proof = dict(content_edits=[], cache_rules=rules, decoded_actions=decoded,
                                 meter="virtual_prefix_byte", baseline_session="5m")
                pricing_rule = (
                    "Use prefix byte prices. In 00|session/by_class, 00 means no content edits. "
                    "The cache part after | is always action 03, including bypass via write_by_session=false. "
                    "by_class chooses a rule for each class from class_costs. direct skips writes. "
                    "Action 03 sets write_by_session to true for 5m or 1h. If any class needs 1h, "
                    "10 lists ALL writing classes including 5m. "
                    "With no 10, all writes default to 5m. "
                    if session_tariff else
                    "Use the token price card reference.prices. automatic adds no action. "
                    "A named policy adds 03 (policy, page_size, ttl_seconds), and 1h also adds 10 (ttl). "
                    "Page strategies are projections until verified by the host. "
                )
                await decide(ctx, "recompute",
                             "Audit the scope, action order and pricing assumptions of this trial. The tool "
                             "already checked exact counter, cost and ratio equality. Only flag conflicts "
                             "in the action or tariff assumptions. Stress probes are for testing only. "
                             "The list includes both content actions left of | and cache actions right of |. "
                             "13@N contributes action 13 with threshold N. 00 is omitted if cache actions exist. "
                             + pricing_rule,
                             {"matches":matches, "reference":recomputed["reference"],
                              "plan":recomputed["selected"]["plan"], "actions":cand["ordered_actions"],
                              "probe_only":recomputed["selected"].get("probe_only",False), **proof})
        else:
            raw_traces = read_jsonl(ctx.raw_workspace.resolve("/input/raw_traces.jsonl"))
            meta = ctx.workspace.read_json("/input/meta.json")
            caps = common_capabilities(meta)

            search = ReplaySearch(raw_traces, caps, cand.get("trigger"), weights=meta["offline_weights"],
                                  baseline=meta["baseline_actions"])
            expected = search.comparison(cand["ordered_actions"])
            recomputed = expected["candidate_replay"]
            ev_path = f"{ctx.review_root}/evidence/isolated_replay.json"
            ctx.workspace.write_json(ev_path, recomputed)
            await decide(
                ctx,
                "recompute",
                "Independently compare both weighted input counts and probe retention.",
                {"reported": reported["candidate_replay"], "recomputed": recomputed},
            )
            matches = (all(reported.get(k) == v for k, v in expected.items()) and
                       reported.get("candidate_ref") == cand["candidate_ref"] and
                       reported.get("baseline_ref") == meta["baseline_ref"])
        report_path = f"{ctx.review_root}/report.json"
        ctx.workspace.write_json(
            report_path,
            {
                "report_schema": "review.v2",
                "owner_role": "optimizer",
                "review_stage": "default",
                "review_tier": "isolated",
                "subject_ref": cand["candidate_ref"],
                "status": "completed",
                "passed": matches,
                "review_status": "pass" if matches else "return_for_revision",
                "checked_scope": "independent clean replay recomputation",
                "summary": "Isolated replay matches candidate replay exactly" if matches else "Replay divergence detected",
                "issues": [] if matches else [{"location": "replay_comparison.json", "issue": "Weighted input mismatch", "impact": "Non-reproducible cost estimate"}],
                "evidence": [ev_path],
            },
        )
        return {"report": report_path}

    # ==================================================================
    # 3. API LAYER BUILDER (TWO-STAGE S1/S2) & BUILDER REVIEWER (+ ISOLATED BLACK-BOX SDK)
    # ==================================================================
    async def builder(ctx: TurnContext) -> dict[str, Any]:
        req_msg = json.loads(ctx.message) if ctx.message.startswith("{") else {}
        stage = req_msg.get("stage", "test_build")
        rework_round = int(req_msg.get("rework_round", 0))
        cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
        meta = ctx.workspace.read_json("/input/meta.json")
        caps = common_capabilities(meta)

        # Pre-experiment capability gap check! Returns needs_assistance BEFORE E runs!
        if c.builder_fail_capability_gap and not c.state_flags.get("cap_gap_resolved"):
            c.state_flags["cap_gap_resolved"] = True
            gap_ev = f"/agents/builder/records/capability_gap_{ctx.request_id}.json"
            ctx.workspace.write_json(
                gap_ev,
                {"candidate_ref": cand["candidate_ref"], "unsupported_action": "15", "reason": "Upstream endpoint forbids mutating historical tool blocks"},
            )
            return {
                "schema_version": "2",
                "role": "builder",
                "status": "needs_assistance",
                "summary": "Upstream lacks required capability for part of candidate; returning to Hub before full-batch experiment",
                "artifacts": [],
                "issues": [
                    {
                        "problem": "Target upstream cannot support action 15 in current deployment",
                        "evidence": [gap_ev],
                        "impact": "Candidate must be narrowed or revised by optimizer before running E",
                        "suspected_owner": "optimizer",
                        "root_cause_class": "capability_gap",
                    }
                ],
                "payload": {"stage": stage, "exclude_actions": ["15"]},
            }

        if stage == "release_check":
            # Stage 2: Bind identical tested build_id with rollout, rollback & guardrails
            b_manifest = ctx.workspace.read_json("/agents/builder/work/build_manifest.json")
            await decide(ctx,"rollback","Verify the build belongs to the approved policy before drafting local rollback and guardrail configuration for this fixture. Rollback must target 00. The plan will be checked separately after drafting.",{"manifest":b_manifest,"candidate":cand,"tested_build":ctx.workspace.read_json("/experiments/current/experiment_manifest.json")["candidate"]} if ctx.orchestrator.decision_gateway is not None else {})
            gates = ctx.workspace.read_json("/input/gates.json")["gates"]
            ctx.workspace.write_json(
                "/agents/builder/work/release_config.json",
                {
                    "build_id": b_manifest["build_id"],
                    "candidate_ref": cand["candidate_ref"],
                    "rollout_stages": ["shadow", "canary_5pct", "canary_25pct", "full"],
                    "support_scope": b_manifest["support_scope"],
                },
            )
            ctx.workspace.write_json(
                "/agents/builder/work/rollback_config.json",
                {"fallback_policy": "policy/00@1", "previous_build_id": "base-passthrough"},
            )
            ctx.workspace.write_json(
                "/agents/builder/work/guardrails.json",
                {
                    "max_error_rate_delta": 0.005,
                    "max_stream_abort_rate_delta": 0.002,
                    "max_p95_latency_ratio": gates["max_p95_latency_ratio"],
                    "max_real_unit_cost_ratio": 1.0,
                    "auto_action": "fallback_passthrough_00",
                },
            )
            rev = await ctx.call_tool(
                "send_peer",
                {
                    "to": "builder_review",
                    "message": json.dumps({"review_stage": "release_check", "build_id": b_manifest["build_id"]}),
                },
            )
            return {
                "schema_version": "2",
                "role": "builder",
                "status": "completed" if rev["passed"] else "unfinished",
                "summary": f"Stage 2 release package ready for tested {b_manifest['build_id']}",
                "artifacts": [
                    "/agents/builder/work/release_config.json",
                    "/agents/builder/work/rollback_config.json",
                    "/agents/builder/work/guardrails.json",
                ],
                "input_fingerprints": current_inputs(ctx.raw_workspace, "builder_release"),
                "issues": [],
                "review": {"report": rev["report"]},
                "payload": {"stage": "release_check", "build_id": b_manifest["build_id"]},
            }

        # Stage 1: Test build + internal SDK self-check + Tier-1 & Tier-2 black-box SDK review!
        internal_attempt = 0
        while True:
            internal_attempt += 1
            build_seq = max(c.state_flags.get("build_seq", 0),len(ctx.orchestrator.trials)) + 1
            c.state_flags["build_seq"] = build_seq
            build_id = f"build-{build_seq:02d}"

            proto_bug = c.builder_initial_protocol_bug if (rework_round == 0 and internal_attempt == 1) else None
            impl_bug = c.builder_initial_impl_bug if (rework_round == 0 or not c.builder_fix_on_rework) else None
            proxy_lat = c.builder_initial_extra_proxy_latency_ms if (rework_round == 0 or not c.builder_fix_on_rework) else 12.0

            # Package genuine SHA-256 checksummed deployable build bundle under /agents/builder/work/builds/<build_id>/
            if ctx.orchestrator.execution_mode == "raw_batch":
                from .probes import execution_scope
                scope = execution_scope(ctx.orchestrator, cand["ordered_actions"])
                await decide(ctx, "test_build", "Check the ordered actions can be packaged for local compatibility "
                             "testing only. Check compatibility with the declared host contract. This does not verify "
                             "the live upstream. Session write and TTL rules are host controls, not API fields.",
                             {"actions":cand["ordered_actions"], "declared_capabilities":caps, **scope,
                              "scope":"virtual_prefix_meter" if ctx.workspace.read_json("/input/meta.json").get("prefix_meter")
                                       else "offline_projection",
                              "upstream_verified":False, "release":False})
            else:
                await decide(ctx,"test_build","Determine whether this candidate can be built for the Responses function_call_output field. Check the exact projection and fallback boundaries.", {"candidate":cand,"capabilities":caps,"adapter_contract":"13 can remove named top-level JSON fields from Responses function_call_output and bypass malformed values. SDK tests follow packaging."})
            packaged = package_build_artifact(
                ctx.workspace,
                build_id=build_id,
                candidate_spec=cand,
                capabilities=caps or None,
                endpoints=["/v1/chat/completions", "/v1/responses", "/v1/messages"],
                implementation_bug=impl_bug,
                protocol_bug=proto_bug,
                extra_latency_ms=max(0.0, proxy_lat - 12.0),
            )

            layer_impl = {
                "build_id": build_id,
                "candidate_ref": cand["candidate_ref"],
                "ordered_actions": cand["ordered_actions"],
                "trigger": cand.get("trigger"),
                "capabilities": caps,
                "implementation_bug": impl_bug,
                "protocol_bug": proto_bug,
                "extra_proxy_latency_ms": proxy_lat,
                "artifact_dir": packaged["artifact_dir"],
                "policy_runtime_path": packaged["policy_runtime_path"],
                "bundle_sha256": packaged["bundle_sha256"],
            }
            ctx.orchestrator.build_registry[build_id] = BuildRuntimeConfig(
                build_id=build_id,
                ordered_actions=cand["ordered_actions"],
                trigger=cand.get("trigger"),
                capabilities=caps or None,
                implementation_bug=impl_bug,
                extra_proxy_latency_ms=proxy_lat,
                extra_strategy_latency_ms=float(cand.get("strategy_latency_ms", 0.0)),
            )

            ctx.workspace.write_json(
                "/agents/builder/work/build_manifest.json",
                {
                    "build_id": build_id,
                    "candidate_ref": cand["candidate_ref"],
                    "support_scope": ["openai_chat_completions", "openai_responses", "anthropic_messages"],
                    "passthrough_ref": "policy/00@1",
                    "artifact_dir": packaged["artifact_dir"],
                    "policy_runtime_path": packaged["policy_runtime_path"],
                    "checksums_path": packaged["checksums_path"],
                    "bundle_sha256": packaged["bundle_sha256"],
                },
            )
            ctx.workspace.write_json("/agents/builder/work/layer_impl.json", layer_impl)
            ctx.workspace.write_json(
                "/agents/builder/work/compatibility_report.json",
                {
                    "build_id": build_id,
                    "passed": proto_bug is None,
                    "self_check": "completed",
                    "support_scope": ["openai_chat_completions", "openai_responses", "anthropic_messages"],
                },
            )

            rev = await ctx.call_tool(
                "send_peer",
                {
                    "to": "builder_review",
                    "message": json.dumps({"review_stage": "test_build", "build_id": build_id}),
                },
            )
            if rev["passed"]:
                return {
                    "schema_version": "2",
                    "role": "builder",
                    "status": "completed",
                    "summary": f"Stage 1 {build_id} passed shared code audit and isolated live SDK black-box verification",
                    "artifacts": [
                        "/agents/builder/work/build_manifest.json",
                        "/agents/builder/work/compatibility_report.json",
                    ],
                    "input_fingerprints": current_inputs(ctx.raw_workspace, "builder_test"),
                    "rework_round": rework_round,
                    "issues": [],
                    "review": {"report": rev["report"]},
                    "payload": {"stage": "test_build", "build_id": build_id},
                }
            if rev.get("internal_review_cap_reached") or internal_attempt >= 3:
                return {
                    "schema_version": "2",
                    "role": "builder",
                    "status": "unfinished",
                    "summary": f"Stage 1 {build_id} failed SDK compatibility review after {internal_attempt} attempt(s)",
                    "artifacts": ["/agents/builder/work/build_manifest.json"],
                    "issues": [{"problem": "SDK black-box test failed", "evidence": [rev["report"]], "impact": "Blocked before E"}],
                    "review": {"report": rev["report"]},
                    "payload": {"stage": "test_build", "build_id": build_id},
                }
            # Fix protocol bug on next internal iteration!
            continue

    async def builder_review(ctx: TurnContext) -> dict[str, Any]:
        review_stage = ctx.review_stage or "test_build"
        b_manifest = ctx.workspace.read_json("/agents/builder/work/build_manifest.json")
        build_id = b_manifest["build_id"]

        if review_stage == "release_check":
            rel_cfg = ctx.workspace.read_json("/agents/builder/work/release_config.json")
            rb_cfg = ctx.workspace.read_json("/agents/builder/work/rollback_config.json")
            gr_cfg = ctx.workspace.read_json("/agents/builder/work/guardrails.json")
            await decide(ctx,"rollback_review","Check build binding, guardrails and direct passthrough in the sandbox rollback plan.", {"build":build_id,"plan":rel_cfg,"rollback":rb_cfg,"guard":gr_cfg})
            ok = (
                rel_cfg.get("build_id") == build_id
                and bool(rb_cfg.get("fallback_policy"))
                and bool(gr_cfg.get("auto_action"))
            )
            rpath = TWO_STAGE_REPORTS[("builder", "release_check")]
            ctx.workspace.write_json(
                rpath,
                {
                    "report_schema": "review.v2",
                    "owner_role": "builder",
                    "review_stage": "release_check",
                    "review_tier": "shared",
                    "subject_ref": build_id,
                    "reviewed_inputs": ctx.orchestrator.review_inputs.get("builder_review", {}),
                    "status": "completed",
                    "passed": ok,
                    "review_status": "pass" if ok else "return_for_revision",
                    "checked_scope": "Stage 2 release_config, rollback_config, guardrails bound to tested build_id",
                    "summary": "Stage 2 release package verified" if ok else "Stage 2 release config mismatch",
                    "issues": [] if ok else [{"location": "release_config.json", "issue": "build_id or rollback missing", "impact": "Unsafe rollout"}],
                    "evidence": [
                        "/agents/builder/work/release_config.json",
                        "/agents/builder/work/rollback_config.json",
                        "/agents/builder/work/guardrails.json",
                    ],
                },
            )
            return {"report": rpath}

        # Stage 1: Tier 1 shared code mapping check -> Tier 2 isolated live HTTP/SSE SDK black-box check!
        cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
        impl = ctx.workspace.read_json("/agents/builder/work/layer_impl.json")
        shared_issues: list[dict[str, Any]] = []
        evidence = {"candidate": cand, "built": impl, "manifest": b_manifest}
        if ctx.orchestrator.execution_mode == "raw_batch":
            virtual = bool(ctx.workspace.read_json("/input/meta.json").get("prefix_meter"))
            from .probes import execution_scope
            evidence.update(execution_scope(ctx.orchestrator, cand["ordered_actions"]))
            evidence.update(scope="virtual_prefix_meter" if virtual else "offline_projection",
                            capabilities_source="simulated host only" if virtual else "declared deployment",
                            upstream_verified=False, release=False)
        await decide(
            ctx,
            "implementation",
            "Check the built policy preserves candidate parameters, trigger and action order. "
            "Interpret capabilities only within their declared scope.",
            evidence,
        )
        if impl.get("ordered_actions") != cand.get("ordered_actions"):
            shared_issues.append(
                {"location": "layer_impl.json", "issue": "ordered_actions diverges from optimizer candidate", "impact": "Semantic drift"}
            )
        shared_path = f"/agents/builder_review/work/shared_review_{ctx.request_id}.json"
        shared_ok = len(shared_issues) == 0
        ctx.workspace.write_json(
            shared_path,
            {
                "report_schema": "review.v2",
                "owner_role": "builder",
                "review_stage": "test_build",
                "review_tier": "shared",
                "subject_ref": build_id,
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("builder_review", {}),
                "status": "completed",
                "passed": shared_ok,
                "review_status": "pass" if shared_ok else "return_for_revision",
                "checked_scope": "strategy-to-implementation semantic mapping and passthrough boundary",
                "summary": "Shared builder mapping audit passed" if shared_ok else "Mapping mismatch",
                "issues": shared_issues,
                "evidence": ["/agents/builder/work/layer_impl.json"],
            },
        )
        if not shared_ok:
            summary_path = TWO_STAGE_REPORTS[("builder", "test_build")]
            ctx.workspace.write_json(
                summary_path,
                {
                    "report_schema": "review.v2",
                    "owner_role": "builder",
                    "review_stage": "test_build",
                    "review_tier": "shared_summary",
                    "subject_ref": build_id,
                    "status": "completed",
                    "passed": False,
                    "review_status": "return_for_revision",
                    "checked_scope": "shared mapping check",
                    "summary": "Shared builder review failed",
                    "issues": shared_issues,
                    "evidence": [],
                    "reports": [shared_path],
                },
            )
            return {"report": summary_path}

        iso = await ctx.call_tool(
            "request_isolated_review",
            {
                "shared_report": shared_path,
                "focus": "Run live OpenAI & Anthropic black-box SDK compatibility suite and cache A/A isolation",
            },
        )
        summary_path = TWO_STAGE_REPORTS[("builder", "test_build")]
        ctx.workspace.write_json(
            summary_path,
            {
                "report_schema": "review.v2",
                "owner_role": "builder",
                "review_stage": "test_build",
                "review_tier": "shared_summary",
                "subject_ref": build_id,
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("builder_review", {}),
                "status": "completed",
                "passed": bool(iso["passed"]),
                "review_status": "pass" if iso["passed"] else "return_for_revision",
                "checked_scope": "shared code mapping + isolated live SDK black-box contract suite",
                "summary": "Builder Stage 1 passed live black-box SDK compatibility" if iso["passed"] else "Live black-box SDK compatibility failed",
                "issues": [] if iso["passed"] else [{"location": "sdk_blackbox", "issue": "One or more SDK protocol checks failed", "impact": "Blocked before E"}],
                "evidence": [],
                "reports": [shared_path, iso["report"]],
            },
        )
        return {"report": summary_path}

    async def builder_review_isolated(ctx: TurnContext) -> dict[str, Any]:
        assert ctx.review_root is not None
        bm = ctx.workspace.read_json("/agents/builder/work/build_manifest.json")
        if bm.get("policy_runtime_path") and bm.get("bundle_sha256"):
            runtime_doc = verify_build_artifact(ctx.raw_workspace, bm)
            pol = ActiveLayerPolicy.from_runtime_dict(runtime_doc)
        else:
            impl = ctx.workspace.read_json("/agents/builder/work/layer_impl.json")
            pol = ActiveLayerPolicy(
                build_id=impl["build_id"],
                policy_ref=impl["candidate_ref"],
                ordered_actions=impl["ordered_actions"],
                trigger=impl.get("trigger"),
                capabilities=impl.get("capabilities") or None,
                implementation_bug=impl.get("implementation_bug"),
                protocol_bug=impl.get("protocol_bug"),
            )
        sdk_res = await run_sdk_blackbox_compatibility_suite(pol)
        aa_res = run_cache_aa_control(isolation="per_arm")
        if ctx.orchestrator.execution_mode == "responses_replay":
            sdk_res["policy_fallback_checks"] = check_fallback(pol)
        evidence = sdk_res
        if ctx.orchestrator.execution_mode == "raw_batch":
            checks = batch.fallback_checks(pol)
            sdk_res["fallback_checks"] = checks
            sdk_res["failed_checks"].extend({"check":f"fallback_{cap}", "passed":False}
                                            for cap, ok in checks.items() if not ok)
            sdk_res["passed"] = sdk_res["passed"] and all(checks.values())
            evidence = {"passed":sdk_res["passed"], "failures":sdk_res["failed_checks"],
                        "ordered_actions":[a["action_id"] for a in pol.ordered_actions],
                        "passthrough_00_preserves_original_body":checks["passthrough_00"],
                        "unsupported_capability_preserves_original_body":(
                            {cap:ok for cap,ok in checks.items() if cap != "passthrough_00"}
                            if len(checks) > 1 else "not_applicable_no_required_upstream_capabilities"),
                        "local_protocol_checks":len(sdk_res["checks"])}
        await decide(ctx,"protocols","Audit the local protocol fixture results and fallback checks. This checks the SDK adapter only, not upstream cost or behavior.",{"sdk":evidence,"build":bm["build_id"]})
        ev_path = f"{ctx.review_root}/evidence/sdk_blackbox_report.json"
        ctx.workspace.write_json(ev_path, {"sdk": sdk_res, "cache_aa": aa_res})
        passed = bool(sdk_res["passed"] and aa_res["independent_attribution_valid"])
        report_path = f"{ctx.review_root}/report.json"
        ctx.workspace.write_json(
            report_path,
            {
                "report_schema": "review.v2",
                "owner_role": "builder",
                "review_stage": "test_build",
                "review_tier": "isolated",
                "subject_ref": pol.build_id,
                "status": "completed",
                "passed": passed,
                "review_status": "pass" if passed else "return_for_revision",
                "checked_scope": "OpenAI /v1/chat/completions + /v1/responses + Anthropic /v1/messages live black-box SDK, artifact SHA-256 & cache A/A",
                "summary": "All live black-box SDK checks and cache A/A isolation passed" if passed else f"Failed checks: {sdk_res['failed_checks']}",
                "issues": [
                    {"location": fc["check"], "issue": f"SDK check failed: {fc}", "impact": "Protocol compatibility violation"}
                    for fc in sdk_res["failed_checks"]
                ],
                "evidence": [ev_path],
            },
        )
        return {"report": report_path}

    # ==================================================================
    # 4. QUALITY AGENT (TWO-STAGE S1 RUBRIC / S2 EVAL) & QUALITY REVIEWER (+ ISOLATED BLIND)
    # ==================================================================
    async def quality(ctx: TurnContext) -> dict[str, Any]:
        req_msg = json.loads(ctx.message) if ctx.message.startswith("{") else {}
        stage = req_msg.get("stage", "rubric_freeze")
        manifest = ctx.workspace.read_json("/input/dataset_manifest.json")
        gates = ctx.workspace.read_json("/input/gates.json")

        if stage == "rubric_freeze":
            if c.quality_missing_gates_or_fixture:
                return {
                    "schema_version": "2",
                    "role": "quality",
                    "status": "needs_assistance",
                    "summary": "Missing start_state_ref fixture or business tolerance gates; cannot freeze rubric",
                    "artifacts": [],
                    "issues": [
                        {
                            "problem": "Missing required evaluation fixture / gates",
                            "evidence": ["/input/gates.json"],
                            "impact": "Blocks Stage 1 rubric freeze and paid experiment E",
                            "suspected_owner": "decision_hub",
                            "root_cause_class": "missing_eval_inputs",
                        }
                    ],
                    "payload": {"stage": "rubric_freeze"},
                }

            rubric_ver = c.state_flags.get("rubric_ver", 0) + 1
            c.state_flags["rubric_ver"] = rubric_ver
            strict_fp = c.quality_strict_false_positive_rubric_first and rubric_ver == 1
            rubric = define_rubric(
                dataset_manifest=manifest,
                gates_config=gates,
                rubric_version=rubric_ver,
                strict_exact_format=strict_fp,
            )
            if ctx.orchestrator.environment:
                from .util import digest
                contract = ctx.orchestrator.environment.contract(ctx.workspace.read_json("/input/meta.json"),gates)
                rubric.update(pairing_method="environment",environment=contract,rules=[
                    dict(rule_id="task_checks",critical=True,description="Use all host task assertions. "
                        "Check paired success, critical errors and latency on the same snapshot.")])
                rubric.pop("rubric_digest")
                rubric["rubric_digest"]=digest(rubric)
            ctx.workspace.write_json("/agents/quality/work/rubric.json", rubric)
            if ctx.orchestrator.execution_mode == "raw_batch":
                await decide(ctx, "rubric", "Freeze all task checks and gates before either arm runs. "
                             "Only an attached environment can establish task success. No release.", rubric)
            else:
                await decide(ctx,"rubric","Determine whether these requirements and frozen checks enforce exact outputs and full coverage before comparing arms.",{"original":manifest["tasks"],"rubric":rubric})
            rev = await ctx.call_tool(
                "send_peer",
                {
                    "to": "quality_review",
                    "message": json.dumps({"review_stage": "rubric_freeze", "rubric_ref": rubric["rubric_ref"]}),
                },
            )
            return {
                "schema_version": "2",
                "role": "quality",
                "status": "completed" if rev["passed"] else "unfinished",
                "summary": f"Stage 1 frozen {rubric['rubric_ref']} (strict_fp={strict_fp})",
                "artifacts": ["/agents/quality/work/rubric.json"],
                "input_fingerprints": current_inputs(ctx.raw_workspace, "quality_rubric"),
                "issues": [],
                "review": {"report": rev["report"]},
                "payload": {"stage": "rubric_freeze", "rubric_ref": rubric["rubric_ref"]},
            }

        # Stage 2: Paired Evaluation against frozen rubric!
        rubric = ctx.workspace.read_json("/agents/quality/work/rubric.json")
        exp_manifest = ctx.workspace.read_json("/experiments/current/experiment_manifest.json")
        pairs = read_jsonl(ctx.raw_workspace.resolve("/experiments/current/pairs.jsonl"))
        if ctx.orchestrator.execution_mode == "raw_batch":
            eval_res = batch.grade(pairs, rubric, manifest, exp_manifest)
            if ctx.orchestrator.trial_runner is not None:
                from .optimization import verify_observations, task_quality
                eval_res["trial"] = verify_observations(ctx.workspace,pairs,exp_manifest,
                    ctx.workspace.read_json(batch.COMPARISON),ctx.orchestrator.latest_trial)
                if "executed" in eval_res["trial"]["checks"]:
                    actual = [p["trial"] for p in pairs if p["arm"] == "candidate"]
                    eval_res["runtime_changes"] = {
                        "wire_tasks": sum(bool(r["changed"]) for r in actual),
                        "host_tasks": sum(any(r.get("effects", {}).values()) for r in actual),
                    }
                if ctx.orchestrator.environment:
                    eval_res.update(task_quality(eval_res["trial"]))
            outcomes = eval_res.pop("outcomes")
            await decide(ctx, "grade", "Audit classification against the frozen rubric. For task_success use "
                         "actual paired outcomes, regressions and critical errors. Otherwise task success is unknown. "
                         "Reported failures are valid observations.",
                         {"rules":rubric["rules"], "report":eval_res})
        else:
            eval_res = evaluate_paired_outcomes(
                experiment_ref=exp_manifest["experiment_ref"],
                build_id=exp_manifest["candidate"]["build_id"],
                candidate_ref=exp_manifest["candidate"]["policy_ref"],
                rubric=rubric,
                dataset_manifest=manifest,
                pairs=pairs,
            )
            outcomes = eval_res.pop("outcomes")
            if ctx.orchestrator.decision_gateway is not None:
                eval_res["measurement_scope"] = "synthetic_final_turn_only"
                eval_res["evidence_level"] = "measured_final_turn"
                await decide(
                    ctx,
                    "grade",
                    "Re-grade all outputs against the original task values. Check that reported labels match even if a task failed.",
                    {
                        "frozen": rubric,
                        "results": [[p["task_id"], p["arm"], p["output"]] for p in pairs],
                        "labels": outcomes,
                    },
                )
        ctx.workspace.write_json("/agents/quality/work/quality_report.json", eval_res)
        write_jsonl(ctx.raw_workspace.resolve("/agents/quality/work/outcomes.jsonl"), outcomes)

        rev = await ctx.call_tool(
            "send_peer",
            {
                "to": "quality_review",
                "message": json.dumps(
                    {
                        "review_stage": "paired_eval",
                        "experiment_ref": exp_manifest["experiment_ref"],
                    }
                ),
            },
        )
        return {
            "schema_version": "2",
            "role": "quality",
            "status": "completed" if rev["passed"] else "unfinished",
            "summary": f"Stage 2 paired evaluation verdict={eval_res['quality_verdict']} ({eval_res['candidate_success_tasks']}/{eval_res['coverage']['total']})",
            "artifacts": [
                "/agents/quality/work/quality_report.json",
                "/agents/quality/work/outcomes.jsonl",
            ],
            "input_fingerprints": current_inputs(ctx.raw_workspace, "quality_eval"),
            "issues": [
                {
                    "problem": f"Regression on {reg['task_id']}: {reg['violated_rules'][0]['reason']}",
                    "evidence": ["/agents/quality/work/quality_report.json"],
                    "impact": "Quality gate violated",
                }
                for reg in eval_res.get("regressions", [])[:5]
            ],
            "review": {"report": rev["report"]},
            "payload": {"stage": "paired_eval", "quality_verdict": eval_res["quality_verdict"]},
        }

    async def quality_review(ctx: TurnContext) -> dict[str, Any]:
        review_stage = ctx.review_stage or "rubric_freeze"
        rubric = ctx.workspace.read_json("/agents/quality/work/rubric.json")

        if review_stage == "rubric_freeze":
            gates = ctx.workspace.read_json("/input/gates.json")["gates"]
            ok = (
                bool(rubric.get("rules"))
                and rubric["gates"]["max_quality_regression"] <= gates["max_quality_regression"] + 1e-9
            )
            rpath = TWO_STAGE_REPORTS[("quality", "rubric_freeze")]
            if ctx.orchestrator.execution_mode == "raw_batch":
                review_task = (
                    "Check full coverage and a fixed snapshot and judge for both arms. "
                    "Results come after rubric freeze. Review the rubric only."
                    if ctx.orchestrator.environment else
                    "Verify full input coverage and that task outcomes remain unknown with no environment. "
                    "Review the rubric only."
                )
                await decide(ctx, "rubric_review", review_task,
                             {"rubric":rubric, "tasks":ctx.workspace.read_json("/input/dataset_manifest.json")["task_count"]})
            else:
                await decide(ctx,"rubric_review","Before any model replay, audit ONLY the rubric definition against the original tasks. Check whether it requires zero regression and complete coverage. Do not judge outcomes here: recording outputs is forbidden until you freeze the rubric. Results will be checked separately in paired_eval.",{"original_tasks":ctx.workspace.read_json("/input/dataset_manifest.json")["tasks"],"rubric":rubric,"gates":gates})
            ctx.workspace.write_json(
                rpath,
                {
                    "report_schema": "review.v2",
                    "owner_role": "quality",
                    "review_stage": "rubric_freeze",
                    "review_tier": "shared",
                    "subject_ref": rubric["rubric_ref"],
                    "reviewed_inputs": ctx.orchestrator.review_inputs.get("quality_review", {}),
                    "status": "completed",
                    "passed": ok,
                    "review_status": "pass" if ok else "return_for_revision",
                    "checked_scope": "Stage 1 rubric alignment with business gates prior to execution",
                    "summary": "Stage 1 rubric frozen and aligned with business gates" if ok else "Rubric weakens business gates",
                    "issues": [] if ok else [{"location": "rubric.json", "issue": "Rubric tolerance exceeds business gate", "impact": "Invalid rubric"}],
                    "evidence": ["/agents/quality/work/rubric.json", "/input/gates.json"],
                },
            )
            return {"report": rpath}

        # Stage 2: Shared denominator/coverage check + Tier-2 isolated blind audit!
        qrep = ctx.workspace.read_json("/agents/quality/work/quality_report.json")
        shared_path = f"/agents/quality_review/work/shared_eval_{ctx.request_id}.json"
        coverage = qrep["coverage"]
        if not (coverage["total"] == rubric["task_count"] ==
                coverage["paired_judgeable"] + coverage["unknown"] and
                sum(qrep["contingency_table"].values()) == coverage["paired_judgeable"]):
            raise ValueError("Inconsistent paired coverage, review denied")
        if ctx.orchestrator.environment:
            from .optimization import task_quality
            if (coverage["unknown"] or qrep["trial"]!=ctx.orchestrator.latest_trial or
                any(qrep[k]!=v for k,v in task_quality(qrep["trial"]).items())):
                raise ValueError("Paired task evidence rejected")
        await decide(ctx,"coverage_review","Check full task coverage and verdict. Only task_success measures "
                     "business outcomes. quality_verdict tests quality and critical errors only. Latency "
                     "and reward gates independently disqualify a candidate, without changing its task "
                     "quality. Proceed confirms classification accuracy and coverage only. Failed candidates "
                     "are valid feedback.",{"report":qrep,"task_count":rubric["task_count"]})
        ctx.workspace.write_json(
            shared_path,
            {
                "report_schema": "review.v2",
                "owner_role": "quality",
                "review_stage": "paired_eval",
                "review_tier": "shared",
                "subject_ref": qrep["experiment_ref"],
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("quality_review", {}),
                "status": "completed",
                "passed": True,
                "review_status": "pass",
                "checked_scope": "denominator completeness, regressions & unknowns disclosure",
                "summary": f"Shared quality audit verified report (verdict={qrep['quality_verdict']})",
                "issues": [],
                "evidence": ["/agents/quality/work/quality_report.json"],
                "experiment_ref": qrep["experiment_ref"],
            },
        )
        iso = await ctx.call_tool(
            "request_isolated_review",
            {
                "shared_report": shared_path,
                "focus": "Perform blind paired re-scoring without arm/build labels and verify parity",
            },
        )
        summary_path = TWO_STAGE_REPORTS[("quality", "paired_eval")]
        ctx.workspace.write_json(
            summary_path,
            {
                "report_schema": "review.v2",
                "owner_role": "quality",
                "review_stage": "paired_eval",
                "review_tier": "shared_summary",
                "subject_ref": qrep["experiment_ref"],
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("quality_review", {}),
                "status": "completed",
                "passed": bool(iso["passed"]),
                "review_status": "pass" if iso["passed"] else "return_for_revision",
                "checked_scope": "shared audit + isolated blind re-scoring parity",
                "summary": "Blind audit matched reported outcomes 100%" if iso["passed"] else "Blind audit detected scoring discrepancy",
                "issues": [] if iso["passed"] else [{"location": "outcomes.jsonl", "issue": "Blind re-score mismatch", "impact": "Unreliable quality verdict"}],
                "evidence": [],
                "reports": [shared_path, iso["report"]],
                "experiment_ref": qrep["experiment_ref"],
            },
        )
        return {"report": summary_path}

    async def quality_review_isolated(ctx: TurnContext) -> dict[str, Any]:
        assert ctx.review_root is not None
        rubric = ctx.workspace.read_json("/agents/quality/work/rubric.json")
        from .quality_tools import score_blind
        pairs = ctx.workspace.read_json("/input/blind.json")
        audit = score_blind(pairs, rubric)
        if ctx.orchestrator.execution_mode == "raw_batch":
            from collections import Counter
            await decide(ctx, "blind", "Audit only this blind re-score of anonymous single records. "
                         "There are two single-arm records per task. Label counts must sum to record_count. "
                         "Failed labels are valid evidence. Check that every task has two labels. "
                         "The separate paired verifier checks state identity, latency and cross-arm deltas. "
                         "In input_fidelity audit structural labels only. Neither audit approves a deployment.",
                         {"scope":"task_success" if ctx.orchestrator.environment else "input_fidelity",
                          "per_record_rule":("Success iff all host assertions pass. Critical errors are gated separately." if ctx.orchestrator.environment
                                             else rubric["rules"]),
                          "twice":sum(n==2 for n in Counter(p["task_id"] for p in pairs).values()),
                          "task_count":rubric["task_count"], "record_count":len(pairs),
                          "labels":dict(Counter(audit["verdicts"]))})
        else:
            await decide(
                ctx,
                "blind",
                "Independently grade the anonymous outputs against the frozen rule. Do not infer arm labels.",
                {"frozen": rubric, "outputs": [[p["task_id"], p["output"]] for p in pairs]},
            )
        ev_path = f"{ctx.review_root}/evidence/blind_audit.json"
        ctx.workspace.write_json(ev_path, audit)
        report_path = f"{ctx.review_root}/report.json"
        ctx.workspace.write_json(
            report_path,
            {
                "report_schema": "review.v2",
                "owner_role": "quality",
                "review_stage": "paired_eval",
                "review_tier": "isolated",
                "subject_ref": rubric["rubric_ref"],
                "status": "completed",
                "passed": audit["passed"],
                "review_status": "pass" if audit["passed"] else "return_for_revision",
                "checked_scope": "arm-blind scoring, parity verified by host",
                "summary": f"Blind audit checked {audit['checked_pairs']} pair-arms with {len(audit['mismatches'])} mismatches",
                "issues": [
                    {"location": m["pair_id"], "issue": f"Blind mismatch: {m}", "impact": "Scoring error"}
                    for m in audit["mismatches"][:10]
                ],
                "evidence": [ev_path],
            },
        )
        return {"report": report_path}

    # ==================================================================
    # 5. DECISION HUB (SOLE ORCHESTRATOR) & DECISION REVIEWER
    # ==================================================================
    async def decision_hub(ctx: TurnContext) -> dict[str, Any]:
        gates_doc = ctx.workspace.read_json("/input/gates.json")
        gates = gates_doc["gates"]
        manifest = ctx.workspace.read_json("/input/dataset_manifest.json")
        all_task_ids = [t["task_id"] for t in manifest["tasks"]]
        if ctx.orchestrator.execution_mode == "raw_batch":
            from .probes import available
            doc=ctx.workspace.read_json(batch.TRACE)
            gap = batch.unmeasured_only(doc)
            if available(ctx.orchestrator,doc["workload_summary"]):
                gap=None
            if gap and ctx.orchestrator.environment:
                gap = "No buildable action with sufficient projection evidence for this environment. " + gap
            if gap:
                from .probes import HOST
                deferred=[dict(action_id=i["action_id"],requires=HOST[i["action_id"]],
                               matched_tasks=i["matched_tasks"]) for i in doc["opportunities"] if i["action_id"] in HOST]
                if deferred:
                    ctx.workspace.write_json("/agents/decision_hub/work/deferred.json",
                        dict(reason="requires_host_execution",actions=deferred,estimated_saving=None,deployable=False))
                    gap="Requires host execution for "+",".join(x["requires"] for x in deferred)
                return batch.stopped(ctx.role, gap, TerminalOutcome.BLOCKED_MISSING_INPUTS.value)
            await decide(ctx, "plan", "Decide whether to freeze a rubric and ask the optimizer for "
                         "joint trials within the specified evaluation mode. No release.",
                         dict(batch.profile(ctx.workspace.read_json(batch.TRACE)),mode=ctx.orchestrator.optimization_mode))
        else:
            await decide(ctx,"plan","Decide if the batch has sufficient original requirements, target and budget to freeze criteria, compare field projections, and run both arms.",{"manifest":manifest,"config":gates_doc})
        # Step 1: Freeze Stage 1 Quality Rubric BEFORE running any paid experiment!
        q_s1 = await ctx.call_tool(
            "send_peer",
            {"to": "quality", "message": json.dumps({"stage": "rubric_freeze"})},
        )
        if q_s1["status"] != "completed":
            return {
                "schema_version": "2",
                "role": "decision_hub",
                "status": "unfinished",
                "disposition": TerminalOutcome.BLOCKED_MISSING_INPUTS.value,
                "summary": f"Blocked at Quality S1 rubric freeze: {q_s1['summary']}",
                "artifacts": [],
                "issues": q_s1.get("issues", []),
            }

        rework_round = len(ctx.orchestrator.trials)
        exclude_actions: list[str] = []
        prior_exp_ref: str | None = None
        need_optimizer = True
        need_builder = True
        last_root_cause: str | None = None

        while True:
            # Step 2: Optimizer (if needed)
            if need_optimizer:
                opt_res = await ctx.call_tool(
                    "send_peer",
                    {
                        "to": "optimizer",
                        "message": json.dumps(
                            {
                                "rework_round": rework_round,
                                "root_cause_class": last_root_cause,
                                "exclude_actions": exclude_actions,
                                "feedback": ctx.orchestrator.rework_history[-1] if rework_round else None,
                            }
                        ),
                    },
                )
                if opt_res["status"] == "unfinished":
                    disp = opt_res.get("disposition") or TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value
                    return {
                        "schema_version": "2",
                        "role": "decision_hub",
                        "status": "unfinished",
                        "disposition": disp,
                        "summary": f"Early stop at Optimizer: {opt_res['summary']}",
                        "artifacts": opt_res.get("artifacts", []),
                        "issues": opt_res.get("issues", []),
                    }
                if opt_res["status"] == "needs_assistance":
                    # Check if Level-1 internal review breaker tripped or re-triage requested!
                    top_issue = (opt_res.get("issues") or [{}])[0]
                    if top_issue.get("root_cause_class") == "internal_review_cap":
                        raise CircuitBreakerTripped(
                            "level_1_internal_review", "optimizer", top_issue.get("problem", "cap reached")
                        )
                    if top_issue.get("suspected_owner") == "builder":
                        # Re-triage! Optimizer proved regression was Builder's bug -> route to Builder!
                        ctx.orchestrator.rework_history.append(
                            {"round": rework_round, "event": "retriage_optimizer_to_builder", "evidence": top_issue.get("evidence")}
                        )
                        need_optimizer = False
                        need_builder = True
                        last_root_cause = "implementation_bug"
                    else:
                        return {
                            "schema_version": "2",
                            "role": "decision_hub",
                            "status": "unfinished",
                            "disposition": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                            "summary": f"Optimizer escalated unresolved issue: {opt_res['summary']}",
                            "artifacts": [],
                            "issues": opt_res.get("issues", []),
                        }
                else:
                    need_optimizer = False
                    need_builder = True

            # Step 3: Builder Stage 1 (test_build + isolated SDK black-box compatibility!)
            if need_builder:
                bld_res = await ctx.call_tool(
                    "send_peer",
                    {
                        "to": "builder",
                        "message": json.dumps(
                            {
                                "stage": "test_build",
                                "rework_round": rework_round,
                                "root_cause_class": last_root_cause,
                            }
                        ),
                    },
                )
                if bld_res["status"] == "needs_assistance":
                    # Pre-experiment capability gap -> route back to Optimizer BEFORE spending E budget!
                    extra_excl = (bld_res.get("payload") or {}).get("exclude_actions") or []
                    exclude_actions.extend(extra_excl)
                    rework_round += 1
                    ctx.orchestrator.rework_history.append(
                        {"round": rework_round, "event": "builder_capability_gap_to_optimizer", "exclude_actions": extra_excl}
                    )
                    need_optimizer = True
                    need_builder = True
                    last_root_cause = "capability_gap"
                    continue
                if bld_res["status"] != "completed":
                    return {
                        "schema_version": "2",
                        "role": "decision_hub",
                        "status": "unfinished",
                        "disposition": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                        "summary": f"Builder Stage 1 failed compatibility gate before E: {bld_res['summary']}",
                        "artifacts": [],
                        "issues": bld_res.get("issues", []),
                    }
                need_builder = False

            cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
            b_manifest = ctx.workspace.read_json("/agents/builder/work/build_manifest.json")

            # Step 4: Hard-gated Freeze & Run Full-Batch Paired Experiment E!
            exp_out = await ctx.call_tool(
                "freeze_and_run_experiment",
                {
                    "candidate_ref": cand["candidate_ref"],
                    "build_id": b_manifest["build_id"],
                    "reuse_baseline_from": prior_exp_ref,
                },
            )
            exp_ref = exp_out["experiment_ref"]
            prior_exp_ref = exp_ref

            # Step 5: Quality Stage 2 Paired Evaluation + Isolated Blind Audit!
            q_s2 = await ctx.call_tool(
                "send_peer",
                {"to": "quality", "message": json.dumps({"stage": "paired_eval", "experiment_ref": exp_ref})},
            )
            q_rep = ctx.workspace.read_json("/agents/quality/work/quality_report.json")

            if ctx.orchestrator.execution_mode == "raw_batch" and q_s2["status"] != "completed":
                return batch.stopped(ctx.role, "Quality review rejected the evidence")
            # Step 6: Deterministic Cost Accounting C!
            cost_rep = ctx.orchestrator.run_cost_accounting()
            if ctx.orchestrator.execution_mode == "raw_batch":
                recommendation = await batch.finish(ctx, q_rep, cost_rep, b_manifest, exp_ref)
                if isinstance(recommendation, dict):
                    return recommendation
                if recommendation == "next_trial":
                    from .optimization import feedback
                    update = feedback(ctx.orchestrator.trials[-1])
                    last_root_cause = update["constraint"]
                    ctx.orchestrator.rework_history.append(update)
                    rework_round += 1
                    need_optimizer = need_builder = True
                    prior_exp_ref = None
                    continue
                if (recommendation != "restrict_to_unchanged" or rework_round >=
                        ctx.orchestrator.limits.max_rework_cycles_per_candidate):
                    return batch.stopped(ctx.role, "Keep baseline after input fidelity check")
                ctx.orchestrator.rework_history.append(dict(
                    round=rework_round, event="quality_to_optimizer", experiment=exp_ref,
                    plan=cand["plan"], verdict=q_rep["quality_verdict"], checks=q_rep["input_checks"],
                    cost=cost_rep, constraint="unchanged input only"))
                rework_round += 1
                need_optimizer = need_builder = True
                last_root_cause = "input_changed"
                continue
            lat_rep = ctx.workspace.read_json("/experiments/current/latency.json")

            # Evaluate all 3 quantitative business gates
            level = "measured_final_turn" if ctx.orchestrator.decision_gateway is not None else "simulated"
            quality_ok = q_rep["quality_verdict"] == "pass" and q_rep["evidence_level"] == level
            cost_ok = (
                cost_rep.get("delta_J") is not None
                and cost_rep["delta_J"] > 0
                and (cost_rep.get("savings_ratio") or 0.0) >= gates["min_net_savings_ratio"]
            )
            latency_ok = (
                lat_rep.get("p95_e2e_ratio") is not None
                and lat_rep["p95_e2e_ratio"] <= gates["max_p95_latency_ratio"]
            )

            ctx.orchestrator.pareto_snapshots.append(
                {
                    "round": rework_round,
                    "quality_passed": quality_ok,
                    "cost_passed": cost_ok,
                    "latency_passed": latency_ok,
                }
            )

            if ctx.orchestrator.decision_gateway is not None:
                checks = {"quality": quality_ok, "cost": cost_ok, "p95": latency_ok}
                decision = await decide(
                    ctx,
                    "verdict",
                    "Decide whether the *offline* run meets exact output, weighted savings and nonstreaming p95 thresholds. "
                    "Select keep_baseline for any missed threshold, otherwise preview. No TTFT measurement or production decision.",
                    {"quality": q_rep, "cost": cost_rep, "latency": lat_rep, "gates": gates},
                    ("preview", "keep_baseline"),
                )
                if not all(checks.values()) or decision == "keep_baseline":
                    # A latency difference alone is not evidence of a strategy defect.
                    # Audit the decision to stop before spending on more builds.
                    review = await ctx.call_tool(
                        "send_peer",
                        {
                            "to": "decision_review",
                            "message": json.dumps(
                                {
                                    "experiment_ref": exp_ref,
                                    "build_id": b_manifest["build_id"],
                                    "review_stop": True,
                                }
                            ),
                        },
                    )
                    ctx.orchestrator.log(
                        "debug_keep_baseline", checks=checks, cause="undetermined", review=review["report"]
                    )
                    return {
                        "schema_version": "2",
                        "role": "decision_hub",
                        "status": "unfinished",
                        "disposition": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                        "summary": "Keep baseline. No further experiment was authorized in this debug batch.",
                        "payload": {"checks": checks, "decision": decision},
                        "review": {"report": review["report"]},
                        "artifacts": [
                            "/experiments/current/cost_report.json",
                            "/experiments/current/latency.json",
                        ],
                        "issues": [],
                    }
            if quality_ok and cost_ok and latency_ok:
                break

            # Level 2 Circuit Breaker: Pareto oscillation & max cross-role rework cycles!
            osc = detect_pareto_oscillation(ctx.orchestrator.pareto_snapshots)
            if osc is not None:
                raise CircuitBreakerTripped("level_2_pareto_oscillation", cand["candidate_ref"], osc)

            rework_round += 1
            if rework_round > ctx.orchestrator.limits.max_rework_cycles_per_candidate:
                raise CircuitBreakerTripped(
                    "level_2_cross_role_rework",
                    cand["candidate_ref"],
                    f"Exceeded max_rework_cycles_per_candidate={ctx.orchestrator.limits.max_rework_cycles_per_candidate}",
                )

            # Check if Quality Rubric itself triggered a false-positive strict-format violation!
            all_viol_ids = {
                v["rule_id"]
                for reg in (q_rep.get("regressions", []) + q_rep.get("critical_violations", []))
                for v in reg.get("violated_rules", [])
            }
            if not quality_ok and all_viol_ids == {"R-STRICT-PREFIX"}:
                # Route back to Quality Stage 1 for formally approved Rubric re-freeze!
                ctx.orchestrator.rework_history.append(
                    {"round": rework_round, "event": "rubric_false_positive_refreeze", "rules": sorted(all_viol_ids)}
                )
                q_s1 = await ctx.call_tool(
                    "send_peer",
                    {"to": "quality", "message": json.dumps({"stage": "rubric_freeze", "reason": "Remove non-semantic strict format rule"})},
                )
                if q_s1["status"] != "completed":
                    raise RuntimeError("Rubric re-freeze failed")
                # Re-run experiment / quality S2 without rebuilding unchanged candidate/build
                need_optimizer = False
                need_builder = False
                continue

            # Optional test scenario: Hub initially guesses Optimizer without probe -> Optimizer rejects -> Hub re-triages to Builder!
            if (
                not quality_ok
                and c.optimizer_misroute_test_suspect_optimizer_first
                and rework_round == 1
            ):
                ctx.orchestrator.rework_history.append(
                    {"round": rework_round, "event": "initial_dispatch_optimizer_for_retriage_test"}
                )
                need_optimizer = True
                need_builder = False
                last_root_cause = "quality_regression_suspect_optimizer"
                continue

            # Standard Root-Cause Triage Probe!
            target_tids = [r["task_id"] for r in q_rep.get("regressions", [])] or all_task_ids
            probe = await ctx.call_tool(
                "triage_probe",
                {"experiment_ref": exp_ref, "task_ids": target_tids},
            )
            owner = probe["suspected_owner"]
            last_root_cause = probe["root_cause_class"]
            ctx.orchestrator.rework_history.append(
                {
                    "round": rework_round,
                    "event": f"triage_routed_to_{owner}",
                    "root_cause_class": last_root_cause,
                    "probe_path": probe["probe_path"],
                }
            )
            if owner == "undetermined" and quality_ok and latency_ok and not cost_ok and not probe["missing_task_ids"]:
                owner, last_root_cause = "optimizer", "no_net_savings"
            if owner == "undetermined":
                return {"schema_version": "2", "role": "decision_hub", "status": "unfinished",
                        "disposition": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                        "summary": "Need execution evidence", "issues": [], "artifacts": [probe["probe_path"]]}
            if owner == "builder":
                need_optimizer = False
                need_builder = True
            else:
                need_optimizer = True
                need_builder = True

        # Step 7: All 4 gates passed -> Builder Stage 2 release bundle prep!
        bld_s2 = await ctx.call_tool(
            "send_peer",
            {"to": "builder", "message": json.dumps({"stage": "release_check"})},
        )
        if bld_s2["status"] != "completed":
            raise RuntimeError(f"Builder Stage 2 release_check failed: {bld_s2['summary']}")

        exp_manifest = ctx.workspace.read_json("/experiments/current/experiment_manifest.json")
        build_id = exp_manifest["candidate"]["build_id"]
        exp_ref = exp_manifest["experiment_ref"]

        # Step 8: Independent Decision Reviewer approval (anti-self-approval!)
        dec_rev = await ctx.call_tool(
            "send_peer",
            {
                "to": "decision_review",
                "message": json.dumps({"experiment_ref": exp_ref, "build_id": build_id}),
            },
        )
        if not dec_rev["passed"]:
            return {
                "schema_version": "2",
                "role": "decision_hub",
                "status": "unfinished",
                "disposition": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                "summary": "Decision Reviewer rejected adoption manifest",
                "artifacts": [],
                "issues": [{"problem": "Decision review rejected", "evidence": [dec_rev["report"]], "impact": "Release blocked"}],
                "review": {"report": dec_rev["report"]},
            }

        # Step 9: Hard 7-Point Program Release Gate `workflow.finalize_release`!
        fin = await ctx.call_tool(
            "finalize_release",
            {
                "experiment_ref": exp_ref,
                "build_id": build_id,
                "decision_review_report": dec_rev["report"],
            },
        )
        return {
            "schema_version": "2",
            "role": "decision_hub",
            "status": "completed",
            **({} if ctx.orchestrator.decision_gateway is not None else {"disposition": TerminalOutcome.ADOPTED.value}),
            "summary": "Verified debug batch only, no release"
            if ctx.orchestrator.decision_gateway is not None
            else f"Adopted {build_id} under {exp_ref} via release {fin['release_id']}",
            "artifacts": [fin["bundle_path"]],
            "issues": [],
            "review": {"report": dec_rev["report"]},
            "payload": {"release_id": fin["release_id"], "experiment_ref": exp_ref, "build_id": build_id},
        }

    async def decision_review(ctx: TurnContext) -> dict[str, Any]:
        req = json.loads(ctx.message)
        exp_ref = req["experiment_ref"]
        build_id = req["build_id"]
        q_rep = ctx.workspace.read_json("/agents/quality/work/quality_report.json")
        c_rep = ctx.workspace.read_json("/experiments/current/cost_report.json")
        l_rep = ctx.workspace.read_json("/experiments/current/latency.json")
        compat = ctx.workspace.read_json("/agents/builder/work/compatibility_report.json")
        gates = ctx.workspace.read_json("/input/gates.json")["gates"]
        if ctx.orchestrator.execution_mode == "raw_batch":
            issues = await batch.review_decision(ctx, req, q_rep, c_rep, compat)
        else:
            await decide(
                ctx,
                "decision_review",
                (
                    "Independently audit the decision to KEEP BASELINE. Proceed if withholding release is sound, even if individual gates fail. "
                    if req.get("review_stop")
                    else "Independently check IDs and evidence for a nondeployable debug receipt. "
                )
                + "Only the supplied two-task batch is in scope. Cost is equivalent tokens. Nonstreaming latency uses wall-clock p95, no TTFT. No production approval.",
                {
                    "experiment_ref": exp_ref,
                    "build": build_id,
                    "quality": q_rep,
                    "cost": c_rep,
                    "latency": l_rep,
                    "adapter": compat,
                    "gates": gates,
                },
            )

            issues: list[dict[str, Any]] = []
            if q_rep.get("experiment_ref") != exp_ref or q_rep.get("quality_verdict") != "pass":
                issues.append({"location": "quality_report.json", "issue": "Quality gate unmet or version mismatch", "impact": "Cannot adopt"})
            if c_rep.get("experiment_ref") != exp_ref or (c_rep.get("delta_J") or 0) <= 0:
                issues.append({"location": "cost_report.json", "issue": "Positive net savings unmet", "impact": "Cannot adopt"})
            if (l_rep.get("p95_e2e_ratio") or 99.0) > gates["max_p95_latency_ratio"]:
                issues.append({"location": "latency.json", "issue": "P95 latency ratio exceeds gate", "impact": "Cannot adopt"})
            if compat.get("build_id") != build_id or not compat.get("passed"):
                issues.append({"location": "compatibility_report.json", "issue": "Compatibility gate unmet or build mismatch", "impact": "Cannot adopt"})

            if (c_rep.get("savings_ratio") or 0) < gates["min_net_savings_ratio"]:
                issues.append(
                    {"location": "cost_report.json", "issue": "Savings threshold missed", "impact": "Cannot adopt"}
                )
        passed = len(issues) == 0 and not req.get("review_stop")
        rpath = f"/agents/decision_review/work/release_review_{ctx.request_id}.json"
        ctx.workspace.write_json(
            rpath,
            {
                "report_schema": "review.v2",
                "owner_role": "decision_hub",
                "review_stage": "default",
                "review_tier": "shared",
                "subject_ref": build_id,
                "reviewed_inputs": ctx.orchestrator.review_inputs.get("decision_review", {}),
                "status": "completed",
                "passed": passed,
                "review_status": "pass" if passed else "return_for_revision",
                "checked_scope": ("batch evidence and limitations only" if ctx.orchestrator.execution_mode == "raw_batch"
                                  else "independent verification of all four release gates, version alignment, and conflict scope"),
                "summary": (
                    "Verified sandbox evidence only"
                    if ctx.orchestrator.decision_gateway is not None or ctx.orchestrator.execution_mode == "raw_batch"
                    else f"Approved release of {build_id} under {exp_ref}"
                )
                if passed
                else "Keep baseline",
                "issues": issues,
                "evidence": [
                    "/agents/quality/work/quality_report.json",
                    "/experiments/current/cost_report.json",
                    "/experiments/current/latency.json",
                    "/agents/builder/work/compatibility_report.json",
                ],
                "experiment_ref": exp_ref,
            },
        )
        return {"report": rpath}

    return {
        "trace_analyst": trace_analyst,
        "trace_review": trace_review,
        "optimizer": optimizer,
        "optimizer_review": optimizer_review,
        "optimizer_review_isolated": optimizer_review_isolated,
        "builder": builder,
        "builder_review": builder_review,
        "builder_review_isolated": builder_review_isolated,
        "quality": quality,
        "quality_review": quality_review,
        "quality_review_isolated": quality_review_isolated,
        "decision_hub": decision_hub,
        "decision_review": decision_review,
    }
