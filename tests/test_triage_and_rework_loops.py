"""End-to-end tests exercising EVERY rework loop, root-cause triage route, early exit, and re-triage rejection."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_cost_layer.agents import AgentBehaviorConfig, build_default_handlers
from agent_cost_layer.importer import ImportValidationError, import_batch
from agent_cost_layer.limits import TerminalOutcome
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from conftest import default_business_config, default_meta_records, make_bill_traces, make_prefix_traces


def test_import_rejects_missing_task_attribution_and_recovers_after_reimport(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers())
    bad_traces = [{"request_id": "r1", "messages": [{"role": "user", "content": "hi"}]}]  # no task_id!
    with pytest.raises(ImportValidationError, match="task_id"):
        import_batch(orch.workspace, raw_traces=bad_traces, business_config=default_business_config())

    # After fixing source data and re-importing, dataset_ref is created cleanly
    res = import_batch(orch.workspace, raw_traces=make_prefix_traces(2, 2), business_config=default_business_config())
    assert res.task_count == 2
    assert res.dataset_ref.startswith("traces@1:")


@pytest.mark.asyncio
async def test_no_seed_verified_by_trace_review_exits_cleanly(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers())
    # Single short request with zero prefix repetition, zero long tool output, zero fixed first step
    minimal = [
        {
            "task_id": "t-1",
            "request_id": "r-1",
            "turn": 0,
            "messages": [{"role": "user", "content": "hello"}],
        }
    ]
    import_batch(orch.workspace, raw_traces=minimal, business_config=default_business_config())
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.KEEP_BASELINE_NO_OPPORTUNITY.value
    assert orch.approved("trace_analyst") is True


@pytest.mark.asyncio
async def test_optimizer_negative_roi_early_stops_before_builder_and_experiment(tmp_path: Path):
    cfg = AgentBehaviorConfig(optimizer_force_negative_roi=True)
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value
    # Zero experiment spend & builder was never even called!
    assert orch.budgets.experiment_spend_used == 0.0
    assert not orch.workspace.exists("/experiments/current/experiment_manifest.json")


@pytest.mark.asyncio
async def test_builder_capability_gap_returns_needs_assistance_to_optimizer_before_E(tmp_path: Path):
    cfg = AgentBehaviorConfig(builder_fail_capability_gap=True)
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(e["event"] == "builder_capability_gap_to_optimizer" for e in orch.rework_history)


@pytest.mark.asyncio
async def test_builder_protocol_bug_caught_by_isolated_sdk_review_and_fixed_before_E(tmp_path: Path):
    cfg = AgentBehaviorConfig(builder_initial_protocol_bug="duplicate_sse_chunk")
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    # Build-01 failed live isolated SDK black-box check; Build-02 fixed it BEFORE Experiment E ever ran!
    assert out["release_bundle"]["build_id"] == "build-02"
    assert len(orch.prior_experiments) == 1  # Only ran paid E ONCE on the clean build!


@pytest.mark.asyncio
async def test_quality_regression_from_optimizer_strategy_triaged_and_reworked(tmp_path: Path):
    cfg = AgentBehaviorConfig(optimizer_force_aggressive_compaction_first=True)
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(5, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(
        e["event"] == "triage_routed_to_optimizer" and e["root_cause_class"] == "strategy_information_loss"
        for e in orch.rework_history
    )
    # Round 2 safely reused baseline arm from Round 1!
    exp_manifest = orch.workspace.read_json("/experiments/current/experiment_manifest.json")
    assert exp_manifest.get("reuse_from", {}).get("eligible_arms") == ["baseline"]


@pytest.mark.asyncio
async def test_quality_regression_from_builder_bug_misrouted_to_optimizer_retriaged_to_builder(tmp_path: Path):
    """Full Re-triage test: Builder corrupts tool result -> Hub blames Optimizer -> Optimizer proves canonical OK -> Hub routes to Builder -> Fixed & Adopted!"""
    cfg = AgentBehaviorConfig(
        builder_initial_impl_bug="corrupt_latest_tool_result",
        optimizer_misroute_test_suspect_optimizer_first=True,
    )
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    # Give traces with long tool outputs so action 13 triggers the builder bug path if chosen, or use prefix traces
    # Inject a custom optimizer candidate using action 13 + 03 cleanly
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    # Force action 13 to be included safely (keep_latest_non_empty=True so canonical preserves probe while builder bug corrupts it)
    handlers = build_default_handlers(cfg)
    orig_opt = handlers["optimizer"]

    async def safe_compaction_opt(ctx):
        res = await orig_opt(ctx)
        if res.get("status") == "completed":
            cand = ctx.workspace.read_json("/agents/optimizer/work/candidate.json")
            if not any(a["action_id"] == "15" for a in cand["ordered_actions"]):
                cand["ordered_actions"] = [
                    {"action_id": "15", "params": {"threshold_tokens": 512, "head_tokens": 256, "tail_tokens": 256, "keep_latest_non_empty": True}},
                    {"action_id": "03", "params": {"exact_prefix": True}},
                ]
                ctx.workspace.write_json("/agents/optimizer/work/candidate.json", cand)
                # Recompute the new intervention and its removal effects before requesting approval.
                from agent_cost_layer.actions import common_capabilities
                from agent_cost_layer.experiment import ReplaySearch
                from agent_cost_layer.util import read_jsonl
                meta = ctx.workspace.read_json("/input/meta.json")
                search = ReplaySearch(read_jsonl(ctx.raw_workspace.resolve("/input/raw_traces.jsonl")),
                                      common_capabilities(meta), cand.get("trigger"),
                                      weights=meta["offline_weights"], baseline=meta["baseline_actions"])
                path = "/agents/optimizer/work/replay_comparison.json"
                report = ctx.workspace.read_json(path)
                report.update(search.comparison(cand["ordered_actions"]))
                report["unique_replays"] = len(search.results)
                ctx.workspace.write_json(path, report)
                # Re-run optimizer review on updated candidate so fingerprints stay approved!
                rev = await ctx.call_tool(
                    "send_peer",
                    {"to": "optimizer_review", "message": '{"review_stage":"default"}'},
                )
                assert rev["passed"]
                res["review"] = {"report": rev["report"]}
        return res

    handlers["optimizer"] = safe_compaction_opt
    orch.handlers = handlers

    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    events = [e["event"] for e in orch.rework_history]
    assert "initial_dispatch_optimizer_for_retriage_test" in events
    assert "retriage_optimizer_to_builder" in events


@pytest.mark.asyncio
async def test_cost_divergence_from_builder_cache_key_drift_triaged_to_builder(tmp_path: Path):
    cfg = AgentBehaviorConfig(builder_initial_impl_bug="cache_key_drift")
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(5, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(
        e["event"] == "triage_routed_to_builder" and e["root_cause_class"] == "cache_key_drift"
        for e in orch.rework_history
    )


@pytest.mark.asyncio
async def test_latency_over_budget_triaged_distinguishing_builder_proxy_vs_optimizer_strategy(tmp_path: Path):
    # Case A: Builder proxy overhead causes P95 violation -> routed to builder!
    cfg_b = AgentBehaviorConfig(builder_initial_extra_proxy_latency_ms=350.0)
    orch_b = CostLayerOrchestrator(tmp_path / "run_b", handlers=build_default_handlers(cfg_b))
    import_batch(
        orch_b.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out_b = await orch_b.run()
    assert out_b["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(
        e["event"] == "triage_routed_to_builder" and e["root_cause_class"] == "proxy_latency_overhead"
        for e in orch_b.rework_history
    )

    # Case B: Optimizer extra strategy latency causes P95 violation -> routed to optimizer!
    cfg_o = AgentBehaviorConfig(optimizer_initial_strategy_latency_ms=400.0)
    orch_o = CostLayerOrchestrator(tmp_path / "run_o", handlers=build_default_handlers(cfg_o))
    import_batch(
        orch_o.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out_o = await orch_o.run()
    assert out_o["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(
        e["event"] == "triage_routed_to_optimizer" and e["root_cause_class"] == "strategy_latency_regression"
        for e in orch_o.rework_history
    )


@pytest.mark.asyncio
async def test_rubric_false_positive_triggers_formal_s1_refreeze_and_passes(tmp_path: Path):
    cfg = AgentBehaviorConfig(quality_strict_false_positive_rubric_first=True)
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(e["event"] == "rubric_false_positive_refreeze" for e in orch.rework_history)
    # Rubric version incremented from @1 to @2 after formal S1 re-freeze
    rubric = orch.workspace.read_json("/agents/quality/work/rubric.json")
    assert rubric["rubric_ref"] == "rubric/batch@2"


@pytest.mark.asyncio
async def test_quality_s1_missing_fixture_blocks_before_experiment_and_exits_cleanly(tmp_path: Path):
    cfg = AgentBehaviorConfig(quality_missing_gates_or_fixture=True)
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers(cfg))
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 2),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.BLOCKED_MISSING_INPUTS.value
    assert orch.budgets.experiment_spend_used == 0.0
