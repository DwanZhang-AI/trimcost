"""Tests for 4-class error taxonomy, gateway retry & 413 compaction, matched checkpoints & resume, and 3-level breakers."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_cost_layer.agents import AgentBehaviorConfig, build_default_handlers
from agent_cost_layer.importer import import_batch
from agent_cost_layer.limits import RunLimits, TerminalOutcome, detect_pareto_oscillation
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.recovery import (
    CheckpointStore,
    ContextTooLargeError,
    RequestRetryPolicy,
    SandboxLost,
    ServiceScriptFailed,
    TransientModelError,
)
from conftest import default_business_config, default_meta_records, make_prefix_traces


@pytest.mark.asyncio
async def test_class1_contract_error_autocorrects_within_3_attempts(tmp_path: Path):
    handlers = build_default_handlers()
    orig_ta = handlers["trace_analyst"]
    attempts = {"n": 0}

    async def flaky_contract_ta(ctx):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            # Malformed v2 envelope missing required fields!
            return {"bad": "json"}
        return await orig_ta(ctx)

    handlers["trace_analyst"] = flaky_contract_ta
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=handlers)
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    assert attempts["n"] == 3
    assert sum(1 for e in orch.events_log if e["kind"] == "completion_rejected") == 2


@pytest.mark.asyncio
async def test_class2_gateway_retry_and_413_single_shot_compaction(tmp_path: Path):
    # 1. Gateway retry succeeds on transient errors without re-entering Agent turn
    policy = RequestRetryPolicy(max_retries=3, initial_delay_seconds=0.005, max_delay_seconds=0.01)
    calls = {"n": 0}

    async def transient_fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientModelError("503 upstream busy", status_code=503)
        return "ok"

    val, used = await policy.execute(transient_fn)
    assert val == "ok" and used == 3

    # 2. HTTP 413 is NEVER retried verbatim; triggers single-shot native thread compaction in orchestrator!
    handlers = build_default_handlers()
    orig_ta = handlers["trace_analyst"]
    ta_calls = {"n": 0}

    async def overflow_once_ta(ctx):
        ta_calls["n"] += 1
        if ta_calls["n"] == 1:
            ctx.thread.messages.extend([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}])
            raise ContextTooLargeError("HTTP 413 payload too large")
        return await orig_ta(ctx)

    handlers["trace_analyst"] = overflow_once_ta
    orch = CostLayerOrchestrator(tmp_path / "run_413", handlers=handlers)
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    assert any(e["kind"] == "context_compaction_completed" for e in orch.events_log)
    assert orch.threads["trace_analyst"].compactions == 1


@pytest.mark.asyncio
async def test_class3_infrastructure_interruption_checkpoints_and_resumes_cleanly(tmp_path: Path):
    handlers = build_default_handlers()
    orig_hub = handlers["decision_hub"]
    crash_flag = {"crashed": False}

    async def crash_once_hub(ctx):
        if not crash_flag["crashed"]:
            crash_flag["crashed"] = True
            raise SandboxLost("Simulated Mido sandbox disconnect mid-orchestration")
        return await orig_hub(ctx)

    handlers["decision_hub"] = crash_once_hub
    run_dir = tmp_path / "run_resume"
    orch1 = CostLayerOrchestrator(run_dir, handlers=handlers)
    import_batch(
        orch1.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )

    out1 = await orch1.run()
    # Infrastructure loss is recorded as INTERRUPTED (NEVER quality failure or rejected!)
    assert out1["outcome"] == TerminalOutcome.INTERRUPTED.value
    assert out1["checkpoint"] is not None
    # Trace analyst already completed and passed BEFORE Hub crashed!
    assert orch1.approved("trace_analyst") is True
    orch1.state.close()

    # Now resume from the matched checkpoint in a fresh orchestrator instance!
    store = CheckpointStore(run_dir / "checkpoints")
    ckpt = store.load_latest()
    resumed_handlers = build_default_handlers()
    ta_ran_again = {"ran": False}

    async def guard_ta(ctx):
        ta_ran_again["ran"] = True
        return await build_default_handlers()["trace_analyst"](ctx)

    resumed_handlers["trace_analyst"] = guard_ta
    orch2 = CostLayerOrchestrator(run_dir, handlers=resumed_handlers, restored_checkpoint=ckpt)
    out2 = await orch2.run()
    assert out2["outcome"] == TerminalOutcome.ADOPTED.value
    # Trace Analyst was NOT re-executed on resume because its completed handoff was preserved!
    assert ta_ran_again["ran"] is False


@pytest.mark.asyncio
async def test_class3_service_script_failure_logged_and_blocks_release(tmp_path: Path):
    handlers = build_default_handlers()

    async def failing_script_ta(ctx):
        raise ServiceScriptFailed([{"service": "redis", "exit_code": 1, "stderr": "port in use"}])

    handlers["trace_analyst"] = failing_script_ta
    orch = CostLayerOrchestrator(tmp_path / "run_svc", handlers=handlers)
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(2, 2),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.INFRASTRUCTURE_ERROR.value
    assert "redis" in orch.service_errors
    assert orch.workspace.exists(orch.service_errors["redis"]["record"])


@pytest.mark.asyncio
async def test_level1_internal_review_circuit_breaker(tmp_path: Path):
    cfg = AgentBehaviorConfig(force_internal_review_reject_forever="optimizer_review")
    orch = CostLayerOrchestrator(
        tmp_path / "run_l1",
        handlers=build_default_handlers(cfg),
        limits=RunLimits(max_internal_review_rounds=3),
    )
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value
    assert "level_1_internal_review" in out["result"]["reason"]


@pytest.mark.asyncio
async def test_level2_pareto_oscillation_and_cross_role_rework_breaker(tmp_path: Path):
    # Direct detector unit verification
    assert detect_pareto_oscillation(
        [
            {"round": 0, "quality_passed": False, "cost_passed": True, "latency_passed": True},
            {"round": 1, "quality_passed": True, "cost_passed": False, "latency_passed": True},
            {"round": 2, "quality_passed": False, "cost_passed": True, "latency_passed": True},
        ]
    ) is not None

    # End-to-end Pareto oscillation breaker test!
    cfg = AgentBehaviorConfig(optimizer_pareto_oscillate=True)
    orch = CostLayerOrchestrator(
        tmp_path / "run_osc",
        handlers=build_default_handlers(cfg),
        limits=RunLimits(max_rework_cycles_per_candidate=5),
    )
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value
    assert "level_2_pareto_oscillation" in out["result"]["reason"]


@pytest.mark.asyncio
async def test_level3_budget_exhaustion_model_calls_and_experiment_spend(tmp_path: Path):
    # 1. Missing / zero experiment budget blocks paid run
    orch_no_budget = CostLayerOrchestrator(tmp_path / "run_nobudget", handlers=build_default_handlers())
    import_batch(
        orch_no_budget.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(experiment_budget=0.0),
        meta_records=default_meta_records(),
    )
    out_nb = await orch_no_budget.run()
    assert out_nb["outcome"] == TerminalOutcome.BUDGET_EXHAUSTED.value

    # 2. Code-only handlers do not consume any model calls
    orch_calls = CostLayerOrchestrator(
        tmp_path / "run_calls",
        handlers=build_default_handlers(),
        limits=RunLimits(max_model_calls=3),
    )
    import_batch(
        orch_calls.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out_c = await orch_calls.run()
    assert out_c["budgets"]["model_calls_used"] == 0
    assert out_c["outcome"] != TerminalOutcome.BUDGET_EXHAUSTED.value
