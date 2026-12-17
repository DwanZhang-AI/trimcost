"""Additional production tests: real official OpenAI SDK client, all 4 online guardrails, all 7 trace tools, reuse_from & Class-1 >3 cap."""
from __future__ import annotations

from pathlib import Path

import httpx
import openai
import pytest

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.experiment import BuildRuntimeConfig, execute_paired_experiment
from agent_cost_layer.importer import import_batch
from agent_cost_layer.limits import RunLimits, TerminalOutcome
from agent_cost_layer.online import GuardrailThresholds, OnlineGuardrailMonitor, RolloutController
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.permissions import role_filesystem
from agent_cost_layer.proxy import ActiveLayerPolicy, CostApiLayerServer, MockUpstreamServer
from agent_cost_layer.runtime_checks import implementation_signature, validate_reuse_from
from agent_cost_layer.trace_tools import ReadOnlyTraceTools
from conftest import default_business_config, default_meta_records, make_prefix_traces


@pytest.mark.asyncio
async def test_official_openai_python_sdk_dropin_compatibility():
    """Verify the real official `openai.AsyncOpenAI` SDK works seamlessly against CostApiLayerServer."""
    upstream = MockUpstreamServer()
    up_url = await upstream.start()
    rollout = RolloutController(baseline_build_id="base-passthrough")
    pol = ActiveLayerPolicy(
        build_id="build-sdk",
        policy_ref="policy/cache@1",
        ordered_actions=[{"action_id": "09", "params": {}}, {"action_id": "03", "params": {"exact_prefix": True}}],
    )
    rollout.set_stage("full", candidate_build_id="build-sdk")
    layer = CostApiLayerServer(up_url, rollout=rollout, policies={"build-sdk": pol})
    layer_url = await layer.start()

    try:
        http_client = httpx.AsyncClient(timeout=10.0)
        client = openai.AsyncOpenAI(api_key="test-key", base_url=f"{layer_url}/v1", http_client=http_client)

        # 1. Standard non-streaming chat completion
        resp = await client.chat.completions.create(
            model="gpt-test",
            messages=[{"role": "system", "content": "Stable rule."}, {"role": "user", "content": "Hello SDK"}],
        )
        assert resp.choices[0].message.content
        assert "Hello from upstream" in resp.choices[0].message.content

        # 2. Streaming chat completion via official SDK async iterator
        chunks = []
        stream = await client.chat.completions.create(
            model="gpt-test",
            stream=True,
            messages=[{"role": "system", "content": "Stable rule."}, {"role": "user", "content": "Stream SDK"}],
        )
        async for ch in stream:
            delta = ch.choices[0].delta.content
            if delta:
                chunks.append(delta)
        assert "Hello from upstream" in "".join(chunks)

        # 3. Tool calls via official SDK
        resp_tool = await client.chat.completions.create(
            model="gpt-test",
            extra_body={"force_tool_call": True},
            tools=[{"type": "function", "function": {"name": "read_bill", "parameters": {"type": "object"}}}],
            messages=[{"role": "user", "content": "Read bill"}],
        )
        tcs = resp_tool.choices[0].message.tool_calls
        assert tcs and tcs[0].id == "call_abc123" and tcs[0].function.name == "read_bill"
        await client.close()
    finally:
        await layer.stop()
        await upstream.stop()


def test_all_four_online_guardrail_dimensions_and_previous_build_rollback():
    # 1. P95 latency breach -> rollback to previous stable build_id
    rollout = RolloutController(baseline_build_id="base-00")
    rollout.previous_stable_build_id = "build-stable-v1"
    rollout.set_stage("full", candidate_build_id="build-v2")
    mon_lat = OnlineGuardrailMonitor(
        GuardrailThresholds(max_p95_latency_ratio=1.2, min_samples=3, auto_action="rollback_previous_build"),
        baseline_p95_ms=100.0,
    )
    breach = None
    for _ in range(3):
        breach = mon_lat.observe(arm="candidate", build_id="build-v2", latency_ms=250.0, error=False, stream_abort=False, unit_cost=0.8)
    assert breach is not None and "p95_latency_ratio" in breach["reason"]
    rb = rollout.trigger_auto_fallback(reason=breach["reason"], action=breach["auto_action"])
    assert rb["active_fallback_build_id"] == "build-stable-v1"

    # 2. Real unit cost breach
    mon_cost = OnlineGuardrailMonitor(
        GuardrailThresholds(max_real_unit_cost_ratio=1.0, min_samples=3),
        baseline_unit_cost=1.0,
    )
    b_cost = None
    for _ in range(3):
        b_cost = mon_cost.observe(arm="candidate", build_id="build-v2", latency_ms=50.0, error=False, stream_abort=False, unit_cost=1.35)
    assert b_cost is not None and "real_unit_cost_ratio" in b_cost["reason"]

    # 3. Stream abort rate breach
    mon_ab = OnlineGuardrailMonitor(
        GuardrailThresholds(max_stream_abort_rate_delta=0.05, min_samples=3),
    )
    b_ab = None
    for _ in range(3):
        b_ab = mon_ab.observe(arm="candidate", build_id="build-v2", latency_ms=50.0, error=False, stream_abort=True, unit_cost=0.8)
    assert b_ab is not None and "stream_abort_rate_delta" in b_ab["reason"]

    # 4. Immediate breach on sampled quality critical error (even before min_samples!)
    mon_q = OnlineGuardrailMonitor(GuardrailThresholds(max_quality_sample_critical_errors=0, min_samples=100))
    b_q = mon_q.observe(
        arm="candidate",
        build_id="build-v2",
        latency_ms=50.0,
        error=False,
        stream_abort=False,
        unit_cost=0.5,
        quality_critical_error=True,
    )
    assert b_q is not None and "quality_sample_critical_errors" in b_q["reason"]


@pytest.mark.asyncio
async def test_class1_contract_error_exceeding_3_attempts_fails_cleanly(tmp_path: Path):
    handlers = build_default_handlers()

    async def always_broken_ta(ctx):
        return {"broken": True}

    handlers["trace_analyst"] = always_broken_ta
    orch = CostLayerOrchestrator(
        tmp_path / "run_c1_fail",
        handlers=handlers,
        limits=RunLimits(max_contract_corrections=3),
    )
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(2, 2),
        business_config=default_business_config(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.INFRASTRUCTURE_ERROR.value
    assert "Repeated completion-contract failure" in out["error"]
    assert sum(1 for e in orch.events_log if e["kind"] == "completion_rejected") == 4


def test_all_7_trace_tools_and_slice_authorization_isolation(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run_t7", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    scoped = orch.workspace.scoped(role_filesystem("trace_analyst"))
    tools = ReadOnlyTraceTools(scoped, allowed_task_ids={"task-001", "task-002"})

    t1 = tools.read_task_and_reconstruct_requests()
    assert t1["examined_tasks"] == 2
    t2 = tools.segment_count_and_find_duplicates()
    assert t2["reusable_prefix_tokens"] > 0
    t3 = tools.analyze_context_and_media(long_tool_threshold=50)
    assert len(t3["long_tool_results"]) >= 2
    t4 = tools.reconstruct_execution_path()
    assert t4["examined_tasks"] == 2
    t5 = tools.reconstruct_timing_and_attempts()
    assert t5["total_requests"] == 6
    t6 = tools.summarize_workload_and_costs()
    assert t6["pricing_present"] is True
    t7 = tools.match_actions_and_build_opportunities()
    assert len(t7["opportunities"]) >= 2

    # Unauthorized task slice access raises PermissionError!
    with pytest.raises(PermissionError, match="Unauthorized task_ids"):
        tools.read_task_and_reconstruct_requests(task_ids=["task-003"])


def test_reuse_from_rejects_mismatched_env_and_shared_cache_experiment_rejected():
    base_manifest = {
        "experiment_ref": "exp@1",
        "dataset_ref": "traces@1",
        "scope_ref": "s@1",
        "target_ref": "dep@1",
        "start_state_ref": "fix@1",
        "pricing_ref": "p@1",
        "implementation_signature": implementation_signature(),
        "cache_control": {"isolation": "per_arm", "initial_state": "cold"},
        "baseline": {"policy_ref": "policy/00@1", "build_id": "base-1"},
        "candidate": {"policy_ref": "policy/c@1", "build_id": "b-1"},
    }
    # Identical baseline env passes
    next_ok = {**base_manifest, "experiment_ref": "exp@2", "candidate": {"policy_ref": "policy/c@2", "build_id": "b-2"}}
    validate_reuse_from(next_ok, base_manifest, ["baseline"])

    # Changed target_ref rejected
    with pytest.raises(ValueError, match="target_ref changed"):
        validate_reuse_from({**next_ok, "target_ref": "dep@2"}, base_manifest, ["baseline"])

    # Changed cache_control rejected
    with pytest.raises(ValueError, match="cache_control changed"):
        validate_reuse_from({**next_ok, "cache_control": {"isolation": "per_arm", "initial_state": "warm"}}, base_manifest, ["baseline"])

    # Paired experiment refuses contaminated shared cache directly!
    with pytest.raises(ValueError, match="contaminated shared cache"):
        execute_paired_experiment(
            experiment_manifest={**base_manifest, "cache_control": {"isolation": "shared"}},
            raw_traces=make_prefix_traces(2, 2),
            baseline_build=BuildRuntimeConfig("base-1", [{"action_id": "00", "params": {}}]),
            candidate_build=BuildRuntimeConfig("b-1", [{"action_id": "03", "params": {}}]),
        )
