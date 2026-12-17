"""Live HTTP/SSE tests for OpenAI & Anthropic API Layer proxy, Shadow/Canary rollout, Auto-Rollback & Trace Backflow."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.importer import import_batch
from agent_cost_layer.limits import TerminalOutcome
from agent_cost_layer.online import GuardrailThresholds, OnlineGuardrailMonitor, RolloutController
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.proxy import (
    ActiveLayerPolicy,
    CostApiLayerServer,
    MockUpstreamServer,
    run_sdk_blackbox_compatibility_suite,
)
from agent_cost_layer.util import read_jsonl
from conftest import default_business_config, default_meta_records, make_prefix_traces


@pytest.mark.asyncio
async def test_live_sdk_blackbox_suite_passes_clean_and_catches_all_protocol_bugs():
    clean = ActiveLayerPolicy(
        build_id="build-clean",
        policy_ref="policy/cache@1",
        ordered_actions=[{"action_id": "09", "params": {}}, {"action_id": "03", "params": {"exact_prefix": True}}],
    )
    res_ok = await run_sdk_blackbox_compatibility_suite(clean)
    assert res_ok["passed"] is True
    assert len(res_ok["checks"]) >= 9

    for bug, expected_failed in (
        ("duplicate_sse_chunk", "openai_sse_stream_no_dup"),
        ("corrupt_tool_call_id", "openai_tool_call_id"),
        ("swallow_error", "openai_error_propagation"),
    ):
        bad = ActiveLayerPolicy(
            build_id=f"build-{bug}",
            policy_ref="policy/cache@1",
            ordered_actions=[{"action_id": "03", "params": {}}],
            protocol_bug=bug,
        )
        res_bad = await run_sdk_blackbox_compatibility_suite(bad)
        assert res_bad["passed"] is False
        assert any(fc["check"] == expected_failed for fc in res_bad["failed_checks"])


@pytest.mark.asyncio
async def test_online_shadow_canary_guardrail_auto_rollback_and_backflow_to_offline(tmp_path: Path):
    # 1. Produce a genuine approved release_bundle via the full Star-Hub pipeline first!
    orch = CostLayerOrchestrator(tmp_path / "run_prod", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(4, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    bundle = out["release_bundle"]
    build_id = bundle["build_id"]

    # 2. Deployment Controller rejects mismatched build_id!
    rollout = RolloutController(baseline_build_id="base-passthrough")
    with pytest.raises(ValueError, match="Deployment build_id mismatch"):
        rollout.deploy_release_bundle(bundle, expected_build_id="wrong-build-99")

    # Simulation is suitable for isolated SDK tests, never a deployment authorization.
    initial = rollout.status()
    for stage in ("shadow", "canary", "full"):
        with pytest.raises(ValueError, match="end_to_end"):
            rollout.deploy_release_bundle(bundle, expected_build_id=build_id, initial_stage=stage)
    assert rollout.status() == initial
    rollout.set_stage("shadow", candidate_build_id=build_id)
    monitor = OnlineGuardrailMonitor(
        GuardrailThresholds(
            max_error_rate_delta=0.05,
            max_p95_latency_ratio=1.5,
            min_samples=4,
            auto_action="fallback_passthrough_00",
        ),
        baseline_p95_ms=50.0,
    )

    upstream = MockUpstreamServer()
    up_url = await upstream.start()
    cand_policy = ActiveLayerPolicy(
        build_id=build_id,
        policy_ref=bundle["policy_ref"],
        ordered_actions=[{"action_id": "09", "params": {}}, {"action_id": "03", "params": {"exact_prefix": True}}],
    )
    layer = CostApiLayerServer(
        up_url,
        rollout=rollout,
        monitor=monitor,
        policies={build_id: cand_policy},
    )
    layer_url = await layer.start()

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # A rejected deployment cannot replace even an existing build with the same ID.
            refused = await client.post(f"{layer_url}/_layer/rollout/deploy",
                                        json={"release_bundle": bundle, "stage": "full"})
            assert refused.status_code == 400 and not refused.json()["deployed"]
            assert layer.policies[build_id] is cand_policy and rollout.stage == "shadow"
            # Shadow traffic: client gets baseline build, shadow_records captures candidate transform!
            r_sh = await client.post(
                f"{layer_url}/v1/chat/completions",
                headers={"X-Tenant-Id": "t-shadow", "Authorization": "Bearer sk-secret-must-be-stripped"},
                json={"model": "gpt-test", "messages": [{"role": "user", "content": "shadow test"}]},
            )
            assert r_sh.status_code == 200
            assert r_sh.headers["X-Cost-Layer-Build"] == "base-passthrough"
            assert len(layer.shadow_records) == 1
            assert layer.shadow_records[0]["shadow_build_id"] == build_id

            # 4. Promote to CANARY for tenant-canary -> candidate build serves live traffic!
            rollout.set_stage("canary", candidate_build_id=build_id, canary_percent=0.0, canary_tenants={"tenant-canary"})
            r_can = await client.post(
                f"{layer_url}/v1/chat/completions",
                headers={"X-Tenant-Id": "tenant-canary"},
                json={"model": "gpt-test", "messages": [{"role": "user", "content": "canary ok"}]},
            )
            assert r_can.status_code == 200
            assert r_can.headers["X-Cost-Layer-Build"] == build_id

            # 5. Inject upstream 502 error spike on candidate -> Guardrail breaches & auto-rolls back to passthrough 00!
            for i in range(4):
                r_err = await client.post(
                    f"{layer_url}/v1/chat/completions",
                    headers={"X-Tenant-Id": "tenant-canary"},
                    json={
                        "model": "gpt-test",
                        "trigger_upstream_error": 502,
                        "api_key": "sk-must-not-leak",
                        "messages": [{"role": "user", "content": f"failing req {i}"}],
                    },
                )
                assert r_err.status_code == 502

            assert rollout.stage == "rolled_back"
            assert len(rollout.rollback_history) >= 1
            assert rollout.rollback_history[0]["rolled_back_build_id"] == build_id
            assert rollout.rollback_history[0]["active_fallback_build_id"] == "base-passthrough"

            # Next request for tenant-canary is IMMEDIATELY served by passthrough baseline 00!
            r_after = await client.post(
                f"{layer_url}/v1/chat/completions",
                headers={"X-Tenant-Id": "tenant-canary"},
                json={"model": "gpt-test", "messages": [{"role": "user", "content": "recovered"}]},
            )
            assert r_after.status_code == 200
            assert r_after.headers["X-Cost-Layer-Build"] == "base-passthrough"
    finally:
        await layer.stop()
        await upstream.stop()

    # 6. Export sanitized bad-case backflow batch T' and re-ingest directly into Importer J!
    # (3 failing requests hit candidate before guardrail rolled back on sample #4, protecting request #5!)
    bf = monitor.export_backflow_batch(tmp_path / "backflow")
    assert bf["trace_count"] == 3
    bf_traces = read_jsonl(Path(bf["traces_path"]))
    assert len({t["request_id"] for t in bf_traces}) == len(bf_traces)
    # Verify secrets were stripped before backflow!
    assert all("api_key" not in t and "authorization" not in t for t in bf_traces)

    orch_next = CostLayerOrchestrator(tmp_path / "run_next_cycle", handlers=build_default_handlers())
    imp_next = import_batch(
        orch_next.workspace,
        raw_traces=bf_traces,
        business_config=default_business_config(),
        meta_records=default_meta_records(),
        batch_version=2,
    )
    assert imp_next.task_count >= 3
    assert imp_next.dataset_ref.startswith("traces@2:")
