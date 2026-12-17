import gzip
import json
import sys

import pytest

from agent_cost_layer.batch import analyze_batch, main
from agent_cost_layer.importer import ImportValidationError
from agent_cost_layer.online import RolloutController
from agent_cost_layer.trace_tools import ReadOnlyTraceTools
from agent_cost_layer.util import digest


def request(i, **extra):
    return dict({"task_id": "t1", "request_id": f"r{i}", "model": "m1", "timestamp": i,
                 "duration_ms": 100, "response_text": "secret answer", "slice": "orders",
                 "messages": [{"role": "user", "content": "sensitive <|endoftext|> " * 105}]}, **extra)


def scenario(report, name="most_recent_completed/5m"):
    return next(s for s in report["scenarios"] if s["name"] == name)


def test_raw_only_no_duplicate_billing_or_content_export():
    rows = [request(1), request(2)]
    r, tasks = analyze_batch(rows)
    dirty = [dict(row, usage={"cached_tokens": 100}, historical_usage=11, cached_tokens=1000,
                  billing_amount=110, cache_read_input_tokens=40, headers={"Authorization": "TOKEN"})
             for row in rows]
    assert (r, tasks) == analyze_batch(dirty)
    exported = json.dumps((r, tasks))
    assert all(secret not in exported for secret in ("sensitive", "secret answer", "TOKEN"))
    assert r["evidence_level"] == "simulated" and r["deployable"] is False
    assert r["measured_saving"] is r["quality_delta"] is r["cost_per_successful_task"] is None
    assert len(r["scenarios"]) == 10 and r["task_count"] == 1 and r["totals"]["calls"] == 2
    assert scenario(r)["read"] > 0 and all(s["delta_vs_current"] is None for s in r["scenarios"])
    for s in r["scenarios"]:
        assert s["read"] + s["write"] + s["ordinary"] == r["totals"]["input"]
    dup, duplicate_tasks = analyze_batch(rows + dirty)
    assert dup["duplicates_removed"] == 2 and duplicate_tasks == tasks
    with pytest.raises(ImportValidationError, match="Conflicting duplicate"):
        analyze_batch([request(1), request(1, model="other")])


@pytest.mark.parametrize("change", [
    {"tenant_id": "other"}, {"isolation_domain": "other"}, {"model": "other"},
    {"deployment_ref": "other"}, {"endpoint": "/v1/messages"}, {"task_id": "t2"},
    {"timestamp": 1.05},
])
def test_isolation_and_unfinished_writes(change):
    r, _ = analyze_batch([request(1), request(2, **change)])
    assert all(s["read"] == 0 for s in r["scenarios"])


def test_ttl_and_known_current_policy_not_conflated_with_cold():
    config = {"baseline_actions": [{"action_id": "03", "params": {"ttl_seconds": 300}}]}
    r, _ = analyze_batch([request(351), request(1)], business_config=config)
    five, hour = scenario(r), scenario(r, "most_recent_completed/1h")
    assert five["read"] == 0 and five["delta_vs_current"] == 0 and five["delta_vs_cold"] < 0
    assert hour["read"] > 0 and hour["delta_vs_current"] == pytest.approx(five["cost"] - hour["cost"])
    assert "10" in {x["action_id"] for x in r["opportunities"]}
    for actions in ([{"action_id": "00"}], [{"action_id": "03"}], [{"action_id": "13"}, {"action_id": "03"}]):
        r, _ = analyze_batch([request(1), request(2)], business_config={"baseline_actions": actions})
        expected = r["cold_cost"] if actions[0]["action_id"] == "00" else None
        assert r["current_scenario_cost"] == expected


def test_prices_and_scope_conflicts():
    rows = [request(1), request(2)]
    rates = dict(input=2, output=3, cached_read=.1, cache_write_by_ttl={"5m": 2.5, "1h": 4})
    m = {"scope": {"batch": True}, "pricing": dict(currency="CNY", unit="per_1k_tokens", rates=rates),
         "deployment": {"capabilities": {"prefix_cache_control": "unsupported"}}}
    r, _ = analyze_batch(rows, meta_records=[m])
    assert r["prices"]["currency"] == "CNY"
    s = scenario(r)
    assert s["cost"] == pytest.approx((s["read"]*.1 + s["write"]*2.5 + s["ordinary"]*2 + r["totals"]["output"]*3)/1000)
    assert next(x for x in r["opportunities"] if x["action_id"] == "03")["capability"] == "unsupported"
    for meta in ([dict(m, scope={"request_ref": "r1"})], [m, dict(m, pricing=dict(m["pricing"], currency="USD"))],
                 [dict(m, pricing=dict(m["pricing"], rates=dict(rates, cache_storage=1)))]):
        r, _ = analyze_batch(rows, meta_records=meta)
        assert r["prices"]["currency"] is None and r["prices"]["basis"] == "proxy"
    with pytest.raises(ValueError, match="pricing rate"):
        analyze_batch(rows, meta_records=[dict(m, pricing={"rates": {"input": -2}})])


def test_reconstructed_chat_and_missing_timing_preserve_denominators():
    messages = [{"role": "user", "content": "test " * 200}, {"role": "assistant", "content": "one"},
                {"role": "user", "content": "again"}, {"role": "assistant", "content": "two"}]
    r, tasks = analyze_batch([{"task_id": "chat", "messages": messages, "timestamp": 99, "duration_ms": 12}])
    assert len(tasks) == 1 and r["totals"]["reconstructed"] == r["totals"]["missing_timing"] == 2
    assert r["scenarios"] == [] and r["evidence_level"] == "structural"
    r, tasks = analyze_batch([request(2), request(1, timestamp=None, response_text=None), request(0)])
    assert not r["scenarios"] and not tasks[0]["scenarios"] and r["totals"]["missing_output"] == 1


def test_native_responses_and_anthropic_tools():
    content = json.dumps({"display_copy": "secret tool value"})
    r, _ = analyze_batch([
        {"task_id": "r", "input": [{"type": "function_call_output", "call_id": "c", "output": content}]},
        {"task_id": "a", "endpoint": "/v1/messages", "messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c", "content": content}]}]},
    ])
    item = next(x for x in r["opportunities"] if x["action_id"] == "13")
    assert item["matched_tasks"] == 2 and item["capability"] == "not_required"
    assert "secret tool value" not in json.dumps(r)
    costs = ReadOnlyTraceTools(raw_rows=[request(1)], meta={"pricing": {
        "rates": {"input": 2, "output": 4}, "unit": "per_1k_tokens"}}).summarize_cost_signals()
    assert costs["slices"]["orders"]["conditional_cost_estimate"] == (
        2*costs["total_input_tokens"] + 4*costs["total_output_tokens"])/1000


def wire():
    def call(i):
        return dict(refs=[i], static_blocks=1, lane="a", t=i*4, t_end=i*4+1, output_segments=["ok"])
    return dict(trace_id="T001", blocks=["x " * 400]*2, opaque=["first", "second"], calls=[call(0), call(1)])


def test_opaque_markers_and_invalid_projection():
    row = wire()
    r, _ = analyze_batch([row])
    assert r["totals"]["opaque_inputs"] == 2 and scenario(r)["read"] == 0
    row["opaque"][1] = "first"
    assert scenario(analyze_batch([row])[0])["read"] > 0
    with pytest.raises(ValueError, match="repeated trace_id"):
        analyze_batch([row, row])
    row["calls"][0]["refs"] = [-1]
    with pytest.raises(ValueError, match="Invalid call"):
        analyze_batch([row])


def test_gzip_cli_and_invalid_json(tmp_path, monkeypatch):
    src, dst = tmp_path/"traces.jsonl.gz", tmp_path/"out"
    monkeypatch.setattr(sys, "argv", ["cost-layer-analyze", "--traces", str(src), "--out", str(dst)])
    src.write_bytes(gzip.compress(b"{invalid"))
    with pytest.raises(SystemExit):
        main()
    assert not dst.exists()
    src.write_bytes(gzip.compress(json.dumps(wire()).encode()))
    main()
    assert json.loads((dst/"report.json").read_text())["task_count"] == 1
    assert json.loads((dst/"tasks.jsonl").read_text())["task_id"] == "T001"
    assert "单批轨迹" in (dst/"report.md").read_text()
    with pytest.raises(SystemExit):
        main()


def test_deployment_requires_bound_runtime_and_end_to_end_evidence():
    runtime = dict(build_id="b", policy_ref="p", ordered_actions=[{"action_id": "00"}])
    guards = dict(max_error_rate_delta=0, max_stream_abort_rate_delta=0, max_p95_latency_ratio=1,
                  max_real_unit_cost_ratio=1, auto_action="fallback_passthrough_00")
    bundle = dict(release_id="release", build_id="b", policy_ref="p", experiment_ref="test", guardrails=guards,
                  approvals={"decision_review": "test"}, decision_review_report="test", rollout_stages=["shadow"],
                  rollback_ref=dict(previous_build_id="base", fallback_policy="00"),
                  deployable=True, evidence_level="end_to_end", policy_runtime=runtime, bundle_sha256=digest(runtime))
    rollout = RolloutController()
    initial = rollout.status()
    for bad in (runtime, dict(bundle, deployable=False), dict(bundle, evidence_level="measured_final_turn"),
                dict(bundle, bundle_sha256="wrong"), dict(bundle, build_id="other")):
        with pytest.raises(ValueError):
            rollout.deploy_release_bundle(bad)
        assert rollout.status() == initial
    rollout.deploy_release_bundle(bundle)
    assert rollout.candidate_build_id == "b" and rollout.stage == "shadow"
