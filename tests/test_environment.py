import asyncio
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import pytest

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.environment import TaskResult, Usage, bill, verify_rows
from agent_cost_layer.optimization import score
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.projections import import_features, project
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.quality_tools import blind_items
from agent_cost_layer.util import read_json
from test_session_optimization import requests, session_config
from test_trial_loop import Gateway


class Host:
    environment_id = "orders-v1"
    judge_ref = "final-state-v2"
    snapshot_ref = "orders-before"

    def __init__(self, wrong_state=False):
        self.starts = []
        self.closed = 0
        self.sent = []
        self.wrong_state = wrong_state

    @asynccontextmanager
    async def reset(self, *, task_id, snapshot_ref, isolation_id):
        assert snapshot_ref == self.snapshot_ref
        self.starts.append((task_id, isolation_id))
        session = SimpleNamespace(
            task_id=task_id,
            state_digest=task_id + ("-wrong" if self.wrong_state and len(self.starts) == 2 else ""),
        )
        inventory = [0, 1]

        async def send(wire, *, controls):
            self.sent.append((wire, controls))
            await asyncio.sleep(0.002)
            first = len(inventory) == 2
            if first:
                text = wire["messages"][0]["content"]
                compact = "\n" not in text
                # Small legacy payload depends on line structure. The next call needs the live tool output.
                result = 0 if compact and task_id == "0" else 1
                units = 40 if compact else 100
            else:
                result = int(wire["messages"][0]["content"])
                units = 10
            return result, Usage(str(len(self.sent)), units, 5, {"5m": 4}, 1)

        async def run(call):
            chosen = await call(body(task_id))
            inventory.remove(chosen)
            reported = await call(dict(model="fixture", messages=[dict(role="tool", content=str(chosen))]))
            return TaskResult({"answer": reported == 1, "stock": inventory == [0]}, 0, tool_cost=2)

        session.send = send
        session.run = run
        try:
            yield session
        finally:
            self.closed += 1


def body(task_id):
    return dict(
        model="fixture",
        messages=[dict(role="tool", content=json.dumps(list(range([20, 63, 150][int(task_id)])), indent=2))],
    )


def data():
    return [dict(**body(str(i)), task_id=str(i), request_id=str(i), response_text="1") for i in range(3)]


async def pipeline(root, host, rows=None, cfg=None):
    cfg = cfg if cfg is not None else {"budget": {"max_trials": 2}, "gates": {"max_p95_latency_ratio": 50}}
    gateway = Gateway()
    engine = CostLayerOrchestrator(
        root,
        handlers=build_default_handlers(),
        execution_mode="raw_batch",
        environment=host,
        decision_gateway=gateway,
    )
    import_features(engine.workspace, project(rows or data(), cfg, None), cfg, None)
    result = await engine.run()
    return result, engine, gateway


async def test_business_loop_breaks_and_repairs(tmp_path):
    host = Host()
    out, orch, gw = await pipeline(tmp_path, host)
    assert out["outcome"] == "batch_reviewed", out
    payload = out["result"]["payload"]
    assert payload["choice"] == "environment_validated" and payload["optimization_mode"] == "environment"
    assert payload["evidence_level"] == "task_success" and payload["reward_kind"] == "measured"
    assert not payload["deployable"] and not payload["requires_task_run"] and out["release_bundle"] is None
    assert len(host.starts) == len(set(host.starts)) == host.closed == 12
    assert len(host.sent) == out["budgets"]["experiment_spend_used"] == 24
    assert host.sent[3][0]["messages"][0]["content"] == "0"  # the failed reservation changed the next request
    assert gw.proposals[1]["previous_trials"][0]["successes"] == [3, 2]
    assert gw.proposals[1]["feedback"]["constraint"] == "quality"
    assert gw.proposals[1]["previous_trials"][0]["regressions"] == [1]
    assert payload["optimization"]["winner"] == 2
    assert payload["quality"]["coverage"] == dict(total=3, unknown=0, paired_judgeable=3)
    assert payload["quality"]["quality_verdict"] == "pass"
    assert payload["quality_delta"] == 0
    assert payload["cost"]["baseline"] == 3 * (110 + 2 + 10 + 8 + 2)
    assert orch.trials[0]["metrics"]["candidate"]["J"] == 3 * (40 + 10 + 2 + 10 + 8 + 2) / 2
    assert payload["cost"]["candidate"] == payload["cost"]["baseline"] - 120
    assert payload["measured_saving"] == 120
    assert payload["trial"]["baseline"]["read"] == 30
    assert payload["cost"]["projection"]["evidence_level"] == "simulated"
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == payload["ordered_actions"]
    record = orch.workspace.read_json("/agents/decision_hub/records/trial-001.json")
    assert record["quality"]["quality_verdict"] == "reject" and record["choice"] == "keep_baseline"
    assert all(p["evidence_level"] == "task_success" and p["latency_ms"] > 0 for p in record["pairs"])
    observed = [p["trial"] for p in record["pairs"]]
    observed[0]["receipts"][-1]["model"] = "different"
    with pytest.raises(ValueError, match="Mixed models"):
        verify_rows(observed, record["experiment"]["environment"]["prices"])
    assert all("arm" not in v and "trial" not in v and v["task_checks"] for v in blind_items(record["pairs"]))
    rec = orch.workspace.resolve("/agents/decision_hub/work/recommendation.json")
    edited = read_json(rec)
    edited["trial"]["scope"] = "fixed_turn_reference_match"
    rec.write_text(json.dumps(edited))
    with pytest.raises(ValueError):
        ActiveLayerPolicy.from_reviewed_trial(tmp_path)


async def test_environment_reset_mismatch_has_no_completed_trial(tmp_path):
    host = Host(wrong_state=True)
    out, orch, _ = await pipeline(tmp_path, host)
    assert out["outcome"] == "infrastructure_error" and "reset mismatch" in out["error"]
    assert not orch.trials and host.closed == 2 and len(host.sent) == 2
    assert not orch.workspace.is_file("/agents/decision_hub/work/recommendation.json")


async def test_virtual_tariff_does_not_replace_environment(tmp_path):
    class CacheHost(Host):
        @asynccontextmanager
        async def reset(self, **kwargs):
            async with super().reset(**kwargs) as s:

                async def run(call):
                    await call(dict(model="fixture", input="data"), session_class=s.task_id)
                    return TaskResult({"answer": True}, 0)

                async def send(wire, *, controls):
                    self.sent.append(controls)
                    return "ok", Usage(str(len(self.sent)), 100, 0, {}, 1)

                s.send = send
                s.run = run
                yield s

    host = CacheHost()
    rows = requests(dict(fast=[0, 120], rare=[0], slow=[0, 1200, 2400]))
    cfg = dict(session_config(), budget=dict(max_trials=1))
    out, orch, _ = await pipeline(tmp_path, host, rows, cfg)
    assert len(host.sent) == 6, out
    assert {v["session_cache"] for v in host.sent} == {"5m", "1h", "direct"}
    assert all(v["session_cache"] == "5m" for v in host.sent if not v["cache_actions"])
    trial = orch.trials[0]["metrics"]
    assert trial["scope"] == "task_success" and trial["reward"] == 0 and not trial["passed"]
    assert out["outcome"] == "keep_baseline_not_profitable"


async def test_clock_replay_in_scoped_quality_workspace(tmp_path):
    from test_trial_loop import FixedTurnFixture

    runner = FixedTurnFixture([])
    orch = CostLayerOrchestrator(
        tmp_path,
        handlers=build_default_handlers(),
        execution_mode="raw_batch",
        decision_gateway=Gateway(),
        trial_runner=runner,
    )
    cfg = dict(session_config(), budget=dict(max_trials=1))
    rows = requests(dict(fast=[0, 120], rare=[0], slow=[0, 1200, 2400]))
    import_features(orch.workspace, project(rows, cfg, None), cfg, None)
    out = await orch.run()
    assert out["outcome"] == "batch_reviewed", out
    m = orch.trials[0]["metrics"]
    assert m["reward"] == pytest.approx(180 / 635)
    assert m["scope"] == "virtual_prefix_units" and m["reward_kind"] == "estimated"
    assert m["baseline"]["successes"] is None and not runner.tried


async def test_host_tariff_credit_on_unchanged_provider_tokens(tmp_path):
    times = dict(fast=[0, 120], rare=[0], slow=[0, 1200, 2400])

    class CacheHost(Host):
        prefix_tariff = True
        parallel_pairs = 3

        @asynccontextmanager
        async def reset(self, **kwargs):
            async with super().reset(**kwargs) as s:
                clock = iter(times[s.task_id])
                total = 0
                prev = -10000

                async def run(call):
                    for _ in times[s.task_id]:
                        await call(dict(model="fixture", input="data"), session_class=s.task_id)
                    return TaskResult({"answer": True}, 0, prefix_charge=total)

                async def send(wire, *, controls):
                    nonlocal total, prev
                    now = next(clock)
                    choice = controls["session_cache"]
                    if choice == "direct":
                        rate = 100
                    elif choice == "5m":
                        rate = 10 if now - prev < 300 else 125
                    else:
                        rate = 10 if now - prev < 3600 else 200
                    prev = now
                    total += 6 * rate
                    self.sent.append(choice)
                    prefix = dict(seconds=now, key="p", bytes=6, policy=choice)
                    return "ok", Usage(str(len(self.sent)), 80, 20, {}, 1, prefix=prefix)

                s.send = send
                s.run = run
                yield s

    cfg = dict(session_config(), budget=dict(max_trials=1), gates={"max_p95_latency_ratio": 50})
    out, orch, _ = await pipeline(tmp_path, CacheHost(), requests(times), cfg)
    assert out["outcome"] == "batch_reviewed", out
    m = orch.trials[0]["metrics"]
    assert m["scope"] == "task_success" and m["reward_kind"] == "host_tariff"
    assert m["meter"] == "virtual_prefix_byte"
    assert m["reward"] == pytest.approx(180 / 635)
    assert m["baseline"]["cache_credit"] == -35 * 6
    assert m["candidate"]["cache_credit"] == 145 * 6
    assert m["cache_credit_delta"] == 180 * 6
    assert m["uncached_saving"] == m["provider_saving"] == 0
    payload = out["result"]["payload"]
    assert payload["measured_saving"] is None and payload["requires_upstream_test"]
    assert payload["cost"]["objective_saving"] == 1080
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == payload["ordered_actions"]
    record = orch.workspace.read_json("/agents/decision_hub/records/trial-001.json")
    rows = [p["trial"] for p in record["pairs"]]
    rows[0]["host_charge"] += 1
    with pytest.raises(ValueError, match="Host tariff"):
        verify_rows(rows, record["experiment"]["environment"]["prices"])


def test_write_partition_and_existing_discount():
    from agent_cost_layer.batch import _prices
    from agent_cost_layer.cache_methods import provider_usage
    from agent_cost_layer.cost import normalize_usage_raw

    details = dict(cached_tokens=40, cache_write_by_ttl={"5m": 20, "1h": 10})
    raw = dict(input_tokens=100, input_tokens_details=details, output_tokens=2, total_tokens=102)
    prices = _prices({"pricing": None}, [])
    use = provider_usage(raw)
    assert use["uncached_input_tokens"] == normalize_usage_raw(raw)["uncached_input_tokens"] == 30
    cost = bill([dict(usage=use, original="x", sent="x")], prices, 0)
    assert cost["cost"] == 30 + 8 + 25 + 20 + 8
    assert cost["cache_credit"] == 17
    for f in (normalize_usage_raw, provider_usage):
        with pytest.raises(ValueError):
            f(dict(raw, cache_write_tokens=0))
        with pytest.raises(ValueError):
            f(dict(raw, input_tokens=64, total_tokens=66))
    with pytest.raises(ValueError):
        provider_usage(dict(raw, input_tokens_details={"cache_write_tokens": 12}))


def test_deny_missing_receipts_and_false_task_scope(tmp_path):
    with pytest.raises(ValueError, match="reset"):
        CostLayerOrchestrator(
            tmp_path,
            handlers=build_default_handlers(),
            execution_mode="raw_batch",
            trial_runner=SimpleNamespace(quality_scope="task_success"),
        )
    with pytest.raises(ValueError, match="Missing calls"):
        bill([], {}, 0)
    with pytest.raises(ValueError, match="Choose"):
        CostLayerOrchestrator(
            tmp_path,
            handlers=build_default_handlers(),
            execution_mode="raw_batch",
            environment=Host(),
            trial_runner=object(),
        )


def test_critical_and_latency_and_undefined_reward():
    gates = dict(
        max_critical_errors=1,
        min_net_savings_ratio=0.05,
        max_quality_regression=0,
        max_p95_latency_ratio=1.15,
    )
    rows = [
        dict(task_id="1", arm=k, cost=c, binding="x", success=True, critical_errors=t, seconds=1 + t)
        for k, c, t in [("baseline", 100, 0), ("candidate", 10, 1)]
    ]
    m = score(rows, ["1"], "x", "task_success", gates)
    assert m["checks"] == {"critical": False, "quality": True, "latency": False, "reward": True}
    rows[1]["success"] = False
    m = score(rows, ["1"], "x", "task_success", gates)
    assert m["reward"] is None and not m["passed"]


def test_fixed_turn_uses_all_tasks_and_keeps_unknown_success():
    rows = [
        dict(
            task_id=str(i),
            arm=arm,
            binding="x",
            success=arm == "baseline" or i == 1,
            seconds=1,
            cost=100 if arm == "baseline" else 50,
        )
        for i in range(2)
        for arm in ("baseline", "candidate")
    ]
    metrics = score(
        rows,
        ["0", "1"],
        "x",
        "fixed_turn_reference_match",
        dict(max_quality_regression=0, max_p95_latency_ratio=1.15, min_net_savings_ratio=0.05),
    )
    assert metrics["candidate"]["J"] == 50 and metrics["reward"] == 0.5 and not metrics["passed"]
    assert metrics["candidate"]["successes"] is None and metrics["candidate"]["matched"] == 1


async def test_trace_only_estimate_keeps_success_unknown(tmp_path):
    out, orch, _ = await pipeline(
        tmp_path, None, cfg={"evaluation_target": "paired", "baseline_cache_disabled": True}
    )
    assert out["outcome"] == "batch_reviewed", out
    payload = out["result"]["payload"]
    assert payload["optimization_mode"] == "trace_only" and payload["reward_kind"] == "estimated"
    assert payload["choice"] == "test_only" and payload["requires_task_run"]
    assert payload["quality"]["coverage"]["unknown"] == 3 and payload["quality_delta"] is None
    assert payload["estimated_J"]["baseline"] == payload["cost"]["baseline"] / 3
    assert payload["reward"] == pytest.approx(
        1 - payload["estimated_J"]["candidate"] / payload["estimated_J"]["baseline"]
    )
    assert orch.budgets.experiment_spend_used == 0 and not out["release_bundle"]


async def test_no_evaluation_below_minimum_budget(tmp_path):
    host = Host()
    out, orch, _ = await pipeline(tmp_path, host, cfg={"budget": {"max_experiment_spend": 5}})
    assert out["outcome"] == "keep_baseline_by_choice" and not host.sent


async def test_mode_correct_reviews_and_round_token_accounting(tmp_path, monkeypatch):
    called = []
    original = Gateway.chat_completion

    async def capture(self, *, role, messages, **kwargs):
        system = messages[0]["content"]
        user = json.loads(messages[1]["content"])
        evidence = user["evidence"]
        if "Stage: blind." in system:
            assert evidence["scope"] == "task_success"
            assert evidence["twice"] == evidence["task_count"] == 3
            assert "gated separately" in evidence["per_record_rule"]
            assert evidence["record_count"] == sum(evidence["labels"].values()) == 6
            called.append("blind")
        if "Stage: rubric_review." in system:
            assert "fixed snapshot" in user["task"] and "no environment" not in user["task"]
            called.append("rubric")
        if "Stage: decision_review." in system:
            assert "max_ttft_ratio" not in evidence["gates"]
            assert "max_p95_latency_ratio" in evidence["gates"]
        if "Stage: strategy_review." in system and evidence.get("already_tested"):
            assert evidence["already_tested"][0]["scope"] == "task_success"
            called.append("feedback")
        reservation = self.budget.reserve_call(role, {})
        self.budget.settle_call(role, reservation, dict(input_tokens=4, output_tokens=3))
        return await original(self, role=role, messages=messages, **kwargs)

    monkeypatch.setattr(Gateway, "chat_completion", capture)
    out, orch, _ = await pipeline(tmp_path, Host())
    assert out["outcome"] == "batch_reviewed"
    assert called.count("blind") == 2 and "rubric" in called and "feedback" in called
    assert sum(r["role_tokens"] for r in orch.trials) == out["budgets"]["model_tokens_used"] > 0
    assert all(r["role_tokens"] == 7 * r["role_calls"] for r in orch.trials)
    record = orch.workspace.read_json("/agents/decision_hub/records/trial-001.json")
    rows = [p["trial"] for p in record["pairs"]]
    with pytest.raises(ValueError, match="Reused prior"):
        orch.environment.register(rows, record["experiment"]["environment"])
    with pytest.raises(ValueError, match="Different environment"):
        orch.environment.register(rows, dict(record["experiment"]["environment"], judge_ref="other"))


async def test_interrupted_gateway_does_not_restart_business_trial(tmp_path, monkeypatch):
    from agent_cost_layer.recovery import TransientModelError

    host = Host()
    original = Gateway.chat_completion
    failures = []

    async def limited(self, *, role, messages, **kwargs):
        if "Stage: blind." in messages[0]["content"]:
            failures.append(role)
            raise TransientModelError("limited", status_code=429)
        return await original(self, role=role, messages=messages, **kwargs)

    monkeypatch.setattr(Gateway, "chat_completion", limited)
    out, orch, _ = await pipeline(tmp_path, host)
    assert out["outcome"] == "interrupted" and out["error_type"] == "TransientModelError"
    assert len(failures) == 1 and len(host.starts) == 6
    assert not orch.trials and out["budgets"]["experiment_spend_used"] == 12


async def test_resume_after_two_interrupted_reviews(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import runpy
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts/optimize65.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPTIMIZATION_MODE", "trace_only")
    monkeypatch.setenv("TRIMCOST_BASE_URL", "http://127.0.0.1:8765/v1")
    monkeypatch.setenv("TRIMCOST_API_KEY", "unit-test-only")
    monkeypatch.setattr(sys, "argv", [str(script), "unused.zip", "all"])
    previous = os.umask(0o077)
    try:
        pending = runpy.run_path(str(script))["pending_observation"]
    finally:
        os.umask(previous)
    first, stopped = tmp_path / "attempt-01", tmp_path / "attempt-02"
    out, orch, _ = await pipeline(first, Host())
    assert out["outcome"] == "batch_reviewed"
    stopped.mkdir()
    # Simulate a second review ending before there is any experiment in its workspace.
    exp, pairs, metrics, plan = pending([first, stopped], orch.trials[:-1], orch.workspace)
    assert plan == orch.trials[-1]["plan"]
    assert metrics == orch.trials[-1]["metrics"] and len(pairs) == 6
    assert exp["experiment_ref"] == metrics["experiment_ref"]
    assert pending([first, stopped], orch.trials, orch.workspace) is None
