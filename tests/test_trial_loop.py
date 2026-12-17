import json
import pytest

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.projections import project, import_features
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.optimization import score
from test_multi_agent_batch import Decisions


class FixedTurnFixture:
    quality_scope = "fixed_turn_reference_match"

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.tried = []

    async def __call__(self, *, runtime, binding, prices, reserve):
        self.tried.append(runtime["ordered_actions"])
        cost, failures = next(self.outcomes)
        rows = []
        for task in range(3):
            for arm in ("baseline", "candidate"):
                reserve()
                rows.append(
                    dict(
                        binding=binding,
                        arm=arm,
                        task_id=str(task),
                        seconds=1.0,
                        success=arm == "baseline" or task not in failures,
                        cost=100 if arm == "baseline" else cost,
                    )
                )
        return rows


class Gateway(Decisions):
    def __init__(self):
        super().__init__()
        self.proposals = []

    async def chat_completion(self, *, role, messages, **kwargs):
        if role == "optimizer":
            self.proposals.append(json.loads(messages[1]["content"])["evidence"])
        answer = await super().chat_completion(role=role, messages=messages, **kwargs)
        if "Stage: feedback." in messages[0]["content"]:
            evidence = json.loads(messages[1]["content"])["evidence"]
            move = "stop" if evidence["stop_limit"] else "continue"
            answer["choices"][0]["message"]["content"] = json.dumps(
                dict(decision=move, reason="cost feedback")
            )
        return answer


async def execute(tmp_path, outcomes, trials=2):
    host = FixedTurnFixture(outcomes)
    gw = Gateway()
    rows = [
        dict(
            task_id=str(i),
            request_id=str(i),
            timestamp=i,
            duration_ms=10,
            model="example",
            messages=[dict(role="tool", content=json.dumps(list(range(n)), indent=2))],
            response_text="ok",
        )
        for i, n in enumerate([35, 72, 110])
    ]
    cfg = dict(evaluation_target="paired", budget=dict(max_trials=trials))
    orch = CostLayerOrchestrator(
        tmp_path,
        handlers=build_default_handlers(),
        execution_mode="raw_batch",
        decision_gateway=gw,
        trial_runner=host,
        enable_checkpoints=False,
    )
    import_features(orch.workspace, project(rows, cfg, None), cfg, None)
    result = await orch.run()
    return orch, gw, host, result


async def test_feedback_and_incumbent(tmp_path):
    orch, gw, host, result = await execute(tmp_path, [(70, ()), (85, ())])
    assert result["outcome"] == "batch_reviewed", result
    p = result["result"]["payload"]
    assert p["optimization"]["winner"] == 1 and p["optimization"]["stop"] == "round_budget"
    assert len(host.tried) == 2 and host.tried[0] != host.tried[1]
    assert gw.proposals[1]["previous_trials"][0]["reward"] == pytest.approx(0.3)
    assert gw.proposals[0]["previous_trials"] == []
    assert gw.proposals[1]["feedback"]["event"] == "reward_to_optimizer"
    assert gw.proposals[1]["previous_trials"][0]["plan"] not in gw.proposals[1]["candidates"]
    assert orch.budgets.experiment_spend_used == 12
    assert not result["release_bundle"]
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == host.tried[0]
    trial = orch.workspace.resolve("/agents/decision_hub/records/trial-001.json")
    bad = json.loads(trial.read_text())
    bad["metrics"]["reward"] = 0.999
    trial.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="binding"):
        ActiveLayerPolicy.from_reviewed_trial(tmp_path)


async def test_quality_failure_then_repair(tmp_path):
    orch, gw, host, result = await execute(tmp_path, [(10, (0,)), (75, ())])
    assert result["outcome"] == "batch_reviewed", result
    p = result["result"]["payload"]
    assert p["optimization"]["winner"] == 2
    assert gw.proposals[1]["previous_trials"][0]["regressions"] == [1]
    assert not gw.proposals[1]["previous_trials"][0]["checks"]["quality"]
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == host.tried[1]


async def test_zero_budget_no_proposal(tmp_path):
    orch, gateway, host, result = await execute(tmp_path, [], trials=0)
    assert not gateway.proposals and not host.tried and not orch.trials
    assert result["outcome"] == "keep_baseline_by_choice"


async def test_no_win(tmp_path):
    orch, gw, host, result = await execute(tmp_path, [(113, ()), (90, (1,))])
    assert result["outcome"] == "keep_baseline_not_profitable", result
    assert result["result"]["payload"]["optimization"]["winner"] == 0
    assert not orch.workspace.is_file("/agents/decision_hub/work/recommendation.json")


def test_incomplete_evidence_denied():
    with pytest.raises(ValueError, match="coverage"):
        score([], ["t"], "x", "task_success", {})


def test_virtual_price_does_not_claim_quality():
    rows = [
        dict(task_id="a", arm=a, cost=c, binding="x", success=None)
        for a, c in [("baseline", 100), ("candidate", 90)]
    ]
    result = score(rows, ["a"], "x", "virtual_prefix_units", {"min_net_savings_ratio": 0.05})
    assert result["passed"] and result["checks"] == {"reward": True}
    assert result["candidate"]["matched"] is None
    assert result["candidate"]["p95"] is None


def test_roundtrip_failure_priority():
    from agent_cost_layer.optimization import feedback

    r = dict(
        round=1,
        plan="09",
        winner=0,
        metrics={"reward": -0.15, "checks": dict(quality=False, latency=False, reward=False)},
    )
    assert feedback(r) == feedback(json.loads(json.dumps(r, sort_keys=True)))
    assert feedback(r)["constraint"] == "quality"


async def test_backoff_and_call_charges(monkeypatch):
    import asyncio, httpx
    from agent_cost_layer.turn_replay import TurnReplay

    slept = []

    async def pause(delay):
        slept.append(delay)

    monkeypatch.setattr(asyncio, "sleep", pause)
    for fail, n in [(False, 2), (True, 6)]:
        charges = []

        def reply(r):
            code = 429 if fail or len(charges) == 1 else 200
            return httpx.Response(code, headers={"Retry-After": "2"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            host = TurnReplay({}, client, "example", asyncio.Semaphore(1))
            call = host._post({}, lambda: charges.append(1), client)
            if fail:
                with pytest.raises(httpx.HTTPStatusError):
                    await call
            else:
                assert (await call).status_code == 200
        assert len(charges) == n
        assert min(slept) >= 2


def test_raw_requests_ignore_billing_and_credentials():
    from agent_cost_layer.turn_replay import from_rows

    r = dict(
        task_id="a",
        request_id="m",
        model="demo",
        input="abc",
        api_key="ignore",
        usage={"cached_tokens": 3},
        assistant_output={
            "content": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]
        },
    )
    requests = from_rows([r, r], {}, None)
    assert len(requests["a"]) == 1 and requests["a"][0][0] == {"input": "abc", "model": "demo"}
