import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import httpx
from agent_cost_layer.environment import TaskResult, Usage, verify_rows
from agent_cost_layer.probes import specs, apply_wire
from agent_cost_layer.turn_replay import TurnReplay
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.projections import project, import_features
from agent_cost_layer.proxy import ActiveLayerPolicy
from test_trial_loop import Gateway

OUTPUT = [dict(type="message", content=[dict(type="output_text", text="a")])]


def data(k):
    system = "Export an item as JSON." if k == "23" else "Find an item."
    return dict(
        model="fixture", input=[dict(role="system", content=system), dict(role="user", content="item")]
    )


async def evaluate(root, action, **kwargs):
    cfg = dict(evaluation_target="paired", budget=dict(max_trials=1), gates=dict(max_p95_latency_ratio=100))
    rows = [
        dict(
            **data(action),
            timestamp=0,
            duration_ms=2,
            task_id="T",
            request_id="r",
            response_text="a",
            host_signals=[action]
        )
    ]
    orch = CostLayerOrchestrator(
        root, handlers=build_default_handlers(), execution_mode="raw_batch", decision_gateway=Gateway(), **kwargs
    )
    import_features(orch.workspace, project(rows, cfg, None), cfg, None)
    out = await orch.run()
    assert orch.trials, (out.get("outcome"), out.get("error"), str(out.get("result"))[:500])
    return out, orch


class Fixture:
    trial_handlers = ("18",)
    operation_unit = "starts"
    environment_id = "orders"
    snapshot_ref = "unchanged"
    judge_ref = "checked"

    @asynccontextmanager
    async def reset(self, *, task_id, snapshot_ref, isolation_id):
        s = SimpleNamespace(task_id=task_id, state_digest="initial", commands=())
        s.configure_actions = lambda a: setattr(s, "commands", a)

        async def send(wire, *, controls):
            return "ok", Usage(isolation_id, 100, 0, {}, 1)

        async def run(request):
            assert await request(data("18")) == "ok"
            n = 1 if s.commands else 2
            return TaskResult(
                {"success": True},
                0,
                operation_events=("starts",) * n,
                operation_count=n,
                effects={"18": 1} if s.commands else {},
            )

        s.send = send
        s.run = run
        yield s


async def test_host_live_admission_and_selection(tmp_path):
    out, o = await evaluate(tmp_path, "18", environment=Fixture())
    r = o.trials[0]["metrics"]
    assert r["reward"] == 0.5 and r["provider_saving"] == 0 and r["effects"] == {"18": 1}
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == specs(["18"])
    a = o.workspace.read_json("/agents/decision_hub/records/trial-001.json")
    rows = [x["trial"] for x in a["pairs"]]
    rows[1]["operation_events"] = []
    with pytest.raises(ValueError):
        verify_rows(rows, a["experiment"]["environment"]["prices"])


async def fixed_turn_probe(tmp_path, k):
    class Client:
        n = 0

        async def post(self, url, json):
            self.n += 1
            if k == "23" and self.n == 2:
                assert json["text"]["format"]["type"] == "json_object"
            n = 100 // self.n
            return httpx.Response(
                200,
                json=dict(
                    status="completed",
                    model="fixture",
                    id=str(self.n),
                    output=OUTPUT,
                    usage=dict(input_tokens=n, output_tokens=1, total_tokens=n + 1),
                ),
                request=httpx.Request("POST", url),
            )

    runner = TurnReplay({"T": [(data(k), OUTPUT)]}, Client(), "fixture", asyncio.Semaphore(1))
    out, o = await evaluate(tmp_path, k, trial_runner=runner)
    return out, o


@pytest.mark.parametrize("k", ["23", "15"])
async def test_fixed_turn_probe_and_noop(tmp_path, k):
    out, o = await fixed_turn_probe(tmp_path, k)
    assert o.trials[0]["metrics"]["checks"]["executed"] == (k == "23")
    assert (out["outcome"] == "batch_reviewed") == (k == "23")
    if k == "23":
        assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == specs(["23"])


def test_authorized_shortcut_and_snapshot_scope():
    from agent_cost_layer.host_actions import HostActions

    ops = HostActions(["18", "19"])
    cfg = dict(entry="report_field", authorized="t", selected="total")
    assert ops.field(cfg, "other") is None
    assert ops.field(dict(cfg, entry="free_text"), "t") is None
    assert ops.field(cfg, "t") == "total"
    calls = []

    def read(scope, keys):
        calls.append((scope, keys))
        return [[k, len(calls)] for k in keys]

    first, _ = ops.read(read, "a", "a", "field")
    first[0][1] = -1
    assert ops.read(read, "a", "a", "field") == ([["field", 1]], "cache_hit")
    assert ops.read(read, "b", "b", "field")[1] == "read"
    assert ops.read(read, "a", None, "field")[1] == "read"
    assert len(calls) == 3 and ops.effects == {"18": 1, "19": 1}


def test_ordered_independent_read():
    from agent_cost_layer.host_actions import HostActions

    ops = HostActions(["20"])
    calls = []

    def fetch(scope, keys):
        calls.append(keys)
        return [(k, k) for k in keys]

    assert ops.read(fetch, "t", None, "x", ("x", "y")) == ([("x", "x")], "batch_read")
    assert ops.read(fetch, "t", None, "y") == ([("y", "y")], "batch_member")
    assert calls == [["x", "y"]]
    ops.read(fetch, "t", None, "x", ("x", "y"))
    with pytest.raises(ValueError, match="descriptor"):
        ops.read(fetch, "other", None, "y")
    assert ops.read(fetch, "t", None, "x")[1] == "read"
    with pytest.raises(ValueError, match="order"):
        ops.read(lambda s, ks: [("y", 0), ("x", 1)], "t", None, "x", ("x", "y"))


async def test_inflight_and_notification_guards():
    from agent_cost_layer.host_actions import HostActions

    ops = HostActions(["18", "21"])
    event = asyncio.Event()
    initial = ops.schedule(("k", 1), event.wait())
    assert initial is ops.schedule(("k", 1), event.wait())
    other = ops.schedule(("k", 2), event.wait())
    assert other is not initial
    for notif, progress in ((True, True), (False, False)):
        done, _ = await ops.wait([initial], timeout=0, notifications=notif, progress=progress)
        assert not done
    asyncio.get_running_loop().call_soon(event.set)
    done, _ = await ops.wait([initial, other], timeout=0, notifications=True, progress=False)
    assert len(done) == 2 and ops.effects == {"18": 1, "21": 1}
    after = ops.schedule(("k", 1), event.wait())
    assert after is not initial
    await after


def test_wire_guards():
    import json

    tools = [{"name": "read_" + n, "description": "read-only"} for n in ("a", "b", "c")]
    req = data("12")
    req["input"][0]["content"] = "Tool directory: " + json.dumps(tools)
    apply_wire(req, "12")
    assert req["input"][0]["content"] == "Tool directory: read_a, read_b, read_c"
    tools[0]["name"] = "write"
    original = "Tool directory: " + json.dumps(tools)
    req["input"][0]["content"] = original
    apply_wire(req, "12")
    assert req["input"][0]["content"] == original
    req["input"][0]["content"] = "Current report: a"
    req["input"].insert(1, dict(role="user", content="Earlier report: b"))
    req["input"][-1]["content"] = "Compare the two reports."
    apply_wire(req, "15")
    assert len(req["input"]) == 3
    req["input"][-1]["content"] = "Look up total in the current report."
    apply_wire(req, "15")
    assert len(req["input"]) == 3
    req["_history_optional"] = True
    apply_wire(req, "15")
    assert len(req["input"]) == 2
    req["input"][0]["content"] = "Standard receipt with optional explanation"
    req["input"][-1]["content"] = "Audit"
    apply_wire(req, "23")
    assert "Omit" not in req["input"][0]["content"]


def test_no_blind_host_suggestion_or_missing_capability():
    from agent_cost_layer.probes import available, execution_scope

    demo = SimpleNamespace(environment=None, trial_runner=SimpleNamespace(trial_handlers=["19", "12", "03"]))
    summary = dict(
        opportunities=[dict(action_id=i, capability="unknown") for i in ("19", "12", "03")],
        prices=dict(basis="proxy"),
        totals={},
        measurable_content=[],
    )
    assert available(demo, summary) == ["12"]
    summary["totals"]["missing_timing"] = True
    assert available(demo, summary) == ["12", "03"]
    with pytest.raises(ValueError, match="unavailable"):
        execution_scope(demo, specs(["18"]))
