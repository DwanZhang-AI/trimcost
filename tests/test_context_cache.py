"""Exercise live HTTP controls against an isolated local provider."""

import asyncio
import json
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from aiohttp import web

from agent_cost_layer.http_proxy import check_policy, policy_document, transform, make_app, HTTP_HANDLERS
from agent_cost_layer.context_management import PrefixMemory, history_patch, BUDGET
from agent_cost_layer.http_search import profile, menu, shortlist, ablations, control_step
from agent_cost_layer.http_controls import route_prices, bind_controls
from agent_cost_layer.http_quality import acceptance, ProxyGuard, invalid_output
from agent_cost_layer.batch import _prices
from agent_cost_layer.optimization import best, next_step
from agent_cost_layer.proxy_trial import HTTPTrialClient
from agent_cost_layer.turn_replay import TurnReplay
from agent_cost_layer.cache_methods import bill
from test_http_proxy import running, proposal, example
from test_probes import OUTPUT


def lookup():
    now = json.dumps(dict(records=[["v", "now"]]))
    old = json.dumps(dict(epoch=0, records=[["v", "old"], ["b", "discardable"]]))
    return dict(
        model="test",
        input=[
            dict(role="system", content="Current report: " + now),
            dict(role="user", content="Earlier report: " + old),
            dict(role="user", content="Look up v in the current report."),
        ],
    )


def search(body, settings=None):
    runner = SimpleNamespace(trial_handlers=HTTP_HANDLERS)
    bind_controls(runner, {"t": [(body, None)]}, settings)
    return menu([], runner, [], False, {}, "automatic")


def policy(plans, label):
    doc = policy_document(
        dict(ordered_actions=next(p["actions"] for p in plans if p["http_content"] == label))
    )
    check_policy(doc)
    return doc


def test_joint_plan_and_content_control():
    req = lookup()
    original = deepcopy(req)
    plans = search(req)
    assert profile({"t": [(req, None)]})["history"] == 1
    selected = policy(plans, "15+03")
    hits = []
    out = transform(req, "/responses", selected, "x", applied=hits)
    assert hits == ["15", "03"] and out["prompt_cache_key"]
    assert out["input"][0] == req["input"][0] and out["input"][-1] == req["input"][-1]
    assert json.loads(out["input"][1]["content"].split(": ", 1)[1]) == dict(records=[["v", "old"]], epoch=0)
    assert req == original
    assert (
        transform(dict(req, prompt_cache_key="existing"), "/responses", selected, "x")["prompt_cache_key"]
        == "existing"
    )
    assert transform(req, "/responses", dict(selected, trigger={"match": {"model": "no"}}), "x") == req
    with pytest.raises(ValueError):
        check_policy(dict(selected, ordered_actions=selected["ordered_actions"][::-1]))
    assert [p["http_content"] for p in shortlist(plans, [dict(plan="15+03|live")])] == ["15"]
    req["input"][0]["content"] = "Archive reports. " + req["input"][0]["content"]
    assert transform(req, "/responses", policy(plans, "15"), "x") == req


def test_history_preserves_tool_call_and_latest_evidence():
    old = "first\n" + "irrelevant\n" * 600 + "shipping 23\n" + "other\n" * 600 + "last"
    req = dict(
        model="test",
        input=[
            dict(role="user", content="check shipping"),
            dict(type="function_call_output", call_id="one", output=old),
            dict(type="function_call_output", call_id="two", output=old),
        ],
    )
    before = deepcopy(req)
    history_patch(req, BUDGET)
    assert req["input"][2] == before["input"][2]
    result = req["input"][1]
    assert result["call_id"] == "one" and "shipping 23" in result["output"] and len(result["output"]) < 200
    before["input"][0]["content"] = "verbatim shipping"
    history_patch(before, BUDGET)
    assert before["input"][1]["output"] == old


def test_memory_scope_expiry_and_branch():
    m = PrefixMemory(capacity=2, ttl=5)
    computed = []

    def send(scope, t, key, body):
        def build():
            computed.append(key)
            return dict(body, prompt_cache_key=key)

        return m.route(body, scope, "policy", build, now=t)["prompt_cache_key"]

    req = dict(example(), conversation="conv")
    assert send("a", 0, "k", req) == "k"
    assert send("b", 1, "x", req) == "x"
    assert send("a", 2, "y", dict(req, input=req["input"] + [{"role": "user", "content": "next"}])) == "k"
    assert send("a", 3, "z", req) == "z"
    assert send("a", 9, "expired", req) == "expired"
    assert computed == ["k", "x", "z", "expired"]
    assert "Export item" not in repr(m.entries)


def test_ablation_uses_same_scope_and_candidate_cost():
    def record(i, name, j, read, base):
        return dict(
            round=i,
            plan=name + "|live",
            metrics=dict(
                n=1,
                passed=True,
                checks=dict(executed=True),
                meter="proxy",
                scope="task_success",
                action_hits={},
                baseline=dict(J=base),
                candidate=dict(J=j, cost=j, read=read, cache_credit=0.8 * read),
            ),
        )

    rounds = [record(1, "15+03", 80, 50, 105), record(2, "15", 80.4, 30, 99), record(3, "03", 95, 20, 100)]
    assert best(rounds[:1]) is None and best(rounds)["round"] == 2
    (pair,) = ablations(rounds)
    assert pair["credit_delta"] == 16 and pair["cold_delta"] == -15.6
    assert pair["added_saving_j"] == pytest.approx(0.4) and pair["interaction_j"] == pytest.approx(-9.6)
    rounds[0]["metrics"]["checks"]["executed"] = False
    assert ablations(rounds)[0]["added_saving_j"] is None
    rounds[1]["metrics"]["scope"] = "wrong"
    with pytest.raises(ValueError):
        ablations(rounds)


def test_veto_and_truncation():
    pol = proposal("23")
    grade = dict(
        n=30,
        joint_calls=1,
        trial=True,
        action_hits={"23": 1},
        actions=["23"],
        regressions=1,
        baseline=dict(total_tokens=100, weighted_J=100, latency_p95=1),
        candidate=dict(total_tokens=70, weighted_J=70, latency_p95=1),
    )
    verdict = acceptance(pol, grade)
    assert verdict["reasons"] == ["quality"] and ProxyGuard(pol, verdict).disabled
    verdict = acceptance(pol, dict(grade, regressions=0))
    assert not ProxyGuard(pol, verdict).disabled and ProxyGuard(proposal("03"), verdict).disabled
    for body in [
        {"stop_reason": "max_tokens"},
        {"status": "incomplete"},
        {"choices": [{"finish_reason": "length"}]},
    ]:
        assert invalid_output(json.dumps(body))
    assert invalid_output(json.dumps({"output": OUTPUT}), True)


async def test_automatic_bypass_on_bad_json_without_retry():
    calls = []

    async def provider(request):
        calls.append(await request.json())
        return web.json_response(dict(output=OUTPUT))

    app = web.Application()
    app.router.add_post("/v1/responses", provider)
    async with running(app) as root, running(make_app(root, proposal("23"))) as url:
        async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
            for _ in range(2):
                result = await client.post("/v1/responses", json=example())
                assert result.json() == dict(output=OUTPUT)
    assert len(calls) == 2 and "text" in calls[0] and calls[1] == example()


def rates(factor):
    return dict(
        unit="per_1k_tokens",
        currency="USD",
        rates=dict(input=factor, cached_read=0.2 * factor, output=4 * factor, cache_write=1.25 * factor),
    )


ROUTE = dict(match=dict(source_model="test", target_model="small", max_input_tokens=512), pricing=rates(1))


def test_approved_route_and_cap():
    body = dict(model="test", input="add one", max_output_tokens=128)
    plans = search(body, dict(route=ROUTE, max_output_tokens=50))
    for name, update in [("22", dict(model="small")), ("23@50", dict(max_output_tokens=50))]:
        pol = policy(plans, name)
        assert transform(body, "/responses", pol, "x") == dict(body, **update)
        for guard in (dict(stream=True), dict(input="verbatim"), dict(tools=[{}]), dict(conversation="a")):
            assert transform(dict(body, **guard), "/responses", pol, "x") == dict(body, **guard)
    with pytest.raises(ValueError):
        route_prices(_prices({"pricing": rates(2)}, []), dict(ROUTE, pricing=dict(rates(1), currency="EUR")))


async def test_route_priced_per_returned_model():
    req = dict(model="test", input="hello")
    pol = policy(search(req, dict(route=ROUTE)), "22+03")

    async def provider(request):
        obj = await request.json()
        return web.json_response(
            dict(
                id=obj["model"],
                model=obj["model"],
                status="completed",
                output=OUTPUT,
                usage=dict(input_tokens=100, cached_tokens=50, output_tokens=10, total_tokens=110),
            )
        )

    app = web.Application()
    app.router.add_post("/", provider)
    prices = route_prices(_prices({"pricing": rates(2)}, []), ROUTE)
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        socket = Path(d) / "api"
        async with running(app, socket), httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(socket))
        ) as client:
            runner = TurnReplay(
                {"t": [(req, OUTPUT)]}, HTTPTrialClient(client, socket), "test", asyncio.Semaphore(1)
            )
            rows = await runner(runtime=pol, prices=prices, binding="b", reserve=lambda: None)
    a, b = rows
    assert a["cost"] == 0.2 and b["cost"] == 0.1
    assert b["cache_credit"] == 0.04 and b["receipts"][0]["http"]["applied"] == ["22", "03"]
    b["receipts"][0]["served_model"] = "test"
    with pytest.raises(ValueError, match="Returned model"):
        bill(b["receipts"], prices, 0)


@pytest.mark.parametrize("label,settings", [("22", {"route": ROUTE}), ("23@40", {"max_output_tokens": 40})])
@pytest.mark.parametrize("environment", [False, True])
async def test_short_request_gets_its_own_reviewed_trial(tmp_path, label, settings, environment):
    orch, count = await run_http_trials(tmp_path, settings, environment, [label], 1)
    assert orch.trials[0]["plan"] == label + "|live"
    assert orch.trials[0]["metrics"]["action_hits"] == {label[:2]: 1}
    assert count == 2


@pytest.mark.parametrize("environment", [False, True])
@pytest.mark.parametrize("extra_reads", [0, 20])
async def test_adaptive_key_trial(tmp_path, environment, extra_reads):
    from agent_cost_layer.proxy import ActiveLayerPolicy

    sequence = ["23@40+03", "23@40"]
    if extra_reads:
        sequence.append("03")
    orch, count = await run_http_trials(
        tmp_path, {"max_output_tokens": 40}, environment, sequence, 3, extra_reads
    )
    assert count == len(sequence) * 2
    assert orch.budgets.experiment_spend_used == count
    ledger = orch.workspace.read_json("/agents/decision_hub/work/optimization.json")
    assert [r["plan"] for r in ledger["rounds"]] == [name + "|live" for name in sequence]
    assert ledger["stop"] == ("round_budget" if extra_reads else "no_incremental_cache_gain")
    assert ledger["winner"] == (1 if extra_reads else 2)
    (pair,) = ledger["ablations"]
    assert (pair["key_j"] is None) == (not extra_reads)
    assert (pair["interaction_j"] is None) == (not extra_reads)
    policy = ActiveLayerPolicy.from_reviewed_trial(tmp_path)
    assert [a["action_id"] for a in policy.ordered_actions] == (["23", "03"] if extra_reads else ["23"])


async def run_http_trials(tmp_path, settings, environment, sequence, budget, extra_reads=0,
                          *, objective="business_cost", hooks=()):
    from agent_cost_layer.agents import build_default_handlers
    from agent_cost_layer.orchestrator import CostLayerOrchestrator
    from agent_cost_layer.projections import project, import_features
    from test_trial_loop import Gateway

    proposals = iter(sequence)
    reviewed = []

    class Controller(Gateway):
        async def chat_completion(self, *, role, messages, **kwargs):
            if "Stage: coverage_review." in messages[0]["content"]:
                assert "action_hits counts requests per action" in messages[0]["content"]
                assert "wire_tasks counts distinct tasks" in messages[0]["content"]
            if "Stage: recompute." in messages[0]["content"]:
                check = json.loads(messages[1]["content"])["evidence"]
                assert "03|live" not in messages[0]["content"]
                assert check["action_order"] == [a["action_id"] for a in check["actions"]]
                assert check["routing_key_requested"] == ("03" in check["action_order"])
            if hooks and "Stage: decision_review." in messages[0]["content"]:
                verdict = json.loads(messages[1]["content"])["evidence"]
                trial = verdict["proposed"]["trial"]
                assert verdict["verified_arithmetic"]["paired_reward"] == pytest.approx(trial["reward"])
                assert verdict["host_hits"] == trial["effects"] == {"19": 1}
                assert verdict["wire_hits"] == ({"23": 1} if "23" in sequence[0] else {})
                assert trial["action_hits"] == verdict["host_hits"] | verdict["wire_hits"]
                assert "Only wire_hits refer to HTTP edits" in messages[0]["content"]
            if "Stage: strategy_review." in messages[0]["content"]:
                selected = json.loads(messages[1]["content"])["evidence"]["selected"]
                label = sequence[len(reviewed)]
                assert selected["plan"] == label + "|live"
                codes = [part.split("@")[0] for part in label.split("+")]
                assert [a["action_id"] for a in selected["actions"]] == codes
                if hooks:
                    assert "http_content" not in selected
                    assert selected["host_actions"] == [c for c in codes if c in hooks]
                    assert selected["wire_actions"] == ([c for c in codes if c not in hooks] or ["00"])
                    assert "host_actions before wire_actions" in messages[0]["content"]
                else:
                    assert selected["http_content"] == label
                    assert "The suffix denotes trial mode" in messages[0]["content"]
                assert "Only action 03 adds a routing key" in messages[0]["content"]
                reviewed.append(selected["plan"].removesuffix("|live"))
            if role == "optimizer":
                evidence = json.loads(messages[1]["content"])["evidence"]
                label = next(proposals)
                assert label + "|live" in evidence["candidates"]
                answer = json.dumps(dict(decision=label + "|live", reason="test"))
                return {
                    "_raw_responses": {"id": kwargs["request_id"], "model": "fixture", "usage": {}},
                    "choices": [{"message": {"content": answer}}],
                }
            return await super().chat_completion(role=role, messages=messages, **kwargs)

    count = 0

    async def provider(request):
        nonlocal count
        count += 1
        body = await request.json()
        n = 10 if body["max_output_tokens"] == 40 else 30
        cached = 50 + (extra_reads if body.get("prompt_cache_key") else 0)
        return web.json_response(
            dict(
                id=str(count),
                model=body["model"],
                status="completed",
                output=OUTPUT,
                usage=dict(input_tokens=100, cached_tokens=cached, output_tokens=n, total_tokens=100 + n),
            )
        )

    app = web.Application()
    app.router.add_post("/", provider)
    body = dict(model="test", input=[dict(role="user", content="hello")], max_output_tokens=100)
    rows = [dict(**body, task_id="t", request_id="r", timestamp=0, duration_ms=10, response_text="a")]
    rows[0]["host_signals"] = list(hooks)
    meta = [dict(scope=dict(batch=True), pricing=rates(2))]
    cfg = dict(
        evaluation_target="paired", budget=dict(max_trials=budget, objective=objective), gates=dict(max_p95_latency_ratio=1000)
    )
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        socket = Path(d) / "api"
        async with running(app, socket), httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(socket))
        ) as client:
            runner = TurnReplay(
                {"t": [(body, OUTPUT)]}, HTTPTrialClient(client, socket), "test", asyncio.Semaphore(1)
            )
            runner.http_only = True
            runner.host_handlers = frozenset(hooks)
            runner.trial_handlers = HTTP_HANDLERS | runner.host_handlers
            bind_controls(runner, runner.requests, settings)
            from contextlib import asynccontextmanager
            from agent_cost_layer.environment import TaskResult, Usage
            from agent_cost_layer.cache_methods import provider_usage

            @asynccontextmanager
            async def reset(*, task_id, snapshot_ref, isolation_id):
                session = SimpleNamespace(task_id=task_id, state_digest="original", client=runner.client)

                async def send(wire, *, controls):
                    res = await session.client.post("http://localhost/", json=wire)
                    session.last_proof = res.extensions.get("wire_proof")
                    obj = res.json()
                    return obj, Usage(obj["id"], served_model=obj["model"], **provider_usage(obj["usage"]))

                session.commands = ()
                session.configure_actions = lambda ids: setattr(session, "commands", ids)

                async def run(request):
                    from agent_cost_layer.util import digest
                    if hooks and session.commands:
                        assert session.commands == ("19",)
                        session.skipped_first = digest(body)
                    elif hooks:
                        await request(body)
                    result = await request(body)
                    return TaskResult(dict(check=result["output"] == OUTPUT), 0,
                                      effects={i: 1 for i in session.commands})

                session.send = send
                session.run = run
                yield session

            if environment:
                runner.reset = reset
                runner.environment_id = "stub"
                runner.snapshot_ref = "initial"
                runner.judge_ref = "exact"
            orch = CostLayerOrchestrator(
                tmp_path,
                handlers=build_default_handlers(),
                execution_mode="raw_batch",
                decision_gateway=Controller(),
                trial_runner=None if environment else runner,
                environment=runner if environment else None,
                enable_checkpoints=False,
            )
            import_features(orch.workspace, project(rows, cfg, meta), cfg, meta)
            result = await orch.run()
            assert result["outcome"] == "batch_reviewed", (
                result.get("error"),
                str(result.get("result"))[:500],
            )
            assert reviewed == sequence
            return orch, count


def test_reject_server_state_and_split_triggers():
    from agent_cost_layer.turn_replay import responses_body
    from agent_cost_layer.optimization import score

    with pytest.raises(ValueError):
        responses_body(dict(example(), conversation="server"))
    rows = []
    for task in ["15", "03"]:
        for arm in ["baseline", "candidate"]:
            proof = dict(expected=["15", "03"], applied=[task])
            rows.append(
                dict(
                    task_id=task,
                    arm=arm,
                    success=True,
                    seconds=1,
                    cost=10 if arm == "baseline" else 5,
                    binding="x",
                    receipts=[dict(http=proof)] if arm == "candidate" else [],
                )
            )
    result = score(
        rows,
        ["15", "03"],
        "x",
        "fixed_turn_reference_match",
        dict(max_quality_regression=0, max_p95_latency_ratio=1.15, min_net_savings_ratio=0.05),
    )
    assert result["checks"]["executed"] is False and not result["passed"]


def cache_pair():
    def obs(plan, j):
        return dict(
            plan=plan + "|live",
            metrics=dict(
                n=2,
                meter="proxy",
                scope="task_success",
                overhead=0,
                passed=True,
                checks=dict(executed=True),
                regressions=[],
                action_hits={k: 1 for k in plan.split("+")},
                candidate=dict(J=j, cost=2 * j, cache_credit=40, read=50, successes=2, critical_errors=0),
            ),
        )

    return [obs("13@128+03", 81), obs("13@128", 80)]


def test_key_schedule_respects_pair_order_and_budgets():
    joint, content = cache_pair()
    key = [dict(plan="03|live")]
    for first, second in [(joint, content), (content, joint)]:
        assert shortlist([second, *key], [first]) == [second]
        assert shortlist(key, [first, second]) == []
        assert control_step(key, [first, second]) == (None, "no_incremental_cache_gain")
    assert shortlist(key, []) == key
    current = dict(content, round=2, reserved=4, role_calls=2)
    orch = SimpleNamespace(trials=[joint], limits=SimpleNamespace(max_rework_cycles_per_candidate=3))
    assert next_step(orch, current, key, {"max_trials": 2}) == (None, "round_budget")
    assert next_step(orch, current, [], {"max_trials": 3}) == (None, "no_distinct_candidate")


@pytest.mark.parametrize(
    "field,value",
    [
        ("scope", "fixed_turn_reference_match"),
        ("meter", "configured_scenario"),
        ("n", 1),
        ("overhead", 1),
        ("passed", False),
        ("regressions", [1]),
        ("checks", {"executed": False}),
        ("action_hits", {"13": 2}),
        ("candidate.J", None),
        ("candidate.J", 85),
        ("candidate.cache_credit", 39),
        ("candidate.read", 49),
        ("candidate.successes", 1),
        ("candidate.cost", 170),
        ("candidate.critical_errors", 1),
    ],
)
def test_do_not_skip_on_conflicting_or_incomplete_evidence(field, value):
    pair = cache_pair()
    metric = pair[1]["metrics"]
    if "." in field:
        metric = metric["candidate"]
    metric[field.split(".")[-1]] = value
    key = [dict(plan="03|live")]
    assert control_step(key, pair) == ("03|live", None)
    assert shortlist(key, pair) == key


def test_other_variants_remain_eligible():
    joint, content = cache_pair()
    content["plan"] = "13@160|live"
    key = [dict(plan="03|live")]
    assert shortlist(key, [joint, content]) == key
    joint["metrics"]["passed"] = False
    other = dict(plan="15|live")
    assert other in shortlist([other, *key], [joint, content])


@pytest.mark.parametrize("environment", [False, True])
async def test_raw_meter_http(tmp_path, environment):
    orch, calls = await run_http_trials(tmp_path, {"max_output_tokens": 40}, environment,
                                       ["23@40"], 1, objective="raw_tokens")
    m = orch.trials[0]["metrics"]
    assert calls == 2 and m["meter"] == "raw_tokens"
    assert m["reward"] == pytest.approx(20 / 130) and m["candidate"]["J"] == 110


@pytest.mark.parametrize("label", ["19", "19+23@40"])
async def test_host_proxy_trial(tmp_path, label):
    from agent_cost_layer.proxy import ActiveLayerPolicy
    settings = {} if label == "19" else {"max_output_tokens": 40}
    orch, calls = await run_http_trials(tmp_path, settings, True, [label], 1,
                                       objective="raw_tokens", hooks=("19",))
    m = orch.trials[0]["metrics"]
    assert calls == 3 and m["baseline"]["J"] == 260
    assert m["passed"] and m["candidate"]["J"] == (130 if label == "19" else 110)
    assert m["action_hits"] == ({"19": 1} if label == "19" else {"19": 1, "23": 1})
    full = ActiveLayerPolicy.from_reviewed_trial(tmp_path)
    assert full.ordered_actions[0]["action_id"] == "19"
    with pytest.raises(ValueError):
        check_policy(policy_document(full))
