"""Optional cost of running all agents and distinct HTTP search directions."""

from copy import deepcopy
import pytest

from agent_cost_layer.agent_cost import account, objective
from agent_cost_layer.http_search import shortlist, menu
from agent_cost_layer.optimization import best
from agent_cost_layer.proxy import ActiveLayerPolicy
from test_context_cache import cache_pair, rates
from test_environment import pipeline, Host
from test_trial_loop import Gateway


def receipts(n):
    return {"optimizer": dict(input_tokens=n, output_tokens=2, cached_tokens=1, calls=1, receipts=1)}


def test_price_compatibility_and_missing_receipt():
    proxy = {"basis": "proxy"}
    assert account({}, proxy, receipts(5)) is None
    spec = dict(reuse_batches=10)
    cfg = dict(objective="total_cost", agent_cost=spec)
    assert account(cfg, proxy, receipts(5))["per_batch"] == pytest.approx(1.22)
    usage = receipts(5)
    usage["optimizer"]["calls"] += 1
    assert account(cfg, proxy, usage)["per_batch"] is None
    for meter in ("virtual_prefix_byte", "polls", "configured_scenario"):
        with pytest.raises(ValueError):
            account(cfg, dict(basis=meter), receipts(5))
    spec["pricing"] = rates(3)
    price = dict(basis="configured_scenario", currency="USD")
    assert account(cfg, price, receipts(5))["known_cost"] == pytest.approx(0.0366)
    with pytest.raises(ValueError):
        account(cfg, dict(price, currency="EUR"), receipts(5))
    for bad in [True, 0, -1, 1.1]:
        spec["reuse_batches"] = bad
        with pytest.raises(ValueError):
            account(cfg, price, receipts(5))


def test_reprice_old_winner_with_full_bill():
    rows = cache_pair()
    for i, r in enumerate(rows, 1):
        r["round"] = i
        r["metrics"].update(baseline=dict(J=100), reward=0.2)
    cfg = dict(budget=dict(objective="total_cost", agent_cost=dict(reuse_batches=1)), gates=dict(min_net_savings_ratio=0.05))
    rows[1]["objective"] = objective(rows, cfg, {"basis": "proxy"}, receipts(5))
    assert best(rows)["round"] == 2
    rows[1]["objective"] = objective(rows, cfg, {"basis": "proxy"}, receipts(40))
    assert best(rows) is None


@pytest.mark.parametrize("reuse", [1, 100])
async def test_system_objective_in_real_loop(tmp_path, monkeypatch, reuse):
    original = Gateway.chat_completion

    async def paid(self, *, role, messages, **kwargs):
        ticket = self.budget.reserve_call(role, {})
        self.budget.settle_call(
            role, ticket, dict(input_tokens=10, output_tokens=1, input_tokens_details={"cached_tokens": 5})
        )
        return await original(self, role=role, messages=messages, **kwargs)

    monkeypatch.setattr(Gateway, "chat_completion", paid)
    cfg = dict(
        budget=dict(max_trials=2, objective="total_cost", agent_cost=dict(reuse_batches=reuse)),
        gates=dict(max_p95_latency_ratio=5000),
    )
    result, orch, gateway = await pipeline(tmp_path, Host(), cfg=cfg)
    assert result["outcome"] in ("batch_reviewed", "keep_baseline_not_profitable"), result.get("error")
    payload = result["result"]["payload"]
    ledger = payload["optimization"]
    bill = payload["agent_cost"]
    assert bill["tokens"] == result["budgets"]["model_tokens_used"]
    assert bill["tokens"] == sum(r["role_tokens"] for r in ledger["rounds"])
    assert bill["per_batch"] == pytest.approx(bill["calls"] * 10 / reuse)
    assert len(ledger["rounds"]) == 2
    assert gateway.proposals[1]["agent_cost"]["tokens"] > 0
    assert gateway.proposals[1]["prior_net"]
    if reuse == 1:
        assert payload["choice"] == "keep_baseline" and not ledger["winner"]
    else:
        assert payload["business_reward"] > payload["reward"] > 0
        assert payload["reward"] == pytest.approx((120 - bill["per_batch"]) / 396)
        assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == payload["ordered_actions"]
        recommendation = deepcopy(payload)
        recommendation["usage"]["optimizer"]["input_tokens"] += 1
        from agent_cost_layer.optimization import load_winner

        with pytest.raises(ValueError, match="Agent objective"):
            load_winner(orch.workspace, recommendation)


def test_explore_after_a_matched_pair_and_avoid_orphan_joint():
    a, b = cache_pair()
    a["metrics"]["baseline"] = b["metrics"]["baseline"] = {"J": 100}
    choices = [dict(plan=k + "|live") for k in ("03", "12", "12+03", "13@160")]
    assert [c["plan"] for c in shortlist(choices, [a, b], 1)] == ["12|live", "13@160|live"]
    assert shortlist(choices, [a, b], 2) == choices[1:]
    a["metrics"]["candidate"]["J"] = 69
    assert shortlist(choices, [a, b], 1) == [choices[0], choices[1], choices[3]]
    assert shortlist([choices[1], choices[3]], [a, b, choices[2]], 1) == [choices[1]]


def test_complementary_content_and_key_plans():
    from types import SimpleNamespace

    runner = SimpleNamespace(
        trial_handlers={"03", "12", "23"}, http_profile=dict(history=0, directory=1, output=1, key=1)
    )
    plans = menu([], runner, [], False, {}, "automatic")
    options = {p["http_content"]: p["live_actions"] for p in plans}
    assert options["12+23"] == ["12", "23"]
    assert options["12+23+03"] == ["12", "23", "03"]


@pytest.mark.parametrize("environment", [False, True])
async def test_third_trial_explores_new_action_instead_of_redundant_key(tmp_path, environment):
    from test_context_cache import ROUTE, run_http_trials

    sequence = ["23@40+03", "23@40", "22"]
    orch, count = await run_http_trials(
        tmp_path, {"max_output_tokens": 40, "route": ROUTE}, environment, sequence, 3
    )
    assert count == 6
    ledger = orch.workspace.read_json("/agents/decision_hub/work/optimization.json")
    assert [r["plan"] for r in ledger["rounds"]] == [name + "|live" for name in sequence]
    assert ledger["rounds"][2]["metrics"]["action_hits"] == {"22": 1}
    assert ledger["ablations"][0]["key_j"] is None
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions


async def test_offline_optional_charge_can_be_revalidated(tmp_path, monkeypatch):
    original = Gateway.chat_completion

    async def paid(self, *, role, messages, **kwargs):
        ticket = self.budget.reserve_call(role, {})
        self.budget.settle_call(role, ticket, dict(input_tokens=2, output_tokens=1))
        return await original(self, role=role, messages=messages, **kwargs)

    monkeypatch.setattr(Gateway, "chat_completion", paid)
    cfg = dict(
        evaluation_target="paired",
        baseline_cache_disabled=True,
        budget=dict(objective="total_cost", agent_cost=dict(reuse_batches=100)),
    )
    result, orch, _ = await pipeline(tmp_path, None, cfg=cfg)
    assert result["outcome"] == "batch_reviewed", result.get("error")
    payload = result["result"]["payload"]
    assert payload["business_reward"] > payload["reward"] > 0
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == payload["ordered_actions"]
