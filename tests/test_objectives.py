"""Objective, joint evidence and boundary checks without upstream calls."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agent_cost_layer.batch import _prices
from agent_cost_layer.cache_methods import bill
from agent_cost_layer.context_management import guard
from agent_cost_layer.http_observation import receipt_cost
from agent_cost_layer.http_online import LiveTraffic
from agent_cost_layer.http_proxy import HTTP_HANDLERS, check_policy, policy_document, transform
from agent_cost_layer.http_quality import acceptance
from agent_cost_layer.http_search import menu
from agent_cost_layer.objectives import mode, raw_prices
from agent_cost_layer.optimization import feedback, score
from agent_cost_layer.probes import joint_hit, specs, split_policy, valid_wire_hits
from agent_cost_layer.projections import actions_for
from agent_cost_layer.util import digest


@pytest.mark.parametrize("budget", [
    {"objective": "dollars"}, {"objective": "total_cost"},
    {"objective": "raw_tokens", "agent_cost": {"reuse_batches": 1}},
    {"objective": "raw_tokens", "amortized_trial_cost": 6},
    {"objective": "business_cost", "agent_cost": {"reuse_batches": 100}},
])
def test_incompatible_config(budget):
    assert mode({}) == "business_cost"
    with pytest.raises(ValueError):
        mode(budget)


def test_usage_counts_cached_input_once():
    receipt = dict(usage=dict(uncached_input_tokens=10, cached_read_tokens=20,
                             cache_write_by_ttl={"5m": 3, "1h": 7}, output_tokens=6),
                   original="a", sent="b", controls=None)
    r = bill([receipt], raw_prices(), 100)
    assert r["cost"] == 46 and r["cache_credit"] == 0
    from agent_cost_layer.cache_methods import provider_usage
    usage = provider_usage(dict(input_tokens=40, cached_tokens=20, cache_write_tokens=10,
                                output_tokens=6, total_tokens=46), allow_unspecified=True)
    extra = dict(receipt, usage=usage)
    assert bill([extra], raw_prices(), 0)["cost"] == 46
    with pytest.raises(ValueError, match="Unknown TTL"):
        bill([extra], _prices({"pricing": None}, []), 0)
    assert bill([receipt], _prices({"pricing": None}, []), 0)["cost"] == 55.75
    assert receipt_cost({"input_tokens": 40, "input_tokens_details": {"cached_tokens": 30},
                         "output_tokens": 6}, raw_prices()) == 46
    assert receipt_cost({"input_tokens": 10, "cache_read_input_tokens": 20,
                         "cache_creation_input_tokens": 10, "output_tokens": 6}, raw_prices()) == 46


def test_raw_rewards_include_failed_tasks_but_reject_quality_regression():
    gates = dict(max_quality_regression=0, max_p95_latency_ratio=1.2, min_net_savings_ratio=.05,
                 max_critical_errors=0)
    rows = [dict(task_id=tid, arm=arm, meter="raw_tokens", cost=n, ordinary=n, seconds=1,
                 binding="pair", critical_errors=0, success=not (tid == "x" and arm == "candidate"))
            for tid in ("x","y") for arm,n in (("baseline", 100), ("candidate", 70))]
    r = score(rows, ["x","y"], "pair", "task_success", gates)
    assert r["reward"] == pytest.approx(.3) and not r["passed"]
    assert not r["checks"]["quality"] and r["candidate"]["J"] == 70
    rows[0]["cost"] = 99
    with pytest.raises(ValueError, match="reconcile"):
        score(rows, ["x","y"], "pair", "task_success", gates)


def test_selection_and_feedback_track_the_frozen_objective():
    grade = dict(n=30, trial=True, joint_calls=1, actions=["13"], action_hits={"13": 1}, regressions=0,
                 baseline=dict(total_tokens=300, weighted=300, success=30, weighted_J=10, latency_p95=1),
                 candidate=dict(total_tokens=180, weighted=270, success=30, weighted_J=9, latency_p95=1))
    for target, ratio in (("raw_tokens", .4), ("business_cost", .1), ("total_cost", .04)):
        result = acceptance({}, grade, objective=target, agent_per_task=14.4/24)
        assert result["reward"] == pytest.approx(ratio)
        assert result["decision"] == ("rollback" if target == "total_cost" else "eligible")
    assert acceptance({}, grade, objective="total_cost")["decision"] == "rollback"
    assert acceptance({}, dict(grade, trial=False))["reward"] is None
    rec = dict(round=1, plan="13|live", winner=0,
               metrics=dict(reward=.1, checks={"reward": True}, passed=True),
               objective={"candidates": [{"reward":.04, "passed":False}]})
    f = feedback(rec)
    assert f["constraint"] == "reward" and f["reward"] == .04 and f["business_reward"] == .1


def test_layout_only_authorizes_exact_rotation():
    question = "How many records?"
    table = "Table\n" + json.dumps([{"id": i} for i in range(70)])
    req = dict(model="m", input=[dict(role="system", content="Keep the units"),
                                dict(role="user", content=question+"\n"+table)])
    before = deepcopy(req)
    policy = policy_document(dict(ordered_actions=actions_for("09", "automatic")+specs(["03"])))
    check_policy(policy)
    applied = []
    result = transform(req, "/responses", policy, "scope", applied=applied)
    assert req == before and applied == ["09", "03"]
    assert result["input"][-1]["content"] == table+"\n"+question
    assert not guard(req, result) and guard(req, result, layout=True)
    changed = deepcopy(result)
    changed["input"][-1]["content"] += "!"
    assert not guard(req, changed, layout=True)
    wrong = deepcopy(result)
    wrong["input"][-1]["call_id"] = "extra"
    assert not guard(req, wrong, layout=True)
    for prefix in ("verbatim ", "原文 ", "签名 "):
        protected = deepcopy(req)
        protected["input"][-1]["content"] = prefix + protected["input"][-1]["content"]
        assert transform(protected, "/responses", policy, "s") == protected


def test_mixed_policy_requires_authorization_and_joint_evidence():
    actions = specs(["18", "20", "23", "03"])
    policy = policy_document(dict(ordered_actions=actions))
    ids, wire = split_policy(policy, ("18","20"))
    assert ids == ("18", "20") and wire["ordered_actions"] == specs(["23","03"])
    check_policy(wire)
    for invalid, allow in [(policy, ["18"]), (dict(policy, trigger={"match":{"model":"m"}}), ids),
                           (dict(policy, ordered_actions=actions[::-1]),ids)]:
        with pytest.raises(ValueError):
            split_policy(invalid, allow)
    proof = dict(expected=["23","03"], applied=["23","03"], cache_key=True,
                 changed=True, original="a", sent="b")
    assert valid_wire_hits(proof) and joint_hit(ids, {"18":2,"20":1}, proof)
    assert not joint_hit(ids, {"18":1}, proof)
    assert not joint_hit(ids, {"20":2}, proof)
    assert not joint_hit(ids, {"18":1,"20":1}, dict(proof, applied=["03"]))
    for hits in (["03","23"],["23","23","03"],["03"]):
        assert not valid_wire_hits(dict(proof, applied=hits))
    assert not valid_wire_hits(dict(proof, expected=["00"],applied=["00"]))
    runner = SimpleNamespace(trial_handlers=HTTP_HANDLERS | set(ids),
                             http_profile=dict(history=0,key=1,directory=0,output=1))
    def labels(enabled, raw):
        return {p["http_content"] for p in menu([],runner,["18","03"],False,{},"automatic",
                                                hosts=enabled,raw=raw)}
    assert labels([], True) == {"23"}
    assert labels(ids, True) == {"18","23","18+23"}
    assert "18+23+03" in labels(ids, False)


def test_live_total_needs_task_scope_and_charges_only_once():
    traffic = LiveTraffic(objective="total_cost", min_samples=1, control_every=10)
    policy, body = {}, {"model": "test"}
    verdict = dict(policy=digest(policy), objective="total_cost", agent_per_task=2,
                   decision="eligible", reasons=[])
    args = (policy, "s", "/responses", body)
    assert traffic.start(*args, verdict) is None
    assert traffic.start(*args, dict(verdict, objective="raw_tokens"), "t") is None
    ticket = traffic.start(*args, verdict, "base")
    traffic.finish(ticket, latency_ms=1, unit_cost=10)
    ticket = traffic.start(*args, verdict, "candidate")
    assert ticket[2] == "candidate" and traffic.expenses[ticket[0]] == 2
    traffic.finish(ticket, latency_ms=1, unit_cost=5)
    assert traffic.start(*args, verdict, "candidate") == ticket and not traffic.expenses
    traffic.finish(ticket, latency_ms=1, unit_cost=5)
