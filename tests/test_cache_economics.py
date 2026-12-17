"""Regression tests for the same pre-existing cache gate at selection, review and load."""
from copy import deepcopy
import json

import pytest

from agent_cost_layer.batch import _prices
from agent_cost_layer.cache_economics import aggregate, compare_cache, verified_cost
from agent_cost_layer.projections import actions_for, import_features, project
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.util import digest
from test_multi_agent_batch import run, sdk, wire, Decisions


PRICES = _prices({"pricing": None}, [])


def q(n, read=0, written=0, retained=0):
    return dict(ordinary=n-read-written, read=read, write=written, output=1,
                warm=n//128*128, retained=retained)


def test_existing_credits_reverse_token_only_ranking():
    a = q(512, read=384)
    b = q(384, read=128, retained=128)
    checks = compare_cache(a, b, "automatic", "automatic", PRICES, .05)
    assert checks["gross"] == 128
    assert checks["net"] == pytest.approx(128 - (384-128)*.8)
    assert checks["net"] == pytest.approx(checks["gross"]-checks["old_credit"]+checks["new_credit"])
    assert not checks["passed"]


def test_warm_switch_requires_preserved_prefix_and_rewarming_is_separate():
    a = q(512)
    b = q(256)
    checks = compare_cache(a, b, "automatic", "automatic", PRICES, .05)
    assert checks["net"] > 0 and checks["switch_net"] < 0
    assert checks["rewarmed"] < checks["warm_baseline"] < checks["switch"]
    assert not checks["passed"]
    b["retained"] = 256
    ok = compare_cache(a, b, "automatic", "automatic", PRICES, .05)
    assert ok["passed"] and ok["rewarmed"] == ok["switch"]
    assert not compare_cache(a, b, "automatic", "automatic", PRICES, .60)["passed"]
    assert compare_cache(a, b, "cold", "cold", PRICES, .05)["passed"]


def test_key_change_rebuild_uses_write_price_and_no_retained_credit():
    a, b = q(512), q(256, written=256, retained=256)
    check = compare_cache(a, b, "automatic", "most_recent_completed/5m", PRICES, .05)
    assert check["switch"] == 256*1.25+4 and not check["passed"]
    assert "retained" not in check and "rewarmed" not in check
    known = compare_cache(q(512, read=384, written=128), b,
                          "most_recent_completed/1h", "most_recent_completed/5m", PRICES, .05)
    assert known["net"] == pytest.approx(384*.2+128*2-256*1.25)
    assert not known["passed"]


def test_wire_prefix_is_matched_per_call_even_with_more_blocks_than_calls():
    row = wire()
    row["calls"] = row["calls"][:2]
    row["blocks"].append("different " * 2048)
    row["calls"][1]["refs"] = [3, 1, 2]
    payload = project([row], {}, None)
    task = payload["tasks"][0]
    v = task["groups"]["15"]
    assert v["changed"] == 2
    assert v["retained"] >= 2*2048 and v["retained"] < task["groups"]["00"]["warm"]
    assert v["retained"] % 128 == 0
    v["retained"] = v["warm"]+128
    payload["fingerprint"] = digest(payload["tasks"])
    with pytest.raises(ValueError, match="retention"):
        import_features(None, payload, {}, None)


def test_automatic_replay_no_usage_leak_no_cross_tenant_reads():
    rows = sdk()[:2]
    base = project(rows, {}, None)
    dirty = [dict(r, cached_tokens=999, usage={"input_tokens_details":{"cached_tokens":999}},
                  charge=2, billing_amount=123) for r in rows]
    assert project(dirty, {}, None)["tasks"] == base["tasks"]
    q1 = aggregate(base["tasks"], "00", "automatic")
    assert q1["read"] > 0 and q1["write"] == 0
    rows[1]["tenant_id"] = "different"
    q2 = aggregate(project(rows, {}, None)["tasks"], "00", "automatic")
    assert q2["read"] == q2["write"] == 0 and q2["warm"] > 0
    assert q1["ordinary"] + q1["read"] == q2["ordinary"]


@pytest.mark.parametrize("baseline", [None, actions_for("00", "cold")])
async def test_passthrough_does_not_remove_auto_cache_and_bad_switch_stays_off(tmp_path, baseline):
    raw = [dict(task_id="t", request_id="r", model="m", messages=[
        dict(role="tool", content=json.dumps({"records": ["test"]*1500}, indent=1))], response_text="ok")]
    config = dict(evaluation_target="paired", baseline_actions=baseline)
    orch, result = await run(tmp_path, raw, config)
    assert result["outcome"] == "keep_baseline_not_profitable"
    exclusion = orch.workspace.read_json("/agents/optimizer/work/excluded.json")
    assert exclusion["reference"]["reference"] == "automatic"
    check = next(p["cache_test"] for p in exclusion["plans"] if p["content"] == "13")
    assert check["gross"] > 0 and check["switch_net"] < 0
    assert not orch.approved("builder_test") and not check["passed"]


async def test_robust_trial_only_with_same_gate_in_both_roles_and_runtime(tmp_path):
    class Inspect(Decisions):
        async def chat_completion(self, *, role, messages, **kwargs):
            evidence = json.loads(messages[1]["content"])["evidence"]
            if role == "optimizer":
                self.warm = evidence["reference"]["old_warm_cost"]
                assert evidence["columns"][-2:] == ["old_warm_switch_cost", "rewarmed_if_implicit"]
            if role == "decision_hub" and "Stage: decision." in messages[0]["content"]:
                check = evidence["cost"]["cache_test"]
                assert check["warm_baseline"] == self.warm and check["passed"]
            return await super().chat_completion(role=role, messages=messages, **kwargs)

    orch, result = await run(tmp_path, sdk(), dict(evaluation_target="paired"), gateway=Inspect())
    assert result["outcome"] == "batch_reviewed", result
    rec = result["result"]["payload"]
    cost = rec["cost"]
    assert rec["choice"] == "test_only" and not rec["deployable"]
    assert cost["delta_vs_current"] is None and cost["measured_saving"] is None
    comp = orch.workspace.read_json("/agents/optimizer/work/replay_comparison.json")
    assert verified_cost(cost, comp, .05)
    assert not verified_cost(dict(cost, estimated_delta=1.0), comp, .05)
    assert not verified_cost(cost, comp, .01)
    bad = deepcopy(comp)
    bad["selected"]["cache_test"]["switch"] = cost["cache_test"]["warm_baseline"]+1
    assert not verified_cost(dict(cost, cache_test=bad["selected"]["cache_test"]), bad, .05)
    ActiveLayerPolicy.from_reviewed_trial(tmp_path)
    orch.workspace.write_json_system("/agents/optimizer/work/replay_comparison.json", bad)
    with pytest.raises(ValueError, match="approved offline trial"):
        ActiveLayerPolicy.from_reviewed_trial(tmp_path)


def test_disabled_must_be_explicit_and_cannot_conflict_with_ttl():
    config = dict(baseline_cache_disabled=True, baseline_actions=actions_for("00", "most_recent_completed/5m"))
    with pytest.raises(ValueError, match="Conflicting"):
        import_features(None, project(sdk(), config, None), config, None)
