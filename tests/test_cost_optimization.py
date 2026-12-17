"""Paired evidence invariants for mixed SDK traces and task-based runs."""
import httpx
import pytest

from agent_cost_layer.actions import apply_ordered_actions, common_capabilities, validate_action_composition
from agent_cost_layer.builder_artifacts import package_build_artifact, verify_build_artifact
from agent_cost_layer.experiment import ReplaySearch, candidate_plans, run_offline_replay, run_triage_probe
from agent_cost_layer.limits import BudgetTracker, BudgetExhaustedError, RunLimits
from agent_cost_layer.llm_agent import prepare_evidence
from agent_cost_layer.model_gateway import ModelGatewayClient, ModelEndpointConfig
from agent_cost_layer.permissions import Workspace
from agent_cost_layer.quality_tools import blind_items, evaluate_paired_outcomes, _judge_single_output
from agent_cost_layer.trace_tools import ReadOnlyTraceTools


CAPS = dict(prefix_cache_control="supported", explicit_cache_ttl="supported")


def row(i, **values):
    req = dict(task_id="a", protocol="openai_responses", request_id=str(i), timestamp=i,
               instructions="keep" * 300, input=" hello" * 800, isolation_domain="same")
    return {**req, **values}


def plan(policy="most_recent_completed", **kwargs):
    return [dict(action_id="03", params=dict(policy=policy, **kwargs))]


def test_order_completion_isolation_and_native_responses():
    reqs = [row(1), row(2,task_id="b"), row(3), row(4,tenant_id="two")]
    diag = ReadOnlyTraceTools(raw_rows=reqs).find_reuse()
    assert [r["prev_request_id"] for r in diag["prefix_matches"]] == ["1","2"]
    result = run_offline_replay(reqs, plan())
    assert diag["total_input_tokens"] > 3000
    assert diag["total_input_tokens"] == sum(result[k] for k in
        ["uncached_input_tokens","cached_read_tokens","cache_write_tokens"])
    overlap = [row(1,duration_ms=3000),row(2)]
    assert not ReadOnlyTraceTools(raw_rows=overlap).find_reuse()["prefix_matches"]
    assert not run_offline_replay(overlap, plan())["cached_read_tokens"]
    assert run_offline_replay([row(1),row(306)],plan(ttl_seconds=300))["cached_read_tokens"] == 0


def test_conversation_count_and_unsupported_policies():
    rows = [dict(task_id="a",request_id="1",messages=[dict(role=k,content=k) for k in
            ["user","assistant","user","assistant"]])]
    assert run_offline_replay(rows,plan())["request_count"] == 2
    assert not validate_action_composition(plan("typo"))["valid"]
    with pytest.raises(ValueError):
        run_offline_replay(rows,plan("typo"))
    with pytest.raises(ValueError):
        run_offline_replay(rows,plan(ttl_seconds=300))


def test_mutually_exclusive_cost_components_and_search():
    rows = [row(1),row(2)]
    a = run_offline_replay(rows, plan(), cache_write_weight=1)
    b = run_offline_replay(rows, plan(), cache_write_weight=2)
    assert a["cache_write_tokens"] == b["cache_write_tokens"] == a["cached_read_tokens"] > 0
    assert b["weighted_input_tokens"] - a["weighted_input_tokens"] == pytest.approx(a["cache_write_tokens"])
    assert not run_offline_replay(rows,plan("second_occurrence_write"))["cached_read_tokens"]
    assert len(list(candidate_plans({"03","10","13","15"},CAPS))) == 44
    search = ReplaySearch(rows,CAPS)
    ranking = search.rank({"03","10"})
    assert ranking[0]["savings"] > 0
    n = len(search.results)
    assert len(search.marginal(ranking[0]["actions"])) >= 1
    assert len(search.results) == n
    assert ReplaySearch(rows,CAPS,baseline=plan()).rank({"03"})[0]["savings"] == 0


def test_mixed_capabilities_and_reduction():
    for a,b in [("supported","unsupported"),("unsupported","supported")]:
        caps = common_capabilities({"deployment":{"A":{"capabilities":{"prefix_cache_control":a}},
                                                 "B":{"capabilities":{"prefix_cache_control":b}}}})
        assert caps["prefix_cache_control"] == "unknown"
        assert len(list(candidate_plans({"03"},caps))) == 1
    all_costs = {"00":["a",3,3],"a":["a",1,2],"b":["a",2,1],"c":["a",2,2],"d":["b",8,8]}
    evidence = dict(costs=all_costs,columns=["content","primary","sensitivity"])
    assert set(prepare_evidence(evidence)["costs"]) == {"00","a","b","d"}
    assert len(all_costs) == 5


def test_preserve_compact_only_fields_and_bind_policy(tmp_path):
    ws = Workspace(tmp_path)
    action = dict(action_id="13",params={"drop_fields":[]})
    payload = row(1,input=[dict(type="function_call_output",output='{ "display_copy": "a b", "x": 1.00 }')])
    value = apply_ordered_actions(payload,[action]).request["input"][0]["output"]
    assert value == '{"display_copy":"a b","x":1.00}'
    spec = dict(candidate_ref="t", ordered_actions=plan(),trigger={"match":{"protocol":"openai_responses"}})
    manifest = package_build_artifact(ws,build_id="x",candidate_spec=spec,capabilities=CAPS)
    assert verify_build_artifact(ws,manifest)["pending_upstream_verification"] == ["03"]
    with pytest.raises(ValueError):
        package_build_artifact(ws,build_id="x",candidate_spec=dict(spec,trigger={}),capabilities=CAPS)


def test_unknown_and_blind_guards():
    pairs = [dict(task_id="a",pair_id="a0",arm=a,experiment_ref="e",output=o,expected_probes=["internal"])
             for a,o in [("candidate","FAILED"),("baseline","DONE")]]
    blind = blind_items(pairs)
    assert all(not ({"arm","pair_id","experiment_ref"} & set(b)) for b in blind)
    assert _judge_single_output(blind[0],dict(rules=[]))[0] == "unknown"
    rubric = dict(rubric_ref="r",rules=[dict(rule_id="R-EXACT",expected={"a":"DONE"}),dict(rule_id="R-PROBES")],
                  gates={"min_judgeable_coverage":1,"max_critical_errors":0,"max_quality_regression":0})
    assert [_judge_single_output(p,rubric)[0] for p in pairs] == ["fail","success"]
    args = dict(experiment_ref="e",build_id="b",candidate_ref="c",rubric=rubric,
                dataset_manifest=dict(tasks=[dict(task_id="a",worlds=["w1","w2"])]))
    with pytest.raises(ValueError):
        evaluate_paired_outcomes(pairs=pairs+pairs,**args)
    q = evaluate_paired_outcomes(pairs=pairs,**args)
    assert q["coverage"]["unknown"] == 1 and q["evidence_level"] == "unknown"


def test_triage_no_execution_or_latency():
    result = run_triage_probe(raw_traces=[row(1)],candidate_spec={"ordered_actions":plan()},
                candidate_pairs=[],target_task_ids=["a"],latency_report={},cost_report={"arms":{"candidate":{"billing_event_count":1}}})
    assert result["suspected_owner"] == "undetermined"
    assert set(result["latency_delta_split_ms"].values()) == {None}


@pytest.mark.parametrize("error,unknown", [
    (httpx.Response(503), 1),
    (httpx.Response(429, text="busy"), 1),
    (httpx.Response(429, json={"error": {"code": "other"}}), 1),
    (httpx.Response(429, json={"error": {"code": "RateLimitExceeded.EndpointRPMExceeded"}, "id": "x"}), 1),
    (httpx.Response(429, json={"error": {"code": "RateLimitExceeded.EndpointRPMExceeded"}}), 0),
])
async def test_gateway_budget_retries_and_restoration(error, unknown):
    budget = BudgetTracker(RunLimits(max_model_calls=2,max_model_tokens=2048))
    gateway = ModelGatewayClient(ModelEndpointConfig("http://127.0.0.1/v1","mock",max_tokens=32),initial_delay_s=0)
    gateway.budget = budget
    responses = iter([error,httpx.Response(200,json={
        "choices":[{"message":{"content":"OK"}}],"usage":dict(prompt_tokens=31,completion_tokens=1,
        prompt_tokens_details={"cached_tokens":5,"cache_write_tokens":20})})])
    gateway._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: next(responses)))
    try:
        kwargs = dict(role="quality",thread_id="t",request_id="r",messages=[dict(role="user",content="?")])
        await gateway.chat_completion(**kwargs)
        assert (budget.model_calls_used,budget.model_tokens_used,budget.unsettled_calls) == (2,32,unknown)
        from agent_cost_layer.agent_cost import account
        bill = account({"objective":"total_cost", "agent_cost": {"reuse_batches": 10}}, {"basis": "proxy"}, budget.role_usage)
        assert bill.get("rpm_rejections", 0) == 1 - unknown
        assert bill["receipts"] == 1
        if unknown:
            assert bill["per_batch"] is None and budget.unsettled_tokens > 0
        else:
            assert bill["per_batch"] == 3.1 and budget.unsettled_tokens == 0
        restored = BudgetTracker(budget.limits)
        restored.restore_usage(budget.snapshot())
        assert restored.role_usage == budget.role_usage
        with pytest.raises(BudgetExhaustedError):
            await gateway.chat_completion(**kwargs)
        gateway.budget = BudgetTracker(RunLimits(max_model_tokens=1))
        with pytest.raises(BudgetExhaustedError):
            await gateway.chat_completion(**kwargs)
        assert gateway.budget.model_calls_used == 0
    finally:
        await gateway.close()

def test_native_responses_events_and_partial_trigger():
    events = [dict(type="function_call",call_id="c",name="find",arguments="{}"),
              dict(type="function_call_output",call_id="c",output='{"display_copy":"foo"}')]
    tools = ReadOnlyTraceTools(raw_rows=[row(1,input=events)])
    assert tools.read_trace()["tool_links"][0]["paired"]
    assert tools.profile_context()["display_copy_clues"]
    rows = [row(1),row(2),row(3,protocol="other")]
    search = ReplaySearch(rows,CAPS,trigger={"match":{"protocol":"openai_responses"}})
    assert search.rank({"03"})[0]["savings"] > 0
    assert search.evaluate(plan())["trigger_skips"] == 1
