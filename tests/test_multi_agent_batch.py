import json
from types import SimpleNamespace

import pytest

from agent_cost_layer.actions import apply_ordered_actions
from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.batch_flow import grade
from agent_cost_layer.model_gateway import DECISION_MODEL
from agent_cost_layer.orchestrator import CostLayerOrchestrator, CompletionContractError
from agent_cost_layer.projections import actions_for, project, import_features
from agent_cost_layer.util import read_jsonl


def sdk():
    def request(idx):
        return dict(task_id="test", request_id=str(idx), model="fixture", timestamp=idx*10, duration_ms=100,
                    response_text="answer", messages=[
                        {"role": "system", "content":"same " * 2000},
                        {"role":"tool", "content":"sensitive old value " * 2600},
                        {"role":"tool", "content":"latest"}, {"role":"user","content":"Hello"}])
    return [request(i) for i in range(4)]


def wire():
    return dict(trace_id="T", blocks=["shared " * 2048, json.dumps({
        "type":"function_call_output", "output":[{"type":"output_text","text":"large " * 2500},
                                                {"type":"image","id":"media"}]}),
        '{"type":"function_call_output","output":"latest"}'],
        calls=[dict(refs=[0,1,2], lane="a", t=i*2, t_end=i*2+1, static_blocks=1, output_segments=["ok"])
               for i in range(4)])


def test_action_parameters_and_typed_tool_results():
    row = wire()
    req = {"input": [json.loads(v) for v in row["blocks"][1:]]}
    res = apply_ordered_actions(req, actions_for("13+15","cold")).request
    assert res["input"][0]["output"][1] == req["input"][0]["output"][1]
    assert res["input"][1] == req["input"][1]
    assert res["input"][0]["output"][0]["text"] != req["input"][0]["output"][0]["text"]
    data = project([row], {}, None)
    assert data["tasks"][0]["groups"]["15"]["changed"] == 4 and "media" not in json.dumps(data)


def test_projection_tampering_denied(tmp_path):
    payload = project([wire()], {}, None)
    payload["tasks"][0]["counts"]["calls"] += 1
    with pytest.raises(ValueError, match="damaged"):
        import_features(None, payload, {}, None)


def test_missing_task_arm_fails_closed():
    with pytest.raises(ValueError, match="Incomplete"):
        grade([], {}, {"tasks":[{"task_id":"x"}]}, {})


async def run(tmp_path, rows, config=None, gateway=None, meta=None):
    config = config or {}
    orch = CostLayerOrchestrator(tmp_path, handlers=build_default_handlers(), execution_mode="raw_batch",
                                 decision_gateway=gateway, enable_checkpoints=False)
    payload = project(rows, config, meta)
    import_features(orch.workspace, payload, config, meta)
    return orch, await orch.run()


@pytest.mark.asyncio
async def test_integrated_scheduler_with_feedback_and_no_release(tmp_path):
    orch, out = await run(tmp_path, sdk(), dict(baseline_cache_disabled=True))
    assert out["outcome"] == "batch_reviewed", out
    assert out["release_bundle"] is None and not orch.finalized
    result = out["result"]["payload"]
    assert result["rework"][0]["event"] == "quality_to_optimizer"
    assert result["rework"][0]["verdict"] == "needs_task_run"
    assert result["rework"][0]["checks"]["changed"] == 1
    assert not result["deployable"] and result["cost"]["delta_vs_current"] == result["cost"]["estimated_delta"]
    assert result["cost"]["delta_J"] is result["quality_delta"] is None
    assert result["quality"]["input_checks"] == {"unchanged": 1}
    assert result["quality"]["coverage"]["unknown"] == 1
    assert result["ordered_actions"][0]["action_id"] == "03"
    assert all(orch.approved(k) for k in ("trace_analyst","quality_rubric","optimizer","builder_test",
                                         "paired_experiment","quality_eval","cost_eval","decision_hub"))
    assert not orch.approved("builder_release")
    assert len(read_jsonl(orch.workspace.resolve("/experiments/current/pairs.jsonl"))) == 2
    assert "sensitive old value" not in orch.workspace.read_bytes("/input/projected_tasks.jsonl").decode()
    with pytest.raises(CompletionContractError, match="cannot authorize"):
        await orch._tool_finalize_release({})


@pytest.mark.asyncio
async def test_nonpositive_or_unsupported_keeps_baseline(tmp_path):
    rows = sdk()
    for r in rows:
        r["messages"] = r["messages"][:1]
    current = dict(baseline_actions=actions_for("00","most_recent_completed/5m"))
    _, out = await run(tmp_path/"current", rows, config=current)
    assert out["outcome"] == "keep_baseline_not_profitable", out
    unsupported = [dict(scope={"batch":True}, deployment={"capabilities":{"prefix_cache_control":"unsupported"}})]
    _, out = await run(tmp_path/"unsupported", rows, meta=unsupported)
    assert out["outcome"] == "keep_baseline_not_profitable", out


class Decisions:
    """A controlled decision fixture chooses trials and can stop a review."""
    endpoint = SimpleNamespace(model=DECISION_MODEL, api_style="responses")

    def __init__(self, veto=False):
        self.roles = set()
        self.veto = veto

    async def chat_completion(self, *, role, messages, request_id, **kwargs):
        self.roles.add(role)
        obs = json.loads(messages[1]["content"])["evidence"]
        assert "sensitive old value" not in messages[1]["content"]
        if role in ("trace_analyst", "trace_review"):
            scan = obs.get("submitted", obs)
            assert scan["business_evaluation"] == "not_run" and "paired_test" not in scan
            assert scan["changed_inputs_policy"] in ("queue_for_future_task_run", "rework", "paired_environment")
        if role == "builder" and "Stage: test_build." in messages[0]["content"]:
            assert obs["scope"] in ("virtual_prefix_meter", "offline_projection")
            assert obs["upstream_verified"] is False
        if role == "builder_review" and "Stage: implementation." in messages[0]["content"]:
            assert obs["upstream_verified"] is False and obs["release"] is False
            if "write_by_session" in obs["candidate"]["ordered_actions"][0]["params"]:
                assert obs["scope"] == "virtual_prefix_meter"
                assert obs["capabilities_source"] == "simulated host only"
        answer = "proceed"
        if role == "optimizer":
            assert "candidates" in obs
            if "Stage: compare." in messages[0]["content"]:
                assert obs["excess"] > 0
            answer = min(obs["candidates"], key=lambda k: obs["candidates"][k][0])
            self.selected = answer
        if role == "decision_hub" and "Stage: rework." in messages[0]["content"]:
            answer = "restrict_to_unchanged"
        if role == "decision_hub" and "Stage: decision." in messages[0]["content"]:
            if obs["cost"]["units"] == "virtual_prefix_units":
                assert obs["reference"] == "5m" and obs["cache_mode"] == "virtual_prefix_meter"
                assert "warm_baseline" not in messages[1]["content"]
            answer = "test_only"
        if self.veto and role == "quality_review":
            answer = "block"
        return {"_raw_responses":{"id":request_id,"model":"fixture","usage":{}},
                "choices":[{"message":{"content":json.dumps({"decision":answer,"reason":"test-controlled"})}}]}


@pytest.mark.asyncio
async def test_review_and_real_handler_routing(tmp_path):
    decisions = Decisions()
    orch, out = await run(tmp_path/"yes", sdk(), dict(baseline_cache_disabled=True), gateway=decisions)
    assert out["outcome"] == "batch_reviewed", out
    payload = out["result"]["payload"]
    comp = orch.workspace.read_json("/agents/optimizer/work/replay_comparison.json")
    # Equal-cost policies are valid ties. The builder must use the optimizer's actual pick.
    assert payload["plan"] == decisions.selected == comp["selected"]["plan"]
    assert payload["ordered_actions"] == comp["selected"]["actions"]
    assert payload["cost"]["candidate"] == min(p["cost"] for p in comp["ablations"] if p["eligible"])
    assert decisions.roles == set(build_default_handlers())
    veto = Decisions(veto=True)
    _, out = await run(tmp_path/"no", sdk(), dict(baseline_cache_disabled=True), gateway=veto)
    assert out["outcome"] == "review_blocked"
    assert "builder" not in veto.roles

def test_incomplete_input_comparison_is_never_unchanged():
    pairs = [dict(pair_id="t", task_id="t", arm=arm, experiment_ref="exp", build_id=arm)
             for arm in ("candidate", "baseline")]
    exp = dict(experiment_ref="exp", baseline={"build_id":"baseline"}, candidate={"build_id":"candidate"})
    report = grade(pairs, {"pairing_method":"raw_input_fidelity"}, {"tasks":[{"task_id":"t"}]}, exp)
    assert report["quality_verdict"] == "insufficient_evidence"

@pytest.mark.parametrize("cache", ["cold", "most_recent_completed/5m", "most_recent_completed/1h"])
def test_capability_checks_are_scoped_and_passthrough_is_always_checked(cache):
    from agent_cost_layer.batch_flow import fallback_checks
    policy = SimpleNamespace(ordered_actions=actions_for("13+15", cache), trigger={"match":{}})
    result = fallback_checks(policy)
    expected = {"passthrough_00": True}
    if cache != "cold":
        expected["prefix_cache_control"] = True
    if cache.endswith("/1h"):
        expected["explicit_cache_ttl"] = True
    assert result == expected

@pytest.mark.asyncio
async def test_nonminimal_choice_is_sent_back_not_overwritten(tmp_path):
    class HigherCost(Decisions):
        async def chat_completion(self, *, role, messages, **kwargs):
            result = await super().chat_completion(role=role, messages=messages, **kwargs)
            if role == "optimizer":
                if "Stage: compare." in messages[0]["content"]:
                    self.was_asked_to_reconsider = True
                    choice = "keep"
                else:
                    choice = "00|static_prefix_only/5m"
                result["choices"][0]["message"]["content"] = json.dumps({"decision":choice, "reason":"fixture"})
            return result
    gateway = HigherCost()
    _, out = await run(tmp_path, sdk(), dict(baseline_cache_disabled=True), gateway=gateway)
    assert gateway.was_asked_to_reconsider
    assert out["outcome"] == "keep_baseline_by_choice" and "builder" not in gateway.roles
