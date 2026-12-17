import json
from types import SimpleNamespace as NS

import pytest

from agent_cost_layer.model_gateway import DECISION_MODEL, DECISION_MODEL_VERSION
from agent_cost_layer.probes import specs
from agent_cost_layer.decisions import decide


@pytest.mark.parametrize("actions, hosts, wire", [
    (["19"], ["19"], ["00"]),
    (["18", "20", "12"], ["18", "20"], ["12"]),
    (["12"], [], ["12"]),
    (["21"], None, None),
])
async def test_strategy_review_execution_boundary(tmp_path, actions, hosts, wire):
    async def ask(**request):
        record = json.loads(request["messages"][1]["content"])["evidence"]["selected"]
        assert record["actions"] == specs(actions)
        if hosts:
            assert record["host_actions"] == hosts
            assert record["wire_actions"] == wire
            assert "http_content" not in record
        else:
            assert record["http_content"] == "12"
        return {"choices": [{"message": {"content": '{"decision":"proceed","reason":"approved"}'}}],
                "_raw_responses": {"id": "test", "model": DECISION_MODEL_VERSION, "usage": {}}}

    gateway = NS(endpoint=NS(api_style="responses", model=DECISION_MODEL), chat_completion=ask)
    host = NS(http_only=True, host_handlers=["18", "19", "20"], trial_handlers=["18", "19", "20", "12"])
    orch = NS(decision_gateway=gateway, execution_mode="raw_batch", optimization_mode="environment",
              environment=NS(host=host), prior_decisions={}, run_dir=tmp_path, log=lambda *a, **k: None)
    ctx = NS(orchestrator=orch, role="optimizer_review", thread=NS(thread_id="fake"), request_id="test",
             isolated=False, workspace=NS(read_json=lambda p: {"budget": {"objective": "raw_tokens"}}))
    label = "+".join(actions)
    selected = dict(http_content=label, actions=specs(actions), plan=label+"|live")
    result = decide(ctx, "strategy_review", "Check authorization", {"selected": selected})
    if hosts is None:
        with pytest.raises(ValueError, match="Unauthorized"):
            await result
    else:
        assert await result == "proceed"
    assert selected["http_content"] == label
