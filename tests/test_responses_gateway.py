"""Contract tests for a Responses-compatible gateway. All HTTP requests use in-memory transport."""
import json

import httpx
import pytest

from agent_cost_layer.model_gateway import (
    DECISION_MODEL,
    DECISION_MODEL_VERSION,
    ModelEndpointConfig,
    ModelGatewayClient,
    ModelResponseError,
    validate_decision_response,
)


def receipt():
    return {
        "id": "resp_test",
        "model": DECISION_MODEL_VERSION,
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "4"}]},
        ],
        "usage": {
            "input_tokens": 105,
            "input_tokens_details": {"cached_tokens": 25, "cache_write_tokens": 10},
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 6},
            "total_tokens": 112,
        },
    }


@pytest.mark.parametrize("base", ["http://127.0.0.1:8765/v1", "https://gateway.example.com/v1"])
async def test_responses_protocol_and_metering(base, tmp_path):
    gateway = ModelGatewayClient(
        ModelEndpointConfig(base, DECISION_MODEL, api_key_override="dummy-credential", api_style="responses"),
        log_dir=tmp_path,
    )
    calls = []

    def respond(request):
        assert str(request.url) == base + "/responses"
        assert request.headers["authorization"] == "Bearer dummy-credential"
        body = json.loads(request.content)
        assert body["model"] == DECISION_MODEL
        assert "temperature" not in body and "reasoning" not in body
        assert body["input"][0] == {"role": "system", "content": "test system"}
        assert body["tools"][0]["name"] == "lookup"
        calls.append(body)
        raw = receipt()
        raw["usage"]["metadata"] = "dummy-credential"
        if len(calls) == 1:
            raw["output"] = [{"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"}]
        else:
            assert [i["type"] for i in body["input"][-2:]] == ["function_call", "function_call_output"]
            assert body["input"][-1]["call_id"] == body["input"][-2]["call_id"] == "call_1"
        return httpx.Response(200, json=raw)

    gateway._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    messages = [{"role": "system", "content": "test system"}, {"role": "user", "content": "test task"}]
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    try:
        for _ in range(2):
            reply = await gateway.chat_completion(
                role="optimizer", thread_id="t", request_id="r", messages=messages, tools=tools
            )
            messages.append(reply["choices"][0]["message"])
            if len(calls) == 1:
                messages.append({"role": "tool", "tool_call_id": "call_1", "content": "4"})
        assert messages[-1]["content"] == "4"
        assert gateway.usage.snapshot()["totals"]["total_tokens"] == 224
        assert gateway.usage.snapshot()["totals"]["cached_tokens"] == 50
    finally:
        await gateway.close()
    text = (tmp_path / "optimizer.jsonl").read_text()
    assert "dummy-credential" not in text and "test task" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["finish_reason"] for r in rows] == ["tool_calls", "stop"]
    for row in rows:
        assert row["role"] == "optimizer" and row["response_id"] == "resp_test"
        assert row["returned_model"] == DECISION_MODEL_VERSION and row["response_status"] == "completed"
        assert row["usage"] == receipt()["usage"]


@pytest.mark.parametrize(("change", "reason"), [
    ({"id": None}, "response.id"),
    ({"model": "other"}, "response.model"),
    ({"status": None}, "response.status"),
    ({"status": "failed"}, "failed"),
    ({"usage": None}, "usage"),
    ({"usage": {}}, "input_tokens"),
    ({"usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 10}}, "inconsistent"),
    ({"output": []}, "response.output"),
    ({"output": [{"type": "reasoning"}]}, "no text"),
    ({"output": [{"type": "message", "status": "incomplete"}]}, "incomplete"),
    ({"output": [{"type": "function_call", "name": "lookup"}]}, "function_call"),
])
def test_reject_wrong_route_or_missing_evidence(change, reason):
    with pytest.raises(ModelResponseError, match=reason):
        validate_decision_response({**receipt(), **change})


async def test_truncated_reply_cannot_be_accepted_but_usage_is_retained(tmp_path):
    raw = {**receipt(), "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    gateway = ModelGatewayClient(
        ModelEndpointConfig("http://127.0.0.1:8765/v1", DECISION_MODEL, api_key_env=None, api_style="responses"),
        log_dir=tmp_path,
    )
    gateway._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=raw)))
    try:
        with pytest.raises(ModelResponseError, match="max_output_tokens"):
            await gateway.chat_completion(role="quality", thread_id="t", request_id="r", messages=[])
    finally:
        await gateway.close()
    log = json.loads((tmp_path / "quality.jsonl").read_text())
    assert log["response_status"] == "incomplete" and log["finish_reason"] == "rejected"
    assert gateway.usage.snapshot()["totals"]["total_tokens"] == 112
