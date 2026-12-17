"""A local recording Responses server checks the paired runner over the real proxy."""

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from agent_cost_layer.cost import account_experiment_costs
from agent_cost_layer.experiment import BuildRuntimeConfig
from agent_cost_layer.model_gateway import (
    DECISION_MODEL,
    DECISION_MODEL_VERSION,
    ModelEndpointConfig,
    ModelGatewayClient,
    ModelResponseError,
)
from agent_cost_layer.responses_experiment import execute_responses_experiment


def trace(n):
    code = f"ref-{n}"
    return {
        "request_id": f"req-{n}",
        "task_id": f"task-{n}",
        "protocol": "openai_responses",
        "expected_answer": code,
        "probes": [code],
        "task_requirements": {"note": "hidden label"},
        "tools": [{"type": "function", "function": {"name": "read_lookup"}}],
        "messages": [
            {"role": "user", "content": "Return only the reference_code from read_lookup."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "id": "call_1", "function": {"name": "read_lookup", "arguments": "{}"}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps({"reference_code": code, "display_copy": "redundant " * 100}),
            },
        ],
    }


@pytest.fixture
async def relay(tmp_path):
    requests, override = [], {}

    async def respond(request):
        assert request.headers["Authorization"] == "Bearer dummy"
        payload = await request.json()
        requests.append(payload)
        data = json.loads(payload["input"][-1]["output"])
        n = 220 if "display_copy" in data else 80
        return web.json_response(
            {
                "model": DECISION_MODEL_VERSION,
                "id": f"response-{len(requests)}",
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": data["reference_code"]}]}
                ],
                "usage": {
                    "input_tokens": n,
                    "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 8},
                    "output_tokens": 6,
                    "output_tokens_details": {"reasoning_tokens": 2},
                    "total_tokens": n + 6,
                    "metadata": "do not log",
                },
                **override,
            }
        )

    app = web.Application()
    app.router.add_post("/v1/responses", respond)
    async with TestServer(app) as server:
        gateway = ModelGatewayClient(
            ModelEndpointConfig(
                str(server.make_url("/v1")), DECISION_MODEL, api_key_override="dummy", api_style="responses"
            ),
            log_dir=tmp_path,
        )
        try:
            yield gateway, requests, override
        finally:
            await gateway.close()


async def run(gateway, rows):
    return await execute_responses_experiment(
        gateway=gateway,
        experiment_manifest={"experiment_ref": "exp/test", "execution_mode": "responses_replay"},
        raw_traces=rows,
        baseline_build=BuildRuntimeConfig("baseline", [{"action_id": "00"}]),
        candidate_build=BuildRuntimeConfig(
            "candidate", [{"action_id": "13", "params": {"drop_fields": ["display_copy"]}}]
        ),
    )


async def test_measured_responses_pairs(relay, tmp_path):
    gateway, requests, _ = relay
    rows = [trace(1), trace(2)]
    rows[1]["task_requirements"]["expected_answer"] = rows[1].pop("expected_answer")
    result = await run(gateway, rows)
    pairs, events = result["pairs"], result["billing_events"]
    assert len(pairs) == len(requests) == len(events) == 4
    assert [p["output"] for p in pairs] == ["ref-1", "ref-2"] * 2
    assert len({e["response_id"] for e in events}) == 4
    assert [e["uncached_input_tokens"] for e in events] == [202, 202, 62, 62]
    for i, (payload, pair, event) in enumerate(zip(requests, pairs, events)):
        assert payload["model"] == DECISION_MODEL
        assert set(payload) == {"model", "input", "tools", "tool_choice", "max_output_tokens"}
        assert "hidden label" not in json.dumps(payload)
        assert payload["tools"][0]["name"] == "read_lookup" and payload["tool_choice"] == "none"
        assert payload["input"][-1]["type"] == "function_call_output"
        assert ("display_copy" in payload["input"][-1]["output"]) == (i < 2)
        assert pair["sent_requests"][0]["body"] == payload
        assert pair["sent_requests"][0]["applied_actions"] == (["00"] if i < 2 else ["13"])
        assert pair["response_id"] == event["response_id"]
        assert pair["expected_answer"] == pair["output"]
        assert pair["latency_ms"]["ttft"] is None and pair["latency_ms"]["e2e"] > 0
        assert event["cached_read_tokens"] == 10 and event["cache_write_tokens"] == 8
        assert event["output_tokens"] == 6 and event["reasoning_tokens"] == 2
        assert "sim_cost" not in event
    assert result["latency"]["p95_ttft_ratio"] is None
    assert result["latency"]["p95_e2e_ratio"] > 0
    outcomes = [dict(event, outcome="success") for event in events]
    costs = account_experiment_costs(
        experiment_ref="exp/test", billing_events=events, outcomes=outcomes, pricing=None
    )
    assert costs["delta_J"] is None and costs["delta_proxy_J"] == 140
    assert gateway.usage.snapshot()["totals"]["calls"] == 4
    await gateway.logs.flush()
    for arm in ("baseline", "candidate"):
        log = (tmp_path / f"target_{arm}.jsonl").read_text()
        assert len(log.splitlines()) == 2
        assert "dummy" not in log and "do not log" not in log


@pytest.mark.parametrize(
    "override, match",
    [
        ({"model": "wrong"}, "response.model"),
        ({"id": None}, "response.id"),
        ({"usage": None}, "usage"),
        ({"status": "incomplete"}, "incomplete"),
        ({"id": "reused"}, "Duplicate upstream"),
    ],
)
async def test_missing_or_untrusted_receipt_blocks_results(relay, override, match):
    gateway, requests, change = relay
    change.update(override)
    with pytest.raises(ModelResponseError, match=match):
        await run(gateway, [trace(1)])
    assert len(requests) == (2 if match.startswith("Duplicate") else 1)


async def test_no_label_or_historical_final_answer_sent(relay):
    gateway, requests, _ = relay
    row = trace(2)
    row["messages"].append({"role": "assistant", "content": row["expected_answer"]})
    with pytest.raises(ValueError, match="final assistant"):
        await run(gateway, [trace(1), row])
    assert not requests
