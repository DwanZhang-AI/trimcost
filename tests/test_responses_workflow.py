"""Regression checks for the live debug entry point. No provider traffic."""

import json
import sys
from pathlib import Path

import pytest

from agent_cost_layer.model_gateway import DECISION_MODEL, DECISION_MODEL_VERSION, ModelGatewayClient
from agent_cost_layer.quality_tools import _judge_single_output, define_rubric
from agent_cost_layer.decisions import check_fallback
from agent_cost_layer.proxy import ActiveLayerPolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from debug_responses import run
from resume_decision_review import resume


def test_exact_task_has_no_unrelated_billing_requirements():
    manifest = {
        "dataset_ref": "batch",
        "tasks": [{"task_id": "A", "requirements": {"type": "exact_lookup", "expected_answer": "QR-147"}}],
    }
    rubric = define_rubric(
        dataset_manifest=manifest, gates_config={"gates_ref": "g", "gates": {"zero_probe_loss": True}}
    )
    assert {r["rule_id"] for r in rubric["rules"]} == {"R-EXACT", "R-PROBES"}
    for value, outcome in (
        ("QR-147", "success"),
        (" QR-147", "fail"),
        ("QR-147\n", "fail"),
        ("Something QR-147", "fail"),
        (None, "unknown"),
    ):
        assert _judge_single_output({"task_id": "A", "output": value}, rubric)[0] == outcome


def test_decision_fallback():
    pol = ActiveLayerPolicy(
        build_id="test",
        policy_ref="p",
        ordered_actions=[{"action_id": "13"}],
        trigger={"match": {"model": DECISION_MODEL, "protocol": "openai_responses", "has_tools": True}},
    )
    assert all(c["passed"] for c in check_fallback(pol))


async def test_review_block_is_not_an_infrastructure_error(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIMCOST_BASE_URL", "http://127.0.0.1:8765/v1")
    monkeypatch.setenv("TRIMCOST_API_KEY", "local-test-only")

    async def respond(self, *, role, **kwargs):
        choice = "block" if role == "quality_review" else "proceed"
        raw = {
            "id": "resp_" + role,
            "model": DECISION_MODEL_VERSION,
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        msg = json.dumps({"decision": choice, "reason": "review fixture"})
        return {"_raw_responses": raw, "choices": [{"message": {"content": msg}}]}

    monkeypatch.setattr(ModelGatewayClient, "chat_completion", respond)
    result = await run(tmp_path / "debug")
    assert result["outcome"] == "review_blocked"
    assert "quality_review" in result["result"]["reason"]
    assert not result.get("release_bundle")
    assert not (tmp_path / "debug" / "workspace" / "experiments" / "current" / "pairs.jsonl").exists()


@pytest.mark.parametrize("slow,recheck", [(True, False), (False, False), (False, True)])
async def test_decision_uses_real_adapter_and_vetoes_slow_runs(monkeypatch, tmp_path, slow, recheck):
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    import asyncio
    import uuid

    rejected = False

    async def respond(request):
        nonlocal rejected
        body = await request.json()
        assert body["model"] == DECISION_MODEL
        if body["input"][-1].get("type") == "function_call_output":
            tool = json.loads(body["input"][-1]["output"])
            is_base = "display_copy" in tool
            assert "reference_code" in tool and "expected_answer" not in body
            await asyncio.sleep(0.12 if is_base != slow else 0.01)
            reply = tool["reference_code"]
            n = 2459 if is_base else 103
        else:
            instructions = body["input"][0]["content"]
            choice = "proceed"
            if recheck and not rejected and "Stage: rollback_review." in instructions:
                rejected = True
                choice = "block"
            if "Stage: select." in instructions:
                choice = "drop_both"
            if "Stage: verdict." in instructions:
                choice = "keep_baseline" if slow else "preview"
            reply = json.dumps({"decision": choice, "reason": "fixture"})
            n = 15
        return web.json_response(
            {
                "model": DECISION_MODEL_VERSION,
                "status": "completed",
                "id": "resp_" + uuid.uuid4().hex,
                "usage": {"input_tokens": n, "output_tokens": 10, "total_tokens": n + 10},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": reply}]}],
            }
        )

    app = web.Application()
    app.router.add_post("/v1/responses", respond)
    async with TestServer(app) as server:
        monkeypatch.setenv("TRIMCOST_API_KEY", "fake-local")
        monkeypatch.setenv("TRIMCOST_BASE_URL", str(server.make_url("/v1")))
        result = await run(tmp_path / "workflow")
        if recheck:
            assert result["outcome"] == "review_blocked"
            final = await resume(tmp_path / "workflow", tmp_path / "continued")
            assert final["outcome"] == "debug_verified", final
            assert final["usage"]["totals"]["calls"] == 4
            assert final["budgets"]["model_calls_used"] == result["usage"]["totals"]["calls"] + 4
            assert not final.get("release_bundle")
            for filename in ("pairs.jsonl", "billing_events.jsonl", "latency.json", "cost_report.json"):
                assert (tmp_path / "workflow/workspace/experiments/current" / filename).read_bytes() == (
                    tmp_path / "continued/workspace/experiments/current" / filename
                ).read_bytes()
            return
    assert result["outcome"] == ("keep_baseline_exhausted" if slow else "debug_verified"), result
    assert not result.get("release_bundle")
    assert len(result["usage"]["by_role"]) == (15 if slow else 16)
    assert result["usage"]["by_role"]["optimizer"]["calls"] == 1
    assert result["budgets"]["model_calls_used"] == result["usage"]["totals"]["calls"]
    assert result["usage"]["by_role"]["decision_review"]["calls"] == 1
    assert not list((tmp_path / "workflow" / "workspace" / "releases").iterdir())


def test_missing_receipt_blocks_comparison():
    from agent_cost_layer.responses_experiment import validate_receipts
    from agent_cost_layer.model_gateway import ModelResponseError

    pairs = [
        {"experiment_ref": "E", "task_id": "A", "pair_id": "P", "arm": arm, "response_id": arm}
        for arm in ["baseline", "candidate"]
    ]
    with pytest.raises(ModelResponseError):
        validate_receipts(pairs[:1], pairs, pairs)
    validate_receipts(pairs, pairs, pairs)
