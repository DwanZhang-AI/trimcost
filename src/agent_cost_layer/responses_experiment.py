"""Measured final-turn replay of independent tool traces against Responses model."""

from __future__ import annotations

import time
import uuid
from dataclasses import replace
from typing import Any

import httpx

from .cost import normalize_usage_raw
from .experiment import BuildRuntimeConfig
from .model_gateway import (
    DECISION_MODEL,
    ModelGatewayClient,
    ModelResponseError,
    _token_fields,
    validate_decision_response,
)
from .online import RolloutController
from .proxy import CostApiLayerServer, _extract_response_text
from .runtime_checks import implementation_signature
from .util import percentile


class _ObservedLayer(CostApiLayerServer):
    """Keep only the outbound JSON for the one request in flight, never its headers."""

    wire: dict[str, Any] | None = None

    def _sanitize_upstream_body(self, req_dict: dict[str, Any]) -> dict[str, Any]:
        body = super()._sanitize_upstream_body(req_dict)
        if body.get("model") != DECISION_MODEL:
            raise ModelResponseError("Policy attempted to route away from Responses model")
        self.wire = body
        return body


def _expected_answer(row: dict[str, Any]) -> str | None:
    requirements = row.get("task_requirements") or {}
    expected = requirements.get("expected_answer") or row.get("expected_answer")
    if row.get("expected_answer") and row["expected_answer"] != expected:
        raise ValueError("Conflicting task requirements and expected answer")
    return expected


def _payload(gateway: ModelGatewayClient, row: dict[str, Any]) -> dict[str, Any]:
    # The normalized Chat view is also what the trace tools use. Never copy
    # the trace envelope, labels, task requirements or historical final answer.
    messages = row.get("messages") or []
    if not messages or messages[-1].get("role") not in ("user", "tool"):
        raise ValueError("Responses replay requires the request before its final assistant response")
    if row.get("worlds") and row["worlds"] != ["world-original"]:
        raise ValueError("Responses final-turn replay requires one original world per task")
    if not (_expected_answer(row) or row.get("probes")):
        raise ValueError("Responses replay requires an explicit check for each task")
    endpoint = gateway.endpoint
    opts = {k: v for k, v in endpoint.extra_body.items() if k == "reasoning"}
    payload = gateway._build_responses_payload(
        endpoint=replace(endpoint, extra_body=opts, max_tokens=row.get("max_output_tokens", 512)),
        messages=messages,
        tools=row.get("tools"),
    )
    if row.get("instructions"):
        payload["instructions"] = row["instructions"]
    if payload.get("tools"):
        # The tool has already run. Only generate the final reply in both arms.
        payload["tool_choice"] = "none"
    return payload


def _wire_messages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose the actual transformed inputs in the Chat view used by triage."""
    messages = []
    for item in items:
        if item.get("type") == "function_call":
            fn = {"name": item["name"], "arguments": item["arguments"]}
            call = {"id": item["call_id"], "type": "function", "function": fn}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif item.get("type") == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
        else:
            messages.append(item)
    return messages


async def _run_one(
    gateway: ModelGatewayClient,
    client: httpx.AsyncClient,
    layer: _ObservedLayer,
    exp_ref: str,
    arm: str,
    build_id: str,
    row: dict[str, Any],
    payload: dict[str, Any],
    response_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    tid = row["task_id"]
    pair_id = f"{tid}/world-original"
    req_id = row["request_id"]
    headers = {
        "X-Request-Id": req_id,
        "X-Isolation-Domain": str(row.get("isolation_domain") or tid),
        "X-Tenant-Id": str(row.get("tenant_id") or tid),
    }
    layer.wire = None
    start = time.monotonic()
    role = f"target_{arm}"
    if gateway.budget:
        reservation = gateway.budget.reserve_call(role, payload)
    resp = await client.post(layer.base_url + "/v1/responses", json=payload, headers=headers)
    elapsed = round((time.monotonic() - start) * 1000, 3)
    if resp.status_code != 200:
        raise ModelResponseError(f"Responses replay {arm} {req_id} HTTP {resp.status_code}")
    if (
        resp.headers.get("X-Cost-Layer-Build") != build_id
        or layer.wire is None
        or not layer.request_metrics[-1]["upstream_called"]
    ):
        raise ModelResponseError("Missing Responses upstream call or mismatched proxy build")
    raw = resp.json()
    if not isinstance(raw, dict):
        raise ModelResponseError("Expected a Responses API result")
    usage = _token_fields(raw.get("usage"))
    link = {
        "experiment_ref": exp_ref,
        "task_id": tid,
        "pair_id": pair_id,
        "arm": arm,
        "build_id": build_id,
        "request_id": req_id,
        "response_id": raw.get("id"),
        "model": raw.get("model"),
        "requested_model": DECISION_MODEL,
    }
    if gateway.budget:
        gateway.budget.settle_call(role, reservation, usage)
    gateway.usage.record(role, usage)
    finish = "rejected"
    try:
        validate_decision_response(raw)
        output = _extract_response_text(raw)
        if not output or not output.strip() or any(i.get("type") == "function_call" for i in raw["output"]):
            raise ModelResponseError("Responses replay did not return a final text answer")
        if raw["id"] in response_ids:
            raise ModelResponseError("Duplicate upstream response id in paired experiment")
        response_ids.add(raw["id"])
        assert usage is not None  # validated by validate_decision_response
        norm = normalize_usage_raw(usage)
        if norm["cached_read_tokens"] + norm["cache_write_tokens"] > usage["input_tokens"]:
            raise ModelResponseError("Responses cache token counts exceed input_tokens")
        finish = "stop"
    finally:
        if gateway.logs:
            gateway.logs.submit(
                role,
                {
                    **link,
                    "at": time.time(),
                    "role": role,
                    "elapsed_ms": elapsed,
                    "model": DECISION_MODEL,
                    "returned_model": raw.get("model"),
                    "response_status": raw.get("status"),
                    "usage": usage,
                    "finish_reason": finish,
                },
            )
    event = {
        **link,
        **norm,
        "event_id": f"{exp_ref}:{raw['id']}",
        "attempt_id": "try-1",
        "cache_hit": norm["cached_read_tokens"] > 0,
    }
    wire = layer.wire
    sent = {
        "request_id": req_id,
        "applied_actions": layer.request_metrics[-1]["applied_actions"],
        "cache_key": wire.get("prompt_cache_key"),
        "messages": _wire_messages(wire["input"]),
        "local_short_circuit": False,
        "live_http": True,
        "body": wire,
    }
    pair = {
        **link,
        "sample_id": f"smpl-{tid}",
        "world": "world-original",
        "attempts": 1,
        "output": output,
        "sent_requests": [sent],
        "usage": usage,
        "expected_answer": _expected_answer(row),
        "expected_probes": row.get("probes") or [],
        "expected_bill_total": None,
        "expected_cny_formatted": None,
        "latency_ms": {"ttft": None, "e2e": elapsed, "proxy_overhead": None, "upstream_and_strategy": None},
        "live_http_executed": True,
    }
    return pair, event


async def execute_responses_experiment(
    *,
    gateway: ModelGatewayClient,
    experiment_manifest: dict[str, Any],
    raw_traces: list[dict[str, Any]],
    baseline_build: BuildRuntimeConfig,
    candidate_build: BuildRuntimeConfig,
    **ignored: Any,
) -> dict[str, Any]:
    """Run both arms afresh, one Responses request per independent task per arm."""
    endpoint = gateway.endpoint
    if endpoint.model != DECISION_MODEL or endpoint.api_style != "responses":
        raise ValueError("Responses experiments require the configured Responses endpoint")
    if not raw_traces or any(not r.get("task_id") or not r.get("request_id") for r in raw_traces):
        raise ValueError("Responses replay requires task_id and request_id for every request")
    if any(len({r[key] for r in raw_traces}) != len(raw_traces) for key in ("task_id", "request_id")):
        raise ValueError("Responses replay expects one independent final request per task")
    requests = [(row, _payload(gateway, row)) for row in raw_traces]
    exp_ref = experiment_manifest["experiment_ref"]
    execution_id = "exec-" + uuid.uuid4().hex
    pairs, events = [], []
    response_ids: set[str] = set()
    latency: dict[str, Any] = {"experiment_ref": exp_ref, "p95_ttft_ratio": None}

    for arm, build in (("baseline", baseline_build), ("candidate", candidate_build)):
        policy = build.to_active_layer_policy()
        layer = _ObservedLayer(
            endpoint.base_url,
            upstream_api_key=endpoint.resolve_api_key(),
            strip_internal_fields=True,  # Also required for a local authenticated relay.
            timeout_seconds=endpoint.timeout_seconds,
            rollout=RolloutController(baseline_build_id=build.build_id),
            policies={build.build_id: policy},
        )
        durations = []
        try:
            await layer.start()
            async with httpx.AsyncClient(timeout=endpoint.timeout_seconds + 5, trust_env=False) as client:
                for row, payload in requests:
                    pair, event = await _run_one(
                        gateway,
                        client,
                        layer,
                        exp_ref,
                        arm,
                        build.build_id,
                        row,
                        payload,
                        response_ids,
                    )
                    pairs.append(pair)
                    events.append(event)
                    durations.append(pair["latency_ms"]["e2e"])
        finally:
            await layer.stop()
        # The synchronous JSON response only provides end-to-end wall time.
        latency[arm] = {
            "count": len(durations),
            "p50_e2e_ms": percentile(durations, 50),
            "p95_e2e_ms": percentile(durations, 95),
            "p95_ttft_ms": None,
            "p95_proxy_overhead_ms": None,
            "p95_upstream_and_strategy_ms": None,
        }
    base_ms = latency["baseline"]["p95_e2e_ms"]
    latency["p95_e2e_ratio"] = round(latency["candidate"]["p95_e2e_ms"] / base_ms, 4) if base_ms else None
    return {
        "experiment_ref": exp_ref,
        "execution_mode": experiment_manifest.get("execution_mode", "responses_replay"),
        "execution_id": execution_id,
        "finished_ns": time.time_ns(),
        "implementation_signature": implementation_signature(),
        "baseline_reused": False,
        "pairs": pairs,
        "billing_events": events,
        "latency": latency,
    }


def validate_receipts(events, outcomes, pairs):
    """The debug runner has one network request per task and arm."""

    def key(row):
        return (row["experiment_ref"], row["task_id"], row["pair_id"], row["arm"])

    by_pair = {key(p): p["response_id"] for p in pairs}
    billed = {key(e): e["response_id"] for e in events}
    if (
        not pairs
        or len(events) != len(outcomes)
        or len(outcomes) != len(pairs)
        or len(by_pair) != len(pairs)
        or len(set(by_pair.values())) != len(pairs)
        or by_pair != billed
        or {key(o) for o in outcomes} != set(by_pair)
    ):
        raise ModelResponseError("Missing, duplicate, or unpaired Responses metering receipt")
