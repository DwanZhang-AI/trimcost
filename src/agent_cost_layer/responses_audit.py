"""Sandbox rollback exercise and evidence supplied to the two final reviewers."""

from __future__ import annotations

import json
import httpx

from .builder_artifacts import verify_build_artifact
from .model_gateway import ModelGatewayClient, ModelResponseError, validate_decision_response
from .online import GuardrailThresholds, OnlineGuardrailMonitor, RolloutController
from .proxy import ActiveLayerPolicy, _extract_response_text
from .responses_experiment import _ObservedLayer
from .util import read_jsonl


async def probe_rollback(orch, gateway):
    ws = orch.workspace
    manifest = ws.read_json("/agents/builder/work/build_manifest.json")
    candidate = ActiveLayerPolicy.from_runtime_dict(verify_build_artifact(ws, manifest))
    rb = ws.read_json("/agents/builder/work/rollback_config.json")
    guard = ws.read_json("/agents/builder/work/guardrails.json")
    experiment = ws.read_json("/experiments/current/experiment_manifest.json")
    if rb["previous_build_id"] != "base-passthrough" or rb["fallback_policy"] != "policy/00@1":
        raise ValueError("Rollback plan does not use passthrough")
    if candidate.build_id != experiment["candidate"]["build_id"]:
        raise ValueError("Rollback plan build mismatch")
    baseline = next(
        p for p in read_jsonl(ws.resolve("/experiments/current/pairs.jsonl")) if p["arm"] == "baseline"
    )
    if (
        baseline["build_id"] != rb["previous_build_id"]
        or baseline["experiment_ref"] != experiment["experiment_ref"]
    ):
        raise ValueError("Rollback probe does not match the tested baseline")
    body = baseline["sent_requests"][0]["body"]
    cfg = gateway.endpoint
    if body.get("model") != cfg.model:
        raise ValueError("Rollback model mismatch")
    controller = RolloutController(baseline_build_id=rb["previous_build_id"])
    monitor = OnlineGuardrailMonitor(GuardrailThresholds(**guard))
    layer = _ObservedLayer(
        cfg.base_url,
        upstream_api_key=cfg.resolve_api_key(),
        strip_internal_fields=True,
        rollout=controller,
        monitor=monitor,
        policies={candidate.build_id: candidate},
    )
    controller.set_stage("full", candidate_build_id=candidate.build_id)
    route = controller.route(request_key="debug")
    if route["serve_build_id"] != candidate.build_id:
        raise ValueError("Local candidate not active")
    # Inject deterministic telemetry into a new in-process controller, never a deployed endpoint.
    for _ in range(monitor.thresholds.min_samples):
        layer._record_telemetry(
            arm="candidate",
            build_id=candidate.build_id,
            latency_ms=1.0,
            error=True,
            stream_abort=False,
            unit_cost=1.0,
            trace_sample={"case": "injected-local-errors"},
        )
    after = controller.route(request_key="debug")
    if controller.stage != "rolled_back" or after["serve_build_id"] != rb["previous_build_id"]:
        raise ValueError("Guard did not restore passthrough")
    await layer.start()
    try:
        async with httpx.AsyncClient(timeout=cfg.timeout_seconds, trust_env=False) as client:
            reservation = orch.budgets.reserve_call("rollback_probe", body)
            response = await client.post(layer.base_url + "/v1/responses", json=body)
            response.raise_for_status()
            raw = response.json()
            orch.budgets.settle_call("rollback_probe", reservation, raw.get("usage"))
            validate_decision_response(raw)
            gateway.usage.record("rollback_probe", raw["usage"])
            if gateway.logs:
                gateway.logs.submit(
                    "rollback_probe",
                    {
                        "role": "rollback_probe",
                        "response_id": raw["id"],
                        "returned_model": raw["model"],
                        "response_status": raw["status"],
                        "usage": raw["usage"],
                    },
                )
            actual = _extract_response_text(raw)
            evidence = {
                "scope": "sandbox, local guard receives synthetic error telemetry, then one real Responses request",
                "before": route,
                "injected_errors": monitor.thresholds.min_samples,
                "breach": controller.rollback_history[-1],
                "after": after,
                "policy": layer.policies[after["serve_build_id"]].policy_ref,
                "actions": layer.request_metrics[-1]["applied_actions"],
                "served_build": response.headers.get("X-Cost-Layer-Build"),
                "original_body_preserved": layer.wire == body,
                "response_id": raw["id"],
                "model": raw["model"],
                "task_id": baseline["task_id"],
                "expected": baseline["expected_answer"],
                "output": actual,
            }
            ws.write_json_system("/runtime/rollback_probe.json", evidence)
            if (
                actual != baseline["expected_answer"]
                or layer.wire != body
                or evidence["served_build"] != rb["previous_build_id"]
                or evidence["policy"] != rb["fallback_policy"]
                or evidence["actions"] != ["00"]
            ):
                raise ModelResponseError("Rollback probe failed to preserve request, policy, or exact answer")
            return evidence
    finally:
        await layer.stop()


class ResponsesAuditGateway(ModelGatewayClient):
    """Attach the control-plane proof before the reviewer sees the evidence."""

    orchestrator = None

    async def chat_completion(self, *, role, messages, **kwargs):
        if role in ("builder_review", "decision_review"):
            packet = json.loads(messages[1]["content"])
            evidence = packet["evidence"]
            if role == "builder_review" and "guard" in evidence:
                evidence["measured_rollback"] = await probe_rollback(self.orchestrator, self)
            if role == "decision_review":
                ws = self.orchestrator.workspace
                proof = "/runtime/rollback_probe.json"
                if ws.is_file(proof):
                    evidence["measured_rollback"] = ws.read_json(proof)
                    evidence["builder_review"] = ws.read_json(
                        "/agents/builder_review/work/release_check_review.json"
                    )
                evidence["sandbox_protocols"] = ws.read_json(
                    "/agents/builder_review/work/test_build_review.json"
                )
                evidence["manifest"] = ws.read_json("/experiments/current/experiment_manifest.json")
            messages[1]["content"] = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        return await super().chat_completion(role=role, messages=messages, **kwargs)
