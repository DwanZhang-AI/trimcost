"""Run the full star scheduler in a non-deployable Responses-only lookup sandbox."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.responses_audit import ResponsesAuditGateway
from agent_cost_layer.importer import import_batch
from agent_cost_layer.limits import RunLimits
from agent_cost_layer.model_gateway import DECISION_MODEL, ModelEndpointConfig
from agent_cost_layer.orchestrator import CostLayerOrchestrator


def batch():
    traces = []
    for n, ref in enumerate(("AQ-2947-NR", "RT-8513-JP"), 1):
        q = f"Look up record {n}. Return only its reference_code verbatim, no other text."
        facts = {
            "reference_code": ref,
            "record_id": n,
            "display_copy": " ".join(f"Render row {n}/{k}." for k in range(168)),
            "html_preview": "".join(f"<p>Card {n} column {k}</p>" for k in range(106)),
        }
        call = {
            "id": f"call_ref{n}",
            "type": "function",
            "function": {"name": "read_lookup", "arguments": json.dumps({"record": n})},
        }
        tool = {
            "type": "function",
            "function": {
                "name": "read_lookup",
                "description": "Read a record.",
                "parameters": {
                    "type": "object",
                    "properties": {"record": {"type": "integer"}},
                    "required": ["record"],
                },
            },
        }
        traces.append(
            {
                "task_id": f"lookup-{n}",
                "request_id": f"request-{n}",
                "protocol": "openai_responses",
                "endpoint": "/v1/responses",
                "model": DECISION_MODEL,
                "isolation_domain": f"test-{n}",
                "task_requirements": {"type": "exact_lookup", "user": q, "expected_answer": ref},
                "expected_answer": ref,
                "probes": [ref],
                "max_output_tokens": 256,
                "tools": [tool],
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(facts)},
                ],
            }
        )
    gates = {
        "gates_ref": "exact-lookup@1",
        "target_ref": DECISION_MODEL,
        "baseline_ref": "policy/00@1",
        "start_state_ref": "synthetic/read_lookup@1",
        "budget": {"experiment_budget": 2},
        "gates": {
            "max_quality_regression": 0,
            "max_critical_errors": 0,
            "min_judgeable_coverage": 1,
            "min_net_savings_ratio": 0.05,
            "max_p95_latency_ratio": 1.15,
            "zero_probe_loss": True,
        },
    }
    meta = [
        {
            "scope": {"deployment_ref": DECISION_MODEL},
            "api": {
                "protocol": "openai_responses",
                "requested_model": DECISION_MODEL,
                "endpoint": "/v1/responses",
            },
            "deployment": {
                "deployment_ref": DECISION_MODEL,
                "capabilities": {"layer_field_projection": "supported"},
            },
            "pricing": {
                "source_kind": "scenario",
                "source_ref": "weighted-tokens@1",
                "currency": "equivalent_input_tokens",
                "unit": "per_token",
                "rates": {"input": 1, "cached_read": 0.2, "cache_write": 1.25, "output": 4},
            },
        }
    ]
    return traces, gates, meta


async def run(run_dir: Path):
    config = ModelEndpointConfig(
        os.environ["TRIMCOST_BASE_URL"],
        DECISION_MODEL,
        api_style="responses",
        api_key_env="TRIMCOST_API_KEY",
        max_tokens=600,
        extra_body={"reasoning": {"effort": "low"}, "store": False},
    )
    if not config.resolve_api_key():
        raise SystemExit("TRIMCOST_API_KEY is required")
    run_dir.mkdir(parents=True, exist_ok=False)
    gateway = ResponsesAuditGateway(config, log_dir=run_dir / "model_logs", max_retries=0)
    try:
        orch = CostLayerOrchestrator(
            run_dir,
            handlers=build_default_handlers(),
            execution_mode="responses_replay",
            decision_gateway=gateway,
            limits=RunLimits(max_model_calls=28, max_experiment_spend=2, work_timeout_seconds=1200),
        )
        gateway.orchestrator = orch
        rows, config, meta = batch()
        import_batch(orch.workspace, raw_traces=rows, business_config=config, meta_records=meta)
        result = await orch.run()
        result["usage"] = gateway.usage.snapshot()
        (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(result["outcome"], result.get("error", ""), result["usage"]["totals"], flush=True)
        return result
    finally:
        await gateway.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    out = asyncio.run(run(parser.parse_args().run_dir))
    if out["outcome"] != "debug_verified":
        raise SystemExit(1)
