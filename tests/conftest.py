"""Shared realistic trace fixtures for TrimCost test suite."""
from __future__ import annotations

import os
from typing import Any

# Keep mock requests independent of the operator's model configuration.
os.environ["TRIMCOST_MODEL"] = "test-decision-model"
os.environ["TRIMCOST_MODEL_VERSION"] = "test-decision-model"


def make_prefix_traces(num_tasks: int = 8, turns_per_task: int = 3) -> list[dict[str, Any]]:
    """Generate realistic multi-turn traces with long shared prefixes, long historical tool responses & probes."""
    system_prompt = " ".join([f"POLICY_RULE_{i:02d}_INVARIANT_CLAUSE" for i in range(45)])
    tools = [
        {"type": "function", "function": {"name": "search_ledger", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "fetch_invoice", "parameters": {"type": "object"}}},
    ]
    rows: list[dict[str, Any]] = []
    ts = 1700000000.0
    for t_idx in range(1, num_tasks + 1):
        tid = f"task-{t_idx:03d}"
        hist_probe = f"PROBE_HIST_{t_idx:03d}_VERIFIED"
        history: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Audit ledger for account {tid} and extract verified facts from tool responses."},
        ]
        for turn in range(turns_per_task):
            if turn > 0:
                long_filler = " ".join([f"filler_item_{k}" for k in range(80)])
                # Unique verifiable fact appears ONLY in Turn 1's historical tool response!
                mid_fact = hist_probe if turn == 1 else f"TURN_{turn}_DETAIL_{t_idx:03d}"
                tool_body = f"HEADER_START {long_filler} {mid_fact} {long_filler} FOOTER_END"
                history.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": f"call_{tid}_{turn}", "type": "function", "function": {"name": "fetch_invoice", "arguments": "{}"}}
                        ],
                    }
                )
                history.append({"role": "tool", "tool_call_id": f"call_{tid}_{turn}", "content": tool_body})
                history.append({"role": "user", "content": f"Continue verification turn {turn} for account {tid}."})

            rows.append(
                {
                    "task_id": tid,
                    "request_id": f"req-{tid}-t{turn}",
                    "turn": turn,
                    "timestamp": ts,
                    "duration_ms": 120.0,
                    "protocol": "openai_chat_completions",
                    "endpoint": "/v1/chat/completions",
                    "model": "model-alias",
                    "isolation_domain": f"dom-{tid}",
                    "tools": tools,
                    "messages": [dict(m) for m in history],
                    "probes": [hist_probe] if turn >= 1 else [],
                    "expected_output_tokens": 32,
                    "slice": "long_context",
                }
            )
            ts += 1.5
    return rows


def make_bill_traces(num_tasks: int = 40) -> list[dict[str, Any]]:
    """Generate 2-world live-bill tasks matching the 20261129 benchmark scenario."""
    rows: list[dict[str, Any]] = []
    for i in range(1, num_tasks + 1):
        tid = f"bill-{i:03d}"
        items = [
            {"name": "compute", "amount": round(10.0 + i * 0.5, 2)},
            {"name": "storage", "amount": round(4.25 + i * 0.25, 2)},
        ]
        rows.append(
            {
                "task_id": tid,
                "request_id": f"req-{tid}-0",
                "turn": 0,
                "timestamp": 1700001000.0 + i,
                "protocol": "openai_chat_completions",
                "endpoint": "/v1/chat/completions",
                "model": "bill-model",
                "isolation_domain": f"tenant-{i}",
                "deterministic_local_rule": True,
                "worlds": ["world-original", "world-updated"],
                "world_state": {"bill": {"bill_id": tid, "currency": "USD", "items": items}},
                "messages": [
                    {"role": "user", "content": f"Summarize current live bill {tid}."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": f"tc-{tid}", "type": "function", "function": {"name": "read_live_bill", "arguments": "{}"}}
                        ],
                    },
                ],
                "slice": "billing",
            }
        )
    return rows


def default_business_config(*, experiment_budget: float = 500.0) -> dict[str, Any]:
    return {
        "gates_ref": "gates/default@1",
        "baseline_ref": "policy/00@1",
        "start_state_ref": "fixture/default@1",
        "target_ref": "deployment/prod@1",
        "budget": {"experiment_budget": experiment_budget},
        "gates": {
            "max_quality_regression": 0.0,
            "max_critical_errors": 0,
            "min_judgeable_coverage": 1.0,
            "min_net_savings_ratio": 0.05,
            "max_p95_latency_ratio": 1.15,
            "max_ttft_ratio": 1.25,
            "zero_probe_loss": True,
        },
    }


def default_meta_records() -> list[dict[str, Any]]:
    return [
        {
            "scope": {"deployment_ref": "deployment/prod@1"},
            "api": {
                "protocol": "openai_chat_completions",
                "endpoint": "/v1/chat/completions",
                "requested_model": "model-alias",
                "source_ref": "api-adapter@1",
            },
            "deployment": {
                "deployment_ref": "deployment/prod@1",
                "capabilities": {
                    "prefix_cache_control": "supported",
                    "client_tool_exec": "supported",
                    "local_short_circuit": "supported",
                    "worker_routing": "unknown",
                },
                "source_ref": "deployment-config@1",
                "effective_from": "2026-11-01T00:00:00Z",
            },
            "pricing": {
                "source_kind": "scenario",
                "source_ref": "pricing/scenario@1",
                "currency": "CNY",
                "unit": "per_1M_tokens",
                "rates": {"input": 1.0, "cached_read": 0.2, "output": 4.0},
            },
        }
    ]
