"""Raw Trace, Optional Meta, and Business Config Importer (Program J).

Responsibilities:
- Ingest raw traces (minimum required input: raw-only without historical usage/cache-hit/billing logs).
- Validate original task attribution and deduplicate tasks by original `task_id`.
- Attach optional versioned `meta` (`api`, `deployment`, `pricing`) with `source_ref` and
  `effective_from`/`effective_to`, preserving conflicts instead of silently overwriting.
- Write immutable `/input/{raw_traces.jsonl, dataset_manifest.json, meta.json, gates.json}`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .permissions import Workspace
from .util import digest


class ImportValidationError(ValueError):
    """Raised when raw traces or business config fail structural/attribution checks."""

    def __init__(self, issues: list[dict[str, Any]]):
        self.issues = issues
        super().__init__(f"Import validation failed with {len(issues)} issue(s): {issues[0]['problem']}")


@dataclass
class ImportResult:
    dataset_ref: str
    meta_ref: str | None
    gates_ref: str
    task_count: int
    request_count: int
    gaps: list[str]
    conflicts: list[dict[str, Any]]


def prepare_batch(
    *,
    raw_traces: list[dict[str, Any]],
    business_config: dict[str, Any],
    meta_records: list[dict[str, Any]] | None = None,
    batch_version: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Normalize once for both offline inspection and the full scheduler."""
    issues: list[dict[str, Any]] = []
    if not raw_traces:
        issues.append(
            {
                "location": "raw_traces",
                "problem": "raw_traces is empty; at least one trace record is required",
                "impact": "Cannot build dataset_manifest or task denominator",
            }
        )

    tasks: dict[str, dict[str, Any]] = {}
    normalized_traces: list[dict[str, Any]] = []
    seen_request_ids: dict[str, str] = {}

    for idx, rec in enumerate(raw_traces):
        if not isinstance(rec, dict):
            issues.append(
                {"location": f"raw_traces[{idx}]", "problem": "Record must be an object", "impact": "Corrupt raw"}
            )
            continue
        task_id = rec.get("task_id")
        req_id = rec.get("request_id") or f"req-{idx:05d}"
        if not isinstance(task_id, str) or not task_id.strip():
            issues.append(
                {
                    "location": f"raw_traces[{idx}]",
                    "problem": "Missing required task_id attribution",
                    "impact": "Cannot compute deduplicated original-task denominator",
                }
            )
            continue
        if not isinstance(req_id, str) or not req_id.strip():
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid request_id", impact="Cannot deduplicate"))
            continue
        messages = rec.get("messages", [])
        if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid messages", impact="Cannot reconstruct"))
            continue
        if not isinstance(rec.get("input", []), (str, list)):
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid input", impact="Cannot reconstruct"))
            continue
        if rec.get("assistant_output") is not None and not isinstance(rec["assistant_output"], dict):
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid assistant_output", impact="Cannot count output"))
        if not isinstance(rec.get("slice", "default"), str):
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid slice", impact="Cannot group tasks"))
        if "attempt" in rec and (type(rec["attempt"]) is not int or rec["attempt"] < 1):
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid attempt", impact="Cannot count retries"))
        tools = rec.get("tools") or []
        if not isinstance(tools, list) or not all(isinstance(t, dict) and isinstance(t.get("function", {}), dict)
                                                  for t in tools):
            issues.append(dict(location=f"raw_traces[{idx}]", problem="Invalid tools", impact="Cannot inspect tool use"))
        for name in ("timestamp", "end_timestamp", "duration_ms", "latency_ms"):
            v = rec.get(name)
            if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or (name.endswith("_ms") and v < 0)):
                issues.append(dict(location=f"raw_traces[{idx}]", problem=f"Invalid {name}", impact="Unusable timeline"))
        if not issues and rec.get("timestamp") is not None and rec.get("end_timestamp") is not None:
            if rec["timestamp"] > rec["end_timestamp"]:
                issues.append(dict(location=f"raw_traces[{idx}]", problem="Completion before start", impact="Unusable timeline"))

        # Ignore transport telemetry, never strip content from user messages.
        cleaned = {k: v for k, v in rec.items() if k not in (
            "historical_usage", "actual_cache_hit", "billing_amount", "usage", "cache_hit",
            "cache_read_tokens", "cache_write_tokens", "cached_tokens", "billing_events", "cost",
            "input_tokens", "output_tokens", "total_tokens", "cached_read_tokens", "prompt_tokens",
            "api_key", "authorization", "headers", "usage_metadata", "cache_read_input_tokens",
            "cache_creation_input_tokens", "completion_tokens", "prompt_tokens_details"
        )}
        signature = digest(cleaned)
        if req_id in seen_request_ids:
            if signature != seen_request_ids[req_id]:
                issues.append(dict(location=f"raw_traces[{idx}]", problem="Conflicting duplicate request_id",
                                   impact="Would discard a different request"))
            continue
        seen_request_ids[req_id] = signature
        cleaned["request_id"] = req_id
        cleaned.setdefault("turn", idx)
        protocol = rec.get("protocol")
        if not protocol:
            if rec.get("endpoint") == "/v1/messages":
                protocol = "anthropic_messages"
            elif "input" in rec or rec.get("endpoint") == "/v1/responses":
                protocol = "openai_responses"
            else:
                protocol = "openai_chat_completions"
        cleaned["protocol"] = protocol
        cleaned.setdefault("endpoint", {"openai_responses":"/v1/responses", "anthropic_messages":"/v1/messages"}
                           .get(protocol, "/v1/chat/completions"))
        cleaned.setdefault("messages", [])
        normalized_traces.append(cleaned)

        entry = tasks.setdefault(
            task_id,
            {
                "task_id": task_id,
                "request_ids": [],
                "requirements": rec.get("task_requirements") or {},
                "probes": list(rec.get("probes") or []),
                "worlds": list(rec.get("worlds") or ["world-original"]),
                "slice": rec.get("slice", "default"),
            },
        )
        entry["request_ids"].append(req_id)
        if rec.get("probes"):
            for p in rec["probes"]:
                if p not in entry["probes"]:
                    entry["probes"].append(p)
        if rec.get("task_requirements") and not entry["requirements"]:
            entry["requirements"] = rec["task_requirements"]

    if not isinstance(business_config, dict):
        issues.append(
            {"location": "business_config", "problem": "business_config must be an object", "impact": "Missing gates"}
        )

    if issues:
        raise ImportValidationError(issues)

    meta_payload = prepare_metadata(meta_records, business_config, batch_version)
    dataset_hash = digest(normalized_traces)[:18]
    dataset_ref = f"traces@{batch_version}:{dataset_hash}"

    gates_payload = prepare_gates(meta_payload, business_config, batch_version)
    gaps = gates_payload["gaps"]
    manifest = {
        "dataset_ref": dataset_ref,
        "batch_version": batch_version,
        "task_count": len(tasks),
        "request_count": len(normalized_traces),
        "tasks": [tasks[tid] for tid in sorted(tasks.keys())],
        "gaps": gaps,
    }

    return normalized_traces, manifest, meta_payload, gates_payload


def prepare_gates(meta_payload, business_config, batch_version=1):
    from .objectives import mode

    budget = business_config.get("budget") or {}
    if not isinstance(budget, dict):
        raise ValueError("Expected an object for budget")
    objective = mode(budget)
    if business_config.get("prefix_meter") and objective != "business_cost":
        raise ValueError("A virtual prefix tariff only supports business_cost")
    gaps = list(meta_payload["gaps"])
    deployment_meta = meta_payload["deployment"]
    gates = business_config.get("gates") or {}
    if "max_quality_regression" not in gates:
        gaps.append("gates.max_quality_regression absent; defaulting to 0.0 (zero-regression gate)")
    gates_payload = {
        "gates_ref": business_config.get("gates_ref") or f"gates@{batch_version}",
        "baseline_ref": business_config.get("baseline_ref") or "policy/00@1",
        "budget": dict(budget, objective=objective),
        "gates": {
            "max_quality_regression": float(gates.get("max_quality_regression", 0.0)),
            "max_critical_errors": int(gates.get("max_critical_errors", 0)),
            "min_judgeable_coverage": float(gates.get("min_judgeable_coverage", 1.0)),
            "min_net_savings_ratio": float(gates.get("min_net_savings_ratio", 0.05)),
            "max_p95_latency_ratio": float(gates.get("max_p95_latency_ratio", 1.15)),
            "max_ttft_ratio": float(gates.get("max_ttft_ratio", 1.20)),
            "zero_probe_loss": bool(gates.get("zero_probe_loss", True)),
        },
        "start_state_ref": business_config.get("start_state_ref"),
        "target_ref": business_config.get("target_ref")
        or (next(iter(deployment_meta.keys())) if deployment_meta else "deployment/unknown@0"),
        "gaps": list(gaps),
    }

    return gates_payload


def prepare_metadata(meta_records, business_config, batch_version=1):
    # Process optional meta records while preserving conflicts & recording gaps
    gaps: list[str] = []
    conflicts: list[dict[str, Any]] = []
    api_meta: dict[str, dict[str, Any]] = {}
    deployment_meta: dict[str, dict[str, Any]] = {}
    pricing_meta: dict[str, Any] | None = None

    if meta_records is not None and (not isinstance(meta_records, list) or
                                     not all(isinstance(r, dict) for r in meta_records)):
        raise ValueError("meta must be a JSON array of records")
    for idx, m in enumerate(meta_records or []):
        for key in ("scope", "deployment", "pricing", "api"):
            if key in m and not isinstance(m[key], dict):
                raise ValueError(f"meta[{idx}].{key} must be an object")
        scope = m.get("scope") or {}
        req_ref = scope.get("request_ref")
        dep_ref = scope.get("deployment_ref")
        if scope == {"batch": True}:
            dep_ref = "@batch"
        if (req_ref is not None and not isinstance(req_ref, str)) or (dep_ref is not None and not isinstance(dep_ref, str)):
            raise ValueError(f"Invalid meta scope at record {idx}")
        if not req_ref and not dep_ref:
            gaps.append(f"meta[{idx}] lacks scope.request_ref and scope.deployment_ref; retained unmatched")
            continue
        if "api" in m:
            key = req_ref or dep_ref
            if key in api_meta and api_meta[key] != m["api"]:
                conflicts.append({"group": "api", "key": key, "first": api_meta[key], "other": m["api"]})
            else:
                api_meta[key] = m["api"]
        if "deployment" in m:
            dep = m["deployment"]
            if not isinstance(dep.get("capabilities", {}), dict):
                raise ValueError(f"Invalid capabilities at record {idx}")
            key = dep.get("deployment_ref") or dep_ref or req_ref
            if key in deployment_meta and deployment_meta[key] != dep:
                conflicts.append({"group": "deployment", "key": key, "first": deployment_meta[key], "other": dep})
            else:
                deployment_meta[key] = dep
        if "pricing" in m:
            if pricing_meta is not None and pricing_meta != m["pricing"]:
                conflicts.append({"group": "pricing", "first": pricing_meta, "other": m["pricing"]})
            else:
                pricing_meta = m["pricing"]

    if not deployment_meta:
        gaps.append("deployment.capabilities absent; all upstream capabilities treated as unknown")
    if pricing_meta is None:
        gaps.append("pricing rates absent; cost tool will report proxy units and mark monetary savings unknown")

    rates = (pricing_meta or {}).get("rates", {})
    if any(c["group"] == "pricing" for c in conflicts):
        rates = {}
        pricing_meta = None
        gaps.append("Contradictory rates. Use proxy counts only.")
    if not isinstance(rates, dict) or not isinstance(rates.get("cache_write_by_ttl", {}), dict):
        raise ValueError("pricing.rates and cache_write_by_ttl must be objects")
    for value in [rates[k] for k in ("input", "output", "cached_read", "cache_write", "cache_storage") if k in rates] + list(rates.get("cache_write_by_ttl", {}).values()):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid pricing rate")
    weights = {}
    if rates and rates.get("input", 0) > 0:
        unit = rates["input"]
        writes = rates.get("cache_write_by_ttl") or {}
        weights = {ttl: writes.get(ttl, rates.get("cache_write", unit)) / unit for ttl in ("5m", "1h")}
        div = {"per_1M_tokens":1e6, "per_1k_tokens":1e3}.get(pricing_meta.get("unit", "per_1M_tokens"), 1)
        hours = {"per_1M_token_hours":1e6, "per_1k_token_hours":1e3}.get(
            pricing_meta.get("storage_unit", "per_1M_token_hours"), 1)
        weights.update(read=rates.get("cached_read", .2 * unit) / unit,
                       storage=rates.get("cache_storage", 0) * div / (unit * hours))
    meta_payload = {
        "baseline_actions": business_config.get("baseline_actions") or [{"action_id": "00", "params": {}}],
        "baseline_ref": business_config.get("baseline_ref") or "policy/00@1",
        "offline_weights": weights,
        "meta_ref": f"meta@{batch_version}" if meta_records else None,
        "api": api_meta,
        "deployment": deployment_meta,
        "pricing": pricing_meta,
        "conflicts": conflicts,
        "gaps": gaps,
    }

    return meta_payload


def import_batch(
    workspace: Workspace, *, raw_traces: list[dict[str, Any]], business_config: dict[str, Any],
    meta_records: list[dict[str, Any]] | None = None, batch_version: int = 1,
) -> ImportResult:
    normalized_traces, manifest, meta_payload, gates_payload = prepare_batch(
        raw_traces=raw_traces, business_config=business_config, meta_records=meta_records,
        batch_version=batch_version)
    workspace.write_bytes_system(
        "/input/raw_traces.jsonl",
        ("\n".join(
            __import__("json").dumps(r, ensure_ascii=False, sort_keys=True) for r in normalized_traces
        ) + "\n").encode("utf-8"),
    )
    workspace.write_json_system("/input/dataset_manifest.json", manifest)
    workspace.write_json_system("/input/meta.json", meta_payload)
    workspace.write_json_system("/input/gates.json", gates_payload)

    return ImportResult(
        dataset_ref=manifest["dataset_ref"],
        meta_ref=meta_payload["meta_ref"],
        gates_ref=gates_payload["gates_ref"],
        task_count=manifest["task_count"],
        request_count=len(normalized_traces),
        gaps=manifest["gaps"],
        conflicts=meta_payload["conflicts"],
    )
