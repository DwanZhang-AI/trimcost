"""AST implementation signature, anti-hiding runtime coverage checks, and safe incremental reuse.

- `implementation_signature()` computes an AST digest over core execution & evaluation modules so
  code changes automatically invalidate stale runtime proofs (ignoring whitespace/comments).
- `check_runtime_coverage()` inspects EVERY execution attempt for the current context—including
  later failed or unfinished attempts omitted from a report—so an earlier pass can NEVER hide a
  later failure.
- `validate_reuse_from()` enforces safe incremental reuse of unchanged baseline arms or items
  under a verified `sample_id` & signature match.
"""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Any

from .util import digest

CORE_RUNTIME_MODULES: tuple[str, ...] = (
    "actions.py",
    "batch.py",
    "batch_flow.py",
    "cache_economics.py",
    "session_cache.py",
    "optimization.py",
    "environment.py",
    "turn_replay.py",
    "batch_replay.py",
    "prefix.py",
    "projections.py",
    "trace_tools.py",
    "importer.py",
    "cost.py",
    "experiment.py",
    "model_gateway.py",
    "responses_experiment.py",
    "decisions.py",
    "agents.py",
    "orchestrator.py",
    "proxy.py",
    "quality_tools.py",
    "runtime_checks.py",
)


@lru_cache(maxsize=1)
def implementation_signature() -> str:
    root = Path(__file__).parent
    ast_map: dict[str, str] = {}
    for name in CORE_RUNTIME_MODULES:
        p = root / name
        if p.is_file():
            ast_map[name] = ast.dump(ast.parse(p.read_text(encoding="utf-8")), include_attributes=False)
    return "ast-" + digest(ast_map)


def unfinished_execution(run_id: str, inputs: dict[str, Any], finished_ns: int) -> dict[str, Any]:
    """Synthesize a failure record for an interrupted attempt so it blocks hiding behind an old pass."""
    item_ids = list(inputs.get("item_ids", []))
    return {
        "execution_id": run_id,
        "sample_id": inputs.get("sample_id"),
        "status": "unfinished",
        "finished_ns": max(int(inputs.get("started_ns", 0)), int(finished_ns)),
        "result_sources": dict.fromkeys(item_ids, run_id),
        "results": {
            iid: {
                "item_id": iid,
                "status": "error",
                "reason": "Execution was interrupted before final validation completed",
            }
            for iid in item_ids
        },
    }


def matching_runtime(record_inputs: dict[str, Any], context: dict[str, Any]) -> bool:
    rt = record_inputs.get("runtime") or {}
    return (
        rt.get("implementation") == context["implementation"]
        and rt.get("build_id") == context["build_id"]
        and rt.get("experiment_ref") == context["experiment_ref"]
        and rt.get("target_ref") == context["target_ref"]
        and rt.get("independent") is True
    )


def check_runtime_coverage(
    required_checks: set[str],
    item_signatures: dict[str, str],
    context: dict[str, Any],
    all_records: dict[str, tuple[dict[str, Any], dict[str, Any]]],
    referenced_ids: set[str],
) -> dict[str, Any]:
    """Require complete, current, unhidden execution evidence for every required check type.

    `all_records` contains ALL attempts observed by the controller (even if a summary report
    omitted a failed attempt). For each (sample_id, item_id), the LATEST execution by `finished_ns`
    wins: if the latest attempt failed or was unfinished, an earlier success CANNOT cover it.
    """
    samples: dict[str, dict[str, tuple[int, str, dict[str, Any]]]] = {}

    for run_id, (inputs, output) in all_records.items():
        if not matching_runtime(inputs, context):
            continue
        if output.get("execution_id") != run_id or not inputs.get("sample_id"):
            continue
        if inputs.get("sample_id") != output.get("sample_id"):
            continue
        sample_bucket = samples.setdefault(inputs["sample_id"], {})
        for iid in inputs.get("item_ids", []):
            if iid not in item_signatures:
                continue
            if inputs.get("item_signatures", {}).get(iid) != item_signatures[iid]:
                continue
            if output.get("result_sources", {}).get(iid) != run_id:
                continue
            res = output.get("results", {}).get(iid)
            if not isinstance(res, dict):
                continue
            finished = int(output.get("finished_ns", 0))
            if iid not in sample_bucket or finished >= sample_bucket[iid][0]:
                sample_bucket[iid] = (finished, run_id, res)

    for sample_id, latest_by_item in samples.items():
        # Anti-hiding: if ANY tracked item's latest attempt failed/unfinished, this sample is invalid!
        failed_items = [
            iid
            for iid, (_, _, res) in latest_by_item.items()
            if res.get("status") != "completed" or res.get("passed") is False
        ]
        if failed_items:
            continue

        covered: dict[str, str] = {}
        for iid, (_, run_id, _) in latest_by_item.items():
            if run_id in referenced_ids and iid in required_checks:
                covered[iid] = run_id
        if required_checks <= set(covered.keys()):
            return {
                "implementation": context["implementation"],
                "build_id": context["build_id"],
                "experiment_ref": context["experiment_ref"],
                "sample_id": sample_id,
                "covered_items": dict(sorted(covered.items())),
                "executions": sorted(set(covered.values())),
            }

    raise ValueError(
        "Runtime coverage check failed: missing completed, unhidden independent executions "
        f"for required checks {sorted(required_checks)} under build_id={context['build_id']!r}, "
        f"experiment_ref={context['experiment_ref']!r}"
    )


def validate_reuse_from(
    current_manifest: dict[str, Any],
    prior_manifest: dict[str, Any],
    reuse_arms: list[str],
) -> None:
    """Ensure `reuse_from` only reuses an arm whose environment, dataset, start state, and arm spec are identical."""
    for shared_key in ("dataset_ref", "scope_ref", "target_ref", "start_state_ref", "pricing_ref"):
        if current_manifest.get(shared_key) != prior_manifest.get(shared_key):
            raise ValueError(
                f"Cannot reuse execution from {prior_manifest.get('experiment_ref')}: "
                f"{shared_key} changed ({prior_manifest.get(shared_key)!r} != {current_manifest.get(shared_key)!r})"
            )
    if current_manifest.get("implementation_signature") != prior_manifest.get("implementation_signature"):
        raise ValueError("Cannot reuse execution across different runtime implementation_signature")
    if current_manifest.get("cache_control") != prior_manifest.get("cache_control"):
        raise ValueError("Cannot reuse execution when cache_control changed")
    for arm in reuse_arms:
        if arm not in ("baseline", "candidate"):
            raise ValueError(f"Unknown arm in reuse_from: {arm!r}")
        if current_manifest.get(arm) != prior_manifest.get(arm):
            raise ValueError(f"Cannot reuse arm {arm!r}: policy or build_id changed")
