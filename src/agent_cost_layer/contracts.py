"""v2 Contracts, REQUIRED/DEPENDENCIES/PREREQUISITES, production manifests, JSON schemas & tool registry.

- `production_manifest()` filters out `records/` & `tmp/` so internal notes never invalidate approvals.
- `DEPENDENCIES` drives automatic content-fingerprint invalidation across the whole graph.
- `PREREQUISITES` enforces hard launch gates (e.g., `builder_test` & `quality_rubric` before `paired_experiment`).
- `ISOLATED_INPUTS` enforces strict whitelisted input staging for Tier-2 black-box reviewers.
"""
from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Any, Iterable

from jsonschema import Draft202012Validator

from .permissions import INTERNAL_WORK_DIRS, Workspace, normalize_virtual_path
from .state import HUB, ISOLATED_CAPABLE_REVIEWERS, PRODUCERS, REVIEWERS
from .util import digest

# Formal deliverable filenames required per stage/role under `/agents/<role>/work/` or stage root.
REQUIRED: dict[str, list[str]] = {
    "import": ["dataset_manifest.json", "meta.json", "gates.json"],
    "trace_analyst": ["opportunities.json"],
    "optimizer": ["candidate.json", "replay_comparison.json"],
    "builder_test": ["build_manifest.json", "compatibility_report.json"],
    "quality_rubric": ["rubric.json"],
    "paired_experiment": [
        "experiment_manifest.json",
        "pairs.jsonl",
        "billing_events.jsonl",
        "latency.json",
    ],
    "quality_eval": ["quality_report.json", "outcomes.jsonl"],
    "cost_eval": ["cost_report.json"],
    "builder_release": ["release_config.json", "rollback_config.json", "guardrails.json"],
}

# Formal production roots per logical stage for fingerprinting.
STAGE_ROOTS: dict[str, tuple[str, set[str] | None]] = {
    "import": ("/input", {"dataset_manifest.json", "meta.json", "gates.json", "raw_traces.jsonl", "projected_tasks.jsonl"}),
    "trace_analyst": ("/agents/trace_analyst/work", {"opportunities.json"}),
    "optimizer": ("/agents/optimizer/work", {"candidate.json", "replay_comparison.json"}),
    "builder_test": (
        "/agents/builder/work",
        {"build_manifest.json", "compatibility_report.json", "layer_impl.json", "builds"},
    ),
    "builder_release": (
        "/agents/builder/work",
        {
            "build_manifest.json",
            "compatibility_report.json",
            "layer_impl.json",
            "builds",
            "release_config.json",
            "rollback_config.json",
            "guardrails.json",
        },
    ),
    "quality_rubric": ("/agents/quality/work", {"rubric.json"}),
    "quality_eval": ("/agents/quality/work", {"rubric.json", "quality_report.json", "outcomes.jsonl"}),
    "paired_experiment": (
        "/experiments/current",
        {"experiment_manifest.json", "pairs.jsonl", "billing_events.jsonl", "latency.json"},
    ),
    "cost_eval": ("/experiments/current", {"cost_report.json"}),
}

# Dependency DAG used to compute content-fingerprint snapshots (`current_inputs`).
# Any change in an upstream stage's formal files automatically invalidates downstream approvals!
DEPENDENCIES: dict[str, list[str]] = {
    "import": [],
    "trace_analyst": ["import"],
    "optimizer": ["import", "trace_analyst"],
    "builder_test": ["import", "optimizer"],
    "quality_rubric": ["import"],  # Strictly isolated from experiment outputs!
    "paired_experiment": ["import", "optimizer", "builder_test", "quality_rubric"],
    "quality_eval": ["quality_rubric", "paired_experiment"],
    "cost_eval": ["import", "paired_experiment", "quality_eval"],
    "builder_release": ["optimizer", "builder_test", "paired_experiment", "quality_eval", "cost_eval"],
    "decision_hub": [
        "import",
        "trace_analyst",
        "optimizer",
        "builder_test",
        "quality_rubric",
        "paired_experiment",
        "quality_eval",
        "cost_eval",
        "builder_release",
    ],
}

# Hard prerequisite gates checked before dispatching downstream stages or freezing experiments.
PREREQUISITES: dict[str, list[str]] = {
    "optimizer": ["trace_analyst"],
    "builder_test": ["optimizer"],
    "paired_experiment": ["builder_test", "quality_rubric"],
    "quality_eval": ["quality_rubric", "paired_experiment"],
    "cost_eval": ["paired_experiment", "quality_eval"],
    "builder_release": ["builder_test", "quality_eval", "cost_eval"],
}

# Mapping from two-stage review owner + stage to canonical report filenames.
TWO_STAGE_REPORTS: dict[tuple[str, str], str] = {
    ("quality", "rubric_freeze"): "/agents/quality_review/work/rubric_review.json",
    ("quality", "paired_eval"): "/agents/quality_review/work/eval_review.json",
    ("builder", "test_build"): "/agents/builder_review/work/test_build_review.json",
    ("builder", "release_check"): "/agents/builder_review/work/release_check_review.json",
}

# Strict whitelisted inputs for Tier-2 isolated sandboxes.
ISOLATED_INPUTS: dict[str, list[str]] = {
    "optimizer_review": [
        "/input/dataset_manifest.json",
        "/input/meta.json",
        "/input/gates.json",
        "/input/raw_traces.jsonl",
        "/agents/trace_analyst/work/opportunities.json",
        "/agents/optimizer/work/candidate.json",
        "/agents/optimizer/work/replay_comparison.json",
    ],
    "builder_review": [
        # Closed black-box whitelist: only build manifest, layer spec, and endpoint contract!
        # Builder internal drafts/records/tmp are strictly excluded.
        "/input/meta.json",
        "/agents/optimizer/work/candidate.json",
        "/agents/builder/work/build_manifest.json",
        "/agents/builder/work/layer_impl.json",
        "/agents/builder/work/compatibility_report.json",
    ],
    "quality_review": [
        # Blind evaluation whitelist: rubric, task list, gates, and blinded paired outputs.
        # Optimizer / builder internal reasoning drafts are strictly excluded.
        "/input/dataset_manifest.json",
        "/input/gates.json",
        "/agents/quality/work/rubric.json",
    ],
}


def production_manifest(stage: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter workspace inventory down to formal production deliverables only."""
    _, allowed_roots = STAGE_ROOTS.get(stage, ("", None))
    output: list[dict[str, Any]] = []
    for row in rows:
        top = row["path"].split("/", 1)[0]
        if top in INTERNAL_WORK_DIRS:
            continue
        if allowed_roots is not None and top not in allowed_roots:
            continue
        output.append(row)
    return output


def stage_fingerprint(workspace: Workspace, stage: str) -> str:
    root, _ = STAGE_ROOTS[stage]
    rows = workspace.inventory(root, exclude_top=INTERNAL_WORK_DIRS)
    filtered = production_manifest(stage, rows)
    return digest(filtered)


def current_inputs(workspace: Workspace, stage: str) -> dict[str, str]:
    """Compute SHA-256 fingerprint map for `stage` and all of its declared upstream dependencies."""
    names: list[str] = []
    for dep in DEPENDENCIES.get(stage, []):
        if dep not in names:
            names.append(dep)
    if stage in STAGE_ROOTS and stage not in names:
        names.append(stage)
    return {name: stage_fingerprint(workspace, name) for name in names}


def isolated_input_paths(
    reviewer_role: str,
    additional: Iterable[str] = (),
    *,
    shared_report: str | None = None,
    blind_closed: bool = False,
) -> list[str]:
    """Build verified, deduplicated whitelist for Tier-2 isolated sandbox."""
    if reviewer_role not in ISOLATED_CAPABLE_REVIEWERS:
        raise ValueError(f"{reviewer_role!r} does not have an isolated sandbox")
    paths = list(ISOLATED_INPUTS[reviewer_role])
    if blind_closed and list(additional):
        raise ValueError(f"Closed blind review for {reviewer_role!r} forbids extra inputs")
    if shared_report is not None and not blind_closed:
        paths.append(normalize_virtual_path(shared_report, f"/agents/{reviewer_role}/work/"))

    allowed_roots = [
        "/input",
        "/experiments/current",
        f"/agents/{reviewer_role}/work",
        f"/agents/{reviewer_role}/records",
    ]
    for owner in ("trace_analyst", "optimizer", "builder", "quality"):
        allowed_roots.append(f"/agents/{owner}/work")

    for raw in additional:
        p = normalize_virtual_path(raw)
        tmp_prefix = f"/agents/{reviewer_role}/tmp"
        if p == tmp_prefix or p.startswith(tmp_prefix + "/"):
            raise ValueError(
                f"Temporary review files cannot be independent-review inputs: {p}. "
                f"Move evidence under /agents/{reviewer_role}/work/ or /records/ first."
            )
        if not any(p == root or p.startswith(root + "/") for root in allowed_roots):
            raise ValueError(f"Disallowed independent-review input path: {p}")
        paths.append(p)

    # Deduplicate and collapse child paths covered by a parent directory
    unique = list(dict.fromkeys(paths))
    return [
        p
        for p in unique
        if not any(p != parent and p.startswith(parent + "/") for parent in unique)
    ]


# ---------------------------------------------------------------------------
# Draft 2020-12 JSON Schemas for v2 Envelopes, Reviews, Experiments, Releases
# ---------------------------------------------------------------------------

COMMON_ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["schema_version", "status", "summary", "artifacts", "issues"],
    "properties": {
        "schema_version": {"const": "2"},
        "run_id": {"type": "string", "minLength": 1},
        "request_id": {"type": "string", "minLength": 1},
        "role": {"type": "string", "minLength": 1},
        "status": {"type": "string", "enum": ["completed", "unfinished", "needs_assistance"]},
        "disposition": {
            "type": ["string", "null"],
            "enum": [
                None,
                "no_seed",
                "adopted",
                "keep_baseline_no_opportunity",
                "keep_baseline_not_profitable",
                "keep_baseline_by_choice",
                "keep_baseline_exhausted",
                "blocked_missing_inputs",
            ],
        },
        "summary": {"type": "string", "minLength": 1},
        "artifacts": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "input_fingerprints": {"type": "object", "additionalProperties": {"type": "string"}},
        "rework_round": {"type": "integer", "minimum": 0},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["problem", "evidence", "impact"],
                "properties": {
                    "problem": {"type": "string", "minLength": 1},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "impact": {"type": "string", "minLength": 1},
                    "suspected_owner": {"type": ["string", "null"]},
                    "root_cause_class": {"type": ["string", "null"]},
                },
            },
        },
        "gaps": {"type": "array", "items": {"type": "string"}},
        "review": {
            "type": "object",
            "required": ["report"],
            "properties": {"report": {"type": "string", "minLength": 1}},
        },
        "payload": {"type": "object"},
    },
}

REVIEW_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "report_schema",
        "owner_role",
        "review_stage",
        "review_tier",
        "subject_ref",
        "status",
        "passed",
        "review_status",
        "checked_scope",
        "summary",
        "issues",
        "evidence",
    ],
    "properties": {
        "report_schema": {"const": "review.v2"},
        "owner_role": {"type": "string", "minLength": 1},
        "review_stage": {"type": "string", "minLength": 1},
        "review_tier": {"type": "string", "enum": ["shared", "isolated", "shared_summary"]},
        "subject_ref": {"type": "string", "minLength": 1},
        "reviewed_inputs": {"type": "object", "additionalProperties": {"type": "string"}},
        "status": {"type": "string", "enum": ["completed", "unfinished"]},
        "passed": {"type": "boolean"},
        "review_status": {
            "type": "string",
            "enum": [
                "pass",
                "return_for_revision",
                "insufficient_evidence",
                "escalate_to_hub",
                "review_inputs_changed",
            ],
        },
        "checked_scope": {"type": "string", "minLength": 1},
        "summary": {"type": "string", "minLength": 1},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["location", "issue", "impact"],
                "properties": {
                    "location": {"type": "string"},
                    "issue": {"type": "string"},
                    "impact": {"type": "string"},
                    "next_check": {"type": "string"},
                    "suspected_owner": {"type": ["string", "null"]},
                },
            },
        },
        "evidence": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "reports": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "experiment_ref": {"type": ["string", "null"]},
    },
}

RELEASE_BUNDLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "release_id",
        "experiment_ref",
        "build_id",
        "policy_ref",
        "rollback_ref",
        "rollout_stages",
        "guardrails",
        "decision_review_report",
        "approvals",
    ],
    "properties": {
        "release_id": {"type": "string", "minLength": 1},
        "experiment_ref": {"type": "string", "minLength": 1},
        "build_id": {"type": "string", "minLength": 1},
        "policy_ref": {"type": "string", "minLength": 1},
        "rollback_ref": {
            "type": "object",
            "required": ["fallback_policy", "previous_build_id"],
            "properties": {
                "fallback_policy": {"type": "string"},
                "previous_build_id": {"type": "string"},
            },
        },
        "rollout_stages": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "guardrails": {
            "type": "object",
            "required": [
                "max_error_rate_delta",
                "max_stream_abort_rate_delta",
                "max_p95_latency_ratio",
                "max_real_unit_cost_ratio",
                "auto_action",
            ],
        },
        "decision_review_report": {"type": "string", "minLength": 1},
        "approvals": {"type": "object"},
    },
}

_ENVELOPE_VALIDATOR = Draft202012Validator(COMMON_ENVELOPE_SCHEMA)
_REVIEW_VALIDATOR = Draft202012Validator(REVIEW_REPORT_SCHEMA)
_RELEASE_VALIDATOR = Draft202012Validator(RELEASE_BUNDLE_SCHEMA)


def validate_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    err = next(_ENVELOPE_VALIDATOR.iter_errors(payload), None)
    if err is not None:
        raise ValueError(f"Invalid v2 envelope at {list(err.path)}: {err.message}")
    if payload["status"] == "completed" and not payload.get("review", {}).get("report"):
        # Note: decision_hub finalize calls finalize_release; producers must cite review report.
        pass
    return payload


def validate_review_report(payload: dict[str, Any]) -> dict[str, Any]:
    err = next(_REVIEW_VALIDATOR.iter_errors(payload), None)
    if err is not None:
        raise ValueError(f"Invalid review.v2 report at {list(err.path)}: {err.message}")
    if payload["passed"] and payload["status"] != "completed":
        raise ValueError("Review report cannot set passed=True when status != 'completed'")
    if payload["passed"] and payload["review_status"] != "pass":
        raise ValueError("Review report passed=True requires review_status == 'pass'")
    if not payload["passed"] and payload["review_status"] == "pass":
        raise ValueError("Review report review_status == 'pass' requires passed == True")
    if payload["review_status"] in ("return_for_revision", "insufficient_evidence", "escalate_to_hub"):
        if not payload["issues"]:
            raise ValueError(f"review_status={payload['review_status']!r} requires non-empty issues[]")
    return payload


def validate_release_bundle(payload: dict[str, Any]) -> dict[str, Any]:
    err = next(_RELEASE_VALIDATOR.iter_errors(payload), None)
    if err is not None:
        raise ValueError(f"Invalid release_bundle at {list(err.path)}: {err.message}")
    return payload


def parse_reply(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("\n", 1)[0]
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("Final response must be a JSON object")
    return value


def _tool_def(name: str, description: str, properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
    }


def tools_for(role: str, *, isolated: bool = False) -> list[dict[str, Any]]:
    """Return role-scoped workflow tool definitions enforcing strict Star-Hub permissions."""
    tools: list[dict[str, Any]] = []
    if not isolated and (role == HUB or role in REVIEWERS):
        peers = (
            [*PRODUCERS, REVIEWERS[HUB]]
            if role == HUB
            else [REVIEWERS[role]]
        )
        tools.append(
            _tool_def(
                "send_peer",
                "Dispatch work to an allowed peer and synchronously await its result (max 1 per model reply).",
                {"to": {"type": "string", "enum": peers}, "message": {"type": "string"}},
                ("to", "message"),
            )
        )
    if role in ISOLATED_CAPABLE_REVIEWERS and not isolated:
        tools.append(
            _tool_def(
                "request_isolated_review",
                "Launch a disposable clean sandbox reviewer for independent verification.",
                {
                    "shared_report": {"type": "string"},
                    "focus": {"type": "string"},
                    "input_paths": {"type": "array", "items": {"type": "string"}},
                },
                ("shared_report", "focus"),
            )
        )
    if role == HUB and not isolated:
        tools.extend(
            [
                _tool_def(
                    "freeze_and_run_experiment",
                    "Verify prerequisites (builder_test & quality_rubric approved + budget), freeze experiment_ref, and execute paired experiment E + cost accounting C.",
                    {
                        "candidate_ref": {"type": "string"},
                        "build_id": {"type": "string"},
                        "reuse_baseline_from": {"type": ["string", "null"]},
                    },
                    ("candidate_ref", "build_id"),
                ),
                _tool_def(
                    "triage_probe",
                    "Run a lightweight diagnostic comparing canonical optimizer transform vs actual builder request & latency split.",
                    {
                        "experiment_ref": {"type": "string"},
                        "task_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    },
                    ("experiment_ref", "task_ids"),
                ),
                _tool_def(
                    "finalize_release",
                    "Hard release gate verifying all fingerprints, prerequisites, evidence consistency, anti-hiding checks, and independent decision review before exporting release_bundle.",
                    {
                        "experiment_ref": {"type": "string"},
                        "build_id": {"type": "string"},
                        "decision_review_report": {"type": "string"},
                    },
                    ("experiment_ref", "build_id", "decision_review_report"),
                ),
            ]
        )
    return tools
