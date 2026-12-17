"""Versioned Deployable Build Artifact Packager, SHA-256 Verifier, and Runtime Loader.

Ensures Builder outputs real, self-contained, tamper-evident deployable bundles on disk
(`/agents/builder/work/builds/<build_id>/`) that `CostApiLayerServer`, live paired
experiments, and `cost-layer-serve` load dynamically (zero hardcoded strategies!).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .actions import validate_action_composition
from .permissions import ScopedWorkspace, Workspace
from .util import atomic_json, digest, file_sha256, read_json


def package_build_artifact(
    workspace: ScopedWorkspace | Workspace,
    *,
    build_id: str,
    candidate_spec: dict[str, Any],
    capabilities: dict[str, str] | None = None,
    endpoints: list[str] | None = None,
    implementation_bug: str | None = None,
    protocol_bug: str | None = None,
    extra_latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Compile and persist a versioned, checksum-verified build bundle under `/agents/builder/work/builds/<build_id>/`."""
    ordered_actions = list(candidate_spec.get("ordered_actions") or [{"action_id": "00", "params": {}}])
    comp = validate_action_composition(ordered_actions, available_capabilities=capabilities)
    if not comp["valid"]:
        raise ValueError(f"Cannot package invalid action composition for {build_id}: {comp['errors']}")

    target_endpoints = list(endpoints or ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
    runtime_doc: dict[str, Any] = {
        "schema_version": "2",
        "build_id": build_id,
        "policy_ref": str(candidate_spec.get("candidate_ref") or f"policy/{build_id}"),
        "ordered_actions": ordered_actions,
        "trigger": candidate_spec.get("trigger"),
        "capabilities": dict(capabilities or {}),
        "endpoints": target_endpoints,
        "fallback_policy": str(candidate_spec.get("fallback_ref") or "00"),
        "composition_warnings": comp["warnings"],
        "method_version": "prefix-pages-v1",
        "pending_upstream_verification": [a["action_id"] for a in ordered_actions if a["action_id"] in ("03", "10")],
        "ttl_wire_unsupported": [e for e in target_endpoints if e != "/v1/messages"
                                 and any(a["action_id"] == "10" for a in ordered_actions)],
        "extra_latency_ms": float(extra_latency_ms),
        "implementation_bug": implementation_bug,
        "protocol_bug": protocol_bug,
    }

    runtime_vpath = f"/agents/builder/work/builds/{build_id}/policy_runtime.json"
    checksums_vpath = f"/agents/builder/work/builds/{build_id}/checksums.json"

    if workspace.exists(runtime_vpath) and workspace.read_json(runtime_vpath) != runtime_doc:
        raise ValueError("Build ID already bound to a different policy")
    if isinstance(workspace, ScopedWorkspace):
        workspace.write_json(runtime_vpath, runtime_doc)
    else:
        workspace.write_json_system(runtime_vpath, runtime_doc)

    runtime_sha = digest(runtime_doc)
    checksums_doc = {
        "build_id": build_id,
        "files": {"policy_runtime.json": runtime_sha},
        "bundle_sha256": runtime_sha,
    }
    if isinstance(workspace, ScopedWorkspace):
        workspace.write_json(checksums_vpath, checksums_doc)
    else:
        workspace.write_json_system(checksums_vpath, checksums_doc)

    return {
        "build_id": build_id,
        "candidate_ref": runtime_doc["policy_ref"],
        "artifact_dir": f"/agents/builder/work/builds/{build_id}",
        "policy_runtime_path": runtime_vpath,
        "checksums_path": checksums_vpath,
        "bundle_sha256": runtime_sha,
        "endpoints": target_endpoints,
        "ordered_actions": ordered_actions,
        "fallback_policy": runtime_doc["fallback_policy"],
        "protocol_bug": protocol_bug,
        "implementation_bug": implementation_bug,
        "extra_latency_ms": float(extra_latency_ms),
    }


def verify_build_artifact(workspace: Workspace, build_manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 checksum integrity of a packaged build bundle on disk before execution/serving."""
    runtime_vpath = build_manifest.get("policy_runtime_path")
    expected_sha = build_manifest.get("bundle_sha256")
    if not runtime_vpath or not expected_sha:
        raise ValueError("build_manifest missing policy_runtime_path or bundle_sha256")
    if not workspace.is_file(runtime_vpath):
        raise FileNotFoundError(f"Packaged policy_runtime.json missing: {runtime_vpath}")
    runtime_doc = workspace.read_json(runtime_vpath)
    actual_sha = digest(runtime_doc)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Build artifact tamper/corruption detected for {build_manifest.get('build_id')}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    if runtime_doc.get("build_id") != build_manifest.get("build_id"):
        raise ValueError(
            f"Build artifact build_id mismatch: manifest={build_manifest.get('build_id')!r}, "
            f"runtime={runtime_doc.get('build_id')!r}"
        )
    return runtime_doc


def load_policy_dict_from_disk(path: Path) -> dict[str, Any]:
    """Load and checksum-verify a `policy_runtime.json` either directly or from a `release_bundle.json`."""
    p = Path(path).resolve()
    doc = read_json(p)
    if "ordered_actions" in doc and "build_id" in doc:
        # Direct policy_runtime.json (verify sibling checksums.json if present)
        ck = p.parent / "checksums.json"
        if ck.is_file():
            ck_doc = read_json(ck)
            expected = ck_doc.get("bundle_sha256")
            actual = digest(doc)
            if expected and actual != expected:
                raise ValueError(f"Tampered policy_runtime.json at {p}: checksum mismatch")
        return doc

    # Otherwise treat as release_bundle.json referencing a build artifact!
    artifact_rel = doc.get("policy_runtime_path")
    if artifact_rel:
        # Resolve relative to workspace root (release_bundle lives at <ws>/releases/<id>/release_bundle.json)
        ws_root = p.parent.parent.parent
        target = ws_root / artifact_rel.lstrip("/")
        if target.is_file():
            runtime_doc = load_policy_dict_from_disk(target)
            expected = doc.get("bundle_sha256")
            if expected and digest(runtime_doc) != expected:
                raise ValueError("Release bundle SHA-256 does not match policy_runtime.json on disk")
            return runtime_doc

    # Embedded fallback if release_bundle carries inline `policy_runtime`
    if isinstance(doc.get("policy_runtime"), dict):
        return doc["policy_runtime"]

    raise ValueError(f"Cannot resolve executable policy_runtime from {p}")
