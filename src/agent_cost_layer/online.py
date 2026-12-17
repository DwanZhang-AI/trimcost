"""Online Outer Loop: Staged Rollout Controller (D), Real-Time Guardrail Monitor, Auto-Rollback & Backflow.

Implements Section 2.2.5 of the v2 architecture:
- Three-stage rollout: `shadow` -> `canary` (percentage / tenant allowlist) -> `full`.
- Hard sliding-window guardrails: error rate delta, stream abort rate delta, P95 latency ratio,
  real unit cost ratio, and sampled quality critical errors.
- Millisecond automatic fallback to passthrough `00` or rollback to `previous_build_id`.
- Automatic sanitized bad-case trace export (`T'`) directly ingestible by `importer.import_batch()`.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import validate_release_bundle
from .util import atomic_json, digest, percentile, write_jsonl


@dataclass
class GuardrailThresholds:
    max_error_rate_delta: float = 0.005
    max_stream_abort_rate_delta: float = 0.002
    max_p95_latency_ratio: float = 1.15
    max_real_unit_cost_ratio: float = 1.0
    max_quality_sample_critical_errors: int = 0
    min_samples: int = 5
    window_size: int = 200
    auto_action: str = "fallback_passthrough_00"  # or "rollback_previous_build"


class RolloutController:
    """Deployment Controller (D) managing staged rollout, release verification, and atomic rollback."""

    def __init__(self, *, baseline_build_id: str = "base-passthrough") -> None:
        self.baseline_build_id = baseline_build_id
        self.previous_stable_build_id: str = baseline_build_id
        self.candidate_build_id: str | None = None
        self.stage: str = "baseline"  # baseline | shadow | canary | full | rolled_back
        self.canary_percent: float = 0.0
        self.canary_tenants: set[str] = set()
        self.active_release_id: str | None = None
        self.rollback_history: list[dict[str, Any]] = []

    def deploy_release_bundle(
        self,
        release_bundle: dict[str, Any],
        *,
        expected_build_id: str | None = None,
        initial_stage: str = "shadow",
        canary_percent: float = 5.0,
    ) -> dict[str, Any]:
        """A simulation or a standalone runtime can never authorize traffic."""
        validate_release_bundle(release_bundle)
        if expected_build_id is not None and release_bundle["build_id"] != expected_build_id:
            raise ValueError(
                f"Deployment build_id mismatch: bundle has {release_bundle['build_id']!r}, "
                f"expected {expected_build_id!r}"
            )
        if release_bundle.get("deployable") is not True or release_bundle.get("evidence_level") != "end_to_end":
            raise ValueError("Release requires deployable=true and end_to_end evidence")
        runtime = release_bundle.get("policy_runtime")
        if (not isinstance(runtime, dict) or not runtime.get("ordered_actions")
                or runtime.get("build_id") != release_bundle["build_id"]
                or runtime.get("policy_ref") != release_bundle["policy_ref"]
                or digest(runtime) != release_bundle.get("bundle_sha256")):
            raise ValueError("Release runtime identity or checksum mismatch")
        if initial_stage not in ("baseline", "shadow", "canary", "full") or not 0 <= canary_percent <= 100:
            raise ValueError("Invalid deployment stage or canary percentage")
        prev = (release_bundle.get("rollback_ref") or {}).get("previous_build_id")
        if prev:
            self.previous_stable_build_id = prev
        self.active_release_id = release_bundle["release_id"]
        self.set_stage(initial_stage, candidate_build_id=release_bundle["build_id"], canary_percent=canary_percent)
        return self.status()

    def set_stage(
        self,
        stage: str,
        *,
        candidate_build_id: str | None = None,
        canary_percent: float = 5.0,
        canary_tenants: set[str] | None = None,
    ) -> None:
        if stage not in ("baseline", "shadow", "canary", "full"):
            raise ValueError(f"Unsupported rollout stage: {stage!r}")
        if candidate_build_id is not None:
            self.candidate_build_id = candidate_build_id
        self.stage = stage
        self.canary_percent = float(canary_percent)
        self.canary_tenants = set(canary_tenants or set())

    def route(self, *, request_key: str, tenant_id: str = "default") -> dict[str, Any]:
        if self.stage in ("baseline", "rolled_back") or not self.candidate_build_id:
            return {"arm": "baseline", "serve_build_id": self.baseline_build_id, "shadow_build_id": None}
        if self.stage == "shadow":
            return {
                "arm": "baseline",
                "serve_build_id": self.baseline_build_id,
                "shadow_build_id": self.candidate_build_id,
            }
        if self.stage == "full":
            return {"arm": "candidate", "serve_build_id": self.candidate_build_id, "shadow_build_id": None}
        # Canary: tenant allowlist or deterministic hash bucket
        if tenant_id in self.canary_tenants:
            return {"arm": "candidate", "serve_build_id": self.candidate_build_id, "shadow_build_id": None}
        bucket = int(hashlib.sha256(request_key.encode("utf-8")).hexdigest()[:8], 16) % 10000
        if bucket < int(self.canary_percent * 100):
            return {"arm": "candidate", "serve_build_id": self.candidate_build_id, "shadow_build_id": None}
        return {"arm": "baseline", "serve_build_id": self.baseline_build_id, "shadow_build_id": None}

    def trigger_auto_fallback(self, *, reason: str, action: str = "fallback_passthrough_00") -> dict[str, Any]:
        """Immediately halt candidate serving and switch to passthrough 00 or previous stable build."""
        prev_candidate = self.candidate_build_id
        prev_stage = self.stage
        target = (
            self.previous_stable_build_id
            if action == "rollback_previous_build"
            else self.baseline_build_id
        )
        self.baseline_build_id = target
        self.stage = "rolled_back"
        event = {
            "at": time.time(),
            "action": action,
            "reason": reason,
            "from_stage": prev_stage,
            "rolled_back_build_id": prev_candidate,
            "active_fallback_build_id": target,
        }
        self.rollback_history.append(event)
        return event

    def status(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "active_release_id": self.active_release_id,
            "baseline_build_id": self.baseline_build_id,
            "previous_stable_build_id": self.previous_stable_build_id,
            "candidate_build_id": self.candidate_build_id,
            "canary_percent": self.canary_percent,
            "rollback_count": len(self.rollback_history),
        }


def _sanitize_trace_sample(sample: dict[str, Any], reason: str) -> dict[str, Any]:
    """Strip secrets/credentials and format a bad-case trace ready for Importer (`T'`)."""
    cleaned = {
        k: v
        for k, v in sample.items()
        if k.lower() not in ("authorization", "api_key", "x-api-key", "secret", "token")
    }
    cleaned["task_id"] = cleaned.get("task_id") or f"online-backflow-{uuid.uuid4().hex[:8]}"
    cleaned["request_id"] = cleaned.get("request_id") or f"req-bf-{uuid.uuid4().hex[:8]}"
    cleaned["backflow_reason"] = reason
    cleaned["backflow_at"] = time.time()
    return cleaned


class OnlineGuardrailMonitor:
    """Sliding-window real-time online guardrail monitor + bad-case backflow recorder."""

    def __init__(
        self,
        thresholds: GuardrailThresholds,
        *,
        baseline_p95_ms: float | None = 200.0,
        baseline_error_rate: float = 0.0,
        baseline_stream_abort_rate: float = 0.0,
        baseline_unit_cost: float | None = 1.0,
    ) -> None:
        self.thresholds = thresholds
        self.baseline_p95_ms = baseline_p95_ms
        self.baseline_error_rate = baseline_error_rate
        self.baseline_stream_abort_rate = baseline_stream_abort_rate
        self.baseline_unit_cost = baseline_unit_cost
        self.candidate_window: deque[dict[str, Any]] = deque(maxlen=thresholds.window_size)
        self.bad_case_traces: list[dict[str, Any]] = []
        self.breaches: list[dict[str, Any]] = []
        self.quality_sample_critical_errors: int = 0

    def observe(
        self,
        *,
        arm: str,
        build_id: str,
        latency_ms: float,
        error: bool,
        stream_abort: bool,
        unit_cost: float | None,
        trace_sample: dict[str, Any] | None = None,
        quality_critical_error: bool = False,
    ) -> dict[str, Any] | None:
        if arm != "candidate":
            return None

        self.candidate_window.append(
            {
                "at": time.time(),
                "build_id": build_id,
                "latency_ms": float(latency_ms),
                "error": bool(error),
                "stream_abort": bool(stream_abort),
                "unit_cost": float(unit_cost) if unit_cost is not None else None,
            }
        )
        if quality_critical_error:
            self.quality_sample_critical_errors += 1

        if error or stream_abort or quality_critical_error:
            if trace_sample is not None:
                self.bad_case_traces.append(
                    _sanitize_trace_sample(
                        trace_sample,
                        reason="error" if error else ("stream_abort" if stream_abort else "quality_critical"),
                    )
                )

                # A threshold breach on this same call is a second event, not a second request.
                trace_sample = None

        n = len(self.candidate_window)
        if self.quality_sample_critical_errors > self.thresholds.max_quality_sample_critical_errors:
            return self._record_breach(
                f"quality_sample_critical_errors={self.quality_sample_critical_errors} > {self.thresholds.max_quality_sample_critical_errors}",
                trace_sample,
            )

        if n < self.thresholds.min_samples:
            return None

        err_rate = sum(1 for x in self.candidate_window if x["error"]) / n
        abort_rate = sum(1 for x in self.candidate_window if x["stream_abort"]) / n
        p95_ms = percentile([x["latency_ms"] for x in self.candidate_window], 95) or 0.0
        costs = [x["unit_cost"] for x in self.candidate_window if x["unit_cost"] is not None]
        avg_cost = sum(costs) / len(costs) if len(costs) >= self.thresholds.min_samples else None

        if (err_rate - self.baseline_error_rate) > self.thresholds.max_error_rate_delta:
            return self._record_breach(
                f"error_rate_delta={err_rate - self.baseline_error_rate:.4f} > {self.thresholds.max_error_rate_delta}",
                trace_sample,
            )
        if (abort_rate - self.baseline_stream_abort_rate) > self.thresholds.max_stream_abort_rate_delta:
            return self._record_breach(
                f"stream_abort_rate_delta={abort_rate - self.baseline_stream_abort_rate:.4f} > {self.thresholds.max_stream_abort_rate_delta}",
                trace_sample,
            )
        if self.baseline_p95_ms and (p95_ms / self.baseline_p95_ms) > self.thresholds.max_p95_latency_ratio:
            return self._record_breach(
                f"p95_latency_ratio={p95_ms / self.baseline_p95_ms:.3f} > {self.thresholds.max_p95_latency_ratio}",
                trace_sample,
            )
        if avg_cost is not None and self.baseline_unit_cost == 0 and avg_cost > 0:
            return self._record_breach("positive_cost_over_free_baseline", trace_sample)
        if avg_cost is not None and self.baseline_unit_cost and (avg_cost / self.baseline_unit_cost) > self.thresholds.max_real_unit_cost_ratio:
            return self._record_breach(
                f"real_unit_cost_ratio={avg_cost / self.baseline_unit_cost:.3f} > {self.thresholds.max_real_unit_cost_ratio}",
                trace_sample,
            )
        return None

    def _record_breach(self, reason: str, trace_sample: dict[str, Any] | None) -> dict[str, Any]:
        if trace_sample is not None:
            self.bad_case_traces.append(_sanitize_trace_sample(trace_sample, reason=reason))
        breach = {
            "at": time.time(),
            "reason": reason,
            "auto_action": self.thresholds.auto_action,
        }
        self.breaches.append(breach)
        return breach

    def export_backflow_batch(self, out_dir: Path) -> dict[str, Any]:
        """Export sanitized bad-case traces (`T'`) directly ingestible by `importer.import_batch`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        batch_id = f"backflow-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        traces_path = out_dir / f"{batch_id}.jsonl"
        meta_path = out_dir / f"{batch_id}.meta.json"
        write_jsonl(traces_path, self.bad_case_traces)
        summary = {
            "batch_id": batch_id,
            "trace_count": len(self.bad_case_traces),
            "breach_count": len(self.breaches),
            "traces_path": str(traces_path),
            "breaches": self.breaches,
        }
        atomic_json(meta_path, summary)
        return summary
