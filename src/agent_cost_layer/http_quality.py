"""Validation freezes the tested policy. Runtime safeguards can only revoke it."""

from __future__ import annotations
import json
from collections import deque
from .util import percentile
from .online import GuardrailThresholds, OnlineGuardrailMonitor, RolloutController
from .util import digest


def acceptance(policy, grade, *, objective="business_cost", agent_per_task=None,
               min_saving=0.05, max_p95_ratio=1.15):
    """Evaluate frozen paired outcomes, without rewriting prior requests or measured savings."""
    result = dict(policy=digest(policy), decision="baseline", reasons=[])
    from .objectives import validation_scores, MODES
    if objective not in MODES:
        raise ValueError("Unknown validation objective")
    scores = validation_scores(grade, agent_per_task=agent_per_task)
    result.update(objective=objective, scores=scores, reward=scores[objective], agent_per_task=agent_per_task)
    if not grade["trial"]:
        # An A/A draw measures noise. It cannot establish any candidate reward.
        result.update(reward=None, scores=dict.fromkeys(MODES))
        return result
    a, b = grade["baseline"], grade["candidate"]
    why = result["reasons"]
    if (
        not grade["n"]
        or not grade["joint_calls"]
        or any(not grade["action_hits"].get(i) for i in grade["actions"])
    ):
        why.append("execution")
    if grade["regressions"]:
        why.append("quality")
    if result["reward"] is None or result["reward"] <= 0 or result["reward"] < min_saving:
        why.append("cost")
    if b["latency_p95"] > max_p95_ratio * a["latency_p95"]:
        why.append("latency")
    result["decision"] = "rollback" if why else "eligible"
    return result


def invalid_output(data, expect_object=False):
    try:
        obj = json.loads(data)
        if (
            not isinstance(obj, dict)
            or obj.get("error")
            or obj.get("status") in ("failed", "incomplete", "cancelled")
        ):
            return True
        if obj.get("stop_reason") == "max_tokens" or any(
            c.get("finish_reason") == "length" for c in obj.get("choices", [])
        ):
            return True
        if expect_object:
            text = "".join(
                c["text"]
                for msg in obj.get("output", [])
                if msg.get("type") == "message"
                for c in msg.get("content", [])
                if c.get("type") == "output_text"
            )
            return not isinstance(json.loads(text), dict)
    except (TypeError, ValueError, AttributeError, KeyError):
        return True
    return False


class ProxyGuard:
    """Single-process latch. No client-controlled signal can enable a release."""

    def __init__(self, policy, verdict=None, thresholds=None):
        self.build = digest(policy)
        self.controller = RolloutController()
        self.controller.candidate_build_id = self.build
        self.controller.stage = "full"
        self.limits = limits = thresholds or GuardrailThresholds()
        self.monitor = OnlineGuardrailMonitor(limits, baseline_p95_ms=None, baseline_unit_cost=None)
        self.baseline = deque(maxlen=limits.window_size)
        self.outcomes = {k: deque(maxlen=limits.window_size) for k in ("baseline", "candidate")}
        self.reason = None
        self.count = 0
        self.unpriced = 0
        self.baseline_errors = 0
        if verdict is not None and (
            not isinstance(verdict, dict)
            or verdict.get("policy") != self.build
            or verdict.get("decision") != "eligible"
            or verdict.get("reasons") != []
        ):
            self.rollback("quality_verdict")

    @property
    def disabled(self):
        return self.controller.stage == "rolled_back"

    def rollback(self, reason):
        if not self.disabled:
            self.reason = reason
            self.controller.trigger_auto_fallback(reason=reason)

    def arm(self, every):
        self.count += 1
        if len(self.baseline) < self.limits.min_samples or self.count % every == 0:
            return "baseline"
        return "candidate"

    def record(self, *, arm, latency_ms, unit_cost, error=False, abort=False, critical=False):
        if self.disabled:
            return
        if unit_cost is None:
            self.unpriced += 1
        if arm == "baseline":
            if error or abort or critical:
                self.baseline_errors += 1
                return
            if unit_cost is None:
                return
            self.baseline.append((latency_ms, unit_cost))
            self.monitor.baseline_p95_ms = percentile([x[0] for x in self.baseline], 95)
            self.monitor.baseline_unit_cost = sum(x[1] for x in self.baseline) / len(self.baseline)
            return
        breach = self.monitor.observe(
            arm=arm,
            build_id=self.build,
            latency_ms=latency_ms,
            error=error,
            stream_abort=abort,
            unit_cost=unit_cost,
            quality_critical_error=critical,
        )
        if breach:
            self.rollback(breach["reason"])
        elif self.baseline and unit_cost is None and not (error or abort):
            self.rollback("missing_candidate_usage")

    def feedback(self, arm, success, critical, max_drop):
        self.outcomes[arm].append(success)
        if arm == "candidate" and critical:
            self.rollback("critical_task_failure")
        a, b = self.outcomes.values()
        if min(len(a), len(b)) >= self.limits.min_samples and sum(a) / len(a) - sum(b) / len(b) > max_drop:
            self.rollback("task_success_regression")

    def status(self):
        window = self.monitor.candidate_window
        costs = [x["unit_cost"] for x in window if x["unit_cost"] is not None]
        phase = "disabled" if self.disabled else "active"
        if not self.disabled and len(self.baseline) < self.limits.min_samples:
            phase = "waiting_for_priced_controls" if self.unpriced else "collecting_controls"
        return dict(
            policy=self.build,
            disabled=self.disabled,
            reason=self.reason,
            phase=phase,
            unpriced=self.unpriced,
            baseline_errors=self.baseline_errors,
            requested=self.count,
            controls=len(self.baseline),
            candidates=len(window),
            baseline_p95_ms=self.monitor.baseline_p95_ms if self.baseline else None,
            baseline_cost=self.monitor.baseline_unit_cost if self.baseline else None,
            p95_ms=percentile([x["latency_ms"] for x in window], 95) if window else None,
            cost=sum(costs) / len(costs) if costs else None,
            metered=len(costs),
            task_quality={
                k: dict(samples=len(v), success_rate=sum(v) / len(v) if v else None)
                for k, v in self.outcomes.items()
            },
        )
