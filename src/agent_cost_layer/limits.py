"""Three-level circuit breakers, multi-dimensional budgets, and 8 explicit terminal outcomes."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TerminalOutcome(str, Enum):
    ADOPTED = "adopted"
    KEEP_BASELINE_NO_OPPORTUNITY = "keep_baseline_no_opportunity"
    KEEP_BASELINE_NOT_PROFITABLE = "keep_baseline_not_profitable"
    KEEP_BASELINE_BY_CHOICE = "keep_baseline_by_choice"
    KEEP_BASELINE_EXHAUSTED = "keep_baseline_exhausted"
    BLOCKED_MISSING_INPUTS = "blocked_missing_inputs"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    INTERRUPTED = "interrupted"


BUSINESS_TERMINAL_OUTCOMES: frozenset[str] = frozenset(
    {
        TerminalOutcome.ADOPTED.value,
        TerminalOutcome.KEEP_BASELINE_NO_OPPORTUNITY.value,
        TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value,
        TerminalOutcome.KEEP_BASELINE_BY_CHOICE.value,
        TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
        TerminalOutcome.BLOCKED_MISSING_INPUTS.value,
    }
)


class BudgetExhaustedError(RuntimeError):
    def __init__(self, kind: str, used: float, limit: float):
        super().__init__(f"{kind} budget exhausted: used={used}, limit={limit}")
        self.kind = kind
        self.used = used
        self.limit = limit


class CircuitBreakerTripped(RuntimeError):
    def __init__(self, level: str, scope: str, reason: str):
        super().__init__(f"[{level}] circuit breaker tripped on {scope}: {reason}")
        self.level = level
        self.scope = scope
        self.reason = reason


@dataclass
class RunLimits:
    # Level 1: single-role internal review ping-pong cap
    max_internal_review_rounds: int = 3
    # Level 2: cross-role rework cap per candidate / root cause
    max_rework_cycles_per_candidate: int = 3
    # Level 3: global resource ceilings
    max_model_calls: int = 500
    max_model_tokens: int | None = None
    max_experiment_spend: float = 1000.0
    work_timeout_seconds: float = 3600.0
    # Class 1 contract error auto-correction cap
    max_contract_corrections: int = 3


@dataclass
class BudgetTracker:
    limits: RunLimits
    model_calls_used: int = 0
    model_tokens_used: int = 0
    unsettled_tokens: int = 0
    unsettled_calls: int = 0
    role_usage: dict[str, dict[str, int]] = field(default_factory=dict)
    experiment_spend_used: float = 0.0
    started_monotonic: float = field(default_factory=time.monotonic)
    elapsed_before: float = 0.0
    _handoff_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def elapsed_seconds(self) -> float:
        return self.elapsed_before + (time.monotonic() - self.started_monotonic)

    @property
    def model_calls_remaining(self) -> int:
        return max(0, self.limits.max_model_calls - self.model_calls_used)

    @property
    def experiment_spend_remaining(self) -> float:
        return max(0.0, self.limits.max_experiment_spend - self.experiment_spend_used)

    def charge_model_calls(self, n: int = 1) -> None:
        if n < 0:
            raise ValueError("Cannot charge negative model calls")
        if self.model_calls_used + n > self.limits.max_model_calls:
            raise BudgetExhaustedError(
                "model_calls", self.model_calls_used + n, self.limits.max_model_calls
            )
        self.model_calls_used += n

    def reserve_call(self, role, payload):
        # Unknown receipts hold their reservation. Cache reads and writes are input components.
        self.check_time_budget()
        limit = self.limits.max_model_tokens
        output = payload.get("max_output_tokens") or payload.get("max_tokens")
        reserve = 0
        if limit is not None:
            import json
            if not output:
                raise ValueError("A token budget requires a bounded output")
            reserve = len(json.dumps(payload, ensure_ascii=False).encode()) + int(output)
            worst = self.model_tokens_used + self.unsettled_tokens + reserve
            if worst > limit:
                raise BudgetExhaustedError("model_tokens", worst, limit)
        self.charge_model_calls()
        self.unsettled_tokens += reserve
        self.unsettled_calls += 1
        row = self.role_usage.setdefault(role, dict(calls=0, receipts=0, input_tokens=0, cached_tokens=0, output_tokens=0))
        row["calls"] += 1
        return reserve

    def reject_rpm(self, role, reserve):
        """An explicit endpoint admission refusal used a request attempt but no generation."""
        row = self.role_usage[role]
        if self.unsettled_calls < 1 or row["calls"] <= row["receipts"] + row.get("rpm_rejections", 0):
            raise ValueError("No pending request for this role")
        self.unsettled_calls -= 1
        self.unsettled_tokens -= reserve
        row["rpm_rejections"] = row.get("rpm_rejections", 0) + 1

    def settle_call(self, role, reserve, usage):
        u = usage or {}
        inp = u.get("input_tokens", u.get("prompt_tokens"))
        out = u.get("output_tokens", u.get("completion_tokens"))
        if any(type(n) is not int or n < 0 for n in (inp, out)):
            return
        if u.get("total_tokens", inp + out) != inp + out:
            return
        details = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", u.get("cached_tokens", 0))
        if type(cached) is not int or not 0 <= cached <= inp or u.get("cached_tokens", cached) != cached:
            return
        self.unsettled_tokens -= reserve
        self.unsettled_calls -= 1
        self.model_tokens_used += inp + out
        row = self.role_usage[role]
        row["receipts"] += 1
        row["input_tokens"] += inp
        row["cached_tokens"] += cached
        row["output_tokens"] += out

    def restore_usage(self, data):
        import copy
        self.model_calls_used = data["model_calls_used"]
        self.model_tokens_used = data["model_tokens_used"]
        self.unsettled_calls = data["unsettled_calls"]
        self.unsettled_tokens = data["unsettled_tokens"]
        self.role_usage = copy.deepcopy(data["role_usage"])

    def reserve_experiment_spend(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("Cannot reserve negative experiment spend")
        if self.experiment_spend_used + amount > self.limits.max_experiment_spend:
            raise BudgetExhaustedError(
                "experiment_spend",
                self.experiment_spend_used + amount,
                self.limits.max_experiment_spend,
            )
        self.experiment_spend_used += amount

    def check_time_budget(self) -> None:
        if self.elapsed_seconds > self.limits.work_timeout_seconds:
            raise TimeoutError(
                f"Work time budget exhausted: {self.elapsed_seconds:.1f}s > {self.limits.work_timeout_seconds:.1f}s"
            )

    def handoff_lock(self) -> asyncio.Lock:
        """Ensure isolated review sandboxes borrow and return exact call counts serially."""
        return self._handoff_lock

    def snapshot(self) -> dict[str, Any]:
        return {
            "model_calls_used": self.model_calls_used,
            "model_tokens_used": self.model_tokens_used,
            "unsettled_calls": self.unsettled_calls,
            "unsettled_tokens": self.unsettled_tokens,
            "role_usage": {k: dict(v) for k, v in self.role_usage.items()},
            "model_calls_remaining": self.model_calls_remaining,
            "experiment_spend_used": round(self.experiment_spend_used, 6),
            "experiment_spend_remaining": round(self.experiment_spend_remaining, 6),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


def detect_pareto_oscillation(snapshots: list[dict[str, Any]]) -> str | None:
    """Detect quality<->cost ping-pong oscillation across rework rounds.

    Each snapshot has `{round, quality_passed: bool, cost_passed: bool, latency_passed: bool}`.
    Oscillation occurs when rounds alternate between fixing quality while breaking cost (or latency)
    and fixing cost while breaking quality (A -> B -> A pattern across >= 3 rounds).
    """
    if len(snapshots) < 3:
        return None
    states = [
        (bool(s.get("quality_passed")), bool(s.get("cost_passed")), bool(s.get("latency_passed")))
        for s in snapshots[-3:]
    ]
    a, b, c = states
    if a == c and a != b and not all(a) and not all(b):
        return (
            f"Pareto oscillation detected across last 3 rounds: "
            f"{a} -> {b} -> {c} (fixing one gate repeatedly regresses another)"
        )
    return None
