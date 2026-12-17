"""Freeze one business objective before search and use it through acceptance."""

from __future__ import annotations

import math

MODES = ("raw_tokens", "business_cost", "total_cost")


def mode(budget):
    name = budget.get("objective", "business_cost")
    if name not in MODES:
        raise ValueError("Unknown budget.objective")
    if (name == "total_cost") != ("agent_cost" in budget):
        raise ValueError("Only total_cost requires budget.agent_cost with reuse_batches")
    if name == "total_cost":
        spec = budget["agent_cost"]
        if (not isinstance(spec, dict) or spec.keys() - {"pricing", "reuse_batches"}
                or type(spec.get("reuse_batches")) is not int or spec["reuse_batches"] < 1):
            raise ValueError("agent_cost.reuse_batches must be a positive integer with optional pricing")
    if name == "raw_tokens" and budget.get("amortized_trial_cost", 0):
        raise ValueError("Raw token counts cannot include trial expenses")
    return name


def raw_prices():
    # The input partitions are disjoint. A cache read or write still counts once.
    return dict(basis="raw_tokens", currency=None, divisor=1, ordinary=1,
                read=1, output=1, write={"5m": 1, "1h": 1})


def savings(base, candidate):
    if not base or candidate is None:
        return None
    return (base - candidate) / base


def validation_scores(grade, *, agent_per_task=None):
    """Agent expense is per training task. Scale it to the validation volume."""
    a, b = grade["baseline"], grade["candidate"]
    if agent_per_task is not None and (type(agent_per_task) not in (float, int)
                                      or not math.isfinite(agent_per_task) or agent_per_task < 0):
        raise ValueError("Invalid agent expense")
    total_j = None
    if agent_per_task is not None and b["success"] and b["weighted"] is not None:
        total_j = (b["weighted"] + agent_per_task * grade["n"]) / b["success"]
    return dict(raw_tokens=savings(a["total_tokens"], b["total_tokens"]),
                business_cost=savings(a["weighted_J"], b["weighted_J"]),
                total_cost=savings(a["weighted_J"], total_j))
