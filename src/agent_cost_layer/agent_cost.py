"""Common cost of a search, amortized over future batches of the same size."""

import math

from .batch import _prices


def account(config, prices, usage):
    """Price every role once, using the actual cache reads from its provider receipts."""
    from .objectives import mode
    if mode(config) != "total_cost":
        return None
    spec = config["agent_cost"]
    reuse = spec["reuse_batches"]
    if prices["basis"] not in ("proxy", "configured_scenario"):
        raise ValueError("Agent tokens cannot be added to a non-token objective")
    card = spec.get("pricing")
    if card is None:
        if prices["basis"] != "proxy":
            raise ValueError("Specify agent_cost.pricing in the business currency")
        rates = _prices({"pricing": None}, [])
    else:
        rates = _prices({"pricing": card}, [])
        if rates["basis"] != "configured_scenario" or rates["currency"] != prices.get("currency"):
            raise ValueError("Expected complete agent pricing in the business currency")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x < 0
        for x in (rates["ordinary"], rates["read"], rates["output"])
    ):
        raise ValueError("Invalid agent token price")
    counts = {}
    for field in ("input_tokens", "cached_tokens", "output_tokens", "calls", "receipts"):
        values = [v[field] for v in usage.values()]
        if any(type(x) is not int or x < 0 for x in values):
            raise ValueError("Invalid agent receipt")
        counts[field] = sum(values)
    if any(v["cached_tokens"] > v["input_tokens"] or v["receipts"] > v["calls"] for v in usage.values()):
        raise ValueError("Inconsistent agent usage")
    for row in usage.values():
        rejected = row.get("rpm_rejections", 0)
        if type(rejected) is not int or not 0 <= rejected <= row["calls"] - row["receipts"]:
            raise ValueError("Invalid endpoint rejection count")
    rejects = sum(v.get("rpm_rejections", 0) for v in usage.values())
    total = (
        (counts["input_tokens"] - counts["cached_tokens"]) * rates["ordinary"]
        + counts["cached_tokens"] * rates["read"]
        + counts["output_tokens"] * rates["output"]
    ) / rates["divisor"]
    if not math.isfinite(total):
        raise ValueError("Invalid agent cost")
    return dict(
        **counts,
        tokens=counts["input_tokens"] + counts["output_tokens"],
        unit=rates["currency"] or "proxy",
        reuse_batches=reuse,
        known_cost=total,
        **({"rpm_rejections": rejects} if rejects else {}),
        per_batch=total / reuse if counts["receipts"] + rejects == counts["calls"] else None
    )


def net(metrics, bill, threshold):
    """The business ledger stays immutable. Reprice every arm with the same cumulative bill."""
    b, c = metrics["baseline"], metrics["candidate"]
    denominator = c["successes"] if metrics["scope"] == "task_success" else metrics["n"]
    charge = bill["per_batch"]
    j = (
        None
        if charge is None or not denominator
        else (c["cost"] + metrics["overhead"] + charge) / denominator
    )
    reward = None if j is None or not b["J"] else 1 - j / b["J"]
    return dict(
        business_reward=metrics["reward"],
        J=j,
        reward=reward,
        passed=bool(metrics["passed"] and reward is not None and reward > 0 and reward >= threshold),
    )


def objective(history, cfg, prices, usage):
    bill = account(cfg["budget"], prices, usage)
    if bill is None:
        return None
    return dict(
        agent_cost=bill,
        candidates=[net(r["metrics"], bill, cfg["gates"]["min_net_savings_ratio"]) for r in history],
    )


def estimate(budget, prices, usage, cost, tasks):
    bill = account(budget, prices, usage)
    if bill is None:
        return {"reward": cost["savings_ratio"]}
    charge = bill["per_batch"]
    net_j = None if charge is None else (cost["candidate"] + charge) / tasks
    reward = None if net_j is None or not cost["baseline"] else 1 - net_j / (cost["baseline"] / tasks)
    return dict(agent_cost=bill, business_reward=cost["savings_ratio"], reward=reward, net_J=net_j)
