"""Cache methods emit disjoint resources. A frozen contract, never a candidate, selects the meter."""

from __future__ import annotations

import math
from collections import Counter
from .batch import price_card
from .cost import event_monetary_cost
from .actions import apply_ordered_actions
from .session_cache import TTL, replay, rates_for, session_choice
from .util import digest
from .probes import OPERATIONS


def provider_usage(u, *, allow_unspecified=False):
    """Responses input includes both reads and writes. Never infer a write from a request."""
    details = u.get("input_tokens_details") or {}
    n, out = u["input_tokens"], u["output_tokens"]
    read = u.get("cached_tokens", details.get("cached_tokens", 0))
    if details.get("cached_tokens", read) != read:
        raise ValueError("Inconsistent provider read counts")
    writes = u.get("cache_write_by_ttl", details.get("cache_write_by_ttl", {}))
    if not isinstance(writes, dict) or details.get("cache_write_by_ttl", writes) != writes:
        raise ValueError("Invalid provider TTL counters")
    if any(type(x) is not int or x < 0 for x in writes.values()):
        raise ValueError("Invalid provider TTL quantities")
    total = sum(writes.values())
    stated = u.get("cache_write_tokens", details.get("cache_write_tokens", total))
    if (allow_unspecified and "cache_write_by_ttl" not in u and "cache_write_by_ttl" not in details
            and type(stated) is int and stated > 0):
        writes = {"unspecified": stated}
        total = stated
    if (stated != total or details.get("cache_write_tokens", total) != total
            or set(writes) - ({"5m", "1h", "unspecified"} if allow_unspecified else {"5m", "1h"})):
        raise ValueError("Cache writes require an unambiguous TTL breakdown")
    if (
        any(type(x) is not int or x < 0 for x in (n, read, out, *writes.values()))
        or read + total > n
        or u["total_tokens"] != n + out
    ):
        raise ValueError("Inconsistent provider receipt")
    return dict(
        uncached_input_tokens=n - read - total,
        cached_read_tokens=read,
        cache_write_by_ttl=dict(writes),
        output_tokens=out,
    )


def charge(q, prices, fee=0):
    """Partition inputs once. Uncached counterfactual is diagnostic, never a second credit."""
    w = {"5m": q["write_5m"], "1h": q["write_1h"]}
    unspecified = q.get("write_unspecified", 0)
    if unspecified and prices["basis"] != "raw_tokens":
        raise ValueError("Unknown TTL cannot be priced")
    u = dict(
        uncached_input_tokens=q["ordinary"],
        cached_read_tokens=q["read"],
        cache_write_by_ttl=w,
        output_tokens=q["output"],
    )
    if (
        any(type(v) is not int or v < 0 for v in (q["ordinary"], q["read"], *w.values(), q["output"]))
        or type(fee) not in (int, float)
        or not math.isfinite(fee)
        or fee < 0
    ):
        raise ValueError("Invalid live usage or task fees")
    value, _, _ = event_monetary_cost(u, price_card(prices))
    if value is None or not math.isfinite(value) or value < 0:
        raise ValueError("Unpriced resource event")
    cold = (
        (q["ordinary"] + q["read"] + sum(w.values())) * prices["ordinary"] + q["output"] * prices["output"]
    ) / prices["divisor"]
    return dict(
        **{k: q[k] for k in ("ordinary", "read", "write_5m", "write_1h", "output")},
        write=sum(w.values()) + unspecified,
        **({"write_unspecified": unspecified} if unspecified else {}),
        cost=round(value + fee + unspecified, 9),
        cache_credit=round(cold - value, 9),
        meter=prices["basis"],
        resource_unit="byte" if prices["basis"] == "virtual_prefix_byte" else "token",
    )


class TokenCache:
    """Automatic reads and explicit page policies share the provider's quantity contract."""

    quality_risks = ("lost_input", "cross_domain_reuse")
    interactions = ("content_before_cache", "03_before_10")

    @staticmethod
    def is_applicable(meta, host):
        return not meta.get("prefix_meter") or not getattr(host, "prefix_tariff", False)

    @staticmethod
    def estimate_resources(row, content, cache):
        from .cache_economics import quantities

        return quantities(row, content, cache)

    apply = staticmethod(apply_ordered_actions)

    @staticmethod
    def measure_resources(receipts):
        q = Counter()
        for r in receipts:
            u = r["usage"]
            w = u["cache_write_by_ttl"]
            if (
                set(u)
                != {"uncached_input_tokens", "cached_read_tokens", "cache_write_by_ttl", "output_tokens"}
                or not isinstance(w, dict)
                or set(w) - {"5m", "1h", "unspecified"}
                or any(
                    type(n) is not int or n < 0
                    for n in (
                        u["uncached_input_tokens"],
                        u["cached_read_tokens"],
                        *w.values(),
                        u["output_tokens"],
                    )
                )
            ):
                raise ValueError("Invalid live usage")
            q.update(
                ordinary=u["uncached_input_tokens"],
                read=u["cached_read_tokens"],
                write_5m=w.get("5m", 0),
                write_1h=w.get("1h", 0),
                write_unspecified=w.get("unspecified", 0),
                output=u["output_tokens"],
            )
        return q


class SessionCache:
    """One task-local idle window, billed by prefix bytes at the host business clock."""

    quality_risks = ("cross_domain_reuse", "expired_prefix")
    interactions = ("03_write_or_direct", "10_only_for_writing_classes")
    apply = staticmethod(apply_ordered_actions)

    @staticmethod
    def is_applicable(meta, host):
        return bool(meta.get("prefix_meter") and getattr(host, "prefix_tariff", False))

    @staticmethod
    def estimate_resources(row, content, cache):
        if content != "00":
            raise ValueError("Session tariffs require the actual post-transform prefix")
        return replay(row["window"], cache)

    @staticmethod
    def measure_resources(receipts):
        events = []
        policy = session = None
        for r in receipts:
            e = r.get("prefix")
            if not e or not e.get("key") or not e.get("session") or e["policy"] not in TTL:
                raise ValueError("Missing host prefix observation")
            if policy is None:
                policy, session = e["policy"], e["session"]
            at, size = e["seconds"], e["bytes"]
            if (
                type(at) not in (int, float)
                or not math.isfinite(at)
                or at < 0
                or type(size) is not int
                or size <= 0
                or (events and at < events[-1][0])
                or e["policy"] != policy
                or e["session"] != session
            ):
                raise ValueError("Invalid host clock, prefix or session policy")
            events.append((at, e["key"], size))
        return partition(replay(dict(arrivals=events), policy), policy)


def partition(quantities, policy):
    q = Counter(quantities)
    q["write_5m"] = q["write"] if policy == "5m" else 0
    q["write_1h"] = q["write"] if policy == "1h" else 0
    if q["write"] != q["write_5m"] + q["write_1h"]:
        raise ValueError("Cannot write in direct mode")
    return q


def environment_prices(meta, host, api):
    if api["basis"] == "raw_tokens":
        return api
    if SessionCache.is_applicable(meta, host):
        m = meta["prefix_meter"]
        return dict(**rates_for(m), provider=api, options=m["options"], prefix=m["prefix"])
    unit = getattr(host, "operation_unit", None)
    if unit is not None:
        if unit not in OPERATIONS:
            raise ValueError("Unknown operation meter")
        return dict(basis=unit, currency=None, provider=api)
    return api


def method(prices):
    if prices["basis"] == "virtual_prefix_byte":
        return SessionCache
    if prices["basis"] in ("proxy", "configured_scenario", "raw_tokens") or prices["basis"] in OPERATIONS:
        return TokenCache
    raise ValueError("Unsupported billing basis")


def bill(receipts, prices, fee, events=()):
    if not receipts:
        raise ValueError("Missing calls")
    model = method(prices)
    if prices["basis"] in OPERATIONS:
        unit = prices["basis"]
        if fee or not isinstance(events, list) or any(x != unit for x in events):
            raise ValueError("Missing or mixed host counters")
        if unit == "upstream_calls" and len(events) != len(receipts):
            raise ValueError("Host call count differs from receipts")
        return dict(
            ordinary=len(events),
            read=0,
            write=0,
            write_5m=0,
            write_1h=0,
            output=0,
            meter=unit,
            resource_unit=unit,
            cache_credit=0,
            cost=len(events),
            provider=charge(TokenCache.measure_resources(receipts), prices["provider"]),
            changed=sum(r["original"] != r["sent"] for r in receipts),
        )
    # The host fee is still recorded separately and never becomes a token count.
    if prices["basis"] == "raw_tokens":
        if type(fee) not in (float, int) or not math.isfinite(fee) or fee < 0:
            raise ValueError("Invalid host fee")
        fee = 0
    primary = charge(model.measure_resources(receipts), prices, fee)
    if prices.get("route"):
        if model is not TokenCache:
            raise ValueError("Route needs token pricing")
        card = prices["route"]
        costs = []
        for r in receipts:
            switched = "22" in (r.get("http") or {}).get("applied", [])
            key = "target_model" if switched else "source_model"
            if r.get("served_model") != card["match"][key]:
                raise ValueError("Returned model differs from the approved route")
            costs.append(charge(model.measure_resources([r]), card["prices"] if switched else prices))
        primary["cost"] = round(sum(c["cost"] for c in costs) + fee, 9)
        primary["cache_credit"] = round(sum(c["cache_credit"] for c in costs), 9)
    primary["changed"] = sum(r["original"] != r["sent"] for r in receipts)
    if model is SessionCache:
        if fee or receipts[0]["prefix"]["policy"] not in prices["options"]:
            raise ValueError("Unsupported prefix tariff or mixed fee units")
        primary["provider"] = charge(TokenCache.measure_resources(receipts), prices["provider"])
        primary["control_changes"] = sum(r["prefix"]["policy"] != "5m" for r in receipts)
    return primary


def verify_policy(rows, contract, runtime):
    """Bind the host observation to the ordered policy, including the existing 5m baseline."""
    if method(contract["prices"]) is not SessionCache:
        return
    for r in rows:
        for receipt in r["receipts"]:
            e = receipt["prefix"]
            actions = runtime["ordered_actions"] if r["arm"] == "candidate" else contract["baseline_actions"]
            policy = (
                session_choice(actions, e["session"])
                if r["arm"] == "candidate"
                else contract["session_cache"]
            )
            controls = dict(
                cache_disabled=False,
                cache_actions=[a for a in actions if a["action_id"] in ("03", "10")],
                session_cache=policy,
            )
            if policy != e["policy"] or digest(controls) != receipt["controls"]:
                raise ValueError("Host prefix policy differs from reviewed action")
