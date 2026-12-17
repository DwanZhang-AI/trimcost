"""Explicit session cache contracts. The optimizer sees class, time and sizes, never receipts."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import json
import math
import re

from .actions import cache_domain
from .batch import _cost

TTL = {"direct": 0, "5m": 300, "1h": 3600}


def project_windows(tasks, rows, meter):
    """Count UTF-8 bytes of exact, request-visible prefixes. Isolate every task and domain."""
    rates = meter["rates"]
    allowed = meter["options"]
    if (not isinstance(meter.get("clock"), str) or not meter["clock"].strip()
            or set(rates) != {"direct", "read", "5m", "1h"} or
            any(type(r) not in (float, int) or not math.isfinite(r) or r < 0 for r in rates.values())
            or not isinstance(allowed, list) or "5m" not in allowed or set(allowed) - TTL.keys()
            or meter["prefix"] not in ("system_text", "before_last_input")):
        raise ValueError("Invalid explicit prefix meter")
    by_id = {t["task_id"]: t for t in tasks}
    identities = defaultdict(dict)
    for req in rows:
        tid = req["task_id"]
        items = req.get("input")
        cls = req.get("session_class")
        if not isinstance(cls, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", cls):
            raise ValueError("Missing or invalid online session class")
        if not isinstance(items, list) or len(items) < 2:
            raise ValueError("Cannot reconstruct the explicit prefix")
        if meter["prefix"] == "system_text":
            if items[0].get("role") != "system" or not isinstance(items[0].get("content"), str):
                raise ValueError("Expected a system message")
            prefix = items[0]["content"]
        else:
            prefix = json.dumps(items[:-1], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if not prefix:
            raise ValueError("Empty billable prefix")
        window = by_id[tid].setdefault("window", dict(session=cls, arrivals=[]))
        if window["session"] != cls:
            raise ValueError("Session class changed within task")
        keys = identities[tid]
        key = keys.setdefault((cache_domain(req), prefix), len(keys))
        at = req.get("business_time_s")
        if at is not None and (type(at) not in (int, float) or not math.isfinite(at) or at < 0):
            raise ValueError("Invalid business clock")
        window["arrivals"].append([at, key, len(prefix.encode("utf-8"))])


def validate_window(window, count):
    if (not isinstance(window, dict) or not isinstance(window.get("session"), str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", window["session"])
            or not isinstance(window.get("arrivals"), list) or len(window["arrivals"]) != count):
        raise ValueError("Incomplete business clock coverage")
    sizes = {}
    for at, key, size in window["arrivals"]:
        if (at is not None and (type(at) not in (int, float) or not math.isfinite(at) or at < 0)
                or type(key) is not int or not 0 <= key < count or type(size) is not int or size <= 0
                or sizes.setdefault(key, size) != size):
            raise ValueError("Invalid explicit prefix observations")


def replay(window, choice):
    """Sliding idle TTL. No speculative reads at the exact expiry boundary."""
    last = {}
    stats = Counter(ordinary=0, read=0, write=0, hit_calls=0, output=0, changed=0, lost=0)
    for at, key, size in sorted(window["arrivals"], key=lambda a: a[0]):
        if choice == "direct":
            stats["ordinary"] += size
        elif key in last and at - last[key] < TTL[choice]:
            stats["read"] += size
            stats["hit_calls"] += 1
        else:
            stats["write"] += size
        last[key] = at
    return stats


def rates_for(meter):
    rates = meter["rates"]
    return dict(basis="virtual_prefix_byte", currency=None, divisor=1, output=0, ordinary=rates["direct"],
                read=rates["read"], write={k: rates[k] for k in ("5m", "1h")})


def price(stats, choice, rates):
    # Add the rounded per-task Cost Law results without order-dependent float error.
    return Decimal(str(_cost(stats, stats, "5m" if choice == "direct" else choice, rates)))


def actions_for_session(rules):
    # A missing or unseen class must preserve the host's configured policy.
    actions = [dict(action_id="03", params={"write_by_session": {k: v != "direct" for k, v in rules.items()}})]
    if "1h" in rules.values():
        actions.append(dict(action_id="10", params={"ttl_by_session": {k: v for k, v in rules.items()
                                                                     if v != "direct"}}))
    return actions


def session_choice(actions, session):
    write = actions[0]["params"]["write_by_session"].get(session)
    if write is None:
        return None
    if not write:
        return "direct"
    return actions[1]["params"]["ttl_by_session"][session] if len(actions) > 1 else "5m"


def compare_windows(rows, meter, caps, min_ratio):
    rates = rates_for(meter)
    if any(t is None for r in rows for t, _, _ in r["window"]["arrivals"]):
        return None, []
    options = [o for o in meter["options"] if o != "1h" or caps.get("explicit_cache_ttl") != "unsupported"]
    totals = defaultdict(Counter)
    for row in rows:
        w = row["window"]
        for opt in options:
            totals[w["session"]][opt] += price(replay(w, opt), opt, rates)
    baseline = float(sum(v["5m"] for v in totals.values()))
    base = dict(reference="5m", current_known=True, cost=baseline, prices=rates,
                clock=meter["clock"], class_costs={k:{o:float(x) for o,x in v.items()} for k,v in totals.items()})
    if caps.get("prefix_cache_control") == "unsupported":
        return base, []
    # Independent classes share no state. Sum each class once, avoiding a Cartesian search.
    alternatives = [(o, dict.fromkeys(totals, o)) for o in options]
    mixed = {cls: min(options, key=lambda o:(values[o], o != "5m", o)) for cls, values in totals.items()}
    if len(set(mixed.values())) > 1:
        alternatives.append(("by_class", mixed))
    plans = []
    for name, rules in alternatives:
        cost = float(sum(totals[k][v] for k, v in rules.items()))
        actions = actions_for_session(rules)
        plans.append(dict(plan="00|session/" + name, content="00", cache=name, cost=cost, rules=rules,
                          changed_calls=0, lost=0, actions=actions,
                          eligible=bool(cost < baseline and (baseline-cost)/baseline >= min_ratio)))
    plans.sort(key=lambda p: (p["cost"], len(p["actions"]), len(set(p["rules"].values())), p["plan"]))
    return base, plans
