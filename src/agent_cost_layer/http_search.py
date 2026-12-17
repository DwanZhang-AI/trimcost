"""Bounded HTTP experiments. Build content-only, key-only and joint arms before scoring."""

from copy import deepcopy
from itertools import combinations
from .actions import validate_action_composition
from .context_management import BUDGET, history_patch, guard
from .util import digest
from .probes import HOST, specs, apply_wire


def profile(requests, matched=None):
    # Only aggregate preconditions from raw requests, never outputs or historical cache logs.
    items = ((tid, b) for tid, calls in requests.items() for b, _ in calls)
    counts = dict(history=0, output=0, directory=0, key=0)
    for tid, req in items:
        counts["key"] += int(not req.get("prompt_cache_key"))
        for name, fn in [
            ("history", lambda x: history_patch(x, BUDGET)),
            ("output", lambda x: apply_wire(x, "23")),
            ("directory", lambda x: apply_wire(x, "12")),
        ]:
            out = deepcopy(req)
            fn(out)
            if out != req and guard(req, out):
                counts[name] += 1
                if matched is not None:
                    code = {"history": "15", "output": "23", "directory": "12"}[name]
                    matched.setdefault(code, set()).add(tid)
    return counts


def canonical(p):
    from .projections import actions_for

    label = p.get("http_content")
    if label is None:
        return specs(p["live_actions"])
    parts = label.split("+") if label else []
    out = []
    for part in parts:
        if part == "22":
            from .http_controls import validate_route

            out.append(dict(action_id="22", params=validate_route(p["route"])))
        elif part.startswith("23@"):
            limit = int(part[3:])
            if limit <= 0:
                raise ValueError("Invalid output budget")
            out.append(dict(action_id="23", params={"max_output_tokens": limit}))
        elif part == "15":
            out.append(dict(action_id="15", params=dict(BUDGET)))
        elif part in HOST or part in ("12", "23", "03"):
            out += specs([part])
        elif part in ("09", "13", "13@128", "13@160"):
            out += actions_for(part, "automatic", p["http_table"])
        else:
            raise ValueError("Unknown HTTP content action")
    if [x["action_id"] for x in out] != p["live_actions"] or p["plan"] != label + "|live":
        raise ValueError("HTTP plan differs from its executable components")
    return out


def menu(plans, runner, ids, table, caps, direct, *, hosts=(), raw=False):
    flags = runner.http_profile
    allowed = set(runner.trial_handlers)
    content = {}
    stress = {}
    for p in plans:
        if not p["eligible"] or "15" in p["content"] or p["content"] == "00":
            continue
        content.setdefault(p["effect"], (p["content"], round(p["cost"], 4)))
        stress[p["content"]] = {
            k: v
            for k, v in p.get("cache_test", {}).items()
            if k in ("net", "old_credit", "new_credit", "retained", "switch_net", "passed")
        }
    labels = dict(content.values())
    if flags["history"] and caps.get("history_edit") != "unsupported":
        labels["15"] = None
        if "13" in labels:
            labels["13+15"] = None
    for i, flag in (("12", "directory"), ("23", "output")):
        if i in allowed and flags[flag]:
            labels[i] = None
    # Keep distinct content families and parameters. Two edits plus an optional key
    # bounds the search without assuming that their individual savings are additive.
    for left, right in combinations(sorted(k for k in labels if "+" not in k), 2):
        a, b = left.split("@")[0], right.split("@")[0]
        if a == b or not {a, b} <= {"12", "13", "15", "23"}:
            continue
        labels[left + "+" + right] = None
    if flags.get("route"):
        labels["22"] = None
    if flags.get("cap"):
        labels[f"23@{runner.output_limit}"] = None
    singles = [k for k in labels if "+" not in k]
    enabled = sorted(set(hosts) & allowed & set(ids) & HOST.keys())
    for i, aid in enumerate(enabled):
        labels[aid] = None
        for other in singles + enabled[i+1:]:
            labels[aid + "+" + other] = None
    key = not raw and "03" in allowed and flags["key"] and direct == "automatic"
    if key:
        for name, cost in list(labels.items()):
            labels[name + "+03"] = cost
        if labels or "03" in ids:
            labels["03"] = None
    result = []
    for label, hint in labels.items():
        codes = [v.partition("@")[0] for v in label.split("+")]
        row = dict(
            plan=label + "|live",
            http_content=label,
            http_table=table,
            live_actions=codes,
            content="00",
            cache=direct,
            changed_calls=None,
            cost=None,
            lost=0,
            probe_only=True,
            eligible=True,
            content_estimate=hint,
        )
        if "22" in codes:
            row["route"] = runner.http_route["match"]
        if label in stress:
            row["warm_switch"] = stress[label]
        actions = canonical(row)
        if not validate_action_composition(actions, available_capabilities=caps)["valid"]:
            continue
        row.update(actions=actions, effect=digest(actions))
        result.append(row)
    return result


def sibling(name):
    s = name.partition("|")[0]
    if s == "03":
        return None
    return (s[:-3] if s.endswith("+03") else s + "+03") + "|live"


def control_step(viable, trials):
    """Only an outstanding content control is mandatory when alternatives exist."""
    if not trials:
        return None, None
    plans = {p["plan"] for p in viable}
    other = sibling(trials[-1]["plan"])
    if other in plans and "+03|" in trials[-1]["plan"]:
        return other, None
    if plans == {"03|live"} and any("+03|" in r["plan"] and r["metrics"]["passed"] for r in trials):
        if redundant_key_control(trials):
            return None, "no_incremental_cache_gain"
        return "03|live", None
    return None, None


def redundant_key_control(trials):
    """A local stopping rule for the first matched pair, never a global cache verdict."""
    if len(trials) != 2:
        return False
    tested = {r["plan"]: r["metrics"] for r in trials}
    name = next((p for p in tested if p.endswith("+03|live")), None)
    if not name or sibling(name) not in tested:
        return False
    joint, content = tested[name], tested[sibling(name)]
    if not all(
        m["passed"] and m["checks"].get("executed") and not m["regressions"] for m in (joint, content)
    ):
        return False
    if joint["scope"] not in ("task_success", "fixed_turn_reference_match"):
        return False
    if joint["meter"] not in ("proxy", "configured_scenario"):
        return False
    if any(joint[k] != content[k] for k in ("scope", "meter", "n", "overhead")):
        return False
    hits = joint.get("action_hits", {})
    if not hits.get("03") or not content.get("action_hits"):
        return False
    if {k: v for k, v in hits.items() if k != "03"} != content["action_hits"]:
        return False
    metric = "successes" if joint["scope"] == "task_success" else "matched"
    a, b = content["candidate"], joint["candidate"]
    if (
        a.get(metric) is None
        or a[metric] != b.get(metric)
        or a.get("critical_errors") != b.get("critical_errors")
    ):
        return False
    # Compare candidate J, not rewards against two different direct runs.
    # A positive signal on any dimension still warrants a key-only trial.
    if any(arm.get(k) is None for arm in (a, b) for k in ("J", "cost", "cache_credit", "read")):
        return False
    return (
        b["J"] >= a["J"]
        and b["cost"] >= a["cost"]
        and b["read"] <= a["read"]
        and b["cache_credit"] <= a["cache_credit"]
    )


def shortlist(viable, trials, slots=None):
    """Same menu for the decision hub and optimizer, including on the final round."""
    tried = {r["plan"] for r in trials}
    available = {p["plan"] for p in viable}
    choices = []
    for p in viable:
        name = p["plan"]
        if name in tried:
            continue
        if "+03|" in name and sibling(name) not in tried:
            if slots == 1 or sibling(name) not in available:
                continue
        choices.append(p)
    if not trials:
        return [p for p in choices if p["plan"] != "03|live"] or choices
    control, stop = control_step(choices, trials)
    if stop:
        return []
    if control:
        return [p for p in choices if p["plan"] == control]
    # A redundant key rules out the single-key probe, not unrelated hypotheses.
    if len(choices) > 1 and any(p["plan"] == "03|live" for p in choices):
        # Single-key attribution needs a positive signal: cheaper J or additional reads.
        signal = any(
            a["matched"] and ((a["added_saving_j"] or 0) > 0 or a["read_delta"] > 0 or a["credit_delta"] > 0)
            for a in ablations(trials)
        )
        if not signal:
            choices = [p for p in choices if p["plan"] != "03|live"]
    return choices


def hits(rows):
    from collections import Counter

    seen = Counter()
    for r in rows:
        if r["arm"] != "candidate":
            continue
        seen.update(r.get("effects", {}))
        for receipt in r.get("receipts", []):
            proof = receipt.get("http")
            if proof:
                seen.update(proof.get("applied", []))
    return dict(seen)


def ablations(rounds):
    """Same-batch contrasts. Interaction uses the joint arm's paired direct reference."""
    index = {r["plan"]: r.get("metrics", r) for r in rounds}
    rows = []
    for plan, joint in index.items():
        if "+03|" not in plan:
            continue
        content = index.get(sibling(plan))
        if not content:
            continue
        key = index.get("03|live")
        if any(
            (m["n"], m["scope"], m["meter"]) != (joint["n"], joint["scope"], joint["meter"])
            for m in (content, key)
            if m
        ):
            raise ValueError("Cannot compare different scopes, cohorts or prices")

        def executed(m):
            return m and m["checks"].get("executed", False)

        a, b = content["candidate"], joint["candidate"]
        cold = a["cost"] + a["cache_credit"] - b["cost"] - b["cache_credit"]
        credit = b["cache_credit"] - a["cache_credit"]
        matched = bool(executed(content) and executed(joint))
        base = joint["baseline"]["J"]
        delta = a["J"] - b["J"] if matched and a["J"] is not None and b["J"] is not None else None
        key_j = key["candidate"]["J"] if executed(key) else None
        interaction = None if delta is None or key_j is None or base is None else delta - (base - key_j)
        rows.append(
            dict(
                joint=plan,
                control=sibling(plan),
                matched=matched,
                eligible=joint["passed"],
                content_j=a["J"],
                joint_j=b["J"],
                key_j=key_j,
                direct_j=base,
                added_saving_j=delta,
                interaction_j=interaction,
                cold_delta=round(cold, 9) if matched else None,
                credit_delta=round(credit, 9) if matched else None,
                read_delta=b["read"] - a["read"] if matched else None,
            )
        )
    return rows
