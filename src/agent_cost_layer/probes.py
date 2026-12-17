"""Bounded trials for actions whose counterfactual cost needs a live execution."""

from __future__ import annotations

import json
import re
from .util import digest

HOST = {"18": "versioned_read", "19": "authorized_field", "20": "independent_reads", "21": "completion_event"}
WIRE = {"12": "tool_directory", "15": "current_only", "23": "output_contract"}
OPERATIONS = {"upstream_calls", "starts", "read_starts", "read_roundtrips", "polls"}
KINDS = {**HOST, **WIRE, "03": "routing_key"}


def specs(ids):
    ordered = [i for i in KINDS if i in ids]
    if list(ids) != ordered or not ordered:
        raise ValueError("Invalid execution sequence")
    return [dict(action_id=i, params={"trial_handler": KINDS[i]}) for i in ordered]


def host_capabilities(runner):
    declared = frozenset(getattr(runner, "host_handlers", ()))
    if not declared <= HOST.keys() or not declared <= set(getattr(runner, "trial_handlers", ())):
        raise ValueError("Invalid host capability declaration")
    return declared


def split_policy(policy, authorized=()):
    """Only the trusted scheduler can bind host operations, before starting a proxy."""
    from .http_proxy import policy_document

    spec = policy_document(policy)
    actions = spec["ordered_actions"]
    ids = tuple(a["action_id"] for a in actions if a["action_id"] in HOST)
    if not ids:
        return (), spec
    if (not set(ids) <= set(authorized) or actions[:len(ids)] != specs(ids)
            or spec["trigger"] not in (None, {}, {"match": {}})):
        raise ValueError("Unauthorized or incorrectly ordered host policy")
    wire = actions[len(ids):]
    if any(a["action_id"] == "00" for a in wire):
        raise ValueError("Unexpected passthrough in host policy")
    return ids, dict(spec, ordered_actions=wire) if wire else policy_document(None)


def valid_wire_hits(proof):
    expected, applied = proof["expected"], proof["applied"]
    return (
        isinstance(applied, list)
        and applied == [i for i in expected if i != "00" and i in applied]
        and proof["cache_key"] == ("03" in applied)
        and proof["changed"] == bool(set(applied) - {"03"})
        and (proof["sent"] != proof["original"]) == bool(applied)
    )


def joint_hit(ids, effects, proof):
    """One task must witness all host effects and one complete wire application."""
    if set(effects) != set(ids) or any(type(n) is not int or n <= 0 for n in effects.values()):
        return False
    expected = proof["expected"]
    if expected == ["00"]:
        return bool(ids) and not proof["applied"]
    return bool(expected) and proof["applied"] == expected


def execution_scope(orch, actions):
    ids = [a["action_id"] for a in actions if "trial_handler" in a.get("params", {})]
    if not ids:
        return {}
    runner = orch.environment.host if orch.environment else orch.trial_runner
    if getattr(runner, "http_only", False):
        split_policy(dict(ordered_actions=actions), host_capabilities(runner) if orch.environment else ())
    if not set(ids) <= set(getattr(runner, "trial_handlers", ())):
        raise ValueError("Trial capability unavailable at build time")
    return dict(
        test_handlers={i: KINDS[i] for i in ids},
        scope_of_handlers="sandbox execution only. routing_key sets prompt_cache_key only. "
        "No guarantee of provider caching, TTL, reads or reduced cost.",
    )


def available(orch, summary):
    runner = orch.environment.host if orch.environment else orch.trial_runner
    declared = set(getattr(runner, "trial_handlers", ()))
    if not orch.environment:
        declared -= HOST.keys()
    ids = {o["action_id"] for o in summary["opportunities"] if o["capability"] != "unsupported"}
    if summary["prices"]["basis"] == "virtual_prefix_byte":
        return []
    if getattr(runner, "http_profile", None):
        declared -= HOST.keys() - host_capabilities(runner)
        if summary["prices"]["basis"] == "raw_tokens":
            ids.discard("03")
        flags = runner.http_profile
        ids.update(i for i, k in [("15", "history"), ("12", "directory"), ("23", "output")] if flags[k])
        if flags["history"]:
            declared.add("15")
        if flags.get("cap"):
            ids.add("23")
        if flags.get("route"):
            return ["22", *(k for k in KINDS if k in ids & declared)]
    if not getattr(runner, "http_only", False) and not summary["totals"].get("missing_timing"):
        ids.discard("03")
    if "15" in summary["measurable_content"]:
        ids.discard("15")
    return [k for k in KINDS if k in ids & declared]


def proposals(orch, summary, direct, caps):
    from .actions import validate_action_composition

    ids = available(orch, summary)
    groups = ([ids] if len(ids) > 1 else []) + [[a] for a in ids]
    for group in groups:
        actions = specs(group)
        if not validate_action_composition(actions, available_capabilities=caps)["valid"]:
            continue
        yield dict(
            plan="+".join(group) + "|live",
            content="00",
            cache=direct,
            actions=actions,
            cost=None,
            changed_calls=None,
            lost=0,
            probe_only=True,
            live_actions=group,
            eligible=True,
            effect=digest(actions),
        )


def _directory(text):
    # Only a declared read-only JSON directory is compressible. Preserve all names.
    for marker in ("Available report tools: ", "Tool directory: "):
        a, sep, b = text.partition(marker)
        if not sep:
            continue
        try:
            items, end = json.JSONDecoder().raw_decode(b)
        except ValueError:
            continue
        if (
            not isinstance(items, list)
            or len(items) < 3
            or not all(
                isinstance(t, dict)
                and re.fullmatch(r"read_[a-z_]+", str(t.get("name", "")))
                and isinstance(t.get("description"), str)
                and "read-only" in t["description"].lower()
                for t in items
            )
        ):
            continue
        names = [t["name"] for t in items]
        # A named read is already resolved by the host. Only its result is needed downstream.
        return a + sep + ", ".join(names) + b[end:]
    return text


def apply_wire(req, action):
    """Restrict rewrites to the supplied online contract. No examples or historical answers."""
    msgs = req.get("input")
    if not isinstance(msgs, list) or len(msgs) < 2 or not all(isinstance(m, dict) for m in msgs):
        return
    first = msgs[0]
    system = first.get("content")
    last = msgs[-1].get("content")
    if (
        first.get("role") != "system"
        or msgs[-1].get("role") != "user"
        or not isinstance(system, str)
        or not isinstance(last, str)
    ):
        return
    if action == "12":
        first["content"] = _directory(system)
    elif (
        action == "15"
        and req.get("_history_optional") is True
        and len(msgs) == 3
        and msgs[1].get("role") == "user"
    ):
        prior = msgs[1].get("content")
        if (
            isinstance(prior, str)
            and prior.startswith("Earlier report: ")
            and "Current report: " in system
            and re.fullmatch(r"Look up [^\n]+ in the current report\.", last)
        ):
            req["input"] = [first, msgs[-1]]
    elif action == "23":
        if "json" in system.lower() and "export" in system.lower() and not req.get("text"):
            first["content"] = (
                system.replace(
                    "The usual dashboard presentation style is Markdown, including fenced blocks for records.",
                    "Use raw JSON only.",
                )
                + " Return one bare JSON object without Markdown."
            )
            req["text"] = {"format": {"type": "json_object"}}
        elif (
            "receipt" in system.lower()
            and "audit" not in system.lower()
            and "audit" not in last.lower()
            and (
                "optional" in system.lower()
                or "standard" in system.lower()
                or "explanation" in system.lower()
            )
        ):
            first["content"] = system + " Omit optional explanations. Preserve all mandatory lines."


def project_wire(body, transformed):
    keys = set(body) | {"prompt_cache_key"}
    if "23" in transformed.metadata.get("trial_handlers", []):
        keys.add("text")
    return {k: v for k, v in transformed.request.items() if k in keys}


def check_trial(rows, selected, runtime):
    if not selected.get("live_actions"):
        return
    from .http_search import canonical

    if canonical(selected) != runtime["ordered_actions"]:
        raise ValueError("Trial handlers differ from the signed policy")
    ids = set(selected["live_actions"])
    for row in rows:
        if not row.get("receipts"):
            raise ValueError("Live test requires upstream receipts")
        allowed = ids if row["arm"] == "candidate" else set()
        if not set(row.get("effects", {})) <= allowed & HOST.keys():
            raise ValueError("Undeclared host action")
        if row.get("trial_probe") is not True and "http_content" not in selected:
            raise ValueError("Missing execution check")
