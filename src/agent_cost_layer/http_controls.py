"""Controls visible to the proxy. Never accept routing or price overrides from a client."""

from __future__ import annotations
import json
import math
import re
from .actions import count_text_tokens
from .context_management import question, messages, EXACT


def validate_route(spec):
    if not isinstance(spec, dict) or set(spec) != {"source_model", "target_model", "max_input_tokens"}:
        raise ValueError("Route needs one explicit source, one target and an input limit")
    if any(not isinstance(spec[k], str) or not spec[k].strip() for k in ("source_model", "target_model")):
        raise ValueError("Missing route model")
    if (
        spec["source_model"] == spec["target_model"]
        or type(spec["max_input_tokens"]) is not int
        or spec["max_input_tokens"] <= 0
    ):
        raise ValueError("Invalid model switch")
    return spec


def route_prices(prices, route):
    if not route:
        return prices
    from .batch import _prices

    if set(route) != {"match", "pricing"}:
        raise ValueError("Supply match and pricing for a model route")
    match = validate_route(route["match"])
    if prices["basis"] == "raw_tokens":
        return dict(prices, route=dict(match=match, prices=dict(prices)))
    target = _prices({"pricing": route["pricing"]}, [])
    if (
        prices["basis"] != "configured_scenario"
        or target["currency"] != prices["currency"]
        or not target["currency"]
    ):
        raise ValueError("Routing needs complete price cards in a common currency")
    for p in (prices, target):
        if not all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for v in (p["ordinary"], p["read"], p["output"], *p["write"].values())
        ):
            raise ValueError("Invalid price for routing")
    return dict(prices, route=dict(match=match, prices=target))


def simple_request(req):
    if any(
        req.get(k)
        for k in (
            "stream",
            "tools",
            "previous_response_id",
            "reasoning",
            "thinking",
            "conversation",
            "tool_choice",
            "response_format",
            "text",
            "prompt_cache_key",
        )
    ):
        return False
    if isinstance(req.get("input"), str):
        text = req["input"]
    else:
        seq = messages(req)
        if not seq or any(
            m.get("role") not in ("system", "developer", "user") or not isinstance(m.get("content"), str)
            for m in seq
        ):
            return False
        if sum(m.get("role") == "user" for m in seq) != 1:
            return False
        text = question(req)
    full = json.dumps(req, ensure_ascii=False)
    return (
        bool(text.strip())
        and not EXACT.search(full)
        and not re.search(
            r"\b(reasoning|dispute|conflict|exception|medical|legal|audit|signature|diagnos\w*)\b|争议|审计|医疗|法律",
            full,
            re.I,
        )
    )


def route_model(req, spec):
    if (
        req.get("model") == spec["source_model"]
        and simple_request(req)
        and count_text_tokens(json.dumps(req, ensure_ascii=False)) <= spec["max_input_tokens"]
    ):
        return dict(req, model=spec["target_model"])
    return req


def cap_output(req, suffix, limit):
    if not simple_request(req):
        return req
    if suffix == "/responses":
        key = "max_output_tokens"
    elif suffix == "/messages" or "max_tokens" in req:
        key = "max_tokens"
    else:
        key = "max_completion_tokens"
    if type(req.get(key)) is int and req[key] > limit:
        return dict(req, **{key: limit})
    return req


def bind_controls(runner, requests, settings):
    """Attach only provider-approved options. The historical output isn't a routing signal."""
    from .http_search import profile

    controls = settings or {}
    if set(controls) - {"route", "max_output_tokens"}:
        raise ValueError("Unknown HTTP admission setting")
    runner.http_matches = {}
    runner.http_profile = profile(requests, runner.http_matches)
    option = controls.get("route")
    if option:
        spec = validate_route(option["match"])
        if any(body.get("model") != spec["source_model"] for seq in requests.values() for body, _ in seq):
            raise ValueError("Unexpected original model")
        runner.http_route = option
        matched = [tid for tid, seq in requests.items() for body, _ in seq if route_model(body, spec) != body]
        runner.http_profile["route"] = len(matched)
        runner.http_matches["22"] = set(matched)
    if "max_output_tokens" in controls:
        value = controls["max_output_tokens"]
        if type(value) is not int or value < 1:
            raise ValueError("Expected a positive integer output budget")
        runner.output_limit = value
        matched = [
            tid
            for tid, seq in requests.items()
            for body, _ in seq
            if cap_output(body, "/responses", value) != body
        ]
        runner.http_profile["cap"] = len(matched)
        runner.http_matches.setdefault("23", set()).update(matched)
