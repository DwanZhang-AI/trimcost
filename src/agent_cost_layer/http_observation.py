"""Observe provider receipts without delaying or changing the response stream."""

import json
import math

from .batch import _prices, price_card
from .cost import event_monetary_cost, normalize_usage_raw
from .http_quality import invalid_output


def prices_by_model(cards):
    if not cards:
        return {}
    result = {}
    for model, card in cards.items():
        p = _prices({"pricing": card}, [])
        if p["basis"] != "configured_scenario":
            raise ValueError("Incomplete online model price card")
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in (p["ordinary"], p["read"], p["output"], *p["write"].values())
        ):
            raise ValueError("Invalid price")
        result[model] = p
    if len({p["currency"] for p in result.values()}) != 1:
        raise ValueError("Use the same currency for all routes")
    return result


def receipt_cost(usage, prices):
    """Incomplete receipts must never look like a zero-cost request."""
    if not isinstance(usage, dict):
        return None
    try:
        inp = usage.get("input_tokens", usage.get("prompt_tokens"))
        out = usage.get("output_tokens", usage.get("completion_tokens"))
        if any(type(n) is not int or n < 0 for n in (inp, out)):
            return None
        counters = normalize_usage_raw(usage)
        if any(
            not math.isfinite(v) or v < 0 or not v.is_integer()
            for v in (
                counters["uncached_input_tokens"],
                counters["cached_read_tokens"],
                counters["output_tokens"],
            )
        ):
            return None
        creation = usage.get("cache_creation")
        writes = counters["cache_write_by_ttl"]
        if creation:
            writes = {
                "5m": creation.get("ephemeral_5m_input_tokens", 0),
                "1h": creation.get("ephemeral_1h_input_tokens", 0),
            }
            if sum(writes.values()) != usage.get("cache_creation_input_tokens", 0):
                return None
        if any(v < 0 or not math.isfinite(v) or v != int(v) for v in writes.values()):
            return None
        total = (counters["uncached_input_tokens"] + counters["cached_read_tokens"]
                 + sum(writes.values()) + counters["output_tokens"])
        if usage.get("total_tokens", total) != total:
            return None
        if prices["basis"] == "raw_tokens":
            return total
        if set(writes) - {"5m", "1h"}:
            return None
        counters["cache_write_by_ttl"] = writes
        value, _, _ = event_monetary_cost(counters, price_card(prices))
        return value if value is not None and math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None


class ResponseMeter:
    """A bounded JSON body or one incomplete SSE line. Never retain a transcript."""

    def __init__(self, headers, expect_object=False):
        mime = headers.get("content-type", "").lower()
        self.stream = "text/event-stream" in mime
        self.readable = (self.stream or "json" in mime) and headers.get(
            "content-encoding", "identity"
        ) == "identity"
        self.expect_object = expect_object
        self.pending = bytearray()
        self.usage = {}
        self.model = None
        self.critical = False
        self.complete = False

    def feed(self, part):
        if not self.readable:
            return
        self.pending.extend(part)
        if self.stream:
            *lines, tail = self.pending.split(b"\n")
            self.pending = tail
            for line in lines:
                self.event(line)
        if len(self.pending) > 1024 * 1024:
            self.readable = False
            self.pending.clear()

    def event(self, line):
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.complete = True
            return
        try:
            self.consume(json.loads(data))
        except (ValueError, TypeError, AttributeError, RecursionError):
            self.critical = True

    def consume(self, item):
        kind = item.get("type")
        payload = item.get("response") or item.get("message") or item
        if isinstance(payload.get("usage"), dict):
            self.usage.update(payload["usage"])
        if isinstance(payload.get("model"), str):
            self.model = payload["model"]
        self.complete |= kind in ("message_stop", "response.completed")
        self.critical |= bool(
            kind in ("response.incomplete", "response.failed", "error")
            or payload.get("error")
            or (isinstance(item.get("delta"), dict) and item["delta"].get("stop_reason") == "max_tokens")
            or any(c.get("finish_reason") == "length" for c in payload.get("choices", []))
        )

    def finish(self, model, cards, *, raw=False):
        if not self.readable:
            return None, False, False
        if self.stream:
            self.event(self.pending)
        else:
            try:
                self.consume(json.loads(self.pending))
                self.critical |= invalid_output(self.pending, self.expect_object)
            except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
                self.critical = True
        prices = cards.get(self.model or model) if cards else _prices({"pricing": None}, [])
        if raw:
            from .objectives import raw_prices
            prices = raw_prices()
        charge = receipt_cost(self.usage, prices) if prices else None
        return charge, self.critical, self.stream and not self.complete
