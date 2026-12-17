"""Guarded extractive context reduction. No generative call, hidden answers or host data."""

from __future__ import annotations
from collections import OrderedDict
import json
import re
import time
from .actions import count_text_tokens
from .util import digest

BUDGET = {"mode": "budgeted", "threshold_tokens": 512, "history_budget": 768, "keep_recent_tool_uses": 1}
EXACT = re.compile(
    r"\b(?:verbatim|exact bytes|raw html|archive|audit|previous report|compare reports|checksum|signature)\b|逐字|原文|审计|归档|签名|校验和",
    re.I,
)


def messages(body):
    seq = body.get("input", body.get("messages", []))
    return seq if isinstance(seq, list) and all(isinstance(m, dict) for m in seq) else []


def question(req):
    seq = messages(req)
    last = next(
        (
            m.get("content")
            for m in reversed(seq)
            if m.get("role") == "user"
            and not (
                isinstance(m.get("content"), list)
                and all(isinstance(c, dict) and c.get("type") == "tool_result" for c in m["content"])
            )
        ),
        "",
    )
    if isinstance(last, list):
        return " ".join(
            c["text"]
            for c in last
            if isinstance(c, dict)
            and c.get("type") in ("text", "input_text")
            and isinstance(c.get("text"), str)
        )
    return last if isinstance(last, str) else ""


def history_patch(req, params):
    """Extractive selection from old tool output, protecting tool pairs and latest evidence."""
    seq = messages(req)
    query = question(req)
    if not query or EXACT.search(query) or req.get("previous_response_id"):
        return
    # An explicitly scoped lookup can discard unrelated fields of a structured old report.
    # Never remove the user event, switch source, or summarize arbitrary user instructions.
    if len(seq) == 3 and [m.get("role") for m in seq] == ["system", "user", "user"]:
        system = seq[0].get("content")
        old = seq[1].get("content")
        match = re.fullmatch(r"Look up ([^\n]{1,128}) in the current report\.", query)
        if (
            match
            and isinstance(old, str)
            and old.startswith("Earlier report: ")
            and isinstance(system, str)
            and "Current report: " in system
            and not re.search(
                r"archive|audit|previous report|history|earlier report|compare reports|checksum|signature|raw html|exact bytes|逐字|原文|审计|归档",
                system,
                re.I,
            )
        ):
            try:
                obj = json.loads(old[len("Earlier report: ") :])
                current = json.loads(system.split("Current report: ", 1)[1])
            except ValueError:
                return

            def rows(d):
                if not isinstance(d, dict) or not isinstance(d.get("records"), list):
                    return []
                records = d["records"]
                if not all(
                    isinstance(row, list) and len(row) == 2 and all(isinstance(v, str) for v in row)
                    for row in records
                ):
                    return []
                return records

            key = match[1]
            prev = rows(obj)
            if prev and sum(r[0] == key for r in rows(current)) == 1 and len(prev) > 1:
                reduced = dict(obj, records=[r for r in prev if r[0] == key])
                # Preserve all non-record fields and any requested key verbatim.
                if len(reduced["records"]) > 1:
                    return
                text = "Earlier report: " + json.dumps(reduced, ensure_ascii=False, separators=(",", ":"))
                if len(text) < len(old):
                    seq[1]["content"] = text
    tools = []
    for m in seq:
        if m.get("role") == "tool":
            tools.append((m, "content"))
        elif m.get("type") == "function_call_output":
            tools.append((m, "output"))
        elif m.get("role") == "user" and isinstance(m.get("content"), list):
            tools.extend(
                (block, "content")
                for block in m["content"]
                if isinstance(block, dict)
                and block.get("type") == "tool_result"
                and not block.get("is_error")
            )
    recent = max(1, int(params.get("keep_recent_tool_uses", 1)))
    old = [(m, k) for m, k in tools[:-recent] if isinstance(m.get(k), str)]
    budget = max(64, int(params.get("history_budget", 768)))
    total = sum(count_text_tokens(m[k]) for m, k in old)
    terms = set(re.findall(r"[\w-]{3,}", query.lower()))
    for m, k in old:
        text = m[k]
        n = count_text_tokens(text)
        if total <= budget or n <= params.get("threshold_tokens", 512) or not terms:
            continue
        if text.lstrip().startswith(("{", "[")) or EXACT.search(text):
            continue
        lines = text.splitlines(keepends=True)
        if len(lines) < 5:
            continue
        # Keep boundary and matching lines, never cut through structured tool IDs or call pairs.
        hits = [
            i for i, line in enumerate(lines) if terms.intersection(re.findall(r"[\w-]{3,}", line.lower()))
        ]
        if not hits:
            continue
        keep = {0, len(lines) - 1} | {i + delta for i in hits for delta in (-1, 0, 1)}
        summary = "".join(
            line if i in keep else "[…]\n" if i - 1 in keep else "" for i, line in enumerate(lines)
        )
        saved = n - count_text_tokens(summary)
        if saved > 0:
            m[k] = summary
            total -= saved


def guard(original, sent, *, layout=False):
    if original == sent:
        return True
    a, b = messages(original), messages(sent)
    if original.get("tools") != sent.get("tools"):
        return False
    if original.get("prompt_cache_key") and original.get("prompt_cache_key") != sent.get("prompt_cache_key"):
        return False

    def refs(seq):
        return [
            (m.get("type"), m.get("call_id"), m.get("tool_call_id"), m.get("tool_calls"))
            for m in seq
            if m.get("call_id") or m.get("tool_call_id") or m.get("tool_calls")
        ]

    if refs(a) != refs(b):
        return False
    if a and a[-1].get("role") == "user" and (not b or b[-1] != a[-1]):
        from .actions import layout_message

        if not layout or not b or len(a) != len(b) or b[-1] != layout_message(a[-1]):
            return False
    if EXACT.search(question(original)) and a != b:
        return False
    return True


class PrefixMemory:
    """Retain only fingerprints and routing hints for authenticated, append-only histories."""

    def __init__(self, capacity=512, ttl=900):
        self.entries = OrderedDict()
        self.capacity = capacity
        self.ttl = ttl

    def route(self, body, scope, policy, compute, now=None):
        if not scope or body.get("prompt_cache_key"):
            return compute()
        key = body.get("conversation")
        if isinstance(key, dict):
            key = key.get("id")
        if not isinstance(key, str) or not key:
            return compute()
        seq = messages(body)
        if not seq:
            return compute()
        now = time.monotonic() if now is None else now
        bucket = digest([scope, policy, body.get("model"), key])
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self.entries.popitem(last=False)
        old = self.entries.pop(bucket, None)

        def prefix(n):
            return digest([body.get("instructions"), body.get("tools"), body.get("system"), seq[:n]])

        if old and old[1] <= len(seq) and prefix(old[1]) == old[2]:
            wire = dict(body, prompt_cache_key=old[3])
        else:
            wire = compute()
            if not wire or not wire.get("prompt_cache_key"):
                return wire
        self.entries[bucket] = (now + self.ttl, len(seq), prefix(len(seq)), wire["prompt_cache_key"])
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return wire
