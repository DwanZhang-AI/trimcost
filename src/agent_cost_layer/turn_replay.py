"""Re-run fixed public requests, with no access to any benchmark scoring state."""

import asyncio
from collections import Counter
import json
from time import monotonic
import random
import httpx

from .actions import ActionRuntimeState, apply_ordered_actions
from .cache_methods import bill, provider_usage
from .probes import project_wire, WIRE
from .util import digest


def visible_output(items):
    """Ignore volatile request IDs, never strip answer characters or tool arguments."""
    parts = []
    for item in items:
        kind = item["type"]
        if kind == "message":
            for v in item["content"]:
                if v.get("type") != "output_text" or not isinstance(v.get("text"), str):
                    raise ValueError("Unsupported public response content")
                parts.append(("text", v["text"]))
        elif kind == "function_call":
            parts.append((kind, item["name"], json.loads(item["arguments"])))
        elif kind != "reasoning":
            raise ValueError("Unsupported public response type")
    if not parts:
        raise ValueError("Missing public response")
    return digest(parts)


def responses_body(req):
    if (
        "input" not in req
        or not req.get("model")
        or req.get("stream")
        or req.get("previous_response_id")
        or req.get("conversation")
        or req.get("protocol", "openai_responses") != "openai_responses"
    ):
        raise ValueError("Replay requires self-contained non-streaming Responses requests")
    return {
        k: req[k]
        for k in (
            "model",
            "input",
            "instructions",
            "tools",
            "thinking",
            "max_output_tokens",
            "temperature",
            "top_p",
            "text",
            "prompt_cache_key",
            "reasoning",
            "parallel_tool_calls",
            "tool_choice",
            "truncation",
            "store",
        )
        if k in req
    }


def from_rows(rows, config, meta):
    from .importer import prepare_batch

    normalized, *_ = prepare_batch(raw_traces=rows, business_config=config, meta_records=meta)
    requests = {}
    for r in normalized:
        reference = (r.get("assistant_output") or {}).get("content")
        if not isinstance(reference, list):
            raise ValueError("Provide Responses output items in assistant_output.content")
        visible_output(reference)
        requests.setdefault(r["task_id"], []).append((responses_body(r), reference))
    return requests


class TurnReplay:
    """The client, tokenizer/price assumptions and allowed model belong to the host."""

    quality_scope = "fixed_turn_reference_match"
    trial_handlers = tuple(WIRE) + ("03",)

    def __init__(self, requests, client, model, semaphore, *, history_optional=()):
        self.history_optional = frozenset(history_optional)
        self.requests = requests
        self.client = client
        self.model = model
        self.limit = semaphore

    async def _post(self, wire, reserve, client):
        for attempt in range(6):
            reserve()
            try:
                result = await client.post("http://localhost/", json=wire)
            except (httpx.ConnectTimeout, httpx.ConnectError):
                if attempt == 5:
                    raise
                delay = 0
            else:
                if result.status_code not in (429, 502, 503, 504) or attempt == 5:
                    result.raise_for_status()
                    return result
                retry = result.headers.get("Retry-After", "")
                delay = int(retry) if retry.isdecimal() else 0
                if delay > 60:
                    result.raise_for_status()
            await asyncio.sleep(max(2**attempt, delay) + random.random())

    async def __call__(self, *, runtime, prices, binding, reserve):
        from .proxy_trial import trial_endpoint

        async with trial_endpoint(self.client, runtime) as endpoint:
            return await self._execute(runtime, prices, binding, reserve, endpoint)

    async def _execute(self, runtime, prices, binding, reserve, endpoint):
        async def pair(i, tid, calls):
            rows = []
            for arm in (("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")):
                state, counts, receipts = ActionRuntimeState(), Counter(), []
                async with self.limit:
                    start = monotonic()
                    for body, reference in calls:
                        if body["model"] != self.model:
                            raise ValueError("Model mismatch")
                        wire = body
                        via_http = endpoint is not None and arm == "candidate"
                        if arm == "candidate" and not via_http:
                            request = dict(
                                body,
                                protocol="openai_responses",
                                endpoint="/v1/responses",
                                task_id=tid,
                                isolation_domain=tid,
                                _history_optional=tid in self.history_optional,
                            )
                            tr = apply_ordered_actions(
                                request,
                                runtime["ordered_actions"],
                                trigger=runtime["trigger"],
                                available_capabilities=runtime.get("capabilities"),
                                runtime_state=state,
                                now_s=monotonic(),
                            )
                            if tr.fallback_to_passthrough:
                                raise ValueError("Unexpected fallback in experiment")
                            wire = project_wire(body, tr)
                        result = await self._post(wire, reserve, endpoint if via_http else self.client)
                        proof = result.extensions["wire_proof"] if via_http else None
                        payload = result.json()
                        expected = self.model
                        if proof and "22" in proof.get("applied", []):
                            expected = prices["route"]["match"]["target_model"]
                        if payload["model"] != expected or payload["status"] != "completed":
                            raise ValueError("Incomplete replay response")
                        usage = provider_usage(payload["usage"], allow_unspecified=prices["basis"] == "raw_tokens")
                        same = visible_output(payload["output"]) == visible_output(reference)
                        counts.update(misses=int(not same))
                        receipts.append(
                            dict(
                                id=payload["id"],
                                sent=proof["sent"] if proof else digest(wire),
                                **({"http": proof} if proof else {}),
                                original=digest(body),
                                matched=same,
                                **({"served_model": payload["model"]} if prices.get("route") else {}),
                                usage=usage,
                            )
                        )
                    duration = monotonic() - start
                rows.append(
                    dict(
                        binding=binding,
                        arm=arm,
                        task_id=tid,
                        success=counts["misses"] == 0,
                        **bill(receipts, prices, 0),
                        trial_probe=any(
                            "trial_handler" in a.get("params", {}) for a in runtime["ordered_actions"]
                        ),
                        seconds=duration,
                        receipts=receipts,
                        **counts,
                    )
                )
            return rows

        jobs = [pair(i, k, v) for i, (k, v) in enumerate(self.requests.items())]
        results = await asyncio.gather(*jobs, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return [item for group in results for item in group]
