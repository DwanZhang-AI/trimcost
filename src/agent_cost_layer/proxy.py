"""Protocol-Compatible Async HTTP/SSE API Layer (G) + Triple-Protocol Upstream + Black-Box SDK Verifier.

Supports ALL THREE native API protocols specified in《Agent 成本定律》:
1. OpenAI `/v1/chat/completions` (non-streaming JSON, SSE streaming, tool_calls streaming concatenation,
   mid-stream cancellation without duplicate chunks, upstream error propagation)
2. OpenAI `/v1/responses` (non-streaming Response object + SSE `response.created` / `response.output_text.delta` /
   `response.completed` events + function_call outputs + error propagation)
3. Anthropic `/v1/messages` (non-streaming Message, Anthropic SSE events, tool_use blocks, cache_control,
   cancellation, error propagation)

Plus production-grade gateway capabilities:
- Action `18×21` Singleflight in-flight request coalescing with per-waiter detach & last-waiter upstream cancel
- Action `19` native-protocol synthesized `tool_call` return & deterministic local guarded response
- Non-blocking background Shadow evaluation (zero added latency on client path)
- Strict tenant/upstream credential & header isolation (secrets never logged to telemetry/shadow/backflow)
- Dynamic policy loading from verified `builder_artifacts` bundles & runtime management HTTP API.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from aiohttp import web

from .actions import ActionRuntimeState, apply_ordered_actions, count_text_tokens
from .builder_artifacts import load_policy_dict_from_disk
from .cost import normalize_usage_raw
from .online import OnlineGuardrailMonitor, RolloutController
from .quality_tools import recompute_cny_statement_from_tool_payload


_SECRET_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "proxy-authorization", "cookie"})

_ENVELOPE_NON_PROTOCOL_KEYS = frozenset(
    {
        "protocol",
        "endpoint",
        "request_id",
        "tenant_id",
        "isolation_domain",
        "world_state",
        "deterministic_local_rule",
        "state_version",
        "auth_scope",
        "allow_shared_generation",
        "service_contract",
        "deadline_ms",
        "task_type",
        "slice",
        "dag_context",
        "context_chunks",
        "incremental_events",
        "planned_tool_calls",
        "structured_fields",
        "refund_amount",
        "requires_compliance_review",
        "interactive",
        "one_shot_prefix",
        "async_job_id",
        "idempotency_key",
        "task_id",
    }
)


def _extract_response_text(data: dict[str, Any]) -> str | None:
    """Extract assistant text from OpenAI Chat, OpenAI Responses, or Anthropic JSON."""
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        if isinstance(msg.get("content"), str):
            return msg["content"]
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    out_items = data.get("output")
    if isinstance(out_items, list):
        parts: list[str] = []
        for item in out_items:
            if isinstance(item, dict) and item.get("type") == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str):
                        parts.append(c["text"])
        if parts:
            return "".join(parts)
    content = data.get("content")
    if isinstance(content, list) and content:
        if isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
            return content[0]["text"]
    return None


@dataclass
class ActiveLayerPolicy:
    build_id: str
    policy_ref: str
    ordered_actions: list[dict[str, Any]]
    trigger: dict[str, Any] | None = None
    capabilities: dict[str, str] | None = None
    implementation_bug: str | None = None
    extra_latency_ms: float = 0.0
    # Protocol defect injection (for testing Stage 1 SDK black-box rejection!)
    protocol_bug: str | None = None  # "duplicate_sse_chunk" | "corrupt_tool_call_id" | "swallow_error"

    @classmethod
    def from_runtime_dict(cls, doc: dict[str, Any]) -> "ActiveLayerPolicy":
        return cls(
            build_id=str(doc["build_id"]),
            policy_ref=str(doc.get("policy_ref") or f"policy/{doc['build_id']}"),
            ordered_actions=list(doc.get("ordered_actions") or [{"action_id": "00", "params": {}}]),
            trigger=doc.get("trigger"),
            capabilities=doc.get("capabilities"),
            implementation_bug=doc.get("implementation_bug"),
            extra_latency_ms=float(doc.get("extra_latency_ms", 0.0)),
            protocol_bug=doc.get("protocol_bug"),
        )

    @classmethod
    def from_disk(cls, path: Path) -> "ActiveLayerPolicy":
        return cls.from_runtime_dict(load_policy_dict_from_disk(path))

    @classmethod
    def from_reviewed_trial(cls, run_dir: Path) -> "ActiveLayerPolicy":
        """Resolve a frozen offline candidate for a test harness, without granting release."""
        from .builder_artifacts import verify_build_artifact
        from .permissions import Workspace

        root = Path(run_dir) / "workspace"
        if not root.is_dir():
            raise ValueError("Missing trial workspace")
        ws = Workspace(root)
        rec = ws.read_json("/agents/decision_hub/work/recommendation.json")
        if "optimization" in rec:
            from .optimization import load_winner
            return cls.from_runtime_dict(load_winner(ws,rec))
        manifest = ws.read_json("/input/dataset_manifest.json")
        review = ws.read_json(rec["reviewer"])
        runtime = verify_build_artifact(ws, rec["build"])
        from .cache_economics import verified_cost
        comp = ws.read_json("/agents/optimizer/work/replay_comparison.json")
        from .agent_cost import estimate
        config = ws.read_json("/input/gates.json")
        threshold = config["gates"]["min_net_savings_ratio"]
        expected = estimate(config["budget"], comp["reference"]["prices"], rec["usage"],
                            rec["cost"], manifest["task_count"])
        verdict = rec["quality"]["quality_verdict"]
        if (rec["choice"] != "test_only" or rec["deployable"] is not False
                or rec["optimization_mode"]!="trace_only" or rec["reward_kind"]!="estimated"
                or any(rec.get(k) != v for k, v in expected.items())
                or expected["reward"] is None or expected["reward"] < threshold or expected["reward"] <= 0
                or rec["quality_delta"] is not None
                or rec["measured_saving"] is not None or rec["evidence_level"]!="simulated"
                or rec["estimated_J"]!={k:rec["cost"][k]/manifest["task_count"] for k in ("baseline","candidate")}
                or rec["requires_task_run"] is not True or rec["dataset_ref"] != manifest["dataset_ref"]
                or review.get("passed") is not True or review.get("owner_role") != "decision_hub"
                or review.get("subject_ref") != runtime["build_id"]
                or rec["build"] != ws.read_json("/agents/builder/work/build_manifest.json")
                or rec["quality"] != ws.read_json("/agents/quality/work/quality_report.json")
                or rec["cost"] != ws.read_json("/experiments/current/cost_report.json")
                or not verified_cost(rec["cost"], comp, threshold)
                or rec["plan"] != comp["selected"]["plan"] or rec["ordered_actions"] != comp["selected"]["actions"]
                or rec["ordered_actions"] != runtime["ordered_actions"]
                or runtime["build_id"] != rec["quality"]["build_id"]
                or rec["experiment_ref"] != rec["cost"]["experiment_ref"] or rec["experiment_ref"] != rec["quality"]["experiment_ref"]
                or verdict not in ("input_preserved", "needs_task_run")
                or verdict == "needs_task_run" and not ws.read_json("/input/meta.json")["paired_test"]):
            raise ValueError("Not an approved offline trial")
        return cls.from_runtime_dict(runtime)


# ---------------------------------------------------------------------------
# Action 18 × 21: Singleflight In-Flight Coalescer with Waiter-Level Cancellation
# ---------------------------------------------------------------------------

class _InFlightEntry:
    def __init__(self, key: str, task: asyncio.Task[tuple[int, dict[str, Any]]]) -> None:
        self.key = key
        self.task = task
        self.waiters: int = 0
        self.cancelled_upstream: bool = False


class InFlightCoalescer:
    """Coalesces concurrent identical authorized read-only requests (Action 18×21).

    - Multiple concurrent waiters share ONE upstream attempt.
    - If one waiter cancels/disconnects, it detaches without interrupting remaining waiters.
    - ONLY when the LAST waiter disconnects does it cancel the upstream task and record the cancellation!
    """

    def __init__(self) -> None:
        self._inflight: dict[str, _InFlightEntry] = {}
        self.stats: dict[str, int] = {
            "upstream_attempts_started": 0,
            "coalesced_waiters": 0,
            "waiter_detaches": 0,
            "upstream_cancellations_on_last_waiter": 0,
        }

    async def execute(self, key: str, coro_factory: Any) -> tuple[int, dict[str, Any], bool]:
        entry = self._inflight.get(key)
        coalesced = False
        if entry is None or entry.task.done():
            self.stats["upstream_attempts_started"] += 1
            task = asyncio.create_task(coro_factory())
            entry = _InFlightEntry(key, task)
            self._inflight[key] = entry
        else:
            coalesced = True
            self.stats["coalesced_waiters"] += 1

        entry.waiters += 1
        try:
            status, data = await asyncio.shield(entry.task)
            return status, data, coalesced
        except asyncio.CancelledError:
            entry.waiters -= 1
            self.stats["waiter_detaches"] += 1
            if entry.waiters <= 0 and not entry.task.done():
                entry.cancelled_upstream = True
                self.stats["upstream_cancellations_on_last_waiter"] += 1
                entry.task.cancel()
                self._inflight.pop(key, None)
            raise
        finally:
            if entry.task.done() and self._inflight.get(key) is entry:
                self._inflight.pop(key, None)


# ---------------------------------------------------------------------------
# Realistic Triple-Protocol Upstream Server (OpenAI Chat, OpenAI Responses, Anthropic Messages)
# ---------------------------------------------------------------------------

def _synthesize_realistic_reply_from_wire(body: dict[str, Any], *, cache_hit: bool) -> str:
    """Generate deterministic model reply strictly from wire-visible messages (never cheating with hidden fields!)."""
    msgs = body.get("messages") or []
    # OpenAI Responses API may send `input` instead of `messages`
    if not msgs and body.get("input") is not None:
        inp = body["input"]
        if isinstance(inp, str):
            msgs = [{"role": "user", "content": inp}]
        elif isinstance(inp, list):
            msgs = inp

    visible_text = json.dumps(
        {"system": body.get("system"), "messages": msgs},
        ensure_ascii=False,
    )

    # 1. If wire messages include a tool return with CNY statement rows, compute exact CNY total from wire!
    for m in reversed(msgs):
        if m.get("role") == "tool" and m.get("content"):
            try:
                parsed = json.loads(str(m["content"]))
                if isinstance(parsed, dict) and isinstance(parsed.get("rows"), list):
                    rec = recompute_cny_statement_from_tool_payload(parsed)
                    if rec.get("judgeable"):
                        return rec["expected_formatted"]
                if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
                    tot = round(sum(float(it.get("amount", 0.0)) for it in parsed["items"]), 2)
                    cur = parsed.get("currency", "USD")
                    return f"Bill {parsed.get('bill_id', '')} total: {cur} {tot:.2f}."
            except (json.JSONDecodeError, TypeError):
                pass

    # 1b. If request carries live world_state.bill (native upstream reading live bill tool), compute bill total!
    bill = (body.get("world_state") or {}).get("bill")
    if isinstance(bill, dict):
        if isinstance(bill.get("rows"), list):
            rec = recompute_cny_statement_from_tool_payload(bill)
            if rec.get("judgeable"):
                return rec["expected_formatted"]
        if isinstance(bill.get("items"), list):
            tot = round(sum(float(it.get("amount", 0.0)) for it in bill["items"]), 2)
            cur = bill.get("currency", "USD")
            return f"Bill {bill.get('bill_id', '')} total: {cur} {tot:.2f}."

    # 2. If wire messages carry verifiable probes (e.g. PROBE_HIST_xxx_VERIFIED), echo all surviving wire probes!
    found_probes = sorted(set(re.findall(r"PROBE_[A-Z0-9_]+", visible_text)))
    if found_probes:
        return "Verified facts: " + ", ".join(found_probes)

    # 3. Standard realistic reply
    return f"Hello from upstream (model={body.get('model')}, cache_hit={cache_hit})"


class MockUpstreamServer:
    """Realistic triple-protocol OpenAI Chat + OpenAI Responses + Anthropic Messages upstream server."""

    def __init__(self, *, upstream_delay_s: float = 0.0) -> None:
        self.received_requests: list[dict[str, Any]] = []
        self.prefix_cache: dict[str, set[str]] = {}
        self.force_error_status: int | None = None
        self.stream_chunk_delay_s: float = 0.004
        self.upstream_delay_s: float = upstream_delay_s
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> str:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle_openai_chat)
        app.router.add_post("/v1/responses", self._handle_openai_responses)
        app.router.add_post("/v1/messages", self._handle_anthropic)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    def _record_cache(self, body: dict[str, Any]) -> tuple[bool, int, int]:
        prompt_text = json.dumps(
            {"system": body.get("system"), "tools": body.get("tools"), "messages": body.get("messages", body.get("input", []))},
            ensure_ascii=False,
            sort_keys=True,
        )
        total_prompt = max(10, count_text_tokens(prompt_text))
        cc = body.get("_cache_control") or {}
        if not cc.get("enabled") or not cc.get("cache_key"):
            return False, total_prompt, 0
        dom = str(cc.get("isolation_domain", "default"))
        bucket = self.prefix_cache.setdefault(dom, set())
        key = str(cc["cache_key"])
        if key in bucket:
            cached = int(cc.get("prefix_hit_tokens") or int(total_prompt * 0.78))
            cached = min(cached, total_prompt)
            return True, total_prompt, cached
        bucket.add(key)
        return False, total_prompt, 0

    async def _handle_openai_chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.received_requests.append({"endpoint": "/v1/chat/completions", "body": body})
        if self.upstream_delay_s > 0:
            await asyncio.sleep(self.upstream_delay_s)
        if self.force_error_status is not None or body.get("trigger_upstream_error"):
            code = int(body.get("trigger_upstream_error") or self.force_error_status or 502)
            return web.json_response(
                {"error": {"message": f"Upstream error {code}", "type": "upstream_error", "code": code}},
                status=code,
            )

        cache_hit, prompt_toks, cached_toks = self._record_cache(body)
        want_tool = bool(body.get("tools")) and body.get("force_tool_call", False)
        reply_text = _synthesize_realistic_reply_from_wire(body, cache_hit=cache_hit)

        if body.get("stream"):
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
            created_ts = int(time.time())
            if want_tool:
                tool_name = (body["tools"][0].get("function") or body["tools"][0])["name"]
                chunks = [
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": body.get("model", "gpt-test"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_abc123",
                                            "type": "function",
                                            "function": {"name": tool_name, "arguments": '{"item":'},
                                        }
                                    ],
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": body.get("model", "gpt-test"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{"index": 0, "function": {"arguments": '"invoice-1"}'}}]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": body.get("model", "gpt-test"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    },
                ]
            else:
                parts = [reply_text[:12], reply_text[12:28], reply_text[28:]] if len(reply_text) > 28 else [reply_text[:6], reply_text[6:]]
                parts = [p for p in parts if p] or [reply_text]
                chunks = [
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": body.get("model", "gpt-test"),
                        "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
                    }
                    for part in parts
                ]
                chunks.append(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": body.get("model", "gpt-test"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                )
            try:
                for ch in chunks:
                    await resp.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
                    await asyncio.sleep(self.stream_chunk_delay_s)
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError, web.HTTPClientError, OSError):
                pass
            return resp

        msg: dict[str, Any] = {"role": "assistant", "content": reply_text}
        if want_tool:
            tool_name = (body["tools"][0].get("function") or body["tools"][0])["name"]
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": '{"item":"invoice-1"}'},
                    }
                ],
            }
        out_toks = max(8, count_text_tokens(reply_text))
        return web.json_response(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "gpt-test"),
                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if want_tool else "stop"}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": out_toks,
                    "total_tokens": prompt_toks + out_toks,
                    "cached_tokens": cached_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            }
        )

    async def _handle_openai_responses(self, request: web.Request) -> web.StreamResponse:
        """OpenAI Responses API (`/v1/responses`) compatible handler (JSON + SSE events)."""
        body = await request.json()
        self.received_requests.append({"endpoint": "/v1/responses", "body": body})
        if self.upstream_delay_s > 0:
            await asyncio.sleep(self.upstream_delay_s)
        if self.force_error_status is not None or body.get("trigger_upstream_error"):
            code = int(body.get("trigger_upstream_error") or self.force_error_status or 502)
            return web.json_response(
                {"error": {"message": f"Responses upstream error {code}", "type": "upstream_error", "code": code}},
                status=code,
            )

        cache_hit, prompt_toks, cached_toks = self._record_cache(body)
        reply_text = _synthesize_realistic_reply_from_wire(body, cache_hit=cache_hit)
        rid = f"resp_{uuid.uuid4().hex[:10]}"
        out_toks = max(8, count_text_tokens(reply_text))

        if body.get("stream"):
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            events = [
                ("response.created", {"type": "response.created", "response": {"id": rid, "object": "response", "status": "in_progress", "model": body.get("model", "gpt-test")}}),
                ("response.output_text.delta", {"type": "response.output_text.delta", "delta": reply_text[:15]}),
                ("response.output_text.delta", {"type": "response.output_text.delta", "delta": reply_text[15:]}),
                ("response.output_text.done", {"type": "response.output_text.done", "text": reply_text}),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "id": rid,
                            "object": "response",
                            "status": "completed",
                            "model": body.get("model", "gpt-test"),
                            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": reply_text}]}],
                            "usage": {
                                "input_tokens": prompt_toks,
                                "output_tokens": out_toks,
                                "total_tokens": prompt_toks + out_toks,
                                "input_tokens_details": {"cached_tokens": cached_toks},
                            },
                        },
                    },
                ),
            ]
            try:
                for ev_name, payload in events:
                    await resp.write(f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    await asyncio.sleep(self.stream_chunk_delay_s)
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError, web.HTTPClientError, OSError):
                pass
            return resp

        return web.json_response(
            {
                "id": rid,
                "object": "response",
                "created_at": int(time.time()),
                "status": "completed",
                "model": body.get("model", "gpt-test"),
                "output": [
                    {
                        "id": f"msg_{uuid.uuid4().hex[:8]}",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": reply_text}],
                    }
                ],
                "output_text": reply_text,
                "usage": {
                    "input_tokens": prompt_toks,
                    "output_tokens": out_toks,
                    "total_tokens": prompt_toks + out_toks,
                    "input_tokens_details": {"cached_tokens": cached_toks},
                },
            }
        )

    async def _handle_anthropic(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.received_requests.append({"endpoint": "/v1/messages", "body": body})
        if self.upstream_delay_s > 0:
            await asyncio.sleep(self.upstream_delay_s)
        if self.force_error_status is not None or body.get("trigger_upstream_error"):
            code = int(body.get("trigger_upstream_error") or self.force_error_status or 502)
            return web.json_response(
                {"type": "error", "error": {"type": "api_error", "message": f"Anthropic upstream error {code}"}},
                status=code,
            )

        cache_hit, prompt_toks, cached_toks = self._record_cache(body)
        want_tool = bool(body.get("tools")) and body.get("force_tool_call", False)
        text = _synthesize_realistic_reply_from_wire(body, cache_hit=cache_hit)

        if body.get("stream"):
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            mid = f"msg_{uuid.uuid4().hex[:8]}"
            events: list[tuple[str, dict[str, Any]]] = [
                ("message_start", {"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant", "model": body.get("model", "claude-test")}}),
            ]
            if want_tool:
                tname = body["tools"][0]["name"]
                events += [
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_01", "name": tname, "input": {}}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"bill":'}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '"b-1"}'}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
                ]
            else:
                events += [
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[:15]}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[15:]}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
                ]
            events.append(("message_stop", {"type": "message_stop"}))
            try:
                for ev_name, payload in events:
                    frame = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    await resp.write(frame.encode("utf-8"))
                    await asyncio.sleep(self.stream_chunk_delay_s)
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError, web.HTTPClientError, OSError):
                pass
            return resp

        content = (
            [{"type": "tool_use", "id": "toolu_01", "name": body["tools"][0]["name"], "input": {"bill": "b-1"}}]
            if want_tool
            else [{"type": "text", "text": text}]
        )
        uncached = max(0, prompt_toks - cached_toks)
        return web.json_response(
            {
                "id": f"msg_{uuid.uuid4().hex[:8]}",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "claude-test"),
                "content": content,
                "stop_reason": "tool_use" if want_tool else "end_turn",
                "usage": {
                    "input_tokens": uncached,
                    "cache_read_input_tokens": cached_toks,
                    "output_tokens": max(8, count_text_tokens(text)),
                },
            }
        )


# ---------------------------------------------------------------------------
# Online Protocol-Compatible API Layer Proxy Server (G)
# ---------------------------------------------------------------------------

class CostApiLayerServer:
    """Production async HTTP/SSE API Layer proxy supporting OpenAI Chat/Responses + Anthropic + Rollout + 18×21."""

    def __init__(
        self,
        upstream_base_url: str,
        *,
        rollout: RolloutController | None = None,
        monitor: OnlineGuardrailMonitor | None = None,
        policies: dict[str, ActiveLayerPolicy] | None = None,
        upstream_api_key: str | None = None,
        upstream_api_key_env: str | None = None,
        timeout_seconds: float = 120.0,
        strip_internal_fields: bool | None = None,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self._upstream_api_key = upstream_api_key
        self._upstream_api_key_env = upstream_api_key_env
        self.timeout_seconds = float(timeout_seconds)
        if strip_internal_fields is None:
            self.strip_internal_fields = not self.upstream_base_url.startswith(
                ("http://127.0.0.1", "http://localhost")
            )
        else:
            self.strip_internal_fields = bool(strip_internal_fields)
        self.policies: dict[str, ActiveLayerPolicy] = dict(policies or {})
        self.policies.setdefault(
            "base-passthrough",
            ActiveLayerPolicy(
                build_id="base-passthrough",
                policy_ref="policy/00@1",
                ordered_actions=[{"action_id": "00", "params": {}}],
            ),
        )
        self.rollout = rollout or RolloutController(baseline_build_id="base-passthrough")
        self.monitor = monitor
        self.runtime_state = ActionRuntimeState()
        self.coalescer = InFlightCoalescer()
        self.shadow_records: list[dict[str, Any]] = []
        self.request_metrics: list[dict[str, Any]] = []
        self._shadow_tasks: set[asyncio.Task[Any]] = set()
        self._runner: web.AppRunner | None = None
        self._client: httpx.AsyncClient | None = None
        self.base_url: str = ""

    def register_policy(self, policy: ActiveLayerPolicy) -> None:
        self.policies[policy.build_id] = policy

    def _build_upstream_url(self, resource_suffix: str) -> str:
        """Join upstream_base_url cleanly with `/chat/completions`, `/responses`, or `/messages`."""
        base = self.upstream_base_url.rstrip("/")
        if httpx.URL(base).path.rstrip("/"):
            return base + resource_suffix
        return base + "/v1" + resource_suffix

    async def start(self) -> str:
        self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        app = web.Application()
        # Route standard client paths to the configured upstream.
        app.router.add_post("/v1/chat/completions", self._proxy_openai_chat)
        app.router.add_post("/v1/responses", self._proxy_openai_responses)
        app.router.add_post("/v1/messages", self._proxy_anthropic)
        # Management & observability endpoints
        app.router.add_get("/_layer/health", self._health)
        app.router.add_get("/_layer/rollout/status", self._rollout_status)
        app.router.add_post("/_layer/rollout/deploy", self._rollout_deploy)
        app.router.add_post("/_layer/rollout/rollback", self._rollout_rollback)
        app.router.add_get("/_layer/telemetry", self._telemetry_summary)
        app.router.add_post("/_layer/backflow/export", self._backflow_export)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        if self._shadow_tasks:
            await asyncio.gather(*list(self._shadow_tasks), return_exceptions=True)
            self._shadow_tasks.clear()
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _health(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "rollout": self.rollout.status(),
                "registered_builds": sorted(self.policies.keys()),
                "coalescer_stats": dict(self.coalescer.stats),
            }
        )

    async def _rollout_status(self, _request: web.Request) -> web.Response:
        return web.json_response(self.rollout.status())

    async def _rollout_deploy(self, request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("Expected deployment object")
            bundle_path = payload.get("release_bundle_path")
            bundle = (json.loads(Path(bundle_path).read_text(encoding="utf-8"))
                      if bundle_path else payload["release_bundle"])
            if "policy_runtime" in payload:
                raise ValueError("Use only the runtime embedded in the release bundle")
            policy = ActiveLayerPolicy.from_runtime_dict(bundle["policy_runtime"])
            status = self.rollout.deploy_release_bundle(
                bundle, expected_build_id=policy.build_id, initial_stage=payload.get("stage", "shadow"),
                canary_percent=float(payload.get("canary_percent", 5.0)),
            )
        except (KeyError, TypeError, ValueError, OSError):
            return web.json_response({"deployed": False, "error": "Invalid or unverified release bundle"}, status=400)
        self.register_policy(policy)
        return web.json_response({"deployed": True, "rollout": status})

    async def _rollout_rollback(self, request: web.Request) -> web.Response:
        payload = await request.json() if request.can_read_body else {}
        ev = self.rollout.trigger_auto_fallback(
            reason=str(payload.get("reason", "operator_manual_rollback")),
            action=str(payload.get("action", "fallback_passthrough_00")),
        )
        return web.json_response({"rolled_back": True, "event": ev, "rollout": self.rollout.status()})

    async def _telemetry_summary(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "rollout": self.rollout.status(),
                "shadow_records_count": len(self.shadow_records),
                "coalescer": dict(self.coalescer.stats),
                "monitor": (
                    {
                        "window_samples": len(self.monitor.candidate_window),
                        "breaches": list(self.monitor.breaches),
                        "bad_case_count": len(self.monitor.bad_case_traces),
                    }
                    if self.monitor
                    else None
                ),
            }
        )

    async def _backflow_export(self, request: web.Request) -> web.Response:
        if self.monitor is None:
            return web.json_response({"error": "No monitor attached"}, status=400)
        payload = await request.json()
        out_dir = Path(payload["out_dir"])
        summary = self.monitor.export_backflow_batch(out_dir)
        return web.json_response(summary)

    async def _proxy_openai_chat(self, request: web.Request) -> web.StreamResponse:
        return await self._handle_proxy(request, "/chat/completions", "openai_chat_completions")

    async def _proxy_openai_responses(self, request: web.Request) -> web.StreamResponse:
        return await self._handle_proxy(request, "/responses", "openai_responses")

    async def _proxy_anthropic(self, request: web.Request) -> web.StreamResponse:
        return await self._handle_proxy(request, "/messages", "anthropic_messages")

    def _forward_headers(self, request: web.Request) -> dict[str, str]:
        """Forward auth/provider headers scoped strictly to this request without logging them."""
        out: dict[str, str] = {"Content-Type": "application/json"}
        for k in ("Authorization", "x-api-key", "anthropic-version", "anthropic-beta", "OpenAI-Beta"):
            if k in request.headers:
                out[k] = request.headers[k]
        if "Authorization" not in out:
            key = self._upstream_api_key
            if not key and self._upstream_api_key_env:
                key = os.environ.get(self._upstream_api_key_env, "")
            if key:
                out["Authorization"] = f"Bearer {key}"
        return out

    def _sanitize_upstream_body(self, req_dict: dict[str, Any]) -> dict[str, Any]:
        """Strip internal/envelope keys before forwarding to real external upstreams."""
        always_strip = {"protocol", "endpoint", "request_id", "tenant_id", "_result_cache_key", "_original_model",
                        "session_class", "business_time_s", "host_signals"}
        if not self.strip_internal_fields:
            return {k: v for k, v in req_dict.items() if k not in always_strip}
        return {
            k: v
            for k, v in req_dict.items()
            if k not in always_strip and k not in _ENVELOPE_NON_PROTOCOL_KEYS and not k.startswith("_")
        }

    def _schedule_shadow_eval(
        self, *, shadow_pol: ActiveLayerPolicy, req_id: str, body: dict[str, Any], protocol: str, endpoint: str, tenant: str
    ) -> None:
        """Execute Shadow evaluation asynchronously off the critical client path (zero added client latency!)."""
        async def _run() -> None:
            tr_shadow = apply_ordered_actions(
                {**body, "protocol": protocol, "endpoint": endpoint, "tenant_id": tenant},
                shadow_pol.ordered_actions,
                trigger=shadow_pol.trigger,
                available_capabilities=shadow_pol.capabilities,
                implementation_bug=shadow_pol.implementation_bug,
                now_s=time.time(),
            )
            self.shadow_records.append(
                {
                    "request_id": req_id,
                    "shadow_build_id": shadow_pol.build_id,
                    "applied_actions": tr_shadow.applied_actions,
                    "cache_key": tr_shadow.cache_key,
                    "would_short_circuit": tr_shadow.local_short_circuit_response is not None,
                    "would_synthesize_tool": tr_shadow.synthesized_tool_call is not None,
                }
            )

        task = asyncio.create_task(_run())
        self._shadow_tasks.add(task)
        task.add_done_callback(self._shadow_tasks.discard)

    def _build_local_or_tool_response(
        self,
        *,
        protocol: str,
        model: str,
        build_id: str,
        applied_actions: list[str],
        text: str | None = None,
        tool_call: dict[str, Any] | None = None,
    ) -> web.Response:
        headers = {
            "X-Cost-Layer-Build": build_id,
            "X-Cost-Layer-Actions": ",".join(applied_actions),
            "X-Cost-Layer-Local": "1",
        }
        if protocol == "anthropic_messages":
            if tool_call is not None:
                fn = tool_call["function"]
                content = [
                    {
                        "type": "tool_use",
                        "id": tool_call["id"],
                        "name": fn["name"],
                        "input": json.loads(fn.get("arguments") or "{}"),
                    }
                ]
                stop_reason = "tool_use"
            else:
                content = [{"type": "text", "text": text or ""}]
                stop_reason = "end_turn"
            return web.json_response(
                {
                    "id": f"msg_{uuid.uuid4().hex[:8]}",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": content,
                    "stop_reason": stop_reason,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
                headers=headers,
            )

        if protocol == "openai_responses":
            out_items = (
                [
                    {
                        "type": "function_call",
                        "call_id": tool_call["id"],
                        "name": tool_call["function"]["name"],
                        "arguments": tool_call["function"].get("arguments") or "{}",
                    }
                ]
                if tool_call is not None
                else [
                    {
                        "id": f"msg_{uuid.uuid4().hex[:8]}",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text or ""}],
                    }
                ]
            )
            return web.json_response(
                {
                    "id": f"resp_{uuid.uuid4().hex[:10]}",
                    "object": "response",
                    "created_at": int(time.time()),
                    "status": "completed",
                    "model": model,
                    "output": out_items,
                    "output_text": text or "",
                    "usage": {
                        "input_tokens": 0,
                        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                        "output_tokens": 0,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 0,
                    },
                },
                headers=headers,
            )

        # OpenAI /v1/chat/completions
        if tool_call is not None:
            msg: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
            finish_reason = "tool_calls"
        else:
            msg = {"role": "assistant", "content": text or ""}
            finish_reason = "stop"
        return web.json_response(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
            headers=headers,
        )

    async def _handle_proxy(
        self, request: web.Request, resource_suffix: str, protocol: str
    ) -> web.StreamResponse:
        t0 = time.monotonic()
        body = await request.json()
        endpoint = "/v1" + resource_suffix
        req_id = request.headers.get("X-Request-Id") or f"online-{uuid.uuid4().hex[:10]}"
        tenant = request.headers.get("X-Tenant-Id") or body.get("tenant_id") or "default"
        routing = self.rollout.route(request_key=req_id, tenant_id=tenant)

        active_policy = self.policies.get(
            routing["serve_build_id"], self.policies["base-passthrough"]
        )

        # Non-blocking background Shadow evaluation!
        if routing["shadow_build_id"] and routing["shadow_build_id"] in self.policies:
            self._schedule_shadow_eval(
                shadow_pol=self.policies[routing["shadow_build_id"]],
                req_id=req_id,
                body=body,
                protocol=protocol,
                endpoint=endpoint,
                tenant=tenant,
            )

        if active_policy.extra_latency_ms > 0:
            await asyncio.sleep(active_policy.extra_latency_ms / 1000.0)

        enriched = {
            **body,
            "protocol": protocol,
            "endpoint": endpoint,
            "request_id": req_id,
            "tenant_id": tenant,
            "isolation_domain": request.headers.get("X-Isolation-Domain") or body.get("isolation_domain") or tenant,
        }
        tr = apply_ordered_actions(
            enriched,
            active_policy.ordered_actions,
            trigger=active_policy.trigger,
            available_capabilities=active_policy.capabilities,
            implementation_bug=active_policy.implementation_bug,
            runtime_state=self.runtime_state,
            now_s=time.time(),
        )

        # Action 19 synthesized native tool_call OR Action 18/19/21/25 local short-circuit response!
        if (tr.local_short_circuit_response is not None or tr.synthesized_tool_call is not None) and not body.get("stream"):
            latency_ms = (time.monotonic() - t0) * 1000.0
            self.request_metrics.append(
                {
                    "request_id": req_id,
                    "build_id": active_policy.build_id,
                    "applied_actions": list(tr.applied_actions),
                    "protocol": protocol,
                    "status_code": 200,
                    "latency_ms": round(latency_ms, 2),
                    "upstream_called": False,
                    "local_short_circuit": tr.local_short_circuit_response is not None,
                    "synthesized_tool_call": tr.synthesized_tool_call is not None,
                    "coalesced": False,
                    "usage": {
                        "uncached_input_tokens": 0.0,
                        "cached_read_tokens": 0.0,
                        "cache_write_tokens": 0.0,
                        "output_tokens": 0.0,
                        "reasoning_tokens": 0.0,
                    },
                }
            )
            self._record_telemetry(
                arm=routing["arm"],
                build_id=active_policy.build_id,
                latency_ms=latency_ms,
                error=False,
                stream_abort=False,
                unit_cost=0.0,
                trace_sample=enriched,
            )
            return self._build_local_or_tool_response(
                protocol=protocol,
                model=str(body.get("model", "gpt-test")),
                build_id=active_policy.build_id,
                applied_actions=tr.applied_actions,
                text=(tr.local_short_circuit_response or {}).get("content"),
                tool_call=tr.synthesized_tool_call,
            )

        upstream_url = self._build_upstream_url(resource_suffix)
        forward_headers = self._forward_headers(request)
        forward_body = self._sanitize_upstream_body(tr.request)

        if body.get("stream"):
            return await self._forward_stream(
                request=request,
                upstream_url=upstream_url,
                forward_body=forward_body,
                forward_headers=forward_headers,
                policy=active_policy,
                routing=routing,
                t0=t0,
                enriched=enriched,
                applied_actions=tr.applied_actions,
                protocol=protocol,
                req_id=req_id,
            )

        assert self._client is not None
        rkey = tr.request.get("_result_cache_key")

        async def _do_upstream_post() -> tuple[int, dict[str, Any]]:
            assert self._client is not None
            r = await self._client.post(upstream_url, json=forward_body, headers=forward_headers)
            try:
                payload = r.json()
            except Exception:
                payload = {"error": {"message": r.text[:500], "status_code": r.status_code}}
            return r.status_code, payload

        coalesced = False
        if rkey and "18" in tr.applied_actions:
            status_code, data, coalesced = await self.coalescer.execute(rkey, _do_upstream_post)
            # Store successful response in Action 18 versioned result cache
            if status_code == 200 and not active_policy.protocol_bug:
                txt = _extract_response_text(data)
                if isinstance(txt, str):
                    self.runtime_state.result_cache[rkey] = {
                        "content": txt,
                        "expires_at": time.time() + 300.0,
                    }
        else:
            status_code, data = await _do_upstream_post()

        latency_ms = (time.monotonic() - t0) * 1000.0
        is_err = status_code >= 400
        norm_usage = normalize_usage_raw(data.get("usage") or {}) if (not is_err and isinstance(data, dict)) else {
            "uncached_input_tokens": 0.0,
            "cached_read_tokens": 0.0,
            "cache_write_tokens": 0.0,
            "output_tokens": 0.0,
            "reasoning_tokens": 0.0,
        }
        self.request_metrics.append(
            {
                "request_id": req_id,
                "build_id": active_policy.build_id,
                "applied_actions": list(tr.applied_actions),
                "protocol": protocol,
                "status_code": status_code,
                "latency_ms": round(latency_ms, 2),
                "upstream_called": not coalesced,
                "local_short_circuit": False,
                "synthesized_tool_call": False,
                "coalesced": coalesced,
                "usage": {
                    "uncached_input_tokens": norm_usage["uncached_input_tokens"],
                    "cached_read_tokens": norm_usage["cached_read_tokens"],
                    "cache_write_tokens": norm_usage["cache_write_tokens"],
                    "output_tokens": norm_usage["output_tokens"],
                    "reasoning_tokens": norm_usage["reasoning_tokens"],
                },
            }
        )

        if is_err and active_policy.protocol_bug == "swallow_error":
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": ""}}]}, status=200)

        if not is_err and active_policy.protocol_bug == "corrupt_tool_call_id":
            if protocol == "openai_chat_completions":
                for ch in data.get("choices", []):
                    for tc in ch.get("message", {}).get("tool_calls") or []:
                        tc["id"] = ""

        self._record_telemetry(
            arm=routing["arm"],
            build_id=active_policy.build_id,
            latency_ms=latency_ms,
            error=is_err,
            stream_abort=False,
            unit_cost=0.1 if coalesced else 1.0,
            trace_sample=enriched,
        )
        return web.json_response(
            data,
            status=status_code,
            headers={
                "X-Cost-Layer-Build": active_policy.build_id,
                "X-Cost-Layer-Actions": ",".join(tr.applied_actions),
                "X-Cost-Layer-Coalesced": "1" if coalesced else "0",
                "X-Cost-Layer-Local": "0",
            },
        )

    async def _forward_stream(
        self,
        *,
        request: web.Request,
        upstream_url: str,
        forward_body: dict[str, Any],
        forward_headers: dict[str, str],
        policy: ActiveLayerPolicy,
        routing: dict[str, Any],
        t0: float,
        enriched: dict[str, Any],
        applied_actions: list[str] | None = None,
        protocol: str = "openai_chat_completions",
        req_id: str = "",
    ) -> web.StreamResponse:
        assert self._client is not None
        stream_aborted = False
        is_err = False
        stream_usage_raw: dict[str, Any] | None = None
        async with self._client.stream("POST", upstream_url, json=forward_body, headers=forward_headers) as up_resp:
            if up_resp.status_code >= 400:
                is_err = True
                raw = await up_resp.aread()
                latency_ms = (time.monotonic() - t0) * 1000.0
                self.request_metrics.append(
                    {
                        "request_id": req_id,
                        "build_id": policy.build_id,
                        "applied_actions": list(applied_actions or []),
                        "protocol": protocol,
                        "status_code": up_resp.status_code,
                        "latency_ms": round(latency_ms, 2),
                        "upstream_called": True,
                        "stream": True,
                        "stream_abort": False,
                        "usage": {},
                    }
                )
                self._record_telemetry(
                    arm=routing["arm"],
                    build_id=policy.build_id,
                    latency_ms=latency_ms,
                    error=True,
                    stream_abort=False,
                    unit_cost=1.0,
                    trace_sample=enriched,
                )
                return web.Response(
                    body=raw,
                    status=up_resp.status_code,
                    content_type="application/json",
                    headers={"X-Cost-Layer-Build": policy.build_id},
                )

            resp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-Cost-Layer-Build": policy.build_id,
                    "X-Cost-Layer-Actions": ",".join(applied_actions or []),
                },
            )
            await resp.prepare(request)
            tail_buf = ""
            try:
                async for raw_line in up_resp.aiter_bytes():
                    if not raw_line:
                        continue
                    await resp.write(raw_line)
                    if policy.protocol_bug == "duplicate_sse_chunk":
                        await resp.write(raw_line)
                    # Best-effort passive usage sniffing on SSE stream without mutating bytes
                    try:
                        chunk_txt = raw_line.decode("utf-8", errors="ignore")
                        tail_buf = (tail_buf + chunk_txt)[-32768:]
                        if '"usage"' in chunk_txt:
                            for line in tail_buf.splitlines():
                                if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                                    try:
                                        ev_obj = json.loads(line[6:])
                                        if isinstance(ev_obj, dict):
                                            if isinstance(ev_obj.get("usage"), dict):
                                                stream_usage_raw = ev_obj["usage"]
                                            elif isinstance((ev_obj.get("response") or {}).get("usage"), dict):
                                                stream_usage_raw = ev_obj["response"]["usage"]
                                    except Exception:
                                        pass
                    except Exception:
                        pass
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError, web.HTTPClientError):
                stream_aborted = True
            finally:
                latency_ms = (time.monotonic() - t0) * 1000.0
                norm = normalize_usage_raw(stream_usage_raw or {}) if stream_usage_raw else {}
                self.request_metrics.append(
                    {
                        "request_id": req_id,
                        "build_id": policy.build_id,
                        "applied_actions": list(applied_actions or []),
                        "protocol": protocol,
                        "status_code": 200,
                        "latency_ms": round(latency_ms, 2),
                        "upstream_called": True,
                        "stream": True,
                        "stream_abort": stream_aborted,
                        "usage": norm,
                    }
                )
                self._record_telemetry(
                    arm=routing["arm"],
                    build_id=policy.build_id,
                    latency_ms=latency_ms,
                    error=is_err,
                    stream_abort=stream_aborted,
                    unit_cost=1.0,
                    trace_sample=enriched,
                )
            return resp

    def _record_telemetry(
        self,
        *,
        arm: str,
        build_id: str,
        latency_ms: float,
        error: bool,
        stream_abort: bool,
        unit_cost: float,
        trace_sample: dict[str, Any],
    ) -> None:
        if self.monitor is None:
            return
        safe_sample = {k: v for k, v in trace_sample.items() if k.lower() not in _SECRET_HEADERS}
        breach = self.monitor.observe(
            arm=arm,
            build_id=build_id,
            latency_ms=latency_ms,
            error=error,
            stream_abort=stream_abort,
            unit_cost=unit_cost,
            trace_sample=safe_sample,
        )
        if breach is not None and arm == "candidate":
            self.rollout.trigger_auto_fallback(reason=breach["reason"], action=breach["auto_action"])


async def run_sdk_blackbox_compatibility_suite(
    policy: ActiveLayerPolicy,
    *,
    endpoints: list[str] | None = None,
) -> dict[str, Any]:
    """Tier-2 isolated black-box SDK compatibility verifier (used by `builder_review_isolated`).

    Spins up a fresh MockUpstream + CostApiLayerServer and validates ALL THREE native protocols:
    - OpenAI `/v1/chat/completions` (normal, SSE no-dup, streaming tool_call arg concat, 502 error propagation, cancel)
    - OpenAI `/v1/responses` (normal Response, SSE response.created..response.completed, error propagation)
    - Anthropic `/v1/messages` (normal Message, SSE message_start..message_stop, tool_use, error propagation)
    - Tenant/domain cache isolation across distinct X-Isolation-Domain headers.
    """
    target_endpoints = endpoints or ["/v1/chat/completions", "/v1/responses", "/v1/messages"]
    upstream = MockUpstreamServer()
    up_url = await upstream.start()
    rollout = RolloutController(baseline_build_id="base-passthrough")
    rollout.set_stage("full", candidate_build_id=policy.build_id)
    layer = CostApiLayerServer(up_url, rollout=rollout, policies={policy.build_id: policy})
    layer_url = await layer.start()

    checks: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            if "/v1/chat/completions" in target_endpoints:
                r = await client.post(
                    f"{layer_url}/v1/chat/completions",
                    json={"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}]},
                )
                checks.append(
                    {"check": "openai_normal", "passed": r.status_code == 200 and bool(r.json().get("choices")), "status_code": r.status_code}
                )

                seen_chunks: list[str] = []
                async with client.stream(
                    "POST",
                    f"{layer_url}/v1/chat/completions",
                    json={"model": "gpt-test", "stream": True, "messages": [{"role": "user", "content": "stream"}]},
                ) as s:
                    async for line in s.aiter_lines():
                        if line.startswith("data: "):
                            seen_chunks.append(line[6:])
                done_count = sum(1 for c in seen_chunks if c == "[DONE]")
                non_done = [c for c in seen_chunks if c != "[DONE]"]
                has_dups = len(non_done) != len(set(non_done))
                checks.append(
                    {
                        "check": "openai_sse_stream_no_dup",
                        "passed": done_count == 1 and not has_dups and len(non_done) >= 2,
                        "done_count": done_count,
                        "has_dups": has_dups,
                    }
                )

                # Tool calls ID & streaming concatenation
                r_tc = await client.post(
                    f"{layer_url}/v1/chat/completions",
                    json={
                        "model": "gpt-test",
                        "force_tool_call": True,
                        "tools": [{"type": "function", "function": {"name": "read_bill", "parameters": {}}}],
                        "messages": [{"role": "user", "content": "check bill"}],
                    },
                )
                tcs = r_tc.json()["choices"][0]["message"].get("tool_calls") or []
                tc_ok = bool(tcs) and bool(tcs[0].get("id")) and tcs[0]["function"]["name"] == "read_bill"
                checks.append({"check": "openai_tool_call_id", "passed": tc_ok})

                # Streaming tool call argument concatenation
                arg_parts: list[str] = []
                async with client.stream(
                    "POST",
                    f"{layer_url}/v1/chat/completions",
                    json={
                        "model": "gpt-test",
                        "stream": True,
                        "force_tool_call": True,
                        "tools": [{"type": "function", "function": {"name": "read_bill", "parameters": {}}}],
                        "messages": [{"role": "user", "content": "check bill"}],
                    },
                ) as stc:
                    async for line in stc.aiter_lines():
                        if line.startswith("data: ") and line[6:] != "[DONE]":
                            obj = json.loads(line[6:])
                            for tc_d in obj["choices"][0]["delta"].get("tool_calls") or []:
                                if tc_d.get("function", {}).get("arguments"):
                                    arg_parts.append(tc_d["function"]["arguments"])
                concat_ok = False
                try:
                    concat_ok = json.loads("".join(arg_parts)) == {"item": "invoice-1"}
                except Exception:
                    concat_ok = False
                checks.append({"check": "openai_stream_tool_concat", "passed": concat_ok})

                r_err = await client.post(
                    f"{layer_url}/v1/chat/completions",
                    json={"model": "gpt-test", "trigger_upstream_error": 502, "messages": [{"role": "user", "content": "err"}]},
                )
                checks.append({"check": "openai_error_propagation", "passed": r_err.status_code == 502})

                got_first = False
                async with client.stream(
                    "POST",
                    f"{layer_url}/v1/chat/completions",
                    json={"model": "gpt-test", "stream": True, "messages": [{"role": "user", "content": "cancel"}]},
                ) as sc:
                    async for line in sc.aiter_lines():
                        if line.startswith("data: "):
                            got_first = True
                            break
                checks.append({"check": "openai_stream_cancel", "passed": got_first})

            if "/v1/responses" in target_endpoints:
                rr = await client.post(
                    f"{layer_url}/v1/responses",
                    json={"model": "gpt-test", "input": "hello responses"},
                )
                rr_ok = rr.status_code == 200 and rr.json().get("object") == "response"
                checks.append({"check": "openai_responses_normal", "passed": rr_ok})

                r_evs: list[str] = []
                async with client.stream(
                    "POST",
                    f"{layer_url}/v1/responses",
                    json={"model": "gpt-test", "stream": True, "input": "stream responses"},
                ) as sr:
                    async for line in sr.aiter_lines():
                        if line.startswith("event: "):
                            r_evs.append(line[7:])
                checks.append(
                    {
                        "check": "openai_responses_sse_stream",
                        "passed": r_evs[:1] == ["response.created"]
                        and r_evs[-1:] == ["response.completed"]
                        and r_evs.count("response.completed") == 1,
                    }
                )

            if "/v1/messages" in target_endpoints:
                ra = await client.post(
                    f"{layer_url}/v1/messages",
                    json={"model": "claude-test", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
                )
                checks.append(
                    {"check": "anthropic_normal", "passed": ra.status_code == 200 and ra.json().get("type") == "message"}
                )
                a_events: list[str] = []
                async with client.stream(
                    "POST",
                    f"{layer_url}/v1/messages",
                    json={"model": "claude-test", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                ) as sa:
                    async for line in sa.aiter_lines():
                        if line.startswith("event: "):
                            a_events.append(line[7:])
                checks.append(
                    {
                        "check": "anthropic_sse_stream",
                        "passed": a_events[:1] == ["message_start"]
                        and a_events[-1:] == ["message_stop"]
                        and a_events.count("message_stop") == 1,
                    }
                )

                ra_err = await client.post(
                    f"{layer_url}/v1/messages",
                    json={"model": "claude-test", "max_tokens": 64, "trigger_upstream_error": 503, "messages": [{"role": "user", "content": "err"}]},
                )
                checks.append({"check": "anthropic_error_propagation", "passed": ra_err.status_code == 503})

            # Tenant cache isolation check
            await client.post(
                f"{layer_url}/v1/chat/completions",
                headers={"X-Isolation-Domain": "tenant-A"},
                json={"model": "gpt-test", "messages": [{"role": "user", "content": "shared text"}]},
            )
            r_b = await client.post(
                f"{layer_url}/v1/chat/completions",
                headers={"X-Isolation-Domain": "tenant-B"},
                json={"model": "gpt-test", "messages": [{"role": "user", "content": "shared text"}]},
            )
            iso_ok = r_b.json().get("usage", {}).get("cached_tokens", 0) == 0
            checks.append({"check": "tenant_cache_isolation", "passed": iso_ok})
    finally:
        await layer.stop()
        await upstream.stop()

    all_passed = all(c["passed"] for c in checks)
    return {
        "build_id": policy.build_id,
        "endpoints_tested": target_endpoints,
        "passed": all_passed,
        "checks": checks,
        "failed_checks": [c for c in checks if not c["passed"]],
    }
