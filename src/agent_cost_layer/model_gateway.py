"""Production Model Gateway: OpenAI-compatible Client, Ordered Async ModelLogWriter, Usage Tracker & Class-2 Retry.

- Reads API keys strictly from process environment at request time; NEVER logs, prints, or persists keys.
- Retries transient HTTP 429/5xx/network errors with exponential backoff, jitter, and `Retry-After` honoring.
- Raises `ContextTooLargeError` immediately on HTTP 413 / `context_length_exceeded` (never retries verbatim).
- Persists every sanitized model request/response asynchronously via `ModelLogWriter` with `flush()` guaranteed
  before checkpoint creation.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .recovery import ContextTooLargeError, TransientModelError


DECISION_MODEL = os.environ.get("TRIMCOST_MODEL", "").strip()
DECISION_MODEL_VERSION = os.environ.get("TRIMCOST_MODEL_VERSION", "").strip() or DECISION_MODEL


class ModelResponseError(RuntimeError):
    """A provider response cannot be used as evidence of a completed model call."""


def _token_fields(usage: Any) -> dict[str, Any] | None:
    """Keep only counters, never arbitrary provider metadata, in audit logs."""
    if not isinstance(usage, dict):
        return None
    counters = {}
    for key, value in usage.items():
        if key.endswith("_tokens") and type(value) is int and value >= 0:
            counters[key] = value
        elif key.endswith("_tokens_details") and isinstance(value, dict):
            counters[key] = _token_fields(value)
    return counters


def _response_usage(raw: dict[str, Any]) -> dict[str, Any]:
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        raise ModelResponseError("Decision model response missing usage")
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        if type(usage.get(field)) is not int or usage[field] < 0:
            raise ModelResponseError(f"Decision model response missing or invalid usage.{field}")
    if usage["total_tokens"] != usage["input_tokens"] + usage["output_tokens"]:
        raise ModelResponseError("Decision model usage.total_tokens is inconsistent")
    for field in ("input_tokens_details", "output_tokens_details"):
        details = usage.get(field)
        if details is not None and not isinstance(details, dict):
            raise ModelResponseError(f"Decision model invalid usage.{field}")
    return usage


def validate_decision_response(raw: dict[str, Any]) -> None:
    """Reject incomplete, unmetered or incorrectly routed Responses results."""
    if not isinstance(raw, dict):
        raise ModelResponseError("Decision model expected a JSON response object")
    if not DECISION_MODEL_VERSION or raw.get("model") != DECISION_MODEL_VERSION:
        raise ModelResponseError(f"Decision model response.model mismatch, expected {DECISION_MODEL_VERSION}")
    if not isinstance(raw.get("id"), str) or not raw["id"].strip():
        raise ModelResponseError("Decision model missing response.id")
    if raw.get("status") != "completed" or raw.get("error"):
        details = raw.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        status = raw.get("status")
        state = status if status in ("incomplete", "failed", "cancelled", "queued", "in_progress") else "missing/invalid"
        why = " (max_output_tokens)" if reason == "max_output_tokens" else ""
        raise ModelResponseError(f"Decision model response.status={state}{why}")
    usage = _response_usage(raw)
    if not usage["input_tokens"] or not usage["output_tokens"]:
        raise ModelResponseError("Decision model completed response has zero input or output usage")
    output = raw.get("output")
    if not isinstance(output, list) or not output:
        raise ModelResponseError("Decision model missing response.output")
    usable = False
    for item in output:
        if not isinstance(item, dict) or item.get("status") not in (None, "completed"):
            raise ModelResponseError("Decision model incomplete response.output item")
        if item.get("type") == "function_call":
            if not all(isinstance(item.get(k), str) and item[k] for k in ("call_id", "name", "arguments")):
                raise ModelResponseError("Decision model incomplete function_call")
            usable = True
        elif item.get("type") == "message":
            usable |= any(
                isinstance(part, dict) and part.get("type") in ("output_text", "text")
                and isinstance(part.get("text"), str) and bool(part["text"].strip())
                for part in item.get("content") or []
            )
    if not usable:
        raise ModelResponseError("Decision model returned no text or function calls")


@dataclass(frozen=True)
class ModelEndpointConfig:
    """Configuration for an OpenAI-compatible model endpoint (e.g., OpenAI, vLLM, or local test server)."""

    base_url: str
    model: str
    api_key_env: str | None = "OPENAI_API_KEY"
    api_key_override: str | None = None
    api_style: str = "chat_completions"  # "chat_completions" | "responses"
    timeout_seconds: float = 120.0
    temperature: float | None = 0.0
    max_tokens: int | None = 4096
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("Supply a model ID. Set TRIMCOST_MODEL for decision roles.")

    def resolve_api_key(self) -> str:
        if self.api_key_override is not None:
            return self.api_key_override
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""


class ModelUsageTracker:
    """Thread-safe/async-safe per-role and global model token usage tracker."""

    def __init__(self) -> None:
        self.by_role: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "calls": 0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        )

    def record(self, role: str, usage: dict[str, Any] | None) -> None:
        bucket = self.by_role[role]
        bucket["calls"] += 1
        if not usage:
            return
        p = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        c = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        h = int(usage.get("cached_tokens", details.get("cached_tokens", usage.get("cache_read_input_tokens", 0))) or 0)
        w = int(usage.get("cache_write_tokens", details.get("cache_write_tokens", usage.get("cache_creation_input_tokens", 0))) or 0)
        bucket["prompt_tokens"] += p
        bucket["cached_tokens"] += h
        bucket["cache_write_tokens"] += w
        bucket["completion_tokens"] += c
        bucket["total_tokens"] += int(usage.get("total_tokens", p + c) or (p + c))

    def snapshot(self) -> dict[str, Any]:
        totals = {
            "calls": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        for b in self.by_role.values():
            for k in totals:
                totals[k] += b[k]
        return {"totals": totals, "by_role": {k: dict(v) for k, v in sorted(self.by_role.items())}}


class ModelLogWriter:
    """Ordered async background JSONL writer for sanitized model call logs."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._queues: dict[str, deque[dict[str, Any]]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.written_count: int = 0

    def submit(self, role: str, entry: dict[str, Any]) -> None:
        q = self._queues.setdefault(role, deque())
        q.append(entry)
        if role not in self._tasks or self._tasks[role].done():
            self._tasks[role] = asyncio.create_task(self._drain(role))

    async def _drain(self, role: str) -> None:
        q = self._queues[role]
        path = self.log_dir / f"{role}.jsonl"
        while q:
            item = q[0]
            line = json.dumps(item, ensure_ascii=False) + "\n"
            await asyncio.to_thread(self._append_line, path, line)
            q.popleft()
            self.written_count += 1
        self._queues.pop(role, None)

    @staticmethod
    def _append_line(path: Path, line: str) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    async def flush(self, timeout: float = 30.0) -> None:
        """Ensure every buffered model log record is flushed to disk before checkpointing."""
        pending = [t for t in self._tasks.values() if not t.done()]
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=timeout)


class ModelGatewayClient:
    """Async OpenAI-compatible model gateway with Class-2 retries, 413 detection, logging & usage tracking."""

    def __init__(
        self,
        endpoint: ModelEndpointConfig,
        *,
        log_dir: Path | None = None,
        max_retries: int = 4,
        initial_delay_s: float = 0.25,
        max_delay_s: float = 8.0,
    ) -> None:
        self.endpoint = endpoint
        self.budget = None
        self.max_retries = max_retries
        self.initial_delay_s = initial_delay_s
        self.max_delay_s = max_delay_s
        self.usage = ModelUsageTracker()
        self.logs = ModelLogWriter(log_dir) if log_dir is not None else None
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            loopback = httpx.URL(self.endpoint.base_url).host in {"127.0.0.1", "localhost", "::1"}
            self._client = httpx.AsyncClient(timeout=self.endpoint.timeout_seconds, trust_env=not loopback)
        return self._client

    async def close(self) -> None:
        if self.logs is not None:
            await self.logs.flush()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _chat_url(self) -> str:
        base = self.endpoint.base_url.rstrip("/")
        if self.endpoint.api_style == "responses":
            if base.endswith("/responses"):
                return base
            return base + "/responses"
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    @staticmethod
    def _build_responses_payload(
        *,
        endpoint: ModelEndpointConfig,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        sys_parts = [str(m["content"]) for m in messages if m.get("role") == "system" and m.get("content")]
        inp_items: list[dict[str, Any]] = []
        if sys_parts:
            # Keep shared system messages at the beginning of the input.
            inp_items.append({"role": "system", "content": "\n\n".join(sys_parts)})
        for m in messages:
            role = m.get("role")
            if role == "system":
                continue
            if role == "assistant":
                if m.get("content"):
                    inp_items.append({"role": "assistant", "content": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    inp_items.append(
                        {
                            "type": "function_call",
                            "call_id": str(tc.get("id", "")),
                            "name": str(fn.get("name", "")),
                            "arguments": str(fn.get("arguments") or "{}"),
                        }
                    )
            elif role == "tool":
                inp_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(m.get("tool_call_id", "")),
                        "output": str(m.get("content") or ""),
                    }
                )
            else:
                inp_items.append({"role": str(role or "user"), "content": str(m.get("content") or "")})

        payload: dict[str, Any] = {
            **endpoint.extra_body,
            "model": endpoint.model,
            "input": inp_items,
        }
        if endpoint.model == DECISION_MODEL:
            # Use endpoint sampling defaults for decision calls. Leave
            # reasoning unspecified unless explicitly supplied via extra_body.
            payload.pop("temperature", None)
        if endpoint.max_tokens is not None:
            payload["max_output_tokens"] = endpoint.max_tokens
        if tools:
            resp_tools: list[dict[str, Any]] = []
            for t in tools:
                if t.get("type") == "function" and isinstance(t.get("function"), dict):
                    fn = t["function"]
                    resp_tools.append(
                        {
                            "type": "function",
                            "name": fn["name"],
                            "description": fn.get("description", ""),
                            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                        }
                    )
                else:
                    resp_tools.append(t)
            payload["tools"] = resp_tools
        return payload

    @staticmethod
    def _adapt_responses_to_chat(raw: dict[str, Any]) -> dict[str, Any]:
        """Convert Responses API JSON into Chat Completions shape for `llm_agent.py`."""
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for item in raw.get("output") or []:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str):
                        text_parts.append(c["text"])
            elif itype == "function_call":
                tool_calls.append(
                    {
                        "id": str(item.get("call_id") or item.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(item.get("name") or ""),
                            "arguments": str(item.get("arguments") or "{}"),
                        },
                    }
                )
        content = "".join(text_parts) if text_parts else (raw.get("output_text") or None)
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return {
            "id": raw.get("id"),
            "object": "chat.completion",
            "model": raw.get("model"),
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": raw.get("usage") or {},
            "_raw_responses": raw,
        }

    async def chat_completion(
        self,
        *,
        role: str,
        thread_id: str,
        request_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one model call (Chat Completions or Responses API) with retry, 413 detection, usage & audit logging."""
        decision_call = self.endpoint.model == DECISION_MODEL
        if decision_call and self.endpoint.api_style != "responses":
            raise ValueError("Decision model requires api_style='responses'")
        if self.endpoint.api_style == "responses":
            payload = self._build_responses_payload(
                endpoint=self.endpoint, messages=messages, tools=tools
            )
        else:
            payload = {
                "model": self.endpoint.model,
                "messages": messages,
                **self.endpoint.extra_body,
            }
            if self.endpoint.temperature is not None:
                payload["temperature"] = self.endpoint.temperature
            if self.endpoint.max_tokens is not None:
                payload["max_tokens"] = self.endpoint.max_tokens
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if response_format:
                payload["response_format"] = response_format

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self.endpoint.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        client = await self._get_client()
        url = self._chat_url()
        attempt = 0
        last_exc: Exception | None = None

        while True:
            attempt += 1
            budget = self.budget
            if budget:
                reserved = budget.reserve_call(role, payload)
            t0 = time.monotonic()
            try:
                resp = await client.post(url, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError, OSError) as exc:
                last_exc = TransientModelError(f"Transport error: {exc}")
                if attempt > self.max_retries:
                    raise last_exc from exc
                delay = min(self.max_delay_s, self.initial_delay_s * (2 ** (attempt - 1))) * random.uniform(0.8, 1.2)
                await asyncio.sleep(delay)
                continue

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            status = resp.status_code

            # Never propagate an upstream response body that could echo auth headers.
            if status == 413:
                raise ContextTooLargeError(f"HTTP 413 context too large on {role}")

            if status == 400 and "context_length_exceeded" in resp.text:
                raise ContextTooLargeError(f"Context length exceeded on {role}")

            if status == 429 and budget:
                try:
                    data = resp.json()
                except ValueError:
                    data = None
                if (
                    isinstance(data, dict)
                    and isinstance(data.get("error"), dict)
                    and data["error"].get("code") == "RateLimitExceeded.EndpointRPMExceeded"
                    and data.get("usage") is None
                    and data.get("id") is None
                ):
                    budget.reject_rpm(role, reserved)

            if status in (429, 500, 502, 503, 504):
                last_exc = TransientModelError(f"HTTP {status} on {role}", status_code=status)
                if attempt > self.max_retries:
                    raise last_exc
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = min(self.max_delay_s, float(retry_after))
                else:
                    delay = min(self.max_delay_s, self.initial_delay_s * (2 ** (attempt - 1))) * random.uniform(0.8, 1.2)
                await asyncio.sleep(delay)
                continue

            if status >= 400:
                raise RuntimeError(f"Non-retryable model error HTTP {status} on {role}")

            try:
                raw_data = resp.json()
            except ValueError as exc:
                raise ModelResponseError(f"Invalid JSON model response on {role}") from exc
            if not isinstance(raw_data, dict):
                raise ModelResponseError(f"Expected model response object on {role}")
            # A truncated response can still be billable. Keep its metering while
            # withholding the response from downstream agents and experiment gates.
            rejected = None
            if decision_call:
                try:
                    validate_decision_response(raw_data)
                except ModelResponseError as exc:
                    rejected = exc
            data = raw_data
            if not rejected and self.endpoint.api_style == "responses":
                data = self._adapt_responses_to_chat(raw_data)
            usage = _token_fields(raw_data.get("usage"))
            if budget:
                budget.settle_call(role, reserved, usage)
            self.usage.record(role, usage)
            if self.logs is not None:
                self.logs.submit(
                    role,
                    {
                        "at": time.time(),
                        "role": role,
                        "thread_id": thread_id,
                        "request_id": request_id,
                        "model": self.endpoint.model,
                        "response_id": raw_data.get("id"),
                        "returned_model": raw_data.get("model"),
                        "response_status": raw_data.get("status"),
                        "attempt": attempt,
                        "elapsed_ms": elapsed_ms,
                        "message_count": len(messages),
                        "tool_count": len(tools or []),
                        "usage": usage,
                        "finish_reason": "rejected" if rejected else ((data.get("choices") or [{}])[0]).get("finish_reason"),
                    },
                )
            if rejected:
                raise rejected
            return data
