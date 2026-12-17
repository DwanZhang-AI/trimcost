"""Provider gateway with guarded context, scoped routing hints and automatic rollback."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlsplit

import httpx
from aiohttp import web

from .actions import apply_ordered_actions, validate_action_composition
from .probes import KINDS, project_wire
from .util import digest
from .context_management import guard, PrefixMemory
from .http_quality import ProxyGuard
from .http_online import LiveTraffic
from .http_observation import ResponseMeter
from .http_controls import validate_route, route_model, cap_output

ROUTES = {
    "/chat/completions": "openai_chat_completions",
    "/responses": "openai_responses",
    "/messages": "anthropic_messages",
}
HTTP_HANDLERS = frozenset({"03", "12", "23"})
HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "expect",
    "x-layer-proof",
    "x-cost-request-id",
    "x-cost-task-id",
}
PROOF = "X-Layer-Proof"


def policy_document(policy):
    if policy is None:
        return {"ordered_actions": [{"action_id": "00"}], "trigger": None, "capabilities": None}
    if isinstance(policy, dict):
        return {k: policy.get(k) for k in ("ordered_actions", "trigger", "capabilities")}
    return {k: getattr(policy, k) for k in ("ordered_actions", "trigger", "capabilities")}


def check_policy(policy):
    from .actions import validate_trigger_rule

    trigger = policy["trigger"] or {}
    if set(trigger) - {"match"} or not isinstance(trigger.get("match", {}), dict):
        raise ValueError("Expected an HTTP trigger with a match object")
    validate_trigger_rule(trigger)
    if set(trigger.get("match", {})) - {
        "protocol",
        "endpoint",
        "model",
        "stream",
        "has_tools",
        "message_count",
        "request_tokens_ge",
    }:
        raise ValueError("Trigger needs information outside the HTTP request")
    actions = policy["ordered_actions"]
    if (
        not actions
        or len({a["action_id"] for a in actions}) != len(actions)
        or any(a["action_id"] == "03" for a in actions[:-1])
        or any(a["action_id"] == "00" for a in actions[1:])
        or len(actions) > 1
        and actions[0]["action_id"] == "00"
        or not validate_action_composition(actions, available_capabilities=policy["capabilities"])["valid"]
    ):
        raise ValueError("Invalid proxy action composition")
    for a in actions:
        code = a["action_id"]
        params = a.get("params") or {}
        if code == "22":
            validate_route(params)
            continue
        if (
            code == "23"
            and set(params) == {"max_output_tokens"}
            and type(params["max_output_tokens"]) is int
            and params["max_output_tokens"] > 0
        ):
            continue
        if code in HTTP_HANDLERS and params == {"trial_handler": KINDS[code]}:
            continue
        if code in {"00", "09", "13", "15"} and "trial_handler" not in params:
            continue
        raise ValueError(f"Action {code} requires capabilities outside the HTTP boundary")


def transform(body, suffix, policy, scope, *, applied=None, memory=None):
    # No task id, session class, workflow state, archive permissions, or provider credentials.
    if (
        not isinstance(body, dict)
        or not body.get("model")
        or policy["ordered_actions"][0]["action_id"] == "00"
    ):
        return body
    if any(
        k.startswith("_")
        or k in {"session_class", "isolation_domain", "host_signals", "tenant_id", "protocol", "endpoint"}
        for k in body
    ):
        return body
    from .actions import evaluate_trigger

    if policy["trigger"] and not evaluate_trigger(
        policy["trigger"],
        dict(body, protocol=ROUTES[suffix], endpoint="/v1" + suffix, isolation_domain=scope),
    ):
        return body
    wire = body
    effects = []
    for action in policy["ordered_actions"]:
        req = dict(wire, protocol=ROUTES[suffix], endpoint="/v1" + suffix, isolation_domain=scope)
        if action["action_id"] == "22" or (
            action["action_id"] == "23" and "max_output_tokens" in action.get("params", {})
        ):
            result = (
                route_model(wire, action["params"])
                if action["action_id"] == "22"
                else cap_output(wire, suffix, action["params"]["max_output_tokens"])
            )
            if result != wire:
                effects.append(action["action_id"])
            wire = result
            continue

        def compute():
            tr = apply_ordered_actions(req, [action], available_capabilities=policy["capabilities"])
            return None if tr.fallback_to_passthrough else project_wire(wire, tr)

        if memory is not None and suffix == "/responses" and action["action_id"] == "03":
            result = memory.route(wire, scope, digest(policy), compute)
        else:
            result = compute()
        if result is None:
            return body
        if suffix != "/responses" and "text" in result and "text" not in body:
            return body
        if suffix != "/responses" and "prompt_cache_key" not in body:
            result.pop("prompt_cache_key", None)
        if result != wire:
            effects.append(action["action_id"])
        wire = result
    layout = "09" in effects and any(
        a["action_id"] == "09" and a.get("params") == {"data_before_question": True}
        for a in policy["ordered_actions"]
    )
    if not guard(body, wire, layout=layout):
        return body
    if applied is not None:
        applied.extend(effects)
    return wire


def _headers(items):
    blocked = HOP | {
        part.strip().lower() for k, v in items if k.lower() == "connection" for part in v.split(",")
    }
    return [(k, v) for k, v in items if k.lower() not in blocked]


def select_policy(policies, suffix, body, scope):
    from .actions import evaluate_trigger

    if not isinstance(body, dict) or not body.get("model"):
        return policy_document(None)
    context = dict(body, protocol=ROUTES[suffix], endpoint="/v1" + suffix, isolation_domain=scope)
    hits = [p for p in policies if not p["trigger"] or evaluate_trigger(p["trigger"], context)]
    return hits[0] if len(hits) == 1 else policy_document(None)


def make_app(upstream, policy=None, *, socket=None, verdict=None, online=None, additional=()):
    """An explicit upstream is fixed at startup. Never use the caller's Host as the destination."""
    policies = [policy_document(p) for p in (policy, *additional)]
    if (socket and (online or additional)) or (additional and not online):
        raise ValueError("Live routing cannot change a frozen trial")
    for route in policies:
        check_policy(route)
    url = urlsplit(upstream)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("Expected an upstream base URL without credentials or query")
    base = upstream.rstrip("/")
    if url.path.rstrip("/") == "":
        base += "/v1"
    app = web.Application(client_max_size=64 * 1024 * 1024)
    memory = PrefixMemory()
    monitor = ProxyGuard(policies[0], verdict)
    if socket and verdict is not None:
        raise ValueError("Cannot change a frozen evaluation arm")
    client = httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=socket), timeout=80 if socket else 120, trust_env=False
    )

    async def cleanup(app):
        await client.aclose()

    app.on_cleanup.append(cleanup)

    async def relay(request):
        suffix = next(k for k in ROUTES if request.path.endswith(k))
        if request.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise web.HTTPUnsupportedMediaType(text="Use a JSON request body without compression")
        raw = await request.read()
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError):
            raise web.HTTPBadRequest(text="Malformed JSON")
        # Partition routing hints by the original credential, without retaining or logging it.
        scope = digest(
            [
                request.headers.get(k)
                for k in ("Authorization", "x-api-key", "OpenAI-Organization", "OpenAI-Project")
            ]
        )[7:23]
        applied = []
        authenticated = request.headers.get("Authorization") or request.headers.get("x-api-key")
        started = time.monotonic()
        policy = policies[0] if len(policies) == 1 else select_policy(policies, suffix, body, scope)
        sent = (
            body
            if monitor.disabled and not online
            else transform(
                body, suffix, policy, scope, applied=applied, memory=memory if authenticated else None
            )
        )
        ticket = None
        if applied and online:
            ticket = online.start(policy, scope, suffix, body, verdict, request.headers.get("X-Cost-Task-Id"))
            if not ticket or ticket[2] == "baseline":
                sent = body
                applied.clear()
        watch = bool(ticket or (applied and not socket))

        def observe(**event):
            if not watch:
                return
            event["latency_ms"] = (time.monotonic() - started) * 1000
            if ticket:
                online.finish(ticket, **event)
            else:
                monitor.record(arm="candidate", **event)

        if sent != body:
            raw = json.dumps(sent, ensure_ascii=False, separators=(",", ":")).encode()
        target = "http://localhost/" if socket else base + suffix
        if request.rel_url.raw_query_string:
            target += "?" + request.rel_url.raw_query_string
        # Building a fresh Request avoids inheriting any other caller's cookies.
        outgoing = httpx.Request("POST", target, headers=_headers(list(request.headers.items())), content=raw)
        if watch:
            outgoing.headers["Accept-Encoding"] = "identity"
        try:
            resp = await client.send(outgoing, stream=True, follow_redirects=False)
        except asyncio.CancelledError:
            observe(abort=True, unit_cost=None)
            raise
        except httpx.TimeoutException:
            observe(error=True, unit_cost=None)
            raise web.HTTPGatewayTimeout()
        except httpx.HTTPError:
            observe(error=True, unit_cost=None)
            raise web.HTTPBadGateway()
        try:
            headers = _headers(resp.headers.multi_items())
            if ticket:
                headers.append(("X-Cost-Request-Id", ticket[0]))
            if socket:
                # Private harness only. No payload, provider key, task data, or result in this receipt.
                key = "prompt_cache_key"
                proof = dict(
                    applied=applied,
                    expected=[a["action_id"] for a in policy["ordered_actions"]],
                    pid=os.getpid(),
                    policy=digest(policy),
                    original=digest(body),
                    sent=digest(sent),
                    changed={k: v for k, v in body.items() if k != key}
                    != {k: v for k, v in sent.items() if k != key},
                    cache_key=body.get(key) != sent.get(key),
                )
                headers.append((PROOF, json.dumps(proof, separators=(",", ":"))))
            response = web.StreamResponse(status=resp.status_code, headers=headers)
            await response.prepare(request)
            meter = None
            if watch and resp.status_code == 200:
                meter = ResponseMeter(resp.headers, sent.get("text") != body.get("text") and "23" in applied)
            async for part in resp.aiter_raw():
                if meter:
                    meter.feed(part)
                await response.write(part)
            await response.write_eof()
            cost, critical, abort = (
                meter.finish(sent.get("model"), online.prices if online else {},
                             raw=bool(online and online.objective == "raw_tokens"))
                if meter
                else (None, False, False)
            )
            observe(error=resp.status_code >= 400, unit_cost=cost, critical=critical, abort=abort)
            return response
        except (httpx.HTTPError, ConnectionError, asyncio.CancelledError):
            observe(abort=True, unit_cost=None)
            raise
        finally:
            await resp.aclose()

    for path in ROUTES:
        app.router.add_post("/v1" + path, relay)
    return app


async def serve(args):
    policy = online = operator = None
    additional = []
    if args.upstream_socket:
        policy = json.loads(sys.stdin.buffer.readline())
    elif args.reviewed_trial:
        from .proxy import ActiveLayerPolicy

        policy = ActiveLayerPolicy.from_reviewed_trial(args.reviewed_trial)
    elif args.release_bundle:
        from .proxy import ActiveLayerPolicy
        from .online import RolloutController

        releases = []
        for path in args.release_bundle:
            bundle = json.loads(path.read_text())
            RolloutController().deploy_release_bundle(bundle, initial_stage="full")
            releases.append(ActiveLayerPolicy.from_runtime_dict(bundle["policy_runtime"]))
        policy, *additional = releases
    if args.release_bundle or args.online_config:
        opts = json.loads(args.online_config.read_text()) if args.online_config else {}
        online = LiveTraffic(**opts)
    verdict = None
    if args.quality_verdict:
        verdict = json.loads(args.quality_verdict.read_text()) or {}
    app = make_app(
        args.upstream or "http://localhost",
        policy,
        socket=args.upstream_socket,
        verdict=verdict,
        online=online,
        additional=additional,
    )
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
    await runner.setup()
    try:
        if args.control_socket:
            path = args.control_socket
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = path.parent.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077 or os.path.lexists(path):
                raise ValueError("Use a new control socket in a private directory owned by this user")
            operator = web.AppRunner(online.operator_app(), access_log=None)
            await operator.setup()
            await web.UnixSite(operator, str(path)).start()
        site = web.TCPSite(runner, "127.0.0.1", args.port)
        await site.start()
        port = runner.addresses[0][1]
        print(
            json.dumps(
                dict(
                    base_url=f"http://127.0.0.1:{port}",
                    pid=os.getpid(),
                    policy=digest(policy_document(policy)),
                )
            ),
            flush=True,
        )
        if args.upstream_socket:
            await asyncio.to_thread(sys.stdin.buffer.read, 1)
        else:
            stopped = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, stopped.set)
            await stopped.wait()
    finally:
        await runner.cleanup()
        if operator:
            await operator.cleanup()
            args.control_socket.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Local OpenAI and Anthropic HTTP gateway")
    upstream = parser.add_mutually_exclusive_group(required=True)
    upstream.add_argument("--upstream", help="Trusted provider base URL, e.g. https://api.openai.com/v1")
    upstream.add_argument("--upstream-socket", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=8080)
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--reviewed-trial", type=Path, help="Test a locally reviewed policy in a sandbox")
    plans.add_argument(
        "--release-bundle", type=Path, action="append", help="One verified release per trigger"
    )
    parser.add_argument("--online-config", type=Path, help="Live monitoring thresholds and price cards")
    parser.add_argument(
        "--control-socket", type=Path, help="Operator-only Unix socket for /feedback and /status"
    )
    parser.add_argument(
        "--quality-verdict", type=Path, help="Optional local policy-bound veto, never a release authorization"
    )
    args = parser.parse_args()
    if args.control_socket and not (args.online_config or args.release_bundle):
        parser.error("Feedback requires live monitoring")
    if args.release_bundle and len(args.release_bundle) > 1 and args.quality_verdict:
        parser.error("A single policy veto cannot cover multiple releases")
    if (
        not 0 <= args.port <= 65535
        or args.upstream_socket
        and (args.reviewed_trial or args.release_bundle or args.online_config)
    ):
        parser.error("Invalid proxy configuration")
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
