"""Integration tests over TCP with synthetic data. No provider credential required."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
import tempfile
from pathlib import Path
from aiohttp import web
import httpx
import pytest
from agent_cost_layer.http_proxy import check_policy, make_app, policy_document, transform
from agent_cost_layer.probes import specs
from agent_cost_layer.proxy_trial import decode, proxy_process


@asynccontextmanager
async def running(app, socket=None):
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.UnixSite(runner, str(socket)) if socket else web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        yield None if socket else f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


def proposal(*ids):
    return policy_document(dict(ordered_actions=specs(ids)))


def example():
    return dict(
        model="test",
        input=[dict(role="system", content="Export item to JSON"), dict(role="user", content="item")],
    )


@pytest.mark.parametrize(
    "url", ["file:///tmp/service", "//target", "https://user@upstream", "https://upstream/v1?token=x"]
)
def test_only_fixed_upstreams(url):
    with pytest.raises(ValueError):
        make_app(url)


@pytest.mark.parametrize("action", ["18", "19", "20", "21", "15"])
def test_no_host_actions(action):
    with pytest.raises(ValueError):
        check_policy(proposal(action))
    with pytest.raises(ValueError):
        check_policy(
            policy_document(dict(ordered_actions=[dict(action_id="03", params={"write_by_session": {}})]))
        )


def test_scope_and_existing_keys():
    body = example()
    policy = proposal("03")
    a, b = [transform(body, "/responses", policy, t) for t in ["alpha", "beta"]]
    assert a["prompt_cache_key"] != b["prompt_cache_key"]
    assert transform(a, "/responses", policy, "beta") == a
    assert transform(body, "/messages", policy, "beta") == body
    assert transform(body, "/responses", dict(policy, trigger={"match": {"model": "none"}}), "beta") == body
    for t in [{"model": "none"}, {"match": {"state_version": "fresh"}}]:
        with pytest.raises(ValueError):
            check_policy(dict(policy, trigger=t))
    for k in ["_history_optional", "tenant_id", "endpoint", "session_class", "protocol"]:
        original = dict(body, **{k: "ignored"})
        assert transform(original, "/responses", proposal("23"), "x") == original


async def test_every_route_headers_and_status():
    logs = []

    async def serve(req):
        logs.append((req.path_qs, req.headers, await req.read()))
        return web.Response(
            body=b'{"error":"busy"}',
            status=429,
            headers={
                "Retry-After": "7",
                "X-Request-Id": "q",
                "X-Layer-Proof": "fake",
                "Set-Cookie": "id=one; Path=/",
            },
        )

    app = web.Application()
    app.router.add_post("/{tail:.*}", serve)
    async with running(app) as root, running(make_app(root + "/custom")) as proxy:
        for version, suffix in [("v1", "messages"), ("v1", "chat/completions"), ("v1", "responses")]:
            async with httpx.AsyncClient(base_url=proxy, trust_env=False) as client:
                h = {
                    "Authorization": "Bearer " + version,
                    "x-api-key": suffix,
                    "anthropic-version": "2023-06-01",
                    "connection": "x-local",
                    "x-local": "remove",
                    "x-layer-proof": "remove",
                }
                resp = await client.post(f"/{version}/{suffix}?q=a%2Fb", headers=h, content=b'{ "a": 1 }')
                assert resp.status_code == 429 and resp.content == b'{"error":"busy"}'
                assert resp.headers["retry-after"] == "7" and resp.headers["x-request-id"] == "q"
                assert "x-layer-proof" not in resp.headers
                path, headers, raw = logs[-1]
                assert path == "/custom/" + suffix + "?q=a%2Fb" and raw == b'{ "a": 1 }'
                assert all(headers[k] == h[k] for k in ["Authorization", "x-api-key", "anthropic-version"])
                assert not {"x-local", "x-layer-proof", "cookie"} & {k.lower() for k in headers}
                assert (await client.post("/v1/responses", content=b"bad")).status_code == 400
                assert (await client.post("/admin/reload", json={})).status_code == 404
        assert len(logs) == 3


async def test_sse_first_event_before_upstream_finishes():
    unblock = asyncio.Event()

    async def serve(req):
        res = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await res.prepare(req)
        await res.write(b"data: first\n\n")
        await asyncio.wait_for(unblock.wait(), 5)
        await res.write(b"data: [DONE]\n\n")
        return res

    app = web.Application()
    app.router.add_post("/v1/chat/completions", serve)
    async with running(app) as root, running(make_app(root)) as proxy, httpx.AsyncClient(
        trust_env=False
    ) as client:
        async with client.stream("POST", proxy + "/v1/chat/completions", json={"stream": True}) as res:
            assert res.headers["content-type"].startswith("text/event-stream")
            stream = res.aiter_raw()
            assert await asyncio.wait_for(anext(stream), 2) == b"data: first\n\n"
            unblock.set()
            assert b"".join([chunk async for chunk in stream]) == b"data: [DONE]\n\n"


async def test_separate_process_with_policy():
    seen = []

    async def echo(req):
        seen.append(await req.json())
        return web.json_response({"response": "result"})

    app = web.Application()
    app.router.add_post("/", echo)
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        sock = Path(d) / "fake.sock"
        async with running(app, sock), proxy_process(proposal("23"), sock) as endpoint:
            body = example()
            r = await endpoint.post("http://localhost/", json=body)
            assert r.json() == {"response": "result"} and "x-layer-proof" not in r.headers
            p = r.extensions["wire_proof"]
            assert p["pid"] != os.getpid() and p["changed"] and not p["cache_key"]
            assert set(seen[0]) == {"model", "input", "text"}
            assert seen[0]["text"]["format"]["type"] == "json_object" and "text" not in body
            with pytest.raises(ValueError):
                decode(json.dumps(p), body, endpoint.pid, "stale")
            with pytest.raises(ValueError):
                decode(json.dumps(p), {}, endpoint.pid, endpoint.policy)
