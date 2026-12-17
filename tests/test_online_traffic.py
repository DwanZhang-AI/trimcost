"""Real HTTP requests to a local provider. No external models or credentials."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import httpx
import pytest
from aiohttp import web

from agent_cost_layer.http_observation import ResponseMeter, receipt_cost
from agent_cost_layer.http_online import LiveTraffic
from agent_cost_layer.http_proxy import make_app
from agent_cost_layer.batch import _prices
from test_http_proxy import proposal, example, running


def provider_app(handler):
    app = web.Application()
    app.router.add_post("/v1/responses", handler)
    return app


def reply(n=50):
    result = dict(model="test", output=[dict(type="message", content=[dict(type="output_text", text="{}")])])
    if n is not None:
        result["usage"] = dict(input_tokens=n, output_tokens=2)
    return web.json_response(result)


def test_receipt_pricing():
    p = _prices({"pricing": None}, [])
    assert (
        receipt_cost(dict(input_tokens=50, input_tokens_details={"cached_tokens": 25}, output_tokens=3), p)
        == 42
    )
    assert (
        receipt_cost(
            dict(prompt_tokens=50, prompt_tokens_details={"cached_tokens": 25}, completion_tokens=3), p
        )
        == 42
    )
    usage = dict(
        input_tokens=25,
        cache_read_input_tokens=25,
        cache_creation_input_tokens=6,
        cache_creation={"ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 2},
        output_tokens=3,
    )
    assert receipt_cost(usage, p) == 51
    assert receipt_cost(dict(usage, cache_creation_input_tokens=2), p) is None
    assert receipt_cost(dict(input_tokens=50, cached_tokens=100, output_tokens=1), p) is None
    assert receipt_cost({}, p) is None


@pytest.mark.parametrize(
    "packets,cost",
    [
        ([{"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}, "[DONE]"], 18),
        (
            [
                {"type": "response.output_text.delta", "delta": "hi"},
                {
                    "type": "response.completed",
                    "response": {"usage": {"input_tokens": 14, "output_tokens": 1}},
                },
            ],
            18,
        ),
        (
            [
                {
                    "type": "message_start",
                    "message": {
                        "usage": {"input_tokens": 7, "cache_read_input_tokens": 5, "output_tokens": 1}
                    },
                },
                {"type": "message_delta", "usage": {"output_tokens": 3}},
                {"type": "message_stop"},
            ],
            20,
        ),
    ],
)
def test_provider_streams(packets, cost):
    meter = ResponseMeter({"content-type": "text/event-stream"})
    for part in packets:
        data = part if isinstance(part, str) else json.dumps(part)
        wire = ("data: " + data + "\r\n\r\n").encode()
        for byte in wire:
            meter.feed(bytes([byte]))
    assert meter.finish("test", {}) == (cost, False, False)


@pytest.mark.parametrize("reason", ["cost", "latency", "missing"])
async def test_actual_rollback_is_scoped_and_persisted(tmp_path, reason):
    calls = []

    async def provider(req):
        raw = await req.json()
        assert "X-Cost-Task-Id" not in req.headers and "X-Cost-Request-Id" not in req.headers
        calls.append("text" in raw)
        if calls[-1]:
            if reason == "latency":
                await asyncio.sleep(0.09)
            if reason == "missing":
                return reply(None)
            return reply(500 if reason == "cost" else 30)
        return reply()

    opts = dict(min_samples=2, max_p95_ratio=1.5 if reason == "latency" else 1000, state_dir=tmp_path)
    live = LiveTraffic(**opts)
    async with running(provider_app(provider)) as root, httpx.AsyncClient(trust_env=False) as client:
        async with running(make_app(root, proposal("23"), online=live)) as url:
            for _ in range(5):
                res = await client.post(url + "/v1/responses", json=example())
                assert res.status_code == 200
            assert calls == (
                [False, False, True, False, False]
                if reason == "missing"
                else [False, False, True, True, False]
            )
            (group,) = live.status()["groups"].values()
            assert group["disabled"] and group["baseline_cost"] == 58
            assert reason in group["reason"]
            assert group["baseline_p95_ms"] > 0 and group["p95_ms"] > 0
            for _ in range(3):
                await client.post(url + "/v1/responses", json=example(), headers={"x-api-key": "other"})
            assert calls[-3:] == [False, False, True]
        async with running(make_app(root, proposal("23"), online=LiveTraffic(**opts))) as url:
            for _ in range(3):
                await client.post(url + "/v1/responses", json=example())
            assert not any(calls[-3:])
    assert len(calls) == 11


@pytest.fixture
def short_dir():
    with TemporaryDirectory(dir="/tmp") as d:
        yield Path(d)


async def test_unix_task_feedback_and_duplicate_rejection(short_dir):
    calls = []

    async def provider(req):
        calls.append("text" in await req.json())
        return reply(20 if calls[-1] else 50)

    live = LiveTraffic(min_samples=1, control_every=3, max_p95_ratio=1000)
    sock = short_dir / "operator"
    async with running(provider_app(provider)) as root, running(live.operator_app(), sock), running(
        make_app(root, proposal("23"), online=live)
    ) as url, httpx.AsyncClient(trust_env=False, base_url=url) as user, httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=str(sock)), base_url="http://localhost"
    ) as admin:
        assert (await user.get("/status")).status_code == 404
        assert (await user.post("/feedback", json={})).status_code == 404

        async def call(task):
            res = await user.post("/v1/responses", json=example(), headers={"X-Cost-Task-Id": task})
            return res.headers.get("X-Cost-Request-Id")

        ident = await call("a")
        assert ident == await call("a")
        assert (await admin.post("/feedback", json={"request_id": ident, "success": True})).status_code == 200
        ident = await call("b")
        assert ident == await call("b")
        feedback = dict(request_id=ident, success=False)
        assert (await admin.post("/feedback", json=feedback)).status_code == 200
        assert (await admin.post("/feedback", json=feedback)).status_code == 404
        assert not await call("c")
        assert calls == [False, False, True, True, False]
        (status,) = (await admin.get("/status")).json()["groups"].values()
        assert status["reason"] == "task_success_regression" and status["feedback_unit"] == "task"
        assert status["task_quality"]["candidate"] == dict(samples=1, success_rate=0)


async def test_mixed_routes_and_unpriced_baseline():
    calls = []

    async def provider(req):
        ob = await req.json()
        calls.append("text" in ob)
        if ob["model"] == "unpriced":
            return web.json_response({})
        return reply(10 if calls[-1] else 50)

    p = lambda model: dict(proposal("23"), trigger={"match": {"model": model}})
    live = LiveTraffic(min_samples=1, max_p95_ratio=1000)
    async with running(provider_app(provider)) as root, running(
        make_app(root, p("a"), additional=[p("b"), p("unpriced"), p("both"), p("both")], online=live)
    ) as url, httpx.AsyncClient(trust_env=False, base_url=url) as client:
        for model in ("a", "b", "a", "b", "other", "both", "unpriced", "unpriced"):
            await client.post("/v1/responses", json=dict(example(), model=model))
    assert calls == [False, False, True, True, False, False, False, False]
    groups = live.status()["groups"].values()
    assert any(g["phase"] == "waiting_for_priced_controls" and g["unpriced"] == 2 for g in groups)


async def test_stream_forwarding_and_missing_event_rollback():
    release = asyncio.Event()
    sent = []

    async def provider(req):
        sent.append("text" in await req.json())
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        await resp.write(b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n')
        await asyncio.wait_for(release.wait(), 2)
        if not sent[-1]:
            await resp.write(
                b'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":1}}}\n\n'
            )
        return resp

    live = LiveTraffic(min_samples=1, max_p95_ratio=1000)
    async with running(provider_app(provider)) as root, running(
        make_app(root, proposal("23"), online=live)
    ) as url, httpx.AsyncClient(trust_env=False, base_url=url) as client:
        async with client.stream("POST", "/v1/responses", json=dict(example(), stream=True)) as res:
            assert b'"ok"' in await asyncio.wait_for(anext(res.aiter_raw()), 2)
            release.set()
            await asyncio.sleep(0.02)
        for _ in range(2):
            await client.post("/v1/responses", json=dict(example(), stream=True))
        (status,) = live.status()["groups"].values()
        assert status["baseline_cost"] == 14
        assert status["disabled"] and "abort" in status["reason"]
        assert sent == [False, True, False]


async def test_standalone_cli_actual_task_feedback(short_dir):
    import sys
    from test_context_cache import run_http_trials

    root = short_dir / "run"
    await run_http_trials(root, {"max_output_tokens": 40}, False, ["23@40"], 1)
    settings = short_dir / "online.json"
    settings.write_text(json.dumps(dict(min_samples=1, max_p95_ratio=1000)))
    sock = short_dir / "admin.sock"
    calls = []

    async def provider(req):
        calls.append((await req.json())["max_output_tokens"])
        return reply(calls[-1])

    async with running(provider_app(provider)) as upstream:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            "-m",
            "agent_cost_layer.http_proxy",
            "--reviewed-trial",
            str(root),
            "--port",
            "0",
            "--upstream",
            upstream,
            "--online-config",
            str(settings),
            "--control-socket",
            str(sock),
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            ready = json.loads(await asyncio.wait_for(proc.stdout.readline(), 15))
            async with httpx.AsyncClient(
                trust_env=False, base_url=ready["base_url"]
            ) as user, httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(sock)), base_url="http://localhost"
            ) as admin:
                for i in range(3):
                    resp = await user.post(
                        "/v1/responses",
                        json={
                            "model": "test",
                            "input": [{"role": "user", "content": "hello"}],
                            "max_output_tokens": 100,
                        },
                    )
                    if i == 1:
                        feedback = dict(
                            request_id=resp.headers["X-Cost-Request-Id"], success=False, critical=True
                        )
                        r = await admin.post("/feedback", json=feedback)
                        assert r.json()["reason"] == "critical_task_failure"
                assert calls == [100, 40, 100]
        finally:
            if proc.returncode is None:
                proc.terminate()
            await asyncio.wait_for(proc.wait(), 10)
        assert not sock.exists()
