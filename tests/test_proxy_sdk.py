"""Optional end-to-end check with official SDKs against a fake provider on loopback."""

import asyncio
import json
import os
from pathlib import Path
import sys
from aiohttp import web
import pytest
from test_http_proxy import running


async def test_sdk_base_url_only(tmp_path):
    openai = pytest.importorskip("openai", minversion="1.70")
    anthropic = pytest.importorskip("anthropic", minversion="0.50")
    from test_probes import fixed_turn_probe

    out, _ = await fixed_turn_probe(tmp_path, "23")
    assert out["outcome"] == "batch_reviewed"
    calls = []

    async def handle(r):
        b = await r.json()
        calls.append((r.path, b, r.headers))
        if r.path == "/v1/responses":
            return web.json_response(
                dict(
                    id="resp_1",
                    object="response",
                    created_at=1750000000,
                    model=b["model"],
                    status="completed",
                    output=[
                        dict(
                            type="message",
                            id="msg_1",
                            role="assistant",
                            status="completed",
                            content=[dict(type="output_text", text="hello", annotations=[])],
                        )
                    ],
                )
            )
        if r.path == "/v1/chat/completions":
            assert b["stream"]
            evt = dict(
                id="chatcmpl_1",
                object="chat.completion.chunk",
                created=1750000000,
                model=b["model"],
                choices=[
                    dict(index=0, delta=dict(role="assistant", content="streamed"), finish_reason="stop")
                ],
            )
            return web.Response(
                content_type="text/event-stream", text=f"data: {json.dumps(evt)}\n\ndata: [DONE]\n\n"
            )
        assert r.path == "/v1/messages"
        return web.json_response(
            dict(
                id="msg_2",
                type="message",
                role="assistant",
                model=b["model"],
                stop_reason="tool_use",
                stop_sequence=None,
                content=[dict(type="tool_use", id="tool_1", name="lookup", input={"k": "tag"})],
                usage=dict(input_tokens=5, output_tokens=6),
            )
        )

    app = web.Application()
    app.router.add_post("/{q:.*}", handle)
    async with running(app) as url:
        env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PATH": os.environ["PATH"]}
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            "-m",
            "agent_cost_layer.http_proxy",
            "--upstream",
            url + "/v1",
            "--reviewed-trial",
            str(tmp_path),
            "--port",
            "0",
            env=env,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            ready = json.loads(await asyncio.wait_for(proc.stdout.readline(), 15))
            assert ready["pid"] == proc.pid and proc.pid != os.getpid()
            async with openai.AsyncOpenAI(
                api_key="dummy-openai", base_url=ready["base_url"] + "/v1", max_retries=0
            ) as a:
                result = await a.responses.create(
                    model="demo",
                    input=[
                        {"role": "system", "content": "Export item to JSON"},
                        {"role": "user", "content": "hi"},
                    ],
                    prompt_cache_key="stable",
                )
                assert result.output_text == "hello"
                stream = await a.chat.completions.create(
                    model="demo", messages=[{"role": "user", "content": "hi"}], stream=True
                )
                assert [chunk.choices[0].delta.content async for chunk in stream] == ["streamed"]
            async with anthropic.AsyncAnthropic(
                api_key="dummy-anthropic", base_url=ready["base_url"], max_retries=0
            ) as b:
                result = await b.messages.create(
                    model="demo",
                    max_tokens=32,
                    messages=[{"role": "user", "content": "hi"}],
                    tools=[{"name": "lookup", "input_schema": {"type": "object"}}],
                    system=[{"type": "text", "text": "instructions", "cache_control": {"type": "ephemeral"}}],
                )
                assert result.content[0].input == {"k": "tag"} and result.usage.input_tokens == 5
            assert len(calls) == 3
            assert calls[0][1]["prompt_cache_key"] == "stable"
            assert calls[0][1]["text"]["format"]["type"] == "json_object"
            assert all("text" not in data for _, data, _ in calls[1:])
            assert calls[1][2]["authorization"] == "Bearer dummy-openai"
            auth = calls[2][2]
            assert auth["anthropic-version"]
            assert (
                auth.get("x-api-key") == "dummy-anthropic"
                or auth.get("Authorization") == "Bearer dummy-anthropic"
            )
            assert calls[2][1]["system"][0]["cache_control"] == {"type": "ephemeral"}
        finally:
            if proc.returncode is None:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), 10)
