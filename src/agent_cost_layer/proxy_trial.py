"""Start a real loopback server for a frozen trial. No benchmark case crosses this boundary."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
import json
import os
from pathlib import Path
import sys
import httpx
from .http_proxy import policy_document, check_policy, PROOF
from .util import digest


def trial_endpoint(client, runtime):
    return client.proxy_for(runtime) if hasattr(client, "proxy_for") else nullcontext(None)


class ProxyEndpoint:
    def __init__(self, client, pid, policy):
        self.client, self.pid, self.policy = client, pid, policy

    async def post(self, url, *, json):
        # The business socket represents exactly one Responses endpoint.
        if url != "http://localhost/":
            raise ValueError("Unexpected business endpoint")
        result = await self.client.post("/responses", json=json)
        if result.status_code == 200:
            proof = decode(result.headers.pop(PROOF), json, self.pid, self.policy)
            result.extensions["wire_proof"] = proof
        return result


def decode(raw, body, pid, policy):
    p = json.loads(raw)
    if (
        p["pid"] != pid
        or p["pid"] == os.getpid()
        or p["original"] != digest(body)
        or p["policy"] != policy
        or (p["original"] != p["sent"]) != bool(p["changed"] or p["cache_key"])
    ):
        raise ValueError("HTTP execution receipt mismatch")
    return p


@asynccontextmanager
async def proxy_process(policy, socket):
    spec = policy_document(policy)
    check_policy(spec)
    environment = {
        k: v for k, v in os.environ.items() if k in ("TIKTOKEN_CACHE_DIR", "PATH", "LANG", "HOME", "TMPDIR")
    }
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-m",
        "agent_cost_layer.http_proxy",
        "--port",
        "0",
        "--upstream-socket",
        str(socket),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env=environment,
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    try:
        proc.stdin.write(json.dumps(spec).encode() + b"\n")
        await proc.stdin.drain()
        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=45)
        if not raw:
            raise RuntimeError("HTTP proxy failed to start")
        ready = json.loads(raw)
        if ready["pid"] != proc.pid or ready["policy"] != digest(spec):
            raise ValueError("HTTP proxy identity mismatch")
        async with httpx.AsyncClient(
            base_url=ready["base_url"] + "/v1", timeout=80, trust_env=False
        ) as client:
            yield ProxyEndpoint(client, proc.pid, ready["policy"])
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=10)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


class HTTPTrialClient:
    """A direct control and an out-of-process candidate on the same Responses endpoint."""

    def __init__(self, direct, socket):
        self.direct = direct
        self.socket = socket

    def proxy_for(self, runtime):
        return proxy_process(runtime, self.socket)

    async def post(self, *args, **kwargs):
        return await self.direct.post(*args, **kwargs)
