"""Independent65 task engines. Only the trusted host may import this module."""

import asyncio, copy, csv, hashlib, httpx, json, os, random, sys, time, types, zipfile
from pathlib import Path
from contextlib import asynccontextmanager
from tempfile import TemporaryDirectory
from agent_cost_layer.environment import TaskResult, Usage
from agent_cost_layer.cache_methods import provider_usage
from agent_cost_layer.util import digest
from agent_cost_layer.probes import OPERATIONS
from agent_cost_layer.http_proxy import HTTP_HANDLERS
from host65 import ClientHooks
from agent_cost_layer.probes import HOST


def enabled_hooks():
    value = os.environ.get("BENCHMARK_HOST_ACTIONS", "")
    ids = frozenset(value.split(",")) if value else frozenset()
    if not ids <= HOST.keys():
        raise ValueError("Unknown BENCHMARK_HOST_ACTIONS")
    return ids

LIB = Path(os.environ["BENCHMARK65"]).resolve()
WAVE = LIB.parent / "business-wave1"
P04 = LIB.parent / "p04-statement-v1"
BAL = LIB.parent / "balanced-v1"
sys.path[:0] = list(map(str, [LIB, BAL, WAVE, P04]))
import reserve

sys.path[:0] = list(map(str, [BAL, WAVE, P04]))
import core, school, bench, compact, jobs, business
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("native", P04 / "run.py")
native = module_from_spec(spec)
spec.loader.exec_module(native)
assert core.MODEL == business.MODEL == os.environ["TRIMCOST_TASK_MODEL"]


def hashdata(v):
    return hashlib.sha256(core.fmt(v).encode()).hexdigest()


class Bridge:
    """Limit the candidate to live request fields and the current public session class."""

    def __init__(self, client, dir_, identity):
        self.client = client
        self.reserve_retry = None
        self.dir = dir_
        self.identity = identity
        self.start = time.monotonic()
        self.usage = []
        self.changed = 0
        self.changed_key = 0
        self.directives = []
        self.failures = []
        self.session = None
        self.arrivals = []
        self.pending = None
        self.sizes = []
        self.skipped_first = None
        self.hooks = ClientHooks(())

    def configure_actions(self, actions):
        if self.usage or not set(actions) <= enabled_hooks():
            raise ValueError("Invalid host action binding")
        self.hooks = ClientHooks(actions)

    async def post(self, url, json):
        assert url == "http://localhost/" and json["model"] == core.MODEL
        return await self.dispatch(url, json)

    async def dispatch(self, url, json):
        wire = json
        changed = False
        control = None
        if self.pending is not None:
            at, kind = self.pending
            self.pending = None
            text = wire["input"][0]["content"] if kind == "school" else core.fmt(wire["input"][:-1])
            self.sizes.append((at, hashdata(text), len(text.encode()), control or "5m"))
        for attempt in range(6):
            if attempt and self.reserve_retry:
                self.reserve_retry()
            start = time.monotonic()
            try:
                resp = await self.client.post(url, json=wire)
                status = resp.status_code
            except (httpx.ConnectError, httpx.ConnectTimeout):
                status = 0
            if status == 200:
                break
            self.failures.append(status)
            if status not in (0, 429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError("http_%s" % status)
            hint = resp.headers.get("Retry-After", "") if status else ""
            delay = max(2**attempt, int(hint) if hint.isdecimal() else 0)
            if delay > 60:
                raise RuntimeError("http_%s" % status)
            await asyncio.sleep(delay + random.random())
        d = resp.json()
        assert d["model"] == core.MODEL
        usage = d.get("usage")
        if not usage:
            raise RuntimeError("missing_usage")
        proof = self.last_proof = resp.extensions.get("wire_proof")
        if proof:
            changed = proof["changed"]
            self.changed += int(changed)
            self.changed_key += int(proof["cache_key"])
        self.usage.append(usage)
        with (self.dir / "wire.jsonl").open("a") as log:
            print(
                core.fmt(
                    dict(
                        http=proof,
                        original=digest(json),
                        sent=proof["sent"] if proof else digest(wire),
                        changed=changed,
                        control=control,
                        response=d.get("id"),
                        model=d["model"],
                        status=d.get("status"),
                        usage=usage,
                        seconds=time.monotonic() - start,
                    )
                ),
                file=log,
            )
        if d.get("status") != "completed":
            raise RuntimeError("response_" + str(d.get("status")))
        return resp

    def meter(self):
        last = {}
        total = 0
        for at, key, n, policy in self.sizes:
            ttl = {"direct": 0, "5m": 5, "1h": 60}[policy]
            rate = (
                100 if not ttl else (10 if key in last and at - last[key] < ttl else 125 if ttl == 5 else 200)
            )
            if ttl:
                last[key] = at
            total += n * rate
        return total


class Session(core.Session):
    def __init__(self, t, bridge, kind):
        self.t = t
        self.arm = "base"
        self.http = bridge
        self.start = bridge.start
        self.events = []
        self.path = bridge.dir
        self.kind = kind
        self.score = None

    def log(self, kind, **data):
        # The original base loop owns scheduling. Ignore all reference cache charges.
        if kind == "client":
            self.http.session = data["config"].get("session")
        if kind == "window":
            self.http.session = data["mode"]
        if kind == "virtual_cache":
            self.http.pending = (data["minute"], "service")
        if kind == "charge":
            self.http.pending = (data["entry"]["minute"], "school")
        if kind in ("virtual_cache", "charge"):
            return
        super().log(self.http.hooks.observe(kind, data), **data)

    async def call(self, msgs, native=False):
        if native and not self.http.usage and self.http.skipped_first is None and self.kind == "reader":
            field = self.http.hooks.ops.field(self.http.hooks.config, self.t["ref"])
            if field is not None:
                self.http.skipped_first = digest(
                    dict(
                        model=core.MODEL,
                        input=msgs,
                        thinking={"type": "disabled"},
                        max_output_tokens=600,
                        text={"format": {"type": "json_object"}},
                    )
                )
                self.log("client_plan", field=field)
                return json.dumps({"field": field})
        return await super().call(msgs, native)

    def finish(self, ok, metric, unit):
        if self.http.sizes:
            cost = self.http.meter()
            assert len(self.http.sizes) == len(self.http.usage)
            assert cost == metric, (cost, metric)
            metric = cost
        self.score = dict(ok=bool(ok), metric=metric, unit=unit)


async def run_task(b, t, kind, folder):
    async with asyncio.timeout(120):
        if kind == "native":
            g = dict(native.run.__globals__, H=folder, print=lambda *a, **kw: None)
            execute_native = types.FunctionType(native.run.__code__, g)
            await execute_native(t, "full", b)
            raw = json.loads((folder / "runs" / t["case"] / "full" / "score.json").read_text())
            score = dict(
                ok=raw["success"], metric=raw["total_tokens"], unit="tokens", native_issue=raw["issue"]
            )
        else:
            s = Session(t, b, kind)
            fn = dict(
                reader=reserve.task,
                service=bench.run,
                school=school.cache,
                receipt=compact.receipt,
                jobs=jobs.run,
            )[kind]
            await b.hooks.driver(kind, reserve, bench, jobs, fn)(s)
            score = s.score
    if score is not None:
        if b.hooks.ops.batch is not None:
            raise ValueError("Incomplete batch read")
        score["effects"] = dict(b.hooks.ops.effects)
        score["skipped_first"] = b.skipped_first
        unit = score["unit"]
        score["operation_events"] = [v for v in b.hooks.counts if v == unit]
        if unit in OPERATIONS and (
            len(score["operation_events"]) != score["metric"]
            or (unit == "upstream_calls" and len(b.usage) != score["metric"])
        ):
            raise ValueError("Business event count mismatch")
    if score is None or not b.usage:
        raise RuntimeError("incomplete")
    return score


class LiveTask(Bridge):
    """Own the complete business loop. The scheduler owns policy and accounting."""

    def __init__(self, client, path, task_id, state):
        super().__init__(client, path, task_id)
        self.task_id = task_id
        self.state_digest = digest(state)
        self.kind, self.task = copy.deepcopy(state)

    async def post(self, url, json):
        if url != "http://localhost/" or json["model"] != core.MODEL:
            raise ValueError("Unexpected upstream or business model")
        self.original = json
        return await self.request(json, session_class=self.session)

    async def send(self, wire, *, controls):
        if controls["cache_disabled"] or wire["model"] != core.MODEL:
            raise ValueError("Unsupported benchmark control or model")
        if controls["cache_actions"] or controls["session_cache"] or self.original != wire:
            raise ValueError("Only the HTTP proxy may apply actions")
        resp = await self.dispatch("http://localhost/", wire)
        data = resp.json()
        u = data["usage"]
        return resp, Usage(data["id"], **provider_usage(u, allow_unspecified=True))

    async def run(self, request):
        self.request = request
        score = await run_task(self, self.task, self.kind, self.dir)
        return TaskResult(
            {"business_acceptance": bool(score["ok"])},
            critical_errors=0,
            prefix_charge=score["metric"] if self.sizes else None,
            operation_events=tuple(score["operation_events"]),
            operation_count=score["metric"] if score["unit"] in OPERATIONS else None,
            effects=score["effects"],
        )


class PublicHost:
    """Only train states are eligible for search. Resolve them by ID and prove request alignment."""

    prefix_tariff = False
    http_only = True
    parallel_pairs = 3
    environment_id = "independent65-train-v2"

    @staticmethod
    def catalog(lib):
        if lib.resolve() != LIB:
            raise ValueError("Engine path mismatch")

        def train(path):
            return [t for t in json.loads(path.read_text()) if t["split"] == "train"]

        cases = {}
        for path, kind in [(LIB / "reserve/cases.json", "reader"), (BAL / "cases.json", "service")]:
            for t in train(path):
                cases.setdefault(t["qid"], {})[t["id"].rsplit("-t", 1)[1]] = (kind, t)
        for name in ("app", "compact", "directories"):
            for t in train(WAVE / (name + ".json")):
                p = t["pattern"]
                if (p == "P06") != (name == "compact"):
                    continue
                kind = "school" if p in ("P02", "P03") else ("receipt" if p == "P06" else "jobs")
                cases.setdefault("pilot-" + p, {})[t["id"].rsplit("-T", 1)[1]] = (kind, t)
        cases["pilot-P04"] = {
            f"{int(t['case'].split('-')[1]):02d}": ("native", t) for t in train(P04 / "cases.json")
        }
        result = {}
        with (LIB / "independent65/index65.csv").open() as f, zipfile.ZipFile(
            LIB / "independent65/train65.zip"
        ) as z:
            for row in csv.DictReader(f):
                slot = row["slot"]
                if hashlib.sha256(z.read(slot + ".zip")).hexdigest() != row["train_sha256"]:
                    raise ValueError("Public trace bundle differs from benchmark manifest")
                states = {"task" + k: v for k, v in cases[row["id"]].items()}
                if len(states) != 24:
                    raise ValueError("Unmatched public task count")
                result[slot] = states
        return result

    @classmethod
    async def create(cls, catalog, slot, requests, client, concurrency):
        states = catalog[slot]
        if set(states) != set(requests):
            raise ValueError("Task identities differ")
        host = cls(states, client, concurrency)

        # Dry-run through the actual business entry point up to the first request.
        # No model I/O, no use of a future response or a reference action.
        class Captured(BaseException):
            pass

        for tid, seq in requests.items():
            async with host.reset(
                task_id=tid, snapshot_ref=host.snapshot_ref, isolation_id="probe"
            ) as session:

                async def capture(body, **kwargs):
                    expected = seq[0][0]
                    if any(body.get(k) != v for k, v in expected.items()):
                        raise ValueError("First request mismatch: " + tid)
                    raise Captured

                try:
                    await session.run(capture)
                except Captured:
                    continue
                raise ValueError("No initial public request")
        return host

    def __init__(self, states, client, concurrency):
        self.host_handlers = enabled_hooks()
        self.trial_handlers = HTTP_HANDLERS | self.host_handlers
        self.operation_unit = None
        self.states, self.client, self.concurrency = states, client, concurrency
        self.reserve_retry = None
        self.state_refs = {k: digest(v) for k, v in states.items()}
        self.snapshot_ref = digest(self.state_refs)
        self.judge_ref = digest(
            [
                hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                for module in (reserve, core, school, bench, compact, jobs, business, native)
            ]
        )

    @asynccontextmanager
    async def reset(self, *, task_id, snapshot_ref, isolation_id):
        if snapshot_ref != self.snapshot_ref or digest(self.states[task_id]) != self.state_refs[task_id]:
            raise ValueError("Benchmark snapshot changed")
        async with self.concurrency:
            with TemporaryDirectory(prefix="independent65-" + isolation_id + "-") as tmp:
                session = LiveTask(self.client, Path(tmp), task_id, self.states[task_id])
                session.reserve_retry = self.reserve_retry
                yield session
