"""Trusted task host. The scheduler owns both policy application and accounting.

Only the environment sees task state and provider messages. Each reset must return
a fresh session, and run() must use the supplied call function for every model step.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import math
import time
import uuid
from dataclasses import dataclass

from .actions import ActionRuntimeState
from .batch import _prices
from .cache_methods import bill, environment_prices, method, SessionCache, verify_policy
from .util import digest
from .probes import HOST, OPERATIONS, project_wire, host_capabilities, split_policy


@dataclass(frozen=True)
class TaskResult:
    # Names identify the same business assertions on both arms. No answer text.
    checks: dict[str, bool]
    critical_errors: int
    tool_cost: float = 0
    prefix_charge: float | None = None
    operation_events: tuple[str, ...] = ()
    operation_count: int | None = None
    effects: dict[str, int] | None = None


@dataclass(frozen=True)
class Usage:
    """Disjoint counters from one actual call. The host converts provider usage."""

    receipt_id: str
    uncached_input_tokens: int
    cached_read_tokens: int
    cache_write_by_ttl: dict[str, int]
    output_tokens: int
    prefix: dict | None = None
    served_model: str | None = None


def load_environment(spec, settings):
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr.isidentifier():
        raise ValueError("Use --environment package.module:factory")
    return getattr(importlib.import_module(module), attr)(settings)


def _ref(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing environment identity or receipt")
    return value


def verdict(checks, critical):
    if (
        not isinstance(checks, dict)
        or not checks
        or any(not k or type(v) is not bool for k, v in checks.items())
        or type(critical) is not int
        or critical < 0
    ):
        raise ValueError("Incomplete task checks or critical error count")
    return all(checks.values())


def verify_rows(rows, prices, prior_states=None):
    """Recalculate usage and success independently of the reported trial score."""
    states = {}
    ids = set()
    models = set()
    for r in rows:
        tid = r["task_id"]
        if not r["receipts"]:
            raise ValueError("Missing calls for environment task")
        first = r["receipts"][0]
        original = _ref(first["original"])
        if r.get("skipped_first"):
            if r["arm"] != "candidate" or r.get("effects", {}).get("19") != 1:
                raise ValueError("Unverified initial step removal")
            original = _ref(r["skipped_first"])
        state = (_ref(r["state"]), sorted(r["checks"]), _ref(first["model"]), original)
        if states.setdefault(tid, state) != state or (prior_states and prior_states.get(tid) != state):
            raise ValueError("Paired environment start, assertions or model changed")
        if verdict(r["checks"], r["critical_errors"]) is not r["success"]:
            raise ValueError("Task verdict mismatch")
        for item in r["receipts"]:
            models.add(_ref(item["model"]))
            if len(models) > 1:
                raise ValueError("Mixed models require separate price cards")
            rid = _ref(item["id"])
            if rid in ids:
                raise ValueError("Duplicate environment receipt")
            ids.add(rid)
        if method(prices) is SessionCache and r.get("host_charge") != r["cost"]:
            raise ValueError("Host tariff disagrees with the trial ledger")
        count, events = r.get("operation_count"), r.get("operation_events", [])
        if count is not None or events:
            if (type(count) is not int or count != len(events) or not set(events) <= OPERATIONS
                    or len(set(events)) > 1
                    or ("upstream_calls" in events and count != len(r["receipts"]))):
                raise ValueError("Host event count mismatch")
        if prices["basis"] in OPERATIONS and r.get("operation_count") != r["cost"]:
            raise ValueError("Host count differs from resource ledger")
        if any(type(v) is not int or v < 1 for v in r.get("effects", {}).values()):
            raise ValueError("Invalid host effects")
        if any(
            r[k] != v
            for k, v in bill(r["receipts"], prices, r["tool_cost"], r.get("operation_events", ())).items()
        ):
            raise ValueError("Task costs disagree with receipts")
    return states


class EnvironmentRunner:
    quality_scope = "task_success"

    def __init__(self, host):
        self.host = host
        self.identity = {
            k: _ref(getattr(host, k, None)) for k in ("environment_id", "snapshot_ref", "judge_ref")
        }
        self.states = None
        self.receipt_ids = set()

    def contract(self, meta, gates):
        if any(getattr(self.host, k) != v for k, v in self.identity.items()):
            raise ValueError("Changed task environment identity")
        start = gates.get("start_state_ref")
        if start is not None and start != self.identity["snapshot_ref"]:
            raise ValueError("Environment does not match start_state_ref")
        from .http_controls import route_prices

        return dict(
            **self.identity,
            host_handlers=sorted(host_capabilities(self.host)),
            baseline_actions=meta["configured_actions"] or [{"action_id": "00"}],
            cache_disabled=meta["baseline_cache_disabled"],
            session_cache="5m" if meta["prefix_meter"] else None,
            prices=route_prices(
                environment_prices(meta, self.host, _prices(meta, [])), getattr(self.host, "http_route", None)
            ),
        )

    async def execute(self, *, runtime, binding, reserve, tasks, contract, remaining, round_number):
        from .proxy_trial import trial_endpoint

        client = getattr(self.host, "client", None)
        wire = runtime
        if hasattr(client, "proxy_for"):
            if contract["host_handlers"] != sorted(host_capabilities(self.host)):
                raise ValueError("Host capabilities changed")
            _, wire = split_policy(runtime, contract["host_handlers"])
        async with trial_endpoint(client, wire) as endpoint:
            return await self._execute(
                runtime, binding, reserve, tasks, contract, remaining, round_number, endpoint
            )

    async def _execute(self, runtime, binding, reserve, tasks, contract, remaining, round_number, endpoint):
        # Keep each pair sequential and alternate first arm across trials.
        async def pair(i, task):
            rows = []
            order = ("baseline", "candidate")
            if (i + round_number - 1) % 2:
                order = order[::-1]
            for arm in order:
                tid = task["task_id"]
                expected = rows[-1]["state"] if rows and rows[-1]["task_id"] == tid else None
                run = self._arm(tid, arm, runtime, binding, reserve, contract, expected, endpoint)
                rows.append(await asyncio.wait_for(run, timeout=remaining()))
            return rows

        width = getattr(self.host, "parallel_pairs", 1)
        if type(width) is not int or width < 1:
            raise ValueError("Invalid pair concurrency")
        rows = []
        for start in range(0, len(tasks), width):
            groups = await asyncio.gather(
                *(pair(i, tasks[i]) for i in range(start, min(start + width, len(tasks)))),
                return_exceptions=True,
            )
            for group in groups:
                if isinstance(group, BaseException):
                    raise group
                rows.extend(group)
        verify_policy(rows, contract, runtime)
        self.register(rows, contract)
        return rows

    def register(self, rows, contract):
        if any(contract[k] != v for k, v in self.identity.items()):
            raise ValueError("Different environment for trial history")
        states = verify_rows(rows, contract["prices"], self.states)
        ids = {receipt["id"] for row in rows for receipt in row["receipts"]}
        if ids & self.receipt_ids:
            raise ValueError("Reused prior environment call")
        self.states = states
        self.receipt_ids.update(ids)

    async def _arm(self, tid, arm, runtime, binding, reserve, contract, expected_state, endpoint):
        isolation = uuid.uuid4().hex
        async with self.host.reset(
            task_id=tid, snapshot_ref=contract["snapshot_ref"], isolation_id=isolation
        ) as session:
            if session.task_id != tid:
                raise ValueError("Environment returned another task")
            state = digest(_ref(session.state_digest))
            if expected_state is not None and expected_state != state:
                raise ValueError("Environment reset mismatch")
            if self.states and self.states[tid][0] != state:
                raise ValueError("Task state changed across rounds")
            policy = runtime["ordered_actions"] if arm == "candidate" else contract["baseline_actions"]
            via_http = endpoint is not None and arm == "candidate"
            if via_http:
                session.client = endpoint
            probe = any("trial_handler" in a.get("params", {}) for a in runtime["ordered_actions"])
            host_ids = [
                a["action_id"]
                for a in policy
                if "trial_handler" in a.get("params", {}) and a["action_id"] in HOST
            ]
            if host_ids:
                if not set(host_ids) <= set(getattr(self.host, "trial_handlers", ())):
                    raise ValueError("Host does not support requested action")
                session.configure_actions(tuple(host_ids))
            records = []
            attempts = 0
            action_state = ActionRuntimeState()

            async def request(body, *, session_class=None):
                nonlocal attempts
                attempts += 1
                model = _ref(body.get("model"))
                req = dict(
                    body,
                    task_id=tid,
                    isolation_domain=isolation,
                    session_class=session_class,
                    _history_optional=getattr(session, "history_optional", False),
                )
                req.setdefault(
                    "protocol", "openai_responses" if "input" in body else "openai_chat_completions"
                )
                if via_http:
                    if contract["session_cache"] or contract["cache_disabled"]:
                        raise ValueError("Proxy cannot execute host controls")
                    reserve()
                    response, usage = await session.send(
                        body, controls={"cache_disabled": False, "cache_actions": [], "session_cache": None}
                    )
                    proof = session.last_proof
                    records.append(
                        dict(
                            id=digest(_ref(usage.receipt_id)),
                            model=digest(model),
                            original=digest(body),
                            sent=proof["sent"],
                            http=proof,
                            **(
                                {"served_model": _ref(usage.served_model)}
                                if contract["prices"].get("route")
                                else {}
                            ),
                            controls=digest({}),
                            prefix=None,
                            usage=dict(
                                uncached_input_tokens=usage.uncached_input_tokens,
                                cached_read_tokens=usage.cached_read_tokens,
                                cache_write_by_ttl=dict(usage.cache_write_by_ttl),
                                output_tokens=usage.output_tokens,
                            ),
                        )
                    )
                    return response
                transformed = method(contract["prices"]).apply(
                    req,
                    policy,
                    runtime_state=action_state,
                    trigger=runtime["trigger"] if arm == "candidate" else None,
                    available_capabilities=runtime.get("capabilities"),
                    now_s=time.monotonic(),
                )
                if transformed.fallback_to_passthrough:
                    raise ValueError("Unsupported environment policy")
                wire = project_wire(body, transformed)
                controls = dict(
                    cache_disabled=contract["cache_disabled"]
                    and not any(a["action_id"] == "03" for a in policy),
                    cache_actions=[copy.deepcopy(a) for a in policy if a["action_id"] in ("03", "10")],
                    session_cache=transformed.metadata.get("session_cache", contract["session_cache"]),
                )
                original, sent = digest(body), digest(wire)
                reserve()
                response, usage = await session.send(wire, controls=controls)
                if not isinstance(usage, Usage):
                    raise ValueError("Missing typed usage receipt")
                if method(contract["prices"]) is SessionCache:
                    if not usage.prefix or usage.prefix["policy"] != controls["session_cache"]:
                        raise ValueError("Missing or mismatched host cache control")
                records.append(
                    dict(
                        id=digest(_ref(usage.receipt_id)),
                        model=digest(model),
                        original=original,
                        sent=sent,
                        **(
                            {"served_model": _ref(usage.served_model)}
                            if contract["prices"].get("route")
                            else {}
                        ),
                        controls=digest(controls),
                        prefix=dict(usage.prefix, session=session_class) if usage.prefix else None,
                        usage=dict(
                            uncached_input_tokens=usage.uncached_input_tokens,
                            cached_read_tokens=usage.cached_read_tokens,
                            cache_write_by_ttl=dict(usage.cache_write_by_ttl),
                            output_tokens=usage.output_tokens,
                        ),
                    )
                )
                return response

            start = time.monotonic()
            result = await session.run(request)
            elapsed = time.monotonic() - start
            if attempts != len(records):
                raise ValueError("Unaccounted environment call")
            if not isinstance(result, TaskResult):
                raise ValueError("Missing task evaluation")
            checks = {digest(_ref(k)): v for k, v in result.checks.items()}
            return dict(
                task_id=tid,
                arm=arm,
                binding=binding,
                state=state,
                seconds=elapsed,
                checks=checks,
                success=verdict(checks, result.critical_errors),
                critical_errors=result.critical_errors,
                tool_cost=result.tool_cost,
                host_charge=result.prefix_charge,
                receipts=records,
                trial_probe=probe,
                host_actions=host_ids,
                effects=result.effects or {},
                operation_count=result.operation_count,
                operation_events=list(result.operation_events),
                skipped_first=getattr(session, "skipped_first", None),
                **bill(records, contract["prices"], result.tool_cost, list(result.operation_events)),
            )
