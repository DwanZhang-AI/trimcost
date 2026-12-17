"""One policy per matched workload. Operator-only outcomes never travel upstream."""

import math
import uuid
from collections import Counter, OrderedDict
from pathlib import Path

from aiohttp import web

from .http_observation import prices_by_model
from .http_quality import ProxyGuard
from .online import GuardrailThresholds
from .util import atomic_json, digest, read_json


class LiveTraffic:
    def __init__(
        self,
        *,
        min_samples=5,
        window_size=200,
        control_every=10,
        max_quality_drop=0,
        max_cost_ratio=1.0,
        max_p95_ratio=1.15,
        prices=None,
        objective="business_cost",
        state_dir=None
    ):
        if (
            any(type(v) is not int for v in (min_samples, window_size, control_every))
            or not 1 <= min_samples <= window_size
            or control_every < 2
            or any(
                type(v) not in (float, int) or not math.isfinite(v)
                for v in (max_quality_drop, max_p95_ratio, max_cost_ratio)
            )
            or not 0 <= max_quality_drop <= 1
            or min(max_cost_ratio, max_p95_ratio) <= 0
        ):
            raise ValueError("Invalid online thresholds")
        self.thresholds = GuardrailThresholds(
            min_samples=min_samples,
            window_size=window_size,
            max_real_unit_cost_ratio=max_cost_ratio,
            max_p95_latency_ratio=max_p95_ratio,
        )
        self.every = control_every
        self.max_drop = max_quality_drop
        from .objectives import MODES
        if objective not in MODES:
            raise ValueError("Unknown online objective")
        self.objective = objective
        self.prices = prices_by_model(prices)
        self.unit = next(iter(self.prices.values()))["currency"] if self.prices else "proxy"
        self.state = Path(state_dir) if state_dir else None
        if self.state:
            self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        if objective == "raw_tokens":
            self.unit = objective
        self.guards = {}
        self.expenses = {}
        self.pending = OrderedDict()
        self.tasks = OrderedDict()
        self.inflight = Counter()
        self.units = {}

    def start(self, policy, scope, suffix, body, verdict, task_id=None):
        if verdict and verdict.get("objective", "business_cost") != self.objective:
            return None
        fee = 0
        if self.objective == "total_cost":
            if not task_id:
                return None
            fee = (verdict or {}).get("agent_per_task")
            if type(fee) not in (int, float) or not math.isfinite(fee) or fee < 0:
                return None
        group = digest([policy, self.objective, fee, scope, suffix, body["model"], bool(body.get("stream")), bool(task_id)])[7:]
        guard = self.guards.get(group)
        if guard is None:
            if len(self.guards) >= 4096:
                return None
            guard = self.guards[group] = ProxyGuard(policy, verdict, self.thresholds)
            self.units[group] = "task" if task_id else "request"
            if self.state:
                path = self.state / (group + ".json")
                if path.exists():
                    guard.rollback(read_json(path)["reason"])
        if guard.disabled:
            return None
        key = digest([group, task_id]) if task_id else None
        if key in self.tasks:
            ticket = self.tasks[key]
            if ticket is None:  # A terminal task can neither switch arms nor vote twice.
                return None
            self.tasks.move_to_end(key)
        else:
            ticket = (uuid.uuid4().hex, group, guard.arm(self.every), key)
            if fee and ticket[2] == "candidate":
                self.expenses[ticket[0]] = fee
            if key:
                self.tasks[key] = ticket
                if len(self.tasks) > 10000:
                    self.tasks.popitem(last=False)
        self.inflight[ticket[0]] += 1
        return ticket

    def finish(self, ticket, **event):
        ident, group, arm, key = ticket
        self.inflight[ident] -= 1
        if not self.inflight[ident]:
            del self.inflight[ident]
        guard = self.guards[group]
        fee = self.expenses.pop(ident, 0)
        if event.get("unit_cost") is not None:
            event["unit_cost"] += fee
        guard.record(arm=arm, **event)
        if not guard.disabled and not event.get("error") and not event.get("abort"):
            self.pending[ident] = (group, arm, key)
            if len(self.pending) > 10000:
                self.pending.popitem(last=False)
        self.save_if_disabled(group)

    def save_if_disabled(self, group):
        guard = self.guards[group]
        if guard.disabled and self.state:
            atomic_json(self.state / (group + ".json"), guard.status())

    def feedback(self, request_id, success, critical=False):
        if (
            not isinstance(request_id, str)
            or type(success) is not bool
            or type(critical) is not bool
            or (success and critical)
        ):
            raise ValueError("Invalid task outcome")
        if request_id in self.inflight:
            raise web.HTTPConflict(text="Request still active, retry after the response completes")
        group, arm, key = self.pending.pop(request_id)
        if key and key in self.tasks:
            self.tasks[key] = None
        guard = self.guards[group]
        guard.feedback(arm, success, critical, self.max_drop)
        self.save_if_disabled(group)
        return guard.status()

    def status(self):
        return dict(
            unit=self.unit,
            objective=self.objective,
            groups={k: dict(**g.status(), feedback_unit=self.units[k]) for k, g in self.guards.items()},
        )

    def operator_app(self):
        # Only served on the private Unix socket. The public proxy exposes neither route.
        app = web.Application(client_max_size=4096)

        async def feedback(request):
            try:
                result = self.feedback(**await request.json())
            except KeyError:
                raise web.HTTPNotFound(text="Unknown, expired or already settled request")
            except (ValueError, TypeError):
                raise web.HTTPBadRequest(text="Expected request_id, success and optional critical")
            return web.json_response(result)

        async def status(request):
            return web.json_response(self.status())

        app.router.add_get("/status", status)
        app.router.add_post("/feedback", feedback)
        return app
