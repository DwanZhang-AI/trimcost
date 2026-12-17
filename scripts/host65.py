"""Host hooks for the existing application operations. No arm or benchmark solution switch."""

from __future__ import annotations
import asyncio
import types
from agent_cost_layer.host_actions import HostActions


def bind(function, **overrides):
    """Per-session bindings keep simultaneous control and treatment isolated."""
    return types.FunctionType(
        function.__code__,
        dict(function.__globals__, **overrides),
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )


class ClientHooks:
    def __init__(self, actions):
        self.ops = HostActions(actions)
        self.config = {}
        self.next_read = None
        self.initial = None
        self.retry = None
        self.notifications = False
        self.progress = True
        self.counts = []

    def observe(self, kind, data):
        if kind in ("context", "client"):
            self.config.update(data.get("config") or {})
        if kind == "read" and self.next_read:
            kind, self.next_read = self.next_read, None
        if kind in ("read", "batch_read"):
            if self.config.get("snapshot"):
                self.counts.append("starts")
            elif self.config.get("multi_get"):
                self.counts.append("read_roundtrips")
        if kind == "start":
            self.counts.append("starts")
            self.initial = (data["key"], data["ver"])
        if kind == "backend_start":
            self.counts.append("read_starts")
            self.initial = tuple(data["key"])
        if kind == "retry":
            if "ver" in data:
                self.retry = (data["key"], data["ver"])
            elif data.get("reason") == "read_timeout":
                self.retry = self.initial
        if kind == "op":
            self.notifications = data.get("notify") is True
            self.progress = data.get("progress_required", True)
        if kind == "poll":
            self.counts.append("polls")
            if "progress" in data:
                self.progress = data["progress"]
                self.notifications = True
        if kind == "response":
            self.counts.append("upstream_calls")
        return kind

    def reader(self, reserve):
        def get(t, ref, keys):
            cfg = self.config
            if len(keys) != 1 or ref != t["ref"]:
                return reserve.get(t, ref, keys)
            independent = ()
            # Both keys of this client's independent read plan are available at submission.
            if cfg.get("independent") is True and cfg.get("multi_get") is True:
                independent = (keys[0], t["rows"][reserve.idx(t, 1)][0])
            result, self.next_read = self.ops.read(
                lambda r, ks: reserve.get(t, r, ks), ref, cfg.get("snapshot"), keys[0], independent
            )
            return result

        return bind(reserve.task, get=get)

    def __getattr__(self, key):
        return getattr(asyncio, key)

    def create_task(self, coro, **kwargs):
        # The original read is enqueued before the host emits its start event.
        # Register its task only after the authoritative versioned start and retry events.
        if self.retry is not None:
            key, self.retry = self.retry, None
            if self.initial is not None and hasattr(self, "first"):
                self.ops.pending[self.initial] = self.first
            return self.ops.schedule(key, coro, **kwargs)
        task = asyncio.create_task(coro, **kwargs)
        if not hasattr(self, "first"):
            self.first = task
        return task

    async def wait(self, tasks, **kwargs):
        return await self.ops.wait(tasks, notifications=self.notifications, progress=self.progress, **kwargs)

    def driver(self, kind, reserve, bench, jobs, runner):
        if not self.ops.enabled:
            return runner
        if kind == "reader":
            return self.reader(reserve)
        if kind == "service":
            return bind(runner, delivery=bind(bench.delivery, asyncio=self))
        if kind == "jobs":
            return bind(runner, retry=bind(jobs.retry, asyncio=self), poll=bind(jobs.poll, asyncio=self))
        raise ValueError("No live hooks on host")
