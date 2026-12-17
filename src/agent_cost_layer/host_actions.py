"""Task-local execution helpers. The host supplies authorized read and event interfaces."""

import asyncio
from collections import Counter
from copy import deepcopy

from .probes import HOST


class HostActions:
    def __init__(self, actions=()):
        self.enabled = frozenset(actions)
        if not self.enabled <= HOST.keys():
            raise ValueError("Unsupported host action")
        self.effects = Counter()
        self.snapshot_reads = {}
        self.batch = None
        self.pending = {}
        self.events = []

    def field(self, config, scope):
        if (
            "19" in self.enabled
            and config.get("entry") == "report_field"
            and scope
            and config.get("authorized") == scope
            and isinstance(config.get("selected"), str)
            and config["selected"]
        ):
            self.effects["19"] += 1
            return config["selected"]

    def read(self, fetch, scope, snapshot, key, independent=()):
        """Use only the current authorization scope and an explicit, immutable snapshot."""
        if self.batch is not None:
            ref, k, rest = self.batch
            self.batch = None
            if (scope, key) != (ref, k):
                raise ValueError("Batch descriptor changed")
            return rest, "batch_member"
        if "20" in self.enabled and len(independent) == 2 and key == independent[0]:
            items = fetch(scope, list(independent))
            if len(items) != 2 or [v[0] for v in items] != list(independent):
                raise ValueError("Batch order mismatch")
            self.effects["20"] += 1
            self.batch = (scope, independent[1], items[1:])
            return items[:1], "batch_read"
        if "18" in self.enabled and snapshot and scope and snapshot == scope:
            identity = (scope, snapshot, key)
            if identity in self.snapshot_reads:
                self.effects["18"] += 1
                return deepcopy(self.snapshot_reads[identity]), "cache_hit"
            value = fetch(scope, [key])
            self.snapshot_reads[identity] = deepcopy(value)
            return value, "read"
        return fetch(scope, [key]), "read"

    def schedule(self, key, coroutine, **kwargs):
        if "18" in self.enabled and key is not None:
            task = self.pending.get(key)
            if task and not task.done():
                coroutine.close()
                self.effects["18"] += 1
                return task
        task = asyncio.create_task(coroutine, **kwargs)
        if key is not None:
            self.pending[key] = task
        return task

    async def wait(self, tasks, *, notifications=False, progress=True, **kwargs):
        if "21" in self.enabled and notifications and not progress:
            # The caller retains its overall timeout and cancellation path.
            self.effects["21"] += 1
            kwargs.pop("timeout", None)
        return await asyncio.wait(tasks, **kwargs)
