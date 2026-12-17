"""Local runnable environment with an inventory tool and a deterministic caller.

No network. Token counts are local measurements on the fixture, not a provider invoice.
Generate the matching raw traces with python scripts/inventory_environment.py > inventory.jsonl
"""

from contextlib import asynccontextmanager
import itertools
import json
import uuid

import tiktoken

from agent_cost_layer.environment import TaskResult, Usage
from agent_cost_layer.util import digest

SIZES = {"legacy": 20, "small": 63, "large": 150}


def messages(task):
    return dict(
        model="local-counter",
        messages=[
            {"role": "user", "content": "Reserve the last available item."},
            {"role": "tool", "content": json.dumps(list(range(SIZES[task])), indent=2)},
        ],
    )


class Inventory:
    environment_id = "inventory-local-v1"
    snapshot_ref = digest(SIZES)
    judge_ref = "reserve-last-item-v1"

    def __init__(self, settings):
        self.tokenizer = tiktoken.get_encoding("o200k_base")

    @asynccontextmanager
    async def reset(self, *, task_id, snapshot_ref, isolation_id):
        if snapshot_ref != self.snapshot_ref or task_id not in SIZES:
            raise ValueError("Unknown inventory snapshot or task")
        session = Session(task_id, self.tokenizer)
        try:
            yield session
        finally:
            session.stock.clear()


class Session:
    def __init__(self, task_id, tokenizer):
        self.task_id = task_id
        self.tokenizer = tokenizer
        self.stock = list(range(SIZES[task_id]))
        self.state_digest = digest(self.stock)
        self.calls = itertools.count(1)

    async def send(self, wire, *, controls):
        # A line-oriented legacy client and JSON-aware clients follow different paths.
        text = wire["messages"][-1]["content"]
        if next(self.calls) == 1:
            items = json.loads(text)
            result = items[-1] if self.task_id != "legacy" or "\n" in text else items[0]
        else:
            result = json.loads(text)["reserved"]
        n = len(self.tokenizer.encode(json.dumps(wire, ensure_ascii=False)))
        return result, Usage(uuid.uuid4().hex, n, 0, {}, len(self.tokenizer.encode(str(result))))

    async def run(self, request):
        original = messages(self.task_id)
        chosen = await request(original)
        self.stock.remove(chosen)
        # The second request is built from the live tool result, never read from the trace.
        answer = await request(
            dict(
                model=original["model"],
                messages=[dict(role="tool", content=json.dumps(dict(reserved=chosen)))],
            )
        )
        target = SIZES[self.task_id] - 1
        return TaskResult({"reported": answer == target, "stock": self.stock == list(range(target))}, 0)


if __name__ == "__main__":
    for task, n in SIZES.items():
        for i, body in enumerate(
            [
                messages(task),
                dict(
                    model="local-counter",
                    messages=[dict(role="tool", content=json.dumps(dict(reserved=n - 1)))],
                ),
            ]
        ):
            print(json.dumps(dict(task_id=task, request_id=f"{task}-{i}", response_text=str(n - 1), **body)))
