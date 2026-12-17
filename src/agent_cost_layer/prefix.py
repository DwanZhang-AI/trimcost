"""Prefix admission and accounting, shared by online estimates and trace replay.

A page identifier commits to all previous pages. A pending write becomes visible
on completion, not when the request starts. State belongs to one isolation lane.
"""
from collections import OrderedDict, Counter
import hashlib
import heapq
import json

POLICIES = (
    "most_recent_completed", "fixed_first_request", "static_prefix_only",
    "second_occurrence_write", "bounded_lru_16k",
)


def shared_length(left, right):
    for i, (x, y) in enumerate(zip(left, right)):
        if x != y:
            return i
    return min(len(left), len(right))


class BoundedPrefixPool:
    """A positive-capacity prefix tree with LRU leaf eviction.

    Page identifiers hash the complete prefix, so each page has one parent.
    A bounded write keeps up to the capacity of the current request's prefix.
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.pages = OrderedDict()
        self.children = Counter()

    def longest(self, pages):
        for i, page in enumerate(pages):
            if page not in self.pages:
                return i
            self.pages.move_to_end(page)
        return len(pages)

    def write(self, pages, length):
        protected = set()
        parent = None
        for i in range(min(length, self.capacity)):
            page = pages[i]
            protected.add(page)
            if page in self.pages:
                self.pages.move_to_end(page)
            else:
                if len(self.pages) == self.capacity:
                    victim = next(node for node in self.pages
                                  if node not in protected and not self.children[node])
                    victim_parent = self.pages.pop(victim)
                    self.children.pop(victim, None)
                    if victim_parent is not None:
                        self.children[victim_parent] -= 1
                self.pages[page] = parent
                if parent is not None:
                    self.children[parent] += 1
            parent = page


class PrefixLane:
    def __init__(self, policy, ttl, capacity=128):
        if policy not in POLICIES:
            raise ValueError(f"Unknown prefix policy: {policy!r}")
        if ttl is not None and ttl <= 0:
            raise ValueError("TTL must be positive")
        self.policy = policy
        self.capacity = capacity
        self.ttl = ttl
        self.initial = None
        self.pending = []
        self.last = None
        self.sequence = 0
        self.seen = set()
        self.token_page_hours = 0.0
        self.reset()

    def reset(self):
        self.snapshot = []
        self.resident = set()
        self.pool = BoundedPrefixPool(self.capacity)

    def advance(self, now):
        expired = False
        if self.last is not None:
            if now < self.last:
                raise ValueError("Cache requests must be in chronological order")
            dt = now - self.last
            size = len(self.snapshot) + len(self.resident) + len(self.pool.pages)
            self.token_page_hours += size * min(dt, self.ttl or dt) / 3600
            if self.ttl is not None and dt > self.ttl:
                self.reset()
                expired = True
        self.last = now
        return expired

    def commit(self, pages, length):
        if self.policy == "most_recent_completed":
            self.snapshot = pages
        elif self.policy == "bounded_lru_16k":
            self.pool.write(pages, length)
        else:
            self.resident.update(pages[:length])
        if self.policy == "second_occurrence_write":
            self.seen.update(pages)

    @staticmethod
    def prefix_in(pages, pool, limit):
        for i in range(limit):
            if pages[i] not in pool:
                return i
        return limit

    def request(self, pages, static, initial, start, end, write=True):
        if end < start:
            raise ValueError("Completion before request start")
        while self.pending and self.pending[0][0] <= start:
            ready, _, prev, length = heapq.heappop(self.pending)
            self.advance(ready)
            self.commit(prev, length)
        expired = self.advance(start)
        if self.policy == "most_recent_completed":
            read, admit = shared_length(pages, self.snapshot), len(pages)
        elif self.policy == "bounded_lru_16k":
            read = self.pool.longest(pages)
            admit = min(len(pages), self.capacity)
        else:
            if self.policy == "static_prefix_only":
                admit = min(len(pages), static)
            elif self.policy == "fixed_first_request":
                if self.initial is None:
                    self.initial = pages[:initial]
                admit = shared_length(pages, self.initial)
            else:
                admit = self.prefix_in(pages, self.seen, len(pages))
            read = self.prefix_in(pages, self.resident, admit)
        if write:
            if end == start:
                self.commit(pages, admit)
            else:
                self.sequence += 1
                heapq.heappush(self.pending, (end, self.sequence, pages, admit))
        return read, admit - read if write else 0, expired


class PrefixCacheEngine:
    def __init__(self, *, policy="most_recent_completed", page_size=128, idle_expiry_seconds=None,
                 lru_capacity_tokens=16384, min_write_tokens=0):
        if policy not in POLICIES or page_size < 1:
            raise ValueError("Invalid prefix policy or page size")
        self.policy = policy
        self.page_size = page_size
        self.idle_expiry_seconds = idle_expiry_seconds
        self.lru_capacity_tokens = lru_capacity_tokens
        self.min_write_tokens = min_write_tokens
        self.lanes = {}
        self.storage_token_hours_shared = self.storage_token_hours_copies = 0.0

    def lookup_and_update(self, *, domain, tokens, static_token_len=None, now_s=0.0,
                          allow_write=True, ttl_s=None, end_s=None):
        size = self.page_size
        if size < 1:
            raise ValueError("Page size must be positive")
        ttl = self.idle_expiry_seconds if ttl_s is None else ttl_s
        key = (domain, self.policy, size, ttl)
        if key not in self.lanes:
            self.lanes[key] = PrefixLane(self.policy, ttl, max(1, self.lru_capacity_tokens // size))
        lane = self.lanes[key]
        chain = hashlib.sha256()
        pages = []
        for pos in range(0, len(tokens) - size + 1, size):
            chain.update(json.dumps(tokens[pos:pos + size], separators=(",", ":")).encode())
            pages.append(chain.digest())
        prev = lane.token_page_hours
        r, w, expired = lane.request(
            pages, (len(tokens) if static_token_len is None else static_token_len) // size,
            len(pages), now_s, now_s if end_s is None else end_s,
            allow_write and len(tokens) >= self.min_write_tokens,
        )
        storage = (lane.token_page_hours - prev) * size
        self.storage_token_hours_shared += storage
        self.storage_token_hours_copies += storage
        return dict(hit_tokens=r * size, write_tokens=w * size, uncached_tokens=len(tokens) - (r + w) * size,
                    storage_token_hours=storage, expired=expired, policy=self.policy)
