"""Durable Star-Hub scheduler state machine (SQLite WAL, allowed_peer, tool_waits, rework counters).

- Waiting is a durable scheduler state, never a model polling loop.
- Producers cannot directly dispatch each other; all cross-role flow routes through `decision_hub`.
- Single active request per receiver enforces single-writer isolation.
- Max one `workflow.send_peer` per model reply prevents concurrent write races.
- `input_writers` defers review startup whenever upstream dependencies still have active writers.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

PROTOCOL = "cost-workflow-direct-v2"

HUB = "decision_hub"
PRODUCERS: tuple[str, ...] = (
    "trace_analyst",
    "optimizer",
    "builder",
    "quality",
)
ALL_WORKERS: tuple[str, ...] = (HUB, *PRODUCERS)

REVIEWERS: dict[str, str] = {
    "trace_analyst": "trace_review",
    "optimizer": "optimizer_review",
    "builder": "builder_review",
    "quality": "quality_review",
    "decision_hub": "decision_review",
}
OWNERS: dict[str, str] = {review: owner for owner, review in REVIEWERS.items()}

ISOLATED_CAPABLE_REVIEWERS: frozenset[str] = frozenset(
    {"optimizer_review", "builder_review", "quality_review"}
)
ISOLATED_ROLES: frozenset[str] = frozenset(f"{r}_isolated" for r in ISOLATED_CAPABLE_REVIEWERS)
ALL_ROLES: frozenset[str] = frozenset((*ALL_WORKERS, *OWNERS.keys(), *ISOLATED_ROLES))


def allowed_peer(sender: str, receiver: str) -> bool:
    """Enforce strict Star-Hub + paired-reviewer + Tier-2 isolated-reviewer topology."""
    if sender == HUB and receiver in PRODUCERS:
        return True
    if REVIEWERS.get(sender) == receiver:
        return True
    if sender in ISOLATED_CAPABLE_REVIEWERS and receiver == f"{sender}_isolated":
        return True
    return False


class State:
    """Transactional SQLite WAL state store for the Star-Hub workflow scheduler."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        exists = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone()
        if exists:
            proto = self.db.execute("SELECT value FROM meta WHERE key='protocol'").fetchone()
            if proto != (PROTOCOL,):
                self.db.close()
                raise ValueError(
                    f"Unsupported scheduler protocol {proto!r}; expected {PROTOCOL!r}"
                )
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT OR IGNORE INTO meta VALUES('status', 'active');

            CREATE TABLE IF NOT EXISTS agents(
                name TEXT PRIMARY KEY,
                thread_id TEXT,
                turn_id TEXT,
                status TEXT NOT NULL DEFAULT 'idle',
                active_request TEXT,
                updated REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS requests(
                id TEXT PRIMARY KEY,
                call_key TEXT UNIQUE NOT NULL,
                sender TEXT NOT NULL,
                receiver TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS inbox(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent TEXT NOT NULL,
                request_id TEXT NOT NULL UNIQUE,
                body TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                turn_id TEXT
            );

            CREATE TABLE IF NOT EXISTS journal(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                at REAL NOT NULL,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tool_waits(
                request_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                turn_id TEXT,
                call_id TEXT NOT NULL,
                reply_id TEXT,
                status TEXT NOT NULL DEFAULT 'waiting'
            );

            CREATE TABLE IF NOT EXISTS reply_dispatches(
                thread_id TEXT NOT NULL,
                reply_id TEXT NOT NULL,
                call_key TEXT NOT NULL,
                PRIMARY KEY(thread_id, reply_id)
            );

            CREATE TABLE IF NOT EXISTS request_recovery(
                request_id TEXT PRIMARY KEY,
                body TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS thread_starts(
                thread_id TEXT PRIMARY KEY,
                attempted INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rework_counters(
                scope_key TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                history TEXT NOT NULL DEFAULT '[]',
                updated REAL NOT NULL
            );
            """
        )
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('protocol', ?)", (PROTOCOL,))
        self.db.commit()

    def event(self, kind: str, **data: Any) -> None:
        with self._lock:
            self.db.execute(
                "INSERT INTO journal(at, kind, payload) VALUES(?, ?, ?)",
                (time.time(), kind, json.dumps(data, ensure_ascii=False)),
            )

    @property
    def active(self) -> bool:
        with self._lock:
            row = self.db.execute("SELECT value FROM meta WHERE key='status'").fetchone()
            return row is not None and row[0] == "active"

    def is_active(self) -> bool:
        return self.active

    def agent(self, name: str) -> dict[str, Any]:
        with self._lock:
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO agents(name, updated) VALUES(?, ?)",
                    (name, time.time()),
                )
            return dict(self.db.execute("SELECT * FROM agents WHERE name=?", (name,)).fetchone())

    def set_thread(self, name: str, thread_id: str) -> None:
        with self._lock:
            self.agent(name)
            with self.db:
                self.db.execute(
                    "UPDATE agents SET thread_id=?, updated=? WHERE name=?",
                    (thread_id, time.time(), name),
                )
                self.db.execute("INSERT OR IGNORE INTO thread_starts VALUES(?, 0)", (thread_id,))

    def thread_is_unstarted(self, thread_id: str) -> bool:
        with self._lock:
            row = self.db.execute(
                "SELECT attempted FROM thread_starts WHERE thread_id=?", (thread_id,)
            ).fetchone()
            return row is not None and row[0] == 0

    def attempt_turn(self, thread_id: str) -> None:
        with self._lock:
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO thread_starts VALUES(?, 1)", (thread_id,)
                )

    def previous_request(
        self, sender: str, receiver: str, message: str, call_key: str
    ) -> dict[str, Any] | None:
        with self._lock:
            old = self.db.execute(
                "SELECT * FROM requests WHERE call_key=?", (call_key,)
            ).fetchone()
            if old is None:
                return None
            if (old["sender"], old["receiver"], old["message"]) != (sender, receiver, message):
                raise ValueError("Repeated call_key changed its arguments")
            return dict(old)

    def returned_review_reports(self, receiver: str) -> set[str]:
        with self._lock:
            rows = self.db.execute(
                "SELECT result FROM requests WHERE receiver=? AND status='completed'",
                (receiver,),
            ).fetchall()
            reports: set[str] = set()
            for row in rows:
                try:
                    path = json.loads(row["result"]).get("report")
                except (TypeError, json.JSONDecodeError):
                    path = None
                if isinstance(path, str):
                    reports.add(path)
            return reports

    def dispatch(
        self,
        sender: str,
        receiver: str,
        message: str,
        call_key: str,
        *,
        tool_call: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            with self.db:
                old = self.previous_request(sender, receiver, message, call_key)
                if old:
                    return old
                if not self.active:
                    raise RuntimeError("Workflow is stopped; no work may be dispatched")
                if sender != "runtime" and not allowed_peer(sender, receiver):
                    raise PermissionError(
                        f"Topology violation: {sender!r} is not allowed to dispatch {receiver!r}"
                    )
                if receiver not in ALL_ROLES:
                    raise ValueError(f"Unknown receiver role: {receiver!r}")
                busy = self.db.execute(
                    "SELECT id FROM requests WHERE receiver=? AND status IN ('queued','running','waiting')",
                    (receiver,),
                ).fetchone()
                if busy:
                    raise ValueError(
                        f"Receiver {receiver!r} already has active work ({busy['id']}); "
                        "single-writer isolation forbids concurrent dispatches"
                    )
                if tool_call:
                    parent = self.agent(sender)
                    if parent["status"] != "running":
                        raise ValueError(
                            f"Agent {sender!r} cannot dispatch while status={parent['status']!r}"
                        )
                    if tool_call.get("tool") == "send_peer":
                        reply_id = tool_call.get("reply_id")
                        if not reply_id:
                            raise ValueError(
                                "Cannot identify model reply_id for workflow.send_peer call"
                            )
                        dup = self.db.execute(
                            "SELECT 1 FROM reply_dispatches WHERE thread_id=? AND reply_id=?",
                            (tool_call["threadId"], reply_id),
                        ).fetchone()
                        if dup:
                            raise ValueError(
                                "At most one workflow.send_peer call is allowed per model reply; "
                                "wait for the result before dispatching again"
                            )
                        self.db.execute(
                            "INSERT INTO reply_dispatches VALUES(?, ?, ?)",
                            (tool_call["threadId"], reply_id, call_key),
                        )
                now = time.time()
                request_id = "req-" + uuid.uuid4().hex[:12]
                self.db.execute(
                    "INSERT INTO requests VALUES(?, ?, ?, ?, ?, 'queued', NULL, ?, ?)",
                    (request_id, call_key, sender, receiver, message, now, now),
                )
                if tool_call:
                    parent = self.agent(sender)
                    self.db.execute(
                        "INSERT INTO tool_waits VALUES(?, ?, ?, ?, ?, 'waiting')",
                        (
                            request_id,
                            tool_call["threadId"],
                            tool_call.get("turnId") or parent["turn_id"],
                            tool_call["callId"],
                            tool_call.get("reply_id"),
                        ),
                    )
                    self.db.execute(
                        "UPDATE agents SET status='waiting', updated=? WHERE name=?",
                        (now, sender),
                    )
                    if parent["active_request"]:
                        self.db.execute(
                            "UPDATE requests SET status='waiting', updated=? WHERE id=?",
                            (now, parent["active_request"]),
                        )
                self.event("dispatched", request_id=request_id, sender=sender, receiver=receiver)
                return dict(
                    self.db.execute(
                        "SELECT * FROM requests WHERE id=?", (request_id,)
                    ).fetchone()
                )

    def begin(self, name: str, request_id: str, turn_id: str | None = None) -> None:
        with self._lock:
            self.agent(name)
            with self.db:
                if not self.active:
                    raise RuntimeError("Workflow is stopped")
                old = self.db.execute("SELECT * FROM agents WHERE name=?", (name,)).fetchone()
                if old["status"] == "running":
                    raise RuntimeError(f"Agent {name!r} cannot have overlapping running turns")
                req = self.db.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
                if not req or req["receiver"] != name or req["status"] not in ("queued", "waiting"):
                    raise ValueError(f"Request {request_id!r} cannot start on {name!r}")
                now = time.time()
                self.db.execute(
                    "UPDATE requests SET status='running', updated=? WHERE id=?", (now, request_id)
                )
                self.db.execute(
                    "UPDATE agents SET status='running', active_request=?, turn_id=?, updated=? WHERE name=?",
                    (request_id, turn_id, now, name),
                )

    def pending_children(self, name: str) -> list[str]:
        with self._lock:
            return [
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM requests WHERE sender=? AND status IN ('queued','running','waiting')",
                    (name,),
                ).fetchall()
            ]

    def input_writers(self, request: dict[str, Any], producers: list[str]) -> list[str]:
        """Return unfinished producers whose formal files are not yet stable for review.

        A waiting ancestor in the dispatch chain cannot modify files until this review returns;
        any other queued/running/waiting producer in `producers` forces review deferral.
        """
        with self._lock:
            pending = {
                r["receiver"]: dict(r)
                for r in self.db.execute(
                    "SELECT * FROM requests WHERE status IN ('queued','running','waiting')"
                ).fetchall()
            }
            ancestors: set[str] = set()
            cursor = request["sender"]
            while cursor in pending and cursor not in ancestors:
                ancestors.add(cursor)
                cursor = pending[cursor]["sender"]
            return [
                p
                for p in producers
                if p in pending
                and not (pending[p]["status"] == "waiting" and p in ancestors)
            ]

    def return_tool(self, request_id: str) -> dict[str, Any]:
        """Deliver completed/failed child result back into waiting parent's active turn."""
        with self._lock:
            with self.db:
                req = self.db.execute(
                    "SELECT * FROM requests WHERE id=?", (request_id,)
                ).fetchone()
                if not self.active or not req or req["status"] not in ("completed", "failed"):
                    raise RuntimeError(f"Peer result for {request_id!r} is not available")
                wait = self.db.execute(
                    "SELECT * FROM tool_waits WHERE request_id=?", (request_id,)
                ).fetchone()
                if wait and wait["status"] == "waiting":
                    now = time.time()
                    self.db.execute(
                        "UPDATE tool_waits SET status='delivered' WHERE request_id=?",
                        (request_id,),
                    )
                    self.db.execute(
                        "UPDATE inbox SET status='delivered', turn_id=? WHERE request_id=?",
                        (wait["turn_id"], request_id),
                    )
                    self.db.execute(
                        "UPDATE requests SET status='running', updated=? "
                        "WHERE id=(SELECT active_request FROM agents WHERE name=?)",
                        (now, req["sender"]),
                    )
                    self.db.execute(
                        "UPDATE agents SET status='running', updated=? WHERE name=?",
                        (now, req["sender"]),
                    )
                    self.event(
                        "tool_result_returned",
                        request_id=request_id,
                        call_id=wait["call_id"],
                        turn_id=wait["turn_id"],
                    )
                result = json.loads(req["result"])
            if req["status"] == "failed":
                raise RuntimeError(json.dumps(result, ensure_ascii=False))
            return result

    def finish(
        self, request_id: str, result: dict[str, Any], *, outcome: str | None = None
    ) -> bool:
        with self._lock:
            with self.db:
                req = self.db.execute(
                    "SELECT * FROM requests WHERE id=?", (request_id,)
                ).fetchone()
                if not req:
                    raise KeyError(request_id)
                if req["status"] == "completed":
                    if json.loads(req["result"]) != result:
                        raise ValueError("Conflicting repeated completion for request")
                    return False
                if req["status"] == "cancelled" or not self.active:
                    self.event("late_result", request_id=request_id, result=result)
                    return False
                if req["status"] != "running":
                    raise ValueError(
                        f"Only a running request can complete (got status={req['status']!r})"
                    )
                if self.pending_children(req["receiver"]):
                    raise ValueError("Cannot complete while child work remains unfinished")
                now = time.time()
                body = json.dumps(result, ensure_ascii=False)
                self.db.execute(
                    "UPDATE requests SET status='completed', result=?, updated=? WHERE id=?",
                    (body, now, request_id),
                )
                self.db.execute(
                    "UPDATE agents SET status='idle', active_request=NULL, turn_id=NULL, updated=? WHERE name=?",
                    (now, req["receiver"]),
                )
                self.db.execute(
                    "INSERT INTO inbox(agent, request_id, body) VALUES(?, ?, ?)",
                    (req["sender"], request_id, body),
                )
                self.db.execute(
                    "DELETE FROM request_recovery WHERE request_id=?", (request_id,)
                )
                self.event("completed", request_id=request_id, receiver=req["receiver"])
                if outcome:
                    self.record_decision(outcome, result)
                return True

    def fail(self, request_id: str, error: Exception) -> bool:
        """Record a protocol/contract error and queue failure notice to caller inbox."""
        with self._lock:
            with self.db:
                req = self.db.execute(
                    "SELECT * FROM requests WHERE id=?", (request_id,)
                ).fetchone()
                if not self.active or not req or req["status"] in ("completed", "failed", "cancelled"):
                    return False
                if self.pending_children(req["receiver"]):
                    raise RuntimeError("Cannot fail a request while its child work is active")
                now = time.time()
                result = {
                    "status": "error",
                    "request_id": request_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                body = json.dumps(result, ensure_ascii=False)
                self.db.execute(
                    "UPDATE requests SET status='failed', result=?, updated=? WHERE id=?",
                    (body, now, request_id),
                )
                self.db.execute(
                    "UPDATE agents SET status='idle', active_request=NULL, turn_id=NULL, updated=? WHERE name=?",
                    (now, req["receiver"]),
                )
                self.db.execute(
                    "INSERT INTO inbox(agent, request_id, body) VALUES(?, ?, ?)",
                    (req["sender"], request_id, body),
                )
                self.event("request_failed", **result)
                return True

    def interrupt(self, request_id: str, error: Exception) -> None:
        """Preserve an interrupted unfinished request for explicit checkpoint resume (never a product failure)."""
        with self._lock:
            with self.db:
                req = self.db.execute(
                    "SELECT * FROM requests WHERE id=?", (request_id,)
                ).fetchone()
                if not self.active or not req or req["status"] not in ("queued", "running", "waiting"):
                    raise ValueError("Only unfinished work can be interrupted")
                now = time.time()
                record = {
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "at": now,
                }
                self.db.execute(
                    "INSERT OR REPLACE INTO request_recovery VALUES(?, ?)",
                    (request_id, json.dumps(record, ensure_ascii=False)),
                )
                waiting = bool(
                    self.pending_children(req["receiver"]) or self.pending_mail(req["receiver"])
                )
                self.db.execute(
                    "UPDATE requests SET status=?, updated=? WHERE id=?",
                    ("waiting" if waiting else "queued", now, request_id),
                )
                self.db.execute(
                    "UPDATE agents SET status=?, active_request=?, turn_id=NULL, updated=? WHERE name=?",
                    ("waiting" if waiting else "idle", request_id if waiting else None, now, req["receiver"]),
                )
                self.event(
                    "request_interrupted",
                    request_id=request_id,
                    receiver=req["receiver"],
                    **record,
                )

    def recovery(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.db.execute(
                "SELECT body FROM request_recovery WHERE request_id=?", (request_id,)
            ).fetchone()
            return json.loads(row[0]) if row else None

    def queued(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.active:
                return []
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT * FROM requests WHERE status='queued' ORDER BY created"
                ).fetchall()
            ]

    def pending_mail(self, name: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT * FROM inbox WHERE agent=? AND status='pending' ORDER BY id",
                    (name,),
                ).fetchall()
            ]

    def ready_mail(self, name: str) -> list[dict[str, Any]]:
        with self._lock:
            if (
                not self.active
                or self.agent(name)["status"] != "waiting"
                or self.pending_children(name)
            ):
                return []
            return self.pending_mail(name)

    def mail_started(self, ids: list[int], turn_id: str, *, agent: str | None = None) -> None:
        with self._lock:
            with self.db:
                if agent is not None:
                    self.db.execute(
                        "UPDATE agents SET turn_id=? WHERE name=? AND status='running'",
                        (turn_id, agent),
                    )
                for mid in ids:
                    self.db.execute(
                        "UPDATE inbox SET status='delivered', turn_id=? WHERE id=? AND status='pending'",
                        (turn_id, mid),
                    )
                    self.db.execute(
                        "UPDATE tool_waits SET status='delivered' "
                        "WHERE request_id=(SELECT request_id FROM inbox WHERE id=?)",
                        (mid,),
                    )
                self.event("mail_delivered", ids=ids, turn_id=turn_id)

    def increment_rework(
        self, scope_key: str, kind: str, *, note: dict[str, Any] | None = None
    ) -> int:
        with self._lock:
            with self.db:
                row = self.db.execute(
                    "SELECT count, history FROM rework_counters WHERE scope_key=?",
                    (scope_key,),
                ).fetchone()
                now = time.time()
                count = (row["count"] if row else 0) + 1
                history = json.loads(row["history"]) if row else []
                history.append({"round": count, "at": now, **(note or {})})
                self.db.execute(
                    "INSERT OR REPLACE INTO rework_counters VALUES(?, ?, ?, ?, ?)",
                    (scope_key, kind, count, json.dumps(history, ensure_ascii=False), now),
                )
                self.event("rework_incremented", scope_key=scope_key, counter_kind=kind, count=count)
                return count

    def get_rework(self, scope_key: str) -> dict[str, Any]:
        with self._lock:
            row = self.db.execute(
                "SELECT * FROM rework_counters WHERE scope_key=?", (scope_key,)
            ).fetchone()
            if not row:
                return {"scope_key": scope_key, "count": 0, "history": []}
            return {
                "scope_key": row["scope_key"],
                "kind": row["kind"],
                "count": row["count"],
                "history": json.loads(row["history"]),
            }

    def decision(self) -> dict[str, Any] | None:
        with self._lock:
            row = self.db.execute("SELECT value FROM meta WHERE key='decision'").fetchone()
            return json.loads(row[0]) if row else None

    def record_decision(self, outcome: str, result: dict[str, Any]) -> None:
        with self._lock:
            data = {"outcome": outcome, "result": result}
            previous = self.decision()
            if previous is not None and previous != data:
                raise ValueError("Conflicting terminal decision")
            self.db.execute(
                "INSERT OR IGNORE INTO meta VALUES('decision', ?)",
                (json.dumps(data, ensure_ascii=False),),
            )

    def save_decision(self, outcome: str, result: dict[str, Any]) -> None:
        with self._lock:
            with self.db:
                self.record_decision(outcome, result)

    def stop(self, reason: str) -> None:
        with self._lock:
            with self.db:
                self.db.execute("UPDATE meta SET value='stopped' WHERE key='status'")
                self.db.execute(
                    "UPDATE requests SET status='cancelled', updated=? "
                    "WHERE status IN ('queued','running','waiting')",
                    (time.time(),),
                )
                self.event("stopped", reason=reason)

    def stop_reason(self) -> str:
        with self._lock:
            row = self.db.execute(
                "SELECT payload FROM journal WHERE kind='stopped' ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return json.loads(row[0])["reason"] if row else "Workflow stopped by operator"

    def journal_entries(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if kind:
                rows = self.db.execute(
                    "SELECT * FROM journal WHERE kind=? ORDER BY seq", (kind,)
                ).fetchall()
            else:
                rows = self.db.execute("SELECT * FROM journal ORDER BY seq").fetchall()
            return [
                {"seq": r["seq"], "at": r["at"], "kind": r["kind"], **json.loads(r["payload"])}
                for r in rows
            ]

    def close(self) -> None:
        with self._lock:
            self.db.close()
