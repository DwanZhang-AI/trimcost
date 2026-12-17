"""Four-class error taxonomy, gateway retry policy, 413 compaction, service recovery & matched checkpoints.

- Class 1: CompletionContractError (in-thread auto-correction up to 3 attempts, preserving existing files)
- Class 2: TransientModelError / ContextTooLargeError (gateway backoff retry; single-shot 413 compaction)
- Class 3: ExecutionInterrupted vs ServiceScriptFailed (never conflated with strategy quality regression!)
- Class 4: BusinessDefect (routed to Decision Hub root-cause triage)
- CheckpointStore: atomic matched snapshot of SQLite state + workspace manifests + scheduler metadata.
"""
from __future__ import annotations

import asyncio
import json
import random
import shutil
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

from .state import PROTOCOL
from .util import atomic_json, read_json

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Class 1: Completion Contract Failure (auto-correctable in-thread <= 3 times)
# ---------------------------------------------------------------------------
class CompletionContractError(ValueError):
    """Missing required fields, unreviewed completion, or malformed JSON handoff."""


class ReviewInputsChanged(ValueError):
    """Formal production files changed between review start snapshot and completion."""

    def __init__(self, owner: str, reviewed: dict[str, str], current: dict[str, str]):
        super().__init__(
            f"Formal production files changed during review of {owner!r}; "
            "approval invalidated—return to owner for verification and fresh review"
        )
        self.owner = owner
        self.reviewed = reviewed
        self.current = current


# ---------------------------------------------------------------------------
# Class 2: Model Transport / 413 Context Overflow
# ---------------------------------------------------------------------------
class TransientModelError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ContextTooLargeError(RuntimeError):
    """HTTP 413 request payload too large—eligible for single-shot native context compaction."""

    status_code = 413


@dataclass
class RequestRetryPolicy:
    """Gateway-level per-request retry policy (never multiplied by rerunning whole Agent turns)."""

    max_retries: int = 5
    budget_seconds: float = 60.0
    initial_delay_seconds: float = 0.05
    max_delay_seconds: float = 2.0
    jitter: bool = False

    async def execute(self, fn: Callable[[], Awaitable[T]]) -> tuple[T, int]:
        started = time.monotonic()
        attempts = 0
        delay = self.initial_delay_seconds
        while True:
            attempts += 1
            try:
                return await fn(), attempts
            except ContextTooLargeError:
                # HTTP 413 is NEVER retried verbatim!
                raise
            except TransientModelError:
                if attempts > self.max_retries:
                    raise
                elapsed = time.monotonic() - started
                wait = min(delay, self.max_delay_seconds)
                if self.jitter:
                    wait = wait * random.uniform(0.85, 1.0)
                if elapsed + wait > self.budget_seconds:
                    raise
                await asyncio.sleep(wait)
                delay = min(delay * 2.0, self.max_delay_seconds)


# ---------------------------------------------------------------------------
# Class 3: Infrastructure / Sandbox / Service Script Interruptions
# ---------------------------------------------------------------------------
class SandboxLost(RuntimeError):
    pass


class ControlInterrupted(RuntimeError):
    pass


class ConversationUnavailable(RuntimeError):
    def __init__(self, thread_id: str, error: str):
        super().__init__(f"Cannot restore conversation {thread_id}: {error}")
        self.thread_id = thread_id
        self.error = error


class NativeTurnInterrupted(RuntimeError):
    def __init__(self, outcome: dict[str, Any]):
        super().__init__("Native turn interrupted: " + json.dumps(outcome, ensure_ascii=False))
        self.outcome = outcome


class ServiceRestoreInterrupted(RuntimeError):
    """Transport/unknown-outcome failure while restoring a service—treated as infrastructure interruption."""


class ServiceScriptFailed(RuntimeError):
    """Executed script returned a non-zero exit code—repairable by its owning role."""

    def __init__(self, failures: list[dict[str, Any]]):
        super().__init__("Service recovery script returned non-zero exit code")
        self.failures = failures


def execution_interrupted(error: BaseException) -> bool:
    """Distinguish resumable infrastructure/transport interruptions from product/strategy defects."""
    return isinstance(
        error,
        (
            NativeTurnInterrupted,
            ConversationUnavailable,
            SandboxLost,
            ControlInterrupted,
            ServiceRestoreInterrupted,
            TransientModelError,
            OSError,
            asyncio.TimeoutError,
        ),
    )


def continuation_note(recovery: dict[str, Any] | None = None) -> str:
    msg = (
        "[Checkpoint Resume] Continue the original request using your existing thread and restored files. "
        "The previous infrastructure/transport interruption is NOT a strategy or quality failure; "
        "inspect completed files first and resume only the remaining work.\n"
    )
    if recovery:
        msg += "Previous interruption record: " + json.dumps(recovery, ensure_ascii=False) + "\n"
    return msg


# ---------------------------------------------------------------------------
# Matched Checkpoint Store (SQLite DB + Workspace Snapshot + Scheduler State)
# ---------------------------------------------------------------------------
class BadCheckpoint(ValueError):
    pass


SAVED_SCHEDULER_FIELDS: tuple[str, ...] = (
    "root_request",
    "approvals",
    "primary_approvals",
    "review_inputs",
    "isolated_results",
    "runtime_executions",
    "finalized",
    "release_bundle",
    "rework_history",
    "pareto_snapshots",
    "service_errors",
)


@dataclass
class CheckpointStore:
    root: Path
    retries: int = 3
    last_successful: dict[str, Any] | None = field(default=None)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "commits").mkdir(parents=True, exist_ok=True)

    def save(
        self,
        *,
        step: str,
        state_db_path: Path,
        workspace_root: Path,
        scheduler_state: dict[str, Any],
        elapsed_seconds: float,
        model_calls: int,
        experiment_spend: float,
    ) -> dict[str, Any]:
        """Atomically save a matched cut of SQLite DB, workspace files, and scheduler metadata."""
        key = f"ckpt-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
        commit_dir = self.root / "commits" / key
        tmp_dir = self.root / "commits" / f".tmp-{key}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Hot online backup of SQLite WAL database so the cut is transactionally consistent.
            dst_db = tmp_dir / "state.sqlite3"
            with closing(sqlite3.connect(str(state_db_path))) as src, closing(
                sqlite3.connect(str(dst_db))
            ) as dst:
                src.backup(dst)
            shutil.copytree(workspace_root, tmp_dir / "workspace", dirs_exist_ok=True)
            payload = {
                "key": key,
                "step": step,
                "saved_at": time.time(),
                "protocol": PROTOCOL,
                "elapsed": elapsed_seconds,
                "model_calls": model_calls,
                "experiment_spend": experiment_spend,
                "scheduler": scheduler_state,
            }
            atomic_json(tmp_dir / "checkpoint.json", payload)
            tmp_dir.rename(commit_dir)
            meta = {"key": key, "step": step, "path": str(commit_dir), "saved_at": payload["saved_at"]}
            atomic_json(self.root / "latest.json", meta)
            self.last_successful = meta
            return meta
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def load_latest(self) -> tuple[Path, dict[str, Any]]:
        latest_file = self.root / "latest.json"
        if not latest_file.is_file():
            raise BadCheckpoint("No committed checkpoint found")
        latest = read_json(latest_file)
        commit_dir = Path(latest["path"])
        return self.load(commit_dir)

    def load(self, commit_dir: Path) -> tuple[Path, dict[str, Any]]:
        ckpt_file = commit_dir / "checkpoint.json"
        db_file = commit_dir / "state.sqlite3"
        ws_dir = commit_dir / "workspace"
        if not ckpt_file.is_file() or not db_file.is_file() or not ws_dir.is_dir():
            raise BadCheckpoint(f"Incomplete checkpoint directory: {commit_dir}")
        payload = read_json(ckpt_file)
        scheduler = payload.get("scheduler") or {}
        for f in SAVED_SCHEDULER_FIELDS:
            if f not in scheduler:
                raise BadCheckpoint(f"Checkpoint missing scheduler field: {f}")
        if not scheduler.get("root_request"):
            raise BadCheckpoint("Checkpoint lacks root_request")
        with closing(sqlite3.connect(str(db_file))) as db:
            proto = db.execute("SELECT value FROM meta WHERE key='protocol'").fetchone()
            if proto != (PROTOCOL,):
                raise BadCheckpoint(f"Checkpoint protocol mismatch: {proto!r}")
            root = db.execute(
                "SELECT id, status FROM requests WHERE id=?", (scheduler["root_request"],)
            ).fetchone()
            if not root:
                raise BadCheckpoint("Checkpoint SQLite DB lacks saved root_request")
        return commit_dir, payload

    def restore_into(self, commit_dir: Path, target_state_db: Path, target_workspace: Path) -> dict[str, Any]:
        _, payload = self.load(commit_dir)
        target_state_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(commit_dir / "state.sqlite3", target_state_db)
        if target_workspace.exists():
            shutil.rmtree(target_workspace)
        shutil.copytree(commit_dir / "workspace", target_workspace)
        return payload
