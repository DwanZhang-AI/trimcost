"""True Event-Driven Star-Hub Workflow Orchestrator.

Enforces in runtime code:
- Event-driven async `work()` loop with `asyncio.Event` wakeup, concurrent worker jobs, non-blocking
  `peer_results` futures, true `review_deferred` waiting & auto-resumption when upstream writers finish,
  and `ready_mail` resumption across matched checkpoints.
- Strict Star-Hub + paired-reviewer + Tier-2 isolated-reviewer topology (`allowed_peer`)
- Durable SQLite WAL state machine (`State`) & persistent threads
- Compiled read-only `/agents/<role>/INSTRUCTION.md` materialized for every role
- Content-fingerprint invalidation (`current_inputs`, `approved`, `ReviewInputsChanged`)
- Hard prerequisite gates (`PREREQUISITES`) blocking experiment launch before B-S1 & Q-S1 pass
- Build artifact SHA-256 integrity verification (`verify_build_artifact`) before experiment & release
- Support for BOTH live HTTP/SSE isolated proxy paired experiments (`execution_mode="live_http"`)
  and fast deterministic in-memory experiments (`execution_mode="in_memory"`)
- Two-stage approvals for Quality (`rubric_freeze` / `paired_eval`) and Builder (`test_build` / `release_check`)
- Report DAG & anti-hiding checks (`load_report`, `check_independent_reports`, `check_runtime_coverage`)
- Four-class error separation, 3-level circuit breakers, matched checkpoints & resume
- Hard 7-point release gate (`finalize_release`) exporting immutable `release_bundle`.
"""
from __future__ import annotations
from .actions import common_capabilities

import asyncio
import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from jsonschema import Draft202012Validator

from .builder_artifacts import verify_build_artifact
from .contracts import (
    DEPENDENCIES,
    PREREQUISITES,
    REQUIRED,
    STAGE_ROOTS,
    TWO_STAGE_REPORTS,
    current_inputs,
    isolated_input_paths,
    parse_reply,
    tools_for,
    validate_envelope,
    validate_release_bundle,
)
from .cost import account_experiment_costs
from .experiment import (
    BuildRuntimeConfig,
    execute_paired_experiment,
    execute_paired_experiment_live,
    run_triage_probe,
)
from .limits import (
    BUSINESS_TERMINAL_OUTCOMES,
    BudgetExhaustedError,
    BudgetTracker,
    CircuitBreakerTripped,
    RunLimits,
    TerminalOutcome,
)
from .permissions import (
    IsolatedSandbox,
    ScopedWorkspace,
    Workspace,
    is_agent_record,
    role_filesystem,
)
from .prompts import materialize_instructions
from .recovery import (
    CheckpointStore,
    CompletionContractError,
    ContextTooLargeError,
    NativeTurnInterrupted,
    RequestRetryPolicy,
    ReviewInputsChanged,
    ServiceScriptFailed,
    continuation_note,
    execution_interrupted,
)
from .reports import check_independent_reports, load_report, reference_fingerprints
from .runtime_checks import check_runtime_coverage, implementation_signature, unfinished_execution
from .decisions import DecisionBlocked
from .state import (
    HUB,
    OWNERS,
    PRODUCERS,
    State,
)
from .util import atomic_json, digest, read_jsonl, write_jsonl

SCHEDULER_RECHECK_SECONDS = 0.05


@dataclass
class AgentThread:
    role: str
    thread_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    compactions: int = 0

    def compact(self) -> dict[str, Any]:
        self.compactions += 1
        if len(self.messages) > 2:
            summary = f"[Compacted {len(self.messages) - 1} prior turns]"
            self.messages = [self.messages[0], {"role": "system", "content": summary}]
        return {"status": "compacted", "compactions": self.compactions}


@dataclass
class TurnContext:
    """Execution context handed to a pluggable RoleHandler (LLM-backed or deterministic domain agent)."""

    orchestrator: "CostLayerOrchestrator"
    role: str
    isolated: bool
    thread: AgentThread
    request_id: str
    message: str
    workspace: ScopedWorkspace
    raw_workspace: Workspace
    review_root: str | None = None
    review_stage: str | None = None
    reply_counter: int = 0
    diagnostic: bool = False
    trace_tools: Any = None

    def next_reply_id(self) -> str:
        self.reply_counter += 1
        return f"reply-{self.request_id}-{self.reply_counter}"

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        reply_id: str | None = None,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.orchestrator.handle_tool(
            role=self.role,
            isolated=self.isolated,
            thread_id=self.thread.thread_id,
            call_id=call_id or f"call-{uuid.uuid4().hex[:10]}",
            reply_id=reply_id or self.next_reply_id(),
            tool_name=tool_name,
            arguments=arguments,
            active_workspace=self.raw_workspace,
        )


RoleHandler = Callable[[TurnContext], Awaitable[str | dict[str, Any]]]


class CostLayerOrchestrator:
    """Full-scale event-driven Star-Hub orchestrator governing offline build, triage, rework, review & release gate."""

    def __init__(
        self,
        run_dir: Path,
        *,
        handlers: dict[str, RoleHandler],
        limits: RunLimits | None = None,
        retry_policy: RequestRetryPolicy | None = None,
        enable_checkpoints: bool = True,
        build_registry: dict[str, BuildRuntimeConfig] | None = None,
        restored_checkpoint: tuple[Path, dict[str, Any]] | None = None,
        execution_mode: str = "in_memory",
        decision_gateway=None,
        trial_runner=None,
        environment=None,
    ) -> None:
        if execution_mode != "raw_batch" and (execution_mode == "responses_replay") != (decision_gateway is not None):
            raise ValueError("Supply a Responses gateway only for responses_replay or raw_batch")
        self.decision_gateway = decision_gateway
        if trial_runner is not None and environment is not None:
            raise ValueError("Choose fixed-turn replay or a task environment")
        if trial_runner is not None and getattr(trial_runner, "quality_scope", None) != "fixed_turn_reference_match":
            raise ValueError("Task success requires an environment with reset and task checks")
        from .environment import EnvironmentRunner
        self.environment = EnvironmentRunner(environment) if environment is not None else None
        self.trial_runner = self.environment or trial_runner
        if self.trial_runner is not None:
            if execution_mode != "raw_batch" or restored_checkpoint is not None:
                raise ValueError("Trial feedback requires a fresh raw batch")
            enable_checkpoints = False
        self.optimization_mode = "environment" if self.environment else "trace_only"
        self.trials = []
        self.prior_decisions = {}
        self.pending_review = None
        if execution_mode not in ("in_memory", "live_http", "responses_replay", "raw_batch"):
            raise ValueError(f"Unsupported execution_mode: {execution_mode!r}")
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ws_root = self.run_dir / "workspace"
        self.state_db = self.run_dir / "state.sqlite3"
        self.events_jsonl_path = self.run_dir / "events.jsonl"
        self.handlers = dict(handlers)
        self.limits = limits or RunLimits()
        self.retry_policy = retry_policy or RequestRetryPolicy()
        self.build_registry: dict[str, BuildRuntimeConfig] = dict(build_registry or {})
        self.execution_mode = execution_mode
        self.checkpoints = CheckpointStore(self.run_dir / "checkpoints") if enable_checkpoints else None

        # Scheduler state persisted across matched checkpoints
        self.root_request: str | None = None
        self.approvals: dict[str, dict[str, Any]] = {}
        self.primary_approvals: dict[str, dict[str, Any]] = {}
        self.review_inputs: dict[str, dict[str, str]] = {}
        self.isolated_results: dict[str, dict[str, Any]] = {}
        self.runtime_executions: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        self.finalized: bool = False
        self.release_bundle: dict[str, Any] | None = None
        self.rework_history: list[dict[str, Any]] = []
        self.pareto_snapshots: list[dict[str, Any]] = []
        self.service_errors: dict[str, dict[str, Any]] = {}

        # Ephemeral event-driven runtime coordination
        self.threads: dict[str, AgentThread] = {}
        self.active_review_stage: dict[str, str] = {}
        self.review_deferred_log: list[dict[str, Any]] = []
        self.review_waiting: dict[str, list[str]] = {}
        self.events_log: list[dict[str, Any]] = []
        self.prior_experiments: dict[str, dict[str, Any]] = {}
        self.wakeup = asyncio.Event()
        self.jobs: dict[str, asyncio.Task[Any]] = {}
        self.peer_results: dict[str, asyncio.Future[None]] = {}
        self._scheduler_running: bool = False

        # Optional hook for tests to inject mid-review mutations or faults cleanly
        self.hooks: dict[str, Callable[..., Any]] = {}

        elapsed_before = 0.0
        calls_before = 0
        spend_before = 0.0
        if restored_checkpoint is not None:
            ckpt_dir, payload = restored_checkpoint
            settings = payload["scheduler"]
            if settings.get("execution_mode") != self.execution_mode:
                raise ValueError("Checkpoint execution mode does not match the requested mode")
            if self.execution_mode == "raw_batch":
                if settings["model_enabled"] != (self.decision_gateway is not None):
                    raise ValueError("Cannot switch role execution mode during resume")
                self.limits = RunLimits(**settings["limits"])
            assert self.checkpoints is not None
            self.checkpoints.restore_into(ckpt_dir, self.state_db, self.ws_root)
            sched = payload["scheduler"]
            self.root_request = sched["root_request"]
            self.approvals = copy.deepcopy(sched["approvals"])
            self.primary_approvals = copy.deepcopy(sched["primary_approvals"])
            self.review_inputs = copy.deepcopy(sched["review_inputs"])
            self.isolated_results = copy.deepcopy(sched["isolated_results"])
            self.runtime_executions = {
                k: (v[0], v[1]) for k, v in copy.deepcopy(sched["runtime_executions"]).items()
            }
            self.finalized = bool(sched["finalized"])
            self.release_bundle = copy.deepcopy(sched["release_bundle"])
            self.rework_history = copy.deepcopy(sched["rework_history"])
            self.pareto_snapshots = copy.deepcopy(sched["pareto_snapshots"])
            self.service_errors = copy.deepcopy(sched["service_errors"])
            elapsed_before = float(payload.get("elapsed", 0.0))
            calls_before = int(payload.get("model_calls", 0))
            spend_before = float(payload.get("experiment_spend", 0.0))

        self.workspace = Workspace(self.ws_root)
        materialize_instructions(self.workspace)
        self.state = State(self.state_db)
        self.budgets = BudgetTracker(
            limits=self.limits,
            model_calls_used=calls_before,
            experiment_spend_used=spend_before,
            elapsed_before=elapsed_before,
        )
        if restored_checkpoint is not None:
            self.budgets.restore_usage(sched["model_budget"])
        if self.decision_gateway is not None:
            self.decision_gateway.budget = self.budgets


    def log(self, kind: str, **fields: Any) -> None:
        entry = {"at": time.time(), "kind": kind, **fields}
        self.events_log.append(entry)
        self.state.event(kind, **fields)
        try:
            with self.events_jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _scheduler_snapshot(self) -> dict[str, Any]:
        return {
            "root_request": self.root_request,
            "execution_mode": self.execution_mode,
            "model_enabled": self.decision_gateway is not None,
            "limits": vars(self.limits).copy(),
            "approvals": copy.deepcopy(self.approvals),
            "model_budget": self.budgets.snapshot(),
            "primary_approvals": copy.deepcopy(self.primary_approvals),
            "review_inputs": copy.deepcopy(self.review_inputs),
            "isolated_results": copy.deepcopy(self.isolated_results),
            "runtime_executions": {
                k: [v[0], v[1]] for k, v in copy.deepcopy(self.runtime_executions).items()
            },
            "finalized": self.finalized,
            "release_bundle": copy.deepcopy(self.release_bundle),
            "rework_history": copy.deepcopy(self.rework_history),
            "pareto_snapshots": copy.deepcopy(self.pareto_snapshots),
            "service_errors": copy.deepcopy(self.service_errors),
        }

    def save_checkpoint(self, step: str) -> dict[str, Any] | None:
        if self.checkpoints is None:
            return None
        meta = self.checkpoints.save(
            step=step,
            state_db_path=self.state_db,
            workspace_root=self.ws_root,
            scheduler_state=self._scheduler_snapshot(),
            elapsed_seconds=self.budgets.elapsed_seconds,
            model_calls=self.budgets.model_calls_used,
            experiment_spend=self.budgets.experiment_spend_used,
        )
        self.log("checkpoint_saved", step=step, key=meta["key"])
        return meta

    # ------------------------------------------------------------------
    # Content-fingerprint approval & prerequisite verification
    # ------------------------------------------------------------------
    def _stage_for_owner_and_review_stage(self, owner: str, review_stage: str | None = None) -> str:
        if owner == "quality":
            return "quality_rubric" if review_stage == "rubric_freeze" else "quality_eval"
        if owner == "builder":
            return "builder_release" if review_stage == "release_check" else "builder_test"
        return owner

    def approved(self, stage: str) -> bool:
        """Check whether `stage` has an approval whose content fingerprints match current workspace."""
        if stage in ("quality_rubric",):
            approval = self.primary_approvals.get("quality")
        elif stage == "builder_test":
            approval = self.primary_approvals.get("builder") or self.approvals.get("builder_test")
        else:
            approval = self.approvals.get(stage)

        if not approval:
            return False
        if approval.get("inputs") != current_inputs(self.workspace, stage):
            return False

        if stage == "quality_eval":
            if not self.approved("quality_rubric"):
                return False
            prim = self.primary_approvals.get("quality") or {}
            if prim.get("references"):
                cur_refs = reference_fingerprints(self.workspace, prim["references"].keys())
                if cur_refs != prim["references"]:
                    return False

        if stage == "builder_release":
            if not self.approved("builder_test"):
                return False

        if approval.get("implementation_signature"):
            if approval["implementation_signature"] != implementation_signature():
                return False

        return True

    def require_artifacts(self, stage: str) -> None:
        root, _ = STAGE_ROOTS[stage]
        for fname in REQUIRED.get(stage, []):
            vpath = f"{root}/{fname}"
            if not self.workspace.is_file(vpath):
                raise CompletionContractError(f"Missing required formal artifact for {stage}: {vpath}")
            if fname.endswith(".json"):
                val = self.workspace.read_json(vpath)
                if not isinstance(val, dict) or not val:
                    raise CompletionContractError(f"Artifact JSON must be a non-empty object: {vpath}")

    def check_prerequisites(self, target_stage: str) -> None:
        for prereq in PREREQUISITES.get(target_stage, []):
            if not self.approved(prereq):
                raise ValueError(
                    f"Prerequisite gate blocked {target_stage!r}: {prereq!r} must complete and "
                    "pass review on its current inputs before proceeding"
                )

    # ------------------------------------------------------------------
    # Persistent Thread Lifecycle
    # ------------------------------------------------------------------
    def ensure_thread(self, role: str, *, isolated: bool = False) -> AgentThread:
        if isolated:
            tid = f"thread-{role}-iso-{uuid.uuid4().hex[:8]}"
            thread = AgentThread(role=role, thread_id=tid)
            self.state.set_thread(role, tid)
            return thread

        if role in self.threads:
            return self.threads[role]

        saved = self.state.agent(role)
        if saved.get("thread_id"):
            tid = saved["thread_id"]
            thread = AgentThread(role=role, thread_id=tid)
        else:
            tid = f"thread-{role}-{uuid.uuid4().hex[:8]}"
            thread = AgentThread(role=role, thread_id=tid)
            self.state.set_thread(role, tid)
        self.threads[role] = thread
        return thread

    # ------------------------------------------------------------------
    # Tool Dispatcher (enforcing allowed_peer, prerequisites, isolated reviews, gates)
    # ------------------------------------------------------------------
    async def handle_tool(
        self,
        *,
        role: str,
        isolated: bool,
        thread_id: str,
        call_id: str,
        reply_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        active_workspace: Workspace,
    ) -> dict[str, Any]:
        self.budgets.check_time_budget()
        base_role = role.removesuffix("_isolated")
        tdefs = tools_for(base_role, isolated=isolated)
        tdef = next((t for t in tdefs if t["name"] == tool_name), None)
        if tdef is None:
            raise PermissionError(f"Role {role!r} (isolated={isolated}) does not have tool {tool_name!r}")
        err = next(Draft202012Validator(tdef["inputSchema"]).iter_errors(arguments), None)
        if err is not None:
            raise ValueError(f"Invalid arguments for {tool_name}: {err.message}")

        call_key = f"{thread_id}:{call_id}"

        if tool_name == "send_peer":
            return await self._tool_send_peer(
                sender=role,
                receiver=arguments["to"],
                message=arguments["message"],
                call_key=call_key,
                thread_id=thread_id,
                call_id=call_id,
                reply_id=reply_id,
            )

        if tool_name == "request_isolated_review":
            return await self._tool_isolated_review(
                reviewer_role=base_role,
                args=arguments,
                call_key=call_key,
                thread_id=thread_id,
                call_id=call_id,
                reply_id=reply_id,
            )

        if tool_name == "freeze_and_run_experiment":
            return await self._tool_freeze_and_run_experiment(arguments)

        if tool_name == "triage_probe":
            return await self._tool_triage_probe(arguments)

        if tool_name == "finalize_release":
            return await self._tool_finalize_release(arguments)

        raise ValueError(f"Unknown tool: {tool_name}")

    async def _tool_send_peer(
        self,
        *,
        sender: str,
        receiver: str,
        message: str,
        call_key: str,
        thread_id: str,
        call_id: str,
        reply_id: str,
    ) -> dict[str, Any]:
        prev = self.state.previous_request(sender, receiver, message, call_key)
        if prev and prev["status"] in ("completed", "failed"):
            return self.state.return_tool(prev["id"])

        msg_obj: dict[str, Any] = {}
        try:
            parsed = json.loads(message)
            if isinstance(parsed, dict):
                msg_obj = parsed
        except json.JSONDecodeError:
            pass

        if sender == HUB and receiver in PRODUCERS:
            stage_hint = msg_obj.get("stage")
            if receiver == "builder":
                target_stage = "builder_release" if stage_hint == "release_check" else "builder_test"
            elif receiver == "quality":
                target_stage = "quality_eval" if stage_hint == "paired_eval" else "quality_rubric"
            else:
                target_stage = receiver
            self.check_prerequisites(target_stage)

        review_stage = msg_obj.get("review_stage")
        if receiver in OWNERS:
            owner = OWNERS[receiver]
            if owner == "quality" and not review_stage:
                review_stage = (
                    "paired_eval"
                    if (self.approved("quality_rubric") and self.workspace.is_file("/agents/quality/work/quality_report.json"))
                    else "rubric_freeze"
                )
            elif owner == "builder" and not review_stage:
                review_stage = (
                    "release_check"
                    if (self.approved("builder_test") and self.workspace.is_file("/agents/builder/work/release_config.json"))
                    else "test_build"
                )
            elif not review_stage:
                review_stage = "default"
            stage = self._stage_for_owner_and_review_stage(owner, review_stage)
            if stage in REQUIRED:
                self.require_artifacts(stage)
            self.active_review_stage[receiver] = review_stage

        req = self.state.dispatch(
            sender,
            receiver,
            message,
            call_key,
            tool_call={
                "tool": "send_peer",
                "threadId": thread_id,
                "callId": call_id,
                "reply_id": reply_id,
            },
        )
        self.log("dispatch", sender=sender, receiver=receiver, request_id=req["id"])

        if self._scheduler_running:
            # True event-driven handoff: register future, wake scheduler, await completion without inline recursion!
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self.peer_results[req["id"]] = fut
            self.wakeup.set()
            try:
                await fut
            finally:
                self.peer_results.pop(req["id"], None)
            return self.state.return_tool(req["id"])

        # Fallback for direct unit-test calls outside `orchestrator.run()`
        await self._execute_request(req)
        return self.state.return_tool(req["id"])

    async def _tool_isolated_review(
        self,
        *,
        reviewer_role: str,
        args: dict[str, Any],
        call_key: str,
        thread_id: str,
        call_id: str,
        reply_id: str,
    ) -> dict[str, Any]:
        owner = OWNERS[reviewer_role]
        review_stage = self.active_review_stage.get(reviewer_role, "default")
        stage = self._stage_for_owner_and_review_stage(owner, review_stage)
        shared_report_path = args["shared_report"]

        graph = load_report(self.workspace, shared_report_path, root=f"/agents/{reviewer_role}/work")
        if reviewer_role in ("builder_review", "optimizer_review") and not graph.data["passed"]:
            raise ValueError(
                f"Finish and pass shared-workspace review before requesting clean sandbox for {reviewer_role}"
            )

        blind_closed = reviewer_role in ("builder_review", "quality_review")
        additional = list(args.get("input_paths") or [])
        if not blind_closed:
            additional = [*additional, *sorted(graph.files - {graph.path})]
        whitelisted = isolated_input_paths(
            reviewer_role,
            additional,
            shared_report=graph.path,
            blind_closed=blind_closed,
        )
        if self.execution_mode == "raw_batch" and reviewer_role == "optimizer_review":
            whitelisted.remove("/input/raw_traces.jsonl")
            whitelisted.append("/input/projected_tasks.jsonl")
        # Include packaged build bundle directory for closed black-box builder_review verification!
        if reviewer_role == "builder_review" and self.workspace.is_file("/agents/builder/work/build_manifest.json"):
            bm = self.workspace.read_json("/agents/builder/work/build_manifest.json")
            art_dir = bm.get("artifact_dir")
            if art_dir and self.workspace.exists(art_dir) and art_dir not in whitelisted:
                whitelisted.append(art_dir)

        iso_role = f"{reviewer_role}_isolated"
        msg = json.dumps(args, ensure_ascii=False, sort_keys=True)
        if reviewer_role == "quality_review":
            msg = "Grade /input/blind.json against the frozen rubric without prior verdicts."
        req = self.state.dispatch(
            reviewer_role,
            iso_role,
            msg,
            call_key,
            tool_call={
                "tool": "request_isolated_review",
                "threadId": thread_id,
                "callId": call_id,
                "reply_id": reply_id,
            },
        )

        async with self.budgets.handoff_lock():
            inputs_snapshot = current_inputs(self.workspace, stage)
            blind_deny = (
                ("/agents/optimizer/records", "/agents/builder/records", "/agents/optimizer/tmp", "/agents/builder/tmp")
                if reviewer_role == "quality_review"
                else ()
            )
            sandbox = IsolatedSandbox(
                self.workspace,
                reviewer_role,
                req["id"],
                whitelisted,
                blind_deny_roots=blind_deny,
            )
            try:
                if reviewer_role == "quality_review":
                    from .quality_tools import blind_items
                    items = blind_items(read_jsonl(self.workspace.resolve("/experiments/current/pairs.jsonl")))
                    sandbox.workspace.write_json_system("/input/blind.json", items)
                self.state.begin(iso_role, req["id"])
                iso_thread = self.ensure_thread(iso_role, isolated=True)
                handler = self.handlers.get(iso_role)
                if handler is None:
                    raise RuntimeError(f"No handler registered for isolated role {iso_role!r}")

                ctx = TurnContext(
                    orchestrator=self,
                    role=iso_role,
                    isolated=True,
                    thread=iso_thread,
                    request_id=req["id"],
                    message=msg,
                    workspace=sandbox.scoped,
                    raw_workspace=sandbox.workspace,
                    review_root=sandbox.review_root,
                    review_stage=review_stage,
                )
                raw_reply = await handler(ctx)
                parsed = parse_reply(raw_reply) if isinstance(raw_reply, str) else raw_reply
                if set(parsed.keys()) != {"report"}:
                    raise CompletionContractError(
                        'Isolated reviewer must return only {"report": "<absolute_path>"}'
                    )
                iso_graph = load_report(
                    sandbox.workspace,
                    parsed["report"],
                    root=sandbox.review_root,
                    allowed=[sandbox.review_root, *sandbox.copied_paths],
                )
                if reviewer_role == "quality_review" and iso_graph.data["passed"]:
                    from .quality_tools import blind_audit_pairs
                    parity = blind_audit_pairs(
                        rubric=self.workspace.read_json("/agents/quality/work/rubric.json"),
                        pairs=read_jsonl(self.workspace.resolve("/experiments/current/pairs.jsonl")),
                        reported_outcomes=read_jsonl(self.workspace.resolve("/agents/quality/work/outcomes.jsonl")))
                    if not parity["passed"]:
                        raise CompletionContractError("Independent scoring diverges from recorded outcomes")
                sandbox.transfer_back(iso_graph.files)
                delivered = load_report(
                    self.workspace, iso_graph.path, root=f"/agents/{reviewer_role}/work"
                )
                if delivered.data != iso_graph.data:
                    raise RuntimeError("Transferred isolated review report mismatch")

                bucket = self.isolated_results.get(reviewer_role)
                if not bucket or bucket.get("inputs") != inputs_snapshot:
                    bucket = {"inputs": inputs_snapshot, "requests": []}
                    self.isolated_results[reviewer_role] = bucket
                bucket["requests"].append(
                    {
                        "request_id": req["id"],
                        "shared_report": shared_report_path,
                        "result": delivered.message,
                        "report_digest": digest(delivered.data),
                        "initialization_failed": False,
                    }
                )
                self.state.finish(req["id"], delivered.message)
                self.log("isolated_review_completed", reviewer=reviewer_role, passed=delivered.data["passed"])
                return self.state.return_tool(req["id"])
            except Exception as exc:
                self.state.fail(req["id"], exc)
                raise
            finally:
                sandbox.close()

    async def _tool_freeze_and_run_experiment(self, args: dict[str, Any]) -> dict[str, Any]:
        self.check_prerequisites("paired_experiment")
        gates = self.workspace.read_json("/input/gates.json")
        manifest = self.workspace.read_json("/input/dataset_manifest.json")
        meta = self.workspace.read_json("/input/meta.json")
        candidate = self.workspace.read_json("/agents/optimizer/work/candidate.json")
        build_manifest = self.workspace.read_json("/agents/builder/work/build_manifest.json")
        rubric = self.workspace.read_json("/agents/quality/work/rubric.json")

        cand_ref = args["candidate_ref"]
        build_id = args["build_id"]
        if candidate.get("candidate_ref") != cand_ref:
            raise ValueError(
                f"Candidate version mismatch: requested {cand_ref!r}, workspace has {candidate.get('candidate_ref')!r}"
            )
        if build_manifest.get("build_id") != build_id:
            raise ValueError(
                f"Build ID mismatch: requested {build_id!r}, workspace has {build_manifest.get('build_id')!r}"
            )

        # Verify packaged build bundle SHA-256 checksum if present!
        verified_runtime_doc: dict[str, Any] | None = None
        if build_manifest.get("policy_runtime_path") and build_manifest.get("bundle_sha256"):
            verified_runtime_doc = verify_build_artifact(self.workspace, build_manifest)

        budget_cfg = gates.get("budget") or {}
        if self.execution_mode != "raw_batch" and (budget_cfg.get("missing") or budget_cfg.get("experiment_budget") == 0):
            raise BudgetExhaustedError("experiment_spend", 0.0, 0.0)
        est_spend = 0 if self.execution_mode == "raw_batch" else float(manifest["task_count"])
        if (
            self.execution_mode == "responses_replay"
            and self.budgets.experiment_spend_used + est_spend > budget_cfg["experiment_budget"]
        ):
            raise BudgetExhaustedError("experiment_spend", self.budgets.experiment_spend_used + est_spend, budget_cfg["experiment_budget"])
        self.budgets.reserve_experiment_spend(est_spend)

        exp_num = max(len(self.prior_experiments), len(self.trials)) + 1
        exp_ref = f"experiment/{manifest['batch_version']}@{exp_num}"
        reuse_prior_ref = args.get("reuse_baseline_from")
        prior_exp = self.prior_experiments.get(reuse_prior_ref) if reuse_prior_ref else None

        exp_manifest: dict[str, Any] = {
            "experiment_ref": exp_ref,
            "dataset_ref": manifest["dataset_ref"],
            "scope_ref": f"tasks/batch@{manifest['batch_version']}",
            "baseline": {"policy_ref": gates["baseline_ref"], "build_id": "base-passthrough"},
            "candidate": {"policy_ref": cand_ref, "build_id": build_id},
            "rubric_ref": rubric["rubric_ref"],
            "gates_ref": gates["gates_ref"],
            "target_ref": gates["target_ref"],
            "start_state_ref": gates.get("start_state_ref") or "fixture/default@1",
            "budget_ref": f"budget@{manifest['batch_version']}",
            "pricing_ref": (meta.get("pricing") or {}).get("source_ref"),
            "implementation_signature": implementation_signature(),
            "execution_mode": self.execution_mode,
            "cache_control": {
                "isolation": "per_arm",
                "initial_state": "cold",
                "warmup_ref": "warmup/none@1",
                "order_ref": f"arrival@{manifest['batch_version']}",
            },
        }
        if prior_exp is not None:
            exp_manifest["reuse_from"] = {
                "baseline_experiment_ref": reuse_prior_ref,
                "eligible_arms": ["baseline"],
            }

        input_path = "/input/projected_tasks.jsonl" if self.execution_mode == "raw_batch" else "/input/raw_traces.jsonl"
        raw_traces = read_jsonl(self.workspace.resolve(input_path))
        if self.execution_mode == "raw_batch":
            exp_manifest["optimization_mode"] = self.optimization_mode
            exp_manifest["start_state_ref"] = None
            if self.environment:
                contract = self.environment.contract(meta, gates)
                if rubric.get("environment") != contract:
                    raise ValueError("Environment changed after rubric freeze")
                exp_manifest.update(environment=contract, start_state_ref=contract["snapshot_ref"],
                                    rubric_digest=rubric["rubric_digest"])
            exp_manifest["baseline"]["policy_ref"] = self.workspace.read_json(
                "/agents/optimizer/work/replay_comparison.json")["reference"]["reference"]
        if self.decision_gateway is not None or self.execution_mode == "raw_batch":
            exp_manifest.pop("reuse_from", None)
            exp_manifest["cache_control"] = {"isolation":"local_per_arm", "upstream":"unverified"}
            if self.environment:
                exp_manifest["cache_control"]["isolation"]="reset_per_task_arm"
        base_cfg = self.build_registry.get(
            "base-passthrough",
            BuildRuntimeConfig(
                build_id="base-passthrough",
                ordered_actions=meta["baseline_actions"], capabilities=common_capabilities(meta),
            ),
        )
        capabilities = common_capabilities(meta)
        if build_id in self.build_registry:
            cand_cfg = copy.deepcopy(self.build_registry[build_id])
            if verified_runtime_doc is not None:
                for key in ("ordered_actions", "trigger", "capabilities", "implementation_bug"):
                    if (getattr(cand_cfg, key) or {}) != (verified_runtime_doc.get(key) or {}):
                        raise ValueError(f"Build registry mismatch with verified package: {key}")
        elif verified_runtime_doc is not None:
            cand_cfg = BuildRuntimeConfig(
                build_id=build_id,
                ordered_actions=verified_runtime_doc["ordered_actions"],
                trigger=verified_runtime_doc.get("trigger"),
                capabilities=verified_runtime_doc.get("capabilities") or capabilities or None,
                implementation_bug=verified_runtime_doc.get("implementation_bug"),
                extra_proxy_latency_ms=12.0 + float(verified_runtime_doc.get("extra_latency_ms", 0.0)),
            )
        else:
            cand_cfg = BuildRuntimeConfig(
                build_id=build_id,
                ordered_actions=candidate["ordered_actions"],
                trigger=candidate.get("trigger"),
                capabilities=capabilities or None,
            )

        exec_run_id = "exec-" + uuid.uuid4().hex[:10]
        started_ns = time.time_ns()
        run_inputs = {
            "sample_id": f"batch-{manifest['batch_version']}",
            "started_ns": started_ns,
            "item_ids": ["paired_experiment"],
            "item_signatures": {"paired_experiment": digest(exp_manifest)},
            "runtime": {
                "implementation": implementation_signature(),
                "build_id": build_id,
                "experiment_ref": exp_ref,
                "target_ref": gates["target_ref"],
                "independent": True,
            },
        }
        self.runtime_executions[exec_run_id] = (
            run_inputs,
            unfinished_execution(exec_run_id, run_inputs, started_ns),
        )

        if self.execution_mode == "raw_batch":
            from .batch_flow import pair_batch, COMPARISON
            run_out = pair_batch(raw_traces, exp_manifest, candidate, verified_runtime_doc,
                                 self.workspace.read_json(COMPARISON))
            if self.trial_runner is not None:
                from .optimization import measure
                exp_manifest = await measure(self, raw_traces, run_out, verified_runtime_doc, exp_manifest)
        elif self.execution_mode == "responses_replay":
            from .responses_experiment import execute_responses_experiment

            run_out = await execute_responses_experiment(
                gateway=self.decision_gateway,
                experiment_manifest=exp_manifest,
                raw_traces=raw_traces,
                baseline_build=base_cfg,
                candidate_build=cand_cfg,
            )
        elif self.execution_mode == "live_http":
            run_out = await execute_paired_experiment_live(
                experiment_manifest=exp_manifest,
                raw_traces=raw_traces,
                baseline_build=base_cfg,
                candidate_build=cand_cfg,
                prior_baseline_pairs=prior_exp.get("baseline_pairs") if prior_exp else None,
                prior_baseline_events=prior_exp.get("baseline_events") if prior_exp else None,
                prior_baseline_latencies=prior_exp.get("baseline_latencies") if prior_exp else None,
                prior_manifest=prior_exp.get("manifest") if prior_exp else None,
            )
        else:
            run_out = execute_paired_experiment(
                experiment_manifest=exp_manifest,
                raw_traces=raw_traces,
                baseline_build=base_cfg,
                candidate_build=cand_cfg,
                prior_baseline_pairs=prior_exp.get("baseline_pairs") if prior_exp else None,
                prior_baseline_events=prior_exp.get("baseline_events") if prior_exp else None,
                prior_baseline_latencies=prior_exp.get("baseline_latencies") if prior_exp else None,
                prior_manifest=prior_exp.get("manifest") if prior_exp else None,
            )

        self.workspace.write_json_system("/experiments/current/experiment_manifest.json", exp_manifest)
        write_jsonl(self.workspace.resolve("/experiments/current/pairs.jsonl"), run_out["pairs"])
        write_jsonl(
            self.workspace.resolve("/experiments/current/billing_events.jsonl"),
            run_out["billing_events"],
        )
        self.workspace.write_json_system("/experiments/current/latency.json", run_out["latency"])

        self.approvals["paired_experiment"] = {
            "inputs": current_inputs(self.workspace, "paired_experiment"),
            "experiment_ref": exp_ref,
            "execution_id": exec_run_id,
            "implementation_signature": implementation_signature(),
            "at": time.time(),
        }
        self.runtime_executions[exec_run_id] = (
            run_inputs,
            {
                "execution_id": exec_run_id,
                "sample_id": run_inputs["sample_id"],
                "status": "completed",
                "finished_ns": run_out["finished_ns"],
                "result_sources": {"paired_experiment": exec_run_id},
                "results": {
                    "paired_experiment": {
                        "item_id": "paired_experiment",
                        "status": "completed",
                        "passed": True,
                    }
                },
            },
        )
        self.prior_experiments[exp_ref] = {
            "manifest": exp_manifest,
            "baseline_pairs": [p for p in run_out["pairs"] if p["arm"] == "baseline"],
            "baseline_events": [e for e in run_out["billing_events"] if e["arm"] == "baseline"],
            "baseline_latencies": [p["latency_ms"] for p in run_out["pairs"] if p["arm"] == "baseline"],
        }
        self.log(
            "experiment_completed",
            experiment_ref=exp_ref,
            build_id=build_id,
            execution_mode=self.execution_mode,
            baseline_reused=run_out["baseline_reused"],
        )
        return {
            "experiment_ref": exp_ref,
            "execution_id": exec_run_id,
            "execution_mode": self.execution_mode,
            "baseline_reused": run_out["baseline_reused"],
            "latency": run_out["latency"],
            "pair_count": len(run_out["pairs"]),
            "billing_event_count": len(run_out["billing_events"]),
        }

    def run_cost_accounting(self) -> dict[str, Any]:
        """Run deterministic Cost Accountant (Tool C) after Quality S2 outputs outcomes.jsonl."""
        self.check_prerequisites("cost_eval")
        exp_manifest = self.workspace.read_json("/experiments/current/experiment_manifest.json")
        meta = self.workspace.read_json("/input/meta.json")
        events = read_jsonl(self.workspace.resolve("/experiments/current/billing_events.jsonl"))
        outcomes = read_jsonl(self.workspace.resolve("/agents/quality/work/outcomes.jsonl"))

        if self.execution_mode == "raw_batch":
            from .batch_flow import cost_report as projected_cost, COMPARISON
            cost_report = projected_cost(events, outcomes, exp_manifest, self.workspace.read_json(COMPARISON))
            if self.environment:
                from .optimization import measured_cost
                quality = self.workspace.read_json("/agents/quality/work/quality_report.json")
                if quality["trial"] != self.latest_trial:
                    raise ValueError("Quality and cost refer to different task runs")
                cost_report = measured_cost(cost_report, self.latest_trial, exp_manifest["environment"]["prices"])
        else:
            if self.decision_gateway is not None:
                from .responses_experiment import validate_receipts
                validate_receipts(events, outcomes, read_jsonl(self.workspace.resolve("/experiments/current/pairs.jsonl")))
            cost_report = account_experiment_costs(
                experiment_ref=exp_manifest["experiment_ref"], billing_events=events,
                outcomes=outcomes, pricing=meta.get("pricing"))
        self.workspace.write_json_system("/experiments/current/cost_report.json", cost_report)
        self.approvals["cost_eval"] = {
            "inputs": current_inputs(self.workspace, "cost_eval"),
            "experiment_ref": exp_manifest["experiment_ref"],
            "implementation_signature": implementation_signature(),
            "at": time.time(),
        }
        self.log("cost_accounting_completed", experiment_ref=exp_manifest["experiment_ref"], delta_J=cost_report["delta_J"])
        return cost_report

    async def _tool_triage_probe(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_traces = read_jsonl(self.workspace.resolve("/input/raw_traces.jsonl"))
        candidate = self.workspace.read_json("/agents/optimizer/work/candidate.json")
        pairs = read_jsonl(self.workspace.resolve("/experiments/current/pairs.jsonl"))
        latency = self.workspace.read_json("/experiments/current/latency.json")
        cost_rep = (
            self.workspace.read_json("/experiments/current/cost_report.json")
            if self.workspace.is_file("/experiments/current/cost_report.json")
            else {}
        )
        meta = self.workspace.read_json("/input/meta.json")
        caps = common_capabilities(meta)
        probe = run_triage_probe(
            raw_traces=raw_traces,
            candidate_spec=candidate,
            candidate_pairs=pairs,
            latency_report=latency,
            cost_report=cost_rep,
            target_task_ids=args["task_ids"],
            available_capabilities=caps or None,
        )
        probe_path = f"/agents/decision_hub/records/triage-{uuid.uuid4().hex[:8]}.json"
        self.workspace.write_json_system(probe_path, probe)
        self.log("triage_probe_completed", suspected_owner=probe["suspected_owner"], root_cause=probe["root_cause_class"])
        return {**probe, "probe_path": probe_path}

    async def _tool_finalize_release(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.execution_mode == "raw_batch":
            raise CompletionContractError("Raw projections cannot authorize a release")
        """7-Point Hard Program Release Gate."""
        if self.service_errors:
            raise ValueError(f"Unresolved service recovery errors block release: {list(self.service_errors.keys())}")
        if self.state.pending_children(HUB):
            raise ValueError("Cannot finalize release while child requests are still active")

        exp_ref = args["experiment_ref"]
        build_id = args["build_id"]
        dec_review_path = args["decision_review_report"]

        required_stages = (
            "import",
            "trace_analyst",
            "optimizer",
            "builder_test",
            "quality_rubric",
            "paired_experiment",
            "quality_eval",
            "cost_eval",
            "builder_release",
        )
        for st in required_stages:
            self.require_artifacts(st)
            if st != "import" and not self.approved(st):
                raise ValueError(f"Release gate blocked: stage {st!r} approval is missing or invalidated by newer inputs")

        gates_cfg = self.workspace.read_json("/input/gates.json")
        gates = gates_cfg["gates"]
        exp_manifest = self.workspace.read_json("/experiments/current/experiment_manifest.json")
        qual_report = self.workspace.read_json("/agents/quality/work/quality_report.json")
        cost_report = self.workspace.read_json("/experiments/current/cost_report.json")
        lat_report = self.workspace.read_json("/experiments/current/latency.json")
        compat_report = self.workspace.read_json("/agents/builder/work/compatibility_report.json")
        build_manifest = self.workspace.read_json("/agents/builder/work/build_manifest.json")
        release_cfg = self.workspace.read_json("/agents/builder/work/release_config.json")
        rollback_cfg = self.workspace.read_json("/agents/builder/work/rollback_config.json")
        guardrails_cfg = self.workspace.read_json("/agents/builder/work/guardrails.json")

        for label, actual in (
            ("experiment_manifest", exp_manifest.get("experiment_ref")),
            ("quality_report", qual_report.get("experiment_ref")),
            ("cost_report", cost_report.get("experiment_ref")),
            ("latency_report", lat_report.get("experiment_ref")),
        ):
            if actual != exp_ref:
                raise ValueError(f"Version mismatch in {label}: got {actual!r}, expected {exp_ref!r}")

        for label, actual in (
            ("experiment_manifest.candidate", (exp_manifest.get("candidate") or {}).get("build_id")),
            ("quality_report", qual_report.get("build_id")),
            ("build_manifest", build_manifest.get("build_id")),
            ("compatibility_report", compat_report.get("build_id")),
            ("release_config", release_cfg.get("build_id")),
        ):
            if actual != build_id:
                raise ValueError(f"build_id mismatch in {label}: got {actual!r}, expected {build_id!r}")

        required_level = "measured_final_turn" if self.decision_gateway is not None else "simulated"
        if qual_report.get("evidence_level") != required_level or qual_report.get("quality_verdict") != "pass":
            raise ValueError(
                f"Quality gate not met: verdict={qual_report.get('quality_verdict')!r}, "
                f"evidence_level={qual_report.get('evidence_level')!r}"
            )
        if not compat_report.get("passed"):
            raise ValueError("Compatibility gate not met: SDK black-box report did not pass")
        if cost_report.get("delta_J") is None or cost_report["delta_J"] <= 0:
            raise ValueError(f"Cost gate not met: delta_J={cost_report.get('delta_J')!r}")
        if (cost_report.get("savings_ratio") or 0.0) < gates["min_net_savings_ratio"]:
            raise ValueError(
                f"Cost savings ratio {cost_report.get('savings_ratio')} < {gates['min_net_savings_ratio']}"
            )
        if lat_report.get("p95_e2e_ratio") is None or lat_report["p95_e2e_ratio"] > gates["max_p95_latency_ratio"]:
            raise ValueError(
                f"Latency gate not met: p95_e2e_ratio={lat_report.get('p95_e2e_ratio')} > {gates['max_p95_latency_ratio']}"
            )

        exp_exec_id = self.approvals["paired_experiment"]["execution_id"]
        check_runtime_coverage(
            required_checks={"paired_experiment"},
            item_signatures={"paired_experiment": digest(exp_manifest)},
            context={
                "implementation": implementation_signature(),
                "build_id": build_id,
                "experiment_ref": exp_ref,
                "target_ref": exp_manifest["target_ref"],
            },
            all_records=self.runtime_executions,
            referenced_ids={exp_exec_id},
        )

        if not self.approved("decision_hub"):
            raise ValueError(
                "Release gate blocked: Decision Reviewer must independently approve the current release manifest (anti-self-approval)"
            )
        dec_graph = load_report(self.workspace, dec_review_path, root="/agents/decision_review/work")
        if not dec_graph.data["passed"] or dec_graph.data.get("experiment_ref") != exp_ref:
            raise ValueError(
                f"Decision Reviewer receipt invalid or points to wrong experiment_ref: "
                f"{dec_graph.data.get('experiment_ref')!r} != {exp_ref!r}"
            )
        if dec_graph.data.get("subject_ref") != build_id:
            raise ValueError(
                f"Decision Reviewer receipt points to wrong build_id: "
                f"{dec_graph.data.get('subject_ref')!r} != {build_id!r}"
            )

        verified_runtime: dict[str, Any] | None = None
        if build_manifest.get("policy_runtime_path") and build_manifest.get("bundle_sha256"):
            verified_runtime = verify_build_artifact(self.workspace, build_manifest)

        release_id = f"rel-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        bundle_payload: dict[str, Any] = {
            "release_id": release_id,
            "experiment_ref": exp_ref,
            "build_id": build_id,
            "policy_ref": exp_manifest["candidate"]["policy_ref"],
            "rollback_ref": rollback_cfg,
            "rollout_stages": release_cfg.get("rollout_stages", ["shadow", "canary_5pct", "full"]),
            "guardrails": guardrails_cfg,
            "decision_review_report": dec_graph.path,
            "approvals": copy.deepcopy(self.approvals),
        }
        if build_manifest.get("policy_runtime_path"):
            bundle_payload["policy_runtime_path"] = build_manifest["policy_runtime_path"]
            bundle_payload["bundle_sha256"] = build_manifest.get("bundle_sha256")
        if verified_runtime is not None:
            bundle_payload["policy_runtime"] = verified_runtime
            bundle_payload["deployable"] = False
            bundle_payload["evidence_level"] = required_level
            bundle_payload["confirmed_upstream_savings"] = None

        if self.decision_gateway is not None:
            # Validate all receipts but never produce an online artifact from a synthetic replay.
            preview = "/experiments/current/debug_decision.json"
            self.workspace.write_json_system(
                preview,
                {
                    "build_id": build_id,
                    "experiment_ref": exp_ref,
                    "deployable": False,
                    "reason": "Synthetic final-turn replay with scenario weights only",
                    "decision_review_report": dec_graph.path,
                    "checks": sorted(self.approvals),
                },
            )
            self.finalized = True
            self.log("debug_checks_completed", build_id=build_id, experiment_ref=exp_ref)
            return {"status":"completed", "release_id":None, "bundle_path":preview}
        bundle = validate_release_bundle(bundle_payload)
        bundle_vpath = f"/releases/{release_id}/release_bundle.json"
        self.workspace.write_json_system(bundle_vpath, bundle)
        self.finalized = True
        self.release_bundle = bundle
        self.log("release_finalized", release_id=release_id, build_id=build_id, experiment_ref=exp_ref)
        return {"status": "completed", "release_id": release_id, "bundle_path": bundle_vpath, "release_bundle": bundle}

    # ------------------------------------------------------------------
    # Completion Validation & Turn Execution (Class 1/2/3/4 error handling)
    # ------------------------------------------------------------------
    def _validate_completion(self, role: str, result: dict[str, Any], request_id: str) -> dict[str, Any]:
        if self.state.pending_children(role):
            raise CompletionContractError("Cannot finish while dispatched child work remains active")

        if role in OWNERS:
            if set(result.keys()) != {"report"}:
                raise CompletionContractError('Reviewer must return only {"report": "<absolute_path>"}')
            owner = OWNERS[role]
            review_stage = self.active_review_stage.get(role, "default")
            stage = self._stage_for_owner_and_review_stage(owner, review_stage)

            expected_path = TWO_STAGE_REPORTS.get((owner, review_stage))
            if expected_path and result["report"] != expected_path:
                raise CompletionContractError(
                    f"Stage {review_stage!r} for {role} requires writing report to {expected_path}"
                )

            graph = load_report(self.workspace, result["report"], root=f"/agents/{role}/work")
            summary = graph.message

            cur = current_inputs(self.workspace, stage)
            if cur != self.review_inputs.get(role):
                raise ReviewInputsChanged(stage, self.review_inputs.get(role, {}), cur)

            if not summary["passed"]:
                if stage == "quality_rubric":
                    self.primary_approvals.pop("quality", None)
                elif stage == "builder_test":
                    self.primary_approvals.pop("builder", None)
                self.approvals.pop(stage, None)
                return summary

            needs_isolated = (
                (role == "builder_review" and review_stage == "test_build")
                or (role == "quality_review" and review_stage == "paired_eval")
                or (role == "optimizer_review")
            )
            if needs_isolated:
                ind = self.isolated_results.get(role)
                if not ind or ind.get("inputs") != cur:
                    raise CompletionContractError(
                        f"{role} ({review_stage}) must complete an independent clean-sandbox review on the current delivery"
                    )
                check_independent_reports(role, graph, ind["requests"])

            approval = {
                "inputs": cur,
                "report": graph.path,
                "review_stage": review_stage,
                "implementation_signature": implementation_signature(),
                "at": time.time(),
            }
            if stage == "quality_rubric":
                ref_paths = (set(graph.reports) - {graph.path}) | {
                    p for p in graph.evidence if not is_agent_record(p)
                }
                approval["references"] = reference_fingerprints(self.workspace, ref_paths)
                self.primary_approvals["quality"] = approval
                self.approvals.pop("quality_eval", None)
            elif stage == "builder_test":
                self.primary_approvals["builder"] = approval
                self.approvals["builder_test"] = approval
            else:
                self.approvals[stage] = approval
            return summary

        validate_envelope(result)
        status = result["status"]
        disp = result.get("disposition")

        if disp == "no_seed":
            if role != "trace_analyst" or status != "unfinished":
                raise CompletionContractError("Only trace_analyst can return disposition='no_seed' with status='unfinished'")
            if not self.approved("trace_analyst"):
                raise CompletionContractError("no_seed must be verified by trace_review before returning")

        if status == "completed":
            if role == HUB:
                if self.execution_mode == "raw_batch":
                    path = "/agents/decision_hub/work/recommendation.json"
                    if (not self.approved(HUB) or not self.workspace.is_file(path)
                            or self.workspace.read_json(path) != result.get("payload")
                            or result["payload"].get("deployable") is not False):
                        raise CompletionContractError("Missing reviewed non-deployable recommendation")
                elif not self.finalized:
                    raise CompletionContractError(
                        "Decision Hub must call workflow.finalize_release before returning status='completed'"
                    )
            else:
                stage_hint = (result.get("payload") or {}).get("stage")
                stage = self._stage_for_owner_and_review_stage(role, stage_hint)
                self.require_artifacts(stage)
                if not self.approved(stage):
                    raise CompletionContractError(
                        f"Role {role!r} ({stage}) must pass its paired Reviewer on current inputs before returning completed"
                    )
        return result

    async def _execute_request(
        self,
        req: dict[str, Any],
        *,
        override_message: str | None = None,
        delivered_mail: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        role = req["receiver"]
        request_id = req["id"]

        if role in OWNERS:
            owner = OWNERS[role]
            review_stage = self.active_review_stage.get(role, "default")
            stage = self._stage_for_owner_and_review_stage(owner, review_stage)
            dep_producers = [d for d in [owner, *DEPENDENCIES.get(stage, [])] if d in PRODUCERS]
            writers = self.state.input_writers(req, dep_producers)
            if writers:
                self.review_deferred_log.append(
                    {"request_id": request_id, "reviewer": role, "input_writers": writers}
                )
                self.log("review_deferred", reviewer=role, request_id=request_id, input_writers=writers)
                raise RuntimeError(f"Review deferred while upstream producers are still writing: {writers}")
            self.review_inputs[role] = current_inputs(self.workspace, stage)

        thread = self.ensure_thread(role)
        turn_id = f"turn-{uuid.uuid4().hex[:10]}"
        self.state.begin(role, request_id, turn_id=turn_id)
        if delivered_mail:
            self.state.mail_started([m["id"] for m in delivered_mail], turn_id, agent=role)

        recovery = self.state.recovery(request_id)
        base_msg = override_message if override_message is not None else req["message"]
        msg = continuation_note(recovery) + base_msg if recovery else base_msg

        handler = self.handlers.get(role)
        if handler is None:
            raise RuntimeError(f"No handler registered for role {role!r}")

        policy = role_filesystem(role)
        scoped_ws = self.workspace.scoped(policy)

        corrections = 0
        compacted = False

        while True:
            self.budgets.check_time_budget()
            self.state.attempt_turn(thread.thread_id)
            ctx = TurnContext(
                orchestrator=self,
                role=role,
                isolated=False,
                thread=thread,
                request_id=request_id,
                message=msg,
                workspace=scoped_ws,
                raw_workspace=self.workspace,
                review_stage=self.active_review_stage.get(role),
            )
            try:
                async def _invoke() -> str | dict[str, Any]:
                    return await handler(ctx)

                # A Responses handler may already have dispatched children or run a paid experiment.
                # Its gateway retries the failing HTTP request. Never retry the entire turn.
                if self.decision_gateway is not None:
                    raw_reply = await _invoke()
                else:
                    raw_reply, _attempts = await self.retry_policy.execute(_invoke)
            except ContextTooLargeError:
                if not compacted and not self.state.pending_children(role):
                    compacted = True
                    cinfo = thread.compact()
                    self.log("context_compaction_completed", role=role, request_id=request_id, **cinfo)
                    msg = "[Context Compacted] Continue your current request from existing files."
                    continue
                exc = NativeTurnInterrupted({"status": "failed", "http_status": 413, "compacted": compacted})
                self.state.interrupt(request_id, exc)
                self.save_checkpoint(f"{role}-413-interrupted")
                raise exc
            except ServiceScriptFailed as exc:
                for fail in exc.failures:
                    key = uuid.uuid4().hex[:8]
                    vpath = f"/runtime/service-recovery/{key}.json"
                    self.workspace.write_json_system(vpath, fail)
                    self.service_errors[fail.get("service", key)] = {**fail, "record": vpath}
                self.log("service_script_failed", role=role, failures=exc.failures)
                self.state.fail(request_id, exc)
                raise
            except Exception as exc:
                if execution_interrupted(exc):
                    self.state.interrupt(request_id, exc)
                    self.save_checkpoint(f"{role}-interrupted")
                    raise
                if req["sender"] != "runtime" and req["id"] in self.peer_results:
                    # Non-root peer error: fail cleanly so parent can handle or surface it
                    self.state.fail(request_id, exc)
                    raise
                self.state.fail(request_id, exc)
                raise

            hook = self.hooks.get(f"after_handler:{role}")
            if hook is not None:
                hook(self, role, request_id)

            try:
                parsed = parse_reply(raw_reply) if isinstance(raw_reply, str) else raw_reply
                validated = self._validate_completion(role, parsed, request_id)
            except ReviewInputsChanged as exc:
                self.approvals.pop(exc.owner, None)
                diag_path = f"/agents/{role}/work/invalidated/{request_id}.json"
                diag = {
                    "report_schema": "review.v2",
                    "owner_role": OWNERS.get(role, role),
                    "review_stage": self.active_review_stage.get(role, "default"),
                    "review_tier": "shared",
                    "subject_ref": exc.owner,
                    "status": "unfinished",
                    "passed": False,
                    "review_status": "review_inputs_changed",
                    "checked_scope": "fingerprint_integrity_check",
                    "summary": str(exc),
                    "issues": [{"location": exc.owner, "issue": str(exc), "impact": "Approval invalidated"}],
                    "evidence": [],
                    "reviewed_inputs": exc.reviewed,
                    "current_inputs": exc.current,
                }
                self.workspace.write_json_system(diag_path, diag)
                validated = {
                    "report": diag_path,
                    "status": "unfinished",
                    "passed": False,
                    "review_status": "review_inputs_changed",
                }
                self.log("review_invalidated", reviewer=role, owner=exc.owner, report=diag_path)
            except (CompletionContractError, ValueError, KeyError) as exc:
                corrections += 1
                self.log("completion_rejected", role=role, attempt=corrections, error=str(exc))
                if corrections > self.limits.max_contract_corrections:
                    err = CompletionContractError(
                        f"Repeated completion-contract failure ({corrections} attempts): {exc}"
                    )
                    self.state.fail(request_id, err)
                    raise err from exc
                msg = (
                    f"[Contract Correction {corrections}/{self.limits.max_contract_corrections}] "
                    f"{exc}. Fix only the missing fields/report without redoing completed production."
                )
                continue

            if role in OWNERS and validated.get("review_status") == "return_for_revision":
                owner = OWNERS[role]
                stage_key = f"internal:{owner}:{self.active_review_stage.get(role, 'default')}"
                cnt = self.state.increment_rework(stage_key, "internal_review", note={"report": validated["report"]})
                if cnt >= self.limits.max_internal_review_rounds:
                    validated = {
                        **validated,
                        "internal_review_cap_reached": True,
                        "internal_review_rounds": cnt,
                    }

            outcome = None
            if request_id == self.root_request:
                outcome = self._derive_terminal_outcome(role, validated)
            self.state.finish(
                request_id,
                validated,
                outcome=outcome if outcome in BUSINESS_TERMINAL_OUTCOMES else None,
            )
            self.save_checkpoint(f"handoff-{role}")
            return validated

    def _derive_terminal_outcome(self, role: str, result: dict[str, Any]) -> str | None:
        if role == "trace_analyst" and result.get("status") == "completed":
            return None
        if role == HUB and self.execution_mode == "raw_batch" and result.get("status") == "completed":
            return "batch_reviewed"
        if role == HUB and self.finalized and result.get("status") == "completed":
            if self.decision_gateway is not None:
                return "debug_verified"
            return TerminalOutcome.ADOPTED.value
        disp = result.get("disposition")
        if disp == "no_seed":
            return TerminalOutcome.KEEP_BASELINE_NO_OPPORTUNITY.value
        if disp in BUSINESS_TERMINAL_OUTCOMES:
            return disp
        return TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value

    # ------------------------------------------------------------------
    # True Event-Driven Async Scheduler Loop (`work()`)
    # ------------------------------------------------------------------
    async def _work(self) -> dict[str, Any]:
        self._scheduler_running = True
        try:
            while self.state.is_active():
                self.wakeup.clear()

                # 1. Harvest finished background jobs
                for name, job in list(self.jobs.items()):
                    if not job.done():
                        continue
                    del self.jobs[name]
                    try:
                        await job
                    except Exception as exc:
                        # Check if this was a child peer failure whose caller is waiting in `peer_results`
                        row = self.state.db.execute(
                            "SELECT * FROM requests WHERE receiver=? ORDER BY updated DESC LIMIT 1",
                            (name,),
                        ).fetchone()
                        if (
                            row is not None
                            and row["sender"] != "runtime"
                            and row["id"] in self.peer_results
                            and not execution_interrupted(exc)
                            and not isinstance(exc, (BudgetExhaustedError, TimeoutError, CircuitBreakerTripped, DecisionBlocked))
                        ):
                            # Peer failure already recorded via state.fail(); let parent receive the error cleanly!
                            self.log("peer_failed", agent=name, request_id=row["id"], error=str(exc))
                        else:
                            raise

                # 2. Release waiting parent futures ONLY after child completed/failed & checkpoint saved!
                for req_id, fut in list(self.peer_results.items()):
                    if fut.done():
                        continue
                    row = self.state.db.execute(
                        "SELECT status FROM requests WHERE id=?", (req_id,)
                    ).fetchone()
                    if row and row["status"] in ("completed", "failed"):
                        fut.set_result(None)

                # 3. Launch queued requests (with TRUE non-crashing `review_deferred` waiting!)
                for req in self.state.queued():
                    name = req["receiver"]
                    if name in self.jobs:
                        continue
                    if name in OWNERS:
                        owner = OWNERS[name]
                        review_stage = self.active_review_stage.get(name, "default")
                        stage = self._stage_for_owner_and_review_stage(owner, review_stage)
                        dep_producers = [d for d in [owner, *DEPENDENCIES.get(stage, [])] if d in PRODUCERS]
                        writers = self.state.input_writers(req, dep_producers)
                        if writers:
                            if self.review_waiting.get(req["id"]) != writers:
                                self.review_deferred_log.append(
                                    {"request_id": req["id"], "reviewer": name, "input_writers": writers}
                                )
                                self.log("review_deferred", reviewer=name, request_id=req["id"], input_writers=writers)
                                self.review_waiting[req["id"]] = writers
                            continue
                        self.review_waiting.pop(req["id"], None)

                    job = asyncio.create_task(self._execute_request(req))
                    job.add_done_callback(lambda _: self.wakeup.set())
                    self.jobs[name] = job

                # 4. Resume waiting agents that have `ready_mail` (e.g. after checkpoint restore!)
                waiting_agents = self.state.db.execute(
                    "SELECT * FROM agents WHERE status='waiting'"
                ).fetchall()
                for row in waiting_agents:
                    name = row["name"]
                    if name in self.jobs:
                        continue
                    mail = self.state.ready_mail(name)
                    if mail:
                        active_req = dict(
                            self.state.db.execute(
                                "SELECT * FROM requests WHERE id=?", (row["active_request"],)
                            ).fetchone()
                        )
                        mail_text = (
                            "Completed peer results are ready. Inspect current workspace files and continue:\n"
                            + json.dumps(
                                [{"request_id": m["request_id"], "result": json.loads(m["body"])} for m in mail],
                                ensure_ascii=False,
                            )
                        )
                        job = asyncio.create_task(
                            self._execute_request(active_req, override_message=mail_text, delivered_mail=mail)
                        )
                        job.add_done_callback(lambda _: self.wakeup.set())
                        self.jobs[name] = job

                # 5. Check root request completion & Trace Analyst -> Decision Hub handoff!
                if self.root_request is not None:
                    root = dict(
                        self.state.db.execute(
                            "SELECT * FROM requests WHERE id=?", (self.root_request,)
                        ).fetchone()
                    )
                    if root["status"] == "completed":
                        result = json.loads(root["result"])
                        if root["receiver"] == "trace_analyst" and result.get("status") == "completed":
                            hub_req = self.state.dispatch(
                                "runtime",
                                HUB,
                                json.dumps({"phase": "orchestrate", "trace_result": result}, ensure_ascii=False),
                                "initial-hub",
                            )
                            self.root_request = hub_req["id"]
                            self.wakeup.set()
                            continue
                        outcome = self._derive_terminal_outcome(root["receiver"], result)
                        self.state.save_decision(outcome, result)
                        return {
                            "outcome": outcome,
                            "result": result,
                            "release_bundle": self.release_bundle,
                            "budgets": self.budgets.snapshot(),
                        }

                # Wait reactively for next job completion or dispatch signal
                if not self.jobs and not self.state.queued():
                    dec = self.state.decision()
                    if dec:
                        return {
                            "outcome": dec["outcome"],
                            "result": dec["result"],
                            "release_bundle": self.release_bundle,
                            "budgets": self.budgets.snapshot(),
                        }
                    raise RuntimeError("Scheduler idle with no running jobs, no queued work, and no terminal decision")

                try:
                    await asyncio.wait_for(self.wakeup.wait(), timeout=SCHEDULER_RECHECK_SECONDS)
                except asyncio.TimeoutError:
                    pass

            raise RuntimeError(self.state.stop_reason())
        finally:
            self._scheduler_running = False
            # Cancel any dangling background tasks cleanly
            for job in list(self.jobs.values()):
                if not job.done():
                    job.cancel()
            if self.jobs:
                await asyncio.gather(*self.jobs.values(), return_exceptions=True)
                self.jobs.clear()
            for fut in list(self.peer_results.values()):
                if not fut.done():
                    fut.cancel()
            self.peer_results.clear()

    # ------------------------------------------------------------------
    # Top-Level Workflow Runner & Checkpoint Resume
    # ------------------------------------------------------------------
    async def run(self, initial_message: str | None = None) -> dict[str, Any]:
        """Run or resume the complete workflow via the event-driven Star-Hub scheduler."""
        try:
            if self.root_request is None:
                self.require_artifacts("import")
                req = self.state.dispatch(
                    "runtime",
                    "trace_analyst",
                    initial_message or json.dumps({"phase": "initial_scan"}, ensure_ascii=False),
                    "initial-trace",
                )
                self.root_request = req["id"]
            else:
                dec = self.state.decision()
                if dec:
                    return {
                        "outcome": dec["outcome"],
                        "result": dec["result"],
                        "release_bundle": self.release_bundle,
                        "budgets": self.budgets.snapshot(),
                    }

            return await self._work()

        except DecisionBlocked as exc:
            reason = {"status": "unfinished", "reason": str(exc)}
            self.state.save_decision("review_blocked", reason)
            return {"outcome": "review_blocked", "result": reason, "budgets": self.budgets.snapshot()}
        except BudgetExhaustedError as exc:
            self.state.stop(str(exc))
            return {
                "outcome": TerminalOutcome.BUDGET_EXHAUSTED.value,
                "error": str(exc),
                "budgets": self.budgets.snapshot(),
            }
        except TimeoutError as exc:
            self.state.stop(str(exc))
            return {
                "outcome": TerminalOutcome.TIME_BUDGET_EXHAUSTED.value,
                "error": str(exc),
                "budgets": self.budgets.snapshot(),
            }
        except CircuitBreakerTripped as exc:
            res = {
                "status": "unfinished",
                "disposition": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                "reason": str(exc),
            }
            self.state.save_decision(TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value, res)
            return {
                "outcome": TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value,
                "result": res,
                "budgets": self.budgets.snapshot(),
            }
        except Exception as exc:
            if execution_interrupted(exc):
                return {
                    "outcome": TerminalOutcome.INTERRUPTED.value,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "checkpoint": self.checkpoints.last_successful if self.checkpoints else None,
                    "budgets": self.budgets.snapshot(),
                }
            self.state.stop(str(exc))
            return {
                "outcome": TerminalOutcome.INFRASTRUCTURE_ERROR.value,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "budgets": self.budgets.snapshot(),
            }
        finally:
            summary_doc = {
                "event_count": len(self.events_log),
                "budgets": self.budgets.snapshot(),
                "finalized": self.finalized,
                "execution_mode": self.execution_mode,
                "review_deferred_count": len(self.review_deferred_log),
                "rework_events": len(self.rework_history),
                "release_id": (self.release_bundle or {}).get("release_id"),
            }
            atomic_json(self.run_dir / "events_summary.json", summary_doc)
            atomic_json(self.run_dir / "summary.json", summary_doc)
