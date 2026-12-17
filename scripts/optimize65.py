"""Optimize one public batch per workspace, with optional matching train task host."""

import sys, os, asyncio, time, zipfile, traceback
import httpx
from contextlib import asynccontextmanager
from agent_cost_layer.http_proxy import HTTP_HANDLERS
from agent_cost_layer.proxy_trial import proxy_process
from agent_cost_layer.turn_replay import TurnReplay
from pathlib import Path
from agent_cost_layer.model_gateway import ModelEndpointConfig, ModelGatewayClient, DECISION_MODEL
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.projections import project, import_features
from agent_cost_layer.public_traces import load_question
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.util import atomic_json, digest, read_json, read_jsonl
from agent_cost_layer.optimization import archive_path, feedback, verify_observations, score
from agent_cost_layer.permissions import Workspace
import json

os.umask(0o077)
ROOT = Path.cwd()
PUBLIC = Path(sys.argv[1])
ep = ModelEndpointConfig(
    os.environ["TRIMCOST_BASE_URL"],
    DECISION_MODEL,
    api_key_env="TRIMCOST_API_KEY",
    api_style="responses",
    temperature=None,
    max_tokens=800,
    extra_body={"reasoning": {"effort": "low"}, "store": False},
)
if not ep.resolve_api_key():
    raise SystemExit("Provide TRIMCOST_API_KEY for the configured Responses endpoint.")
MODE = os.environ["OPTIMIZATION_MODE"]
if MODE == "environment":
    from benchmark65 import PublicHost, enabled_hooks

    lib = Path(os.environ["BENCHMARK65"])
    if not PUBLIC.samefile(lib / "independent65/train65.zip"):
        raise ValueError("Environment requires its original public input bundle")
    catalog = PublicHost.catalog(lib)
elif MODE != "trace_only":
    raise ValueError("Expected trace_only or environment")
from agent_cost_layer.objectives import mode
BUDGET = dict(max_trials=3, objective=os.environ.get("OPTIMIZATION_OBJECTIVE", "raw_tokens"))
if BUDGET["objective"] == "total_cost":
    BUDGET["agent_cost"] = {"reuse_batches": int(os.environ["AGENT_REUSE_BATCHES"])}
mode(BUDGET)
HOSTS = sorted(enabled_hooks()) if MODE == "environment" else []
OP = ROOT / "opt"
OP.mkdir(exist_ok=True)


def resume(orch, wd, payload):
    """Only resume a controller-owned workspace. Preserve spend even on a partial attempt."""
    prev = sorted(p for p in wd.parent.glob("attempt-*") if p != wd)
    if not prev:
        return
    last = prev[-1]
    orig = read_json(last / "summary.json")
    old, ws = Workspace(last / "workspace"), orch.workspace
    if (
        orig["mode"] != MODE
        or orig["host_handlers"] != HOSTS
        or orig["budget"] != BUDGET
        or orig["input_hash"] != payload["fingerprint"]
        or any(old.read_json(p) != ws.read_json(p) for p in ("/input/gates.json", "/input/meta.json"))
    ):
        raise ValueError("Attempt inputs changed")
    used = read_json(last / "result.json")["budgets"]
    orch.budgets.restore_usage(used)
    orch.budgets.elapsed_before = used["elapsed_seconds"]
    orch.budgets.reserve_experiment_spend(used["experiment_spend_used"])
    for folder in prev:
        for p in (folder / "decisions").glob("*.json"):
            d = read_json(p)
            if d["stage"] not in {
                "scan",
                "trace_review",
                "plan",
                "rubric",
                "rubric_review",
                "combine",
                "strategy_review",
                "recompute",
                "test_build",
                "implementation",
                "grade",
                "coverage_review",
                "blind",
                "feedback",
                "protocols",
            }:
                continue
            try:
                ans = json.loads(d["output"])
            except ValueError:
                continue
            if isinstance(ans, dict) and ans.get("reason") and ans.get("decision") != "block":
                key = digest([d["model"], d["role"], d["stage"], d["input"]])
                orch.prior_decisions[key] = dict(decision=ans["decision"], response_id=d["response_id"])
    for rec in orig["trials"]:
        if rec["stop"]:
            raise ValueError("Cannot resume a completed search")
        path = archive_path(rec["round"])
        doc = old.read_json(path)
        review = old.read_json(doc["reviewer"])
        if (
            digest(doc) != rec["hash"]
            or rec["metrics"] != doc["metrics"]
            or not review["passed"]
            or doc["dataset_ref"] != ws.read_json("/input/dataset_manifest.json")["dataset_ref"]
            or review["subject_ref"] != doc["build"]["build_id"]
        ):
            raise ValueError("Prior evidence mismatch")
        verify_observations(
            old, doc["pairs"], doc["experiment"], doc["comparison"], doc["metrics"], doc["build"]
        )
        for p in (path, doc["reviewer"], doc["build"]["policy_runtime_path"], doc["build"]["checksums_path"]):
            ws.write_bytes_system(p, old.read_bytes(p))
        if orch.environment:
            orch.environment.register([p["trial"] for p in doc["pairs"]], doc["experiment"]["environment"])
        orch.trials.append(rec)
        orch.rework_history.append(feedback(rec))

    orch.pending_review = pending_observation(prev, orig["trials"], ws)


def pending_observation(attempts, history, ws):
    """A second interrupted review may have no local pairs. Locate the latest bound run."""
    for attempt in reversed(attempts):
        path = attempt / "workspace/experiments/current/pairs.jsonl"
        if not path.is_file():
            continue
        old = Workspace(attempt / "workspace")
        for key in ("gates", "meta", "dataset_manifest"):
            name = f"/input/{key}.json"
            if old.read_json(name) != ws.read_json(name):
                raise ValueError("Pending observation inputs changed")
        exp = old.read_json("/experiments/current/experiment_manifest.json")
        pairs = read_jsonl(old.resolve("/experiments/current/pairs.jsonl"))
        rows = [p["trial"] for p in pairs]
        binding = rows[0]["binding"]
        if any(r["metrics"]["binding"] == binding for r in history):
            return
        cfg = old.read_json("/input/gates.json")
        ids = [t["task_id"] for t in old.read_json("/input/dataset_manifest.json")["tasks"]]
        metrics = score(
            rows, ids, binding, exp["trial_scope"], cfg["gates"], cfg["budget"].get("amortized_trial_cost", 0)
        )
        metrics.update(
            binding=binding, experiment_ref=exp["experiment_ref"], build_id=exp["candidate"]["build_id"]
        )
        verify_observations(
            old, pairs, exp, old.read_json("/agents/optimizer/work/replay_comparison.json"), metrics
        )
        plan = old.read_json("/agents/optimizer/work/replay_comparison.json")["selected"]["plan"]
        return exp, pairs, metrics, plan


class ReceiptClient:
    """Retain only charge counters even if a later step interrupts the trial."""

    def __init__(self, client, directory):
        self.client, self.directory = client, directory

    @asynccontextmanager
    async def proxy_for(self, runtime):
        async with proxy_process(runtime, os.environ["BUSINESS_SOCKET"]) as endpoint:
            yield ReceiptClient(endpoint, self.directory)

    async def post(self, *args, **kwargs):
        response = await self.client.post(*args, **kwargs)
        if response.status_code == 200:
            data = response.json()
            u = data["usage"]
            with (self.directory / "usage.jsonl").open("a") as f:
                print(
                    json.dumps(
                        dict(
                            id=digest(data["id"]),
                            http=response.extensions.get("wire_proof"),
                            input=u["input_tokens"],
                            output=u["output_tokens"],
                            read=(u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                        )
                    ),
                    file=f,
                )
        return response


async def run(slot, client, concurrency):
    dest = OP / slot
    if (dest / "sealed.json").is_file():
        sealed = read_json(dest / "sealed.json")
        if (sealed.get("budget"), sealed.get("host_handlers"), sealed["mode"]) != (BUDGET, HOSTS, MODE):
            raise ValueError("Frozen settings differ. Use a fresh evaluation directory")
        return
    dest.mkdir(exist_ok=True)
    wd = dest / ("attempt-%02d" % (len(list(dest.glob("attempt-*"))) + 1))
    start = time.monotonic()
    requests = {}
    rows, cfg, meta = load_question(PUBLIC, slot, replay=requests, http_only=True)
    cfg["budget"] = dict(BUDGET)
    wd.mkdir()
    client = ReceiptClient(client, wd)
    host, runner = None, None
    if MODE == "environment":
        host = await PublicHost.create(
            catalog,
            slot,
            requests,
            client,
            concurrency,
        )
    else:
        runner = TurnReplay(
            requests,
            client,
            os.environ["TRIMCOST_TASK_MODEL"],
            concurrency,
        )
        runner.http_only = True
        runner.trial_handlers = HTTP_HANDLERS
    from agent_cost_layer.http_controls import bind_controls

    bind_controls(host or runner, requests, {})
    payload = project(rows, cfg, meta)
    gw = ModelGatewayClient(ep, log_dir=wd / "model_logs", max_retries=4, initial_delay_s=2)
    orch = CostLayerOrchestrator(
        wd,
        handlers=build_default_handlers(),
        execution_mode="raw_batch",
        decision_gateway=gw,
        trial_runner=runner,
        environment=host,
        enable_checkpoints=False,
    )
    if host:
        host.reserve_retry = lambda: orch.budgets.reserve_experiment_spend(1)
    try:
        import_features(orch.workspace, payload, cfg, meta)
        resume(orch, wd, payload)
        report = await orch.run()
        atomic_json(wd / "result.json", report)
        out = report["outcome"]
        result = report.get("result", {})
        selection = result.get("payload") or {}
        candidate = out == "batch_reviewed"
        if candidate and selection.get("choice") != ("environment_validated" if host else "test_only"):
            raise ValueError("Choice does not match the active trial mode")
        if candidate:
            policy = ActiveLayerPolicy.from_reviewed_trial(wd)
            assert policy.ordered_actions == selection["ordered_actions"]
        assert not report.get("release_bundle")
        summary = dict(
            slot=slot,
            mode=MODE,
            host_handlers=HOSTS,
            budget=BUDGET,
            trials=orch.trials,
            trial_calls=orch.budgets.experiment_spend_used,
            attempt=wd.name,
            outcome=out,
            actions=[a["action_id"] for a in selection.get("ordered_actions", [])] if candidate else [],
            plan=selection.get("plan") if candidate else None,
            choice=selection.get("choice"),
            verdict=selection.get("quality", {}).get("quality_verdict"),
            tasks=len(payload["tasks"]),
            model_calls=orch.budgets.model_calls_used,
            tokens=orch.budgets.model_tokens_used,
            usage=orch.budgets.snapshot()["role_usage"],
            seconds=round(time.monotonic() - start, 2),
            input_hash=payload["fingerprint"],
            error_type=report.get("error_type"),
        )
        if out in ("review_blocked", "infrastructure_error", "interrupted", "keep_baseline_exhausted"):
            summary["reason"] = str(
                result.get("reason") or result.get("summary") or report.get("error_type")
            )[:200]
        atomic_json(wd / "summary.json", summary)
        if out in (
            "batch_reviewed",
            "blocked_missing_inputs",
            "keep_baseline_no_opportunity",
            "keep_baseline_not_profitable",
            "keep_baseline_by_choice",
        ):
            atomic_json(dest / "sealed.json", summary)
        print(
            slot,
            out,
            summary["plan"],
            summary["model_calls"],
            summary["tokens"],
            summary["error_type"],
            flush=True,
        )
        return out
    finally:
        await gw.close()
        orch.state.db.close()


async def main():
    with zipfile.ZipFile(PUBLIC) as z:
        pool = sorted(Path(n).stem for n in z.namelist() if n.endswith(".zip"))
    names = pool if sys.argv[2] == "all" else sys.argv[2:]
    assert len(pool) == 65 and len(set(names)) == len(names) and set(names) <= set(pool)
    for p in OP.glob("Q*/sealed.json"):
        if read_json(p)["mode"] != MODE:
            raise ValueError("Use a separate directory per mode")
    limit = asyncio.Semaphore(9)
    concurrency = asyncio.Semaphore(5 if MODE == "trace_only" else 8)
    failures = []

    async def one(n):
        async with limit:
            if len(failures) >= 3:
                return
            try:
                status = await run(n, client, concurrency)
                if status in ("infrastructure_error", "interrupted"):
                    failures.append(n)
            except Exception as exc:
                print("system", n, type(exc).__name__, flush=True)
                (OP / n / "error.txt").write_text(traceback.format_exc())
                failures.append(n)

    transport = httpx.AsyncHTTPTransport(uds=os.environ["BUSINESS_SOCKET"])
    async with httpx.AsyncClient(transport=transport, timeout=80) as client:
        await asyncio.gather(*(one(n) for n in names))
    missing = [n for n in names if not (OP / n / "sealed.json").is_file()]
    if missing:
        raise SystemExit("Unsealed questions: " + ",".join(missing))


if __name__ == "__main__":
    asyncio.run(main())
