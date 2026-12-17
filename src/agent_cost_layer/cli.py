"""CLI entrypoints for running the Star-Hub pipeline, serving the API Layer, verifying builds, and benchmarking."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import gzip
from pathlib import Path
from typing import Any

from .agents import build_default_handlers
from .benchmark import (
    convert_benchmark_train_to_raw_traces,
    evaluate_benchmark_val_cohort,
    score_with_official_script,
)
from .importer import import_batch
from .llm_agent import build_llm_handlers
from .limits import RunLimits
from .model_gateway import DECISION_MODEL, ModelEndpointConfig, ModelGatewayClient
from .online import GuardrailThresholds, OnlineGuardrailMonitor, RolloutController
from .orchestrator import CostLayerOrchestrator
from .proxy import ActiveLayerPolicy, CostApiLayerServer, run_sdk_blackbox_compatibility_suite
from .recovery import CheckpointStore
from .util import read_json, read_jsonl


def main_run() -> None:
    parser = argparse.ArgumentParser(description="Run or resume TrimCost Star-Hub pipeline")
    parser.add_argument("--run-dir", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--traces", type=Path, help="Raw JSONL or raw batch JSONL.GZ")
    inputs.add_argument("--public-pack", type=Path, help="Participant train65.zip, one batch per --question")
    parser.add_argument("--question", help="Blind public slot, e.g. Q001")
    evaluator = parser.add_mutually_exclusive_group()
    evaluator.add_argument("--environment", metavar="MODULE:FACTORY",
                           help="Trusted local task environment, reset and executed on both arms each round")
    parser.add_argument("--environment-config", type=Path, help="Local settings passed to the task host only")
    evaluator.add_argument("--trial-socket", type=Path,
                        help="Run paid fixed-turn comparisons on an authorized Responses Unix socket")
    parser.add_argument("--http-controls",type=Path,help="Approved model route and output limits for HTTP experiments")
    inputs.add_argument("--projection", type=Path, help="Data-host numeric projection of raw block traces")
    parser.add_argument("--config", type=Path, help="Input business_config.json")
    parser.add_argument("--meta", type=Path, help="Optional meta_records.json")
    parser.add_argument("--resume", action="store_true", help="Resume from latest matched checkpoint")
    parser.add_argument("--mode", choices=["deterministic", "llm"],
                        help="Use the configured Responses model for raw_batch or deterministic for local tests.")
    parser.add_argument("--execution-mode", default="raw_batch", choices=["raw_batch", "in_memory", "live_http"])
    parser.add_argument("--model", default=os.getenv("TRIMCOST_TASK_MODEL"), help="Model ID for task replay or chat completions")
    parser.add_argument("--base-url", default="https://api.openai.com/v1", help="OpenAI-compatible base URL when --mode llm")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key (never logged)")
    args = parser.parse_args()

    async def _go() -> dict[str, Any]:
        gateway: ModelGatewayClient | None = None
        raw = args.execution_mode == "raw_batch"
        trial_client = None
        if args.environment_config and not args.environment:
            parser.error("--environment-config requires --environment")
        if args.environment and (not raw or args.resume):
            parser.error("An environment requires a fresh raw_batch")
        if args.http_controls and not (args.trial_socket or args.environment):
            parser.error("--http-controls requires a paired HTTP executor")
        requests = {} if args.trial_socket else None
        if args.trial_socket and (not raw or args.resume or args.projection or args.mode=="deterministic"
                                 or not args.trial_socket.is_socket()):
            parser.error("--trial-socket requires a live socket and fresh raw Responses traces or public pack")
        if args.public_pack and (not raw or not args.question or args.meta or args.resume):
            parser.error("--public-pack requires raw_batch, --question and a fresh run without --meta")
        if args.question and not args.public_pack:
            parser.error("--question requires --public-pack")
        if args.projection and not raw:
            parser.error("--projection requires raw_batch")
        if raw and args.mode != "deterministic":
            if not DECISION_MODEL:
                parser.error("Set TRIMCOST_MODEL to the decision model ID")
            if args.trial_socket and not args.model:
                parser.error("--trial-socket requires --model or TRIMCOST_TASK_MODEL")
            if not os.getenv("TRIMCOST_BASE_URL"):
                parser.error("Set TRIMCOST_BASE_URL for the trusted Responses endpoint or use --mode deterministic")
            endpoint = ModelEndpointConfig(os.environ["TRIMCOST_BASE_URL"],
                                           DECISION_MODEL, api_style="responses", api_key_env="TRIMCOST_API_KEY",
                                           temperature=None, max_tokens=800,
                                           extra_body={"reasoning":{"effort":"low"}, "store":False})
            if not endpoint.resolve_api_key():
                parser.error("raw_batch requires TRIMCOST_API_KEY")
            gateway = ModelGatewayClient(endpoint, log_dir=args.run_dir / "model_logs", max_retries=2)
            handlers = build_default_handlers()
        elif args.mode == "llm":
            if not args.model:
                parser.error("Set --model or TRIMCOST_TASK_MODEL")
            gateway = ModelGatewayClient(
                ModelEndpointConfig(
                    base_url=args.base_url,
                    model=args.model,
                    api_key_env=args.api_key_env,
                ),
                log_dir=args.run_dir / "model_logs",
            )
            handlers = build_llm_handlers(gateway)
        else:
            handlers = build_default_handlers()

        try:
            if args.resume:
                store = CheckpointStore(args.run_dir / "checkpoints")
                ckpt = store.load_latest()
                orch = CostLayerOrchestrator(
                    args.run_dir,
                    handlers=handlers,
                    restored_checkpoint=ckpt,
                    execution_mode=args.execution_mode,
                    decision_gateway=gateway if raw else None,
                )
                return await orch.run()

            if raw:
                from .batch import _rows
                from .projections import import_features, project
                if not (args.traces or args.projection or args.public_pack):
                    parser.error("--traces, --public-pack or --projection is required")
                if (args.run_dir / "state.sqlite3").exists():
                    parser.error("Use a new run directory or --resume")
                config = read_json(args.config) if args.config else {}
                meta = read_json(args.meta) if args.meta else None
                environment = None
                if args.environment:
                    from .environment import load_environment
                    settings = read_json(args.environment_config) if args.environment_config else {}
                    environment = load_environment(args.environment, settings)
                    if environment is None:
                        raise ValueError("Environment factory did not return a task host")
                if args.public_pack:
                    from .public_traces import load_question
                    http = bool(args.trial_socket or getattr(environment,"http_only",False))
                    if http: requests={}
                    rows, settings, meta = load_question(args.public_pack, args.question, replay=requests,http_only=http)
                    if config.keys() - {"gates", "budget"}:
                        parser.error("Only gates and budget may override public pack settings")
                    config.update(settings)
                    features = project(rows, config, meta)
                elif args.projection:
                    with gzip.open(args.projection, "rt", encoding="utf-8") as src:
                        features = json.load(src)
                    if any(t["source"] != "wire_projection" for t in features["tasks"]):
                        raise ValueError("Remote input only supports wire projections")
                else:
                    rows = _rows(args.traces)
                    if getattr(environment,"http_only",False):rows=list(rows)
                    if args.trial_socket:
                        from .turn_replay import from_rows
                        config["evaluation_target"] = "paired"
                        rows=list(rows)
                        requests=from_rows(rows,config,meta)
                    features = project(rows, config, meta)
                trial_runner = None
                if args.trial_socket:
                    import httpx
                    from .turn_replay import TurnReplay
                    if any(body["model"] != args.model for calls in requests.values() for body,_ in calls):
                        parser.error("All recorded requests must match --model")
                    transport=httpx.AsyncHTTPTransport(uds=str(args.trial_socket))
                    trial_client=httpx.AsyncClient(transport=transport,timeout=80)
                    from .proxy_trial import HTTPTrialClient
                    from .http_proxy import HTTP_HANDLERS
                    trial_runner=TurnReplay(requests,HTTPTrialClient(trial_client,args.trial_socket),args.model,asyncio.Semaphore(5))
                    trial_runner.http_only=True
                    trial_runner.trial_handlers=HTTP_HANDLERS
                if args.trial_socket or getattr(environment,"http_only",False):
                    from .http_controls import bind_controls
                    target=trial_runner or environment
                    if not requests and not args.projection:
                        from .turn_replay import from_rows
                        requests=from_rows(rows,config,meta)
                    if not requests:
                        parser.error("HTTP controls require original self-contained requests")
                    bind_controls(target,requests,read_json(args.http_controls) if args.http_controls else {})
                elif args.http_controls:
                    parser.error("The environment must declare HTTP support")
                budget = config.get("budget") or {}
                limits = RunLimits(**{k:budget[k] for k in ("max_model_calls", "max_model_tokens",
                                   "work_timeout_seconds", "max_rework_cycles_per_candidate",
                                   "max_experiment_spend") if k in budget})
                orch = CostLayerOrchestrator(args.run_dir, handlers=handlers, execution_mode=args.execution_mode,
                                             decision_gateway=gateway, limits=limits, trial_runner=trial_runner,
                                             environment=environment, enable_checkpoints=trial_runner is None and environment is None)
                import_features(orch.workspace, features, config, meta)
                return await orch.run()
            if not args.traces or not args.config:
                raise SystemExit("--traces and --config are required unless --resume is set")
            orch = CostLayerOrchestrator(
                args.run_dir,
                handlers=handlers,
                execution_mode=args.execution_mode,
            )
            import_batch(
                orch.workspace,
                raw_traces=read_jsonl(args.traces),
                business_config=read_json(args.config),
                meta_records=read_json(args.meta) if args.meta else None,
            )
            return await orch.run()
        finally:
            if trial_client is not None:
                await trial_client.aclose()
            if gateway is not None:
                await gateway.close()

    out = asyncio.run(_go())
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if out["outcome"] in ("infrastructure_error", "interrupted", "review_blocked", "budget_exhausted", "time_budget_exhausted"):
        raise SystemExit(1)


def main_serve() -> None:
    parser = argparse.ArgumentParser(description="Serve protocol-compatible OpenAI/Anthropic Cost API Layer")
    parser.add_argument("--upstream", required=True, help="Upstream compatible base URL")
    parser.add_argument("--release-bundle", type=Path, help="Verified release_bundle.json with an embedded approved runtime")
    parser.add_argument("--stage", default="shadow", choices=["baseline", "shadow", "canary", "full"])
    parser.add_argument("--canary-percent", type=float, default=5.0)
    args = parser.parse_args()

    async def _serve() -> None:
        rollout = RolloutController()
        monitor = OnlineGuardrailMonitor(GuardrailThresholds())
        policies: dict[str, ActiveLayerPolicy] = {}
        if args.release_bundle:
            bundle = read_json(args.release_bundle)
            rollout.deploy_release_bundle(bundle, initial_stage=args.stage, canary_percent=args.canary_percent)
            policy = ActiveLayerPolicy.from_runtime_dict(bundle["policy_runtime"])
            policies[policy.build_id] = policy
        srv = CostApiLayerServer(args.upstream, rollout=rollout, monitor=monitor, policies=policies)
        url = await srv.start()
        print(f"Cost API Layer serving at {url} (stage={rollout.stage}, builds={sorted(policies.keys())})")
        try:
            await asyncio.Event().wait()
        finally:
            await srv.stop()

    asyncio.run(_serve())


def main_verify() -> None:
    parser = argparse.ArgumentParser(description="Run standalone live black-box SDK compatibility verification")
    parser.add_argument("--build-id", default="build-verify")
    parser.add_argument("--policy-file", type=Path, help="Optional policy_runtime.json or release_bundle.json to verify")
    args = parser.parse_args()

    if args.policy_file:
        pol = ActiveLayerPolicy.from_disk(args.policy_file)
    else:
        pol = ActiveLayerPolicy(
            build_id=args.build_id,
            policy_ref="policy/cache@1",
            ordered_actions=[{"action_id": "09", "params": {}}, {"action_id": "03", "params": {"exact_prefix": True}}],
        )
    res = asyncio.run(run_sdk_blackbox_compatibility_suite(pol))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    raise SystemExit(0 if res["passed"] else 1)


def main_benchmark() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TrimCost on business-agent-cost-v2.1 benchmark")
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--question", default="Q036", help="Question ID (e.g. Q036) or participant case ID")
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()

    raw_traces, bcfg, meta_recs, resolved = convert_benchmark_train_to_raw_traces(args.benchmark_root, args.question)
    base = evaluate_benchmark_val_cohort(
        args.benchmark_root,
        args.question,
        ordered_actions=[{"action_id": "00", "params": {}}],
    )
    only_18 = evaluate_benchmark_val_cohort(
        args.benchmark_root,
        args.question,
        ordered_actions=[{"action_id": "18", "params": {}}],
    )
    combo = evaluate_benchmark_val_cohort(
        args.benchmark_root,
        args.question,
        ordered_actions=[{"action_id": "18", "params": {}}, {"action_id": "13", "params": {}}],
    )
    official_score = None
    if resolved["gold_val_path"]:
        official_score = score_with_official_script(
            args.benchmark_root,
            gold_val_path=resolved["gold_val_path"],
            baseline_results=base["results"],
            candidate_results=combo["results"],
            work_dir=args.work_dir,
        )
    summary = {
        "question_id": resolved["question_id"],
        "train_traces_loaded": len(raw_traces),
        "baseline": {
            "actual_reads": base["actual_reads"],
            "display_copy_payloads_sent": base["display_copy_payloads_sent"],
            "total_measured_cost": base["total_measured_cost"],
        },
        "only_18_read_reuse": {
            "actual_reads": only_18["actual_reads"],
            "display_copy_payloads_sent": only_18["display_copy_payloads_sent"],
            "total_measured_cost": only_18["total_measured_cost"],
        },
        "combo_18_plus_13": {
            "actual_reads": combo["actual_reads"],
            "display_copy_payloads_sent": combo["display_copy_payloads_sent"],
            "total_measured_cost": combo["total_measured_cost"],
        },
        "official_score_py": official_score,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main_run()
