"""Recheck a rejected local rollback plan after the saved paired quality handoff.

No replay is permitted here. Require the previous measured run, exact decision
inputs and the pinned implementation before requesting fresh reviews.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.limits import RunLimits
from agent_cost_layer.model_gateway import DECISION_MODEL, DECISION_MODEL_VERSION, ModelEndpointConfig
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.recovery import CheckpointStore
from agent_cost_layer.runtime_checks import implementation_signature
from agent_cost_layer.responses_audit import ResponsesAuditGateway
from agent_cost_layer.decisions import DecisionBlocked
from agent_cost_layer.util import read_jsonl


def read(path):
    return json.loads(path.read_text())


async def resume(previous: Path, run_dir: Path):
    prev = read(previous / "result.json")
    if prev["outcome"] != "review_blocked" or not prev["result"]["reason"].startswith(
        "builder_review/rollback_review:"
    ):
        raise ValueError("Expected a recorded rollback-review objection")
    checkpoint = CheckpointStore(previous / "checkpoints").load_latest()
    if checkpoint[1]["step"] != "handoff-quality":
        raise ValueError("Expected the quality handoff")
    config = ModelEndpointConfig(
        os.environ["TRIMCOST_BASE_URL"],
        DECISION_MODEL,
        api_style="responses",
        api_key_env="TRIMCOST_API_KEY",
        max_tokens=600,
        extra_body={"reasoning": {"effort": "low"}, "store": False},
    )
    if not config.resolve_api_key():
        raise SystemExit("TRIMCOST_API_KEY is required")
    run_dir.mkdir(exist_ok=False, parents=True)
    gateway = ResponsesAuditGateway(config, log_dir=run_dir / "model_logs", max_retries=0)

    async def finish_review(ctx):
        orch = ctx.orchestrator
        manifest = ctx.workspace.read_json("/experiments/current/experiment_manifest.json")
        if (
            manifest["implementation_signature"] != implementation_signature()
            or manifest["execution_mode"] != "responses_replay"
            or manifest["target_ref"] != DECISION_MODEL
        ):
            raise ValueError("Measured runtime or deployment changed")
        cost = orch.run_cost_accounting()
        quality = ctx.workspace.read_json("/agents/quality/work/quality_report.json")
        latency = ctx.workspace.read_json("/experiments/current/latency.json")
        gates = ctx.workspace.read_json("/input/gates.json")["gates"]
        receipts = list((previous / "decisions").glob("decision_hub-verdict-*.json"))
        if len(receipts) != 1:
            raise ValueError("Expected one previously approved preview verdict")
        verdict = read(receipts[0])
        ledger = read_jsonl(previous / "model_logs/decision_hub.jsonl")
        if (
            verdict["model"] != DECISION_MODEL_VERSION
            or json.loads(verdict["output"])["decision"] != "preview"
            or not any(
                r["response_id"] == verdict["response_id"]
                and r["response_status"] == "completed"
                and r["returned_model"] == DECISION_MODEL_VERSION
                for r in ledger
            )
            or json.loads(verdict["input"][1]["content"])["evidence"]
            != {"quality": quality, "cost": cost, "latency": latency, "gates": gates}
        ):
            raise ValueError("Prior Hub verdict is missing or stale")
        orch.log("reused_verified_hub_verdict", response_id=verdict["response_id"], source=previous.name)
        build = manifest["candidate"]["build_id"]
        ref = manifest["experiment_ref"]
        # A restored hub has a fresh TurnContext but its earlier reply IDs are durable.
        # Continue the same counter rather than dispatching twice on an old reply.
        prefix = f"reply-{ctx.request_id}-"
        ctx.reply_counter = max(
            (
                int(row[0][len(prefix) :])
                for row in orch.state.db.execute(
                    "SELECT reply_id FROM reply_dispatches WHERE thread_id=?", (ctx.thread.thread_id,)
                )
                if row[0].startswith(prefix)
            ),
            default=0,
        )
        result = await ctx.call_tool(
            "send_peer", {"to": "builder", "message": json.dumps({"stage": "release_check"})}
        )
        if result["status"] != "completed":
            raise DecisionBlocked(result["summary"])
        review = await ctx.call_tool(
            "send_peer",
            {"to": "decision_review", "message": json.dumps({"experiment_ref": ref, "build_id": build})},
        )
        if not review["passed"]:
            raise DecisionBlocked("Decision review denied the sandbox preview")
        final = await ctx.call_tool(
            "finalize_release",
            {"experiment_ref": ref, "build_id": build, "decision_review_report": review["report"]},
        )
        return {
            "schema_version": "2",
            "role": "decision_hub",
            "status": "completed",
            "summary": "Sandbox review completed after rollback exercise; no release.",
            "artifacts": [final["bundle_path"]],
            "issues": [],
            "review": {"report": review["report"]},
            "payload": {
                "experiment_ref": ref,
                "build_id": build,
                "prior_hub_response": verdict["response_id"],
            },
        }

    try:
        handlers = build_default_handlers()
        handlers["decision_hub"] = finish_review
        orch = CostLayerOrchestrator(
            run_dir,
            handlers=handlers,
            restored_checkpoint=checkpoint,
            limits=RunLimits(max_model_calls=28, max_experiment_spend=2, work_timeout_seconds=1200),
            execution_mode="responses_replay",
            decision_gateway=gateway,
        )
        gateway.orchestrator = orch
        prior = prev["budgets"]
        if prior["experiment_spend_used"] != orch.budgets.experiment_spend_used:
            raise ValueError("Experiment spend changed after checkpoint")
        orch.budgets.restore_usage(prior)
        orch.budgets.elapsed_before = max(orch.budgets.elapsed_before, prior["elapsed_seconds"])
        result = await orch.run()
        result["prior_run"] = previous.name
        result["usage"] = gateway.usage.snapshot()
        result["prior_usage"] = prev["usage"]["totals"]
        (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(result["outcome"], result.get("error", ""), result["usage"]["totals"], flush=True)
        return result
    finally:
        await gateway.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(resume(args.previous, args.run_dir))
    if result["outcome"] != "debug_verified":
        raise SystemExit(1)
