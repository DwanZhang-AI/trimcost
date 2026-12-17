"""Tests for Cost Law accounting, 4-arm ablation, 20261129 bill benchmark, cache A/A & release gate version mismatches."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.cost import account_experiment_costs
from agent_cost_layer.experiment import (
    BuildRuntimeConfig,
    execute_paired_experiment,
    run_ablation_replay,
    run_cache_aa_control,
)
from agent_cost_layer.importer import import_batch
from agent_cost_layer.limits import TerminalOutcome
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.quality_tools import define_rubric, evaluate_paired_outcomes
from conftest import default_business_config, default_meta_records, make_bill_traces, make_prefix_traces


def test_four_arm_ablation_prefix_cache_and_tool_compaction():
    traces = make_prefix_traces(num_tasks=10, turns_per_task=4)
    res = run_ablation_replay(
        traces,
        action_a={"action_id": "03", "params": {"exact_prefix": True}},
        action_b={"action_id": "15", "params": {"threshold_tokens": 50, "head_tokens": 10, "tail_tokens": 10, "keep_latest_non_empty": True}},
        order="B_then_A",
        available_capabilities={"prefix_cache_control": "supported"},
    )
    ab = res["ablation_summary"]
    assert ab["only_A"] < ab["baseline"]
    assert ab["only_B"] < ab["baseline"]
    assert ab["A_plus_B"] <= ab["only_A"]
    assert ab["marginal_savings_B_given_A"] >= 0
    # Verify exact prefix cache A preserves 100% of probes!
    assert res["only_A"]["tasks_with_probe_loss"] == 0
    # Verify aggressive compaction B detects probe loss on historical tool responses!
    assert res["only_B"]["tasks_with_probe_loss"] > 0


def test_cache_aa_control_detects_shared_contamination_and_passes_isolated():
    shared = run_cache_aa_control(isolation="shared", num_requests=4)
    assert shared["arm_a_hits"] == 3
    assert shared["arm_b_hits"] == 4
    assert shared["independent_attribution_valid"] is False

    isolated = run_cache_aa_control(isolation="per_arm", num_requests=4)
    assert isolated["arm_a_hits"] == 3
    assert isolated["arm_b_hits"] == 3
    assert isolated["independent_attribution_valid"] is True


def test_cost_accounting_retries_duplicate_event_dedup_and_zero_success_null():
    # Task fails attempt 1 (cost 10), succeeds attempt 2 (cost 10); duplicate event_id ignored -> J == 20!
    events = [
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "attempt_id": "try-1", "task_id": "t1", "event_id": "e1", "sim_cost": 10.0},
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "attempt_id": "try-2", "task_id": "t1", "event_id": "e2", "sim_cost": 10.0},
        # Duplicate delivery of e2!
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "attempt_id": "try-2", "task_id": "t1", "event_id": "e2", "sim_cost": 10.0},
    ]
    outcomes = [{"experiment_ref": "exp@1", "pair_id": "t1/w1", "task_id": "t1", "arm": "candidate", "outcome": "success"}]
    rep = account_experiment_costs(experiment_ref="exp@1", billing_events=events, outcomes=outcomes, pricing={"unit": "sim_units", "source_kind": "scenario"})
    assert rep["duplicate_events_ignored"] == 1
    assert rep["arms"]["candidate"]["total_cost"] == 20.0
    assert rep["arms"]["candidate"]["cost_per_success_task"] == 20.0

    # Zero success denominator -> cost_per_success_task MUST be None (never 0 or ZeroDivisionError!)
    outcomes_zero = [{"experiment_ref": "exp@1", "pair_id": "t1/w1", "task_id": "t1", "arm": "candidate", "outcome": "fail"}]
    rep_zero = account_experiment_costs(experiment_ref="exp@1", billing_events=events, outcomes=outcomes_zero, pricing={"unit": "sim_units", "source_kind": "scenario"})
    assert rep_zero["arms"]["candidate"]["unique_success_tasks"] == 0
    assert rep_zero["arms"]["candidate"]["cost_per_success_task"] is None


def test_raw_only_without_pricing_reports_proxy_and_blocks_end_to_end_verdict():
    events = [
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "baseline", "attempt_id": "try-1", "task_id": "t1", "event_id": "b1", "uncached_input_tokens": 1000, "output_tokens": 100},
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "attempt_id": "try-1", "task_id": "t1", "event_id": "c1", "uncached_input_tokens": 200, "cached_read_tokens": 800, "output_tokens": 100},
    ]
    outcomes = [
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "task_id": "t1", "arm": "baseline", "outcome": "success"},
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "task_id": "t1", "arm": "candidate", "outcome": "success"},
    ]
    rep = account_experiment_costs(experiment_ref="exp@1", billing_events=events, outcomes=outcomes, pricing=None)
    assert rep["arms"]["candidate"]["cost_per_success_task"] is None
    assert rep["delta_J"] is None
    assert rep["delta_proxy_J"] > 0

    # Quality with missing pairs returns insufficient_evidence (not pass!)
    manifest = {"dataset_ref": "traces@1", "tasks": [{"task_id": "t1"}]}
    rubric = define_rubric(dataset_manifest=manifest, gates_config={"gates_ref": "g@1", "gates": {}})
    q = evaluate_paired_outcomes(
        experiment_ref="exp@1",
        build_id="b-1",
        candidate_ref="p@1",
        rubric=rubric,
        dataset_manifest=manifest,
        pairs=None,
    )
    assert q["quality_verdict"] == "insufficient_evidence"
    assert q["evidence_level"] == "input_fidelity"


@pytest.mark.asyncio
async def test_bill_40_task_two_world_end_to_end_and_fixed_answer_rejection(tmp_path: Path):
    bill_traces = make_bill_traces(40)
    # 1. Fixed static answer fails 40/40 quality on 2-world live bills!
    manifest = {"dataset_ref": "bill@1", "tasks": [{"task_id": r["task_id"]} for r in bill_traces]}
    rubric = define_rubric(dataset_manifest=manifest, gates_config={"gates_ref": "g@1", "gates": {}})
    exp_manifest = {
        "experiment_ref": "exp/bill@1",
        "dataset_ref": "bill@1",
        "scope_ref": "tasks/bill@1",
        "baseline": {"policy_ref": "policy/00@1", "build_id": "base"},
        "candidate": {"policy_ref": "policy/bad@1", "build_id": "b-bad"},
        "target_ref": "dep@1",
        "start_state_ref": "fix@1",
        "cache_control": {"isolation": "per_arm", "initial_state": "cold"},
    }
    bad_run = execute_paired_experiment(
        experiment_manifest=exp_manifest,
        raw_traces=bill_traces,
        baseline_build=BuildRuntimeConfig("base", [{"action_id": "00", "params": {}}]),
        candidate_build=BuildRuntimeConfig("b-bad", [{"action_id": "19", "params": {"mode": "fixed_constant_answer"}}]),
    )
    q_bad = evaluate_paired_outcomes(
        experiment_ref="exp/bill@1",
        build_id="b-bad",
        candidate_ref="policy/bad@1",
        rubric=rubric,
        dataset_manifest=manifest,
        pairs=bad_run["pairs"],
    )
    assert q_bad["quality_verdict"] == "regression"
    assert q_bad["candidate_success_tasks"] == 0

    # 2. Full Star-Hub end-to-end run on 40 bill tasks adopts prefetch + local deterministic sum with massive savings!
    orch = CostLayerOrchestrator(tmp_path / "run_bill", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=bill_traces,
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    cost_rep = orch.workspace.read_json("/experiments/current/cost_report.json")
    assert cost_rep["arms"]["candidate"]["unique_success_tasks"] == 40
    assert cost_rep["savings_ratio"] >= 0.70  # >= 70% savings matching 20261129 benchmark!


@pytest.mark.asyncio
async def test_finalize_release_blocks_version_and_build_mismatches_and_self_approval(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run_gate", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 3),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    out = await orch.run()
    assert out["outcome"] == TerminalOutcome.ADOPTED.value
    bundle = out["release_bundle"]

    # 1. Wrong experiment_ref rejected
    with pytest.raises(ValueError, match="Version mismatch"):
        await orch._tool_finalize_release(
            {
                "experiment_ref": "experiment/OLD@999",
                "build_id": bundle["build_id"],
                "decision_review_report": bundle["decision_review_report"],
            }
        )

    # 2. Wrong build_id rejected
    with pytest.raises(ValueError, match="build_id mismatch"):
        await orch._tool_finalize_release(
            {
                "experiment_ref": bundle["experiment_ref"],
                "build_id": "build-99-stale",
                "decision_review_report": bundle["decision_review_report"],
            }
        )

    # 3. Missing Decision Reviewer approval (self-approval attempt) rejected!
    orch.approvals.pop("decision_hub", None)
    with pytest.raises(ValueError, match="Decision Reviewer must independently approve"):
        await orch._tool_finalize_release(
            {
                "experiment_ref": bundle["experiment_ref"],
                "build_id": bundle["build_id"],
                "decision_review_report": bundle["decision_review_report"],
            }
        )
