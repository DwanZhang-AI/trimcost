"""Tests for REQUIRED/DEPENDENCIES/PREREQUISITES gates, fingerprint invalidation, ReviewInputsChanged, DAG & anti-hiding."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_cost_layer.agents import build_default_handlers
from agent_cost_layer.contracts import current_inputs, isolated_input_paths
from agent_cost_layer.importer import import_batch
from agent_cost_layer.orchestrator import CostLayerOrchestrator
from agent_cost_layer.reports import check_independent_reports, load_report
from agent_cost_layer.runtime_checks import check_runtime_coverage, implementation_signature, unfinished_execution
from agent_cost_layer.util import digest
from conftest import default_business_config, default_meta_records, make_prefix_traces


def test_prerequisite_hard_gates_block_experiment_without_builder_and_rubric(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(3, 2),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    # Without trace_analyst approval -> optimizer blocked!
    with pytest.raises(ValueError, match="Prerequisite gate blocked 'optimizer'"):
        orch.check_prerequisites("optimizer")
    # Without builder_test & quality_rubric approval -> paired_experiment blocked!
    with pytest.raises(ValueError, match="Prerequisite gate blocked 'paired_experiment'"):
        orch.check_prerequisites("paired_experiment")


def test_fingerprint_cascade_invalidation_ignores_records_and_tmp(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(2, 2),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )
    orch.workspace.write_json_system("/agents/trace_analyst/work/opportunities.json", {"opportunities": []})
    orch.workspace.write_json_system("/agents/optimizer/work/candidate.json", {"candidate_ref": "p@1"})
    orch.workspace.write_json_system("/agents/optimizer/work/replay_comparison.json", {"net": 0.2})

    orch.approvals["optimizer"] = {
        "inputs": current_inputs(orch.workspace, "optimizer"),
        "report": "/agents/optimizer_review/work/r.json",
    }
    assert orch.approved("optimizer") is True

    # Writing internal bookkeeping in records/ or tmp/ MUST NOT invalidate approval!
    orch.workspace.write_json_system("/agents/trace_analyst/records/note.json", {"memo": "ok"})
    orch.workspace.write_json_system("/agents/optimizer/tmp/scratch.json", {"tmp": 1})
    assert orch.approved("optimizer") is True

    # Modifying upstream formal deliverable MUST immediately invalidate downstream approval!
    orch.workspace.write_json_system("/agents/trace_analyst/work/opportunities.json", {"opportunities": ["new"]})
    assert orch.approved("optimizer") is False


@pytest.mark.asyncio
async def test_mid_review_file_tampering_triggers_review_inputs_changed(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers())
    import_batch(
        orch.workspace,
        raw_traces=make_prefix_traces(2, 2),
        business_config=default_business_config(),
        meta_records=default_meta_records(),
    )

    # Inject mid-review mutation right after trace_review writes its passing report!
    def tamper_hook(o: CostLayerOrchestrator, role: str, _req_id: str) -> None:
        if role == "trace_review":
            o.workspace.write_json_system(
                "/agents/trace_analyst/work/opportunities.json",
                {"dataset_ref": "tampered", "examined_tasks": 2, "opportunities": []},
            )

    orch.hooks["after_handler:trace_review"] = tamper_hook
    res = await orch.run()
    # Approval must be invalidated and never accepted!
    assert orch.approved("trace_analyst") is False
    assert any(ev["kind"] == "review_invalidated" for ev in orch.events_log)
    assert res["outcome"] != "adopted"


def test_report_dag_cycle_and_tampered_digest_and_anti_hiding(tmp_path: Path):
    orch = CostLayerOrchestrator(tmp_path / "run", handlers=build_default_handlers())
    ws = orch.workspace

    # 1. Cycle detection
    r1 = "/agents/quality_review/work/r1.json"
    r2 = "/agents/quality_review/work/r2.json"
    base_rep = {
        "report_schema": "review.v2",
        "owner_role": "quality",
        "review_stage": "paired_eval",
        "review_tier": "shared",
        "subject_ref": "exp@1",
        "status": "completed",
        "passed": True,
        "review_status": "pass",
        "checked_scope": "test",
        "summary": "ok",
        "issues": [],
        "evidence": [],
    }
    ws.write_json_system(r1, {**base_rep, "reports": [r2]})
    ws.write_json_system(r2, {**base_rep, "reports": [r1]})
    with pytest.raises(ValueError, match="Circular review report reference"):
        load_report(ws, r1, root="/agents/quality_review/work")

    # 2. Tampered independent report digest & hiding earlier failed independent report
    shared = "/agents/quality_review/work/shared.json"
    iso_fail = "/agents/quality_review/work/independent/req-1/report.json"
    summary = "/agents/quality_review/work/summary.json"
    ws.write_json_system(shared, {**base_rep, "reports": []})
    fail_doc = {
        **base_rep,
        "review_tier": "isolated",
        "passed": False,
        "review_status": "return_for_revision",
        "issues": [{"location": "x", "issue": "failed blind score", "impact": "high"}],
    }
    ws.write_json_system(iso_fail, fail_doc)
    orig_digest = digest(fail_doc)

    # Summary omits the earlier failed independent report -> REJECTED!
    ws.write_json_system(summary, {**base_rep, "review_tier": "shared_summary", "reports": [shared]})
    g = load_report(ws, summary, root="/agents/quality_review/work")
    reqs = [
        {
            "request_id": "req-1",
            "shared_report": shared,
            "result": {"report": iso_fail, "status": "completed", "passed": False},
            "report_digest": orig_digest,
            "initialization_failed": False,
        }
    ]
    with pytest.raises(ValueError, match="must cite all applicable"):
        check_independent_reports("quality_review", g, reqs)

    # Summary cites failed report WITHOUT recheck evidence -> REJECTED!
    ws.write_json_system(summary, {**base_rep, "review_tier": "shared_summary", "reports": [shared, iso_fail]})
    g2 = load_report(ws, summary, root="/agents/quality_review/work")
    with pytest.raises(ValueError, match="not rechecked with new evidence"):
        check_independent_reports("quality_review", g2, reqs)

    # Tampering with iso_fail on disk -> REJECTED!
    ws.write_json_system(iso_fail, {**base_rep, "review_tier": "isolated"})
    g3 = load_report(ws, summary, root="/agents/quality_review/work")
    with pytest.raises(ValueError, match="tampered after transfer"):
        check_independent_reports("quality_review", g3, reqs)

    # 3. Reject tmp/ files as isolated inputs
    with pytest.raises(ValueError, match="Temporary review files cannot be independent-review inputs"):
        isolated_input_paths("quality_review", ["/agents/quality_review/tmp/draft.json"])


def test_runtime_checks_forbid_earlier_pass_hiding_later_failure():
    impl_sig = implementation_signature()
    item_sigs = {"paired_experiment": "sha256:abc"}
    ctx = {
        "implementation": impl_sig,
        "build_id": "build-01",
        "experiment_ref": "exp@1",
        "target_ref": "dep@1",
    }
    in_base = {
        "sample_id": "s-1",
        "started_ns": 1000,
        "item_ids": ["paired_experiment"],
        "item_signatures": item_sigs,
        "runtime": {**ctx, "independent": True},
    }
    early_pass = {
        "execution_id": "run-1",
        "sample_id": "s-1",
        "status": "completed",
        "finished_ns": 2000,
        "result_sources": {"paired_experiment": "run-1"},
        "results": {"paired_experiment": {"item_id": "paired_experiment", "status": "completed", "passed": True}},
    }
    later_fail = unfinished_execution("run-2", {**in_base, "started_ns": 3000}, 4000)

    # Alone, early_pass succeeds
    cov = check_runtime_coverage({"paired_experiment"}, item_sigs, ctx, {"run-1": (in_base, early_pass)}, {"run-1"})
    assert cov["executions"] == ["run-1"]

    # Once a later attempt failed (even if omitted from referenced_ids!), earlier pass CANNOT hide it!
    with pytest.raises(ValueError, match="Runtime coverage check failed"):
        check_runtime_coverage(
            {"paired_experiment"},
            item_sigs,
            ctx,
            {"run-1": (in_base, early_pass), "run-2": ({**in_base, "started_ns": 3000}, later_fail)},
            {"run-1"},
        )
