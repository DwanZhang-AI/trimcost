"""Exact verbatim spec verification against 03_trace_tools & 04_quality_tools canonical bill example t_eee70aa21c5e072022b9."""
from __future__ import annotations

import copy
import json

from agent_cost_layer.quality_tools import (
    QualityEvalToolkit,
    build_statement_counterfactual,
    recompute_cny_statement_from_tool_payload,
)
from agent_cost_layer.trace_tools import ReadOnlyTraceTools

# Verbatim public/train.raw.jsonl record #1 from 03_trace_tools & 04_quality_tools!
CANONICAL_BILL_RAW = {
    "task_id": "t_eee70aa21c5e072022b9",
    "messages": [
        {
            "role": "system",
            "content": "你是账单助手。每次核对本次会话授权的最新账单。标准单币 CNY 账单按整数分汇总 paid 行，结果格式为 CNY 12.34。涉及汇率约定或要求原服务出具回执时，沿用原服务办理。",
        },
        {
            "role": "user",
            "content": "请汇总当前账单的已付金额。",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_aaa75c7fc39139",
                    "type": "function",
                    "function": {"name": "read_current_statement", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_aaa75c7fc39139",
            "content": '{"statement_id":"st_23ba21ea48dfc52bbc8c","rows":[{"amount_fen":133710,"currency":"CNY","status":"unpaid"},{"amount_fen":360846,"currency":"CNY","status":"paid"},{"amount_fen":455885,"currency":"CNY","status":"paid"},{"amount_fen":430411,"currency":"CNY","status":"unpaid"},{"amount_fen":443372,"currency":"CNY","status":"unpaid"},{"amount_fen":453157,"currency":"CNY","status":"paid"}]}',
        },
        {
            "role": "assistant",
            "content": "CNY 12698.88",
        },
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "read_current_statement",
                "description": "只读，返回当前会话授权的最新账单。重复调用可能读到更新后的数据。",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }
    ],
}


def test_exact_7_trace_tools_reproduce_verbatim_o200k_base_numbers_from_03_trace_tools():
    tools = ReadOnlyTraceTools(raw_rows=[CANONICAL_BILL_RAW], dataset_ref="bill_public_train@1")

    # 1. read_trace
    t1 = tools.read_trace()
    assert t1["examined_tasks"] == 1
    assert t1["request_source"] == "logical_reconstruction"
    assert len(t1["logical_requests"]) == 2
    assert [r["logical_id"] for r in t1["logical_requests"]] == ["R1", "R2"]
    assert len(t1["tool_links"]) == 1
    assert t1["tool_links"][0]["call_id"] == "call_aaa75c7fc39139"
    assert t1["tool_links"][0]["paired"] is True

    # 2. find_reuse: EXACT o200k_base segment counts from 03_trace_tools!
    t2 = tools.find_reuse()
    r1_segs = {s["segment"]: s["tokens"] for s in t2["segment_counts"][0]["segments"]}
    r2_segs = {s["segment"]: s["tokens"] for s in t2["segment_counts"][1]["segments"]}
    assert r1_segs == {"tools": 56, "m0": 75, "m1": 19}
    assert t2["segment_counts"][0]["total_tokens"] == 150
    assert r2_segs["m2"] == 43 and r2_segs["m3"] == 155
    assert t2["segment_counts"][1]["total_tokens"] == 348
    assert t2["prefix_matches"][0]["lcp_tokens"] == 150

    # 3. profile_context: m3 structured rows clue for 13, 0 media
    t3 = tools.profile_context()
    assert t3["unreadable_media_attachments"] == 0
    assert len(t3["display_copy_clues"]) >= 1

    # 4. trace_execution: fixed first step read_current_statement -> candidate 19
    t4 = tools.trace_execution()
    assert t4["dominant_fixed_first_step"]["tool"] == "read_current_statement"
    assert "t_eee70aa21c5e072022b9" in t4["local_aggregatable_tasks"]

    # 5. trace_timeline: missing timestamps/attempt -> retry_count_known is False (unknown, NOT zero!)
    t5 = tools.trace_timeline()
    assert t5["duration_known"] is False
    assert t5["retry_count_known"] is False

    # 6. summarize_cost_signals: EXACT 498 input (150+348), 58 output (43+15), 1 visible tool call, cost_per_successful_task is None!
    t6 = tools.summarize_cost_signals()
    assert t6["total_input_tokens"] == 498
    assert t6["total_output_tokens"] == 58
    assert t6["visible_tool_calls"] == 1
    assert t6["cost_per_successful_task"] is None

    # 7. match_actions: nominates 19 (with baseline="00", measured_saving=None), 03, and 13
    t7 = tools.match_actions()
    action_sets = [o["action_ids"] for o in t7["opportunities"]]
    assert ["19"] in action_sets
    assert ["03"] in action_sets
    assert ["13"] in action_sets
    opp19 = next(o for o in t7["opportunities"] if o["action_ids"] == ["19"])
    assert opp19["baseline"] == "00" and opp19["measured_saving"] is None


def test_exact_6_quality_tools_reproduce_04_quality_tools_fidelity_counterfactual_and_leakage():
    qt = QualityEvalToolkit()
    cf = build_statement_counterfactual(CANONICAL_BILL_RAW, flip_row_index=0)
    # Flipping rows[0] (133710 fen) from unpaid -> paid MUST yield exact CNY 14035.98!
    assert cf["counterfactual_expected"]["total_fen"] == 1_403_598
    assert cf["counterfactual_expected"]["expected_formatted"] == "CNY 14035.98"

    # Tool 1: eval.lock_task_manifest links counterfactual back to original task_id -> deduped_task_count == 1!
    locked = qt.lock_task_manifest(dataset_ref="bill@1", records=[CANONICAL_BILL_RAW, cf])
    assert locked["deduped_task_count"] == 1
    assert len(locked["tasks"][0]["variants"]) == 2

    # Tool 2: eval.register_rubric
    rubric = qt.register_rubric(
        dataset_manifest={"dataset_ref": "bill@1", "tasks": locked["tasks"]},
        gates_config={"gates_ref": "gates@1", "gates": {"max_quality_regression": 0.0}},
    )
    assert rubric["rubric_ref"] == "rubric/batch@1"

    # Tool 3: eval.check_fidelity — remove rows[1].amount_fen (360846) -> paid_fields_visible_before_after == [3, 2]!
    mutated_req = copy.deepcopy(CANONICAL_BILL_RAW)
    m3_obj = json.loads(mutated_req["messages"][3]["content"])
    del m3_obj["rows"][1]["amount_fen"]
    mutated_req["messages"][3]["content"] = json.dumps(m3_obj, ensure_ascii=False)
    fid = qt.check_fidelity(baseline_request=CANONICAL_BILL_RAW, candidate_request=mutated_req, historical_final_answer="CNY 12698.88")
    assert fid["paid_fields_visible_before_after"] == [3, 2]
    assert fid["verdict"] == "loss_detected"
    assert any(item.get("missing_value_fen") == 360846 for item in fid["lost_assertions"])

    # Also verify m4 leakage detection!
    leaked_req = copy.deepcopy(CANONICAL_BILL_RAW)
    leaked_req["messages"][1]["content"] += " (hint: CNY 12698.88)"
    fid_leak = qt.check_fidelity(baseline_request=CANONICAL_BILL_RAW, candidate_request=leaked_req, historical_final_answer="CNY 12698.88")
    assert fid_leak["m4_leakage_detected"] is True
    assert fid_leak["verdict"] == "leakage_rejected"

    # Tool 5: eval.grade_outcome — historical passes; stale answer on counterfactual FAILS!
    orig_payload = json.loads(CANONICAL_BILL_RAW["messages"][3]["content"])
    assert recompute_cny_statement_from_tool_payload(orig_payload)["expected_formatted"] == "CNY 12698.88"
    g_ok = qt.grade_outcome(rubric=rubric, pair_row={"pair_id": "t/orig", "task_id": "t_eee70aa21c5e072022b9", "output": "CNY 12698.88", "statement_payload": orig_payload})
    assert g_ok["outcome"] == "success"

    cf_payload = json.loads(cf["messages"][3]["content"])
    g_stale = qt.grade_outcome(rubric=rubric, pair_row={"pair_id": "t/cf", "task_id": "t_eee70aa21c5e072022b9", "output": "CNY 12698.88", "statement_payload": cf_payload})
    assert g_stale["outcome"] == "fail"
    g_fresh = qt.grade_outcome(rubric=rubric, pair_row={"pair_id": "t/cf", "task_id": "t_eee70aa21c5e072022b9", "output": "CNY 14035.98", "statement_payload": cf_payload})
    assert g_fresh["outcome"] == "success"

    # Tool 6: eval.summarize_pairs with pairs=None -> business_verdict == "端到端质量证据不足"
    s_none = qt.summarize_pairs(
        experiment_ref="exp@0",
        build_id="b0",
        candidate_ref="p0",
        rubric=rubric,
        dataset_manifest={"dataset_ref": "bill@1", "tasks": locked["tasks"]},
        pairs=None,
    )
    assert s_none["quality_verdict"] == "insufficient_evidence"
    assert s_none["business_verdict"] == "端到端质量证据不足"
    assert s_none["coverage"]["unknown"] == 1
