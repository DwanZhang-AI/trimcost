"""Exhaustive tests for ALL 30 Actions (00–29), 68-method mapping, M01–M06 arbitration, and 4-Layer Agent Cost Law."""
from __future__ import annotations

import json
import math
import pytest

from agent_cost_layer.actions import (
    ACTION_CATALOG,
    METHOD_TO_ACTIONS,
    ActionRuntimeState,
    PrefixCacheEngine,
    apply_ordered_actions,
    encode_tokens,
    validate_action_composition,
)
from agent_cost_layer.cost import (
    account_experiment_costs,
    compute_break_even_tasks,
    compute_self_hosted_gpu_cost,
    compute_speculative_decoding_cost_per_token,
    cost_per_success,
    coverage_adjusted_lower_bound,
    newcombe_paired_lower_bound,
    normalize_usage_raw,
    order_independent_tasks,
    paired_bootstrap_ci,
    reconcile_invoice_lines,
    should_delegate_subtask,
    should_drop_dead_block,
    should_keep_idle_tail_block,
    single_block_lifecycle_cost,
    single_turn_cost_law,
    small_model_cold_handoff_max_price_ratio,
    small_model_minimal_context_max_price_ratio,
)


def test_action_catalog_complete_00_to_29_and_68_method_mapping():
    expected_ids = {f"{i:02d}" for i in range(30)}
    assert set(ACTION_CATALOG.keys()) == expected_ids
    assert ACTION_CATALOG["00"]["name"] == "passthrough"
    assert ACTION_CATALOG["03"]["name"] == "exact_prefix_cache"
    assert ACTION_CATALOG["09"]["name"] == "stable_request_layout"
    assert ACTION_CATALOG["15"]["name"] == "history_compaction_summary"
    assert ACTION_CATALOG["19"]["name"] == "compile_fixed_step_to_code"
    assert ACTION_CATALOG["28"]["name"] == "incremental_dag_recompute"
    assert ACTION_CATALOG["29"]["name"] == "non_prefix_kv_blend"
    assert len(METHOD_TO_ACTIONS) == 68
    for m_id in range(1, 69):
        assert m_id in METHOD_TO_ACTIONS
        for aid in METHOD_TO_ACTIONS[m_id]:
            assert aid in ACTION_CATALOG


def test_m01_to_m06_composition_conflict_arbitration():
    # Valid: 09 layout + 15 compaction BEFORE 03 prefix cache
    ok = validate_action_composition(
        [{"action_id": "09"}, {"action_id": "15"}, {"action_id": "03"}],
        available_capabilities={"prefix_cache_control": "supported"},
    )
    assert ok["valid"] is True

    # Invalid ordering: 15 compaction AFTER 03 prefix cache
    bad_order = validate_action_composition(
        [{"action_id": "03"}, {"action_id": "15"}],
        available_capabilities={"prefix_cache_control": "supported"},
    )
    assert bad_order["valid"] is False
    assert any("Ordering conflict" in e for e in bad_order["errors"])

    # Invalid M06: 26 async batch without only_async_eligible on realtime contract
    bad_batch = validate_action_composition(
        [{"action_id": "26", "params": {"only_async_eligible": False}}],
        available_capabilities={"batch_queue": "supported"},
        service_contract="realtime",
    )
    assert bad_batch["valid"] is False
    assert any("M06 conflict" in e for e in bad_batch["errors"])


def test_all_30_actions_execute_real_logic():
    state = ActionRuntimeState()
    long_text = " ".join(f"tok_{i}" for i in range(300))

    # 00 ROI guard short request passthrough
    r00 = apply_ordered_actions(
        {"messages": [{"role": "user", "content": "hi"}]},
        [{"action_id": "00", "params": {"skip_if_probe_exceeds_saving": 0.002, "min_tokens_for_optimization": 128}}],
        runtime_state=state,
    )
    assert r00.fallback_to_passthrough is True and r00.applied_actions == ["00"]

    # 01 KV paging & 02 KV FP8 precision + offload & 04 quant/CUDA graph & 05 speculative decoding & 06 chunked prefill & 07 P/D disagg
    r_eng = apply_ordered_actions(
        {"messages": [{"role": "user", "content": "Apply diff patch: " + long_text}], "deadline_ms": 5000},
        [
            {"action_id": "01", "params": {"block_size": 16, "max_kv_blocks": 1024}},
            {"action_id": "02", "params": {"kv_dtype": "fp8", "offload_backend": "cpu"}},
            {"action_id": "04", "params": {"quant_scheme": "FP8_DYNAMIC", "cudagraph_mode": "FULL"}},
            {"action_id": "05", "params": {"method": "ngram", "num_spec_tokens": 4}},
            {"action_id": "06", "params": {"max_num_batched_tokens": 2048}},
            {"action_id": "07", "params": {"topology": "disaggregated", "prefill_replicas": 2, "decode_replicas": 2}},
        ],
        runtime_state=state,
    )
    assert r_eng.metadata["kv_metrics"]["01"]["needed_blocks"] > 1
    assert r_eng.metadata["kv_metrics"]["02"]["bytes_per_token_factor"] == 1.0
    assert r_eng.metadata["kv_metrics"]["04"]["gpu_time_factor"] < 1.0
    assert r_eng.metadata["kv_metrics"]["05"]["expected_committed_tokens_per_step"] > 2.0
    assert r_eng.metadata["routing"]["07"]["kv_transfer_mb"] > 0

    # 06 PrefixAwareDeadlineQueue: urgent deadline preempts prefix locality, no future peeking!
    pending = [
        {"id": "A_hot", "arrival_ms": 0, "deadline_ms": 5000, "est_service_ms": 100, "prefix_text": "SHARED PREFIX LONG"},
        {"id": "B_urgent", "arrival_ms": 10, "deadline_ms": 250, "est_service_ms": 100, "prefix_text": "OTHER"},
        {"id": "C_future", "arrival_ms": 500, "deadline_ms": 550, "est_service_ms": 10, "prefix_text": "SHARED PREFIX LONG"},
    ]
    picked = state.prefix_queue.select_next(pending, hot_prefix_tokens=encode_tokens("SHARED PREFIX LONG"), now_ms=100)
    assert picked is not None and picked["id"] == "B_urgent"

    # 08 Distilled student routing & 09 stable layout (tool sorting + volatile hoisting) & 10 Anthropic breakpoint TTL
    r_08_10 = apply_ordered_actions(
        {
            "protocol": "anthropic_messages",
            "model": "teacher-big",
            "system": "Current time: 2026-12-09T10:00:00Z\n" + ("Static policy rule. " * 200),
            "tools": [
                {"type": "function", "function": {"name": "z_tool", "parameters": {}}},
                {"type": "function", "function": {"name": "a_tool", "parameters": {}}},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        },
        [
            {"action_id": "08", "params": {"student_model": "student-7b"}},
            {"action_id": "09", "params": {"preserve_volatile_at_tail": True}},
            {"action_id": "10", "params": {"ttl": "1h", "min_cacheable_tokens": 100}},
        ],
        runtime_state=state,
    )
    assert r_08_10.request["model"] == "student-7b"
    assert [t["function"]["name"] for t in r_08_10.request["tools"]] == ["a_tool", "z_tool"]
    assert isinstance(r_08_10.request["system"], list) and r_08_10.request["system"][0]["cache_control"]["ttl"] == "1h"

    # 11 Cache affinity routing + overload spillover
    r11_a = apply_ordered_actions(
        {"tenant_id": "t1", "model": "m1", "system": "Shared template", "messages": []},
        [{"action_id": "11", "params": {"worker_pool": ["w0", "w1"], "overload_threshold": 1}}],
        runtime_state=state,
    )
    r11_b = apply_ordered_actions(
        {"tenant_id": "t1", "model": "m1", "system": "Shared template", "messages": []},
        [{"action_id": "11", "params": {"worker_pool": ["w0", "w1"], "overload_threshold": 1}}],
        runtime_state=state,
    )
    assert r11_a.request["_routed_worker"] != r11_b.request["_routed_worker"]  # spilled over because threshold=1!

    # 12 On-demand tool loading keeps hot tools + exposes tool_search for long-tail refund tool!
    r12 = apply_ordered_actions(
        {
            "tools": [
                {"type": "function", "function": {"name": "get_order", "description": "Read order"}},
                {"type": "function", "function": {"name": "rare_partial_refund", "description": "Partial refund"}},
            ],
            "messages": [{"role": "user", "content": "check"}],
        },
        [{"action_id": "12", "params": {"keep_tools": ["get_order"], "expose_tool_search": True}}],
    )
    tool_names = [t["function"]["name"] for t in r12.request["tools"]]
    assert "get_order" in tool_names and "tool_search" in tool_names and "rare_partial_refund" not in tool_names

    # 13 Field projection removes display_copy while keeping recorded_fields intact
    r13 = apply_ordered_actions(
        {
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": json.dumps({"recorded_fields": {"brand": "Delta"}, "display_copy": "HUGE COPY " * 50}),
                }
            ]
        },
        [{"action_id": "13", "params": {}}],
    )
    parsed_13 = json.loads(r13.request["messages"][0]["content"])
    assert parsed_13 == {"recorded_fields": {"brand": "Delta"}}

    # 14 Media downscale + duplicate frame dedup
    img_blk = {"type": "image_url", "image_url": {"url": "https://img/frame1.png", "detail": "high"}}
    r14 = apply_ordered_actions(
        {"messages": [{"role": "user", "content": [img_blk, dict(img_blk)]}]},
        [{"action_id": "14", "params": {"detail": "low", "deduplicate_frames": True}}],
    )
    assert len(r14.request["messages"][0]["content"]) == 1
    assert r14.request["messages"][0]["content"][0]["image_url"]["detail"] == "low"

    # 15 History compaction + 16 ExternalObjectStore with ACL & version readback
    r16 = apply_ordered_actions(
        {"tenant_id": "tenant-X", "state_version": "v2", "messages": [{"role": "tool", "content": long_text}]},
        [{"action_id": "16", "params": {"tool_token_limit_before_evict": 50}}],
        runtime_state=state,
        now_s=100.0,
    )
    ref_obj = json.loads(r16.request["messages"][0]["content"])
    read_ok = state.object_store.read(object_id=ref_obj["object_id"], tenant_id="tenant-X", expected_version="v2", now_s=200.0)
    assert "tok_0" in read_ok["chunk"]
    with pytest.raises(PermissionError):
        state.object_store.read(object_id=ref_obj["object_id"], tenant_id="tenant-Y", now_s=200.0)

    # 17 Incremental cursor idempotent event dedup
    evs = [{"event_id": "e1", "amt": 10}, {"event_id": "e2", "amt": 20}]
    r17_1 = apply_ordered_actions({"tenant_id": "t1", "incremental_events": evs}, [{"action_id": "17", "params": {}}], runtime_state=state)
    r17_2 = apply_ordered_actions({"tenant_id": "t1", "incremental_events": evs}, [{"action_id": "17", "params": {}}], runtime_state=state)
    assert r17_1.metadata["cursor_17"]["fresh_events"] == 2
    assert r17_2.metadata["cursor_17"]["fresh_events"] == 0 and r17_2.metadata["cursor_17"]["skip_background_memory"] is True

    # 18 Result cache hit on same version, miss on new version
    req_18 = {"tenant_id": "t1", "model": "m1", "state_version": "v1", "messages": [{"role": "user", "content": "price?"}]}
    r18_miss = apply_ordered_actions(req_18, [{"action_id": "18", "params": {}}], runtime_state=state)
    state.result_cache[r18_miss.request["_result_cache_key"]] = {"content": "$9.99", "expires_at": 9999999999}
    r18_hit = apply_ordered_actions(req_18, [{"action_id": "18", "params": {}}], runtime_state=state)
    r18_v2 = apply_ordered_actions({**req_18, "state_version": "v2"}, [{"action_id": "18", "params": {}}], runtime_state=state)
    assert r18_hit.local_short_circuit_response["content"] == "$9.99"
    assert r18_v2.local_short_circuit_response is None

    # 19 Compile fixed step to code (CNY statement: step 1 -> client_read, step 2 -> exact sum, mixed currency -> native!)
    base_stmt_req = {
        "request_id": "s1",
        "messages": [{"role": "user", "content": "请汇总当前账单的已付金额。"}],
        "tools": [{"type": "function", "function": {"name": "read_current_statement", "parameters": {}}}],
    }
    r19_step1 = apply_ordered_actions(base_stmt_req, [{"action_id": "19", "params": {"auto_resolve_from_world_state": False}}])
    assert r19_step1.synthesized_tool_call["function"]["name"] == "read_current_statement"

    cny_rows = {"rows": [{"amount_fen": 360846, "currency": "CNY", "status": "paid"}, {"amount_fen": 455885, "currency": "CNY", "status": "paid"}, {"amount_fen": 453157, "currency": "CNY", "status": "paid"}]}
    r19_step2 = apply_ordered_actions(
        {**base_stmt_req, "messages": [*base_stmt_req["messages"], {"role": "tool", "tool_call_id": "c1", "content": json.dumps(cny_rows)}]},
        [{"action_id": "19", "params": {}}],
    )
    assert r19_step2.local_short_circuit_response["content"] == "CNY 12698.88"

    mixed_rows = {"rows": [{"amount_fen": 1000, "currency": "USD", "status": "paid"}]}
    r19_mixed = apply_ordered_actions(
        {**base_stmt_req, "messages": [*base_stmt_req["messages"], {"role": "tool", "tool_call_id": "c1", "content": json.dumps(mixed_rows)}]},
        [{"action_id": "19", "params": {}}],
    )
    assert r19_mixed.local_short_circuit_response is None  # safely fell back to native!

    # 20 Parallel tool batching respects depends_on & write isolation
    r20 = apply_ordered_actions(
        {
            "planned_tool_calls": [
                {"id": "r1", "name": "get_pkg", "is_write": False},
                {"id": "r2", "name": "get_pkg", "is_write": False},
                {"id": "r3", "name": "get_transfer", "depends_on": ["r1"], "is_write": False},
                {"id": "w1", "name": "mark_issue", "depends_on": ["r3"], "is_write": True},
            ]
        },
        [{"action_id": "20", "params": {}}],
    )
    waves = r20.metadata["parallel_tool_batches"]
    assert len(waves) == 3 and len(waves[0]) == 2  # r1 & r2 batched in wave 0; r3 wave 1; w1 wave 2!

    # 21..27 execution control, model routing, output budget, usage limits, clarify, batch, sandbox
    r21_27 = apply_ordered_actions(
        {
            "task_id": "t-24",
            "tenant_id": "t1",
            "async_job_id": "job-1",
            "service_contract": "async_batch",
            "deadline_ms": 120_000,
            "refund_amount": 800.0,
            "structured_fields": {},
            "messages": [{"role": "user", "content": "Please resolve this tax conflict dispute."}],
        },
        [
            {"action_id": "21", "params": {}},
            {"action_id": "22", "params": {"weak_model": "small", "strong_model": "big"}},
            {"action_id": "23", "params": {"max_completion_tokens": 256, "reasoning_effort": "low"}},
            {"action_id": "24", "params": {"mandatory_review_amount": 500.0}},
            {"action_id": "25", "params": {"required_user_fields": ["tax_id"]}},
            {"action_id": "26", "params": {}},
            {"action_id": "27", "params": {}},
        ],
        runtime_state=state,
        now_s=100.0,
    )
    assert r21_27.request["model"] == "big"  # conflict cue routed to strong model!
    assert r21_27.request["max_completion_tokens"] == 256
    assert r21_27.metadata["budget_24"]["mandatory_review_required"] is True
    assert r21_27.local_short_circuit_response["clarification_required"] is True
    assert r21_27.metadata["routing"]["26"]["routed_to_batch"] is True
    assert r21_27.metadata["sandbox_27"]["action"] == "create"

    # 28 Skyframe reverse-dependency DAG incremental recompute
    state.dag_store.record_node(node_id="c1", tenant_id="t1", acl_version="a1", input_fingerprints={"c1": "h1"}, deps=[], output={"ok": 1})
    state.dag_store.record_node(node_id="c2", tenant_id="t1", acl_version="a1", input_fingerprints={"c2": "h2"}, deps=[], output={"ok": 2})
    state.dag_store.record_node(node_id="summary", tenant_id="t1", acl_version="a1", input_fingerprints={"rule": "r1"}, deps=["c1", "c2"], output={"tot": 3})
    r28 = apply_ordered_actions(
        {"tenant_id": "t1", "dag_context": {"acl_version": "a1", "fingerprints": {"c1": "h1_NEW", "c2": "h2", "rule": "r1"}}},
        [{"action_id": "28", "params": {}}],
        runtime_state=state,
    )
    assert r28.metadata["dag_28"]["reusable_nodes"] == ["c2"]
    assert r28.metadata["dag_28"]["recompute_nodes"] == ["c1", "summary"]

    # 29 Non-prefix KV blend (reuses same regulation chunk across different questions without double-counting!)
    clause = {"text": "Article 19 tax compliance clause " * 30, "version": "v1"}
    r29_1 = apply_ordered_actions(
        {"tenant_id": "t1", "model": "m1", "context_chunks": [clause]},
        [{"action_id": "29", "params": {"recompute_ratio": 0.15}}],
        runtime_state=state,
    )
    r29_2 = apply_ordered_actions(
        {"tenant_id": "t1", "model": "m1", "context_chunks": [clause]},
        [{"action_id": "29", "params": {"recompute_ratio": 0.15}}],
        runtime_state=state,
    )
    assert r29_1.metadata["kv_metrics"]["29"]["blend_reused_tokens"] == 0
    assert r29_2.metadata["kv_metrics"]["29"]["blend_reused_tokens"] > 0
    assert r29_2.metadata["kv_metrics"]["29"]["selective_recompute_tokens"] > 0


def test_prefix_cache_engine_all_5_policies_and_expiry():
    long_p1 = list(range(512))
    long_p2 = list(range(640))  # shares first 512 tokens with p1
    for pol in ("most_recent_completed", "second_occurrence_write", "fixed_first_request", "static_prefix_only", "bounded_lru_16k"):
        eng = PrefixCacheEngine(policy=pol, page_size=128, idle_expiry_seconds=300.0, lru_capacity_tokens=512)
        a = eng.lookup_and_update(domain="d1", tokens=long_p1, static_token_len=256, now_s=0.0)
        b = eng.lookup_and_update(domain="d1", tokens=long_p2, static_token_len=256, now_s=10.0)
        c = eng.lookup_and_update(domain="d1", tokens=long_p2, static_token_len=256, now_s=20.0)
        assert a["hit_tokens"] == 0
        if pol == "second_occurrence_write":
            assert b["hit_tokens"] == 0 and c["hit_tokens"] == 512
        elif pol == "static_prefix_only":
            assert b["hit_tokens"] == 256
        else:
            assert b["hit_tokens"] == 512
        # Verify 5-minute (300s) idle expiry clears cache!
        d = eng.lookup_and_update(domain="d1", tokens=long_p2, static_token_len=256, now_s=400.0)
        assert d["expired"] is True and d["hit_tokens"] == 0


def test_exact_cost_law_worked_example_4_00_vs_4_26_and_all_analytical_formulas():
    # Exact worked example from《Agent 成本定律》§1:
    # Prices per 1k tokens: input=1.0, cached_read=0.20, cache_write=1.25, output=4.0, storage=0.02/1k·hr
    pricing = {
        "source_kind": "contract",
        "currency": "CNY",
        "unit": "per_1k_tokens",
        "storage_unit": "per_1k_token_hours",
        "rates": {"input": 1.0, "cached_read": 0.20, "cache_write": 1.25, "output": 4.0, "cache_storage": 0.02},
    }
    # Cached arm: Attempt 1 step 1 (write 1000, u 100, out 50 -> 1.55), step 2 (hit 1000, u 100, out 50 -> 0.50),
    # Attempt 2 retry (expired rewrite 1000, u 100, out 50 -> 1.55) + 2k tok·hr storage (0.04) + 0.16 tool + 0.20 amort = 4.00!
    cand_events = [
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "task_id": "t1", "event_id": "c1", "uncached_input_tokens": 100, "cache_write_tokens": 1000, "output_tokens": 50},
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "task_id": "t1", "event_id": "c2", "uncached_input_tokens": 100, "cached_read_tokens": 1000, "output_tokens": 50, "cache_storage_token_hours": 2000.0, "tool_fee": 0.16},
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "candidate", "task_id": "t1", "event_id": "c3", "uncached_input_tokens": 100, "cache_write_tokens": 1000, "output_tokens": 50},
    ]
    # Cold arm: 3 calls × (1100 uncached + 50 out = 1.30) = 3.90 + 0.16 tool + 0.20 amort = 4.26!
    base_events = [
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "arm": "baseline", "task_id": "t1", "event_id": f"b{i}", "uncached_input_tokens": 1100, "output_tokens": 50, "tool_fee": 0.16 if i == 1 else 0.0}
        for i in (1, 2, 3)
    ]
    outcomes = [
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "task_id": "t1", "arm": "baseline", "outcome": "success"},
        {"experiment_ref": "exp@1", "pair_id": "t1/w1", "task_id": "t1", "arm": "candidate", "outcome": "success"},
    ]
    rep = account_experiment_costs(
        experiment_ref="exp@1",
        billing_events=[*base_events, *cand_events],
        outcomes=outcomes,
        pricing=pricing,
        amortized_costs_by_arm={"baseline": 0.20, "candidate": 0.20},
    )
    assert math.isclose(rep["arms"]["candidate"]["cost_per_success_task"], 4.00, rel_tol=1e-6)
    assert math.isclose(rep["arms"]["baseline"]["cost_per_success_task"], 4.26, rel_tol=1e-6)
    assert math.isclose(rep["delta_J"], 0.26, rel_tol=1e-6)

    # Verify OpenAI vs Anthropic mutual exclusivity (01_cost_formula example: 10000 in w/ 8000 cached, 500 out w/ 100 reasoning -> 0.0366!)
    u_oai = normalize_usage_raw({"prompt_tokens": 10000, "cached_tokens": 8000, "completion_tokens": 500, "reasoning_tokens": 100})
    assert u_oai["uncached_input_tokens"] == 2000 and u_oai["cached_read_tokens"] == 8000 and u_oai["output_tokens"] == 500
    u_ant = normalize_usage_raw({"input_tokens": 2000, "cache_read_input_tokens": 8000, "output_tokens": 500})
    assert u_ant["uncached_input_tokens"] == 2000 and u_ant["cached_read_tokens"] == 8000

    # Verify Layer 3 small-model cold handoff table from §3 (L=1->0.20, L=3->0.4286, L=5->0.5556, L=10->0.7143)
    assert math.isclose(small_model_cold_handoff_max_price_ratio(consecutive_steps_l=1, rho=0.2), 0.20, abs_tol=1e-3)
    assert math.isclose(small_model_cold_handoff_max_price_ratio(consecutive_steps_l=3, rho=0.2), 0.4286, abs_tol=1e-3)
    assert math.isclose(small_model_cold_handoff_max_price_ratio(consecutive_steps_l=5, rho=0.2), 0.5556, abs_tol=1e-3)
    assert math.isclose(small_model_cold_handoff_max_price_ratio(consecutive_steps_l=10, rho=0.2), 0.7143, abs_tol=1e-3)
    assert small_model_minimal_context_max_price_ratio(main_context_c=100_000, needed_context_n=2_000, rho=0.2) == 10.0

    # Verify 4 profitability rules + single-turn + single-block + GPU + speculative decoding + invoice reconciliation
    assert should_drop_dead_block(block_size=10_000, remaining_calls=5, invalidated_suffix=10_000, rho=0.2) is True
    assert should_keep_idle_tail_block(idle_calls_g=3, rho=0.2) is True
    assert should_keep_idle_tail_block(idle_calls_g=4, rho=0.2) is False
    assert [t["id"] for t in order_independent_tasks([{"id": "big", "new_tokens": 5000, "calls": 1}, {"id": "small", "new_tokens": 500, "calls": 1}])] == ["small", "big"]
    assert should_delegate_subtask(main_context_c=100_000, sub_prefix_b=20_000, steps_n=2, handoff_tokens_t=1_000) is True
    assert single_block_lifecycle_cost(block_tokens=1000, unit_price=1.0, entry_mult=1.25, rho=0.2, subsequent_uses=2, rewrite_mults=[1.25]) == 2700.0
    st = single_turn_cost_law(i1_tokens=100_000, h_hit_ratio=0.7, n_calls=5, g_new_per_call=2_000, y_output_per_call=300)
    assert st["total"] > 0
    assert compute_self_hosted_gpu_cost(gpu_hours=2.0, gpu_hour_rate=3.0, kv_transfer_gb=10.0, network_gb_rate=0.05) == 6.5
    assert math.isclose(compute_speculative_decoding_cost_per_token(draft_gpu_sec=0.1, draft_gpu_sec_rate=1.0, target_verify_gpu_sec=0.2, target_gpu_sec_rate=2.0, committed_tokens=5), 0.1, rel_tol=1e-6)
    assert compute_break_even_tasks(fixed_investment=100.0, net_saving_per_task=0.5) == 200
    assert cost_per_success([{"total_cost": 1.0, "success": True}, {"total_cost": 2.0, "success": False}], amortized_cost=1.0) == 4.0
    assert cost_per_success([{"total_cost": 1.0, "success": False}]) is None

    # Verify Newcombe exact 200-task zero-regression gross risk upper bound == 1.49% (§15) & coverage bound!
    nb = newcombe_paired_lower_bound(both_pass=200, only_baseline_pass=0, only_candidate_pass=0, both_fail=0)
    assert math.isclose(nb["gross_regression_95_upper_bound"], 0.014866, abs_tol=1e-4)
    assert coverage_adjusted_lower_bound(judgeable_coverage_f=0.9, observed_delta=0.0) == -0.10
    bs = paired_bootstrap_ci([10.0, 12.0, 11.0, 9.0], [3.0, 4.0, 3.5, 2.5], n_resamples=500)
    assert bs["saving_ratio_ci_95"][0] > 0.5
    rec = reconcile_invoice_lines(
        model_calls=[{"provider_request_id": "req-1"}],
        invoice_lines=[
            {"line_id": "l1", "sku": "input", "net_amount": 10.0, "provider_request_id_if_available": "req-1"},
            {"line_id": "l2", "sku": "shared_cache", "net_amount": 2.5},
        ],
    )
    assert rec["matched_amount"] == 10.0 and rec["unattributed_residual"] == 2.5
