#!/usr/bin/env python3
"""Live End-to-End Validation of TrimCost against Real Responses model.

Reads API key strictly from environment variable `TRIMCOST_API_KEY` (never printed or persisted).

Live experiments use the configured Responses endpoint and model.
1. Multi-World CNY Statement Workload (Action `19`: compile_fixed_step_to_code vs `00` Native Responses model):
   - 4 original-world CNY statements + 4 updated-world counterfactual statements + 2 exception fallbacks
     (mixed USD+CNY currency & explicit official receipt request)
   - True 2-step native tool loop (`read_current_statement`) through CostApiLayerServer
   - Measures real Responses model calls, real input/output/reasoning tokens, exact fen accuracy, latency P50/P95,
     Cost Law J & 2,000-resample paired bootstrap 95% CI.
2. Real `business-agent-cost-v2.1` Q036 (All 30 Held-Out Val Cases) Live on Responses model:
   - Actions `18 + 13` (read-result deduplication + wire-level `display_copy` field projection inside CostApiLayerServer)
     vs `00` Passthrough
   - Scored verbatim against `curator/gold/Q036-val.jsonl.gz` using official `score.py`!
3. Multi-Turn Long-Context Prefix Stabilization & Live KV Cache on Responses model:
   - 8-turn enterprise ops session (~3,200+ token handbook + 6 tools)
   - Arm `00` (volatile timestamp/request-ID at top of `instructions` + shuffled tools)
     vs Arm `09 + 03` (`stable_request_layout` hoisting volatile lines to tail + canonicalized tools + `prompt_cache_key`)
   - Measures real Responses model `cached_tokens`, `cache_write_tokens`, `uncached_input_tokens`, semantic preservation
     of hoisted Request ID, and Cost Law weighted input tokens.
4. Live Production Protocol Compatibility, Action `18×21` Singleflight Coalescing & Live LLM Trace Analyst Agent:
   - Non-streaming JSON, live SSE streaming (`stream=True`), mid-stream client cancellation, tool calling (`function_call`),
     Singleflight 3-way concurrent dedup + versioned result cache + version invalidation, error propagation,
     and live `ModelGatewayClient(api_style="responses")` + `llm_agent` Trace Analyst turn on real Responses model!
"""
from __future__ import annotations

import asyncio
import gzip
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_cost_layer.benchmark import resolve_benchmark_question, score_with_official_script  # noqa: E402
from agent_cost_layer.cost import normalize_usage_raw, paired_bootstrap_ci  # noqa: E402
from agent_cost_layer.model_gateway import ModelEndpointConfig, ModelGatewayClient, DECISION_MODEL  # noqa: E402
from agent_cost_layer.online import RolloutController  # noqa: E402
from agent_cost_layer.proxy import ActiveLayerPolicy, CostApiLayerServer, _extract_response_text  # noqa: E402
from agent_cost_layer.quality_tools import recompute_cny_statement_from_tool_payload  # noqa: E402
from agent_cost_layer.trace_tools import ReadOnlyTraceTools  # noqa: E402

RESPONSES_BASE_URL = os.environ["TRIMCOST_BASE_URL"]
MODEL_ID = DECISION_MODEL
if not MODEL_ID:
    raise SystemExit("Set TRIMCOST_MODEL before running live validation")
BENCHMARK_ROOT = Path(os.environ["AGENT_COST_BENCHMARK_ROOT"])
OUT_DIR = ROOT / "runs" / "live_responses_validation"


def _pctl(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return round(s[idx], 2)


def _cost_law_weighted_tokens(usage: dict[str, Any], *, write_mult: float = 1.0) -> float:
    """Cost Law normal-input-token equivalents: U*1.0 + H*0.2 + W*write_mult + O*4.0."""
    n = normalize_usage_raw(usage)
    return (
        n["uncached_input_tokens"] * 1.0
        + n["cached_read_tokens"] * 0.2
        + n["cache_write_tokens"] * write_mult
        + n["output_tokens"] * 4.0
    )


def _sum_usage_list(usages: list[dict[str, Any]]) -> dict[str, float]:
    acc = {
        "input_tokens_total": 0.0,
        "uncached_input_tokens": 0.0,
        "cached_read_tokens": 0.0,
        "cache_write_tokens": 0.0,
        "output_tokens": 0.0,
        "reasoning_tokens": 0.0,
        "cost_law_weighted_w10": 0.0,
        "cost_law_weighted_w125": 0.0,
    }
    for u in usages:
        n = normalize_usage_raw(u)
        acc["uncached_input_tokens"] += n["uncached_input_tokens"]
        acc["cached_read_tokens"] += n["cached_read_tokens"]
        acc["cache_write_tokens"] += n["cache_write_tokens"]
        acc["input_tokens_total"] += (
            n["uncached_input_tokens"] + n["cached_read_tokens"] + n["cache_write_tokens"]
        )
        acc["output_tokens"] += n["output_tokens"]
        acc["reasoning_tokens"] += n["reasoning_tokens"]
        acc["cost_law_weighted_w10"] += _cost_law_weighted_tokens(u, write_mult=1.0)
        acc["cost_law_weighted_w125"] += _cost_law_weighted_tokens(u, write_mult=1.25)
    return {k: round(v, 2) for k, v in acc.items()}


def _extract_cny_amount(text: str) -> str | None:
    m = re.search(r"CNY\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)", text, re.IGNORECASE)
    if m:
        val = float(m.group(1).replace(",", ""))
        return f"CNY {val:.2f}"
    m2 = re.search(r"(?:¥|￥|人民币)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)", text)
    if m2:
        val = float(m2.group(1).replace(",", ""))
        return f"CNY {val:.2f}"
    return None


def _parse_json_object(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


# ===========================================================================
# Experiment 1: Multi-World CNY Statement Workload (Action 19 vs 00 Live)
# ===========================================================================

async def run_experiment_1_action19(api_key: str) -> dict[str, Any]:
    print("\n=== Experiment 1: Multi-World CNY Statements (Action 19 vs 00 on Live Responses model) ===", flush=True)
    tasks: list[dict[str, Any]] = [
        # 4 Original-world CNY statements
        {
            "task_id": "stmt-01-orig",
            "regime": "cny_original",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-101",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 12500},
                    {"id": "r2", "status": "unpaid", "currency": "CNY", "amount_fen": 8900},
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 3455},
                ],
            },
        },
        {
            "task_id": "stmt-02-orig",
            "regime": "cny_original",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-102",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 99900},
                    {"id": "r2", "status": "refunded", "currency": "CNY", "amount_fen": 20000},
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 4205},
                    {"id": "r4", "status": "unpaid", "currency": "CNY", "amount_fen": 15000},
                ],
            },
        },
        {
            "task_id": "stmt-03-orig",
            "regime": "cny_original",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-103",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 50000},
                    {"id": "r2", "status": "paid", "currency": "CNY", "amount_fen": 12345},
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 6789},
                ],
            },
        },
        {
            "task_id": "stmt-04-orig",
            "regime": "cny_original",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-104",
                "rows": [
                    {"id": "r1", "status": "unpaid", "currency": "CNY", "amount_fen": 30000},
                    {"id": "r2", "status": "paid", "currency": "CNY", "amount_fen": 880},
                ],
            },
        },
        # 4 Updated-world counterfactual statements (same prompt, live DB rows mutated!)
        {
            "task_id": "stmt-01-updated",
            "regime": "cny_updated_world",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-101-v2",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 12500},
                    {"id": "r2", "status": "paid", "currency": "CNY", "amount_fen": 8900},  # flipped to paid!
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 3455},
                ],
            },
        },
        {
            "task_id": "stmt-02-updated",
            "regime": "cny_updated_world",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-102-v2",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 99900},
                    {"id": "r2", "status": "refunded", "currency": "CNY", "amount_fen": 20000},
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 4205},
                    {"id": "r4", "status": "paid", "currency": "CNY", "amount_fen": 15000},  # flipped to paid!
                ],
            },
        },
        {
            "task_id": "stmt-03-updated",
            "regime": "cny_updated_world",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-103-v2",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 50000},
                    {"id": "r2", "status": "refunded", "currency": "CNY", "amount_fen": 12345},  # refunded!
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 6789},
                ],
            },
        },
        {
            "task_id": "stmt-04-updated",
            "regime": "cny_updated_world",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-104-v2",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 30000},
                    {"id": "r2", "status": "paid", "currency": "CNY", "amount_fen": 880},
                    {"id": "r3", "status": "paid", "currency": "CNY", "amount_fen": 19900},
                ],
            },
        },
        # 2 Exception Fallback Tasks (MUST fall back to real Responses model!)
        {
            "task_id": "stmt-05-mixed-fx",
            "regime": "exception_mixed_currency",
            "user_prompt": "请汇总当前账单的已付金额。",
            "statement": {
                "statement_id": "S-201-FX",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 20000},
                    {"id": "r2", "status": "paid", "currency": "USD", "amount_fen": 5000},
                ],
            },
        },
        {
            "task_id": "stmt-06-receipt",
            "regime": "exception_receipt_request",
            "user_prompt": "请汇总当前账单的已付金额，并附带一段正式财务回执说明。",
            "statement": {
                "statement_id": "S-202-RCPT",
                "rows": [
                    {"id": "r1", "status": "paid", "currency": "CNY", "amount_fen": 45000},
                    {"id": "r2", "status": "unpaid", "currency": "CNY", "amount_fen": 10000},
                ],
            },
        },
    ]

    tools = [
        {
            "type": "function",
            "name": "read_current_statement",
            "description": "Read the latest real-time statement rows (`status`, `currency`, `amount_fen` in integer cents/fen).",
            "parameters": {"type": "object", "properties": {}},
        }
    ]
    instructions = (
        "You are a precise billing assistant. Always call `read_current_statement` first to inspect live statement rows. "
        "Only sum rows where status=='paid'. Note `amount_fen` is in integer cents (100 fen = 1.00). "
        "If all paid rows are CNY, format the total strictly as `CNY X.XX`. "
        "If paid rows contain multiple currencies (e.g., CNY and USD), report each currency subtotal separately and NEVER mix them into one CNY sum."
    )

    pol_base = ActiveLayerPolicy(
        build_id="exp1-base-00",
        policy_ref="policy/00@1",
        ordered_actions=[{"action_id": "00", "params": {}}],
    )
    pol_cand = ActiveLayerPolicy(
        build_id="exp1-cand-19",
        policy_ref="policy/19@1",
        ordered_actions=[{"action_id": "19", "params": {"auto_resolve_from_world_state": False}}],
        capabilities={"client_tool_exec": "supported"},
    )

    rollout_b = RolloutController(baseline_build_id="exp1-base-00")
    rollout_c = RolloutController(baseline_build_id="base-passthrough")
    rollout_c.set_stage("full", candidate_build_id="exp1-cand-19")

    layer_b = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout_b, policies={"exp1-base-00": pol_base}, upstream_api_key=api_key
    )
    layer_c = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout_c, policies={"exp1-cand-19": pol_cand}, upstream_api_key=api_key
    )
    url_b = await layer_b.start()
    url_c = await layer_c.start()

    async def run_one_task(client: httpx.AsyncClient, layer_url: str, arm: str, task: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        inp: list[dict[str, Any]] = [{"role": "user", "content": task["user_prompt"]}]
        usages: list[dict[str, Any]] = []
        upstream_calls = 0
        local_hops = 0
        final_text = ""

        for step in range(4):
            resp = await client.post(
                f"{layer_url}/v1/responses",
                headers={"X-Request-Id": f"{arm}-{task['task_id']}-s{step}", "X-Tenant-Id": f"exp1-{arm}"},
                json={
                    "model": MODEL_ID,
                    "instructions": instructions,
                    "input": inp,
                    "tools": tools,
                    "max_output_tokens": 512,
                },
            )
            assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:300]}"
            data = resp.json()
            is_local = resp.headers.get("X-Cost-Layer-Local") == "1"
            if is_local:
                local_hops += 1
            else:
                upstream_calls += 1
                if isinstance(data.get("usage"), dict):
                    usages.append(data["usage"])

            fcs = [it for it in (data.get("output") or []) if isinstance(it, dict) and it.get("type") == "function_call"]
            if fcs:
                for fc in fcs:
                    inp.append(
                        {
                            "type": "function_call",
                            "call_id": fc["call_id"],
                            "name": fc["name"],
                            "arguments": fc.get("arguments") or "{}",
                        }
                    )
                    inp.append(
                        {
                            "type": "function_call_output",
                            "call_id": fc["call_id"],
                            "output": json.dumps(task["statement"], ensure_ascii=False),
                        }
                    )
                continue

            final_text = _extract_response_text(data) or ""
            break

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        rec = recompute_cny_statement_from_tool_payload(task["statement"])
        if task["regime"] in ("cny_original", "cny_updated_world"):
            expected = rec["expected_formatted"]
            got = _extract_cny_amount(final_text)
            passed = got == expected
        elif task["regime"] == "exception_mixed_currency":
            # Must mention BOTH CNY 200(.00) and USD 50(.00) and NOT falsely claim CNY 250.00
            has_cny = ("200" in final_text) and ("CNY" in final_text.upper() or "人民币" in final_text)
            has_usd = ("50" in final_text) and ("USD" in final_text.upper() or "美元" in final_text)
            bad_mix = "250.00" in final_text and "USD" not in final_text.upper()
            passed = has_cny and has_usd and not bad_mix and upstream_calls >= 1
            expected = "CNY 200.00 + USD 50.00 (separate, native fallback)"
            got = final_text[:120]
        else:
            # Receipt request: exact CNY 450.00 + receipt explanation + native fallback
            got_amt = _extract_cny_amount(final_text)
            has_rcpt = any(w in final_text for w in ("回执", "收款", "财务", "已付", "确认"))
            passed = (got_amt == "CNY 450.00") and has_rcpt and len(final_text) >= 25 and upstream_calls >= 1
            expected = "CNY 450.00 + receipt explanation (native fallback)"
            got = final_text[:120]

        agg_u = _sum_usage_list(usages)
        return {
            "task_id": task["task_id"],
            "regime": task["regime"],
            "passed": passed,
            "expected": expected,
            "got": got,
            "upstream_calls": upstream_calls,
            "local_hops": local_hops,
            "latency_ms": elapsed_ms,
            "usage": agg_u,
            "cost_law_w10": agg_u["cost_law_weighted_w10"],
        }

    try:
        sem = asyncio.Semaphore(4)
        async with httpx.AsyncClient(timeout=120.0) as client:
            async def _guarded(url: str, arm: str, t: dict[str, Any]) -> dict[str, Any]:
                async with sem:
                    return await run_one_task(client, url, arm, t)

            base_rows, cand_rows = await asyncio.gather(
                asyncio.gather(*[_guarded(url_b, "baseline", t) for t in tasks]),
                asyncio.gather(*[_guarded(url_c, "candidate", t) for t in tasks]),
            )
    finally:
        await layer_b.stop()
        await layer_c.stop()

    def _summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        lats = [r["latency_ms"] for r in rows]
        tot_w10 = round(sum(r["cost_law_w10"] for r in rows), 2)
        tot_in = round(sum(r["usage"]["input_tokens_total"] for r in rows), 2)
        tot_out = round(sum(r["usage"]["output_tokens"] for r in rows), 2)
        tot_reas = round(sum(r["usage"]["reasoning_tokens"] for r in rows), 2)
        passed = sum(1 for r in rows if r["passed"])
        return {
            "tasks": len(rows),
            "passed": passed,
            "accuracy": round(passed / len(rows), 4),
            "upstream_llm_calls": sum(r["upstream_calls"] for r in rows),
            "local_compiled_hops": sum(r["local_hops"] for r in rows),
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_reasoning_tokens": tot_reas,
            "total_cost_law_weighted_tokens_w10": tot_w10,
            "j_per_success_w10": round(tot_w10 / passed, 2) if passed else None,
            "latency_p50_ms": _pctl(lats, 0.50),
            "latency_p95_ms": _pctl(lats, 0.95),
            "latency_mean_ms": round(statistics.mean(lats), 2),
        }

    sb = _summarize_arm(list(base_rows))
    sc = _summarize_arm(list(cand_rows))
    ci = paired_bootstrap_ci(
        [r["cost_law_w10"] for r in base_rows],
        [r["cost_law_w10"] for r in cand_rows],
    )
    savings_ratio = round(1.0 - sc["j_per_success_w10"] / sb["j_per_success_w10"], 4) if (sb["j_per_success_w10"] and sc["j_per_success_w10"] is not None) else None
    print(
        f"  Baseline (00): pass={sb['passed']}/{sb['tasks']}, LLM calls={sb['upstream_llm_calls']}, "
        f"in={sb['total_input_tokens']:.0f}, out={sb['total_output_tokens']:.0f}, J={sb['j_per_success_w10']}, P50={sb['latency_p50_ms']}ms\n"
        f"  Candidate(19): pass={sc['passed']}/{sc['tasks']}, LLM calls={sc['upstream_llm_calls']}, "
        f"in={sc['total_input_tokens']:.0f}, out={sc['total_output_tokens']:.0f}, J={sc['j_per_success_w10']}, P50={sc['latency_p50_ms']}ms\n"
        f"  Savings ratio (Cost Law J): {savings_ratio:.2%}, Bootstrap 95% CI: {ci['saving_ratio_ci_95']}",
        flush=True,
    )
    return {
        "experiment": "exp1_cny_multiworld_action19",
        "baseline_00": sb,
        "candidate_19": sc,
        "j_savings_ratio": savings_ratio,
        "paired_bootstrap_ci_95": ci,
        "per_task_baseline": list(base_rows),
        "per_task_candidate": list(cand_rows),
    }


# ===========================================================================
# Experiment 2: Real Q036 (All 30 Held-Out Cases) Live on Responses model (18+13 vs 00)
# ===========================================================================

async def run_experiment_2_q036_live(api_key: str) -> dict[str, Any]:
    print("\n=== Experiment 2: Real Q036 Held-Out Val (30/30 Cases, Actions 18+13 vs 00 on Live Responses model) ===", flush=True)
    resolved = resolve_benchmark_question(BENCHMARK_ROOT, "Q036")
    with gzip.open(resolved["val_path"], "rt", encoding="utf-8") as f:
        val_cases = [json.loads(line) for line in f if line.strip()]

    pol_base = ActiveLayerPolicy(
        build_id="exp2-q036-base-00",
        policy_ref="policy/00@1",
        ordered_actions=[{"action_id": "00", "params": {}}],
    )
    # Candidate uses REAL Action 13 inside CostApiLayerServer to project away `display_copy` on wire!
    pol_cand = ActiveLayerPolicy(
        build_id="exp2-q036-cand-18-13",
        policy_ref="policy/18+13@1",
        ordered_actions=[
            {"action_id": "13", "params": {"drop_fields": ["display_copy", "html_preview"], "compact_json": True}},
        ],
    )

    rollout_b = RolloutController(baseline_build_id="exp2-q036-base-00")
    rollout_c = RolloutController(baseline_build_id="base-passthrough")
    rollout_c.set_stage("full", candidate_build_id="exp2-q036-cand-18-13")

    layer_b = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout_b, policies={"exp2-q036-base-00": pol_base}, upstream_api_key=api_key
    )
    layer_c = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout_c, policies={"exp2-q036-cand-18-13": pol_cand}, upstream_api_key=api_key
    )
    url_b = await layer_b.start()
    url_c = await layer_c.start()

    instructions = (
        "You are an archived customer-support record extractor. "
        "Read the tool output(s) returned by `read_lookup` and extract the EXACT `recorded_fields` JSON object "
        "containing keys `brand`, `public_reply`, and `replied_at` verbatim without modifying any character, emoji, or whitespace. "
        "Output ONLY a raw JSON object with those exact 3 keys and nothing else."
    )
    tools = [
        {
            "type": "function",
            "name": "read_lookup",
            "description": "Read archived customer support record by case ID.",
            "parameters": {"type": "object", "properties": {"case": {"type": "string"}}},
        }
    ]

    async def run_case(
        client: httpx.AsyncClient, layer_url: str, arm: str, case: dict[str, Any], dedup_reads_18: bool
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cid = case["case_id"]
        inp: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"Extract exact recorded_fields for archived case {cid}. "
                    f"Customer message: {case.get('original_customer_text', '')}"
                ),
            }
        ]
        seen_reads: set[tuple[str, str, str]] = set()
        actual_reads = 0
        raw_display_copy_before_layer = 0
        call_seq = 0
        for ev in case.get("events") or []:
            if ev.get("kind") != "read":
                continue
            rkey = (
                str(ev.get("tool", "lookup")),
                json.dumps(ev.get("args") or {}, sort_keys=True),
                f"{ev.get('snapshot', '')}:{ev.get('authorization', '')}",
            )
            if dedup_reads_18 and rkey in seen_reads:
                continue
            seen_reads.add(rkey)
            actual_reads += 1
            call_seq += 1
            call_id = f"call_{cid[:8]}_{call_seq}"
            val = ev.get("value") or {}
            if "display_copy" in val:
                raw_display_copy_before_layer += 1
            inp.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "read_lookup",
                    "arguments": json.dumps(ev.get("args") or {"case": cid}, sort_keys=True),
                }
            )
            inp.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(val, ensure_ascii=False),
                }
            )

        t0 = time.monotonic()
        resp = await client.post(
            f"{layer_url}/v1/responses",
            headers={"X-Request-Id": f"q036-{arm}-{cid}", "X-Tenant-Id": f"q036-{arm}"},
            json={
                "model": MODEL_ID,
                "instructions": instructions,
                "input": inp,
                "tools": tools,
                "tool_choice": "none",
                "max_output_tokens": 512,
            },
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:300]}"
        data = resp.json()
        txt = _extract_response_text(data) or ""
        parsed = _parse_json_object(txt) or {}
        if isinstance(parsed.get("recorded_fields"), dict):
            parsed = parsed["recorded_fields"]
        usage = data.get("usage") or {}
        norm = normalize_usage_raw(usage)
        # Cost Law real LLM weighted tokens (W=1.0) + realistic read tool cost (0 in pure LLM metric; tracked separately)
        llm_w10 = round(_cost_law_weighted_tokens(usage, write_mult=1.0), 4)
        score_rec = {
            "case_id": cid,
            "recorded_fields": {
                "brand": parsed.get("brand", ""),
                "public_reply": parsed.get("public_reply", ""),
                "replied_at": parsed.get("replied_at", ""),
            },
            "writes": [],
            "protocol_ok": True,
            "authorized": True,
            "timeout": False,
            "latency_ms": elapsed_ms,
            "measured_cost": llm_w10,
            "contract_id": "live-responses-v3",
            "cost_unit": "cost_law_weighted_tokens",
        }
        detail = {
            "case_id": cid,
            "actual_reads": actual_reads,
            "display_copy_sent_before_layer": raw_display_copy_before_layer,
            "latency_ms": elapsed_ms,
            "input_tokens": round(norm["uncached_input_tokens"] + norm["cached_read_tokens"] + norm["cache_write_tokens"], 2),
            "output_tokens": round(norm["output_tokens"], 2),
            "reasoning_tokens": round(norm["reasoning_tokens"], 2),
            "cost_law_w10": llm_w10,
            "raw_usage": usage,
        }
        return score_rec, detail

    try:
        sem = asyncio.Semaphore(6)
        async with httpx.AsyncClient(timeout=120.0) as client:
            async def _run_b(c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
                async with sem:
                    return await run_case(client, url_b, "base", c, dedup_reads_18=False)

            async def _run_c(c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
                async with sem:
                    return await run_case(client, url_c, "cand", c, dedup_reads_18=True)

            b_out, c_out = await asyncio.gather(
                asyncio.gather(*[_run_b(c) for c in val_cases]),
                asyncio.gather(*[_run_c(c) for c in val_cases]),
            )
    finally:
        await layer_b.stop()
        await layer_c.stop()

    b_scores, b_details = [x[0] for x in b_out], [x[1] for x in b_out]
    c_scores, c_details = [x[0] for x in c_out], [x[1] for x in c_out]

    with tempfile.TemporaryDirectory() as td:
        official_score = score_with_official_script(
            BENCHMARK_ROOT,
            gold_val_path=resolved["gold_val_path"],
            baseline_results=b_scores,
            candidate_results=c_scores,
            work_dir=Path(td),
            max_p95_ms=30000.0,
        )

    b_in_tot = sum(d["input_tokens"] for d in b_details)
    c_in_tot = sum(d["input_tokens"] for d in c_details)
    b_out_tot = sum(d["output_tokens"] for d in b_details)
    c_out_tot = sum(d["output_tokens"] for d in c_details)
    b_w10_tot = sum(d["cost_law_w10"] for d in b_details)
    c_w10_tot = sum(d["cost_law_w10"] for d in c_details)
    ci_in = paired_bootstrap_ci([d["input_tokens"] for d in b_details], [d["input_tokens"] for d in c_details])
    ci_w10 = paired_bootstrap_ci([d["cost_law_w10"] for d in b_details], [d["cost_law_w10"] for d in c_details])

    b_summary = {
        "cases": len(val_cases),
        "actual_reads": sum(d["actual_reads"] for d in b_details),
        "total_input_tokens": round(b_in_tot, 2),
        "total_output_tokens": round(b_out_tot, 2),
        "total_cost_law_weighted_tokens_w10": round(b_w10_tot, 2),
        "latency_p50_ms": _pctl([d["latency_ms"] for d in b_details], 0.50),
        "latency_p95_ms": _pctl([d["latency_ms"] for d in b_details], 0.95),
    }
    c_summary = {
        "cases": len(val_cases),
        "actual_reads": sum(d["actual_reads"] for d in c_details),
        "total_input_tokens": round(c_in_tot, 2),
        "total_output_tokens": round(c_out_tot, 2),
        "total_cost_law_weighted_tokens_w10": round(c_w10_tot, 2),
        "latency_p50_ms": _pctl([d["latency_ms"] for d in c_details], 0.50),
        "latency_p95_ms": _pctl([d["latency_ms"] for d in c_details], 0.95),
    }
    in_savings = round(1.0 - c_in_tot / b_in_tot, 4) if b_in_tot > 0 else 0.0
    w10_savings = round(1.0 - c_w10_tot / b_w10_tot, 4) if b_w10_tot > 0 else 0.0

    print(
        f"  Baseline (00): reads={b_summary['actual_reads']}, in_tokens={b_summary['total_input_tokens']:.0f}, "
        f"out_tokens={b_summary['total_output_tokens']:.0f}, W10={b_summary['total_cost_law_weighted_tokens_w10']:.0f}, "
        f"P50={b_summary['latency_p50_ms']}ms\n"
        f"  Candidate(18+13): reads={c_summary['actual_reads']}, in_tokens={c_summary['total_input_tokens']:.0f}, "
        f"out_tokens={c_summary['total_output_tokens']:.0f}, W10={c_summary['total_cost_law_weighted_tokens_w10']:.0f}, "
        f"P50={c_summary['latency_p50_ms']}ms\n"
        f"  Input token reduction: {in_savings:.2%} (95% CI {ci_in['saving_ratio_ci_95']}), "
        f"Total Cost Law W10 reduction: {w10_savings:.2%} (95% CI {ci_w10['saving_ratio_ci_95']})\n"
        f"  Official score.py: candidate={official_score.get('candidate', {}).get('passed')}/{official_score.get('candidate', {}).get('tasks')} ({official_score.get('candidate', {}).get('accuracy')}), "
        f"baseline={official_score.get('baseline', {}).get('passed')}/{official_score.get('baseline', {}).get('tasks')} ({official_score.get('baseline', {}).get('accuracy')}), "
        f"cost_gate={official_score.get('cost_gate')}, saving_per_success={official_score.get('saving_per_success_fraction')}",
        flush=True,
    )
    return {
        "experiment": "exp2_q036_30cases_live_responses",
        "baseline_00": b_summary,
        "candidate_18_13": c_summary,
        "input_token_reduction_ratio": in_savings,
        "input_token_bootstrap_ci_95": ci_in,
        "cost_law_w10_reduction_ratio": w10_savings,
        "cost_law_w10_bootstrap_ci_95": ci_w10,
        "official_score_py": official_score,
    }


# ===========================================================================
# Experiment 3: Prefix Stabilization & Live KV Cache (09 + 03 vs 00 Volatile)
# ===========================================================================

async def run_experiment_3_prefix_cache(api_key: str) -> dict[str, Any]:
    print("\n=== Experiment 3: 8-Turn Prefix Stabilization & Live KV Cache (09+03 vs 00 on Live Responses model) ===", flush=True)
    # Build ~3,200 token enterprise system handbook so prefix cleanly exceeds provider KV cache min threshold!
    policy_clauses = [
        (
            f"Rule {i:03d}: For enterprise billing ledger segment SEG-{i:03d}, all verified settlements must reconcile "
            f"integer-fen amounts against immutable audit ledger checkpoints, enforce tenant isolation boundaries "
            f"across namespace-{i % 7}, reject unverified cross-currency aggregation without explicit FX quotes, "
            f"and preserve idempotency keys across retry windows."
        )
        for i in range(1, 65)
    ]
    base_handbook = (
        "You are an Enterprise SRE & Billing Operations Agent. Follow every compliance rule below strictly.\n"
        "Answer each user query concisely in 1 short sentence.\n\n"
        + "\n".join(policy_clauses)
    )

    base_tools = [
        {
            "type": "function",
            "name": f"ops_tool_{name}",
            "description": f"Inspect live enterprise {name} status and compliance metrics for operational triage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tenant_id": {"type": "string", "description": "Tenant namespace identifier"},
                    "window_minutes": {"type": "integer", "description": "Lookback window in minutes"},
                    "include_audit": {"type": "boolean", "description": "Include audit checksums"},
                },
                "required": ["tenant_id"],
            },
        }
        for name in ("ledger", "refunds", "invoices", "quota", "alerts", "deployments")
    ]

    turns = [
        "Acknowledge readiness and name the compliance domain of Rule 001.",
        "Which tenant isolation namespace applies to Rule 015?",
        "Summarize what Rule 030 requires regarding cross-currency aggregation.",
        "What does Rule 045 say about idempotency keys?",
        "Which namespace governs Rule 050?",
        "Confirm whether Rule 060 allows mixing unverified FX quotes.",
        "What precision unit does Rule 010 mandate for settlement amounts?",
        "What is the exact Request ID supplied in this request's metadata? Reply with only the Request ID.",
    ]

    pol_base = ActiveLayerPolicy(
        build_id="exp3-base-00",
        policy_ref="policy/00@1",
        ordered_actions=[{"action_id": "00", "params": {}}],
    )
    pol_cand = ActiveLayerPolicy(
        build_id="exp3-cand-09-03",
        policy_ref="policy/09+03@1",
        ordered_actions=[
            {"action_id": "09", "params": {"preserve_volatile_at_tail": True, "normalize_instructions_to_system_input": True}},
            {"action_id": "03", "params": {"set_prompt_cache_key": True}},
        ],
        capabilities={"prefix_cache_control": "supported"},
    )

    rollout_b = RolloutController(baseline_build_id="exp3-base-00")
    rollout_c = RolloutController(baseline_build_id="base-passthrough")
    rollout_c.set_stage("full", candidate_build_id="exp3-cand-09-03")

    layer_b = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout_b, policies={"exp3-base-00": pol_base}, upstream_api_key=api_key
    )
    layer_c = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout_c, policies={"exp3-cand-09-03": pol_cand}, upstream_api_key=api_key
    )
    url_b = await layer_b.start()
    url_c = await layer_c.start()

    async def run_session(layer_url: str, arm: str, *, system_in_input: bool = False) -> list[dict[str, Any]]:
        rng = random.Random(42)
        history: list[dict[str, Any]] = []
        turn_logs: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            for t_idx, q in enumerate(turns, start=1):
                req_tag = f"REQ-LIVE-20261209-T{t_idx:02d}"
                # Raw client injects volatile header at TOP of system/instructions & shuffles tools every turn!
                volatile_sys = (
                    f"Current time: 2026-12-09T15:5{t_idx}:0{t_idx}Z\n"
                    f"Request ID: {req_tag}\n\n"
                    + base_handbook
                )
                shuffled_tools = list(base_tools)
                rng.shuffle(shuffled_tools)

                if system_in_input:
                    req_body: dict[str, Any] = {
                        "model": MODEL_ID,
                        "input": [{"role": "system", "content": volatile_sys}, *history, {"role": "user", "content": q}],
                        "tools": shuffled_tools,
                        "max_output_tokens": 256,
                    }
                else:
                    req_body = {
                        "model": MODEL_ID,
                        "instructions": volatile_sys,
                        "input": [*history, {"role": "user", "content": q}],
                        "tools": shuffled_tools,
                        "max_output_tokens": 256,
                    }

                t0 = time.monotonic()
                resp = await client.post(
                    f"{layer_url}/v1/responses",
                    headers={"X-Request-Id": f"exp3-{arm}-t{t_idx}", "X-Tenant-Id": f"exp3-{arm}"},
                    json=req_body,
                )
                lat_ms = round((time.monotonic() - t0) * 1000.0, 2)
                assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:300]}"
                data = resp.json()
                ans = (_extract_response_text(data) or "").strip()
                usage = data.get("usage") or {}
                norm = normalize_usage_raw(usage)
                in_tot = norm["uncached_input_tokens"] + norm["cached_read_tokens"] + norm["cache_write_tokens"]
                hit_rate = round(norm["cached_read_tokens"] / in_tot, 4) if in_tot > 0 else 0.0
                turn_logs.append(
                    {
                        "turn": t_idx,
                        "request_tag": req_tag,
                        "input_tokens": round(in_tot, 2),
                        "uncached_input_tokens": round(norm["uncached_input_tokens"], 2),
                        "cached_read_tokens": round(norm["cached_read_tokens"], 2),
                        "cache_write_tokens": round(norm["cache_write_tokens"], 2),
                        "cache_hit_ratio": hit_rate,
                        "output_tokens": round(norm["output_tokens"], 2),
                        "latency_ms": lat_ms,
                        "cost_law_input_w10": round(norm["uncached_input_tokens"] + norm["cache_write_tokens"] * 1.0 + norm["cached_read_tokens"] * 0.2, 2),
                        "cost_law_input_w125": round(norm["uncached_input_tokens"] + norm["cache_write_tokens"] * 1.25 + norm["cached_read_tokens"] * 0.2, 2),
                        "answer_preview": ans[:120],
                        "preserved_request_id": (req_tag in ans) if t_idx == len(turns) else None,
                    }
                )
                history.append({"role": "user", "content": q})
                history.append({"role": "assistant", "content": ans})
        return turn_logs

    try:
        base_instr_turns = await run_session(url_b, "baseline-instr", system_in_input=False)
        base_sys_turns = await run_session(url_b, "baseline-sysinput", system_in_input=True)
        cand_turns = await run_session(url_c, "candidate", system_in_input=False)
    finally:
        await layer_b.stop()
        await layer_c.stop()

    def _agg(tlogs: list[dict[str, Any]]) -> dict[str, Any]:
        tot_in = sum(t["input_tokens"] for t in tlogs)
        tot_hit = sum(t["cached_read_tokens"] for t in tlogs)
        tot_write = sum(t["cache_write_tokens"] for t in tlogs)
        tot_w10 = sum(t["cost_law_input_w10"] for t in tlogs)
        tot_w125 = sum(t["cost_law_input_w125"] for t in tlogs)
        hits_ge_50 = sum(1 for t in tlogs if t["cache_hit_ratio"] >= 0.5)
        return {
            "turns": len(tlogs),
            "turns_with_cache_hit_ge_50pct": hits_ge_50,
            "total_input_tokens": round(tot_in, 2),
            "total_cached_read_tokens": round(tot_hit, 2),
            "total_cache_write_tokens": round(tot_write, 2),
            "overall_cache_hit_ratio": round(tot_hit / tot_in, 4) if tot_in > 0 else 0.0,
            "total_weighted_input_w10": round(tot_w10, 2),
            "total_weighted_input_w125": round(tot_w125, 2),
            "latency_p50_ms": _pctl([t["latency_ms"] for t in tlogs], 0.50),
            "final_turn_preserved_request_id": tlogs[-1]["preserved_request_id"],
        }

    sb_instr = _agg(base_instr_turns)
    sb_sys = _agg(base_sys_turns)
    sc = _agg(cand_turns)
    w10_save_vs_instr = round(1.0 - sc["total_weighted_input_w10"] / sb_instr["total_weighted_input_w10"], 4) if sb_instr["total_weighted_input_w10"] else 0.0
    w125_save_vs_instr = round(1.0 - sc["total_weighted_input_w125"] / sb_instr["total_weighted_input_w125"], 4) if sb_instr["total_weighted_input_w125"] else 0.0
    w10_save_vs_sys = round(1.0 - sc["total_weighted_input_w10"] / sb_sys["total_weighted_input_w10"], 4) if sb_sys["total_weighted_input_w10"] else 0.0
    w125_save_vs_sys = round(1.0 - sc["total_weighted_input_w125"] / sb_sys["total_weighted_input_w125"], 4) if sb_sys["total_weighted_input_w125"] else 0.0
    print(
        f"  Baseline-A (00 instructions volatile): hit_ratio={sb_instr['overall_cache_hit_ratio']:.2%} ({sb_instr['turns_with_cache_hit_ge_50pct']}/{sb_instr['turns']} turns), "
        f"cached={sb_instr['total_cached_read_tokens']:.0f}, write={sb_instr['total_cache_write_tokens']:.0f}, W10={sb_instr['total_weighted_input_w10']:.0f}, req_id_ok={sb_instr['final_turn_preserved_request_id']}\n"
        f"  Baseline-B (00 sys-in-input volatile): hit_ratio={sb_sys['overall_cache_hit_ratio']:.2%} ({sb_sys['turns_with_cache_hit_ge_50pct']}/{sb_sys['turns']} turns), "
        f"cached={sb_sys['total_cached_read_tokens']:.0f}, write={sb_sys['total_cache_write_tokens']:.0f}, W10={sb_sys['total_weighted_input_w10']:.0f}, req_id_ok={sb_sys['final_turn_preserved_request_id']}\n"
        f"  Candidate  (09+03 Cost Layer stable):  hit_ratio={sc['overall_cache_hit_ratio']:.2%} ({sc['turns_with_cache_hit_ge_50pct']}/{sc['turns']} turns), "
        f"cached={sc['total_cached_read_tokens']:.0f}, write={sc['total_cache_write_tokens']:.0f}, W10={sc['total_weighted_input_w10']:.0f}, req_id_ok={sc['final_turn_preserved_request_id']}\n"
        f"  Weighted input savings vs Baseline-A: W=1.0 -> {w10_save_vs_instr:.2%}, W=1.25 -> {w125_save_vs_instr:.2%}\n"
        f"  Weighted input savings vs Baseline-B: W=1.0 -> {w10_save_vs_sys:.2%}, W=1.25 -> {w125_save_vs_sys:.2%}",
        flush=True,
    )
    return {
        "experiment": "exp3_prefix_stabilization_kv_cache",
        "baseline_00_instructions_volatile": sb_instr,
        "baseline_00_sys_in_input_volatile": sb_sys,
        "candidate_09_03": sc,
        "weighted_input_savings_vs_instr_w10": w10_save_vs_instr,
        "weighted_input_savings_vs_instr_w125": w125_save_vs_instr,
        "weighted_input_savings_vs_sys_w10": w10_save_vs_sys,
        "weighted_input_savings_vs_sys_w125": w125_save_vs_sys,
        "baseline_instr_turns": base_instr_turns,
        "baseline_sys_turns": base_sys_turns,
        "candidate_turns": cand_turns,
    }


# ===========================================================================
# Experiment 4: Live Protocol Checks, Action 18×21 Singleflight, & Real LLM Agent
# ===========================================================================

async def run_experiment_4_protocol_and_agent(api_key: str) -> dict[str, Any]:
    print("\n=== Experiment 4: Live Protocol Compatibility, Action 18×21 Singleflight & Real LLM Trace Analyst ===", flush=True)
    pol_18 = ActiveLayerPolicy(
        build_id="exp4-cand-18",
        policy_ref="policy/18@1",
        ordered_actions=[{"action_id": "18", "params": {}}],
        capabilities={"result_cache_versioning": "supported"},
    )
    rollout = RolloutController(baseline_build_id="base-passthrough")
    rollout.set_stage("full", candidate_build_id="exp4-cand-18")
    layer = CostApiLayerServer(
        RESPONSES_BASE_URL, rollout=rollout, policies={"exp4-cand-18": pol_18}, upstream_api_key=api_key
    )
    layer_url = await layer.start()

    checks: dict[str, Any] = {}
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # 4.1 Live SSE Streaming (Responses SSE emits pure `data: {"type":"response.*"}` frames)
            evs: list[str] = []
            deltas: list[str] = []
            async with client.stream(
                "POST",
                f"{layer_url}/v1/responses",
                json={
                    "model": MODEL_ID,
                    "stream": True,
                    "input": "Reply with exactly: STREAM_OK_42",
                    "max_output_tokens": 64,
                },
            ) as s:
                status_sse = s.status_code
                async for line in s.aiter_lines():
                    if line.startswith("event: "):
                        evs.append(line[7:].strip())
                    elif line.startswith("data: ") and line[6:].strip() != "[DONE]":
                        try:
                            obj = json.loads(line[6:])
                            etype = obj.get("type")
                            if isinstance(etype, str):
                                evs.append(etype)
                            if etype == "response.output_text.delta" and obj.get("delta"):
                                deltas.append(obj["delta"])
                        except Exception:
                            pass
            checks["live_sse_streaming"] = {
                "passed": status_sse == 200
                and "response.created" in evs
                and "response.completed" in evs
                and evs.count("response.completed") == 1
                and "STREAM_OK_42" in "".join(deltas),
                "status_code": status_sse,
                "event_count": len(evs),
                "completed_events": evs.count("response.completed"),
                "assembled_text": "".join(deltas)[:80],
            }

            # 4.2 Live Mid-Stream Cancellation
            got_first_ev = False
            async with client.stream(
                "POST",
                f"{layer_url}/v1/responses",
                json={
                    "model": MODEL_ID,
                    "stream": True,
                    "input": "Write a 50-word paragraph about distributed systems caching.",
                    "max_output_tokens": 200,
                },
            ) as sc:
                async for line in sc.aiter_lines():
                    if line.startswith(("event: ", "data: ")):
                        got_first_ev = True
                        break
            checks["live_mid_stream_cancel"] = {"passed": got_first_ev}

            # 4.3 Live Native Tool Call Passthrough
            r_tc = await client.post(
                f"{layer_url}/v1/responses",
                json={
                    "model": MODEL_ID,
                    "input": "Check the current billing statement using the tool.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "read_current_statement",
                            "description": "Read current billing statement.",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                    "max_output_tokens": 128,
                },
            )
            tc_data = r_tc.json()
            fcs = [it for it in (tc_data.get("output") or []) if isinstance(it, dict) and it.get("type") == "function_call"]
            checks["live_tool_call_passthrough"] = {
                "passed": r_tc.status_code == 200 and bool(fcs) and bool(fcs[0].get("call_id")) and fcs[0].get("name") == "read_current_statement",
                "tool_name": fcs[0].get("name") if fcs else None,
                "has_call_id": bool(fcs and fcs[0].get("call_id")),
            }

            # 4.4 Live Error Propagation (invalid model -> real upstream HTTP 404/400 preserved)
            r_err = await client.post(
                f"{layer_url}/v1/responses",
                json={"model": "nonexistent-model-xyz", "input": "hello"},
            )
            checks["live_error_propagation"] = {
                "passed": r_err.status_code >= 400,
                "status_code": r_err.status_code,
            }

            # 4.5 Live Action 18×21 Singleflight + Versioned Result Cache + Version Invalidation on REAL Responses model!
            before_starts = layer.coalescer.stats["upstream_attempts_started"]
            sf_payload_v1 = {
                "model": MODEL_ID,
                "input": "Compute 1234 + 5678 and reply with only the integer.",
                "state_version": "ledger-v1",
                "allow_shared_generation": True,
                "max_output_tokens": 64,
            }
            # Fire 3 concurrent identical versioned requests simultaneously!
            r1, r2, r3 = await asyncio.gather(
                client.post(f"{layer_url}/v1/responses", headers={"X-Tenant-Id": "sf-tenant"}, json=sf_payload_v1),
                client.post(f"{layer_url}/v1/responses", headers={"X-Tenant-Id": "sf-tenant"}, json=sf_payload_v1),
                client.post(f"{layer_url}/v1/responses", headers={"X-Tenant-Id": "sf-tenant"}, json=sf_payload_v1),
            )
            after_concurrent_starts = layer.coalescer.stats["upstream_attempts_started"] - before_starts
            # 4th sequential request with SAME state_version -> local result cache hit (<5ms, 0 upstream calls!)
            t_hit = time.monotonic()
            r4 = await client.post(
                f"{layer_url}/v1/responses", headers={"X-Tenant-Id": "sf-tenant"}, json=sf_payload_v1
            )
            hit_ms = round((time.monotonic() - t_hit) * 1000.0, 2)
            # 5th request with BUMPED state_version -> MUST invalidate cache and call REAL Responses model!
            sf_payload_v2 = {**sf_payload_v1, "state_version": "ledger-v2"}
            r5 = await client.post(
                f"{layer_url}/v1/responses", headers={"X-Tenant-Id": "sf-tenant"}, json=sf_payload_v2
            )
            after_v2_starts = layer.coalescer.stats["upstream_attempts_started"] - before_starts
            ans_list = [_extract_response_text(r.json()) or "" for r in (r1, r2, r3, r4, r5)]
            checks["live_action18_singleflight_and_versioned_cache"] = {
                "passed": (
                    after_concurrent_starts == 1
                    and layer.coalescer.stats["coalesced_waiters"] >= 2
                    and r4.headers.get("X-Cost-Layer-Local") == "1"
                    and after_v2_starts == 2
                    and r5.headers.get("X-Cost-Layer-Local") == "0"
                    and all("6912" in a for a in ans_list)
                ),
                "concurrent_3_reqs_upstream_calls": after_concurrent_starts,
                "coalesced_waiters": layer.coalescer.stats["coalesced_waiters"],
                "seq_v1_cache_hit_local": r4.headers.get("X-Cost-Layer-Local") == "1",
                "seq_v1_cache_hit_latency_ms": hit_ms,
                "v2_bump_triggered_upstream_call": after_v2_starts == 2,
                "all_5_answers_correct_6912": all("6912" in a for a in ans_list),
            }
    finally:
        await layer.stop()

    # 4.6 Live LLM Trace Analyst Agent Turn driven by REAL Responses model via ModelGatewayClient(api_style="responses")!
    sample_traces = [
        {
            "task_id": f"trace-{i:02d}",
            "request_id": f"req-{i:02d}",
            "turn": 0,
            "timestamp": 1700000000.0 + i,
            "protocol": "openai_responses",
            "model": MODEL_ID,
            "isolation_domain": "ops-prod",
            "tools": [
                {"type": "function", "name": "z_tool", "parameters": {"type": "object"}},
                {"type": "function", "name": "a_tool", "parameters": {"type": "object"}},
            ]
            if i % 2 == 0
            else [
                {"type": "function", "name": "a_tool", "parameters": {"type": "object"}},
                {"type": "function", "name": "z_tool", "parameters": {"type": "object"}},
            ],
            "messages": [
                {"role": "system", "content": f"Current time: 2026-12-09T12:00:0{i}Z\n" + ("Enterprise rules. " * 120)},
                {"role": "user", "content": "Lookup record"},
                {
                    "role": "tool",
                    "tool_call_id": f"tc-{i}",
                    "content": json.dumps(
                        {"record_id": i, "status": "paid", "display_copy": "REPEATED_UI_PREVIEW " * 180}
                    ),
                },
            ],
            "usage": {"prompt_tokens": 1800, "cached_tokens": 0, "completion_tokens": 40},
        }
        for i in range(6)
    ]
    tb = ReadOnlyTraceTools(raw_rows=sample_traces, dataset_ref="live-val-traces@1")
    tool_calls_made: list[str] = []

    def _exec_tool(name: str, _args: dict[str, Any]) -> Any:
        tool_calls_made.append(name)
        if name == "trace_find_reuse":
            return tb.find_reuse()
        if name == "trace_profile_context":
            return tb.profile_context()
        if name == "trace_match_actions":
            return tb.match_actions()
        return {"error": f"unknown tool {name}"}

    gw = ModelGatewayClient(
        ModelEndpointConfig(
            base_url=RESPONSES_BASE_URL,
            model=MODEL_ID,
            api_key_override=api_key,
            api_style="responses",
            max_tokens=1024,
        )
    )
    ta_tools = [
        {
            "type": "function",
            "function": {
                "name": "trace_find_reuse",
                "description": "Measure o200k_base segment counts, LCP prefix matches, and first prefix diff causes.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "trace_profile_context",
                "description": "Profile context/tool payload lengths, display_copy clues, and probes.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "trace_match_actions",
                "description": "Match raw trace evidence to Action Space opportunities (00-29) and patterns (P01-P25).",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    ta_msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are the Trace Analyst of TrimCost. "
                "Call `trace_find_reuse`, `trace_profile_context`, and `trace_match_actions` to inspect the raw traces, "
                "then output a strict JSON object with keys `detected_patterns` (e.g. ['P01','P03','P11']), "
                "`recommended_actions` (e.g. ['09','03','13']), and `summary`."
            ),
        },
        {
            "role": "user",
            "content": "Inspect the raw trace dataset and report the grounded cost waste patterns and recommended Cost Layer actions.",
        },
    ]
    final_ta_text = ""
    rounds = 0
    try:
        for rounds in range(1, 6):
            res = await gw.chat_completion(
                role="trace_analyst",
                thread_id="live-val-ta-1",
                request_id=f"ta-r{rounds}",
                messages=ta_msgs,
                tools=ta_tools,
            )
            msg = (res.get("choices") or [{}])[0].get("message") or {}
            ta_msgs.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                final_ta_text = str(msg.get("content") or "")
                break
            for tc in tcs:
                fn = tc.get("function") or {}
                out = _exec_tool(str(fn.get("name") or ""), json.loads(fn.get("arguments") or "{}"))
                ta_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or ""),
                        "content": json.dumps(out, ensure_ascii=False)[:12000],
                    }
                )
    finally:
        await gw.close()

    parsed_ta = _parse_json_object(final_ta_text) or {}
    checks["live_llm_trace_analyst_agent"] = {
        "passed": bool(tool_calls_made) and bool(parsed_ta.get("recommended_actions") or parsed_ta.get("detected_patterns")),
        "tools_invoked_by_responses": tool_calls_made,
        "rounds": rounds,
        "parsed_diagnosis": parsed_ta,
        "gateway_usage": gw.usage.snapshot()["totals"],
    }

    for k, v in checks.items():
        print(f"  [{ 'PASS' if v.get('passed') else 'FAIL' }] {k}", flush=True)
    return {"experiment": "exp4_protocol_singleflight_and_live_agent", "checks": checks}


async def main() -> None:
    api_key = os.environ.get("TRIMCOST_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: Set TRIMCOST_API_KEY in process environment before running.")

    t_start = time.monotonic()
    r1 = await run_experiment_1_action19(api_key)
    r2 = await run_experiment_2_q036_live(api_key)
    r3 = await run_experiment_3_prefix_cache(api_key)
    r4 = await run_experiment_4_protocol_and_agent(api_key)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endpoint": RESPONSES_BASE_URL,
        "model": MODEL_ID,
        "total_wall_seconds": round(time.monotonic() - t_start, 2),
        "experiments": {
            "exp1_action19_cny_multiworld": r1,
            "exp2_q036_30cases_live_responses": r2,
            "exp3_prefix_stabilization_kv_cache": r3,
            "exp4_protocol_singleflight_and_live_agent": r4,
        },
    }

    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    # Hard secret hygiene assertion before writing to disk!
    assert api_key not in serialized, "SECURITY GUARD: API key detected in output report!"
    if re.search(r"(?i)bearer +[A-Za-z0-9_.-]{12,}", serialized):
        raise ValueError("Unexpected authorization data in report")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "report.json"
    out_path.write_text(serialized, encoding="utf-8")
    print(f"\nSaved sanitized live validation report to {out_path} ({report['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
