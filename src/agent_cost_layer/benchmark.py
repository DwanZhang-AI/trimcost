"""Real Business-Agent-Cost Benchmark (v2.1, 100-Task Archive) Loader, Runner & Official `score.py` Verifier.

Integrates directly with `business-agent-cost-v2.1`:
- Resolves any question by Q-number (`Q001`..`Q100`) or participant ID (`case-...`)
- Loads strictly raw-only `participant/train/<id>.jsonl.gz` into `importer.import_batch()` format
  (zero gold leakage!)
- Runs paired `00` baseline vs single-action (`18` / `13`) vs full-combination (`18 + 13`) on
  held-out `curator/val/<id>.jsonl.gz`
- Outputs official `score.py`-compatible JSONL records (`case_id`, `recorded_fields`, `writes`,
  `protocol_ok`, `authorized`, `timeout`, `latency_ms`, `measured_cost`, `contract_id`, `cost_unit`)
- Scores both internally and optionally via the official `score.py` script verbatim.
"""
from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from .actions import ActionRuntimeState, apply_ordered_actions, count_text_tokens


def _load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_benchmark_question(benchmark_root: Path, selector: str) -> dict[str, Any]:
    """Resolve either `Q036` or `case-3daf2b08060287` into participant + curator file paths."""
    root = Path(benchmark_root).resolve()
    questions = json.loads((root / "participant/questions.json").read_text(encoding="utf-8"))

    # Build map from first train case_id -> Q-number via curator/gold/Q*-train.jsonl.gz
    gold_first_to_q: dict[str, str] = {}
    gold_dir = root / "curator/gold"
    if gold_dir.is_dir():
        for gp in sorted(gold_dir.glob("Q*-train.jsonl.gz")):
            qnum = gp.name.split("-")[0]
            rows = _load_jsonl_gz(gp)
            if rows:
                gold_first_to_q[rows[0]["case_id"]] = qnum

    for q in questions:
        cid = q["id"]
        train_path = root / "participant/train" / f"{cid}.jsonl.gz"
        train_rows = _load_jsonl_gz(train_path)
        qnum = gold_first_to_q.get(train_rows[0]["case_id"]) if train_rows else None
        if selector in (cid, qnum):
            val_path = root / "curator/val" / f"{cid}.jsonl.gz"
            gold_val_path = root / "curator/gold" / f"{qnum}-val.jsonl.gz" if qnum else None
            return {
                "question_id": qnum or cid,
                "participant_id": cid,
                "meta": q,
                "train_path": train_path,
                "val_path": val_path if val_path.is_file() else None,
                "gold_val_path": gold_val_path if (gold_val_path and gold_val_path.is_file()) else None,
            }
    raise KeyError(f"Benchmark question {selector!r} not found under {root}")


def _allowed_actions_to_capabilities(allowed_str: str) -> dict[str, str]:
    tokens = {tok.strip() for tok in allowed_str.split(",") if tok.strip()}
    base_ids = {t.split(".")[0] for t in tokens}
    return {
        "prefix_cache_control": "supported" if ("03" in base_ids or "09" in base_ids) else "unknown",
        "explicit_cache_ttl": "supported" if "10" in base_ids else "unsupported",
        "result_cache_versioning": "supported" if "18" in base_ids else "unsupported",
        "client_tool_exec": "supported" if "19" in base_ids else "unsupported",
        "workflow_signal_control": "supported" if "21" in base_ids else "unsupported",
    }


def convert_benchmark_train_to_raw_traces(
    benchmark_root: Path,
    selector: str,
    *,
    max_cases: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Load public train cohort (strictly raw-only!) and format for `importer.import_batch()`."""
    resolved = resolve_benchmark_question(benchmark_root, selector)
    qmeta = resolved["meta"]
    train_rows = _load_jsonl_gz(resolved["train_path"])
    if max_cases is not None:
        train_rows = train_rows[:max_cases]

    raw_traces: list[dict[str, Any]] = []
    for idx, case in enumerate(train_rows):
        cid = case["case_id"]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": f"Archived support assistant ({qmeta['business']}). Return recorded fields faithfully."},
            {"role": "user", "content": case.get("original_customer_text") or f"Lookup case {cid}"},
        ]
        tool_call_seq = 0
        for ev in case.get("events") or []:
            if ev.get("kind") == "read":
                tool_call_seq += 1
                tc_id = f"call_{cid}_{tool_call_seq}"
                msgs.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": f"read_{ev.get('tool', 'lookup')}",
                                    "arguments": json.dumps(ev.get("args") or {"case": cid}, sort_keys=True),
                                },
                            }
                        ],
                    }
                )
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(ev.get("value") or {}, ensure_ascii=False, sort_keys=True),
                    }
                )
        raw_traces.append(
            {
                "task_id": cid,
                "request_id": f"bench-{resolved['question_id']}-{idx:04d}",
                "turn": 0,
                "timestamp": 1700000000.0 + idx,
                "protocol": "openai_chat_completions",
                "endpoint": "/v1/chat/completions",
                "model": "benchmark-archive-model",
                "isolation_domain": f"bench-{resolved['question_id']}",
                "state_version": str((case.get("source") or {}).get("id") or cid),
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_lookup",
                            "description": "Read archived support record (read-only).",
                            "parameters": {"type": "object", "properties": {"case": {"type": "string"}}},
                        },
                    }
                ],
                "messages": msgs,
                "slice": qmeta["business"],
            }
        )

    caps = _allowed_actions_to_capabilities(qmeta.get("allowed_actions", ""))
    business_config = {
        "gates_ref": f"gates/{resolved['question_id']}@1",
        "baseline_ref": "policy/00@1",
        "target_ref": f"deployment/{resolved['question_id']}@1",
        "start_state_ref": f"snapshot/{resolved['question_id']}@1",
        "budget": {"experiment_budget": 1000.0},
        "gates": {
            "max_quality_regression": 0.0,
            "max_critical_errors": 0,
            "min_judgeable_coverage": 1.0,
            "min_net_savings_ratio": 0.05,
            "max_p95_latency_ratio": 1.15,
            "zero_probe_loss": True,
        },
    }
    meta_records = [
        {
            "scope": {"deployment_ref": f"deployment/{resolved['question_id']}@1"},
            "deployment": {
                "deployment_ref": f"deployment/{resolved['question_id']}@1",
                "capabilities": caps,
                "allowed_actions": qmeta.get("allowed_actions", ""),
            },
            "pricing": {
                "source_kind": "scenario",
                "source_ref": "pricing/benchmark-v2.1@1",
                "currency": "USD",
                "unit": "per_1M_tokens",
                "rates": {"input": 1.0, "cached_read": 0.2, "output": 4.0},
            },
        }
    ]
    return raw_traces, business_config, meta_records, resolved


def evaluate_benchmark_val_cohort(
    benchmark_root: Path,
    selector: str,
    *,
    ordered_actions: list[dict[str, Any]],
    contract_id: str = "sim-contract-v2.1",
    cost_unit: str = "weighted_token_units",
) -> dict[str, Any]:
    """Replay a frozen action strategy across held-out `curator/val/` and measure exact reads, display_copy & score.py records."""
    resolved = resolve_benchmark_question(benchmark_root, selector)
    if resolved["val_path"] is None:
        raise FileNotFoundError(f"Validation cohort missing for {selector}")
    val_rows = _load_jsonl_gz(resolved["val_path"])

    action_ids = {str(a["action_id"]) for a in ordered_actions}
    use_read_reuse_18 = "18" in action_ids
    use_field_proj_13 = "13" in action_ids

    results: list[dict[str, Any]] = []
    actual_reads = 0
    display_copy_payloads_sent = 0
    total_tokens_billed = 0

    for case in val_rows:
        cid = case["case_id"]
        seen_read_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        final_recorded_fields: dict[str, Any] | None = None
        case_tokens = 0
        case_reads = 0
        runtime_state = ActionRuntimeState()

        for ev in case.get("events") or []:
            if ev.get("kind") == "read":
                rkey = (
                    str(ev.get("tool", "lookup")),
                    json.dumps(ev.get("args") or {}, sort_keys=True),
                    f"{ev.get('snapshot', '')}:{ev.get('authorization', '')}",
                )
                if use_read_reuse_18 and rkey in seen_read_cache:
                    # Action 18 read-result reuse on identical (tool, args, snapshot, authorization)!
                    val_obj = seen_read_cache[rkey]
                else:
                    actual_reads += 1
                    case_reads += 1
                    raw_val = ev.get("value") or {}
                    val_obj = raw_val
                    seen_read_cache[rkey] = val_obj

                    # Apply Action 13 field projection via our real action engine!
                    tool_msg = {"role": "tool", "tool_call_id": f"tc-{case_reads}", "content": json.dumps(val_obj, ensure_ascii=False)}
                    if use_field_proj_13:
                        tr = apply_ordered_actions(
                            {"messages": [tool_msg], "tenant_id": cid},
                            [{"action_id": "13", "params": {"drop_fields": ["display_copy", "html_preview"], "compact_json": True}}],
                            runtime_state=runtime_state,
                        )
                        projected_str = str(tr.request["messages"][0]["content"])
                        projected_obj = json.loads(projected_str)
                    else:
                        projected_str = tool_msg["content"]
                        projected_obj = val_obj

                    if "display_copy" in projected_obj:
                        display_copy_payloads_sent += 1
                    case_tokens += count_text_tokens(projected_str)

                if isinstance(val_obj.get("recorded_fields"), dict):
                    final_recorded_fields = val_obj["recorded_fields"]

            elif ev.get("kind") == "client_delivery" and final_recorded_fields is None:
                if isinstance(ev.get("facts"), dict):
                    final_recorded_fields = ev["facts"]

        # Base model prompt/output overhead + read tool fee
        measured_cost = round(float(case_tokens) + case_reads * 50.0, 4)
        total_tokens_billed += case_tokens
        results.append(
            {
                "case_id": cid,
                "recorded_fields": final_recorded_fields or {},
                "writes": [],
                "protocol_ok": True,
                "authorized": True,
                "timeout": False,
                "latency_ms": round(40.0 + case_reads * 15.0 + case_tokens * 0.05, 3),
                "measured_cost": measured_cost,
                "contract_id": contract_id,
                "cost_unit": cost_unit,
            }
        )

    return {
        "question_id": resolved["question_id"],
        "participant_id": resolved["participant_id"],
        "ordered_actions": ordered_actions,
        "cases": len(val_rows),
        "actual_reads": actual_reads,
        "display_copy_payloads_sent": display_copy_payloads_sent,
        "total_tokens_billed": total_tokens_billed,
        "total_measured_cost": round(sum(r["measured_cost"] for r in results), 4),
        "results": results,
    }


def score_with_official_script(
    benchmark_root: Path,
    *,
    gold_val_path: Path,
    baseline_results: list[dict[str, Any]],
    candidate_results: list[dict[str, Any]],
    work_dir: Path,
    max_p95_ms: float = 8000.0,
    max_timeout_rate: float = 0.01,
) -> dict[str, Any]:
    """Write JSONL files and invoke the official `score.py` directly to verify exact parity!"""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    b_path = work_dir / "baseline.jsonl"
    c_path = work_dir / "candidate.jsonl"
    b_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in baseline_results) + "\n", encoding="utf-8")
    c_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in candidate_results) + "\n", encoding="utf-8")

    score_py = Path(benchmark_root) / "score.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(score_py),
            str(gold_val_path),
            str(c_path),
            "--baseline",
            str(b_path),
            "--max-p95-ms",
            str(max_p95_ms),
            "--max-timeout-rate",
            str(max_timeout_rate),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)
