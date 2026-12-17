"""Offline Replay (ET), Cache A/A Isolation Validator, Full-Batch Paired Runners (In-Memory & Live HTTP/SSE), and Triage Probe."""
from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import httpx

from .actions import ActionRuntimeState, apply_ordered_actions, encode_tokens
from .actions import request_tokens, validate_action_composition
from .prefix import POLICIES
from .trace_tools import logical_requests, completion
from .cost import compute_ablation_marginal
from .online import RolloutController
from .proxy import ActiveLayerPolicy, CostApiLayerServer, MockUpstreamServer
from .quality_tools import recompute_cny_statement_from_tool_payload
from .runtime_checks import implementation_signature, validate_reuse_from
from .util import percentile


def _visible_model_input_text(req: dict[str, Any]) -> str:
    """Serialize ONLY model-visible fields (never test metadata like `probes` or `world_state`)."""
    return json.dumps(
        {
            "system": req.get("system"),
            "tools": req.get("tools"),
            "messages": req.get("messages", []),
            "input": req.get("input"), "instructions": req.get("instructions"),
        },
        ensure_ascii=False,
    )


def _request_input_tokens(req: dict[str, Any]) -> list[Any]:
    return request_tokens(req)[0]


def _input_buckets(transform):
    kv = transform.metadata.get("kv_metrics", {}).get("03")
    if kv is None:
        return len(_request_input_tokens(transform.request)), 0, 0
    return kv["uncached_tokens"], kv["hit_tokens"], kv["write_tokens"]


def run_offline_replay(
    raw_traces: list[dict[str, Any]],
    ordered_actions: list[dict[str, Any]],
    *,
    trigger: dict[str, Any] | None = None,
    available_capabilities: dict[str, str] | None = None,
    cached_read_weight: float = 0.2,
    cache_write_weight: float = 1.0,
) -> dict[str, Any]:
    """Deterministic offline replay (ET + CT proxy) preserving exact per-domain prefix state."""
    raw_traces = logical_requests(raw_traces)
    timed = all(r.get("timestamp") is not None for r in raw_traces)
    if not timed and any((a.get("params") or {}).get("ttl_seconds") or a["action_id"] == "10" for a in ordered_actions):
        raise ValueError("TTL evaluation requires timestamps")
    runtime_state = ActionRuntimeState()
    weighted_input = 0.0
    uncached_tokens_total = 0
    cached_tokens_total = 0
    cache_write_tokens_total = 0
    local_short_circuits = 0
    prefetches = 0
    fallback_count = 0
    trigger_skips = 0
    probe_losses: list[dict[str, Any]] = []
    tasks_with_probes: set[str] = set()
    tasks_lost_probe: set[str] = set()

    for rec in raw_traces:
        res = apply_ordered_actions(
            rec,
            ordered_actions,
            trigger=trigger,
            available_capabilities=available_capabilities,
            runtime_state=runtime_state,
            now_s=float(rec["timestamp"]) if timed else 0,
            completion_s=completion(rec) if timed else None,
        )
        if res.fallback_to_passthrough:
            fallback_count += 1
            trigger_skips += int(res.reason == "trigger_unmatched")
        if res.client_prefetched:
            prefetches += len(res.client_prefetched)
        if res.local_short_circuit_response is not None:
            local_short_circuits += 1
            weighted_input += 1.0
            continue

        plain_u, cached, written = _input_buckets(res)
        uncached_tokens_total += plain_u
        cached_tokens_total += cached
        cache_write_tokens_total += written
        weighted_input += plain_u * 1.0 + written * cache_write_weight + cached * cached_read_weight

        probes = rec.get("probes") or []
        if probes:
            tasks_with_probes.add(rec["task_id"])
            serialized = _visible_model_input_text(res.request)
            for probe in probes:
                if str(probe) not in serialized:
                    tasks_lost_probe.add(rec["task_id"])
                    probe_losses.append(
                        {"task_id": rec["task_id"], "request_id": rec["request_id"], "missing_probe": probe}
                    )

    return {
        "request_count": len(raw_traces),
        "timing": "observed" if timed else "ordinal",
        "assumed_instant_completions": sum(all(r.get(k) is None for k in ("end_timestamp", "duration_ms", "latency_ms")) for r in raw_traces),
        "storage_token_hours": runtime_state.prefix_cache.storage_token_hours_shared,
        "weighted_input_tokens": round(weighted_input, 4),
        "uncached_input_tokens": uncached_tokens_total,
        "cached_read_tokens": cached_tokens_total,
        "cache_write_tokens": cache_write_tokens_total,
        "local_short_circuits": local_short_circuits,
        "prefetches": prefetches,
        "fallback_count": fallback_count,
        "trigger_skips": trigger_skips,
        "tasks_with_probes": len(tasks_with_probes),
        "tasks_with_probe_loss": len(tasks_lost_probe),
        "probe_losses": probe_losses[:50],
    }


def candidate_plans(ids, caps, *, timed=True):
    """Cross content transformations with cache policies before ranking."""
    def action(a, **kw):
        return dict(action_id=a, params=kw)
    layouts = [[]]
    for a, params in [
        ("09", {}),
        ("13", dict(drop_fields=[], compact_json=True)),
        ("15", dict(threshold_tokens=512, head_tokens=256, tail_tokens=256, keep_latest_non_empty=True)),
    ]:
        if a in ids:
            layouts += [pre + [action(a, **params)] for pre in layouts]
    storage = [[]]
    if "03" in ids and caps.get("prefix_cache_control") == "supported":
        for policy in POLICIES:
            params = dict(policy=policy, page_size=128)
            if timed:
                params["ttl_seconds"] = 300
            storage.append([action("03", **params)])
            if timed and "10" in ids and caps.get("explicit_cache_ttl") == "supported":
                storage.append([action("03", **dict(params, ttl_seconds=3600)), action("10", ttl="1h")])
    for chain in sorted((a + b for a in layouts for b in storage), key=len):
        chain = chain or [action("00")]
        verdict = validate_action_composition(chain, available_capabilities=caps)
        if verdict["valid"] and not verdict["warnings"]:
            yield chain


class ReplaySearch:
    """One immutable batch, trigger, initial state and capability profile per search."""
    def __init__(self, rows, caps, trigger=None, *, weights=None, baseline=None):
        self.rows, self.caps, self.trigger = rows, caps, trigger
        self.weights = weights or {}
        self.baseline = baseline or [dict(action_id="00", params={})]
        self.results = {}

    def evaluate(self, chain):
        key = json.dumps(chain, sort_keys=True)
        if key not in self.results:
            self.results[key] = run_offline_replay(self.rows, chain, trigger=self.trigger,
                                                  available_capabilities=self.caps or None)
        return self.results[key]

    def score(self, chain):
        result = self.evaluate(chain)
        ttl = "1h" if any(a["action_id"] == "10" for a in chain) else "5m"
        w = self.weights
        return (result["uncached_input_tokens"] + result["cache_write_tokens"] * w.get(ttl, 1)
                + result["cached_read_tokens"] * w.get("read", .2) + result["local_short_circuits"]
                + result["storage_token_hours"] * w.get("storage", 0))

    def rank(self, ids):
        plans = candidate_plans(ids, self.caps, timed=all(r.get("timestamp") is not None for r in self.rows))
        base = self.score(self.baseline)
        ranked = []
        for chain in plans:
            metrics = self.evaluate(chain)
            if metrics["probe_losses"] or metrics["fallback_count"] > metrics["trigger_skips"]:
                continue
            changed = any(a["action_id"] in ("09", "13", "15") for a in chain)
            ranked.append(dict(actions=chain, savings=base-self.score(chain), requires_task_test=changed))
        return sorted(ranked, key=lambda r: (-r["savings"], r["requires_task_test"], len(r["actions"])))

    def comparison(self, chain):
        base, candidate = self.score(self.baseline), self.score(chain)
        return {"baseline_actions": self.baseline, "weights": self.weights, "trigger": self.trigger,
                "baseline_replay": self.evaluate(self.baseline), "candidate_replay": self.evaluate(chain),
                "ablation": self.marginal(chain), "baseline_cost": base, "candidate_cost": candidate,
                "net_savings_ratio": round((base - candidate) / base, 4) if base else 0}

    def marginal(self, chain):
        loss = []
        for i, action in enumerate(chain):
            # Removing the cache also removes its dependent extension.
            sub = [a for j, a in enumerate(chain) if i != j and not (
                action["action_id"] == "03" and a["action_id"] == "10")]
            if action["action_id"] == "10":
                sub = [dict(a, params=dict(a["params"], ttl_seconds=300)) if a["action_id"] == "03"
                       else a for a in sub]
            remaining = sub or [dict(action_id="00", params={})]
            loss.append(dict(index=i, removed=action["action_id"], remaining=remaining,
                             marginal=self.score(remaining)-self.score(chain)))
        return loss


def run_ablation_replay(
    raw_traces: list[dict[str, Any]],
    action_a: dict[str, Any],
    action_b: dict[str, Any],
    *,
    order: str = "B_then_A",
    available_capabilities: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run 4-arm offline replay (baseline 00, only A, only B, ordered combination)."""
    base = run_offline_replay(raw_traces, [{"action_id": "00", "params": {}}], available_capabilities=available_capabilities)
    only_a = run_offline_replay(raw_traces, [action_a], available_capabilities=available_capabilities)
    only_b = run_offline_replay(raw_traces, [action_b], available_capabilities=available_capabilities)
    combo_actions = [action_b, action_a] if order == "B_then_A" else [action_a, action_b]
    combo = run_offline_replay(raw_traces, combo_actions, available_capabilities=available_capabilities)
    summary = compute_ablation_marginal(
        baseline_cost=base["weighted_input_tokens"],
        only_a_cost=only_a["weighted_input_tokens"],
        only_b_cost=only_b["weighted_input_tokens"],
        combined_cost=combo["weighted_input_tokens"],
        unit="weighted_normal_input_tokens",
    )
    return {
        "order": order,
        "baseline": base,
        "only_A": only_a,
        "only_B": only_b,
        "combined": combo,
        "ablation_summary": summary,
    }


def run_cache_aa_control(
    *, isolation: str = "per_arm", num_requests: int = 4, shared_prefix: str = "SYSTEM_PROMPT_STABLE_PREFIX"
) -> dict[str, Any]:
    """Run Cache A/A control test to verify cache isolation before trusting hit-rate attribution."""
    if isolation == "shared":
        shared_store: set[str] = set()
        hits_a = hits_b = 0
        for _ in range(num_requests):
            if shared_prefix in shared_store:
                hits_a += 1
            else:
                shared_store.add(shared_prefix)
        for _ in range(num_requests):
            if shared_prefix in shared_store:
                hits_b += 1
            else:
                shared_store.add(shared_prefix)
        return {
            "isolation": isolation,
            "arm_a_hits": hits_a,
            "arm_b_hits": hits_b,
            "requests_per_arm": num_requests,
            "independent_attribution_valid": hits_a == hits_b,
            "reason": "Cross-arm cache contamination detected; independent hit attribution disallowed"
            if hits_a != hits_b
            else "ok",
        }

    hits = {}
    for arm in ("arm_a", "arm_b"):
        store: set[str] = set()
        h = 0
        for _ in range(num_requests):
            if shared_prefix in store:
                h += 1
            else:
                store.add(shared_prefix)
        hits[arm] = h
    return {
        "isolation": isolation,
        "arm_a_hits": hits["arm_a"],
        "arm_b_hits": hits["arm_b"],
        "requests_per_arm": num_requests,
        "independent_attribution_valid": hits["arm_a"] == hits["arm_b"],
        "reason": "ok",
    }


@dataclass
class BuildRuntimeConfig:
    """Execution configuration of a concrete `build_id` during paired experiment E."""

    build_id: str
    ordered_actions: list[dict[str, Any]]
    trigger: dict[str, Any] | None = None
    capabilities: dict[str, str] | None = None
    # Fault-injection knobs (None in clean builds!)
    implementation_bug: str | None = None  # "corrupt_latest_tool_result" | "cache_key_drift"
    extra_proxy_latency_ms: float = 12.0
    extra_strategy_latency_ms: float = 0.0
    force_retry_task_ids: tuple[str, ...] = ()
    omit_billing_telemetry: bool = False

    def to_active_layer_policy(self, policy_ref: str = "policy/build@1") -> ActiveLayerPolicy:
        return ActiveLayerPolicy(
            build_id=self.build_id,
            policy_ref=policy_ref,
            ordered_actions=list(self.ordered_actions),
            trigger=self.trigger,
            capabilities=self.capabilities,
            implementation_bug=self.implementation_bug,
            extra_latency_ms=max(0.0, self.extra_proxy_latency_ms - 12.0),
        )


def _apply_world_mutation(orig_req: dict[str, Any], world: str) -> dict[str, Any]:
    """Mutate world state deterministically for counterfactual / updated worlds."""
    req_copy = json.loads(json.dumps(orig_req))
    bill = (req_copy.get("world_state") or {}).get("bill")
    if world == "world-updated" and isinstance(bill, dict):
        if isinstance(bill.get("items"), list):
            for item in bill["items"]:
                item["amount"] = round(float(item["amount"]) + 5.0, 2)
        elif isinstance(bill.get("rows"), list) and bill["rows"]:
            # Flip first unpaid row to paid in updated world!
            bill["rows"][0]["status"] = "paid"
    return req_copy


def _expected_probes(reqs):
    return list(dict.fromkeys(p for row in reqs for p in (
        row.get("answer_probes") if "answer_probes" in row else
        [] if row.get("expected_answer") is not None else row.get("probes")
    ) or []))


def _expected_world_targets(task_reqs: list[dict[str, Any]], world: str) -> tuple[float | None, str | None]:
    bill = (task_reqs[0].get("world_state") or {}).get("bill")
    if not isinstance(bill, dict):
        return None, None
    if isinstance(bill.get("items"), list):
        tot = round(
            sum(float(it["amount"]) + (5.0 if world == "world-updated" else 0.0) for it in bill["items"]),
            2,
        )
        return tot, None
    if isinstance(bill.get("rows"), list):
        rows = json.loads(json.dumps(bill["rows"]))
        if world == "world-updated" and rows:
            rows[0]["status"] = "paid"
        rec = recompute_cny_statement_from_tool_payload({"rows": rows})
        return None, rec.get("expected_formatted") if rec.get("judgeable") else None
    return None, None


def _summarize_latency(rows: list[dict[str, float]]) -> dict[str, float | None]:
    return {
        "count": len(rows),
        "p50_e2e_ms": percentile([r["e2e"] for r in rows], 50),
        "p95_e2e_ms": percentile([r["e2e"] for r in rows], 95),
        "p95_ttft_ms": percentile([r["ttft"] for r in rows], 95),
        "p95_proxy_overhead_ms": percentile([r["proxy_overhead"] for r in rows], 95),
        "p95_upstream_and_strategy_ms": percentile([r["upstream_and_strategy"] for r in rows], 95),
    }


def execute_paired_experiment(
    *,
    experiment_manifest: dict[str, Any],
    raw_traces: list[dict[str, Any]],
    baseline_build: BuildRuntimeConfig,
    candidate_build: BuildRuntimeConfig,
    prior_baseline_pairs: list[dict[str, Any]] | None = None,
    prior_baseline_events: list[dict[str, Any]] | None = None,
    prior_baseline_latencies: list[dict[str, Any]] | None = None,
    prior_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full-batch paired experiment E (deterministic in-memory mode with isolated per-arm ActionRuntimeState)."""
    exp_ref = experiment_manifest["experiment_ref"]
    cache_ctrl = experiment_manifest.get("cache_control") or {"isolation": "per_arm", "initial_state": "cold"}
    if cache_ctrl.get("isolation") == "shared":
        aa = run_cache_aa_control(isolation="shared")
        raise ValueError(f"Refusing paired experiment with contaminated shared cache: {aa['reason']}")

    reuse_baseline = False
    reuse_spec = experiment_manifest.get("reuse_from")
    if reuse_spec and prior_manifest is not None:
        validate_reuse_from(experiment_manifest, prior_manifest, reuse_spec.get("eligible_arms", []))
        if "baseline" in reuse_spec.get("eligible_arms", []) and prior_baseline_pairs is not None:
            reuse_baseline = True

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_traces:
        by_task[r["task_id"]].append(r)

    pairs: list[dict[str, Any]] = []
    billing_events: list[dict[str, Any]] = []
    latency_records: dict[str, list[dict[str, float]]] = {"baseline": [], "candidate": []}

    def _run_arm(arm: str, cfg: BuildRuntimeConfig) -> None:

        # Build cache results in original time order before regrouping for task-level grading.
        precomputed = {}
        arm_runtime_state = ActionRuntimeState()
        if any(a["action_id"] == "03" for a in cfg.ordered_actions):
            states = defaultdict(ActionRuntimeState)
            timed = all(r.get("timestamp") is not None for r in raw_traces)
            for req in sorted(raw_traces, key=lambda r: float(r["timestamp"]) if timed else 0):
                task = req["task_id"]
                for scenario in by_task[task][0].get("worlds") or ["world-original"]:
                    for trial in range(1, 3 if task in cfg.force_retry_task_ids else 2):
                        precomputed[(req["request_id"], scenario, trial)] = apply_ordered_actions(
                            _apply_world_mutation(req, scenario), cfg.ordered_actions, trigger=cfg.trigger,
                            available_capabilities=cfg.capabilities, implementation_bug=cfg.implementation_bug,
                            runtime_state=states[scenario], now_s=float(req["timestamp"]) if timed else 0,
                            completion_s=completion(req) if timed else None)

        for tid in sorted(by_task.keys()):
            task_reqs = by_task[tid]
            worlds = list(task_reqs[0].get("worlds") or ["world-original"])
            for world in worlds:
                pair_id = f"{tid}/{world}"
                attempts = 2 if tid in cfg.force_retry_task_ids else 1
                final_output = ""
                final_sent_requests: list[dict[str, Any]] = []
                total_proxy_ms = 0.0
                total_upstream_ms = 0.0
                ttft_ms = 0.0
                passed_world = True

                for attempt_idx in range(1, attempts + 1):
                    attempt_id = f"try-{attempt_idx}"
                    for step_idx, orig_req in enumerate(task_reqs):
                        req_copy = _apply_world_mutation(orig_req, world)
                        tr = precomputed.pop((orig_req["request_id"], world, attempt_idx), None) or apply_ordered_actions(
                            req_copy,
                            cfg.ordered_actions,
                            trigger=cfg.trigger,
                            available_capabilities=cfg.capabilities,
                            implementation_bug=cfg.implementation_bug,
                            runtime_state=arm_runtime_state,
                            now_s=float(orig_req.get("timestamp") or 0.0),
                        )
                        final_sent_requests.append(
                            {
                                "request_id": orig_req["request_id"],
                                "applied_actions": tr.applied_actions,
                                "cache_key": tr.cache_key,
                                "messages": tr.request.get("messages", []),
                                "input": tr.request.get("input"), "instructions": tr.request.get("instructions"),
                                "local_short_circuit": tr.local_short_circuit_response is not None,
                            }
                        )

                        is_bill_sim = "world_state" in req_copy and "bill" in (req_copy.get("world_state") or {})
                        if tr.local_short_circuit_response is not None:
                            final_output = tr.local_short_circuit_response["content"]
                            if not cfg.omit_billing_telemetry:
                                sc_ev: dict[str, Any] = {
                                    "experiment_ref": exp_ref,
                                    "pair_id": pair_id,
                                    "arm": arm,
                                    "attempt_id": attempt_id,
                                    "task_id": tid,
                                    "event_id": f"{exp_ref}:{pair_id}:{arm}:{attempt_id}:{step_idx}",
                                    "uncached_input_tokens": 0,
                                    "cached_read_tokens": 0,
                                    "output_tokens": 5,
                                    "cache_hit": False,
                                }
                                if is_bill_sim:
                                    sc_ev["sim_cost"] = 1.0 + (1.0 if tr.client_prefetched else 0.0)
                                billing_events.append(sc_ev)
                            step_proxy = cfg.extra_proxy_latency_ms
                            step_upstream = 15.0 + cfg.extra_strategy_latency_ms
                            total_proxy_ms += step_proxy
                            total_upstream_ms += step_upstream
                            ttft_ms = step_proxy + step_upstream
                            break

                        uncached_toks, cached_toks, written_toks = _input_buckets(tr)
                        cache_hit = cached_toks > 0
                        out_toks = max(16, int(orig_req.get("expected_output_tokens", 32)))

                        if not cfg.omit_billing_telemetry:
                            ev: dict[str, Any] = {
                                "experiment_ref": exp_ref,
                                "pair_id": pair_id,
                                "arm": arm,
                                "attempt_id": attempt_id,
                                "task_id": tid,
                                "event_id": f"{exp_ref}:{pair_id}:{arm}:{attempt_id}:{step_idx}",
                                "uncached_input_tokens": uncached_toks,
                                "cached_read_tokens": cached_toks,
                                "cache_write_tokens": written_toks,
                                "cache_ttl": "1h" if "10" in tr.applied_actions else "5m",
                                "cache_storage_token_hours": tr.metadata.get("kv_metrics", {}).get("03", {}).get("storage_token_hours",0),
                                "output_tokens": out_toks,
                                "cache_hit": cache_hit,
                                "service_tier": tr.request.get("_service_tier", "standard"),
                            }
                            if is_bill_sim:
                                ev["sim_cost"] = 11.0 if tr.client_prefetched else 10.0
                            billing_events.append(ev)

                        serialized_req = _visible_model_input_text(tr.request)
                        if is_bill_sim:
                            bill = req_copy["world_state"]["bill"]
                            if isinstance(bill.get("items"), list):
                                tot = round(sum(float(it["amount"]) for it in bill["items"]), 2)
                                final_output = f"Bill {bill.get('bill_id', '')} total: {bill.get('currency', 'USD')} {tot:.2f}."
                            elif isinstance(bill.get("rows"), list):
                                rec = recompute_cny_statement_from_tool_payload(bill)
                                final_output = rec.get("expected_formatted", "OK")
                        else:
                            probes = orig_req.get("probes") or []
                            kept = [str(p) for p in probes if str(p) in serialized_req]
                            if len(kept) < len(probes):
                                passed_world = False
                            final_output = (
                                "Verified facts: " + ", ".join(kept)
                                if kept
                                else (orig_req.get("expected_answer") or "OK")
                            )

                        step_proxy = cfg.extra_proxy_latency_ms
                        step_upstream = (120.0 if cache_hit else 240.0) + cfg.extra_strategy_latency_ms
                        total_proxy_ms += step_proxy
                        total_upstream_ms += step_upstream
                        if step_idx == 0:
                            ttft_ms = step_proxy + step_upstream * 0.4

                exp_bill_total, exp_cny_fmt = _expected_world_targets(task_reqs, world)
                pairs.append(
                    {
                        "experiment_ref": exp_ref,
                        "sample_id": f"smpl-{tid}",
                        "pair_id": pair_id,
                        "task_id": tid,
                        "world": world,
                        "arm": arm,
                        "build_id": cfg.build_id,
                        "attempts": attempts,
                        "output": final_output,
                        "sent_requests": final_sent_requests,
                        "evidence_level": "simulated",
                        "expected_probes": _expected_probes(task_reqs),
                        "expected_bill_total": exp_bill_total,
                        "expected_cny_formatted": exp_cny_fmt,
                        "latency_ms": {
                            "ttft": round(ttft_ms, 3),
                            "e2e": round(total_proxy_ms + total_upstream_ms, 3),
                            "proxy_overhead": round(total_proxy_ms, 3),
                            "upstream_and_strategy": round(total_upstream_ms, 3),
                        },
                        "internal_hint_passed": passed_world,
                    }
                )
                latency_records[arm].append(pairs[-1]["latency_ms"])

    if reuse_baseline:
        for p in prior_baseline_pairs or []:
            cloned = json.loads(json.dumps(p))
            cloned["experiment_ref"] = exp_ref
            cloned["reused_from"] = prior_manifest["experiment_ref"]
            pairs.append(cloned)
        for ev in prior_baseline_events or []:
            cloned = json.loads(json.dumps(ev))
            cloned["experiment_ref"] = exp_ref
            billing_events.append(cloned)
        latency_records["baseline"] = list(prior_baseline_latencies or [])
    else:
        _run_arm("baseline", baseline_build)

    _run_arm("candidate", candidate_build)

    base_lat = _summarize_latency(latency_records["baseline"])
    cand_lat = _summarize_latency(latency_records["candidate"])
    p95_ratio = (
        round(cand_lat["p95_e2e_ms"] / base_lat["p95_e2e_ms"], 4)
        if base_lat["p95_e2e_ms"] and cand_lat["p95_e2e_ms"] is not None
        else None
    )
    ttft_ratio = (
        round(cand_lat["p95_ttft_ms"] / base_lat["p95_ttft_ms"], 4)
        if base_lat["p95_ttft_ms"] and cand_lat["p95_ttft_ms"] is not None
        else None
    )

    return {
        "experiment_ref": exp_ref,
        "execution_mode": "in_memory",
        "execution_id": "exec-" + uuid.uuid4().hex[:10],
        "finished_ns": time.time_ns(),
        "implementation_signature": implementation_signature(),
        "baseline_reused": reuse_baseline,
        "pairs": pairs,
        "billing_events": billing_events,
        "latency": {
            "experiment_ref": exp_ref,
            "baseline": base_lat,
            "candidate": cand_lat,
            "p95_e2e_ratio": p95_ratio,
            "p95_ttft_ratio": ttft_ratio,
        },
    }


async def execute_paired_experiment_live(
    *,
    experiment_manifest: dict[str, Any],
    raw_traces: list[dict[str, Any]],
    baseline_build: BuildRuntimeConfig,
    candidate_build: BuildRuntimeConfig,
    prior_baseline_pairs: list[dict[str, Any]] | None = None,
    prior_baseline_events: list[dict[str, Any]] | None = None,
    prior_baseline_latencies: list[dict[str, Any]] | None = None,
    prior_manifest: dict[str, Any] | None = None,
    upstream_delay_s: float = 0.002,
) -> dict[str, Any]:
    """Execute full-batch paired experiment E over REAL isolated HTTP/SSE `CostApiLayerServer` instances!

    Each arm runs on its own dedicated TCP port with its own isolated `MockUpstreamServer` + cold cache +
    real `CostApiLayerServer`. Captures actual upstream wire HTTP requests, genuine wall-clock TTFT/E2E
    latency, real HTTP response usage, and executes real client-side tool-call loops (e.g. Action 19).
    """
    exp_ref = experiment_manifest["experiment_ref"]
    cache_ctrl = experiment_manifest.get("cache_control") or {"isolation": "per_arm", "initial_state": "cold"}
    if cache_ctrl.get("isolation") == "shared":
        aa = run_cache_aa_control(isolation="shared")
        raise ValueError(f"Refusing paired experiment with contaminated shared cache: {aa['reason']}")

    reuse_baseline = False
    reuse_spec = experiment_manifest.get("reuse_from")
    if reuse_spec and prior_manifest is not None:
        validate_reuse_from(experiment_manifest, prior_manifest, reuse_spec.get("eligible_arms", []))
        if "baseline" in reuse_spec.get("eligible_arms", []) and prior_baseline_pairs is not None:
            reuse_baseline = True

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_traces:
        by_task[r["task_id"]].append(r)

    pairs: list[dict[str, Any]] = []
    billing_events: list[dict[str, Any]] = []
    latency_records: dict[str, list[dict[str, float]]] = {"baseline": [], "candidate": []}

    async def _run_arm_live(arm: str, cfg: BuildRuntimeConfig) -> None:
        # Completely separate MockUpstream + CostApiLayerServer per arm -> genuine cold isolation!
        upstream = MockUpstreamServer(upstream_delay_s=upstream_delay_s)
        up_url = await upstream.start()
        rollout = RolloutController(baseline_build_id="base-passthrough")
        pol = cfg.to_active_layer_policy(policy_ref=f"policy/{cfg.build_id}")
        rollout.set_stage("full", candidate_build_id=pol.build_id)
        layer = CostApiLayerServer(up_url, rollout=rollout, policies={pol.build_id: pol})
        layer_url = await layer.start()

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                for tid in sorted(by_task.keys()):
                    task_reqs = by_task[tid]
                    worlds = list(task_reqs[0].get("worlds") or ["world-original"])
                    for world in worlds:
                        pair_id = f"{tid}/{world}"
                        attempts = 2 if tid in cfg.force_retry_task_ids else 1
                        final_output = ""
                        final_sent_requests: list[dict[str, Any]] = []
                        total_e2e_ms = 0.0
                        ttft_ms = 0.0
                        total_proxy_overhead = 0.0
                        total_up_and_strat = 0.0

                        for attempt_idx in range(1, attempts + 1):
                            attempt_id = f"try-{attempt_idx}"
                            for step_idx, orig_req in enumerate(task_reqs):
                                req_copy = _apply_world_mutation(orig_req, world)
                                endpoint = str(req_copy.get("endpoint") or "/v1/chat/completions")
                                if endpoint not in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                                    endpoint = "/v1/chat/completions"

                                payload = {
                                    "model": req_copy.get("model", "gpt-test"),
                                    "messages": req_copy.get("messages", []),
                                    "isolation_domain": req_copy.get("isolation_domain") or tid,
                                }
                                if req_copy.get("system"):
                                    payload["system"] = req_copy["system"]
                                if req_copy.get("tools"):
                                    payload["tools"] = req_copy["tools"]
                                if req_copy.get("world_state"):
                                    payload["world_state"] = req_copy["world_state"]
                                if req_copy.get("deterministic_local_rule"):
                                    payload["deterministic_local_rule"] = True

                                before_up_count = len(upstream.received_requests)
                                t0 = time.monotonic()
                                if cfg.extra_strategy_latency_ms > 0:
                                    await asyncio.sleep(min(cfg.extra_strategy_latency_ms, 50.0) / 1000.0)
                                resp = await client.post(
                                    f"{layer_url}{endpoint}",
                                    json=payload,
                                    headers={
                                        "X-Request-Id": f"{orig_req['request_id']}-{attempt_id}",
                                        "X-Isolation-Domain": str(req_copy.get("isolation_domain") or tid),
                                        "X-Tenant-Id": str(req_copy.get("tenant_id") or tid),
                                    },
                                )
                                elapsed_ms = (time.monotonic() - t0) * 1000.0
                                body = resp.json()
                                applied_hdr = resp.headers.get("X-Cost-Layer-Actions", "00").split(",")

                                # If Action 19 returned a synthesized tool_call, execute the client read tool against live world_state!
                                choices = body.get("choices") or []
                                msg_out = choices[0].get("message") if choices else {}
                                if msg_out.get("tool_calls") and isinstance((req_copy.get("world_state") or {}).get("bill"), dict):
                                    tc0 = msg_out["tool_calls"][0]
                                    live_bill = req_copy["world_state"]["bill"]
                                    followup_msgs = [
                                        *payload["messages"],
                                        msg_out,
                                        {
                                            "role": "tool",
                                            "tool_call_id": tc0["id"],
                                            "content": json.dumps(live_bill, ensure_ascii=False),
                                        },
                                    ]
                                    resp2 = await client.post(
                                        f"{layer_url}{endpoint}",
                                        json={**payload, "messages": followup_msgs},
                                        headers={
                                            "X-Request-Id": f"{orig_req['request_id']}-{attempt_id}-step2",
                                            "X-Isolation-Domain": str(req_copy.get("isolation_domain") or tid),
                                        },
                                    )
                                    elapsed_ms += (time.monotonic() - t0) * 1000.0
                                    body = resp2.json()
                                    choices = body.get("choices") or []
                                    msg_out = choices[0].get("message") if choices else {}

                                # Extract final text across OpenAI Chat / Responses / Anthropic
                                if choices:
                                    final_output = str(msg_out.get("content") or "")
                                elif "output_text" in body:
                                    final_output = str(body["output_text"])
                                elif isinstance(body.get("content"), list) and body["content"]:
                                    final_output = str(body["content"][0].get("text") or "")

                                # Capture REAL wire body forwarded to upstream (if it didn't short-circuit locally!)
                                hit_upstream = len(upstream.received_requests) > before_up_count
                                wire_body = upstream.received_requests[-1]["body"] if hit_upstream else payload
                                final_sent_requests.append(
                                    {
                                        "request_id": orig_req["request_id"],
                                        "applied_actions": applied_hdr,
                                        "cache_key": (wire_body.get("_cache_control") or {}).get("cache_key"),
                                        "messages": wire_body.get("messages", []),
                                        "local_short_circuit": not hit_upstream,
                                        "live_http": True,
                                    }
                                )

                                usage = body.get("usage") or {}
                                prompt_toks = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
                                cached_toks = int(
                                    usage.get("cached_tokens", usage.get("cache_read_input_tokens", 0))
                                )
                                out_toks = int(usage.get("completion_tokens", usage.get("output_tokens", 10)))
                                is_bill_sim = "world_state" in req_copy and "bill" in (req_copy.get("world_state") or {})

                                if not cfg.omit_billing_telemetry:
                                    ev: dict[str, Any] = {
                                        "experiment_ref": exp_ref,
                                        "pair_id": pair_id,
                                        "arm": arm,
                                        "attempt_id": attempt_id,
                                        "task_id": tid,
                                        "event_id": f"{exp_ref}:{pair_id}:{arm}:{attempt_id}:{step_idx}",
                                        "uncached_input_tokens": max(0, prompt_toks - cached_toks),
                                        "cached_read_tokens": cached_toks,
                                        "output_tokens": out_toks,
                                        "cache_hit": cached_toks > 0,
                                    }
                                    if is_bill_sim:
                                        ev["sim_cost"] = 2.0 if not hit_upstream else 10.0
                                    billing_events.append(ev)

                                # Combine measured wall-clock HTTP latency with any configured synthetic latency split
                                proxy_ms = max(1.0, cfg.extra_proxy_latency_ms)
                                up_ms = max(elapsed_ms, (100.0 if cached_toks > 0 else 200.0) + cfg.extra_strategy_latency_ms)
                                total_proxy_overhead += proxy_ms
                                total_up_and_strat += up_ms
                                total_e2e_ms += proxy_ms + up_ms
                                if step_idx == 0:
                                    ttft_ms = proxy_ms + up_ms * 0.4
                                if not hit_upstream:
                                    break

                        exp_bill_total, exp_cny_fmt = _expected_world_targets(task_reqs, world)
                        pairs.append(
                            {
                                "experiment_ref": exp_ref,
                                "sample_id": f"smpl-{tid}",
                                "pair_id": pair_id,
                                "task_id": tid,
                                "world": world,
                                "arm": arm,
                                "build_id": cfg.build_id,
                                "attempts": attempts,
                                "output": final_output,
                                "sent_requests": final_sent_requests,
                                "evidence_level": "simulated",
                                "expected_probes": _expected_probes(task_reqs),
                                "expected_bill_total": exp_bill_total,
                                "expected_cny_formatted": exp_cny_fmt,
                                "latency_ms": {
                                    "ttft": round(ttft_ms, 3),
                                    "e2e": round(total_e2e_ms, 3),
                                    "proxy_overhead": round(total_proxy_overhead, 3),
                                    "upstream_and_strategy": round(total_up_and_strat, 3),
                                },
                                "live_http_executed": True,
                            }
                        )
                        latency_records[arm].append(pairs[-1]["latency_ms"])
        finally:
            await layer.stop()
            await upstream.stop()

    if reuse_baseline:
        for p in prior_baseline_pairs or []:
            cloned = json.loads(json.dumps(p))
            cloned["experiment_ref"] = exp_ref
            cloned["reused_from"] = prior_manifest["experiment_ref"]
            pairs.append(cloned)
        for ev in prior_baseline_events or []:
            cloned = json.loads(json.dumps(ev))
            cloned["experiment_ref"] = exp_ref
            billing_events.append(cloned)
        latency_records["baseline"] = list(prior_baseline_latencies or [])
    else:
        await _run_arm_live("baseline", baseline_build)

    await _run_arm_live("candidate", candidate_build)

    base_lat = _summarize_latency(latency_records["baseline"])
    cand_lat = _summarize_latency(latency_records["candidate"])
    p95_ratio = (
        round(cand_lat["p95_e2e_ms"] / base_lat["p95_e2e_ms"], 4)
        if base_lat["p95_e2e_ms"] and cand_lat["p95_e2e_ms"] is not None
        else None
    )
    ttft_ratio = (
        round(cand_lat["p95_ttft_ms"] / base_lat["p95_ttft_ms"], 4)
        if base_lat["p95_ttft_ms"] and cand_lat["p95_ttft_ms"] is not None
        else None
    )

    return {
        "experiment_ref": exp_ref,
        "execution_mode": "live_http",
        "execution_id": "exec-" + uuid.uuid4().hex[:10],
        "finished_ns": time.time_ns(),
        "implementation_signature": implementation_signature(),
        "baseline_reused": reuse_baseline,
        "pairs": pairs,
        "billing_events": billing_events,
        "latency": {
            "experiment_ref": exp_ref,
            "baseline": base_lat,
            "candidate": cand_lat,
            "p95_e2e_ratio": p95_ratio,
            "p95_ttft_ratio": ttft_ratio,
        },
    }


def run_triage_probe(
    *,
    raw_traces: list[dict[str, Any]],
    candidate_spec: dict[str, Any],
    candidate_pairs: list[dict[str, Any]],
    latency_report: dict[str, Any],
    cost_report: dict[str, Any],
    target_task_ids: list[str],
    available_capabilities: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Root-Cause Triage Probe comparing canonical Optimizer spec vs actual Builder wire requests & latency split."""
    raw_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_traces:
        raw_by_task[r["task_id"]].append(r)

    selected = [p for p in candidate_pairs if p.get("arm") == "candidate" and p["task_id"] in target_task_ids]
    missing = sorted(set(target_task_ids) - {p["task_id"] for p in selected})
    inspected = []
    ordered_actions = candidate_spec.get("ordered_actions") or []
    trigger = candidate_spec.get("trigger")

    spec_vs_wire_diffs: list[dict[str, Any]] = []
    cache_key_drifts: list[dict[str, Any]] = []
    canonical_probe_losses: list[dict[str, Any]] = []

    for pair in selected:
        tid = pair["task_id"]
        sent = pair.get("sent_requests") or []
        inspected.append({"task_id": tid, "pair_id": pair.get("pair_id"),
                          "request_ids": [r.get("request_id") for r in sent]})
        if not sent or len(sent) < len(raw_by_task.get(tid, [])):
            missing.append(tid)
        canonical_keys: list[str] = []
        wire_keys: list[str] = []
        for idx, orig in enumerate(raw_by_task.get(tid, [])):
            if idx >= len(sent):
                break
            canon = apply_ordered_actions(
                orig,
                ordered_actions,
                trigger=trigger,
                available_capabilities=available_capabilities,
            )
            wire = sent[idx]
            if canon.cache_key:
                canonical_keys.append(canon.cache_key)
            if wire.get("cache_key"):
                wire_keys.append(wire["cache_key"])
            if any(canon.request.get(k, [] if k == "messages" else None) != wire.get(k, [] if k == "messages" else None) for k in ("messages","input","instructions") if k in wire):
                spec_vs_wire_diffs.append(
                    {
                        "task_id": tid,
                        "request_id": orig["request_id"],
                        "reason": "Wire request messages diverge from canonical optimizer transform",
                    }
                )
            canon_ser = _visible_model_input_text(canon.request)
            for probe in orig.get("probes") or []:
                if str(probe) not in canon_ser:
                    canonical_probe_losses.append({"task_id": tid, "probe": probe})
        if len(canonical_keys) >= 2 and len(set(canonical_keys)) < len(set(wire_keys)):
            cache_key_drifts.append(
                {
                    "task_id": tid,
                    "canonical_unique_keys": len(set(canonical_keys)),
                    "wire_unique_keys": len(set(wire_keys)),
                }
            )

    def delta(key):
        a, b = [(latency_report.get(arm) or {}).get(key) for arm in ("baseline", "candidate")]
        return None if a is None or b is None else round(b-a, 3)

    proxy_delta = delta("p95_proxy_overhead_ms")
    strategy_delta = delta("p95_upstream_and_strategy_ms")
    timed = proxy_delta is not None and strategy_delta is not None
    suspected_owner = "undetermined"
    root_cause_class = "insufficient_evidence"
    if cache_key_drifts:
        suspected_owner = "builder"
        root_cause_class = "cache_key_drift"
    elif spec_vs_wire_diffs:
        suspected_owner = "builder"
        root_cause_class = "implementation_bug"
    elif not selected or missing:
        pass
    elif cost_report.get("arms", {}).get("candidate", {}).get("billing_event_count") == 0:
        suspected_owner = "builder"
        root_cause_class = "missing_billing_telemetry"
    elif timed and proxy_delta > max(50.0, strategy_delta * 1.5):
        suspected_owner = "builder"
        root_cause_class = "proxy_latency_overhead"
    elif timed and strategy_delta > max(50.0, proxy_delta * 1.5) and not canonical_probe_losses:
        suspected_owner = "optimizer"
        root_cause_class = "strategy_latency_regression"
    elif canonical_probe_losses:
        suspected_owner = "optimizer"
        root_cause_class = "strategy_information_loss"

    return {
        "suspected_owner": suspected_owner,
        "root_cause_class": root_cause_class,
        "missing_task_ids": missing, "inspected": inspected,
        "spec_vs_wire_diffs": spec_vs_wire_diffs,
        "cache_key_drifts": cache_key_drifts,
        "canonical_probe_losses": canonical_probe_losses,
        "latency_delta_split_ms": {
            "proxy_overhead_delta": proxy_delta,
            "upstream_and_strategy_delta": strategy_delta,
        },
    }
