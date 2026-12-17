"""Complete 4-Layer Agent Cost Law Engine (Tool C / CT).

- Layer 1: J(π) = [Σ_i a_i C_i(π) + C_shared(π) + C_amortized(π)] / Σ_i a_i S_i(π)
  (and optional per-1M delivered tokens, break-even task count, exogenous cancellation separation)
- Layer 2: Mutually exclusive token input accounting C_in = Σ_b(p^u U + p^h H + Σ_τ p^w_τ W_τ),
  output categories (visible/reasoning/rejected predicted tokens without double counting),
  per-request & modality fees, cache storage integration (token·hours), contract adjustments
- Layer 3: Single-block lifecycle C_b = p*s*[e + ρ*r + Σ(w_j - ρ)], single-turn formula
  (I1, h, N, g, y, B), 4 economic profitability rules, small-model cold/hot handoff thresholds
- Layer 4: Self-hosted GPU pool card-hours + P/D KV transfer + speculative decoding GPU-sec/token,
  and external tool/service fees (count + duration + data volume)
- Statistical Inference: 2,000-resample paired bootstrap 95% CI, Newcombe one-sided paired
  lower bound & exact zero-regression gross risk upper bound, coverage-adjusted bound f*Δ-(1-f)
- Invoice Reconciliation: provider_request_id join with explicit unattributed residual tracking.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Verbatim reference contract from Action Space §27
# ---------------------------------------------------------------------------

def cost_per_success(tasks: list[dict[str, Any]], amortized_cost: float = 0.0) -> float | None:
    """One item per original task; `total_cost` includes its failed attempts and retries."""
    if not math.isfinite(amortized_cost) or amortized_cost < 0:
        raise ValueError("invalid amortized cost")
    total = float(amortized_cost)
    successes = 0
    for task in tasks:
        cost, outcome = task.get("total_cost"), task.get("success")
        if cost is None or outcome is None:
            return None
        if type(outcome) is not bool or not math.isfinite(cost) or cost < 0:
            raise ValueError("invalid task result")
        total += float(cost)
        successes += int(outcome)
    return total / successes if successes else None


# ---------------------------------------------------------------------------
# Layer 2: Mutually Exclusive Token Normalization & Single-Call Pricing
# ---------------------------------------------------------------------------

def normalize_usage_raw(usage: dict[str, Any]) -> dict[str, float]:
    """Convert raw provider usage into mutually exclusive billing quantities (U, H, W_by_ttl, O).

    Handles both OpenAI-style (where `prompt_tokens` includes `cached_tokens`) and Anthropic-style
    (where `input_tokens` excludes `cache_read_input_tokens` and `cache_creation_input_tokens`).
    """
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    split = usage.get("cache_write_by_ttl", details.get("cache_write_by_ttl"))
    if split is not None:
        if not isinstance(split, dict) or details.get("cache_write_by_ttl", split) != split:
            raise ValueError("Conflicting TTL-specific writes")
        total = sum(float(v) for v in split.values())
        if any(float(block.get("cache_write_tokens",total)) != total for block in (usage, details)):
            raise ValueError("Conflicting total and TTL-specific writes")
        if any(not math.isfinite(float(v)) or float(v)<0 for v in split.values()):
            raise ValueError("Invalid TTL-specific writes")
    # Input tokens
    if "uncached_input_tokens" in usage:
        u = float(usage.get("uncached_input_tokens", 0.0))
        h = float(usage.get("cached_read_tokens", 0.0))
        w_default = float(usage.get("cache_write_tokens", 0.0))
    elif "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        # Anthropic style: input_tokens is already uncached
        u = float(usage.get("input_tokens", 0.0))
        h = float(usage.get("cache_read_input_tokens", 0.0))
        w_default = float(usage.get("cache_creation_input_tokens", 0.0))
    else:
        # OpenAI Chat & Responses style: prompt_tokens / input_tokens includes cached_tokens
        prompt = float(usage.get("prompt_tokens", usage.get("input_tokens", 0.0)))
        h = float(usage.get("cached_tokens", details.get("cached_tokens", 0.0)))
        w_default = float(usage.get("cache_write_tokens", details.get("cache_write_tokens", 0.0)))
        if split is not None:
            w_default = total
        if h + w_default > prompt:
            raise ValueError("Cache counters exceed inclusive input")
        u = prompt - h - w_default

    # Multi-TTL cache writes
    w_by_ttl: dict[str, float] = {}
    if split is not None:
        for ttl_k, qty in split.items():
            w_by_ttl[str(ttl_k)] = float(qty)
    elif w_default > 0:
        w_by_ttl[str(usage.get("cache_ttl", "default"))] = w_default

    # Output tokens (avoid double-counting reasoning tokens already inside total completion_tokens/output_tokens)
    out_total = float(usage.get("output_tokens", usage.get("completion_tokens", 0.0)))
    out_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    reasoning = float(
        usage.get(
            "reasoning_tokens",
            out_details.get("reasoning_tokens", 0.0),
        )
    )
    rejected_pred = float(
        usage.get(
            "rejected_prediction_tokens",
            out_details.get("rejected_prediction_tokens", 0.0),
        )
    )
    if usage.get("output_excludes_reasoning"):
        out_total += reasoning
    if usage.get("output_excludes_rejected_prediction"):
        out_total += rejected_pred

    return {
        "uncached_input_tokens": max(0.0, u),
        "cached_read_tokens": max(0.0, h),
        "cache_write_tokens": sum(w_by_ttl.values()),
        "cache_write_by_ttl": w_by_ttl,  # type: ignore[dict-item]
        "output_tokens": max(0.0, out_total),
        "reasoning_tokens": max(0.0, reasoning),
        "rejected_prediction_tokens": max(0.0, rejected_pred),
    }


def compute_tool_fee(event: dict[str, Any], pricing: dict[str, Any] | None = None) -> float:
    """Layer 4 external tool/service fee: count*unit_price + duration_s*sec_price + data_gb*gb_price."""
    fee = float(event.get("tool_fee", 0.0))
    tool_rates = (pricing or {}).get("tool_rates") or {}
    for item in event.get("tool_billing_items") or []:
        sku = str(item.get("sku", "default"))
        r = tool_rates.get(sku) or {}
        fee += float(item.get("count", 0.0)) * float(item.get("unit_price", r.get("per_call", 0.0)))
        fee += float(item.get("duration_s", 0.0)) * float(item.get("sec_price", r.get("per_sec", 0.0)))
        fee += float(item.get("data_gb", 0.0)) * float(item.get("gb_price", r.get("per_gb", 0.0)))
    return fee


def compute_self_hosted_gpu_cost(
    *,
    gpu_hours: float,
    gpu_hour_rate: float,
    power_cost: float = 0.0,
    kv_transfer_gb: float = 0.0,
    network_gb_rate: float = 0.0,
    storage_cost: float = 0.0,
) -> float:
    """Layer 4 self-hosted inference resource pool cost."""
    return round(
        gpu_hours * gpu_hour_rate + power_cost + kv_transfer_gb * network_gb_rate + storage_cost,
        8,
    )


def compute_speculative_decoding_cost_per_token(
    *,
    draft_gpu_sec: float,
    draft_gpu_sec_rate: float,
    target_verify_gpu_sec: float,
    target_gpu_sec_rate: float,
    reject_overhead_gpu_sec: float = 0.0,
    committed_tokens: int,
) -> float | None:
    """Layer 4 speculative decoding resource cost per committed token."""
    if committed_tokens <= 0:
        return None
    total = (
        draft_gpu_sec * draft_gpu_sec_rate
        + (target_verify_gpu_sec + reject_overhead_gpu_sec) * target_gpu_sec_rate
    )
    return total / committed_tokens


def event_monetary_cost(event: dict[str, Any], pricing: dict[str, Any] | None) -> tuple[float | None, float, dict[str, float]]:
    """Return `(monetary_cost_or_none, proxy_weighted_units, breakdown)` for a single billing event."""
    breakdown = {
        "api_input": 0.0,
        "api_cache_read": 0.0,
        "api_cache_write": 0.0,
        "api_output": 0.0,
        "api_other_modality": 0.0,
        "cache_storage": 0.0,
        "self_hosted_gpu": 0.0,
        "tool_and_external": 0.0,
    }

    # Direct simulation unit cost (e.g. Action 19 bill benchmark: upstream=10, client_read=1, local=1)
    if "sim_cost" in event and event["sim_cost"] is not None:
        val = float(event["sim_cost"])
        breakdown["api_input"] = val
        return val, val, breakdown

    norm = normalize_usage_raw(event)
    u = float(norm["uncached_input_tokens"])
    h = float(norm["cached_read_tokens"])
    w_by_ttl: dict[str, float] = norm["cache_write_by_ttl"]  # type: ignore[assignment]
    w_total = float(norm["cache_write_tokens"])
    out_tok = float(norm["output_tokens"])

    # Proxy normal-input-token equivalents (Cost Law reference weights: U=1, H=0.2, W=1.25, O=4)
    proxy_units = u * 1.0 + h * 0.2 + w_total * 1.25 + out_tok * 4.0

    # Tool & GPU costs
    tool_fee = compute_tool_fee(event, pricing)
    gpu_fee = 0.0
    if event.get("gpu_hours") is not None:
        gpu_rate = float(event.get("gpu_hour_rate") or ((pricing or {}).get("gpu_hour_rate") or 0.0))
        gpu_fee = compute_self_hosted_gpu_cost(
            gpu_hours=float(event["gpu_hours"]),
            gpu_hour_rate=gpu_rate,
            power_cost=float(event.get("power_cost", 0.0)),
            kv_transfer_gb=float(event.get("kv_transfer_gb", 0.0)),
            network_gb_rate=float(event.get("network_gb_rate", 0.0)),
            storage_cost=float(event.get("gpu_storage_cost", 0.0)),
        )

    # Cache storage fee (token·hours × rate)
    storage_fee = 0.0
    if event.get("cache_storage_token_hours"):
        st_unit = (pricing or {}).get("storage_unit", "per_1M_token_hours")
        st_div = 1_000_000.0 if st_unit == "per_1M_token_hours" else (1_000.0 if st_unit == "per_1k_token_hours" else 1.0)
        st_rate = float(
            event.get("cache_storage_rate")
            if event.get("cache_storage_rate") is not None
            else ((pricing or {}).get("rates") or {}).get("cache_storage", 0.0)
        )
        storage_fee = float(event["cache_storage_token_hours"]) * st_rate / st_div

    # Modality & per-request fees
    other_fee = float(event.get("per_request_fee", 0.0))
    other_fee += float(event.get("image_count", 0.0)) * float(((pricing or {}).get("rates") or {}).get("per_image", 0.0))
    other_fee += float(event.get("audio_video_seconds", 0.0)) * float(((pricing or {}).get("rates") or {}).get("per_av_sec", 0.0))

    if not pricing or not pricing.get("rates"):
        if gpu_fee > 0 and event.get("self_hosted_only"):
            breakdown["self_hosted_gpu"] = gpu_fee
            breakdown["tool_and_external"] = tool_fee
            return gpu_fee + tool_fee + storage_fee, proxy_units, breakdown
        return None, proxy_units, breakdown

    rates = pricing["rates"]
    # Support optional service-tier multiplier (e.g., batch = 0.5 on input/output, same cache_read)
    tier = str(event.get("service_tier") or "standard")
    tier_rates = (pricing.get("tier_rates") or {}).get(tier) or rates

    unit = pricing.get("unit", "per_1M_tokens")
    if unit == "per_1M_tokens":
        divisor = 1_000_000.0
    elif unit == "per_1k_tokens":
        divisor = 1_000.0
    else:
        divisor = 1.0

    p_u = float(tier_rates.get("input", rates.get("input", 1.0)))
    p_h = float(tier_rates.get("cached_read", rates.get("cached_read", 0.2 * p_u)))
    p_o = float(tier_rates.get("output", rates.get("output", 4.0 * p_u)))

    # Multi-TTL cache write prices
    ttl_prices = tier_rates.get("cache_write_by_ttl") or rates.get("cache_write_by_ttl") or {}
    default_p_w = float(tier_rates.get("cache_write", rates.get("cache_write", p_u)))
    c_write = 0.0
    for ttl_k, qty in w_by_ttl.items():
        pw = float(ttl_prices.get(ttl_k, default_p_w))
        c_write += qty * pw / divisor

    c_in = u * p_u / divisor
    c_hit = h * p_h / divisor
    c_out = out_tok * p_o / divisor

    breakdown["api_input"] = c_in
    breakdown["api_cache_read"] = c_hit
    breakdown["api_cache_write"] = c_write
    breakdown["api_output"] = c_out
    breakdown["api_other_modality"] = other_fee
    breakdown["cache_storage"] = storage_fee
    breakdown["self_hosted_gpu"] = gpu_fee
    breakdown["tool_and_external"] = tool_fee

    monetary = sum(breakdown.values())
    return monetary, proxy_units, breakdown


# ---------------------------------------------------------------------------
# Layer 3: Analytical Cost Law Formulas & 4 Economic Profitability Conditions
# ---------------------------------------------------------------------------

def single_block_lifecycle_cost(
    *,
    block_tokens: float,
    unit_price: float,
    entry_mult: float,
    rho: float,
    subsequent_uses: int,
    rewrite_mults: list[float] | None = None,
) -> float:
    """C_b = p * s * [e + ρ*r + Σ_j(w_j - ρ)] from Cost Law Layer 3."""
    rewrites = sum((w - rho) for w in (rewrite_mults or []))
    return unit_price * block_tokens * (entry_mult + rho * subsequent_uses + rewrites)


def single_turn_cost_law(
    *,
    i1_tokens: float,
    h_hit_ratio: float,
    n_calls: int,
    g_new_per_call: float,
    y_output_per_call: float,
    b_break_tokens: float = 0.0,
    rho: float = 0.2,
    o_ratio: float = 4.0,
    unit_price: float = 1.0,
) -> dict[str, float]:
    """Exact single-turn special-case Cost Law breakdown (`I1, h, N, g, y, B`)."""
    first_call = i1_tokens * (1.0 - (1.0 - rho) * h_hit_ratio)
    i1_residency = rho * i1_tokens * max(0, n_calls - 1)
    new_entry = g_new_per_call * max(0, n_calls - 1)
    new_residency = rho * g_new_per_call * max(0, n_calls - 1) * max(0, n_calls - 2) / 2.0
    output_term = o_ratio * y_output_per_call * n_calls
    break_term = (1.0 - rho) * b_break_tokens
    total = unit_price * (first_call + i1_residency + new_entry + new_residency + output_term + break_term)
    return {
        "total": round(total, 6),
        "first_call": round(unit_price * first_call, 6),
        "start_context_residency": round(unit_price * i1_residency, 6),
        "new_content_entry": round(unit_price * new_entry, 6),
        "new_content_residency": round(unit_price * new_residency, 6),
        "output": round(unit_price * output_term, 6),
        "cache_break_penalty": round(unit_price * break_term, 6),
    }


def should_drop_dead_block(*, block_size: float, remaining_calls: int, invalidated_suffix: float, rho: float = 0.2) -> bool:
    """Condition 1: Drop dead block iff r > ((1 - ρ) / ρ) * (x / s)."""
    if block_size <= 0 or rho <= 0:
        return False
    return remaining_calls > ((1.0 - rho) / rho) * (invalidated_suffix / block_size)


def should_keep_idle_tail_block(*, idle_calls_g: int, rho: float = 0.2) -> bool:
    """Condition 2: Keep idle tail block needed later iff (g + 1) * ρ < 1."""
    return (idle_calls_g + 1) * rho < 1.0


def order_independent_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Condition 3: Order independent serial work segments by ascending `new_tokens / calls`."""
    return sorted(tasks, key=lambda t: float(t["new_tokens"]) / max(1, int(t.get("calls", 1))))


def should_delegate_subtask(
    *,
    main_context_c: float,
    sub_prefix_b: float,
    steps_n: int,
    handoff_tokens_t: float,
    rho: float = 0.2,
    o_ratio: float = 4.0,
) -> bool:
    """Condition 4: Delegate iff ρ * n * (C - B) > (1 - ρ) * B + (o + 1) * t."""
    return rho * steps_n * (main_context_c - sub_prefix_b) > (1.0 - rho) * sub_prefix_b + (o_ratio + 1.0) * handoff_tokens_t


def small_model_cold_handoff_max_price_ratio(*, consecutive_steps_l: int, rho: float = 0.2) -> float:
    """Cost Law §3: Cold small-model handoff profitable iff p_small/p_large < ρ*L / (1 + ρ*(L - 1))."""
    return (rho * consecutive_steps_l) / (1.0 + rho * (consecutive_steps_l - 1))


def small_model_minimal_context_max_price_ratio(*, main_context_c: float, needed_context_n: float, rho: float = 0.2) -> float:
    """Cost Law §3: Minimal-context cold small-model profitable iff p_small/p_large < ρ * C / n."""
    return rho * main_context_c / max(1.0, needed_context_n)


def compute_break_even_tasks(*, fixed_investment: float, net_saving_per_task: float) -> int | None:
    """Return minimum tasks required to amortize one-time investment (distill/script/index)."""
    if fixed_investment <= 0:
        return 0
    if net_saving_per_task <= 0:
        return None
    return int(math.ceil(fixed_investment / net_saving_per_task))


# ---------------------------------------------------------------------------
# Statistical Inference (Paired Bootstrap 95% CI, Newcombe Bound, Coverage Bound)
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(
    baseline_per_unit: list[float],
    candidate_per_unit: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261127,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """2,000-resample paired bootstrap CI for total saving ratio & mean delta (Cost Law §14)."""
    n = len(baseline_per_unit)
    if n == 0 or len(candidate_per_unit) != n:
        return {"delta_ci_95": None, "saving_ratio_ci_95": None, "resamples": 0}
    if n == 1:
        b0, c0 = baseline_per_unit[0], candidate_per_unit[0]
        d = b0 - c0
        sr = (d / b0) if b0 > 0 else None
        return {
            "delta_ci_95": [round(d, 6), round(d, 6)],
            "saving_ratio_ci_95": [round(sr, 6), round(sr, 6)] if sr is not None else None,
            "resamples": 1,
        }

    rng = random.Random(seed)
    deltas: list[float] = []
    ratios: list[float] = []
    for _ in range(n_resamples):
        sum_b = 0.0
        sum_c = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sum_b += baseline_per_unit[idx]
            sum_c += candidate_per_unit[idx]
        deltas.append((sum_b - sum_c) / n)
        if sum_b > 0:
            ratios.append((sum_b - sum_c) / sum_b)
    deltas.sort()
    ratios.sort()
    lo_i = max(0, int(math.floor((alpha / 2.0) * len(deltas))))
    hi_i = min(len(deltas) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(deltas))) - 1)
    r_lo = max(0, int(math.floor((alpha / 2.0) * len(ratios)))) if ratios else 0
    r_hi = min(len(ratios) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(ratios))) - 1) if ratios else 0
    return {
        "delta_ci_95": [round(deltas[lo_i], 6), round(deltas[hi_i], 6)],
        "saving_ratio_ci_95": [round(ratios[r_lo], 6), round(ratios[r_hi], 6)] if ratios else None,
        "resamples": n_resamples,
    }


def newcombe_paired_lower_bound(
    *,
    both_pass: int,
    only_baseline_pass: int,
    only_candidate_pass: int,
    both_fail: int,
    z: float = 1.6448536,  # one-sided 95%
) -> dict[str, Any]:
    """One-sided 95% lower bound for paired binary success delta (candidate - baseline) + exact gross regression bound.

    Also computes the exact one-sided 95% upper bound on gross regression probability `P(base=1, cand=0)`
    using Clopper-Pearson when `only_baseline_pass == 0`: `1 - 0.05^(1/n)` (which equals 1.49% at n=200!).
    """
    n = both_pass + only_baseline_pass + only_candidate_pass + both_fail
    if n <= 0:
        return {"paired_delta": None, "one_sided_95_lower_bound": None, "gross_regression_95_upper_bound": None}
    p_cand = (both_pass + only_candidate_pass) / n
    p_base = (both_pass + only_baseline_pass) / n
    delta = p_cand - p_base
    # Discordant paired variance (Wald-Newcombe hybrid with Wilson margins)
    b_rate = only_baseline_pass / n
    c_rate = only_candidate_pass / n
    var = (b_rate + c_rate - (c_rate - b_rate) ** 2) / n
    se = math.sqrt(max(0.0, var))
    # Continuity-aware Wilson fallback when discordant variance == 0
    if se == 0.0:
        half_w = (z * z) / (n + z * z)
        lower = delta - half_w
    else:
        lower = delta - z * se

    if only_baseline_pass == 0:
        gross_upper = 1.0 - (0.05 ** (1.0 / n))
    else:
        # Wilson one-sided 95% upper bound on b_rate
        denom = 1.0 + (z * z) / n
        center = b_rate + (z * z) / (2.0 * n)
        rad = z * math.sqrt((b_rate * (1.0 - b_rate) + (z * z) / (4.0 * n)) / n)
        gross_upper = min(1.0, (center + rad) / denom)

    return {
        "n": n,
        "paired_delta": round(delta, 6),
        "one_sided_95_lower_bound": round(max(-1.0, lower), 6),
        "gross_regression_95_upper_bound": round(gross_upper, 6),
    }


def coverage_adjusted_lower_bound(*, judgeable_coverage_f: float, observed_delta: float) -> float:
    """Cost Law §15 conservative full-population lower bound: `f * Δ - (1 - f)`."""
    return round(judgeable_coverage_f * observed_delta - (1.0 - judgeable_coverage_f), 6)


# ---------------------------------------------------------------------------
# Invoice Reconciliation (Cost Law §1 Minimal Delivery Pack)
# ---------------------------------------------------------------------------

def reconcile_invoice_lines(
    *,
    model_calls: list[dict[str, Any]],
    invoice_lines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconcile per-call estimates against provider invoice lines by `provider_request_id`."""
    call_by_req = {str(c["provider_request_id"]): c for c in model_calls if c.get("provider_request_id")}
    matched_amount = 0.0
    unattributed_amount = 0.0
    matched_lines = 0
    unattributed_lines: list[dict[str, Any]] = []

    for line in invoice_lines:
        net = float(line.get("net_amount", 0.0))
        prid = line.get("provider_request_id_if_available") or line.get("provider_request_id")
        if prid and str(prid) in call_by_req:
            matched_amount += net
            matched_lines += 1
        else:
            unattributed_amount += net
            unattributed_lines.append({"line_id": line.get("line_id"), "sku": line.get("sku"), "net_amount": net})

    return {
        "invoice_total": round(matched_amount + unattributed_amount, 6),
        "matched_amount": round(matched_amount, 6),
        "unattributed_residual": round(unattributed_amount, 6),
        "matched_lines": matched_lines,
        "unattributed_lines": unattributed_lines,
    }


# ---------------------------------------------------------------------------
# Main Full-Batch Experiment Cost Accountant (Tool C / CT)
# ---------------------------------------------------------------------------

def account_experiment_costs(
    *,
    experiment_ref: str,
    billing_events: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    pricing: dict[str, Any] | None,
    shared_costs_by_arm: dict[str, float] | None = None,
    amortized_costs_by_arm: dict[str, float] | None = None,
    task_weights: dict[str, float] | None = None,
    contract_adjustments_by_arm: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Join billing events and task outcomes by `(experiment_ref, pair_id, arm)` and compute complete Cost Law J."""
    seen_event_ids: set[str] = set()
    deduped_events: list[dict[str, Any]] = []
    duplicate_events_ignored = 0

    for ev in billing_events:
        if ev.get("experiment_ref") and ev["experiment_ref"] != experiment_ref:
            raise ValueError(
                f"Version mismatch: billing event belongs to {ev['experiment_ref']!r}, expected {experiment_ref!r}"
            )
        eid = ev.get("event_id")
        if eid is not None:
            if eid in seen_event_ids:
                duplicate_events_ignored += 1
                continue
            seen_event_ids.add(eid)
        deduped_events.append(ev)

    arms_cost: dict[str, float] = defaultdict(float)
    arms_proxy: dict[str, float] = defaultdict(float)
    arms_attempts: dict[str, int] = defaultdict(int)
    arms_cache_hits: dict[str, int] = defaultdict(int)
    arms_cache_reqs: dict[str, int] = defaultdict(int)
    arms_delivered_tokens: dict[str, float] = defaultdict(float)
    arms_breakdown: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    arm_task_costs: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    arm_task_proxy: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    missing_pricing = False

    weights = task_weights or {}
    for ev in deduped_events:
        arm = str(ev["arm"])
        tid = str(ev.get("task_id") or "shared")
        w = float(weights.get(tid, 1.0))
        monetary, proxy, bd = event_monetary_cost(ev, pricing)
        if monetary is None:
            missing_pricing = True
        else:
            arms_cost[arm] += w * monetary
            arm_task_costs[arm][tid] += monetary
        arms_proxy[arm] += w * proxy
        arm_task_proxy[arm][tid] += proxy
        arms_attempts[arm] += 1
        arms_delivered_tokens[arm] += float(ev.get("output_tokens", ev.get("completion_tokens", 0.0)))
        for bk, bv in bd.items():
            arms_breakdown[arm][bk] += w * bv
        if "cache_hit" in ev:
            arms_cache_reqs[arm] += 1
            if ev["cache_hit"]:
                arms_cache_hits[arm] += 1

    # Deduplicate task outcomes per arm by original `task_id`
    # Exogenous cancellations tracked separately so they never inflate candidate success rate!
    task_world_outcomes: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    exogenous_cancelled: dict[str, set[str]] = defaultdict(set)
    for out in outcomes:
        if out.get("experiment_ref") and out["experiment_ref"] != experiment_ref:
            raise ValueError(
                f"Version mismatch: outcome belongs to {out['experiment_ref']!r}, expected {experiment_ref!r}"
            )
        arm = str(out["arm"])
        tid = str(out["task_id"])
        if out.get("exogenous_cancelled"):
            exogenous_cancelled[arm].add(tid)
        task_world_outcomes[arm][tid].add(str(out["outcome"]))

    shared_map = shared_costs_by_arm or {}
    amort_map = amortized_costs_by_arm or {}
    adj_map = contract_adjustments_by_arm or {}

    arm_reports: dict[str, Any] = {}
    all_arms = sorted(set(arms_proxy.keys()) | set(task_world_outcomes.keys()))
    for arm in all_arms:
        success_tasks = 0
        weighted_success = 0.0
        failed_tasks = 0
        unknown_tasks = 0
        for tid, statuses in task_world_outcomes[arm].items():
            if tid in exogenous_cancelled[arm]:
                continue
            w = float(weights.get(tid, 1.0))
            if statuses == {"success"}:
                success_tasks += 1
                weighted_success += w
            elif "unknown" in statuses and "fail" not in statuses:
                unknown_tasks += 1
            else:
                failed_tasks += 1

        c_shared = float(shared_map.get(arm, 0.0))
        c_amort = float(amort_map.get(arm, 0.0))
        c_adj = float(adj_map.get(arm, 0.0))

        total_cost = None if missing_pricing else round(arms_cost[arm] + c_shared + c_amort + c_adj, 6)
        total_proxy = round(arms_proxy[arm], 6)
        j_monetary = (
            round(total_cost / weighted_success, 6)
            if (total_cost is not None and weighted_success > 0)
            else None
        )
        j_proxy = round(total_proxy / weighted_success, 6) if weighted_success > 0 else None
        cost_per_1m_out = (
            round((total_cost / arms_delivered_tokens[arm]) * 1_000_000.0, 6)
            if (total_cost is not None and arms_delivered_tokens[arm] > 0)
            else None
        )

        arm_reports[arm] = {
            "total_cost": total_cost,
            "shared_cost": round(c_shared, 6),
            "amortized_cost": round(c_amort, 6),
            "contract_adjustment": round(c_adj, 6),
            "cost_breakdown": {k: round(v, 6) for k, v in arms_breakdown[arm].items()},
            "total_proxy_units": total_proxy,
            "unique_success_tasks": success_tasks,
            "unique_failed_tasks": failed_tasks,
            "unique_unknown_tasks": unknown_tasks,
            "exogenous_cancelled_tasks": len(exogenous_cancelled[arm]),
            "billing_event_count": arms_attempts[arm],
            "cost_per_success_task": j_monetary,
            "proxy_per_success_task": j_proxy,
            "cost_per_1m_delivered_tokens": cost_per_1m_out,
            "observed_cache_hit_rate": (
                round(arms_cache_hits[arm] / arms_cache_reqs[arm], 4)
                if arms_cache_reqs[arm] > 0
                else None
            ),
        }

    base = arm_reports.get("baseline") or {}
    cand = arm_reports.get("candidate") or {}
    delta_j = None
    savings_ratio = None
    if (
        base.get("cost_per_success_task") is not None
        and cand.get("cost_per_success_task") is not None
    ):
        delta_j = round(base["cost_per_success_task"] - cand["cost_per_success_task"], 6)
        if base["cost_per_success_task"] > 0:
            savings_ratio = round(delta_j / base["cost_per_success_task"], 6)

    delta_proxy_j = None
    if (
        base.get("proxy_per_success_task") is not None
        and cand.get("proxy_per_success_task") is not None
    ):
        delta_proxy_j = round(base["proxy_per_success_task"] - cand["proxy_per_success_task"], 6)

    # Paired bootstrap 95% CI across common tasks
    common_tasks = sorted(set(arm_task_costs.get("baseline", {}).keys()) & set(arm_task_costs.get("candidate", {}).keys()))
    bootstrap_ci = None
    if not missing_pricing and common_tasks:
        bootstrap_ci = paired_bootstrap_ci(
            [arm_task_costs["baseline"][t] for t in common_tasks],
            [arm_task_costs["candidate"][t] for t in common_tasks],
        )

    gaps: list[str] = []
    if missing_pricing:
        gaps.append("pricing missing; monetary cost_per_success_task is null, proxy_units reported")
    if cand.get("unique_success_tasks", 0) == 0:
        gaps.append("candidate unique_success_tasks == 0; cost_per_success_task is null")

    return {
        "experiment_ref": experiment_ref,
        "currency": pricing.get("currency") if pricing else None,
        "unit": pricing.get("unit") if pricing else "proxy_normal_input_tokens",
        "pricing_source_kind": pricing.get("source_kind") if pricing else "unknown",
        "duplicate_events_ignored": duplicate_events_ignored,
        "arms": arm_reports,
        "delta_J": delta_j,
        "savings_ratio": savings_ratio,
        "delta_proxy_J": delta_proxy_j,
        "paired_bootstrap_ci_95": bootstrap_ci,
        "gaps": gaps,
    }


def compute_ablation_marginal(
    *,
    baseline_cost: float,
    only_a_cost: float,
    only_b_cost: float,
    combined_cost: float,
    unit: str = "million_normal_input_tokens",
) -> dict[str, Any]:
    """Compute both total savings and marginal savings of adding B on top of A."""
    return {
        "unit": unit,
        "baseline": round(baseline_cost, 6),
        "only_A": round(only_a_cost, 6),
        "only_B": round(only_b_cost, 6),
        "A_plus_B": round(combined_cost, 6),
        "total_savings_A_plus_B": round(baseline_cost - combined_cost, 6),
        "total_savings_ratio": round((baseline_cost - combined_cost) / baseline_cost, 6) if baseline_cost > 0 else None,
        "marginal_savings_B_given_A": round(only_a_cost - combined_cost, 6),
        "marginal_savings_A_given_B": round(only_b_cost - combined_cost, 6),
    }
