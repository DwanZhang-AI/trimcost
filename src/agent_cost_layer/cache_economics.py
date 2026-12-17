"""Raw-only cache scenarios. No use of historical billing or hit counters."""
from collections import Counter

from .batch import _cost
from .batch_replay import SCENARIOS
from .projections import COLUMNS

# A transparent layer can still benefit from provider reads. Unknown policy:
# replay one explicit assumption and stress it with pre-existing warm prefixes.
AUTO_REPLAY = "most_recent_completed/5m"
METER = (*COLUMNS, "output", "warm", "retained")


def quantities(row, content, cache):
    v = row["groups"].get(content, row["groups"]["00"])
    if cache in ("automatic", "cold"):
        read = hits = 0
        if cache == "automatic" and v["pages"]:
            _, read, _, hits = v["pages"][AUTO_REPLAY]
        # Transparent automatic caching has no separately assumed write surcharge.
        stats = dict(ordinary=v["input"] - read, read=read, write=0, hit_calls=hits)
    else:
        stats = dict(zip(COLUMNS, v["pages"][cache]))
    return dict(**stats, output=row["counts"]["output"], changed=v["changed"], lost=v["lost"],
                warm=v["warm"], retained=v["retained"])


def aggregate(rows, group, cache):
    q = Counter()
    for row in rows:
        q.update(quantities(row, group, cache))
    return q


def price(q, cache, prices):
    ttl = "5m" if cache in ("cold", "automatic") else SCENARIOS[cache][1]
    return _cost(q, q, ttl, prices)


def repriced(q, hits, prices):
    """Replace the partition, never add pre-existing credits to replayed reads."""
    n = q["ordinary"] + q["write"] + q["read"]
    if not 0 <= hits <= n:
        raise ValueError("Impossible cached read count")
    return _cost(q, dict(ordinary=n-hits, read=hits, write=0), "5m", prices)


def passes(baseline, candidate, threshold):
    return baseline > candidate and (baseline-candidate)/baseline >= threshold


def compare_cache(before, after, ref, policy, prices, threshold):
    baseline = price(before, ref, prices)
    candidate = price(after, policy, prices)
    direct = repriced(before, 0, prices)
    rewritten = repriced(after, 0, prices)
    # All deltas are savings. The cache credit may be negative due to writes.
    report = dict(reference=ref, min_ratio=threshold, baseline_read=before["read"],
                  candidate_read=after["read"], baseline_write=before["write"],
                  candidate_write=after["write"], gross=round(direct-rewritten, 9),
                  old_credit=round(direct-baseline, 9), new_credit=round(rewritten-candidate, 9),
                  net=round(baseline-candidate, 9), passed=passes(baseline, candidate, threshold))
    if ref != "automatic":
        return report
    warm = repriced(before, before["warm"], prices)
    if policy == "automatic":
        # Only the exact common initial pages can survive first use after rewriting.
        switch = repriced(after, after["retained"], prices)
        hot = repriced(after, after["warm"], prices)
        report.update(retained=after["retained"], rewarmed=hot)
        report["passed"] &= passes(warm, hot, threshold)
    else:
        # New explicit keys/policies rebuild their own state, including writes.
        # No unproven reads from the old namespace or extra TTL credit.
        switch = candidate
    report.update(old_warm_read=before["warm"], warm_baseline=warm, switch=switch,
                  switch_net=round(warm-switch, 9))
    report["passed"] &= passes(warm, switch, threshold)
    return report


def verified_cost(cost, comp, threshold, *, trial=False):
    """Recheck the same hurdle before recommending, reviewing and loading a trial."""
    base, selected = comp["reference"], comp["selected"]
    if selected.get("live_actions"):
        from .http_search import canonical
        return bool(trial and selected["eligible"] and selected["probe_only"] and
                    selected["actions"] == canonical(selected) and
                    selected["cost"] is None and comp["estimated_delta"] is None and
                    cost["baseline"]==base["cost"] and cost["candidate"] is None and
                    cost["evidence_level"]=="requires_execution" and
                    cost["estimated_delta"] is None and cost["savings_ratio"] is None)
    b, c = base["cost"], selected["cost"]
    live_clock = bool(trial and selected.get("probe_only") and "rules" in selected and
                      base["prices"]["basis"]=="virtual_prefix_byte" and c < b)
    if not (selected["eligible"] and (passes(b, c, threshold) or live_clock)
            and cost["baseline"] == b and cost["candidate"] == c
            and cost["estimated_delta"] == comp["estimated_delta"] == b-c
            and cost["savings_ratio"] == comp["net_savings_ratio"] == (b-c)/b
            and cost["delta_vs_current"] == comp["delta_vs_current"] == (b-c if base["current_known"] else None)):
        return False
    if base["prices"]["basis"] == "virtual_prefix_byte":
        return cost["units"] == "virtual_prefix_units" and base["reference"] == "5m"
    guard = selected["cache_test"]
    probe = trial and selected.get("probe_only") and selected["changed_calls"] and not selected["lost"]
    if not (guard == cost.get("cache_test") and (guard["passed"] or probe) and guard["min_ratio"] == threshold
            and guard["net"] == round(b-c, 9) and guard["reference"] == base["reference"]):
        return False
    if base["reference"] == "automatic" and not probe:
        if not passes(guard["warm_baseline"], guard["switch"], threshold):
            return False
        if selected["cache"] == "automatic" and not passes(guard["warm_baseline"], guard["rewarmed"], threshold):
            return False
    return True
