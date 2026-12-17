"""Domain tools for the raw_batch path in the existing star scheduler."""
from __future__ import annotations

from collections import Counter
import json
import time

from .actions import ACTION_CATALOG, apply_ordered_actions, common_capabilities, validate_action_composition
from .cache_economics import METER, aggregate, compare_cache, price, quantities, verified_cost
from .batch_replay import SCENARIOS
from .limits import TerminalOutcome
from . import session_cache, optimization
from .cache_methods import method
from . import probes, http_search
from .util import digest
from .projections import GROUPS, LAYOUT, SCOPED, actions_for, observations, scan
from .decisions import decide
from .agent_cost import account, estimate

TRACE = "/agents/trace_analyst/work/opportunities.json"
CANDIDATE = "/agents/optimizer/work/candidate.json"
COMPARISON = "/agents/optimizer/work/replay_comparison.json"


def analyze(ctx):
    report = scan(ctx)
    report["mode"] = ctx.orchestrator.optimization_mode
    opportunities = [
        dict(opportunity_id="raw-" + item["action_id"], action_ids=[item["action_id"]],
             evidence_refs=[report["dataset_ref"] + "#" + tid for tid in item["examples"]],
             **item) for item in report["opportunities"]
    ]
    return dict(dataset_ref=report["dataset_ref"], examined_tasks=report["task_count"],
                opportunities=opportunities, workload_summary=report, gaps=report["gaps"])


def unmeasured_only(doc):
    summary = doc["workload_summary"]
    ids = {o["action_id"] for o in doc["opportunities"]}
    if ids & set(summary["measurable_content"]):
        return None
    if ids & {"03", "10"}:
        if summary["totals"].get("missing_timing"):
            return "Cache signal without a complete business clock. No TTL comparison is possible."
        return None
    return "Signals require an instrumented host or business task run. Savings are unknown."


def profile(doc):
    r = doc["workload_summary"]
    return dict(tasks=r["task_count"], calls=r["totals"], baseline=r["configured_baseline"],
                opportunities=[[i["action_id"], i["matched_tasks"], i["capability"]] for i in r["opportunities"]],
                evidence=r["evidence_level"], meter=r["prices"]["basis"], clock=r.get("clock"),
                changed_inputs_policy=("paired_environment" if r["mode"]=="environment" else
                                       "queue_for_future_task_run" if r["paired_test"] else "rework"),
                business_evaluation="not_run")


def search(ctx, strict):
    """Compare complete ordered combinations against one fixed reference for the full batch."""
    rows = observations(ctx)
    doc = ctx.workspace.read_json(TRACE)
    r = doc["workload_summary"]
    meta = ctx.workspace.read_json("/input/meta.json")
    caps = common_capabilities(meta)
    ids = {o["action_id"] for o in doc["opportunities"] if o["capability"] != "unsupported"}
    gates = ctx.workspace.read_json("/input/gates.json")["gates"]
    if meta["prefix_meter"]:
        base, plans = session_cache.compare_windows(rows, meta["prefix_meter"], caps, gates["min_net_savings_ratio"])
        if ctx.orchestrator.environment and base and plans and not any(p["eligible"] for p in plans):
            for p in plans:
                if p["cost"] < base["cost"] and any(v!="5m" for v in p["rules"].values()):
                    p.update(eligible=True, probe_only=True)
        for plan in plans:
            plan["effect"] = digest(plan["rules"])
        return base, plans
    current = r["configured_baseline"]
    if r["unsupported_baseline"]:
        return None, []
    if current not in (None, "cold") and not r["scenarios"]:
        return None, []
    ref = current or "automatic"
    before = aggregate(rows, "00", ref)
    base = price(before, ref, r["prices"])
    plans = []
    direct = "automatic" if ref == "automatic" else "cold"
    caches = [direct, *(SCENARIOS if r["scenarios"] and "03" in ids else ())]
    runner = ctx.orchestrator.environment.host if ctx.orchestrator.environment else ctx.orchestrator.trial_runner
    if getattr(runner,"http_only",False):
        from .http_controls import route_prices
        r=dict(r,prices=route_prices(r["prices"],getattr(runner,"http_route",None)))
        caches=[direct]
    live = ctx.orchestrator.trial_runner is not None and (meta["paired_test"] or ctx.orchestrator.environment is not None)
    host = ctx.orchestrator.environment.host if ctx.orchestrator.environment else None
    page_controls = getattr(host, "page_controls", False)
    variants = SCOPED if live and rows[0]["source"] == "sdk_or_conversation" else ()
    for content in GROUPS + (LAYOUT if meta["allow_layout"] else ()) + variants:
        if content != "00" and not set(content.partition("@")[0].split("+")) <= ids:
            continue
        effect = digest([row["groups"].get(content, row["groups"]["00"]) for row in rows])
        for cache in caches:
            actions = actions_for(content, cache, meta["allow_table_projection"])
            if not validate_action_composition(actions, available_capabilities=caps)["valid"]:
                continue
            q = aggregate(rows, content, cache)
            cost = price(q, cache, r["prices"])
            check = compare_cache(before, q, ref, cache, r["prices"], gates["min_net_savings_ratio"])
            blocked = q["lost"] or strict and q["changed"] or (content != "00" and not q["changed"])
            if cache.endswith("/1h") and "10" not in ids:
                blocked = True
            # With a bounded evaluator, a positive nominal projection may be tested even
            # when the pre-warmed stress test failed. Never authorize deployment here.
            explore = bool(live and not blocked and q["changed"] and cost < base and
                           (base-cost)/base >= gates["min_net_savings_ratio"])
            # A layout edit preserves the question. Its effect on generation needs a bounded trial.
            if (live and not blocked and content == "09" and getattr(runner, "http_profile", None)
                    and r["prices"]["basis"] == "raw_tokens"):
                explore = True
            # The Responses host only receives a key, not internal eviction policy names.
            plans.append(dict(plan=f"{content}|{cache}", content=content, cache=cache, cost=cost,
                              changed_calls=q["changed"], lost=q["lost"], actions=actions,
                              cache_test=check, probe_only=explore and not check["passed"],
                              effect=digest([effect, cache if page_controls else cache != direct]),
                              eligible=bool(not blocked and (check["passed"] or explore))))
    plans.sort(key=lambda p: (p["cost"], len(p["actions"]), p["plan"]))
    if live and not strict:
        raw = r["prices"]["basis"] == "raw_tokens"
        if not raw and getattr(host, "operation_unit", None) in probes.OPERATIONS:
            # A token-only projection cannot establish a reduction in service operations.
            plans = []
        if getattr(runner,"http_profile",None):
            plans = http_search.menu(plans, runner, ids, meta["allow_table_projection"], caps, direct,
                                     hosts=probes.host_capabilities(host), raw=raw)
        elif not any(p["eligible"] for p in plans):
            plans.extend(probes.proposals(ctx.orchestrator, r, direct, caps))
    return dict(reference=ref, current_known=current is not None, cost=base, prices=r["prices"],
                table=meta["allow_table_projection"]), plans


def comparison(base, plans, plan, strict):
    chosen = next(p for p in plans if p["plan"] == plan and p["eligible"])
    if chosen.get("live_actions"):
        return dict(reference=base,selected=chosen,marginal={},unchanged_only=strict,
                    evaluated=len(plans),net_savings_ratio=None,estimated_delta=None,delta_vs_current=None,
                    ablations=[{k:v for k,v in p.items() if k!="actions"} for p in plans],
                    evidence_level="requires_execution",measured_saving=None,deployable=False)
    delta = base["cost"] - chosen["cost"]
    # The marginal value of each removal uses a fresh replay of the surviving actions.
    costs = {(p["content"], p["cache"]):p["cost"] for p in plans}
    marginal = {}
    if "rules" not in chosen:
        content, cache = chosen["content"], chosen["cache"]
        names = content.split("+") if content != "00" else []
        for name in names:
            other = "+".join(n for n in names if n != name) or "00"
            if (other, cache) in costs:
                marginal[name] = costs[other, cache] - chosen["cost"]
        if cache not in ("cold", "automatic"):
            direct = "automatic" if base["reference"] == "automatic" else "cold"
            marginal["cache_bundle"] = costs[content, direct] - chosen["cost"]
            if cache.endswith("/1h"):
                marginal["10"] = costs[content, cache[:-2] + "5m"] - chosen["cost"]
    else:
        marginal["by_class_vs_best_uniform"] = min(p["cost"] for p in plans if p["cache"] != "by_class") - chosen["cost"]
    return dict(reference=base, selected=chosen, marginal=marginal, unchanged_only=strict, evaluated=len(plans),
                net_savings_ratio=delta/base["cost"], estimated_delta=delta,
                delta_vs_current=delta if base["current_known"] else None,
                ablations=[{k: v for k,v in p.items() if k != "actions"} for p in plans],
                evidence_level="simulated", measured_saving=None, deployable=False)


def short_comparison(c):
    return {k: v for k, v in c.items() if k != "ablations"}


async def optimize(ctx, request):
    strict = request.get("root_cause_class") == "input_changed"
    base, plans = search(ctx, strict)
    viable = optimization.choices(ctx.orchestrator, plans)
    if not viable:
        if base and plans:
            ctx.workspace.write_json("/agents/optimizer/work/excluded.json",
                dict(reference=base, plans=plans, reason="no_eligible_combination", deployable=False))
        profile_doc = ctx.workspace.read_json(TRACE)["workload_summary"]
        if not base or (profile_doc["totals"].get("missing_timing") and
                        any(o["action_id"] in ("03", "10") and o["capability"] != "unsupported"
                            for o in profile_doc["opportunities"])):
            return stopped(ctx.role, "Incomplete baseline or missing business clock for cache comparison",
                           TerminalOutcome.BLOCKED_MISSING_INPUTS.value)
        if strict:
            return stopped(ctx.role, "Changed inputs need a paired task run. No unchanged improvement qualified.",
                           TerminalOutcome.BLOCKED_MISSING_INPUTS.value)
        if any(o["action_id"] not in {"03", "09", "10", "13", "15"} for o in profile_doc["opportunities"]):
            return stopped(ctx.role, "Unpriced opportunities require an instrumented host or task environment",
                           TerminalOutcome.BLOCKED_MISSING_INPUTS.value)
        return stopped(ctx.role, "No eligible improvement under current evidence and gates",
                       TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value)
    if ctx.orchestrator.trial_runner is not None:
        orch = ctx.orchestrator
        budget = ctx.workspace.read_json("/input/gates.json")["budget"]
        limit = budget.get("max_trials", orch.limits.max_rework_cycles_per_candidate+1)
        if type(limit) is not int or limit < 0:
            raise ValueError("max_trials must be a nonnegative integer")
        paid = orch.environment is not None or base["prices"]["basis"] != "virtual_prefix_byte"
        remaining = min(orch.budgets.experiment_spend_remaining, budget.get("max_experiment_spend",
                        orch.limits.max_experiment_spend)-orch.budgets.experiment_spend_used)
        minimum = 2*ctx.workspace.read_json("/input/dataset_manifest.json")["task_count"]
        if len(orch.trials) >= limit or (paid and not orch.pending_review and remaining < minimum):
            return stopped(ctx.role, "Trial budget exhausted before proposal",
                           TerminalOutcome.KEEP_BASELINE_BY_CHOICE.value)
        return await select_trial(ctx, request, base, plans, viable, strict)
    bill = account(ctx.workspace.read_json("/input/gates.json")["budget"], base["prices"], ctx.orchestrator.budgets.role_usage)
    if bill is not None:
        minimum = ctx.workspace.read_json("/input/gates.json")["gates"]["min_net_savings_ratio"]
        viable = [p for p in viable if bill["per_batch"] is not None and
                  p["cost"] + bill["per_batch"] <= (1 - minimum) * base["cost"]]
        if not viable:
            return stopped(ctx.role, "Insufficient net savings after agent cost",
                           TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value)
    # One representative per distinct effect to bound model context. Never add individual savings.
    seen, menu = set(), {}
    for p in viable:
        guard = p.get("cache_test", {})
        key = p["cost"], p["changed_calls"], guard.get("switch"), guard.get("rewarmed")
        if key in seen:
            continue
        seen.add(key)
        menu[p["plan"]] = [p["cost"], p["changed_calls"]]
        if base["reference"] == "automatic":
            menu[p["plan"]].extend([guard["switch"], guard.get("rewarmed")])
    columns = ["cost", "changed_calls"]
    if base["reference"] == "automatic":
        columns += ["old_warm_switch_cost", "rewarmed_if_implicit"]
        reference = dict(base, old_warm_cost=guard["warm_baseline"], min_ratio=guard["min_ratio"])
    else:
        reference = base
    selection = await decide(ctx, "combine",
        "Select the lowest cost eligible trial. Automatic references include existing reads. "
        "All options cleared the same net savings gate including any warm switch stress test. "
        "Explicit cache plans pay for rebuilding. Rewarmed is shown only for implicit reads. "
        "Unknown platform capabilities are explicitly allowed for offline simulation. Unsupported options "
        "have already been filtered. Respect unchanged_only when true. Changes need a quality review. "
        "You select what to test before any actual task run. If the trace allows future paired tests, "
        "absence of those test results is expected now. Keep for a concrete blocker to testing. "
        "IDs are content actions | cache policy/idle TTL. 00 preserves inputs, 09 moves data before a question, "
        "13 compacts JSON or removes an exact rendered copy when authorized, 15 shortens older tools. "
        "03 controls caching. 1h adds 10. session/by_class selects the cheapest allowed option per visible class. "
        "Virtual prefix costs only measure prefix bytes. keep if no valid trial.",
        dict(reference=reference, trace=profile(ctx.workspace.read_json(TRACE)), unchanged_only=strict,
             feedback=request.get("feedback"), columns=columns, candidates=menu),
        (*menu, "keep"))
    selection = selection or next(iter(menu))
    minimum = viable[0]["cost"]
    if selection != "keep" and menu[selection][0] > minimum:
        # Ask the optimizer to resolve the tradeoff. Never silently override its action choice.
        selection = await decide(ctx, "compare",
            "The trial exceeds the cheapest eligible simulation. Compare costs again. "
            "Unverified is eligible for an offline test, not approval. Select the cheapest simulation "
            "or keep the baseline if the risk is unacceptable.",
            dict(previous=selection, excess=menu[selection][0]-minimum, unchanged_only=strict,
                 reference=reference, columns=columns, candidates=menu), (*menu, "keep"))
        if selection != "keep" and menu[selection][0] > minimum:
            return stopped(ctx.role, "Optimizer did not resolve the cost gap after review")
    if selection == "keep":
        return stopped(ctx.role, "Optimizer declined an eligible trial", TerminalOutcome.KEEP_BASELINE_BY_CHOICE.value)
    return save_plan(ctx, request, base, plans, selection, strict)


async def select_trial(ctx, request, base, plans, viable, strict):
    orch = ctx.orchestrator
    menu = {}
    for p in viable:
        check = p.get("cache_test", {})
        menu[p["plan"]] = [p["cost"], p["changed_calls"], check.get("switch_net"), p.get("probe_only", False)]
    virtual = base["prices"]["basis"] == "virtual_prefix_byte"
    if virtual and not orch.environment:
        # The host tariff is exact for the given class schedule. Avoid dominated trials.
        menu = {k:v for k,v in menu.items() if v[0] == viable[0]["cost"]}
    # A tariff projection can nominate a test on a generic provider, never substitute for its receipts.
    objective = base["prices"]
    if orch.environment:
        objective = orch.environment.contract(ctx.workspace.read_json("/input/meta.json"),
                                              ctx.workspace.read_json("/input/gates.json"))["prices"]
    cfg = ctx.workspace.read_json("/input/gates.json")
    bill = account(cfg["budget"], objective, orch.budgets.role_usage)
    investment = dict(objective_mode=cfg["budget"]["objective"])
    if bill is not None:
        investment.update(agent_cost=bill, prior_net=orch.trials[-1]["objective"]["candidates"] if orch.trials else [])
        if bill["per_batch"] is None:
            return stopped(ctx.role, "Agent usage is incomplete", TerminalOutcome.KEEP_BASELINE_BY_CHOICE.value)
    if "http_content" in viable[0]:
        slots = optimization.trial_limit(orch, cfg["budget"]) - len(orch.trials)
        options=http_search.shortlist(viable, orch.trials, slots)
        if not options:
            return stopped(ctx.role, "No eligible plan fits the remaining control budget",
                           TerminalOutcome.KEEP_BASELINE_BY_CHOICE.value)
        runner=orch.environment.host if orch.environment else orch.trial_runner
        if orch.pending_review is not None:
            plan = orch.pending_review[3]
            if plan not in {p["plan"] for p in options}:
                raise ValueError("Pending policy no longer eligible")
            return save_plan(ctx, request, base, plans, plan, strict)
        key_only = not orch.trials and [p["plan"] for p in options] == ["03|live"]
        selected=await decide(ctx,"combine",
            ("Choose keep if there is no independent reason to test the routing key. " if key_only else "") +
            "Use objective_mode for this trial. raw_tokens counts all input and output once, with no "
            "discounts or search charge. business_cost includes cache credits. total_cost adds the "
            "amortized role bill. Host 18 deduplicates, 19 skips authorized planning, 20 batches "
            "independent reads, 21 waits for completion. Use only available candidates. "
            "09 layout, 12 inline read-only directory, 13 exact JSON or duplicate rendering compaction, "
            "13@N minimum N saved tokens, 15 guarded extractive history, 23 output constraints, "
            "03 routing key applied last. Select a distinct combination by incremental net benefit. "
            "Explore a different content edit after weak evidence. A key-only trial needs an independent "
            "cache hypothesis. Compare potential gain with remaining trials and marginal role spend. "
            "The menu enforces matched controls. Content estimates exclude unknown routing effects. "
            "Only observed savings count. No undeclared host controls.",
            dict(**investment,remaining_trials=slots,mode=orch.optimization_mode,reward_meter=objective["basis"],guards=runner.http_profile,
                 **({"approved_route":base["prices"]["route"]} if "route" in base["prices"] else {}),
                 warm_switch_by_content={p["plan"]:p["warm_switch"] for p in plans if p.get("warm_switch")},
                 candidates={p["plan"]:p["content_estimate"] for p in options},
                 previous_trials=optimization.memory(orch),feedback=request.get("feedback")),
            tuple(p["plan"] for p in options) + (("keep",) if key_only else ()))
        if selected == "keep":
            return stopped(ctx.role, "No routing hypothesis", TerminalOutcome.KEEP_BASELINE_BY_CHOICE.value)
        return save_plan(ctx,request,base,plans,selected or options[0]["plan"],strict)
    if viable[0].get("live_actions"):
        selected = await decide(ctx,"combine",
            "Choose one distinct bounded trial. No price projection is available. Try the most promising "
            "supported action combination, then use paired measurements to refine or stop. "
            "Host meters count operations, provider tokens are separate. A live probe is not approval.",
            dict(**investment,mode=orch.optimization_mode, reward_meter=objective["basis"],
                 candidates={p["plan"]:[probes.KINDS[i] for i in p["live_actions"]] for p in viable},
                 previous_trials=optimization.memory(orch),feedback=request.get("feedback")),
            tuple(menu))
        return save_plan(ctx, request, base, plans, selected or next(iter(menu)), strict)
    selected = await decide(ctx, "combine",
        "Choose one distinct, bounded sandbox trial. Prefer low cost and retained cache. "
        "A stress-risk candidate can be tested: use the replay to falsify it, never to release. "
        "After regressions narrow the rewrite; after lost reads try retaining the prefix or changing the key. "
        "13 compacts exact copies, @N requires N tokens saved, 15 shortens old tools, 09 changes layout. "
        "automatic keeps provider routing, named policies append 03, 1h adds 10. "
        "Session plan costs are tariff projections. task_success measures business quality. "
        "Choose by the frozen meter. Host tariff charges use prefix bytes and exclude provider tokens. "
        "Use failed assertions, latency and reward to change the next combination. Select a menu entry."
        + (" The hub chose to test a distinct alternative. Compare with the initial baseline. A prior "
           "winner stays in force unless the new trial beats it. A higher projected cost than the "
           "incumbent is allowed because observed host clocks, calls and quality can differ."
           if orch.trials else ""),
        dict(**investment,mode=orch.optimization_mode, reference=base,
             reward_meter=objective["basis"], resource_model=method(objective).__name__,
             interactions=method(base["prices"]).interactions,
             quality_risks=method(base["prices"]).quality_risks, columns=["projected_cost","changed_calls","warm_switch_savings","stress_risk"],
             candidates=menu, previous_trials=optimization.memory(orch),
             objective="increase gated reward over baseline", feedback=request.get("feedback")),
        tuple(menu))
    return save_plan(ctx, request, base, plans, selected or next(iter(menu)), strict)


def save_plan(ctx, request, base, plans, selection, strict):
    comp = comparison(base, plans, selection, strict)
    ref = f"policy/batch@{request.get('rework_round', 0)+1}"
    comp["candidate_ref"] = ref
    cand = dict(candidate_ref=ref, scope="offline_raw_batch", plan=selection, trigger={"match": {}},
                ordered_actions=comp["selected"]["actions"], fallback_ref="policy/00@1", deployable=False,
                upstream_unverified=True, strategy_latency_ms=0)
    ctx.workspace.write_json(CANDIDATE, cand)
    ctx.workspace.write_json(COMPARISON, comp)
    return cand, comp


def recheck(ctx, cand, reported):
    strict = any(e.get("event") == "quality_to_optimizer" for e in ctx.orchestrator.rework_history)
    base, plans = search(ctx, strict)
    expected = comparison(base, plans, cand["plan"], strict)
    expected["candidate_ref"] = cand["candidate_ref"]
    viable = optimization.choices(ctx.orchestrator, plans)
    if "http_content" in expected["selected"]:
        viable = http_search.shortlist(viable, ctx.orchestrator.trials)
    valid = expected["selected"] in viable and (ctx.orchestrator.trial_runner is not None or
            expected["selected"]["cost"] == viable[0]["cost"])
    return (valid and expected == reported and cand["ordered_actions"] == expected["selected"]["actions"]
            and cand["trigger"] == {"match": {}} and cand["deployable"] is False), short_comparison(expected)


def fallback_checks(policy):
    """If a required capability is unavailable, no earlier mutation may survive."""
    body = {"protocol":"openai_responses", "model":"fixture", "input":[
        {"type":"function_call_output","call_id":"a","output":"older " * 1024},
        {"type":"function_call_output","call_id":"b","output":'{ "key": 1 }'}]}
    direct = apply_ordered_actions(body, actions_for("00", "cold"))
    checks = {"passthrough_00": direct.request == body and direct.applied_actions == ["00"]}
    rules = policy.ordered_actions[0].get("params", {}).get("write_by_session")
    if rules:
        body["session_class"] = next(iter(rules))
        checks["known_session"] = not apply_ordered_actions(body, policy.ordered_actions).fallback_to_passthrough
        checks["unknown_session"] = apply_ordered_actions({}, policy.ordered_actions).fallback_to_passthrough
    for action in policy.ordered_actions:
        for cap in ACTION_CATALOG[action["action_id"]]["required_capabilities"]:
            out = apply_ordered_actions(body, policy.ordered_actions, trigger=policy.trigger,
                                        available_capabilities={cap:"unsupported"})
            checks[cap] = bool(out.fallback_to_passthrough and out.applied_actions == ["00"] and out.request == body)
    return checks


def pair_batch(rows, experiment, candidate, runtime, comparison):
    selected = comparison["selected"]
    explicit = "rules" in selected
    canonical = (http_search.canonical(selected) if selected.get("live_actions") else
                 session_cache.actions_for_session(selected["rules"]) if explicit else
                 actions_for(selected["content"], selected["cache"], comparison["reference"]["table"]))
    if (not runtime or runtime["ordered_actions"] != selected["actions"]
            or candidate["ordered_actions"] != runtime["ordered_actions"]
            or runtime["ordered_actions"] != canonical
            or candidate["plan"] != selected["plan"] or runtime["policy_ref"] != candidate["candidate_ref"]
            or runtime.get("implementation_bug") or runtime["trigger"] != {"match": {}}):
        raise ValueError("The packaged runtime does not match the projected action sequence")
    pairs, events = [], []
    for row in rows:
        for arm, group, cache in [("baseline", "00", comparison["reference"]["reference"]),
                                  ("candidate", selected["content"], selected["cache"])]:
            tid = row["task_id"]
            if explicit:
                window = row["window"]
                if arm == "candidate":
                    out = apply_ordered_actions({"session_class": window["session"]}, runtime["ordered_actions"],
                                                available_capabilities=runtime.get("capabilities"))
                    cache = out.metadata["session_cache"]
                    if cache != selected["rules"][window["session"]]:
                        raise ValueError("Session choice differs from projected policy")
                q = method(comparison["reference"]["prices"]).estimate_resources(row,group,cache)
                q["calls"]=len(window["arrivals"])
            else:
                q = method(comparison["reference"]["prices"]).estimate_resources(row,group,cache)
            if arm=="candidate" and selected.get("live_actions"):
                # Conservatively require paired validation for unprojected transformations.
                q["changed"]=int(any(i not in probes.HOST for i in selected["live_actions"]))
            common = dict(pair_id=tid, task_id=tid, arm=arm, experiment_ref=experiment["experiment_ref"],
                          build_id=experiment[arm]["build_id"], evidence_level="simulated")
            pairs.append(dict(**common, latency_ms=None, input_check=dict(changed=q["changed"], lost=q["lost"],
                                                         calls=row["counts"]["calls"])))
            events.append(dict(**common, **q, cache=cache))
    return dict(pairs=pairs, billing_events=events, latency={"p95_e2e_ratio": None, "measured": False},
                baseline_reused=False, finished_ns=time.time_ns())


def grade(pairs, rubric, manifest, exp):
    from .quality_tools import _judge_single_output
    ids = {t["task_id"] for t in manifest["tasks"]}
    expected = {(tid, arm) for tid in ids for arm in ("baseline", "candidate")}
    if (len(pairs) != len(expected) or {(p["task_id"], p["arm"]) for p in pairs} != expected
            or any(p["experiment_ref"] != exp["experiment_ref"] or p["build_id"] != exp[p["arm"]]["build_id"]
                   for p in pairs)):
        raise ValueError("Incomplete or misattributed raw pairs")
    outcomes = [dict(pair_id=p["pair_id"], task_id=p["task_id"], arm=p["arm"],
                     outcome=_judge_single_output(p, rubric)[0], success=None) for p in pairs]
    if rubric.get("pairing_method")=="environment":
        if "environment" not in exp or rubric["environment"]!=exp["environment"]:
            raise ValueError("Task verdicts require the frozen environment")
        labels={}
        for o in outcomes:
            o["success"]=o["outcome"]=="success"
            labels[o["task_id"],o["arm"]]=o["outcome"]
        contingency=Counter(labels[k,"baseline"]+"_"+labels[k,"candidate"] for k in ids)
        inputs=Counter("changed" if p["input_check"]["changed"] else "unchanged"
                       for p in pairs if p["arm"]=="candidate")
        return dict(experiment_ref=exp["experiment_ref"],build_id=exp["candidate"]["build_id"],
                    input_checks=dict(inputs),coverage=dict(total=len(ids),unknown=0,paired_judgeable=len(ids)),
                    contingency_table=dict(contingency),outcomes=outcomes)
    grades = Counter(o["outcome"] for o in outcomes if o["arm"] == "candidate")
    if grades["unchanged"] == len(ids) and ids:
        verdict = "input_preserved"
    elif grades["lost"]:
        verdict = "reject"
    elif grades["unknown"]:
        verdict = "insufficient_evidence"
    else:
        verdict = "needs_task_run"
    return dict(experiment_ref=exp["experiment_ref"], build_id=exp["candidate"]["build_id"],
                evidence_level="input_fidelity", quality_verdict=verdict, input_checks=dict(grades),
                quality_delta=None, candidate_success_tasks=None, coverage=dict(total=len(ids), unknown=len(ids),
                paired_judgeable=0), contingency_table={}, outcomes=outcomes)


def cost_report(events, outcomes, exp, comp):
    prices = comp["reference"]["prices"]
    keys = {(o["task_id"],o["arm"]) for o in outcomes}
    if (len(events) != len(keys) or {(e["task_id"],e["arm"]) for e in events} != keys
            or any(e["experiment_ref"] != exp["experiment_ref"] or e["build_id"] != exp[e["arm"]]["build_id"]
                   for e in events)):
        raise ValueError("Unpaired projected costs")
    if comp["selected"].get("live_actions"):
        return dict(experiment_ref=exp["experiment_ref"],baseline=comp["reference"]["cost"],
                    candidate=None,cache_test=None,estimated_delta=None,delta_J=None,savings_ratio=None,
                    delta_vs_current=None,units=prices["currency"] or prices["basis"],marginal={},
                    evidence_level="requires_execution",measured_saving=None)
    total, counts = {}, {}
    explicit = prices["basis"] == "virtual_prefix_byte"
    for arm, cache in (("baseline", comp["reference"]["reference"]), ("candidate", comp["selected"]["cache"])):
        if explicit:
            total[arm] = float(sum(session_cache.price(e, e["cache"], prices) for e in events if e["arm"] == arm))
        else:
            q = counts[arm] = Counter()
            for e in events:
                if e["arm"] == arm:
                    if cache != e["cache"]:
                        raise ValueError("Cache policy mismatch")
                    q.update({k:e[k] for k in METER})
            total[arm] = price(q, cache, prices)
    delta = total["baseline"]-total["candidate"]
    if total["baseline"] != comp["reference"]["cost"] or total["candidate"] != comp["selected"]["cost"]:
        raise ValueError("Candidate projection differs from optimizer comparison")
    check = None
    if not explicit:
        selected = comp["selected"]
        check = compare_cache(counts["baseline"], counts["candidate"], comp["reference"]["reference"],
                              selected["cache"], prices, selected["cache_test"]["min_ratio"])
        if check != selected["cache_test"] or not (check["passed"] or selected["probe_only"]):
            raise ValueError("Existing cache economics do not match trial")
    return dict(experiment_ref=exp["experiment_ref"], **total, cache_test=check, estimated_delta=delta, delta_J=None,
                savings_ratio=delta/total["baseline"], delta_vs_current=comp["delta_vs_current"],
                units="virtual_prefix_units" if explicit else prices["currency"] or prices["basis"],
                marginal=comp["marginal"], evidence_level="simulated", measured_saving=None)


def stopped(role, reason, disposition=TerminalOutcome.KEEP_BASELINE_EXHAUSTED.value):
    return dict(schema_version="2", role=role, status="unfinished", disposition=disposition,
                summary=reason, issues=[], artifacts=[])


async def review_decision(ctx, request, quality, cost, compat):
    proposed = request["recommendation"]
    comp = ctx.workspace.read_json(COMPARISON)
    verdict = quality["quality_verdict"]
    allowed = verdict == "input_preserved" or (verdict == "needs_task_run" and
              ctx.workspace.read_json("/input/meta.json")["paired_test"] and proposed.get("requires_task_run") is True)
    threshold = ctx.workspace.read_json("/input/gates.json")["gates"]["min_net_savings_ratio"]
    live = ctx.orchestrator.trial_runner is not None
    if ctx.orchestrator.environment:
        trial=ctx.orchestrator.latest_trial
        exp=ctx.workspace.read_json("/experiments/current/experiment_manifest.json")
        ok=(trial==quality["trial"] and trial["scope"]=="task_success"
            and all(proposed.get(k)==v for k,v in optimization.decision_fields(trial,quality,cost).items())
            and all(quality.get(k)==v for k,v in optimization.task_quality(trial).items())
            and cost==optimization.measured_cost(cost["projection"],trial,exp["environment"]["prices"])
            and verified_cost(cost["projection"],comp,threshold,trial=True)
            and proposed["plan"]==comp["selected"]["plan"] and proposed["ordered_actions"]==comp["selected"]["actions"]
            and compat["passed"] and trial["build_id"]==compat["build_id"]==quality["build_id"]==request["build_id"]
            and trial["experiment_ref"]==quality["experiment_ref"]==request["experiment_ref"])
        await decide(ctx,"decision_review","Audit the measured task verdict. Passing all trial gates means "
                     "environment_validated for this batch only. Any failed gate requires keep_baseline on this "
                     "round. Check measured trial gates and full coverage. In non-streaming task evaluation "
                     "there is no first-token measurement. Host assertions replace offline probes. "
                     "Projection is separate from actual usage. Never approve a release.",
                     dict(proposed=proposed,coverage=quality["coverage"],costs=[cost["baseline"],cost["candidate"]],
                          gates={k:v for k,v in ctx.workspace.read_json("/input/gates.json")["gates"].items()
                                 if k in ("min_net_savings_ratio","max_p95_latency_ratio","max_quality_regression",
                                          "max_critical_errors","min_judgeable_coverage")},consistent=ok))
        return [] if ok else [dict(location="trial",issue="Environment evidence inconsistent",impact="Stop")]
    if live:
        trial = ctx.orchestrator.latest_trial
        allowed = (allowed and proposed["trial"] == quality["trial"] == trial and
                   (proposed["choice"] == "test_only") == trial["passed"])
    ok = (verified_cost(cost, comp, threshold, trial=live) and allowed and quality["quality_delta"] is None and proposed["ordered_actions"] == comp["selected"]["actions"]
          and proposed["input_changed"] == (verdict == "needs_task_run")
          and proposed["requires_task_run"] is True and proposed["measured_saving"] is None
          and proposed["quality_delta"] is None and cost["measured_saving"] is None
          and cost["candidate"] == comp["selected"]["cost"] and cost["baseline"] == comp["reference"]["cost"]
          and (comp["selected"].get("live_actions") or cost["estimated_delta"] > 0) and cost["delta_J"] is None and compat["passed"]
          and request["build_id"] == compat["build_id"] == quality["build_id"]
          and cost["experiment_ref"] == quality["experiment_ref"] == request["experiment_ref"]
          and proposed["plan"] == comp["selected"]["plan"] and proposed["deployable"] is False
          and proposed["choice"] in ("test_only", "keep_baseline"))
    await decide(ctx,"decision_review","Audit this offline recommendation against cost, coverage and build. "
                 "A test-only recommendation allows further testing only. The trial checks, if present, govern this "
                 "round. Any false trial check requires keep_baseline for this round. When probe_only is true, "
                 "a bounded test may lack static pricing or carry switch risk. Only passing trial checks "
                 "allow test_only for the real task environment. Never approve production.",
                 dict(proposed=proposed, quality=quality, simulation=cost, sdk_compatible=compat["passed"],
                      reference=comp["reference"]["reference"], meter=comp["reference"]["prices"]["basis"],
                      probe_only=live and comp["selected"].get("probe_only",False), min_ratio=threshold))
    return [] if ok else [dict(location="recommendation", issue="Inconsistent offline decision", impact="Stop")]


async def finish(ctx, quality, cost, build, experiment_ref):
    orch = ctx.orchestrator
    candidate = ctx.workspace.read_json(CANDIDATE)
    threshold = ctx.workspace.read_json("/input/gates.json")["gates"]["min_net_savings_ratio"]
    if not verified_cost(cost["projection"] if orch.environment else cost, ctx.workspace.read_json(COMPARISON),
                         threshold, trial=orch.trial_runner is not None):
        return stopped(ctx.role, "Cache-adjusted economics did not clear the savings gate",
                       TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value)
    evidence = dict(plan=candidate["plan"], quality=quality, cost=cost, build=build["build_id"])
    # Preserve round-specific inputs before a later reviewer or candidate replaces the current view.
    ctx.workspace.write_json(f"/agents/decision_hub/records/{build['build_id']}.json", {
        "experiment":experiment_ref, "candidate":candidate, "quality":quality, "cost":cost,
        "comparison":ctx.workspace.read_json(COMPARISON)})
    needs_run = quality["quality_verdict"] == "needs_task_run" and ctx.workspace.read_json(TRACE)["workload_summary"]["paired_test"]
    if not orch.environment and quality["quality_verdict"] != "input_preserved" and not needs_run:
        return await decide(ctx, "rework", "The candidate modified effective input. Require unchanged "
            "input on the next optimizer pass or keep the baseline. No release.", evidence,
            ("restrict_to_unchanged", "keep_baseline")) or "restrict_to_unchanged"
    if orch.trial_runner is not None:
        return await optimization.advance(ctx,ctx.workspace.read_json(COMPARISON),quality,cost,build,experiment_ref)
    check = cost["cache_test"]
    if check is None:
        evidence.update(cache_mode="virtual_prefix_meter", reference="5m", min_ratio=threshold)
        rule = ("The declared host prices prefix bytes only. Baseline includes existing 5m reads and writes. "
                "Compare candidate against this 5m baseline using the host tariff only. ")
    elif check["reference"] == "automatic":
        rule = "For automatic cache, compare switch and any rewarmed cost against warm_baseline. "
    else:
        rule = "Use the explicitly configured baseline and candidate read and write costs. "
    choice = await decide(ctx, "decision", rule +
            "Recommend test_only if cache-adjusted savings pass, else keep_baseline. "
            "Test selection comes before business evaluation. "
            "Changed inputs may only proceed to a paired task run. No release or quality claim.", evidence,
            ("test_only", "keep_baseline")) or "test_only"
    n=quality["coverage"]["total"]
    record = dict(choice=choice, plan=candidate["plan"], ordered_actions=candidate["ordered_actions"],
                  optimization_mode="trace_only",reward_kind="estimated",reward=cost["savings_ratio"],
                  estimated_J=dict(baseline=cost["baseline"]/n,candidate=cost["candidate"]/n),
                  requires_task_run=True, input_changed=needs_run,
                  evidence_level="simulated", deployable=False, requires_upstream_test=True,
                  quality_delta=None, measured_saving=None)
    reviewed = await ctx.call_tool("send_peer", {"to":"decision_review", "message":json.dumps(
        dict(experiment_ref=experiment_ref, build_id=build["build_id"], recommendation=record))})
    if not reviewed["passed"] or not all(orch.approved(k) for k in (
            "trace_analyst", "optimizer", "quality_rubric", "builder_test", "paired_experiment",
            "quality_eval", "cost_eval", "decision_hub")):
        return stopped(ctx.role, "Offline decision review not current or not approved")
    summary = dict(**record, reference=ctx.workspace.read_json(COMPARISON)["reference"], cost=cost,
                   dataset_ref=ctx.workspace.read_json(TRACE)["dataset_ref"],
                   evaluated=ctx.workspace.read_json(COMPARISON)["evaluated"],
                   checks_scope="input fidelity only; unobserved evidence loss and task success unknown",
                   quality=quality, rework=orch.rework_history, build=build, experiment_ref=experiment_ref,
                   reviewer=reviewed["report"], usage=orch.budgets.snapshot()["role_usage"])
    budget = ctx.workspace.read_json("/input/gates.json")["budget"]
    if "agent_cost" in budget:
        net = estimate(budget, summary["reference"]["prices"], summary["usage"], cost, n)
        summary.update(net)
        if net["reward"] is None or net["reward"] <= 0 or net["reward"] < threshold:
            result = stopped(ctx.role, "Insufficient net savings after agent cost",
                             TerminalOutcome.KEEP_BASELINE_NOT_PROFITABLE.value)
            result["payload"] = dict(choice="keep_baseline", agent_cost=net["agent_cost"], reward=0, deployable=False)
            return result
    ctx.workspace.write_json("/agents/decision_hub/work/recommendation.json", summary)
    return dict(schema_version="2", role=ctx.role, status="completed", summary="Reviewed offline recommendation",
                payload=summary, artifacts=["/agents/decision_hub/work/recommendation.json"], issues=[],
                review={"report":reviewed["report"]})
