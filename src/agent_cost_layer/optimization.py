"""Closed-loop trial scoring. One scheduler and budget ledger for all proposals."""

from __future__ import annotations
import math
import time

from .cost import cost_per_success
from .agent_cost import objective
from .util import digest, percentile
from .probes import OPERATIONS, check_trial
from .cache_methods import charge, partition, verify_policy, bill

ARMS = ("baseline", "candidate")


def choices(orch, plans):
    """Trial identities reflect the request seen by the host, including host directives."""
    if orch.trial_runner is None:
        return [p for p in plans if p["eligible"]]
    seen = {t["effect"] for t in orch.trials}
    options = []
    for p in plans:
        if not p["eligible"]:
            continue
        effect = p["effect"]
        if effect in seen:
            continue
        seen.add(effect)
        options.append(p)
    return options


def score(rows, task_ids, binding, scope, gates, overhead=0):
    expected = {(tid, a) for tid in task_ids for a in ARMS}
    pairs = {(r["task_id"], r["arm"]): r for r in rows}
    if not expected or len(rows) != len(expected) or set(pairs) != expected:
        raise ValueError("Trial coverage is incomplete or duplicated")
    if not math.isfinite(overhead) or overhead < 0:
        raise ValueError("Invalid amortization")
    if scope not in ("task_success", "fixed_turn_reference_match", "virtual_prefix_units"):
        raise ValueError("Unknown trial scope")
    meters = {row.get("meter") for row in rows}
    if len(meters) != 1:
        raise ValueError("Mixed objective meters in a trial")
    meter = meters.pop()
    prefix = meter == "virtual_prefix_byte"
    native = meter in OPERATIONS
    raw = meter == "raw_tokens"
    if raw and overhead:
        raise ValueError("Raw tokens cannot include amortization")
    if (prefix or native) and overhead:
        raise ValueError("Token overhead cannot be added to a prefix tariff")
    virtual = scope == "virtual_prefix_units"
    measured = scope == "task_success"
    for r in rows:
        if r["binding"] != binding or not math.isfinite(r["cost"]) or r["cost"] < 0:
            raise ValueError("Mismatched trial binding or invalid cost")
        if not virtual and (
            type(r["success"]) is not bool or not math.isfinite(r["seconds"]) or r["seconds"] <= 0
        ):
            raise ValueError("Invalid trial outcome or duration")
    result = dict(
        scope=scope,
        meter=meter,
        resource_unit=meter if native else "byte" if prefix else "token",
        n=len(task_ids),
        overhead=overhead,
        denominator="successful_tasks" if measured and not raw else "all_tasks",
        reward_kind=(
            ("host_operations" if native else "host_tariff" if prefix else "measured")
            if measured
            else "estimated"
        ),
    )
    for arm in ARMS:
        data = [pairs[k, arm] for k in task_ids]
        charge = overhead if arm == "candidate" else 0
        total = sum(r["cost"] for r in data)
        j = (
            (total + charge) / len(data)
            if not measured or raw
            else cost_per_success([{"total_cost": r["cost"], "success": r["success"]} for r in data], charge)
        )
        result[arm] = dict(
            cost=round(total, 9),
            J=j,
            matched=None if virtual or measured else sum(r["success"] for r in data),
            successes=sum(r["success"] for r in data) if measured else None,
            critical_errors=sum(r["critical_errors"] for r in data) if measured else None,
            p95=None if virtual else percentile([r["seconds"] * 1000 for r in data], 95) / 1000,
            **{k: sum(r.get(k, 0) for r in data) for k in ("ordinary", "read", "write", "output", "changed")},
        )
        if raw and total != sum(result[arm][k] for k in ("ordinary", "read", "write", "output")):
            raise ValueError("Raw usage does not reconcile")
        if meter:
            summary = result[arm]
            summary.update(
                {
                    k: round(sum(r.get(k, 0) for r in data), 9)
                    for k in ("cache_credit", "write_5m", "write_1h", "write_unspecified", "control_changes")
                }
            )
            if measured and (prefix or native):
                summary["provider"] = {
                    k: round(sum(r["provider"][k] for r in data), 9)
                    for k in ("cost", "ordinary", "read", "write", "output", "cache_credit")
                }
    a, b = (result[k] for k in ARMS)
    if meter:
        result["cache_credit_delta"] = round(b["cache_credit"] - a["cache_credit"], 9)
        result["uncached_saving"] = round(a["cost"] + a["cache_credit"] - b["cost"] - b["cache_credit"], 9)
        if (prefix or native) and measured:
            result["provider_saving"] = round(a["provider"]["cost"] - b["provider"]["cost"], 9)
    reward = None if not a["J"] or b["J"] is None else (a["J"] - b["J"]) / a["J"]
    regressions = (
        []
        if virtual
        else [
            i
            for i, k in enumerate(task_ids, 1)
            if pairs[k, "baseline"]["success"] and not pairs[k, "candidate"]["success"]
        ]
    )
    quality = not regressions or len(regressions) / len(task_ids) <= gates["max_quality_regression"]
    checks = dict(
        quality=quality,
        latency=virtual or b["p95"] <= a["p95"] * gates["max_p95_latency_ratio"],
        reward=reward is not None and reward > 0 and reward >= gates["min_net_savings_ratio"],
    )
    if measured:
        result["critical_tasks"] = [
            i for i, k in enumerate(task_ids, 1) if pairs[k, "candidate"]["critical_errors"]
        ]
        checks["critical"] = b["critical_errors"] <= min(a["critical_errors"], gates["max_critical_errors"])
    if any(r.get("trial_probe") for r in rows):
        result["effects"] = {
            k: sum(r.get("effects", {}).get(k, 0) for r in rows if r["arm"] == "candidate")
            for k in sorted({k for r in rows for k in r.get("effects", {})})
        }
        checks["executed"] = bool(b["changed"] or any(result["effects"].values()))
    proofs = [
        c["http"] for r in rows if r["arm"] == "candidate" for c in r.get("receipts", []) if c.get("http")
    ]
    if proofs:
        from .http_search import hits

        expected = proofs[0]["expected"]
        if any(p["expected"] != expected or not set(p["applied"]) <= set(expected) for p in proofs):
            raise ValueError("Inconsistent action receipts")
        result["action_hits"] = hits(rows)
        from .probes import joint_hit
        checks["executed"] = any(
            joint_hit(r.get("host_actions", []), r.get("effects", {}), c["http"])
            for r in rows if r["arm"] == "candidate" for c in r.get("receipts", []) if c.get("http")
        )
    if virtual:
        # Only tariff is observed. Quality and latency remain unknown until a task run.
        checks = {"reward": checks["reward"]}
    return dict(**result, reward=reward, regressions=regressions, checks=checks, passed=all(checks.values()))


def measured_cost(projection, metrics, prices):
    a, b = [metrics[k] for k in ARMS]
    savings = a["cost"] - b["cost"] - metrics["overhead"]
    return dict(
        experiment_ref=metrics["experiment_ref"],
        evidence_level="task_success",
        baseline=a["cost"],
        candidate=b["cost"],
        amortized_cost=metrics["overhead"],
        measured_saving=None if metrics["reward_kind"] in ("host_tariff", "host_operations") else savings,
        objective_saving=savings,
        savings_ratio=None if not a["cost"] else savings / a["cost"],
        delta_J=None if a["J"] is None or b["J"] is None else a["J"] - b["J"],
        reward=metrics["reward"],
        units=prices["currency"] or prices["basis"],
        projection=projection,
    )


def task_quality(metrics):
    a, b = [metrics[k] for k in ARMS]
    return dict(
        quality_verdict=(
            "pass" if metrics["checks"]["quality"] and metrics["checks"]["critical"] else "reject"
        ),
        evidence_level="task_success",
        baseline_success_tasks=a["successes"],
        candidate_success_tasks=b["successes"],
        critical_errors=b["critical_errors"],
        quality_delta=(b["successes"] - a["successes"]) / metrics["n"],
    )


def decision_fields(metrics, quality, cost):
    measured = metrics["scope"] == "task_success"
    choice = ("environment_validated" if measured else "test_only") if metrics["passed"] else "keep_baseline"
    return dict(
        choice=choice,
        input_changed=bool(quality["input_checks"].get("changed")),
        requires_task_run=not measured,
        deployable=False,
        measured_saving=cost["measured_saving"],
        quality_delta=quality["quality_delta"],
        evidence_level=metrics["scope"],
        optimization_mode="environment" if measured else "trace_only",
        reward=metrics["reward"],
        reward_kind=metrics["reward_kind"],
        meter=metrics["meter"],
        requires_upstream_test=not measured or metrics["reward_kind"] in ("host_tariff", "host_operations"),
        trial=metrics,
    )


async def measure(orch, tasks, projected, runtime, manifest):
    """Measure the verified policy using only the evaluator explicitly attached to this batch."""
    ws = orch.workspace
    comparison = ws.read_json("/agents/optimizer/work/replay_comparison.json")
    gates = ws.read_json("/input/gates.json")
    pricing = comparison["reference"]["prices"]
    virtual = pricing["basis"] == "virtual_prefix_byte" and not orch.environment
    scope = "virtual_prefix_units" if virtual else orch.trial_runner.quality_scope
    manifest["trial_scope"] = scope
    manifest["objective"] = gates["budget"]["objective"]
    manifest["scoring_digest"] = digest([gates["budget"], gates["gates"]])
    if orch.pending_review is not None:
        # Review an already collected sample under its original binding. Never sample it again.
        old, pairs, metrics, pending_plan = orch.pending_review

        def original(p):
            base = {k: v for k, v in p.items() if k != "trial"}
            if orch.environment:
                base.pop("task_checks")
                if base.pop("input_check_source") != "simulated":
                    raise ValueError("Invalid task projection")
                base.update(evidence_level="simulated", latency_ms=None)
            return base

        if (
            comparison["selected"]["plan"] != pending_plan
            or dict(old, implementation_signature=manifest["implementation_signature"]) != manifest
            or digest([old, runtime, comparison["selected"]["plan"], pricing]) != metrics["binding"]
            or [original(p) for p in pairs] != projected["pairs"]
        ):
            raise ValueError("Pending review has different experiment inputs")
        verify_observations(ws, pairs, old, comparison, metrics)
        if orch.environment:
            orch.environment.register([p["trial"] for p in pairs], old["environment"])
            a, b = [metrics[k]["p95"] for k in ARMS]
            projected["latency"] = dict(measured=True, p95_baseline=a, p95_candidate=b, p95_e2e_ratio=b / a)
        projected["pairs"] = pairs
        orch.latest_trial = metrics
        orch.pending_review = None
        orch.log(
            "review_original_trial",
            binding=metrics["binding"],
            implementation=old["implementation_signature"],
        )
        return old
    binding = digest([manifest, runtime, comparison["selected"]["plan"], pricing])
    if virtual:
        rows = [
            dict(
                binding=binding,
                task_id=e["task_id"],
                arm=e["arm"],
                success=None,
                control_changes=e["calls"] if e["cache"] != "5m" else 0,
                **charge(partition(e, e["cache"]), pricing),
            )
            for e in projected["billing_events"]
        ]
    else:

        def reserve():
            orch.budgets.check_time_budget()
            limit = gates["budget"].get("max_experiment_spend", orch.limits.max_experiment_spend)
            if orch.budgets.experiment_spend_used + 1 > limit:
                from .limits import BudgetExhaustedError

                raise BudgetExhaustedError("experiment_spend", orch.budgets.experiment_spend_used + 1, limit)
            orch.budgets.reserve_experiment_spend(1)

        if orch.environment:
            rows = await orch.environment.execute(
                runtime=runtime,
                binding=binding,
                reserve=reserve,
                tasks=tasks,
                contract=manifest["environment"],
                round_number=len(orch.trials) + 1,
                remaining=lambda: orch.limits.work_timeout_seconds - orch.budgets.elapsed_seconds,
            )
        else:
            rows = await orch.trial_runner(runtime=runtime, prices=pricing, binding=binding, reserve=reserve)
    ids = [t["task_id"] for t in tasks]
    result = score(rows, ids, binding, scope, gates["gates"], gates["budget"].get("amortized_trial_cost", 0))
    result.update(binding=binding, experiment_ref=manifest["experiment_ref"], build_id=runtime["build_id"])
    lookup = {(row["task_id"], row["arm"]): row for row in rows}
    for pair in projected["pairs"]:
        pair["trial"] = lookup[pair["task_id"], pair["arm"]]
        if orch.environment:
            pair["task_checks"] = {k: pair["trial"][k] for k in ("checks", "critical_errors")}
            pair.update(
                evidence_level="task_success",
                input_check_source="simulated",
                latency_ms=1000 * pair["trial"]["seconds"],
            )
    if orch.environment:
        a, b = [result[k]["p95"] for k in ARMS]
        projected["latency"] = dict(
            measured=True, p95_baseline=a, p95_candidate=b, p95_e2e_ratio=b / a if a else None
        )
        projected["finished_ns"] = time.time_ns()
    orch.latest_trial = result
    return manifest


def verify_observations(ws, pairs, exp, comp, result, build=None):
    cfg = ws.read_json("/input/gates.json")
    from .objectives import mode, raw_prices

    if (exp.get("objective") != mode(cfg["budget"])
            or exp.get("scoring_digest") != digest([cfg["budget"], cfg["gates"]])):
        raise ValueError("Frozen objective, budget or gates changed")
    raw = exp["objective"] == "raw_tokens"
    if raw != (result["meter"] == "raw_tokens"):
        raise ValueError("Objective changed since the experiment")
    if raw:
        for price in [comp["reference"]["prices"], exp.get("environment", {}).get("prices", raw_prices())]:
            if ({k: v for k, v in price.items() if k != "route"} != raw_prices()
                    or ("route" in price and price["route"]["prices"] != raw_prices())):
                raise ValueError("Invalid raw token price")
    ids = [t["task_id"] for t in ws.read_json("/input/dataset_manifest.json")["tasks"]]
    from .builder_artifacts import verify_build_artifact

    runtime = verify_build_artifact(ws, build or ws.read_json("/agents/builder/work/build_manifest.json"))
    binding = digest([exp, runtime, comp["selected"]["plan"], comp["reference"]["prices"]])
    rows = [p["trial"] for p in pairs]
    if (
        exp.get("trial_scope") != result["scope"]
        or ("environment" in exp) != (result["scope"] == "task_success")
        or exp["optimization_mode"] != ("environment" if "environment" in exp else "trace_only")
    ):
        raise ValueError("Trial scope mismatch")
    check_trial(rows, comp["selected"], runtime)
    route = comp["reference"]["prices"].get("route")
    for a in runtime["ordered_actions"]:
        if (
            a["action_id"] == "22"
            and "http_content" in comp["selected"]
            and (not route or a["params"] != route["match"])
        ):
            raise ValueError("Route was not authorized by the trial price card")
    if "http_content" in comp["selected"]:
        from .probes import split_policy, valid_wire_hits

        hosts, wire = split_policy(runtime, exp.get("environment", {}).get("host_handlers", ()))
        expected = [a["action_id"] for a in wire["ordered_actions"]]
        for row in rows:
            allowed = list(hosts) if row["arm"] == "candidate" else []
            if row.get("host_actions", []) != allowed:
                raise ValueError("Host assignment differs from reviewed action")
            if bool(row.get("skipped_first")) != bool(row.get("effects", {}).get("19")):
                raise ValueError("Missing or unexpected initial request receipt")
            for receipt in row["receipts"]:
                proof = receipt.get("http")
                if row["arm"] == "baseline":
                    if proof or receipt["sent"] != receipt["original"]:
                        raise ValueError("Baseline was modified")
                elif (
                    not proof
                    or proof["policy"] != digest(wire)
                    or proof["expected"] != expected
                    or receipt["original"] != proof["original"]
                    or receipt["sent"] != proof["sent"]
                    or not valid_wire_hits(proof)
                ):
                    raise ValueError("Unverified HTTP action receipt")
    if "environment" in exp:
        from .environment import verify_rows

        if exp["start_state_ref"] != exp["environment"]["snapshot_ref"]:
            raise ValueError("Task snapshot mismatch")
        rubric = ws.read_json("/agents/quality/work/rubric.json")
        if rubric.get("environment") != exp["environment"] or exp["rubric_digest"] != digest(
            {k: v for k, v in rubric.items() if k != "rubric_digest"}
        ):
            raise ValueError("Environment rubric mismatch")
        if any(
            p.get("task_checks") != {k: p["trial"][k] for k in ("checks", "critical_errors")}
            or p.get("evidence_level") != "task_success"
            or p.get("latency_ms") != 1000 * p["trial"]["seconds"]
            for p in pairs
        ):
            raise ValueError("Task assertions disagree with the environment")
        verify_policy(rows, exp["environment"], runtime)
        verify_rows(rows, exp["environment"]["prices"])
    elif result["scope"] == "fixed_turn_reference_match":
        for row in rows:
            if "receipts" in row:
                receipts = row["receipts"]
                if (
                    not receipts
                    or any(type(r.get("matched")) is not bool for r in receipts)
                    or row["success"] != all(r["matched"] for r in receipts)
                ):
                    raise ValueError("Fixed-turn verdict differs from receipts")
                values = bill(receipts, comp["reference"]["prices"], 0)
                if any(row[k] != v for k, v in values.items()):
                    raise ValueError("Fixed-turn costs disagree with receipts")
    elif result["scope"] == "virtual_prefix_units":
        from .session_cache import replay
        import json

        projections = ws.read_bytes("/input/projected_tasks.jsonl").splitlines()
        tasks = {t["task_id"]: t for t in map(json.loads, projections)}
        for row in rows:
            w = tasks[row["task_id"]]["window"]
            opt = "5m" if row["arm"] == "baseline" else comp["selected"]["rules"][w["session"]]
            q = charge(partition(replay(w, opt), opt), comp["reference"]["prices"])
            if any(row[k] != v for k, v in q.items()):
                raise ValueError("Prefix reward differs from replay")
    if any((p["arm"], p["task_id"]) != (r["arm"], r["task_id"]) for p, r in zip(pairs, rows)):
        raise ValueError("Trial arm mismatch")
    audit = score(
        rows, ids, binding, result["scope"], cfg["gates"], cfg["budget"].get("amortized_trial_cost", 0)
    )
    audit.update(binding=binding, experiment_ref=exp["experiment_ref"], build_id=runtime["build_id"])
    if audit != result:
        raise ValueError("Trial score is not reproducible")
    return audit


def best(history):
    if not history:
        return None
    view = history[-1].get("objective")

    def result(row):
        return view["candidates"][row["round"] - 1] if view else row["metrics"]

    def unit_cost(row):
        return result(row)["J"] if view else row["metrics"]["candidate"]["J"]

    accepted = [r for r in history if result(r)["passed"]]
    if not any("action_hits" in r["metrics"] for r in history):
        return max(accepted, key=lambda r: result(r)["reward"], default=None)
    # Match methods on candidate cost/success; moving baselines do not decide tie breaks.
    # Never accept an added routing key without a matched content-only test.
    from .http_search import sibling

    tested = {r["plan"] for r in history if r["metrics"]["checks"].get("executed")}
    eligible = [r for r in accepted if "+03|" not in r["plan"] or sibling(r["plan"]) in tested]
    if not eligible:
        return None
    j_min = min(map(unit_cost, eligible))
    tied = [r for r in eligible if unit_cost(r) <= j_min * 1.01]
    return min(tied, key=lambda r: (r["plan"].count("+"), unit_cost(r), r["round"]))


def reward_view(row, view=None):
    """Keep the immutable measurement separate from the objective used to search."""
    view = view or row.get("objective")
    measured = row["metrics"]
    if not view:
        return {"reward": measured["reward"], "checks": measured["checks"]}
    net = view["candidates"][row["round"] - 1]
    checks = dict(measured["checks"])
    if measured["passed"] and not net["passed"]:
        checks["reward"] = False
    return dict(reward=net["reward"], business_reward=measured["reward"], checks=checks)


def memory(orch):
    return [
        dict(
            round=r["round"],
            plan=r["plan"],
            **reward_view(r, orch.trials[-1].get("objective")),
            regressions=r["metrics"]["regressions"],
            critical_tasks=r["metrics"].get("critical_tasks", []),
            costs=[r["metrics"][k]["cost"] for k in ARMS],
            reads=[r["metrics"][k]["read"] for k in ARMS],
            matched=[r["metrics"][k]["matched"] for k in ARMS],
            successes=[r["metrics"][k]["successes"] for k in ARMS],
            critical_errors=[r["metrics"][k]["critical_errors"] for k in ARMS],
            p95=[r["metrics"][k]["p95"] for k in ARMS],
            scope=r["metrics"]["scope"],
            meter=r["metrics"]["meter"],
        )
        for r in orch.trials
    ]


def trial_limit(orch, cfg):
    limit = orch.limits.max_rework_cycles_per_candidate + 1
    return min(cfg.get("max_trials", limit), limit)


def next_step(orch, current, available, cfg):
    """Return (required control, stop reason) for the next round of this batch."""
    from .http_search import control_step, shortlist, redundant_key_control

    slots = trial_limit(orch, cfg) - current["round"]
    if slots <= 0:
        return None, "round_budget"
    if not available:
        return None, "no_distinct_candidate"
    if current["metrics"]["scope"] == "virtual_prefix_units":
        return None, "exact_tariff_optimum"
    control = None
    if "action_hits" in current["metrics"]:
        history = [*orch.trials, current]
        options = shortlist(available, history, slots)
        if not options:
            return None, (
                "no_incremental_cache_gain" if redundant_key_control(history) else "no_distinct_candidate"
            )
        control, _ = control_step(options, history)
        if control == "03|live":
            control = None  # The hub may decline optional attribution and keep the incumbent.
    prev = best(orch.trials)
    if "action_hits" not in current["metrics"] and prev:
        view = current.get("objective")
        now, before = reward_view(current), reward_view(prev, view)
        if not all(now["checks"].values()) or not all(before["checks"].values()):
            gain = math.inf
        else:
            gain = now["reward"] - before["reward"]
        if gain <= cfg.get("min_incremental_reward", 0.0):
            return None, "no_incremental_reward"
    remaining = min(
        orch.budgets.experiment_spend_remaining,
        cfg.get("max_experiment_spend", orch.limits.max_experiment_spend)
        - orch.budgets.experiment_spend_used,
    )
    if remaining < current["reserved"]:
        return None, "experiment_budget"
    if orch.budgets.model_calls_remaining < current["role_calls"]:
        return None, "role_budget"
    return control, None


def archive_path(number):
    if type(number) is not int or number <= 0:
        raise ValueError("Invalid trial index")
    return f"/agents/decision_hub/records/trial-{number:03d}.json"


def load_winner(ws, recommendation):
    """Bind the winner to its own verified runtime even if a later proposal was worse."""
    from .builder_artifacts import verify_build_artifact
    from .cache_economics import verified_cost

    meta = ws.read_json("/input/dataset_manifest.json")
    ledger = recommendation["optimization"]
    if ledger != ws.read_json("/agents/decision_hub/work/optimization.json"):
        raise ValueError("Trial ledger binding mismatch")
    rounds = ledger["rounds"]
    if recommendation["deployable"] is not False or recommendation["choice"] not in (
        "test_only",
        "environment_validated",
    ):
        raise ValueError("Not an approved batch policy")
    if len({r["effect"] for r in rounds}) != len(rounds):
        raise ValueError("Duplicate trial")
    cfg = ws.read_json("/input/gates.json")
    if ledger["objective_mode"] != cfg["budget"]["objective"]:
        raise ValueError("Ledger objective changed")
    enabled = cfg["budget"]["objective"] == "total_cost"
    for i, row in enumerate(rounds, 1):
        if not enabled:
            if "objective" in row:
                raise ValueError("Unexpected agent charge")
            continue
        doc = ws.read_json(archive_path(i))
        usage = doc["role_usage"]
        prices = trial_prices(doc)
        view = objective(rounds[:i], cfg, prices, usage)
        if (
            row.get("objective") != view
            or view["agent_cost"]["tokens"] != sum(r["role_tokens"] for r in rounds[:i])
            or (i == len(rounds) and usage != recommendation["usage"])
        ):
            raise ValueError("Agent objective binding mismatch")
    winner = best(rounds)
    if (
        not winner
        or winner["round"] != ledger["winner"]
        or not ledger["stop"]
        or rounds[-1]["stop"] != ledger["stop"]
        or rounds[-1]["winner"] != ledger["winner"]
    ):
        raise ValueError("Incorrect trial selection")
    if ledger["stop"] == "no_incremental_cache_gain":
        from .http_search import ablations, redundant_key_control

        if not redundant_key_control(rounds) or ledger.get("ablations") != ablations(rounds):
            raise ValueError("Cache early stop is unsupported by paired measurements")
    if len({(r["metrics"]["scope"], r["metrics"]["meter"]) for r in rounds}) != 1:
        raise ValueError("Mixed evidence in one optimization")
    for i, r in enumerate(rounds, 1):
        entry = ws.read_json(archive_path(i))
        result = entry["metrics"]
        review = ws.read_json(entry["reviewer"])
        if (
            r["round"] != i
            or r["hash"] != digest(entry)
            or result != r["metrics"]
            or entry["plan"] != r["plan"]
            or entry["effect"] != r["effect"]
            or review["owner_role"] != "decision_hub"
            or review["passed"] is not True
            or review["subject_ref"] != entry["build"]["build_id"]
            or entry["dataset_ref"] != meta["dataset_ref"]
            or result["build_id"] != entry["build"]["build_id"]
            or entry["experiment"]["experiment_ref"] != result["experiment_ref"]
        ):
            raise ValueError("Trial binding mismatch")
        threshold = ws.read_json("/input/gates.json")["gates"]["min_net_savings_ratio"]
        cost, quality = entry["cost"], entry["quality"]
        if (
            quality["trial"] != result
            or entry["trial"] != result
            or any(entry.get(k) != v for k, v in decision_fields(result, quality, cost).items())
        ):
            raise ValueError("Trial verdict mismatch")
        if result["scope"] == "task_success":
            if cost != measured_cost(
                cost["projection"], result, entry["experiment"]["environment"]["prices"]
            ) or any(quality.get(k) != v for k, v in task_quality(result).items()):
                raise ValueError("Environment evidence mismatch")
            cost = cost["projection"]
        if not verified_cost(cost, entry["comparison"], threshold, trial=True):
            raise ValueError("Trial comparison no longer valid")
        verify_observations(
            ws, entry["pairs"], entry["experiment"], entry["comparison"], result, entry["build"]
        )
    selected = ws.read_json(archive_path(winner["round"]))
    runtime = verify_build_artifact(ws, selected["build"])
    expected = decision_fields(selected["metrics"], selected["quality"], selected["cost"])
    if enabled:
        expected.update(net_fields(rounds, winner["round"]))
    if (
        any(
            recommendation[k] != selected[k]
            for k in (
                "build",
                "cost",
                "quality",
                "reviewer",
                "plan",
                "dataset_ref",
                "experiment_ref",
                "ordered_actions",
            )
        )
        or recommendation["ordered_actions"] != runtime["ordered_actions"]
        or any(recommendation.get(k) != v for k, v in expected.items())
        or selected["quality"]["quality_verdict"] not in ("input_preserved", "needs_task_run", "pass")
        or (
            selected["quality"]["quality_verdict"] == "needs_task_run"
            and not ws.read_json("/input/meta.json")["paired_test"]
        )
    ):
        raise ValueError("Winner does not match reviewed trial")
    return runtime


def feedback(previous):
    metrics = reward_view(previous)
    failed = [
        k
        for k in ("critical", "quality", "executed", "latency", "reward")
        if metrics["checks"].get(k) is False
    ]
    return dict(
        event="reward_to_optimizer",
        round=previous["round"],
        plan=previous["plan"],
        reward=metrics["reward"],
        **({"business_reward": metrics["business_reward"]} if "business_reward" in metrics else {}),
        failed=failed,
        incumbent=previous["winner"],
        constraint=failed[0] if failed else "improve_reward",
    )


def trial_prices(entry):
    env = entry["experiment"].get("environment")
    return env["prices"] if env else entry["comparison"]["reference"]["prices"]


def net_fields(rounds, number):
    view = rounds[-1]["objective"]
    row = view["candidates"][number - 1]
    return dict(
        agent_cost=view["agent_cost"],
        business_reward=row["business_reward"],
        reward=row["reward"],
        net_J=row["J"],
    )


async def advance(ctx, comp, quality, cost, build, experiment_ref):
    from .decisions import decide
    from .util import read_jsonl
    import json

    orch, ws = ctx.orchestrator, ctx.workspace
    selected = comp["selected"]
    metrics = orch.latest_trial
    if quality["trial"] != metrics or metrics["experiment_ref"] != experiment_ref:
        raise ValueError("Quality feedback does not match the current experiment")
    cfg = ws.read_json("/input/gates.json")
    gates = cfg["gates"]
    history = orch.trials
    n = len(history) + 1
    used = orch.budgets
    rec = dict(
        round=n,
        effect=selected["effect"],
        plan=selected["plan"],
        metrics=metrics,
        reserved=used.experiment_spend_used - sum(t["reserved"] for t in history),
        role_calls=used.model_calls_used - sum(t["role_calls"] for t in history),
    )
    remaining = [p for p in choices(orch, comp["ablations"]) if p["effect"] != selected["effect"]]
    experiment = ws.read_json("/experiments/current/experiment_manifest.json")
    prices = trial_prices(dict(experiment=experiment, comparison=comp))
    if cfg["budget"]["objective"] == "total_cost":
        rec["objective"] = objective([*history, rec], cfg, prices, used.role_usage)
    control, stop = next_step(orch, rec, remaining, cfg["budget"])
    current_best = best([*history, rec])
    winner = current_best["round"] if current_best else 0
    require_pair = control is not None
    evidence = {}
    if "action_hits" in metrics and not stop:
        from .http_search import shortlist

        remaining = shortlist(remaining, [*history, rec], trial_limit(orch, cfg["budget"]) - n)
        evidence["remaining_trials"] = trial_limit(orch, cfg["budget"]) - n
    # A new trial could solve every task. Use that upper bound, not the observed
    # count of successful baseline tasks. Unknown baseline J gives no cost bound.
    baseline_j = metrics["baseline"]["J"]
    ceiling = baseline_j * metrics["n"] if baseline_j else math.inf
    if "objective" in rec:
        evidence["net_objective"] = rec["objective"]
        charge = rec["objective"]["agent_cost"]["per_batch"]
        # Even a free candidate cannot recover the investment in the configured horizon.
        if charge is None or charge + metrics["overhead"] >= ceiling:
            control, require_pair = None, False
            stop = "unsettled_agent_usage" if charge is None else "agent_cost_budget"
    if stop == "no_incremental_cache_gain":
        from .http_search import ablations

        (pair,) = ablations([*history, rec])
        evidence["skipped_key_control"] = {
            k: pair[k] for k in ("joint", "control", "added_saving_j", "read_delta", "credit_delta")
        }
    next_move = await decide(
        ctx,
        "feedback",
        "Choose whether to continue testing a distinct policy or stop. Gate by paired reward then minimize "
        "candidate cost per denominator, preferring fewer edits within 1%. A key combination needs a "
        "content-only control before it can win. Continue when a matched control is required. "
        "A failed check disqualifies this trial only. Seek a different variant if a repair is plausible. "
        "When net_objective is supplied, use its amortized rewards to decide further spending. "
        "At a stop limit choose stop. Fixed-turn quality measures exact reference agreement only. "
        "task_success means both arms ran the full task from the same snapshot. Critical errors block "
        "validation. Virtual-only observations cover host fees alone. No production approval.",
        dict(
            objective_mode=cfg["budget"]["objective"],
            previous=memory(orch),
            current=dict(metrics, **reward_view(rec)),
            plan=rec["plan"],
            best_round=winner,
            matched_control_required=require_pair,
            **evidence,
            stop_limit=stop,
            alternatives=[] if stop else [control] if require_pair else [p["plan"] for p in remaining],
            min_reward=gates["min_net_savings_ratio"],
            max_p95_ratio=gates["max_p95_latency_ratio"],
            max_regression=gates["max_quality_regression"],
            max_critical_errors=gates["max_critical_errors"],
        ),
        ("stop",) if stop else ("continue",) if require_pair else ("continue", "stop"),
    )
    if next_move == "stop" and not stop:
        stop = "hub_stop"
    proposed = dict(
        plan=selected["plan"], ordered_actions=selected["actions"], **decision_fields(metrics, quality, cost)
    )
    review = await ctx.call_tool(
        "send_peer",
        {
            "to": "decision_review",
            "message": json.dumps(
                dict(experiment_ref=experiment_ref, build_id=build["build_id"], recommendation=proposed)
            ),
        },
    )
    if not review["passed"] or not all(
        orch.approved(k)
        for k in (
            "trace_analyst",
            "optimizer",
            "quality_rubric",
            "builder_test",
            "paired_experiment",
            "quality_eval",
            "cost_eval",
            "decision_hub",
        )
    ):
        raise ValueError("Trial is missing an independent review")
    entry = dict(
        **proposed,
        experiment_ref=experiment_ref,
        quality=quality,
        cost=cost,
        build=build,
        dataset_ref=ws.read_json("/input/dataset_manifest.json")["dataset_ref"],
        experiment=experiment,
        pairs=read_jsonl(ctx.raw_workspace.resolve("/experiments/current/pairs.jsonl")),
        comparison=comp,
        reviewer=review["report"],
        effect=rec["effect"],
        metrics=metrics,
    )
    if "objective" in rec:
        # Feedback and independent review have now settled. Reprice all previous contenders too.
        entry["role_usage"] = used.snapshot()["role_usage"]
        rec["objective"] = objective([*history, rec], cfg, prices, entry["role_usage"])
        current_best = best([*history, rec])
        winner = current_best["round"] if current_best else 0
        charge = rec["objective"]["agent_cost"]["per_batch"]
        if charge is None or charge + metrics["overhead"] >= ceiling:
            stop = "unsettled_agent_usage" if charge is None else "agent_cost_budget"
    ws.write_json(archive_path(n), entry)
    rec.update(
        hash=digest(entry),
        winner=winner,
        stop=stop,
        role_tokens=used.model_tokens_used - sum(t["role_tokens"] for t in history),
        role_calls=used.model_calls_used - sum(t["role_calls"] for t in history),
    )
    history.append(rec)
    ledger = dict(objective_mode=cfg["budget"]["objective"], rounds=history, winner=winner, stop=stop)
    if "http_content" in selected:
        from .http_search import ablations

        ledger["ablations"] = ablations(history)
    ws.write_json("/agents/decision_hub/work/optimization.json", ledger)
    if not stop:
        return "next_trial"
    win = ws.read_json(archive_path(winner)) if winner else None
    if not win:
        return dict(
            schema_version="2",
            role=ctx.role,
            status="unfinished",
            disposition="keep_baseline_not_profitable",
            summary="No trial cleared all measured gates",
            artifacts=["/agents/decision_hub/work/optimization.json"],
            issues=[],
            payload=dict(
                choice="keep_baseline",
                optimization=ledger,
                deployable=False,
                optimization_mode=orch.optimization_mode,
                reward=0,
                **({"agent_cost": rec["objective"]["agent_cost"]} if "objective" in rec else {}),
            ),
        )
    summary = {
        k: win[k]
        for k in (*proposed, "dataset_ref", "build", "quality", "cost", "experiment_ref", "reviewer")
    }
    summary.update(
        optimization=ledger, usage=used.snapshot()["role_usage"], reference=win["comparison"]["reference"]
    )
    if "objective" in rec:
        summary.update(net_fields(history, winner))
    load_winner(ws, summary)
    out = "/agents/decision_hub/work/recommendation.json"
    ws.write_json(out, summary)
    return dict(
        schema_version="2",
        role=ctx.role,
        status="completed",
        payload=summary,
        summary="Best reviewed policy on this batch",
        artifacts=[out],
        issues=[],
        review={"report": review["report"]},
    )
