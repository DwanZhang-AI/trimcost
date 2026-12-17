"""Aggregate arm scores and usage inside the evaluation directory. No raw events leave the host."""

from pathlib import Path
import os, sys, csv, hashlib, json, collections, math
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.http_proxy import policy_document, check_policy
from agent_cost_layer.public_traces import INTERVAL_S
from agent_cost_layer.cost import cost_per_success, paired_bootstrap_ci

from agent_cost_layer.util import digest
from agent_cost_layer.probes import OPERATIONS, HOST, split_policy, joint_hit, valid_wire_hits
from agent_cost_layer.agent_cost import account
from agent_cost_layer.model_gateway import DECISION_MODEL_VERSION

root = Path.cwd()
mode = sys.argv[2]
choice = {"trace": "test_only", "env": "environment_validated"}[mode]
opt = root.parent / mode / "opt"
lib = Path(sys.argv[1])


def load(f):
    return json.loads(f.read_text())


def quant(vals, q):
    return sorted(vals)[max(0, math.ceil(len(vals) * q) - 1)]


def weighted(item):
    writes = item["writes"]
    if writes.get("unspecified"):
        return None
    # Inclusive provider input already prices each write once.
    return (item["input_tokens"] - .8 * item["cached"] + 4 * item["output_tokens"]
            + .25 * writes.get("5m", 0) + writes.get("1h", 0))


def tally(pairs):
    s = dict(n=len(pairs), regressions=0, recoveries=0, both_fail=0, first_candidate=0)
    for p in pairs:
        a, b = p["baseline"]["success"], p["candidate"]["success"]
        s["regressions"] += int(a and not b)
        s["recoveries"] += int(b and not a)
        s["both_fail"] += int(not a and not b)
        s["first_candidate"] += int(p["order"][0] == "candidate")
    for arm in ("baseline", "candidate"):
        arr = [p[arm] for p in pairs]
        x = {
            k: sum(a[k] for a in arr)
            for k in [
                "calls",
                "success",
                "cached",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "changed",
                "cache_keys",
            ]
        }
        x["retries"] = sum(len(a["errors"]) for a in arr)
        x["latency_p50"] = quant([a["seconds"] for a in arr], 0.5)
        x["latency_p95"] = quant([a["seconds"] for a in arr], 0.95)
        x["controls"] = dict(collections.Counter(i for a in arr for i in a["controls"]))
        x["writes"] = {k: sum(a["writes"].get(k, 0) for a in arr) for k in ("5m", "1h", "unspecified")}
        x["weighted"] = weighted(x)
        x["weighted_J"] = (x["weighted"] / x["success"]
                           if x["success"] and x["weighted"] is not None else None)
        x["uncached_plus_output"] = x["total_tokens"] - x["cached"]
        for k in ("uncached_plus_output", "total_tokens"):
            x[k + "_J"] = cost_per_success(
                [
                    dict(
                        success=a["success"],
                        total_cost=a["total_tokens"] - (a["cached"] if k == "uncached_plus_output" else 0),
                    )
                    for a in arr
                ]
            )
        if len(set(a["unit"] for a in arr)) == 1:
            s["unit"] = arr[0]["unit"]
            x["metric"] = sum(a["metric"] for a in arr)
            x["metric_J"] = cost_per_success(
                [dict(success=a["success"], total_cost=a["metric"]) for a in arr]
            )
        s[arm] = x
    return s


def reconcile(m, pairs):
    """Independent arithmetic for the published benchmark tariffs, without the optimizer's cost function."""
    prefix = m["meter"] == "virtual_prefix_byte"
    native = m["meter"] in OPERATIONS
    raw = m["meter"] == "raw_tokens"
    assert native or raw or m["meter"] in ("proxy", "virtual_prefix_byte")
    assert m["resource_unit"] == (m["meter"] if native else "byte" if prefix else "token")
    if native:
        assert m["scope"] == "task_success" and m["reward_kind"] == "host_operations"
    assert m["scope"] != "virtual_prefix_units" or prefix
    assert m["scope"] != "fixed_turn_reference_match" or not prefix
    direct, read, short, long, output = (100, 10, 125, 200, 0) if prefix else (1, 0.2, 1.25, 2, 4)
    if raw:
        direct = read = short = long = output = 1
    for arm in ("baseline", "candidate"):
        a = m[arm]
        assert a["write"] == a["write_5m"] + a["write_1h"] + a["write_unspecified"]
        cold = direct * (a["ordinary"] + a["read"] + a["write"]) + output * a["output"]
        value = (
            direct * a["ordinary"]
            + read * a["read"]
            + short * a["write_5m"]
            + long * a["write_1h"] + a["write_unspecified"]
            + output * a["output"]
        )
        assert math.isclose(value, a["cost"], abs_tol=1e-7)
        assert math.isclose(cold - value, a["cache_credit"], abs_tol=1e-7)
        count = a["successes"] if m["scope"] == "task_success" and not raw else m["n"]
        if count:
            assert math.isclose(a["J"], (value + (m["overhead"] if arm == "candidate" else 0)) / count)
        else:
            assert a["J"] is None
        if (native or prefix) and m["scope"] == "task_success":
            rows = [p["trial"] for p in pairs if p["arm"] == arm]
            if native:
                assert all(
                    row["operation_count"] == row["cost"] == len(row["operation_events"])
                    and all(k == m["meter"] for k in row["operation_events"])
                    for row in rows
                )
            else:
                assert all(row["host_charge"] == row["cost"] for row in rows)
            u = a["provider"]
            assert not u["write"]
            assert math.isclose(u["cost"], u["ordinary"] + 0.2 * u["read"] + 4 * u["output"])
    a, b = m["baseline"], m["candidate"]
    assert math.isclose(a["cost"] - b["cost"], m["uncached_saving"] + m["cache_credit_delta"], abs_tol=1e-7)
    if a["J"] and b["J"] is not None:
        assert math.isclose(1 - b["J"] / a["J"], m["reward"], abs_tol=1e-10)
    else:
        assert m["reward"] is None


def verify_rounds(base, frozen):
    from agent_cost_layer.optimization import archive_path, best, verify_observations, feedback
    from agent_cost_layer.permissions import Workspace
    from agent_cost_layer.util import digest

    history = frozen["trials"]
    if not history:
        assert frozen["choice"] not in ("test_only", "environment_validated")
        return [], 0
    ws = Workspace(base / frozen["attempt"] / "workspace")
    ledger = ws.read_json("/agents/decision_hub/work/optimization.json")
    assert ledger["objective_mode"] == frozen["budget"]["objective"]
    assert ledger["rounds"] == history and ledger["stop"] and ledger["stop"] == history[-1]["stop"]
    assert len(set(h["effect"] for h in history)) == len(history)
    decisions = []
    for f in base.glob("attempt-*/decisions/optimizer-combine-*.json"):
        d = load(f)
        try:
            selected_plan = json.loads(d["output"])["decision"]
        except (ValueError, KeyError):
            continue
        decisions.append((selected_plan, json.loads(d["input"][1]["content"])["evidence"]))
    rounds = []
    for i, r in enumerate(history):
        assert r["round"] == i + 1
        doc = ws.read_json(archive_path(i + 1))
        assert digest(doc) == r["hash"] and doc["metrics"] == r["metrics"] and r["plan"] == doc["plan"]
        assert doc["effect"] == r["effect"]
        review = ws.read_json(doc["reviewer"])
        assert review["passed"] and review["subject_ref"] == doc["build"]["build_id"]
        m = verify_observations(
            ws, doc["pairs"], doc["experiment"], doc["comparison"], r["metrics"], doc["build"]
        )

        from agent_cost_layer.optimization import reward_view

        def match(e):
            mem = e["previous_trials"]
            return (
                len(mem) == i
                and r["plan"] in e["candidates"]
                and (not i or e["feedback"] == feedback(history[i - 1]))
                and all(
                    x["plan"] == y["plan"]
                    and x["reward"] == reward_view(y, history[i-1].get("objective"))["reward"]
                    and x["checks"] == reward_view(y, history[i-1].get("objective"))["checks"]
                    and x["plan"] not in e["candidates"]
                    and x["regressions"] == y["metrics"]["regressions"]
                    for x, y in zip(mem, history[:i])
                )
            )

        assert any(c == r["plan"] and match(e) for c, e in decisions), ("feedback", base.name, i)
        incumbent = best(history[: i + 1])
        assert r["winner"] == (incumbent["round"] if incumbent else 0)
        assert bool(r["stop"]) == (i == len(history) - 1)
        assert len(doc["pairs"]) == m["n"] * 2
        assert (m["scope"] == "task_success") == (mode == "env")
        if m["scope"] == "task_success":
            receipts = [t for p in doc["pairs"] for t in p["trial"]["receipts"]]
            assert len(receipts) >= 2 * m["n"]
            assert len(set(t["id"] for t in receipts)) == len(receipts)
            assert (
                doc["quality"]["quality_delta"]
                == (m["candidate"]["successes"] - m["baseline"]["successes"]) / m["n"]
            )
        elif m["scope"] == "fixed_turn_reference_match":
            receipts = [t for p in doc["pairs"] for t in p["trial"]["receipts"]]
            assert all(t["id"] for t in receipts) and len(set(t["id"] for t in receipts)) == len(receipts)
            assert len(receipts) == 2 * ws.read_json("/input/dataset_manifest.json")["request_count"]
            assert all(
                p["trial"]["success"] == all(t["matched"] for t in p["trial"]["receipts"])
                for p in doc["pairs"]
            )
        else:
            assert m["scope"] == "virtual_prefix_units" and set(m["checks"]) == {"reward"}
            receipts = []
        assert m["meter"] == ("raw_tokens" if frozen["budget"]["objective"] == "raw_tokens" else "proxy")
        runtime = ws.read_json(doc["build"]["policy_runtime_path"])
        hosts, spec = split_policy(runtime, frozen["host_handlers"])
        check_policy(spec)
        assert runtime["ordered_actions"] == doc["ordered_actions"]
        verified_http = 0
        coapplied = 0
        for pair in doc["pairs"]:
            row = pair["trial"]
            assert row.get("host_actions", []) == (list(hosts) if row["arm"] == "candidate" else [])
            for rec in row["receipts"]:
                proof = rec.get("http")
                if row["arm"] == "candidate":
                    assert proof and proof["pid"] > 0 and proof["policy"] == digest(spec)
                    assert proof["original"] == rec["original"] and proof["sent"] == rec["sent"]
                    assert proof["expected"] == [x["action_id"] for x in spec["ordered_actions"]]
                    verified_http += 1
                    coapplied += int(joint_hit(hosts, row.get("effects", {}), proof))
                else:
                    assert proof is None and rec["original"] == rec["sent"]
        reconcile(m, doc["pairs"])
        public = {
            k: m[k]
            for k in (
                "scope",
                "n",
                "overhead",
                "baseline",
                "candidate",
                "reward",
                "checks",
                "passed",
                "meter",
                "resource_unit",
                "reward_kind",
                "cache_credit_delta",
                "uncached_saving",
            )
        }
        if "objective" in r:
            from agent_cost_layer.agent_cost import objective
            frozen_cfg = ws.read_json("/input/gates.json")
            assert r["objective"] == objective(history[:i+1], frozen_cfg, {"basis": "proxy"}, doc["role_usage"])
            net = r["objective"]["candidates"][i]
            public.update(net_J=net["J"], net_reward=net["reward"],
                          agent_charge=r["objective"]["agent_cost"]["per_batch"])
        public["objective"] = frozen["budget"]["objective"]
        public["objective_reward"] = reward_view(r)["reward"]
        public["objective_checks"] = reward_view(r)["checks"]
        public["http_calls"] = verified_http
        public["provider_saving"] = m.get("provider_saving")
        public["effects"] = m.get("effects", {})
        public["changed_tasks"] = sum(
            bool(p["trial"].get("changed", 0)) for p in doc["pairs"] if p["arm"] == "candidate"
        )
        public["host_tasks"] = sum(
            bool(p["trial"].get("effects")) for p in doc["pairs"] if p["arm"] == "candidate"
        )
        public["observed"] = bool(
            m["candidate"]["changed"] or m["candidate"]["control_changes"] or any(public["effects"].values())
        )
        if "action_hits" in m:
            public["action_hits"] = m["action_hits"]
            public["joint_calls"] = coapplied
            public["observed"] = coapplied > 0
        if "executed" in m["checks"]:
            assert m["checks"]["executed"] == public["observed"]
        public["control_changes"] = m["candidate"]["control_changes"]
        selected = doc["comparison"]["selected"]
        a = doc["ordered_actions"]
        rules = selected.get("rules", {})
        by_policy = collections.defaultdict(collections.Counter)
        if m["resource_unit"] == "byte":
            # Pair by the candidate's realized strategy, never sum independent savings estimates.
            windows = {
                t["task_id"]: t["window"]["session"]
                for t in map(json.loads, ws.read_bytes("/input/projected_tasks.jsonl").splitlines())
            }
            for pair in doc["pairs"]:
                row = pair["trial"]
                arm = row["arm"]
                policy = rules[windows[row["task_id"]]]
                if "receipts" in row:
                    assert all(
                        rec["prefix"]["policy"] == ("5m" if arm == "baseline" else policy)
                        for rec in row["receipts"]
                    )
                by_policy[policy].update(
                    {
                        arm: row["cost"],
                        arm + "_read": row["read"],
                        arm + "_write": row["write"],
                        arm + "_n": 1,
                    }
                )
            assert all(v["baseline_n"] == v["candidate_n"] for v in by_policy.values())
            assert math.isclose(
                sum(v["baseline"] - v["candidate"] for v in by_policy.values()),
                m["baseline"]["cost"] - m["candidate"]["cost"],
                abs_tol=1e-7,
            )
        rounds.append(
            dict(
                **public,
                by_policy=dict(by_policy),
                round=i + 1,
                plan=r["plan"],
                actions=[x["action_id"] for x in a],
                rules=dict(collections.Counter(rules.values())),
                session_options={k: v for k, v in rules.items() if k in INTERVAL_S},
                regressions=len(m["regressions"]),
                winner=r["winner"],
                stop=r["stop"],
                received_feedback=i > 0,
                turn_calls=len(receipts),
                estimated=[doc["cost"].get("projection", doc["cost"])[k] for k in ("baseline", "candidate")],
                estimate_unit=doc["comparison"]["reference"]["prices"]["basis"],
                role_tokens=r["role_tokens"],
                role_calls=r["role_calls"],
                reserved=r["reserved"]
            )
        )
    assert ledger["winner"] == history[-1]["winner"] and bool(ledger["winner"]) == (
        frozen["choice"] == choice
    )
    if ledger["winner"]:
        assert frozen["plan"] == history[ledger["winner"] - 1]["plan"]
    return rounds, ledger["winner"]


def additional_usage(base, frozen):
    """Count complete observations outside the winning ledger once, even across review retries."""
    from agent_cost_layer.util import read_jsonl
    from agent_cost_layer.optimization import score, verify_observations
    from agent_cost_layer.permissions import Workspace

    seen = {t["metrics"]["binding"] for t in frozen["trials"]}
    extra = []
    for path in sorted(base.glob("attempt-*/workspace/experiments/current/pairs.jsonl")):
        pairs = read_jsonl(path)
        rows = [p["trial"] for p in pairs]
        key = rows[0]["binding"]
        if key in seen:
            continue
        seen.add(key)
        ws = Workspace(path.parents[2])
        exp = ws.read_json("/experiments/current/experiment_manifest.json")
        cfg = ws.read_json("/input/gates.json")
        ids = [t["task_id"] for t in ws.read_json("/input/dataset_manifest.json")["tasks"]]
        result = score(
            rows, ids, key, exp["trial_scope"], cfg["gates"], cfg["budget"].get("amortized_trial_cost", 0)
        )
        result.update(
            binding=key, experiment_ref=exp["experiment_ref"], build_id=exp["candidate"]["build_id"]
        )
        comp = ws.read_json("/agents/optimizer/work/replay_comparison.json")
        verify_observations(ws, pairs, exp, comp, result)
        calls = sum(len(r.get("receipts", [])) for r in rows)
        if calls:
            extra.append(
                dict(
                    plan=comp["selected"]["plan"],
                    calls=calls,
                    reward=result["reward"],
                    passed=result["passed"],
                    regressions=len(result["regressions"]),
                    tokens=sum(
                        sum(r.get("provider", r)[k] for k in ("ordinary", "read", "output", "write"))
                        for r in rows
                    ),
                )
            )
    return extra


ix = {r["slot"]: r for r in csv.DictReader((lib / "independent65/index65.csv").open())}
assert len(ix) == 65
reports = []
groups = collections.defaultdict(list)
roles = collections.defaultdict(collections.Counter)
seen_decisions = set()
for slot, r in sorted(ix.items()):
    base = opt / slot
    frozen = load(base / "sealed.json")
    assert frozen["mode"] == ("trace_only" if mode == "trace" else "environment")
    rounds, winner = verify_rounds(base, frozen)
    if rounds:
        assert sum(rr["role_tokens"] for rr in rounds) == frozen["tokens"]
        assert sum(rr["role_calls"] for rr in rounds) == frozen["model_calls"]
        assert sum(rr["turn_calls"] for rr in rounds) <= frozen["trial_calls"]
    assert (frozen["outcome"] == "batch_reviewed") == bool(winner) == bool(frozen["plan"])
    trial = frozen["choice"] == choice
    if trial:
        pol = ActiveLayerPolicy.from_reviewed_trial(base / frozen["attempt"])
        assert [a["action_id"] for a in pol.ordered_actions] == frozen["actions"]
    full_policy = policy_document(pol if trial else None)
    hosts, expected_policy = split_policy(full_policy, frozen["host_handlers"])
    cfg = load(base / frozen["attempt"] / "workspace/input/gates.json")
    assert all(cfg["budget"][k] == v for k, v in frozen["budget"].items())
    assert mode != "trace" or not frozen["host_handlers"]
    check_policy(expected_policy)
    decision_tokens = 0
    previous_tokens = 0
    for f in sorted(base.glob("attempt-*/decisions/*.json")):
        doc = load(f)
        u = doc["usage"]
        assert doc["model"] == DECISION_MODEL_VERSION
        assert doc["response_id"] not in seen_decisions
        seen_decisions.add(doc["response_id"])
        decision_tokens += u["total_tokens"]
        if f.parents[1].name != frozen["attempt"]:
            previous_tokens += u["total_tokens"]
        roles[doc["role"]].update(
            calls=1,
            input=u["input_tokens"],
            output=u["output_tokens"],
            tokens=u["total_tokens"],
            cached=u.get("input_tokens_details", {}).get("cached_tokens", 0),
            previous=u["total_tokens"] if f.parents[1].name != frozen["attempt"] else 0,
        )
    assert decision_tokens == frozen["tokens"], ("role usage", slot, decision_tokens, frozen["tokens"])
    paid = [
        json.loads(line) for f in base.glob("attempt-*/usage.jsonl") for line in f.read_text().splitlines()
    ]
    assert len({p["id"] for p in paid}) == len(paid)
    provider = dict(calls=len(paid), **{k: sum(v[k] for v in paid) for k in ("input", "read", "output")})
    assert sum(r["turn_calls"] for r in rounds) <= len(paid) <= frozen["trial_calls"]
    data = []
    applied = collections.Counter()
    coapplied = 0
    joint_cases = set()
    shared = 0
    for case in range(1, 31):
        d = Path("paired") / slot / ("%02d" % case)
        record = load(d / "pair.json")
        binding = load(d / "binding.json")
        assert binding["decisions"][mode] == digest(frozen) and binding["hidden"] == r["hidden_sha256"]
        assert record["mapping"] == binding["mapping"] and binding["transport"] == "standalone_http"
        if mode == "env":
            assert binding["host_handlers"] == frozen["host_handlers"]
        label = record["mapping"][mode]
        assert label in ("env", "trace")
        shared += int(record["mapping"]["trace"] == record["mapping"]["env"])
        assert record["slot"] == slot and record["case"] == case
        p = dict(
            baseline=record["baseline"],
            candidate=record[label],
            order=["candidate" if k == label else k for k in record["order"] if k in (label, "baseline")],
        )
        assert sorted(p["order"]) == ["baseline", "candidate"]
        assert p["candidate"]["unit"] == p["baseline"]["unit"]
        for arm in ["baseline", "candidate"]:
            arm_dir = d / (label if arm == "candidate" else "baseline")
            armdata = p[arm]
            assert load(arm_dir / "score.json") == armdata
            records = [json.loads(line) for line in (arm_dir / "wire.jsonl").read_text().splitlines()]
            assert all(
                rec["status"] == "completed" and rec["model"] == os.environ["TRIMCOST_TASK_MODEL"]
                for rec in records
            )
            assert (
                len(records) == armdata["calls"]
                and sum(rec["usage"]["total_tokens"] for rec in records) == armdata["total_tokens"]
            )
            for field in ("input_tokens", "output_tokens"):
                assert sum(rec["usage"][field] for rec in records) == armdata[field]
            from agent_cost_layer.cache_methods import provider_usage

            usage = [provider_usage(rec["usage"], allow_unspecified=True) for rec in records]
            assert sum(u["cached_read_tokens"] for u in usage) == armdata["cached"]
            writes = collections.Counter()
            for item in usage:
                writes.update(item["cache_write_by_ttl"])
            assert dict(writes) == armdata["writes"]
            if armdata["unit"] in OPERATIONS:
                assert len(armdata["operation_events"]) == armdata["metric"]
                assert set(armdata["operation_events"]) <= {armdata["unit"]}
                if armdata["unit"] == "upstream_calls":
                    assert armdata["calls"] == armdata["metric"]
            assert not armdata["controls"]
            effects = armdata["effects"]
            assert set(effects) <= set(hosts) and all(type(n) is int and n > 0 for n in effects.values())
            if arm == "baseline":
                original = records[0]["original"]
            if "19" in effects:
                assert arm == "candidate" and effects["19"] == 1 and armdata["skipped_first"] == original
            else:
                assert armdata["skipped_first"] is None
                if hosts:
                    assert records[0]["original"] == original
            applied.update(effects)
            for rec in records:
                proof = rec["http"]
                if arm == "baseline":
                    assert proof is None and rec["original"] == rec["sent"]
                else:
                    assert proof and proof["pid"] > 0 and proof["policy"] == digest(expected_policy)
                    assert rec["sent"] == proof["sent"] and rec["original"] == proof["original"]
                    assert (rec["sent"] != rec["original"]) == bool(proof["changed"] or proof["cache_key"])
            if arm == "candidate":
                for rec in records:
                    proof = rec["http"]
                    assert proof["expected"] == [a["action_id"] for a in expected_policy["ordered_actions"]]
                    assert valid_wire_hits(proof)
                    applied.update(proof["applied"])
                    if joint_hit(hosts, effects, proof):
                        coapplied += 1
                        joint_cases.add(len(data))
                assert sum(x["http"]["changed"] for x in records) == armdata["changed"]
                assert sum(x["http"]["cache_key"] for x in records) == armdata["cache_keys"]
            if arm == "baseline" or not trial:
                assert not armdata["effects"]
                assert not armdata["changed"] and not armdata["controls"] and not armdata["cache_keys"]
        data.append(p)
    assert len(data) == 30
    routed = collections.defaultdict(collections.Counter)
    for p in data:
        a, b = p["baseline"], p["candidate"]
        if a["unit"] == "virtual_prefix_units":
            controls = set(b["controls"])
            assert len(controls) <= 1
            policy = next(iter(controls), "5m")
            for arm in ("baseline", "candidate"):
                item = p[arm]
                routed[policy].update(
                    {
                        arm: item["metric"],
                        arm + "_n": 1,
                        arm + "_success": int(item["success"]),
                        **({arm + "_weighted_x5": 5 * weighted(item)}
                           if weighted(item) is not None else {arm + "_unpriced": 1}),
                    }
                )
    reason = frozen["outcome"]
    if reason == "keep_baseline_not_profitable":
        opts = list((base / frozen["attempt"] / "decisions").glob("optimizer-combine-*.json"))
        if opts and json.loads(load(opts[0])["output"])["decision"] == "keep":
            reason = "keep_baseline_by_choice"
    grade = tally(data)
    grade.update(
        slot=slot,
        mode=mode,
        shared=shared,
        action_hits=dict(applied),
        joint_calls=coapplied,
        joint_cases=len(joint_cases),
        previous_tokens=previous_tokens,
        provider=provider,
        routed=dict(routed),
        host_effects={
            aid: sum(p["candidate"]["effects"].get(aid, 0) for p in data)
            for aid in frozen["actions"]
            if aid in HOST
        },
        affected_cases=sum(
            bool(
                p["candidate"]["effects"]
                or p["candidate"]["changed"]
                or p["candidate"]["cache_keys"]
                or p["candidate"]["controls"]
            )
            for p in data
        ),
        deferred=(
            [
                a["action_id"]
                for a in load(base / frozen["attempt"] / "workspace/agents/decision_hub/work/deferred.json")[
                    "actions"
                ]
            ]
            if (base / frozen["attempt"] / "workspace/agents/decision_hub/work/deferred.json").exists()
            else []
        ),
        additional_usage=additional_usage(base, frozen),
        rpm_rejections=sum(v.get("rpm_rejections", 0) for v in frozen["usage"].values()),
        unreceipted_role_calls=frozen["model_calls"] - sum(v["receipts"] + v.get("rpm_rejections", 0) for v in frozen["usage"].values()),
        http_calls=sum(p["candidate"]["calls"] for p in data),
        http_search_calls=sum(bool(x.get("http")) for x in paid),
        outcome=reason,
        plan=frozen["plan"],
        actions=frozen["actions"],
        trial=trial,
        rounds=rounds,
        winner=winner,
        trial_calls=frozen["trial_calls"],
        attempts=len(list(base.glob("attempt-*/summary.json"))),
        opt_calls=frozen["model_calls"],
        opt_tokens=frozen["tokens"],
        opt_seconds=frozen["seconds"],
    )
    from agent_cost_layer.http_quality import acceptance
    from agent_cost_layer.http_search import ablations

    grade["ablations"] = ablations(rounds)
    budget = cfg["budget"]
    bill = account(budget, {"basis": "proxy"}, frozen["usage"])
    charge = None if not bill or bill["per_batch"] is None else bill["per_batch"] / frozen["tasks"]
    grade["acceptance"] = acceptance(
        full_policy, grade, objective=budget["objective"], agent_per_task=charge,
        min_saving=cfg["gates"]["min_net_savings_ratio"],
        max_p95_ratio=cfg["gates"]["max_p95_latency_ratio"],
    )
    grade["agent_cost"] = bill
    grade["selected_raw_saving"] = grade["acceptance"]["scores"]["raw_tokens"] if trial else None
    grade["effective_raw_saving"] = (grade["selected_raw_saving"]
                                     if grade["acceptance"]["decision"] == "eligible" else 0)
    grade["raw_status"] = (
        "no_candidate" if not trial else "not_executed" if not coapplied
        else "missing_usage" if grade["selected_raw_saving"] is None
        else "reduced" if grade["selected_raw_saving"] > 0
        else "increased" if grade["selected_raw_saving"] < 0 else "unchanged"
    )
    reports.append(grade)
    for group in ("all", "AB" if trial else "AA", "AB_" + grade["unit"] if trial else "AA_" + grade["unit"]):
        groups[group].extend(data)
    if trial:
        groups["action_" + "+".join(frozen["actions"])].extend(data)
totals = {k: tally(v) for k, v in groups.items()}
raw_baseline = sum(r["baseline"]["total_tokens"] for r in reports)
raw_effective = sum(
    r["candidate" if r["acceptance"]["decision"] == "eligible" else "baseline"]["total_tokens"]
    for r in reports
)
totals["all"].update(
    raw_status=dict(collections.Counter(r["raw_status"] for r in reports)),
    effective_raw_saving=1 - raw_effective / raw_baseline if raw_baseline else None,
)
for group in ["all", "AB", "AA"]:
    byslot = [a for a in reports if group == "all" or a["trial"] == (group == "AB")]
    if not byslot:
        continue
    totals[group]["token_ci_by_question"] = paired_bootstrap_ci(
        *[[s[arm]["total_tokens"] for s in byslot] for arm in ["baseline", "candidate"]]
    )["saving_ratio_ci_95"]
print(
    json.dumps(
        dict(
            questions=reports,
            summary=totals,
            optimizer=roles,
            mode=mode,
            receipted_decisions=len(seen_decisions),
            coverage=dict(verified_arm=2 * len(groups["all"])),
            incidents=len(list(Path("paired").glob("Q*/*/*/incident.json"))),
        ),
        separators=(",", ":"),
    )
)
