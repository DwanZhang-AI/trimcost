"""Independent65 external executor. Only the application sees the hidden state.
Both arms use the original business loop in base mode. Candidate applications
see just a different endpoint. Policy execution lives in another process.
"""

import asyncio, copy, csv, collections, hashlib, httpx, json, os, random, sys, time, traceback, zipfile
from pathlib import Path
from contextlib import AsyncExitStack
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.proxy_trial import proxy_process
from agent_cost_layer.util import atomic_json, digest

os.umask(0o077)
ROOT = Path.cwd()
LIB = Path(sys.argv[1]).resolve()
os.environ["BENCHMARK65"] = str(LIB)
from agent_cost_layer.probes import split_policy
from agent_cost_layer.cache_methods import provider_usage
from benchmark65 import enabled_hooks, Bridge, WAVE, P04, core, business, run_task, hashdata

out = ROOT / "paired"
out.mkdir(exist_ok=True)
idx = {r["slot"]: r for r in csv.DictReader((LIB / "independent65/index65.csv").open())}
assert len(idx) == 65
wave_cases = {
    t["id"]: t
    for n in ["app", "compact", "directories"]
    for t in json.loads((WAVE / (n + ".json")).read_text())
    if t["split"] == "val"
}
native_cases = {t["case"]: t for t in json.loads((P04 / "cases.json").read_text()) if t["split"] == "val"}


def getcase(z, r, j):
    if r["source"] != "prior" and r["source_version"] in ("balanced-v1", "new-report-reader"):
        st = json.loads(z.read("val/%02d/state.json" % j))
        t = st["case"]
        assert t["split"] == "val" and t["primary"] == r["primary"]
        return t, "reader" if r["source_version"] == "new-report-reader" else "service"
    assert r["source"] == "prior"
    if r["primary"] == "P04":
        case = "val-%03d" % j
        t = native_cases[case]
        assert business.gold(t) == json.loads(z.read(case + "/gold.json"))
        return t, "native"
    ident = json.loads(z.read("val/%02d/baseline-score.json" % j))["id"]
    t = wave_cases[ident]
    assert t["pattern"] == r["primary"]
    return t, "school" if t["pattern"] in ("P02", "P03") else ("receipt" if t["pattern"] == "P06" else "jobs")


async def execute(client, t, kind, folder, identity, host_ids):
    folder.mkdir(parents=True, exist_ok=True)
    b = Bridge(client, folder, identity)
    b.configure_actions(host_ids)
    try:
        score = await run_task(b, t, kind, folder)
        elapsed = time.monotonic() - b.start
        counts = {k: sum(v[k] for v in b.usage) for k in ("input_tokens", "output_tokens", "total_tokens")}
        if score["metric"] is None:
            score["metric"] = counts["total_tokens"]
        usage = [provider_usage(v, allow_unspecified=True) for v in b.usage]
        writes = collections.Counter()
        for item in usage:
            writes.update(item["cache_write_by_ttl"])
        score.update(
            counts,
            writes=dict(writes),
            seconds=round(elapsed, 4),
            success=bool(score["ok"] and elapsed <= 120),
            calls=len(b.usage),
            cached=sum(v["cached_read_tokens"] for v in usage),
            changed=b.changed,
            cache_keys=b.changed_key,
            controls=b.directives,
            errors=b.failures,
        )
        atomic_json(folder / "score.json", score)
        return score
    except BaseException as ex:
        atomic_json(
            folder / "incident.json",
            dict(error=type(ex).__name__, codes=b.failures, usage=b.usage, trace=traceback.format_exc()),
        )
        raise


MODES = {"trace": "test_only", "env": "environment_validated"}


def frozen(slot):
    decisions, policies, mapping = {}, {"baseline": None}, {}
    by_effect = {}
    for mode, choice in MODES.items():
        dest = ROOT.parent / mode / "opt" / slot
        decision = json.loads((dest / "sealed.json").read_text())
        assert decision["slot"] == slot
        assert decision["mode"] == ("trace_only" if mode == "trace" else "environment")
        trial = None
        if decision["outcome"] == "batch_reviewed":
            if decision["choice"] != choice:
                raise ValueError("Unexpected mode or policy choice")
            trial = ActiveLayerPolicy.from_reviewed_trial(dest / decision["attempt"])
            assert decision["plan"] and decision["actions"] == [a["action_id"] for a in trial.ordered_actions]
        elif decision["plan"] or decision["actions"] or decision["choice"] in MODES.values():
            raise ValueError("Unreviewed policy")
        allowed = sorted(enabled_hooks()) if mode == "env" else []
        if decision["host_handlers"] != allowed:
            raise ValueError("Host interface differs from search")
        split_policy(trial, allowed)
        decisions[mode] = decision
        # Same full host and wire policy, same observation. Keep a separate A/A draw for abstentions.
        key = hashdata([trial.ordered_actions, trial.trigger, trial.capabilities]) if trial else "control"
        label = by_effect.setdefault(key, mode)
        mapping[mode] = label
        policies[label] = trial
    if decisions["trace"]["budget"] != decisions["env"]["budget"]:
        raise ValueError("Inconsistent objectives")
    if decisions["trace"]["input_hash"] != decisions["env"]["input_hash"]:
        raise ValueError("Inconsistent public inputs")
    return decisions, policies, mapping


async def main():
    samples = int(sys.argv[2])
    wanted = sorted(idx) if sys.argv[3] == "all" else sys.argv[3:]
    if not 1 <= samples <= 30 or len(set(wanted)) != len(wanted) or not set(wanted) <= idx.keys():
        raise SystemExit("Choose 1..30 scenarios and unique blind question IDs")
    tasks = collections.defaultdict(list)
    issues = []
    for slot in wanted:
        decisions, policies, mapping = frozen(slot)
        r = idx[slot]
        path = Path(r["hidden"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["hidden_sha256"]
        with zipfile.ZipFile(path) as z:
            for j in range(1, samples + 1):
                t, kind = getcase(z, r, j)
                target = out / slot / ("%02d" % j)
                evidence = dict(
                    task=hashdata(t),
                    model=core.MODEL,
                    transport="standalone_http",
                    host_handlers=decisions["env"]["host_handlers"],
                    hidden=r["hidden_sha256"],
                    decisions={m: digest(v) for m, v in decisions.items()},
                    mapping=mapping,
                )
                identity_file = target / "binding.json"
                if target.exists():
                    if not identity_file.is_file() or json.loads(identity_file.read_text()) != evidence:
                        raise ValueError("Existing result has different inputs or policy")
                else:
                    target.mkdir(parents=True)
                    atomic_json(identity_file, evidence)
                if not (target / "pair.json").is_file():
                    tasks[slot].append((slot, j, t, kind, target, policies, mapping))
    print("QUEUED", sum(map(len, tasks.values())), flush=True)
    sem = asyncio.Semaphore(int(os.environ.get("PAIR_CONCURRENCY", "8")))
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=core.SOCK), timeout=80) as client:

        async def one(slot, j, t, kind, target, policies, mapping, endpoints):
            async with sem:
                if len(issues) >= 6:
                    return
                identity = slot + "-" + str(j)
                order = list(dict.fromkeys(mapping.values()))
                # Counterbalance distinct candidate arms. Use benchmark's baseline-first order.
                if (j + int(slot[1:])) % 2:
                    order.reverse()
                order.insert(0 if t["first"] in ("base", "full") else len(order), "baseline")
                pair = dict(slot=slot, case=j, order=order, mapping=mapping)
                for arm in order:
                    here = target / arm
                    try:
                        if (here / "score.json").exists():
                            score = json.loads((here / "score.json").read_text())
                        else:
                            if here.exists():
                                here.rename(here.with_name(arm + "-prior-" + str(time.time_ns())))
                            client, host_ids = endpoints[arm]
                            score = await execute(client, copy.deepcopy(t), kind, here, identity, host_ids)
                        pair[arm] = score
                    except Exception as exc:
                        issues.append(identity)
                        print("INCIDENT", identity, arm, type(exc).__name__, flush=True)
                        return
                assert len({pair[k]["unit"] for k in order}) == 1
                atomic_json(target / "pair.json", pair)

        # One immutable process per distinct route, outside the per-case latency window.
        # The runner selects the route. No benchmark id is sent as an input or HTTP header.
        workers = asyncio.Semaphore(3)

        async def batch(rows):
            async with workers, AsyncExitStack() as stack:
                endpoints = {"baseline": (client, ())}
                for arm, policy in rows[0][5].items():
                    if arm != "baseline":
                        ids, wire = split_policy(policy, enabled_hooks())
                        endpoints[arm] = (await stack.enter_async_context(proxy_process(wire, core.SOCK)), ids)
                random.Random(1215).shuffle(rows)
                await asyncio.gather(*(one(*row, endpoints) for row in rows))

        await asyncio.gather(*(batch(rows) for rows in tasks.values()))
    print("FINISHED", len(list(out.glob("Q*/*/pair.json"))), "issues", len(issues), flush=True)
    if issues:
        raise SystemExit("Incomplete pairs. Inspect incident logs before resuming.")


if __name__ == "__main__":
    asyncio.run(main())
