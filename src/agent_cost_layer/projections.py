"""Loss-limited transfer of raw-derived measurements to the multi-agent workspace.

Only counts leave the data host. No price, grade, recommendation or observed
provider usage is an input to the optimizer. Policies are applied before caching.
"""
from __future__ import annotations

from collections import Counter
from itertools import chain
import json

from .actions import apply_ordered_actions
from .batch import _check_scope, summarize
from .session_cache import project_windows, rates_for, validate_window
from .batch_replay import PAGE, Replay, SCENARIOS, TTLS
from .importer import prepare_batch, prepare_gates, prepare_metadata
from .util import canonical_json, digest, write_jsonl

CONTENT = {
    "09": dict(action_id="09", params={"data_before_question": True}),
    "13": dict(action_id="13", params={"drop_fields": [], "compact_json": True}),
    "15": dict(action_id="15", params={"threshold_tokens": 512, "head_tokens": 256,
                                       "tail_tokens": 256, "keep_latest_non_empty": True}),
}
GROUPS = ("00", "13", "15", "13+15")
SCOPED = ("13@128", "13@160")
LAYOUT = ("09", "09+13", "09+15", "09+13+15")
COLUMNS = ("ordinary", "read", "write", "hit_calls")
VERSION = "raw-features-v2"


def actions_for(group, cache, table=False):
    name, _, threshold = group.partition("@")
    actions = [CONTENT[k] for k in name.split("+") if k != "00"]
    if threshold:
        actions = [dict(actions[0], params=dict(actions[0]["params"], min_saved_tokens=int(threshold)))]
    if table:
        actions = [dict(a, params=dict(a["params"], exact_table_copy=True)) if a["action_id"] == "13"
                   else a for a in actions]
    if cache not in ("cold", "automatic"):
        policy, ttl = SCENARIOS[cache]
        actions.append(dict(action_id="03", params=dict(policy=policy, page_size=128, ttl_seconds=TTLS[ttl])))
        if ttl == "1h":
            actions.append(dict(action_id="10", params=dict(ttl=ttl)))
    return actions or [dict(action_id="00", params={})]


def _variant(row, transforms):
    """Transform each distinct tool block once per position (latest or historical)."""
    blocks = list(row["blocks"])
    opaque = list(row.get("opaque", [None] * len(blocks)))
    items = {}
    for i, text in enumerate(blocks):
        if '"tool"' not in text and '"function_call_output"' not in text:
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("role") == "tool":
            field, key = "content", "messages"
        elif obj.get("type") == "function_call_output":
            field, key = "output", "input"
        else:
            continue
        if str(obj.get(field, "")).strip():
            items[i] = (obj, field, key)
    variants, calls, changes = {}, [], 0
    for call in row["calls"]:
        indices = call["refs"]
        last = {items[i][2]: pos for pos, i in enumerate(indices) if i in items}
        refs = list(indices)
        for pos, i in enumerate(indices):
            if i not in items or opaque[i] is not None:
                continue
            obj, field, key = items[i]
            latest = pos == last[key]
            if (i, latest) not in variants:
                applicable = [a for a in transforms if a["action_id"] != "15" or not latest]
                if not applicable:
                    continue
                # A sentinel makes the original block historical in the runtime tool.
                tail = [] if latest else [{**obj, field: "latest"}]
                val = apply_ordered_actions({key: [obj, *tail]}, applicable).request[key][0]
                ref = i
                if val != obj:
                    ref = len(blocks)
                    blocks.append(canonical_json(val) + ("\n" if blocks[i].endswith("\n") else ""))
                    opaque.append(None)
                variants[i, latest] = ref
            refs[pos] = variants[i, latest]
        changes += int(refs != indices)
        calls.append(dict(call, refs=refs))
    return dict(row, blocks=blocks, opaque=opaque, calls=calls), changes


def _pack(base, variants, source):
    result = []
    for tid, task in base.tasks.items():
        groups = {}
        for name, replay in variants.items():
            obs = replay.tasks[tid]
            counts = obs["counts"]
            groups[name] = dict(input=counts["input"], changed=counts["changed_calls"],
                                lost=counts["lost_probes"], warm=counts["warm_read"],
                                retained=counts["retained_read"], pages={
                                    k: [v[c] for c in COLUMNS] for k, v in obs["scenarios"].items()
                                } if not counts["missing_timing"] else {})
        signals = {aid: base.checks[aid] for aid, ids in base.matches.items() if tid in ids}
        result.append(dict(task_id=tid, slice=task["slice"], counts=task["counts"], groups=groups,
                           signals=signals, source=source))
    return result


def wire_features(row):
    base, variants, tokens = Replay(), {}, {}
    base.wire([row], token_cache=tokens)
    for group in GROUPS[1:]:
        variant, changed = _variant(row, actions_for(group, "cold"))
        if not changed:
            continue
        variant_replay = Replay()
        variant_replay.wire([variant], token_cache=tokens, original_calls=row["calls"])
        variant_replay.tasks[row["trace_id"]]["counts"]["changed_calls"] = changed
        variants[group] = variant_replay
    return _pack(base, {"00": base, **variants}, "wire_projection")[0]


def project(rows, config, records):
    it = iter(rows)
    first = next(it, None)
    if not isinstance(first, dict):
        raise ValueError("Expected raw trace rows")
    rows = chain([first], it)
    if "blocks" in first:
        return envelope(list(map(wire_features, rows)))
    rows = list(rows)
    if any("blocks" in row for row in rows):
        raise ValueError("A batch cannot mix SDK and block rows")
    normalized, manifest, meta, _ = prepare_batch(raw_traces=rows, business_config=config, meta_records=records)
    _check_scope(meta, records, normalized, config)
    variants = {}
    meter = config.get("prefix_meter")
    groups = ("00",) if meter else GROUPS + (LAYOUT if config.get("allow_layout") else ()) + SCOPED
    for name in groups:
        replay = Replay()
        actions = actions_for(name, "cold", config.get("allow_table_projection"))
        replay.sdk(normalized, manifest, meta, transforms=actions if name != "00" else None)
        variants[name] = replay
    tasks = _pack(variants["00"], variants, "sdk_or_conversation")
    if meter:
        project_windows(tasks, normalized, meter)
    return envelope(tasks, settings=projection_settings(config),
                    duplicates=len(rows)-len(normalized), rows=len(rows), meta=meta)


def projection_settings(config):
    return digest({k: config.get(k) for k in ("allow_layout", "allow_table_projection", "prefix_meter",
                                             "evaluation_target", "baseline_actions", "baseline_cache_disabled")})


def envelope(tasks, **info):
    return dict(version=VERSION, fingerprint=digest(tasks), tasks=tasks, **info)


def import_features(workspace, payload, config, records):
    tasks = payload["tasks"]
    if not tasks or payload.get("version") != VERSION or payload["fingerprint"] != digest(tasks):
        raise ValueError("Empty, damaged, or incompatible projection")
    ids = [t["task_id"] for t in tasks]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i.strip() for i in ids):
        raise ValueError("Invalid or duplicate task ID")
    source = tasks[0]["source"]
    if source == "wire_projection":
        meta = prepare_metadata(records, config)
        _check_scope(meta, records, None, config)
    else:
        if source != "sdk_or_conversation" or payload.get("settings") != projection_settings(config):
            raise ValueError("Projection does not match the configured transformations and meter")
        meta = dict(payload["meta"])
    if config.get("prefix_meter") and (config.get("baseline_actions") or source == "wire_projection"):
        raise ValueError("Explicit prefix meter requires SDK traces and its own 5m baseline")
    disabled = config.get("baseline_cache_disabled", False)
    if type(disabled) is not bool or disabled and (config.get("prefix_meter") or any(
            a["action_id"] != "00" for a in config.get("baseline_actions") or [])):
        raise ValueError("Conflicting cache baseline")
    meta["baseline_cache_disabled"] = disabled
    meta["prefix_meter"] = config.get("prefix_meter")
    meta["allow_table_projection"] = bool(config.get("allow_table_projection")) and source != "wire_projection"
    meta["allow_layout"] = bool(config.get("allow_layout")) and source != "wire_projection"
    meta["paired_test"] = config.get("evaluation_target") == "paired"
    gates = prepare_gates(meta, config)
    meta["objective"] = gates["budget"]["objective"]
    manifest = dict(batch_version=1, task_count=len(ids), gaps=gates["gaps"])
    for task in tasks:
        counts = task["counts"]
        if (not isinstance(counts, dict) or not {"calls", "input", "output"} <= counts.keys()
                or any(type(v) is not int or v < 0 for v in counts.values())):
            raise ValueError("Invalid raw counters")
        if (task["source"] != source or counts["calls"] < 1 or task["groups"]["00"]["input"] != counts["input"]
                or task["groups"]["00"]["changed"] or set(task["groups"]) - set(GROUPS + LAYOUT + SCOPED)):
            raise ValueError("Inconsistent projected task")
        if meta["prefix_meter"]:
            validate_window(task.get("window"), counts["calls"])
        elif "window" in task:
            raise ValueError("Unexpected explicit prefix observations")
        if not meta["allow_layout"] and set(task["groups"]) & set(LAYOUT):
            raise ValueError("Layout not authorized")
        for v in task["groups"].values():
            if (any(type(v[k]) is not int for k in ("input", "changed", "lost"))
                    or v["input"] <= 0 or not 0 <= v["changed"] <= counts["calls"] or v["lost"] < 0
                    or set(v["pages"]) != (set() if counts.get("missing_timing") else set(SCENARIOS))):
                raise ValueError("Incomplete projection")
            old = task["groups"]["00"]
            if (any(type(v.get(k)) is not int or v[k] < 0 or v[k] % PAGE for k in ("warm", "retained"))
                    or v["warm"] > v["input"] or v["input"] - v["warm"] > (PAGE-1)*counts["calls"]
                    or v["retained"] > min(v["warm"], old["warm"])
                    or not v["changed"] and (v["input"], v["warm"], v["retained"]) !=
                       (old["input"], old["warm"], old["warm"])):
                raise ValueError("Invalid prefix retention")
            for values in v["pages"].values():
                if (len(values) != 4 or any(type(x) is not int or x < 0 for x in values)
                        or values[1] + values[2] > v["warm"] or sum(values[:3]) != v["input"] or values[3] > counts["calls"]):
                    raise ValueError("Non-conserving page counts")
    manifest.update(dataset_ref="features@2:" + payload["fingerprint"][7:25], source=source,
                    raw_records=payload.get("rows", len(tasks)), duplicates=payload.get("duplicates", 0),
                    request_count=sum(t["counts"]["calls"] for t in tasks),
                    tasks=[{"task_id": t["task_id"], "slice": t["slice"]} for t in tasks])
    meta["configured_actions"] = config.get("baseline_actions")
    workspace.write_json_system("/input/dataset_manifest.json", manifest)
    workspace.write_json_system("/input/meta.json", meta)
    workspace.write_json_system("/input/gates.json", gates)
    write_jsonl(workspace.resolve("/input/projected_tasks.jsonl"), tasks)


def observations(ctx):
    rows = [json.loads(line) for line in ctx.workspace.read_bytes("/input/projected_tasks.jsonl").splitlines()]
    manifest = ctx.workspace.read_json("/input/dataset_manifest.json")
    if "features@2:" + digest(rows)[7:25] != manifest["dataset_ref"]:
        raise ValueError("Changed or missing projection")
    return rows


def scan(ctx):
    rows = observations(ctx)
    manifest = ctx.workspace.read_json("/input/dataset_manifest.json")
    meta = ctx.workspace.read_json("/input/meta.json")
    replay = Replay()
    for row in rows:
        tid = row["task_id"]
        task = replay.task(tid, row["slice"])
        task["counts"] = Counter(row["counts"])
        for k, stats in row["groups"]["00"]["pages"].items():
            task["scenarios"][k].update(dict(zip(COLUMNS, stats)))
        for aid, check in row["signals"].items():
            replay.checks.setdefault(aid, check)
            replay.matches[aid].add(tid)
        for name in CONTENT:
            if row["groups"].get(name, {}).get("changed"):
                replay.matches[name].add(tid)
        if "window" in row:
            replay.matches["03"].add(tid)
            if "1h" in meta["prefix_meter"]["options"]:
                replay.matches["10"].add(tid)
        for group, stats in row["groups"].items():
            if stats["changed"] and any(v[1] > 0 for v in stats["pages"].values()):
                replay.matches["03"].add(tid)
                if any(v[1] > stats["pages"][key[:-2]+"5m"][1] for key, v in stats["pages"].items()
                       if key.endswith("/1h")):
                    replay.matches["10"].add(tid)
    runner=ctx.orchestrator.environment.host if ctx.orchestrator.environment else ctx.orchestrator.trial_runner
    if getattr(runner,"http_only",False):
        dataset={row["task_id"] for row in rows}
        for aid,matches in getattr(runner,"http_matches",{}).items():
            if not matches<=dataset:raise ValueError("HTTP eligibility outside this batch")
            replay.matches[aid].update(matches)
            replay.checks.setdefault(aid,"用相同输入配对验证请求改写、上游计费、截断和质量。")
    replay.checks["09"] = "验证结构化数据前置后的前缀复用、回答正确性及指令顺序。"
    report, _ = summarize(replay, meta, {"baseline_actions": meta["configured_actions"]},
                          manifest["dataset_ref"], manifest["source"], manifest["raw_records"], manifest["duplicates"])
    report["unsupported_baseline"] = bool(meta["configured_actions"] and report["configured_baseline"] is None)
    if meta["baseline_cache_disabled"]:
        report.update(configured_baseline="cold", current_scenario_cost=report["cold_cost"])
    elif report["configured_baseline"] == "cold":
        # Passthrough does not disable automatic provider reads.
        report.update(configured_baseline=None, current_scenario_cost=None)
    if meta["prefix_meter"]:
        meter = meta["prefix_meter"]
        missing = sum(t is None for row in rows for t, _, _ in row["window"]["arrivals"])
        report.update(configured_baseline="5m", prices=rates_for(meter), clock=meter["clock"],
                      scenarios=[], current_scenario_cost=None, cold_cost=None,
                      evidence_level="structural" if missing else "simulated")
        report["totals"]["missing_timing"] = missing
        report["gaps"] = ["只按显式前缀的虚拟长度费率对照，不计实际账单。", meter["clock"]]
        if missing:
            report["gaps"].append("缺少业务时间，无法比较缓存有效期。")
    report["measurable_content"] = sorted(k for k in CONTENT if any(
            r["groups"].get(k, {}).get("changed") for r in rows))
    report["paired_test"] = meta["paired_test"]
    return report
