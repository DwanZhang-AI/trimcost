"""Analyze a single raw batch without scheduling agents, calling a model, or building a release."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import chain
import json
from pathlib import Path

from .actions import ACTION_CATALOG, common_capabilities
from .batch_replay import PAGE, SCENARIOS, TTLS, Replay
from .cost import event_monetary_cost
from .importer import prepare_batch, prepare_metadata
from .prefix import POLICIES
from .util import atomic_json, atomic_write_bytes, percentile, read_json, write_jsonl


def _check_scope(meta, records, rows, config):
    """Use one price card and capability profile only when they cover every request."""
    for field in ("pricing", "deployment"):
        if not meta[field]:
            continue
        scopes = [m.get("scope", {}) for m in records or [] if field in m]
        if {"batch": True} in scopes:
            continue
        requests = {s["request_ref"] for s in scopes if s.get("request_ref")}
        deployments = {s["deployment_ref"] for s in scopes if s.get("deployment_ref") and not s.get("request_ref")}
        if rows is None:
            covered = config.get("target_ref") in deployments
        else:
            covered = all(r["request_id"] in requests or
                          (r.get("deployment_ref") or r.get("deployment_id") or config.get("target_ref")) in deployments
                          for r in rows)
        if not covered:
            meta[field] = None if field == "pricing" else {}
            meta["gaps"].append(f"{field} 只覆盖部分请求，未套用于整批。")


def _prices(meta, gaps):
    if meta.get("objective") == "raw_tokens":
        from .objectives import raw_prices
        return raw_prices()
    pricing = meta["pricing"] or {}
    rates = pricing.get("rates") or {}
    unit = {"per_1M_tokens": 1_000_000, "per_1k_tokens": 1000}.get(pricing.get("unit"))
    writes = {k: rates.get("cache_write_by_ttl", {}).get(k, rates.get("cache_write")) for k in TTLS}
    if (unit and {"input", "output", "cached_read"} <= rates.keys() and None not in writes.values()
            and not rates.get("cache_storage") and pricing.get("currency")):
        return dict(basis="configured_scenario", currency=pricing["currency"], divisor=unit,
                    ordinary=rates["input"], output=rates["output"], read=rates["cached_read"], write=writes)
    if pricing:
        gaps.append("价格不完整、单位无法识别或另收存储费，本次仅用假设权重。")
    return dict(basis="proxy", currency=None, divisor=1, ordinary=1, output=4, read=.2, write={"5m": 1.25, "1h": 2})


def _baseline(actions):
    if not actions:
        return None
    if not isinstance(actions, list) or not all(isinstance(a, dict) and isinstance(a.get("params", {}), dict)
                                                for a in actions):
        raise ValueError("Invalid baseline_actions")
    ids = [a.get("action_id") for a in actions]
    if any(a.keys() - {"action_id", "params"} for a in actions):
        return None
    params = actions[0].get("params", {})
    if ids == ["00"] and not params:
        return "cold"
    if ids not in (["03"], ["03", "10"]) or params.keys() - {"policy", "page_size", "ttl_seconds", "allow_write"}:
        return None
    if params.get("page_size", PAGE) != PAGE or params.get("allow_write", True) is not True:
        return None
    ttl = next((k for k, v in TTLS.items() if v == params.get("ttl_seconds")), None)
    if len(ids) == 2:
        selection = actions[1].get("params", {})
        ttl = selection.get("ttl", "5m")
        if selection.keys() - {"ttl"} or ttl not in TTLS or params.get("ttl_seconds", TTLS[ttl]) != TTLS[ttl]:
            return None
    name = f"{params.get('policy', POLICIES[0])}/{ttl}"
    return name if name in SCENARIOS else None


def _cost(counts, stats, ttl, prices):
    # Only quantities reconstructed from this trace enter the shared Cost Law.
    event = dict(uncached_input_tokens=stats["ordinary"], cached_read_tokens=stats["read"],
                 cache_write_by_ttl={ttl: stats["write"]}, output_tokens=counts["output"])
    value, _, _ = event_monetary_cost(event, price_card(prices))
    return round(value, 9)


def price_card(prices):
    return dict(unit={1: "per_token", 1000: "per_1k_tokens", 1_000_000: "per_1M_tokens"}[prices["divisor"]],
                rates=dict(input=prices["ordinary"], cached_read=prices["read"],
                           cache_write_by_ttl=prices["write"], output=prices["output"]))



def _compare(replay, timed, prices, baseline):
    totals, comparisons = Counter(), defaultdict(Counter)
    for task in replay.tasks.values():
        counts = task["counts"]
        totals.update(counts)
        cold = dict(read=0, write=0, ordinary=counts["input"], hit_calls=0)
        task["cold_cost"] = _cost(counts, cold, "5m", prices)
        if not timed:
            task["scenarios"] = {}
            continue
        for name, stats in task["scenarios"].items():
            if stats["read"] + stats["write"] + stats["ordinary"] != counts["input"]:
                raise RuntimeError("Cache accounting does not conserve input tokens")
            stats["cost"] = _cost(counts, stats, SCENARIOS[name][1], prices)
        current = (task["cold_cost"] if baseline == "cold" else
                   task["scenarios"][baseline]["cost"] if baseline else None)
        for name, stats in task["scenarios"].items():
            comparison = comparisons[name]
            comparison.update({k: stats[k] for k in ("read", "write", "ordinary", "hit_calls")})
            comparison["cheaper_than_cold"] += int(stats["cost"] < task["cold_cost"])
            comparison["costlier_than_cold"] += int(stats["cost"] > task["cold_cost"])
            if current is not None:
                comparison["costlier_than_current"] += int(stats["cost"] > current)
            if stats["read"]:
                replay.matches["03"].add(task["task_id"])
        if any(task["scenarios"][f"{p}/1h"]["read"] > task["scenarios"][f"{p}/5m"]["read"] for p in POLICIES):
            replay.matches["10"].add(task["task_id"])
    cold = _cost(totals, dict(read=0, write=0, ordinary=totals["input"]), "5m", prices)
    for name, stats in comparisons.items():
        stats["cost"] = _cost(totals, stats, SCENARIOS[name][1], prices)
    current = cold if baseline == "cold" else comparisons[baseline]["cost"] if timed and baseline else None
    scenarios = []
    for name, stats in comparisons.items():
        delta = round(cold - stats["cost"], 9)
        scenarios.append(dict(name=name, **stats, delta_vs_cold=delta,
                              ratio_vs_cold=delta / cold if cold else None,
                              delta_vs_current=round(current - stats["cost"], 9) if current is not None else None))
    return totals, cold, current, sorted(scenarios, key=lambda item: item["cost"])


def analyze_batch(raw_traces, *, meta_records=None, business_config=None):
    """Return a serializable batch summary and a task ledger. Input is an iterable of JSON objects."""
    config = {} if business_config is None else business_config
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    it = iter(raw_traces)
    first = next(it, None)
    if not isinstance(first, dict):
        raise ValueError("Expected a non-empty batch of JSON objects")
    replay = Replay()
    rows = chain([first], it)
    if "blocks" in first:
        source = "wire_projection"
        meta = prepare_metadata(meta_records, config)
        _check_scope(meta, meta_records, None, config)
        dataset = replay.wire(rows)
        n_rows = len(replay.tasks)
        duplicates = 0
    else:
        source = "sdk_or_conversation"
        records = list(rows)
        if any(isinstance(row, dict) and "blocks" in row for row in records):
            raise ValueError("Cannot mix SDK and projected traces")
        normalized, manifest, meta, _ = prepare_batch(raw_traces=records, business_config=config,
                                                       meta_records=meta_records)
        _check_scope(meta, meta_records, normalized, config)
        dataset = manifest["dataset_ref"]
        n_rows = len(records)
        duplicates = n_rows - len(normalized)
        replay.sdk(normalized, manifest, meta)
    return summarize(replay, meta, config, dataset, source, n_rows, duplicates)


def summarize(replay, meta, config, dataset, source, n_rows, duplicates):
    from .objectives import mode
    if config.get("budget"):
        meta = dict(meta, objective=mode(config["budget"]))
    gaps = [g for g in meta["gaps"] if not g.startswith(("deployment.capabilities absent", "pricing rates absent"))]
    if not meta["deployment"]:
        gaps.append("缺少覆盖全批的平台能力声明，缓存策略的可执行性待确认。")
    if not meta["pricing"] and meta.get("objective") != "raw_tokens":
        gaps.append("缺少覆盖全批的统一价格，采用假设权重。")
    if meta["conflicts"]:
        gaps.append("元数据存在冲突，请核对部署与价格适用范围。")
    prices = _prices(meta, gaps)
    baseline = _baseline(config.get("baseline_actions"))
    if not baseline:
        gaps.append("缺少可复现的当前策略，相对当前策略的增量收益未知。")
    timed = not any(t["counts"]["missing_timing"] for t in replay.tasks.values())
    if not timed:
        gaps.append("部分调用缺少起止时间，不估算整批缓存有效期收益。")
    totals, cold, current, scenarios = _compare(replay, timed, prices, baseline)
    if totals["missing_output"]:
        gaps.append("部分输出缺失，计量仅覆盖可见输出，成本比例可能偏高。")
    if totals["opaque_inputs"]:
        gaps.append("不透明输入按标识隔离，其实际计费大小未知。")
    if source == "wire_projection":
        gaps.append("分块轨迹仅检查前缀、过期时间、展示副本和长工具结果。其他方向未评估。")
    if totals["missing_model"]:
        gaps.append("部分调用缺少模型标识，回放假设同一隔离域内的模型不变。")
    caps = common_capabilities(meta)
    opportunities = []
    for aid, tasks in sorted(replay.matches.items()):
        if not tasks:
            continue
        spec = ACTION_CATALOG[aid]
        required = list(spec["required_capabilities"])
        if aid == "10":
            required.append("prefix_cache_control")
        states = [caps.get(key, "unknown") for key in required]
        status = ("not_required" if not required else "unsupported" if "unsupported" in states else
                  "supported" if all(v == "supported" for v in states) else "unknown")
        opportunities.append(dict(action_id=aid, name=spec["zh_name"], matched_tasks=len(tasks),
                                  examples=sorted(tasks)[:5], capability=status, next_check=replay.checks[aid],
                                  counterexamples=replay.counterexamples[aid] if source != "wire_projection" else None,
                                  requires_paired_run=True))
    tasks = list(replay.tasks.values())
    slices = defaultdict(Counter)
    for task in tasks:
        task["actions"] = sorted(a for a, ids in replay.matches.items() if task["task_id"] in ids)
        slices[task["slice"]].update(task["counts"])
        slices[task["slice"]]["tasks"] += 1
    report = dict(schema_version=1, source=source, dataset_ref=dataset, raw_records=n_rows,
                  duplicates_removed=duplicates, task_count=len(tasks), totals=totals, slices=dict(slices),
                  p95_task_input=percentile([t["counts"]["input"] for t in tasks], 95),
                  top_input_tasks=[t["task_id"] for t in sorted(tasks, key=lambda x: -x["counts"]["input"])[:5]],
                  tokenizer="o200k_base", page_size=PAGE, prices=prices, cold_cost=cold,
                  configured_baseline=baseline, current_scenario_cost=current, scenarios=scenarios,
                  opportunities=opportunities, gaps=gaps, evidence_level="simulated" if timed else "structural",
                  measured_saving=None, quality_delta=None, cost_per_successful_task=None, deployable=False)
    return report, tasks


def _markdown(r):
    t = r["totals"]
    lines = ["# 单批轨迹分析", "", f'批次 {r["dataset_ref"]}，分词器 {r["tokenizer"]}，每页 {r["page_size"]} 个 token。', "", f'{r["task_count"]:,} 个任务，{t["calls"]:,} 次逻辑调用，'
             f'{t["input"]:,} 个输入 token，{t["output"]:,} 个可见输出 token。',
             f'移除 {r["duplicates_removed"]} 条重复记录，{t.get("missing_timing", 0)} 次缺少完整时间，'
             f'{t["missing_output"]} 次缺少输出，{t.get("opaque_inputs", 0)} 次含不透明输入。',
             f'其中静态前缀占输入 {t["static"] / t["input"]:.2%}，单任务输入的第 95 百分位为 {r["p95_task_input"]:,.0f} 个 token。']
    if t.get("tool_result_tokens"):
        lines.append(f'可识别的工具结果占输入 {t["tool_result_tokens"] / t["input"]:.2%}，含重复发送的历史内容。')
    lines.extend(["", "## 可验证的优化方向", "", "| Action | 有线索的任务数 | 平台能力 | 下一步检查 |", "|---|---:|---|---|"])
    labels = {"not_required": "无需上游支持", "supported": "已声明支持", "unsupported": "不支持", "unknown": "待确认"}
    for item in r["opportunities"]:
        lines.append(f'| {item["action_id"]} {item["name"]} | {item["matched_tasks"]} | {labels[item["capability"]]} | {item["next_check"]} |')
    if not r["opportunities"]:
        lines.append("| 本批未检出 | 0 | — | — |")
    prices = r["prices"]
    lines += ["", "## 前缀缓存回放", "",
              f'每 {prices["divisor"]:,} token 按普通输入、读取、5 分钟写入、1 小时写入、可见输出依次计 '
              f'{prices["ordinary"]}、{prices["read"]}、{prices["write"]["5m"]}、{prices["write"]["1h"]}、'
              f'{prices["output"]}，单位为 {prices["currency"] or "假设成本单位"}。按任务汇总，整批比较同一策略。',
              f'全冷成本为 {r["cold_cost"]:,.4f}。当前策略为 {r["configured_baseline"] or "未知"}。'
              "正差额表示节省，负差额表示更贵。", ""]
    if not r["scenarios"]:
        lines.append("调用起止时间不全，跳过整批 TTL 比较。")
    else:
        lines.extend(["| 策略和空闲过期时间 | 估算成本 | 相对全冷节省 | 比全冷贵的任务数 | 相对当前策略差额 |",
                      "|---|---:|---:|---:|---:|"])
        for s in r["scenarios"]:
            delta = "未知" if s["delta_vs_current"] is None else f'{s["delta_vs_current"]:,.4f}'
            ratio = "未知" if s["ratio_vs_cold"] is None else f'{s["ratio_vs_cold"]:.2%}'
            lines.append(f'| {s["name"]} | {s["cost"]:,.4f} | {ratio} | {s["costlier_than_cold"]} | {delta} |')
        best = r["scenarios"][0]
        if best["delta_vs_cold"] > 0:
            lines += ["", f'本批最低估算成本来自 {best["name"]}，其中读取 {best["read"]:,}，'
                      f'写入 {best["write"]:,}，普通输入 {best["ordinary"]:,} 个 token。']
        else:
            lines += ["", "本批缓存场景均未优于全冷基线。"]
    lines += ["", "## 证据边界", "", "仅基于 raw 轨迹重建。实际命中、账单节省、任务成功率与质量变化均未知。"
              "未运行模型，未生成发布包。需按同一批任务做基线与候选配对实测。", ""]
    lines.extend("- " + gap for gap in r["gaps"])
    return "\n".join(lines) + "\n"


def _rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError:
                    raise ValueError(f"Invalid JSON at line {i}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        if any((args.out / name).exists() for name in ("report.json", "tasks.jsonl", "report.md")):
            raise ValueError("Output already exists. Choose a new batch directory.")
        report, tasks = analyze_batch(_rows(args.traces), meta_records=read_json(args.meta) if args.meta else None,
                                      business_config=read_json(args.config) if args.config else None)
        write_jsonl(args.out / "tasks.jsonl", tasks)
        atomic_write_bytes(args.out / "report.md", _markdown(report).encode())
        atomic_json(args.out / "report.json", report)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: report[k] for k in ("dataset_ref", "task_count", "totals", "deployable")}))


if __name__ == "__main__":
    main()
