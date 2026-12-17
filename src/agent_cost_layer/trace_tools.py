"""All 7 Read-Only Trace Analysis Tools (Tool Library V) + P01–P25 Pattern Detectors.

Canonical 7 Tools (plus backward-compatible aliases):
1. `read_trace` (`read_task_and_reconstruct_requests`): raw -> logical requests R1..Rk + tool_links + request_source
2. `find_reuse` (`segment_count_and_find_duplicates`): segment-wise o200k_base compact-JSON counts, LCP, first diff, non-prefix blocks
3. `profile_context` (`analyze_context_and_media`): segment lengths, residency turns, references, display-copy/projection clues, media, counterexamples
4. `trace_execution` (`reconstruct_execution_path`): steps, tool edges, order/dependency edges, fixed first step (19), repeated reads (18), serial multi-reads (20)
5. `trace_timeline` (`reconstruct_timing_and_attempts`): causal order, overlaps, retries, cancellations, polling loops (21), TTL gaps (10)
6. `summarize_cost_signals` (`summarize_workload_and_costs`): logical input/output token totals, visible tool calls, conditional cost estimate when pricing provided
7. `match_actions` (`match_actions_and_build_opportunities`): maps raw evidence + capability inventory -> actionable opportunities across 00–29 & P01–P25.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

from .actions import ACTION_CATALOG, encode_tokens, request_tokens, cache_domain, common_capabilities
from .permissions import ScopedWorkspace

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def default_tokenize(text: str) -> list[Any]:
    """Encode using exact o200k_base when available (falling back cleanly to regex tokens)."""
    return encode_tokens(text)


def segment_encode(obj: Any, tokenizer: Callable[[str], list[Any]] = default_tokenize) -> list[Any]:
    """Exact segment encoding rule from 03_trace_tools: compact UTF-8 JSON (sort_keys=True) -> o200k_base."""
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return tokenizer(s)


def count_tokens(text: str, tokenizer: Callable[[str], list[Any]] = default_tokenize) -> int:
    return len(tokenizer(text))


def _is_conversation_only_record(rows_for_task: list[dict[str, Any]]) -> bool:
    """Detect conversation-level raw trace (no per-call SDK envelopes, >=1 assistant message in a single row)."""
    if len(rows_for_task) != 1:
        return False
    row = rows_for_task[0]
    if (row.get("request_source") == "sdk_envelope" or row.get("response_text") is not None
            or row.get("assistant_output") is not None or "input" in row):
        return False
    msgs = row.get("messages") or []
    return any(m.get("role") == "assistant" for m in msgs) and (
        row.get("request_source") == "logical_reconstruction"
        or "endpoint" not in row
        or (len(msgs) >= 3 and msgs[-1].get("role") == "assistant")
    )


def reconstruct_logical_requests_for_task(
    rows_for_task: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Build logical model inputs `R1..Rk` from either SDK envelopes or a single conversation trace.

    For conversation-only raw records (e.g. `t_eee70aa21c5e072022b9`), slices before each assistant message:
      R1 = [tools, m0, m1] -> output m2
      R2 = [tools, m0, m1, m2, m3] -> output m4
    """
    if _is_conversation_only_record(rows_for_task):
        row = rows_for_task[0]
        msgs = row.get("messages") or []
        tools = row.get("tools") or []
        logical: list[dict[str, Any]] = []
        r_idx = 0
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant":
                r_idx += 1
                logical.append(
                    {
                        **row,
                        "logical_id": f"R{r_idx}",
                        "task_id": row["task_id"],
                        "request_id": f"{row.get('request_id', row['task_id'])}#R{r_idx}",
                        "turn": r_idx - 1,
                        "tools": tools,
                        "system": row.get("system"),
                        "messages": msgs[:i],
                        "assistant_output": m,
                        "assistant_msg_index": i,
                        "timestamp": row.get("timestamp"),
                        "isolation_domain": row.get("isolation_domain"),
                        "model": row.get("model"),
                        "slice": row.get("slice", "default"),
                        "probes": row.get("probes") or [],
                        "deterministic_local_rule": row.get("deterministic_local_rule"),
                        "world_state": row.get("world_state"),
                    }
                )
        if logical:
            return logical, "logical_reconstruction"

    # SDK envelope mode: each row is already one captured model request
    out = []
    for idx, r in enumerate(rows_for_task):
        out.append(
            {
                **r,
                "logical_id": f"R{idx + 1}",
                "assistant_output": (
                    {"role": "assistant", "content": r["response_text"]}
                    if r.get("response_text") is not None
                    else r.get("assistant_output")
                ),
            }
        )
    return out, "sdk_envelope"


_request_segment_tokens = request_tokens


def message_view(row):
    """Inspect tool events without changing the input used for token counting."""
    view = []
    for message in row.get("messages") or []:
        view.append(message)
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_use":
                view.append({"role": "assistant", "tool_calls": [{
                    "id": part.get("id"), "name": part.get("name"), "arguments": part.get("input")}]})
            elif part.get("type") == "tool_result":
                view.append({"role": "tool", "tool_call_id": part.get("tool_use_id"), "content": part.get("content")})
    items = row.get("input")
    for event in items if isinstance(items, list) else []:
        if not isinstance(event, dict):
            continue
        if event.get("type") == "function_call":
            view.append({"role":"assistant", "tool_calls":[dict(event, id=event.get("call_id"))]})
        elif event.get("type") == "function_call_output":
            view.append({"role":"tool", "tool_call_id":event.get("call_id"), "content":event.get("output")})
        else:
            view.append(event)
    return view


def logical_requests(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["task_id"]].append(dict(row, _ordinal=i))
    reqs = [req for group in groups.values() for req in reconstruct_logical_requests_for_task(group)[0]]
    reqs.sort(key=lambda row: row["_ordinal"])
    if all(r.get("timestamp") is not None for r in reqs):
        reqs.sort(key=lambda row: float(row["timestamp"]))
    return reqs


def completion(row):
    start = float(row.get("timestamp") or 0)
    if row.get("end_timestamp") is not None:
        return float(row["end_timestamp"])
    return start + float(row.get("duration_ms") or row.get("latency_ms") or 0) / 1000


class ReadOnlyTraceTools:
    """Complete 7-tool read-only evidence extraction toolkit for Trace Analyst & Trace Reviewer."""

    def __init__(
        self,
        scoped_ws: ScopedWorkspace | None = None,
        *,
        raw_rows: list[dict[str, Any]] | None = None,
        dataset_ref: str | None = None,
        meta: dict[str, Any] | None = None,
        allowed_task_ids: set[str] | None = None,
        tokenizer: Callable[[str], list[Any]] = default_tokenize,
    ):
        self.ws = scoped_ws
        self.allowed_task_ids = allowed_task_ids
        self.tokenizer = tokenizer
        if scoped_ws is not None:
            self._manifest = scoped_ws.read_json("/input/dataset_manifest.json")
            self._meta = scoped_ws.read_json("/input/meta.json")
            raw_text = scoped_ws.read_bytes("/input/raw_traces.jsonl").decode("utf-8")
            all_rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            all_rows = list(raw_rows or [])
            self._manifest = {
                "dataset_ref": dataset_ref or "inline_raw@1",
                "task_count": len({r["task_id"] for r in all_rows}),
                "gaps": [],
            }
            self._meta = dict(meta or {})

        if allowed_task_ids is not None:
            all_rows = [r for r in all_rows if r.get("task_id") in allowed_task_ids]
        self._rows = [dict(r, _ordinal=i) for i, r in enumerate(all_rows)]
        self._logical_index = {}

    def _filter_rows(
        self, task_ids: Iterable[str] | None = None, turns: Iterable[int] | None = None
    ) -> list[dict[str, Any]]:
        rows = self._rows
        if task_ids is not None:
            tid_set = set(task_ids)
            if self.allowed_task_ids is not None and not tid_set <= self.allowed_task_ids:
                raise PermissionError(
                    f"Unauthorized task_ids requested: {sorted(tid_set - self.allowed_task_ids)}"
                )
            rows = [r for r in rows if r.get("task_id") in tid_set]
        if turns is not None:
            tset = set(turns)
            rows = [r for r in rows if r.get("turn") in tset]
        return rows

    def _logical_by_task(
        self, task_ids: Iterable[str] | None = None, turns: Iterable[int] | None = None
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
        key = (None if task_ids is None else tuple(task_ids), None if turns is None else tuple(turns))
        if key in self._logical_index:
            return self._logical_index[key]
        rows = self._filter_rows(*key)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r["task_id"]].append(r)
        logical_map: dict[str, list[dict[str, Any]]] = {}
        sources: dict[str, str] = {}
        for tid, group in grouped.items():
            reqs, src = reconstruct_logical_requests_for_task(group)
            logical_map[tid] = reqs
            sources[tid] = src
        self._logical_index[key] = logical_map, sources
        return logical_map, sources

    # ------------------------------------------------------------------
    # Tool 1: read_trace (alias: read_task_and_reconstruct_requests)
    # ------------------------------------------------------------------
    def read_trace(
        self, *, task_ids: list[str] | None = None, turns: list[int] | None = None
    ) -> dict[str, Any]:
        rows = self._filter_rows(task_ids, turns)
        logical_map, sources = self._logical_by_task(task_ids, turns)

        logical_requests: list[dict[str, Any]] = []
        tool_links: list[dict[str, Any]] = []
        missing_fields: Counter[str] = Counter()
        seen_calls: dict[tuple[str, str], dict[str, Any]] = {}

        for tid, reqs in logical_map.items():
            raw_task_rows = [r for r in rows if r["task_id"] == tid]
            # Extract authoritative message stream & link tool_calls <-> tool responses by call_id
            full_msgs = message_view(raw_task_rows[-1])
            for idx, m in enumerate(full_msgs):
                for tc in m.get("tool_calls") or []:
                    tc_id = tc.get("id") or f"anon_{tid}_{idx}"
                    fn = tc.get("function") or tc
                    if (tid, tc_id) not in seen_calls:
                        seen_calls[tid, tc_id] = {
                            "task_id": tid,
                            "call_id": tc_id,
                            "name": fn.get("name"),
                            "arguments": fn.get("arguments"),
                            "call_msg_index": idx,
                            "result_msg_index": None,
                            "paired": False,
                        }
                if m.get("role") == "tool" and m.get("tool_call_id"):
                    tc_id = m["tool_call_id"]
                    if (tid, tc_id) in seen_calls:
                        seen_calls[tid, tc_id]["result_msg_index"] = idx
                        seen_calls[tid, tc_id]["paired"] = True

            for req in reqs:
                for fld in ("timestamp", "isolation_domain", "model"):
                    if req.get(fld) is None:
                        missing_fields[fld] += 1
                logical_requests.append(
                    {
                        "task_id": tid,
                        "logical_id": req["logical_id"],
                        "request_id": req["request_id"],
                        "turn": req.get("turn"),
                        "request_source": sources[tid],
                        "protocol": req.get("protocol"),
                        "endpoint": req.get("endpoint"),
                        "model": req.get("model"),
                        "message_count": len(message_view(req)),
                        "tool_def_count": len(req.get("tools", [])),
                        "source_ref": f"{self._manifest['dataset_ref']}#{req['request_id']}",
                    }
                )

        tool_links = list(seen_calls.values())
        req_sources = sorted(set(sources.values()))
        return {
            "dataset_ref": self._manifest["dataset_ref"],
            "examined_tasks": len(logical_map),
            "request_source": req_sources[0] if len(req_sources) == 1 else "mixed",
            "logical_requests": logical_requests,
            "requests": logical_requests,  # backward-compatible alias
            "tool_links": tool_links,
            "missing_fields": dict(missing_fields),
        }

    read_task_and_reconstruct_requests = read_trace

    # ------------------------------------------------------------------
    # Tool 2: find_reuse (alias: segment_count_and_find_duplicates)
    # ------------------------------------------------------------------
    def find_reuse(self, *, task_ids: list[str] | None = None) -> dict[str, Any]:
        logical_map, _ = self._logical_by_task(task_ids)
        by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tid, reqs in logical_map.items():
            for r in reqs:
                dom = cache_domain(r)
                by_domain[dom].append(r)

        prefix_matches: list[dict[str, Any]] = []
        segment_counts: list[dict[str, Any]] = []
        non_prefix_blocks: Counter[str] = Counter()
        volatile_prefix_breaks: list[dict[str, Any]] = []
        total_input_tokens = 0
        total_reusable_prefix_tokens = 0
        matched_tasks: set[str] = set()

        for dom, group in by_domain.items():
            prev_tokens: list[Any] | None = None
            prev_req: dict[str, Any] | None = None
            import heapq
            pending = []
            group.sort(key=lambda r: r["_ordinal"])
            timed = all(r.get("timestamp") is not None for r in group)
            if timed:
                group.sort(key=lambda r: float(r["timestamp"]))
            for pos, req in enumerate(group):
                now = float(req["timestamp"]) if timed else pos
                while pending and pending[0][0] <= now:
                    _, _, prev_tokens, prev_req = heapq.heappop(pending)
                toks, seg_meta = _request_segment_tokens(req, self.tokenizer)
                total_input_tokens += len(toks)
                segment_counts.append(
                    {
                        "task_id": req["task_id"],
                        "logical_id": req["logical_id"],
                        "request_id": req["request_id"],
                        "total_tokens": len(toks),
                        "segments": seg_meta,
                    }
                )
                for m in req.get("messages", []):
                    body = json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    if len(body) >= 64:
                        non_prefix_blocks[body[:256]] += 1
                    if m.get("role") == "system" and re.search(
                        r"(?:Current time|Timestamp|Request ID):", str(m.get("content", "")), re.IGNORECASE
                    ):
                        volatile_prefix_breaks.append(
                            {"task_id": req["task_id"], "request_id": req["request_id"], "pattern": "P01"}
                        )

                if prev_tokens is not None and prev_req is not None:
                    lcp = 0
                    limit = min(len(prev_tokens), len(toks))
                    while lcp < limit and prev_tokens[lcp] == toks[lcp]:
                        lcp += 1
                    if lcp >= 32:
                        total_reusable_prefix_tokens += lcp
                        matched_tasks.add(req["task_id"])
                        interval = None
                        if req.get("timestamp") is not None and prev_req.get("timestamp") is not None:
                            interval = float(req["timestamp"]) - float(prev_req["timestamp"])
                        prefix_matches.append(
                            {
                                "task_id": req["task_id"],
                                "isolation_domain": req.get("isolation_domain") or req["task_id"],
                                "prev_request_id": prev_req["request_id"],
                                "request_id": req["request_id"],
                                "lcp_tokens": lcp,
                                "total_tokens": len(toks),
                                "first_divergence_token_idx": lcp,
                                "interval_seconds": interval,
                                "exact_match": True,
                            }
                        )
                heapq.heappush(pending, (completion(req) if timed else pos, pos, toks, req))

        repeated_blocks = [
            {"preview": k[:80], "occurrences": c}
            for k, c in non_prefix_blocks.items()
            if c >= 2
        ]
        return {
            "total_input_tokens": total_input_tokens,
            "reusable_prefix_tokens": total_reusable_prefix_tokens,
            "reusable_ratio": round(total_reusable_prefix_tokens / total_input_tokens, 4)
            if total_input_tokens
            else 0.0,
            "matched_tasks": sorted(matched_tasks),
            "examined_tasks": len(logical_map),
            "segment_counts": segment_counts,
            "prefix_matches": prefix_matches,
            "volatile_prefix_breaks": volatile_prefix_breaks,
            "non_prefix_duplicate_blocks": repeated_blocks[:20],
            "note": "Exact token prefix reuse upper bound (o200k_base compact-JSON segments); physical cache hit, domain & TTL remain unknown without upstream verification.",
        }

    segment_count_and_find_duplicates = find_reuse

    # ------------------------------------------------------------------
    # Tool 3: profile_context (alias: analyze_context_and_media)
    # ------------------------------------------------------------------
    def profile_context(
        self, *, task_ids: list[str] | None = None, long_tool_threshold: int = 128
    ) -> dict[str, Any]:
        logical_map, _ = self._logical_by_task(task_ids)
        long_tool_results: list[dict[str, Any]] = []
        display_copy_clues: list[dict[str, Any]] = []
        counterexamples: list[dict[str, Any]] = []
        matched_tasks: set[str] = set()
        tool_def_overhead_tasks: set[str] = set()
        unused_tools_by_task: dict[str, list[str]] = {}
        unreadable_media_count = 0

        for tid, reqs in logical_map.items():
            declared_tool_names: set[str] = set()
            called_tool_names: set[str] = set()
            for req in reqs:
                tools = req.get("tools") or []
                for t in tools:
                    fn = t.get("function") or t
                    if fn.get("name"):
                        declared_tool_names.add(str(fn["name"]))
                if tools and len(segment_encode(tools, self.tokenizer)) >= 120:
                    tool_def_overhead_tasks.add(tid)

                msgs = message_view(req)
                for m in msgs:
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function") or tc
                        if fn.get("name"):
                            called_tool_names.add(str(fn["name"]))

                tool_indices = [i for i, m in enumerate(msgs) if m.get("role") == "tool"]
                later_text = (
                    "\n".join(str(m.get("content", "")) for m in msgs[tool_indices[-1] + 1 :])
                    if tool_indices
                    else ""
                )

                for pos_in_tools, msg_idx in enumerate(tool_indices):
                    m = msgs[msg_idx]
                    content = m.get("content", "")
                    if isinstance(content, list):
                        for blk in content:
                            if isinstance(blk, dict) and blk.get("type") in ("image_url", "image", "audio", "video"):
                                unreadable_media_count += 1
                    text = str(content)
                    tok_len = len(segment_encode(m, self.tokenizer))

                    # Check P04 display_copy / redundant projection clues in structured tool returns
                    try:
                        parsed_tool = json.loads(text)
                        if isinstance(parsed_tool, dict):
                            redundant_keys = [
                                k for k in ("display_copy", "html_preview", "rendered_markdown", "raw_html")
                                if k in parsed_tool
                            ]
                            if redundant_keys:
                                display_copy_clues.append(
                                    {
                                        "task_id": tid,
                                        "request_id": req["request_id"],
                                        "msg_index": msg_idx,
                                        "redundant_keys": redundant_keys,
                                        "pattern": "P04",
                                    }
                                )
                            # Check structured bill/statement rows for action 13 projection clues
                            if isinstance(parsed_tool.get("rows"), list) and len(parsed_tool["rows"]) >= 2:
                                statuses = {r.get("status") for r in parsed_tool["rows"] if isinstance(r, dict)}
                                if "unpaid" in statuses and "paid" in statuses:
                                    display_copy_clues.append(
                                        {
                                            "task_id": tid,
                                            "request_id": req["request_id"],
                                            "msg_index": msg_idx,
                                            "redundant_keys": ["unpaid_rows_filter_candidate"],
                                            "pattern": "P04",
                                            "counterexample_to_check": "mixed currencies or status changes",
                                        }
                                    )
                    except (json.JSONDecodeError, TypeError):
                        pass

                    is_latest = pos_in_tools == len(tool_indices) - 1
                    if tok_len >= long_tool_threshold and not is_latest:
                        matched_tasks.add(tid)
                        referenced_later = False
                        for probe in req.get("probes") or []:
                            if str(probe) in text and str(probe) in later_text:
                                referenced_later = True
                                counterexamples.append(
                                    {
                                        "task_id": tid,
                                        "request_id": req["request_id"],
                                        "msg_index": msg_idx,
                                        "probe": probe,
                                        "reason": "Historical tool result contains verifiable probe referenced later",
                                    }
                                )
                        long_tool_results.append(
                            {
                                "task_id": tid,
                                "request_id": req["request_id"],
                                "msg_index": msg_idx,
                                "tokens": tok_len,
                                "residency_turns": len(msgs) - msg_idx,
                                "referenced_later": referenced_later,
                            }
                        )

            unused = sorted(declared_tool_names - called_tool_names)
            if unused and len(declared_tool_names) >= 4:
                unused_tools_by_task[tid] = unused

        return {
            "examined_tasks": len(logical_map),
            "long_tool_matched_tasks": sorted(matched_tasks),
            "long_tool_results": long_tool_results,
            "display_copy_clues": display_copy_clues,
            "tool_def_overhead_tasks": sorted(tool_def_overhead_tasks),
            "unused_tools_by_task": unused_tools_by_task,
            "counterexamples": counterexamples,
            "unreadable_media_attachments": unreadable_media_count,
            "note": "Absence of literal later reference does not prove safe deletion; end-to-end paired evaluation required.",
        }

    analyze_context_and_media = profile_context

    # ------------------------------------------------------------------
    # Tool 4: trace_execution (alias: reconstruct_execution_path)
    # ------------------------------------------------------------------
    def trace_execution(self, *, task_ids: list[str] | None = None) -> dict[str, Any]:
        rows = self._filter_rows(task_ids)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_task[r["task_id"]].append(r)

        first_step_counter: Counter[str] = Counter()
        first_step_tasks: dict[str, list[str]] = defaultdict(list)
        repeated_reads: list[dict[str, Any]] = []
        serial_chains: list[dict[str, Any]] = []
        local_aggregatable_tasks: set[str] = set()
        execution_edges: list[dict[str, Any]] = []

        for tid, group in by_task.items():
            # Deduplicate tool calls by unique call_id so historical replay isn't double-counted!
            seen_call_ids: set[str] = set()
            unique_tool_seq: list[tuple[str, str, str]] = []
            read_counts: Counter[tuple[str, str]] = Counter()
            consecutive_reads = 0
            max_consecutive_reads = 0

            for req in group:
                if req.get("deterministic_local_rule"):
                    local_aggregatable_tasks.add(tid)
                for m in message_view(req):
                    if m.get("role") == "user":
                        consecutive_reads = 0
                    for tc in m.get("tool_calls") or []:
                        tc_id = str(tc.get("id") or "")
                        fn = tc.get("function") or tc
                        name = str(fn.get("name") or "")
                        args = str(fn.get("arguments") or "")
                        if tc_id and tc_id in seen_call_ids:
                            continue
                        if tc_id:
                            seen_call_ids.add(tc_id)
                        unique_tool_seq.append((tc_id, name, args))
                        if name.startswith(("read_", "get_", "fetch_", "query_", "list_")):
                            read_counts[(name, args)] += 1
                            consecutive_reads += 1
                            max_consecutive_reads = max(max_consecutive_reads, consecutive_reads)
                            if name in ("read_current_statement", "read_live_bill"):
                                local_aggregatable_tasks.add(tid)
                        else:
                            consecutive_reads = 0

            if unique_tool_seq:
                first_tool = unique_tool_seq[0][1]
                first_step_counter[first_tool] += 1
                first_step_tasks[first_tool].append(tid)
                for i in range(len(unique_tool_seq) - 1):
                    execution_edges.append(
                        {"task_id": tid, "from": unique_tool_seq[i][1], "to": unique_tool_seq[i + 1][1], "kind": "order"}
                    )
            for (name, args), cnt in read_counts.items():
                if cnt >= 2:
                    repeated_reads.append({"task_id": tid, "tool": name, "args": args[:80], "count": cnt, "pattern": "P08"})
            if max_consecutive_reads >= 3:
                serial_chains.append({"task_id": tid, "consecutive_reads": max_consecutive_reads, "pattern": "P10"})

        dominant_first = None
        if first_step_counter:
            top_name, top_cnt = first_step_counter.most_common(1)[0]
            if top_cnt >= 1 and (len(by_task) == 1 or top_cnt >= max(2, int(0.5 * len(by_task)))):
                dominant_first = {
                    "tool": top_name,
                    "matched_tasks": sorted(set(first_step_tasks[top_name])),
                    "count": top_cnt,
                    "pattern": "P07",
                }

        return {
            "examined_tasks": len(by_task),
            "dominant_fixed_first_step": dominant_first,
            "repeated_reads": repeated_reads,
            "serial_chains": serial_chains,
            "local_aggregatable_tasks": sorted(local_aggregatable_tasks),
            "execution_edges": execution_edges[:50],
        }

    reconstruct_execution_path = trace_execution

    # ------------------------------------------------------------------
    # Tool 5: trace_timeline (alias: reconstruct_timing_and_attempts)
    # ------------------------------------------------------------------
    def trace_timeline(self, *, task_ids: list[str] | None = None) -> dict[str, Any]:
        rows = self._filter_rows(task_ids)
        timed = [r for r in rows if r.get("timestamp") is not None]
        missing_ts = len(rows) - len(timed)
        retries: list[dict[str, Any]] = []
        cancellations: list[dict[str, Any]] = []
        overlaps: list[dict[str, Any]] = []
        polling_loops: list[dict[str, Any]] = []

        sorted_timed = sorted(timed, key=lambda r: float(r["timestamp"]))
        for i, r in enumerate(sorted_timed):
            if int(r.get("attempt", 1)) > 1:
                retries.append({"task_id": r["task_id"], "request_id": r["request_id"], "attempt": r["attempt"]})
            if r.get("cancelled"):
                cancellations.append({"task_id": r["task_id"], "request_id": r["request_id"]})
            if i > 0:
                prev = sorted_timed[i - 1]
                prev_end = float(prev["timestamp"]) + float(prev.get("duration_ms", 0)) / 1000.0
                if float(r["timestamp"]) < prev_end and r["task_id"] != prev["task_id"]:
                    overlaps.append({"task_a": prev["task_id"], "task_b": r["task_id"], "at": r["timestamp"]})

        # Detect P11 repeated status polling calls
        for r in rows:
            poll_cnt = sum(
                1
                for m in message_view(r)
                for tc in m.get("tool_calls") or []
                if str((tc.get("function") or tc).get("name", "")).startswith(("poll_", "check_status", "get_job_status"))
            )
            if poll_cnt >= 2:
                polling_loops.append({"task_id": r["task_id"], "request_id": r["request_id"], "polls": poll_cnt, "pattern": "P11"})

        return {
            "total_requests": len(rows),
            "missing_timestamp_requests": missing_ts,
            "duration_known": missing_ts == 0 and all(r.get("duration_ms") is not None for r in rows),
            "retries": retries if any("attempt" in r for r in rows) else [],
            "retry_count_known": any("attempt" in r for r in rows),
            "cancellations": cancellations,
            "concurrent_overlaps": overlaps,
            "polling_loops": polling_loops,
            "note": "Concurrent identical prompts do not imply identical upstream attempts; absent attempt/timestamp fields are recorded as unknown, never zero.",
        }

    reconstruct_timing_and_attempts = trace_timeline

    # ------------------------------------------------------------------
    # Tool 6: summarize_cost_signals (alias: summarize_workload_and_costs)
    # ------------------------------------------------------------------
    def summarize_cost_signals(self, *, task_ids: list[str] | None = None) -> dict[str, Any]:
        logical_map, _ = self._logical_by_task(task_ids)
        by_slice: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "tasks": set(),
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "visible_tool_calls": 0,
                "per_request_inputs": [],
            }
        )
        for tid, reqs in logical_map.items():
            seen_tc_ids: set[str] = set()
            for r in reqs:
                sl = str(r.get("slice", "default"))
                in_toks, _ = _request_segment_tokens(r, self.tokenizer)
                out_obj = r.get("assistant_output")
                if out_obj is not None:
                    out_tok = len(segment_encode(out_obj, self.tokenizer))
                    for tc in out_obj.get("tool_calls") or []:
                        tc_id = tc.get("id") or f"{tid}:{r['logical_id']}"
                        if tc_id not in seen_tc_ids:
                            seen_tc_ids.add(tc_id)
                            by_slice[sl]["visible_tool_calls"] += 1
                else:
                    out_tok = count_tokens(str(r.get("response_text", "")), self.tokenizer)
                    for m in message_view(r):
                        for tc in m.get("tool_calls") or []:
                            tc_id = tc.get("id")
                            if tc_id and tc_id not in seen_tc_ids:
                                seen_tc_ids.add(tc_id)
                                by_slice[sl]["visible_tool_calls"] += 1

                by_slice[sl]["tasks"].add(tid)
                by_slice[sl]["requests"] += 1
                by_slice[sl]["input_tokens"] += len(in_toks)
                by_slice[sl]["output_tokens"] += out_tok
                by_slice[sl]["per_request_inputs"].append(len(in_toks))

        pricing = self._meta.get("pricing")
        slice_summary: dict[str, Any] = {}
        total_in = 0
        total_out = 0
        total_tc = 0
        for sl, agg in by_slice.items():
            total_in += agg["input_tokens"]
            total_out += agg["output_tokens"]
            total_tc += agg["visible_tool_calls"]
            entry: dict[str, Any] = {
                "task_count": len(agg["tasks"]),
                "request_count": agg["requests"],
                "input_tokens": agg["input_tokens"],
                "output_tokens": agg["output_tokens"],
                "visible_tool_calls": agg["visible_tool_calls"],
                "per_request_inputs": agg["per_request_inputs"],
            }
            unit_div = {"per_1M_tokens": 1_000_000, "per_1k_tokens": 1000, "per_token": 1}.get(
                (pricing or {}).get("unit"))
            if unit_div and {"input", "output"} <= ((pricing or {}).get("rates") or {}).keys():
                rates = pricing["rates"]
                entry["conditional_cost_estimate"] = round(
                    (
                        agg["input_tokens"] * float(rates["input"])
                        + agg["output_tokens"] * float(rates["output"])
                    )
                    / unit_div,
                    6,
                )
                entry["currency"] = pricing.get("currency")
            else:
                entry["conditional_cost_estimate"] = None
                entry["proxy_input_tokens"] = agg["input_tokens"]
            slice_summary[sl] = entry

        return {
            "dataset_ref": self._manifest["dataset_ref"],
            "examined_tasks": len(logical_map),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "visible_tool_calls": total_tc,
            "cost_per_successful_task": None,
            "pricing_present": pricing is not None,
            "slices": slice_summary,
            "unknowns": [] if pricing else ["pricing.rates missing; monetary cost and cost_per_successful_task are null"],
        }

    summarize_workload_and_costs = summarize_cost_signals

    # ------------------------------------------------------------------
    # Tool 7: match_actions (alias: match_actions_and_build_opportunities)
    # ------------------------------------------------------------------
    def match_actions(self, *, task_ids: list[str] | None = None) -> dict[str, Any]:
        dup = self.find_reuse(task_ids=task_ids)
        ctx = self.profile_context(task_ids=task_ids)
        path = self.trace_execution(task_ids=task_ids)
        timeline = self.trace_timeline(task_ids=task_ids)
        examined = dup["examined_tasks"]

        capabilities = common_capabilities(self._meta)

        def cap_status(action_id: str) -> str:
            req_caps = ACTION_CATALOG[action_id]["required_capabilities"]
            if not req_caps:
                return "supported"
            statuses = [capabilities.get(c, "unknown") for c in req_caps]
            if any(s == "unsupported" for s in statuses):
                return "unsupported"
            if all(s == "supported" for s in statuses):
                return "supported"
            return "unknown"

        opportunities: list[dict[str, Any]] = []

        # Action 19 (compile fixed first step / deterministic statement aggregation — P07)
        if path["dominant_fixed_first_step"] and (
            path["local_aggregatable_tasks"]
            or path["dominant_fixed_first_step"]["tool"] in ("read_current_statement", "read_live_bill")
        ):
            df = path["dominant_fixed_first_step"]
            matched = sorted(set(df["matched_tasks"]) | set(path["local_aggregatable_tasks"]))
            opportunities.append(
                {
                    "opportunity_id": "opp-19-compile-fixed-step",
                    "pattern_id": "P07",
                    "action_ids": ["19"],
                    "baseline": "00",
                    "observed_tasks": len(matched),
                    "examined_tasks": examined,
                    "capability_status": cap_status("19"),
                    "capability": f"client_tool_exec={capabilities.get('client_tool_exec', 'unknown')}",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#task:{t}" for t in matched[:10]],
                    "coverage": {"matched": len(matched), "examined": examined},
                    "matched_tasks": matched,
                    "counterexamples": [],
                    "counterexample_to_check": "混合币种、工具契约变化、同账单金额更新、要求原服务回执",
                    "finding": f"Fixed first read tool {df['tool']!r} observed in {len(matched)}/{examined} tasks; candidate for guarded compiled step (19).",
                    "next_step": "扩样核实覆盖率和反例；有能力时提交优化 Agent 做规则首步与直通对照",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 03 (exact prefix cache — P16)
        if dup["prefix_matches"]:
            ev_refs = [f"{self._manifest['dataset_ref']}#{m['request_id']}" for m in dup["prefix_matches"][:10]]
            opportunities.append(
                {
                    "opportunity_id": "opp-03-prefix-cache",
                    "pattern_id": "P16",
                    "action_ids": ["03"],
                    "baseline": "00",
                    "observed_tasks": len(dup["matched_tasks"]),
                    "examined_tasks": examined,
                    "capability_status": cap_status("03"),
                    "capability": f"prefix_cache_control={capabilities.get('prefix_cache_control', 'unknown')}",
                    "evidence_refs": ev_refs,
                    "coverage": {"matched": len(dup["matched_tasks"]), "examined": examined},
                    "matched_tasks": dup["matched_tasks"],
                    "counterexamples": [],
                    "counterexample_to_check": "跨租户/跨模型隔离域不可共享前缀，前缀中段改动否定词将失效",
                    "finding": (
                        f"Reconstructed requests share {dup['reusable_prefix_tokens']} exact prefix tokens "
                        f"({dup['reusable_ratio'] * 100:.1f}% of input); physical cache hit remains unknown."
                    ),
                    "next_step": "验证上游前缀缓存能力并在隔离冷启动下配对测试 00 与 03",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 09 (stable request layout — P01)
        if dup["volatile_prefix_breaks"]:
            v_tasks = sorted({v["task_id"] for v in dup["volatile_prefix_breaks"]})
            opportunities.append(
                {
                    "opportunity_id": "opp-09-stable-layout",
                    "pattern_id": "P01",
                    "action_ids": ["09"],
                    "baseline": "00",
                    "observed_tasks": len(v_tasks),
                    "examined_tasks": examined,
                    "capability_status": "supported",
                    "capability": "layer_request_layout=supported",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#{v['request_id']}" for v in dup["volatile_prefix_breaks"][:10]],
                    "coverage": {"matched": len(v_tasks), "examined": examined},
                    "matched_tasks": v_tasks,
                    "counterexamples": [],
                    "counterexample_to_check": "身份或政策优先级不可重排",
                    "finding": f"Volatile timestamp/request-id breaks stable prefix in {len(v_tasks)}/{examined} tasks.",
                    "next_step": "固定工具顺序并将易变字段后移至尾部，核对公共前缀增长",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 15 (historical tool output compaction — P05)
        if ctx["long_tool_results"]:
            ev_refs = [f"{self._manifest['dataset_ref']}#{x['request_id']}" for x in ctx["long_tool_results"][:10]]
            opportunities.append(
                {
                    "opportunity_id": "opp-15-history-compaction",
                    "pattern_id": "P05",
                    "action_ids": ["15"],
                    "baseline": "00",
                    "observed_tasks": len(ctx["long_tool_matched_tasks"]),
                    "examined_tasks": examined,
                    "capability_status": cap_status("15"),
                    "capability": "editable_messages=supported",
                    "evidence_refs": ev_refs,
                    "coverage": {"matched": len(ctx["long_tool_matched_tasks"]), "examined": examined},
                    "matched_tasks": ctx["long_tool_matched_tasks"],
                    "counterexamples": ctx["counterexamples"][:10],
                    "counterexample_to_check": "后续步骤引用的历史数值、审计价格或用户约束不可丢失",
                    "finding": (
                        f"Found {len(ctx['long_tool_results'])} historical long tool responses across "
                        f"{len(ctx['long_tool_matched_tasks'])}/{examined} tasks; "
                        f"{len(ctx['counterexamples'])} counterexample(s) contain later-referenced probes."
                    ),
                    "next_step": "检验裁剪探针保真率，在保持零探针损失或保留回读路径下与 03 联合测边际收益",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 13 (field projection / display_copy removal — P04)
        if ctx["display_copy_clues"]:
            d_tasks = sorted({c["task_id"] for c in ctx["display_copy_clues"]})
            opportunities.append(
                {
                    "opportunity_id": "opp-13-field-projection",
                    "pattern_id": "P04",
                    "action_ids": ["13"],
                    "baseline": "00",
                    "observed_tasks": len(d_tasks),
                    "examined_tasks": examined,
                    "capability_status": cap_status("13"),
                    "capability": "layer_field_projection=supported",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#{c['request_id']}" for c in ctx["display_copy_clues"][:10]],
                    "coverage": {"matched": len(d_tasks), "examined": examined},
                    "matched_tasks": d_tasks,
                    "counterexamples": [],
                    "counterexample_to_check": "唯一说明字段或混合币种/状态字段必须保留",
                    "finding": f"Structured tool returns contain redundant/projectable fields across {len(d_tasks)}/{examined} tasks.",
                    "next_step": "验证裁剪展示副本后业务字段与原文完全一致",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 12 (on-demand tool loading — P12)
        if ctx["unused_tools_by_task"]:
            u_tasks = sorted(ctx["unused_tools_by_task"].keys())
            opportunities.append(
                {
                    "opportunity_id": "opp-12-tool-on-demand",
                    "pattern_id": "P12",
                    "action_ids": ["12"],
                    "baseline": "00",
                    "observed_tasks": len(u_tasks),
                    "examined_tasks": examined,
                    "capability_status": cap_status("12"),
                    "capability": "tool_list_filter=supported",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#task:{t}" for t in u_tasks[:10]],
                    "coverage": {"matched": len(u_tasks), "examined": examined},
                    "matched_tasks": u_tasks,
                    "counterexamples": [],
                    "counterexample_to_check": "罕见但必须调用的长尾工具须可通过 tool_search 按需发现",
                    "finding": f"Large unused tool catalog sent repeatedly across {len(u_tasks)}/{examined} tasks.",
                    "next_step": "评估常驻高频工具 + tool_search 按需发现对长尾召回和输入 token 的净影响",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 18 (repeated identical read-only calls — P08)
        if path["repeated_reads"]:
            r_tasks = sorted({r["task_id"] for r in path["repeated_reads"]})
            opportunities.append(
                {
                    "opportunity_id": "opp-18-result-reuse",
                    "pattern_id": "P08",
                    "action_ids": ["18"],
                    "baseline": "00",
                    "observed_tasks": len(r_tasks),
                    "examined_tasks": examined,
                    "capability_status": cap_status("18"),
                    "capability": f"result_cache_versioning={capabilities.get('result_cache_versioning', 'unknown')}",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#task:{t}" for t in r_tasks[:10]],
                    "coverage": {"matched": len(r_tasks), "examined": examined},
                    "matched_tasks": r_tasks,
                    "counterexamples": [],
                    "counterexample_to_check": "订单已换版、状态更新或权限变更时不可复用旧结果",
                    "finding": f"Identical read-only tool calls repeated across {len(r_tasks)}/{examined} tasks.",
                    "next_step": "核实命中前可验证的状态版本与租户授权边界后再启用 18",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 20 (serial independent reads — P10)
        if path["serial_chains"]:
            s_tasks = sorted({s["task_id"] for s in path["serial_chains"]})
            opportunities.append(
                {
                    "opportunity_id": "opp-20-parallel-tool-batch",
                    "pattern_id": "P10",
                    "action_ids": ["20"],
                    "baseline": "00",
                    "observed_tasks": len(s_tasks),
                    "examined_tasks": examined,
                    "capability_status": cap_status("20"),
                    "capability": f"parallel_tool_host={capabilities.get('parallel_tool_host', 'unknown')}",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#task:{t}" for t in s_tasks[:10]],
                    "coverage": {"matched": len(s_tasks), "examined": examined},
                    "matched_tasks": s_tasks,
                    "counterexamples": [],
                    "counterexample_to_check": "下一步参数依赖上一步返回或涉及写冲突时必须保序",
                    "finding": f"Consecutive serial read-only calls detected in {len(s_tasks)}/{examined} tasks.",
                    "next_step": "校验读写依赖图及工具宿主批量/并发能力",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        # Action 21 (polling loop replacement — P11)
        if timeline["polling_loops"]:
            p_tasks = sorted({p["task_id"] for p in timeline["polling_loops"]})
            opportunities.append(
                {
                    "opportunity_id": "opp-21-event-wait",
                    "pattern_id": "P11",
                    "action_ids": ["21"],
                    "baseline": "00",
                    "observed_tasks": len(p_tasks),
                    "examined_tasks": examined,
                    "capability_status": cap_status("21"),
                    "capability": f"workflow_signal_control={capabilities.get('workflow_signal_control', 'unknown')}",
                    "evidence_refs": [f"{self._manifest['dataset_ref']}#{p['request_id']}" for p in timeline["polling_loops"][:10]],
                    "coverage": {"matched": len(p_tasks), "examined": examined},
                    "matched_tasks": p_tasks,
                    "counterexamples": [],
                    "counterexample_to_check": "必须续约或按步报告进度时保留心跳",
                    "finding": f"Repeated status polling loops detected in {len(p_tasks)}/{examined} tasks.",
                    "next_step": "验证 job_id 事件唤醒回调和幂等恢复点",
                    "measured_saving": None,
                    "evidence_source": "raw_observation",
                }
            )

        return {
            "dataset_ref": self._manifest["dataset_ref"],
            "examined_tasks": examined,
            "opportunities": opportunities,
            "gaps": list(self._manifest.get("gaps") or []),
        }

    match_actions_and_build_opportunities = match_actions
