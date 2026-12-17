"""Single-pass raw trace projection. No response generation or billing telemetry."""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict
import hashlib
import json
import math
from .prefix import shared_length

from .actions import apply_ordered_actions, _O200K_ENC, cache_domain, request_segments
from .prefix import POLICIES, PrefixLane
from .trace_tools import ReadOnlyTraceTools, completion, logical_requests
from .util import canonical_json, digest

PAGE = 128
TTLS = {"5m": 300, "1h": 3600}
SCENARIOS = {f"{policy}/{ttl}": (policy, ttl) for policy in POLICIES for ttl in TTLS}


def encode(text):
    if _O200K_ENC is None:
        raise RuntimeError("o200k_base unavailable. Install tiktoken and populate its encoding cache.")
    return array("I", _O200K_ENC.encode_ordinary(text)).tobytes()


def project(parts, index):
    """Intern parent-linked pages, including identities of opaque input blocks."""
    data = bytearray()
    marks = defaultdict(list)
    for block, opaque in parts:
        if opaque is not None:
            if not block or not isinstance(opaque, str):
                raise ValueError("Invalid opaque block identity")
            page, offset = divmod(len(data) // 4, PAGE)
            marks[page].append((offset, opaque))
        data.extend(block)
    if not data:
        raise ValueError("No model input in request")
    pages = []
    parent = 0
    size = PAGE * 4
    for i in range(len(data) // size):
        key = (parent, bytes(data[i * size:(i + 1) * size]), tuple(marks.get(i, ())))
        parent = index.setdefault(key, len(index) + 1)
        pages.append(parent)
    return pages, len(data) // 4, bool(marks)


class Replay:
    def __init__(self):
        self.tasks = {}
        self.matches = defaultdict(set)
        self.counterexamples = Counter()
        self.checks = {
            "03": "确认平台的前缀复用能力，在相同隔离域对照现有策略与候选策略",
            "10": "比较延长有效期新增的读取收益与更高的写入费用",
            "13": "裁剪展示副本后逐项核对原始业务字段",
            "15": "保留最近一次工具结果，验证旧结果压缩后的事实召回及缓存命中变化",
        }

    def task(self, tid, group="default"):
        if tid not in self.tasks:
            self.tasks[tid] = dict(task_id=tid, slice=group, counts=Counter(),
                                   scenarios={name: Counter() for name in SCENARIOS})
        task = self.tasks[tid]
        if task["slice"] != group:
            task["slice"] = "mixed"
        return task

    def observe(self, task, lanes, pages, n_in, n_out, static, start, end, *, shared_pages=None):
        counts = task["counts"]
        counts.update(warm_read=len(pages) * PAGE,
                      retained_read=(len(pages) if shared_pages is None else shared_pages) * PAGE)
        counts.update(calls=1, input=n_in, output=n_out or 0, static=static, missing_output=int(n_out is None))
        if start is None or end is None:
            counts["missing_timing"] += 1
            return
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in (start, end)) or end < start:
            raise ValueError("Invalid request start/completion")
        for name, (policy, ttl) in SCENARIOS.items():
            if name not in lanes:
                lanes[name] = PrefixLane(policy, TTLS[ttl])
            read, written, _ = lanes[name].request(pages, static // PAGE, len(pages), start, end)
            task["scenarios"][name].update(read=read * PAGE, write=written * PAGE,
                                            ordinary=n_in - (read + written) * PAGE, hit_calls=int(read > 0))

    def sdk(self, rows, manifest, meta, *, transforms=None):
        if not transforms:
            for row in rows:
                for aid in row.get("host_signals", []):
                    if aid not in ("12", "15", "18", "19", "20", "21", "23"):
                        raise ValueError("Unrecognized host signal")
                    self.matches[aid].add(row["task_id"])
                    self.checks.setdefault(aid, "核对宿主动作权限并做配对执行，不能按模型输入 token 估算收益。")
            toolkit = ReadOnlyTraceTools(raw_rows=rows, dataset_ref=manifest["dataset_ref"], meta=meta)
            for opportunity in toolkit.match_actions()["opportunities"]:
                for aid in opportunity["action_ids"]:
                    self.matches[aid].update(opportunity["matched_tasks"])
                    self.checks.setdefault(aid, opportunity["next_step"])
                    self.counterexamples[aid] += len(opportunity.get("counterexamples") or [])
        groups = defaultdict(list)
        for req in logical_requests(rows):
            groups[cache_domain(req)].append(req)
        for requests in groups.values():
            index, lanes = {}, {}
            requests.sort(key=lambda r: float(r.get("timestamp") or 0))
            for req in requests:
                task = self.task(req["task_id"], req.get("slice", "default"))
                original = None
                if transforms:
                    updated = apply_ordered_actions(req, transforms).request
                    changed = list(request_segments(req)) != list(request_segments(updated))
                    task["counts"]["changed_calls"] += int(changed)
                    task["counts"]["lost_probes"] += sum(
                        str(p) in canonical_json(list(request_segments(req))) and
                        str(p) not in canonical_json(list(request_segments(updated))) for p in req.get("probes") or [])
                    if changed:
                        original, _, _ = project(((encode(canonical_json(item)), None)
                                                  for _, item in request_segments(req)), index)
                    req = updated
                reconstructed = "assistant_msg_index" in req
                counts = task["counts"]
                counts.update(reconstructed=int(reconstructed), missing_model=int(not req.get("model")))
                parts, static, fixed = [], 0, True
                for name, item in request_segments(req):
                    block = encode(canonical_json(item))
                    parts.append((block, None))
                    fixed = fixed and (name in ("tools", "system", "instructions") or
                                       isinstance(item, dict) and item.get("role") in ("system", "developer"))
                    if fixed:
                        static += len(block) // 4
                pages, n_in, _ = project(parts, index)
                output = req.get("assistant_output")
                n_out = None if output is None else len(encode(canonical_json(output))) // 4
                start = req.get("timestamp")
                timed = not reconstructed and start is not None and any(
                    req.get(k) is not None for k in ("end_timestamp", "latency_ms", "duration_ms"))
                self.observe(task, lanes, pages, n_in, n_out, static, start, completion(req) if timed else None,
                             shared_pages=shared_length(original, pages) if original is not None else None)

    def wire(self, rows, *, token_cache=None, original_calls=None):
        fingerprint = hashlib.sha256()
        for i, row in enumerate(rows, 1):
            if not isinstance(row, dict) or not {"blocks", "trace_id", "calls"} <= row.keys():
                raise ValueError(f"Expected block trace at record {i}")
            tid, blocks, calls = row["trace_id"], row["blocks"], row["calls"]
            if not isinstance(tid, str) or not tid.strip() or tid in self.tasks:
                raise ValueError(f"Invalid or repeated trace_id at record {i}")
            if (not isinstance(blocks, list) or not all(isinstance(b, str) for b in blocks)
                    or not isinstance(calls, list) or not calls):
                raise ValueError(f"Invalid blocks or calls at record {i}")
            opaque = row.get("opaque", [None] * len(blocks))
            if not isinstance(opaque, list) or len(opaque) != len(blocks):
                raise ValueError(f"Invalid opaque array at record {i}")
            task = self.task(tid)
            if token_cache is None:
                encoded = [encode(b) for b in blocks]
            else:
                encoded = [token_cache[b] if b in token_cache else token_cache.setdefault(b, encode(b)) for b in blocks]
            fingerprint.update(digest([tid, blocks, opaque]).encode())
            index, domains = {}, defaultdict(dict)
            tool_lengths, display_copies = {}, set()
            for j, b in enumerate(blocks):
                if '"tool"' not in b and '"function_call_output"' not in b and '"tool_result"' not in b:
                    continue
                try:
                    item = json.loads(b)
                except ValueError:
                    continue
                if isinstance(item, dict) and (item.get("role") == "tool" or
                        item.get("type") in ("function_call_output", "tool_result")):
                    tool_lengths[j] = len(encoded[j]) // 4
                    content = item.get("output", item.get("content"))
                    if isinstance(content, str):
                        try:
                            content = json.loads(content)
                        except ValueError:
                            continue
                    if isinstance(content, dict) and {"display_copy", "html_preview", "rendered_markdown", "raw_html"} & content.keys():
                        display_copies.add(j)
            for call_idx, c in enumerate(calls):
                if not isinstance(c, dict):
                    raise ValueError(f"Invalid call at record {i}")
                refs, n, lane = c.get("refs"), c.get("static_blocks"), c.get("lane")
                outputs = c.get("output_segments")
                if (not isinstance(refs, list) or not refs or type(n) is not int or not 0 <= n <= len(refs)
                        or not all(type(j) is int and 0 <= j < len(blocks) for j in refs)
                        or not isinstance(lane, str) or not lane or outputs is not None and
                        (not isinstance(outputs, list) or not all(isinstance(s, str) for s in outputs))):
                    raise ValueError(f"Invalid call fields at record {i}")
                fingerprint.update(digest([refs, n, lane, outputs, c.get("t"), c.get("t_end")]).encode())
                pages, n_in, masked = project(((encoded[j], opaque[j]) for j in refs), index)
                shared = None
                if original_calls is not None:
                    old_refs = original_calls[call_idx]["refs"]
                    if old_refs != refs:
                        old, _, _ = project(((encoded[j], opaque[j]) for j in old_refs), index)
                        shared = shared_length(old, pages)
                tool_sizes = [tool_lengths[j] for j in refs if j in tool_lengths]
                if any(size >= 128 for size in tool_sizes[:-1]):
                    self.matches["15"].add(tid)
                if display_copies.intersection(refs):
                    self.matches["13"].add(tid)
                task["counts"].update(opaque_inputs=int(masked), tool_result_tokens=sum(tool_sizes))
                n_out = None if outputs is None else sum(len(encode(s)) // 4 for s in outputs)
                static = sum(len(encoded[j]) // 4 for j in refs[:n])
                self.observe(task, domains[lane], pages, n_in, n_out, static, c.get("t"), c.get("t_end"), shared_pages=shared)
        return "wire@1:" + fingerprint.hexdigest()[:18]
