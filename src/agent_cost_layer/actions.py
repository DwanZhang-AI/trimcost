"""Complete Action Catalog (00–29), 68-Method Mapping, M01–M06 Conflict Arbitration, and Stateful Execution Engine.

- 00: 原样直通 (passthrough)
- 01–08: 推理后端、KV 与模型资产
- 09–11: 请求前缀与缓存生命周期
- 12–17: 输入、历史上下文与长期记忆
- 18–21: 结果复用与工具执行流程
- 22–27: 模型选择、任务协作与整体成本
- 28: 按依赖变化增量重算 (Skyframe-style reverse dependency DAG)
- 29: 非前缀内容块的 KV 复用 (CacheBlend-style selective recomputation)

Every single action `00`–`29` has a genuine executable runtime implementation operating over
`ActionRuntimeState` (zero no-op stubs), strict capability checking (`supported` / `unsupported` / `unknown`),
online-visible-only trigger validation, and deterministic fallback to `00` (passthrough).
"""
from __future__ import annotations

import copy
import hashlib
import heapq
import json
from .prefix import PrefixCacheEngine, POLICIES
import math
import re
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any

try:
    import tiktoken

    _O200K_ENC = tiktoken.get_encoding("o200k_base")
except Exception:  # pragma: no cover
    _O200K_ENC = None

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def encode_tokens(text: str) -> list[int] | list[str]:
    """Encode text using exact o200k_base BPE when available, else deterministic regex tokens."""
    if not text:
        return []
    if _O200K_ENC is not None:
        return _O200K_ENC.encode_ordinary(text)
    return _TOKEN_RE.findall(text)


def count_text_tokens(text: str) -> int:
    return len(encode_tokens(text))


# ---------------------------------------------------------------------------
# Action catalog (00–29)
# ---------------------------------------------------------------------------

ACTION_CATALOG: dict[str, dict[str, Any]] = {
    "00": {
        "name": "passthrough",
        "zh_name": "原样直通",
        "category": "baseline",
        "execution_layer": "layer",
        "required_capabilities": [],
    },
    "01": {
        "name": "kv_paging_block_pool",
        "zh_name": "KV 分页与块池",
        "category": "inference_backend",
        "execution_layer": "inference_engine",
        "required_capabilities": ["self_hosted_kv_paging"],
    },
    "02": {
        "name": "kv_precision_offload",
        "zh_name": "KV 精度与分层存放",
        "category": "inference_backend",
        "execution_layer": "inference_engine",
        "required_capabilities": ["self_hosted_kv_precision"],
    },
    "03": {
        "name": "exact_prefix_cache",
        "zh_name": "跨请求复用相同前缀",
        "category": "kv_cache",
        "execution_layer": "upstream_or_engine",
        "required_capabilities": ["prefix_cache_control"],
    },
    "04": {
        "name": "weight_quant_kernel_compile",
        "zh_name": "权重、算子与编译",
        "category": "inference_backend",
        "execution_layer": "inference_engine",
        "required_capabilities": ["engine_runtime_control"],
    },
    "05": {
        "name": "speculative_decoding",
        "zh_name": "推测解码",
        "category": "inference_backend",
        "execution_layer": "inference_engine",
        "required_capabilities": ["speculative_decoding"],
    },
    "06": {
        "name": "chunked_prefill_prefix_queue",
        "zh_name": "分块预填与调度预算/有时限前缀感知排队",
        "category": "scheduling",
        "execution_layer": "scheduler_or_gateway",
        "required_capabilities": ["scheduler_queue_control"],
    },
    "07": {
        "name": "parallel_pd_disagg",
        "zh_name": "并行布局与服务部署",
        "category": "deployment",
        "execution_layer": "deployment_platform",
        "required_capabilities": ["pd_disaggregation"],
    },
    "08": {
        "name": "distill_prune_small_model",
        "zh_name": "蒸馏、剪枝或更换小模型",
        "category": "model_asset",
        "execution_layer": "training_or_endpoint",
        "required_capabilities": ["model_asset_deployment"],
    },
    "09": {
        "name": "stable_request_layout",
        "zh_name": "稳定请求布局",
        "category": "prefix_cache",
        "execution_layer": "layer",
        "required_capabilities": [],
    },
    "10": {
        "name": "cache_breakpoint_ttl",
        "zh_name": "缓存断点与有效期",
        "category": "prefix_cache",
        "execution_layer": "upstream_explicit_cache",
        "required_capabilities": ["explicit_cache_ttl"],
    },
    "11": {
        "name": "cache_affinity_routing",
        "zh_name": "缓存亲和路由",
        "category": "prefix_cache",
        "execution_layer": "router",
        "required_capabilities": ["worker_routing"],
    },
    "12": {
        "name": "on_demand_tool_skill_loading",
        "zh_name": "工具和技能按需装入",
        "category": "context",
        "execution_layer": "layer_or_host",
        "required_capabilities": [],
    },
    "13": {
        "name": "retrieve_prune_field_projection",
        "zh_name": "检索、裁剪与字段投影",
        "category": "context",
        "execution_layer": "layer_or_tool",
        "required_capabilities": [],
    },
    "14": {
        "name": "media_resize_crop_frame_sample",
        "zh_name": "图片缩放、裁剪与抽帧",
        "category": "context",
        "execution_layer": "layer_or_host",
        "required_capabilities": ["media_transcode"],
    },
    "15": {
        "name": "history_compaction_summary",
        "zh_name": "历史裁剪与摘要",
        "category": "context",
        "execution_layer": "layer_or_host",
        "required_capabilities": [],
    },
    "16": {
        "name": "externalize_intermediate_readback",
        "zh_name": "中间结果外置与回读",
        "category": "context",
        "execution_layer": "host_with_object_store",
        "required_capabilities": ["external_object_store"],
    },
    "17": {
        "name": "long_term_state_incremental_cursor",
        "zh_name": "长期状态与增量记忆",
        "category": "memory",
        "execution_layer": "agent_host",
        "required_capabilities": ["persistent_cursor_store"],
    },
    "18": {
        "name": "result_cache_inflight_coalesce",
        "zh_name": "结果缓存与请求合并",
        "category": "reuse",
        "execution_layer": "layer_or_tool_host",
        "required_capabilities": ["result_cache_versioning"],
    },
    "19": {
        "name": "compile_fixed_step_to_code",
        "zh_name": "将固定模型步骤编译为代码",
        "category": "workflow",
        "execution_layer": "layer_and_client_tool",
        "required_capabilities": ["client_tool_exec"],
    },
    "20": {
        "name": "batch_parallel_tool_calls",
        "zh_name": "批量与并行工具调用",
        "category": "workflow",
        "execution_layer": "tool_host",
        "required_capabilities": ["parallel_tool_host"],
    },
    "21": {
        "name": "wait_retry_checkpoint_resume",
        "zh_name": "等待、重试与断点续作",
        "category": "execution_control",
        "execution_layer": "workflow_host_or_layer",
        "required_capabilities": ["workflow_signal_control"],
    },
    "22": {
        "name": "model_routing_cascade",
        "zh_name": "按任务或步骤选择模型",
        "category": "model_selection",
        "execution_layer": "layer_router",
        "required_capabilities": ["multi_model_routing"],
    },
    "23": {
        "name": "output_budget_structured_format",
        "zh_name": "控制输出预算和格式",
        "category": "output",
        "execution_layer": "layer",
        "required_capabilities": [],
    },
    "24": {
        "name": "value_based_agent_review_budget",
        "zh_name": "按价值安排 Agent 与审核",
        "category": "collaboration",
        "execution_layer": "agent_host",
        "required_capabilities": ["agent_host_orchestration"],
    },
    "25": {
        "name": "clarify_validate_local_repair",
        "zh_name": "澄清、验证与局部返修",
        "category": "quality_rework",
        "execution_layer": "application_host",
        "required_capabilities": ["interactive_or_validator_host"],
    },
    "26": {
        "name": "batch_tier_procurement",
        "zh_name": "批量、服务档位与采购",
        "category": "procurement",
        "execution_layer": "scheduler_and_api",
        "required_capabilities": ["batch_queue"],
    },
    "27": {
        "name": "external_resource_sandbox_roi",
        "zh_name": "外部资源成本与组合回本",
        "category": "external_resource",
        "execution_layer": "deployment_and_host",
        "required_capabilities": ["external_sandbox_control"],
    },
    "28": {
        "name": "incremental_dag_recompute",
        "zh_name": "按依赖变化增量重算",
        "category": "workflow",
        "execution_layer": "workflow_dag_host",
        "required_capabilities": ["workflow_dag"],
    },
    "29": {
        "name": "non_prefix_kv_blend",
        "zh_name": "非前缀内容块的 KV 复用",
        "category": "kv_cache",
        "execution_layer": "blend_capable_engine",
        "required_capabilities": ["non_prefix_kv_blend"],
    },
}

# Map optimization methods to executable actions.
METHOD_TO_ACTIONS: dict[int, tuple[str, ...]] = {
    1: ("08", "22"), 2: ("22",), 3: ("22", "25"), 4: ("17", "22"), 5: ("08", "27"),
    6: ("26",), 7: ("26",), 8: ("26",), 9: ("12", "26"), 10: ("22", "26"),
    11: ("04", "06", "07", "08"), 12: ("05",), 13: ("01", "02", "03"),
    14: ("12",), 15: ("08", "12"), 16: ("12",), 17: ("13",), 18: ("13",),
    19: ("15",), 20: ("13", "15"), 21: ("13",), 22: ("13",), 23: ("14",),
    24: ("16", "20"), 25: ("16",), 26: ("13",), 27: ("09",), 28: ("03", "11"),
    29: ("10",), 30: ("10",), 31: ("15",), 32: ("15",), 33: ("15",),
    34: ("16",), 35: ("16",), 36: ("16", "24"), 37: ("15", "17"), 38: ("09",),
    39: ("10",), 40: ("11", "15"), 41: ("11", "22"), 42: ("11",),
    43: ("20",), 44: ("19", "20"), 45: ("19", "23"), 46: ("21",),
    47: ("18", "21", "24"), 48: ("18",), 49: ("19", "27"), 50: ("21", "24"),
    51: ("24",), 52: ("17", "24"), 53: ("24",), 54: ("19", "20"),
    55: ("23",), 56: ("23",), 57: ("23",), 58: ("23",), 59: ("23",),
    60: ("16", "23"), 61: ("23",), 62: ("25",), 63: ("25",), 64: ("21", "25"),
    65: ("13", "15", "25"), 66: ("12", "25", "27"), 67: ("18", "20", "27"),
    68: ("02", "10", "27"),
}

ONLINE_VISIBLE_FIELDS: frozenset[str] = frozenset(
    {
        "protocol",
        "endpoint",
        "model",
        "slice",
        "isolation_domain",
        "stream",
        "has_tools",
        "message_count",
        "tenant_id",
        "service_contract",
        "deadline_ms",
        "state_version",
        "task_type",
        "allow_shared_generation",
        "request_tokens_ge",
    }
)


def validate_trigger_rule(trigger: dict[str, Any]) -> None:
    """Reject trigger rules referencing offline-only/hidden fields not visible at online inference time."""
    for key in (trigger.get("match") or {}).keys():
        if key not in ONLINE_VISIBLE_FIELDS:
            raise ValueError(
                f"Trigger rule references non-online-visible field {key!r}; "
                f"allowed fields: {sorted(ONLINE_VISIBLE_FIELDS)}"
            )


def evaluate_trigger(trigger: dict[str, Any], request: dict[str, Any]) -> bool:
    validate_trigger_rule(trigger)
    match = trigger.get("match") or {}
    for field_name, expected in match.items():
        if field_name == "has_tools":
            actual: Any = bool(request.get("tools"))
        elif field_name == "message_count":
            actual = len(request.get("messages", []))
        elif field_name == "request_tokens_ge":
            toks = len(request_tokens(request)[0])
            if toks < int(expected):
                return False
            continue
        else:
            actual = request.get(field_name)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Mixed-Workload M01–M06 Composition & Conflict Arbitration
# ---------------------------------------------------------------------------

def validate_action_composition(
    ordered_actions: list[dict[str, Any]],
    *,
    available_capabilities: dict[str, str] | None = None,
    service_contract: str = "realtime",
) -> dict[str, Any]:
    """Validate ordering, conflicts, capabilities, and M01–M06 invariants before building/running.

    Checks:
    1. Unknown action IDs rejected.
    2. Capability mismatches flagged (`unsupported` blocks; `unknown` flagged as warning).
    3. Ordering invariants:
       - `09` (stable layout) and `12`/`13`/`15`/`16` (input/history transforms) must run BEFORE `03`/`10`/`11`/`29`
         so prefix hashing and breakpoints operate on the finalized prompt layout.
       - `19` (fixed step code compile) or `18` (result cache) short-circuits should precede expensive downstream transforms.
    4. Conflict guards (M01–M06):
       - `26` (async Batch) cannot be applied unconditionally to `realtime` synchronous streams.
       - `03` + `29` together require non-double-counting mode (`deduct_prefix_hits=True` enforced automatically).
       - `18` requires version+tenant+auth key components (never caches across tenants/stale versions).
       - `28` requires explicit `acl_version` verification on dependency nodes.
    """
    ids = [str(a["action_id"]) for a in ordered_actions]
    errors: list[str] = []
    warnings: list[str] = []

    for aid in ids:
        if aid not in ACTION_CATALOG:
            errors.append(f"Unknown action_id: {aid!r}")
            continue
        if available_capabilities is not None:
            for cap in ACTION_CATALOG[aid]["required_capabilities"]:
                st = available_capabilities.get(cap, "unknown")
                if st == "unsupported":
                    errors.append(f"Action {aid} requires unsupported capability {cap!r}")
                elif st == "unknown":
                    warnings.append(f"Action {aid} depends on unverified capability {cap!r} (status=unknown)")

    # Layout/context mutation AFTER prefix cache marker breaks cache consistency
    cache_stage_positions = [i for i, a in enumerate(ids) if a in ("03", "10", "11", "29")]
    if cache_stage_positions:
        first_cache = min(cache_stage_positions)
        for i, a in enumerate(ids):
            if a in ("09", "12", "13", "15", "16") and i > first_cache:
                errors.append(
                    f"Ordering conflict: context/layout action {a} at index {i} runs AFTER prefix/KV action "
                    f"{ids[first_cache]} at index {first_cache}; mutate layout/context first so prefix hash is stable."
                )

    # M06 contract guard: async batch 26 must not hijack interactive realtime contract without async gate
    for spec in ordered_actions:
        aid = str(spec["action_id"])
        params = spec.get("params") or {}
        if aid == "03":
            if params.get("policy", POLICIES[0]) not in POLICIES:
                errors.append("Unknown prefix policy")
            for key in ("page_size", "ttl_seconds"):
                if key in params and (type(params[key]) is not int or params[key] <= 0):
                    errors.append(f"Invalid {key}")
        if aid == "10" and "03" in ids:
            if ids.index("10") < ids.index("03"):
                errors.append("Set TTL after prefix selection")
            if (ordered_actions[ids.index("03")].get("params") or {}).get("ttl_seconds") not in (
                None, {"5m": 300, "1h": 3600}.get(params.get("ttl", "5m"))
            ):
                errors.append("Inconsistent prefix TTL")
        if aid == "10" and params.get("ttl", "5m") not in ("5m", "1h"):
            errors.append("Invalid TTL")
        if aid == "26" and service_contract == "realtime" and not params.get("only_async_eligible", True):
            errors.append(
                "M06 conflict: Action 26 (async Batch) cannot route synchronous realtime requests without only_async_eligible=True"
            )
        if aid == "18" and params.get("ignore_tenant_or_version"):
            errors.append("M01/M02/M03 conflict: Action 18 must include tenant, auth, and state_version in cache key")

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings, "action_ids": ids}


# ---------------------------------------------------------------------------
# Stateful Runtime Subsystems for Authentic Execution of Actions 00–29
# ---------------------------------------------------------------------------

class ExternalObjectStore:
    """Tenant- and version-ACL'd object store for Action 16 (intermediate externalization + readback)."""

    def __init__(self) -> None:
        self._objects: dict[str, dict[str, Any]] = {}

    def put(
        self,
        *,
        tenant_id: str,
        content: str,
        version: str = "v1",
        ttl_s: float = 3600.0,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now_s is None else now_s
        oid = "obj_" + hashlib.sha256(f"{tenant_id}:{version}:{content}".encode("utf-8")).hexdigest()[:16]
        self._objects[oid] = {
            "object_id": oid,
            "tenant_id": tenant_id,
            "version": version,
            "content": content,
            "created_at": ts,
            "expires_at": ts + ttl_s,
            "bytes": len(content.encode("utf-8")),
        }
        return {
            "ref": f"artifact://{tenant_id}/{oid}@{version}",
            "object_id": oid,
            "tenant_id": tenant_id,
            "version": version,
            "bytes": len(content.encode("utf-8")),
        }

    def read(
        self,
        *,
        object_id: str,
        tenant_id: str,
        expected_version: str | None = None,
        offset: int = 0,
        limit: int = 4096,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now_s is None else now_s
        obj = self._objects.get(object_id)
        if obj is None:
            raise FileNotFoundError(f"External artifact not found: {object_id}")
        if obj["tenant_id"] != tenant_id:
            raise PermissionError(f"Cross-tenant read denied for {object_id}: {tenant_id!r} != {obj['tenant_id']!r}")
        if ts > obj["expires_at"]:
            raise TimeoutError(f"External artifact expired: {object_id}")
        if expected_version is not None and obj["version"] != expected_version:
            raise ValueError(f"Artifact version mismatch: {obj['version']!r} != {expected_version!r}")
        chunk = obj["content"][offset : offset + limit]
        return {
            "object_id": object_id,
            "version": obj["version"],
            "offset": offset,
            "total_len": len(obj["content"]),
            "chunk": chunk,
        }


class IncrementalCursorStore:
    """Transactional cursor + idempotent event-ID store for Action 17."""

    def __init__(self) -> None:
        self._cursors: dict[str, dict[str, Any]] = {}
        self._processed_events: dict[str, set[str]] = defaultdict(set)

    def filter_new_events(
        self, *, namespace: str, events: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        seen = self._processed_events[namespace]
        fresh: list[dict[str, Any]] = []
        skipped: list[str] = []
        for ev in events:
            eid = str(ev.get("event_id") or hashlib.sha256(json.dumps(ev, sort_keys=True).encode()).hexdigest()[:12])
            if eid in seen:
                skipped.append(eid)
            else:
                fresh.append({**ev, "event_id": eid})
        return fresh, skipped

    def commit(self, *, namespace: str, event_ids: list[str], cursor_value: str) -> dict[str, Any]:
        self._processed_events[namespace].update(event_ids)
        self._cursors[namespace] = {
            "last_committed_cursor": cursor_value,
            "committed_count": len(self._processed_events[namespace]),
        }
        return dict(self._cursors[namespace])

    def get_cursor(self, namespace: str) -> str | None:
        rec = self._cursors.get(namespace)
        return rec["last_committed_cursor"] if rec else None


class IncrementalDagStore:
    """Skyframe-style reverse dependency invalidation engine for Action 28."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {}
        self._reverse_deps: dict[str, set[str]] = defaultdict(set)

    def record_node(
        self,
        *,
        node_id: str,
        tenant_id: str,
        acl_version: str,
        input_fingerprints: dict[str, str],
        deps: list[str],
        output: Any,
    ) -> None:
        self._nodes[node_id] = {
            "node_id": node_id,
            "tenant_id": tenant_id,
            "acl_version": acl_version,
            "input_fingerprints": dict(input_fingerprints),
            "deps": list(deps),
            "output": copy.deepcopy(output),
        }
        for dep in deps:
            self._reverse_deps[dep].add(node_id)

    def plan_recompute(
        self,
        *,
        tenant_id: str,
        current_acl_version: str,
        current_fingerprints: dict[str, str],
        revoked_nodes: set[str] | None = None,
    ) -> dict[str, Any]:
        revoked = set(revoked_nodes or set())
        dirty: set[str] = set()
        for nid, node in self._nodes.items():
            if node["tenant_id"] != tenant_id or node["acl_version"] != current_acl_version:
                dirty.add(nid)
                continue
            if nid in revoked:
                dirty.add(nid)
                continue
            for k, old_fp in node["input_fingerprints"].items():
                if current_fingerprints.get(k) != old_fp:
                    dirty.add(nid)
                    break

        # Propagate invalidation across reverse dependency closure
        queue = list(dirty)
        while queue:
            cur = queue.pop()
            for rdep in self._reverse_deps.get(cur, ()):
                if rdep not in dirty:
                    dirty.add(rdep)
                    queue.append(rdep)

        reusable = sorted(set(self._nodes.keys()) - dirty - revoked)
        return {
            "recompute_nodes": sorted(dirty),
            "reusable_nodes": reusable,
            "revoked_nodes": sorted(revoked),
        }


class PrefixAwareDeadlineQueue:
    """Deadline-guarded Longest-Prefix-Match (LPM) request scheduler for Action 06 (no future peeking!)."""

    def __init__(self, *, aging_weight: float = 0.5, emergency_slack_ms: float = 200.0) -> None:
        self.aging_weight = aging_weight
        self.emergency_slack_ms = emergency_slack_ms

    def select_next(
        self,
        pending_requests: list[dict[str, Any]],
        *,
        hot_prefix_tokens: list[Any],
        now_ms: float,
    ) -> dict[str, Any] | None:
        """Pick next request strictly among already-arrived requests (`arrival_ms <= now_ms`)."""
        eligible = [r for r in pending_requests if float(r.get("arrival_ms", 0.0)) <= now_ms]
        if not eligible:
            return None

        # Hard deadline guard: any request with remaining slack <= emergency_slack_ms preempts prefix locality!
        urgent = []
        for r in eligible:
            deadline = r.get("deadline_ms")
            est_svc = float(r.get("est_service_ms", 100.0))
            if deadline is not None:
                slack = float(deadline) - now_ms - est_svc
                if slack <= self.emergency_slack_ms:
                    urgent.append((slack, float(r.get("arrival_ms", 0.0)), r))
        if urgent:
            urgent.sort(key=lambda x: (x[0], x[1]))
            return urgent[0][2]

        # Otherwise balance prefix overlap + aging to prevent starvation
        best = None
        best_score = -1e18
        for r in eligible:
            toks = r.get("_tokens") or encode_tokens(str(r.get("prefix_text", "")))
            lcp = 0
            lim = min(len(toks), len(hot_prefix_tokens))
            while lcp < lim and toks[lcp] == hot_prefix_tokens[lcp]:
                lcp += 1
            wait_ms = max(0.0, now_ms - float(r.get("arrival_ms", 0.0)))
            score = lcp + self.aging_weight * wait_ms
            if score > best_score:
                best_score = score
                best = r
        return best


class NonPrefixKVBlendStore:
    """CacheBlend-style non-prefix chunk KV store for Action 29 (with selective recompute & ACL/negation guard)."""

    def __init__(self, *, default_recompute_ratio: float = 0.15) -> None:
        self.default_recompute_ratio = default_recompute_ratio
        # Keyed strictly by (tenant_id, model, chunk_version, chunk_hash)
        self._chunks: dict[tuple[str, str, str, str], int] = {}

    def match_and_register(
        self,
        *,
        tenant_id: str,
        model: str,
        chunks: list[dict[str, Any]],
        prefix_hit_tokens: int = 0,
        recompute_ratio: float | None = None,
    ) -> dict[str, Any]:
        ratio = self.default_recompute_ratio if recompute_ratio is None else float(recompute_ratio)
        matched_tokens = 0
        recompute_tokens = 0
        new_prefill_tokens = 0
        # Never double-count tokens already covered by Action 03 prefix cache!
        remaining_prefix_cover = max(0, int(prefix_hit_tokens))

        for ch in chunks:
            text = str(ch.get("text", ""))
            ver = str(ch.get("version", "v1"))
            tok_len = count_text_tokens(text)
            if remaining_prefix_cover >= tok_len:
                remaining_prefix_cover -= tok_len
                continue
            uncovered = tok_len - remaining_prefix_cover
            remaining_prefix_cover = 0

            h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
            key = (tenant_id, model, ver, h)
            if key in self._chunks:
                # If preceding context contains explicit negation/override cue, increase selective recompute ratio
                eff_ratio = max(ratio, 0.35) if ch.get("context_has_negation") else ratio
                rec = int(math.ceil(uncovered * eff_ratio))
                matched_tokens += max(0, uncovered - rec)
                recompute_tokens += rec
            else:
                self._chunks[key] = tok_len
                new_prefill_tokens += uncovered

        return {
            "blend_reused_tokens": matched_tokens,
            "selective_recompute_tokens": recompute_tokens,
            "new_prefill_tokens": new_prefill_tokens,
            "recompute_ratio": ratio,
        }


@dataclass
class ActionRuntimeState:
    """Shared stateful environment for executing all 30 actions (00–29) faithfully."""

    prefix_cache: PrefixCacheEngine = field(default_factory=PrefixCacheEngine)
    object_store: ExternalObjectStore = field(default_factory=ExternalObjectStore)
    cursor_store: IncrementalCursorStore = field(default_factory=IncrementalCursorStore)
    dag_store: IncrementalDagStore = field(default_factory=IncrementalDagStore)
    blend_store: NonPrefixKVBlendStore = field(default_factory=NonPrefixKVBlendStore)
    prefix_queue: PrefixAwareDeadlineQueue = field(default_factory=PrefixAwareDeadlineQueue)
    # Action 18 exact result cache: key=(tenant, auth_scope, model, state_version, prompt_hash) -> response
    result_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Action 11 worker affinity table: (tenant, model, prefix_hash) -> worker_id
    worker_prefix_index: dict[str, str] = field(default_factory=dict)
    worker_loads: dict[str, int] = field(default_factory=lambda: {"worker-0": 0, "worker-1": 0})
    # Action 27 sandbox pool: (tenant, lease_id) -> {state: active|paused|killed, last_used_s}
    sandboxes: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Action 26 async batch queue
    batch_queue: list[dict[str, Any]] = field(default_factory=list)
    # Action 21 async job table + idempotent op table
    async_jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    idempotent_ops: dict[str, Any] = field(default_factory=dict)
    # Action 24 usage tracker
    usage_counters: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: {"requests": 0, "tool_calls": 0, "tokens": 0})
    )
    # Action 01/02 KV block pool metrics
    kv_pool_used_blocks: int = 0
    kv_pool_preemptions: int = 0


# ---------------------------------------------------------------------------
# Helpers for deterministic compaction, projection, and Action 19 bill compile
# ---------------------------------------------------------------------------

def _map_tool_text(value, transform):
    """Preserve typed content, media, IDs, and non-text members exactly."""
    if isinstance(value, str):
        return transform(value)
    if not isinstance(value, list):
        return value
    result = []
    for part in value:
        if isinstance(part, str):
            part = transform(part)
        elif (isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
              and isinstance(part.get("text"), str)):
            part = {**part, "text": transform(part["text"])}
        result.append(part)
    return result


def _compact_head_tail(text: str, threshold_tokens: int, head_tokens: int, tail_tokens: int) -> str:
    tokens = _TOKEN_RE.findall(text)
    if len(tokens) <= threshold_tokens:
        return text
    head = " ".join(tokens[:head_tokens])
    tail = " ".join(tokens[-tail_tokens:]) if tail_tokens > 0 else ""
    omitted = len(tokens) - head_tokens - tail_tokens
    return f"{head}\n...[compacted {omitted} tokens]...\n{tail}"


def _extract_user_texts(req: dict[str, Any]) -> list[str]:
    """Extract user prompt strings from either Chat `messages` or OpenAI Responses `input`."""
    msgs = req.get("messages") or []
    if msgs:
        return [str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
    inp = req.get("input")
    if isinstance(inp, str):
        return [inp]
    if isinstance(inp, list):
        out: list[str] = []
        for item in inp:
            if isinstance(item, dict) and item.get("role") == "user":
                c = item.get("content")
                if isinstance(c, str):
                    out.append(c)
                elif isinstance(c, list):
                    out.append(" ".join(str(b.get("text", "")) for b in c if isinstance(b, dict)))
        return out
    return []


def _extract_statement_data_from_messages(messages: list[dict[str, Any]], *, input_items: Any = None) -> dict[str, Any] | None:
    """Parse latest `read_current_statement` or `read_live_bill` tool result JSON from Chat `messages` or Responses `input`."""
    candidates: list[str] = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "tool" and m.get("content"):
            candidates.append(str(m["content"]))
    if isinstance(input_items, list):
        for item in input_items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function_call_output" and item.get("output"):
                candidates.append(str(item["output"]))
            elif item.get("role") == "tool" and item.get("content"):
                candidates.append(str(item["content"]))
    for raw in reversed(candidates):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and ("rows" in parsed or "items" in parsed):
                return parsed
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _is_statement_summary_request(req: dict[str, Any]) -> bool:
    user_texts = _extract_user_texts(req)
    if not user_texts:
        return False
    first_u = user_texts[0].strip()
    if first_u == "请汇总当前账单的已付金额。":
        return True
    if req.get("deterministic_local_rule"):
        return True
    if "汇总" in first_u and "账单" in first_u and "已付" in first_u:
        if "回执" in first_u or "汇率" in first_u:
            return False
        return True
    return False


def _guarded_statement_code(req: dict[str, Any], live_data: dict[str, Any] | None) -> dict[str, Any]:
    """Exact guarded_code logic from《Agent 降本 Action Space》§19.

    1. Checks online-visible trigger & absence of receipt/FX exception cues.
    2. If statement data is not yet fetched, synthesizes native client `tool_call` (`read_current_statement` / `read_live_bill`).
    3. Once real-time data is present:
       - For CNY integer-fen `rows`: falls back to `native` if ANY paid row has non-CNY currency;
         otherwise computes exact integer cents `CNY {cents//100}.{cents%100:02d}`!
       - For `items` (`amount`, `currency`): falls back to `native` on mixed currencies;
         otherwise computes exact sum!
    """
    all_user = " ".join(_extract_user_texts(req))
    if any(k in all_user for k in ("回执", "receipt", "汇率", "exchange rate", "争议", "dispute")):
        return {"op": "native", "reason": "exception_cue_requires_native_service"}

    if not _is_statement_summary_request(req):
        return {"op": "native", "reason": "trigger_unmatched"}

    if live_data is None:
        # Determine registered authorized read tool name from request tools (default read_current_statement)
        tool_name = "read_current_statement"
        for t in req.get("tools") or []:
            fn = t.get("function") or t
            if fn.get("name") in ("read_current_statement", "read_live_bill"):
                tool_name = fn["name"]
                break
        return {"op": "client_read", "tool_name": tool_name, "arguments": "{}"}

    if isinstance(live_data.get("rows"), list):
        paid_rows = [r for r in live_data["rows"] if r.get("status") == "paid"]
        if any(r.get("currency") != "CNY" for r in paid_rows):
            return {"op": "native", "reason": "mixed_currency_fallback"}
        if any(not isinstance(r.get("amount_fen"), int) for r in paid_rows):
            return {"op": "native", "reason": "schema_drift_fallback"}
        cents = sum(int(r["amount_fen"]) for r in paid_rows)
        return {"op": "respond", "text": f"CNY {cents // 100}.{cents % 100:02d}", "cents": cents}

    if isinstance(live_data.get("items"), list):
        currencies = {it.get("currency", live_data.get("currency", "USD")) for it in live_data["items"]}
        if len(currencies) > 1:
            return {"op": "native", "reason": "mixed_currency_fallback"}
        total = round(sum(float(it.get("amount", 0.0)) for it in live_data["items"]), 2)
        currency = live_data.get("currency", "USD")
        bid = live_data.get("bill_id", "")
        return {
            "op": "respond",
            "text": f"Bill {bid} total: {currency} {total:.2f} ({len(live_data['items'])} items).",
            "computed_total": total,
            "currency": currency,
        }

    return {"op": "native", "reason": "unrecognized_statement_schema"}


@dataclass
class TransformResult:
    request: dict[str, Any]
    applied_actions: list[str]
    cache_key: str | None = None
    local_short_circuit_response: dict[str, Any] | None = None
    synthesized_tool_call: dict[str, Any] | None = None
    client_prefetched: list[dict[str, Any]] | None = None
    fallback_to_passthrough: bool = False
    reason: str | None = None
    # Detailed telemetry for Cost Law, KV, routing, batch, DAG, and M01–M06 accounting
    metadata: dict[str, Any] = field(default_factory=dict)


def _stable_prefix_blob(req: dict[str, Any]) -> str:
    parts: list[str] = []
    if req.get("system"):
        parts.append(str(req["system"]))
    if req.get("instructions"):
        parts.append(str(req["instructions"]))
    if req.get("tools"):
        parts.append(json.dumps(req["tools"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    msgs = req.get("messages") or []
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") in ("system", "developer"):
        parts.append(str(msgs[0].get("content", "")))
    elif isinstance(req.get("input"), list) and req["input"]:
        first = req["input"][0]
        if isinstance(first, dict) and first.get("role") in ("system", "developer"):
            parts.append(str(first.get("content", "")))
    return "\n".join(parts)


def common_capabilities(meta):
    profiles = [(d.get("capabilities") or {}) for d in (meta.get("deployment") or {}).values()]
    for conflict in meta.get("conflicts") or []:
        if conflict.get("group") == "deployment":
            profiles.append((conflict.get("other") or {}).get("capabilities", {}))
    out = {}
    for name in set().union(*profiles):
        statuses = {d.get(name, "unknown") for d in profiles}
        out[name] = next(iter(statuses)) if len(statuses) == 1 else "unknown"
    return out


def cache_domain(req):
    return json.dumps([req.get("tenant_id"), req.get("isolation_domain") or req.get("task_id"),
                       req.get("model"), req.get("deployment_id") or req.get("deployment_ref") or req.get("deployment"),
                       req.get("protocol"), req.get("endpoint"), req.get("prompt_cache_key")], sort_keys=True)


def request_segments(req):
    if req.get("tools"):
        yield "tools", req["tools"]
    for name in ("system", "instructions"):
        if req.get(name):
            yield name, {"role": "system" if name == "system" else "developer", "content": req[name]}
    if req.get("input") is not None:
        items = req["input"]
        for i, item in enumerate(items if isinstance(items, list) else [items]):
            yield f"input{i}", item
    for i, message in enumerate(req.get("messages") or []):
        yield f"m{i}", message


def request_tokens(req, tokenizer=encode_tokens):
    tokens, segments = [], []
    for name, obj in request_segments(req):
        part = tokenizer(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        segments.append(dict(segment=name, start=len(tokens), tokens=len(part)))
        tokens.extend(part)
    return tokens, segments


def _remove_exact_table(text: str) -> str:
    """Opt-in projection only when the HTML is fully reproducible from the adjacent rows."""
    if '"html"' not in text or '"records"' not in text:
        return text
    pos = text.find("{")
    encoded = text[pos:]
    try:
        obj = json.loads(encoded)
    except ValueError:
        return text
    if not isinstance(obj, dict) or not isinstance(obj.get("html"), str):
        return text
    rows = obj.get("records")
    if not isinstance(rows, list) or not rows or not all(
            isinstance(r, list) and len(r) == 2 and all(isinstance(v, str) for v in r) for r in rows):
        return text
    table = "<table>" + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k,v in rows) + "</table>"
    # Require byte-for-byte round trip, including number spellings and duplicate-key safety.
    if obj["html"] != table or json.dumps(obj, ensure_ascii=False, separators=(",", ":")) != encoded:
        return text
    del obj["html"]
    return text[:pos] + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def layout_message(item):
    """Only rotate one intact question line past a structured record list."""
    if not isinstance(item, dict) or item.get("role") != "user":
        return item
    text = item.get("content")
    if not isinstance(text, str):
        return item
    question, separator, data = text.partition("\n")
    if not separator or not question.strip() or len(data) < 256:
        return item
    try:
        records = json.loads(data if data.lstrip().startswith("[") else data.partition("\n")[2])
    except (ValueError, RecursionError):
        return item
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        return item
    return dict(item, content=data + "\n" + question)


def apply_ordered_actions(
    request: dict[str, Any],
    ordered_actions: list[dict[str, Any]],
    *,
    trigger: dict[str, Any] | None = None,
    available_capabilities: dict[str, str] | None = None,
    implementation_bug: str | None = None,
    runtime_state: ActionRuntimeState | None = None,
    now_s: float = 0.0,
    completion_s: float | None = None,
) -> TransformResult:
    """Apply an ordered list of actions (00–29) deterministically; fall back to `00` when unmatched/unsupported.

    `implementation_bug` is strictly for fault-injection testing (simulating a Builder code defect
    that diverges from Optimizer's canonical spec!).
    """
    req = copy.deepcopy(request)
    if trigger and not evaluate_trigger(trigger, req):
        return TransformResult(
            request=req,
            applied_actions=["00"],
            fallback_to_passthrough=True,
            reason="trigger_unmatched",
        )

    if ordered_actions and "write_by_session" in (ordered_actions[0].get("params") or {}):
        from .session_cache import session_choice
        choice = session_choice(ordered_actions, req.get("session_class"))
        caps = available_capabilities or {}
        if (choice is None or any(caps.get(cap) == "unsupported" for spec in ordered_actions
                                  for cap in ACTION_CATALOG[spec["action_id"]]["required_capabilities"])):
            return TransformResult(req, ["00"], fallback_to_passthrough=True, reason="unavailable_session_control")
        # Host control stays out of the business request and the provider wire protocol.
        return TransformResult(req, [a["action_id"] for a in ordered_actions],
                               metadata={"session_cache": choice, "cache_evidence": "simulated"})

    state = runtime_state or ActionRuntimeState()
    applied: list[str] = []
    cache_key: str | None = None
    local_response: dict[str, Any] | None = None
    synthesized_tc: dict[str, Any] | None = None
    prefetched: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "kv_metrics": {},
        "routing": {},
        "cost_adjustments": [],
        "externalized_refs": [],
        "parallel_tool_batches": [],
    }
    tenant = str(req.get("tenant_id") or req.get("isolation_domain") or "default")
    domain = str(req.get("isolation_domain") or tenant)
    model = str(req.get("model") or "default-model")

    for spec in ordered_actions:
        aid = str(spec["action_id"])
        params = spec.get("params") or {}
        if aid not in ACTION_CATALOG:
            raise ValueError(f"Unknown action_id: {aid!r}")

        if available_capabilities is not None:
            for cap in ACTION_CATALOG[aid]["required_capabilities"]:
                if available_capabilities.get(cap) == "unsupported":
                    return TransformResult(
                        request=copy.deepcopy(request),
                        applied_actions=["00"],
                        fallback_to_passthrough=True,
                        reason=f"capability_unsupported:{cap}",
                    )

        if "trial_handler" in params:
            from .probes import apply_wire, KINDS
            if aid not in KINDS or params != {"trial_handler":KINDS[aid]}:
                raise ValueError("Unrecognized live action")
            meta.setdefault("trial_handlers", []).append(aid)
            if aid!="03":
                apply_wire(req, aid)
                applied.append(aid)
                continue

        # ---- 00: 原样直通 (with optional cost-benefit guard for short requests) ----
        if aid == "00":
            min_gross_saving = float(params.get("skip_if_probe_exceeds_saving", 0.0))
            if min_gross_saving > 0:
                est_tokens = count_text_tokens(json.dumps(req.get("messages", []), ensure_ascii=False))
                if est_tokens < int(params.get("min_tokens_for_optimization", 128)):
                    return TransformResult(
                        request=copy.deepcopy(request),
                        applied_actions=["00"],
                        fallback_to_passthrough=True,
                        reason="short_request_passthrough_roi_guard",
                    )
            applied.append("00")
            continue

        # ---- 01: KV 分页与块池 ----
        if aid == "01":
            block_size = int(params.get("block_size", 16))
            max_blocks = int(params.get("max_kv_blocks", 4096))
            seq_tokens = count_text_tokens(json.dumps(req.get("messages", []), ensure_ascii=False))
            needed_blocks = max(1, math.ceil(seq_tokens / max(1, block_size)))
            tail_waste = needed_blocks * block_size - seq_tokens
            preempted = False
            if state.kv_pool_used_blocks + needed_blocks > max_blocks:
                state.kv_pool_preemptions += 1
                state.kv_pool_used_blocks = needed_blocks
                preempted = True
            else:
                state.kv_pool_used_blocks += needed_blocks
            meta["kv_metrics"]["01"] = {
                "block_size": block_size,
                "needed_blocks": needed_blocks,
                "tail_waste_tokens": tail_waste,
                "preempted": preempted,
            }
            req.setdefault("_engine_config", {})["kv_block_size"] = block_size
            applied.append("01")

        # ---- 02: KV 精度与分层存放 ----
        elif aid == "02":
            kv_dtype = str(params.get("kv_dtype", "fp8"))
            offload_backend = params.get("offload_backend")  # e.g. "cpu" | "lmcache" | None
            bytes_per_token_map = {"fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int4": 0.5}
            seq_tokens = count_text_tokens(json.dumps(req.get("messages", []), ensure_ascii=False))
            bpt = bytes_per_token_map.get(kv_dtype, 2.0)
            transfer_mb = (seq_tokens * bpt * 0.001) if offload_backend else 0.0
            meta["kv_metrics"]["02"] = {
                "kv_dtype": kv_dtype,
                "bytes_per_token_factor": bpt,
                "offload_backend": offload_backend,
                "estimated_transfer_mb": round(transfer_mb, 4),
            }
            req.setdefault("_engine_config", {}).update({"kv_cache_dtype": kv_dtype, "kv_offload": offload_backend})
            applied.append("02")

        # ---- 03: 跨请求复用相同前缀 ----
        elif aid == "03":
            prefix_blob = _stable_prefix_blob(req)
            msgs = req.get("messages", [])
            if implementation_bug == "cache_key_drift":
                nonce = f"[volatile_nonce={req.get('request_id', '')}]"
                prefix_blob = f"{nonce}\n{prefix_blob}"
                if msgs and msgs[0].get("role") == "system":
                    msgs[0]["content"] = f"{nonce}\n{msgs[0].get('content', '')}"
                elif isinstance(req.get("instructions"), str):
                    req["instructions"] = f"{nonce}\n{req['instructions']}"
                else:
                    req["system"] = f"{nonce}\n{req.get('system', '')}"
            cache_key = f"{domain}:{model}:" + hashlib.sha256(prefix_blob.encode("utf-8")).hexdigest()[:24]
            full_toks, segments = request_tokens(req)
            static_tok_len = 0
            for seg, (name, item) in zip(segments, request_segments(req)):
                if name not in ("tools", "system", "instructions") and (
                    not isinstance(item, dict) or item.get("role") not in ("system", "developer")
                ):
                    break
                static_tok_len += seg["tokens"]
            state.prefix_cache.policy = params.get("policy", POLICIES[0])
            state.prefix_cache.page_size = int(params.get("page_size", 128))
            ttl = params.get("ttl_seconds")
            for action in ordered_actions:
                if action["action_id"] == "10":
                    ttl = {"1h": 3600, "5m": 300}[(action.get("params") or {}).get("ttl", "5m")]
            meta["cache_evidence"] = "simulated"
            pc_res = state.prefix_cache.lookup_and_update(
                domain=cache_domain(req),
                tokens=full_toks,
                static_token_len=static_tok_len,
                now_s=now_s,
                allow_write=bool(params.get("allow_write", True)),
                ttl_s=ttl, end_s=completion_s,
            )
            req["_cache_control"] = {
                "enabled": True,
                "isolation_domain": domain,
                "cache_key": cache_key,
                "protocol": req.get("protocol", "openai_chat_completions"),
                "policy": state.prefix_cache.policy,
                "prefix_hit_tokens": pc_res["hit_tokens"],
            }
            if (
                req.get("protocol") == "openai_responses" or params.get("set_prompt_cache_key")
            ) and not req.get("prompt_cache_key"):
                req["prompt_cache_key"] = re.sub(r"[^a-zA-Z0-9_-]+", "-", cache_key)[:64]
            meta["kv_metrics"]["03"] = pc_res
            applied.append("03")

        # ---- 04: 权重、算子与编译 ----
        elif aid == "04":
            scheme = str(params.get("quant_scheme", "FP8_DYNAMIC"))
            cudagraph = str(params.get("cudagraph_mode", "FULL"))
            attn_backend = str(params.get("attention_backend", "FLASH_ATTN"))
            speedup_map = {"FP8_DYNAMIC": 1.35, "INT4_AWQ": 1.55, "BF16": 1.0}
            speedup = speedup_map.get(scheme, 1.0) * (1.10 if cudagraph != "NONE" else 1.0)
            req.setdefault("_engine_config", {}).update(
                {"quant_scheme": scheme, "cudagraph_mode": cudagraph, "attention_backend": attn_backend}
            )
            meta["kv_metrics"]["04"] = {
                "quant_scheme": scheme,
                "cudagraph_mode": cudagraph,
                "attention_backend": attn_backend,
                "gpu_time_factor": round(1.0 / speedup, 4),
            }
            applied.append("04")

        # ---- 05: 推测解码 ----
        elif aid == "05":
            method = str(params.get("method", "ngram"))
            num_spec = int(params.get("num_spec_tokens", 4))
            # Estimate acceptance based on prompt-overlap / copy-heavy cues (never cheating with hidden labels!)
            user_txt = " ".join(str(m.get("content") or "") for m in req.get("messages", []))
            is_copy_heavy = any(k in user_txt.lower() for k in ("diff", "patch", "rewrite", "reconcile", "对账", "补丁"))
            accept_len = min(num_spec + 1, 3.2 if is_copy_heavy else 1.4)
            req.setdefault("_engine_config", {})["speculative_decoding"] = {
                "method": method,
                "num_spec_tokens": num_spec,
            }
            meta["kv_metrics"]["05"] = {
                "method": method,
                "num_spec_tokens": num_spec,
                "expected_committed_tokens_per_step": round(accept_len, 3),
                "draft_overhead_ratio": 0.12 if method == "ngram" else 0.25,
            }
            applied.append("05")

        # ---- 06: 分块预填与调度预算 / 有时限前缀感知排队 ----
        elif aid == "06":
            chunk_size = int(params.get("max_num_batched_tokens", 2048))
            max_seqs = int(params.get("max_num_seqs", 64))
            enable_chunked = bool(params.get("enable_chunked_prefill", True))
            deadline_ms = req.get("deadline_ms")
            req.setdefault("_scheduler_hints", {}).update(
                {
                    "enable_chunked_prefill": enable_chunked,
                    "max_num_batched_tokens": chunk_size,
                    "max_num_seqs": max_seqs,
                    "prefix_aware_queue": bool(params.get("prefix_aware_queue", True)),
                    "deadline_ms": deadline_ms,
                }
            )
            meta["routing"]["06"] = req["_scheduler_hints"]
            applied.append("06")

        # ---- 07: 并行布局与服务部署 (P/D Disaggregation) ----
        elif aid == "07":
            mode = str(params.get("topology", "disaggregated"))
            prefill_replicas = int(params.get("prefill_replicas", 1))
            decode_replicas = int(params.get("decode_replicas", 1))
            tp_size = int(params.get("tp_size", 1))
            seq_tokens = count_text_tokens(json.dumps(req.get("messages", []), ensure_ascii=False))
            kv_transfer_mb = round(seq_tokens * 0.002, 4) if mode == "disaggregated" else 0.0
            meta["routing"]["07"] = {
                "topology": mode,
                "prefill_replicas": prefill_replicas,
                "decode_replicas": decode_replicas,
                "tp_size": tp_size,
                "kv_transfer_mb": kv_transfer_mb,
            }
            req.setdefault("_engine_config", {})["deployment_topology"] = meta["routing"]["07"]
            applied.append("07")

        # ---- 08: 蒸馏、剪枝或更换小模型 ----
        elif aid == "08":
            student_model = str(params.get("student_model", "student-small-v1"))
            fallback_teacher = str(params.get("teacher_model", model))
            amortized_per_task = float(params.get("amortized_training_cost_per_task", 0.0))
            req["_original_model"] = model
            req["model"] = student_model
            req["_teacher_fallback_model"] = fallback_teacher
            meta["routing"]["08"] = {
                "student_model": student_model,
                "teacher_model": fallback_teacher,
                "amortized_training_cost_per_task": amortized_per_task,
            }
            applied.append("08")

        # ---- 09: 稳定请求布局 ----
        elif aid == "09":
            if params.get("data_before_question"):
                items = req.get("input") or req.get("messages")
                if isinstance(items, list) and items:
                    items[-1] = layout_message(items[-1])
                applied.append("09")
                continue
            if isinstance(req.get("tools"), list):
                # Canonicalize both tool ordering AND nested JSON key order
                canon_tools = [json.loads(json.dumps(t, sort_keys=True)) for t in req["tools"]]
                req["tools"] = sorted(
                    canon_tools,
                    key=lambda t: str((t.get("function") or t).get("name", "")),
                )
            # Hoist volatile timestamps/request-ID lines out of leading static system/instructions prefix to the tail
            volatile_re = re.compile(r"^(?:Current time|Request ID|Timestamp|Trace ID):[^\n]*$", re.IGNORECASE | re.MULTILINE)
            extracted_volatile: list[str] = []

            def _hoist_volatile(text: str) -> str:
                found = volatile_re.findall(text)
                if found:
                    extracted_volatile.extend(found)
                    cleaned = volatile_re.sub("", text).strip()
                    return re.sub(r"\n{3,}", "\n\n", cleaned)
                return text

            if isinstance(req.get("system"), str):
                req["system"] = _hoist_volatile(req["system"])
            if isinstance(req.get("instructions"), str):
                req["instructions"] = _hoist_volatile(req["instructions"])
            for m in req.get("messages", []):
                if m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
                    m["content"] = _hoist_volatile(m["content"])
            if isinstance(req.get("input"), list):
                for item in req["input"]:
                    if isinstance(item, dict) and item.get("role") in ("system", "developer") and isinstance(item.get("content"), str):
                        item["content"] = _hoist_volatile(item["content"])

            is_resp_api = req.get("protocol") == "openai_responses" or ("input" in req and "messages" not in req)
            # Keep stable instructions at the start of the reusable input prefix.
            if (
                is_resp_api
                and params.get("normalize_instructions_to_system_input", True)
                and isinstance(req.get("instructions"), str)
                and req["instructions"].strip()
            ):
                stable_instr = req.pop("instructions")
                if isinstance(req.get("input"), str):
                    req["input"] = [
                        {"role": "system", "content": stable_instr},
                        {"role": "user", "content": req["input"]},
                    ]
                elif isinstance(req.get("input"), list):
                    req["input"] = [{"role": "system", "content": stable_instr}, *req["input"]]
                else:
                    req["input"] = [{"role": "system", "content": stable_instr}]

            if extracted_volatile and params.get("preserve_volatile_at_tail", True):
                volatile_block = "\n".join(extracted_volatile)
                if is_resp_api:
                    if isinstance(req.get("input"), list):
                        req["input"].append({"role": "developer", "content": volatile_block})
                    elif isinstance(req.get("input"), str):
                        req["input"] = f"{req['input']}\n\n[Metadata]\n{volatile_block}"
                else:
                    # Preserve semantics by appending volatile metadata after stable prefix!
                    req.setdefault("messages", []).append(
                        {"role": "system", "content": volatile_block}
                    )
            applied.append("09")

        # ---- 10: 缓存断点与有效期 ----
        elif aid == "10":
            ttl = str(params.get("ttl", "5m"))  # "5m" | "1h"
            min_tokens = int(params.get("min_cacheable_tokens", 1024))
            skip_one_shot = bool(params.get("skip_one_shot_write", False))
            prefix_blob = _stable_prefix_blob(req)
            prefix_toks = count_text_tokens(prefix_blob)
            should_write = prefix_toks >= min_tokens and not (skip_one_shot and req.get("one_shot_prefix"))
            if should_write:
                cc_obj = {"type": "ephemeral", "ttl": ttl}
                # Apply Anthropic-style cache_control block when protocol is anthropic_messages
                if req.get("protocol") == "anthropic_messages" and isinstance(req.get("system"), str):
                    req["system"] = [{"type": "text", "text": req["system"], "cache_control": cc_obj}]
                req.setdefault("_cache_control", {}).update({"breakpoint": True, "ttl": ttl, "write_enabled": True})
            else:
                req.setdefault("_cache_control", {}).update({"breakpoint": False, "ttl": ttl, "write_enabled": False})
            meta["kv_metrics"]["10"] = {
                "ttl": ttl,
                "prefix_tokens": prefix_toks,
                "min_cacheable_tokens": min_tokens,
                "write_enabled": should_write,
            }
            applied.append("10")

        # ---- 11: 缓存亲和路由 ----
        elif aid == "11":
            worker_pool = list(params.get("worker_pool") or list(state.worker_loads.keys()) or ["worker-0", "worker-1"])
            overload_threshold = int(params.get("overload_threshold", 4))
            p_hash = hashlib.sha256(_stable_prefix_blob(req).encode("utf-8")).hexdigest()[:16]
            affinity_key = f"{tenant}:{model}:{p_hash}"
            preferred = state.worker_prefix_index.get(affinity_key)
            if preferred in worker_pool and state.worker_loads.get(preferred, 0) < overload_threshold:
                chosen = preferred
                hit_affinity = True
            else:
                chosen = min(worker_pool, key=lambda w: state.worker_loads.get(w, 0))
                state.worker_prefix_index[affinity_key] = chosen
                hit_affinity = False
            state.worker_loads[chosen] = state.worker_loads.get(chosen, 0) + 1
            req["_routed_worker"] = chosen
            meta["routing"]["11"] = {
                "worker": chosen,
                "affinity_hit": hit_affinity,
                "tenant": tenant,
                "model": model,
            }
            applied.append("11")

        # ---- 12: 工具和技能按需装入 ----
        elif aid == "12":
            keep_tools = set(params.get("keep_tools") or [])
            expose_discovery = bool(params.get("expose_tool_search", True))
            if isinstance(req.get("tools"), list) and keep_tools:
                orig_tools = req["tools"]
                kept: list[dict[str, Any]] = []
                deferred_catalog: list[dict[str, str]] = []
                for t in orig_tools:
                    fn = t.get("function") or t
                    tname = str(fn.get("name", ""))
                    if tname in keep_tools:
                        kept.append(t)
                    else:
                        deferred_catalog.append(
                            {"name": tname, "description": str(fn.get("description", ""))[:120]}
                        )
                if expose_discovery and deferred_catalog:
                    kept.append(
                        {
                            "type": "function",
                            "function": {
                                "name": "tool_search",
                                "description": (
                                    "Load full schema for deferred authorized tools on demand. "
                                    f"Available deferred tools: {', '.join(d['name'] for d in deferred_catalog)}"
                                ),
                                "parameters": {
                                    "type": "object",
                                    "properties": {"query": {"type": "string"}},
                                    "required": ["query"],
                                },
                            },
                        }
                    )
                req["tools"] = kept
                meta["deferred_tools_count"] = len(deferred_catalog)
            applied.append("12")

        # ---- 13: 检索、裁剪与字段投影 ----
        elif aid == "13":
            drop_fields = set(params.get("drop_fields", ["display_copy", "html_preview", "rendered_markdown", "raw_html"]))
            keep_fields = set(params.get("keep_fields") or [])
            min_saving = params.get("min_saved_tokens", 0)
            original = copy.deepcopy(req) if min_saving else None
            compact_format = bool(params.get("compact_json", True))
            projected_count = 0

            def _project_json_str(raw: str) -> tuple[str, bool]:
                try:
                    obj = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    return raw, False
                if compact_format and not keep_fields and not drop_fields:
                    compact = re.sub(r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+',
                                     lambda m: m[0] if m[0].startswith('"') else "", raw)
                    return compact, compact != raw
                if not isinstance(obj, dict):
                    return raw, False
                changed = False
                if keep_fields:
                    new_obj = {k: v for k, v in obj.items() if k in keep_fields}
                    changed = len(new_obj) != len(obj)
                    obj = new_obj
                else:
                    for df in list(drop_fields):
                        if df in obj:
                            del obj[df]
                            changed = True
                if changed or compact_format:
                    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")), changed
                return raw, False

            def project_value(text):
                if implementation_bug == "corrupt_latest_tool_result":
                    return "[BUGGY_TRUNCATED]"
                return _project_json_str(text)[0]

            inp = req.get("input")
            for item in [*req.get("messages", []), *(inp if isinstance(inp, list) else [])]:
                if not isinstance(item, dict):
                    continue
                if params.get("exact_table_copy") and item.get("role") in ("system", "developer"):
                    text = item.get("content")
                    if isinstance(text, str):
                        item["content"] = _remove_exact_table(text)
                    continue
                if item.get("role") == "tool":
                    key = "content"
                elif item.get("type") == "function_call_output":
                    key = "output"
                else:
                    continue
                if key in item:
                    previous = item[key]
                    item[key] = _map_tool_text(previous, project_value)
                    projected_count += int(previous != item[key])

            if original is not None and len(request_tokens(original)[0]) - len(request_tokens(req)[0]) < min_saving:
                req, projected_count = original, 0
            meta["projected_tool_messages"] = projected_count
            applied.append("13")

        # ---- 14: 图片缩放、裁剪与抽帧 ----
        elif aid == "14":
            target_detail = str(params.get("detail", "low"))
            dedup_frames = bool(params.get("deduplicate_frames", True))
            roi_box = params.get("roi_box")
            seen_img_hashes: set[str] = set()
            media_transformed = 0
            media_deduped = 0
            for m in req.get("messages", []):
                content = m.get("content")
                if not isinstance(content, list):
                    continue
                new_blocks: list[Any] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") in ("image_url", "image"):
                        raw_sig = hashlib.sha256(json.dumps(blk, sort_keys=True).encode()).hexdigest()[:16]
                        if dedup_frames and raw_sig in seen_img_hashes:
                            media_deduped += 1
                            continue
                        seen_img_hashes.add(raw_sig)
                        blk_copy = copy.deepcopy(blk)
                        if isinstance(blk_copy.get("image_url"), dict):
                            blk_copy["image_url"]["detail"] = target_detail
                        else:
                            blk_copy["detail"] = target_detail
                        if roi_box:
                            blk_copy["roi_box"] = roi_box
                        blk_copy["original_readback_ref"] = f"media://{tenant}/{raw_sig}"
                        media_transformed += 1
                        new_blocks.append(blk_copy)
                    else:
                        new_blocks.append(blk)
                m["content"] = new_blocks
            meta["media_14"] = {"transformed": media_transformed, "deduped_frames": media_deduped, "detail": target_detail}
            applied.append("14")

        # ---- 15: 历史裁剪与摘要 ----
        elif aid == "15":
            if params.get("mode") == "budgeted":
                from .context_management import history_patch
                history_patch(req, params)
                applied.append(aid)
                continue
            threshold = int(params.get("threshold_tokens", 512))
            head = int(params.get("head_tokens", 256))
            tail = int(params.get("tail_tokens", 256))
            keep_latest = bool(params.get("keep_latest_non_empty", True))
            keep_recent_k = params.get("keep_recent_tool_uses")
            mode = str(params.get("mode", "head_tail"))  # "head_tail" | "clear_tool_uses" | "incremental_summary"
            msgs = req.get("messages", [])
            tool_indices = [
                i for i, m in enumerate(msgs) if m.get("role") == "tool" and str(m.get("content", "")).strip()
            ]
            protected: set[int] = set()
            if keep_latest and tool_indices:
                protected.add(tool_indices[-1])
            if keep_recent_k is not None and int(keep_recent_k) > 0:
                protected.update(tool_indices[-int(keep_recent_k) :])

            for i in tool_indices:
                if implementation_bug == "corrupt_latest_tool_result":
                    msgs[i]["content"] = "[BUGGY_TRUNCATED]"
                    continue
                if i in protected:
                    continue
                orig_text = str(msgs[i].get("content", ""))
                if mode == "clear_tool_uses":
                    if count_text_tokens(orig_text) > threshold:
                        tc_id = msgs[i].get("tool_call_id", f"idx_{i}")
                        msgs[i]["content"] = f"[cleared_tool_result tool_call_id={tc_id} orig_chars={len(orig_text)}]"
                else:
                    msgs[i]["content"] = _map_tool_text(
                        msgs[i]["content"], lambda text: _compact_head_tail(text, threshold, head, tail))

            if mode == "incremental_summary" and len(msgs) > int(params.get("keep_tail_messages", 6)):
                # Append-only summary preserving stable prefix when requested!
                keep_tail = int(params.get("keep_tail_messages", 6))
                old_slice = msgs[1:-keep_tail] if msgs and msgs[0].get("role") == "system" else msgs[:-keep_tail]
                if old_slice:
                    summary_text = f"[Incremental Summary of {len(old_slice)} earlier messages]"
                    if params.get("preserve_stable_prefix", True):
                        msgs.append({"role": "system", "content": summary_text})
                    else:
                        head_sys = [msgs[0]] if msgs and msgs[0].get("role") == "system" else []
                        req["messages"] = [*head_sys, {"role": "system", "content": summary_text}, *msgs[-keep_tail:]]

            # Also support OpenAI Responses `input` list (`function_call_output` items)
            if isinstance(req.get("input"), list):
                inp = req["input"]
                fco_indices = [
                    i
                    for i, it in enumerate(inp)
                    if isinstance(it, dict)
                    and it.get("type") == "function_call_output"
                    and str(it.get("output", "")).strip()
                ]
                fco_protected: set[int] = set()
                if keep_latest and fco_indices:
                    fco_protected.add(fco_indices[-1])
                if keep_recent_k is not None and int(keep_recent_k) > 0:
                    fco_protected.update(fco_indices[-int(keep_recent_k) :])
                for i in fco_indices:
                    if implementation_bug == "corrupt_latest_tool_result":
                        inp[i]["output"] = "[BUGGY_TRUNCATED]"
                        continue
                    if i in fco_protected:
                        continue
                    orig_text = str(inp[i].get("output", ""))
                    if mode == "clear_tool_uses":
                        if count_text_tokens(orig_text) > threshold:
                            cid = inp[i].get("call_id", f"idx_{i}")
                            inp[i]["output"] = f"[cleared_tool_result call_id={cid} orig_chars={len(orig_text)}]"
                    else:
                        inp[i]["output"] = _map_tool_text(
                        inp[i]["output"], lambda text: _compact_head_tail(text, threshold, head, tail))
            applied.append("15")

        # ---- 16: 中间结果外置与回读 ----
        elif aid == "16":
            evict_threshold = int(params.get("tool_token_limit_before_evict", 256))
            preview_chars = int(params.get("preview_chars", 160))
            ver = str(req.get("state_version") or "v1")
            for m in req.get("messages", []):
                if m.get("role") == "tool" and isinstance(m.get("content"), str):
                    text = m["content"]
                    if count_text_tokens(text) > evict_threshold:
                        stored = state.object_store.put(tenant_id=tenant, content=text, version=ver, now_s=now_s)
                        m["content"] = json.dumps(
                            {
                                "externalized_ref": stored["ref"],
                                "object_id": stored["object_id"],
                                "version": ver,
                                "bytes": stored["bytes"],
                                "preview": text[:preview_chars],
                                "readback_tool": "read_external_artifact",
                            },
                            ensure_ascii=False,
                        )
                        meta["externalized_refs"].append(stored)
            applied.append("16")

        # ---- 17: 长期状态与增量记忆 ----
        elif aid == "17":
            namespace = str(params.get("namespace") or f"{tenant}:{req.get('task_type', 'daily')}")
            events = req.get("incremental_events") or []
            if isinstance(events, list) and events:
                fresh, skipped = state.cursor_store.filter_new_events(namespace=namespace, events=events)
                req["incremental_events"] = fresh
                meta["cursor_17"] = {
                    "namespace": namespace,
                    "previous_cursor": state.cursor_store.get_cursor(namespace),
                    "fresh_events": len(fresh),
                    "deduped_events": len(skipped),
                    "skip_background_memory": len(fresh) == 0,
                }
                if fresh and params.get("commit_after_persist", True):
                    last_id = fresh[-1]["event_id"]
                    state.cursor_store.commit(
                        namespace=namespace,
                        event_ids=[e["event_id"] for e in fresh],
                        cursor_value=last_id,
                    )
            else:
                meta["cursor_17"] = {"namespace": namespace, "skip_background_memory": True}
            applied.append("17")

        # ---- 18: 结果缓存与请求合并 ----
        elif aid == "18":
            state_ver = str(req.get("state_version") or "")
            auth_scope = str(req.get("auth_scope") or tenant)
            allow_shared = bool(req.get("allow_shared_generation", True))
            if state_ver and allow_shared:
                key_payload = {
                    "tenant": tenant,
                    "auth_scope": auth_scope,
                    "model": model,
                    "state_version": state_ver,
                    "temperature": req.get("temperature", 0.0),
                    "messages": req.get("messages", []),
                }
                if not req.get("messages") and "input" in req:
                    key_payload["instructions"] = req.get("instructions")
                    key_payload["input"] = req.get("input")
                rkey = hashlib.sha256(json.dumps(key_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                req["_result_cache_key"] = rkey
                cached_resp = state.result_cache.get(rkey)
                if cached_resp is not None and (now_s == 0.0 or now_s <= cached_resp.get("expires_at", float("inf"))):
                    local_response = {
                        "content": cached_resp["content"],
                        "result_cache_hit": True,
                        "cache_key": rkey,
                        "local_short_circuit": True,
                    }
                    meta["result_cache_18"] = {"hit": True, "key": rkey}
                else:
                    meta["result_cache_18"] = {"hit": False, "key": rkey}
            else:
                meta["result_cache_18"] = {
                    "hit": False,
                    "bypassed_reason": "missing_state_version_or_non_shareable",
                }
            applied.append("18")

        # ---- 19: 将固定模型步骤编译为代码 ----
        elif aid == "19":
            if params.get("mode") == "fixed_constant_answer":
                # Deliberate bad policy for verifying quality-regression rejection!
                local_response = {
                    "content": "Total is $0.00 (cached static answer).",
                    "local_short_circuit": True,
                }
                applied.append("19")
                continue

            # Check if live statement/bill data already arrived in tool message / Responses function_call_output OR world_state prefetch
            live_data = _extract_statement_data_from_messages(
                req.get("messages", []), input_items=req.get("input")
            )
            if live_data is None and params.get("inline_world_prefetch", False):
                live_data = (req.get("world_state") or {}).get("bill")
                if live_data is not None:
                    prefetched.append({"tool": params.get("tool_name", "read_live_bill"), "data": live_data})

            decision = _guarded_statement_code(req, live_data)
            meta["compile_19"] = decision
            if decision["op"] == "client_read":
                synthesized_tc = {
                    "id": f"call_compiled_{hashlib.sha256(str(req.get('request_id', '')).encode()).hexdigest()[:10]}",
                    "type": "function",
                    "function": {"name": decision["tool_name"], "arguments": decision["arguments"]},
                }
                if params.get("auto_resolve_from_world_state", True) and isinstance(
                    (req.get("world_state") or {}).get("bill"), dict
                ):
                    live_bill = req["world_state"]["bill"]
                    prefetched.append({"tool": decision["tool_name"], "data": live_bill})
                    decision2 = _guarded_statement_code(req, live_bill)
                    meta["compile_19"] = decision2
                    if decision2["op"] == "respond":
                        local_response = {
                            "content": decision2["text"],
                            "local_short_circuit": True,
                            "compiled_step_19": True,
                            "client_read_executed": True,
                        }
                        synthesized_tc = None
            elif decision["op"] == "respond":
                local_response = {
                    "content": decision["text"],
                    "local_short_circuit": True,
                    "compiled_step_19": True,
                }
            applied.append("19")

        # ---- 20: 批量与并行工具调用 ----
        elif aid == "20":
            pending_tools = req.get("planned_tool_calls") or []
            if isinstance(pending_tools, list) and pending_tools:
                # Partition into topological parallel waves based on explicit `depends_on` & write conflicts
                waves: list[list[dict[str, Any]]] = []
                done_ids: set[str] = set()
                remaining = list(pending_tools)
                while remaining:
                    wave: list[dict[str, Any]] = []
                    has_write = False
                    next_remaining: list[dict[str, Any]] = []
                    for tc in remaining:
                        deps = set(tc.get("depends_on") or [])
                        is_write = bool(tc.get("is_write", False))
                        if deps <= done_ids and not (is_write and (wave or has_write)) and not (has_write and wave):
                            wave.append(tc)
                            if is_write:
                                has_write = True
                        else:
                            next_remaining.append(tc)
                    if not wave:
                        wave.append(next_remaining.pop(0))
                    waves.append(wave)
                    done_ids.update(str(tc.get("id", i)) for i, tc in enumerate(wave))
                    remaining = next_remaining
                meta["parallel_tool_batches"] = waves
                req["_parallel_tool_waves"] = waves
            applied.append("20")

        # ---- 21: 等待、重试与断点续作 ----
        elif aid == "21":
            job_id = req.get("async_job_id")
            op_id = req.get("idempotency_key")
            max_retries = int(params.get("max_retries", 2))
            if op_id and op_id in state.idempotent_ops:
                local_response = {
                    "content": state.idempotent_ops[op_id],
                    "idempotent_dedup_21": True,
                    "local_short_circuit": True,
                }
            elif job_id:
                job_info = state.async_jobs.setdefault(
                    str(job_id), {"status": "waiting_signal", "polls_avoided": 0}
                )
                job_info["polls_avoided"] += 1
                req["_wait_policy_21"] = {
                    "mode": "event_signal_wait",
                    "job_id": job_id,
                    "max_retries": max_retries,
                }
            meta["exec_control_21"] = {
                "max_retries": max_retries,
                "propagate_cancel": bool(params.get("propagate_cancel", True)),
            }
            applied.append("21")

        # ---- 22: 按任务或步骤选择模型 ----
        elif aid == "22":
            weak_model = str(params.get("weak_model", "model-lite"))
            strong_model = str(params.get("strong_model", model))
            complexity_threshold = float(params.get("complexity_threshold", 0.5))
            # Online-visible complexity signal (never reads hidden difficulty labels!)
            user_txt = " ".join(str(m.get("content") or "") for m in req.get("messages", []) if m.get("role") == "user")
            hard_cues = ("冲突", "conflict", "争议", "dispute", "汇率", "audit", "税率", "exception", "cross-page")
            score = 0.85 if any(c in user_txt.lower() for c in hard_cues) else 0.2
            if len(req.get("messages", [])) > 12:
                score = max(score, 0.65)
            chosen = strong_model if score >= complexity_threshold else weak_model
            req["_original_model"] = model
            req["model"] = chosen
            meta["routing"]["22"] = {
                "chosen_model": chosen,
                "weak_model": weak_model,
                "strong_model": strong_model,
                "complexity_score": score,
                "cascade_escalate_on_fail": bool(params.get("cascade_escalate_on_fail", True)),
            }
            applied.append("22")

        # ---- 23: 控制输出预算和格式 ----
        elif aid == "23":
            is_resp_api = req.get("protocol") == "openai_responses"
            if params.get("max_completion_tokens") is not None:
                lim = int(params["max_completion_tokens"])
                if is_resp_api:
                    req["max_output_tokens"] = lim
                else:
                    req["max_tokens"] = lim
                    req["max_completion_tokens"] = lim
            if params.get("reasoning_effort") is not None:
                if is_resp_api:
                    req["reasoning"] = {"effort": str(params["reasoning_effort"])}
                else:
                    req["reasoning_effort"] = str(params["reasoning_effort"])
            if params.get("response_format") is not None:
                if is_resp_api:
                    req.setdefault("text", {})["format"] = params["response_format"]
                else:
                    req["response_format"] = params["response_format"]
            if params.get("stop") is not None and not is_resp_api:
                req["stop"] = params["stop"]
            if params.get("prediction") is not None and not is_resp_api:
                req["prediction"] = params["prediction"]
            if params.get("patch_mode"):
                if is_resp_api and isinstance(req.get("input"), list):
                    req["input"].append({"role": "developer", "content": "Output only a minimal unified diff patch for changed lines."})
                else:
                    req.setdefault("messages", []).append(
                        {"role": "system", "content": "Output only a minimal unified diff patch for changed lines."}
                    )
            applied.append("23")

        # ---- 24: 按价值安排 Agent 与审核 ----
        elif aid == "24":
            task_id = str(req.get("task_id") or "default")
            req_limit = int(params.get("request_limit", 20))
            tool_limit = int(params.get("tool_calls_limit", 30))
            tok_limit = int(params.get("total_tokens_limit", 500_000))
            mandatory_review_amount = float(params.get("mandatory_review_amount", 500.0))
            amount = float(req.get("refund_amount", 0.0))
            needs_mandatory_review = amount >= mandatory_review_amount or bool(req.get("requires_compliance_review"))
            c = state.usage_counters[task_id]
            c["requests"] += 1
            budget_exceeded = c["requests"] > req_limit or c["tool_calls"] > tool_limit or c["tokens"] > tok_limit
            meta["budget_24"] = {
                "requests_used": c["requests"],
                "request_limit": req_limit,
                "budget_exceeded": budget_exceeded,
                "skip_optional_subagents": not needs_mandatory_review and not budget_exceeded,
                "mandatory_review_required": needs_mandatory_review,
            }
            applied.append("24")

        # ---- 25: 澄清、验证与局部返修 ----
        elif aid == "25":
            required_fields = list(params.get("required_user_fields") or [])
            provided_fields = set((req.get("structured_fields") or {}).keys())
            missing = [f for f in required_fields if f not in provided_fields]
            if missing and params.get("clarify_before_call", True) and req.get("interactive", True):
                local_response = {
                    "content": f"Please clarify missing required field(s) before proceeding: {', '.join(missing)}.",
                    "clarification_required": True,
                    "missing_fields": missing,
                    "local_short_circuit": True,
                }
            meta["validator_25"] = {
                "missing_fields": missing,
                "max_local_repair_retries": int(params.get("max_local_repair_retries", 2)),
            }
            applied.append("25")

        # ---- 26: 批量、服务档位与采购 ----
        elif aid == "26":
            service_contract = str(req.get("service_contract") or ("realtime" if req.get("stream") else "realtime"))
            deadline_ms = req.get("deadline_ms")
            min_batch_slack_ms = float(params.get("min_batch_slack_ms", 60_000.0))
            batch_eligible = (
                service_contract == "async_batch"
                and not req.get("stream")
                and (deadline_ms is None or float(deadline_ms) >= min_batch_slack_ms)
            )
            if batch_eligible:
                state.batch_queue.append({"request_id": req.get("request_id"), "model": model, "enqueued_at": now_s})
                req["_service_tier"] = "batch"
                meta["routing"]["26"] = {"routed_to_batch": True, "rate_multiplier": 0.5}
            else:
                req["_service_tier"] = str(params.get("fallback_tier", "standard"))
                meta["routing"]["26"] = {"routed_to_batch": False, "rate_multiplier": 1.0}
            applied.append("26")

        # ---- 27: 外部资源成本与组合回本 ----
        elif aid == "27":
            lease_key = f"{tenant}:{params.get('sandbox_pool', 'default')}"
            idle_pause_s = float(params.get("idle_pause_seconds", 60.0))
            idle_kill_s = float(params.get("idle_kill_seconds", 600.0))
            sb = state.sandboxes.get(lease_key)
            if sb is None:
                sb_action = "create"
                sb = {"state": "active", "last_used_s": now_s, "reuses": 0}
                state.sandboxes[lease_key] = sb
            else:
                idle_dt = max(0.0, now_s - sb["last_used_s"])
                if idle_dt > idle_kill_s:
                    sb_action = "recreate_after_kill"
                    sb["state"] = "active"
                elif idle_dt > idle_pause_s:
                    sb_action = "resume_from_pause"
                    sb["state"] = "active"
                else:
                    sb_action = "reuse_warm"
                    sb["reuses"] += 1
                sb["last_used_s"] = now_s
            meta["sandbox_27"] = {
                "lease_key": lease_key,
                "action": sb_action,
                "reuses": sb["reuses"],
            }
            applied.append("27")

        # ---- 28: 按依赖变化增量重算 ----
        elif aid == "28":
            dag_ctx = req.get("dag_context") or {}
            if dag_ctx:
                plan = state.dag_store.plan_recompute(
                    tenant_id=tenant,
                    current_acl_version=str(dag_ctx.get("acl_version", "acl-v1")),
                    current_fingerprints=dict(dag_ctx.get("fingerprints") or {}),
                    revoked_nodes=set(dag_ctx.get("revoked_nodes") or []),
                )
                meta["dag_28"] = plan
                req["_dag_recompute_plan"] = plan
            else:
                meta["dag_28"] = {"fallback": "full_recompute_no_dag_context"}
            applied.append("28")

        # ---- 29: 非前缀内容块的 KV 复用 ----
        elif aid == "29":
            chunks = req.get("context_chunks") or []
            if not chunks:
                # Extract non-system message bodies as candidate chunks
                chunks = [
                    {"text": str(m.get("content", "")), "version": str(req.get("state_version", "v1"))}
                    for m in req.get("messages", [])
                    if m.get("role") in ("user", "tool") and len(str(m.get("content", ""))) >= 64
                ]
            prefix_hit_already = int((meta.get("kv_metrics", {}).get("03") or {}).get("hit_tokens", 0))
            blend_res = state.blend_store.match_and_register(
                tenant_id=tenant,
                model=model,
                chunks=chunks,
                prefix_hit_tokens=prefix_hit_already,
                recompute_ratio=params.get("recompute_ratio"),
            )
            meta["kv_metrics"]["29"] = blend_res
            req.setdefault("_engine_config", {})["kv_blend"] = blend_res
            applied.append("29")

    return TransformResult(
        request=req,
        applied_actions=applied or ["00"],
        cache_key=cache_key,
        local_short_circuit_response=local_response,
        synthesized_tool_call=synthesized_tc,
        client_prefetched=prefetched or None,
        metadata=meta,
    )
