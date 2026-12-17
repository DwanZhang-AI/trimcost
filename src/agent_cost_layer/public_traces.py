"""Participant-side input only. No curator files, cost receipts, labels or reference implementations."""
from __future__ import annotations

from collections import Counter
import io
import json
import re
from zipfile import ZipFile

from .util import canonical_json

# Public session names describe the schedule. These intervals are explicit scenario assumptions,
# not arrival timestamps inferred from model latencies or charge events.
INTERVAL_S = {"regular_20min": 1200, "scheduled_20min": 1200,
              "live": 120, "interactive": 120, "recurring": 120}


def host_signals(events):
    """Return only action IDs backed by events. These leads require host-level paired tests."""
    hits = set()
    config = {}
    reads, starts = Counter(), Counter()
    kinds = Counter()
    for e in events:
        kind = e.get("event")
        kinds[kind] += 1
        if kind in ("context", "client"):
            config.update(e.get("config") or {})
            if e.get("previous") and not config.get("archive_required", True):
                hits.add("15")
        elif kind == "read":
            if e.get("fields") and config.get("snapshot"):
                reads[canonical_json([config["snapshot"], e["fields"]])] += 1
            if e.get("catalog") and len(e["catalog"]) > 1 and e.get("tool"):
                hits.add("12")
        elif kind in ("start", "backend_start") and e.get("key") is not None:
            starts[canonical_json([e["key"], e.get("ver")])] += 1
        elif kind == "final" and config.get("receipt") == "standard" and len(str(e.get("text", "")).splitlines()) > 1:
            hits.add("23")
        elif kind in ("rejected", "repair") or (kind == "parser" and e.get("valid") is False):
            hits.add("23")
    if max([0, *reads.values(), *starts.values()]) > 1:
        hits.add("18")
    if config.get("independent") is True and config.get("multi_get") and kinds["read"] > 1:
        hits.add("20")
    if config.get("selected") and config.get("authorized") and kinds["read"] and kinds["request"] > 1:
        hits.add("19")
    if kinds["poll"] > 1:
        hits.add("21")
    return sorted(hits)


def session_info(events, contract):
    """Use visible metadata only. Never import actual hits, writes, timestamps from charges or usage."""
    for e in events:
        if e.get("event") == "window" and e.get("simulated") is True:
            raw = e["rate_per_byte"]
            rates = dict(direct=raw["direct"], read=raw["read"])
            rates.update({"5m": raw["5m_write"], "1h": raw["60m_write"]})
            caps = contract.get("capability", "").lower()
            opts = ["5m"]
            if "write or direct" in caps:
                opts.append("direct")
            if "sixty minute" in caps:
                opts.append("1h")
            return e["mode"], ("system_text", rates, opts)
        if e.get("event") == "client" and contract.get("virtual_per_prefix_byte"):
            cls = e["config"].get("session")
            if cls and cls != "normal":
                raw = contract["virtual_per_prefix_byte"]
                rates = {"direct":raw["uncached"], "read":raw["read"], "5m":raw["write5"], "1h":raw["write60"]}
                return cls, ("before_last_input", rates, ["5m", "1h", "direct"])
    return None, None


def decode_task(events, tid, contract, *, replay=None,http_only=False):
    cls, meter = (None,None) if http_only else session_info(events, contract)
    rows = []
    for pos, event in enumerate(events):
        if event.get("event") == "request":
            if pos + 1 >= len(events) or events[pos+1].get("event") != "response":
                raise ValueError(f"{tid}: unpaired request")
            reply = events[pos+1]
            req, resp = event["payload"], reply["payload"]
            timing = dict(timestamp=event["ms"]/1000, end_timestamp=reply["ms"]/1000)
        elif "request" in event and "response" in event:
            req, resp = event["request"], event["response"]
            timing = {}
        else:
            continue
        if replay is not None:
            # Keep the original generation options locally, outside all agent workspaces.
            body = {k: req[k] for k in ("model", "input", "instructions", "tools", "thinking",
                    "max_output_tokens", "temperature", "top_p", "text", "prompt_cache_key") if k in req}
            replay.setdefault(tid, []).append((body, resp["output"]))
        if cls:
            interval = INTERVAL_S.get(cls)
            at = 0 if not rows else len(rows)*interval if interval else None
            timing = dict(session_class=cls, business_time_s=at, timestamp=at, end_timestamp=at)
        data = {k:req[k] for k in ("input", "model", "instructions", "tools", "tenant_id", "deployment_id",
                                    "prompt_cache_key", "isolation_domain") if k in req}
        rows.append(dict(task_id=tid, request_id=f"{tid}-{len(rows)+1}", protocol="openai_responses",
                         endpoint="/v1/responses", request_source="sdk_envelope", **data, **timing,
                         assistant_output=dict(role="assistant", content=resp["output"])))
    if not rows:
        raise ValueError(f"{tid}: no requests")
    rows[0]["host_signals"] = host_signals(events)
    return rows, meter


def load_question(archive, question, *, replay=None,http_only=False):
    """Open a single blind slot as a raw batch. Never extract or open a hidden path."""
    if not re.fullmatch(r"Q[0-9]{3}", question or ""):
        raise ValueError("Supply a blind question number, e.g. Q001")
    with ZipFile(archive) as bundle:
        payload = bundle.read(question + ".zip")
    rows = []
    with ZipFile(io.BytesIO(payload)) as q:
        contract = {}
        for filename in ("contract.json", "capability.json"):
            if filename in q.namelist():
                contract = json.loads(q.read(filename))
                break
        names = sorted(n for n in q.namelist() if n.startswith(("train/", "train-")) and n.endswith(".jsonl"))
        if len(names) != 24 or len(set(names)) != 24:
            raise ValueError("Expected 24 distinct public trace files")
        for index, name in enumerate(names):
            events = [json.loads(s) for s in q.read(name).splitlines() if s.strip()]
            requests, spec = decode_task(events, f"task{index+1:02d}", contract, replay=replay,http_only=http_only)
            if not index:
                meter = spec
            if spec != meter:
                raise ValueError("Inconsistent session contracts within one batch")
            rows.extend(requests)
    caps = contract.get("capabilities") or []
    config = dict(evaluation_target="paired", allow_layout="request layout" in caps,
                  allow_table_projection="request projection" in caps)
    meta = None
    if meter:
        prefix, rates, options = meter
        config["prefix_meter"] = dict(prefix=prefix, rates=rates, options=options,
           clock="Scenario from public session class: 20min schedules, 2min interactive/live/recurring. "
                 "5m baseline. Uncached rate assumes direct is available unless the contract restricts it.")
        meta = [dict(scope={"batch":True}, deployment={"capabilities":{
                "prefix_cache_control":"supported", "explicit_cache_ttl":"supported" if "1h" in options else "unsupported"}})]
    return rows, config, meta
