import io
import json
import zipfile

import pytest

from agent_cost_layer.actions import apply_ordered_actions
from agent_cost_layer.cli import main_run
from agent_cost_layer.proxy import ActiveLayerPolicy
from agent_cost_layer.projections import project, import_features, actions_for
from agent_cost_layer.public_traces import decode_task, load_question
from agent_cost_layer.session_cache import replay
from agent_cost_layer.util import digest
from test_multi_agent_batch import run, Decisions, sdk


def session_config(options=("5m", "1h", "direct")):
    meter = dict(options=list(options), prefix="system_text", clock="explicit arrivals in seconds",
                 rates={"direct":100, "read":10, "5m":125, "1h":200})
    return dict(prefix_meter=meter, evaluation_target="paired")


def requests(classes):
    rows = []
    for cls, times in classes.items():
        for idx, at in enumerate(times):
            rows.append(dict(task_id=cls, request_id=f"{cls}-{idx}", session_class=cls, model="fixture",
                             business_time_s=at, timestamp=idx, duration_ms=8,
                             input=[dict(role="system", content="账单"), dict(role="user", content=str(idx))],
                             response_text="ok"))
    return rows


async def test_business_clock_class_policy_and_actual_build(tmp_path):
    rows = requests(dict(fast=[0,120], rare=[0], slow=[0,1200,2400]))
    gateway = Decisions()
    orch, out = await run(tmp_path, rows, session_config(), gateway)
    assert out["outcome"] == "batch_reviewed", out
    rec = out["result"]["payload"]
    assert rec["quality"]["input_checks"] == {"unchanged":3}
    assert rec["cost"]["baseline"] == 6*(135+125+375)
    assert rec["cost"]["candidate"] == 6*(135+100+220)
    assert rec["cost"]["units"] == "virtual_prefix_units"
    assert rec["cost"]["marginal"]["by_class_vs_best_uniform"] > 0
    assert rec["measured_saving"] is rec["quality_delta"] is None
    assert not rec["deployable"] and rec["choice"] == "test_only"
    assert rec["plan"] == gateway.selected == "00|session/by_class"
    assert [a["action_id"] for a in rec["ordered_actions"]] == ["03","10"]
    for cls, choice in (("rare","direct"),("fast","5m"),("slow","1h")):
        body = dict(session_class=cls)
        result = apply_ordered_actions(body, rec["ordered_actions"])
        assert result.request == body and result.metadata["session_cache"] == choice
    for cls, caps in (("new", {}), ("slow", {"explicit_cache_ttl":"unsupported"}),
                      ("rare", {"prefix_cache_control":"unsupported"})):
        assert apply_ordered_actions({"session_class":cls}, rec["ordered_actions"],
                                     available_capabilities=caps).fallback_to_passthrough
    assert orch.approved("decision_hub") and not orch.approved("builder_release")
    policy = ActiveLayerPolicy.from_reviewed_trial(tmp_path)
    assert policy.ordered_actions == rec["ordered_actions"]
    target = orch.workspace.resolve("/agents/decision_hub/work/recommendation.json")
    target.write_text(json.dumps(dict(rec, choice="keep_baseline")))
    with pytest.raises(ValueError, match="approved offline trial"):
        ActiveLayerPolicy.from_reviewed_trial(tmp_path)


async def test_ttl_only_meter_does_not_offer_unauthorized_bypass(tmp_path):
    rows = requests(dict(a=[0,1200], b=[0,120]))
    _, out = await run(tmp_path, rows, session_config(("5m","1h")))
    assert out["outcome"] == "batch_reviewed", out
    assert out["result"]["payload"]["cost"]["candidate"] == 6*(210+135)
    meta = [dict(scope={"batch":True},deployment={"capabilities":{"explicit_cache_ttl":"unsupported"}})]
    _, out = await run(tmp_path/"unsupported",rows,session_config(("5m","1h")),meta=meta)
    assert out["outcome"] == "keep_baseline_not_profitable"


def test_idle_expiry_and_isolation():
    window = dict(arrivals=[[0,0,6],[299,0,6],[598,0,6],[898,0,6],[899,1,6]])
    assert replay(window,"5m")["read"] == 12
    rows = requests(dict(a=[0,2]))
    rows[1]["tenant_id"] = "other"
    w = project(rows,session_config(),None)["tasks"][0]["window"]
    assert replay(w, "5m")["read"] == 0
    assert replay(w, "direct")["ordinary"] == 12


async def test_missing_business_time_never_uses_transport_clock(tmp_path):
    rows = requests(dict(a=[0,None]))
    orch, out = await run(tmp_path,rows,session_config())
    assert out["outcome"] == "blocked_missing_inputs", out
    assert not orch.approved("builder_test")
    raw = sdk()
    for r in raw:
        r.pop("timestamp")
        r["messages"] = r["messages"][:1]
    _, out = await run(tmp_path/"plain",raw)
    assert out["outcome"] == "blocked_missing_inputs", out


def test_features_bind_meter_and_reject_missing_arrivals():
    cfg = session_config()
    data = project(requests(dict(a=[0,2])),cfg,None)
    with pytest.raises(ValueError, match="configured"):
        import_features(None,data,session_config(("5m","1h")),None)
    data["tasks"][0]["window"]["arrivals"].pop()
    data["fingerprint"] = digest(data["tasks"])
    with pytest.raises(ValueError, match="clock coverage"):
        import_features(None,data,cfg,None)


async def test_changed_candidate_requires_evaluation_and_retains_ablation(tmp_path):
    rows = requests(dict(a=[0,1,2,3]))
    records = json.dumps([dict(k=i, value="data" * 10) for i in range(90)])
    for i, row in enumerate(rows):
        row["input"][1]["content"] = f"Question {i}\nTable\n{records}"
    orch, out = await run(tmp_path,rows,dict(evaluation_target="paired",allow_layout=True,baseline_cache_disabled=True))
    assert out["outcome"] == "batch_reviewed", out
    rec = out["result"]["payload"]
    assert ActiveLayerPolicy.from_reviewed_trial(tmp_path).ordered_actions == rec["ordered_actions"]
    assert rec["input_changed"] and rec["requires_task_run"]
    assert rec["quality"]["quality_verdict"] == "needs_task_run"
    assert rec["plan"].startswith("09|") and rec["cost"]["marginal"]["09"] > 0
    assert rec["cost"]["marginal"]["cache_bundle"] > 0 and rec["quality_delta"] is None
    assert not rec["deployable"] and not orch.approved("builder_release")


def test_table_must_be_exact_and_opted_in():
    def body(extra):
        obj = {"records":[["x","1"]],"html":extra+"<table><tr><th>x</th><td>1</td></tr></table>"}
        return {"input":[dict(role="system",content="data "+json.dumps(obj,separators=(",",":")))]}
    default = actions_for("13","cold")
    enabled = actions_for("13","cold",True)
    assert apply_ordered_actions(body(""), default).request == body("")
    assert "html" not in apply_ordered_actions(body(""), enabled).request["input"][0]["content"]
    assert apply_ordered_actions(body("notice"), enabled).request == body("notice")


def events():
    return [dict(event="client",config=dict(session="regular_20min")),
            dict(event="virtual_cache",minute=999,rate=0,ttl=0,key="secret"),
            dict(event="request",ms=1,payload={"model":"m","input":[dict(role="system",content="s"),
                 dict(role="user",content="u")],"headers":{"auth":"secret"}}),
            dict(event="response",ms=3,payload={"output":[],"usage":{"secret":42}})]


def test_public_decode_ignores_receipts_and_only_counts_scoped_repeats():
    ev = events()*2
    contract = {"virtual_per_prefix_byte":{"uncached":100,"write5":125,"write60":200,"read":10}}
    reads = [dict(event="context",config={"snapshot":"a"}),dict(event="read",fields=["k"])]
    rows, _ = decode_task(ev+reads*2, "task", contract)
    assert rows[1]["business_time_s"] == 1200
    assert "secret" not in json.dumps(rows) and "18" in rows[0]["host_signals"]
    assert rows == decode_task([e for e in ev if e["event"]!="virtual_cache"]+reads*2, "task", contract)[0]
    assert "18" not in decode_task(ev+reads+[dict(event="read",fields=["x"])],"task",contract)[0][0]["host_signals"]


def test_public_cli_runs_single_blind_slot_without_curator_files(tmp_path,monkeypatch,capsys):
    path = tmp_path/"public.zip"
    inner = io.BytesIO()
    with zipfile.ZipFile(inner,"w") as q:
        for i in range(24):
            q.writestr(f"train/{i}/raw.jsonl","\n".join(map(json.dumps,events())))
        q.writestr("val/01/trace.jsonl","not public")
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("Q001.zip",inner.getvalue())
    with pytest.raises(ValueError):
        load_question(path,"../Q001")
    monkeypatch.setattr("sys.argv",["cost-layer-run","--public-pack",str(path),"--question","Q001",
                                  "--run-dir",str(tmp_path/"run"),"--mode","deterministic"])
    main_run()
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "keep_baseline_no_opportunity"
    assert report["budgets"]["model_calls_used"] == 0
