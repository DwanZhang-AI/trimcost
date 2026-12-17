"""Tests for Star-Hub topology (allowed_peer), durable SQLite State, single-writer & filesystem isolation."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent_cost_layer.permissions import IsolatedSandbox, Workspace, role_filesystem
from agent_cost_layer.state import HUB, PRODUCERS, REVIEWERS, State, allowed_peer


def test_allowed_peer_strict_star_hub_topology():
    # Hub can dispatch all 4 producers and its own decision_review
    for prod in PRODUCERS:
        assert allowed_peer(HUB, prod) is True
        # Producers CANNOT dispatch other producers directly!
        for other in PRODUCERS:
            assert allowed_peer(prod, other) is False
        # Producers CAN dispatch their paired reviewer only
        assert allowed_peer(prod, REVIEWERS[prod]) is True
        for other_owner, other_rev in REVIEWERS.items():
            if other_owner != prod:
                assert allowed_peer(prod, other_rev) is False

    assert allowed_peer(HUB, "decision_review") is True
    assert allowed_peer("decision_review", HUB) is False
    # Tier-2 isolated reviewers only callable by their corresponding shared reviewer
    assert allowed_peer("builder_review", "builder_review_isolated") is True
    assert allowed_peer("quality_review", "quality_review_isolated") is True
    assert allowed_peer("optimizer_review", "optimizer_review_isolated") is True
    assert allowed_peer("builder", "builder_review_isolated") is False
    assert allowed_peer("trace_review", "trace_review_isolated") is False


def test_state_rejects_topology_violation_and_single_writer_and_double_send_peer(tmp_path: Path):
    st = State(tmp_path / "state.sqlite3")
    try:
        # Topology violation: optimizer cannot dispatch builder
        with pytest.raises(PermissionError, match="Topology violation"):
            st.dispatch("optimizer", "builder", "build now", "ck-1")

        # Valid dispatch from runtime -> decision_hub
        r_hub = st.dispatch("runtime", HUB, "start", "ck-root")
        st.begin(HUB, r_hub["id"], turn_id="t-1")
        st.set_thread(HUB, "th-hub")

        # Max 1 workflow.send_peer per model reply!
        r1 = st.dispatch(
            HUB,
            "optimizer",
            "opt-1",
            "ck-opt-1",
            tool_call={"tool": "send_peer", "threadId": "th-hub", "turnId": "t-1", "callId": "c1", "reply_id": "rep-1"},
        )
        assert st.agent(HUB)["status"] == "waiting"

        # Single-writer mutex: cannot dispatch optimizer again while already queued/running
        with pytest.raises(ValueError, match="already has active work"):
            st.dispatch(HUB, "optimizer", "opt-2", "ck-opt-2")

        # Complete optimizer and return tool to Hub
        st.begin("optimizer", r1["id"])
        st.finish(r1["id"], {"status": "completed"})
        st.return_tool(r1["id"])
        assert st.agent(HUB)["status"] == "running"

        # Same reply_id cannot invoke send_peer a second time!
        with pytest.raises(ValueError, match="At most one workflow.send_peer"):
            st.dispatch(
                HUB,
                "builder",
                "b1",
                "ck-b1",
                tool_call={"tool": "send_peer", "threadId": "th-hub", "turnId": "t-1", "callId": "c2", "reply_id": "rep-1"},
            )

        # Idempotent call_key with changed args rejected!
        with pytest.raises(ValueError, match="changed its arguments"):
            st.dispatch(HUB, "optimizer", "DIFFERENT_MESSAGE", "ck-opt-1")
    finally:
        st.close()


def test_state_input_writers_defers_review_while_upstream_active(tmp_path: Path):
    st = State(tmp_path / "state.sqlite3")
    try:
        r_hub = st.dispatch("runtime", HUB, "start", "ck-root")
        st.begin(HUB, r_hub["id"])
        # Suppose trace_analyst is still active (queued), while builder requests review
        r_ta = st.dispatch(HUB, "trace_analyst", "scan", "ck-ta")
        assert r_ta["status"] == "queued"
        r_rev = st.dispatch("runtime", "optimizer_review", "check", "ck-rev")
        writers = st.input_writers(r_rev, ["optimizer", "trace_analyst"])
        assert writers == ["trace_analyst"]
    finally:
        st.close()


def test_filesystem_isolation_blocks_peer_writes_traversal_and_symlinks(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    ws.write_json_system("/agents/optimizer/work/candidate.json", {"ok": True})

    opt_scoped = ws.scoped(role_filesystem("optimizer"))
    bld_scoped = ws.scoped(role_filesystem("builder"))

    # Builder can read optimizer's work, but CANNOT write into optimizer's work or INSTRUCTION.md!
    assert bld_scoped.read_json("/agents/optimizer/work/candidate.json") == {"ok": True}
    with pytest.raises(PermissionError):
        bld_scoped.write_json("/agents/optimizer/work/candidate.json", {"hacked": True})
    with pytest.raises(PermissionError):
        bld_scoped.write_bytes("/agents/builder/INSTRUCTION.md", b"override")

    # Path traversal blocked
    with pytest.raises(ValueError, match="without parent traversal"):
        opt_scoped.read_bytes("/agents/optimizer/work/../../input/meta.json")

    # Reviewer cannot modify transferred independent review artifacts after handback
    rev_scoped = ws.scoped(role_filesystem("builder_review"))
    with pytest.raises(PermissionError):
        rev_scoped.write_json("/agents/builder_review/work/independent/req-1/report.json", {"tampered": True})

    # Symlink inside formal workspace rejected by inventory
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    os.symlink(outside, ws.resolve("/agents/optimizer/work") / "leak.txt")
    with pytest.raises(PermissionError, match="Symlinks are forbidden"):
        ws.inventory("/agents/optimizer/work")


def test_isolated_sandbox_detects_input_mutation_and_verifies_transfer_sha256(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    ws.write_json_system("/agents/builder/work/build_manifest.json", {"build_id": "b-1"})
    ws.write_json_system("/agents/builder/records/internal_secret.json", {"draft": True})

    sb = IsolatedSandbox(
        ws,
        "builder_review",
        "req-iso-1",
        ["/agents/builder/work/build_manifest.json"],
    )
    try:
        # Internal builder draft was NOT copied into clean sandbox!
        assert not sb.scoped.exists("/agents/builder/records/internal_secret.json")
        # Isolated reviewer can write under its review_root
        rep_path = f"{sb.review_root}/report.json"
        sb.scoped.write_json(rep_path, {"ok": True})
        # If isolated reviewer mutates a copied input and tries to cite it, transfer_back rejects!
        sb.workspace.write_json_system("/agents/builder/work/build_manifest.json", {"build_id": "MUTATED"})
        with pytest.raises(ValueError, match="changed inside isolated sandbox"):
            sb.transfer_back({rep_path, "/agents/builder/work/build_manifest.json"})
        # Clean transfer of newly created report succeeds with SHA-256 verification
        transferred = sb.transfer_back({rep_path})
        assert transferred == [rep_path]
        assert ws.read_json(rep_path) == {"ok": True}
    finally:
        sb.close()
