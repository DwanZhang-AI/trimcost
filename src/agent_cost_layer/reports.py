"""Review report DAG loader, digest integrity verification, and anti-hiding independent report checks.

- Recursive DAG loading with cycle detection and path-scope confinement.
- Every referenced report and evidence file must exist.
- `check_independent_reports` guarantees independent reports cannot be tampered with and that
  earlier failed independent checks cannot be hidden in summary reports.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Iterable

from .contracts import validate_review_report
from .permissions import Workspace, normalize_virtual_path
from .util import digest


class PathScope:
    """Fast ancestor-prefix check for allowed virtual paths."""

    def __init__(self, roots: Iterable[str]):
        self._roots = frozenset(PurePosixPath(normalize_virtual_path(r)).parts for r in roots)

    def __contains__(self, path: str) -> bool:
        p = PurePosixPath(normalize_virtual_path(path))
        parts = p.parts
        minimum = 1 if p.anchor else 0
        return any(parts[:length] in self._roots for length in range(len(parts), minimum - 1, -1))


def within(path: str, roots: PathScope | Iterable[str]) -> bool:
    if isinstance(roots, PathScope):
        return path in roots
    p = PurePosixPath(normalize_virtual_path(path))
    return any(p == PurePosixPath(r) or p.is_relative_to(r) for r in roots)


@dataclass
class ReviewReportGraph:
    path: str
    data: dict[str, Any]
    reports: dict[str, dict[str, Any]]
    evidence: set[str]

    @property
    def files(self) -> set[str]:
        return set(self.reports) | self.evidence

    @property
    def message(self) -> dict[str, Any]:
        return {
            "report": self.path,
            "status": self.data["status"],
            "passed": self.data["passed"],
            "review_status": self.data["review_status"],
            "review_stage": self.data["review_stage"],
        }


def load_report(
    workspace: Workspace,
    path: str,
    *,
    root: str,
    allowed: Iterable[str] | None = None,
) -> ReviewReportGraph:
    """Load and validate a review.v2 report and its complete recursive DAG of sub-reports and evidence."""
    root_prefix = normalize_virtual_path(root).rstrip("/") + "/"
    start_path = normalize_virtual_path(path, root_prefix)
    scope = PathScope(allowed) if allowed is not None else None

    reports: dict[str, dict[str, Any]] = {}
    evidence: set[str] = set()
    visiting: set[str] = set()

    def check_path(value: str) -> str:
        norm = normalize_virtual_path(value)
        if scope is not None and not within(norm, scope):
            raise ValueError(
                f"{norm} is outside allowed review scope ({root}). "
                "Save new evidence inside the review directory or cite whitelisted inputs."
            )
        return norm

    def visit(current: str) -> None:
        current = check_path(current)
        if current in visiting:
            raise ValueError(f"Circular review report reference detected: {current}")
        if current in reports:
            return
        visiting.add(current)
        if not workspace.is_file(current):
            raise ValueError(f"Expected existing review report file: {current}")
        report = validate_review_report(workspace.read_json(current))
        for link in report.get("reports", []):
            visit(check_path(link))
        for ev in report.get("evidence", []):
            ev_norm = check_path(ev)
            if not workspace.exists(ev_norm):
                raise ValueError(f"Cited evidence path does not exist: {ev_norm}")
            evidence.add(ev_norm)
        reports[current] = report
        visiting.remove(current)

    visit(start_path)
    return ReviewReportGraph(start_path, reports[start_path], reports, evidence)


def reference_fingerprints(workspace: Workspace, paths: Iterable[str]) -> dict[str, str]:
    return {p: workspace.path_fingerprint(p) for p in sorted(set(paths))}


def check_independent_reports(
    reviewer_role: str,
    graph: ReviewReportGraph,
    requests: list[dict[str, Any]],
) -> None:
    """Verify every applicable independent check is cited, untampered, and unhidden.

    - All independent checks for the current delivery must be cited in `graph.reports`.
    - Each cited independent report's canonical digest must match what was returned by the sandbox.
    - If an earlier independent review failed (or initialization failed), it cannot be omitted:
      either a later independent review on the same scope passed, or a documented recheck with
      independent evidence explicitly cites the failed report and explains the verified fix.
    """
    if not requests:
        raise ValueError(f"{reviewer_role} requires at least one completed independent review")

    applicable = requests if reviewer_role == "quality_review" else requests[-1:]
    for idx, req in enumerate(applicable):
        res = req["result"]
        iso_path = res["report"]
        missing = {req["shared_report"], iso_path} - set(graph.reports.keys())
        if missing:
            for later in applicable[idx + 1 :]:
                for link in (later["shared_report"], later["result"]["report"]):
                    if link not in graph.reports:
                        missing.add(link)
            raise ValueError(
                "Summary report must cite all applicable shared & independent reports; missing: "
                + ", ".join(sorted(missing))
            )
        if digest(graph.reports[iso_path]) != req["report_digest"]:
            raise ValueError(f"Independent review report was tampered after transfer: {iso_path}")
        if res["passed"]:
            continue

        # Failed independent report handling (strictly forbidding silent omission!)
        if reviewer_role in ("builder_review", "optimizer_review"):
            raise ValueError(f"Latest independent review for {reviewer_role} did not pass: {iso_path}")

        later_passes = {
            later["result"]["report"]
            for later in applicable[idx + 1 :]
            if later["result"]["passed"]
        }
        if (req.get("initialization_failed") or res["status"] == "unfinished") and not later_passes:
            raise ValueError(
                f"Unfinished or initialization-failed independent check must be rerun to pass: {iso_path}"
            )
        rechecked = False
        for rep in graph.reports.values():
            refs = rep.get("reports", [])
            if not rep["passed"] or iso_path not in refs:
                continue
            non_report_evidence = set(rep.get("evidence", [])) - set(graph.reports.keys())
            if non_report_evidence or later_passes.intersection(refs):
                rechecked = True
                break
        if not rechecked:
            raise ValueError(
                f"Earlier failed independent report {iso_path} was not rechecked with new evidence"
            )
