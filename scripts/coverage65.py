"""Post-evaluation diagnostics only. No reference data enters search or the business process."""

import argparse
import csv
import json
from pathlib import Path


def coverage(report, reference):
    questions = report["questions"]
    ids = {q["slot"] for q in questions}
    if not ids or len(ids) != len(questions) or ids != reference.keys():
        raise ValueError("Reference and evaluation slots must match one-to-one")
    rows = []
    baseline = effective = 0
    for q in questions:
        slot = q["slot"]
        before, after = reference[slot]
        a, b = q["baseline"]["total_tokens"], q["candidate"]["total_tokens"]
        if min(before, a) <= 0 or min(after, b) < 0:
            raise ValueError("Missing or invalid token totals")
        tested = q["trial"]
        executed = tested and q["joint_cases"] > 0
        accepted = q["acceptance"]["decision"] == "eligible"
        if accepted and (not executed or q["regressions"]):
            raise ValueError("Invalid acceptance evidence")
        baseline += a
        effective += b if accepted else a
        rows.append(dict(
            slot=slot, reference_reduced=after < before, tested=tested, executed=executed,
            raw_saving=1-b/a if tested else None, decision=q["acceptance"]["decision"],
            effective_saving=1-b/a if accepted else 0,
            recovered=accepted and b < a,
        ))
    available = [r for r in rows if r["reference_reduced"]]
    recovered = sum(r["recovered"] for r in available)
    return dict(
        mode=report["mode"], questions=len(rows), reference_reduced=len(available),
        submitted=sum(r["tested"] for r in available),
        executed=sum(r["executed"] for r in available), recovered=recovered,
        coverage=recovered / len(available) if available else None,
        recovered_outside_reference=sum(r["recovered"] for r in rows if not r["reference_reduced"]),
        effective_raw_saving=1-effective/baseline, rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("reference_csv", type=Path)
    args = parser.parse_args()
    ref = {}
    with args.reference_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["题号"]
            if key in ref:
                raise ValueError("Duplicate reference slot")
            ref[key] = int(row["建题直连原始Token"]), int(row["建题参考原始Token"])
    print(json.dumps(coverage(json.loads(args.report.read_text()), ref), indent=2))
