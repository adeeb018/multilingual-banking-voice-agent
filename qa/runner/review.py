"""Apply attributable human review to blocked assertions in an immutable run report."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ReviewedObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: str
    field: str
    observed: bool | int | str
    evidence: str = Field(min_length=1)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    report_sha256: str
    reviewer: str = Field(min_length=1)
    observations: list[ReviewedObservation]


def apply_review(report_bytes: bytes, review: Review) -> dict:
    if hashlib.sha256(report_bytes).hexdigest() != review.report_sha256:
        raise ValueError("Review references a different report revision.")
    report = json.loads(report_bytes)
    cases = {case["case_id"]: case for case in report["cases"]}
    for item in review.observations:
        case = cases.get(item.case_id)
        if not case:
            raise ValueError(f"Unknown case {item.case_id}.")
        assertion = next((a for a in case["assertions"] if a["field"] == item.field), None)
        if not assertion or assertion["status"] != "blocked":
            raise ValueError(f"{item.case_id}: {item.field} has no missing observation to review.")
        expected = assertion["expected"]
        if isinstance(expected, list):
            if not all(type(value) is type(item.observed) for value in expected):
                raise ValueError(f"{item.case_id}: observation type mismatch.")
            matches = item.observed in expected
        else:
            if type(expected) is not type(item.observed):
                raise ValueError(f"{item.case_id}: observation type mismatch.")
            matches = item.observed == expected
        assertion["observed"] = item.observed
        assertion["status"] = "passed" if matches else "failed"
        assertion["review_evidence"] = item.evidence
    for case in report["cases"]:
        if case["status"] == "skipped":
            continue
        statuses = {a["status"] for a in case["assertions"]}
        replay_status = (case.get("replay") or {}).get("status")
        if "failed" in statuses or replay_status == "failed":
            case["status"] = "failed"
        elif "blocked" in statuses or replay_status == "blocked":
            case["status"] = "blocked"
        else:
            case["status"] = "passed"
    counts = Counter(case["status"] for case in report["cases"])
    report["counts"] = {status: counts[status] for status in ("passed", "failed", "blocked", "skipped")}
    report["review"] = {"reviewer": review.reviewer, "source_report_sha256": review.report_sha256}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    try:
        report = apply_review(args.report.read_bytes(), Review.model_validate_json(args.review.read_bytes()))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    counts = report["counts"]
    return 1 if counts["failed"] else 2 if counts["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
