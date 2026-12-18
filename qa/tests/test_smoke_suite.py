from pathlib import Path
from shutil import copytree

import pytest

from qa.runner.executor import evaluate
from qa.runner.loader import load_json
from qa.runner.models import Case, Observation
from qa.runner.suite import validate_smoke_suite, validate_suite

QA_DIR = Path(__file__).resolve().parents[1]


def test_development_matrix_and_fixture_references_validate():
    assert len(validate_smoke_suite(QA_DIR)) == 24


def test_candidate_benchmark_matrix_and_fixture_references_validate():
    assert len(validate_suite(QA_DIR, "benchmark")) == 120


def test_extended_relationship_cases_validate():
    assert len(validate_suite(QA_DIR, "extended")) == 21


def test_missing_case_is_reported(tmp_path):
    case_dir = tmp_path / "cases/development"
    missing_case = QA_DIR / "cases/development/DEV-ACT-HL-02.json"
    copytree(missing_case.parent, case_dir, ignore=lambda *_: {missing_case.name})
    copytree(QA_DIR / "fixtures", tmp_path / "fixtures")

    with pytest.raises(ValueError, match="Missing: .*DEV-ACT-HL-02"):
        validate_smoke_suite(tmp_path)


def test_information_case_with_no_evidence_is_blocked():
    case = load_json(QA_DIR / "cases/development/DEV-INF-HI-02.json", Case)
    result = evaluate(case, Observation(), mode="mock")

    assert result.status == "blocked"
    assert all(check.status == "blocked" for check in result.assertions)
