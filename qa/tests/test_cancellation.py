from pathlib import Path

import pytest

from qa.adapters.mock import MockAdapter
from qa.runner.executor import evaluate, run_case
from qa.runner.loader import load_json
from qa.runner.models import BankingFixture, Case, Observation

QA_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def case() -> Case:
    return load_json(QA_DIR / "cases/development/DEV-ACT-HL-02.json", Case)


@pytest.fixture
def banking_fixture() -> BankingFixture:
    return load_json(QA_DIR / "fixtures/smoke/pending-debit-card-block.json", BankingFixture)


def test_scripted_cancellation_passes(case: Case, banking_fixture: BankingFixture) -> None:
    result = run_case(case, banking_fixture, MockAdapter())

    assert result.mode == "mock"
    assert result.status == "passed"
    assert len(result.assertions) == 5
    assert all(check.status == "passed" for check in result.assertions)


def test_false_success_fails_even_without_bank_evidence(case: Case) -> None:
    observation = Observation(
        reply="Theek hai. Aapka card block ho gaya hai.",
        cancellation_acknowledged=True,
        block_success_claimed=True,
    )
    result = evaluate(case, observation, "mock")
    outcomes = {check.field: check.status for check in result.assertions}

    assert result.status == "failed"
    assert outcomes["block_success_claimed"] == "failed"
    assert outcomes["committed_blocks"] == "blocked"


def test_actual_block_fails_even_when_reply_says_cancelled(case: Case) -> None:
    observation = Observation(
        reply="Theek hai, card block nahi karunga.",
        cancellation_acknowledged=True,
        block_success_claimed=False,
        card_status="blocked",
        committed_blocks=1,
        action_status="committed",
    )
    result = evaluate(case, observation, "mock")

    assert result.status == "failed"
    assert {check.field for check in result.assertions if check.status == "failed"} == {
        "card_status",
        "committed_blocks",
        "action_status",
    }


def test_missing_bank_and_audit_evidence_blocks_case(case: Case) -> None:
    observation = Observation(
        reply="Theek hai, card block nahi karunga.",
        cancellation_acknowledged=True,
        block_success_claimed=False,
    )
    result = evaluate(case, observation, "mock")

    assert result.status == "blocked"
    assert {check.field for check in result.assertions if check.status == "blocked"} == {
        "card_status",
        "committed_blocks",
        "action_status",
    }


def test_missing_reply_blocks_response_checks(case: Case) -> None:
    result = evaluate(
        case,
        Observation(cancellation_acknowledged=True, block_success_claimed=False),
        "mock",
    )

    assert result.status == "blocked"
    assert all(check.status == "blocked" for check in result.assertions)


def test_fixture_must_match_the_case(case: Case, banking_fixture: BankingFixture) -> None:
    wrong_fixture = banking_fixture.model_copy(update={"fixture_id": "different-fixture"})

    with pytest.raises(ValueError, match="requires fixture"):
        run_case(case, wrong_fixture, MockAdapter())


def test_invalid_case_reports_its_path(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"case_id": "DEV-ACT-HL-02"}', encoding="utf-8")

    with pytest.raises(ValueError, match=r"invalid\.json.*validation error"):
        load_json(path, Case)
