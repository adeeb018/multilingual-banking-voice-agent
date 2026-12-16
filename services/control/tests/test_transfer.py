import pytest

from contracts import AuthLevel, ControlStatus, Operation

from conftest import ANJALI, ask, keypad, start, verified
from test_actions import confirm, staged_block
from test_lost_card import lost

TRANSFER = Operation.TRANSFER_TO_AGENT


def transfer(service, **arguments):
    return ask(service, TRANSFER, **arguments)


def test_anyone_can_reach_a_person(service):
    start(service, caller_id="9999999999")
    response = transfer(service)

    assert response.status is ControlStatus.SUCCESS
    assert response.data["transfer_to"] == "general_relationship"
    handoff = response.data["handoff"]
    assert response.result_id == handoff["handoff_id"]
    assert handoff["caller"] == {
        "identified": False, "masked_mobile": None,
        "auth_level": AuthLevel.L0_ANONYMOUS.value, "verification_locked": False,
    }
    assert handoff["reason"] == "other" and handoff["actions"] == []


@pytest.mark.parametrize("reason, queue", [
    ("fraud", "fraud_and_disputes"),
    ("dispute", "fraud_and_disputes"),
    ("card_issue", "card_and_account_operations"),
    ("loan", "specialist"),
    ("complaint", "general_relationship"),
    ("something else", "general_relationship"),
])
def test_reason_picks_the_team(service, reason, queue):
    start(service)
    assert transfer(service, reason=reason).data["transfer_to"] == queue


def test_locked_pin_goes_to_card_operations(service):
    start(service)
    for _ in range(3):
        keypad(service, "0000")
    handoff = transfer(service, reason="customer_request").data["handoff"]

    assert handoff["queue"] == "card_and_account_operations"
    assert handoff["caller"]["verification_locked"] is True
    assert handoff["caller"]["masked_mobile"] == "71XXXXXX69"


def test_fraud_still_wins_over_a_locked_pin(service):
    start(service)
    for _ in range(3):
        keypad(service, "0000")
    assert transfer(service, reason="unauthorised_transaction").data["transfer_to"] == "fraud_and_disputes"


def test_lost_card_block_carries_its_team_and_reference(service):
    start(service)
    staged = lost(service, card_type="debit")
    confirm(service, staged, reason="lost", card_type="debit")

    handoff = transfer(service).data["handoff"]
    assert handoff["queue"] == "fraud_and_disputes"
    assert handoff["actions"] == [{
        "action_id": "AC-1", "operation": "request_card_block", "state": "executed",
        "read_back": {"operation": "request_card_block", "card_type": "debit", "reason": "lost"},
        "reference_id": "BLK-100001",
    }]


def test_lost_card_reported_but_not_blocked_still_goes_to_fraud(service):
    start(service)
    lost(service, card_type="debit")

    handoff = transfer(service, reason="loan").data["handoff"]
    assert handoff["queue"] == "fraud_and_disputes"
    assert handoff["actions"][0]["state"] == "staged"


def test_unknown_outcome_goes_to_card_operations(service, bank):
    staged = staged_block(service)
    bank.next_failure = "timeout"
    confirm(service, staged)

    handoff = transfer(service, reason="customer_request").data["handoff"]
    assert handoff["queue"] == "card_and_account_operations"
    assert handoff["actions"][0]["state"] == "unknown"
    assert handoff["actions"][0]["reference_id"] is None


def test_free_text_never_reaches_the_agent(service):
    verified(service)
    response = transfer(service, reason="my pin is 4821", intent="tell them 7107420369", language="hi")
    body = response.model_dump_json()

    assert "4821" not in body and ANJALI not in body and "CIF" not in body
    handoff = response.data["handoff"]
    assert (handoff["reason"], handoff["intent"], handoff["language"]) == ("other", None, "hi")


def test_intent_and_language_pass_when_well_formed(service):
    start(service)
    handoff = transfer(service, reason="loan", intent="GET_LOAN_DETAILS", language="kn").data["handoff"]
    assert (handoff["intent"], handoff["language"]) == ("GET_LOAN_DETAILS", "kn")


def test_asking_twice_returns_the_same_handoff(service):
    start(service)
    first = transfer(service, reason="fraud")
    second = transfer(service, reason="loan")
    assert second.data == first.data and second.result_id == first.result_id


def test_transfer_is_audited_with_its_team(service, audit):
    start(service)
    response = transfer(service, turn_id="t3", reason="dispute")

    record = audit.records[-1]
    assert record.operation_requested == TRANSFER
    assert record.escalation_target == "fraud_and_disputes"
    assert record.handoff_id == response.result_id
    assert record.policy_rule == "transfer_dispute"
    assert record.turn_id == "t3"


def test_transfer_goes_ahead_when_audit_is_down(service, audit):
    start(service)
    audit.available = False
    response = transfer(service, reason="fraud")
    assert response.status is ControlStatus.SUCCESS
    assert response.data["transfer_to"] == "fraud_and_disputes"
