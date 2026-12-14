import os
from datetime import UTC, datetime

import pytest

from app.audit import AuditUnavailable, MemoryAuditSink, PostgresAuditSink, mask_parameters
from contracts import AuditRecord, AuthLevel, ControlStatus, Operation

from conftest import PIN, ask, keypad, start, verified
from test_actions import cards, confirm

BLOCK = Operation.REQUEST_CARD_BLOCK
SECRETS = (PIN, "7107420369", "10020030001", "10020030002", "CIF100001")


def summary(audit):
    return [
        (r.policy_rule, r.operation_requested, r.action_id, r.confirmation_status, r.bank_result, r.reference_id)
        for r in audit.records
    ]


def test_a_card_block_leaves_a_complete_trail(service, audit):
    start(service)
    keypad(service, PIN)
    card_ref = cards(service)["debit"]["card_ref"]
    staged = ask(service, BLOCK, turn_id="t5", card_ref=card_ref)
    confirm(service, staged)
    service.end_session("CS-1")

    assert summary(audit) == [
        ("call_started", None, None, "not_required", None, None),
        ("verified", None, None, "not_required", None, None),
        (None, "get_cards", None, "not_required", None, None),
        (None, "request_card_block", "AC-1", "pending", None, None),
        (None, "request_card_block", "AC-1", "confirmed", None, None),
        (None, "request_card_block", "AC-1", "confirmed", "success", "BLK-100001"),
        ("call_ended", None, None, "not_required", None, None),
    ]
    assert all(r.layer == "control" and r.bank_mode == "simulated" for r in audit.records)
    assert [r.auth_level for r in audit.records[:2]] == [AuthLevel.L1_IDENTIFIED, AuthLevel.L2_VERIFIED]
    assert audit.records[1].auth_method == "keypad_tpin" and audit.records[1].auth_id == "AU-1"
    assert audit.records[3].turn_id == "t5"
    assert audit.records[3].masked_parameters == {"card_ref": "card_1"}


def test_no_secret_or_full_number_is_ever_recorded(service, audit):
    start(service)
    keypad(service, "1234")
    keypad(service, PIN)
    service.identify("CS-1", "7107420369")
    ask(service, Operation.GET_ACCOUNTS_SUMMARY)
    ask(service, BLOCK, reason="lost", card_type="debit", last4="3257")
    body = "".join(r.model_dump_json() for r in audit.records)
    assert not any(secret in body for secret in SECRETS)


def test_denials_are_recorded_with_their_reason(service, audit):
    start(service)
    ask(service, Operation.GET_CARDS)
    keypad(service, PIN)
    ask(service, BLOCK, card_ref="card_9")

    denied = [(r.operation_requested, r.policy_decision, r.policy_rule) for r in audit.records[1:] if r.operation_requested]
    assert denied == [("get_cards", "denied", "auth_level_required"), ("request_card_block", "denied", "not_owner")]


def test_lockout_is_recorded_and_routed(service, audit):
    start(service)
    for _ in range(3):
        keypad(service, "0000")
    last = audit.records[-1]
    assert last.policy_rule == "locked" and last.auth_id == "AU-3"
    assert last.escalation_target == "card_and_account_operations"


def test_lost_card_block_records_the_fraud_transfer(service, audit):
    start(service)
    staged = ask(service, BLOCK, reason="lost", card_type="debit")
    confirm(service, staged, reason="lost", card_type="debit")
    assert audit.records[-1].escalation_target == "fraud_and_disputes"
    assert audit.records[-1].auth_level is AuthLevel.L1_IDENTIFIED


def test_cancel_and_expiry_are_recorded(service, audit, clock):
    verified(service)
    card_ref = cards(service)["debit"]["card_ref"]
    staged = ask(service, BLOCK, card_ref=card_ref)
    service.cancel_action("CS-1", staged.action_id, turn_id="t9")
    assert (audit.records[-1].confirmation_status, audit.records[-1].turn_id) == ("declined", "t9")

    ask_block = ask(service, BLOCK, card_ref=card_ref)
    clock.advance(seconds=61)
    confirm(service, ask_block)
    expired = [r for r in audit.records if r.confirmation_status == "expired"]
    assert [r.action_id for r in expired] == ["AC-2"]


# When the audit log is down, nothing that needs a record is allowed to happen.

def test_no_session_starts_without_a_record(service, audit):
    audit.available = False
    with pytest.raises(AuditUnavailable):
        start(service)
    audit.available = True
    start(service)


def test_no_verification_without_a_record(service, audit):
    start(service)
    audit.available = False
    result = keypad(service, PIN)
    assert not result.verified and result.reason == "audit_unavailable"
    assert result.auth_level is AuthLevel.L1_IDENTIFIED

    audit.available = True
    assert service.status("CS-1").auth_level is AuthLevel.L1_IDENTIFIED
    assert keypad(service, PIN).auth_id == "AU-1"


def test_no_identification_without_a_record(service, audit):
    start(service, caller_id=None)
    audit.available = False
    with pytest.raises(AuditUnavailable):
        service.identify("CS-1", "7107420369")
    audit.available = True
    assert service.status("CS-1").auth_level is AuthLevel.L0_ANONYMOUS


def test_an_unrecorded_expiry_leaves_the_action_to_expire_again(service, audit, clock):
    verified(service)
    staged = ask(service, BLOCK, card_ref=cards(service)["debit"]["card_ref"])
    clock.advance(seconds=61)
    audit.available = False
    assert confirm(service, staged).error_code == "audit_unavailable"

    audit.available = True
    reissued = confirm(service, staged)
    assert reissued.requires == "confirmation" and reissued.action_id == "AC-2"


def test_no_data_without_a_record(service, audit):
    verified(service)
    audit.available = False
    response = ask(service, Operation.GET_ACCOUNTS_SUMMARY)
    assert response.status is ControlStatus.FAILED and response.error_code == "audit_unavailable"
    assert response.data == {}


def test_no_staging_without_a_record(service, audit):
    verified(service)
    card_ref = cards(service)["debit"]["card_ref"]
    audit.available = False
    assert ask(service, BLOCK, card_ref=card_ref).error_code == "audit_unavailable"
    audit.available = True
    assert ask(service, BLOCK, card_ref=card_ref).action_id == "AC-1"


def test_the_bank_is_not_called_unless_the_confirmation_is_on_record(service, audit, bank):
    verified(service)
    staged = ask(service, BLOCK, card_ref=cards(service)["debit"]["card_ref"])
    audit.available = False

    assert confirm(service, staged).error_code == "audit_unavailable"
    assert bank.action_calls == 0

    audit.available = True
    assert confirm(service, staged).reference_id == "BLK-100001"


def test_refusals_and_cancels_still_happen(service, audit):
    verified(service)
    staged = ask(service, BLOCK, card_ref=cards(service)["debit"]["card_ref"])
    audit.available = False

    assert ask(service, BLOCK, card_ref="card_9").error_code == "not_owner"
    assert service.cancel_action("CS-1", staged.action_id).data == {"state": "cancelled"}


class FailsAfterBankCall(MemoryAuditSink):
    def write(self, record: AuditRecord) -> None:
        if record.bank_result is not None:
            raise AuditUnavailable("down")
        super().write(record)


def test_a_completed_action_is_reported_even_if_its_outcome_record_fails(bank, clock):
    from app.service import ControlService

    service = ControlService(bank, FailsAfterBankCall(), now=clock)
    verified(service)
    staged = ask(service, BLOCK, card_ref=cards(service)["debit"]["card_ref"])

    done = confirm(service, staged)
    assert done.status is ControlStatus.SUCCESS and done.reference_id == "BLK-100001"
    assert confirm(service, staged).reference_id == "BLK-100001"
    assert bank.action_calls == 1


def test_parameters_are_masked():
    assert mask_parameters({"mobile_no": "7107420369", "last4": "3257", "card_ref": "card_1"}) == {
        "mobile_no": "XXXXXX0369", "last4": "3257", "card_ref": "card_1",
    }


AUDIT_TEST_DATABASE_URL = os.environ.get("AUDIT_TEST_DATABASE_URL")


@pytest.mark.skipif(not AUDIT_TEST_DATABASE_URL, reason="set AUDIT_TEST_DATABASE_URL to a database with audit_log")
def test_postgres_sink_writes_a_row():
    psycopg = pytest.importorskip("psycopg")
    record = AuditRecord(
        layer="control",
        call_session_id="CS-PG",
        occurred_at=datetime.now(UTC),
        channel="phone",
        auth_level="L2",
        operation_requested="request_card_block",
        masked_parameters={"card_ref": "card_1"},
        action_id="AC-1",
        policy_decision="allowed",
        confirmation_status="confirmed",
        bank_result="success",
        reference_id="BLK-1",
    )
    PostgresAuditSink(AUDIT_TEST_DATABASE_URL).write(record)

    with psycopg.connect(AUDIT_TEST_DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT layer, masked_parameters, reference_id, bank_mode FROM audit_log"
            " WHERE call_session_id = 'CS-PG' ORDER BY audit_id DESC LIMIT 1"
        ).fetchone()
    assert row == ("control", {"card_ref": "card_1"}, "BLK-1", "simulated")

    with pytest.raises(AuditUnavailable):
        PostgresAuditSink("postgresql://nobody@127.0.0.1:1/none").write(record)
