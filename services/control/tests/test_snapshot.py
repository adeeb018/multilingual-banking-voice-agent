from conftest import ANJALI, PIN, keypad, start, verified

FULL_NUMBERS = ("10020030001", "10020030002", "7107420369", "CIF100001")


def test_snapshot_hides_customer_data_until_the_pin(service):
    start(service)
    before = service.snapshot("CS-1")
    assert before.auth_level == "L1"
    assert before.masked_mobile == "71XXXXXX69"
    assert before.cards is None and before.accounts is None

    keypad(service, PIN)
    after = service.snapshot("CS-1")
    assert after.auth_level == "L2"
    assert after.total_balance == "1386108"
    assert [account["masked_account_no"] for account in after.accounts] == ["XXXXXX0001", "XXXXXX0002"]
    debit, credit = after.cards
    assert debit["last4"] == "3257" and debit["controls"]["POS"] is True
    assert credit["last4"] == "0106" and credit["due_date"] == "2026-12-15"
    assert after.fds[0]["interest_rate"] == "6.62"
    assert after.loans[0]["emis_left"] == 37
    body = after.model_dump_json()
    assert not any(number in body for number in FULL_NUMBERS)


def test_snapshot_stays_closed_when_verification_locks(service):
    start(service, caller_id=ANJALI)
    keypad(service, "0000")
    keypad(service, "0000")
    keypad(service, "0000")
    locked = service.snapshot("CS-1")
    assert locked.verification_locked
    assert locked.cards is None


def test_verified_snapshot_is_audited(service, audit):
    verified(service)
    service.snapshot("CS-1")
    assert audit.records[-1].policy_rule == "operator_snapshot"
    assert audit.records[-1].policy_decision == "allowed"
