import pytest

from app.service import IdentityConflict
from app.sessions import SessionExists, UnknownSession
from contracts import AuthLevel, Channel, ControlStatus, Operation, Requirement

from conftest import ANJALI, PIN, RAHUL, ask, keypad, start, verified


def test_call_starts_anonymous_without_a_registered_caller_id(service):
    status = start(service, caller_id="9999999999")
    assert status.auth_level is AuthLevel.L0_ANONYMOUS
    assert not status.identified


def test_registered_caller_id_identifies_but_never_unlocks_personal_data(service):
    status = start(service)
    assert status.auth_level is AuthLevel.L1_IDENTIFIED
    assert status.masked_mobile == "71XXXXXX69"

    response = ask(service, Operation.GET_ACCOUNTS_SUMMARY)
    assert response.status is ControlStatus.REQUIRES
    assert response.requires is Requirement.AUTH_LEVEL
    assert response.required_auth_level is AuthLevel.L2_VERIFIED
    assert response.data == {}


def test_spoken_number_identifies_the_caller(service):
    start(service, caller_id=None)
    assert service.identify("CS-1", "71074 20369").auth_level is AuthLevel.L1_IDENTIFIED


def test_a_call_cannot_switch_to_another_customer(service):
    verified(service)
    with pytest.raises(IdentityConflict):
        service.identify("CS-1", RAHUL)


def test_correct_pin_verifies_to_l2(service):
    start(service)
    result = keypad(service, PIN + "#")
    assert result.verified
    assert result.auth_level is AuthLevel.L2_VERIFIED
    assert result.auth_id == "AU-1"


def test_pin_cannot_be_checked_before_the_caller_is_identified(service, bank):
    start(service, caller_id=None)
    result = keypad(service, PIN)
    assert not result.verified and result.reason == "not_identified"
    assert result.attempts_left == 3
    assert bank.tpin_checks == 0


def test_incomplete_entry_is_not_an_attempt(service, bank):
    start(service)
    result = keypad(service, "48", complete=False)
    assert result.reason == "incomplete" and result.attempts_left == 3
    assert bank.tpin_checks == 0


def test_three_wrong_pins_lock_verification_for_the_call(service, bank):
    start(service)
    reasons = [keypad(service, pin).reason for pin in ("0000", "12345", "1111")]
    assert reasons == ["wrong_pin", "wrong_pin", "locked"]

    checks = bank.tpin_checks
    result = keypad(service, PIN)
    assert not result.verified and result.verification_locked
    assert bank.tpin_checks == checks

    response = ask(service, Operation.GET_CARDS)
    assert response.status is ControlStatus.REFUSED
    assert response.error_code == "verification_locked"


def test_verification_never_carries_over_to_another_call(service):
    verified(service)
    service.end_session("CS-1")
    assert start(service, call="CS-2").auth_level is AuthLevel.L1_IDENTIFIED
    with pytest.raises(UnknownSession):
        service.status("CS-1")


def test_session_ids_cannot_be_reused(service):
    start(service)
    with pytest.raises(SessionExists):
        service.start_session("CS-1", Channel.PHONE, ANJALI)


def test_bank_outage_during_pin_check_does_not_cost_an_attempt(service, bank):
    start(service)
    bank.available = False
    result = keypad(service, PIN)
    assert result.reason == "bank_unavailable" and result.attempts_left == 3


def test_digits_never_appear_in_results(service):
    start(service)
    for pin in ("7391", PIN):
        result = keypad(service, pin)
        assert pin not in result.model_dump_json()
