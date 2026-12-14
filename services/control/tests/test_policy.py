from contracts import AuthLevel, ControlStatus, Operation, Requirement

from app import policy
from conftest import RAHUL, ask, keypad, start, verified, PIN


def test_operations_missing_from_the_rules_are_refused(service, monkeypatch):
    verified(service)
    monkeypatch.delitem(policy.RULES, Operation.GET_CARDS)
    response = ask(service, Operation.GET_CARDS)
    assert response.status is ControlStatus.REFUSED
    assert response.error_code == "operation_not_allowed"


def test_levels_match_the_deck():
    level = policy.required_level
    assert level(Operation.GET_RATE, {}) is AuthLevel.L0_ANONYMOUS
    assert level(Operation.TRANSFER_TO_AGENT, {}) is AuthLevel.L0_ANONYMOUS
    assert level(Operation.GET_TRANSACTIONS, {}) is AuthLevel.L2_VERIFIED
    assert level(Operation.REQUEST_CARD_CONTROL, {}) is AuthLevel.L2_VERIFIED
    assert level(Operation.REQUEST_CARD_BLOCK, {}) is AuthLevel.L2_VERIFIED
    assert level(Operation.REQUEST_CARD_BLOCK, {"reason": "stolen"}) is AuthLevel.L1_IDENTIFIED


def test_unknown_session_is_refused(service):
    response = ask(service, Operation.GET_RATE, call="CS-404")
    assert response.status is ControlStatus.REFUSED and response.error_code == "unknown_session"


def test_actions_need_verification_from_the_last_five_minutes(service, clock):
    verified(service)
    card_ref = ask(service, Operation.GET_CARDS).data["cards"][0]["card_ref"]

    clock.advance(minutes=5, seconds=1)
    stale = ask(service, Operation.REQUEST_CARD_BLOCK, card_ref=card_ref)
    assert stale.status is ControlStatus.REQUIRES
    assert stale.requires is Requirement.AUTH_LEVEL
    assert stale.error_code == "stale_verification"

    assert ask(service, Operation.GET_CARDS).status is ControlStatus.SUCCESS

    assert keypad(service, PIN).verified
    fresh = ask(service, Operation.REQUEST_CARD_BLOCK, card_ref=card_ref)
    assert fresh.requires is Requirement.CONFIRMATION


def test_made_up_references_are_refused(service):
    verified(service)
    for ref in ("card_1", "card_99", 7, None):
        response = ask(service, Operation.REQUEST_CARD_BLOCK, card_ref=ref)
        assert response.status is ControlStatus.REFUSED and response.error_code == "not_owner"


def test_references_from_another_call_are_refused(service):
    verified(service, call="CS-A")
    card_ref = ask(service, Operation.GET_CARDS, call="CS-A").data["cards"][0]["card_ref"]

    verified(service, call="CS-B", caller_id=RAHUL)
    response = ask(service, Operation.REQUEST_CARD_BLOCK, call="CS-B", card_ref=card_ref)
    assert response.error_code == "not_owner"


def test_ownership_is_rechecked_against_the_bank_on_reads(service, bank):
    verified(service)
    account_ref = ask(service, Operation.GET_ACCOUNTS_SUMMARY).data["accounts"][0]["account_ref"]
    bank._customers["CIF100001"].accounts.pop(0)

    response = ask(service, Operation.GET_TRANSACTIONS, account_ref=account_ref)
    assert response.error_code == "not_owner"


def test_card_controls_are_validated(service):
    verified(service)
    cards = ask(service, Operation.GET_CARDS).data["cards"]
    debit = next(c["card_ref"] for c in cards if c["card_type"] == "debit")
    credit = next(c["card_ref"] for c in cards if c["card_type"] == "credit")

    def control(**args):
        return ask(service, Operation.REQUEST_CARD_CONTROL, **args).error_code

    assert control(card_ref=credit, channel="ATM", enabled=True) == "invalid_arguments"
    assert control(card_ref=debit, channel="NFC", enabled=True) == "invalid_arguments"
    assert control(card_ref=debit, channel="ATM", enabled="yes") == "invalid_arguments"
    assert control(card_ref=debit, channel="ATM", enabled=False) == "no_change"
    assert control(card_ref=debit, channel="ATM", enabled=True) is None


def test_block_needs_a_card(service):
    verified(service)
    assert ask(service, Operation.REQUEST_CARD_BLOCK).error_code == "card_ref_required"


def test_l0_operations_work_before_verification(service):
    start(service, caller_id=None)
    response = ask(service, Operation.TRANSFER_TO_AGENT, team="general_relationship")
    assert response.status is ControlStatus.FAILED and response.error_code == "not_available"
