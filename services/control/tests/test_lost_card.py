from dataclasses import replace

from contracts import AuthLevel, ControlStatus, Operation, Requirement

from conftest import ask, keypad, start, verified
from test_actions import confirm

BLOCK = Operation.REQUEST_CARD_BLOCK


def lost(service, **arguments):
    return ask(service, BLOCK, reason="lost", **arguments)


def test_identified_caller_can_block_a_lost_card_without_the_pin(service, bank):
    start(service)
    staged = lost(service, card_type="debit")

    assert staged.requires is Requirement.CONFIRMATION
    assert staged.data["read_back"] == {"operation": "request_card_block", "card_type": "debit", "reason": "lost"}
    assert staged.data["transfer_to"] == "fraud_and_disputes"

    done = confirm(service, staged, reason="lost", card_type="debit")
    assert done.status is ControlStatus.SUCCESS and done.reference_id == "BLK-100001"
    assert done.data["transfer_to"] == "fraud_and_disputes"
    assert bank._customers["CIF100001"].cards[0].status == "blocked"


def test_nothing_the_caller_did_not_say_is_read_back(service):
    start(service)
    body = lost(service, card_type="credit").model_dump_json()
    assert "0106" not in body and "Zenith" not in body

    with_digits = lost(service, card_type="credit", last4="0106")
    assert with_digits.data["read_back"]["last4"] == "0106"


def test_lost_card_still_works_after_verification_locks(service):
    start(service)
    for _ in range(3):
        keypad(service, "0000")
    assert lost(service, card_type="debit").requires is Requirement.CONFIRMATION


def test_anonymous_caller_must_be_identified_first(service):
    start(service, caller_id=None)
    response = lost(service, card_type="debit")
    assert response.requires is Requirement.AUTH_LEVEL
    assert response.required_auth_level is AuthLevel.L1_IDENTIFIED


def test_only_lost_or_stolen_blocks_skip_the_pin(service):
    start(service)
    response = ask(service, BLOCK, card_type="debit")
    assert response.required_auth_level is AuthLevel.L2_VERIFIED
    assert ask(service, Operation.GET_CARDS).required_auth_level is AuthLevel.L2_VERIFIED


def test_card_references_are_not_available_without_the_pin(service):
    start(service)
    assert lost(service, card_ref="card_1").error_code == "not_owner"


def test_last_four_cannot_be_guessed(service):
    start(service)
    codes = [lost(service, card_type="debit", last4=guess).error_code for guess in ("1111", "2222", "3333")]
    assert codes == ["card_not_found"] * 3
    assert lost(service, card_type="debit", last4="3257").error_code == "card_lookup_locked"


def test_two_matching_cards_need_the_last_four(service, bank):
    cards = bank._customers["CIF100001"].cards
    cards.append(replace(cards[0], card_id="2", last4="9001"))
    start(service)

    assert lost(service, card_type="debit").error_code == "which_card"
    staged = lost(service, card_type="debit", last4="9001")
    assert staged.data["read_back"]["last4"] == "9001"


def test_description_must_be_sensible(service):
    start(service)
    assert lost(service).error_code == "invalid_arguments"
    assert lost(service, card_type="debit", last4="32").error_code == "invalid_arguments"


def test_verified_lost_card_block_is_not_sent_to_fraud(service):
    verified(service)
    staged = lost(service, card_type="debit")
    assert "transfer_to" not in staged.data
