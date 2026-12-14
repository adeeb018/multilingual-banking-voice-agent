from contracts import ControlRequest, ControlStatus, Operation, Requirement

from conftest import PIN, RAHUL, ask, keypad, verified

BLOCK = Operation.REQUEST_CARD_BLOCK
CONTROL = Operation.REQUEST_CARD_CONTROL


def cards(service, call="CS-1"):
    return {c["card_type"]: c for c in ask(service, Operation.GET_CARDS, call=call).data["cards"]}


def confirm(service, staged, operation=BLOCK, call="CS-1", token=None, **arguments):
    return service.handle(ControlRequest(
        call_session_id=call,
        operation=operation,
        arguments=arguments,
        action_id=staged.action_id,
        confirmation_token=staged.confirmation_token if token is None else token,
    ))


def staged_block(service, card="debit"):
    verified(service)
    return ask(service, BLOCK, card_ref=cards(service)[card]["card_ref"])


def test_block_is_staged_with_a_masked_read_back(service, bank):
    staged = staged_block(service)

    assert staged.status is ControlStatus.REQUIRES
    assert staged.requires is Requirement.CONFIRMATION
    assert staged.action_id == "AC-1" and staged.confirmation_token
    assert staged.data == {
        "read_back": {"operation": "request_card_block", "card_type": "debit",
                      "variant": "RuPay Platinum", "last4": "3257"},
        "expires_in_seconds": 60,
    }
    assert bank.action_calls == 0


def test_confirmed_block_runs_and_reports_the_bank_reference(service, bank):
    staged = staged_block(service)
    done = confirm(service, staged)

    assert done.status is ControlStatus.SUCCESS
    assert done.reference_id == "BLK-100001"
    assert done.data["last4"] == "3257" and done.data["state"] == "executed"
    assert cards(service)["debit"]["status"] == "blocked"


def test_a_confirmation_runs_at_most_once(service, bank):
    staged = staged_block(service)
    first = confirm(service, staged)
    replay = confirm(service, staged)

    assert replay.status is ControlStatus.SUCCESS
    assert replay.reference_id == first.reference_id
    assert bank.action_calls == 1


def test_a_wrong_token_cancels_the_action(service, bank):
    staged = staged_block(service)
    assert confirm(service, staged, token="guessed").error_code == "invalid_confirmation"
    assert confirm(service, staged).error_code == "action_closed"
    assert bank.action_calls == 0


def test_a_token_without_an_action_is_refused(service):
    verified(service)
    card_ref = cards(service)["debit"]["card_ref"]
    response = service.handle(ControlRequest(
        call_session_id="CS-1", operation=BLOCK, arguments={"card_ref": card_ref}, confirmation_token="x",
    ))
    assert response.error_code == "invalid_confirmation"


def test_a_yes_for_one_action_cannot_run_another(service, bank):
    staged = staged_block(service)
    response = confirm(service, staged, operation=CONTROL)
    assert response.error_code == "unknown_action"

    credit_ref = cards(service)["credit"]["card_ref"]
    response = confirm(service, staged, card_ref=credit_ref)
    assert response.error_code == "action_mismatch"
    assert bank.action_calls == 0


def test_switching_cards_drops_the_first_action(service, bank):
    first = staged_block(service)
    second = ask(service, BLOCK, card_ref=cards(service)["credit"]["card_ref"])

    assert second.action_id == "AC-2"
    assert confirm(service, first).error_code == "action_closed"
    assert confirm(service, second).reference_id is not None
    assert cards(service)["debit"]["status"] == "active"


def test_actions_cannot_be_confirmed_from_another_call(service, bank):
    staged = staged_block(service)
    verified(service, call="CS-2", caller_id=RAHUL)
    assert confirm(service, staged, call="CS-2").error_code == "unknown_action"
    assert bank.action_calls == 0


def test_an_expired_token_is_reissued_with_a_fresh_read_back(service, clock, bank):
    staged = staged_block(service)
    clock.advance(seconds=61)

    again = confirm(service, staged)
    assert again.requires is Requirement.CONFIRMATION
    assert again.action_id == "AC-2" and again.confirmation_token != staged.confirmation_token
    assert bank.action_calls == 0
    assert confirm(service, again).status is ControlStatus.SUCCESS


def test_confirmation_still_needs_fresh_verification(service, clock, bank):
    staged = staged_block(service)
    clock.advance(minutes=4, seconds=50)
    staged = confirm(service, staged)
    clock.advance(seconds=20)

    response = confirm(service, staged)
    assert response.error_code == "stale_verification"
    assert bank.action_calls == 0


def test_cancel(service, bank):
    staged = staged_block(service)
    assert service.cancel_action("CS-1", staged.action_id).data == {"state": "cancelled"}
    assert confirm(service, staged).error_code == "action_closed"
    assert service.cancel_action("CS-1", staged.action_id).error_code == "action_closed"
    assert bank.action_calls == 0


def test_an_already_blocked_card_is_refused(service):
    confirm(service, staged_block(service))
    response = ask(service, BLOCK, card_ref=cards(service)["debit"]["card_ref"])
    assert response.error_code == "card_not_active"


def test_bank_error_reports_failure_and_nothing_changes(service, bank):
    staged = staged_block(service)
    bank.next_failure = "error"

    response = confirm(service, staged)
    assert response.status is ControlStatus.FAILED and response.reference_id is None
    assert cards(service)["debit"]["status"] == "active"
    assert confirm(service, staged).error_code == "action_closed"


def test_lost_response_after_commit_is_reconciled_not_repeated(service, bank):
    staged = staged_block(service)
    bank.next_failure = "timeout_after_commit"

    response = confirm(service, staged)
    assert response.status is ControlStatus.SUCCESS
    assert response.reference_id == "BLK-100001"
    assert bank.action_calls == 1


def test_timeout_with_no_record_is_unknown_never_success(service, bank):
    staged = staged_block(service)
    bank.next_failure = "timeout"

    response = confirm(service, staged)
    assert response.status is ControlStatus.UNKNOWN
    assert response.reference_id is None and response.error_code == "outcome_unknown"

    retry = confirm(service, staged)
    assert retry.status is ControlStatus.UNKNOWN
    assert bank.action_calls == 1


def test_card_control_end_to_end(service, bank):
    verified(service)
    debit = cards(service)["debit"]
    staged = ask(service, CONTROL, card_ref=debit["card_ref"], channel="ECOM", enabled=True)
    assert staged.data["read_back"]["channel"] == "ECOM" and staged.data["read_back"]["enabled"] is True

    done = confirm(service, staged, operation=CONTROL)
    assert done.reference_id.startswith("CTL-")
    assert cards(service)["debit"]["controls"] == {"ECOM": True, "POS": True, "ATM": False}


def test_ending_the_call_drops_staged_actions(service, bank):
    staged = staged_block(service)
    service.end_session("CS-1")
    verified(service)
    assert confirm(service, staged).error_code == "unknown_action"
    assert bank.action_calls == 0
    assert keypad(service, PIN).verified
