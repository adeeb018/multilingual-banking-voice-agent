from contracts import ControlStatus, Operation

from conftest import RAHUL, ask, start, verified

FULL_NUMBERS = ("10020030001", "10020030002", "10020030008", "7107420369", "8558990517")


def assert_masked(response):
    body = response.model_dump_json()
    assert not any(number in body for number in FULL_NUMBERS)
    assert "CIF" not in body


def test_accounts_summary_is_masked(service):
    verified(service)
    response = ask(service, Operation.GET_ACCOUNTS_SUMMARY)

    assert response.status is ControlStatus.SUCCESS
    assert response.simulated is True
    assert response.data["total_balance"] == "1386108"
    assert [a["masked_account_no"] for a in response.data["accounts"]] == ["XXXXXX0001", "XXXXXX0002"]
    assert_masked(response)


def test_references_are_stable_within_a_call(service):
    verified(service)
    first = ask(service, Operation.GET_CARDS).data["cards"]
    second = ask(service, Operation.GET_CARDS).data["cards"]
    assert [c["card_ref"] for c in first] == [c["card_ref"] for c in second] == ["card_1", "card_2"]


def test_cards_show_controls_for_debit_and_dues_for_credit(service):
    verified(service)
    debit, credit = ask(service, Operation.GET_CARDS).data["cards"]

    assert debit["controls"] == {"ECOM": False, "POS": True, "ATM": False}
    assert "credit_limit" not in debit
    assert credit["available_limit"] == "89215"
    assert credit["due_date"] == "2026-12-15"
    assert "controls" not in credit


def test_fds_and_loans(service):
    verified(service)
    assert ask(service, Operation.GET_FDS).data["fds"][0]["interest_rate"] == "6.62"
    loan = ask(service, Operation.GET_LOANS).data["loans"][0]
    assert (loan["emis_paid"], loan["emis_left"]) == (15, 37)


def test_relationship_summary_requires_verification_and_combines_owned_records(service):
    start(service, call="anonymous")
    assert ask(service, Operation.GET_RELATIONSHIP_SUMMARY, call="anonymous").status is ControlStatus.REQUIRES
    verified(service)
    response = ask(service, Operation.GET_RELATIONSHIP_SUMMARY)
    assert response.status is ControlStatus.SUCCESS
    assert response.data["total_balance"] == "1386108"
    assert response.data["fds"][0]["interest_rate"] == "6.62"
    assert response.data["loans"][0]["emis_left"] == 37
    assert response.data["cards"][1]["available_limit"] == "89215"
    assert_masked(response)


def test_transactions_need_an_account_when_there_are_several(service):
    verified(service, caller_id=RAHUL)
    response = ask(service, Operation.GET_TRANSACTIONS)
    assert response.status is ControlStatus.REFUSED
    assert response.error_code == "account_ref_required"


def test_transactions_for_a_chosen_account(service):
    verified(service)
    account_ref = ask(service, Operation.GET_ACCOUNTS_SUMMARY).data["accounts"][0]["account_ref"]
    response = ask(service, Operation.GET_TRANSACTIONS, account_ref=account_ref, count=3)

    assert response.status is ControlStatus.SUCCESS
    assert len(response.data["transactions"]) == 3
    assert response.data["transactions"][0] == {
        "date": "2026-10-10", "description": "IMPS Transfer", "type": "debit", "amount": "7942",
    }
    assert_masked(response)


def test_transaction_count_is_bounded(service):
    verified(service)
    account_ref = ask(service, Operation.GET_ACCOUNTS_SUMMARY).data["accounts"][0]["account_ref"]
    for count in (0, 11, "5", True):
        response = ask(service, Operation.GET_TRANSACTIONS, account_ref=account_ref, count=count)
        assert response.error_code == "invalid_arguments"


def test_bank_outage_is_reported_honestly(service, bank):
    verified(service)
    bank.available = False
    response = ask(service, Operation.GET_ACCOUNTS_SUMMARY)
    assert response.status is ControlStatus.FAILED
    assert response.error_code == "bank_unavailable"
    assert response.data == {}
