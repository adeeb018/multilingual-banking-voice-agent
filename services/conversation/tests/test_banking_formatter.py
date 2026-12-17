"""Unit tests for deterministic banking formatting and localized action templates."""

import subprocess
import sys
from pathlib import Path

import pytest
from contracts import ControlResponse, ControlStatus, HandoffQueue, Operation, Requirement

from app.response import (
    BankingResponseFormatter,
    ResponseKey,
    ResponseService,
    SupportedLanguage,
    banking_formatter,
)
from app.response.banking_formatter import _format_inr
from app.state.conversation_state import PendingAction

ALL_LANGUAGES = tuple(lang.value for lang in SupportedLanguage)


def test_account_summary_formatting_and_optional_total() -> None:
    payload = ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "accounts": [
                {
                    "account_ref": "acct_1",
                    "account_type": "savings",
                    "masked_account_no": "XXXXXX4821",
                    "balance": "25000.50",
                },
                {
                    "account_ref": "acct_2",
                    "account_type": "current",
                    "masked_account_no": "XXXXXX9900",
                    "balance": "100000",
                },
            ],
            "total_balance": "125000.50",
        },
    )
    resp = banking_formatter.format_account_summary(payload, "en")
    assert resp.language == "en"
    assert "Savings account XXXXXX4821" in resp.text
    assert "₹25,000.50" in resp.text
    assert "Current account XXXXXX9900" in resp.text
    assert "₹1,00,000.00" in resp.text
    assert "₹1,25,000.50" in resp.text

    # Without total_balance optional field
    no_total = {"accounts": payload.data["accounts"]}
    resp_no_total = banking_formatter.format_account_summary(no_total, "en")
    assert "₹25,000.50" in resp_no_total.text
    assert "Total balance" not in resp_no_total.text


def test_account_summary_never_exposes_raw_account_number() -> None:
    malformed = {
        "accounts": [
            {
                "account_type": "savings",
                "masked_account_no": "12345678901234",
                "balance": "5000",
            }
        ]
    }
    resp = banking_formatter.format_account_summary(malformed, "en")
    assert "12345678901234" not in resp.text
    assert "XXXXXX1234" in resp.text


def test_card_formatting_debit_and_credit_with_and_without_optional_fields() -> None:
    payload = ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "cards": [
                {
                    "card_ref": "card_1",
                    "card_type": "debit",
                    "variant": "Royale",
                    "last4": "4821",
                    "status": "active",
                    "controls": {"ECOM": True, "POS": True, "ATM": False},
                },
                {
                    "card_ref": "card_2",
                    "card_type": "credit",
                    "variant": "Altura Plus",
                    "last4": "9012",
                    "status": "active",
                    "credit_limit": "100000",
                    "outstanding": "15000",
                    "available_limit": "85000",
                },
                {
                    # Credit card missing optional limit fields and variant
                    "card_type": "credit",
                    "last4": "3344",
                    "status": "blocked",
                },
            ]
        },
    )
    resp = banking_formatter.format_cards(payload, "en")
    assert "Royale debit card ending in 4821 is active" in resp.text
    assert "Altura Plus credit card ending in 9012 is active" in resp.text
    assert "credit limit of ₹1,00,000.00" in resp.text
    assert "outstanding balance of ₹15,000.00" in resp.text
    assert "available limit of ₹85,000.00" in resp.text
    assert "credit card ending in 3344 is blocked." in resp.text


def test_fd_and_loan_formatting() -> None:
    fd_resp = banking_formatter.format_fds(
        {
            "fds": [
                {
                    "fd_ref": "fd_1",
                    "amount": "150000",
                    "interest_rate": "7.25",
                    "maturity_date": "2027-06-15",
                }
            ]
        },
        "en",
    )
    assert "₹1,50,000.00" in fd_resp.text
    assert "7.25%" in fd_resp.text
    assert "2027-06-15" in fd_resp.text

    loan_resp = banking_formatter.format_loans(
        {
            "loans": [
                {
                    "loan_ref": "loan_1",
                    "outstanding": "250000",
                    "emi_amount": "12500.50",
                    "emis_paid": 12,
                    "emis_left": 24,
                    "next_emi_date": "2027-01-05",
                }
            ]
        },
        "en",
    )
    assert "₹2,50,000.00" in loan_resp.text
    assert "₹12,500.50" in loan_resp.text
    assert "12 EMIs paid" in loan_resp.text
    assert "24 remaining" in loan_resp.text
    assert "2027-01-05" in loan_resp.text


def test_transaction_formatting_and_max_five_cap() -> None:
    txns = [
        {
            "date": f"2026-12-1{i}",
            "description": f"Merchant {i}",
            "type": "debit" if i % 2 else "credit",
            "amount": f"{100 + i}.25",
        }
        for i in range(1, 8)
    ]
    resp = banking_formatter.format_transactions(
        {"masked_account_no": "XXXXXX4821", "transactions": txns},
        "en",
    )
    assert "XXXXXX4821" in resp.text
    for i in range(1, 6):
        assert f"Merchant {i}" in resp.text
        assert f"₹{100 + i}.25" in resp.text
    assert "Merchant 6" not in resp.text
    assert "Merchant 7" not in resp.text


def test_interest_rate_shapes_fd_nre_nro_savings_and_loan() -> None:
    fd_payload = {
        "product": "fixed_deposit",
        "tenure": "12 Months 1 Day to 15 Months",
        "rate_pct": 7.25,
        "senior_citizen_rate_applied": False,
        "senior_citizen_rate_pct": 7.75,
        "applies_to": "deposits below 3 crore",
        "non_callable_rate_pct": 7.5,
        "non_callable_applies_to": "non-callable deposits from 1 crore to below 3 crore",
        "effective_date": "2026-01-01",
        "source_id": "chunk-fd-1",
    }
    fd_resp = banking_formatter.format_rate(fd_payload, "en")
    assert "7.25%" in fd_resp.text
    assert "12 Months 1 Day to 15 Months" in fd_resp.text
    assert "7.75%" in fd_resp.text
    assert "7.5%" in fd_resp.text
    assert "2026-01-01" in fd_resp.text

    # When senior citizen rate is already applied, do not duplicate senior detail
    nre_payload = {
        "product": "nre_fd",
        "tenure": "18 Months",
        "rate_pct": 7.1,
        "senior_citizen_rate_applied": True,
        "senior_citizen_rate_pct": None,
        "applies_to": "deposits below 3 crore",
        "non_callable_rate_pct": None,
        "effective_date": None,
    }
    nre_resp = banking_formatter.format_rate(nre_payload, "en")
    assert "NRE fixed deposit" in nre_resp.text
    assert "7.1%" in nre_resp.text
    assert "Effective date" not in nre_resp.text

    nro_resp = banking_formatter.format_rate(
        {"product": "nro_fd", "tenure": "2 Years", "rate_pct": 6.8},
        "en",
    )
    assert "NRO fixed deposit" in nro_resp.text
    assert "6.8%" in nro_resp.text

    savings_resp = banking_formatter.format_rate(
        {
            "product": "savings",
            "slabs": [
                {"from_inr": 0, "to_inr_exclusive": 100000, "slab_type": "incremental", "rate_pct": 3.0},
                {"from_inr": 100000, "to_inr_exclusive": None, "slab_type": "incremental", "rate_pct": 5.0},
            ],
            "same_for_senior_citizens": True,
            "effective_date": "2026-02-01",
        },
        "en",
    )
    assert "₹0.00 to below ₹1,00,000.00 at 3%" in savings_resp.text
    assert "₹1,00,000.00 and above at 5%" in savings_resp.text
    assert "same rates apply for senior citizens" in savings_resp.text
    assert "2026-02-01" in savings_resp.text


def test_indian_currency_formatting_and_numeric_edge_cases() -> None:
    assert _format_inr(45000.50) == "₹45,000.50"
    assert _format_inr(120000) == "₹1,20,000.00"
    assert _format_inr("1250000.75") == "₹12,50,000.75"
    assert _format_inr(0) == "₹0.00"
    assert _format_inr("-0.001") == "₹0.00"
    assert _format_inr(-45000.50) == "-₹45,000.50"
    assert _format_inr("100.555") == "₹100.56"
    for invalid in (None, True, "", "NaN", "bad", float("inf"), float("-inf")):
        assert _format_inr(invalid) is None


def test_senior_citizen_rate_included_when_returned_even_if_applied() -> None:
    resp = banking_formatter.format_rate(
        {
            "product": "fixed_deposit",
            "tenure": "1 Year",
            "rate_pct": 7.75,
            "senior_citizen_rate_applied": True,
            "senior_citizen_rate_pct": 7.75,
            "applies_to": "deposits below 3 crore",
        },
        "en",
    )
    assert "7.75%" in resp.text
    assert "senior citizen rate is 7.75%" in resp.text


def test_app_response_imports_cleanly_without_circular_import() -> None:
    service_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", "from app.response.template_responses import ResponseKey; from app.response import banking_formatter; assert ResponseKey.GREETING and banking_formatter"],
        cwd=str(service_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    loan_resp = banking_formatter.format_rate(
        {
            "product": "loan",
            "loan": "personal_loan",
            "name": "Personal Loan",
            "max_rate_pct": 16.5,
            "rate_as_printed": "10.75% - 16.50% p.a.",
            "processing_fee_as_printed": "Up to 2% of loan amount",
            "effective_date": "2026-03-01",
        },
        "en",
    )
    assert "Personal Loan" in loan_resp.text
    assert "10.75% - 16.50% p.a." in loan_resp.text
    assert "Up to 2% of loan amount" in loan_resp.text
    assert "2026-03-01" in loan_resp.text


def test_empty_lists_and_malformed_data_never_raise() -> None:
    assert banking_formatter.format_account_summary({"accounts": []}, "en").text == (
        "I could not find any accounts on your profile."
    )
    assert banking_formatter.format_cards({"cards": []}, "en").text == (
        "I could not find any cards on your profile."
    )
    assert banking_formatter.format_fds({"fds": []}, "en").text == (
        "I could not find any fixed deposits on your profile."
    )
    assert banking_formatter.format_loans({"loans": []}, "en").text == (
        "I could not find any active loans on your profile."
    )
    assert "XXXXXX4821" in banking_formatter.format_transactions(
        {"masked_account_no": "XXXXXX4821", "transactions": []}, "en"
    ).text
    assert "that account" in banking_formatter.format_transactions({"transactions": []}, "en").text

    for malformed in (None, "bad", {"accounts": "not-a-list"}, {"accounts": [{"balance": "NaN"}]}):
        assert banking_formatter.format_account_summary(malformed, "en").text
        assert banking_formatter.format_cards(malformed, "en").text
        assert banking_formatter.format_fds(malformed, "en").text
        assert banking_formatter.format_loans(malformed, "en").text
        assert banking_formatter.format_transactions(malformed, "en").text
        assert banking_formatter.format_rate(malformed, "en").text


def test_confirmation_read_back_card_block_card_control_and_expired() -> None:
    # L1 lost card block WITHOUT last4 (Section C omits last4 when caller didn't supply it)
    lost_pending = PendingAction(
        action_id="AC-1",
        confirmation_token="tok-1",
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_type": "debit", "reason": "lost"},
        read_back={"operation": "request_card_block", "card_type": "debit", "reason": "lost"},
        transfer_to=HandoffQueue.FRAUD_AND_DISPUTES,
    )
    lost_prompt = banking_formatter.format_confirmation_read_back(lost_pending, "en")
    assert "debit card" in lost_prompt.text
    assert "lost" in lost_prompt.text
    assert "ending in" not in lost_prompt.text

    # Card control read-back directly from ControlResponse
    control_req = ControlResponse(
        status=ControlStatus.REQUIRES,
        requires=Requirement.CONFIRMATION,
        action_id="AC-2",
        confirmation_token="tok-2",
        data={
            "read_back": {
                "operation": "request_card_control",
                "card_type": "debit",
                "variant": "Royale",
                "last4": "4821",
                "channel": "ECOM",
                "enabled": False,
            },
            "expires_in_seconds": 60,
        },
    )
    ctrl_prompt = banking_formatter.format_confirmation_read_back(control_req, "en")
    assert "disable" in ctrl_prompt.text
    assert "online (ECOM)" in ctrl_prompt.text
    assert "Royale debit card ending in 4821" in ctrl_prompt.text

    expired_prompt = banking_formatter.format_confirmation_read_back(
        control_req, "en", expired=True
    )
    assert "expired" in expired_prompt.text.lower()
    assert "4821" in expired_prompt.text


def test_action_outcomes_and_human_handoff_rules() -> None:
    # Success WITH reference ID and escalation queue
    success_resp = ControlResponse(
        status=ControlStatus.SUCCESS,
        action_id="AC-1",
        result_id="AC-1",
        reference_id="BLK-9981",
        data={
            "operation": "request_card_block",
            "state": "executed",
            "transfer_to": "fraud_and_disputes",
        },
    )
    ok = banking_formatter.format_action_outcome(success_resp, "en")
    assert "BLK-9981" in ok.text
    assert "fraud and disputes" in ok.text

    # Success WITHOUT reference_id must NEVER claim success
    no_ref_resp = ControlResponse(
        status=ControlStatus.SUCCESS,
        action_id="AC-1",
        reference_id=None,
        data={"operation": "request_card_block"},
    )
    not_claimed = banking_formatter.format_action_outcome(no_ref_resp, "en")
    assert "could not confirm" in not_claimed.text.lower()

    # Refused, Failed, Unknown
    refused = banking_formatter.format_action_outcome(
        ControlResponse(status=ControlStatus.REFUSED, error_code="no_change", message="Already set."),
        "en",
    )
    assert "cannot complete" in refused.text.lower()

    failed = banking_formatter.format_action_outcome(
        ControlResponse(status=ControlStatus.FAILED, error_code="bank_unavailable"),
        "en",
    )
    assert "couldn't complete" in failed.text.lower()

    unknown = banking_formatter.format_action_outcome(
        ControlResponse(status=ControlStatus.UNKNOWN, action_id="AC-1", error_code="outcome_unknown"),
        "en",
    )
    assert "could not confirm" in unknown.text.lower()
    assert "human specialist" in unknown.text.lower()

    # Human handoff preserves queue and technical reference ID
    handoff = banking_formatter.format_human_handoff(
        ControlResponse(
            status=ControlStatus.SUCCESS,
            result_id="HO-1234ABCD",
            data={
                "transfer_to": "fraud_and_disputes",
                "handoff": {"handoff_id": "HO-1234ABCD", "queue": "fraud_and_disputes"},
            },
        ),
        "en",
    )
    assert "HO-1234ABCD" in handoff.text
    assert "fraud and disputes" in handoff.text


@pytest.mark.parametrize("language", ALL_LANGUAGES)
def test_all_four_languages_render_all_categories_without_unresolved_placeholders(
    language: str,
) -> None:
    samples = [
        banking_formatter.format_control_response(
            Operation.GET_ACCOUNTS_SUMMARY,
            ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "accounts": [{"account_type": "savings", "masked_account_no": "XXXXXX4821", "balance": "25000"}],
                    "total_balance": "25000",
                },
            ),
            language,
        ),
        banking_formatter.format_control_response(
            Operation.GET_CARDS,
            ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "cards": [
                        {"card_type": "debit", "last4": "4821", "status": "active"},
                        {
                            "card_type": "credit",
                            "last4": "9012",
                            "status": "active",
                            "credit_limit": "50000",
                            "outstanding": "10000",
                            "available_limit": "40000",
                        },
                    ]
                },
            ),
            language,
        ),
        banking_formatter.format_control_response(
            Operation.GET_FDS,
            ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"fds": [{"amount": "100000", "interest_rate": "7.25", "maturity_date": "2027-06-15"}]},
            ),
            language,
        ),
        banking_formatter.format_control_response(
            Operation.GET_LOANS,
            ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "loans": [
                        {
                            "outstanding": "250000",
                            "emi_amount": "12500",
                            "emis_paid": 12,
                            "emis_left": 24,
                            "next_emi_date": "2027-01-05",
                        }
                    ]
                },
            ),
            language,
        ),
        banking_formatter.format_control_response(
            Operation.GET_TRANSACTIONS,
            ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "masked_account_no": "XXXXXX4821",
                    "transactions": [
                        {"date": "2026-12-15", "description": "UPI", "type": "debit", "amount": "500"}
                    ],
                },
            ),
            language,
        ),
        banking_formatter.format_control_response(
            Operation.GET_RATE,
            ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "tenure": "1 Year",
                    "rate_pct": 7.25,
                    "senior_citizen_rate_pct": 7.75,
                    "non_callable_rate_pct": 7.5,
                    "effective_date": "2026-01-01",
                },
            ),
            language,
        ),
        banking_formatter.format_confirmation_read_back(
            PendingAction(
                action_id="AC-1",
                confirmation_token="tok-1",
                operation=Operation.REQUEST_CARD_CONTROL,
                read_back={
                    "operation": "request_card_control",
                    "card_type": "debit",
                    "last4": "4821",
                    "channel": "POS",
                    "enabled": True,
                },
            ),
            language,
            expired=True,
        ),
        banking_formatter.format_action_outcome(
            ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id="AC-1",
                reference_id="REF-42",
                data={"operation": "request_card_block"},
            ),
            language,
        ),
        banking_formatter.format_action_outcome(
            ControlResponse(status=ControlStatus.UNKNOWN, action_id="AC-1"),
            language,
        ),
        banking_formatter.format_human_handoff(
            ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-777",
                data={"transfer_to": "fraud_and_disputes"},
            ),
            language,
        ),
    ]
    for sample in samples:
        assert sample.language == language
        assert sample.text
        assert "{" not in sample.text
        assert "}" not in sample.text


def test_formatter_preserves_response_service_fallback_behavior() -> None:
    # Unsupported language falls back to English
    unsupported = banking_formatter.format_fds({"fds": []}, "fr")
    assert unsupported.language == "en"
    assert unsupported.text == "I could not find any fixed deposits on your profile."

    # Partial custom ResponseService missing Hindi falls back cleanly to English
    partial_service = ResponseService(
        {
            "en": {
                ResponseKey.ACTION_REFUSED.value: "Request refused cleanly.",
                ResponseKey.ACTION_UNKNOWN_OUTCOME.value: "Outcome unknown.",
            },
            "hi": {},
        }
    )
    custom_formatter = BankingResponseFormatter(response_service=partial_service)
    refused = custom_formatter.format_action_outcome(
        ControlResponse(status=ControlStatus.REFUSED),
        "hi",
    )
    assert refused.language == "en"
    assert refused.text == "Request refused cleanly."
