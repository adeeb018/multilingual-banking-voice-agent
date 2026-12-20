"""Tests for B2.3.2 — Personal banking spoken-number formatting & negative INR."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers import intent_handlers as intent_handlers_module
from app.handlers.intent_handlers import submit_control_for_operation
from app.nlu.schemas import ConfirmationSignal, Intent, NLUEntities, NLUResult, Sentiment
from app.response.spoken_numbers import format_spoken_text
from app.state.conversation_state import ConversationState


def _event(transcript: str, *, language: str = "en") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-B232",
        turn_id="t1",
        transcript=transcript,
        detected_language=language,
        stt_confidence=0.96,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _nlu(language: str = "en") -> NLUResult:
    return NLUResult(
        intent=Intent.PERSONAL_BANKING_QUERY,
        confidence=0.95,
        language=language,
        entities=NLUEntities(),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def _mock_control(data: dict[str, Any]) -> tuple[ControlClient, list[dict[str, Any]]]:
    reqs: list[dict[str, Any]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        reqs.append(body)
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data=data).model_dump(mode="json"),
        )

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(_dispatch)), reqs


def test_1_negative_positive_and_decimal_inr_formatting() -> None:
    assert format_spoken_text("-₹45,000.50", "en") == "minus forty five thousand rupees and fifty paise"
    assert format_spoken_text("-Rs. 45,000.50", "en") == "minus forty five thousand rupees and fifty paise"
    assert format_spoken_text("-INR 45,000.50", "en") == "minus forty five thousand rupees and fifty paise"
    assert format_spoken_text("₹45,000.50", "en") == "forty five thousand rupees and fifty paise"
    assert format_spoken_text("₹1,25,000.05", "en") == "one lakh twenty five thousand rupees and five paise"
    assert format_spoken_text("₹100 - ₹200", "en") == "one hundred rupees - two hundred rupees"


def test_2_get_accounts_summary_spoken_preserves_masked_account() -> None:
    payload = {
        "accounts": [{"account_type": "savings", "masked_account_no": "XXXXXX4821", "balance": "25000.50"}],
        "total_balance": "125000.50",
    }
    client, _ = _mock_control(payload)
    state = ConversationState(call_session_id="CS-B232", identified=True)

    resp = asyncio.run(
        submit_control_for_operation(
            _event("What is my account balance?"),
            _nlu("en"),
            state,
            client,
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert "XXXXXX" not in resp.spoken_response
    assert "account ending in 4821" in resp.spoken_response
    assert "twenty five thousand rupees and fifty paise" in resp.spoken_response.lower()
    assert "one lakh twenty five thousand rupees and fifty paise" in resp.spoken_response.lower()
    assert "₹" not in resp.spoken_response
    # Raw payload dict was not mutated
    assert payload["accounts"][0]["balance"] == "25000.50"


def test_3_get_fds_spoken_formats_amount_and_pct_preserves_date() -> None:
    client, _ = _mock_control(
        {
            "fds": [
                {
                    "amount": "150000",
                    "interest_rate": "7.25",
                    "maturity_date": "2026-12-31",
                }
            ]
        }
    )
    state = ConversationState(call_session_id="CS-B232", identified=True)

    resp = asyncio.run(
        submit_control_for_operation(
            _event("Show my fixed deposits"),
            _nlu("en"),
            state,
            client,
            operation=Operation.GET_FDS,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert "one lakh fifty thousand rupees" in resp.spoken_response.lower()
    assert "seven point two five percent" in resp.spoken_response.lower()
    assert "2026-12-31" in resp.spoken_response


def test_4_get_loans_spoken_formats_amounts_and_emi_counts_preserves_date() -> None:
    client, _ = _mock_control(
        {
            "loans": [
                {
                    "outstanding": "250000",
                    "emi_amount": "12500",
                    "emis_paid": 18,
                    "emis_left": 42,
                    "next_emi_date": "2026-02-05",
                }
            ]
        }
    )
    state = ConversationState(call_session_id="CS-B232", identified=True)

    resp = asyncio.run(
        submit_control_for_operation(
            _event("Check my loan details"),
            _nlu("en"),
            state,
            client,
            operation=Operation.GET_LOANS,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert "two lakh fifty thousand rupees" in resp.spoken_response.lower()
    assert "twelve thousand five hundred rupees" in resp.spoken_response.lower()
    assert "eighteen" in resp.spoken_response.lower()
    assert "forty two" in resp.spoken_response.lower()
    assert "2026-02-05" in resp.spoken_response


def test_5_get_recent_transactions_spoken_preserves_account_and_dates() -> None:
    client, _ = _mock_control(
        {
            "masked_account_no": "XXXXXX4821",
            "transactions": [
                {"date": "2026-02-01", "type": "debit", "amount": "1500", "description": "UPI Grocery"},
            ],
        }
    )
    state = ConversationState(call_session_id="CS-B232", identified=True)

    resp = asyncio.run(
        submit_control_for_operation(
            _event("Recent transactions"),
            _nlu("en"),
            state,
            client,
            operation=Operation.GET_TRANSACTIONS,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert "XXXXXX" not in resp.spoken_response
    assert "account ending in 4821" in resp.spoken_response
    assert "2026-02-01" in resp.spoken_response
    assert "one thousand five hundred rupees" in resp.spoken_response.lower()


@pytest.mark.parametrize(
    ("lang", "expected_fragment"),
    [
        ("hi", "हज़ार रुपये"),
        ("hinglish", "hazaar rupaye"),
        ("ml", "ആയിരം രൂപ"),
    ],
)
def test_6_multilingual_personal_banking_spoken_formatting(
    lang: str,
    expected_fragment: str,
) -> None:
    client, _ = _mock_control(
        {
            "accounts": [{"account_type": "savings", "masked_account_no": "XXXXXX4821", "balance": "25000"}],
            "total_balance": "25000",
        }
    )
    state = ConversationState(call_session_id="CS-B232", current_language=lang, identified=True)

    resp = asyncio.run(
        submit_control_for_operation(
            _event("Balance", language=lang),
            _nlu(lang),
            state,
            client,
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert "XXXXXX" not in resp.spoken_response
    assert "4821" in resp.spoken_response
    assert expected_fragment in resp.spoken_response


def test_7_get_cards_remains_excluded_from_spoken_formatting() -> None:
    client, _ = _mock_control(
        {
            "cards": [
                {
                    "card_type": "credit",
                    "last4": "4821",
                    "status": "active",
                    "credit_limit": "50000",
                    "outstanding": "10000",
                    "available_limit": "40000",
                }
            ]
        }
    )
    state = ConversationState(call_session_id="CS-B232", identified=True)

    resp = asyncio.run(
        submit_control_for_operation(
            _event("Show my cards"),
            _nlu("en"),
            state,
            client,
            operation=Operation.GET_CARDS,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert "4821" in resp.spoken_response
    assert "₹50,000" in resp.spoken_response


def test_8_format_spoken_text_called_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _counting_formatter(text: str, language: str = "en") -> str:
        nonlocal calls
        calls += 1
        return format_spoken_text(text, language)

    monkeypatch.setattr(intent_handlers_module, "format_spoken_text", _counting_formatter)
    client, _ = _mock_control(
        {
            "accounts": [{"account_type": "savings", "masked_account_no": "XXXXXX4821", "balance": "25000"}],
            "total_balance": "25000",
        }
    )
    state = ConversationState(call_session_id="CS-B232", identified=True)

    asyncio.run(
        submit_control_for_operation(
            _event("Balance"),
            _nlu("en"),
            state,
            client,
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )
    )
    assert calls == 1


def test_9_protected_reference_ids_and_card_suffix_unaffected() -> None:
    text = "Card block reference BLK-9981 for card ending in 4821. Balance ₹5,000."
    out = format_spoken_text(text, "en")
    assert "BLK-9981" in out
    assert "ending in 4821" in out
    assert "five thousand rupees" in out
