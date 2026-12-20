from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest

from contracts import (
    AuthLevel,
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import (
    format_account_selection_options,
    match_account_ref_from_summary,
)
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.response.banking_formatter import (
    BankingResponseFormatter,
    extract_account_last4,
    format_account_display,
)
from app.state.conversation_state import ConversationState, PendingControlRequest


def test_1_get_transactions_success_uses_ending_in_format() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_transactions(
        {
            "masked_account_no": "XXXXXX0002",
            "transactions": [
                {
                    "date": "2026-02-01",
                    "type": "debit",
                    "amount": "1500.00",
                    "description": "UPI Payment",
                }
            ],
        },
        "en",
    )
    assert "account ending in 0002" in resp.text
    assert "XXXXXX" not in resp.text


def test_2_get_transactions_empty_uses_ending_in_format() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_transactions(
        {"masked_account_no": "XXXXXX0002", "transactions": []},
        "en",
    )
    assert "account ending in 0002" in resp.text
    assert "XXXXXX" not in resp.text


def test_3_account_summary_uses_ending_in_format() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_account_summary(
        {
            "accounts": [
                {
                    "account_type": "digital",
                    "masked_account_no": "XXXXXX0001",
                    "balance": "10000.00",
                }
            ],
            "total_balance": "10000.00",
        },
        "en",
    )
    assert "digital account ending in 0001" in resp.text
    assert "XXXXXX" not in resp.text


def test_4_account_selection_prompts_use_centralized_format() -> None:
    accounts = [
        {"account_ref": "acct-1", "account_type": "digital", "masked_account_no": "XXXXXX0001"},
        {"account_ref": "acct-2", "account_type": "savings", "masked_account_no": "XXXXXX0002"},
    ]
    for lang in ("en", "hi", "hinglish", "ml"):
        options = format_account_selection_options(accounts, language=lang)
        assert "0001" in options
        assert "0002" in options
        assert "XXXXXX" not in options
        assert "acct-" not in options


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_5_multilingual_templates_never_include_xxxxxx(lang: str) -> None:
    formatter = BankingResponseFormatter()
    tx_resp = formatter.format_transactions(
        {
            "masked_account_no": "XXXXXX0002",
            "transactions": [
                {
                    "date": "2026-02-01",
                    "type": "debit",
                    "amount": "500",
                    "description": "ATM",
                }
            ],
        },
        lang,
    )
    tx_empty = formatter.format_transactions(
        {"masked_account_no": "XXXXXX0002", "transactions": []},
        lang,
    )
    summary_resp = formatter.format_account_summary(
        {
            "accounts": [
                {
                    "account_type": "savings",
                    "masked_account_no": "XXXXXX0001",
                    "balance": "25000",
                }
            ],
            "total_balance": "25000",
        },
        lang,
    )
    for rendered in (tx_resp.text, tx_empty.text, summary_resp.text):
        assert "XXXXXX" not in rendered
    assert "0002" in tx_resp.text
    assert "0002" in tx_empty.text
    assert "0001" in summary_resp.text


def test_6_missing_or_invalid_account_does_not_fabricate_suffix() -> None:
    for bad in (None, "", "XXXXXX", "12", "invalid"):
        assert extract_account_last4(bad) is None
        assert format_account_display(bad, "en") is None

    formatter = BankingResponseFormatter()
    tx_resp = formatter.format_transactions(
        {
            "masked_account_no": "XXXXXX",
            "transactions": [
                {
                    "date": "2026-02-01",
                    "type": "debit",
                    "amount": "500",
                    "description": "ATM",
                }
            ],
        },
        "en",
    )
    assert tx_resp.text.startswith("Here are your recent transactions:")
    assert "XXXXXX" not in tx_resp.text

    tx_empty = formatter.format_transactions(
        {"masked_account_no": None, "transactions": []},
        "en",
    )
    assert "XXXXXX" not in tx_empty.text
    assert "for that account" in tx_empty.text


def test_7_full_account_number_input_exposes_only_last4() -> None:
    display = format_account_display("12345678900002", "en")
    assert display == "account ending in 0002"
    assert "1234567890" not in display
    assert "XXXXXX" not in display


def test_8_account_matching_and_end_to_end_transactions_preserve_account_ref() -> None:
    accounts = [
        {"account_ref": "acct-ref-1", "account_type": "digital", "masked_account_no": "XXXXXX0001"},
        {"account_ref": "acct-ref-2", "account_type": "digital", "masked_account_no": "XXXXXX0002"},
    ]
    matched = match_account_ref_from_summary({"accounts": accounts}, last4="0002")
    assert matched == ("acct-ref-2", "matched", [accounts[1]])

    captured_requests: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        import json

        if request.method == "GET" and request.url.path.startswith("/sessions/"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-MASK-1",
                    "identified": True,
                    "auth_level": "L2",
                    "masked_mobile": "98XXXXXX10",
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        if request.method == "POST" and request.url.path == "/control":
            body = json.loads(request.content.decode())
            captured_requests.append(body)
            op = body["operation"]
            if op == "get_accounts_summary":
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.SUCCESS,
                        data={"accounts": accounts, "total_balance": "300.00"},
                    ).model_dump(mode="json"),
                )
            if op == "get_transactions":
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.SUCCESS,
                        data={
                            "masked_account_no": "XXXXXX0002",
                            "transactions": [
                                {
                                    "date": "2026-02-01",
                                    "type": "debit",
                                    "amount": "1500.00",
                                    "description": "UPI Grocery",
                                }
                            ],
                        },
                    ).model_dump(mode="json"),
                )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    client = ControlClient(base_url="http://control.test", transport=transport)
    state = ConversationState(
        call_session_id="CS-MASK-1",
        identified=True,
        current_intent=Intent.PERSONAL_BANKING_QUERY,
        current_step="selecting_account",
        entities={"account_options": accounts},
        pending_control_request=PendingControlRequest(
            operation=Operation.GET_TRANSACTIONS,
            arguments={"count": 5},
            origin_intent=Intent.PERSONAL_BANKING_QUERY.value,
            required_auth_level=AuthLevel.L2_VERIFIED,
        ),
    )

    event = UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-MASK-1",
        turn_id="t2",
        transcript="0002",
        detected_language="en",
        stt_confidence=0.96,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )
    nlu = NLUResult(
        intent=Intent.PERSONAL_BANKING_QUERY,
        language="en",
        confidence=0.95,
        entities=NLUEntities(
            personal_query_type=PersonalQueryType.TRANSACTIONS,
        ),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )
    async def _fake_analyze(*args, **kwargs):
        return nlu

    with patch("app.nlu.nlu_service.analyze", side_effect=_fake_analyze):
        resp = asyncio.run(process_turn(event, state, control_client=client))

    assert resp.response_type is ResponseType.PERSONAL_BANKING_QUERY
    assert "account ending in 0002" in resp.spoken_response
    assert "XXXXXX" not in resp.spoken_response
    assert "acct-ref-2" not in resp.spoken_response
    assert captured_requests[-1]["operation"] == "get_transactions"
    assert captured_requests[-1]["arguments"]["account_ref"] == "acct-ref-2"
