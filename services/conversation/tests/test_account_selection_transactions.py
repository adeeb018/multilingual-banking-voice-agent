"""Regression tests for GET_TRANSACTIONS account_ref resolution and account selection."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AgentResponseEvent,
    AuthLevel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Decision,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import ControlClient, SessionStatus
from app.handlers.conversation import handle_verification_result, process_turn, retry_pending_control_request
from app.handlers.intent_handlers import (
    apply_non_auth_control_response,
    extract_account_ordinal,
    format_account_selection_options,
    match_account_ref_from_summary,
)
from app.main import app
from app.nlu import nlu_service
from app.nlu.schemas import (
    AccountType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.response import ResponseKey, response_service
from app.sanitization import extract_account_suffix
from app.state.conversation_state import ConversationState, PendingControlRequest


class _FakeControlClient:
    """In-memory Section C double recording all control calls."""

    is_configured = True

    def __init__(
        self,
        *,
        accounts: list[dict[str, Any]],
        identified: bool = True,
        auth_level: AuthLevel = AuthLevel.L1_IDENTIFIED,
    ) -> None:
        self.accounts = accounts
        self.identified = identified
        self.auth_level = auth_level
        self.requests: list[ControlRequest] = []

    async def get_session_status(self, call_session_id: str) -> SessionStatus:
        return SessionStatus(
            call_session_id=call_session_id,
            identified=self.identified,
            auth_level=self.auth_level,
            attempts_left=3,
            verification_locked=False,
        )

    async def submit_control(self, request: ControlRequest) -> ControlResponse:
        self.requests.append(request)
        if request.operation is Operation.GET_ACCOUNTS_SUMMARY:
            if self.auth_level is not AuthLevel.L2_VERIFIED:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                )
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"accounts": self.accounts, "total_balance": "15000.00"},
            )

        if request.operation is Operation.GET_TRANSACTIONS:
            if self.auth_level is not AuthLevel.L2_VERIFIED:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                )
            account_ref = request.arguments.get("account_ref")
            if not account_ref:
                if len(self.accounts) != 1:
                    return ControlResponse(
                        status=ControlStatus.REFUSED,
                        error_code="account_ref_required",
                        message="Which account would you like me to check?",
                    )
                matched_account = self.accounts[0]
            else:
                matched_account = next(
                    (a for a in self.accounts if a["account_ref"] == account_ref),
                    None,
                )
                if matched_account is None:
                    return ControlResponse(
                        status=ControlStatus.REFUSED,
                        error_code="account_not_found",
                        message="Account not found.",
                    )
            count = int(request.arguments.get("count", 5))
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "masked_account_no": matched_account["masked_account_no"],
                    "transactions": [
                        {
                            "date": "2026-03-01",
                            "description": "UPI Payment",
                            "amount": "250.00",
                            "type": "DEBIT",
                        }
                    ][:count],
                },
            )

        raise AssertionError(f"Unexpected operation: {request.operation}")


def _stub_nlu(monkeypatch: pytest.MonkeyPatch, results: list[NLUResult]) -> list[str]:
    seen_transcripts: list[str] = []
    queue = list(results)

    async def _fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        seen_transcripts.append(transcript)
        if not queue:
            raise AssertionError(f"Unexpected NLU call for {transcript!r}")
        return queue.pop(0)

    monkeypatch.setattr(nlu_service, "analyze", _fake_analyze)
    return seen_transcripts


def _transcript(text: str, *, call_id: str, turn_id: str, lang: str = "en") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=text,
        detected_language=lang,
        stt_confidence=0.98,
        barge_in=False,
    )


def _ver_event(*, call_id: str, turn_id: str) -> VerificationResultEvent:
    return VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        verified=True,
        auth_level=AuthLevel.L2_VERIFIED,
        attempts_left=3,
        verification_locked=False,
    )


def _make_state(call_id: str = "CALL-ACCT-SEL") -> ConversationState:
    return ConversationState(call_session_id=call_id, current_language="en")


def test_match_account_ref_from_summary_outcomes() -> None:
    summary = {
        "accounts": [
            {
                "account_ref": "acct-sav-1",
                "account_type": "SAVINGS",
                "masked_account_no": "XXXXXX1234",
            },
            {
                "account_ref": "acct-cur-1",
                "account_type": "CURRENT",
                "masked_account_no": "XXXXXX5678",
            },
        ]
    }
    ref, status, _ = match_account_ref_from_summary(summary, account_type="SAVINGS")
    assert (ref, status) == ("acct-sav-1", "matched")

    ref, status, _ = match_account_ref_from_summary(summary, last4="5678")
    assert (ref, status) == ("acct-cur-1", "matched")

    ref, status, matches = match_account_ref_from_summary(summary)
    assert ref is None
    assert status == "ambiguous"
    assert len(matches) == 2

    ref, status, available = match_account_ref_from_summary(summary, last4="9999")
    assert ref is None
    assert status == "not_found"
    assert len(available) == 2


def test_single_account_auto_resolves_after_l2_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        call_id = "CALL-SINGLE-ACCT"
        state = _make_state(call_id)
        client = _FakeControlClient(
            accounts=[
                {
                    "account_ref": "acct-only-1",
                    "account_type": "SAVINGS",
                    "masked_account_no": "XXXXXX4821",
                    "balance": "12000.00",
                }
            ],
            auth_level=AuthLevel.L1_IDENTIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.TRANSACTIONS,
                        transaction_count=5,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp1 = await process_turn(
            _transcript("I need to know my last 5 transactions", call_id=call_id, turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp1.response_type is ResponseType.VERIFICATION_REQUIRED
        assert state.pending_control_request is not None
        assert state.pending_control_request.arguments["count"] == 5

        client.auth_level = AuthLevel.L2_VERIFIED
        ver_event = _ver_event(call_id=call_id, turn_id="t1")
        handle_verification_result(ver_event, state)
        resp2 = await retry_pending_control_request(ver_event, state, control_client=client)

        assert resp2.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "4821" in resp2.spoken_response
        tx_calls = [r for r in client.requests if r.operation is Operation.GET_TRANSACTIONS]
        # 1 initial L2-gated call + 1 resolved retry call (no duplicate retry)
        assert len(tx_calls) == 2
        assert tx_calls[1].arguments == {"count": 5, "account_ref": "acct-only-1"}
        assert state.current_step == "completed"
        assert "account_ref" not in state.entities

    asyncio.run(_run())


def test_multiple_accounts_clarify_and_select_by_type_preserving_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        call_id = "CALL-MULTI-TYPE"
        state = _make_state(call_id)
        client = _FakeControlClient(
            accounts=[
                {
                    "account_ref": "acct-sav-1",
                    "account_type": "SAVINGS",
                    "masked_account_no": "XXXXXX1234",
                    "balance": "10000.00",
                },
                {
                    "account_ref": "acct-cur-1",
                    "account_type": "CURRENT",
                    "masked_account_no": "XXXXXX5678",
                    "balance": "5000.00",
                },
            ],
            auth_level=AuthLevel.L1_IDENTIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.TRANSACTIONS,
                        transaction_count=5,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                # Simulate NLU returning ACCOUNTS_SUMMARY instead of TRANSACTIONS on selection turn
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY,
                        account_type=AccountType.SAVINGS,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.90,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        resp1 = await process_turn(
            _transcript("Show my last 5 transactions", call_id=call_id, turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp1.response_type is ResponseType.VERIFICATION_REQUIRED

        client.auth_level = AuthLevel.L2_VERIFIED
        ver_event = _ver_event(call_id=call_id, turn_id="t1")
        handle_verification_result(ver_event, state)
        resp2 = await retry_pending_control_request(ver_event, state, control_client=client)

        assert resp2.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert state.current_step == "selecting_account"
        assert state.entities["transaction_count"] == 5
        assert state.entities["personal_query_type"] == "TRANSACTIONS"
        assert "1234" in resp2.spoken_response and "5678" in resp2.spoken_response

        resp3 = await process_turn(
            _transcript("My savings account", call_id=call_id, turn_id="t2"),
            state,
            control_client=client,
        )
        assert resp3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "1234" in resp3.spoken_response
        tx_calls = [r for r in client.requests if r.operation is Operation.GET_TRANSACTIONS]
        assert len(tx_calls) == 2
        assert tx_calls[1].arguments == {"count": 5, "account_ref": "acct-sav-1"}
        assert state.current_step == "completed"
        assert state.entities == {}

    asyncio.run(_run())


def test_select_by_bare_last_four_digits_and_security_preserves_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        call_id = "CALL-LAST4"
        state = _make_state(call_id)
        client = _FakeControlClient(
            accounts=[
                {
                    "account_ref": "acct-sav-1",
                    "account_type": "SAVINGS",
                    "masked_account_no": "XXXXXX1234",
                },
                {
                    "account_ref": "acct-sav-2",
                    "account_type": "SAVINGS",
                    "masked_account_no": "XXXXXX5678",
                },
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        seen = _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.TRANSACTIONS,
                        transaction_count=5,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(account_type=AccountType.SAVINGS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.90,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.UNKNOWN,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.0,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        # Turn 1: already L2-verified -> GET_TRANSACTIONS returns account_ref_required fallback
        resp1 = await process_turn(
            _transcript("Last 5 transactions please", call_id=call_id, turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp1.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert state.current_step == "selecting_account"
        assert state.entities["transaction_count"] == 5

        # Turn 2: ambiguous account_type ("savings" matches 2 accounts) -> asks for last 4 digits
        resp2 = await process_turn(
            _transcript("savings", call_id=call_id, turn_id="t2"),
            state,
            control_client=client,
        )
        assert resp2.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert state.current_step == "selecting_account"
        assert "last four digits" in resp2.spoken_response.lower()

        # Turn 3: credential input must trigger SECURITY_WARNING and keep selecting_account
        resp_sec = await process_turn(
            _transcript("my PIN is 5678", call_id=call_id, turn_id="t3"),
            state,
            control_client=client,
        )
        assert resp_sec.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert "pin" in resp_sec.spoken_response.lower()
        assert state.current_step == "selecting_account"

        # Turn 4: bare 4 digits "5678" accepted without calling LLM (nlu_service short-circuits)
        monkeypatch.undo()
        resp3 = await process_turn(
            _transcript("5678", call_id=call_id, turn_id="t4"),
            state,
            control_client=client,
        )
        assert resp3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "5678" in resp3.spoken_response
        assert len(seen) == 3
        tx_calls = [r for r in client.requests if r.operation is Operation.GET_TRANSACTIONS]
        assert tx_calls[-1].arguments == {"count": 5, "account_ref": "acct-sav-2"}
        assert state.current_step == "completed"

    asyncio.run(_run())


def test_unmatched_selection_and_no_stale_account_ref_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        call_id = "CALL-UNMATCHED-STALE"
        state = _make_state(call_id)
        client = _FakeControlClient(
            accounts=[
                {
                    "account_ref": "acct-sav-1",
                    "account_type": "SAVINGS",
                    "masked_account_no": "XXXXXX1234",
                },
                {
                    "account_ref": "acct-cur-1",
                    "account_type": "CURRENT",
                    "masked_account_no": "XXXXXX5678",
                },
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.TRANSACTIONS,
                        transaction_count=5,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.UNKNOWN,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.5,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(account_type=AccountType.CURRENT),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                # New unrelated transaction query later must NOT reuse acct-cur-1
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.TRANSACTIONS,
                        transaction_count=3,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        await process_turn(
            _transcript("Last 5 transactions", call_id=call_id, turn_id="t1"),
            state,
            control_client=client,
        )
        assert state.current_step == "selecting_account"

        # Unmatched last4 -> asks again with options and keeps transaction_count=5
        resp_bad = await process_turn(
            _transcript("ending in 9999", call_id=call_id, turn_id="t2"),
            state,
            control_client=client,
        )
        assert resp_bad.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert state.current_step == "selecting_account"
        assert state.entities["transaction_count"] == 5
        assert "9999" not in state.entities.values()

        # Valid selection completes workflow and clears selection entities
        resp_ok = await process_turn(
            _transcript("current account", call_id=call_id, turn_id="t3"),
            state,
            control_client=client,
        )
        assert resp_ok.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "5678" in resp_ok.spoken_response
        assert state.entities == {}

        # Subsequent transactions request must prompt again rather than reusing acct-cur-1
        resp_next = await process_turn(
            _transcript("Last 3 transactions", call_id=call_id, turn_id="t4"),
            state,
            control_client=client,
        )
        assert resp_next.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert state.current_step == "selecting_account"
        assert state.entities["transaction_count"] == 3

    asyncio.run(_run())


def test_apply_non_auth_control_response_account_ref_required_fallback() -> None:
    state = ConversationState(
        call_session_id="CALL-FALLBACK",
        current_language="en",
        entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
    )
    event = _transcript("last 5 transactions", call_id="CALL-FALLBACK", turn_id="t1")
    ctrl_resp = ControlResponse(
        status=ControlStatus.REFUSED,
        error_code="account_ref_required",
        message="Which account would you like me to check?",
    )
    resp = apply_non_auth_control_response(
        event,
        state,
        ctrl_resp,
        operation=Operation.GET_TRANSACTIONS,
        arguments={"count": 5},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        success_response_type=ResponseType.PERSONAL_BANKING_QUERY,
        language="en",
    )
    assert resp.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
    assert state.current_step == "selecting_account"
    assert state.entities["transaction_count"] == 5
    assert state.entities["personal_query_type"] == "TRANSACTIONS"


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_account_selection_templates_localized_in_all_languages(lang: str) -> None:
    for key in (
        ResponseKey.ASK_ACCOUNT_TYPE_OR_LAST_FOUR,
        ResponseKey.ASK_ACCOUNT_LAST_FOUR,
    ):
        rendered = response_service.get_response(key, lang)
        assert rendered.language == lang
        assert rendered.text.strip()

    for key in (
        ResponseKey.ASK_ACCOUNT_SELECTION_WITH_OPTIONS,
        ResponseKey.ASK_ACCOUNT_SELECTION_UNMATCHED,
    ):
        rendered = response_service.get_response(
            key,
            lang,
            options="Savings account ending in 1234, Current account ending in 5678",
        )
        assert rendered.language == lang
        assert "1234" in rendered.text
        assert "5678" in rendered.text
        assert "XXXXXX" not in rendered.text


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_format_account_selection_options_all_languages_hides_mask_prefix(lang: str) -> None:
    accounts = [
        {
            "account_ref": "acct-secret-1",
            "account_type": "digital",
            "masked_account_no": "XXXXXX0001",
        },
        {
            "account_ref": "acct-secret-2",
            "account_type": "digital",
            "masked_account_no": "XXXXXX0002",
        },
    ]
    formatted = format_account_selection_options(accounts, language=lang)
    assert "0001" in formatted
    assert "0002" in formatted
    assert "XXXXXX" not in formatted
    assert "acct-secret" not in formatted
    if lang == "en":
        assert formatted == "Digital account ending in 0001, Digital account ending in 0002"


def test_serialized_agent_response_event_exposes_only_last4_and_preserves_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        call_id = "CALL-MASK-SAFE"
        state = _make_state(call_id)
        client = _FakeControlClient(
            accounts=[
                {
                    "account_ref": "acct-dig-1",
                    "account_type": "digital",
                    "masked_account_no": "XXXXXX0001",
                    "balance": "10000.00",
                },
                {
                    "account_ref": "acct-dig-2",
                    "account_type": "digital",
                    "masked_account_no": "XXXXXX0002",
                    "balance": "5000.00",
                },
            ],
            auth_level=AuthLevel.L1_IDENTIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(
                        personal_query_type=PersonalQueryType.TRANSACTIONS,
                        transaction_count=5,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp1 = await process_turn(
            _transcript("Show my last 5 transactions", call_id=call_id, turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp1.response_type is ResponseType.VERIFICATION_REQUIRED

        client.auth_level = AuthLevel.L2_VERIFIED
        ver_event = _ver_event(call_id=call_id, turn_id="t1")
        handle_verification_result(ver_event, state)
        resp2 = await retry_pending_control_request(ver_event, state, control_client=client)

        serialized = resp2.model_dump(mode="json")
        spoken = serialized["spoken_response"]
        assert "Digital account ending in 0001" in spoken
        assert "Digital account ending in 0002" in spoken
        assert "XXXXXX" not in spoken
        assert "acct-dig-" not in spoken
        assert state.current_step == "selecting_account"

        # Selecting by final four digits still resolves acct-dig-1 internally
        monkeypatch.undo()
        resp3 = await process_turn(
            _transcript("0001", call_id=call_id, turn_id="t2"),
            state,
            control_client=client,
        )
        assert resp3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        tx_calls = [r for r in client.requests if r.operation is Operation.GET_TRANSACTIONS]
        assert tx_calls[-1].arguments == {"count": 5, "account_ref": "acct-dig-1"}

    asyncio.run(_run())


@pytest.mark.parametrize(
    "utterance",
    [
        "0001",
        "0001.",
        "0 0 0 1",
        "The last four digits are 0001.",
        "account 0001",
        "0001 account",
        "the 0001 one",
    ],
)
def test_extract_account_suffix_variants_and_rejects_credentials(utterance: str) -> None:
    assert extract_account_suffix(utterance, allow_bare_four_digits=True) == "0001"
    assert extract_account_suffix("PIN 0001", allow_bare_four_digits=True) is None
    assert extract_account_suffix("123456789012", allow_bare_four_digits=True) is None
    assert extract_account_suffix("my account number is 123456789012", allow_bare_four_digits=True) is None


@pytest.mark.parametrize(
    ("utterance", "expected_index"),
    [
        ("The first account.", 0),
        ("first one", 0),
        ("1st", 0),
        ("पहला खाता", 0),
        ("pehla account", 0),
        ("ആദ്യത്തെ അക്കൗണ്ട്", 0),
        ("The second account.", 1),
        ("second one", 1),
        ("2nd", 1),
        ("दूसरा खाता", 1),
        ("doosra account", 1),
        ("രണ്ടാമത്തെ അക്കൗണ്ട്", 1),
        ("The third account.", 2),
        ("3rd one", 2),
        ("तीसरा खाता", 2),
        ("teesra account", 2),
        ("മൂന്നാമത്തെ അക്കൗണ്ട്", 2),
    ],
)
def test_extract_account_ordinal_multilingual(utterance: str, expected_index: int) -> None:
    assert extract_account_ordinal(utterance) == expected_index
    assert extract_account_ordinal("PIN 0001 second") is None


def test_account_selection_suffix_variants_and_ordinals_preserve_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        accounts = [
            {"account_ref": "acct-1", "account_type": "digital", "masked_account_no": "XXXXXX0001"},
            {"account_ref": "acct-2", "account_type": "digital", "masked_account_no": "XXXXXX0002"},
            {"account_ref": "acct-3", "account_type": "savings", "masked_account_no": "XXXXXX0003"},
        ]

        # Test spaced digits "0 0 0 1", punctuated "0001.", "account 0001", "the 0001 one",
        # and ordinals first/second/third + out-of-range
        for text, expected_ref in (
            ("0001.", "acct-1"),
            ("0 0 0 1", "acct-1"),
            ("The last four digits are 0001.", "acct-1"),
            ("account 0001", "acct-1"),
            ("0001 account", "acct-1"),
            ("the 0001 one", "acct-1"),
            ("The first account.", "acct-1"),
            ("The second account.", "acct-2"),
            ("The third account.", "acct-3"),
        ):
            st = ConversationState(
                call_session_id="CALL-ORD",
                current_language="en",
                current_intent="PERSONAL_BANKING_QUERY",
                current_step="selecting_account",
                entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
            )
            cl = _FakeControlClient(accounts=accounts, auth_level=AuthLevel.L2_VERIFIED)
            _stub_nlu(
                monkeypatch,
                [
                    NLUResult(
                        intent=Intent.UNKNOWN,
                        entities=NLUEntities(),
                        language="en",
                        sentiment=Sentiment.NEUTRAL,
                        confidence=0.0,
                        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                    )
                ],
            )
            resp = await process_turn(_transcript(text, call_id="CALL-ORD", turn_id="t2"), st, control_client=cl)
            assert resp.response_type is ResponseType.PERSONAL_BANKING_QUERY, f"Failed for {text!r}"
            tx_calls = [r for r in cl.requests if r.operation is Operation.GET_TRANSACTIONS]
            assert tx_calls[-1].arguments == {"count": 5, "account_ref": expected_ref}

        # Out-of-range ordinal (3rd when only 2 accounts exist) -> ASK_ACCOUNT_SELECTION_UNMATCHED
        st_oor = ConversationState(
            call_session_id="CALL-OOR",
            current_language="en",
            current_intent="PERSONAL_BANKING_QUERY",
            current_step="selecting_account",
            entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
        )
        cl_oor = _FakeControlClient(accounts=accounts[:2], auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.UNKNOWN,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.0,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp_oor = await process_turn(
            _transcript("The third account.", call_id="CALL-OOR", turn_id="t2"),
            st_oor,
            control_client=cl_oor,
        )
        assert resp_oor.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert "couldn't find a matching account" in resp_oor.spoken_response.lower()
        assert "XXXXXX" not in resp_oor.spoken_response
        assert "acct-" not in resp_oor.spoken_response
        assert st_oor.current_step == "selecting_account"
        assert st_oor.entities["transaction_count"] == 5

        # Security: PIN 0001 and full account number must NOT resolve an account
        for bad_input in ("PIN 0001", "123456789012"):
            st_sec = ConversationState(
                call_session_id="CALL-SEC",
                current_language="en",
                current_intent="PERSONAL_BANKING_QUERY",
                current_step="selecting_account",
                entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
            )
            cl_sec = _FakeControlClient(accounts=accounts[:2], auth_level=AuthLevel.L2_VERIFIED)
            _stub_nlu(
                monkeypatch,
                [
                    NLUResult(
                        intent=Intent.UNKNOWN,
                        entities=NLUEntities(),
                        language="en",
                        sentiment=Sentiment.NEUTRAL,
                        confidence=0.0,
                        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                    )
                ],
            )
            resp_sec = await process_turn(
                _transcript(bad_input, call_id="CALL-SEC", turn_id="t2"),
                st_sec,
                control_client=cl_sec,
            )
            assert resp_sec.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
            assert "pin" in resp_sec.spoken_response.lower()
            assert [r for r in cl_sec.requests if r.operation is Operation.GET_TRANSACTIONS] == []

    asyncio.run(_run())


def test_websocket_full_tx_verification_to_ordinal_selection_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-WS-ACCT-ORD"
    auth_state = {"auth_level": "L1"}
    tx_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == f"/sessions/{call_id}":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": True,
                    "auth_level": auth_state["auth_level"],
                    "masked_mobile": "98XXXXXX10",
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        body = json.loads(request.content.decode())
        if body["operation"] == "get_accounts_summary":
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "accounts": [
                            {"account_ref": "acct-ws-1", "account_type": "digital", "masked_account_no": "XXXXXX0001", "balance": "100.00"},
                            {"account_ref": "acct-ws-2", "account_type": "digital", "masked_account_no": "XXXXXX0002", "balance": "200.00"},
                        ],
                        "total_balance": "300.00",
                    },
                ).model_dump(mode="json"),
            )
        if body["operation"] == "get_transactions":
            if auth_state["auth_level"] != "L2":
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.REQUIRES,
                        requires=Requirement.AUTH_LEVEL,
                        required_auth_level=AuthLevel.L2_VERIFIED,
                    ).model_dump(mode="json"),
                )
            tx_requests.append(body["arguments"])
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "masked_account_no": "XXXXXX0002",
                        "transactions": [
                            {"date": "2026-03-01", "description": "UPI", "amount": "150.00", "type": "DEBIT"}
                        ],
                    },
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected op: {body['operation']}")

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)
    _stub_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.TRANSACTIONS, transaction_count=5),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            ),
            NLUResult(
                intent=Intent.UNKNOWN,
                entities=NLUEntities(),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.0,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            ),
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()  # greeting
        ws.send_json(_transcript("Give me my last 5 transactions.", call_id=call_id, turn_id="t1").model_dump(mode="json"))
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.VERIFICATION_REQUIRED

        auth_state["auth_level"] = "L2"
        ws.send_json(_ver_event(call_id=call_id, turn_id="t1").model_dump(mode="json"))
        r2 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r2.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert "Digital account ending in 0001" in r2.spoken_response
        assert "Digital account ending in 0002" in r2.spoken_response
        assert "XXXXXX" not in r2.spoken_response
        assert "acct-ws-" not in r2.spoken_response

        ws.send_json(_transcript("The second account.", call_id=call_id, turn_id="t2").model_dump(mode="json"))
        r3 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "0002" in r3.spoken_response
        assert tx_requests == [{"count": 5, "account_ref": "acct-ws-2"}]


def test_generic_data_driven_account_type_matching_and_nlu_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = {
        "accounts": [
            {"account_ref": "acct-dig", "account_type": "Digital", "masked_account_no": "XXXXXX0001"},
            {"account_ref": "acct-roy", "account_type": "Royale", "masked_account_no": "XXXXXX0002"},
            {"account_ref": "acct-plt", "account_type": "Platinum", "masked_account_no": "XXXXXX0003"},
            {"account_ref": "acct-sav", "account_type": "Savings", "masked_account_no": "XXXXXX0004"},
            {"account_ref": "acct-cur", "account_type": "Current", "masked_account_no": "XXXXXX0005"},
        ]
    }
    assert match_account_ref_from_summary(summary, transcript="Digital account")[:2] == ("acct-dig", "matched")
    assert match_account_ref_from_summary(summary, transcript="the Royale one")[:2] == ("acct-roy", "matched")
    # Unseen/non-hardcoded account type present in Section C response
    assert match_account_ref_from_summary(summary, transcript="the Platinum one")[:2] == ("acct-plt", "matched")
    assert match_account_ref_from_summary(summary, transcript="the savings one")[:2] == ("acct-sav", "matched")
    assert match_account_ref_from_summary(summary, transcript="current")[:2] == ("acct-cur", "matched")
    # NLU OTHER does not override deterministic match
    assert match_account_ref_from_summary(summary, account_type="OTHER", transcript="Digital account")[:2] == ("acct-dig", "matched")

    async def _run() -> None:
        # 1. NLU OTHER + "Digital account" resolves unique Digital account
        st1 = ConversationState(
            call_session_id="CALL-GENERIC-1",
            current_language="en",
            current_intent="PERSONAL_BANKING_QUERY",
            current_step="selecting_account",
            entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
        )
        cl1 = _FakeControlClient(
            accounts=[
                {"account_ref": "acct-dig", "account_type": "Digital", "masked_account_no": "XXXXXX0001"},
                {"account_ref": "acct-roy", "account_type": "Royale", "masked_account_no": "XXXXXX0002"},
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(account_type=AccountType.OTHER),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.90,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r1 = await process_turn(_transcript("Digital account", call_id="CALL-GENERIC-1", turn_id="t2"), st1, control_client=cl1)
        assert r1.response_type is ResponseType.PERSONAL_BANKING_QUERY
        tx_calls = [r for r in cl1.requests if r.operation is Operation.GET_TRANSACTIONS]
        assert tx_calls[-1].arguments == {"count": 5, "account_ref": "acct-dig"}

        # 2. Multiple accounts of same non-hardcoded type -> continues selecting_account
        st2 = ConversationState(
            call_session_id="CALL-GENERIC-2",
            current_language="en",
            current_intent="PERSONAL_BANKING_QUERY",
            current_step="selecting_account",
            entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
        )
        cl2 = _FakeControlClient(
            accounts=[
                {"account_ref": "acct-dig-1", "account_type": "Digital", "masked_account_no": "XXXXXX0001"},
                {"account_ref": "acct-dig-2", "account_type": "Digital", "masked_account_no": "XXXXXX0002"},
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(account_type=AccountType.OTHER),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.90,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r2 = await process_turn(_transcript("Digital account", call_id="CALL-GENERIC-2", turn_id="t2"), st2, control_client=cl2)
        assert r2.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert st2.current_step == "selecting_account"
        assert st2.entities["transaction_count"] == 5

        # 3. No matching account type -> unmatched clarification (never guesses)
        st3 = ConversationState(
            call_session_id="CALL-GENERIC-3",
            current_language="en",
            current_intent="PERSONAL_BANKING_QUERY",
            current_step="selecting_account",
            entities={"personal_query_type": "TRANSACTIONS", "transaction_count": 5},
        )
        cl3 = _FakeControlClient(
            accounts=[
                {"account_ref": "acct-dig-1", "account_type": "Digital", "masked_account_no": "XXXXXX0001"},
                {"account_ref": "acct-roy-1", "account_type": "Royale", "masked_account_no": "XXXXXX0002"},
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(account_type=AccountType.SAVINGS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.90,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r3 = await process_turn(_transcript("Savings account", call_id="CALL-GENERIC-3", turn_id="t2"), st3, control_client=cl3)
        assert r3.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        assert "couldn't find a matching account" in r3.spoken_response.lower()
        assert [r for r in cl3.requests if r.operation is Operation.GET_TRANSACTIONS] == []

    asyncio.run(_run())


def test_balance_correction_reuses_account_selection_contract(monkeypatch):
    call_id = "CALL-BALANCE-CORRECTION"
    state = _make_state(call_id)
    client = _FakeControlClient(accounts=[
        {"account_ref": "acct-plat", "account_type": "Platinum", "masked_account_no": "XXXXXX0017", "balance": "255934"},
        {"account_ref": "acct-dig", "account_type": "Digital", "masked_account_no": "XXXXXX0018", "balance": "1599528"},
    ], auth_level=AuthLevel.L2_VERIFIED)
    _stub_nlu(monkeypatch, [NLUResult(
        intent=Intent.PERSONAL_BANKING_QUERY,
        entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
        language="en", sentiment=Sentiment.NEUTRAL, confidence=.95,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    ) for _ in range(3)])

    async def run():
        first = await process_turn(_transcript("What is my balance?", call_id=call_id, turn_id="1"), state, control_client=client)
        assert first.response_type is ResponseType.ACCOUNT_SELECTION_REQUIRED
        corrected = await process_turn(_transcript("Platinum, sorry, I meant Digital", call_id=call_id, turn_id="2"), state, control_client=client)
        assert "0018" in corrected.spoken_response and "0017" not in corrected.spoken_response
        other = await process_turn(_transcript("And the other account?", call_id=call_id, turn_id="3"), state, control_client=client)
        assert "0017" in other.spoken_response and "0018" not in other.spoken_response

    asyncio.run(run())


@pytest.mark.parametrize("utterance", ["Cancel, account ending 0001", "Do not show account ending 0001"])
def test_cancel_account_selection_does_not_read_transactions(monkeypatch, utterance):
    call_id = "CALL-CANCEL-ACCOUNT"
    state = _make_state(call_id)
    state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
    state.current_step = "selecting_account"
    state.entities = {"personal_query_type": PersonalQueryType.TRANSACTIONS.value, "transaction_count": 5}
    client = _FakeControlClient(accounts=[], auth_level=AuthLevel.L2_VERIFIED)

    async def unexpected_nlu(*args, **kwargs):
        raise AssertionError("Explicit cancellation must be handled before NLU")

    monkeypatch.setattr(nlu_service, "analyze", unexpected_nlu)
    reply = asyncio.run(process_turn(_transcript(utterance, call_id=call_id, turn_id="1"), state, control_client=client))
    assert reply.response_type is ResponseType.CANCELLED
    assert state.current_step == "completed"
    assert not client.requests


@pytest.mark.parametrize("utterance", [
    "Tell me the balance in the account ending in 4521. Sorry, I meant 4512.",
    "Tell me the balance in the account ending in [REDACTED]. Sorry, I meant 4512.",
])
def test_au_numeric_account_correction_returns_only_final_account(monkeypatch, utterance):
    call_id = "CALL-AU-NUMERIC-CORRECTION"
    state = _make_state(call_id)
    client = _FakeControlClient(accounts=[
        {"account_ref": "first", "account_type": "Savings", "masked_account_no": "XXXXXX4521", "balance": "10000"},
        {"account_ref": "second", "account_type": "Savings", "masked_account_no": "XXXXXX4512", "balance": "5000"},
    ], auth_level=AuthLevel.L2_VERIFIED)
    _stub_nlu(monkeypatch, [NLUResult(
        intent=Intent.PERSONAL_BANKING_QUERY,
        entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
        language="en", sentiment=Sentiment.NEUTRAL, confidence=.99,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )])
    reply = asyncio.run(process_turn(_transcript(utterance, call_id=call_id, turn_id="1"), state, control_client=client))
    assert reply.response_type is ResponseType.PERSONAL_BANKING_QUERY
    assert "4512" in reply.spoken_response and "4521" not in reply.spoken_response


@pytest.mark.parametrize(("utterance", "locale", "reply_language"), [
    ("എന്റെ അക്കൗണ്ടിലെ ബാലൻസ് എത്രയാണ് എന്ന് പറയൂ.", "ml-IN", "ml"),
    ("എന്റെ അക്കൗണ്ടിലെ ബാക്കി തുക പറയാമോ?", "ml-IN", "ml"),
    ("ദയവായി എന്റെ അക്കൗണ്ടിലെ ബാലൻസ് പറയൂ.", "ml-IN", "ml"),
    ("ଦୟାକରି ମୋ ଆକାଉଣ୍ଟର ବାଲାନ୍ସ କହନ୍ତୁ।", "od-IN", "od"),
    ("ମୋ ଖାତାର ବାଲାନ୍ସ କେତେ?", "od-IN", "od"),
])
def test_regional_balance_remains_auth_gated(monkeypatch, utterance, locale, reply_language):
    call_id = "CALL-REGIONAL-BALANCE"
    state = _make_state(call_id)
    client = _FakeControlClient(accounts=[], auth_level=AuthLevel.L1_IDENTIFIED)
    _stub_nlu(monkeypatch, [NLUResult(
        intent=Intent.PERSONAL_BANKING_QUERY,
        entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
        language="en", sentiment=Sentiment.NEUTRAL,
        confidence=.95, confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )])
    reply = asyncio.run(process_turn(_transcript(utterance, call_id=call_id, turn_id="1", lang=locale), state, control_client=client))
    assert reply.response_type is ResponseType.VERIFICATION_REQUIRED
    assert reply.response_language == reply_language
    assert all(request.operation is Operation.GET_ACCOUNTS_SUMMARY for request in client.requests)
