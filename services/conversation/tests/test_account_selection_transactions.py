"""Regression tests for GET_TRANSACTIONS account_ref resolution and account selection."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from contracts import (
    AuthLevel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)

from app.control_client import SessionStatus
from app.handlers.conversation import handle_verification_result, process_turn, retry_pending_control_request
from app.handlers.intent_handlers import (
    apply_non_auth_control_response,
    format_account_selection_options,
    match_account_ref_from_summary,
)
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

        assert resp2.response_type is ResponseType.MISSING_INFORMATION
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
        assert resp1.response_type is ResponseType.MISSING_INFORMATION
        assert state.current_step == "selecting_account"
        assert state.entities["transaction_count"] == 5

        # Turn 2: ambiguous account_type ("savings" matches 2 accounts) -> asks for last 4 digits
        resp2 = await process_turn(
            _transcript("savings", call_id=call_id, turn_id="t2"),
            state,
            control_client=client,
        )
        assert resp2.response_type is ResponseType.MISSING_INFORMATION
        assert state.current_step == "selecting_account"
        assert "last four digits" in resp2.spoken_response.lower()

        # Turn 3: credential input must trigger SECURITY_WARNING and keep selecting_account
        resp_sec = await process_turn(
            _transcript("my PIN is 5678", call_id=call_id, turn_id="t3"),
            state,
            control_client=client,
        )
        assert resp_sec.response_type is ResponseType.MISSING_INFORMATION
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
        assert resp_bad.response_type is ResponseType.MISSING_INFORMATION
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
        assert resp_next.response_type is ResponseType.MISSING_INFORMATION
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
    assert resp.response_type is ResponseType.MISSING_INFORMATION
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
