"""Stage 1 regression tests for natural confirmation, natural cancellation, and cancel during identification."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from app.control_client import ControlRequest, ControlResponse
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import (
    classify_confirmation_utterance,
    is_natural_cancellation_utterance,
)
from app.nlu import nlu_service
from app.nlu.schemas import ConfirmationSignal, Intent, NLUEntities, NLUResult, Sentiment
from app.state.conversation_state import ConversationState, PendingAction
from contracts import ControlStatus, EventType, Operation, ResponseType, UserTranscriptEvent


def _event(
    transcript: str,
    *,
    call_id: str = "CS-STAGE1-CONF",
    turn_id: str = "t1",
    language: str = "en-IN",
    confidence: float = 0.96,
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event=EventType.USER_TRANSCRIPT,
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        detected_language=language,
        stt_confidence=confidence,
        barge_in=False,
    )


def _nlu(
    intent: Intent,
    *,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
    language: str = "en",
    confidence: float = 0.95,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=signal,
    )


class _StubControlClient:
    def __init__(self) -> None:
        self.requests: list[ControlRequest] = []
        self.cancelled_actions: list[tuple[str, str, str | None]] = []
        self.is_configured = True

    async def get_session_status(self, call_session_id: str) -> Any:
        raise AssertionError("get_session_status should not be called in these tests")

    async def identify_customer(self, call_session_id: str, mobile_no: str) -> Any:
        raise AssertionError("identify_customer should not be called on cancellation")

    async def submit_control(self, request: ControlRequest) -> ControlResponse:
        self.requests.append(request)
        return ControlResponse(
            status=ControlStatus.SUCCESS,
            action_id=request.action_id,
            reference_id="REF-1",
            data={
                "operation": "request_card_block",
                "status": "BLOCKED",
                "card_ref": "card_1",
                "last4": "3257",
            },
        )

    async def cancel_action(
        self,
        call_session_id: str,
        action_id: str,
        *,
        turn_id: str | None = None,
    ) -> ControlResponse:
        self.cancelled_actions.append((call_session_id, action_id, turn_id))
        return ControlResponse(
            status=ControlStatus.SUCCESS,
            data={"action_id": action_id, "cancelled": True},
        )


@pytest.mark.parametrize(
    "utterance",
    [
        "Yes",
        "Go ahead",
        "Please go ahead and block it",
        "Yes, proceed",
        "Confirm",
        "That's correct",
        "Haan block kar do",
        "Haan isko block kar do",
        "Bilkul kar do",
        "हाँ ब्लॉक कर दो",
        "हाँ इसे बंद कर दो",
        "आगे बढ़ें",
    ],
)
def test_natural_affirmative_confirmations_classify_as_yes(utterance: str) -> None:
    assert classify_confirmation_utterance(utterance) == ConfirmationSignal.YES


@pytest.mark.parametrize(
    "utterance",
    [
        "No",
        "Cancel this",
        "Don't block it",
        "Never mind",
        "I changed my mind",
        "Leave it",
        "Rehne do",
        "रद्द कर दो",
        "रहने दो",
    ],
)
def test_natural_cancellations_classify_as_no(utterance: str) -> None:
    assert classify_confirmation_utterance(utterance) == ConfirmationSignal.NO
    assert is_natural_cancellation_utterance(utterance) is True


@pytest.mark.parametrize(
    "utterance",
    [
        "ok",
        "okay",
        "yes, don't block it",
        "haan cancel kar do",
        "confirm, never mind",
        "yes, my PIN is 4821",
        "confirm OTP 1234",
        "CVV 123",
        "4821",
        "Should I confirm?",
        "What is the fee?",
        "Haan check kar do",
        "Haan wait kar do",
        "Haan dekh kar batao",
        "Bilkul ruk jao",
    ],
)
def test_ambiguous_conflicting_question_and_credential_utterances_return_unclear(
    utterance: str,
) -> None:
    assert classify_confirmation_utterance(utterance) == ConfirmationSignal.UNCLEAR


@pytest.mark.parametrize(
    "utterance",
    [
        "okay",
        "Haan check kar do",
        "Haan wait kar do",
        "Haan dekh kar batao",
        "Bilkul ruk jao",
    ],
)
def test_unclear_phrases_during_confirmation_do_not_call_section_c(
    utterance: str,
) -> None:
    client = _StubControlClient()
    state = ConversationState(
        call_session_id="CS-STAGE11-UNCLEAR",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="ACT-11",
            confirmation_token="TOK-11",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"last4": "3257", "card_type": "DEBIT"},
        ),
    )

    resp = asyncio.run(
        process_turn(
            _event(utterance, call_id="CS-STAGE11-UNCLEAR"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type is ResponseType.CONFIRMATION_CLARIFICATION
    assert client.requests == []
    assert client.cancelled_actions == []
    assert state.pending_action is not None


@pytest.mark.parametrize(
    "utterance",
    [
        "Please go ahead and block it",
        "That's correct",
        "Haan block kar do",
    ],
)
def test_natural_confirmation_executes_pending_card_block(
    utterance: str,
) -> None:
    client = _StubControlClient()
    state = ConversationState(
        call_session_id="CS-NAT-CONF",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="ACT-1",
            confirmation_token="TOK-1",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"last4": "3257", "card_type": "DEBIT"},
        ),
    )

    resp = asyncio.run(process_turn(_event(utterance, call_id="CS-NAT-CONF"), state, control_client=client))

    assert resp.response_type is ResponseType.OTHER_BANKING_ACTION
    assert len(client.requests) == 1
    assert client.requests[0].action_id == "ACT-1"
    assert client.requests[0].confirmation_token == "TOK-1"
    assert state.pending_action is None


@pytest.mark.parametrize(
    "utterance",
    [
        "Cancel this",
        "Don't block it",
        "Never mind",
        "I changed my mind",
        "Leave it",
        "रद्द कर दो",
    ],
)
def test_natural_cancellation_cancels_pending_action_without_reprompting(
    utterance: str,
) -> None:
    client = _StubControlClient()
    state = ConversationState(
        call_session_id="CS-NAT-CANCEL",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="ACT-2",
            confirmation_token="TOK-2",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"last4": "3257", "card_type": "DEBIT"},
        ),
    )

    resp = asyncio.run(process_turn(_event(utterance, call_id="CS-NAT-CANCEL"), state, control_client=client))

    assert resp.response_type is ResponseType.CANCELLED
    assert client.requests == []
    assert client.cancelled_actions == [("CS-NAT-CANCEL", "ACT-2", "t1")]
    assert state.pending_action is None


def test_ambiguous_okay_during_confirmation_asks_for_clarification_without_executing() -> None:
    client = _StubControlClient()
    state = ConversationState(
        call_session_id="CS-OKAY",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="ACT-3",
            confirmation_token="TOK-3",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"last4": "3257", "card_type": "DEBIT"},
        ),
    )

    resp = asyncio.run(process_turn(_event("okay", call_id="CS-OKAY"), state, control_client=client))

    assert resp.response_type is ResponseType.CONFIRMATION_CLARIFICATION
    assert client.requests == []
    assert state.pending_action is not None


@pytest.mark.parametrize(
    ("utterance", "nlu_result"),
    [
        ("No, never mind", _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.NO)),
        ("I don't want to share my number", _nlu(Intent.UNKNOWN)),
        ("Cancel this request", _nlu(Intent.OTHER_BANKING_ACTION, confidence=0.9)),
        ("Leave it", _nlu(Intent.UNKNOWN)),
    ],
)
def test_cancellation_during_identification_clears_pending_workflow(
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    nlu_result: NLUResult,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return nlu_result

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client = _StubControlClient()
    state = ConversationState(
        call_session_id="CS-ID-CANCEL",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        pending_auth_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_mobile_number",
        entities={"personal_query_type": "ACCOUNTS_SUMMARY"},
    )

    resp = asyncio.run(process_turn(_event(utterance, call_id="CS-ID-CANCEL"), state, control_client=client))

    assert resp.response_type is ResponseType.CANCELLED
    assert state.current_intent is None
    assert state.pending_auth_intent is None
    assert state.current_step == "awaiting_transcript"
    assert state.entities == {}
    assert client.requests == []
