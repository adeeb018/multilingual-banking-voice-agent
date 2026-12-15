
"""Tests for normal conversation processing."""

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from contracts import UserTranscriptEvent

from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUResult,
    Sentiment,
)
from app.state.conversation_state import ConversationState


def make_event(transcript: str) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="call-123",
        turn_id="turn-1",
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.95,
        detected_language="en",
        barge_in=False,
    )


def test_non_greeting_returns_clarification(monkeypatch: pytest.MonkeyPatch) -> None:
    state = ConversationState(call_session_id="call-123")

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return NLUResult(
            intent=Intent.PERSONAL_BANKING_QUERY,
            language=detected_language,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.95,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)
    response = asyncio.run(process_turn(make_event("What is my balance?"), state))

    assert response.event == "agent_response"
    assert response.spoken_response == (
        "I can't access your personal account information right now."
    )
    assert response.decision == "personal_banking_query"
    assert response.response_type == "personal_banking_query"
    assert state.current_step == "awaiting_intent_routing"
    assert state.current_language == "en"
    assert state.current_intent == "PERSONAL_BANKING_QUERY"


def test_greeting_transcript_does_not_trigger_initial_greeting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return NLUResult(
            intent=Intent.GREETING,
            language=detected_language,
            sentiment=Sentiment.POSITIVE,
            confidence=0.99,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)
    response = asyncio.run(
        process_turn(
            make_event("Hello"),
            ConversationState(call_session_id="call-123"),
        )
    )

    assert response.event == "agent_response"
    assert response.decision == "greeting"
    assert response.response_type == "greeting"
    assert response.spoken_response == "Hello! Welcome to AU Bank. How can I help you today?"
