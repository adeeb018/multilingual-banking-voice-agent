
"""Tests for normal conversation processing."""

from app.handlers.conversation import process_turn
from app.schemas import UserTranscriptEvent
from app.state.conversation_state import ConversationState


def make_event(transcript: str) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        call_session_id="call-123",
        turn_id="turn-1",
        transcript=transcript,
        stt_confidence=0.95,
        detected_language="en",
        barge_in=False,
    )


def test_non_greeting_returns_clarification() -> None:
    state = ConversationState(call_session_id="call-123")
    response = process_turn(make_event("What is my balance?"), state)

    assert response.event == "agent_response"
    assert response.spoken_response == (
        "Could you please clarify how I can help you with your banking request?"
    )
    assert response.decision == "clarify"
    assert response.response_type == "clarification"
    assert state.current_step == "clarification"
    assert state.current_language == "en"


def test_greeting_transcript_does_not_trigger_initial_greeting() -> None:
    response = process_turn(
        make_event("Hello"),
        ConversationState(call_session_id="call-123"),
    )

    assert response.event == "agent_response"
    assert response.decision != "greeting"
    assert response.response_type != "greeting"
