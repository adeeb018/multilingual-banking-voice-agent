"""Compatibility tests for the shared Section A/B event models."""

import pytest
from pydantic import BaseModel, ValidationError

from contracts import AgentResponseEvent, UserTranscriptEvent


USER_TRANSCRIPT = {
    "event": "user_transcript",
    "call_session_id": "call-123",
    "turn_id": "turn-7",
    "transcript": "Mera debit card kho gaya hai",
    "stt_confidence": 0.94,
    "detected_language": "hinglish",
    "barge_in": False,
}

AGENT_RESPONSE = {
    "event": "agent_response",
    "call_session_id": "call-123",
    "turn_id": "turn-7",
    "spoken_response": "Do debit card hain. Kaunsa block karun?",
    "response_language": "hinglish",
    "decision": "clarify",
    "response_type": "missing_information",
}


def test_user_transcript_event_preserves_exact_payload() -> None:
    event = UserTranscriptEvent.model_validate(USER_TRANSCRIPT)

    assert event.model_dump(mode="json") == USER_TRANSCRIPT


def test_agent_response_event_serializes_exact_payload() -> None:
    event = AgentResponseEvent.model_validate(AGENT_RESPONSE)

    assert event.model_dump(mode="json") == AGENT_RESPONSE


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (UserTranscriptEvent, USER_TRANSCRIPT),
        (AgentResponseEvent, AGENT_RESPONSE),
    ],
)
def test_event_field_is_required(
    model: type[BaseModel],
    payload: dict[str, object],
) -> None:
    incomplete_payload = {key: value for key, value in payload.items() if key != "event"}

    with pytest.raises(ValidationError) as error:
        model.model_validate(incomplete_payload)

    assert any(item["loc"] == ("event",) for item in error.value.errors())
    assert model.model_fields["event"].is_required()
    assert all(field.is_required() for field in model.model_fields.values())


@pytest.mark.parametrize(
    ("model", "payload", "field", "invalid_value"),
    [
        (UserTranscriptEvent, USER_TRANSCRIPT, "call_session_id", ""),
        (UserTranscriptEvent, USER_TRANSCRIPT, "turn_id", ""),
        (UserTranscriptEvent, USER_TRANSCRIPT, "detected_language", ""),
        (UserTranscriptEvent, USER_TRANSCRIPT, "stt_confidence", -0.01),
        (UserTranscriptEvent, USER_TRANSCRIPT, "stt_confidence", 1.01),
        (AgentResponseEvent, AGENT_RESPONSE, "call_session_id", ""),
        (AgentResponseEvent, AGENT_RESPONSE, "turn_id", ""),
        (AgentResponseEvent, AGENT_RESPONSE, "response_language", ""),
    ],
)
def test_existing_field_constraints_are_preserved(
    model: type[BaseModel],
    payload: dict[str, object],
    field: str,
    invalid_value: object,
) -> None:
    invalid_payload = {**payload, field: invalid_value}

    with pytest.raises(ValidationError):
        model.model_validate(invalid_payload)


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (UserTranscriptEvent, USER_TRANSCRIPT),
        (AgentResponseEvent, AGENT_RESPONSE),
    ],
)
def test_extra_fields_are_rejected(
    model: type[BaseModel],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({**payload, "unexpected": "value"})


def test_event_remains_a_required_unconstrained_string() -> None:
    payload = {**USER_TRANSCRIPT, "event": "future_event"}

    event = UserTranscriptEvent.model_validate(payload)

    assert event.event == "future_event"


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_confidence_range_endpoints_remain_valid(confidence: float) -> None:
    event = UserTranscriptEvent.model_validate(
        {**USER_TRANSCRIPT, "stt_confidence": confidence}
    )

    assert event.stt_confidence == confidence
