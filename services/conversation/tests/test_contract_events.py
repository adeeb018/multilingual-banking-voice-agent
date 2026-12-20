"""Compatibility and validation tests for shared A/B event contracts."""

from datetime import datetime
from uuid import UUID

import pytest
from pydantic import BaseModel, ValidationError

from contracts import (
    AgentResponseEvent,
    AuthLevel,
    Decision,
    DtmfEvent,
    ErrorCode,
    ErrorEvent,
    EventType,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)

MESSAGE_ID = "c0a80123-4567-7890-abcd-ef0123456789"
OCCURRED_AT = "2026-12-13T10:15:30Z"
ENVELOPE = {
    "schema_version": 1,
    "message_id": MESSAGE_ID,
    "call_session_id": "CS-8841",
    "turn_id": "7",
    "occurred_at": OCCURRED_AT,
}
USER_TRANSCRIPT = {
    **ENVELOPE,
    "event": "user_transcript",
    "transcript": "Mera debit card kho gaya hai",
    "stt_confidence": 0.94,
    "detected_language": "hinglish",
    "barge_in": False,
}
AGENT_RESPONSE = {
    **ENVELOPE,
    "event": "agent_response",
    "spoken_response": "Do debit card hain. Kaunsa block karun?",
    "response_language": "hinglish",
    "decision": "clarify",
    "response_type": "missing_information",
}
DTMF = {
    **ENVELOPE,
    "event": "dtmf",
    "purpose": "tpin_entry",
    "digits": "4821",
    "complete": True,
}
VERIFICATION_RESULT = {
    **ENVELOPE,
    "event": "verification_result",
    "verified": True,
    "auth_level": "L2",
    "attempts_left": 3,
    "verification_locked": False,
    "reason": None,
}
ERROR_EVENT = {
    **ENVELOPE,
    "event": "error",
    "code": "invalid_message",
    "detail": "The message is not a valid user transcript event.",
    "retryable": False,
}


def test_event_enum_values_are_exact() -> None:
    assert [event.value for event in EventType] == [
        "user_transcript",
        "agent_response",
        "kb_processing_started",
        "verification_result",
        "dtmf",
        "error",
    ]


def test_dtmf_digits_stay_out_of_repr_but_still_serialize() -> None:
    event = DtmfEvent.model_validate(DTMF)

    assert "4821" not in repr(event)
    assert event.model_dump()["digits"] == "4821"


@pytest.mark.parametrize("digits", ["", "12a4", "1" * 33])
def test_dtmf_rejects_anything_that_is_not_keypad_input(digits: str) -> None:
    with pytest.raises(ValidationError):
        DtmfEvent.model_validate({**DTMF, "digits": digits})


def test_decision_values_are_exact() -> None:
    assert [value.value for value in Decision] == [
        "greeting",
        "human_transfer",
        "cancelled",
        "clarify",
        "confirmation_received",
        "workflow_unavailable",
        "kb_query",
        "personal_banking_query",
        "other_banking_action",
    ]


def test_response_type_values_are_exact() -> None:
    assert [value.value for value in ResponseType] == [
        "greeting",
        "human_transfer",
        "cancelled",
        "clarification",
        "workflow_switch_confirmation",
        "confirmation_received",
        "confirmation_clarification",
        "missing_information",
        "identification_required",
        "account_selection_required",
        "card_selection_required",
        "verification_required",
        "workflow_unavailable",
        "kb_query",
        "personal_banking_query",
        "other_banking_action",
    ]


def test_public_error_code_values_are_exact() -> None:
    assert [code.value for code in ErrorCode] == [
        "invalid_message",
        "session_conflict",
        "service_unavailable",
        "internal_error",
    ]


def test_user_transcript_json_round_trip_is_exact() -> None:
    event = UserTranscriptEvent.model_validate_json(
        UserTranscriptEvent.model_validate(USER_TRANSCRIPT).model_dump_json()
    )

    assert event.model_dump(mode="json") == USER_TRANSCRIPT
    assert event.event is EventType.USER_TRANSCRIPT
    assert isinstance(event.message_id, UUID)
    assert isinstance(event.occurred_at, datetime)


def test_agent_response_json_round_trip_is_exact() -> None:
    event = AgentResponseEvent.model_validate_json(
        AgentResponseEvent.model_validate(AGENT_RESPONSE).model_dump_json()
    )

    assert event.model_dump(mode="json") == AGENT_RESPONSE
    assert event.event is EventType.AGENT_RESPONSE


def test_error_json_round_trip_is_exact() -> None:
    event = ErrorEvent.model_validate_json(
        ErrorEvent.model_validate(ERROR_EVENT).model_dump_json()
    )

    assert event.model_dump(mode="json") == ERROR_EVENT
    assert event.event is EventType.ERROR


@pytest.mark.parametrize("field", ["schema_version", "message_id", "call_session_id", "occurred_at"])
def test_common_envelope_fields_are_required_on_transcript(field: str) -> None:
    payload = {key: value for key, value in USER_TRANSCRIPT.items() if key != field}

    with pytest.raises(ValidationError):
        UserTranscriptEvent.model_validate(payload)


def test_envelope_uuid_and_utc_timestamp_parse_as_typed_values() -> None:
    event = UserTranscriptEvent.model_validate(USER_TRANSCRIPT)

    assert event.schema_version == 1
    assert isinstance(event.message_id, UUID)
    assert event.occurred_at.utcoffset().total_seconds() == 0


@pytest.mark.parametrize(
    ("model", "payload", "required_fields"),
    [
        (
            UserTranscriptEvent,
            USER_TRANSCRIPT,
            ("event", "turn_id", "transcript", "stt_confidence", "detected_language", "barge_in"),
        ),
        (
            AgentResponseEvent,
            AGENT_RESPONSE,
            ("event", "turn_id", "spoken_response", "response_language", "decision", "response_type"),
        ),
    ],
)
def test_conversation_events_require_all_payload_fields(
    model: type[BaseModel],
    payload: dict[str, object],
    required_fields: tuple[str, ...],
) -> None:
    for field in required_fields:
        incomplete = {key: value for key, value in payload.items() if key != field}
        with pytest.raises(ValidationError):
            model.model_validate(incomplete)


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_stt_confidence_out_of_range_is_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        UserTranscriptEvent.model_validate(
            {**USER_TRANSCRIPT, "stt_confidence": confidence}
        )


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_stt_confidence_boundaries_are_valid(confidence: float) -> None:
    event = UserTranscriptEvent.model_validate(
        {**USER_TRANSCRIPT, "stt_confidence": confidence}
    )

    assert event.stt_confidence == confidence


@pytest.mark.parametrize(
    ("model", "payload", "field", "invalid"),
    [
        (UserTranscriptEvent, USER_TRANSCRIPT, "event", "agent_response"),
        (AgentResponseEvent, AGENT_RESPONSE, "event", "future_event"),
        (UserTranscriptEvent, USER_TRANSCRIPT, "message_id", "not-a-uuid"),
        (AgentResponseEvent, AGENT_RESPONSE, "message_id", "not-a-uuid"),
        (UserTranscriptEvent, USER_TRANSCRIPT, "occurred_at", "not-a-date"),
        (AgentResponseEvent, AGENT_RESPONSE, "occurred_at", "not-a-date"),
        (UserTranscriptEvent, USER_TRANSCRIPT, "occurred_at", 1797156930),
        (UserTranscriptEvent, USER_TRANSCRIPT, "occurred_at", "2026-12-13T10:15:30"),
        (AgentResponseEvent, AGENT_RESPONSE, "occurred_at", "2026-12-13T10:15:30+02:00"),
        (UserTranscriptEvent, USER_TRANSCRIPT, "schema_version", 2),
    ],
)
def test_invalid_discriminator_envelope_uuid_or_timestamp_is_rejected(
    model: type[BaseModel],
    payload: dict[str, object],
    field: str,
    invalid: object,
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({**payload, field: invalid})


def test_error_turn_id_can_be_null_or_omitted() -> None:
    for payload in (
        {**ERROR_EVENT, "turn_id": None},
        {key: value for key, value in ERROR_EVENT.items() if key != "turn_id"},
    ):
        event = ErrorEvent.model_validate(payload)
        assert event.turn_id is None


def test_error_turn_id_must_be_nonempty_when_present() -> None:
    with pytest.raises(ValidationError):
        ErrorEvent.model_validate({**ERROR_EVENT, "turn_id": ""})


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("message_id", "not-a-uuid"),
        ("occurred_at", "2026-12-13T10:15:30"),
        ("occurred_at", "2026-12-13T10:15:30+02:00"),
    ],
)
def test_error_event_rejects_invalid_uuid_and_non_utc_timestamps(
    field: str,
    invalid_value: str,
) -> None:
    with pytest.raises(ValidationError):
        ErrorEvent.model_validate({**ERROR_EVENT, field: invalid_value})


def test_error_event_accepts_utc_timestamp_and_normalizes_it() -> None:
    event = ErrorEvent.model_validate(
        {**ERROR_EVENT, "occurred_at": "2026-12-13T10:15:30Z"}
    )

    assert event.occurred_at.utcoffset().total_seconds() == 0
    assert event.model_dump(mode="json")["occurred_at"] == "2026-12-13T10:15:30Z"


@pytest.mark.parametrize(
    ("model", "payload", "required_fields"),
    [
        (
            UserTranscriptEvent,
            USER_TRANSCRIPT,
            ("event", "schema_version", "message_id", "call_session_id", "turn_id", "occurred_at"),
        ),
        (
            AgentResponseEvent,
            AGENT_RESPONSE,
            ("event", "schema_version", "message_id", "call_session_id", "turn_id", "occurred_at"),
        ),
        (
            ErrorEvent,
            ERROR_EVENT,
            ("event", "schema_version", "message_id", "call_session_id", "occurred_at", "code", "detail", "retryable"),
        ),
        (
            VerificationResultEvent,
            VERIFICATION_RESULT,
            (
                "event",
                "schema_version",
                "message_id",
                "call_session_id",
                "turn_id",
                "occurred_at",
                "verified",
                "auth_level",
                "attempts_left",
                "verification_locked",
            ),
        ),
    ],
)
def test_required_protocol_fields_cannot_be_omitted(
    model: type[BaseModel],
    payload: dict[str, object],
    required_fields: tuple[str, ...],
) -> None:
    for field in required_fields:
        incomplete = {key: value for key, value in payload.items() if key != field}
        with pytest.raises(ValidationError):
            model.model_validate(incomplete)


@pytest.mark.parametrize("decision", list(Decision))
def test_every_decision_value_round_trips(decision: Decision) -> None:
    event = AgentResponseEvent.model_validate(
        {**AGENT_RESPONSE, "decision": decision.value}
    )

    assert event.decision is decision
    assert event.model_dump(mode="json")["decision"] == decision.value


@pytest.mark.parametrize("response_type", list(ResponseType))
def test_every_response_type_value_round_trips(response_type: ResponseType) -> None:
    event = AgentResponseEvent.model_validate(
        {**AGENT_RESPONSE, "response_type": response_type.value}
    )

    assert event.response_type is response_type
    assert event.model_dump(mode="json")["response_type"] == response_type.value


@pytest.mark.parametrize("code", list(ErrorCode))
def test_every_public_error_code_is_valid(code: ErrorCode) -> None:
    event = ErrorEvent.model_validate({**ERROR_EVENT, "code": code.value})

    assert event.code is code


def test_unknown_error_code_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ErrorEvent.model_validate({**ERROR_EVENT, "code": "timeout"})


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (UserTranscriptEvent, USER_TRANSCRIPT),
        (AgentResponseEvent, AGENT_RESPONSE),
        (VerificationResultEvent, VERIFICATION_RESULT),
        (ErrorEvent, ERROR_EVENT),
    ],
)
def test_unexpected_fields_are_rejected(
    model: type[BaseModel],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({**payload, "unexpected": "value"})


def test_verification_result_valid_success_round_trips() -> None:
    event = VerificationResultEvent.model_validate(VERIFICATION_RESULT)

    assert event.event is EventType.VERIFICATION_RESULT
    assert event.verified is True
    assert event.auth_level is AuthLevel.L2_VERIFIED
    assert event.attempts_left == 3
    assert event.verification_locked is False
    assert event.reason is None

    dumped = event.model_dump(mode="json")
    assert dumped["event"] == "verification_result"
    assert dumped["auth_level"] == "L2"
    assert dumped["turn_id"] == ENVELOPE["turn_id"]
    assert dumped["schema_version"] == 1
    assert VerificationResultEvent.model_validate(dumped) == event


def test_verification_result_unsuccessful_with_attempts_remaining() -> None:
    event = VerificationResultEvent.model_validate(
        {
            **VERIFICATION_RESULT,
            "verified": False,
            "auth_level": "L1",
            "attempts_left": 2,
            "verification_locked": False,
            "reason": "wrong_pin",
        }
    )

    assert event.verified is False
    assert event.auth_level is AuthLevel.L1_IDENTIFIED
    assert event.attempts_left == 2
    assert event.verification_locked is False
    assert event.reason == "wrong_pin"
    assert event.model_dump(mode="json")["auth_level"] == "L1"


def test_verification_result_locked_event() -> None:
    event = VerificationResultEvent.model_validate(
        {
            **VERIFICATION_RESULT,
            "verified": False,
            "auth_level": "L1",
            "attempts_left": 0,
            "verification_locked": True,
            "reason": "verification_locked",
        }
    )

    assert event.verified is False
    assert event.auth_level is AuthLevel.L1_IDENTIFIED
    assert event.attempts_left == 0
    assert event.verification_locked is True
    assert event.reason == "verification_locked"


@pytest.mark.parametrize("field", ["schema_version", "message_id", "call_session_id", "occurred_at", "turn_id"])
def test_verification_result_missing_required_envelope_or_turn_id_rejected(field: str) -> None:
    incomplete = {key: value for key, value in VERIFICATION_RESULT.items() if key != field}
    with pytest.raises(ValidationError):
        VerificationResultEvent.model_validate(incomplete)


@pytest.mark.parametrize("invalid_turn_id", ["", None])
def test_verification_result_empty_turn_id_rejected(invalid_turn_id: object) -> None:
    with pytest.raises(ValidationError):
        VerificationResultEvent.model_validate({**VERIFICATION_RESULT, "turn_id": invalid_turn_id})


def test_verification_result_negative_attempts_left_rejected() -> None:
    with pytest.raises(ValidationError):
        VerificationResultEvent.model_validate({**VERIFICATION_RESULT, "attempts_left": -1})


@pytest.mark.parametrize(
    ("secret_field", "secret_value"),
    [
        ("digits", "4821"),
        ("auth_id", "AU-1"),
        ("pin", "4821"),
        ("otp", "123456"),
        ("cvv", "123"),
    ],
)
def test_verification_result_rejects_secret_and_extra_fields(
    secret_field: str,
    secret_value: str,
) -> None:
    with pytest.raises(ValidationError):
        VerificationResultEvent.model_validate({**VERIFICATION_RESULT, secret_field: secret_value})


@pytest.mark.parametrize("invalid_auth_level", ["L2_VERIFIED", "L4", "", "verified"])
def test_verification_result_rejects_invalid_auth_level(invalid_auth_level: str) -> None:
    with pytest.raises(ValidationError):
        VerificationResultEvent.model_validate({**VERIFICATION_RESULT, "auth_level": invalid_auth_level})


@pytest.mark.parametrize("auth_level", list(AuthLevel))
def test_verification_result_every_auth_level_round_trips(auth_level: AuthLevel) -> None:
    event = VerificationResultEvent.model_validate(
        {**VERIFICATION_RESULT, "auth_level": auth_level.value}
    )

    assert event.auth_level is auth_level
    assert event.model_dump(mode="json")["auth_level"] == auth_level.value
