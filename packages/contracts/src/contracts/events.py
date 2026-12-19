"""Versioned Pydantic models for the Section A/B event protocol."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from .enums import Decision, DtmfPurpose, EventType, ResponseType

NonEmptyString = Annotated[str, Field(min_length=1)]


class EventEnvelope(BaseModel):
    """Fields shared by every wire event; turn ID may be absent on errors."""

    model_config = ConfigDict(extra="forbid")

    event: EventType
    schema_version: Literal[1]
    message_id: UUID
    call_session_id: NonEmptyString
    turn_id: NonEmptyString | None = None
    occurred_at: AwareDatetime

    @field_validator("occurred_at", mode="before")
    @classmethod
    def require_datetime_input(cls, value: object) -> object:
        """Reject numeric timestamps; the wire format is an ISO-8601 string."""
        if not isinstance(value, (str, datetime)):
            raise ValueError("occurred_at must be an ISO-8601 datetime.")
        return value

    @field_validator("occurred_at")
    @classmethod
    def require_utc_timestamp(cls, value: datetime) -> datetime:
        """Accept only timezone-aware UTC instants and normalize to UTC."""
        if value.utcoffset() != timedelta(0):
            raise ValueError("occurred_at must use a UTC offset.")
        return value.astimezone(UTC)


class UserTranscriptEvent(EventEnvelope):
    """Transcript event sent by Section A after speech recognition."""

    event: Literal[EventType.USER_TRANSCRIPT]
    turn_id: NonEmptyString
    transcript: str
    stt_confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    detected_language: NonEmptyString
    barge_in: bool


class AgentResponseEvent(EventEnvelope):
    """Response payload with distinct high-level and specific classifications.

    ``decision`` is the high-level outcome; ``response_type`` identifies the
    specific response category. Both are informational, not action authority.
    """

    event: Literal[EventType.AGENT_RESPONSE]
    turn_id: NonEmptyString
    spoken_response: str
    response_language: NonEmptyString
    decision: Decision
    response_type: ResponseType


class DtmfEvent(EventEnvelope):
    """Keypad digits captured by Section A, for Section C to check.

    The one event whose payload is a secret. ``digits`` is kept out of
    ``repr`` so that printing the model cannot leak a T-PIN, it goes only to
    Section C, and it is never copied into an audit record or a transcript.
    """

    event: Literal[EventType.DTMF]
    turn_id: NonEmptyString
    purpose: DtmfPurpose
    digits: Annotated[str, Field(pattern=r"^[0-9*#]{1,32}$", repr=False)]
    complete: bool


class VerificationResultEvent(EventEnvelope):
    """Outcome of T-PIN verification, sent from Section A to Section B.

    Section A sends keypad digits directly to Section C (never through B),
    then forwards only the outcome to B so it can resume the blocked request.
    The full PIN is never in this event.
    """

    event: Literal[EventType.VERIFICATION_RESULT]
    turn_id: NonEmptyString
    verified: bool
    auth_level: str  # AuthLevel value as string
    attempts_left: int
    verification_locked: bool
    reason: str | None = None
    """Why verification failed: ``locked``, ``wrong_pin``, ``bank_unavailable``,
    ``incomplete``, or ``not_identified``. Never echoes the digits."""


class IdentificationResultEvent(EventEnvelope):
    """Outcome of mobile identification, sent from Section A to Section B.

    When B needs to identify the caller and there's no caller ID, it returns
    ``identification_required``. Section A shows a mobile-number input, sends
    the full 10 digits directly to Section C, then forwards only the outcome
    to B. The full mobile number is never in this event.
    """

    event: Literal[EventType.IDENTIFICATION_RESULT]
    turn_id: NonEmptyString
    identified: bool
    auth_level: str  # AuthLevel value as string
    mobile_masked: str | None = None
    """Masked mobile for B's response text, e.g. ``****420369``. None if not identified."""
