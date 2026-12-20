"""Versioned Pydantic models for the Section A/B event protocol."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_serializer

from .enums import AuthLevel, Decision, DtmfPurpose, EventType, ResponseType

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


class CardDisplay(BaseModel):
    """Masked card presentation from an authoritative Control response."""

    model_config = ConfigDict(extra="forbid")
    last4: Annotated[str, Field(pattern=r"^[0-9]{4}$")]
    card_type: Literal["debit", "credit", "prepaid"]
    status: Literal["active", "blocked"] | None = None
    channels: dict[Literal["ECOM", "POS", "ATM"], bool] = Field(default_factory=dict)
    reference_id: str | None = None


class WarmTransfer(BaseModel):
    """Details of a human handoff for display in the simulated bank panel."""

    model_config = ConfigDict(extra="forbid")

    queue: str
    reason: str
    handoff_id: str | None = None
    call_summary: str | None = None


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
    card_display: CardDisplay | None = None
    warm_transfer: WarmTransfer | None = None

    @model_serializer(mode="wrap")
    def serialize_response(self, handler):
        data = handler(self)
        for name in ("card_display", "warm_transfer"):
            if data.get(name) is None:
                data.pop(name, None)
        return data


class KbProcessingStartedEvent(EventEnvelope):
    """Lightweight progress notification emitted before KB retrieval begins."""

    event: Literal[EventType.KB_PROCESSING_STARTED]
    turn_id: NonEmptyString
    response_language: NonEmptyString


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
    """Non-secret outcome of DTMF T-PIN verification sent from Section A to Section B."""

    event: Literal[EventType.VERIFICATION_RESULT]
    turn_id: NonEmptyString
    verified: bool
    auth_level: AuthLevel
    attempts_left: Annotated[int, Field(ge=0)]
    verification_locked: bool
    reason: str | None = None
