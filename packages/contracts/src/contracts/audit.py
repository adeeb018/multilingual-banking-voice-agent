"""One audit record per turn or control-layer event, from whichever layer saw it.

Append-only, in PostgreSQL. The control layer writes its records
synchronously, and an action does not run unless its record was written.
Section B may write conversation records asynchronously.

Every field here is either masked or a classification. A PIN, OTP, CVV, full
card number or account number must never reach this model.
"""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from .control import Operation
from .enums import (
    AuthLevel,
    Channel,
    Decision,
    HandoffQueue,
    ResponseType,
)

NonEmptyString = Annotated[str, Field(min_length=1)]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class AuditLayer(StrEnum):
    """Which layer wrote the record."""

    VOICE = "voice"
    CONVERSATION = "conversation"
    CONTROL = "control"


class AuthMethod(StrEnum):
    """How the caller reached their current level."""

    CALLER_ID = "caller_id"
    KEYPAD_TPIN = "keypad_tpin"
    IN_APP_TOKEN = "in_app_token"
    APP_APPROVAL = "app_approval"


class PolicyDecision(StrEnum):
    """Whether the control layer let the request through."""

    ALLOWED = "allowed"
    DENIED = "denied"


class ConfirmationStatus(StrEnum):
    """The state of the caller's yes or no for a staged action."""

    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    CONFIRMED = "confirmed"
    DECLINED = "declined"
    EXPIRED = "expired"


class BankResult(StrEnum):
    """What the simulated bank returned.

    UNKNOWN exists on purpose: a lost response after a commit is reconciled by
    action ID, and must never be reported to the caller as success.
    """

    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


class AuditRecord(BaseModel):
    """A single turn or control-layer event, whether or not anything changed."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    layer: AuditLayer

    call_session_id: NonEmptyString
    turn_id: NonEmptyString | None = None
    """None only for control-layer events outside a turn, such as a call starting."""
    occurred_at: AwareDatetime
    channel: Channel

    auth_level: AuthLevel
    auth_method: AuthMethod | None = None
    auth_id: NonEmptyString | None = None

    masked_transcript: str = ""
    language: NonEmptyString | None = None
    """Unvalidated until the shared `Language` enum exists; it tightens then.
    The control layer never sees speech, so its records leave this and the
    transcript empty."""

    stt_confidence: Confidence | None = None

    intent: NonEmptyString | None = None
    """Unvalidated until the shared `Intent` enum exists; it tightens then."""

    intent_confidence: Confidence | None = None
    router_decision: Decision | None = None
    handler: NonEmptyString | None = None
    response_type: ResponseType | None = None

    operation_requested: Operation | None = None
    masked_parameters: dict[str, str] = Field(default_factory=dict)
    action_id: NonEmptyString | None = None
    approval_id: NonEmptyString | None = None

    policy_decision: PolicyDecision | None = None
    policy_rule: NonEmptyString | None = None
    """Why it was denied, for example `not_owner` or `stale_verification`."""

    confirmation_status: ConfirmationStatus = ConfirmationStatus.NOT_REQUIRED
    bank_result: BankResult | None = None
    reference_id: NonEmptyString | None = None

    retrieval_source: NonEmptyString | None = None
    retrieved_source_ids: list[str] = Field(default_factory=list)

    redactions_applied: Annotated[int, Field(ge=0)] = 0
    escalation_target: HandoffQueue | None = None
    handoff_id: NonEmptyString | None = None
    turn_latency_ms: Annotated[int, Field(ge=0)] | None = None

    bank_mode: Literal["simulated"] = "simulated"

    @field_validator("occurred_at")
    @classmethod
    def require_utc_timestamp(cls, value: datetime) -> datetime:
        """Audit records are ordered across services, so the clock must agree."""
        if value.utcoffset() != timedelta(0):
            raise ValueError("occurred_at must use a UTC offset.")
        return value.astimezone(UTC)
