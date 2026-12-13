"""Finite classifications that are part of the Section A/B wire protocol."""

from enum import StrEnum


class EventType(StrEnum):
    """Discriminator values for all public Section A/B events."""

    USER_TRANSCRIPT = "user_transcript"
    AGENT_RESPONSE = "agent_response"
    ERROR = "error"


class Decision(StrEnum):
    """High-level handling outcome; clients may use it for coarse UI behavior."""

    GREETING = "greeting"
    HUMAN_TRANSFER = "human_transfer"
    CANCELLED = "cancelled"
    CLARIFY = "clarify"
    CONFIRMATION_RECEIVED = "confirmation_received"
    WORKFLOW_UNAVAILABLE = "workflow_unavailable"
    KB_QUERY = "kb_query"
    PERSONAL_BANKING_QUERY = "personal_banking_query"
    OTHER_BANKING_ACTION = "other_banking_action"


class ResponseType(StrEnum):
    """Specific response category; informational and not an execution signal."""

    GREETING = "greeting"
    HUMAN_TRANSFER = "human_transfer"
    CANCELLED = "cancelled"
    CLARIFICATION = "clarification"
    WORKFLOW_SWITCH_CONFIRMATION = "workflow_switch_confirmation"
    CONFIRMATION_RECEIVED = "confirmation_received"
    CONFIRMATION_CLARIFICATION = "confirmation_clarification"
    MISSING_INFORMATION = "missing_information"
    WORKFLOW_UNAVAILABLE = "workflow_unavailable"
    KB_QUERY = "kb_query"
    PERSONAL_BANKING_QUERY = "personal_banking_query"
    OTHER_BANKING_ACTION = "other_banking_action"


class ErrorCode(StrEnum):
    """Stable public error categories; internal provider errors map to one category."""

    INVALID_MESSAGE = "invalid_message"
    SESSION_CONFLICT = "session_conflict"
    SERVICE_UNAVAILABLE = "service_unavailable"
    INTERNAL_ERROR = "internal_error"
