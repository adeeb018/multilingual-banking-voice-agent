"""Finite classifications shared across sections.

The Section A/B wire protocol comes first, then the vocabulary the control
layer and the audit log add on top of it.
"""

from enum import StrEnum


class EventType(StrEnum):
    """Discriminator values for all public Section A/B events."""

    USER_TRANSCRIPT = "user_transcript"
    AGENT_RESPONSE = "agent_response"
    KB_PROCESSING_STARTED = "kb_processing_started"
    VERIFICATION_RESULT = "verification_result"
    DTMF = "dtmf"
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
    FAREWELL = "farewell"
    ACKNOWLEDGMENT = "acknowledgment"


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
    IDENTIFICATION_REQUIRED = "identification_required"
    ACCOUNT_SELECTION_REQUIRED = "account_selection_required"
    CARD_SELECTION_REQUIRED = "card_selection_required"
    VERIFICATION_REQUIRED = "verification_required"
    WORKFLOW_UNAVAILABLE = "workflow_unavailable"
    KB_QUERY = "kb_query"
    PERSONAL_BANKING_QUERY = "personal_banking_query"
    OTHER_BANKING_ACTION = "other_banking_action"
    FAREWELL = "farewell"
    ACKNOWLEDGMENT = "acknowledgment"


class ErrorCode(StrEnum):
    """Stable public error categories; internal provider errors map to one category."""

    INVALID_MESSAGE = "invalid_message"
    SESSION_CONFLICT = "session_conflict"
    SERVICE_UNAVAILABLE = "service_unavailable"
    INTERNAL_ERROR = "internal_error"


class AuthLevel(StrEnum):
    """Risk-based verification levels. Compare with `meets`, never with `<`."""

    L0_ANONYMOUS = "L0"
    L1_IDENTIFIED = "L1"
    L2_VERIFIED = "L2"
    L3_APPROVED = "L3"


_AUTH_LEVEL_ORDER: dict[AuthLevel, int] = {
    AuthLevel.L0_ANONYMOUS: 0,
    AuthLevel.L1_IDENTIFIED: 1,
    AuthLevel.L2_VERIFIED: 2,
    AuthLevel.L3_APPROVED: 3,
}


def meets(current: AuthLevel, required: AuthLevel) -> bool:
    """Whether a session at `current` satisfies a `required` level."""

    return _AUTH_LEVEL_ORDER[current] >= _AUTH_LEVEL_ORDER[required]


class Channel(StrEnum):
    """How the caller reached us."""

    PHONE = "phone"
    IN_APP = "in_app"


class CardChannel(StrEnum):
    """Channels a card control can turn on or off."""

    ECOM = "ECOM"
    POS = "POS"
    ATM = "ATM"


class DtmfPurpose(StrEnum):
    """What Section A was collecting when it captured the digits."""

    TPIN_ENTRY = "tpin_entry"
    MENU_SELECTION = "menu_selection"


class HandoffQueue(StrEnum):
    """The four human teams on slide 22."""

    FRAUD_AND_DISPUTES = "fraud_and_disputes"
    CARD_AND_ACCOUNT_OPERATIONS = "card_and_account_operations"
    GENERAL_RELATIONSHIP = "general_relationship"
    SPECIALIST = "specialist"
