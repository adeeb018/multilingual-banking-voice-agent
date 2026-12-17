"""Response catalog constants and fallback text for localized templates."""

from enum import StrEnum


class SupportedLanguage(StrEnum):
    ENGLISH = "en"
    MALAYALAM = "ml"
    HINDI = "hi"
    HINGLISH = "hinglish"


class ResponseKey(StrEnum):
    GREETING = "greeting"
    CLARIFICATION = "clarification"
    ASK_CARD_TYPE_OR_LAST_FOUR = "ask_card_type_or_last_four"
    ASK_CARD_LAST_FOUR = "ask_card_last_four"
    ASK_CONFIRMATION = "ask_confirmation"
    CONFIRMATION_CLARIFICATION = "confirmation_clarification"
    WORKFLOW_SWITCH_CONFIRMATION = "workflow_switch_confirmation"
    CONFIRMATION_RECORDED = "confirmation_recorded"
    LOCAL_CANCELLATION_NOTICE = "local_cancellation_notice"
    ACTION_SUCCESS = "action_success"
    ACTION_FAILURE = "action_failure"
    KB_UNAVAILABLE = "kb_unavailable"
    PERSONAL_DATA_UNAVAILABLE = "personal_data_unavailable"
    WORKFLOW_UNAVAILABLE = "workflow_unavailable"
    HUMAN_TRANSFER = "human_transfer"
    UNKNOWN_INTENT = "unknown_intent"
    SECURITY_WARNING = "security_warning"
    WORKFLOW_SWITCH_CLARIFICATION = "workflow_switch_clarification"
    WORKFLOW_SWITCH_ACCEPTED = "workflow_switch_accepted"
    WORKFLOW_SWITCH_REJECTED = "workflow_switch_rejected"
    ASK_MOBILE_NUMBER = "ask_mobile_number"
    INVALID_MOBILE_NUMBER = "invalid_mobile_number"
    MOBILE_NOT_RECOGNIZED = "mobile_not_recognized"
    IDENTIFICATION_SUCCESS = "identification_success"
    IDENTITY_CONFLICT = "identity_conflict"
    VERIFICATION_LOCKED = "verification_locked"
    SESSION_NOT_FOUND = "session_not_found"
    CONTROL_UNAVAILABLE = "control_unavailable"

SUPPORTED_LANGUAGES = tuple(language.value for language in SupportedLanguage)
EMERGENCY_RESPONSE = "I'm sorry, I can't provide that response right now."

# Used when a template placeholder is omitted; localized generic wording avoids
# exposing an unresolved `{placeholder}` to the customer.
DEFAULT_ACTION_DESCRIPTIONS = {
    "en": "this request",
    "ml": "ഈ അഭ്യർത്ഥന",
    "hi": "इस अनुरोध",
    "hinglish": "is request",
}

DEFAULT_CURRENT_REQUEST_DESCRIPTIONS = {
    "en": "your current request",
    "ml": "താങ്കളുടെ നിലവിലെ അഭ്യർത്ഥന",
    "hi": "आपका मौजूदा अनुरोध",
    "hinglish": "aapka current request",
}
