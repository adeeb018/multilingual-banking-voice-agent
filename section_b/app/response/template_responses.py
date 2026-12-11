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
    ASK_CARD_LAST_FOUR = "ask_card_last_four"
    ASK_CONFIRMATION = "ask_confirmation"
    ACTION_SUCCESS = "action_success"
    ACTION_FAILURE = "action_failure"
    KB_UNAVAILABLE = "kb_unavailable"
    PERSONAL_DATA_UNAVAILABLE = "personal_data_unavailable"
    WORKFLOW_UNAVAILABLE = "workflow_unavailable"
    HUMAN_TRANSFER = "human_transfer"
    UNKNOWN_INTENT = "unknown_intent"
    SECURITY_WARNING = "security_warning"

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
