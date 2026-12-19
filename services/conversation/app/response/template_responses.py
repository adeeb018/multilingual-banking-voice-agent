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
    ACCOUNT_SUMMARY_HEADER = "account_summary_header"
    ACCOUNT_SUMMARY_WITH_TOTAL = "account_summary_with_total"
    ACCOUNT_SUMMARY_ITEM = "account_summary_item"
    ACCOUNT_SUMMARY_EMPTY = "account_summary_empty"
    CARDS_SUMMARY_HEADER = "cards_summary_header"
    DEBIT_CARD_ITEM = "debit_card_item"
    CREDIT_CARD_ITEM = "credit_card_item"
    CREDIT_CARD_LIMITS_DETAIL = "credit_card_limits_detail"
    CARDS_EMPTY = "cards_empty"
    FDS_SUMMARY_HEADER = "fds_summary_header"
    FD_ITEM = "fd_item"
    FDS_EMPTY = "fds_empty"
    LOANS_SUMMARY_HEADER = "loans_summary_header"
    LOAN_ITEM = "loan_item"
    LOANS_EMPTY = "loans_empty"
    TRANSACTIONS_HEADER = "transactions_header"
    TRANSACTIONS_HEADER_GENERIC = "transactions_header_generic"
    TRANSACTION_ITEM = "transaction_item"
    TRANSACTIONS_EMPTY = "transactions_empty"
    TRANSACTIONS_EMPTY_GENERIC = "transactions_empty_generic"
    FD_RATE_RESPONSE = "fd_rate_response"
    FD_RATE_SENIOR_DETAIL = "fd_rate_senior_detail"
    FD_RATE_NON_CALLABLE_DETAIL = "fd_rate_non_callable_detail"
    EFFECTIVE_DATE_DETAIL = "effective_date_detail"
    SAVINGS_RATE_HEADER = "savings_rate_header"
    SAVINGS_RATE_SLAB = "savings_rate_slab"
    SAVINGS_RATE_SENIOR_SAME = "savings_rate_senior_same"
    LOAN_RATE_RESPONSE = "loan_rate_response"
    LOAN_FEE_DETAIL = "loan_fee_detail"
    RATE_UNAVAILABLE = "rate_unavailable"
    CONFIRM_CARD_BLOCK = "confirm_card_block"
    CONFIRM_CARD_BLOCK_WITH_REASON = "confirm_card_block_with_reason"
    CONFIRM_CARD_CONTROL = "confirm_card_control"
    CONFIRMATION_EXPIRED = "confirmation_expired"
    ACTION_SUCCESS_WITH_REF = "action_success_with_ref"
    ACTION_SUCCESS_ESCALATION_NOTE = "action_success_escalation_note"
    ACTION_REFUSED = "action_refused"
    ACTION_UNKNOWN_OUTCOME = "action_unknown_outcome"
    HUMAN_HANDOFF_CONFIRMED = "human_handoff_confirmed"
    HUMAN_HANDOFF_CONFIRMED_WITH_REF = "human_handoff_confirmed_with_ref"
    KB_RESULT = "kb_result"
    KB_GROUNDED_SOURCE = "kb_grounded_source"
    KB_EMPTY = "kb_empty"
    KB_EMPTY_OFFER = "kb_empty_offer"
    KB_EMPTY_HANDOFF_RECORDED = "kb_empty_handoff_recorded"
    ASK_FD_TENURE = "ask_fd_tenure"
    ASK_LOAN_TYPE = "ask_loan_type"
    HUMAN_TRANSFER_UNAVAILABLE = "human_transfer_unavailable"
    ASK_KEYPAD_TPIN = "ask_keypad_tpin"
    VERIFICATION_COMPLETED_PENDING_RETRY = "verification_completed_pending_retry"
    TPIN_RETRY_WITH_ATTEMPTS = "tpin_retry_with_attempts"
    TPIN_RETRY_LAST_ATTEMPT = "tpin_retry_last_attempt"
    VERIFICATION_LOCKED_LOST_CARD_PRESERVED = "verification_locked_lost_card_preserved"
    VERIFICATION_AUTH_NOT_CONFIRMED = "verification_auth_not_confirmed"
    ASK_CARD_CHANNEL = "ask_card_channel"
    ASK_CARD_CONTROL_ACTION = "ask_card_control_action"
    ACTION_CANCELLED_CONFIRMED = "action_cancelled_confirmed"
    ACTION_ALREADY_CLOSED = "action_already_closed"
    ACTION_CANCELLATION_UNCERTAIN = "action_cancellation_uncertain"
    CLARIFICATION_RETRY_2 = "clarification_retry_2"
    ESCALATION_OFFER_UNDERSTANDING = "escalation_offer_understanding"
    ESCALATION_OFFER_TECHNICAL = "escalation_offer_technical"
    ESCALATION_OFFER_KB = "escalation_offer_kb"
    ESCALATION_OFFER_BACKEND = "escalation_offer_backend"
    ESCALATION_OFFER_FRUSTRATION = "escalation_offer_frustration"
    ESCALATION_DECLINED_RESUME = "escalation_declined_resume"
    HUMAN_TRANSFER_UNCERTAIN = "human_transfer_uncertain"
    GREETING_RETURNING = "greeting_returning"
    CLARIFICATION_TOPIC_OPTIONS = "clarification_topic_options"
    CLARIFICATION_WHICH_PRODUCT = "clarification_which_product"
    CONFIRM_PRODUCT_CORRECTION = "confirm_product_correction"
    RESUME_PENDING_WORKFLOW_NOTE = "resume_pending_workflow_note"
    CLARIFICATION_CHOOSE_OPTION = "clarification_choose_option"
    CLARIFICATION_DESCRIPTOR_UNVERIFIED = "clarification_descriptor_unverified"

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
