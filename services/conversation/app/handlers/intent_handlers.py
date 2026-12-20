"""Minimal deterministic response/state handlers for router destinations.

These handlers only update Section B's local conversation context. They do not
call Section C, authorize, prepare, or execute banking operations.
"""

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from contracts import (
    AgentResponseEvent,
    AuthLevel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Decision,
    EventType,
    HandoffQueue,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    WarmTransfer,
    VerificationResultEvent,
)
from pydantic import ValidationError
from contracts.events import CardDisplay

from app.control_client import ControlClient, ControlClientError, SessionStatus
from app.handlers.context_manager import is_incomplete_fragment
from app.handlers.escalation import (
    can_offer_proactive_escalation,
    clear_pending_escalation,
    derive_handoff_reason,
    offer_escalation,
    reset_failure_counters,
)
from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult, PersonalQueryType
from app.response import ResponseKey, SupportedLanguage, banking_formatter, response_service
from app.response.spoken_numbers import format_spoken_text
from app.router.intent_router import RouteDecision, RouteTarget, is_unblock_card_request
from app.settings import settings
from app.sanitization import (
    _ASCII_TRANSLATION,
    contains_credential_keyword,
    contains_explicit_credential,
    extract_account_suffix,
    extract_card_suffix,
    is_ambiguous_four_digit_input,
    redact_mobile_numbers,
    sanitize_text,
)
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingControlRequest,
    PendingWorkflowSwitch,
)

VERIFICATION_REQUIRED_RESPONSE_TYPE: ResponseType = ResponseType.VERIFICATION_REQUIRED

_PERSONAL_OPERATION_BY_QUERY_TYPE: dict[str, Operation] = {
    "ACCOUNTS_SUMMARY": Operation.GET_ACCOUNTS_SUMMARY,
    "RELATIONSHIP_SUMMARY": Operation.GET_RELATIONSHIP_SUMMARY,
    "CARDS": Operation.GET_CARDS,
    "FDS": Operation.GET_FDS,
    "LOANS": Operation.GET_LOANS,
    "TRANSACTIONS": Operation.GET_TRANSACTIONS,
}

_DECISION_BY_RESPONSE_TYPE: dict[ResponseType, Decision] = {
    ResponseType.GREETING: Decision.GREETING,
    ResponseType.HUMAN_TRANSFER: Decision.HUMAN_TRANSFER,
    ResponseType.CANCELLED: Decision.CANCELLED,
    ResponseType.CLARIFICATION: Decision.CLARIFY,
    ResponseType.WORKFLOW_SWITCH_CONFIRMATION: Decision.CLARIFY,
    ResponseType.CONFIRMATION_RECEIVED: Decision.CONFIRMATION_RECEIVED,
    ResponseType.CONFIRMATION_CLARIFICATION: Decision.CLARIFY,
    ResponseType.MISSING_INFORMATION: Decision.CLARIFY,
    ResponseType.IDENTIFICATION_REQUIRED: Decision.CLARIFY,
    ResponseType.ACCOUNT_SELECTION_REQUIRED: Decision.CLARIFY,
    ResponseType.CARD_SELECTION_REQUIRED: Decision.CLARIFY,
    ResponseType.VERIFICATION_REQUIRED: Decision.CLARIFY,
    ResponseType.WORKFLOW_UNAVAILABLE: Decision.WORKFLOW_UNAVAILABLE,
    ResponseType.KB_QUERY: Decision.KB_QUERY,
    ResponseType.PERSONAL_BANKING_QUERY: Decision.PERSONAL_BANKING_QUERY,
    ResponseType.OTHER_BANKING_ACTION: Decision.OTHER_BANKING_ACTION,
    ResponseType.FAREWELL: Decision.FAREWELL,
    ResponseType.ACKNOWLEDGMENT: Decision.ACKNOWLEDGMENT,
}
_UNMAPPED_RESPONSE_TYPES = set(ResponseType).difference(_DECISION_BY_RESPONSE_TYPE)
if _UNMAPPED_RESPONSE_TYPES:
    missing_response_types = ", ".join(
        sorted(response_type.value for response_type in _UNMAPPED_RESPONSE_TYPES)
    )
    raise RuntimeError(
        "Every ResponseType must define a Decision mapping; missing: "
        f"{missing_response_types}"
    )


def apply_session_status(state: ConversationState, status: SessionStatus) -> None:
    """Synchronize ConversationState auth fields exclusively from Section C."""
    state.auth_status = status.auth_level.value
    state.identified = status.identified
    state.masked_mobile = status.masked_mobile
    state.verification_locked = status.verification_locked
    state.attempts_left = status.attempts_left


def build_localized_response(
    event: UserTranscriptEvent,
    state: ConversationState,
    response_key: ResponseKey,
    response_type: ResponseType,
    *,
    nlu_language: object = None,
    **kwargs: object,
) -> AgentResponseEvent:
    """Build a localized AgentResponseEvent using the unified response catalog."""
    requested_language = _preferred_language(
        nlu_language,
        event.detected_language,
        state.current_language,
    )
    localized = response_service.get_response(
        response_key,
        requested_language,
        **kwargs,
    )
    return build_text_response(
        event,
        state,
        text=localized.text,
        language=localized.language,
        response_type=response_type,
    )


def build_localized_event_response(
    event: UserTranscriptEvent | VerificationResultEvent,
    state: ConversationState,
    response_key: ResponseKey,
    response_type: ResponseType,
    **kwargs: object,
) -> AgentResponseEvent:
    """Build a localized AgentResponseEvent using the session's active language."""
    localized = response_service.get_response(
        response_key,
        state.current_language,
        **kwargs,
    )
    return build_text_response(
        event,
        state,
        text=localized.text,
        language=localized.language,
        response_type=response_type,
    )


def build_text_response(
    event: UserTranscriptEvent | VerificationResultEvent,
    state: ConversationState,
    *,
    text: str,
    language: str,
    response_type: ResponseType,
    card_display: CardDisplay | None = None,
    warm_transfer: WarmTransfer | None = None,
) -> AgentResponseEvent:
    """Build an AgentResponseEvent from already-rendered localized text."""
    state.current_language = language
    decision = _DECISION_BY_RESPONSE_TYPE[response_type]
    return AgentResponseEvent(
        event=EventType.AGENT_RESPONSE,
        schema_version=1,
        message_id=uuid4(),
        call_session_id=event.call_session_id,
        turn_id=event.turn_id,
        occurred_at=datetime.now(UTC),
        spoken_response=text,
        response_language=language,
        decision=decision,
        response_type=response_type,
        card_display=card_display,
        warm_transfer=warm_transfer,
    )


def handle_requires_auth_level(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    operation: Operation,
    arguments: dict[str, Any],
    origin_intent: Intent,
    control_response: ControlResponse,
    language: str | None = None,
    workflow_step: str | None = None,
) -> AgentResponseEvent:
    """Persist pending Section C request context and ask caller to enter PIN on keypad."""
    required_level = control_response.required_auth_level or AuthLevel.L2_VERIFIED
    saved_entities = {
        key: value
        for key, value in state.entities.items()
        if value is not None and value != "UNKNOWN"
    }
    state.pending_control_request = PendingControlRequest(
        operation=operation,
        arguments=dict(arguments),
        origin_intent=origin_intent,
        required_auth_level=required_level,
        origin_turn_id=event.turn_id,
        workflow_step=workflow_step or state.current_step,
        entities=saved_entities,
    )
    state.verification_ready_for_retry = False
    state.control_retry_in_progress = False
    state.control_retry_uncertain = False
    state.pending_auth_intent = origin_intent.value
    state.current_intent = origin_intent.value
    state.current_step = "awaiting_verification"
    state.entities = saved_entities

    target_lang = language if language else state.current_language
    localized = banking_formatter.format_control_response(
        operation,
        control_response,
        target_lang,
    )
    return build_text_response(
        event,
        state,
        text=localized.text,
        language=localized.language,
        response_type=VERIFICATION_REQUIRED_RESPONSE_TYPE,
    )


def clear_pending_control_state(state: ConversationState) -> None:
    """Reset pending Section C verification/retry fields while preserving history."""
    state.pending_control_request = None
    state.pending_auth_intent = None
    state.verification_ready_for_retry = False
    state.control_retry_in_progress = False
    state.control_retry_uncertain = False
    state.action_confirmation_in_progress = False
    state.action_confirmation_uncertain = False


def match_card_ref_from_cards(
    cards_data: Any,
    *,
    card_type: str | None = None,
    card_last4: str | None = None,
) -> tuple[str | None, str]:
    """Match a unique Section C opaque `card_ref` from a GET_CARDS payload."""
    if not isinstance(cards_data, dict):
        return None, "not_found"
    raw_cards = cards_data.get("cards")
    if not isinstance(raw_cards, list):
        return None, "not_found"

    expected_type = (
        card_type.strip().lower()
        if isinstance(card_type, str) and card_type.strip() and card_type.strip().upper() != "UNKNOWN"
        else None
    )
    expected_last4 = (
        card_last4.strip()
        if isinstance(card_last4, str) and card_last4.strip()
        else None
    )

    matches: list[dict[str, Any]] = []
    for item in raw_cards:
        if not isinstance(item, dict):
            continue
        card_ref = item.get("card_ref")
        if not isinstance(card_ref, str) or not card_ref.strip():
            continue
        if expected_type is not None and str(item.get("card_type", "")).lower() != expected_type:
            continue
        if expected_last4 is not None and str(item.get("last4", "")) != expected_last4:
            continue
        matches.append(item)

    if not matches:
        return None, "not_found"
    if len(matches) == 1:
        return str(matches[0]["card_ref"]), "matched"
    active_matches = [m for m in matches if str(m.get("status", "")).lower() == "active"]
    if len(active_matches) == 1:
        return str(active_matches[0]["card_ref"]), "matched"
    return None, "ambiguous"


def is_card_ref_non_debit(cards_data: Any, card_ref: str) -> bool:
    """Return True when a matched card_ref in GET_CARDS is explicitly non-debit."""
    if not isinstance(cards_data, dict):
        return False
    raw_cards = cards_data.get("cards")
    if not isinstance(raw_cards, list):
        return False
    for item in raw_cards:
        if isinstance(item, dict) and item.get("card_ref") == card_ref:
            card_type = str(item.get("card_type", "")).strip().lower()
            return bool(card_type) and card_type != "debit"
    return False


_ACCOUNT_TYPE_SYNONYMS: dict[str, frozenset[str]] = {
    "savings": frozenset({"savings"}),
    "current": frozenset({"current", "checking"}),
    "checking": frozenset({"checking", "current"}),
}


_ORDINAL_ACCOUNT_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (
        0,
        re.compile(
            r"(?<!\w)(?:first|1st|pahla|pehla|pahli|pehli"
            r"|पहला|पहली|प्रथम|ഒന്നാമത്തെ|ആദ്യത്തെ|ഒന്നാമത്)(?!\w)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        1,
        re.compile(
            r"(?<!\w)(?:second|2nd|doosra|dusra|doosri|dusri"
            r"|दूसरा|दूसरी|द्वितीय|രണ്ടാമത്തെ|രണ്ടാമത്)(?!\w)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        2,
        re.compile(
            r"(?<!\w)(?:third|3rd|teesra|tisra|teesri|tisri"
            r"|तीसरा|तीसरी|तृतीय|മൂന്നാമത്തെ|മൂന്നാമത്)(?!\w)",
            flags=re.IGNORECASE,
        ),
    ),
)


def extract_account_ordinal(text: str) -> int | None:
    """Deterministically extract a 0-based account ordinal (1st/2nd/3rd) in supported languages."""
    if contains_credential_keyword(text) or contains_explicit_credential(text):
        return None
    matches: list[int] = []
    for index, pattern in _ORDINAL_ACCOUNT_PATTERNS:
        if pattern.search(text):
            matches.append(index)
    if len(matches) == 1:
        return matches[0]
    return None


def extract_account_type_hint(text: str, *, balance_selection: bool = False) -> str | None:
    """Deterministically detect an account type keyword in multilingual transcripts."""
    lowered = text.lower()
    if balance_selection:
        correction = re.split(r"\b(?:i meant|sorry|instead)\b", lowered)[-1]
        for name in ("digital", "value", "platinum", "royale", "ivy", "swadesh"):
            if re.search(rf"\b{name}\b", correction):
                return name
    if any(
        token in lowered
        for token in ("savings", "saving", "bachat", "सेविंग्स", "बचत", "സേവിംഗ്സ്")
    ):
        return "SAVINGS"
    if any(
        token in lowered
        for token in ("current", "checking", "chalu", "करंट", "चालू", "കറന്റ്")
    ):
        return "CURRENT"
    return None


def _extract_last4_from_masked(masked_no: str) -> str:
    """Return only the trailing 4 digits from a masked account number, never XXXXXX."""
    digits = "".join(ch for ch in masked_no if ch.isdigit())
    if len(digits) >= 4:
        return digits[-4:]
    return ""


def format_account_selection_options(
    accounts: list[dict[str, Any]],
    language: str = "en",
) -> str:
    """Format safe account options using only account_type and final 4 digits."""
    from app.response.banking_formatter import format_account_display

    lang = language if language in {item.value for item in SupportedLanguage} else "en"
    labels: list[str] = []
    for item in accounts:
        acct_type = str(item.get("account_type", "")).strip()
        type_label = acct_type.title() if acct_type else ""
        formatted = format_account_display(
            item.get("masked_account_no"),
            language=lang,
            account_type=type_label or None,
        )
        if formatted is not None:
            labels.append(formatted)
        elif type_label:
            if lang == "hi":
                labels.append(f"{type_label} खाता")
            elif lang == "ml":
                labels.append(f"{type_label} അക്കൗണ്ട്")
            else:
                labels.append(f"{type_label} account")
    return ", ".join(labels)


def _match_account_type_from_transcript(
    transcript: str | None,
    valid_accounts: list[dict[str, Any]],
) -> str | None:
    """Data-driven match of a unique account_type from Section C's returned accounts."""
    if not isinstance(transcript, str) or not transcript.strip():
        return None
    norm = re.sub(r"[^\w\s]", " ", transcript.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return None

    distinct_types: list[str] = []
    seen_types: set[str] = set()
    for item in valid_accounts:
        raw_type = str(item.get("account_type", "")).strip().lower()
        if raw_type and raw_type not in seen_types:
            seen_types.add(raw_type)
            distinct_types.append(raw_type)

    if not distinct_types:
        return None

    # 1. Match full normalized account_type names returned by Section C
    matched_types: list[str] = []
    for acct_type in distinct_types:
        if re.search(rf"(?<!\w){re.escape(acct_type)}(?!\w)", norm):
            matched_types.append(acct_type)
    if len(matched_types) == 1:
        return matched_types[0]
    if len(matched_types) > 1:
        return None

    # 2. Match distinctive non-generic tokens from Section C account_type names
    stop_tokens = {"account", "acct", "the", "one", "my", "au", "bank"}
    token_matched: list[str] = []
    for acct_type in distinct_types:
        tokens = [t for t in re.split(r"[\s_-]+", acct_type) if len(t) >= 3 and t not in stop_tokens]
        if any(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", norm) for tok in tokens):
            token_matched.append(acct_type)
    if len(token_matched) == 1:
        return token_matched[0]
    return None


def remember_account_options(state: ConversationState, accounts: list[dict[str, Any]]) -> None:
    state.account_option_suffixes = [
        str(account.get("masked_account_no", ""))[-4:]
        for account in accounts
        if re.search(r"[0-9]{4}$", str(account.get("masked_account_no", "")))
    ]


def selected_account_suffix(text: str, state: ConversationState) -> str | None:
    corrected = extract_corrected_account_suffix(text)
    if corrected is not None:
        return corrected
    index = extract_account_ordinal(text)
    if index is not None and index < len(state.account_option_suffixes):
        return state.account_option_suffixes[index]
    return extract_account_suffix(text, allow_bare_four_digits=True)


def extract_corrected_account_suffix(text: str) -> str | None:
    """Resolve an explicit final account-number correction without using the earlier suffix."""
    if contains_credential_keyword(text) or contains_explicit_credential(text):
        return None
    correction = re.search(r"\bi\s+meant\s+(?:the\s+account\s+ending\s+in\s+)?([0-9]{4})\s*[.!?]*\s*$", text, re.I)
    if correction is None:
        return None
    prefix = text[:correction.start()]
    if not re.search(r"\baccount\s+ending(?:\s+in|\s+with)?\s+(?:[0-9]{4}|\[REDACTED\])", prefix, re.I):
        return None
    return extract_account_suffix(correction[1], allow_bare_four_digits=True)


def match_account_ref_from_summary(
    summary_data: Any,
    *,
    account_type: str | None = None,
    last4: str | None = None,
    transcript: str | None = None,
) -> tuple[str | None, str, list[dict[str, Any]]]:
    """Match a unique Section C opaque `account_ref` from a GET_ACCOUNTS_SUMMARY payload."""
    if not isinstance(summary_data, dict):
        return None, "not_found", []
    raw_accounts = summary_data.get("accounts")
    if not isinstance(raw_accounts, list):
        return None, "not_found", []

    valid_accounts: list[dict[str, Any]] = [
        item
        for item in raw_accounts
        if isinstance(item, dict)
        and isinstance(item.get("account_ref"), str)
        and item["account_ref"].strip()
    ]
    if not valid_accounts:
        return None, "not_found", []

    expected_type = (
        account_type.strip().lower()
        if isinstance(account_type, str)
        and account_type.strip()
        and account_type.strip().upper() not in {"UNKNOWN", "OTHER"}
        else None
    )
    if expected_type is None and transcript:
        expected_type = _match_account_type_from_transcript(transcript, valid_accounts)
    expected_last4 = (
        last4.strip()
        if isinstance(last4, str) and last4.strip()
        else None
    )
    type_aliases = (
        _ACCOUNT_TYPE_SYNONYMS.get(expected_type, frozenset({expected_type}))
        if expected_type is not None
        else None
    )

    matches: list[dict[str, Any]] = []
    for item in valid_accounts:
        if type_aliases is not None:
            item_type = str(item.get("account_type", "")).strip().lower()
            if not item_type or not any(
                alias == item_type or alias in item_type or item_type in alias
                for alias in type_aliases
            ):
                continue
        if expected_last4 is not None:
            masked_no = str(item.get("masked_account_no", "")).strip()
            if len(masked_no) < 4 or masked_no[-4:] != expected_last4:
                continue
        matches.append(item)

    if not matches:
        return None, "not_found", valid_accounts
    if len(matches) == 1:
        return str(matches[0]["account_ref"]), "matched", matches
    return None, "ambiguous", matches


def _preferred_response_language(
    event: UserTranscriptEvent | VerificationResultEvent,
    state: ConversationState,
    nlu_language: object = None,
) -> str:
    if isinstance(event, UserTranscriptEvent):
        return _preferred_language(nlu_language, event.detected_language, state.current_language)
    return _preferred_language(nlu_language, state.current_language, state.current_language)


_AFFIRMATIVE_EXACT = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "confirm",
        "confirmed",
        "proceed",
        "go ahead",
        "do it",
        "that's correct",
        "thats correct",
        "that is correct",
        "that's right",
        "thats right",
        "yes please",
        "yes confirm",
        "yes proceed",
        "yes do it",
        "yes block it",
        "yes go ahead",
        "please proceed",
        "please go ahead",
        "haan",
        "ha",
        "han",
        "ji",
        "ji haan",
        "haan ji",
        "haan kar do",
        "haan kardo",
        "kar do",
        "kardo",
        "kar dijiye",
        "theek hai",
        "thik hai",
        "confirm karo",
        "confirm kar do",
        "yes kar do",
        "bilkul kar do",
        "bilkul sahi",
        "हाँ",
        "हां",
        "जी",
        "जी हाँ",
        "जी हां",
        "हाँ जी",
        "हां जी",
        "ठीक है",
        "कर दो",
        "कर दीजिए",
        "हाँ कर दो",
        "हां कर दो",
        "कन्फर्म",
        "पुष्टि",
        "आगे बढ़ें",
        "ബിൽക്കുൽ",
        "അതെ",
        "ആണ്",
        "ശരി",
        "ചെയ്യാം",
        "ചെയ്യൂ",
        "അതെ ചെയ്യൂ",
        "സ്ഥിരീകരിക്കുന്നു",
        "ഉറപ്പ്",
    }
)
_NEGATIVE_EXACT = frozenset(
    {
        "no",
        "nope",
        "nah",
        "cancel",
        "cancel it",
        "cancel this",
        "abort",
        "stop",
        "decline",
        "never mind",
        "nevermind",
        "leave it",
        "forget it",
        "drop it",
        "i changed my mind",
        "changed my mind",
        "do not",
        "dont",
        "don't",
        "no thanks",
        "no cancel",
        "stop don t block the card",
        "stop do not block the card",
        "रुकिए मेरा कार्ड ब्लॉक मत कीजिए",
        "ruk jao block mat karna",
        "no don't",
        "no do not",
        "nahi",
        "na",
        "naa",
        "mat",
        "mat karo",
        "cancel karo",
        "cancel kar do",
        "rehne do",
        "rahne do",
        "chhodo",
        "chhod do",
        "band karo",
        "ruko",
        "nahi chahiye",
        "नहीं",
        "ना",
        "मत",
        "मत करो",
        "नहीं चाहिए",
        "रद्द",
        "रद्द करो",
        "रद्द करें",
        "रद्द कर दो",
        "रहने दो",
        "छोड़ दो",
        "बंद करो",
        "ഇല്ല",
        "വേണ്ട",
        "അല്ല",
        "റദ്ദാക്കുക",
        "റദ്ദാക്കൂ",
        "വേണ്ട റദ്ദാക്കുക",
        "നിർത്തൂ",
        "ചെയ്യരുത്",
    }
)
_AFFIRMATIVE_CUES = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "confirm",
        "confirmed",
        "proceed",
        "correct",
        "right",
        "haan",
        "ha",
        "han",
        "हाँ",
        "हां",
        "അതെ",
        "ശരി",
    }
)
_NEGATIVE_CUES = frozenset(
    {
        "no",
        "nope",
        "nah",
        "not",
        "dont",
        "don't",
        "never",
        "cancel",
        "abort",
        "stop",
        "decline",
        "leave",
        "forget",
        "nahi",
        "mat",
        "rehne",
        "rahne",
        "chhod",
        "chhodo",
        "नहीं",
        "मत",
        "रद्द",
        "रहने",
        "छोड़",
        "ഇല്ല",
        "വേണ്ട",
        "അല്ല",
        "റദ്ദാക്കുക",
    }
)
_QUESTION_HINTS = re.compile(
    r"\?|\b(?:what|when|where|why|how|which|who|fee|fees|charge|charges|balance|rate|kya|kab|kaise|kitna)\b"
    r"|क्या|कब|कैसे|कितना|എന്ത്|എപ്പോൾ|എങ്ങനെ",
    flags=re.IGNORECASE,
)
_NATURAL_AFFIRMATIVE_PATTERNS = (
    re.compile(
        r"^(?:(?:yes|yeah|yep|yup|sure|please|haan|ha|han|ji(?:\s+haan)?|हाँ|हां|അതെ)\s+)*"
        r"(?:go\s+ahead|proceed|confirm|confirmed|do\s+it|block\s+it|enable\s+it|disable\s+it)"
        r"(?:\s+(?:and\s+)?(?:proceed|confirm|do\s+it|block\s+it|enable\s+it|disable\s+it|please|it|this|that|kar\s*do|kardo|kar\s+dijiye|कर\s+दो|कर\s+दीजिए|ചെയ്യൂ))*$"
    ),
    re.compile(
        r"^(?:(?:yes|yeah|yep|yup|haan|हाँ|हां)\s+)?(?:that'?s|that\s+is)\s+(?:correct|right|fine)(?:\s+please)?$"
    ),
    re.compile(
        r"^(?:haan|ha|han|ji(?:\s+haan)?|bilkul)\s+"
        r"(?:(?:ise|isko|isey|card|mera\s+card|debit\s+card|credit\s+card)\s+)?"
        r"(?:(?:block|band|confirm|enable|disable|proceed)\s+)?"
        r"(?:kar\s*do|kardo|kar\s+dijiye|karo)$"
    ),
    re.compile(
        r"^(?:हाँ|हां|जी(?:\s+हाँ)?|बिल्कुल)\s+"
        r"(?:(?:इसे|इसको|कार्ड|मेरा\s+कार्ड|डेबिट\s+कार्ड|क्रेडिट\s+कार्ड)\s+)?"
        r"(?:(?:ब्लॉक|बंद|कन्फर्म|चालू|आगे)\s+)?"
        r"(?:कर\s+दो|कर\s+दीजिए|बढ़ें)$"
    ),
)
_NATURAL_CANCELLATION_PATTERNS = (
    re.compile(
        r"^(?:(?:no|nope|nah|please|nahi|नहीं)\s+)*"
        r"(?:cancel|abort|stop|decline|never\s*mind|nevermind|leave\s+it|forget\s+it|drop\s+it)"
        r"(?:\s+(?:this|it|that|request|this\s+request|the\s+request|the\s+block|karo|kar\s*do|kardo|करो|कर\s+दो|प्लीज|please))*$"
    ),
    re.compile(
        r"^(?:(?:no|please)\s+)?(?:don'?t|do\s+not)\s+(?:block|disable|enable|change|proceed|do)(?:\s+(?:it|this|that|(?:my|the)\s+(?:debit\s+|credit\s+)?card))?(?:\s+please)?$"
    ),
    re.compile(r"^(?:i\s+)?changed\s+my\s+mind$"),
    re.compile(
        r"^(?:(?:nahi|na)\s+)?(?:rehne|rahne|chhod|chhodo)\s*(?:do|de)?$"
    ),
    re.compile(
        r"^(?:(?:nahi|na)\s+)?(?:block|band|cancel)?\s*mat\s+(?:karo|karna|kardo)$"
    ),
    re.compile(
        r"^(?:नहीं\s+)?(?:इसे\s+|यह\s+)?(?:रद्द|कैंसल)\s+(?:करो|कर\s+दो|कर\s+दीजिए)$"
    ),
    re.compile(r"^(?:मेरा\s+मन\s+बदल\s+गया|रहने\s+दो|छोड़\s+दो|मत\s+(?:करो|ब्लॉक\s+करो))$"),
)
_WITHDRAWAL_PATTERNS = (
    re.compile(
        r"\b(?:i\s+(?:don'?t|do\s+not)\s+want\s+to\s+(?:share|give|provide|continue|proceed|do\s+this)"
        r"|never\s*mind|leave\s+it|forget\s+it|cancel\s+(?:this|it|the\s+request)|changed\s+my\s+mind)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:rehne\s+do|nahi\s+(?:batana|dena|karna)|रद्द\s+(?:करो|कर\s+दो)|रहने\s+दो|नहीं\s+करना)",
        flags=re.IGNORECASE,
    ),
)


def is_natural_cancellation_utterance(transcript: str) -> bool:
    """Return True when the utterance clearly expresses cancellation or withdrawal."""
    if not isinstance(transcript, str):
        return False
    normalized = transcript.replace("’", "'").replace("‘", "'")
    cleaned = re.sub(r"[\s,!?.।॥\"()]+", " ", normalized.strip().lower()).strip()
    if not cleaned or "?" in transcript or _QUESTION_HINTS.search(transcript):
        return False
    if contains_credential_keyword(transcript) or contains_explicit_credential(transcript):
        return False
    if cleaned in _NEGATIVE_EXACT:
        return True
    if any(pattern.fullmatch(cleaned) for pattern in _NATURAL_CANCELLATION_PATTERNS):
        return True
    return any(pattern.search(cleaned) for pattern in _WITHDRAWAL_PATTERNS)


def classify_confirmation_utterance(
    transcript: str, *, operation: Operation | None = None
) -> ConfirmationSignal:
    """Deterministically classify unambiguous YES/NO confirmation replies without NLU."""
    if not isinstance(transcript, str):
        return ConfirmationSignal.UNCLEAR
    normalized = transcript.replace("’", "'").replace("‘", "'")
    cleaned = re.sub(r"[\s,!?.।॥\"()]+", " ", normalized.strip().lower()).strip()
    if not cleaned:
        return ConfirmationSignal.UNCLEAR
    if (
        contains_credential_keyword(transcript)
        or contains_explicit_credential(transcript)
        or is_ambiguous_four_digit_input(transcript)
    ):
        return ConfirmationSignal.UNCLEAR

    if operation is Operation.REQUEST_CARD_BLOCK and re.match(
        r"^(?:(?:wait|stop|no|please)\s+)*(?:don[' ]?t|do\s+not)\s+block\s+(?:it|the\s+card|that\s+card|my\s+card)\b",
        cleaned.replace("’", " "),
    ):
        return ConfirmationSignal.NO
    if "?" in transcript or _QUESTION_HINTS.search(transcript):
        return ConfirmationSignal.UNCLEAR

    tokens = set(cleaned.split())
    has_pos_cue = bool(tokens & _AFFIRMATIVE_CUES)
    has_neg_cue = bool(tokens & _NEGATIVE_CUES)
    if has_pos_cue and has_neg_cue:
        return ConfirmationSignal.UNCLEAR

    if cleaned in _AFFIRMATIVE_EXACT and not has_neg_cue:
        return ConfirmationSignal.YES
    if cleaned in _NEGATIVE_EXACT and not has_pos_cue:
        return ConfirmationSignal.NO

    if operation is Operation.REQUEST_CARD_BLOCK and cleaned in {
        "yes block that card", "yes block the card", "हाँ उसी कार्ड को ब्लॉक कर दीजिए",
        "हां उसी कार्ड को ब्लॉक कर दीजिए", "haan wahi card block kar do",
    }:
        return ConfirmationSignal.YES

    if len(cleaned.split()) <= 8:
        if not has_neg_cue and any(pattern.fullmatch(cleaned) for pattern in _NATURAL_AFFIRMATIVE_PATTERNS):
            return ConfirmationSignal.YES
        if not has_pos_cue and any(pattern.fullmatch(cleaned) for pattern in _NATURAL_CANCELLATION_PATTERNS):
            return ConfirmationSignal.NO

    return ConfirmationSignal.UNCLEAR


def _card_display(data: Mapping[str, Any], *, status: str | None = None, reference_id: str | None = None) -> CardDisplay | None:
    """Expose only masked, authoritative card details to the Voice console."""
    channels = {}
    if data.get("channel") in {"ECOM", "POS", "ATM"} and isinstance(data.get("enabled"), bool) and reference_id:
        channels[data["channel"]] = data["enabled"]
    try:
        return CardDisplay(last4=data.get("last4"), card_type=data.get("card_type"),
                           status=status, channels=channels, reference_id=reference_id)
    except ValidationError:
        return None


def apply_non_auth_control_response(
    event: UserTranscriptEvent | VerificationResultEvent,
    state: ConversationState,
    ctrl_resp: ControlResponse,
    *,
    operation: Operation,
    arguments: dict[str, Any],
    origin_intent: Intent,
    success_response_type: ResponseType,
    language: str,
    allow_which_card_prompt: bool = False,
    confirmation_expired: bool = False,
    is_action_confirmation: bool = False,
) -> AgentResponseEvent:
    """Apply authoritative Section C non-AUTH_LEVEL responses consistently across initial & retry calls."""
    if ctrl_resp.status is ControlStatus.REQUIRES:
        if ctrl_resp.requires is Requirement.CONFIRMATION:
            localized = (
                banking_formatter.format_confirmation_read_back(
                    ctrl_resp,
                    language,
                    expired=True,
                )
                if confirmation_expired
                else banking_formatter.format_control_response(
                    operation,
                    ctrl_resp,
                    language,
                )
            )
            data = ctrl_resp.data if isinstance(ctrl_resp.data, dict) else {}
            raw_read_back = (
                dict(data["read_back"])
                if isinstance(data.get("read_back"), dict)
                else {}
            )
            raw_transfer_to = data.get("transfer_to")

            staged_action: PendingAction | None = None
            if ctrl_resp.action_id and ctrl_resp.confirmation_token:
                try:
                    staged_action = PendingAction(
                        action_id=ctrl_resp.action_id,
                        confirmation_token=ctrl_resp.confirmation_token,
                        operation=operation,
                        arguments=dict(arguments),
                        read_back=raw_read_back,
                        transfer_to=raw_transfer_to,
                    )
                except ValidationError:
                    staged_action = None

            clear_pending_control_state(state)
            if staged_action is not None:
                state.pending_action = staged_action
                state.current_intent = origin_intent.value
                state.current_step = "awaiting_confirmation"
                return build_text_response(
                    event,
                    state,
                    text=localized.text,
                    language=localized.language,
                    response_type=ResponseType.MISSING_INFORMATION,
                    card_display=_card_display(raw_read_back, status="active"),
                )
            _complete_workflow(state)
            fallback = response_service.get_response(ResponseKey.ACTION_REFUSED, language)
            return build_text_response(
                event,
                state,
                text=fallback.text,
                language=fallback.language,
                response_type=ResponseType.WORKFLOW_UNAVAILABLE,
            )

        clear_pending_control_state(state)
        _complete_workflow(state)
        fallback = response_service.get_response(ResponseKey.ACTION_REFUSED, language)
        return build_text_response(
            event,
            state,
            text=fallback.text,
            language=fallback.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if ctrl_resp.status is ControlStatus.REFUSED:
        if (
            allow_which_card_prompt
            and ctrl_resp.error_code in {"which_card", "card_ref_required"}
            and origin_intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL}
        ):
            clear_pending_control_state(state)
            state.current_intent = origin_intent.value
            state.current_step = "selecting_card"
            prompt = response_service.get_response(ResponseKey.ASK_CARD_LAST_FOUR, language)
            return build_text_response(
                event,
                state,
                text=prompt.text,
                language=prompt.language,
                response_type=ResponseType.CARD_SELECTION_REQUIRED,
            )

        if (
            ctrl_resp.error_code == "account_ref_required"
            and origin_intent is Intent.PERSONAL_BANKING_QUERY
        ):
            saved_entities = dict(state.entities)
            saved_entities.setdefault("personal_query_type", PersonalQueryType.TRANSACTIONS.value)
            if (
                "count" in arguments
                and isinstance(arguments["count"], int)
                and not isinstance(arguments["count"], bool)
                and "transaction_count" not in saved_entities
            ):
                saved_entities["transaction_count"] = arguments["count"]
            clear_pending_control_state(state)
            state.current_intent = origin_intent.value
            state.current_step = "selecting_account"
            state.entities = saved_entities
            prompt = response_service.get_response(
                ResponseKey.ASK_ACCOUNT_TYPE_OR_LAST_FOUR,
                language,
            )
            return build_text_response(
                event,
                state,
                text=prompt.text,
                language=prompt.language,
                response_type=ResponseType.ACCOUNT_SELECTION_REQUIRED,
            )

        handoff_reason = derive_handoff_reason(state, explicit_reason="fraud")
        clear_pending_control_state(state)
        _complete_workflow(state)
        if ctrl_resp.error_code == "card_lookup_locked":
            if can_offer_proactive_escalation(state, force=True):
                offer_escalation(state, reason=handoff_reason)
                locked_prompt = response_service.get_response(
                    ResponseKey.CARD_LOOKUP_LOCKED,
                    language,
                )
            else:
                locked_prompt = response_service.get_response(
                    ResponseKey.CARD_LOOKUP_LOCKED_NO_OFFER,
                    language,
                )
            return build_text_response(
                event,
                state,
                text=locked_prompt.text,
                language=locked_prompt.language,
                response_type=ResponseType.WORKFLOW_UNAVAILABLE,
            )
        if ctrl_resp.error_code == "verification_locked":
            state.verification_locked = True
            if can_offer_proactive_escalation(state, force=True):
                offer_escalation(
                    state,
                    reason=(
                        "card_issue"
                        if origin_intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL}
                        else "account_issue"
                    ),
                )
            locked = response_service.get_response(ResponseKey.VERIFICATION_LOCKED, language)
            return build_text_response(
                event,
                state,
                text=locked.text,
                language=locked.language,
                response_type=ResponseType.WORKFLOW_UNAVAILABLE,
            )
        localized = banking_formatter.format_control_response(operation, ctrl_resp, language)
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if ctrl_resp.status is ControlStatus.UNKNOWN:
        state.verification_ready_for_retry = False
        state.control_retry_in_progress = False
        state.action_confirmation_in_progress = False
        if is_action_confirmation:
            state.action_confirmation_uncertain = True
            state.current_step = "confirmation_outcome_uncertain"
        else:
            state.control_retry_uncertain = True
            state.current_step = "control_retry_uncertain"
        localized = banking_formatter.format_control_response(operation, ctrl_resp, language)
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if ctrl_resp.status is ControlStatus.FAILED:
        clear_pending_control_state(state)
        _complete_workflow(state)
        state.backend_failures += 1
        state.failed_turns += 1
        if (
            state.backend_failures >= settings.escalation_backend_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason=derive_handoff_reason(state))
            return build_localized_event_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_BACKEND,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )
        localized = banking_formatter.format_control_response(operation, ctrl_resp, language)
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if (
        operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}
        and not ctrl_resp.reference_id
    ):
        state.verification_ready_for_retry = False
        state.control_retry_in_progress = False
        state.action_confirmation_in_progress = False
        if is_action_confirmation:
            state.action_confirmation_uncertain = True
            state.current_step = "confirmation_outcome_uncertain"
        else:
            state.control_retry_uncertain = True
            state.current_step = "control_retry_uncertain"
        localized = banking_formatter.format_control_response(operation, ctrl_resp, language)
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if operation is Operation.GET_ACCOUNTS_SUMMARY and state.entities.get("single_balance"):
        accounts = ctrl_resp.data.get("accounts", [])
        accounts = [item for item in accounts if isinstance(item, dict)] if isinstance(accounts, list) else []
        if state.entities.get("other_balance") and state.last_balance_last4:
            accounts = [a for a in accounts if str(a.get("masked_account_no", ""))[-4:] != state.last_balance_last4]
        ref, match_status, matches = match_account_ref_from_summary(
            {"accounts": accounts}, account_type=state.entities.get("account_type"), last4=state.entities.get("last4"),
        )
        if match_status == "matched" and ref is not None:
            account = matches[0]
            state.last_balance_last4 = str(account["masked_account_no"])[-4:]
            ctrl_resp = ctrl_resp.model_copy(update={"data": {"accounts": [account]}})
        elif matches:
            clear_pending_control_state(state)
            state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
            state.current_step = "selecting_account"
            state.entities["personal_query_type"] = PersonalQueryType.ACCOUNTS_SUMMARY.value
            state.entities.pop("account_type", None)
            state.entities.pop("last4", None)
            state.entities.pop("other_balance", None)
            remember_account_options(state, matches)
            localized = response_service.get_response(
                ResponseKey.ASK_ACCOUNT_SELECTION_WITH_OPTIONS if match_status != "not_found" else ResponseKey.ASK_ACCOUNT_SELECTION_UNMATCHED,
                language, options=format_account_selection_options(matches, language=language),
            )
            return build_text_response(event, state, text=localized.text, language=localized.language,
                                       response_type=ResponseType.ACCOUNT_SELECTION_REQUIRED)
        else:
            ctrl_resp = ctrl_resp.model_copy(update={"data": {"accounts": []}})

    localized = banking_formatter.format_control_response(operation, ctrl_resp, language)
    out_text = localized.text
    card_display = None
    if operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL} and ctrl_resp.reference_id:
        card_display = _card_display(
            ctrl_resp.data, status="blocked" if operation is Operation.REQUEST_CARD_BLOCK else "active",
            reference_id=ctrl_resp.reference_id,
        )
    if operation in {
        Operation.GET_ACCOUNTS_SUMMARY,
        Operation.GET_FDS,
        Operation.GET_LOANS,
        Operation.GET_TRANSACTIONS,
        Operation.GET_RELATIONSHIP_SUMMARY,
    }:
        out_text = format_spoken_text(out_text, localized.language)
    reset_failure_counters(state)
    clear_pending_control_state(state)
    _complete_workflow(state)
    return build_text_response(
        event,
        state,
        text=out_text,
        language=localized.language,
        response_type=success_response_type,
        card_display=card_display,
    )


def collect_card_operation_inputs(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    *,
    origin_intent: Intent,
    initial_entities: dict[str, Any] | None = None,
) -> AgentResponseEvent | None:
    """Validate and prompt for missing card-block or card-control parameters before calling Section C."""
    prior_step = state.current_step
    merged = dict(state.entities)
    if initial_entities:
        for key, value in initial_entities.items():
            if value is not None and value != "UNKNOWN":
                merged[key] = value
    for key, value in result.entities.model_dump(mode="json", exclude_none=True).items():
        if value != "UNKNOWN":
            merged[key] = value
    state.entities = merged
    state.current_intent = origin_intent.value

    if not _has_entity(state, "card_last4") and prior_step != "resuming_after_identification":
        allow_bare = (
            prior_step == "selecting_card"
            and origin_intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL}
        )
        extracted_suffix = extract_card_suffix(
            event.transcript,
            allow_bare_four_digits=allow_bare,
        )
        has_credential_issue = (
            contains_credential_keyword(event.transcript)
            or (contains_explicit_credential(event.transcript) and extracted_suffix is None)
            or (is_ambiguous_four_digit_input(event.transcript) and extracted_suffix is None)
        )
        if has_credential_issue:
            state.current_step = "selecting_card"
            return _response(
                event,
                result,
                state,
                ResponseKey.SECURITY_WARNING,
                ResponseType.MISSING_INFORMATION,
            )
        if extracted_suffix is not None:
            state.entities["card_last4"] = extracted_suffix

    card_type = state.entities.get("card_type")
    if origin_intent is Intent.CARD_CONTROL and card_type == "CREDIT":
        clear_pending_control_state(state)
        _complete_workflow(state)
        return _response(
            event,
            result,
            state,
            ResponseKey.CARD_CONTROL_DEBIT_ONLY,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    if card_type == "PREPAID":
        clear_pending_control_state(state)
        _complete_workflow(state)
        return _response(
            event,
            result,
            state,
            ResponseKey.ACTION_REFUSED,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if origin_intent is Intent.BLOCK_CARD:
        card_reason = state.entities.get("card_reason")
        is_lost_or_stolen = card_reason in {"LOST", "STOLEN"}
        if not _has_entity(state, "card_type"):
            state.current_step = "selecting_card"
            return _response(
                event,
                result,
                state,
                ResponseKey.ASK_CARD_TYPE_OR_LAST_FOUR,
                ResponseType.CARD_SELECTION_REQUIRED,
            )
        if not is_lost_or_stolen and not _has_entity(state, "card_last4"):
            state.current_step = "selecting_card"
            return _response(
                event,
                result,
                state,
                ResponseKey.ASK_CARD_LAST_FOUR,
                ResponseType.CARD_SELECTION_REQUIRED,
            )
        return None

    # CARD_CONTROL requires channel, enabled state, and card_last4
    channel = state.entities.get("card_channel")
    if not _has_entity(state, "card_channel"):
        state.current_step = "collecting_control_details"
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_CARD_CHANNEL,
            ResponseType.MISSING_INFORMATION,
        )
    if not isinstance(state.entities.get("channel_enabled"), bool):
        state.current_step = "collecting_control_details"
        lang = _preferred_language(result.language, event.detected_language, state.current_language)
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_CARD_CONTROL_ACTION,
            ResponseType.MISSING_INFORMATION,
            channel_name=banking_formatter.format_channel_label(str(channel), lang),
        )
    if not _has_entity(state, "card_last4"):
        state.current_step = "selecting_card"
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_CARD_LAST_FOUR,
            ResponseType.CARD_SELECTION_REQUIRED,
        )
    return None


def build_personal_banking_request(
    result: NLUResult,
    state: ConversationState,
    *,
    initial_entities: dict[str, Any] | None = None,
) -> tuple[Operation | None, dict[str, Any]]:
    """Map PERSONAL_BANKING_QUERY entities to the corresponding Section C Operation."""
    merged = dict(initial_entities) if initial_entities else {}
    preserving_tx_selection = state.current_step == "selecting_account"
    selected_query_type = state.entities.get("personal_query_type", PersonalQueryType.TRANSACTIONS.value)
    if preserving_tx_selection:
        for key, value in state.entities.items():
            if value is not None and value != "UNKNOWN":
                merged.setdefault(key, value)
    for key, value in result.entities.model_dump(mode="json", exclude_none=True).items():
        if value == "UNKNOWN":
            continue
        if preserving_tx_selection and key == "personal_query_type":
            continue
        if preserving_tx_selection and key == "account_type" and value == "OTHER":
            continue
        merged[key] = value
    if preserving_tx_selection:
        merged["personal_query_type"] = selected_query_type
    state.entities = merged
    query_type = merged.get("personal_query_type")
    if query_type is None:
        return None, {}
    operation = _PERSONAL_OPERATION_BY_QUERY_TYPE.get(str(query_type))
    if operation is None:
        return None, {}
    arguments: dict[str, Any] = {}
    if operation is Operation.GET_TRANSACTIONS:
        tx_count = merged.get("transaction_count")
        if isinstance(tx_count, int) and not isinstance(tx_count, bool) and tx_count >= 1:
            arguments["count"] = min(tx_count, 5)
    return operation, arguments


async def submit_control_for_operation(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    operation: Operation,
    arguments: dict[str, Any],
    origin_intent: Intent,
    response_type: ResponseType,
    workflow_step: str | None = None,
) -> AgentResponseEvent:
    """Submit a banking operation to Section C and preserve pending request on L2 requirement."""
    language = _preferred_language(
        result.language,
        event.detected_language,
        state.current_language,
    )
    request = ControlRequest(
        call_session_id=state.call_session_id,
        turn_id=event.turn_id,
        operation=operation,
        arguments=dict(arguments),
    )
    try:
        ctrl_resp = await client.submit_control(request)
    except ControlClientError:
        _complete_workflow(state)
        state.backend_failures += 1
        state.failed_turns += 1
        if (
            state.backend_failures >= settings.escalation_backend_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason=derive_handoff_reason(state))
            return build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_BACKEND,
                ResponseType.WORKFLOW_UNAVAILABLE,
                nlu_language=result.language,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.CONTROL_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
            nlu_language=result.language,
        )

    if (
        ctrl_resp.status is ControlStatus.REQUIRES
        and ctrl_resp.requires is Requirement.AUTH_LEVEL
    ):
        return handle_requires_auth_level(
            event,
            state,
            operation=operation,
            arguments=arguments,
            origin_intent=origin_intent,
            control_response=ctrl_resp,
            language=language,
            workflow_step=workflow_step,
        )

    return apply_non_auth_control_response(
        event,
        state,
        ctrl_resp,
        operation=operation,
        arguments=arguments,
        origin_intent=origin_intent,
        success_response_type=response_type,
        language=language,
        allow_which_card_prompt=(
            operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}
        ),
    )


def handle_route(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    """Handle a route with local state updates and safe, non-operative replies."""
    if decision.target == RouteTarget.HUMAN_TRANSFER:
        if state.pending_switch is not None:
            _restore_previous_workflow(state)
        clear_pending_escalation(state)
        state.handoff_status = "unavailable"
        return _response(
            event,
            result,
            state,
            ResponseKey.HUMAN_TRANSFER,
            ResponseType.HUMAN_TRANSFER,
        )

    if decision.target == RouteTarget.CANCEL_WORKFLOW:
        _clear_local_workflow(state)
        return _response(
            event,
            result,
            state,
            ResponseKey.LOCAL_CANCELLATION_NOTICE,
            ResponseType.CANCELLED,
        )

    if decision.target == RouteTarget.LOW_CONFIDENCE:
        state.current_step = "awaiting_intent_routing"
        return build_understanding_failure_response(
            event,
            state,
            nlu_language=result.language,
            initial_key=ResponseKey.CLARIFICATION,
        )

    if decision.target == RouteTarget.SWITCH_WORKFLOW_CONFIRMATION:
        previous_intent = decision.workflow_intent
        if previous_intent is not None:
            target_entities = {
                key: value
                for key, value in result.entities.model_dump(
                    mode="json",
                    exclude_none=True,
                ).items()
                if value != "UNKNOWN"
            }
            target_query: str | None = None
            if result.intent == Intent.KB_QUERY and "rate_product" not in target_entities:
                scrubbed_query = sanitize_text(
                    redact_mobile_numbers(event.transcript),
                    allow_explicit_card_suffix=False,
                    preserve_amounts=True,
                ).strip()[:500].strip()
                if scrubbed_query and re.sub(r"\[REDACTED\]|\W+", "", scrubbed_query):
                    target_query = scrubbed_query
            state.pending_switch = PendingWorkflowSwitch(
                target_intent=result.intent,
                target_entities=target_entities,
                target_query=target_query,
                previous_intent=previous_intent,
                previous_step=state.current_step,
                previous_entities=dict(state.entities),
                previous_pending_action=(
                    state.pending_action.model_copy(deep=True)
                    if state.pending_action is not None
                    else None
                ),
                previous_pending_control_request=(
                    state.pending_control_request.model_copy(deep=True)
                    if state.pending_control_request is not None
                    else None
                ),
                previous_pending_auth_intent=state.pending_auth_intent,
                previous_card_suffix_turn_ids=tuple(state.card_suffix_turn_ids),
            )
        state.current_step = "awaiting_workflow_switch_confirmation"
        switch_lang = _preferred_language(result.language, event.detected_language, state.current_language)
        return _response(
            event,
            result,
            state,
            ResponseKey.WORKFLOW_SWITCH_CONFIRMATION,
            ResponseType.WORKFLOW_SWITCH_CONFIRMATION,
            current_request=_workflow_description(
                previous_intent, switch_lang, entities=state.entities
            ),
            target_request=_workflow_description(
                result.intent,
                switch_lang,
                entities=result.entities.model_dump(mode="json", exclude_none=True),
            ),
        )

    if decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION:
        return _handle_workflow_switch_confirmation(
            decision,
            event,
            result,
            state,
        )

    if decision.target == RouteTarget.CONTINUE_WORKFLOW:
        return _continue_workflow(decision, event, result, state)

    return _handle_new_intent(decision, event, result, state)


def _continue_workflow(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    workflow_intent = decision.workflow_intent
    if state.current_step == "awaiting_mobile_number":
        if (
            is_natural_cancellation_utterance(event.transcript)
            or (
                result.intent == Intent.CONFIRMATION
                and result.confirmation_signal == ConfirmationSignal.NO
            )
        ):
            _clear_local_workflow(state)
            return _response(
                event,
                result,
                state,
                ResponseKey.LOCAL_CANCELLATION_NOTICE,
                ResponseType.CANCELLED,
            )
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_MOBILE_NUMBER,
            ResponseType.IDENTIFICATION_REQUIRED,
        )
    if state.current_step == "awaiting_verification":
        if (
            contains_credential_keyword(event.transcript)
            or is_ambiguous_four_digit_input(event.transcript)
        ):
            return _response(
                event,
                result,
                state,
                ResponseKey.SECURITY_WARNING,
                ResponseType.MISSING_INFORMATION,
            )
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_KEYPAD_TPIN,
            VERIFICATION_REQUIRED_RESPONSE_TYPE,
        )
    _merge_entities(state, result)

    if workflow_intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL}:
        if state.current_step == "awaiting_confirmation" or state.pending_action is not None:
            return _handle_pending_confirmation(event, result, state)

        missing_step = _collect_card_selection_entities(
            event,
            result,
            state,
            require_card_type=(workflow_intent == Intent.BLOCK_CARD),
        )
        if missing_step is not None:
            return missing_step

        state.current_step = "awaiting_intent_routing"
        return _response(
            event,
            result,
            state,
            ResponseKey.WORKFLOW_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    state.current_step = "awaiting_intent_routing"
    return _response(
        event,
        result,
        state,
        ResponseKey.WORKFLOW_UNAVAILABLE,
        ResponseType.WORKFLOW_UNAVAILABLE,
    )


def _handle_new_intent(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    *,
    initial_entities: dict[str, Any] | None = None,
) -> AgentResponseEvent:
    state.current_intent = decision.intent.value
    merged_entities = dict(initial_entities) if initial_entities else {}
    for key, value in result.entities.model_dump(mode="json", exclude_none=True).items():
        if value != "UNKNOWN":
            merged_entities[key] = value
    state.entities = merged_entities
    state.current_step = "awaiting_intent_routing"

    if decision.target == RouteTarget.GREETING:
        greeting_key = (
            ResponseKey.GREETING_RETURNING if state.greeting_sent else ResponseKey.GREETING
        )
        state.greeting_sent = True
        response = _response(
            event,
            result,
            state,
            greeting_key,
            ResponseType.GREETING,
        )
        _complete_workflow(state)
        return response
    if decision.target == RouteTarget.KB_QUERY:
        response = _response(
            event,
            result,
            state,
            ResponseKey.KB_UNAVAILABLE,
            ResponseType.KB_QUERY,
        )
        _complete_workflow(state)
        return response
    if decision.target == RouteTarget.PERSONAL_BANKING_QUERY:
        response = _response(
            event,
            result,
            state,
            ResponseKey.PERSONAL_DATA_UNAVAILABLE,
            ResponseType.PERSONAL_BANKING_QUERY,
        )
        _complete_workflow(state)
        return response
    if decision.target in {RouteTarget.BLOCK_CARD, RouteTarget.CARD_CONTROL}:
        workflow_intent = (
            Intent.CARD_CONTROL
            if decision.target == RouteTarget.CARD_CONTROL
            else Intent.BLOCK_CARD
        )
        return _continue_workflow(
            decision.model_copy(update={"workflow_intent": workflow_intent}),
            event,
            result,
            state,
        )
    if decision.target == RouteTarget.OTHER_BANKING_ACTION:
        unsupported_key = (
            ResponseKey.CARD_UNBLOCK_UNSUPPORTED
            if is_unblock_card_request(event.transcript)
            else ResponseKey.WORKFLOW_UNAVAILABLE
        )
        response = _response(
            event,
            result,
            state,
            unsupported_key,
            ResponseType.OTHER_BANKING_ACTION,
        )
        _complete_workflow(state)
        return response
    if decision.target == RouteTarget.FAREWELL:
        response = _response(
            event,
            result,
            state,
            ResponseKey.FAREWELL,
            ResponseType.FAREWELL,
        )
        _complete_workflow(state)
        return response
    if decision.target == RouteTarget.ACKNOWLEDGMENT:
        response = _response(
            event,
            result,
            state,
            ResponseKey.ACKNOWLEDGMENT,
            ResponseType.ACKNOWLEDGMENT,
        )
        _complete_workflow(state)
        return response
    response_key = (
        ResponseKey.UNKNOWN_INTENT
        if decision.target == RouteTarget.CLARIFICATION
        else ResponseKey.CLARIFICATION
    )
    response = build_understanding_failure_response(
        event,
        state,
        nlu_language=result.language,
        initial_key=response_key,
        semantic=result.semantic,
    )
    _complete_workflow(state)
    return response


def _merge_entities(state: ConversationState, result: NLUResult) -> None:
    """Update known workflow entities without overwriting them with missing values."""
    incoming = result.entities.model_dump(mode="json", exclude_none=True)
    for key, value in incoming.items():
        if value != "UNKNOWN":
            state.entities[key] = value


def _has_entity(state: ConversationState, name: str) -> bool:
    value = state.entities.get(name)
    return value is not None and value != "UNKNOWN" and value != ""


def _handle_pending_confirmation(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    """Handle local confirmation YES/NO/UNCLEAR before Section C execution."""
    if result.confirmation_signal == ConfirmationSignal.YES:
        response = _response(
            event,
            result,
            state,
            ResponseKey.CONFIRMATION_RECORDED,
            ResponseType.CONFIRMATION_RECEIVED,
        )
        _complete_workflow(state)
        state.current_step = "confirmation_received_pending_section_c"
        return response
    if result.confirmation_signal == ConfirmationSignal.NO:
        _clear_local_workflow(state)
        return _response(
            event,
            result,
            state,
            ResponseKey.LOCAL_CANCELLATION_NOTICE,
            ResponseType.CANCELLED,
        )
    return _response(
        event,
        result,
        state,
        ResponseKey.CONFIRMATION_CLARIFICATION,
        ResponseType.CONFIRMATION_CLARIFICATION,
    )


def _collect_card_selection_entities(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    *,
    require_card_type: bool,
) -> AgentResponseEvent | None:
    """Collect safe card selection attributes while rejecting bare credentials."""
    if (
        state.current_step == "selecting_card"
        and contains_explicit_credential(event.transcript)
        and extract_card_suffix(event.transcript) is None
    ):
        return _response(
            event,
            result,
            state,
            ResponseKey.SECURITY_WARNING,
            ResponseType.MISSING_INFORMATION,
        )

    if not _has_entity(state, "card_last4"):
        extracted_suffix = extract_card_suffix(
            event.transcript,
            allow_bare_four_digits=(state.current_step == "selecting_card"),
        )
        if extracted_suffix is not None:
            state.entities["card_last4"] = extracted_suffix

    if require_card_type and not _has_entity(state, "card_type"):
        state.current_step = "selecting_card"
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_CARD_TYPE_OR_LAST_FOUR,
            ResponseType.CARD_SELECTION_REQUIRED,
        )
    if not _has_entity(state, "card_last4"):
        state.current_step = "selecting_card"
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_CARD_LAST_FOUR,
            ResponseType.CARD_SELECTION_REQUIRED,
        )
    return None


def _clear_local_workflow(state: ConversationState) -> None:
    """Clear only Section B context; does not cancel any Section C preparation."""
    state.current_intent = None
    state.current_step = "awaiting_transcript"
    state.entities = {}
    state.pending_auth_intent = None
    state.pending_control_request = None
    state.verification_ready_for_retry = False
    state.control_retry_in_progress = False
    state.control_retry_uncertain = False
    state.action_confirmation_in_progress = False
    state.action_confirmation_uncertain = False
    state.pending_action = None
    state.pending_switch = None
    state.card_suffix_turn_ids = []


def build_understanding_failure_response(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    nlu_language: object = None,
    initial_key: ResponseKey = ResponseKey.CLARIFICATION,
    semantic: Any | None = None,
) -> AgentResponseEvent:
    """Apply progressive clarification before proactively offering human support."""
    state.understanding_failures += 1
    state.failed_turns += 1
    if (
        state.understanding_failures >= settings.escalation_understanding_threshold
        and can_offer_proactive_escalation(state)
    ):
        offer_escalation(state, reason="not_understood")
        return build_localized_response(
            event,
            state,
            ResponseKey.ESCALATION_OFFER_UNDERSTANDING,
            ResponseType.CLARIFICATION,
            nlu_language=nlu_language,
        )
    if semantic is not None:
        from app.nlu.schemas import ReferenceStatus

        if getattr(semantic, "is_incomplete_fragment", False):
            return build_localized_response(
                event,
                state,
                ResponseKey.CLARIFICATION_TOPIC_OPTIONS,
                ResponseType.CLARIFICATION,
                nlu_language=nlu_language,
            )
        ref_status = getattr(semantic, "reference_status", None)
        if ref_status in {ReferenceStatus.AMBIGUOUS, ReferenceStatus.UNRESOLVED}:
            available = [
                opt.name
                for opt in state.dialogue_context.mentioned_options[:5]
                if getattr(opt, "name", None)
            ] or list(state.recent_options[:5])
            req_desc = getattr(semantic, "requested_descriptor", None)
            if isinstance(req_desc, str) and req_desc.strip() and available:
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.CLARIFICATION_DESCRIPTOR_UNVERIFIED,
                    ResponseType.CLARIFICATION,
                    nlu_language=nlu_language,
                    descriptor=req_desc.strip()[:60],
                    options=", ".join(available),
                )
            if available:
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.CLARIFICATION_CHOOSE_OPTION,
                    ResponseType.CLARIFICATION,
                    nlu_language=nlu_language,
                    options=", ".join(available),
                )
            return build_localized_response(
                event,
                state,
                ResponseKey.CLARIFICATION_WHICH_PRODUCT,
                ResponseType.CLARIFICATION,
                nlu_language=nlu_language,
            )
    if state.understanding_failures == 2:
        return build_localized_response(
            event,
            state,
            ResponseKey.CLARIFICATION_RETRY_2,
            ResponseType.CLARIFICATION,
            nlu_language=nlu_language,
        )
    if state.understanding_failures == 1 and is_incomplete_fragment(event.transcript):
        return build_localized_response(
            event,
            state,
            ResponseKey.CLARIFICATION_TOPIC_OPTIONS,
            ResponseType.CLARIFICATION,
            nlu_language=nlu_language,
        )
    return build_localized_response(
        event,
        state,
        initial_key,
        ResponseType.CLARIFICATION,
        nlu_language=nlu_language,
    )


def _response(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    response_key: ResponseKey,
    response_type: ResponseType,
    **kwargs: object,
) -> AgentResponseEvent:
    return build_localized_response(
        event,
        state,
        response_key,
        response_type,
        nlu_language=result.language,
        **kwargs,
    )


_INPUT_LANGUAGE_ALIASES = {
    "en": "en",
    "hi": "hi",
    "hinglish": "hinglish",
    "ml": "ml",
    "ml-en": "ml",
    "kn": "kn",
    "ta": "ta",
    "bn": "bn",
    "od": "od",
    "or": "od",
}


def _normalize_supported_language(raw_language: object) -> str | None:
    """Map supported language codes (including ml-en and BCP-47 tags) to canonical codes."""
    if not isinstance(raw_language, str):
        return None
    cleaned = raw_language.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    if cleaned in _INPUT_LANGUAGE_ALIASES:
        return _INPUT_LANGUAGE_ALIASES[cleaned]
    base = cleaned.split("-", 1)[0]
    return _INPUT_LANGUAGE_ALIASES.get(base)


def _preferred_language(
    nlu_language: object,
    detected_language: str,
    fallback_language: str = "en",
) -> str:
    normalized_detected = _normalize_supported_language(detected_language)
    if normalized_detected in {"kn", "ta", "bn", "od", "ml"}:
        return normalized_detected
    has_explicit_language = False
    if isinstance(nlu_language, str) and nlu_language.strip():
        has_explicit_language = True
        normalized_nlu = _normalize_supported_language(nlu_language)
        if normalized_nlu is not None:
            return normalized_nlu
    if isinstance(detected_language, str) and detected_language.strip():
        cleaned_detected = detected_language.strip().lower()
        if cleaned_detected not in {"unknown", "und"}:
            has_explicit_language = True
        normalized_detected = _normalize_supported_language(detected_language)
        if normalized_detected is not None:
            return normalized_detected
    if has_explicit_language:
        return "en"
    normalized_fallback = _normalize_supported_language(fallback_language)
    return normalized_fallback if normalized_fallback is not None else "en"


def _handle_workflow_switch_confirmation(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    pending_switch = state.pending_switch
    if pending_switch is None:
        return _response(
            event,
            result,
            state,
            ResponseKey.UNKNOWN_INTENT,
            ResponseType.CLARIFICATION,
        )

    if result.intent == Intent.CANCELLATION:
        return _resume_previous_workflow(pending_switch, event, result, state)

    if result.confirmation_signal == ConfirmationSignal.YES:
        state.pending_switch = None
        state.entities = {}
        state.pending_auth_intent = None
        state.pending_control_request = None
        state.verification_ready_for_retry = False
        state.control_retry_in_progress = False
        state.control_retry_uncertain = False
        state.action_confirmation_in_progress = False
        state.action_confirmation_uncertain = False
        state.pending_action = None
        state.card_suffix_turn_ids = []
        target_decision = decision.model_copy(
            update={
                "target": _target_route_for_intent(pending_switch.target_intent),
                "intent": pending_switch.target_intent,
                "workflow_intent": pending_switch.target_intent,
            }
        )
        return _handle_new_intent(
            target_decision,
            event,
            result,
            state,
            initial_entities=pending_switch.target_entities,
        )

    if result.confirmation_signal == ConfirmationSignal.NO:
        return _resume_previous_workflow(pending_switch, event, result, state)

    return _response(
        event,
        result,
        state,
        ResponseKey.WORKFLOW_SWITCH_CLARIFICATION,
        ResponseType.CONFIRMATION_CLARIFICATION,
    )


def _resume_previous_workflow(
    pending_switch: PendingWorkflowSwitch,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    state.pending_switch = None
    state.current_intent = pending_switch.previous_intent.value
    state.current_step = pending_switch.previous_step
    state.entities = dict(pending_switch.previous_entities)
    state.pending_control_request = (
        pending_switch.previous_pending_control_request.model_copy(deep=True)
        if pending_switch.previous_pending_control_request is not None
        else None
    )
    state.pending_action = (
        pending_switch.previous_pending_action.model_copy(deep=True)
        if pending_switch.previous_pending_action is not None
        else None
    )

    if state.current_step == "awaiting_mobile_number":
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_MOBILE_NUMBER,
            ResponseType.IDENTIFICATION_REQUIRED,
        )
    if state.current_step == "awaiting_verification":
        return _response(
            event,
            result,
            state,
            ResponseKey.ASK_KEYPAD_TPIN,
            VERIFICATION_REQUIRED_RESPONSE_TYPE,
        )

    if pending_switch.previous_intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL}:
        if state.current_step == "awaiting_confirmation" or state.pending_action is not None:
            resume_lang = _preferred_language(
                result.language,
                event.detected_language,
                state.current_language,
            )
            action_text = _resume_action_text(
                pending_switch.previous_intent,
                resume_lang,
                entities=pending_switch.previous_entities,
            )
            return _response(
                event,
                result,
                state,
                ResponseKey.ASK_CONFIRMATION,
                ResponseType.MISSING_INFORMATION,
                action=action_text,
            )
        decision = RouteDecision(
            target=RouteTarget.CONTINUE_WORKFLOW,
            intent=pending_switch.previous_intent,
            workflow_intent=pending_switch.previous_intent,
            reason="Resume the previous workflow after rejecting a switch.",
        )
        return _continue_workflow(decision, event, result, state)

    if (
        pending_switch.previous_intent == Intent.KB_QUERY
        and state.current_step == "collecting_rate_parameters"
    ):
        key = (
            ResponseKey.ASK_LOAN_TYPE
            if state.entities.get("rate_product") == "loan"
            else ResponseKey.ASK_FD_TENURE
        )
        return _response(
            event,
            result,
            state,
            key,
            ResponseType.MISSING_INFORMATION,
        )

    state.current_step = "awaiting_intent_routing"
    return _response(
        event,
        result,
        state,
        ResponseKey.WORKFLOW_UNAVAILABLE,
        ResponseType.WORKFLOW_UNAVAILABLE,
    )


def _target_route_for_intent(intent: Intent) -> RouteTarget:
    return {
        Intent.GREETING: RouteTarget.GREETING,
        Intent.KB_QUERY: RouteTarget.KB_QUERY,
        Intent.PERSONAL_BANKING_QUERY: RouteTarget.PERSONAL_BANKING_QUERY,
        Intent.BLOCK_CARD: RouteTarget.BLOCK_CARD,
        Intent.CARD_CONTROL: RouteTarget.CARD_CONTROL,
        Intent.OTHER_BANKING_ACTION: RouteTarget.OTHER_BANKING_ACTION,
        Intent.FAREWELL: RouteTarget.FAREWELL,
        Intent.ACKNOWLEDGMENT: RouteTarget.ACKNOWLEDGMENT,
    }.get(intent, RouteTarget.CLARIFICATION)


def _restore_previous_workflow(state: ConversationState) -> None:
    """Restore the old workflow snapshot without activating the proposed target."""
    pending_switch = state.pending_switch
    if pending_switch is None:
        return
    state.pending_switch = None
    state.current_intent = pending_switch.previous_intent.value
    state.current_step = pending_switch.previous_step
    state.entities = dict(pending_switch.previous_entities)
    state.pending_control_request = (
        pending_switch.previous_pending_control_request.model_copy(deep=True)
        if pending_switch.previous_pending_control_request is not None
        else None
    )
    state.pending_action = (
        pending_switch.previous_pending_action.model_copy(deep=True)
        if pending_switch.previous_pending_action is not None
        else None
    )
    if pending_switch.previous_pending_auth_intent is not None:
        state.pending_auth_intent = pending_switch.previous_pending_auth_intent
    if pending_switch.previous_card_suffix_turn_ids:
        state.card_suffix_turn_ids = list(pending_switch.previous_card_suffix_turn_ids)


_TRANSIENT_PROMPT_STEPS = frozenset(
    {
        "awaiting_workflow_switch_confirmation",
        "collecting_rate_parameters",
    }
)


def has_active_subturn_prompt(state: ConversationState) -> bool:
    """True while a KB side-turn still awaits clarification, escalation, or rate params."""
    return (
        state.pending_clarification_product is not None
        or state.pending_escalation
        or state.pending_switch is not None
        or state.current_step == "collecting_rate_parameters"
    )


def restore_saved_workflow(
    state: ConversationState,
    *,
    language: str,
) -> str | None:
    """Restore a suspended workflow after its KB side-turn has fully resolved.

    Never restores over an active prompt, never overwrites a newer explicit workflow,
    and never executes or replays any pending banking action.
    Returns a localized reminder string when restored, else ``None``.
    """
    saved = state.saved_workflow
    if saved is None or has_active_subturn_prompt(state):
        return None
    if state.current_intent not in {None, Intent.KB_QUERY.value}:
        state.saved_workflow = None
        return None

    state.saved_workflow = None
    restored_step = saved.previous_step
    if saved.previous_pending_action is not None:
        restored_step = "awaiting_confirmation"
    elif restored_step in _TRANSIENT_PROMPT_STEPS or not restored_step:
        restored_step = (
            "awaiting_verification"
            if saved.previous_pending_control_request is not None
            else "awaiting_intent_routing"
        )

    state.current_intent = saved.previous_intent.value
    state.current_step = restored_step
    state.entities = dict(saved.previous_entities)
    state.pending_action = (
        saved.previous_pending_action.model_copy(deep=True)
        if saved.previous_pending_action is not None
        else None
    )
    state.pending_control_request = (
        saved.previous_pending_control_request.model_copy(deep=True)
        if saved.previous_pending_control_request is not None
        else None
    )
    state.pending_auth_intent = saved.previous_pending_auth_intent
    state.card_suffix_turn_ids = list(saved.previous_card_suffix_turn_ids)

    from app.response import response_service

    reminder = response_service.get_response(
        ResponseKey.RESUME_PENDING_WORKFLOW_NOTE,
        language,
        pending_request=_workflow_description(
            saved.previous_intent,
            language,
            entities=saved.previous_entities,
        ),
    )
    return reminder.text


_WORKFLOW_DESCRIPTIONS: dict[Intent, dict[str, str]] = {
    Intent.BLOCK_CARD: {
        "en": "block your card",
        "hi": "अपना कार्ड ब्लॉक करने",
        "hinglish": "apna card block karne",
        "ml": "കാർഡ് ബ്ലോക്ക് ചെയ്യാൻ",
    },
    Intent.CARD_CONTROL: {
        "en": "manage your card controls",
        "hi": "अपने कार्ड कंट्रोल बदलने",
        "hinglish": "apne card controls change karne",
        "ml": "കാർഡ് നിയന്ത്രണങ്ങൾ മാറ്റാൻ",
    },
    Intent.PERSONAL_BANKING_QUERY: {
        "en": "check your account details",
        "hi": "अपने खाते की जानकारी देखने",
        "hinglish": "apne account details check karne",
        "ml": "അക്കൗണ്ട് വിവരങ്ങൾ പരിശോധിക്കാൻ",
    },
    Intent.KB_QUERY: {
        "en": "get banking information",
        "hi": "बैंकिंग जानकारी लेने",
        "hinglish": "banking information lene",
        "ml": "ബാങ്കിംഗ് വിവരങ്ങൾ അറിയാൻ",
    },
    Intent.OTHER_BANKING_ACTION: {
        "en": "handle another banking request",
        "hi": "दूसरा बैंकिंग अनुरोध करने",
        "hinglish": "doosra banking request karne",
        "ml": "മറ്റൊരു ബാങ്കിംഗ് അഭ്യർത്ഥന നടത്താൻ",
    },
    Intent.GREETING: {
        "en": "start a conversation",
        "hi": "बातचीत शुरू करने",
        "hinglish": "baat shuru karne",
        "ml": "സംഭാഷണം തുടങ്ങാൻ",
    },
}

_CARD_BLOCK_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "DEBIT": {
        "en": "block your debit card",
        "hi": "अपना डेबिट कार्ड ब्लॉक करने",
        "hinglish": "apna debit card block karne",
        "ml": "ഡെബിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യാൻ",
    },
    "CREDIT": {
        "en": "block your credit card",
        "hi": "अपना क्रेडिट कार्ड ब्लॉक करने",
        "hinglish": "apna credit card block karne",
        "ml": "ക്രെഡിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യാൻ",
    },
    "PREPAID": {
        "en": "block your prepaid card",
        "hi": "अपना प्रीपेड कार्ड ब्लॉक करने",
        "hinglish": "apna prepaid card block karne",
        "ml": "പ്രീപെയ്ഡ് കാർഡ് ബ്ലോക്ക് ചെയ്യാൻ",
    },
}

_CARD_CONTROL_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "DEBIT": {
        "en": "manage your debit card controls",
        "hi": "अपने डेबिट कार्ड कंट्रोल बदलने",
        "hinglish": "apne debit card controls change karne",
        "ml": "ഡെബിറ്റ് കാർഡ് നിയന്ത്രണങ്ങൾ മാറ്റാൻ",
    },
    "CREDIT": {
        "en": "manage your credit card controls",
        "hi": "अपने क्रेडिट कार्ड कंट्रोल बदलने",
        "hinglish": "apne credit card controls change karne",
        "ml": "ക്രെഡിറ്റ് കാർഡ് നിയന്ത്രണങ്ങൾ മാറ്റാൻ",
    },
    "PREPAID": {
        "en": "manage your prepaid card controls",
        "hi": "अपने प्रीपेड कार्ड कंट्रोल बदलने",
        "hinglish": "apne prepaid card controls change karne",
        "ml": "പ്രീപെയ്ഡ് കാർഡ് നിയന്ത്രണങ്ങൾ മാറ്റാൻ",
    },
}

_PERSONAL_QUERY_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "ACCOUNTS_SUMMARY": {
        "en": "check your account summary",
        "hi": "अपने खाते का सारांश देखने",
        "hinglish": "apne account summary check karne",
        "ml": "അക്കൗണ്ട് സംഗ്രഹം പരിശോധിക്കാൻ",
    },
    "CARDS": {
        "en": "check your card details",
        "hi": "अपने कार्ड की जानकारी देखने",
        "hinglish": "apne card details check karne",
        "ml": "കാർഡ് വിവരങ്ങൾ പരിശോധിക്കാൻ",
    },
    "FDS": {
        "en": "check your fixed deposits",
        "hi": "अपनी फिक्स्ड डिपॉजिट जानकारी देखने",
        "hinglish": "apni fixed deposit details check karne",
        "ml": "ഫിക്സഡ് ഡിപ്പോസിറ്റ് വിവരങ്ങൾ പരിശോധിക്കാൻ",
    },
    "LOANS": {
        "en": "check your loan details",
        "hi": "अपने लोन की जानकारी देखने",
        "hinglish": "apne loan details check karne",
        "ml": "ലോൺ വിവരങ്ങൾ പരിശോധിക്കാൻ",
    },
    "TRANSACTIONS": {
        "en": "check your recent transactions",
        "hi": "अपने हाल के लेन-देन देखने",
        "hinglish": "apne recent transactions check karne",
        "ml": "സമീപകാല ഇടപാടുകൾ പരിശോധിക്കാൻ",
    },
}

_RESUME_ACTION_DESCRIPTIONS: dict[Intent, dict[str, str]] = {
    Intent.BLOCK_CARD: {
        "en": "blocking this card",
        "hi": "यह कार्ड ब्लॉक करना",
        "hinglish": "yeh card block karna",
        "ml": "ഈ കാർഡ് ബ്ലോക്ക് ചെയ്യുന്നത്",
    },
    Intent.CARD_CONTROL: {
        "en": "updating your card controls",
        "hi": "आपके कार्ड कंट्रोल बदलना",
        "hinglish": "aapke card controls update karna",
        "ml": "കാർഡ് നിയന്ത്രണങ്ങൾ മാറ്റുന്നത്",
    },
}

_CARD_BLOCK_RESUME_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "DEBIT": {
        "en": "blocking your debit card",
        "hi": "आपका डेबिट कार्ड ब्लॉक करना",
        "hinglish": "aapka debit card block karna",
        "ml": "ഡെബിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യുന്നത്",
    },
    "CREDIT": {
        "en": "blocking your credit card",
        "hi": "आपका क्रेडिट कार्ड ब्लॉक करना",
        "hinglish": "aapka credit card block karna",
        "ml": "ക്രെഡിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യുന്നത്",
    },
    "PREPAID": {
        "en": "blocking your prepaid card",
        "hi": "आपका प्रीपेड कार्ड ब्लॉक करना",
        "hinglish": "aapka prepaid card block karna",
        "ml": "പ്രീപെയ്ഡ് കാർഡ് ബ്ലോക്ക് ചെയ്യുന്നത്",
    },
}

_DEFAULT_WORKFLOW_DESCRIPTION: dict[str, str] = {
    "en": "your current request",
    "hi": "अपना मौजूदा अनुरोध",
    "hinglish": "apna current request",
    "ml": "താങ്കളുടെ നിലവിലെ അഭ്യർത്ഥന",
}


def _entity_key(entities: Mapping[str, Any] | None, name: str) -> str | None:
    if not entities:
        return None
    raw = entities.get(name)
    if raw is None:
        return None
    value = raw.value if hasattr(raw, "value") else raw
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    return None if not normalized or normalized == "UNKNOWN" else normalized


def _workflow_description(
    intent: Intent | None,
    language: str = "en",
    entities: Mapping[str, Any] | None = None,
) -> str:
    lang = language if language in {"en", "hi", "hinglish", "ml"} else "en"
    if intent is None:
        return _DEFAULT_WORKFLOW_DESCRIPTION[lang]
    if intent is Intent.BLOCK_CARD:
        card_type = _entity_key(entities, "card_type")
        if card_type in _CARD_BLOCK_DESCRIPTIONS:
            return _CARD_BLOCK_DESCRIPTIONS[card_type].get(lang, _CARD_BLOCK_DESCRIPTIONS[card_type]["en"])
    elif intent is Intent.CARD_CONTROL:
        card_type = _entity_key(entities, "card_type")
        if card_type in _CARD_CONTROL_DESCRIPTIONS:
            return _CARD_CONTROL_DESCRIPTIONS[card_type].get(
                lang, _CARD_CONTROL_DESCRIPTIONS[card_type]["en"]
            )
    elif intent is Intent.PERSONAL_BANKING_QUERY:
        pq_type = _entity_key(entities, "personal_query_type")
        if pq_type in _PERSONAL_QUERY_DESCRIPTIONS:
            return _PERSONAL_QUERY_DESCRIPTIONS[pq_type].get(
                lang, _PERSONAL_QUERY_DESCRIPTIONS[pq_type]["en"]
            )
    return _WORKFLOW_DESCRIPTIONS.get(intent, _DEFAULT_WORKFLOW_DESCRIPTION).get(
        lang, _DEFAULT_WORKFLOW_DESCRIPTION["en"]
    )


def _resume_action_text(
    intent: Intent,
    language: str = "en",
    entities: Mapping[str, Any] | None = None,
) -> str:
    lang = language if language in {"en", "hi", "hinglish", "ml"} else "en"
    if intent is Intent.BLOCK_CARD:
        card_type = _entity_key(entities, "card_type")
        if card_type in _CARD_BLOCK_RESUME_DESCRIPTIONS:
            return _CARD_BLOCK_RESUME_DESCRIPTIONS[card_type].get(
                lang, _CARD_BLOCK_RESUME_DESCRIPTIONS[card_type]["en"]
            )
    entry = _RESUME_ACTION_DESCRIPTIONS.get(intent)
    if entry is None:
        return _workflow_description(intent, lang, entities=entities)
    return entry.get(lang, entry["en"])


def _complete_workflow(state: ConversationState) -> None:
    """Clear completed workflow step while preserving history and pending auth requests."""
    state.current_intent = None
    state.current_step = "completed"
    state.entities = {}
    if state.pending_control_request is None:
        state.pending_auth_intent = None
    state.pending_action = None
    state.pending_switch = None
    state.card_suffix_turn_ids = []




