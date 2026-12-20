"""Deterministic multilingual human-escalation detection and state helpers.

This module stays strictly within Section B. It never infers authentication,
never mutates Section C state directly, and never stores raw transcripts or
sensitive credentials in escalation metadata.
"""

from __future__ import annotations

import re
from typing import Any

from app.nlu.schemas import Intent
from app.settings import settings
from app.state.conversation_state import ConversationState, _ALLOWED_HANDOFF_REASONS

ALLOWED_HANDOFF_REASONS: frozenset[str] = _ALLOWED_HANDOFF_REASONS

_WS_CLEAN_RE = re.compile(r"[\s,.;:!?।॥\"()\-–—]+")

# Explicit negations rejecting a transfer to a human (must NOT trigger transfer).
_NEGATED_TRANSFER_RE = re.compile(
    r"(?:"
    r"\b(?:don'?t|do\s+not|no\s+need\s+(?:to|for)|not\s+now|never|stop)\s+(?:want\s+to\s+)?"
    r"(?:transfer|connect|escalate|hand\s*(?:me\s+)?over|forward)\b"
    r"|\b(?:don'?t|do\s+not)\s+(?:need|want)\s+(?:a\s+|an\s+|any\s+)?(?:human|agent|executive|representative|customer\s+(?:care|support|executive))\b"
    r"|\b(?:no|not)\s+(?:a\s+)?(?:human|agent|executive|representative|customer\s+(?:care|support|executive))\b"
    r"|\b(?:agent|human|customer\s+care|executive)\s+(?:nahi|mat|naa?)\s+(?:chahiye|connect|karo)\b"
    r"|(?:एजेंट|इंसान|कस्टमर\s+केयर|प्रतिनिधि)\s+(?:से\s+)?(?:नहीं|मत|बात\s+नहीं)"
    r"|(?:ഏജന്റ്|കസ്റ്റമർ\s*കെയർ|മനുഷ്യൻ|പ്രതിനിധി)\S*\s+(?:വേണ്ട|ബന്ധിപ്പിക്കേണ്ട|സംസാരിക്കേണ്ട)"
    r")",
    flags=re.IGNORECASE,
)

# Direct rejections of talking to an AI/bot always mean the caller wants a human.
_REJECT_BOT_RE = re.compile(
    r"(?:"
    r"\b(?:don'?t|do\s+not|no\s+longer)\s+want\s+to\s+(?:talk|speak|chat)\s+(?:to|with)\s+(?:an?\s+)?(?:ai|bot|robot|machine|assistant|computer)\b"
    r"|\b(?:stop|no\s+more)\s+(?:talking\s+to\s+)?(?:an?\s+)?(?:ai|bot|robot|machine)\b"
    r"|\b(?:ai|bot|robot|machine)\s+se\s+(?:nahi|naa?)\s+(?:baat|bolna)"
    r"|(?:एआई|बॉट|रोबोट|मशीन)\s+से\s+(?:बात\s+)?नहीं\s*(?:करनी|करना)"
    r"|(?:എഐ|ബോട്ട്|ബോട്ടുമായി|റോബോട്ട്|മെഷീൻ)\S*\s*(?:സംസാരിക്കേണ്ട|വേണ്ട)"
    r")",
    flags=re.IGNORECASE,
)

# Multilingual explicit human-support targets (never matches bare "transfer" for money).
_EN_HUMAN_TARGET = (
    r"(?:a\s+|an\s+|the\s+|some\s+|any\s+|real\s+|live\s+|human\s+|customer\s+)?"
    r"(?:human(?:\s+(?:agent|executive|representative|person|support|being))?"
    r"|customer\s*(?:care|support|service|executive|representative|agent)"
    r"|support\s*(?:agent|executive|representative|team|person|specialist|staff)"
    r"|call\s*center|call\s*centre|live\s+agent|real\s+person|real\s+agent"
    r"|executive|representative|agent|human|specialist|advisor|manager|officer|someone(?:\s+real)?)"
)
_EN_TALK_OR_CONNECT_RE = re.compile(
    rf"(?:"
    rf"\b(?:talk|speak|chat)\s+(?:to|with)\s+{_EN_HUMAN_TARGET}\b"
    rf"|\b(?:connect|transfer|route|forward|escalate|patch|put)\s+(?:me|my\s+call|this\s+call|us)?\s*(?:through\s+)?(?:to|with)\s+{_EN_HUMAN_TARGET}\b"
    rf"|\b(?:want|need|would\s+like|prefer|get|give)\s+(?:me\s+)?(?:to\s+(?:talk|speak|connect)\s+(?:to|with)\s+)?{_EN_HUMAN_TARGET}\b"
    rf"|\b(?:let\s+me|can\s+i|could\s+i|may\s+i)\s+(?:talk|speak)\s+(?:to|with)\s+{_EN_HUMAN_TARGET}\b"
    rf"|\b(?:hand\s*(?:me\s+)?over|hand\s*off)\s+to\s+{_EN_HUMAN_TARGET}\b"
    rf"|\b(?:customer\s+(?:care|support|executive)|human\s+(?:agent|support|executive|representative)|real\s+person|live\s+agent)\s+(?:please|now)\b"
    rf"|^\s*(?:human|agent|representative|executive|customer\s+(?:care|support|executive)|real\s+person|live\s+agent)\s*$"
    rf")",
    flags=re.IGNORECASE,
)

# Hinglish (Romanized Hindi/English code-mix).
_HINGLISH_HUMAN_TARGET = (
    r"(?:kisi\s+|ek\s+|real\s+|live\s+|human\s+|customer\s+)?"
    r"(?:customer\s*(?:care|support|service|executive|representative|agent)"
    r"|support\s*(?:agent|executive|representative|team|person|specialist)"
    r"|human(?:\s+(?:agent|executive|person))?"
    r"|agent|executive|representative|specialist|advisor|manager|officer|insaan|insan|aadmi|bande|banda|koi\s+real\s+person|real\s+person)"
)
_HINGLISH_HUMAN_REQUEST_RE = re.compile(
    rf"(?:"
    rf"\b{_HINGLISH_HUMAN_TARGET}\s+se\s+(?:baat|connect|jodo|jod|mila|milao|transfer|karwa|karao|karni|karna)"
    rf"|\b(?:call|mujhe|mujhko|mera\s+call|meri\s+call)\s+(?:ko\s+)?{_HINGLISH_HUMAN_TARGET}\s+(?:se|ko|pe|par)\s*(?:connect|transfer|jodo|jod|baat|mila|milao)"
    rf"|\b(?:connect|transfer)\s+(?:karo|kijiye|kardo|kar\s+do|kar\s+dijiye)\s+(?:mujhe\s+)?(?:to\s+)?{_HINGLISH_HUMAN_TARGET}"
    rf"|\b(?:mujhe|mujhko|mere\s+ko)\s+{_HINGLISH_HUMAN_TARGET}\s+(?:chahiye|se\s+baat)"
    rf"|\b{_HINGLISH_HUMAN_TARGET}\s+ko\s+(?:connect|transfer|de\s+do|line\s+par\s+lao|call\s+lagao)"
    rf")",
    flags=re.IGNORECASE,
)

# Hindi (Devanagari). Use non-word boundaries so Indic matras match reliably.
_HI_HUMAN_TARGET = (
    r"(?:किसी\s+|एक\s+|असली\s+|मानव\s+|ग्राहक\s+|कस्टमर\s+)?"
    r"(?:कस्टमर\s*(?:केयर|सपोर्ट|एग्जीक्यूटिव|एग्ज़िक्यूटिव|प्रतिनिधि|एजेंट|अधिकारी)"
    r"|ग्राहक\s*(?:सहायता(?:\s*प्रतिनिधि)?|सेवा(?:\s*प्रतिनिधि)?|संबंध\s*प्रतिनिधि|प्रतिनिधि|अधिकारी)"
    r"|सपोर्ट\s*(?:एजेंट|टीम|प्रतिनिधि|एग्जीक्यूटिव)"
    r"|एजेंट|एग्जीक्यूटिव|एग्ज़िक्यूटिव|प्रतिनिधि|इंसान|मानव|व्यक्ति|विशेषज्ञ|अधिकारी|मैनेजर)"
)
_HI_HUMAN_REQUEST_RE = re.compile(
    rf"(?:"
    rf"{_HI_HUMAN_TARGET}\s*(?:से|को|के\s*पास)\s*(?:बात|कनेक्ट|जोड़|ट्रांसफर|मिला|करवा|करना|करनी|कीजिए|करो|कराओ|कराइए)"
    rf"|(?:मुझे|मेरी\s*कॉल|मेरा\s*कॉल|कॉल)\s*(?:को\s*)?{_HI_HUMAN_TARGET}\s*(?:से|को|के\s*पास)?\s*(?:बात|कनेक्ट|जोड़|ट्रांसफर|चाहिए)"
    rf"|(?:कनेक्ट|ट्रांसफर|जोड़)\s*(?:करो|कीजिए|कर\s*दो|कर\s*दीजिए)\s*{_HI_HUMAN_TARGET}"
    rf"|{_HI_HUMAN_TARGET}\s*चाहिए"
    rf")"
)

# Malayalam script.
_ML_HUMAN_TARGET = (
    r"(?:ഒരു\s+|ഏതെങ്കിലും\s+|യഥാർത്ഥ\s+|മനുഷ്യ\s+|കസ്റ്റമർ\s+)?"
    r"(?:കസ്റ്റമർ\s*(?:കെയർ|കെയറുമായി|കെയറിലേക്ക്|സപ്പോർട്ട്|സപ്പോർട്ടുമായി|എക്സിക്യൂട്ടീവ്|എക്സിക്യൂട്ടീവുമായി|എക്സിക്യൂട്ടീവിലേക്ക്|പ്രതിനിധി|പ്രതിനിധിയുമായി|ഏജന്റ്|ഏജന്റുമായി)"
    r"|സപ്പോർട്ട്\s*(?:ഏജന്റ്|ഏജന്റുമായി|ടീം|ടീമുമായി|പ്രതിനിധി|പ്രതിനിധിയുമായി|എക്സിക്യൂട്ടീവ്|എക്സിക്യൂട്ടീവുമായി)"
    r"|ഏജന്റ്|ഏജന്റുമായി|ഏജന്റിലേക്ക്|ഏജന്റിനോട്"
    r"|എക്സിക്യൂട്ടീവ്|എക്സിക്യൂട്ടീവുമായി|എക്സിക്യൂട്ടീവിലേക്ക്|എക്സിക്യൂട്ടീവിനോട്"
    r"|പ്രതിനിധി|പ്രതിനിധിയുമായി|പ്രതിനിധിയിലേക്ക്|പ്രതിനിധിയോട്"
    r"|മനുഷ്യൻ|മനുഷ്യനുമായി|വ്യക്തിയുമായി|ആളുമായി|ആരെങ്കിലുമായി|ഓഫീസറുമായി|മാനേജറുമായി|സ്പെഷ്യലിസ്റ്റുമായി)"
)
_ML_HUMAN_REQUEST_RE = re.compile(
    rf"(?:"
    rf"{_ML_HUMAN_TARGET}\S*\s*(?:സംസാരിക്ക|കണക്ട്|കണക്റ്റ്|ബന്ധിപ്പിക്ക|ട്രാൻസ്ഫർ|മാറ്റ|കൈമാറ|വേണം|ആവശ്യമുണ്ട്)"
    rf"|(?:എനിക്ക്|എന്റെ\s*കോൾ|കോൾ)\s*\S*\s*{_ML_HUMAN_TARGET}"
    rf")"
)

# Distinguish unambiguous live-transfer commands from polite info-seeking questions
# such as "Can I speak with a specialist about home loans?".
_DIRECT_TRANSFER_VERB_RE = re.compile(
    r"(?:"
    r"\b(?:connect|transfer|route|forward|escalate|patch|put\s+(?:me|my\s+call|this\s+call|us)\s+through|hand\s*(?:me\s+)?over|hand\s*off)\b"
    r"|\b(?:connect|transfer|jodo|jod|mila|milao)\s+(?:karo|kijiye|kardo|kar\s+do|kar\s+dijiye)\b"
    r"|(?:कनेक्ट|ट्रांसफर|जोड़)\s*(?:करो|कीजिए|कर\s*दो|कर\s*दीजिए|करवा|करना)"
    r"|(?:കണക്ട്|കണക്റ്റ്|ബന്ധിപ്പിക്ക|ട്രാൻസ്ഫർ|മാറ്റ|കൈമാറ)"
    r")",
    flags=re.IGNORECASE,
)
_EXPLICIT_HUMAN_ONLY_RE = re.compile(
    r"(?:"
    r"\b(?:human|real\s+person|real\s+agent|live\s+agent|customer\s+(?:care|support|service|executive|representative|agent)|insaan|insan)\b"
    r"|(?:कस्टमर\s*(?:केयर|सपोर्ट|एग्जीक्यूटिव|एग्ज़िक्यूटिव|प्रतिनिधि|एजेंट)|ग्राहक\s*(?:सहायता|सेवा|प्रतिनिधि)|इंसान|मानव|असली\s+व्यक्ति)"
    r"|(?:കസ്റ്റമർ\s*(?:കെയർ|സപ്പോർട്ട്|എക്സിക്യൂട്ടീവ്|പ്രതിനിധി|ഏജന്റ്)|മനുഷ്യൻ|മനുഷ്യനുമായി)"
    r")",
    flags=re.IGNORECASE,
)
_INFO_TOPIC_QUALIFIED_RE = re.compile(
    r"(?:"
    r"\b(?:about|regarding|for|on|concerning)\s+(?:[a-z]+\s+){0,2}(?:a\s+|an\s+|the\s+|my\s+|our\s+)?"
    r"(?:(?:home|personal|gold|car|auto|vehicle|education|educational|business|net|mobile|internet|savings?|current|salary|fixed|recurring|credit|debit)\s+)?"
    r"(?:loans?|cards?|accounts?|deposits?|fds?|rds?|rates?|fees?|charges?|eligibility|benefits?|features?|products?|schemes?|plans?|mortgage|insurance|investments?|mutual\s+funds?|banking|login|statements?|policies?|policy)\b"
    r"|\b(?:ke\s+baare\s+mein|ke\s+bare\s+me|ke\s+liye|related\s+to)\b"
    r"|(?:के\s+बारे\s+में|के\s+विषय\s+में|से\s+संबंधित)"
    r"|(?:കുറിച്ച്|സംബന്ധിച്ച്|പറ്റി)"
    r")",
    flags=re.IGNORECASE,
)

# High-priority handoff reason detectors matching Section C TRANSFER_REASONS.
_UNAUTHORISED_TXN_RE = re.compile(
    r"(?:"
    r"\b(?:unauthori[sz]ed|not\s+made\s+by\s+me|didn'?t\s+make|did\s+not\s+make|unknown)\s+(?:transaction|payment|debit|charge|withdrawal)\b"
    r"|\b(?:transaction|debit|payment)\s+(?:maine|humne)\s+nahi\s+kiya\b"
    r"|बिना\s*(?:मेरी\s*)?अनुमति\s*(?:के\s*)?(?:लेन-?देन|पैसे|ट्रांजैक्शन|कट)"
    r"|അനധികൃത\s*(?:ഇടപാട്|പണമിടപാട്|പണം)"
    r")",
    flags=re.IGNORECASE,
)
_FRAUD_RE = re.compile(
    r"(?:\b(?:fraud|fraudulent|scam|scammed|phishing|hacked|account\s+compromised|card\s+compromised)\b"
    r"|फ्रॉड|धोखाधड़ी|धोखाधडी|स्कैम|हैक्ड|हैक"
    r"|തട്ടിപ്പ്|ഫ്രോഡ്|ഹാക്കിംഗ്|ഹാക്കായ|ഹാക്കായി)",
    flags=re.IGNORECASE,
)
_DISPUTE_RE = re.compile(
    r"(?:\b(?:dispute|chargeback|wrong\s+debit|double\s+debit|debited\s+twice|failed\s+transaction\s+debited|galat\s+debit|do\s+baar\s+kat)\b"
    r"|डिस्प्यूट|चार्जबैक|गलत\s*(?:कट|डेबिट)|दो\s*बार\s*कट"
    r"|വിവാദം|തെറ്റായി\s*(?:കുറച്ചു|പിടിച്ചു)|രണ്ട്\s*തവണ\s*കുറച്ചു)",
    flags=re.IGNORECASE,
)
_COMPLAINT_RE = re.compile(
    r"(?:\b(?:complaint|complain|grievance|escalate\s+this|shikayat|formal\s+complaint)\b"
    r"|शिकायत|दर्ज\s*करानी"
    r"|പരാതി|പരാതിപ്പെട)",
    flags=re.IGNORECASE,
)

# Clear customer frustration / dissatisfaction signals across all 4 languages.
_FRUSTRATION_RE = re.compile(
    r"(?:"
    r"\b(?:already\s+(?:explained|told|said)|told\s+you\s+(?:twice|already|before)|said\s+(?:that|this)\s+(?:twice|already|before)"
    r"|wasting\s+my\s+time|waste\s+of\s+time|stop\s+wasting|you(?:'re|\s+are)\s+not\s+(?:understanding|helping|listening)"
    r"|not\s+helpful|useless|hopeless|this\s+is\s+(?:wrong|incorrect|ridiculous|frustrating)"
    r"|that(?:'s|\s+is)\s+(?:wrong|not\s+right|incorrect)|i(?:'m|\s+am)\s+frustrated|fed\s+up|annoyed|angry"
    r"|why\s+(?:aren'?t|are\s+you\s+not)\s+you?\s*understanding|going\s+in\s+circles|not\s+getting\s+anywhere)\b"
    r"|\b(?:bar\s*bar|baar\s*baar)\s+(?:bata|bol|explain)\b"
    r"|\b(?:pehle\s+(?:hi\s+)?bata\s+(?:chuka|chuki|diya)|time\s+waste|samajh\s+nahi\s+(?:rahe|aa\s+raha)|galat\s+jawab|bahut\s+pareshan|bekar\s+hai)\b"
    r"|(?:पहले\s*(?:ही\s*)?बता\s*(?:चुका|चुकी|दिया)|बार-?\s*बार\s*बता|समय\s*बर्बाद|समझ\s*नहीं\s*रहे|गलत\s*जवाब|बहुत\s*परेशान|बेकार\s*है)"
    r"|(?:പറഞ്ഞു\s*കഴിഞ്ഞതാണ്|വീണ്ടും\s*വീണ്ടും\s*പറയ|സമയം\s*കളയ|മനസ്സിലാകുന്നില്ലേ|തെറ്റായ\s*ഉത്തരം|പ്രയോജനമില്ല|നിരാശയാണ്|ദേഷ്യം)"
    r")",
    flags=re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return _WS_CLEAN_RE.sub(" ", text.replace("\u2019", "'").strip())


def detect_explicit_human_request(transcript: str) -> bool:
    """Return True when the caller explicitly asks to speak with a human executive.

    Deterministic and LLM-independent across English, Hindi, Hinglish, and Malayalam.
    Leaves polite topic-qualified info-seeking specialist/advisor questions across all
    four languages to NLU instead of triggering an immediate live transfer.
    """
    cleaned = _normalize_text(transcript)
    if not cleaned:
        return False
    if _REJECT_BOT_RE.search(cleaned):
        return True
    if _NEGATED_TRANSFER_RE.search(cleaned):
        return False
    matched_any = bool(
        _EN_TALK_OR_CONNECT_RE.search(cleaned)
        or _HINGLISH_HUMAN_REQUEST_RE.search(cleaned)
        or _HI_HUMAN_REQUEST_RE.search(cleaned)
        or _ML_HUMAN_REQUEST_RE.search(cleaned)
    )
    if not matched_any:
        return False
    if (
        _INFO_TOPIC_QUALIFIED_RE.search(cleaned)
        and not _DIRECT_TRANSFER_VERB_RE.search(cleaned)
        and not _EXPLICIT_HUMAN_ONLY_RE.search(cleaned)
        and detect_handoff_reason_from_text(cleaned) is None
    ):
        return False
    return True


def detect_handoff_reason_from_text(transcript: str) -> str | None:
    """Extract a high-priority Section C transfer reason from explicit caller text."""
    cleaned = _normalize_text(transcript)
    if not cleaned:
        return None
    if _UNAUTHORISED_TXN_RE.search(cleaned):
        return "unauthorised_transaction"
    if _FRAUD_RE.search(cleaned):
        return "fraud"
    if _DISPUTE_RE.search(cleaned):
        return "dispute"
    if _COMPLAINT_RE.search(cleaned):
        return "complaint"
    return None


def detect_frustration_signal(transcript: str) -> bool:
    """Return True when the caller clearly expresses frustration or dissatisfaction."""
    cleaned = _normalize_text(transcript)
    if not cleaned:
        return False
    return bool(_FRUSTRATION_RE.search(cleaned))


def derive_handoff_reason(
    state: ConversationState,
    *,
    transcript: str | None = None,
    explicit_reason: str | None = None,
) -> str:
    """Choose a valid Section C handoff reason from allowed values only."""
    card_reason = state.entities.get("card_reason")
    if isinstance(card_reason, str) and card_reason.upper() in {"LOST", "STOLEN"}:
        return "lost_or_stolen"

    if transcript:
        text_reason = detect_handoff_reason_from_text(transcript)
        if text_reason in {"fraud", "unauthorised_transaction", "dispute"}:
            return text_reason

    if explicit_reason and explicit_reason in ALLOWED_HANDOFF_REASONS:
        return explicit_reason

    if state.escalation_reason and state.escalation_reason in ALLOWED_HANDOFF_REASONS:
        return state.escalation_reason

    if transcript:
        text_reason = detect_handoff_reason_from_text(transcript)
        if text_reason == "complaint":
            return text_reason

    context_intent = state.current_intent or state.pending_auth_intent
    if context_intent in {Intent.BLOCK_CARD.value, Intent.CARD_CONTROL.value}:
        return "card_issue"
    if (
        state.entities.get("rate_product") == "loan"
        or state.entities.get("personal_query_type") == "LOANS"
    ):
        return "loan"
    if context_intent == Intent.PERSONAL_BANKING_QUERY.value:
        return "account_issue"
    if context_intent == Intent.OTHER_BANKING_ACTION.value:
        return "unsupported_request"
    return "customer_request"


def can_offer_proactive_escalation(
    state: ConversationState,
    *,
    force: bool = False,
) -> bool:
    """Return True when a proactive escalation offer is safe and not suppressed."""
    if state.handoff_completed:
        return False
    if state.pending_action is not None and not state.action_confirmation_uncertain:
        return False
    if state.pending_switch is not None:
        return False
    if state.pending_escalation:
        return False
    if force:
        return True
    return state.escalation_declined_cooldown == 0


def offer_escalation(state: ConversationState, *, reason: str) -> None:
    """Mark an active escalation consent prompt without destroying existing workflows."""
    if state.pending_action is not None and not state.action_confirmation_uncertain:
        return
    safe_reason = reason if reason in ALLOWED_HANDOFF_REASONS else "customer_request"
    state.pending_escalation = True
    state.escalation_reason = safe_reason


def clear_pending_escalation(
    state: ConversationState,
    *,
    declined: bool = False,
) -> None:
    """Clear pending escalation consent and optionally apply an offer cooldown."""
    state.pending_escalation = False
    state.escalation_reason = None
    if declined:
        state.escalation_declined_cooldown = settings.escalation_offer_cooldown_turns


def tick_escalation_cooldown(state: ConversationState) -> None:
    """Decrement the decline cooldown by one turn."""
    if state.escalation_declined_cooldown > 0:
        state.escalation_declined_cooldown -= 1


def reset_failure_counters(state: ConversationState) -> None:
    """Reset progressive failure counters after meaningful successful progress."""
    state.understanding_failures = 0
    state.nlu_failures = 0
    state.kb_failures = 0
    state.backend_failures = 0
    state.failed_turns = 0


def build_sanitized_local_handoff_context(
    state: ConversationState,
    *,
    reason: str,
    intent: str,
    language: str,
) -> dict[str, Any]:
    """Build a strictly non-sensitive Section B-local handoff context summary.

    This summary contains only enum values, booleans, and counters. It is never
    sent as free text to Section C and never holds transcripts, credentials,
    DTMF digits, mobile numbers, CIF IDs, or full card/account numbers.
    """
    safe_reason = reason if reason in ALLOWED_HANDOFF_REASONS else "customer_request"
    return {
        "reason": safe_reason,
        "intent": intent,
        "language": language,
        "auth_status": state.auth_status,
        "identified": state.identified,
        "verification_locked": state.verification_locked,
        "current_step": state.current_step,
        "understanding_failures": state.understanding_failures,
        "nlu_failures": state.nlu_failures,
        "kb_failures": state.kb_failures,
        "backend_failures": state.backend_failures,
        "has_pending_action": state.pending_action is not None,
    }


# Map internal reasons to human-readable descriptions for the call summary
_REASON_DESCRIPTIONS = {
    "customer_request": "Customer requested to speak with a human agent",
    "not_understood": "Agent could not understand customer's request",
    "fraud": "Customer reported potential fraud",
    "unauthorised_transaction": "Customer reported an unauthorized transaction",
    "dispute": "Customer has a transaction dispute",
    "complaint": "Customer wishes to file a complaint",
    "lost_or_stolen": "Customer reported lost or stolen card",
    "card_issue": "Customer has a card-related issue",
    "account_issue": "Customer has an account-related issue",
    "loan": "Customer has a loan-related inquiry",
    "unsupported_request": "Customer request is not supported by the voice agent",
}

_INTENT_DESCRIPTIONS = {
    "GREETING": "Greeted",
    "KB_QUERY": "Asked banking information",
    "PERSONAL_BANKING_QUERY": "Requested personal account details",
    "BLOCK_CARD": "Requested to block a card",
    "CARD_CONTROL": "Requested card control changes",
    "OTHER_BANKING_ACTION": "Requested other banking action",
    "HUMAN_TRANSFER": "Requested human support",
}


def build_call_summary(
    state: ConversationState,
    *,
    reason: str,
    language: str,
) -> str:
    """Build a human-readable call summary for handoff to human agents.

    This summary helps the human agent understand the context of the call
    before they take over. It includes what the customer asked about,
    verification status, and why the call is being transferred.
    """
    lines: list[str] = []

    # Header
    lines.append("=== CALL SUMMARY FOR AGENT ===")
    lines.append("")

    # Customer verification status
    if state.identified:
        masked = state.masked_mobile or "verified"
        lines.append(f"Customer Status: Identified (Mobile: {masked})")
        if state.auth_status == "verified":
            lines.append("T-PIN Verification: Completed")
        elif state.verification_locked:
            lines.append("T-PIN Verification: Locked (too many attempts)")
        else:
            lines.append("T-PIN Verification: Not completed")
    else:
        lines.append("Customer Status: Not identified")

    lines.append("")

    # Transfer reason
    reason_desc = _REASON_DESCRIPTIONS.get(reason, f"Transfer requested ({reason})")
    lines.append(f"Transfer Reason: {reason_desc}")
    lines.append("")

    # Conversation summary from history
    if state.conversation_history:
        lines.append("Conversation Summary:")
        # Get last few meaningful exchanges (up to 5)
        recent = state.conversation_history[-5:]
        for i, exchange in enumerate(recent, 1):
            customer_text = exchange.get("customer_transcript", "")
            # Truncate long messages
            if len(customer_text) > 100:
                customer_text = customer_text[:97] + "..."
            if customer_text:
                lines.append(f"  {i}. Customer: {customer_text}")
    else:
        lines.append("Conversation Summary: No prior exchanges")

    lines.append("")

    # Current context
    if state.current_intent:
        intent_desc = _INTENT_DESCRIPTIONS.get(
            state.current_intent, state.current_intent
        )
        lines.append(f"Last Intent: {intent_desc}")

    # Pending actions
    if state.pending_action is not None:
        lines.append(f"Pending Action: Yes (confirmation was in progress)")

    # Failure indicators
    failures = []
    if state.understanding_failures > 0:
        failures.append(f"understanding issues ({state.understanding_failures})")
    if state.backend_failures > 0:
        failures.append(f"backend errors ({state.backend_failures})")
    if state.kb_failures > 0:
        failures.append(f"KB lookup failures ({state.kb_failures})")
    if failures:
        lines.append(f"Issues During Call: {', '.join(failures)}")

    lines.append("")
    lines.append(f"Language: {language.upper()}")
    lines.append("================================")

    return "\n".join(lines)
