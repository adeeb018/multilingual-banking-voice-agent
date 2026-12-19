"""General-purpose deterministic conversation context and follow-up resolution.

Stays strictly inside Section B. Extracts product options and evidence-backed
descriptors dynamically from actual retrieved KB passages and assistant answers.
Never invents products or classifications, never silently picks a product when
multiple options are active, and sanitizes all rewritten queries.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from app.sanitization import (
    contains_credential_keyword,
    contains_explicit_credential,
    redact_mobile_numbers,
    sanitize_text,
)

if TYPE_CHECKING:
    from app.nlu.schemas import SemanticContextHints
    from app.response.kb_responder import GroundedOptionMetadata
    from app.state.conversation_state import ConversationState, MentionedOption

_MAX_QUERY_LENGTH = 500
_MAX_MENTIONED_OPTIONS = 6
_MAX_COMPARISON_SET = 5
_SAFE_CONTEXT_KEYS = frozenset(
    {
        "rate_product",
        "loan_type",
        "senior_citizen",
        "tenure_months",
        "tenure_days",
        "account_type",
        "card_type",
        "last_attribute",
    }
)
_RATE_KEYS = frozenset({"rate_product", "loan_type", "senior_citizen", "tenure_months", "tenure_days"})


class ResolutionStatus(StrEnum):
    """Explicit outcome categories for contextual follow-up resolution."""

    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    AMBIGUOUS = "ambiguous"
    MISSING_EVIDENCE = "missing_evidence"


@dataclass(frozen=True)
class FollowupResolution:
    """Outcome of context-aware follow-up query analysis."""

    resolved_query: str
    status: ResolutionStatus = ResolutionStatus.RESOLVED
    was_rewritten: bool = False
    ambiguous: bool = False
    ambiguity_reason: str | None = None
    suggested_product_correction: str | None = None
    incomplete_fragment: bool = False
    is_comparison: bool = False
    requested_descriptor: str | None = None
    available_options: tuple[str, ...] = ()
    comparison_options: tuple[str, ...] = ()
    inferred_topic: str | None = None
    inferred_product: str | None = None
    confidence: float = 1.0
    english_retrieval_query: str | None = None


# Canonical product patterns for topic classification, multilingual recognition,
# and matching exact phrases. Dynamic extraction below also discovers any unseen
# product names appearing in KB passages or spoken answers.
_PRODUCT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("credit_card", "Zenith Plus credit card", re.compile(r"\bzenith\s*(?:\+|plus)\b", re.I)),
    ("credit_card", "Zenith credit card", re.compile(r"\bzenith\b", re.I)),
    ("credit_card", "Altura Plus credit card", re.compile(r"\baltura\s*(?:\+|plus)\b", re.I)),
    ("credit_card", "Altura credit card", re.compile(r"\baltura\b", re.I)),
    ("credit_card", "Vetta credit card", re.compile(r"\bvetta\b", re.I)),
    ("credit_card", "LIT credit card", re.compile(r"\blit\s+(?:credit\s+)?card\b", re.I)),
    ("credit_card", "Nomad credit card", re.compile(r"\bnomad\s+(?:credit\s+)?card\b", re.I)),
    ("credit_card", "Xcite credit card", re.compile(r"\bxcite\b", re.I)),
    ("savings", "AU Swadesh Savings Account", re.compile(r"\bswadesh\b|स्वदेश|സ്വദേശ്", re.I)),
    ("savings", "AU Royale Savings Account", re.compile(r"\broyale?\b|रॉयल|റോയൽ", re.I)),
    ("savings", "AU Aarambh Savings Account", re.compile(r"\baarambh\b|आरंभ|ആരംഭം", re.I)),
    ("savings", "AU Value Savings Account", re.compile(r"\bvalue\s+savings\b|वैल्यू\s+सेविंग्स", re.I)),
    ("savings", "AU Women Savings Account", re.compile(r"\bwomen(?:'s)?\s+savings\b", re.I)),
    ("savings", "AU Kids Savings Account", re.compile(r"\bkids\s+savings\b", re.I)),
    ("savings", "AU Digital Savings Account", re.compile(r"\bdigital\s+savings\b", re.I)),
    ("savings", "AU Regular Savings Account", re.compile(r"\bregular\s+savings\b", re.I)),
    ("savings", "AU BSBDA Savings Account", re.compile(r"\bbsbda\b", re.I)),
    ("savings", "AU Platinum Savings Account", re.compile(r"\bplatinum\s+savings\b", re.I)),
    ("fixed_deposit", "NRE Fixed Deposit", re.compile(r"\bnre\s*(?:fd|fixed\s+deposit)\b", re.I)),
    ("fixed_deposit", "NRO Fixed Deposit", re.compile(r"\bnro\s*(?:fd|fixed\s+deposit)\b", re.I)),
    ("recurring_deposit", "Recurring Deposit", re.compile(r"\b(?:recurring\s+deposits?|rd)\b|रेकरिंग\s*डिपॉजिट|റിക്കറിംഗ്\s*ഡിപ്പോസിറ്റ്", re.I)),
    ("fixed_deposit", "Fixed Deposit", re.compile(r"\b(?:fixed\s+deposits?|term\s+deposits?|fd)\b|फिक्स्ड\s*डिपॉजिट|ഫിക്സഡ്\s*ഡിപ്പോസിറ്റ്", re.I)),
    ("current", "Current Account", re.compile(r"\bcurrent\s+accounts?\b|करंट\s*अकाउंट|കറന്റ്\s*അക്കൗണ്ട്", re.I)),
    ("loan", "Personal Loan", re.compile(r"\bpersonal\s+loans?\b|पर्सनल\s*लोन|പേഴ്സണൽ\s*ലോൺ", re.I)),
    ("loan", "Home Loan", re.compile(r"\b(?:home|housing)\s+loans?\b|\blap\b|होम\s*लोन|ഹോം\s*ലോൺ", re.I)),
    ("loan", "Gold Loan", re.compile(r"\bgold\s+loans?\b|गोल्ड\s*लोन|ഗോൾഡ്\s*ലോൺ", re.I)),
    ("loan", "Car Loan", re.compile(r"\b(?:car|auto|vehicle)\s+loans?\b|कार\s*लोन|കാർ\s*ലോൺ", re.I)),
    ("loan", "Education Loan", re.compile(r"\beducation(?:al)?\s+loans?\b|एजुकेशन\s*लोन|എഡ്യൂക്കേഷൻ\s*ലോൺ", re.I)),
    ("loan", "Business Loan", re.compile(r"\bbusiness\s+loans?\b|बिज़नेस\s*लोन|ബിസിനസ്\s*ലോൺ", re.I)),
    ("savings", "Savings Account", re.compile(r"\bsavings?\s+accounts?\b|सेविंग्स\s*अकाउंट|बचत\s*खाता|സേവിംഗ്സ്\s*അക്കൗണ്ട്", re.I)),
    ("credit_card", "credit card", re.compile(r"\bcredit\s+cards?\b|क्रेडिट\s*कार्ड|ക്രെഡിറ്റ്\s*കാർഡ്", re.I)),
    ("debit_card", "debit card", re.compile(r"\bdebit\s+cards?\b|डेबिट\s*कार्ड|ഡെബിറ്റ്\s*കാർഡ്", re.I)),
)

# Dynamic product extraction patterns matching unseen AU banking products in KB passages/answers.
_DOCX_HEADING_RE = re.compile(r"(?:^|\n)\s*([A-Z][A-Za-z0-9 +\-/&]{2,65}?)\s*>\s*")
_COLON_PRODUCT_RE = re.compile(
    r"(?:^|\n)\s*([A-Z][A-Za-z0-9 +\-/&]{2,55}?(?:Savings\s+Account|Current\s+Account|Salary\s+Account|Fixed\s+Deposit|Recurring\s+Deposit|Term\s+Deposit|Credit\s+Card|Debit\s+Card|Prepaid\s+Card|Loan|Plan|Scheme|Account|Card))\s*:",
    re.I,
)
_TABLE_HEADERS_RE = re.compile(r"Headers:\s*\[([^\]]+)\]")
_DYNAMIC_PRODUCT_PHRASE_RE = re.compile(
    r"\b(AU\s+[A-Z][A-Za-z0-9+&\-]*(?:\s+[A-Z][A-Za-z0-9+&\-]*){0,3}\s+(?:Savings|Current|Salary|Term|Fixed|Recurring)\s+(?:Account|Deposit)"
    r"|AU\s+[A-Z][A-Za-z0-9+&\-]*(?:\s+[A-Z][A-Za-z0-9+&\-]*){0,2}\s+(?:Credit|Debit|Prepaid)\s+Card"
    r"|[A-Z][A-Za-z0-9+&\-]*(?:\s+[A-Z][A-Za-z0-9+&\-]*){0,2}\s+(?:Credit|Debit|Prepaid)\s+Card"
    r"|(?:NRE|NRO|FCNR)\s+(?:Fixed|Recurring|Term)\s+Deposit"
    r"|[A-Z][A-Za-z0-9+&\-]*(?:\s+[A-Z][A-Za-z0-9+&\-]*){0,2}\s+(?:Personal|Home|Housing|Gold|Car|Auto|Vehicle|Education|Educational|Business)\s+Loan)\b"
)
_SKIP_TABLE_HEADERS = frozenset(
    {"feature", "features", "parameter", "parameters", "details", "detail", "particulars", "benefit", "benefits", "criteria", "category", "sl", "sr", "no", "type"}
)
_GENERIC_CORE_TOKENS = frozenset(
    {
        "au", "small", "finance", "bank", "savings", "current", "salary", "deposit",
        "deposits", "term", "fixed", "recurring", "account", "accounts", "credit",
        "debit", "prepaid", "card", "cards", "loan", "loans", "plan", "scheme", "the",
        "for", "and", "with", "key", "benefits", "features", "eligibility", "charges",
        "fees", "overview", "summary", "additional", "quick", "comparison",
    }
)
_GENERIC_CATEGORY_NAMES = frozenset(
    {
        "savings account",
        "current account",
        "salary account",
        "credit card",
        "debit card",
        "prepaid card",
        "fixed deposit",
        "recurring deposit",
        "term deposit",
        "loan",
    }
)

# Evidence-backed descriptor vocabulary extracted ONLY from passages/sentences
# directly associated with a specific option.
_DESCRIPTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("premium", re.compile(r"\b(?:premium|luxury|exclusive|elite|flagship|signature|high[- ]value|priv[iy]lege|wealth|vip)\b|प्रीमियम|പ്രീമിയം", re.I)),
    ("zero_balance", re.compile(r"\b(?:zero[- ]balance|no\s+minimum\s+balance|nil\s+balance|zero\s+amb|0\s+amb)\b|जीरो\s*बैलेंस|സീറോ\s*ബാലൻസ്", re.I)),
    ("basic", re.compile(r"\b(?:basic|entry[- ]level|starter|beginner|bsbda|simple|regular)\b|बेसिक|रेगुलर|ബേസിക്|റെഗുലർ", re.I)),
    ("digital", re.compile(r"\b(?:digital|online[- ]only|instant|paperless|video\s+kyc)\b|डिजिटल|ഡിജിറ്റൽ", re.I)),
    ("women", re.compile(r"\b(?:women|woman|female|ladies|mahila)\b|महिला|വനിതാ", re.I)),
    ("kids", re.compile(r"\b(?:kids?|child(?:ren)?|minor|student|youth)\b|बच्चों|കുട്ടികൾ", re.I)),
    ("senior", re.compile(r"\b(?:senior\s+citizen|retiree|pensioner)\b|सीनियर\s*सिटीज़न|മുതിർന്ന\s*പൗര", re.I)),
    ("salary", re.compile(r"\b(?:salary|corporate|payroll)\b|सैलरी|ശമ്പള", re.I)),
    ("business", re.compile(r"\b(?:business|merchant|sme|enterprise)\b|बिज़नेस|ബിസിനസ്", re.I)),
    ("international", re.compile(r"\b(?:international|forex|zero\s+forex|global|nri|nre|nro|foreign\s+currency)\b|अंतरराष्ट्रीय|ഇന്റർനാഷണൽ", re.I)),
    ("lounge", re.compile(r"\b(?:airport\s+lounge|lounge\s+access|complimentary\s+lounge)\b|लाउंज|ലോഞ്ച്", re.I)),
    ("cashback", re.compile(r"\b(?:cashback|cash\s+back|rewards?\s+points?)\b|कैशबैक|ക്യാഷ്ബാക്ക്", re.I)),
    ("secured", re.compile(r"\b(?:secured|collateral|against\s+fd|fd[- ]backed)\b", re.I)),
    ("unsecured", re.compile(r"\b(?:unsecured|no\s+collateral|without\s+collateral)\b", re.I)),
    ("rural", re.compile(r"\b(?:rural|semi[- ]urban|gramin)\b|ग्रामीण|ഗ്രാമീണ", re.I)),
    ("lifetime_free", re.compile(r"\b(?:lifetime\s+free|zero\s+annual\s+fee|no\s+annual\s+fee|free\s+for\s+life|nil\s+fee)\b", re.I)),
    ("non_callable", re.compile(r"\b(?:non[- ]callable|without\s+premature)\b", re.I)),
    ("family", re.compile(r"\b(?:family\s+banking|family\s+privilege|family\s+members)\b", re.I)),
)

# Descriptor phrases as requested by the caller in follow-up utterances.
_REQUESTED_DESCRIPTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zero_balance", re.compile(r"\b(?:zero[- ]balance|no\s+minimum\s+balance|nil\s+balance)\b|जीरो\s*बैलेंस|സീറോ\s*ബാലൻസ്", re.I)),
    ("lifetime_free", re.compile(r"\b(?:lifetime\s+free|free\s+(?:one|card|account)|no\s+(?:annual\s+)?fee)\b", re.I)),
    ("premium", re.compile(r"\b(?:premium|luxury|exclusive|elite|flagship|signature|high[- ]end)\b|प्रीमियम|പ്രീമിയം", re.I)),
    ("basic", re.compile(r"\b(?:basic|regular|standard|entry[- ]level|starter|simple)\b|रेगुलर|बेसिक|സാധാരണ", re.I)),
    ("digital", re.compile(r"\b(?:digital|online(?:\s+only)?|paperless)\b|डिजिटल|ഡിജിറ്റൽ", re.I)),
    ("women", re.compile(r"\b(?:women(?:'s)?|ladies|mahila|female)\b|महिला|വനിതാ", re.I)),
    ("kids", re.compile(r"\b(?:kids?|child(?:ren)?|minor|student)\b|बच्चों|കുട്ടികൾ", re.I)),
    ("senior", re.compile(r"\b(?:senior(?:\s+citizen)?|elderly|retiree)\b|सीनियर|മുതിർന്ന", re.I)),
    ("salary", re.compile(r"\b(?:salary|corporate)\b|सैलरी|ശമ്പള", re.I)),
    ("business", re.compile(r"\b(?:business|merchant|sme)\b|बिज़नेस|ബിസിനസ്", re.I)),
    ("international", re.compile(r"\b(?:international|forex|global|nri|nre|nro)\b|अंतरराष्ट्रीय|ഇന്റർനാഷണൽ", re.I)),
    ("lounge", re.compile(r"\b(?:lounge(?:\s+access)?)\b|लाउंज|ലോഞ്ച്", re.I)),
    ("cashback", re.compile(r"\b(?:cashback|rewards?)\b|कैशबैक|ക്യാഷ്ബാക്ക്", re.I)),
    ("secured", re.compile(r"\b(?:secured|collateral)\b", re.I)),
    ("unsecured", re.compile(r"\b(?:unsecured|without\s+collateral)\b", re.I)),
    ("rural", re.compile(r"\b(?:rural|semi[- ]urban|gramin)\b|ग्रामीण|ഗ്രാമീണ", re.I)),
    ("family", re.compile(r"\b(?:family(?:\s+banking)?)\b", re.I)),
    ("non_callable", re.compile(r"\b(?:non[- ]callable)\b", re.I)),
)

# Specific named products eligible for ASR typo confirmation.
_TYPO_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("zenith plus", "Zenith Plus credit card"),
    ("altura plus", "Altura Plus credit card"),
    ("swadesh", "AU Swadesh Savings Account"),
    ("royale", "AU Royale Savings Account"),
    ("aarambh", "AU Aarambh Savings Account"),
    ("vetta", "Vetta credit card"),
    ("zenith", "Zenith credit card"),
    ("altura", "Altura credit card"),
)
_TYPO_DOMAIN_CUES = re.compile(
    r"\b(?:card|credit|debit|savings?|account|fee|fees|charge|charges|annual|joining|balance|rate|benefit|benefits)\b",
    re.I,
)
_TYPO_STOPWORDS = frozenset(
    {
        "what", "when", "where", "which", "about", "tell", "know", "want", "need",
        "show", "give", "bank", "card", "credit", "debit", "savings", "account",
        "annual", "joining", "charges", "charge", "fees", "minimum", "balance",
        "interest", "rates", "rate", "benefits", "benefit", "features", "feature",
        "eligibility", "details", "detail", "more", "other", "that", "this", "your",
        "with", "from", "have", "does", "also", "please", "plus", "premium", "regular",
        "fixed", "deposit", "loan", "personal", "home", "gold", "education", "month",
        "months", "year", "years", "days", "senior", "citizen", "online", "payments",
        "offer", "offers", "cheaper", "better", "lowest", "highest", "lower", "higher",
        "compare", "difference", "between", "international", "usage", "free", "limit",
    }
)

_CORRECTION_RE = re.compile(
    r"(?:"
    r"\b(?:no,?\s*(?:i\s+meant|not\s+that(?:\s+one)?|the\s+other)|not\s+that(?:\s+one)?|i\s+meant|sorry,?\s*i\s+meant)\b"
    r"|\b(?:nahi,?\s*(?:mera\s+matlab|doosra|dusra|woh\s+nahi))\b"
    r"|नहीं,?\s*(?:मेरा\s+मतलब|दूसरा|वह\s+नहीं)"
    r"|അല്ല,?\s*(?:ഞാൻ\s+ഉദ്ദേശിച്ചത്|മറ്റേ)"
    r")",
    re.I,
)
_COMPARISON_RE = re.compile(
    r"(?:"
    r"\b(?:compare(?:\s+them|\s+all|\s+both|\s+these|\s+those)?|comparison|difference\s+between|versus|vs\.?"
    r"|which(?:\s+one|\s+account|\s+card|\s+loan|\s+deposit)?\s+(?:is|has|gives|offers)\s+(?:the\s+)?"
    r"(?:lower|lowest|higher|highest|better|best|cheaper|cheapest|less|more|free|no\s+fee|zero)"
    r"|cheaper\s+one|cheapest\s+one|better\s+option|best\s+option|lowest\s+balance|lowest\s+fee|lowest\s+charge|lower\s+charges?|higher\s+rate)\b"
    r"|\b(?:compare\s+karo|farak\s+kya|kaun\s*sa\s+(?:behtar|accha|sasta|kam)|kis\s*mein\s+(?:kam|zyada))\b"
    r"|तुलना|अंतर\s+क्या|कौन\s*सा\s+(?:बेहतर|अच्छा|सस्ता|कम)|किस\s*में\s+(?:कम|ज़्यादा|ज्यादा)"
    r"|താരതമ്യം|വ്യത്യാസം|ഏതാണ്\s+(?:നല്ലത്|കുറഞ്ഞ|കൂടിയ)"
    r")",
    re.I,
)
_ORDINAL_RE = re.compile(
    r"(?:"
    r"\b(?:the\s+)?(?P<en>first|1st|second|2nd|third|3rd|fourth|4th|last|other)(?:\s+(?:one|option|account|card|deposit|loan|plan))?\b"
    r"|\b(?P<hl>pehla|pehle|doosra|dusra|teesra|tisra|aakhri|akhri)(?:\s+(?:wala|wali|one|account|card))?\b"
    r"|(?P<hi>पहला|पहले|दूसरा|दूसरी|तीसरा|तीसरी|आखिरी|आख़िरी|अंतिम)"
    r"|(?P<ml>ആദ്യത്തേത്|ആദ്യത്തെ|രണ്ടാമത്തേത്|രണ്ടാമത്തെ|മൂന്നാമത്തേത്|അവസാനത്തേത്|അവസാനത്തെ|മറ്റേത്|മറ്റേ)"
    r")",
    re.I,
)
_DESCRIPTOR_REF_RE = re.compile(
    r"(?:\b(?:the\s+)?[a-z\-]+\s+(?:one|option|account|card|deposit|loan|plan)\b"
    r"|\bwhich\s+(?:one|account|card|deposit|loan)\s+is\b"
    r"|वाला\s*(?:अकाउंट|खाता|कार्ड|विकल्प)?|वाली\s*(?:अकाउंट|कार्ड)?|ഓപ്ഷൻ|ഒന്ന്)",
    re.I,
)
_PLURAL_PRONOUN_RE = re.compile(
    r"\b(?:they|them|their|both(?:\s+of\s+them)?|all\s+of\s+them|these\s+options|those\s+options)\b"
    r"|\b(?:in\s+sab|un\s+sab|dono)\b"
    r"|इन\s*सब|उन\s*सब|दोनों"
    r"|അവ|രണ്ടും|എല്ലാം",
    re.I,
)
_PRONOUN_OR_REF_RE = re.compile(
    r"(?:"
    r"\b(?:it|its|it's|that\s+one|this\s+one|that\s+account|this\s+account|that\s+card|this\s+card"
    r"|that\s+loan|this\s+loan|that\s+deposit|this\s+deposit|same\s+one|same\s+card|same\s+account|that)\b"
    r"|\b(?:iska|iski|iske|uska|uski|uske|woh\s+wala|woh\s+wali|ye\s+wala|ye\s+wali)\b"
    r"|इसका|इसके|इसकी|उसका|उसके|उसकी"
    r"|അതിന്റെ|അതിനെ|ഇതിന്റെ|ആ\s+അക്കൗണ്ട്|ആ\s+കാർഡ്|അത്"
    r")",
    re.I,
)
_MORE_DETAILS_RE = re.compile(
    r"(?:"
    r"^\s*(?:tell\s+me\s+more|more\s+details?|explain\s+(?:that|it|more|again)?|what\s+else|anything\s+else|details?\s+please|go\s+on)\s*[?.!]*\s*$"
    r"|^\s*(?:aur\s+batao|aur\s+details?|aur\s+kya|dobara\s+batao|samjhao)\s*[?.!]*\s*$"
    r"|^\s*(?:और\s+बताओ|और\s+बताइए|दोबारा\s+बताओ|और\s+जानकारी)\s*[?.।!]*\s*$"
    r"|^\s*(?:കൂടുതൽ\s+പറയൂ|വീണ്ടും\s+പറയൂ|വിശദമായി\s+പറയൂ)\s*[?.!]*\s*$"
    r")",
    re.I,
)
_ELLIPTICAL_ATTRIBUTE_RE = re.compile(
    r"(?:"
    r"\b(?:joining\s+fee|annual\s+fee|renewal\s+fee|fees?|charges?|interest\s+rate|rate|rates"
    r"|minimum\s+balance|min\s+balance|amb|aqb|mab|eligibility|eligible|benefits?|features?|limitations?|limits?"
    r"|cashback|processing\s+fee|tenure|senior\s+citizens?|documents?|kyc|markup|forex|international"
    r"|free|waiver|penalty|penalties|foreclosure|prepayment|pre[- ]?closure|premature|withdrawal|emi|collateral)\b"
    r"|ब्याज|शुल्क|चार्ज|फायद|न्यूनतम\s*बैलेंस|पात्रता|लिमिट|मुफ़्त|फ्री"
    r"|പലിശ|ഫീസ്|ചാർജ്|മിനിമം\s*ബാലൻസ്|യോഗ്യത|ആനുകൂല്യ|പരിധി"
    r")",
    re.I,
)
# Domain-specific attributes used to block stale context carry-forward across topic shifts.
_ATTRIBUTE_TOPIC_HINTS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"\b(?:foreclosure|prepayment|pre[- ]?closure|part[- ]?payment|collateral|emi|moratorium|disbursement)\b", re.I), frozenset({"loan"})),
    (re.compile(r"\b(?:joining\s+fee|annual\s+fee|renewal\s+fee|credit\s+limit|billing\s+cycle|reward\s+points?)\b", re.I), frozenset({"credit_card"})),
    (re.compile(r"\b(?:markup|forex|lounge|cashback|atm|cvv|pin)\b", re.I), frozenset({"credit_card", "debit_card"})),
    (re.compile(r"\b(?:minimum\s+balance|min\s+balance|average\s+balance|amb|aqb|mab)\b", re.I), frozenset({"savings", "current"})),
    (re.compile(r"\b(?:premature(?:\s+withdrawal)?)\b", re.I), frozenset({"fixed_deposit", "recurring_deposit", "loan"})),
    (re.compile(r"\b(?:tenure)\b", re.I), frozenset({"fixed_deposit", "recurring_deposit", "loan"})),
    (re.compile(r"\b(?:senior\s+citizens?)\b", re.I), frozenset({"fixed_deposit", "recurring_deposit", "savings"})),
)
# Standalone banking subjects outside the anchored product that indicate a new question.
_STANDALONE_SUBJECT_RE = re.compile(
    r"\b(?:upi|neft|rtgs|imps|cheque|checkbook|locker|demand\s+draft|passbook|overdraft|fastag|insurance|mutual\s+fund|demat|ppf|nps)\b",
    re.I,
)
# Generic single-category loan mentions (e.g., "loans" plural) not always caught as a product phrase.
_GENERIC_TOPIC_ONLY_RE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("loan", re.compile(r"\bloans?\b|लोन|ലോൺ", re.I)),
)
_INCOMPLETE_FRAGMENT_RE = re.compile(
    r"^\s*(?:i\s+want\s+to\s+know(?:\s+about)?(?:\s+the)?|tell\s+me\s+about(?:\s+the)?|what\s+about(?:\s+the)?|about\s+(?:the|my)|can\s+you\s+tell\s+me\s+about(?:\s+the)?|i\s+need\s+info(?:rmation)?\s+on(?:\s+the)?)\s*(?:\.\.\.|…)?\s*$",
    re.I,
)
_RATE_WORD_RE = re.compile(
    r"\b(?:rate|rates|interest|roi|apr|byaj|byaaj|vyaj)\b|ब्याज|दर|പലിശ|നിരക്ക്",
    re.I,
)
_ORDINAL_NORMALIZE: dict[str, str] = {
    "first": "first", "1st": "first", "pehla": "first", "pehle": "first", "पहला": "first", "पहले": "first", "ആദ്യത്തേത്": "first", "ആദ്യത്തെ": "first",
    "second": "second", "2nd": "second", "doosra": "second", "dusra": "second", "दूसरा": "second", "दूसरी": "second", "രണ്ടാമത്തേത്": "second", "രണ്ടാമത്തെ": "second",
    "third": "third", "3rd": "third", "teesra": "third", "tisra": "third", "तीसरा": "third", "तीसरी": "third", "മൂന്നാമത്തേത്": "third",
    "fourth": "fourth", "4th": "fourth",
    "last": "last", "aakhri": "last", "akhri": "last", "आखिरी": "last", "आख़िरी": "last", "अंतिम": "last", "അവസാനത്തേത്": "last", "അവസാനത്തെ": "last",
    "other": "other", "മറ്റേത്": "other", "മറ്റേ": "other",
}


def _clean_safe_query(text: str) -> str | None:
    scrubbed = sanitize_text(
        redact_mobile_numbers(text),
        allow_explicit_card_suffix=False,
        preserve_amounts=True,
    ).strip()
    if not scrubbed or not re.sub(r"\[REDACTED\]|\W+", "", scrubbed):
        return None
    return scrubbed[:_MAX_QUERY_LENGTH].strip()


def _infer_topic_from_name(name: str) -> str | None:
    lower = name.lower()
    if "credit card" in lower:
        return "credit_card"
    if "debit card" in lower:
        return "debit_card"
    if "recurring deposit" in lower or re.search(r"\brd\b", lower):
        return "recurring_deposit"
    if "fixed deposit" in lower or "term deposit" in lower or re.search(r"\bfd\b", lower):
        return "fixed_deposit"
    if "current account" in lower:
        return "current"
    if "savings" in lower:
        return "savings"
    if "loan" in lower:
        return "loan"
    if "card" in lower:
        return "credit_card"
    return None


def _core_tokens(name: str) -> frozenset[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", name.replace("+", " plus ")).lower()
    return frozenset(t for t in cleaned.split() if len(t) >= 3 and t not in _GENERIC_CORE_TOKENS)


def extract_product_from_text(text: str) -> tuple[str | None, str | None]:
    """Return ``(topic, canonical_product)`` for the first explicit banking product named."""
    if not isinstance(text, str) or not text.strip():
        return None, None
    for topic, label, pattern in _PRODUCT_PATTERNS:
        if pattern.search(text):
            return topic, label
    dynamic = _DYNAMIC_PRODUCT_PHRASE_RE.search(text)
    if dynamic:
        name = re.sub(r"\s+", " ", dynamic.group(1)).strip()
        return _infer_topic_from_name(name), name
    return None, None


def extract_all_products_from_text(text: str) -> list[tuple[str | None, str]]:
    """Return all distinct specific products mentioned in ``text`` in spoken order."""
    if not isinstance(text, str) or not text.strip():
        return []
    hits: list[tuple[int, int, str | None, str]] = []

    def _add(start: int, end: int, topic: str | None, label: str) -> None:
        cleaned = re.sub(r"\s+", " ", label).strip(" :-–—.,;")
        if not cleaned or not is_specific_product(cleaned):
            return
        new_cores = _core_tokens(cleaned)
        key = cleaned.lower()
        for existing in list(hits):
            ex_start, ex_end, _, ex_name = existing
            ex_cores = _core_tokens(ex_name)
            same_identity = ex_name.lower() == key or (bool(new_cores) and new_cores == ex_cores)
            spans_overlap = start < ex_end and ex_start < end
            if same_identity or spans_overlap:
                if len(cleaned) > len(ex_name) or (
                    len(cleaned) == len(ex_name) and (end - start) > (ex_end - ex_start)
                ):
                    hits.remove(existing)
                    continue
                return
        hits.append((start, end, topic, cleaned))

    for topic, label, pattern in _PRODUCT_PATTERNS:
        if not is_specific_product(label):
            continue
        for m in pattern.finditer(text):
            _add(m.start(), m.end(), topic, label)
    for m in _DYNAMIC_PRODUCT_PHRASE_RE.finditer(text):
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        _add(m.start(), m.end(), _infer_topic_from_name(name), name)

    hits.sort(key=lambda item: item[0])
    return [(topic, name) for _, _, topic, name in hits]


def _attribute_topic_compatibility(text: str) -> set[str] | None:
    """Return the intersection of compatible topics implied by domain-specific attributes.

    Returns ``None`` when no domain-specific attribute is present in ``text``.
    """
    compat: set[str] | None = None
    for pattern, topics in _ATTRIBUTE_TOPIC_HINTS:
        if pattern.search(text):
            compat = set(topics) if compat is None else (compat & topics)
    return compat


def _infer_generic_topic(text: str) -> str | None:
    topic, _ = extract_product_from_text(text)
    if topic:
        return topic
    for candidate_topic, pattern in _GENERIC_TOPIC_ONLY_RE:
        if pattern.search(text):
            return candidate_topic
    return None


def is_specific_product(product: str | None) -> bool:
    """True when ``product`` names a specific variant rather than a generic category."""
    if not product:
        return False
    return product.strip().lower() not in _GENERIC_CATEGORY_NAMES


def is_incomplete_fragment(transcript: str) -> bool:
    """True for clearly cut-off informational requests like 'I want to know about the...'."""
    if not isinstance(transcript, str):
        return False
    return bool(_INCOMPLETE_FRAGMENT_RE.fullmatch(transcript.strip()))


def _extract_descriptors_from_text(text: str) -> tuple[str, ...]:
    """Extract normalized descriptor tags strictly evidenced in ``text``."""
    if not text:
        return ()
    found: list[str] = []
    for tag, pattern in _DESCRIPTOR_PATTERNS:
        if pattern.search(text) and tag not in found:
            found.append(tag)
    return tuple(found)


def _extract_requested_descriptors(transcript: str) -> list[str]:
    found: list[str] = []
    for tag, pattern in _REQUESTED_DESCRIPTOR_PATTERNS:
        if pattern.search(transcript) and tag not in found:
            found.append(tag)
    return found


def _collect_passage_candidates(passages: Sequence[Mapping[str, Any]] | None) -> list[str]:
    """Extract distinct specific product names from retrieved KB passages."""
    if not passages:
        return []
    candidates: dict[str, str] = {}

    def _register(raw: str) -> None:
        cleaned = re.sub(r"\s+", " ", raw).strip(" :-–—.,;")
        if not cleaned or len(cleaned) < 3 or len(cleaned) > 80:
            return
        if not is_specific_product(cleaned):
            return
        if cleaned.lower() in _SKIP_TABLE_HEADERS:
            return
        key = cleaned.lower()
        if key not in candidates:
            candidates[key] = cleaned

    for item in passages:
        if not isinstance(item, Mapping):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        for m in _DOCX_HEADING_RE.finditer(text):
            head = m.group(1).strip()
            if _infer_topic_from_name(head) is not None or head.lower().startswith("au "):
                _register(head)
        for m in _COLON_PRODUCT_RE.finditer(text):
            _register(m.group(1))
        for m in _DYNAMIC_PRODUCT_PHRASE_RE.finditer(text):
            _register(m.group(1))
        for _, label, pattern in _PRODUCT_PATTERNS:
            if is_specific_product(label) and pattern.search(text):
                _register(label)
        # Skip raw table column fragments unless they map to a known banking phrase.
        for m in _TABLE_HEADERS_RE.finditer(text):
            for raw_col in m.group(1).split(","):
                col = raw_col.strip().strip("'\"")
                if col and col.lower() not in _SKIP_TABLE_HEADERS:
                    _, matched = extract_product_from_text(col)
                    if is_specific_product(matched):
                        _register(matched)  # type: ignore[arg-type]

    return list(candidates.values())


def _evidence_text_for_option(
    option_name: str,
    answer_text: str,
    passages: Sequence[Mapping[str, Any]] | None,
) -> str:
    """Collect ONLY passage segments/sentences strictly associated with ``option_name``."""
    chunks: list[str] = [option_name]
    cores = _core_tokens(option_name)
    low_name = option_name.lower()

    def _matches_line(line: str) -> bool:
        low_line = line.lower()
        if low_name in low_line:
            return True
        if cores and any(len(t) >= 4 and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", low_line) for t in cores):
            return True
        return False

    if passages:
        for item in passages:
            if not isinstance(item, Mapping):
                continue
            text = item.get("text")
            if not isinstance(text, str):
                continue
            # Check per-line so multi-product comparison tables don't cross-pollute descriptors.
            lines = [ln.strip() for ln in re.split(r"[\n]+", text) if ln.strip()]
            for ln in lines:
                if ">" in ln:
                    header_part = ln.split(">", 1)[0]
                    if _matches_line(header_part):
                        chunks.append(ln)
                elif _matches_line(ln):
                    # Avoid attributing full multi-product comparison rows to one option.
                    if "Headers:" not in ln and "Values:" not in ln and ln.count(";") < 2:
                        chunks.append(ln)

    # Also inspect individual sentences in the spoken answer that specifically reference this option.
    for sentence in re.split(r"(?<=[.!?।॥])\s+", answer_text or ""):
        # Only attach descriptors from a sentence when it doesn't list 3+ distinct options together.
        if _matches_line(sentence) and sentence.count(",") < 2:
            chunks.append(sentence)

    return " ".join(chunks)


def extract_mentioned_options(
    answer_text: str,
    passages: Sequence[Mapping[str, Any]] | None = None,
) -> list[MentionedOption]:
    """Extract specific products in exact spoken order with evidence-backed descriptors."""
    from app.state.conversation_state import MentionedOption as _MentionedOption

    answer_lower = (answer_text or "").lower()
    # Store (start, end, name) and suppress shorter hits whose matched span overlaps a longer hit.
    ordered_hits: list[tuple[int, int, str]] = []

    def _add_hit(start: int, end: int, name: str) -> None:
        cleaned = re.sub(r"\s+", " ", name).strip(" :-–—.,;")
        if not cleaned or not is_specific_product(cleaned):
            return
        new_cores = _core_tokens(cleaned)
        key = cleaned.lower()
        for existing in list(ordered_hits):
            ex_start, ex_end, ex_name = existing
            ex_cores = _core_tokens(ex_name)
            same_identity = ex_name.lower() == key or (bool(new_cores) and new_cores == ex_cores)
            spans_overlap = start < ex_end and ex_start < end
            if same_identity or spans_overlap:
                if len(cleaned) > len(ex_name) or (len(cleaned) == len(ex_name) and (end - start) > (ex_end - ex_start)):
                    ordered_hits.remove(existing)
                    continue
                return
        ordered_hits.append((start, end, cleaned))

    def _find_span_in_answer(name: str) -> tuple[int, int] | None:
        low_name = name.lower()
        idx = answer_lower.find(low_name)
        if idx >= 0:
            return idx, idx + len(low_name)
        cores = sorted(_core_tokens(name), key=len, reverse=True)
        for token in cores:
            if len(token) >= 4:
                m = re.search(rf"(?<!\w){re.escape(token)}(?!\w)", answer_lower)
                if m:
                    return m.start(), m.end()
        return None

    # 1. Candidates extracted dynamically from retrieved KB passages (matched by spoken span).
    for cand in _collect_passage_candidates(passages):
        span = _find_span_in_answer(cand)
        if span is not None:
            _add_hit(span[0], span[1], cand)

    # 2. Specific products appearing directly in the spoken answer (even if not in passage headers).
    for m in _DYNAMIC_PRODUCT_PHRASE_RE.finditer(answer_text or ""):
        _add_hit(m.start(), m.end(), m.group(1))
    for _, label, pattern in _PRODUCT_PATTERNS:
        if not is_specific_product(label):
            continue
        for m in pattern.finditer(answer_text or ""):
            _add_hit(m.start(), m.end(), label)

    ordered_hits.sort(key=lambda triple: triple[0])

    options: list[_MentionedOption] = []
    for order_idx, (_, _, name) in enumerate(ordered_hits[:_MAX_MENTIONED_OPTIONS]):
        evidence = _evidence_text_for_option(name, answer_text, passages)
        descriptors = _extract_descriptors_from_text(evidence)
        topic = _infer_topic_from_name(name)
        options.append(
            _MentionedOption(
                name=name[:80],
                topic=topic,
                source_order=order_idx,
                descriptors=descriptors,
            )
        )
    return options


def _sync_legacy_context_fields(state: ConversationState) -> None:
    """Keep legacy Stage 3 fields synchronized with ``state.dialogue_context``."""
    ctx = state.dialogue_context
    state.current_topic = ctx.topic
    state.active_product = ctx.active_product
    state.active_context_entities = dict(ctx.attributes)
    state.recent_options = [opt.name for opt in ctx.mentioned_options][:4]


def _ensure_context_options(state: ConversationState) -> list[MentionedOption]:
    """Return structured mentioned options, bridging any legacy ``recent_options`` set directly."""
    from app.state.conversation_state import MentionedOption as _MentionedOption

    if state.dialogue_context.mentioned_options:
        return list(state.dialogue_context.mentioned_options)
    bridged: list[_MentionedOption] = []
    for idx, name in enumerate(state.recent_options[:_MAX_MENTIONED_OPTIONS]):
        if not isinstance(name, str) or not name.strip():
            continue
        bridged.append(
            _MentionedOption(
                name=name.strip()[:80],
                topic=_infer_topic_from_name(name),
                source_order=idx,
                descriptors=_extract_descriptors_from_text(name),
            )
        )
    return bridged


def record_kb_turn_context(
    state: ConversationState,
    *,
    resolved_query: str,
    answer_text: str,
    passages: Sequence[Mapping[str, Any]] | None,
    inferred_topic: str | None = None,
    inferred_product: str | None = None,
    is_comparison: bool = False,
) -> None:
    """Update structured context strictly from actual retrieved evidence and answer order."""
    ctx = state.dialogue_context
    options = extract_mentioned_options(answer_text, passages)

    # Preserve topic from explicit inference, extracted options, or answer text.
    topic = inferred_topic or (options[0].topic if options else None)
    if not topic:
        topic, _ = extract_product_from_text(answer_text)

    if topic and topic != ctx.topic:
        ctx.attributes = {}
        ctx.comparison_set = []
        ctx.mentioned_options = []
        ctx.active_product = None
        ctx.last_answer_was_list = False
        ctx.topic = topic

    safe_q = _clean_safe_query(resolved_query)
    if safe_q:
        ctx.last_resolved_question = safe_q[:300]

    if len(options) >= 2:
        # Preserve an existing multi-option set when drilling down into a single known option
        # (unless this turn is itself a new comparison across options).
        existing_names = {o.name.lower() for o in ctx.mentioned_options}
        is_drilldown_into_existing = (
            not is_comparison
            and is_specific_product(inferred_product)
            and (inferred_product or "").lower() in existing_names
            and len(ctx.mentioned_options) >= 2
        )
        if is_drilldown_into_existing:
            ctx.active_product = inferred_product
        else:
            ctx.mentioned_options = options
            ctx.comparison_set = [opt.name for opt in options][:_MAX_COMPARISON_SET]
            ctx.last_answer_was_list = True
            # Never silently select one active product when the answer presented multiple options,
            # unless the caller explicitly asked about one specific product in this turn.
            if is_specific_product(inferred_product) and not is_comparison:
                ctx.active_product = inferred_product
            else:
                ctx.active_product = None
        ctx.context_confidence = 0.9
        ctx.ambiguity_reason = None
    elif len(options) == 1:
        single = options[0]
        existing_names = {o.name.lower() for o in ctx.mentioned_options}
        target_in_existing = (
            is_specific_product(inferred_product)
            and (inferred_product or "").lower() in existing_names
            and len(ctx.mentioned_options) >= 2
        )
        if target_in_existing:
            # Drill-down into an option from the active list: keep the full list/comparison set
            # even if the retrieved passage briefly references a different product.
            ctx.active_product = inferred_product
        else:
            ctx.active_product = single.name
            if not is_specific_product(inferred_product) or single.name.lower() == (inferred_product or "").lower():
                if len(ctx.mentioned_options) < 2 or single.name.lower() not in existing_names:
                    ctx.mentioned_options = options
                    ctx.comparison_set = []
                    ctx.last_answer_was_list = False
        ctx.context_confidence = 1.0
        ctx.ambiguity_reason = None
    elif is_specific_product(inferred_product):
        ctx.active_product = inferred_product
        ctx.last_answer_was_list = False
        ctx.context_confidence = 0.95
        ctx.ambiguity_reason = None

    _sync_legacy_context_fields(state)


def update_topic_context(
    state: ConversationState,
    *,
    topic: str | None = None,
    product: str | None = None,
    entities: dict[str, Any] | None = None,
    recent_options: list[str] | None = None,
) -> None:
    """Persist safe, bounded topic/product context without leaking stale unrelated slots."""
    from app.state.conversation_state import MentionedOption as _MentionedOption

    ctx = state.dialogue_context
    if topic and topic != ctx.topic:
        ctx.attributes = {}
        ctx.mentioned_options = []
        ctx.comparison_set = []
        ctx.last_answer_was_list = False
        ctx.active_product = None
        ctx.topic = topic
    if product:
        if ctx.active_product and product.lower() != ctx.active_product.lower():
            if is_specific_product(product):
                for key in _RATE_KEYS:
                    ctx.attributes.pop(key, None)
        ctx.active_product = product
    if entities:
        merged = dict(ctx.attributes)
        for key, value in entities.items():
            if key in _SAFE_CONTEXT_KEYS and value is not None and value != "UNKNOWN":
                merged[key] = value
        ctx.attributes = merged
    if recent_options is not None:
        safe_opts: list[_MentionedOption] = []
        for idx, opt in enumerate(recent_options[:_MAX_MENTIONED_OPTIONS]):
            if isinstance(opt, str) and opt.strip():
                clean_opt = opt.strip()[:80]
                safe_opts.append(
                    _MentionedOption(
                        name=clean_opt,
                        topic=_infer_topic_from_name(clean_opt) or ctx.topic,
                        source_order=idx,
                        descriptors=_extract_descriptors_from_text(clean_opt),
                    )
                )
        ctx.mentioned_options = safe_opts
        ctx.comparison_set = [o.name for o in safe_opts][:_MAX_COMPARISON_SET]
        ctx.last_answer_was_list = len(safe_opts) >= 2
    _sync_legacy_context_fields(state)


def detect_likely_product_typo(transcript: str) -> str | None:
    """Suggest a single unambiguous AU product name when ASR likely garbled it."""
    if not isinstance(transcript, str) or not transcript.strip():
        return None
    if contains_credential_keyword(transcript) or contains_explicit_credential(transcript):
        return None
    _, exact_product = extract_product_from_text(transcript)
    if is_specific_product(exact_product):
        return None
    if not _TYPO_DOMAIN_CUES.search(transcript):
        return None

    words = [w for w in re.findall(r"[A-Za-z']+", transcript) if len(w) >= 3]
    spans: list[str] = []
    for i, word in enumerate(words):
        cleaned = word.lower().replace("'s", "").replace("'", "")
        if cleaned and cleaned not in _TYPO_STOPWORDS:
            spans.append(cleaned)
        if i + 1 < len(words):
            w2 = words[i + 1].lower().replace("'s", "").replace("'", "")
            if cleaned not in _TYPO_STOPWORDS or w2 not in _TYPO_STOPWORDS:
                spans.append(f"{cleaned} {w2}")

    scored: list[tuple[float, str, str]] = []
    seen_labels: set[str] = set()

    for cand_key, cand_label in _TYPO_CANDIDATES:
        max_for_cand = 0.0
        for span in spans:
            if (" " in cand_key) != (" " in span):
                continue
            score = SequenceMatcher(None, span, cand_key).ratio()
            if score > max_for_cand:
                max_for_cand = score
        if cand_label in seen_labels:
            continue
        seen_labels.add(cand_label)
        scored.append((max_for_cand, cand_key, cand_label))

    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    best_score, best_key, best_label = scored[0]
    best_tokens = set(best_key.split())
    # Exclude shorter sub-variants (e.g., "zenith" when "zenith plus" is the winning phrase)
    # from suppressing the specificity margin check.
    competitors = [
        score
        for score, cand_key, _ in scored[1:]
        if not (set(cand_key.split()) < best_tokens)
    ]
    second_score = competitors[0] if competitors else 0.0

    if 0.72 <= best_score < 0.99 and (best_score - second_score) >= 0.08:
        return best_label
    return None


def _resolve_ordinal(
    ordinal_key: str,
    options: list[MentionedOption],
    active_product: str | None,
) -> tuple[MentionedOption | None, str | None, tuple[str, ...]]:
    """Resolve ordinal/relative references strictly by spoken order or active exclusion."""
    if not options:
        return None, "no_anchor", ()
    ordered = sorted(options, key=lambda o: o.source_order)
    if ordinal_key == "first":
        return ordered[0], None, ()
    if ordinal_key == "second":
        return (ordered[1], None, ()) if len(ordered) >= 2 else (None, "out_of_range", tuple(o.name for o in ordered))
    if ordinal_key == "third":
        return (ordered[2], None, ()) if len(ordered) >= 3 else (None, "out_of_range", tuple(o.name for o in ordered))
    if ordinal_key == "fourth":
        return (ordered[3], None, ()) if len(ordered) >= 4 else (None, "out_of_range", tuple(o.name for o in ordered))
    if ordinal_key == "last":
        return ordered[-1], None, ()
    if ordinal_key == "other":
        if active_product:
            remaining = [o for o in ordered if o.name.lower() != active_product.lower()]
            if len(remaining) == 1:
                return remaining[0], None, ()
            if len(remaining) >= 2:
                return None, "multiple_matches", tuple(o.name for o in remaining)
        if len(ordered) == 1:
            return None, "missing_option", (ordered[0].name,)
        return None, "multiple_matches", tuple(o.name for o in ordered)
    return None, "no_anchor", ()


def resolve_followup_query(
    transcript: str,
    state: ConversationState,
) -> FollowupResolution:
    """Resolve contextual references deterministically without inventing products."""
    cleaned = _clean_safe_query(transcript) or ""
    if not cleaned:
        return FollowupResolution(
            resolved_query="",
            status=ResolutionStatus.UNRESOLVED,
            incomplete_fragment=True,
            confidence=0.0,
        )

    # 1. Incomplete fragment ("I want to know about the...")
    if is_incomplete_fragment(cleaned):
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.UNRESOLVED,
            incomplete_fragment=True,
            confidence=0.0,
        )

    ctx = state.dialogue_context
    options = _ensure_context_options(state)
    option_names = tuple(o.name for o in options)
    comparison_names = tuple(ctx.comparison_set[:_MAX_COMPARISON_SET]) or option_names[:_MAX_COMPARISON_SET]
    anchor_product = ctx.active_product or state.active_product
    current_topic = ctx.topic or state.current_topic

    # 2. Explicit multi-product comparisons ("Compare Zenith Plus and Altura annual fees.")
    # Check BEFORE single-product short-circuit so explicit comparisons always carry all options.
    explicit_products = extract_all_products_from_text(cleaned)
    has_comparison_cue = bool(_COMPARISON_RE.search(cleaned))
    if has_comparison_cue and len(explicit_products) >= 2:
        explicit_comparison = tuple(name for _, name in explicit_products[:_MAX_COMPARISON_SET])
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=False,
            is_comparison=True,
            comparison_options=explicit_comparison,
            available_options=explicit_comparison,
            inferred_topic=explicit_products[0][0],
            confidence=1.0,
        )

    # 3. Explicit single specific product named in current turn -> do not rewrite with stale context
    topic, explicit_product = extract_product_from_text(cleaned)
    if is_specific_product(explicit_product):
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=False,
            inferred_topic=topic,
            inferred_product=explicit_product,
            confidence=1.0,
        )

    # 4. Likely ASR typo on a specific product name -> ask confirmation before assuming
    typo_suggestion = detect_likely_product_typo(cleaned)
    if typo_suggestion is not None:
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.AMBIGUOUS,
            ambiguous=True,
            ambiguity_reason="asr_correction",
            suggested_product_correction=typo_suggestion,
            confidence=0.5,
        )

    # 5. Context-based multi-product comparisons / superlatives ("which has lower charges?", "compare them")
    if has_comparison_cue:
        if len(comparison_names) >= 2:
            joined = ", ".join(comparison_names)
            rewritten = _clean_safe_query(f"Compare {joined}: {cleaned}") or cleaned
            return FollowupResolution(
                resolved_query=rewritten,
                status=ResolutionStatus.RESOLVED,
                was_rewritten=True,
                is_comparison=True,
                comparison_options=comparison_names,
                available_options=comparison_names,
                inferred_topic=current_topic,
                confidence=0.95,
            )
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.AMBIGUOUS,
            ambiguous=True,
            ambiguity_reason="no_anchor",
            available_options=comparison_names,
            confidence=0.3,
        )

    # 5. Ordinal / relative references ("the first one", "the last one", "the other account")
    # Also covers corrections like "No, I meant the other account" or "Not that one, the second one".
    is_correction = bool(_CORRECTION_RE.search(cleaned))
    ord_match = _ORDINAL_RE.search(cleaned)
    if ord_match:
        raw_ord = next(g for g in ord_match.groupdict().values() if g)
        ord_key = _ORDINAL_NORMALIZE.get(raw_ord.lower(), raw_ord.lower())
        selected, amb_reason, avail = _resolve_ordinal(ord_key, options, anchor_product)
        if selected is not None:
            rewritten = (
                f"{cleaned} for {selected.name}"
                if _ELLIPTICAL_ATTRIBUTE_RE.search(cleaned)
                else f"Tell me about {selected.name}"
            )
            return FollowupResolution(
                resolved_query=_clean_safe_query(rewritten) or rewritten,
                status=ResolutionStatus.RESOLVED,
                was_rewritten=True,
                inferred_topic=selected.topic or current_topic,
                inferred_product=selected.name,
                confidence=0.95,
            )
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.AMBIGUOUS,
            ambiguous=True,
            ambiguity_reason="ambiguous_correction" if is_correction else amb_reason,
            available_options=avail,
            confidence=0.3,
        )

    # 6. Descriptive references ("the premium one", "zero balance one", "international card")
    # STRICT: match ONLY against evidence-backed descriptors extracted from KB/answers.
    requested_descs = _extract_requested_descriptors(cleaned)
    if requested_descs and (_DESCRIPTOR_REF_RE.search(cleaned) or options):
        # Only treat as a descriptive reference when options exist or the phrasing uses a reference word.
        if options:
            matches = [
                opt for opt in options
                if all(tag in opt.descriptors for tag in requested_descs)
            ]
            if len(matches) == 1:
                chosen = matches[0]
                rewritten = (
                    f"{cleaned} for {chosen.name}"
                    if _ELLIPTICAL_ATTRIBUTE_RE.search(cleaned)
                    else f"Tell me about {chosen.name}"
                )
                return FollowupResolution(
                    resolved_query=_clean_safe_query(rewritten) or rewritten,
                    status=ResolutionStatus.RESOLVED,
                    was_rewritten=True,
                    requested_descriptor=requested_descs[0],
                    inferred_topic=chosen.topic or current_topic,
                    inferred_product=chosen.name,
                    confidence=0.92,
                )
            if len(matches) >= 2:
                return FollowupResolution(
                    resolved_query=cleaned,
                    status=ResolutionStatus.AMBIGUOUS,
                    ambiguous=True,
                    ambiguity_reason="multiple_matches",
                    requested_descriptor=requested_descs[0],
                    available_options=tuple(m.name for m in matches),
                    confidence=0.4,
                )
            # Zero evidence-backed matches -> NEVER invent or substitute an unlisted product!
            if _DESCRIPTOR_REF_RE.search(cleaned):
                return FollowupResolution(
                    resolved_query=cleaned,
                    status=ResolutionStatus.AMBIGUOUS,
                    ambiguous=True,
                    ambiguity_reason="descriptor_unverified",
                    requested_descriptor=requested_descs[0].replace("_", " "),
                    available_options=option_names,
                    confidence=0.2,
                )
        elif _DESCRIPTOR_REF_RE.search(cleaned):
            return FollowupResolution(
                resolved_query=cleaned,
                status=ResolutionStatus.AMBIGUOUS,
                ambiguous=True,
                ambiguity_reason="no_anchor",
                requested_descriptor=requested_descs[0].replace("_", " "),
                confidence=0.2,
            )

    # 7. Plural pronouns ("they", "them", "their", "both")
    if _PLURAL_PRONOUN_RE.search(cleaned):
        if len(comparison_names) >= 2:
            joined = ", ".join(comparison_names)
            rewritten = _clean_safe_query(f"{cleaned} (regarding {joined})") or cleaned
            return FollowupResolution(
                resolved_query=rewritten,
                status=ResolutionStatus.RESOLVED,
                was_rewritten=True,
                is_comparison=True,
                comparison_options=comparison_names,
                available_options=comparison_names,
                inferred_topic=current_topic,
                confidence=0.9,
            )
        if len(comparison_names) == 1:
            rewritten = _clean_safe_query(f"{cleaned} (regarding {comparison_names[0]})") or cleaned
            return FollowupResolution(
                resolved_query=rewritten,
                status=ResolutionStatus.RESOLVED,
                was_rewritten=True,
                inferred_topic=current_topic,
                inferred_product=comparison_names[0],
                confidence=0.9,
            )
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.AMBIGUOUS,
            ambiguous=True,
            ambiguity_reason="no_anchor",
            confidence=0.2,
        )

    # 8. Singular pronouns, topic continuation, or short elliptical attribute follow-ups
    has_ref = bool(_PRONOUN_OR_REF_RE.search(cleaned))
    is_more = bool(_MORE_DETAILS_RE.search(cleaned))
    generic_topic = _infer_generic_topic(cleaned)
    attr_topics = _attribute_topic_compatibility(cleaned)
    anchor_topic = current_topic or (_infer_topic_from_name(anchor_product) if anchor_product else None)
    topic_shifted = (
        generic_topic is not None
        and anchor_topic is not None
        and generic_topic != anchor_topic
    )
    attr_domain_mismatch = (
        attr_topics is not None
        and anchor_topic is not None
        and anchor_topic not in attr_topics
    )
    is_standalone_subject = bool(_STANDALONE_SUBJECT_RE.search(cleaned))
    is_short_attr = (
        len(cleaned.split()) <= 8
        and explicit_product is None
        and not topic_shifted
        and not attr_domain_mismatch
        and not is_standalone_subject
        and bool(_ELLIPTICAL_ATTRIBUTE_RE.search(cleaned))
    )
    if not has_ref and not is_more and not is_correction and (topic_shifted or attr_domain_mismatch or is_standalone_subject):
        inferred = generic_topic or (next(iter(attr_topics)) if attr_topics and len(attr_topics) == 1 else topic)
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=False,
            inferred_topic=inferred,
            inferred_product=None,
            confidence=0.85,
        )
    if not (has_ref or is_more or is_short_attr or is_correction):
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.RESOLVED,
            inferred_topic=generic_topic or topic,
            inferred_product=explicit_product,
            confidence=1.0,
        )

    if not anchor_product:
        # If multiple options were just presented, do NOT silently pick the first one!
        if len(options) >= 2:
            return FollowupResolution(
                resolved_query=cleaned,
                status=ResolutionStatus.AMBIGUOUS,
                ambiguous=True,
                ambiguity_reason="multiple_matches",
                available_options=option_names,
                confidence=0.3,
            )
        if has_ref or is_more or is_correction:
            return FollowupResolution(
                resolved_query=cleaned,
                status=ResolutionStatus.AMBIGUOUS,
                ambiguous=True,
                ambiguity_reason="no_anchor",
                confidence=0.2,
            )
        return FollowupResolution(
            resolved_query=cleaned,
            status=ResolutionStatus.RESOLVED,
            inferred_topic=topic,
            inferred_product=explicit_product,
            confidence=0.9,
        )

    if is_more:
        rewritten = f"Tell me more about {anchor_product}"
    else:
        rewritten = f"{cleaned} (regarding {anchor_product})"
    safe_rewritten = _clean_safe_query(rewritten) or cleaned
    return FollowupResolution(
        resolved_query=safe_rewritten,
        status=ResolutionStatus.RESOLVED,
        was_rewritten=True,
        inferred_topic=current_topic,
        inferred_product=anchor_product,
        confidence=0.92,
    )


def apply_contextual_rate_defaults(
    state: ConversationState,
    incoming_entities: dict[str, Any],
    transcript: str,
) -> dict[str, Any]:
    """Carry forward active rate_product (e.g. fixed_deposit) for short period follow-ups."""
    merged = dict(incoming_entities)
    if merged.get("rate_product"):
        return merged
    active_rate_product = (
        state.dialogue_context.attributes.get("rate_product")
        or state.active_context_entities.get("rate_product")
    )
    has_tenure = bool(merged.get("tenure_months") or merged.get("tenure_days"))
    has_senior = isinstance(merged.get("senior_citizen"), bool)
    has_loan_type = isinstance(merged.get("loan_type"), str) and bool(merged.get("loan_type"))
    if isinstance(active_rate_product, str) and active_rate_product.strip():
        if active_rate_product in {"fixed_deposit", "nre_fd", "nro_fd"} and (has_tenure or has_senior):
            merged["rate_product"] = active_rate_product
        elif active_rate_product == "loan" and has_loan_type:
            merged["rate_product"] = "loan"
        elif _RATE_WORD_RE.search(transcript) and not extract_product_from_text(transcript)[1]:
            merged["rate_product"] = active_rate_product
    return merged


def _validated_option_references(
    raw_refs: Sequence[str],
    *,
    transcript: str,
    state: ConversationState,
) -> list[str]:
    """Keep only product references backed by dialogue context or the current transcript."""
    ctx = state.dialogue_context
    known_context_map: dict[str, str] = {}
    for opt in _ensure_context_options(state):
        known_context_map[opt.name.lower()] = opt.name
    for comp_name in ctx.comparison_set[:_MAX_COMPARISON_SET]:
        if isinstance(comp_name, str) and comp_name.strip():
            known_context_map.setdefault(comp_name.strip().lower(), comp_name.strip())
    for active in (ctx.active_product, state.active_product):
        if isinstance(active, str) and active.strip():
            known_context_map.setdefault(active.strip().lower(), active.strip())

    transcript_lower = transcript.lower()
    explicit_in_transcript = {name.lower(): name for _, name in extract_all_products_from_text(transcript)}

    validated: list[str] = []
    seen: set[str] = set()
    for raw in raw_refs[:_MAX_COMPARISON_SET]:
        cleaned = _clean_safe_query(raw)
        if not cleaned or len(cleaned) > 80:
            continue
        low = cleaned.lower()
        canonical: str | None = None
        if low in known_context_map:
            canonical = known_context_map[low]
        elif low in explicit_in_transcript:
            canonical = explicit_in_transcript[low]
        elif len(low) >= 4 and re.search(rf"(?<!\w){re.escape(low)}(?!\w)", transcript_lower):
            canonical = cleaned
        else:
            # Match distinctive core tokens only when present in the transcript itself.
            for exp_low, exp_name in explicit_in_transcript.items():
                if low == exp_low or (_core_tokens(cleaned) and _core_tokens(cleaned) == _core_tokens(exp_name)):
                    canonical = exp_name
                    break
        if canonical and canonical.lower() not in seen:
            seen.add(canonical.lower())
            validated.append(canonical)
    return validated


_NON_DESCRIPTOR_MODIFIERS = frozenset(
    {
        "other", "first", "second", "third", "fourth", "last", "next", "previous",
        "this", "that", "same", "new", "old", "main", "your", "my", "our", "any",
        "some", "each", "every", "both", "all", "above", "below", "listed",
        "mentioned", "best", "better", "cheaper", "cheapest", "lower", "lowest",
        "higher", "highest", "savings", "current", "salary", "credit", "debit",
        "prepaid", "fixed", "recurring", "term", "personal", "home", "housing",
        "gold", "car", "auto", "vehicle", "education", "educational", "business",
        "au", "bank", "account", "card", "loan", "deposit", "option", "plan",
        "one", "which", "what", "about", "tell", "the", "a", "an", "for",
    }
)
_MODIFIER_REF_RE = re.compile(
    r"\bthe\s+([a-z][a-z\-]{2,24})\s+(?:one|option|account|card|deposit|loan|plan)\b",
    re.I,
)


def _strip_product_mentions(text: str, product_name: str | None) -> str:
    """Remove occurrences of ``product_name`` and its core tokens so self-words don't skew checks."""
    cleaned = text
    if product_name:
        cleaned = re.sub(re.escape(product_name), " ", cleaned, flags=re.I)
        for token in _core_tokens(product_name):
            if len(token) >= 4:
                cleaned = re.sub(rf"(?<!\w){re.escape(token)}(?!\w)", " ", cleaned, flags=re.I)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_domain_mismatch(
    *,
    transcript: str,
    resolved_query: str | None,
    anchor_product: str | None,
    anchor_topic: str | None,
) -> tuple[bool, str | None]:
    """Detect cross-domain topic shifts across languages using transcript and resolved query.

    Returns ``(is_mismatch, inferred_new_topic)``. Skips utterances containing an explicit
    pronoun, ordinal, correction, or continuation cue pointing back to the anchor.
    """
    if not anchor_topic:
        return False, None
    if (
        _PRONOUN_OR_REF_RE.search(transcript)
        or _PLURAL_PRONOUN_RE.search(transcript)
        or _ORDINAL_RE.search(transcript)
        or _CORRECTION_RE.search(transcript)
        or _MORE_DETAILS_RE.search(transcript)
    ):
        return False, None
    if anchor_product:
        anchor_cores = _core_tokens(anchor_product)
        tx_lower = transcript.lower()
        if anchor_product.lower() in tx_lower or (
            anchor_cores
            and any(len(t) >= 4 and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", tx_lower) for t in anchor_cores)
        ):
            return False, None

    candidates = [transcript]
    if resolved_query:
        stripped = _strip_product_mentions(resolved_query, anchor_product)
        if stripped:
            candidates.append(stripped)

    for candidate in candidates:
        generic_topic = _infer_generic_topic(candidate)
        if generic_topic is not None and generic_topic != anchor_topic:
            return True, generic_topic
        attr_topics = _attribute_topic_compatibility(candidate)
        if attr_topics is not None and anchor_topic not in attr_topics:
            inferred = next(iter(attr_topics)) if len(attr_topics) == 1 else None
            return True, inferred
        if _STANDALONE_SUBJECT_RE.search(candidate):
            return True, None
    return False, None


def _extract_unverified_descriptor_modifier(
    transcript: str,
    options: Sequence[MentionedOption],
) -> str | None:
    """Detect an unsupported modifier qualifier (e.g., 'the X account') over active options."""
    if len(options) < 2:
        return None
    # Prefer the caller's actual spoken modifier first so clarification never substitutes
    # an unrelated synonym bucket (e.g., echoing "kids" for "student" or "salary" for "corporate").
    for match in _MODIFIER_REF_RE.finditer(transcript):
        mod = match.group(1).strip().lower()
        if mod in _NON_DESCRIPTOR_MODIFIERS:
            continue
        evidenced = any(
            mod in opt.name.lower() or any(mod in d.lower() for d in opt.descriptors)
            for opt in options
        )
        if not evidenced:
            return mod
    # Fallback to structured descriptor tags for non-English or indirect phrasings.
    requested = _extract_requested_descriptors(transcript)
    for tag in requested:
        if not any(tag in opt.descriptors for opt in options):
            return tag.replace("_", " ")
    return None


def build_resolution_from_semantic(
    transcript: str,
    semantic: SemanticContextHints | None,
    state: ConversationState,
) -> FollowupResolution | None:
    """Convert validated NLU ``SemanticContextHints`` into ``FollowupResolution``.

    Returns ``None`` when semantic hints are missing or fail validation so the caller
    falls back cleanly to deterministic ``resolve_followup_query()``.
    """
    if semantic is None:
        return None
    from app.nlu.schemas import ReferenceStatus

    safe_transcript = _clean_safe_query(transcript) or ""
    if not safe_transcript:
        return None

    if semantic.is_incomplete_fragment:
        return FollowupResolution(
            resolved_query=safe_transcript,
            status=ResolutionStatus.UNRESOLVED,
            incomplete_fragment=True,
            confidence=0.2,
        )

    options = _ensure_context_options(state)
    option_names = tuple(o.name for o in options)
    ctx = state.dialogue_context
    comparison_names = tuple(ctx.comparison_set[:_MAX_COMPARISON_SET]) or option_names[:_MAX_COMPARISON_SET]
    anchor_product = ctx.active_product or state.active_product
    current_topic = ctx.topic or state.current_topic
    anchor_topic = current_topic or (_infer_topic_from_name(anchor_product) if anchor_product else None)

    raw_desc = semantic.requested_descriptor
    safe_descriptor: str | None = None
    if isinstance(raw_desc, str) and raw_desc.strip():
        cleaned_desc = _clean_safe_query(raw_desc)
        if cleaned_desc and len(cleaned_desc) <= 60 and not contains_explicit_credential(cleaned_desc):
            safe_descriptor = cleaned_desc

    validated_refs = _validated_option_references(
        semantic.referenced_options,
        transcript=safe_transcript,
        state=state,
    )
    # If the model claimed a RESOLVED reference to specific options and NONE passed validation
    # (e.g., hallucinated product name), reject and fall back deterministically.
    if (
        semantic.reference_status is ReferenceStatus.RESOLVED
        and semantic.referenced_options
        and not validated_refs
    ):
        return None

    if semantic.reference_status in {ReferenceStatus.AMBIGUOUS, ReferenceStatus.UNRESOLVED}:
        if semantic.is_correction and anchor_product and len(options) >= 2:
            remaining = [o.name for o in options if o.name.lower() != anchor_product.lower()]
            if len(remaining) == 1:
                chosen = remaining[0]
                safe_resolved_corr = _clean_safe_query(semantic.resolved_query) if semantic.resolved_query else None
                final_corr_query = safe_resolved_corr or f"Tell me about {chosen}"
                return FollowupResolution(
                    resolved_query=final_corr_query[:300],
                    status=ResolutionStatus.RESOLVED,
                    was_rewritten=True,
                    inferred_topic=_infer_topic_from_name(chosen) or current_topic,
                    inferred_product=chosen,
                    confidence=0.92,
                )
            available = tuple(remaining) if remaining else option_names
            return FollowupResolution(
                resolved_query=safe_transcript,
                status=ResolutionStatus.AMBIGUOUS,
                ambiguous=True,
                ambiguity_reason="ambiguous_correction",
                requested_descriptor=safe_descriptor,
                available_options=available,
                confidence=0.3,
            )
        available = tuple(validated_refs) if validated_refs else option_names
        if safe_descriptor and available:
            reason = "descriptor_unverified"
        elif semantic.is_correction and len(available) >= 2:
            reason = "ambiguous_correction"
        elif len(available) >= 2:
            reason = "multiple_matches"
        else:
            reason = "no_anchor"
        return FollowupResolution(
            resolved_query=safe_transcript,
            status=ResolutionStatus.AMBIGUOUS,
            ambiguous=True,
            ambiguity_reason=reason,
            requested_descriptor=safe_descriptor,
            available_options=available,
            confidence=0.3,
        )

    # Consume semantic.is_correction even when reference_status was NONE or lacked refs.
    if semantic.is_correction and not (semantic.reference_status is ReferenceStatus.RESOLVED and validated_refs):
        if anchor_product and len(options) >= 2:
            remaining = [o.name for o in options if o.name.lower() != anchor_product.lower()]
            if len(remaining) == 1:
                chosen = remaining[0]
                safe_resolved_corr = _clean_safe_query(semantic.resolved_query) if semantic.resolved_query else None
                final_corr_query = safe_resolved_corr or f"Tell me about {chosen}"
                return FollowupResolution(
                    resolved_query=final_corr_query[:300],
                    status=ResolutionStatus.RESOLVED,
                    was_rewritten=True,
                    inferred_topic=_infer_topic_from_name(chosen) or current_topic,
                    inferred_product=chosen,
                    confidence=0.92,
                )
            if len(remaining) >= 2:
                return FollowupResolution(
                    resolved_query=safe_transcript,
                    status=ResolutionStatus.AMBIGUOUS,
                    ambiguous=True,
                    ambiguity_reason="ambiguous_correction",
                    available_options=tuple(remaining),
                    confidence=0.3,
                )
        if len(options) >= 2:
            return FollowupResolution(
                resolved_query=safe_transcript,
                status=ResolutionStatus.AMBIGUOUS,
                ambiguous=True,
                ambiguity_reason="ambiguous_correction",
                available_options=option_names,
                confidence=0.3,
            )

    safe_resolved = _clean_safe_query(semantic.resolved_query) if semantic.resolved_query else None
    if safe_resolved and len(safe_resolved) > 300:
        safe_resolved = safe_resolved[:300].strip()
    safe_english = (
        _clean_safe_query(semantic.english_retrieval_query)
        if semantic.english_retrieval_query
        else None
    )
    if safe_english and len(safe_english) > 300:
        safe_english = safe_english[:300].strip()

    # On a standalone topic switch, never allow stale active_product injection into resolved_query.
    if semantic.is_topic_switch and not semantic.is_comparison:
        unverified_mod = (
            _extract_unverified_descriptor_modifier(safe_transcript, options)
            if not extract_product_from_text(safe_transcript)[1]
            else None
        )
        if unverified_mod is not None:
            return FollowupResolution(
                resolved_query=safe_transcript,
                status=ResolutionStatus.AMBIGUOUS,
                ambiguous=True,
                ambiguity_reason="descriptor_unverified",
                requested_descriptor=safe_descriptor or unverified_mod,
                available_options=option_names,
                confidence=0.3,
            )
        if (
            safe_resolved
            and anchor_product
            and anchor_product.lower() in safe_resolved.lower()
            and anchor_product.lower() not in safe_transcript.lower()
        ):
            safe_resolved = None
        if (
            safe_english
            and anchor_product
            and anchor_product.lower() in safe_english.lower()
            and anchor_product.lower() not in safe_transcript.lower()
        ):
            safe_english = None
        final_query = safe_resolved or safe_transcript
        tx_topic, tx_explicit_product = extract_product_from_text(safe_transcript)
        inferred_topic = tx_topic or _infer_generic_topic(final_query)
        inferred_product = (
            validated_refs[0]
            if len(validated_refs) == 1
            and (
                semantic.reference_status is ReferenceStatus.RESOLVED
                or validated_refs[0].lower() not in {o.name.lower() for o in options}
            )
            else (tx_explicit_product if is_specific_product(tx_explicit_product) else None)
        )
        return FollowupResolution(
            resolved_query=final_query,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=(final_query != safe_transcript),
            inferred_topic=inferred_topic,
            inferred_product=inferred_product,
            confidence=0.92,
            english_retrieval_query=safe_english,
        )

    if semantic.is_comparison:
        comp_opts_list = list(validated_refs[:_MAX_COMPARISON_SET])
        if len(comp_opts_list) < 2:
            # General fallback: extract explicit product names directly from transcript
            # (or only known/transcript-backed products from resolved_query).
            tx_products = [name for _, name in extract_all_products_from_text(safe_transcript)]
            if len(tx_products) >= 2:
                comp_opts_list = tx_products[:_MAX_COMPARISON_SET]
            elif len(comparison_names) >= 2 and not tx_products:
                comp_opts_list = list(comparison_names[:_MAX_COMPARISON_SET])
        if len(comp_opts_list) < 2:
            return None
        comp_opts = tuple(comp_opts_list[:_MAX_COMPARISON_SET])
        final_query = safe_resolved or safe_transcript
        return FollowupResolution(
            resolved_query=final_query,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=(final_query != safe_transcript),
            is_comparison=True,
            comparison_options=comp_opts,
            available_options=comp_opts,
            inferred_topic=_infer_topic_from_name(comp_opts[0]) or current_topic,
            confidence=0.95,
            english_retrieval_query=safe_english,
        )

    if semantic.reference_status is ReferenceStatus.RESOLVED and validated_refs:
        if len(validated_refs) == 1:
            target_product = validated_refs[0]
            target_topic = _infer_topic_from_name(target_product) or anchor_topic
            # Deterministic cross-domain topic-switch guardrail (works across EN/HI/Hinglish/ML
            # because it checks both original transcript and product-stripped resolved_query).
            is_mismatch, new_topic = _detect_domain_mismatch(
                transcript=safe_transcript,
                resolved_query=safe_resolved,
                anchor_product=target_product,
                anchor_topic=target_topic,
            )
            if is_mismatch:
                return FollowupResolution(
                    resolved_query=safe_transcript,
                    status=ResolutionStatus.RESOLVED,
                    was_rewritten=False,
                    inferred_topic=new_topic,
                    inferred_product=None,
                    confidence=0.88,
                )
            final_query = safe_resolved or safe_transcript
            return FollowupResolution(
                resolved_query=final_query,
                status=ResolutionStatus.RESOLVED,
                was_rewritten=(final_query != safe_transcript),
                inferred_topic=target_topic,
                inferred_product=target_product,
                confidence=0.95,
                english_retrieval_query=safe_english,
            )
        comp_opts = tuple(validated_refs[:_MAX_COMPARISON_SET])
        final_query = safe_resolved or safe_transcript
        return FollowupResolution(
            resolved_query=final_query,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=(final_query != safe_transcript),
            is_comparison=True,
            comparison_options=comp_opts,
            available_options=comp_opts,
            inferred_topic=_infer_topic_from_name(comp_opts[0]) or current_topic,
            confidence=0.92,
            english_retrieval_query=safe_english,
        )

    # Standalone NONE turn: never attach unrelated prior options or hallucinated products,
    # and catch unsupported descriptive qualifiers over an active multi-option list.
    if semantic.reference_status is ReferenceStatus.NONE:
        topic, explicit_product = extract_product_from_text(safe_transcript)
        if not is_specific_product(explicit_product):
            unverified_mod = (
                _extract_unverified_descriptor_modifier(safe_transcript, options)
                if explicit_product is None
                else None
            )
            if unverified_mod is not None:
                return FollowupResolution(
                    resolved_query=safe_transcript,
                    status=ResolutionStatus.AMBIGUOUS,
                    ambiguous=True,
                    ambiguity_reason="descriptor_unverified",
                    requested_descriptor=safe_descriptor or unverified_mod,
                    available_options=option_names,
                    confidence=0.3,
                )
        final_query = safe_resolved or safe_transcript
        if (
            final_query != safe_transcript
            and anchor_product
            and anchor_product.lower() in final_query.lower()
            and anchor_product.lower() not in safe_transcript.lower()
        ):
            final_query = safe_transcript
        if (
            safe_english
            and anchor_product
            and anchor_product.lower() in safe_english.lower()
            and anchor_product.lower() not in safe_transcript.lower()
        ):
            safe_english = None
        return FollowupResolution(
            resolved_query=final_query,
            status=ResolutionStatus.RESOLVED,
            was_rewritten=(final_query != safe_transcript),
            inferred_topic=topic or _infer_generic_topic(safe_transcript),
            inferred_product=explicit_product if is_specific_product(explicit_product) else None,
            confidence=0.95,
            english_retrieval_query=safe_english,
        )

    return None


def record_kb_turn_context_from_metadata(
    state: ConversationState,
    *,
    resolved_query: str,
    mentioned_options: Sequence[GroundedOptionMetadata],
    inferred_topic: str | None = None,
    inferred_product: str | None = None,
    is_comparison: bool = False,
) -> bool:
    """Update ``DialogueContext`` from validated KB generation metadata.

    Returns ``True`` when metadata was applied; ``False`` when empty so caller can
    fall back to deterministic ``record_kb_turn_context()``.
    """
    if not mentioned_options:
        return False
    from app.state.conversation_state import MentionedOption as _MentionedOption

    ctx = state.dialogue_context
    options: list[_MentionedOption] = []
    for order_idx, item in enumerate(mentioned_options[:_MAX_MENTIONED_OPTIONS]):
        safe_name = _clean_safe_query(item.name)
        if not safe_name or not is_specific_product(safe_name):
            continue
        options.append(
            _MentionedOption(
                name=safe_name[:80],
                topic=_infer_topic_from_name(safe_name),
                source_order=order_idx,
                descriptors=tuple(item.descriptors[:8]),
            )
        )
    if not options:
        return False

    topic = inferred_topic or options[0].topic
    if topic and topic != ctx.topic:
        ctx.attributes = {}
        ctx.comparison_set = []
        ctx.mentioned_options = []
        ctx.active_product = None
        ctx.last_answer_was_list = False
        ctx.topic = topic

    safe_q = _clean_safe_query(resolved_query)
    if safe_q:
        ctx.last_resolved_question = safe_q[:300]

    if len(options) >= 2:
        existing_names = {o.name.lower() for o in ctx.mentioned_options}
        is_drilldown_into_existing = (
            not is_comparison
            and is_specific_product(inferred_product)
            and (inferred_product or "").lower() in existing_names
            and len(ctx.mentioned_options) >= 2
        )
        if is_drilldown_into_existing:
            ctx.active_product = inferred_product
        else:
            ctx.mentioned_options = options
            ctx.comparison_set = [opt.name for opt in options][:_MAX_COMPARISON_SET]
            ctx.last_answer_was_list = True
            if is_specific_product(inferred_product) and not is_comparison:
                ctx.active_product = inferred_product
            else:
                ctx.active_product = None
        ctx.context_confidence = 0.95
        ctx.ambiguity_reason = None
    else:
        single = options[0]
        existing_names = {o.name.lower() for o in ctx.mentioned_options}
        target_in_existing = (
            is_specific_product(inferred_product)
            and (inferred_product or "").lower() in existing_names
            and len(ctx.mentioned_options) >= 2
        )
        if target_in_existing:
            ctx.active_product = inferred_product
        else:
            ctx.active_product = single.name
            if not is_specific_product(inferred_product) or single.name.lower() == (inferred_product or "").lower():
                if len(ctx.mentioned_options) < 2 or single.name.lower() not in existing_names:
                    ctx.mentioned_options = options
                    ctx.comparison_set = []
                    ctx.last_answer_was_list = False
        ctx.context_confidence = 1.0
        ctx.ambiguity_reason = None

    _sync_legacy_context_fields(state)
    return True
