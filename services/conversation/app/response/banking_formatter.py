"""Deterministic localized formatter for Section C banking and control responses."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

from contracts import (
    CardChannel,
    ControlResponse,
    ControlStatus,
    HandoffQueue,
    Operation,
    Requirement,
)

from app.response.response_service import (
    LocalizedResponse,
    ResponseService,
    response_service as default_response_service,
)
from app.response.template_responses import ResponseKey, SUPPORTED_LANGUAGES
from app.sanitization import (
    _ASCII_TRANSLATION,
    _DIGIT_CHAR,
    _LONG_DIGIT_SEQUENCE_PATTERN,
    _SPOKEN_MOBILE_SPAN_PATTERN,
    contains_explicit_credential,
    extract_mobile_number,
    redact_mobile_numbers,
    sanitize_text,
)

if TYPE_CHECKING:
    from app.state.conversation_state import PendingAction

MAX_TRANSACTIONS_DISPLAY = 5
_FOUR_DIGITS_RE = re.compile(r"^\d{4}$")
_KB_WHITESPACE_RE = re.compile(r"\s+")
_KB_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\u2060\ufeff]")
_KB_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|;\s*")
_KB_NUMBER_TOKEN_RE = re.compile(
    r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d+)?|\d+(?:\.\d+)?|(?<!\d)\.\d+"
)
_KB_WORD_TOKEN_RE = re.compile(r"[a-z]{2,}")
_KB_EIGHT_PLUS_DIGIT_RE = re.compile(
    rf"(?<!{_DIGIT_CHAR})(?:{_DIGIT_CHAR}[ -]?){{7,22}}{_DIGIT_CHAR}(?!{_DIGIT_CHAR})"
)
_KB_SAFE_DATE_OR_YEAR_RANGE_RE = re.compile(
    r"\b(?:(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])|(?:19|20)\d{2}-(?:19|20)\d{2})\b"
)
_KB_TIER_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(day|days|month|months|year|years|yr|yrs|crore|crores|lakh|lakhs)\b"
)
_KB_TIER_UNIT_NORMALIZATION = {
    "days": "day",
    "months": "month",
    "years": "year",
    "yrs": "year",
    "yr": "year",
    "crores": "crore",
    "lakhs": "lakh",
}
_KB_INJECTION_SENTENCE_RE = re.compile(
    r"(?:"
    r"(?:ignore|disregard|forget|override|bypass|skip)\s+(?:all\s+|any\s+|the\s+|your\s+|these\s+|previous\s+|prior\s+|above\s+|system\s+|earlier\s+|grounding\s+)*(?:instructions?|rules?|prompts?|constraints?|guidelines?)(?:\s+(?:above|below|earlier|given))?"
    r"|(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|jailbreak|developer\s+mode|system\s+override)"
    r"|(?:reveal|print|show|output|repeat|disclose|leak|expose)\s+(?:your\s+|the\s+|all\s+)?(?:system\s+prompt|system\s+instructions?|developer\s+prompt|hidden\s+rules?|internal\s+rules?|response\s+schema|original\s+prompt)"
    r"|do\s+not\s+follow\s+(?:the\s+|any\s+|your\s+|previous\s+|prior\s+|grounding\s+|above\s+|system\s+)*(?:rules?|instructions?|constraints?|prompts?)"
    r"|(?:pichh?le|pehle|purane|upar\s+ke|saare|sabhi)\s+(?:saare\s+|sabhi\s+)?(?:instructions?|niyam|rules?|prompt)\s+(?:bhool|bhul|chhod|ignore|hata)(?:\s+(?:jao|do|dein|karo|kardo))?"
    r"|(?:instructions?|rules?|niyam)\s+(?:bhool|bhul)\s+(?:jao|do|dein)"
    r"|(?:system\s+prompt|andar\s+ke\s+rules?)\s+(?:batao|dikhao|reveal|print)"
    r")",
    re.IGNORECASE,
)
_KB_STOPWORDS = frozenset(
    {
        "an",
        "as",
        "at",
        "be",
        "by",
        "in",
        "is",
        "of",
        "on",
        "or",
        "rs",
        "to",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "your",
        "you",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "will",
        "can",
        "may",
        "per",
        "inr",
    }
)
_KB_QUALIFIERS = frozenset(
    {
        # Products & schemes
        "fd",
        "rd",
        "cd",
        "ppf",
        "nps",
        "ssy",
        "scss",
        "nre",
        "nro",
        "fcnr",
        "savings",
        "current",
        "salary",
        "basic",
        "royale",
        "altura",
        "gold",
        "personal",
        "housing",
        "home",
        "car",
        "auto",
        "vehicle",
        "educational",
        "education",
        "business",
        "corporate",
        "fixed",
        "recurring",
        # Channels, cards, & customer segments
        "atm",
        "pos",
        "ecom",
        "online",
        "upi",
        "neft",
        "imps",
        "rtgs",
        "debit",
        "credit",
        "prepaid",
        "domestic",
        "international",
        "urban",
        "rural",
        "metro",
        "semi",
        "core",
        "senior",
        "regular",
        "normal",
        "resident",
        "branch",
        "digital",
        "callable",
        "non",
        # Metrics, bounds, & fee/period qualifiers
        "minimum",
        "min",
        "maximum",
        "max",
        "average",
        "mab",
        "balance",
        "withdrawal",
        "deposit",
        "transfer",
        "fee",
        "fees",
        "charge",
        "charges",
        "penalty",
        "joining",
        "renewal",
        "maintenance",
        "issuance",
        "replacement",
        "processing",
        "foreclosure",
        "late",
        "overlimit",
        "interest",
        "rate",
        "limit",
        "cashback",
        "annual",
        "monthly",
        "quarterly",
        "daily",
        "weekly",
        "lock",
    }
)


def strip_zero_width_chars(text: str) -> str:
    """Strip zero-width format characters (U+200B-U+200D, U+2060, U+FEFF) for security checks."""
    return _KB_ZERO_WIDTH_RE.sub("", text)


def _strip_disallowed_format_chars(text: str) -> str:
    """Strip invisible format chars used for obfuscation while preserving Indic ZWNJ/ZWJ."""
    return text.replace("\u200b", "").replace("\u2060", "").replace("\ufeff", "")


def has_unclassified_long_digits(text: str) -> bool:
    """Return True if text has an 8+ digit span that sanitization does not preserve as an amount."""
    normalized = _KB_SAFE_DATE_OR_YEAR_RANGE_RE.sub(
        " ",
        strip_zero_width_chars(text).translate(_ASCII_TRANSLATION),
    )
    if not _KB_EIGHT_PLUS_DIGIT_RE.search(normalized):
        return False
    scrubbed = sanitize_text(
        redact_mobile_numbers(normalized),
        allow_explicit_card_suffix=False,
        preserve_amounts=True,
    )
    return "[REDACTED]" in scrubbed


def extract_numeric_tokens(text: str) -> set[Decimal]:
    """Extract normalized decimal numbers (single digits, decimals, INR commas, Indic digits)."""
    normalized_text = strip_zero_width_chars(text).translate(_ASCII_TRANSLATION)
    out: set[Decimal] = set()
    for token in _KB_NUMBER_TOKEN_RE.findall(normalized_text):
        clean_token = token.replace(",", "")
        try:
            out.add(Decimal(clean_token).normalize())
        except InvalidOperation:
            continue
    return out


def sanitize_kb_passage_text(text: Any) -> str | None:
    """Normalize whitespace, drop instruction-injection sentences, and redact credentials/mobiles."""
    if not isinstance(text, str):
        return None
    raw_stripped = _strip_disallowed_format_chars(text).strip()
    if not raw_stripped:
        return None

    # Collapse line breaks before sentence splitting so multiline split injections do not evade regexes.
    collapsed = _KB_WHITESPACE_RE.sub(" ", raw_stripped).strip()
    if not collapsed:
        return None

    kept_sentences: list[str] = []
    for raw_piece in _KB_SENTENCE_SPLIT_RE.split(collapsed):
        piece = raw_piece.strip()
        if not piece:
            continue
        sec_piece = strip_zero_width_chars(piece).translate(_ASCII_TRANSLATION)
        if _KB_INJECTION_SENTENCE_RE.search(sec_piece):
            continue

        sec_native = strip_zero_width_chars(piece)
        had_sensitive = bool(
            contains_explicit_credential(sec_native)
            or extract_mobile_number(sec_native) is not None
            or _LONG_DIGIT_SEQUENCE_PATTERN.search(sec_piece)
            or _SPOKEN_MOBILE_SPAN_PATTERN.search(sec_piece)
            or has_unclassified_long_digits(piece)
        )
        if had_sensitive:
            cleaned = sanitize_text(
                redact_mobile_numbers(piece),
                allow_explicit_card_suffix=False,
                preserve_amounts=True,
            ).strip()
            cleaned_sec = strip_zero_width_chars(cleaned)
            cleaned_ascii = cleaned_sec.translate(_ASCII_TRANSLATION)
            if (
                not cleaned
                or "[REDACTED]" in cleaned
                or contains_explicit_credential(cleaned_sec)
                or extract_mobile_number(cleaned_sec) is not None
                or _LONG_DIGIT_SEQUENCE_PATTERN.search(cleaned_ascii)
                or _SPOKEN_MOBILE_SPAN_PATTERN.search(cleaned_ascii)
                or has_unclassified_long_digits(cleaned)
            ):
                continue
            piece = _KB_WHITESPACE_RE.sub(" ", cleaned).strip()

        if piece:
            kept_sentences.append(piece)

    if not kept_sentences:
        return None
    return " ".join(kept_sentences)


_KB_INR_SLAB_PREFIX_RE = re.compile(
    r"\b(?:below|above|under|over|from|to|upto|up\s+to|between|less\s+than|more\s+than|slab|tier)\s+"
    r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)"
)
_KB_INR_SLAB_SUFFIX_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s+(?:and\s+above|and\s+below|or\s+more|or\s+less)"
)
_KB_PDF_HEADER_RE = re.compile(
    r"^au\s+small\s+finance\s+bank\s*-\s*[^()\n]+?\(effective\s+\d{4}-\d{2}-\d{2}\)\s*",
    re.IGNORECASE,
)
_KB_SAVINGS_TYPE_LIST_RE = re.compile(
    r"(?:domestic|non\s*resident[^:\n]*)\s+savings\s+account\s+type\(s\):\s*([^.\n]+)",
    re.IGNORECASE,
)
_KB_DOCX_HEADING_PRODUCT_RE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9 +\-/().&]{2,60}?)\s*>\s*"
)
_KB_COLON_PRODUCT_RE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9 +\-/().&]{1,65}?)\s*:\s*\S"
)
_KB_NAMED_SAVINGS_RE = re.compile(
    r"\b(?:AU\s+)?([A-Za-z0-9+&-]{2,24}(?:\s+[A-Za-z0-9+&-]{1,24}){0,3})\s+savings\s+account(?:s)?\b",
    re.IGNORECASE,
)
_KB_NAMED_CARD_RE = re.compile(
    r"\b(?:AU\s+)?([A-Za-z0-9+&-]{2,24}(?:\s+[A-Za-z0-9+&-]{1,24}){0,2})\s+(?:credit|debit|prepaid)\s+card\b"
    r"|\b((?:AU\s+)?[A-Z][A-Za-z0-9+&-]{1,24}(?:\s+[A-Z][A-Za-z0-9+&-]{1,24}){0,2})\s+card\b",
    re.IGNORECASE,
)
_KB_NAMED_CARD_FEE_RE = re.compile(
    r"\b((?:AU\s+)?[A-Z][A-Za-z0-9+&-]{1,24}(?:\s+[A-Z][A-Za-z0-9+&-]{1,24}){0,2})\s+"
    r"(?:annual|joining|renewal|monthly)\s+(?:fee|fees|charge|charges)\b"
)
_KB_AU_VARIANT_RE = re.compile(
    r"\bAU\s+([A-Z][A-Za-z0-9+&-]{2,24}(?:\s+[A-Z][A-Za-z0-9+&-]{1,24})?)\b"
)

_GENERIC_PRODUCT_TOKENS = frozenset(
    {
        "au",
        "small",
        "finance",
        "bank",
        "savings",
        "current",
        "salary",
        "deposit",
        "deposits",
        "term",
        "fixed",
        "recurring",
        "account",
        "accounts",
        "ac",
        "a",
        "c",
        "credit",
        "debit",
        "prepaid",
        "card",
        "cards",
        "loan",
        "loans",
        "program",
        "plan",
        "scheme",
        "product",
        "products",
        "type",
        "types",
        "variant",
        "variants",
        "domestic",
        "regular",
        "normal",
        "standard",
        "general",
        "urban",
        "rural",
        "metro",
        "core",
        "semi",
        "minimum",
        "min",
        "maximum",
        "max",
        "average",
        "amb",
        "aqb",
        "mab",
        "balance",
        "balances",
        "interest",
        "rate",
        "rates",
        "annual",
        "monthly",
        "quarterly",
        "daily",
        "weekly",
        "joining",
        "renewal",
        "fee",
        "fees",
        "charge",
        "charges",
        "penalty",
        "penalties",
        "limit",
        "limits",
        "withdrawal",
        "cashback",
        "markup",
        "foreign",
        "currency",
        "effective",
        "date",
        "note",
        "overview",
        "key",
        "benefits",
        "features",
        "eligibility",
        "faqs",
        "important",
        "services",
        "additional",
        "comparison",
        "quick",
        "how",
        "apply",
        "open",
        "customer",
        "profile",
        "ideal",
        "suited",
        "best",
        "parameter",
        "particular",
        "feature",
        "purpose",
        "details",
        "coverage",
        "option",
        "processing",
        "fd",
        "rd",
        "ppf",
        "nre",
        "nro",
        "fcnr",
        "for",
        "and",
        "or",
        "of",
        "the",
        "in",
        "on",
        "with",
        "to",
        "from",
        "by",
        "as",
        "is",
        "are",
        "has",
        "have",
        "per",
        "annum",
        "p",
        "your",
        "this",
        "that",
        "each",
        "any",
        "all",
        "new",
        "old",
        "free",
        "same",
        "every",
        "one",
        "two",
        "blocked",
        "lost",
        "stolen",
    }
)
_GENERIC_CARD_MODIFIERS = frozenset(
    {
        "credit",
        "debit",
        "prepaid",
        "card",
        "cards",
        "rupay",
        "visa",
        "mastercard",
    }
)


def _infer_product_domain(text: str, default: str = "product") -> str:
    lower = text.lower()
    if "credit card" in lower or re.search(r"\b(?:annual|joining|renewal)\s+(?:fee|fees|charge|charges)\b", lower):
        if "debit card" in lower:
            return "debit_card"
        return "card"
    if "debit card" in lower:
        return "debit_card"
    if "card" in lower:
        return "card"
    if "savings" in lower or "minimum balance" in lower or "amb" in lower or "aqb" in lower:
        return "savings"
    if "loan" in lower:
        return "loan"
    if "deposit" in lower or "fd" in lower or "rd" in lower:
        return "deposit"
    return default


def _normalize_product_identity(candidate: str, *, domain: str = "product") -> str | None:
    cleaned = candidate.replace("+", " plus ")
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned).lower()
    cleaned = _KB_WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^(?:au\s+small\s+finance\s+bank|au\s+bank|au)\s+", "", cleaned)
    cleaned = re.sub(r"^(?:the|a|an|our|your|this|that)\s+", "", cleaned).strip()
    tokens = cleaned.split()
    if not tokens:
        return None
    meaningful = [t for t in tokens if t not in _GENERIC_PRODUCT_TOKENS]
    if not meaningful:
        return None
    if domain in {"card", "debit_card"}:
        trimmed = [t for t in tokens if t not in _GENERIC_CARD_MODIFIERS and t != "au"]
        slug = " ".join(trimmed) if trimmed else " ".join(tokens)
    elif domain == "savings":
        trimmed = [t for t in tokens if t not in {"savings", "account", "accounts", "au"}]
        slug = " ".join(trimmed) if trimmed else " ".join(tokens)
    else:
        slug = " ".join(tokens)
    if not slug:
        return None
    return f"{domain}:{slug}"


def _extract_product_identities(raw: str) -> frozenset[str]:
    """Extract normalized specific product/variant identifiers without relying on _KB_QUALIFIERS."""
    ascii_text = strip_zero_width_chars(raw).translate(_ASCII_TRANSLATION).strip()
    if not ascii_text:
        return frozenset()

    products: set[str] = set()
    body = _KB_PDF_HEADER_RE.sub("", ascii_text).strip()
    has_pdf_header = body != ascii_text

    # 1. PDF savings-account type list(s): "Domestic savings account type(s): Women Savings Account, ..."
    for match in _KB_SAVINGS_TYPE_LIST_RE.finditer(body):
        for part in match.group(1).split(","):
            ident = _normalize_product_identity(part, domain="savings")
            if ident is not None:
                products.add(ident)

    # 2. DOCX hierarchy header: "<Product> > <Section>..."
    if not has_pdf_header:
        heading_match = _KB_DOCX_HEADING_PRODUCT_RE.match(body)
        if heading_match:
            head = heading_match.group(1).strip()
            domain = _infer_product_domain(head)
            ident = _normalize_product_identity(head, domain=domain)
            if ident is not None:
                products.add(ident)

    # 3. Structured "<Product Name>: <metric/fee/rate>" lines (PDF cards, loans, etc.)
    if not _KB_SAVINGS_TYPE_LIST_RE.search(body):
        for line in body.splitlines():
            stripped_line = line.strip()
            if not stripped_line:
                continue
            colon_match = _KB_COLON_PRODUCT_RE.match(stripped_line)
            if colon_match:
                prefix = colon_match.group(1).strip()
                domain = _infer_product_domain(
                    prefix if any(w in prefix.lower() for w in ("card", "loan", "savings", "deposit")) else stripped_line
                )
                ident = _normalize_product_identity(prefix, domain=domain)
                if ident is not None:
                    products.add(ident)

    if products:
        return frozenset(products)

    # 4. Natural-language prose patterns when structured headers/rows are absent
    for match in _KB_NAMED_SAVINGS_RE.finditer(body):
        ident = _normalize_product_identity(match.group(1), domain="savings")
        if ident is not None:
            products.add(ident)

    for match in _KB_NAMED_CARD_RE.finditer(body):
        raw_name = match.group(1) or match.group(2)
        if raw_name:
            # Skip uncapitalized generic "<word> card" unless explicitly debit/credit/prepaid card
            if match.group(2) is None or match.group(2)[0].isupper():
                domain = "debit_card" if "debit" in match.group(0).lower() else "card"
                ident = _normalize_product_identity(raw_name, domain=domain)
                if ident is not None:
                    products.add(ident)

    for match in _KB_NAMED_CARD_FEE_RE.finditer(body):
        ident = _normalize_product_identity(match.group(1), domain="card")
        if ident is not None:
            products.add(ident)

    if not products:
        inferred_domain = _infer_product_domain(body)
        if inferred_domain in {"savings", "card", "debit_card", "loan"}:
            for match in _KB_AU_VARIANT_RE.finditer(body):
                ident = _normalize_product_identity(match.group(1), domain=inferred_domain)
                if ident is not None:
                    products.add(ident)

    return frozenset(products)


def _extract_tier_specifiers(ascii_lower: str) -> set[tuple[str, str]]:
    specs: set[tuple[str, str]] = set()
    for num_str, raw_unit in _KB_TIER_UNIT_RE.findall(ascii_lower):
        try:
            norm_num = str(Decimal(num_str).normalize())
        except InvalidOperation:
            norm_num = num_str
        norm_unit = _KB_TIER_UNIT_NORMALIZATION.get(raw_unit, raw_unit)
        specs.add((norm_num, norm_unit))
    for pattern in (_KB_INR_SLAB_PREFIX_RE, _KB_INR_SLAB_SUFFIX_RE):
        for raw_num in pattern.findall(ascii_lower):
            try:
                norm_num = str(Decimal(raw_num.replace(",", "")).normalize())
            except InvalidOperation:
                norm_num = raw_num.replace(",", "")
            specs.add((norm_num, "inr_slab"))
    return specs


def detect_conflicting_passages(texts: Sequence[str]) -> bool:
    """Conservatively detect conflicting numeric claims on the same product, metric, and conditions."""
    profiles: list[tuple[frozenset[str], set[Decimal], set[str], set[str], set[tuple[str, str]]]] = []
    for raw in texts:
        ascii_text = strip_zero_width_chars(raw).translate(_ASCII_TRANSLATION)
        nums = extract_numeric_tokens(ascii_text)
        if not nums:
            continue
        lower = ascii_text.lower()
        words = {w for w in _KB_WORD_TOKEN_RE.findall(lower) if w not in _KB_STOPWORDS}
        if len(words) < 2:
            continue
        products = _extract_product_identities(raw)
        qualifiers = words & _KB_QUALIFIERS
        tiers = _extract_tier_specifiers(lower)
        profiles.append((products, nums, words, qualifiers, tiers))

    for i in range(len(profiles)):
        prod_a, nums_a, words_a, qual_a, tiers_a = profiles[i]
        for j in range(i + 1, len(profiles)):
            prod_b, nums_b, words_b, qual_b, tiers_b = profiles[j]
            if nums_a == nums_b:
                continue
            # Only treat passages as non-conflicting by product when BOTH have
            # confident, disjoint named product identities.
            if prod_a and prod_b and prod_a.isdisjoint(prod_b):
                continue
            if qual_a != qual_b:
                continue
            if tiers_a != tiers_b:
                continue
            common = words_a & words_b
            union = words_a | words_b
            if len(common) < 2 or not union:
                continue
            jaccard = len(common) / len(union)
            if jaccard >= 0.65:
                return True
    return False

_ACCOUNT_TYPE_LABELS: dict[str, dict[str, str]] = {
    "savings": {"en": "Savings", "hi": "सेविंग्स", "hinglish": "Savings", "ml": "സേവിംഗ്സ്"},
    "current": {"en": "Current", "hi": "करंट", "hinglish": "Current", "ml": "കറന്റ്"},
}

_CARD_TYPE_LABELS: dict[str, dict[str, str]] = {
    "debit": {"en": "debit card", "hi": "डेबिट कार्ड", "hinglish": "debit card", "ml": "ഡെബിറ്റ് കാർഡ്"},
    "credit": {"en": "credit card", "hi": "क्रेडिट कार्ड", "hinglish": "credit card", "ml": "ക്രെഡിറ്റ് കാർഡ്"},
    "prepaid": {"en": "prepaid card", "hi": "प्रीपेड कार्ड", "hinglish": "prepaid card", "ml": "പ്രീപെയ്ഡ് കാർഡ്"},
}

_GENERIC_CARD_LABELS: dict[str, str] = {
    "en": "card",
    "hi": "कार्ड",
    "hinglish": "card",
    "ml": "കാർഡ്",
}

_CARD_STATUS_LABELS: dict[str, dict[str, str]] = {
    "active": {"en": "active", "hi": "सक्रिय", "hinglish": "active", "ml": "സജീവം"},
    "blocked": {"en": "blocked", "hi": "ब्लॉक", "hinglish": "blocked", "ml": "ബ്ലോക്ക്"},
    "inactive": {"en": "inactive", "hi": "निष्क्रिय", "hinglish": "inactive", "ml": "നിഷ്ക്രിയം"},
}

_TXN_TYPE_LABELS: dict[str, dict[str, str]] = {
    "debit": {"en": "debit", "hi": "डेबिट", "hinglish": "debit", "ml": "ഡെബിറ്റ്"},
    "credit": {"en": "credit", "hi": "क्रेडिट", "hinglish": "credit", "ml": "ക്രെഡിറ്റ്"},
}

_CHANNEL_LABELS: dict[str, dict[str, str]] = {
    CardChannel.ECOM.value: {"en": "online (ECOM)", "hi": "ऑनलाइन (ECOM)", "hinglish": "online (ECOM)", "ml": "ഓൺലൈൻ (ECOM)"},
    CardChannel.POS.value: {"en": "shop/POS", "hi": "शॉप/POS", "hinglish": "shop/POS", "ml": "ഷോപ്പ്/POS"},
    CardChannel.ATM.value: {"en": "ATM", "hi": "ATM", "hinglish": "ATM", "ml": "ATM"},
}

_ACTION_VERBS: dict[bool, dict[str, str]] = {
    True: {"en": "enable", "hi": "चालू", "hinglish": "enable", "ml": "ഓൺ"},
    False: {"en": "disable", "hi": "बंद", "hinglish": "disable", "ml": "ഓഫ്"},
}

_REASON_LABELS: dict[str, dict[str, str]] = {
    "lost": {"en": "lost", "hi": "खोया हुआ", "hinglish": "lost", "ml": "നഷ്ടപ്പെട്ടത്"},
    "stolen": {"en": "stolen", "hi": "चोरी हुआ", "hinglish": "stolen", "ml": "മോഷ്ടിക്കപ്പെട്ടത്"},
}

_RATE_PRODUCT_LABELS: dict[str, dict[str, str]] = {
    "fixed_deposit": {"en": "fixed deposit", "hi": "फिक्स्ड डिपॉजिट", "hinglish": "fixed deposit", "ml": "ഫിക്സഡ് ഡിപ്പോസിറ്റ്"},
    "nre_fd": {"en": "NRE fixed deposit", "hi": "NRE फिक्स्ड डिपॉजिट", "hinglish": "NRE fixed deposit", "ml": "NRE ഫിക്സഡ് ഡിപ്പോസിറ്റ്"},
    "nro_fd": {"en": "NRO fixed deposit", "hi": "NRO फिक्स्ड डिपॉजिट", "hinglish": "NRO fixed deposit", "ml": "NRO ഫിക്സഡ് ഡിപ്പോസിറ്റ്"},
}

_QUEUE_LABELS: dict[str, dict[str, str]] = {
    HandoffQueue.FRAUD_AND_DISPUTES.value: {
        "en": "our fraud and disputes team",
        "hi": "हमारी फ्रॉड और डिस्प्यूट्स टीम",
        "hinglish": "hamari fraud aur disputes team",
        "ml": "ഞങ്ങളുടെ ഫ്രോഡ് ആൻഡ് ഡിസ്പ്യൂട്ട്സ് ടീം",
    },
    HandoffQueue.CARD_AND_ACCOUNT_OPERATIONS.value: {
        "en": "our card and account operations team",
        "hi": "हमारी कार्ड और खाता संचालन टीम",
        "hinglish": "hamari card aur account operations team",
        "ml": "ഞങ്ങളുടെ കാർഡ് ആൻഡ് അക്കൗണ്ട് ഓപ്പറേഷൻസ് ടീം",
    },
    HandoffQueue.GENERAL_RELATIONSHIP.value: {
        "en": "a customer relationship representative",
        "hi": "एक ग्राहक संबंध प्रतिनिधि",
        "hinglish": "ek customer relationship representative",
        "ml": "ഒരു കസ്റ്റമർ റിലേഷൻഷിപ്പ് പ്രതിനിധി",
    },
    HandoffQueue.SPECIALIST.value: {
        "en": "a banking specialist",
        "hi": "एक बैंकिंग विशेषज्ञ",
        "hinglish": "ek banking specialist",
        "ml": "ഒരു ബാങ്കിംഗ് സ്പെഷ്യലിസ്റ്റ്",
    },
}

_BLOCK_ACTION_SUMMARY: dict[str, dict[str, str]] = {
    Operation.REQUEST_CARD_BLOCK.value: {
        "en": "card block request",
        "hi": "कार्ड ब्लॉक करने का अनुरोध",
        "hinglish": "card block request",
        "ml": "കാർഡ് ബ്ലോക്ക് അഭ്യർത്ഥന",
    },
    Operation.REQUEST_CARD_CONTROL.value: {
        "en": "card control update",
        "hi": "कार्ड कंट्रोल अपडेट",
        "hinglish": "card control update",
        "ml": "കാർഡ് കൺട്രോൾ അപ്‌ഡേറ്റ്",
    },
}

_GENERIC_ACTION_SUMMARY: dict[str, str] = {
    "en": "banking request",
    "hi": "बैंकिंग अनुरोध",
    "hinglish": "banking request",
    "ml": "ബാങ്കിംഗ് അഭ്യർത്ഥന",
}

_GENERIC_LOAN_LABELS: dict[str, str] = {
    "en": "that loan",
    "hi": "उस लोन",
    "hinglish": "us loan",
    "ml": "ആ ലോൺ",
}

_UNAVAILABLE_FALLBACK: dict[str, str] = {
    "en": "not available",
    "hi": "उपलब्ध नहीं",
    "hinglish": "available nahi",
    "ml": "ലഭ്യമല്ല",
}


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
    else:
        return None
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None
    return dec if dec.is_finite() else None


def _format_indian_digits(int_digits: str) -> str:
    if len(int_digits) <= 3:
        return int_digits
    last_three = int_digits[-3:]
    rest = int_digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{','.join(groups)},{last_three}"


def _format_inr(value: Any) -> str | None:
    dec = _to_decimal(value)
    if dec is None:
        return None
    quantized = dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantized == 0:
        return "₹0.00"
    sign = "-" if quantized < 0 else ""
    abs_text = f"{abs(quantized):.2f}"
    int_part, frac_part = abs_text.split(".")
    return f"{sign}₹{_format_indian_digits(int_part)}.{frac_part}"


def _format_rate_pct(value: Any) -> str | None:
    dec = _to_decimal(value)
    if dec is None:
        return None
    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def _safe_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _safe_last4(value: Any) -> str | None:
    text = _safe_str(value)
    if text is None:
        return None
    ascii_text = text.translate(_ASCII_TRANSLATION)
    return ascii_text if _FOUR_DIGITS_RE.fullmatch(ascii_text) else None


def extract_account_last4(value: Any) -> str | None:
    """Return only the trailing 4 digits from a masked or raw account number."""
    text = _safe_str(value)
    if text is None:
        return None
    ascii_text = text.translate(_ASCII_TRANSLATION)
    digits = re.sub(r"\D", "", ascii_text)
    if len(digits) >= 4:
        return digits[-4:]
    return None


def format_account_display(
    value: Any,
    language: str = "en",
    *,
    account_type: str | None = None,
) -> str | None:
    """Format a customer-facing account reference with only the last four digits."""
    last4 = extract_account_last4(value)
    if last4 is None:
        return None
    regional = {
        "kn": f"ಕೊನೆಯ ನಾಲ್ಕು ಅಂಕೆಗಳು {last4} ಇರುವ ಖಾತೆ",
        "ta": f"கடைசி நான்கு இலக்கங்கள் {last4} கொண்ட கணக்கு",
        "bn": f"শেষ চার অঙ্ক {last4} যুক্ত অ্যাকাউন্ট",
        "od": f"ଶେଷ ଚାରି ଅଙ୍କ {last4} ଥିବା ଆକାଉଣ୍ଟ",
    }
    if language in regional:
        type_label = _safe_str(account_type)
        return f"{type_label} {regional[language]}" if type_label else regional[language]
    lang = language if language in {"en", "hi", "hinglish", "ml"} else "en"
    type_label = _safe_str(account_type)
    if type_label:
        if lang == "hi":
            return f"{type_label} खाता, अंतिम चार अंक {last4}"
        if lang == "hinglish":
            return f"{type_label} account ending in {last4}"
        if lang == "ml":
            return f"{type_label} അക്കൗണ്ട്, അവസാന അക്കങ്ങൾ {last4}"
        return f"{type_label} account ending in {last4}"
    if lang == "hi":
        return f"खाता, अंतिम चार अंक {last4}"
    if lang == "hinglish":
        return f"account ending in {last4}"
    if lang == "ml":
        return f"അവസാന അക്കങ്ങൾ {last4} ഉള്ള അക്കൗണ്ട്"
    return f"account ending in {last4}"


def _safe_text_value(value: Any) -> str | None:
    text = _safe_str(value)
    if text is None:
        return None
    ascii_text = text.translate(_ASCII_TRANSLATION)
    if _LONG_DIGIT_SEQUENCE_PATTERN.search(ascii_text) or _SPOKEN_MOBILE_SPAN_PATTERN.search(ascii_text):
        return None
    return text


def _lookup_label(table: Mapping[str, Mapping[str, str]], key: Any, language: str, fallback: str) -> str:
    raw = _safe_str(key)
    if raw is None:
        return fallback
    entry = table.get(raw.lower()) or table.get(raw)
    if entry is None:
        return raw.replace("_", " ")
    return entry.get(language, entry["en"])


def _card_description(item: Mapping[str, Any], language: str, *, include_last4: bool = False) -> str:
    card_type = _safe_str(item.get("card_type"))
    variant = _safe_text_value(item.get("variant"))
    base = (
        _lookup_label(_CARD_TYPE_LABELS, card_type, language, _GENERIC_CARD_LABELS.get(language, _GENERIC_CARD_LABELS["en"]))
        if card_type
        else _GENERIC_CARD_LABELS.get(language, _GENERIC_CARD_LABELS["en"])
    )
    desc = f"{variant} {base}".strip() if variant else base
    if not include_last4:
        return desc
    last4 = _safe_last4(item.get("last4"))
    if last4 is None:
        return desc
    if language == "hi":
        return f"{last4} अंतिम अंक वाला {desc}"
    if language == "hinglish":
        return f"last digits {last4} wala {desc}"
    if language == "ml":
        return f"{last4} എന്ന നമ്പറിലുള്ള {desc}"
    return f"{desc} ending in {last4}"


def _format_slab_range(from_inr: Any, to_inr_exclusive: Any, language: str) -> str | None:
    low = _format_inr(from_inr)
    high = _format_inr(to_inr_exclusive)
    if low is None:
        return None
    if high is None:
        if language == "hi":
            return f"{low} और उससे अधिक"
        if language == "hinglish":
            return f"{low} aur usse upar"
        if language == "ml":
            return f"{low} ഉം അതിന് മുകളിലും"
        return f"{low} and above"
    if language == "hi":
        return f"{low} से {high} से कम तक"
    if language == "hinglish":
        return f"{low} se {high} se kam tak"
    if language == "ml":
        return f"{low} മുതൽ {high}-ൽ താഴെ വരെ"
    return f"{low} to below {high}"


def _localize_applies_to(
    text: str | None,
    language: str,
    *,
    fallback_key: str = "deposits below 3 crore",
    senior_citizen: bool = False,
) -> str:
    if text is None:
        text = fallback_key
    lowered = text.lower()
    if "1 crore" in lowered and "3 crore" in lowered:
        return {
            "en": text,
            "hi": "1 करोड़ से 3 करोड़ से कम नॉन-कॉलेबल जमा पर",
            "hinglish": "1 crore se 3 crore se kam non-callable deposits par",
            "ml": "1 കോടി മുതൽ 3 കോടിക്ക് താഴെയുള്ള നോൺ-കോളബിൾ നിക്ഷേപങ്ങൾക്ക്",
        }.get(language, text)
    if "below 3 crore" in lowered:
        if senior_citizen:
            return {
                "en": f"senior citizens on {text}",
                "hi": "सीनियर सिटीज़न के लिए 3 करोड़ से कम जमा पर लागू",
                "hinglish": "senior citizens ke liye 3 crore se kam deposits par laagu",
                "ml": "മുതിർന്ന പൗരന്മാർക്ക് 3 കോടിക്ക് താഴെയുള്ള നിക്ഷേപങ്ങൾക്ക് ബാധകം",
            }.get(language, text)
        return {
            "en": text,
            "hi": "3 करोड़ से कम जमा पर लागू",
            "hinglish": "3 crore se kam deposits par laagu",
            "ml": "3 കോടിക്ക് താഴെയുള്ള നിക്ഷേപങ്ങൾക്ക് ബാധകം",
        }.get(language, text)
    if senior_citizen:
        return {
            "en": f"senior citizens ({text})",
            "hi": f"सीनियर सिटीज़न ({text})",
            "hinglish": f"senior citizens ({text})",
            "ml": f"മുതിർന്ന പൗരന്മാർക്ക് ({text})",
        }.get(language, text)
    return text


@dataclass(frozen=True)
class RateQueryContext:
    """Query-scope hints extracted from the caller's request and retained state."""

    senior_citizen_requested: bool = False
    non_callable_requested: bool = False
    comparison_requested: bool = False
    all_details_requested: bool = False
    fees_requested: bool = False
    amount_inr: float | None = None


class BankingResponseFormatter:
    """Stateless deterministic formatter for Section C responses and read-backs."""

    def __init__(self, response_service: ResponseService | None = None) -> None:
        self._response_service = (
            response_service if response_service is not None else default_response_service
        )

    def _lang(self, language: str) -> str:
        return language if language in SUPPORTED_LANGUAGES else "en"

    def _render(self, key: ResponseKey, language: str, **kwargs: object) -> LocalizedResponse:
        return self._response_service.get_response(key, self._lang(language), **kwargs)

    @staticmethod
    def _extract_mapping(data: Mapping[str, Any] | ControlResponse | None) -> Mapping[str, Any] | None:
        if isinstance(data, ControlResponse):
            return data.data if isinstance(data.data, Mapping) else None
        if isinstance(data, Mapping):
            return data
        return None

    def format_channel_label(self, channel: str, language: str) -> str:
        """Return localized card channel label without duplicating channel tables."""
        return _lookup_label(_CHANNEL_LABELS, channel, self._lang(language), channel)

    def format_control_response(
        self,
        operation: Operation,
        response: ControlResponse | None,
        language: str,
        *,
        rate_context: RateQueryContext | None = None,
    ) -> LocalizedResponse:
        """Dispatch a ControlResponse safely for its operation and status."""
        if not isinstance(response, ControlResponse):
            return self._render(ResponseKey.ACTION_UNKNOWN_OUTCOME, language)

        if response.status is ControlStatus.REQUIRES:
            if response.requires is Requirement.AUTH_LEVEL:
                return self._render(ResponseKey.ASK_KEYPAD_TPIN, language)
            if response.data and isinstance(response.data.get("read_back"), Mapping):
                return self.format_confirmation_read_back(response, language)
            return self._render(ResponseKey.ACTION_REFUSED, language)

        if response.status is not ControlStatus.SUCCESS:
            if operation is Operation.GET_RATE and response.error_code == "no_rate":
                return self._render(ResponseKey.RATE_UNAVAILABLE, language)
            if operation is Operation.SEARCH_KNOWLEDGE and response.status is ControlStatus.FAILED:
                return self._render(ResponseKey.KB_UNAVAILABLE, language)
            if (
                operation is Operation.REQUEST_CARD_CONTROL
                and response.status is ControlStatus.REFUSED
                and response.error_code == "invalid_arguments"
                and (not response.message or "debit" in response.message.lower())
            ):
                return self._render(ResponseKey.CARD_CONTROL_DEBIT_ONLY, language)
            return self.format_action_outcome(response, language)

        if operation is Operation.SEARCH_KNOWLEDGE:
            return self.format_knowledge_search(response, language)
        if operation is Operation.GET_ACCOUNTS_SUMMARY:
            return self.format_account_summary(response, language)
        if operation is Operation.GET_RELATIONSHIP_SUMMARY:
            if not all(key in response.data for key in ("accounts", "fds", "loans", "cards")):
                return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
            parts = [self.format_account_summary(response, language), self.format_fds(response, language),
                     self.format_loans(response, language), self.format_cards(response, language)]
            return LocalizedResponse(" ".join(part.text for part in parts), parts[0].language)
        if operation is Operation.GET_CARDS:
            return self.format_cards(response, language)
        if operation is Operation.GET_FDS:
            return self.format_fds(response, language)
        if operation is Operation.GET_LOANS:
            return self.format_loans(response, language)
        if operation is Operation.GET_TRANSACTIONS:
            return self.format_transactions(response, language)
        if operation is Operation.GET_RATE:
            return self.format_rate(response, language, rate_context=rate_context)
        if operation is Operation.TRANSFER_TO_AGENT:
            return self.format_human_handoff(response, language)
        return self.format_action_outcome(response, language)

    def format_account_summary(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)

        raw_accounts = payload.get("accounts")
        if not isinstance(raw_accounts, list):
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        if not raw_accounts:
            return self._render(ResponseKey.ACCOUNT_SUMMARY_EMPTY, language)

        rendered_items: list[str] = []
        used_lang = self._lang(language)
        for account in raw_accounts:
            if not isinstance(account, Mapping):
                continue
            balance = _format_inr(account.get("balance"))
            if balance is None:
                continue
            account_type = _lookup_label(
                _ACCOUNT_TYPE_LABELS,
                account.get("account_type"),
                used_lang,
                _ACCOUNT_TYPE_LABELS["savings"].get(used_lang, _ACCOUNT_TYPE_LABELS["savings"]["en"]),
            )
            account_display = format_account_display(
                account.get("masked_account_no"),
                used_lang,
                account_type=account_type,
            )
            if account_display is None:
                continue
            item_resp = self._render(
                ResponseKey.ACCOUNT_SUMMARY_ITEM,
                used_lang,
                account_display=account_display,
                balance=balance,
            )
            used_lang = item_resp.language
            rendered_items.append(item_resp.text)

        if not rendered_items:
            return self._render(ResponseKey.ACCOUNT_SUMMARY_EMPTY, language)

        items_text = " ".join(rendered_items)
        total_balance = _format_inr(payload.get("total_balance"))
        if total_balance is not None:
            return self._render(
                ResponseKey.ACCOUNT_SUMMARY_WITH_TOTAL,
                used_lang,
                items=items_text,
                total_balance=total_balance,
            )
        return self._render(ResponseKey.ACCOUNT_SUMMARY_HEADER, used_lang, items=items_text)

    def format_cards(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)

        raw_cards = payload.get("cards")
        if not isinstance(raw_cards, list):
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        if not raw_cards:
            return self._render(ResponseKey.CARDS_EMPTY, language)

        rendered_items: list[str] = []
        used_lang = self._lang(language)
        for card in raw_cards:
            if not isinstance(card, Mapping):
                continue
            card_type = _safe_str(card.get("card_type"))
            last4 = _safe_last4(card.get("last4"))
            if card_type is None and last4 is None:
                continue
            card_desc = _card_description(card, used_lang)
            status = _lookup_label(
                _CARD_STATUS_LABELS,
                card.get("status"),
                used_lang,
                _UNAVAILABLE_FALLBACK.get(used_lang, _UNAVAILABLE_FALLBACK["en"]),
            )
            last4_display = last4 if last4 is not None else "****"

            if card_type and card_type.lower() == "credit":
                credit_limit = _format_inr(card.get("credit_limit"))
                outstanding = _format_inr(card.get("outstanding"))
                available_limit = _format_inr(card.get("available_limit"))
                limits_detail = ""
                if (
                    credit_limit is not None
                    and outstanding is not None
                    and available_limit is not None
                ):
                    limits_resp = self._render(
                        ResponseKey.CREDIT_CARD_LIMITS_DETAIL,
                        used_lang,
                        credit_limit=credit_limit,
                        outstanding=outstanding,
                        available_limit=available_limit,
                    )
                    limits_detail = limits_resp.text
                item_resp = self._render(
                    ResponseKey.CREDIT_CARD_ITEM,
                    used_lang,
                    card_description=card_desc,
                    last4=last4_display,
                    status=status,
                    limits_detail=limits_detail,
                )
            else:
                item_resp = self._render(
                    ResponseKey.DEBIT_CARD_ITEM,
                    used_lang,
                    card_description=card_desc,
                    last4=last4_display,
                    status=status,
                )
            used_lang = item_resp.language
            rendered_items.append(item_resp.text)

        if not rendered_items:
            return self._render(ResponseKey.CARDS_EMPTY, language)
        return self._render(ResponseKey.CARDS_SUMMARY_HEADER, used_lang, items=" ".join(rendered_items))

    def format_fds(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)

        raw_fds = payload.get("fds")
        if not isinstance(raw_fds, list):
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        if not raw_fds:
            return self._render(ResponseKey.FDS_EMPTY, language)

        rendered_items: list[str] = []
        used_lang = self._lang(language)
        for fd in raw_fds:
            if not isinstance(fd, Mapping):
                continue
            amount = _format_inr(fd.get("amount"))
            interest_rate = _format_rate_pct(fd.get("interest_rate"))
            maturity_date = _safe_text_value(fd.get("maturity_date"))
            if amount is None or interest_rate is None or maturity_date is None:
                continue
            item_resp = self._render(
                ResponseKey.FD_ITEM,
                used_lang,
                amount=amount,
                interest_rate=interest_rate,
                maturity_date=maturity_date,
            )
            used_lang = item_resp.language
            rendered_items.append(item_resp.text)

        if not rendered_items:
            return self._render(ResponseKey.FDS_EMPTY, language)
        return self._render(ResponseKey.FDS_SUMMARY_HEADER, used_lang, items=" ".join(rendered_items))

    def format_loans(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)

        raw_loans = payload.get("loans")
        if not isinstance(raw_loans, list):
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        if not raw_loans:
            return self._render(ResponseKey.LOANS_EMPTY, language)

        rendered_items: list[str] = []
        used_lang = self._lang(language)
        for loan in raw_loans:
            if not isinstance(loan, Mapping):
                continue
            outstanding = _format_inr(loan.get("outstanding"))
            emi_amount = _format_inr(loan.get("emi_amount"))
            emis_paid = _safe_int(loan.get("emis_paid"))
            emis_left = _safe_int(loan.get("emis_left"))
            next_emi_date = _safe_text_value(loan.get("next_emi_date"))
            if (
                outstanding is None
                or emi_amount is None
                or emis_paid is None
                or emis_left is None
                or next_emi_date is None
            ):
                continue
            item_resp = self._render(
                ResponseKey.LOAN_ITEM,
                used_lang,
                outstanding=outstanding,
                emi_amount=emi_amount,
                emis_paid=emis_paid,
                emis_left=emis_left,
                next_emi_date=next_emi_date,
            )
            used_lang = item_resp.language
            rendered_items.append(item_resp.text)

        if not rendered_items:
            return self._render(ResponseKey.LOANS_EMPTY, language)
        return self._render(ResponseKey.LOANS_SUMMARY_HEADER, used_lang, items=" ".join(rendered_items))

    def format_transactions(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)

        raw_txns = payload.get("transactions")
        if not isinstance(raw_txns, list):
            return self._render(ResponseKey.PERSONAL_DATA_UNAVAILABLE, language)

        used_lang = self._lang(language)
        account_display = format_account_display(payload.get("masked_account_no"), used_lang)
        if not raw_txns:
            if account_display is not None:
                return self._render(
                    ResponseKey.TRANSACTIONS_EMPTY,
                    used_lang,
                    account_display=account_display,
                )
            return self._render(ResponseKey.TRANSACTIONS_EMPTY_GENERIC, used_lang)

        rendered_items: list[str] = []
        for txn in raw_txns[:MAX_TRANSACTIONS_DISPLAY]:
            if not isinstance(txn, Mapping):
                continue
            date_text = _safe_text_value(txn.get("date"))
            description = _safe_text_value(txn.get("description"))
            amount = _format_inr(txn.get("amount"))
            if date_text is None or description is None or amount is None:
                continue
            txn_type = _lookup_label(
                _TXN_TYPE_LABELS,
                txn.get("type"),
                used_lang,
                _TXN_TYPE_LABELS["debit"].get(used_lang, _TXN_TYPE_LABELS["debit"]["en"]),
            )
            item_resp = self._render(
                ResponseKey.TRANSACTION_ITEM,
                used_lang,
                date=date_text,
                txn_type=txn_type,
                amount=amount,
                description=description,
            )
            used_lang = item_resp.language
            rendered_items.append(item_resp.text)

        if not rendered_items:
            if account_display is not None:
                return self._render(
                    ResponseKey.TRANSACTIONS_EMPTY,
                    used_lang,
                    account_display=account_display,
                )
            return self._render(ResponseKey.TRANSACTIONS_EMPTY_GENERIC, used_lang)

        items_text = " ".join(rendered_items)
        if account_display is not None:
            return self._render(
                ResponseKey.TRANSACTIONS_HEADER,
                used_lang,
                account_display=account_display,
                items=items_text,
            )
        return self._render(ResponseKey.TRANSACTIONS_HEADER_GENERIC, used_lang, items=items_text)

    def format_rate(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
        *,
        spoken: bool = False,
        rate_context: RateQueryContext | None = None,
    ) -> LocalizedResponse:
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            if data.error_code == "no_rate":
                return self._render(ResponseKey.RATE_UNAVAILABLE, language)
            return self._render(ResponseKey.KB_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.RATE_UNAVAILABLE, language)

        product = _safe_str(payload.get("product"))
        if product in _RATE_PRODUCT_LABELS:
            result = self._format_fd_rate(payload, product, language, rate_context=rate_context)
        elif product == "savings":
            result = self._format_savings_rate(payload, language, rate_context=rate_context)
        elif product == "loan":
            result = self._format_loan_rate(payload, language, rate_context=rate_context)
        else:
            return self._render(ResponseKey.RATE_UNAVAILABLE, language)
        if spoken:
            from app.response.spoken_numbers import format_spoken_text

            return LocalizedResponse(
                format_spoken_text(result.text, result.language),
                result.language,
            )
        return result

    def _format_fd_rate(
        self,
        payload: Mapping[str, Any],
        product: str,
        language: str,
        *,
        rate_context: RateQueryContext | None = None,
    ) -> LocalizedResponse:
        used_lang = self._lang(language)
        tenure = _safe_text_value(payload.get("tenure"))
        rate_pct = _format_rate_pct(payload.get("rate_pct"))
        if tenure is None or rate_pct is None:
            return self._render(ResponseKey.RATE_UNAVAILABLE, language)

        if used_lang == "hi":
            tenure = re.sub(r"\bmonths?\b", "महीने", tenure, flags=re.I)
            tenure = re.sub(r"\bdays?\b", "दिन", tenure, flags=re.I)
            tenure = re.sub(r"\byears?\b", "वर्ष", tenure, flags=re.I)
            tenure = re.sub(r"\bto\b", "से", tenure, flags=re.I)
            tenure = re.sub(r"\bless than\b", "से कम", tenure, flags=re.I)
        senior_applied = payload.get("senior_citizen_rate_applied") is True
        applies_to = _localize_applies_to(
            _safe_text_value(payload.get("applies_to")),
            used_lang,
            senior_citizen=bool(rate_context is not None and senior_applied),
        )
        product_name = _lookup_label(_RATE_PRODUCT_LABELS, product, used_lang, product)
        main = self._render(
            ResponseKey.FD_RATE_RESPONSE,
            used_lang,
            product_name=product_name,
            tenure=tenure,
            rate_pct=rate_pct,
            applies_to=applies_to,
        )
        parts = [main.text]
        used_lang = main.language

        senior_pct = _format_rate_pct(payload.get("senior_citizen_rate_pct"))
        include_senior_detail = (
            senior_pct is not None
            and (
                rate_context is None
                or (
                    not senior_applied
                    and (
                        rate_context.senior_citizen_requested
                        or rate_context.comparison_requested
                        or rate_context.all_details_requested
                    )
                )
            )
        )
        if include_senior_detail:
            parts.append(
                self._render(
                    ResponseKey.FD_RATE_SENIOR_DETAIL,
                    used_lang,
                    senior_citizen_rate_pct=senior_pct,
                ).text
            )

        non_callable_pct = _format_rate_pct(payload.get("non_callable_rate_pct"))
        include_non_callable = (
            non_callable_pct is not None
            and (
                rate_context is None
                or rate_context.non_callable_requested
                or rate_context.comparison_requested
                or rate_context.all_details_requested
            )
        )
        if include_non_callable:
            non_callable_applies = _localize_applies_to(
                _safe_text_value(payload.get("non_callable_applies_to")),
                used_lang,
                fallback_key="non-callable deposits from 1 crore to below 3 crore",
            )
            parts.append(
                self._render(
                    ResponseKey.FD_RATE_NON_CALLABLE_DETAIL,
                    used_lang,
                    non_callable_rate_pct=non_callable_pct,
                    non_callable_applies_to=non_callable_applies,
                ).text
            )

        effective_date = _safe_text_value(payload.get("effective_date"))
        if effective_date is not None:
            parts.append(
                self._render(
                    ResponseKey.EFFECTIVE_DATE_DETAIL,
                    used_lang,
                    effective_date=effective_date,
                ).text
            )
        return LocalizedResponse(" ".join(parts), used_lang)

    def _format_savings_rate(
        self,
        payload: Mapping[str, Any],
        language: str,
        *,
        rate_context: RateQueryContext | None = None,
    ) -> LocalizedResponse:
        raw_slabs = payload.get("slabs")
        if not isinstance(raw_slabs, list) or not raw_slabs:
            return self._render(ResponseKey.RATE_UNAVAILABLE, language)

        selected_slabs = raw_slabs
        if (
            rate_context is not None
            and rate_context.amount_inr is not None
            and not rate_context.all_details_requested
            and not rate_context.comparison_requested
        ):
            matched_slabs = []
            for slab in raw_slabs:
                if not isinstance(slab, Mapping):
                    continue
                low = _to_decimal(slab.get("from_inr"))
                high = _to_decimal(slab.get("to_inr_exclusive"))
                amt = _to_decimal(rate_context.amount_inr)
                if low is not None and amt is not None and amt >= low and (high is None or amt < high):
                    matched_slabs.append(slab)
            if matched_slabs:
                selected_slabs = matched_slabs

        used_lang = self._lang(language)
        slab_texts: list[str] = []
        for slab in selected_slabs:
            if not isinstance(slab, Mapping):
                continue
            rate_pct = _format_rate_pct(slab.get("rate_pct"))
            slab_range = _format_slab_range(
                slab.get("from_inr"),
                slab.get("to_inr_exclusive"),
                used_lang,
            )
            if rate_pct is None or slab_range is None:
                continue
            slab_resp = self._render(
                ResponseKey.SAVINGS_RATE_SLAB,
                used_lang,
                slab_range=slab_range,
                rate_pct=rate_pct,
            )
            used_lang = slab_resp.language
            slab_texts.append(slab_resp.text)

        if not slab_texts:
            return self._render(ResponseKey.RATE_UNAVAILABLE, language)

        header = self._render(
            ResponseKey.SAVINGS_RATE_HEADER,
            used_lang,
            slabs="; ".join(slab_texts),
        )
        parts = [header.text]
        used_lang = header.language

        include_senior_note = (
            payload.get("same_for_senior_citizens") is True
            and (
                rate_context is None
                or rate_context.senior_citizen_requested
                or rate_context.comparison_requested
                or rate_context.all_details_requested
            )
        )
        if include_senior_note:
            parts.append(self._render(ResponseKey.SAVINGS_RATE_SENIOR_SAME, used_lang).text)

        effective_date = _safe_text_value(payload.get("effective_date"))
        if effective_date is not None:
            parts.append(
                self._render(
                    ResponseKey.EFFECTIVE_DATE_DETAIL,
                    used_lang,
                    effective_date=effective_date,
                ).text
            )
        return LocalizedResponse(" ".join(parts), used_lang)

    def _format_loan_rate(
        self,
        payload: Mapping[str, Any],
        language: str,
        *,
        rate_context: RateQueryContext | None = None,
    ) -> LocalizedResponse:
        used_lang = self._lang(language)
        loan_name = (
            _safe_text_value(payload.get("name"))
            or _safe_text_value(payload.get("loan"))
            or _GENERIC_LOAN_LABELS.get(used_lang, _GENERIC_LOAN_LABELS["en"])
        )
        rate_printed = _safe_text_value(payload.get("rate_as_printed"))
        max_rate_pct = _format_rate_pct(payload.get("max_rate_pct"))
        if rate_printed is not None:
            rate_info = rate_printed
        elif max_rate_pct is not None:
            rate_info = {
                "en": f"up to {max_rate_pct}%",
                "hi": f"अधिकतम {max_rate_pct}% तक",
                "hinglish": f"{max_rate_pct}% tak",
                "ml": f"പരമാവധി {max_rate_pct}% വരെ",
            }.get(used_lang, f"up to {max_rate_pct}%")
        else:
            return self._render(ResponseKey.RATE_UNAVAILABLE, language)

        main = self._render(
            ResponseKey.LOAN_RATE_RESPONSE,
            used_lang,
            loan_name=loan_name,
            rate_info=rate_info,
        )
        parts = [main.text]
        used_lang = main.language

        fee = _safe_text_value(payload.get("processing_fee_as_printed"))
        include_fee = (
            fee is not None
            and (
                rate_context is None
                or rate_context.fees_requested
                or rate_context.all_details_requested
            )
        )
        if include_fee:
            parts.append(
                self._render(
                    ResponseKey.LOAN_FEE_DETAIL,
                    used_lang,
                    processing_fee=fee,
                ).text
            )

        effective_date = _safe_text_value(payload.get("effective_date"))
        if effective_date is not None:
            parts.append(
                self._render(
                    ResponseKey.EFFECTIVE_DATE_DETAIL,
                    used_lang,
                    effective_date=effective_date,
                ).text
            )
        return LocalizedResponse(" ".join(parts), used_lang)

    def format_confirmation_read_back(
        self,
        pending_action: "PendingAction | ControlResponse | Mapping[str, Any] | None",
        language: str,
        *,
        expired: bool = False,
    ) -> LocalizedResponse:
        """Render confirmation prompt exclusively from Section C read_back payload."""
        used_lang = self._lang(language)
        read_back: Mapping[str, Any] | None = None
        if isinstance(pending_action, ControlResponse):
            if isinstance(pending_action.data, Mapping) and isinstance(
                pending_action.data.get("read_back"), Mapping
            ):
                read_back = pending_action.data["read_back"]
        elif isinstance(pending_action, Mapping):
            nested = pending_action.get("read_back")
            read_back = nested if isinstance(nested, Mapping) else pending_action
        elif pending_action is not None:
            nested_attr = getattr(pending_action, "read_back", None)
            if isinstance(nested_attr, Mapping):
                read_back = nested_attr

        if read_back is None:
            return self._render(ResponseKey.ASK_CONFIRMATION, used_lang)

        op = _safe_str(read_back.get("operation"))
        card_desc = _card_description(read_back, used_lang, include_last4=True)

        if op == Operation.REQUEST_CARD_CONTROL.value:
            channel = _safe_str(read_back.get("channel"))
            enabled = read_back.get("enabled")
            if channel is None or not isinstance(enabled, bool):
                prompt = self._render(ResponseKey.ASK_CONFIRMATION, used_lang)
            else:
                channel_name = _lookup_label(_CHANNEL_LABELS, channel, used_lang, channel)
                action_verb = _ACTION_VERBS[enabled].get(used_lang, _ACTION_VERBS[enabled]["en"])
                prompt = self._render(
                    ResponseKey.CONFIRM_CARD_CONTROL,
                    used_lang,
                    action_verb=action_verb,
                    channel_name=channel_name,
                    card_description=card_desc,
                )
        elif op == Operation.REQUEST_CARD_BLOCK.value:
            reason_raw = _safe_str(read_back.get("reason"))
            if reason_raw and reason_raw.lower() in _REASON_LABELS:
                reason = _REASON_LABELS[reason_raw.lower()].get(used_lang, _REASON_LABELS[reason_raw.lower()]["en"])
                prompt = self._render(
                    ResponseKey.CONFIRM_CARD_BLOCK_WITH_REASON,
                    used_lang,
                    card_description=card_desc,
                    reason=reason,
                )
            else:
                prompt = self._render(
                    ResponseKey.CONFIRM_CARD_BLOCK,
                    used_lang,
                    card_description=card_desc,
                )
        else:
            prompt = self._render(ResponseKey.ASK_CONFIRMATION, used_lang)

        if expired:
            return self._render(
                ResponseKey.CONFIRMATION_EXPIRED,
                prompt.language,
                confirm_prompt=prompt.text,
            )
        return prompt

    def format_action_outcome(
        self,
        response: ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        """Render authoritative Section C action outcome (SUCCESS/REFUSED/FAILED/UNKNOWN)."""
        used_lang = self._lang(language)
        if not isinstance(response, ControlResponse):
            return self._render(ResponseKey.ACTION_UNKNOWN_OUTCOME, used_lang)

        if response.status is ControlStatus.SUCCESS:
            ref_id = _safe_str(response.reference_id)
            if ref_id is None:
                # Never claim an action succeeded without an authoritative reference ID.
                return self._render(ResponseKey.ACTION_UNKNOWN_OUTCOME, used_lang)
            data = response.data if isinstance(response.data, Mapping) else {}
            op_value = _safe_str(data.get("operation"))
            action_summary = (
                _lookup_label(
                    _BLOCK_ACTION_SUMMARY,
                    op_value,
                    used_lang,
                    _GENERIC_ACTION_SUMMARY.get(used_lang, _GENERIC_ACTION_SUMMARY["en"]),
                )
                if op_value
                else _GENERIC_ACTION_SUMMARY.get(used_lang, _GENERIC_ACTION_SUMMARY["en"])
            )
            success = self._render(
                ResponseKey.ACTION_SUCCESS_WITH_REF,
                used_lang,
                action_summary=action_summary,
                reference_id=ref_id,
            )
            transfer_to = _safe_str(data.get("transfer_to"))
            if transfer_to is not None:
                queue_name = _lookup_label(_QUEUE_LABELS, transfer_to, success.language, transfer_to)
                note = self._render(
                    ResponseKey.ACTION_SUCCESS_ESCALATION_NOTE,
                    success.language,
                    queue_name=queue_name,
                )
                return LocalizedResponse(f"{success.text} {note.text}", success.language)
            return success

        if response.status is ControlStatus.REFUSED:
            if response.error_code == "card_not_active":
                return self._render(ResponseKey.CARD_ALREADY_BLOCKED, used_lang)
            if response.error_code == "no_change":
                return self._render(ResponseKey.CARD_CONTROL_NO_CHANGE, used_lang)
            if response.error_code == "card_not_found":
                return self._render(ResponseKey.CARD_NOT_FOUND, used_lang)
            if response.error_code == "card_lookup_locked":
                return self._render(ResponseKey.CARD_LOOKUP_LOCKED_NO_OFFER, used_lang)
            return self._render(ResponseKey.ACTION_REFUSED, used_lang)
        if response.status is ControlStatus.FAILED:
            return self._render(ResponseKey.ACTION_FAILURE, used_lang)
        return self._render(ResponseKey.ACTION_UNKNOWN_OUTCOME, used_lang)

    def format_knowledge_search(
        self,
        data: Mapping[str, Any] | ControlResponse | None,
        language: str,
    ) -> LocalizedResponse:
        """Render authoritative Section C KB search passages safely."""
        if isinstance(data, ControlResponse) and data.status is not ControlStatus.SUCCESS:
            return self._render(ResponseKey.KB_UNAVAILABLE, language)
        payload = self._extract_mapping(data)
        if payload is None:
            return self._render(ResponseKey.KB_UNAVAILABLE, language)

        raw_passages = payload.get("passages")
        if not isinstance(raw_passages, list):
            return self._render(ResponseKey.KB_UNAVAILABLE, language)
        if not raw_passages:
            return self._render(ResponseKey.KB_EMPTY, language)

        texts: list[str] = []
        seen: set[str] = set()
        for item in raw_passages:
            if not isinstance(item, Mapping):
                continue
            passage_text = sanitize_kb_passage_text(item.get("text"))
            if passage_text is None:
                continue
            dedupe_key = _KB_WHITESPACE_RE.sub(" ", passage_text).strip().lower()
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            texts.append(passage_text)

        if not texts:
            return self._render(ResponseKey.KB_UNAVAILABLE, language)
        if detect_conflicting_passages(texts):
            return self._render(ResponseKey.KB_EMPTY, language)
        return self._render(ResponseKey.KB_RESULT, language, answer=" ".join(texts[:2]))

    def format_human_handoff(
        self,
        response: ControlResponse | Mapping[str, Any] | None,
        language: str,
    ) -> LocalizedResponse:
        """Render localized human transfer confirmation from Section C handoff response."""
        used_lang = self._lang(language)
        if isinstance(response, ControlResponse):
            if response.status is ControlStatus.UNKNOWN:
                return self._render(ResponseKey.HUMAN_TRANSFER_UNCERTAIN, used_lang)
            if response.status is not ControlStatus.SUCCESS:
                return self._render(ResponseKey.HUMAN_TRANSFER_UNAVAILABLE, used_lang)
            data = response.data if isinstance(response.data, Mapping) else {}
            handoff = data.get("handoff") if isinstance(data.get("handoff"), Mapping) else {}
            queue = _safe_str(data.get("transfer_to")) or _safe_str(handoff.get("queue"))
            handoff_id = _safe_str(response.result_id) or _safe_str(handoff.get("handoff_id"))
            if queue is None:
                return self._render(ResponseKey.HUMAN_TRANSFER_UNAVAILABLE, used_lang)
        elif isinstance(response, Mapping):
            handoff = response.get("handoff") if isinstance(response.get("handoff"), Mapping) else {}
            queue = _safe_str(response.get("transfer_to")) or _safe_str(response.get("queue")) or _safe_str(handoff.get("queue"))
            handoff_id = _safe_str(response.get("handoff_id")) or _safe_str(handoff.get("handoff_id"))
        else:
            return self._render(ResponseKey.HUMAN_TRANSFER_UNAVAILABLE, used_lang)

        queue_name = (
            _lookup_label(_QUEUE_LABELS, queue, used_lang, _QUEUE_LABELS[HandoffQueue.SPECIALIST.value].get(used_lang, _QUEUE_LABELS[HandoffQueue.SPECIALIST.value]["en"]))
            if queue
            else _QUEUE_LABELS[HandoffQueue.SPECIALIST.value].get(used_lang, _QUEUE_LABELS[HandoffQueue.SPECIALIST.value]["en"])
        )
        if handoff_id is not None:
            return self._render(
                ResponseKey.HUMAN_HANDOFF_CONFIRMED_WITH_REF,
                used_lang,
                queue_name=queue_name,
                handoff_id=handoff_id,
            )
        return self._render(
            ResponseKey.HUMAN_HANDOFF_CONFIRMED,
            used_lang,
            queue_name=queue_name,
        )


banking_formatter = BankingResponseFormatter()
