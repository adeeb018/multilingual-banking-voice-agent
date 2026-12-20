"""Unified sanitization and deterministic card-suffix extraction.

Both StateManager (persistent conversation history) and NLUService (LLM input)
use this module so one consistent security policy governs sensitive data.
"""

import re

_REDACTED = "[REDACTED]"

# ASCII, Devanagari (U+0966-U+096F), and Malayalam (U+0D66-U+0D6F) digits.
_DIGIT_CHAR = r"[0-9\u0966-\u096f\u0d66-\u0d6f]"
_ASCII_TRANSLATION = str.maketrans("०१२३४५६७८९൦൧൨൩൪൫൬൭൮൯", "01234567890123456789")

# Boundary helpers that work reliably with underscores and Indic combining marks.
_BOUNDARY_START = r"(?:^|(?<=[\s,.;:!?()\[\]{}\"'/\-]))"
_BOUNDARY_END = r"(?=$|[\s,.;:!?()\[\]{}\"'/\-])"

# 1. Known token/API key formats regardless of surrounding label.
_KNOWN_SECRET_TOKEN_PATTERN = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{20,}"
    r"|sk[-_](?:proj|live|test|or[-_]v1)[-_A-Za-z0-9]{10,}"
    r"|sk-[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})"
)

# 2. Labeled API keys, secrets, and auth tokens (including ENV_VAR=value).
_LABELED_SECRET_PATTERN = re.compile(
    r"(?:[A-Za-z0-9_]*?(?:"
    r"api[\s_-]?key"
    r"|secret[\s_-]?key"
    r"|private[\s_-]?key"
    r"|access[\s_-]?token"
    r"|bearer[\s_-]?token"
    r"|auth(?:entication)?[\s_-]?token"
    r"|refresh[\s_-]?token"
    r"|client[\s_-]?secret"
    r"|secret"
    r"))\s*(?:is|was|are|:|=)?\s*[A-Za-z0-9_./+=-]{8,}"
    r"|\bBearer\s+[A-Za-z0-9_./+=-]{8,}",
    flags=re.IGNORECASE,
)

# 3. Passwords / passcodes (EN, Hinglish, Hindi, Malayalam).
_PASSWORD_LABEL = (
    r"(?:password|passcode|passphrase|pass\s*word"
    r"|पासवर्ड|पासकोड"
    r"|പാസ്\u200cവേഡ്|പാസ്വേഡ്|പാസ്\u200cകോഡ്|പാസ്കോഡ്)"
)
_PASSWORD_CONNECTOR = r"(?:is|was|are|:|=|hai|hain|है|हैं|ആണ്|ആകുന്നു)"
_PASSWORD_SAFE_WORDS = frozenset(
    {
        "not",
        "wrong",
        "incorrect",
        "invalid",
        "locked",
        "blocked",
        "expired",
        "forgot",
        "forgotten",
        "reset",
        "changed",
        "change",
        "working",
        "missing",
        "lost",
        "required",
        "needed",
        "nahi",
        "galat",
        "नहीं",
        "गलत",
        "അല്ല",
        "തെറ്റ്",
    }
)
_LABELED_PASSWORD_COLON_PATTERN = re.compile(
    rf"(?<!\w){_PASSWORD_LABEL}\s*[:=]\s*\S+",
    flags=re.IGNORECASE,
)
_LABELED_PASSWORD_PHRASE_PATTERN = re.compile(
    rf"(?<!\w)({_PASSWORD_LABEL}\s+(?:{_PASSWORD_CONNECTOR}\s+)?)([^\s,.;:!?]+)",
    flags=re.IGNORECASE,
)
_PASSWORD_AFTER_VALUE_PATTERN = re.compile(
    rf"([^\s,.;:!?]+)\s+(?:is|hai|है|ആണ്)\s+(?:(?:my|mera|meri|apna|मेरा|मेरी|എന്റെ)\s+)?{_PASSWORD_LABEL}(?=$|[\s,.;:!?])",
    flags=re.IGNORECASE,
)

# 4. Numeric credential labels (PIN, OTP, CVV, full card/account numbers) in EN, HI, Hinglish, ML.
_NUMERIC_CREDENTIAL_LABEL = (
    r"(?:(?:atm|upi|debit|credit|bank|m|t)?[\s_-]*(?:pin|mpin|tpin)"
    r"|otp|cvv|cvc|security[\s_-]?code|one[- ]time[\s_-]?(?:password|code)"
    r"|(?:full\s+)?card[\s_-]?(?:number|no\.?)"
    r"|(?:full\s+)?(?:account|acct|a/c)[\s_-]?(?:number|no\.?)"
    r"|khata[\s_-]?(?:number|no\.?|sankhya)"
    r"|atm[\s_-]?ka[\s_-]?pin|card[\s_-]?ka[\s_-]?number|khate[\s_-]?ka[\s_-]?number"
    r"|gupt[\s_-]?number|raksha[\s_-]?code"
    r"|(?:एटीएम\s+|यूपीआई\s+)?पिन|एमपिन|टीपिन|ओटीपी|सीवीवी|सीवीसी|सुरक्षा\s+कोड"
    r"|(?:पूरा\s+)?कार्ड\s*(?:नंबर|संख्या)|(?:पूरा\s+)?(?:खाता|अकाउंट)\s*(?:नंबर|संख्या)"
    r"|(?:എടിഎം\s+|യുപിഐ\s+)?പിൻ|എംപിൻ|ഒടിപി|ഓടിപി|സിവിവി|സിവിസി|സെക്യൂരിറ്റി\s+കോഡ്"
    r"|(?:മുഴുവൻ\s+)?കാർഡ്\s*(?:നമ്പർ|നമ്പറും)|(?:മുഴുവൻ\s+)?അക്കൗണ്ട്\s*(?:നമ്പർ|നമ്പറും))"
)
_CREDENTIAL_CONNECTOR = (
    r"(?:(?:code|number|no\.?|password|नंबर|संख्या|അക്കം|നമ്പർ)\s*)?"
    r"(?:is|was|are|to|into|as|:|=|of|hai|hain|ka|ki|ke|है|हैं|का|की|के|ആണ്|ആകുന്നു)?"
)
_CREDENTIAL_DIGITS = rf"(?:{_DIGIT_CHAR}(?:{_DIGIT_CHAR}|[ -]){{0,22}}{_DIGIT_CHAR}|{_DIGIT_CHAR}{{1,8}})"

_CREDENTIAL_PATTERN = re.compile(
    rf"{_BOUNDARY_START}{_NUMERIC_CREDENTIAL_LABEL}\s*{_CREDENTIAL_CONNECTOR}\s*{_CREDENTIAL_DIGITS}",
    flags=re.IGNORECASE,
)
_CREDENTIAL_AFTER_VALUE_PATTERN = re.compile(
    rf"{_BOUNDARY_START}{_CREDENTIAL_DIGITS}\s*(?:is|as|hai|है|ആണ്)?\s*"
    rf"(?:(?:my|the|mera|meri|apna|मेरा|मेरी|എന്റെ)\s+)?{_NUMERIC_CREDENTIAL_LABEL}{_BOUNDARY_END}",
    flags=re.IGNORECASE,
)

# 5. Long unlabeled digit sequences (9+ digits, continuous or space/dash grouped):
# covers full card numbers (13-19 digits) and full account numbers (9-18 digits).
_LONG_DIGIT_SEQUENCE_PATTERN = re.compile(
    rf"(?<!{_DIGIT_CHAR})(?:{_DIGIT_CHAR}[ -]?){{8,22}}{_DIGIT_CHAR}(?!{_DIGIT_CHAR})"
)

# 6. Explicit multilingual card-suffix phrases (exactly 4 digits in clear card-suffix context).
_FOUR_DIGITS = rf"({_DIGIT_CHAR}{{4}})(?![\d -]*{_DIGIT_CHAR})"
_CARD_SUFFIX_PATTERNS = (
    # English: "ending in 4821", "ending with 4821", "last four digits are 4821"
    re.compile(
        rf"\b(?:ending\s+(?:in|with)|last\s+(?:four|4)\s+(?:digits?\s*)?(?:are|is|of\s+card)?)\s*{_FOUR_DIGITS}",
        flags=re.IGNORECASE,
    ),
    # English: "card ... 4821" only when explicitly mentioning "card ending 4821" or "4821 card"
    re.compile(
        rf"\bcard\s+(?:ending\s+(?:in|with)?|last\s+(?:four|4))\s*{_FOUR_DIGITS}",
        flags=re.IGNORECASE,
    ),
    # Hinglish: "aakhri 4 digit 4821", "last char digit 4821"
    re.compile(
        rf"\b(?:aakhri|akhri|last)\s*(?:char|4|four)\s*(?:digits?|ank|number)?\s*(?:hai|hain|is|:)?\s*{_FOUR_DIGITS}",
        flags=re.IGNORECASE,
    ),
    # Hinglish: "4821 wala debit card", "4821 wali card"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s*(?:wala|wali|wale)\s*(?:(?:debit|credit|prepaid)\s+)?card\b",
        flags=re.IGNORECASE,
    ),
    # Hindi: "अंतिम चार अंक 4821", "आखिरी 4 अंक 4821"
    re.compile(
        rf"(?:अंतिम|आखिरी|आख़िरी|पिछले)\s*(?:चार|4|४)\s*(?:अंक|डिजिट)\s*(?:हैं|है|:)?\s*{_FOUR_DIGITS}",
    ),
    # Hindi: "4821 वाला कार्ड" / "4821 वाला डेबिट कार्ड"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s*(?:वाला|वाली)\s*(?:(?:डेबिट|क्रेडिट|प्रीपेड)\s+)?(?:कार्ड|card)",
        flags=re.IGNORECASE,
    ),
    # Malayalam: "അവസാന നാല് അക്കം 4821", "അവസാനത്തെ 4 അക്കം 4821"
    re.compile(
        rf"(?:അവസാന|അവസാനത്തെ)\s*(?:നാല്|4|൪)\s*(?:അക്കം|അക്കങ്ങൾ|ഡിജിറ്റ്)\s*(?:ആണ്|:)?\s*{_FOUR_DIGITS}",
    ),
    # Malayalam: "4821 എന്ന കാർഡ്", "4821 നമ്പറുള്ള ഡെബിറ്റ് കാർഡ്"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s*(?:എന്ന|നമ്പറുള്ള)\s*(?:(?:ഡെബിറ്റ്|ക്രെഡിറ്റ്|പ്രീപെയ്ഡ്)\s+)?(?:കാർഡ്|card)",
        flags=re.IGNORECASE,
    ),
)

# 7. Legitimate financial amount expressions (<= 8 integer digits; never 9+ digits).
_AMOUNT_NUMBER = rf"(?:{_DIGIT_CHAR}{{1,3}}(?:,{_DIGIT_CHAR}{{2,3}})+|{_DIGIT_CHAR}{{1,8}})(?:\.{_DIGIT_CHAR}{{1,2}})?"
_CURRENCY_SYMBOLS = r"(?:₹|INR|Rs\.?|USD|\$|रु\.?|रुपये|रुपए|രൂപ)"
_CURRENCY_WORDS = (
    r"(?:INR|Rs\.?|USD|rupees?|rupaye|rupaiye|bucks|lakhs?|lacs?|crores?|thousand|k"
    r"|रुपये|रुपए|रुपया|लाख|करोड़|हज़ार|हजार"
    r"|രൂപ|ലക്ഷം|ആയിരം|കോടി)"
)
_FINANCIAL_CONTEXT_WORDS = (
    r"(?:transfer|send|pay|payment|deposit|fixed\s+deposit|fd|rd|withdraw|withdrawal"
    r"|balance|minimum\s+balance|limit|fee|fees|charge|charges|emi|loan|interest|amount"
    r"|bhej|bhejo|bhejna|jama|nikaal|nikal"
    r"|ट्रांसफर|भेज|भेजो|भेजना|जमा|निकासी|बैलेंस|लिमिट|अमाउंट|ब्याज|डिपॉजिट|लोन"
    r"|ട്രാൻസ്ഫർ|അയയ്ക്ക|അയയ്ക്കണം|ബാലൻസ്|ലിമിറ്റ്|നിക്ഷേപം|നിക്ഷേപ|തുക|വായ്പ)"
)
_AMOUNT_PATTERNS = (
    # Currency symbol/prefix before amount: "₹2,000", "Rs. 500", "INR 25,000"
    re.compile(
        rf"{_CURRENCY_SYMBOLS}\s*{_AMOUNT_NUMBER}(?![\d -]*{_DIGIT_CHAR})",
        flags=re.IGNORECASE,
    ),
    # Amount followed by currency/unit word: "500 rupees", "2000 INR", "25000 रुपये", "2000 രൂപ"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_AMOUNT_NUMBER}\s*{_CURRENCY_WORDS}{_BOUNDARY_END}",
        flags=re.IGNORECASE,
    ),
    # Comma-grouped numbers: "2,000", "25,000", "2,50,000"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_DIGIT_CHAR}{{1,3}}(?:,{_DIGIT_CHAR}{{2,3}})+(?:\.{_DIGIT_CHAR}{{1,2}})?(?!{_DIGIT_CHAR})"
    ),
    # Financial verb/noun before amount: "Transfer 2000", "send 500", "deposit 25000"
    re.compile(
        rf"(?<!\w){_FINANCIAL_CONTEXT_WORDS}\s+(?:of\s+|for\s+|to\s+)?({_AMOUNT_NUMBER})(?![\d -]*{_DIGIT_CHAR})",
        flags=re.IGNORECASE,
    ),
    # Amount before financial verb/noun: "2000 bhejo", "25000 fixed deposit"
    re.compile(
        rf"(?<!{_DIGIT_CHAR})({_AMOUNT_NUMBER})\s+{_FINANCIAL_CONTEXT_WORDS}{_BOUNDARY_END}",
        flags=re.IGNORECASE,
    ),
)

# 8. Remaining unlabeled numeric sequences of 3+ digits (ambiguous bare 4-digit PINs, 6-digit OTPs, 3-digit CVVs).
_NUMERIC_SEQUENCE_PATTERN = re.compile(
    rf"(?<!{_DIGIT_CHAR})(?:{_DIGIT_CHAR}[ -]?){{2,18}}{_DIGIT_CHAR}(?!{_DIGIT_CHAR})"
)
_AMBIGUOUS_FOUR_DIGIT_PATTERN = re.compile(rf"^\s*{_DIGIT_CHAR}{{4}}\s*$")
_CREDENTIAL_KEYWORD_PATTERN = re.compile(
    r"(?<!\w)(?:pin|tpin|mpin|otp|cvv|cvc|password|passcode|passphrase|secret|token"
    r"|card\s*(?:number|no\.?)|account\s*(?:number|no\.?)"
    r"|पिन|एमपिन|टीपिन|ओटीपी|सीवीवी|सीवीसी|पासवर्ड"
    r"|പിൻ|എംപിൻ|ഒടിപി|ഓടിപി|സിവിവി|സിവിസി|പാസ്\u200cവേഡ്|പാസ്വേഡ്)(?!\w)",
    flags=re.IGNORECASE,
)
_SPOKEN_MOBILE_SPAN_PATTERN = re.compile(
    rf"(?<!{_DIGIT_CHAR})(?:\+?91[\s.\-]*|0[\s.\-]*)?(?:{_DIGIT_CHAR}[\s.\-]*){{9}}{_DIGIT_CHAR}(?![\s.\-]*{_DIGIT_CHAR})"
)


def is_ambiguous_four_digit_input(text: str) -> bool:
    """Return True when input is strictly a bare four-digit value (PIN vs card suffix)."""
    return bool(_AMBIGUOUS_FOUR_DIGIT_PATTERN.fullmatch(text))


def contains_credential_keyword(text: str) -> bool:
    """Return True when text explicitly mentions PIN, OTP, CVV, password, or secret keywords."""
    return bool(_CREDENTIAL_KEYWORD_PATTERN.search(text))


def extract_mobile_number(text: str) -> str | None:
    """Deterministically extract a single 10-digit Indian mobile number outside LLM usage.

    Rejects inputs with credential keywords, ambiguous bare 4-digit numbers,
    arbitrary 11-digit sequences, or numbers not matching ``^[6-9][0-9]{9}$``
    after optional ``+91``/``91`` or ``0`` trunk prefix.
    """
    if not text or not text.strip():
        return None
    if contains_credential_keyword(text) or is_ambiguous_four_digit_input(text):
        return None
    normalized_text = text.translate(_ASCII_TRANSLATION)
    matches = list(_SPOKEN_MOBILE_SPAN_PATTERN.finditer(normalized_text))
    if len(matches) != 1:
        return None
    digits = re.sub(r"\D", "", matches[0].group(0))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not re.fullmatch(r"[6-9][0-9]{9}", digits):
        return None
    return digits


def redact_mobile_numbers(text: str) -> str:
    """Redact mobile-number-length digit spans (including space/dot-separated digits)."""
    return _SPOKEN_MOBILE_SPAN_PATTERN.sub(_REDACTED, text)


def contains_explicit_credential(text: str) -> bool:
    """Return True if text contains a labeled credential, secret, or long card/account number."""
    if _KNOWN_SECRET_TOKEN_PATTERN.search(text):
        return True
    if _LABELED_SECRET_PATTERN.search(text):
        return True
    if _LABELED_PASSWORD_COLON_PATTERN.search(text):
        return True
    for match in _LABELED_PASSWORD_PHRASE_PATTERN.finditer(text):
        if match.group(2).lower() not in _PASSWORD_SAFE_WORDS:
            return True
    for match in _PASSWORD_AFTER_VALUE_PATTERN.finditer(text):
        if match.group(1).lower() not in _PASSWORD_SAFE_WORDS:
            return True
    if _CREDENTIAL_PATTERN.search(text):
        return True
    if _CREDENTIAL_AFTER_VALUE_PATTERN.search(text):
        return True
    if _LONG_DIGIT_SEQUENCE_PATTERN.search(text):
        return True
    return False


def _redact_passwords(text: str) -> str:
    text = _LABELED_PASSWORD_COLON_PATTERN.sub(_REDACTED, text)

    def replace_phrase(match: re.Match[str]) -> str:
        candidate = match.group(2)
        if candidate.lower() in _PASSWORD_SAFE_WORDS:
            return match.group(0)
        return _REDACTED

    def replace_after_value(match: re.Match[str]) -> str:
        candidate = match.group(1)
        if candidate.lower() in _PASSWORD_SAFE_WORDS:
            return match.group(0)
        return _REDACTED

    text = _LABELED_PASSWORD_PHRASE_PATTERN.sub(replace_phrase, text)
    return _PASSWORD_AFTER_VALUE_PATTERN.sub(replace_after_value, text)


def _strip_credentials(text: str) -> str:
    """Redact credentials, passwords, API keys, secrets, and 9+ digit card/account numbers."""
    text = _KNOWN_SECRET_TOKEN_PATTERN.sub(_REDACTED, text)
    text = _LABELED_SECRET_PATTERN.sub(_REDACTED, text)
    text = _redact_passwords(text)
    text = _CREDENTIAL_PATTERN.sub(_REDACTED, text)
    text = _CREDENTIAL_AFTER_VALUE_PATTERN.sub(_REDACTED, text)
    text = _LONG_DIGIT_SEQUENCE_PATTERN.sub(_REDACTED, text)
    return text


_CARD_SELECTION_PHRASE_PATTERNS = (
    # English: "credit card 4821", "debit card 4821", "card 4821", "the 4821 one", "4821 card"
    re.compile(
        rf"\b(?:(?:debit|credit|prepaid)\s+)?card\s+{_FOUR_DIGITS}",
        flags=re.IGNORECASE,
    ),
    re.compile(
        rf"\bthe\s+{_FOUR_DIGITS}\s+one\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s+(?:card|one)\b",
        flags=re.IGNORECASE,
    ),
)


def _extract_bare_or_spaced_four_digits(text: str) -> str | None:
    bare_match = _BARE_OR_SPACED_FOUR_DIGITS_RE.fullmatch(text)
    if not bare_match:
        return None
    raw = bare_match.group(1) or bare_match.group(2) or ""
    digits = re.sub(r"\s+", "", raw).translate(_ASCII_TRANSLATION)
    return digits if len(digits) == 4 else None


def extract_card_suffix(
    text: str,
    *,
    allow_bare_four_digits: bool = False,
) -> str | None:
    """Deterministically extract a 4-digit card suffix from safe card-suffix phrases.

    When ``allow_bare_four_digits`` is False (default), bare four-digit numbers
    and unlabeled phrases are rejected; only explicit multilingual card-suffix
    phrases are extracted. Credentials and digits inside full card/account
    numbers are always rejected.
    """
    if contains_credential_keyword(text) or contains_explicit_credential(text):
        return None
    if allow_bare_four_digits:
        bare_digits = _extract_bare_or_spaced_four_digits(text)
        if bare_digits is not None:
            return bare_digits
    elif is_ambiguous_four_digit_input(text):
        return None
    scrubbed = _strip_credentials(text)
    for pattern in _CARD_SUFFIX_PATTERNS:
        match = pattern.search(scrubbed)
        if match:
            return match.group(1).translate(_ASCII_TRANSLATION)
    if allow_bare_four_digits:
        for pattern in _CARD_SELECTION_PHRASE_PATTERNS:
            match = pattern.search(scrubbed)
            if match:
                return match.group(1).translate(_ASCII_TRANSLATION)
    return None


_ACCOUNT_SUFFIX_PATTERNS = (
    # English: "account ending 4821", "account ending in 4821", "savings account 4821"
    re.compile(
        rf"\b(?:account|savings|current|checking)\s+(?:ending\s+(?:in|with)?|last\s+(?:four|4)\s*(?:digits?)?)\s*{_FOUR_DIGITS}",
        flags=re.IGNORECASE,
    ),
    # English: "account 0001", "the 0001 one", "0001 account"
    re.compile(
        rf"\b(?:account|savings|current|checking)\s+{_FOUR_DIGITS}",
        flags=re.IGNORECASE,
    ),
    re.compile(
        rf"\bthe\s+{_FOUR_DIGITS}\s+one\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s+(?:account|one)\b",
        flags=re.IGNORECASE,
    ),
    # Hinglish: "4821 wala account", "4821 wali savings account"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s*(?:wala|wali|wale)\s*(?:(?:savings|current|checking)\s+)?account\b",
        flags=re.IGNORECASE,
    ),
    # Hindi: "4821 वाला खाता", "4821 वाला सेविंग्स खाता"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s*(?:वाला|वाली)\s*(?:(?:सेविंग्स|बचत|करंट|चालू)\s+)?(?:खाता|अकाउंट|account)",
        flags=re.IGNORECASE,
    ),
    # Malayalam: "4821 എന്ന അക്കൗണ്ട്"
    re.compile(
        rf"(?<!{_DIGIT_CHAR}){_FOUR_DIGITS}\s*(?:എന്ന|നമ്പറുള്ള)\s*(?:(?:സേവിംഗ്സ്|കറന്റ്)\s+)?(?:അക്കൗണ്ട്|account)",
        flags=re.IGNORECASE,
    ),
)

_BARE_OR_SPACED_FOUR_DIGITS_RE = re.compile(
    rf"^\s*(?:({_DIGIT_CHAR}{{4}})|((?:{_DIGIT_CHAR}\s+){{3}}{_DIGIT_CHAR}))\s*[.,!?।]*\s*$"
)


def extract_account_suffix(
    text: str,
    *,
    allow_bare_four_digits: bool = False,
) -> str | None:
    """Deterministically extract a 4-digit account suffix from safe selection phrases."""
    if contains_credential_keyword(text) or contains_explicit_credential(text):
        return None
    if allow_bare_four_digits:
        bare_digits = _extract_bare_or_spaced_four_digits(text)
        if bare_digits is not None:
            return bare_digits
    elif is_ambiguous_four_digit_input(text):
        return None
    card_like = extract_card_suffix(text)
    if card_like is not None:
        return card_like
    scrubbed = _strip_credentials(text)
    for pattern in _ACCOUNT_SUFFIX_PATTERNS:
        match = pattern.search(scrubbed)
        if match:
            return match.group(1).translate(_ASCII_TRANSLATION)
    return None


def sanitize_text(
    text: str,
    *,
    allow_explicit_card_suffix: bool = False,
    preserve_amounts: bool = True,
) -> str:
    """Apply the unified security policy to user/agent text.

    - Always redacts credentials, secrets, API keys, passwords, and 9+ digit card/account numbers.
    - Always redacts bare/ambiguous 4-digit inputs.
    - Preserves explicit multilingual card-suffix phrases when ``allow_explicit_card_suffix`` is True.
    - Preserves legitimate financial amounts when ``preserve_amounts`` is True.
    - Redacts any remaining unlabeled 3+ digit numbers.
    """
    if is_ambiguous_four_digit_input(text):
        return _REDACTED

    text = _strip_credentials(text)

    protected: list[str] = []

    def protect_span(span_text: str) -> str:
        token = f"SAFEVALTOKEN{len(protected)}ENDTOKEN"
        protected.append(span_text)
        return token

    if allow_explicit_card_suffix:
        for pattern in _CARD_SUFFIX_PATTERNS:
            def _protect_suffix(match: re.Match[str]) -> str:
                suffix = match.group(1)
                start, end = match.span(1)
                full_start, _ = match.span(0)
                rel_start = start - full_start
                rel_end = end - full_start
                whole = match.group(0)
                return whole[:rel_start] + protect_span(suffix) + whole[rel_end:]

            text = pattern.sub(_protect_suffix, text)

    if preserve_amounts:
        for pattern in _AMOUNT_PATTERNS:
            def _protect_amount(match: re.Match[str]) -> str:
                if match.lastindex:
                    val = match.group(1)
                    start, end = match.span(1)
                    full_start, _ = match.span(0)
                    rel_start = start - full_start
                    rel_end = end - full_start
                    whole = match.group(0)
                    return whole[:rel_start] + protect_span(val) + whole[rel_end:]
                return protect_span(match.group(0))

            text = pattern.sub(_protect_amount, text)

    text = _NUMERIC_SEQUENCE_PATTERN.sub(_REDACTED, text)

    for index, original in enumerate(protected):
        text = text.replace(f"SAFEVALTOKEN{index}ENDTOKEN", original)

    return text
