"""Reusable Indian-numbering spoken-number and currency formatter for TTS.

Strictly preserves exact numeric meaning, decimal precision, signs, ranges, and
units across English, Hindi, Hinglish, and Malayalam while leaving dates, URLs,
reference IDs, masked values, card suffixes, OTP/PIN/CVV contexts, and long digit
identifiers untouched.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_SUPPORTED_LANGS = frozenset({"en", "hi", "hinglish", "ml"})
_MAX_SAFE_INT = 999_999_999  # 99 crore 99 lakh 99 thousand 999

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)

_HI_DIGIT_WORDS = (
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस",
)
_HL_DIGIT_WORDS = (
    "shunya", "ek", "do", "teen", "chaar", "paanch", "chhe", "saat", "aath", "nau", "das",
)
_ML_DIGIT_WORDS = (
    "പൂജ്യം", "ഒന്ന്", "രണ്ട്", "മൂന്ന്", "നാല്", "അഞ്ച്", "ആറ്", "ഏഴ്", "എട്ട്", "ഒമ്പത്", "പത്ത്",
)

_LANG_WORDS: dict[str, dict[str, str]] = {
    "en": {
        "minus": "minus",
        "point": "point",
        "percent": "percent",
        "rupee": "rupee",
        "rupees": "rupees",
        "paisa": "paisa",
        "paise": "paise",
        "and": "and",
        "to": "to",
        "hundred": "hundred",
        "thousand": "thousand",
        "lakh": "lakh",
        "crore": "crore",
    },
    "hi": {
        "minus": "माइनस",
        "point": "दशमलव",
        "percent": "प्रतिशत",
        "rupee": "रुपया",
        "rupees": "रुपये",
        "paisa": "पैसा",
        "paise": "पैसे",
        "and": "और",
        "to": "से",
        "hundred": "सौ",
        "thousand": "हज़ार",
        "lakh": "लाख",
        "crore": "करोड़",
    },
    "hinglish": {
        "minus": "minus",
        "point": "point",
        "percent": "percent",
        "rupee": "rupaya",
        "rupees": "rupaye",
        "paisa": "paisa",
        "paise": "paise",
        "and": "aur",
        "to": "se",
        "hundred": "sau",
        "thousand": "hazaar",
        "lakh": "lakh",
        "crore": "crore",
    },
    "ml": {
        "minus": "മൈനസ്",
        "point": "പോയിന്റ്",
        "percent": "ശതമാനം",
        "rupee": "രൂപ",
        "rupees": "രൂപ",
        "paisa": "പൈസ",
        "paise": "പൈസ",
        "and": "ഉം",
        "to": "മുതൽ",
        "hundred": "നൂറ്",
        "thousand": "ആയിരം",
        "lakh": "ലക്ഷം",
        "crore": "കോടി",
    },
}

# Spans that must NEVER be rewritten by spoken-number conversion.
_PROTECTED_SPAN_RE = re.compile(
    r"(?:"
    r"\[REDACTED\]"
    r"|https?://\S+|www\.\S+|\S+@\S+\.\S+"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:AM|PM))?\b"
    r"|\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{2,4})?\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+\d{2,4}\b"
    r"|\b(?:ending\s+(?:in|with)|last\s+(?:four|4)(?:\s+digits?)?)\s+\d{4}\b"
    r"|अंतिम(?:\s+चार)?\s+अंक\s+\d{4}"
    r"|അവസാന(?:\s+നാല്)?\s+അക്കങ്ങൾ\s+\d{4}"
    r"|\b\d{4}\s+(?:wala|wali)\b"
    r"|\b(?:otp|t[- ]?pin|m[- ]?pin|pin|cvv|password)\b(?:\s*(?:is|:|=))?\s+\d+"
    r"|[X*x•]{2,}\d+"
    r"|\b[A-Z]{2,}[A-Z0-9]*[-_]\w+\b"
    r"|\b[A-Za-z]+\d+[A-Za-z0-9]*\b|\b\d+[A-Za-z][A-Za-z0-9]*\b"
    r"|\b\d{7,}\b"
    r")",
    re.IGNORECASE,
)

# Token matchers applied only to unprotected text segments.
_PERCENT_RANGE_RE = re.compile(
    r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*%\s*(?:[-–—]|to)\s*(-?\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"(-?)(?:₹|Rs\.?|INR)\s*(-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?!(?:\.\d|,\d|\w))",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*%")
_STANDALONE_NUMBER_RE = re.compile(
    r"(?<![\w.,/-])(-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|-?\d+\.\d+|-?\d+)(?![\w.,/-])"
)


def _norm_lang(language: str) -> str:
    return language if language in _SUPPORTED_LANGS else "en"


def _int_to_en_under_100(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    return _EN_TENS[tens] if ones == 0 else f"{_EN_TENS[tens]} {_EN_ONES[ones]}"


def _int_to_indian_words(n: int, lang: str) -> str:
    """Convert non-negative int (<= 99 crore...) into Indian-system spoken words."""
    words = _LANG_WORDS[lang]
    if n == 0:
        return _EN_ONES[0] if lang == "en" else _HL_DIGIT_WORDS[0] if lang == "hinglish" else _HI_DIGIT_WORDS[0] if lang == "hi" else _ML_DIGIT_WORDS[0]

    def _small(val: int) -> str:
        if lang == "en":
            if val < 100:
                return _int_to_en_under_100(val)
            h, rem = divmod(val, 100)
            return f"{_EN_ONES[h]} {words['hundred']}" if rem == 0 else f"{_EN_ONES[h]} {words['hundred']} {_int_to_en_under_100(rem)}"
        if lang == "hinglish":
            if val <= 10:
                return _HL_DIGIT_WORDS[val]
            return str(val)
        if lang == "hi":
            if val <= 10:
                return _HI_DIGIT_WORDS[val]
            return str(val)
        # ml
        if val <= 10:
            return _ML_DIGIT_WORDS[val]
        return str(val)

    parts: list[str] = []
    crore, rem = divmod(n, 10_000_000)
    lakh, rem = divmod(rem, 100_000)
    thousand, rem = divmod(rem, 1_000)
    hundred, ones = divmod(rem, 100)

    if crore:
        parts.append(f"{_small(crore)} {words['crore']}")
    if lakh:
        parts.append(f"{_small(lakh)} {words['lakh']}")
    if thousand:
        parts.append(f"{_small(thousand)} {words['thousand']}")
    if hundred:
        parts.append(f"{_small(hundred)} {words['hundred']}")
    if ones:
        parts.append(_small(ones))
    return " ".join(parts)


def _format_decimal_digits(frac: str, lang: str) -> str:
    if lang == "en":
        return " ".join(_EN_ONES[int(ch)] for ch in frac)
    if lang == "hinglish":
        return " ".join(_HL_DIGIT_WORDS[int(ch)] for ch in frac)
    if lang == "hi":
        return " ".join(_HI_DIGIT_WORDS[int(ch)] for ch in frac)
    return " ".join(_ML_DIGIT_WORDS[int(ch)] for ch in frac)


def _parse_exact_decimal(value: str | int | float | Decimal) -> tuple[bool, str, str] | None:
    """Return ``(is_negative, int_part_str, frac_part_str)`` preserving exact trailing digits."""
    if isinstance(value, bool):
        return None
    raw = str(value).strip().replace(",", "")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
        return None
    is_neg = raw.startswith("-")
    unsigned = raw[1:] if is_neg else raw
    if "." in unsigned:
        int_s, frac_s = unsigned.split(".", 1)
    else:
        int_s, frac_s = unsigned, ""
    try:
        Decimal(raw)
    except InvalidOperation:
        return None
    if int(int_s) > _MAX_SAFE_INT:
        return None
    return is_neg, int_s, frac_s


def format_spoken_number(
    value: str | int | float | Decimal,
    language: str = "en",
) -> str:
    """Format an exact number using Indian grouping (thousand, lakh, crore)."""
    lang = _norm_lang(language)
    parsed = _parse_exact_decimal(value)
    if parsed is None:
        return str(value)
    is_neg, int_s, frac_s = parsed
    words = _LANG_WORDS[lang]
    spoken = _int_to_indian_words(int(int_s), lang)
    if frac_s:
        spoken = f"{spoken} {words['point']} {_format_decimal_digits(frac_s, lang)}"
    if is_neg:
        spoken = f"{words['minus']} {spoken}"
    return spoken


def format_spoken_percentage(
    value: str | int | float | Decimal,
    language: str = "en",
) -> str:
    """Format a percentage preserving exact decimal precision (e.g., 6.75% -> six point seven five percent)."""
    lang = _norm_lang(language)
    raw = str(value).strip().rstrip("%").strip()
    if _parse_exact_decimal(raw) is None:
        return str(value)
    return f"{format_spoken_number(raw, lang)} {_LANG_WORDS[lang]['percent']}"


def format_spoken_currency(
    value: str | int | float | Decimal,
    language: str = "en",
) -> str:
    """Format an INR amount using lakhs and crores while preserving exact paise."""
    lang = _norm_lang(language)
    raw = re.sub(r"^(?:₹|Rs\.?|INR)\s*", "", str(value).strip(), flags=re.IGNORECASE)
    parsed = _parse_exact_decimal(raw)
    if parsed is None:
        return str(value)
    is_neg, int_s, frac_s = parsed
    words = _LANG_WORDS[lang]
    int_val = int(int_s)
    rupee_word = words["rupee"] if int_val == 1 else words["rupees"]
    spoken = f"{_int_to_indian_words(int_val, lang)} {rupee_word}"

    if frac_s and int(frac_s) != 0:
        if len(frac_s) <= 2:
            paise_val = int(frac_s.ljust(2, "0"))
            paisa_word = words["paisa"] if paise_val == 1 else words["paise"]
            spoken = f"{spoken} {words['and']} {_int_to_indian_words(paise_val, lang)} {paisa_word}"
        else:
            spoken = f"{format_spoken_number(f'{int_s}.{frac_s}', lang)} {words['rupees']}"
    if is_neg:
        spoken = f"{words['minus']} {spoken}"
    return spoken


def _convert_unprotected_segment(segment: str, lang: str) -> str:
    words = _LANG_WORDS[lang]

    def _repl_pct_range(match: re.Match[str]) -> str:
        lo = format_spoken_percentage(match.group(1), lang)
        hi = format_spoken_percentage(match.group(2), lang)
        return f"{lo} {words['to']} {hi}"

    def _repl_currency(match: re.Match[str]) -> str:
        prefix_sign = match.group(1)
        amount = match.group(2)
        if prefix_sign and not amount.startswith("-"):
            amount = f"-{amount}"
        return format_spoken_currency(amount, lang)

    def _repl_pct(match: re.Match[str]) -> str:
        return format_spoken_percentage(match.group(1), lang)

    def _repl_num(match: re.Match[str]) -> str:
        token = match.group(1)
        # Leave plain 4-digit years (1900-2099 without commas/decimals) untouched.
        if re.fullmatch(r"\d{4}", token) and 1900 <= int(token) <= 2099:
            return token
        return format_spoken_number(token, lang)

    out = _PERCENT_RANGE_RE.sub(_repl_pct_range, segment)
    out = _CURRENCY_RE.sub(_repl_currency, out)
    out = _PERCENT_RE.sub(_repl_pct, out)
    out = _STANDALONE_NUMBER_RE.sub(_repl_num, out)
    return out


def format_spoken_text(text: str, language: str = "en") -> str:
    """Convert numbers, INR amounts, and percentages to natural spoken forms safely."""
    if not isinstance(text, str) or not text:
        return text
    if language in {"kn", "ta", "bn", "od"}:
        # The speech provider reads numerals in the selected regional language.
        return text
    lang = _norm_lang(language)
    parts: list[str] = []
    last_end = 0
    for match in _PROTECTED_SPAN_RE.finditer(text):
        if match.start() > last_end:
            parts.append(_convert_unprotected_segment(text[last_end : match.start()], lang))
        parts.append(match.group(0))
        last_end = match.end()
    if last_end < len(text):
        parts.append(_convert_unprotected_segment(text[last_end:], lang))
    return "".join(parts)
