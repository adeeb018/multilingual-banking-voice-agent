"""Source-grounded DOCX product boundary rules."""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum
from pathlib import Path


class HeadingRole(StrEnum):
    PRODUCT = "product_title"
    CATEGORY = "product_category"
    SUBSECTION = "subsection"
    UNCERTAIN = "uncertain_boundary"


# These title strings were confirmed from the standalone bold title sequences in
# the three source documents. Unknown product-like headings are never promoted.
_PRODUCT_TITLES: dict[str, frozenset[str]] = {
    "Assets_KB.docx": frozenset(
        {
            "AU Personal Loan",
            "AU Home Loan",
            "AU Vehicle Loan",
            "AU Loan Against Vehicle",
            "AU Micro Business Loan",
            "AU Working Capital Loans",
            "AU Term Loan",
            "AU Business Vehicle Loan",
            "AU Gold Loan",
        }
    ),
    "CASA+TD KB.docx": frozenset(
        {
            "AU Royale Savings Account",
            "AU Value Savings Account",
            "AU Digital Savings Account",
            "AU Kisan Savings Account",
            "AU Vikaas Savings Account",
            "AU Swadesh Savings Account",
            "AU Kids Savings Account",
            "AU BSBDA Savings Account",
            "AU Women Savings Account",
            "AU Platinum World Program",
            "AU Senior Citizen Savings Account",
            "AU Institution Savings Account",
            "AU NRI Savings Account",
            "AU Aarambh Savings Account",
            "AU Royale Savings Account for Company Secretaries",
            "AU Term Deposits",
            "AU Royale Business Program",
            "AU Royale Business for Chartered Accountants",
            "AU Royale Business for Company Secretaries",
            "AU Royale Business – Doctors",
            "AU Royale Business – Agri",
            "AU Royale Business – Pharma",
            "Institution Current Account",
        }
    ),
    "MF HI LI 3IN1 KB.docx": frozenset(
        {
            "AU Mutual Funds",
            "AU 3-in-1 Account",
            "AU Life Insurance",
            "AU Health Insurance",
        }
    ),
}

_CATEGORY_TITLES = {
    "CASA+TD KB.docx": frozenset({"Current Accounts"}),
}

_SUBSECTION_OVERRIDES = {
    "CASA+TD KB.docx": frozenset(
        {
            "AU FCNR (B) Deposit",
            "AU Planet First – Green Fixed Deposit",
        }
    ),
    "MF HI LI 3IN1 KB.docx": frozenset({"Savings Account"}),
}

_PRODUCT_LIKE = re.compile(
    r"\b(?:loan|loans|account|accounts|deposit|deposits|insurance|mutual funds?|business program)\b",
    re.IGNORECASE,
)
_AU_PREFIX = re.compile(r"^AU\b", re.IGNORECASE)


def normalize_heading(value: str) -> str:
    """Normalize Unicode punctuation and whitespace for title matching only."""
    text = unicodedata.normalize("NFKC", value)
    text = re.sub(r"^\d+[.)]\s*", "", text)
    return " ".join(text.strip().split())


def classify_heading(source_document: str, text: str) -> HeadingRole:
    """Classify only source-confirmed titles; flag unknown product-like AU labels."""
    title = normalize_heading(text)
    if title in _CATEGORY_TITLES.get(source_document, frozenset()):
        return HeadingRole.CATEGORY
    if title in _PRODUCT_TITLES.get(source_document, frozenset()):
        return HeadingRole.PRODUCT
    if title in _SUBSECTION_OVERRIDES.get(source_document, frozenset()):
        return HeadingRole.SUBSECTION
    if _AU_PREFIX.match(title) and _PRODUCT_LIKE.search(title):
        return HeadingRole.UNCERTAIN
    return HeadingRole.SUBSECTION


def make_product_id(source_document: str, title: str) -> str:
    """Create a deterministic document-scoped product ID from the source title."""
    stem = re.sub(r"[^a-z0-9]+", "-", Path(source_document).stem.casefold()).strip("-")
    slug = re.sub(r"[^a-z0-9]+", "-", normalize_heading(title).casefold()).strip("-")
    return f"{stem}:{slug}"


def is_standalone_bold_heading(paragraph_text: str, runs: list[tuple[str, bool | None]]) -> bool:
    """Recognize a short, fully-bold standalone label, not a bold phrase in prose."""
    text = paragraph_text.strip()
    nonempty_runs = [(value, bold) for value, bold in runs if value.strip()]
    if not text or len(text) > 100 or not nonempty_runs:
        return False
    if text.endswith((".", "!", "?")):
        return False
    if len(text.split()) > 12:
        return False
    return all(bold is True for _, bold in nonempty_runs)
