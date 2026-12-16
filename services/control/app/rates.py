"""Exact rate lookups over the reviewed rate rows from the knowledge base.

A rate is read from the structured row the bank published, never from a
similarity search, so a neighbouring slab can't be quoted by mistake.
"""

import re
from dataclasses import dataclass
from typing import Any

DAYS_PER_MONTH = 365 / 12
_PART = re.compile(r"(\d+)\s*(day|month|year)s?", re.IGNORECASE)
_UNIT_DAYS = {"day": 1.0, "month": DAYS_PER_MONTH, "year": 365.0}
_LOAN_PREFIX = re.compile(r"^\d+[a-z]?_")

FD_PRODUCTS = {
    "fixed_deposit": "domestic_retail_fd",
    "nre_fd": "nre_fd",
    "nro_fd": "nro_fd",
}
MAX_TENURE_DAYS = 3650


@dataclass(frozen=True)
class RateRow:
    chunk_id: str
    product: str | None
    topic: str | None
    chunk_type: str | None
    payload: Any
    effective_date: str | None


class NoRate(LookupError):
    """The bank publishes no rate for this request."""


def tenure_days(months: int, days: int) -> float:
    return months * DAYS_PER_MONTH + days


def _days(text: str) -> float:
    parts = _PART.findall(text)
    if not parts:
        raise ValueError(f"no tenure in {text!r}")
    return sum(int(n) * _UNIT_DAYS[unit.lower()] for n, unit in parts)


@dataclass(frozen=True)
class Band:
    low: float
    high: float
    high_inclusive: bool


def tenure_band(text: str) -> Band:
    """`7 Days to 1 Month 15 Days`, `45 Months 1 Day to less than 60 Months`, or `12 months`."""
    ends = re.split(r"\s+to\s+", text.strip(), flags=re.IGNORECASE)
    if len(ends) == 1:
        value = _days(ends[0])
        return Band(value, value, True)
    if len(ends) != 2:
        raise ValueError(f"unreadable tenure {text!r}")
    exclusive = ends[1].lower().startswith("less than")
    return Band(_days(ends[0]), _days(ends[1]), not exclusive)


def _fd_rows(rows: list[RateRow], product: str) -> list[tuple[Band, RateRow]]:
    bands = [
        (tenure_band(row.payload["tenure"]), row)
        for row in rows
        if row.topic == "term_deposit_rate" and row.chunk_type == "row" and row.product == product
        and isinstance(row.payload, dict) and "tenure" in row.payload
    ]
    return sorted(bands, key=lambda b: b[0].high)


def find_fd_row(rows: list[RateRow], product: str, days: float) -> tuple[str, RateRow]:
    """The published band a tenure falls in. Bands are contiguous: each starts where the last ended."""
    bands = _fd_rows(rows, product)
    for i, (band, row) in enumerate(bands):
        if i == 0:
            above_start = days >= band.low - 1e-9
        else:
            previous = bands[i - 1][0]
            above_start = days > previous.high + 1e-9 if previous.high_inclusive else days >= previous.high - 1e-9
        below_end = days <= band.high + 1e-9 if band.high_inclusive else days < band.high - 1e-9
        if above_start and below_end:
            return row.payload["tenure"], row
    raise NoRate(product)


def fd_rate(rows: list[RateRow], product: str, months: int, days: int, senior_citizen: bool) -> dict[str, Any]:
    tenure, row = find_fd_row(rows, FD_PRODUCTS[product], tenure_days(months, days))
    payload = row.payload
    if product == "fixed_deposit":
        regular = payload.get("regular_callable_below_3cr")
        senior = payload.get("senior_citizen_callable_below_3cr")
    else:
        regular = payload.get("regular_below_3cr")
        senior = None
    rate = senior if senior_citizen and senior is not None else regular
    if rate is None:
        raise NoRate(product)
    return {
        "product": product,
        "tenure": tenure,
        "rate_pct": rate,
        "senior_citizen_rate_applied": senior_citizen and senior is not None,
        "senior_citizen_rate_pct": senior,
        "applies_to": "deposits below 3 crore",
        "non_callable_rate_pct": payload.get("regular_non_callable_1cr_to_3cr"),
        "non_callable_applies_to": "non-callable deposits from 1 crore to below 3 crore",
        "effective_date": row.effective_date,
        "source_id": row.chunk_id,
    }


def savings_rate(rows: list[RateRow]) -> dict[str, Any]:
    for row in rows:
        if row.topic == "interest_rate" and isinstance(row.payload, dict) and row.payload.get("slabs"):
            return {
                "product": "savings",
                "slabs": [
                    {k: slab.get(k) for k in ("from_inr", "to_inr_exclusive", "slab_type", "rate_pct")}
                    for slab in row.payload["slabs"]
                ],
                "same_for_senior_citizens": "senior_citizen" in row.payload.get("applies_to_customer_types", []),
                "effective_date": row.effective_date,
                "source_id": row.chunk_id,
            }
    raise NoRate("savings")


def loan_products(rows: list[RateRow]) -> dict[str, RateRow]:
    """Loan rows keyed by their published ID without its numbering: `2a_personal_loan` is `personal_loan`."""
    return {
        _LOAN_PREFIX.sub("", row.product): row
        for row in rows
        if row.topic == "loan" and row.chunk_type == "product" and row.product and isinstance(row.payload, dict)
    }


def loan_rate(row: RateRow, key: str) -> dict[str, Any]:
    payload = row.payload
    return {
        "product": "loan",
        "loan": key,
        "name": payload.get("name"),
        "max_rate_pct": payload.get("rate_max_pct"),
        "rate_as_printed": payload.get("rate_text_as_printed"),
        "processing_fee_as_printed": payload.get("processing_fee_text_as_printed"),
        "effective_date": row.effective_date,
        "source_id": row.chunk_id,
    }
