"""Convert parser table rows without discarding financial cell values."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from app.kb.schemas import ExtractionWarning, StructuredTable, TableHeaderGroup

_PERCENT_VALUE = re.compile(r"(?<![\d.,])(-?\d+(?:\.\d+)?)\s*%")
_TENURE_VALUE = re.compile(
    r"\b\d+\s*(?:days?|months?|years?)\b", re.IGNORECASE
)
_PLAIN_AMOUNT = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w.])")
_HEADER_TERMS = {
    "account", "annual fees", "category", "charges", "core", "credit cards",
    "deposit accounts", "domestic", "fee based services", "for amount < inr 3 cr",
    "interest rate", "interest rates", "minimum balance", "nature", "non resident",
    "normal", "regular", "rate of interest", "senior citizen", "tenure",
    "term deposits", "vehicle loan",
}
_HEADER_PHRASES = (
    "annual fee", "callable", "credit card", "deposit account", "domestic",
    "fcnr", "fixed deposit", "housing loan", "interest rate", "minimum balance",
    "nature", "nre", "nro", "non resident", "processing charge", "rate of interest",
    "regular", "senior citizen", "savings bank a/c", "savings variant", "tenure",
    "term deposit", "vehicle loan", "fee based service", "charges", "for amount",
)


def build_structured_table(
    raw_rows: Sequence[Sequence[str | None]] | None,
    *,
    page_number: int | None = None,
    sequence_index: int | None = None,
    merged_cells: list[dict[str, Any]] | None = None,
    physical_empty_cell_count: int | None = None,
    pdf_validation: bool = False,
) -> tuple[StructuredTable, list[ExtractionWarning]]:
    """Retain raw cells and candidate headers without reconstructing merged values."""
    rows = [list(row or []) for row in (raw_rows or [])]
    warnings: list[ExtractionWarning] = []

    if not rows:
        warnings.append(
            ExtractionWarning(
                code="empty_table",
                message="The parser returned a table with no rows.",
                page_number=page_number,
                sequence_index=sequence_index,
            )
        )
        headers: list[str | None] = []
        body_rows: list[list[str | None]] = []
    else:
        headers = rows[0]
        body_rows = rows[1:]
        empty_headers = sum(not (value or "").strip() for value in headers)
        if headers and empty_headers == len(headers):
            warnings.append(
                ExtractionWarning(
                    code="missing_table_headers",
                    message="The first extracted row is empty; header assignment is ambiguous.",
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )
        elif empty_headers:
            warnings.append(
                ExtractionWarning(
                    code="incomplete_table_headers",
                    message=(
                        f"{empty_headers} of {len(headers)} extracted header cells are blank; "
                        "merged-column alignment requires review."
                    ),
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )
        normalized_headers = [(value or "").strip().casefold() for value in headers]
        nonempty_headers = [value for value in normalized_headers if value]
        if len(nonempty_headers) != len(set(nonempty_headers)):
            warnings.append(
                ExtractionWarning(
                    code="duplicate_table_headers",
                    message="The extracted header row contains duplicate labels.",
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )
        if len(rows) == 1:
            warnings.append(
                ExtractionWarning(
                    code="header_only_table",
                    message="Only one row was extracted; confirm that it is a header.",
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )

    header_row_count = _candidate_header_row_count(rows) if pdf_validation else 0
    header_rows = rows[:header_row_count]
    header_groups = (
        _candidate_header_groups(rows, header_row_count)
        if pdf_validation
        else []
    )

    width = len(headers)
    for row_index, row in enumerate(body_rows, start=2):
        if len(row) != width:
            warnings.append(
                ExtractionWarning(
                    code="inconsistent_table_row_width",
                    message=(
                        f"Extracted row {row_index} has {len(row)} cells; "
                        f"the header has {width}. Cell alignment requires review."
                    ),
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )

    if pdf_validation:
        widest = max((len(row) for row in rows), default=0)
        narrowest = min((len(row) for row in rows), default=0)
        if widest != narrowest:
            warnings.append(
                ExtractionWarning(
                    code="inconsistent_table_row_lengths",
                    message=(
                        f"Extracted table rows vary from {narrowest} to {widest} cells; "
                        "possible cell shift or parser boundary mismatch."
                    ),
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )
        if width < 2 or width > 12:
            warnings.append(
                ExtractionWarning(
                    code="unexpected_column_count",
                    message=f"The extracted table has {width} columns; review its boundaries.",
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )
        if physical_empty_cell_count:
            warnings.append(
                ExtractionWarning(
                    code="empty_physical_cells",
                    message=(
                        f"{physical_empty_cell_count} bounded cells contain no extracted text. "
                        "They may be intentional blanks; compare with the page."
                    ),
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )
        for row_index, row in enumerate(rows):
            for column_index, cell in enumerate(row):
                if not cell or "%" not in cell:
                    continue
                parsed_values = _PERCENT_VALUE.findall(cell)
                if not parsed_values:
                    warnings.append(
                        ExtractionWarning(
                            code="unparsed_percentage_value",
                            message=f"A cell containing '%' could not be validated: {cell!r}.",
                            page_number=page_number,
                            sequence_index=sequence_index,
                        )
                    )
                elif any(float(value) > 100 or float(value) < 0 for value in parsed_values):
                    warnings.append(
                        ExtractionWarning(
                            code="suspicious_percentage_value",
                            message=f"A percentage is outside the 0–100 range: {cell!r}.",
                            page_number=page_number,
                            sequence_index=sequence_index,
                        )
                    )
                if width > 2 and column_index == 0:
                    warnings.append(
                        ExtractionWarning(
                            code="percentage_in_leading_column",
                            message=(
                                f"A percentage appears in the first of {width} columns "
                                f"at extracted row {row_index + 1}; check for shifted cells."
                            ),
                            page_number=page_number,
                            sequence_index=sequence_index,
                        )
                    )
        if not header_rows or not any((cell or "").strip() for row in header_rows for cell in row):
            warnings.append(
                ExtractionWarning(
                    code="unresolved_header_rows",
                    message="No non-empty candidate header rows were identified.",
                    page_number=page_number,
                    sequence_index=sequence_index,
                )
            )

    table = StructuredTable(
        headers=headers,
        rows=body_rows,
        column_order=list(headers)
        + [None] * max(0, max((len(row) for row in rows), default=0) - len(headers)),
        raw_rows=rows if pdf_validation else [],
        header_rows=header_rows,
        header_groups=header_groups,
        merged_cells=merged_cells or [],
    )
    return table, warnings


def _candidate_header_row_count(rows: list[list[str | None]]) -> int:
    """Find a conservative leading header band without rewriting any cell values."""
    if not rows:
        return 0
    for row_index, row in enumerate(rows):
        cells = [cell.strip() for cell in row if cell and cell.strip()]
        if not cells:
            continue
        value_cells = [cell for cell in cells if not _is_header_label(cell)]
        value_text = " ".join(value_cells)
        has_financial_value = bool(
            _PERCENT_VALUE.search(value_text)
            or re.search(
                r"(?:₹\s*\d|\bINR\s*\d|\bRs\.?\s*\d|\bUSD\s*[<>]=?\s*\d)",
                value_text,
                re.IGNORECASE,
            )
            or _TENURE_VALUE.search(value_text)
        )
        non_header_cells = value_cells
        looks_like_data = has_financial_value or (
            len(cells) >= 3 and len(non_header_cells) >= 2
        ) or (
            len(cells) >= 2
            and len(non_header_cells) >= 1
            and any(_PLAIN_AMOUNT.search(cell) for cell in cells)
        )
        if looks_like_data:
            # Keep at least the first row as a candidate header when a table's
            # initial band is itself ambiguous. Raw rows always remain intact.
            return max(1, row_index)
    # Keep all rows as candidates (and flag confidence externally) rather than
    # inventing a header/data boundary when the table is title-only or ambiguous.
    return len(rows)


def _candidate_header_groups(
    rows: list[list[str | None]],
    leading_header_count: int,
) -> list[TableHeaderGroup]:
    """Retain leading and repeated table-section header bands as raw row groups."""
    groups: list[TableHeaderGroup] = []
    if leading_header_count:
        groups.append(
            TableHeaderGroup(
                row_start=0,
                rows=rows[:leading_header_count],
                evidence="leading structural header candidate; not expanded across merged cells",
            )
        )

    index = leading_header_count
    while index < len(rows):
        row_text = " ".join(cell for cell in rows[index] if cell).casefold()
        is_section_start = any(
            phrase in row_text
            for phrase in (
                "non-resident accounts",
                "nro (all maturities)",
                "nre (all maturities)",
                "fcnr (b)",
            )
        )
        if not is_section_start:
            index += 1
            continue

        start = index
        end = index + 1
        while end < len(rows) and not _row_has_financial_values(rows[end]):
            end += 1
        groups.append(
            TableHeaderGroup(
                row_start=start,
                rows=rows[start:end],
                evidence="repeated section/header label followed by financial data",
            )
        )
        index = max(end, start + 1)
    return groups


def _row_has_financial_values(row: list[str | None]) -> bool:
    cells = [cell.strip() for cell in row if cell and cell.strip()]
    value_cells = [cell for cell in cells if not _is_header_label(cell)]
    value_text = " ".join(value_cells)
    return bool(
        _PERCENT_VALUE.search(value_text)
        or re.search(
            r"(?:₹\s*\d|\bINR\s*\d|\bRs\.?\s*\d|\bUSD\s*[<>]=?\s*\d)",
            value_text,
            re.IGNORECASE,
        )
        or (
            _TENURE_VALUE.search(value_text)
            and re.search(r"\bto\b", value_text, re.IGNORECASE)
        )
    )


def _is_header_label(cell: str) -> bool:
    normalized = cell.casefold().strip(" :.")
    return normalized in _HEADER_TERMS or any(
        phrase in normalized for phrase in _HEADER_PHRASES
    ) or bool(re.fullmatch(r"(?:[a-z]|\d+)[.)]?", normalized))