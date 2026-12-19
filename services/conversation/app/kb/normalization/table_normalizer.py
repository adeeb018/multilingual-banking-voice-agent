
from __future__ import annotations

from typing import Any

from app.kb.schemas import (
    ContentType,
    KnowledgeRecord,
    SourceLocation,
)


def extract_cell_text(cell: dict[str, Any]) -> str:
    """
    Extract readable text from a table cell.

    Supports paragraphs, list items and nested tables.
    """

    parts = []

    for block in cell.get("content", []):
        block_type = block.get("type")

        if block_type in ("paragraph", "list_item", "heading"):
            text = block.get("text", block.get("title", "")).strip()

            if text:
                parts.append(text)

        elif block_type == "table":
            nested_text = extract_table_text(block)

            if nested_text:
                parts.append(nested_text)

    return " ".join(parts).strip()


def extract_table_text(table: dict[str, Any]) -> str:
    """
    Convert a nested table into readable text.
    """

    rows = []

    for row in table.get("rows", []):
        cells = [
            extract_cell_text(cell)
            for cell in row.get("cells", [])
        ]

        cells = [value for value in cells if value]

        if cells:
            rows.append(" | ".join(cells))

    return "; ".join(rows)


def extract_table_headers(
    rows: list[dict[str, Any]],
) -> list[str]:
    """
    Extract column headers from the first row.

    Empty header cells receive a fallback column name.
    """

    if not rows:
        return []

    headers = []

    for index, cell in enumerate(rows[0].get("cells", [])):
        header = extract_cell_text(cell)

        if not header:
            header = f"Column {index + 1}"

        headers.append(header)

    return headers


def normalize_table(
    table: dict[str, Any],
    *,
    product: str | None,
    section: str | None,
    subsection: str | None,
    heading_path: list[str],
    source_document: str,
    block_index: int,
    table_index: int,
) -> list[KnowledgeRecord]:
    """
    Convert a table into individual row-level records.

    Assumption:
        The first row contains column headers.

    Each subsequent non-empty row becomes one KnowledgeRecord.
    """

    rows = table.get("rows", [])

    if len(rows) < 2:
        return []

    headers = extract_table_headers(rows)

    records = []

    for row_index, row in enumerate(rows[1:], start=1):

        values = [
            extract_cell_text(cell)
            for cell in row.get("cells", [])
        ]

        # Skip completely empty rows.
        if not any(values):
            continue

        # Preserve all original values.
        content_parts = []

        for index, value in enumerate(values):

            if not value:
                continue

            if index < len(headers):
                header = headers[index]
            else:
                header = f"Column {index + 1}"

            content_parts.append(f"{header}: {value}")

        if not content_parts:
            continue

        row_content = "; ".join(content_parts)

        context = " > ".join(heading_path)

        retrieval_content = (
            f"{context}: {row_content}"
            if context
            else row_content
        )

        record = KnowledgeRecord(
            product=product,
            section=section,
            subsection=subsection,
            heading_path=heading_path.copy(),
            content_type=ContentType.TABLE_ROW,
            content=retrieval_content,
            table_headers=headers.copy(),
            table_values=values,
            source_document=source_document,
            source_location=SourceLocation(
                block_index=block_index,
                table_index=table_index,
                row_index=row_index,
            ),
            metadata={
                "header_row_index": 0,
                "table_row_index": row_index,
                "original_cell_count": len(values),
            },
        )

        records.append(record)

    return records
