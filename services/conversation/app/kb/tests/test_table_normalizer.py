
import pytest

from app.kb.schemas import ContentType
from app.kb.normalization.table_normalizer import (
    extract_cell_text,
    extract_table_headers,
    normalize_table,
)


def make_cell(text):
    return {
        "content": [
            {
                "type": "paragraph",
                "text": text,
            }
        ] if text else []
    }


def make_table(rows):
    return {
        "type": "table",
        "rows": [
            {
                "cells": [make_cell(value) for value in row]
            }
            for row in rows
        ],
    }


def test_extract_cell_text():
    cell = make_cell("Savings Account")

    assert extract_cell_text(cell) == "Savings Account"


def test_extract_empty_cell():
    cell = make_cell("")

    assert extract_cell_text(cell) == ""


def test_extract_table_headers():
    table = make_table([
        ["Feature", "Details"],
        ["Balance", "Rs 2,000"],
    ])

    headers = extract_table_headers(table["rows"])

    assert headers == ["Feature", "Details"]


def test_normalize_simple_table():
    table = make_table([
        ["Parameter", "Details"],
        ["Balance", "Rs 2,000"],
        ["Annual Fee", "Rs 349 + GST"],
    ])

    records = normalize_table(
        table=table,
        product="AU Kisan Savings Account",
        section="Charges",
        subsection=None,
        heading_path=[
            "AU Kisan Savings Account",
            "Charges",
        ],
        source_document="CASA+TD KB.docx",
        block_index=0,
        table_index=0,
    )

    assert len(records) == 2

    first = records[0]

    assert first.content_type == ContentType.TABLE_ROW
    assert first.product == "AU Kisan Savings Account"
    assert first.section == "Charges"

    assert first.table_headers == [
        "Parameter",
        "Details",
    ]

    assert first.table_values == [
        "Balance",
        "Rs 2,000",
    ]

    assert "Parameter: Balance" in first.content
    assert "Details: Rs 2,000" in first.content


def test_table_context_is_preserved():
    table = make_table([
        ["Feature", "Details"],
        ["Cashback", "2%"],
    ])

    records = normalize_table(
        table=table,
        product="AU Kisan Savings Account",
        section="Benefits",
        subsection="Cashback",
        heading_path=[
            "AU Kisan Savings Account",
            "Benefits",
            "Cashback",
        ],
        source_document="CASA+TD KB.docx",
        block_index=3,
        table_index=0,
    )

    record = records[0]

    assert record.product == "AU Kisan Savings Account"
    assert record.section == "Benefits"
    assert record.subsection == "Cashback"

    assert record.heading_path == [
        "AU Kisan Savings Account",
        "Benefits",
        "Cashback",
    ]


def test_empty_rows_are_skipped():
    table = make_table([
        ["Parameter", "Details"],
        ["Balance", "Rs 2,000"],
        ["", ""],
        ["Annual Fee", "Rs 349"],
    ])

    records = normalize_table(
        table=table,
        product="Test Product",
        section="Charges",
        subsection=None,
        heading_path=["Test Product", "Charges"],
        source_document="test.docx",
        block_index=0,
        table_index=0,
    )

    assert len(records) == 2


def test_table_with_only_header_returns_no_records():
    table = make_table([
        ["Parameter", "Details"],
    ])

    records = normalize_table(
        table=table,
        product="Test Product",
        section="Charges",
        subsection=None,
        heading_path=["Test Product", "Charges"],
        source_document="test.docx",
        block_index=0,
        table_index=0,
    )

    assert records == []


def test_table_source_location_is_preserved():
    table = make_table([
        ["Feature", "Details"],
        ["Balance", "Rs 2,000"],
    ])

    records = normalize_table(
        table=table,
        product="Test Product",
        section="Charges",
        subsection=None,
        heading_path=["Test Product", "Charges"],
        source_document="test.docx",
        block_index=5,
        table_index=2,
    )

    location = records[0].source_location

    assert location.block_index == 5
    assert location.table_index == 2
    assert location.row_index == 1


def test_empty_header_gets_fallback_name():
    table = make_table([
        ["", "Details"],
        ["Balance", "Rs 2,000"],
    ])

    records = normalize_table(
        table=table,
        product="Test Product",
        section="Charges",
        subsection=None,
        heading_path=["Test Product", "Charges"],
        source_document="test.docx",
        block_index=0,
        table_index=0,
    )

    assert records[0].table_headers == [
        "Column 1",
        "Details",
    ]
