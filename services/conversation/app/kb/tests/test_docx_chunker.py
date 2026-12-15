
from types import SimpleNamespace

import pytest

from app.kb.chunking.docx_chunker import (
    chunk_docx_records,
    chunk_normalization_result,
)


def make_record(
    content,
    *,
    record_id="record_1",
    product="Savings",
    section="Accounts",
    subsection=None,
    heading_path=None,
    content_type="paragraph",
    block_index=0,
    table_index=None,
    row_index=None,
):
    return SimpleNamespace(
        record_id=record_id,
        product=product,
        section=section,
        subsection=subsection,
        heading_path=heading_path or ["Accounts"],
        content_type=content_type,
        content=content,
        table_headers=None,
        table_values=None,
        source_document="test.docx",
        source_location=SimpleNamespace(
            block_index=block_index,
            table_index=table_index,
            row_index=row_index,
        ),
        metadata={},
    )


def test_related_paragraphs_are_grouped():
    records = [
        make_record("First paragraph", record_id="r1", block_index=1),
        make_record("Second paragraph", record_id="r2", block_index=2),
    ]

    chunks = chunk_docx_records(records, max_tokens=500)

    assert len(chunks) == 1
    assert "First paragraph" in chunks[0].text
    assert "Second paragraph" in chunks[0].text
    assert chunks[0].metadata["record_count"] == 2


def test_different_products_are_not_grouped():
    records = [
        make_record("Savings details", product="Savings"),
        make_record("Loan details", product="Loans"),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2


def test_different_sections_are_not_grouped():
    records = [
        make_record("Account details", section="Accounts"),
        make_record("Card details", section="Cards"),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2


def test_token_limit_splits_chunks():
    records = [
        make_record("A" * 100, record_id="r1", block_index=1),
        make_record("B" * 100, record_id="r2", block_index=2),
    ]

    chunks = chunk_docx_records(records, max_tokens=30)

    assert len(chunks) == 2


def test_oversized_record_is_preserved():
    content = "A" * 1000
    records = [
        make_record(content),
    ]

    chunks = chunk_docx_records(records, max_tokens=10)

    assert len(chunks) == 1
    assert content in chunks[0].text
    assert chunks[0].metadata["oversized"] is True


def test_table_rows_are_preserved():
    records = [
        make_record(
            "Row one",
            record_id="r1",
            content_type="table_row",
            table_index=1,
            row_index=1,
        ),
        make_record(
            "Row two",
            record_id="r2",
            content_type="table_row",
            table_index=1,
            row_index=2,
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 1
    assert "Row one" in chunks[0].text
    assert "Row two" in chunks[0].text
    assert len(chunks[0].payload["records"]) == 2


def test_different_tables_are_not_grouped():
    records = [
        make_record(
            "First table row",
            content_type="table_row",
            table_index=1,
            row_index=1,
        ),
        make_record(
            "Second table row",
            content_type="table_row",
            table_index=2,
            row_index=1,
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2


def test_normalization_result_wrapper():
    records = [
        make_record("First paragraph"),
        make_record("Second paragraph", record_id="r2"),
    ]

    result = SimpleNamespace(records=records)

    chunks = chunk_normalization_result(result)

    assert len(chunks) == 1


def test_invalid_token_limit():
    with pytest.raises(ValueError):
        chunk_docx_records([], max_tokens=0)
