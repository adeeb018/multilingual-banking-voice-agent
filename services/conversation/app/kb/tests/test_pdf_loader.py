"""Unit tests for page-level PDF extraction and provenance."""

from pathlib import Path
from types import SimpleNamespace

import pdfplumber
import pytest

from app.kb.loaders.errors import DocumentLoadError
from app.kb.loaders.pdf_loader import load_pdf
from app.kb.schemas import ContentType


class FakePdf:
    def __init__(self) -> None:
        self.pages = [
            SimpleNamespace(
                extract_text=lambda: "Deposit Accounts Rate Senior citizen 1 year 7.50%",
                find_tables=lambda table_settings: [FakeTable()],
            ),
            SimpleNamespace(extract_text=lambda: "", find_tables=lambda table_settings: []),
        ]

    def __enter__(self) -> "FakePdf":
        return self

    def __exit__(self, *_: object) -> None:
        return None


class FakeTable:
    bbox = (0, 0, 3, 2)
    rows = [
        SimpleNamespace(cells=[(0, 0, 2, 1), None, (2, 0, 3, 1)]),
        SimpleNamespace(
            cells=[(0, 1, 1, 2), (1, 1, 2, 2), (2, 1, 3, 2)]
        ),
    ]

    def extract(self) -> list[list[str | None]]:
        return [
            ["Deposit Accounts", None, "Rate"],
            ["Senior citizen", "1 year", "7.50%"],
        ]


def test_pdf_extracts_each_page_tables_and_source_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "rates.pdf"
    pdf_path.write_bytes(b"mock pdf bytes")
    monkeypatch.setattr(pdfplumber, "open", lambda _path: FakePdf())

    result = load_pdf(pdf_path)

    assert result.statistics.page_count == 2
    assert result.statistics.paragraph_count == 1
    assert result.statistics.table_count == 1
    assert result.statistics.unverified_table_count == 1
    assert result.statistics.failed_table_count == 0
    assert result.empty_page_numbers == [2]
    text_block, table_block = result.content_blocks
    assert text_block.page_number == 1
    assert text_block.extraction_metadata["page_text"] is True
    assert table_block.page_number == 1
    assert table_block.structured_table is not None
    assert table_block.source_document == "rates.pdf"
    assert table_block.structured_table.table_identifier == "p01-t01"
    assert table_block.structured_table.page_number == 1
    assert table_block.structured_table.product_id is None
    assert table_block.structured_table.validation_status.value == "extracted_unverified"
    assert table_block.structured_table.headers == ["Deposit Accounts", None, "Rate"]
    assert table_block.structured_table.rows == [["Senior citizen", "1 year", "7.50%"]]
    assert table_block.structured_table.raw_rows == [
        ["Deposit Accounts", None, "Rate"],
        ["Senior citizen", "1 year", "7.50%"],
    ]
    assert table_block.structured_table.merged_cells[0]["column_span"] == 2
    assert table_block.extraction_metadata["validation_status"] == "extracted_unverified"
    assert table_block.extraction_metadata["requires_manual_review"] is True
    assert table_block.extraction_metadata["table_identifier"] == "p01-t01"
    assert table_block.extraction_metadata["table_settings"]["vertical_strategy"] == "lines"
    assert text_block.extraction_metadata["possible_table_text_overlap"] is True
    assert text_block.extraction_metadata["overlapping_table_ids"] == ["p01-t01"]
    assert text_block.extraction_metadata["table_text_overlap_ratio"] == 1.0
    assert text_block.retrieval_eligible is True
    assert "empty_pdf_page" in {warning.code for warning in result.warnings}


def test_malformed_pdf_fails_clearly(tmp_path: Path) -> None:
    malformed_pdf = tmp_path / "malformed.pdf"
    malformed_pdf.write_bytes(b"")

    with pytest.raises(DocumentLoadError, match="Unable to parse PDF"):
        load_pdf(malformed_pdf)


def test_individual_table_extraction_failure_is_recorded_without_losing_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "rates.pdf"
    pdf_path.write_bytes(b"mock pdf bytes")

    class BrokenTable:
        bbox = (0, 0, 1, 1)

        def extract(self) -> list[list[str | None]]:
            raise RuntimeError("corrupt table object")

    broken_page = SimpleNamespace(
        extract_text=lambda: "Page text remains available",
        find_tables=lambda table_settings: [BrokenTable()],
    )

    class OnePagePdf(FakePdf):
        def __init__(self) -> None:
            self.pages = [broken_page]

    monkeypatch.setattr(pdfplumber, "open", lambda _path: OnePagePdf())
    result = load_pdf(pdf_path)

    table_block = next(block for block in result.content_blocks if block.content_type is ContentType.TABLE)
    assert result.statistics.failed_table_count == 1
    assert table_block.extraction_metadata["validation_status"] == "failed"
    assert table_block.page_number == 1
    assert "pdf_table_extraction_failed" in table_block.extraction_metadata["warnings"]