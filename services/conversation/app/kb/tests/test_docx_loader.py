"""Unit tests for order-preserving DOCX extraction."""

from pathlib import Path

import pytest
from docx import Document

from app.kb.loaders.docx_loader import load_docx
from app.kb.loaders.errors import DocumentLoadError
from app.kb.processing.normalizer import normalize_extraction
from app.kb.processing.product_hierarchy import (
    HeadingRole,
    classify_heading,
    make_product_id,
)
from app.kb.schemas import (
    ContentBlock,
    ContentType,
    DocumentExtraction,
    DocumentType,
    ExtractionStatistics,
)


def make_docx(path: Path) -> Path:
    document = Document()
    document.add_heading("Deposits", level=1)
    document.add_paragraph("A paragraph with 7.25% and ₹10,000.")
    document.add_heading("Term deposits", level=2)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tenure"
    table.cell(0, 1).text = "Rate"
    table.cell(1, 0).text = "1 year"
    table.cell(1, 1).text = "7.25%"
    document.add_paragraph("")
    document.save(path)
    return path


def test_docx_extracts_heading_hierarchy_and_order(tmp_path: Path) -> None:
    result = load_docx(make_docx(tmp_path / "sample.docx"))

    assert [block.content_type for block in result.content_blocks] == [
        ContentType.HEADING,
        ContentType.PARAGRAPH,
        ContentType.HEADING,
        ContentType.TABLE,
        ContentType.PARAGRAPH,
    ]
    assert result.content_blocks[2].section == "Deposits > Term deposits"
    assert [block.extraction_metadata["sequence_index"] for block in result.content_blocks] == [1, 2, 3, 4, 5]
    assert all(block.page_number is None for block in result.content_blocks)


def test_docx_extracts_paragraphs_and_empty_paragraph_metadata(tmp_path: Path) -> None:
    result = load_docx(make_docx(tmp_path / "sample.docx"))
    paragraphs = [block for block in result.content_blocks if block.content_type is ContentType.PARAGRAPH]

    assert paragraphs[0].text == "A paragraph with 7.25% and ₹10,000."
    assert paragraphs[1].text == ""
    assert paragraphs[1].extraction_metadata["is_empty"] is True
    assert paragraphs[1].retrieval_eligible is False
    assert result.statistics.paragraph_count == 2
    assert result.statistics.empty_paragraph_count == 1


def test_docx_table_keeps_headers_rows_and_financial_values(tmp_path: Path) -> None:
    result = load_docx(make_docx(tmp_path / "sample.docx"))
    table_block = next(block for block in result.content_blocks if block.content_type is ContentType.TABLE)

    assert table_block.structured_table is not None
    assert table_block.structured_table.headers == ["Tenure", "Rate"]
    assert table_block.structured_table.column_order == ["Tenure", "Rate"]
    assert table_block.structured_table.rows == [["1 year", "7.25%"]]
    assert table_block.structured_table.raw_rows == [
        ["Tenure", "Rate"],
        ["1 year", "7.25%"],
    ]
    assert table_block.structured_table.header_groups == []
    assert table_block.structured_table.table_identifier == "docx:t0001"
    assert table_block.structured_table.source_document == "sample.docx"
    assert table_block.structured_table.page_number is None
    assert table_block.structured_table.product_id == table_block.product_id
    assert table_block.structured_table.section_path == table_block.section_path
    assert table_block.structured_table.validation_status.value == "extracted_unverified"
    assert table_block.section == "Deposits > Term deposits"
    assert table_block.extraction_metadata["raw_cell_values"][1][1] == "7.25%"


def test_empty_or_malformed_docx_fails_clearly(tmp_path: Path) -> None:
    bad_docx = tmp_path / "empty.docx"
    bad_docx.write_bytes(b"")

    with pytest.raises(DocumentLoadError, match="Unable to parse DOCX"):
        load_docx(bad_docx)


def test_valid_but_empty_docx_is_reported(tmp_path: Path) -> None:
    empty_path = tmp_path / "blank.docx"
    Document().save(empty_path)

    result = load_docx(empty_path)

    assert "empty_document_content" in {warning.code for warning in result.warnings}


def test_unknown_product_like_heading_is_flagged_and_not_inherited(tmp_path: Path) -> None:
    path = tmp_path / "Assets_KB.docx"
    document = Document()
    for text in ("AU Home Loan", "AU New Deposit Account", "AU Vehicle Loan"):
        paragraph = document.add_paragraph()
        run = paragraph.add_run(text)
        run.bold = True
        document.add_paragraph(f"Description for {text}.")
    document.save(path)

    result = load_docx(path)
    product_paragraphs = {
        block.text: block.product_id
        for block in result.content_blocks
        if block.content_type is ContentType.PARAGRAPH and block.text.startswith("Description")
    }

    assert product_paragraphs["Description for AU Home Loan."] == "assets-kb:au-home-loan"
    assert product_paragraphs["Description for AU New Deposit Account."] is None
    assert product_paragraphs["Description for AU Vehicle Loan."] == "assets-kb:au-vehicle-loan"
    assert "uncertain_product_boundary" in {warning.code for warning in result.warnings}
    uncertain_heading = next(
        block for block in result.content_blocks
        if block.text == "AU New Deposit Account"
    )
    assert uncertain_heading.section_path == ["AU New Deposit Account"]


def test_source_confirmed_and_uncertain_product_title_classification() -> None:
    assert classify_heading("Assets_KB.docx", "AU Home Loan") is HeadingRole.PRODUCT
    assert classify_heading("CASA+TD KB.docx", "Current Accounts") is HeadingRole.CATEGORY
    assert classify_heading("MF HI LI 3IN1 KB.docx", "Savings Account") is HeadingRole.SUBSECTION
    assert classify_heading("Assets_KB.docx", "AU New Deposit Account") is HeadingRole.UNCERTAIN
    assert make_product_id("Assets_KB.docx", "AU Home Loan") == "assets-kb:au-home-loan"


def test_repeated_heading_labels_across_products_are_not_reported_as_duplicates() -> None:
    extraction = DocumentExtraction(
        source_document="sample.docx",
        document_type=DocumentType.DOCX,
        content_blocks=[
            ContentBlock(
                source_document="sample.docx",
                document_type=DocumentType.DOCX,
                product_id="product-a",
                section_path=["Product A", "Eligibility"],
                section="Product A > Eligibility",
                section_id="a-eligibility",
                content_type=ContentType.HEADING,
                text="Eligibility",
            ),
            ContentBlock(
                source_document="sample.docx",
                document_type=DocumentType.DOCX,
                product_id="product-a",
                section_path=["Product A", "Eligibility"],
                section="Product A > Eligibility",
                parent_section_id="a-eligibility",
                content_type=ContentType.PARAGRAPH,
                text="Applicants must be at least 18.",
            ),
            ContentBlock(
                source_document="sample.docx",
                document_type=DocumentType.DOCX,
                product_id="product-b",
                section_path=["Product B", "Eligibility"],
                section="Product B > Eligibility",
                section_id="b-eligibility",
                content_type=ContentType.HEADING,
                text="Eligibility",
            ),
            ContentBlock(
                source_document="sample.docx",
                document_type=DocumentType.DOCX,
                product_id="product-b",
                section_path=["Product B", "Eligibility"],
                section="Product B > Eligibility",
                parent_section_id="b-eligibility",
                content_type=ContentType.PARAGRAPH,
                text="Customers must meet KYC requirements.",
            ),
        ],
        statistics=ExtractionStatistics(heading_count=2, paragraph_count=2),
    )

    normalized = normalize_extraction(extraction)

    assert not any("repeated_heading" in warning.code for warning in normalized.warnings)
    assert normalized.content_blocks[0].extraction_metadata["same_label_other_product_ids"] == ["product-b"]


def test_repeated_heading_with_identical_content_is_reported_as_duplicate() -> None:
    source = "sample.docx"
    blocks = []
    for index in (1, 3):
        blocks.extend(
            [
                ContentBlock(
                    source_document=source,
                    document_type=DocumentType.DOCX,
                    product_id="product-a",
                    section_path=["Product A", "Eligibility"],
                    section="Product A > Eligibility",
                    section_id=f"eligibility-{index}",
                    parent_section_id="product-a-root",
                    content_type=ContentType.HEADING,
                    text="Eligibility",
                ),
                ContentBlock(
                    source_document=source,
                    document_type=DocumentType.DOCX,
                    product_id="product-a",
                    section_path=["Product A", "Eligibility"],
                    section="Product A > Eligibility",
                    parent_section_id=f"eligibility-{index}",
                    content_type=ContentType.PARAGRAPH,
                    text="Applicants must meet the stated age criteria.",
                ),
            ]
        )
    extraction = DocumentExtraction(
        source_document=source,
        document_type=DocumentType.DOCX,
        content_blocks=blocks,
        statistics=ExtractionStatistics(heading_count=2, paragraph_count=2),
    )

    normalized = normalize_extraction(extraction)

    assert sum(warning.code == "duplicate_heading_content" for warning in normalized.warnings) == 1