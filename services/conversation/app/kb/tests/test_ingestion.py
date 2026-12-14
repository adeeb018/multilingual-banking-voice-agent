"""Ingestion validation, output, and opt-in real-source integration tests."""

from pathlib import Path

import pytest
from docx import Document

from app.kb.config import EXPECTED_DOCUMENTS, KBConfig
from app.kb.ingestion import ingestion_service as service_module
from app.kb.ingestion.ingestion_service import (
    IngestionService,
    MissingSourceDocumentsError,
)
from app.kb.schemas import (
    ContentBlock,
    ContentType,
    DocumentExtraction,
    DocumentType,
    ExtractionStatistics,
    StructuredTable,
)


def config_for(tmp_path: Path, source: Path) -> KBConfig:
    return KBConfig(
        project_root=tmp_path,
        source_dir=source,
        output_dir=tmp_path / "processed",
    )


def test_missing_documents_reports_every_expected_path(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    service = IngestionService(config_for(tmp_path, source_dir))

    with pytest.raises(MissingSourceDocumentsError) as error:
        service.ingest()

    for filename in EXPECTED_DOCUMENTS:
        assert str(source_dir / filename) in str(error.value)
    assert len(error.value.missing_paths) == 4


def test_combined_ingestion_dispatches_all_files_and_writes_json_and_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    for filename in EXPECTED_DOCUMENTS:
        (source_dir / filename).write_bytes(b"placeholder")

    # Use real DOCX loading for the three Word sources.
    for filename in EXPECTED_DOCUMENTS[:3]:
        document = Document()
        document.add_heading(filename, level=1)
        document.add_paragraph("Customer rates include 7.25%.")
        document.save(source_dir / filename)

    real_docx_loader = service_module.load_docx
    monkeypatch.setattr(service_module, "load_docx", real_docx_loader)
    monkeypatch.setattr(
        service_module,
        "load_pdf",
        lambda path: DocumentExtraction(
            source_document=path.name,
            document_type=DocumentType.PDF,
            content_blocks=[
                ContentBlock(
                    source_document=path.name,
                    document_type=DocumentType.PDF,
                    page_number=1,
                    content_type=ContentType.TABLE,
                    text="Table 1 on page 1 (1 data rows).",
                    structured_table=StructuredTable(
                        headers=["Tenure", "Rate"],
                        rows=[["1 year", "7.25%"]],
                        column_order=["Tenure", "Rate"],
                    ),
                    extraction_metadata={
                        "raw_cell_values": [["Tenure", "Rate"], ["1 year", "7.25%"]],
                        "table_identifier": "p01-t01",
                        "table_index_on_page": 1,
                        "validation_status": "extracted_unverified",
                        "requires_manual_review": True,
                    },
                )
            ],
            statistics=ExtractionStatistics(page_count=1, table_count=1),
        ),
    )

    service = IngestionService(config_for(tmp_path, source_dir))
    result = service.ingest()
    json_path, jsonl_path = service.write_outputs(result)

    assert [doc.source_document for doc in result.documents] == list(EXPECTED_DOCUMENTS)
    assert len(result.documents) == 4
    assert len(result.content_blocks) == 7
    assert json_path.is_file()
    assert jsonl_path.is_file()
    assert (service.config.output_dir / "knowledge_base_table_audit.json").is_file()
    audit_markdown = (service.config.output_dir / "knowledge_base_table_audit.md").read_text(encoding="utf-8")
    assert "p01-t01" in audit_markdown
    assert "extracted_unverified" in audit_markdown
    assert '"7.25%"' in json_path.read_text(encoding="utf-8")
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 7


@pytest.mark.kb_integration
def test_actual_source_documents_ingest_when_explicitly_enabled(tmp_path: Path) -> None:
    import os

    if os.getenv("RUN_KB_INTEGRATION") != "1":
        pytest.skip("Set RUN_KB_INTEGRATION=1 to process the original source documents.")

    config = KBConfig.from_environment().model_copy(update={"output_dir": tmp_path})
    result = IngestionService(config).ingest()

    assert len(result.documents) == 4
    assert {document.source_document for document in result.documents} == set(EXPECTED_DOCUMENTS)
    pdf_document = next(document for document in result.documents if document.document_type.value == "pdf")
    assert pdf_document.statistics.page_count == 7
    assert pdf_document.statistics.table_count == 11
    assert pdf_document.statistics.unverified_table_count == 11
    assert pdf_document.statistics.validated_table_count == 0
    assert len(result.table_audit) == 11
    assert all(
        entry.source_document == pdf_document.source_document
        and 1 <= entry.page_number <= 7
        for entry in result.table_audit
    )
    pdf_tables = {
        block.extraction_metadata["table_identifier"]: block.structured_table
        for block in pdf_document.content_blocks
        if block.content_type.value == "table" and block.structured_table is not None
    }
    assert pdf_tables["p01-t02"].raw_rows[6][5].startswith("(a). For balances")
    assert pdf_tables["p02-t01"].raw_rows[6][4:7] == ["3.50%", "4.00%", "-"]
    assert pdf_tables["p03-t01"].raw_rows[3][6] == "6.35%"
    assert pdf_tables["p03-t01"].raw_rows[15][4:9] == [
        "5.30%",
        "4.65%",
        "4.30%",
        "4.45%",
        "4.45%",
    ]
    assert pdf_tables["p03-t02"].raw_rows[6][4:6] == ["Up to 22%", "Up to 2%"]
    fd_table = next(entry for entry in result.table_audit if entry.table_identifier == "p02-t01")
    assert len(fd_table.extracted_header_groups) >= 2
    assert any(
        "NRO (All Maturities)" in " ".join(str(cell) for row in group.rows for cell in row)
        for group in fd_table.extracted_header_groups
    )

    expected_product_titles = {
        "Assets_KB.docx": {
            "AU Personal Loan", "AU Home Loan", "AU Vehicle Loan",
            "AU Loan Against Vehicle", "AU Micro Business Loan",
            "AU Working Capital Loans", "AU Term Loan",
            "AU Business Vehicle Loan", "AU Gold Loan",
        },
        "CASA+TD KB.docx": {
            "AU Royale Savings Account", "AU Value Savings Account",
            "AU Digital Savings Account", "AU Kisan Savings Account",
            "AU Vikaas Savings Account", "AU Swadesh Savings Account",
            "AU Kids Savings Account", "AU BSBDA Savings Account",
            "AU Women Savings Account", "AU Platinum World Program",
            "AU Senior Citizen Savings Account", "AU Institution Savings Account",
            "AU NRI Savings Account", "AU Aarambh Savings Account",
            "AU Royale Savings Account for Company Secretaries", "AU Term Deposits",
            "AU Royale Business Program", "AU Royale Business for Chartered Accountants",
            "AU Royale Business for Company Secretaries", "AU Royale Business – Doctors",
            "AU Royale Business – Agri", "AU Royale Business – Pharma",
            "Institution Current Account",
        },
        "MF HI LI 3IN1 KB.docx": {
            "AU Mutual Funds", "AU 3-in-1 Account", "AU Life Insurance", "AU Health Insurance",
        },
    }
    for doc in result.documents:
        if doc.document_type.value != "docx":
            continue
        product_headings = {
            block.text.strip().removeprefix("1. ").removeprefix("2. ").removeprefix("3. ").removeprefix("4. ").removeprefix("5. ").removeprefix("6. ").removeprefix("7. ")
            for block in doc.content_blocks
            if block.content_type.value == "heading"
            and block.extraction_metadata.get("heading_role") == "product_title"
        }
        assert product_headings == expected_product_titles[doc.source_document]
        for block in doc.content_blocks:
            if block.content_type.value == "table":
                assert block.structured_table is not None
                assert block.structured_table.raw_rows == block.extraction_metadata["raw_cell_values"]
                assert block.structured_table.table_identifier == block.extraction_metadata["table_identifier"]
                assert block.structured_table.product_id == block.product_id
                assert block.structured_table.section_path == block.section_path
                assert block.parent_section_id is not None
                assert block.product_id is not None
        product_ids = {
            block.product_id
            for block in doc.content_blocks
            if block.product_id is not None
        }
        assert len(product_ids) >= len(expected_product_titles[doc.source_document]) - 1
        section_ids = {
            block.section_id
            for block in doc.content_blocks
            if block.section_id is not None
        }
        for block in doc.content_blocks:
            if block.parent_section_id is not None:
                assert block.parent_section_id in section_ids

        for heading in doc.content_blocks:
            if heading.extraction_metadata.get("heading_role") != "product_title":
                continue
            next_product = next(
                (
                    candidate.extraction_metadata["sequence_index"]
                    for candidate in doc.content_blocks
                    if candidate.extraction_metadata.get("heading_role") == "product_title"
                    and candidate.extraction_metadata["sequence_index"]
                    > heading.extraction_metadata["sequence_index"]
                ),
                float("inf"),
            )
            following_paragraph = next(
                (
                    block
                    for block in doc.content_blocks
                    if block.content_type.value == "paragraph"
                    and block.extraction_metadata["sequence_index"]
                    > heading.extraction_metadata["sequence_index"]
                    and block.extraction_metadata["sequence_index"] < next_product
                    and block.text.strip()
                ),
                None,
            )
            if following_paragraph is not None:
                assert following_paragraph.product_id == heading.product_id
                assert following_paragraph.section_path[: len(heading.section_path)] == heading.section_path

        product_title_by_id = {
            block.product_id: block.text.strip()
            for block in doc.content_blocks
            if block.extraction_metadata.get("heading_role") == "product_title"
        }
        for block in doc.content_blocks:
            if block.product_id is not None:
                product_title = product_title_by_id[block.product_id]
                assert product_title in block.section_path

    page_text = next(
        block for block in pdf_document.content_blocks
        if block.content_type.value == "paragraph" and block.page_number == 1
    )
    assert page_text.extraction_metadata["page_contains_structured_tables"] is True
    assert page_text.extraction_metadata["possible_table_text_overlap"] is True
    assert page_text.extraction_metadata["overlapping_table_ids"] == ["p01-t01", "p01-t02", "p01-t03"]