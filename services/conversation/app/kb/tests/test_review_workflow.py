"""Tests for the resumable, source-linked manual PDF-table review workflow."""

import json
from pathlib import Path

import pytest

from app.kb.manual_validation import (
    ManualTableReview,
    ManualValidationStatus,
    ReviewedColumn,
    ReviewedRow,
    ReviewedValue,
)
from app.kb.review_cli import main
from app.kb.review_workflow import PDFTableReviewWorkflow, ReviewWorkflowError
from app.kb.schemas import (
    ContentBlock,
    ContentType,
    DocumentType,
    IngestionResult,
    StructuredTable,
)


def _make_workflow(tmp_path: Path, table_count: int = 2) -> PDFTableReviewWorkflow:
    output_dir = tmp_path / "processed"
    source_dir = tmp_path / "source"
    source_dir.mkdir(parents=True)
    blocks = []
    for index in range(1, table_count + 1):
        page = index
        table_id = f"p{page:02d}-t01"
        raw_rows = [["Product", "Rate"], [f"Product {index}", "7.25%"]]
        table = StructuredTable(
            headers=raw_rows[0],
            rows=raw_rows[1:],
            raw_rows=raw_rows,
            header_rows=[raw_rows[0]],
            column_order=raw_rows[0],
            table_identifier=table_id,
            source_document="rates.pdf",
            page_number=page,
            merged_cells=[{"row_start": 0, "column_start": 0, "row_span": 1, "column_span": 2}],
            extraction_metadata={"raw_cell_values": raw_rows, "validation_status": "extracted_unverified"},
        )
        blocks.append(
            ContentBlock(
                source_document="rates.pdf",
                document_type=DocumentType.PDF,
                page_number=page,
                content_type=ContentType.TABLE,
                text=f"Table {table_id}",
                structured_table=table,
                extraction_metadata={
                    "table_identifier": table_id,
                    "validation_status": "extracted_unverified",
                    "warnings": ["pdf_table_column_alignment_unverified"],
                    "table_bbox": [10.0, 20.0, 300.0, 400.0],
                },
            )
        )
    result = IngestionResult(
        source_directory="source",
        documents=[],
        content_blocks=blocks,
    )
    output_dir.mkdir()
    (output_dir / "knowledge_base.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    (source_dir / "rates.pdf").write_bytes(b"not opened by workflow tests")
    return PDFTableReviewWorkflow(output_dir=output_dir, source_dir=source_dir)


def _complete_review(review: ManualTableReview) -> ManualTableReview:
    review.confirmed_columns = [
        ReviewedColumn(
            column_id="product",
            header="Product",
            header_path=["Product"],
            source_column_indices=[0],
            source_header_row_indices=[0],
        ),
        ReviewedColumn(
            column_id="rate",
            header="Rate",
            header_path=["Rate"],
            source_column_indices=[1],
            source_header_row_indices=[0],
            unit="percent",
            value_format="percentage",
        ),
    ]
    review.rows = [
        ReviewedRow(
            source_row_indices=[1],
            row_label="Product 1",
            values=[
                ReviewedValue(raw_value="Product 1"),
                ReviewedValue(raw_value="7.25%", unit="percent", value_format="percentage"),
            ],
        )
    ]
    review.validation_checklist = review.validation_checklist.model_copy(
        update={field: True for field in type(review.validation_checklist).model_fields}
    )
    review.effective_date = "Not stated in source"
    review.reviewer_notes = "Compared against the original PDF page."
    return review


def _write_draft(path: Path, review: ManualTableReview) -> None:
    path.write_text(review.model_dump_json(indent=2), encoding="utf-8")


def test_loads_and_lists_all_extracted_pdf_tables(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path, table_count=11)

    rows = workflow.list_status()

    assert len(rows) == 11
    assert workflow.table_ids[0] == "p01-t01"
    assert workflow.table_ids[-1] == "p11-t01"
    assert {row["validation_status"] for row in rows} == {"pending"}
    report = json.loads((workflow.output_dir / workflow.STATUS_FILENAME).read_text())
    assert len(report["tables"]) == 11


def test_cli_selects_table_and_creates_review_draft(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    workflow = _make_workflow(tmp_path)

    result = main(["--output-dir", str(workflow.output_dir), "--source-dir", str(workflow.source_dir), "review", "p01-t01"])
    output = capsys.readouterr().out

    assert result == 0
    assert "Table: p01-t01" in output
    assert "page 1" in output
    assert '"7.25%"' in output
    assert workflow._draft_path("p01-t01").is_file()


def test_saving_pending_review_and_resuming_preserves_previous_work(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)
    review, draft_path = workflow.create_or_resume_draft("p01-t01")
    review.reviewer_notes = "Header band needs visual confirmation."
    review.outstanding_issues = ["Senior-citizen column association is uncertain."]
    _write_draft(draft_path, review)

    saved = workflow.save_draft("p01-t01", ManualValidationStatus.PENDING)
    resumed, _ = workflow.create_or_resume_draft("p01-t01")

    assert saved.status == ManualValidationStatus.PENDING
    assert resumed.reviewer_notes == review.reviewer_notes
    assert resumed.outstanding_issues == review.outstanding_issues
    assert resumed.original_extraction.raw_rows == [["Product", "Rate"], ["Product 1", "7.25%"]]


def test_saving_validated_table_exports_canonical_review_and_provenance(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)
    review, draft_path = workflow.create_or_resume_draft("p01-t01")
    _write_draft(draft_path, _complete_review(review))

    saved = workflow.save_draft("p01-t01", ManualValidationStatus.VALIDATED)

    assert saved.status == ManualValidationStatus.VALIDATED
    assert saved.source_document == "rates.pdf"
    assert saved.source_page_number == 1
    assert saved.validation_timestamp is not None
    exported = json.loads((workflow.output_dir / workflow.VALIDATED_FILENAME).read_text())
    assert len(exported) == 1
    assert exported[0]["original_table_id"] == "p01-t01"
    status = json.loads((workflow.output_dir / workflow.STATUS_FILENAME).read_text())
    assert status["tables"][0]["source_document"] == "rates.pdf"
    assert status["tables"][0]["source_page_number"] == 1
    assert status["tables"][0]["validation_status"] == "validated"
    assert status["tables"][0]["outstanding_issues"] == []


def test_rejecting_table_requires_and_retains_reason(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)
    workflow.create_or_resume_draft("p01-t01")

    with pytest.raises(ReviewWorkflowError, match="require a non-empty rejection reason"):
        workflow.save_draft("p01-t01", ManualValidationStatus.REJECTED)

    rejected = workflow.save_draft(
        "p01-t01",
        ManualValidationStatus.REJECTED,
        rejection_reason="The extracted row boundaries do not match the visible source page.",
    )

    assert rejected.rejection_reason == "The extracted row boundaries do not match the visible source page."
    status = json.loads((workflow.output_dir / workflow.STATUS_FILENAME).read_text())
    assert status["tables"][0]["validation_status"] == "rejected"
    assert any("Rejected:" in issue for issue in status["tables"][0]["outstanding_issues"])


def test_raw_extraction_artifact_remains_byte_for_byte_unchanged(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)
    source_bytes = workflow.extraction_path.read_bytes()
    review, draft_path = workflow.create_or_resume_draft("p01-t01")
    _write_draft(draft_path, _complete_review(review))
    workflow.save_draft("p01-t01", ManualValidationStatus.VALIDATED)

    assert workflow.extraction_path.read_bytes() == source_bytes
    assert workflow.load_draft("p01-t01").original_extraction.raw_rows == [
        ["Product", "Rate"],
        ["Product 1", "7.25%"],
    ]


def test_validation_is_blocked_when_required_information_is_missing(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)
    review, draft_path = workflow.create_or_resume_draft("p01-t01")
    review.confirmed_columns = [
        ReviewedColumn(
            column_id="product",
            header="Product",
            header_path=["Product"],
            source_column_indices=[0],
        )
    ]
    review.rows = [
        ReviewedRow(source_row_indices=[1], row_label="Product 1", values=[])
    ]
    _write_draft(draft_path, review)

    with pytest.raises(ReviewWorkflowError, match="Cannot mark table validated") as error:
        workflow.save_draft("p01-t01", ManualValidationStatus.VALIDATED)

    message = str(error.value)
    assert "reviewer confirmations missing" in message.lower()
    assert "values for 1 confirmed columns" in message
    assert workflow._load_saved() == {}


def test_missing_source_page_review_keeps_extraction_warnings_outstanding(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)

    workflow.list_status()

    report = (workflow.output_dir / workflow.MARKDOWN_FILENAME).read_text(encoding="utf-8")
    assert "p01-t01" in report
    assert "pending" in report
    assert "Manual source-page review has not been completed" in report
    assert "pdf_table_column_alignment_unverified" in report
