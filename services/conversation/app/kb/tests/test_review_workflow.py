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


def test_tables_on_page_returns_tables_for_single_table_page(tmp_path: Path) -> None:
    workflow = _make_workflow_with_table_pages(tmp_path, [(1, "p01-t01"), (2, "p02-t01")])

    tables = workflow.tables_on_page(1)

    assert len(tables) == 1
    assert tables[0]["table_id"] == "p01-t01"
    assert tables[0]["source_document"] == "rates.pdf"
    assert tables[0]["page_number"] == 1
    assert tables[0]["extraction_status"] == "extracted_unverified"
    assert tables[0]["review_status"] == "pending"
    assert tables[0]["raw_rows"] == [["Product", "Rate"], ["Product 1", "7.25%"]]
    assert tables[0]["table_bbox"] == [10.0, 20.0, 300.0, 400.0]


def test_tables_on_page_returns_multiple_tables_on_same_page(tmp_path: Path) -> None:
    workflow = _make_workflow_with_table_pages(
        tmp_path, [(1, "p01-t01"), (1, "p01-t02"), (1, "p01-t03"), (2, "p02-t01")]
    )

    tables = workflow.tables_on_page(1)

    assert len(tables) == 3
    assert [t["table_id"] for t in tables] == ["p01-t01", "p01-t02", "p01-t03"]
    for table in tables:
        assert table["page_number"] == 1
        assert table["extraction_status"] == "extracted_unverified"

    tables_page_2 = workflow.tables_on_page(2)
    assert len(tables_page_2) == 1
    assert tables_page_2[0]["table_id"] == "p02-t01"


def test_tables_on_page_returns_empty_for_page_without_tables(tmp_path: Path) -> None:
    workflow = _make_workflow_with_table_pages(tmp_path, [(1, "p01-t01")])

    assert workflow.tables_on_page(2) == []
    assert workflow.tables_on_page(99) == []
    assert workflow.tables_on_page(0) == []


def test_tables_on_page_includes_all_required_fields(tmp_path: Path) -> None:
    from app.kb.manual_validation import OriginalTableSnapshot
    from app.kb.schemas import TableHeaderGroup

    workflow = _make_workflow_with_table_pages(tmp_path, [(1, "p01-t01")])

    raw_rows = [["Account", "Rate"], ["Savings", "2.50%"]]
    merged_cell = {
        "row_start": 0,
        "row_span": 1,
        "column_start": 0,
        "column_span": 2,
        "bbox": [115.5, 137.46, 685.26, 145.74],
        "value": "Deposit Accounts",
    }
    header_group = TableHeaderGroup(
        row_start=0,
        rows=[raw_rows[0]],
        evidence="leading structural header candidate; not expanded across merged cells",
    )
    source = workflow._tables["p01-t01"]
    source["snapshot"] = OriginalTableSnapshot(
        raw_rows=raw_rows,
        candidate_header_rows=[raw_rows[0]],
        candidate_header_groups=[header_group.model_dump(mode="json")],
        merged_cells=[merged_cell],
        extraction_metadata={"structured_table": {}, "content_block": {}},
        table_bbox=[50.0, 100.0, 550.0, 200.0],
    )
    source["extraction_warnings"] = ["pdf_table_column_alignment_unverified"]
    source["extraction_status"] = "extracted_unverified"

    tables = workflow.tables_on_page(1)
    assert len(tables) == 1
    table = tables[0]
    assert table["table_id"] == "p01-t01"
    assert table["source_document"] == "rates.pdf"
    assert table["page_number"] == 1
    assert table["extraction_status"] == "extracted_unverified"
    assert table["review_status"] == "pending"
    assert table["extraction_warnings"] == ["pdf_table_column_alignment_unverified"]
    assert table["raw_rows"] == raw_rows
    assert table["candidate_header_rows"] == [raw_rows[0]]
    assert table["header_groups"] == [
        {"row_start": 0, "rows": [raw_rows[0]], "evidence": header_group.evidence}
    ]
    assert table["merged_cells"] == [merged_cell]
    assert table["table_bbox"] == [50.0, 100.0, 550.0, 200.0]


def test_tables_on_page_does_not_create_or_modify_drafts(tmp_path: Path) -> None:
    workflow = _make_workflow_with_table_pages(tmp_path, [(1, "p01-t01"), (1, "p01-t02")])

    before = set(workflow.drafts_dir.iterdir()) if workflow.drafts_dir.exists() else set()

    workflow.tables_on_page(1)
    workflow.tables_on_page(2)

    after = set(workflow.drafts_dir.iterdir()) if workflow.drafts_dir.exists() else set()
    assert before == after, f"Draft files changed: {before} vs {after}"
    assert not workflow.state_path.exists()


def test_tables_on_page_preserves_existing_draft_for_resume(tmp_path: Path) -> None:
    workflow = _make_workflow_with_table_pages(tmp_path, [(1, "p01-t02")])

    from app.kb.manual_validation import ManualTableReview

    draft_path = workflow._draft_path("p01-t02")
    review = ManualTableReview.new_pending(
        original_table_id="p01-t02",
        source_document="rates.pdf",
        source_page_number=1,
        original_extraction=workflow._tables["p01-t02"]["snapshot"],
    )
    review.reviewer_notes = "Existing draft notes before inspection."
    workflow._write_json(draft_path, review.model_dump(mode="json"))

    tables = workflow.tables_on_page(1)

    resumed = workflow.load_draft("p01-t02")
    assert resumed.reviewer_notes == "Existing draft notes before inspection."
    assert resumed.original_table_id == "p01-t02"
    assert resumed.source_page_number == 1

    assert len(tables) == 1
    assert tables[0]["table_id"] == "p01-t02"


def test_missing_source_page_review_keeps_extraction_warnings_outstanding(tmp_path: Path) -> None:
    workflow = _make_workflow(tmp_path)

    workflow.list_status()

    report = (workflow.output_dir / workflow.MARKDOWN_FILENAME).read_text(encoding="utf-8")
    assert "p01-t01" in report
    assert "pending" in report
    assert "Manual source-page review has not been completed" in report
    assert "pdf_table_column_alignment_unverified" in report


def _make_workflow_with_table_pages(
    tmp_path: Path, table_entries: list[tuple[int, str]]
) -> PDFTableReviewWorkflow:
    output_dir = tmp_path / "processed"
    source_dir = tmp_path / "source"
    source_dir.mkdir(parents=True)
    blocks = []
    for page_number, table_id in table_entries:
        raw_rows = [["Product", "Rate"], [f"Product {page_number}", "7.25%"]]
        table = StructuredTable(
            headers=raw_rows[0],
            rows=raw_rows[1:],
            raw_rows=raw_rows,
            header_rows=[raw_rows[0]],
            column_order=raw_rows[0],
            table_identifier=table_id,
            source_document="rates.pdf",
            page_number=page_number,
            merged_cells=[{"row_start": 0, "column_start": 0, "row_span": 1, "column_span": 2}],
            extraction_metadata={"raw_cell_values": raw_rows, "validation_status": "extracted_unverified"},
        )
        blocks.append(
            ContentBlock(
                source_document="rates.pdf",
                document_type=DocumentType.PDF,
                page_number=page_number,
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


def test_page_cli_displays_tables_on_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    workflow = _make_workflow_with_table_pages(
        tmp_path, [(1, "p01-t01"), (1, "p01-t02"), (2, "p02-t01")]
    )

    result = main(
        [
            "--output-dir",
            str(workflow.output_dir),
            "--source-dir",
            str(workflow.source_dir),
            "page",
            "1",
        ]
    )
    output = capsys.readouterr().out

    assert result == 0
    assert "Table: p01-t01" in output
    assert "Table: p01-t02" in output
    assert "Extraction status: extracted_unverified" in output
    assert "Manual review status: pending" in output
    assert "Raw extracted rows (zero-based row index):" in output
    assert "Row 0:" in output
    assert "Row 1:" in output
    assert "Candidate headers:" in output
    assert "Candidate header groups:" in output
    assert "Merged cells:" in output
    assert "Table bounding box:" in output
    assert "Extraction warnings:" in output


def test_page_cli_no_tables_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    workflow = _make_workflow_with_table_pages(tmp_path, [(1, "p01-t01")])

    result = main(
        [
            "--output-dir",
            str(workflow.output_dir),
            "--source-dir",
            str(workflow.source_dir),
            "page",
            "5",
        ]
    )
    output = capsys.readouterr().out

    assert result == 0
    assert "No PDF tables found on page 5." in output
