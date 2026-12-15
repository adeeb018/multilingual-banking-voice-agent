"""Resumable manual review, validation, and reporting for extracted PDF tables."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.kb.manual_validation import (
    ManualTableReview,
    ManualValidationStatus,
    OriginalTableSnapshot,
)
from app.kb.schemas import ContentType, DocumentType, IngestionResult


class ReviewWorkflowError(ValueError):
    """Raised when a review cannot safely be loaded or saved."""


class PDFTableReviewWorkflow:
    """Work on a separate review store while preserving extraction artifacts."""

    STATE_FILENAME = "manual_table_reviews.json"
    VALIDATED_FILENAME = "validated_tables.json"
    STATUS_FILENAME = "review_status.json"
    MARKDOWN_FILENAME = "manual_table_validation_report.md"

    def __init__(self, output_dir: Path, source_dir: Path) -> None:
        self.output_dir = output_dir
        self.source_dir = source_dir
        self.extraction_path = output_dir / "knowledge_base.json"
        self.state_path = output_dir / self.STATE_FILENAME
        self.drafts_dir = output_dir / "table_review_drafts"
        self._result = self._load_extraction()
        self._tables = self._index_pdf_tables()

    def _load_extraction(self) -> IngestionResult:
        if not self.extraction_path.is_file():
            raise ReviewWorkflowError(
                f"Extracted knowledge base not found: {self.extraction_path}. "
                "Run the existing KB ingestion command first; reviews never trigger extraction."
            )
        try:
            return IngestionResult.model_validate_json(
                self.extraction_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            raise ReviewWorkflowError(
                f"Could not load extraction artifact {self.extraction_path}: {exc}"
            ) from exc

    def _index_pdf_tables(self) -> dict[str, dict[str, Any]]:
        tables: dict[str, dict[str, Any]] = {}
        for block in self._result.content_blocks:
            if (
                block.document_type != DocumentType.PDF
                or block.content_type != ContentType.TABLE
                or block.structured_table is None
            ):
                continue
            table = block.structured_table
            identifier = table.table_identifier or block.extraction_metadata.get(
                "table_identifier"
            )
            if not identifier:
                continue
            if identifier in tables:
                raise ReviewWorkflowError(f"Duplicate extracted PDF table ID: {identifier}")
            raw_rows = table.raw_rows or block.extraction_metadata.get("raw_cell_values", [])
            snapshot = OriginalTableSnapshot(
                raw_rows=[list(row) for row in raw_rows],
                candidate_header_rows=[list(row) for row in table.header_rows],
                candidate_header_groups=[
                    group.model_dump(mode="json") for group in table.header_groups
                ],
                merged_cells=[dict(cell) for cell in table.merged_cells],
                extraction_metadata={
                    "structured_table": dict(table.extraction_metadata),
                    "content_block": dict(block.extraction_metadata),
                },
                table_bbox=(
                    list(block.extraction_metadata.get("table_bbox"))
                    if block.extraction_metadata.get("table_bbox") is not None
                    else None
                ),
            )
            tables[str(identifier)] = {
                "source_document": block.source_document,
                "page_number": block.page_number or table.page_number or 0,
                "extraction_status": str(
                    block.extraction_metadata.get("validation_status", "extracted_unverified")
                ),
                "extraction_warnings": list(block.extraction_metadata.get("warnings", [])),
                "snapshot": snapshot,
            }
        return dict(sorted(tables.items()))

    @property
    def table_ids(self) -> list[str]:
        return list(self._tables)

    def tables_on_page(self, page_number: int) -> list[dict[str, Any]]:
        """Return read-only inspection info for every PDF table on a page.

        Includes table ID, source document, page number, extraction status,
        manual-review status, extraction warnings, raw rows, candidate header
        rows, candidate header groups, merged-cell metadata, and table bbox.

        Does not create drafts, modify persisted data, or validate tables.
        Returns an empty list when the page contains no tables.
        """
        saved = self._load_saved()
        result: list[dict[str, Any]] = []
        for table_id, source in self._tables.items():
            if source["page_number"] != page_number:
                continue
            snapshot = source["snapshot"]
            review = saved.get(table_id)
            result.append(
                {
                    "table_id": table_id,
                    "source_document": source["source_document"],
                    "page_number": source["page_number"],
                    "extraction_status": source["extraction_status"],
                    "review_status": review.status.value if review else "pending",
                    "extraction_warnings": list(source["extraction_warnings"]),
                    "raw_rows": [list(row) for row in snapshot.raw_rows],
                    "candidate_header_rows": [
                        list(row) for row in snapshot.candidate_header_rows
                    ],
                    "header_groups": [
                        {
                            "row_start": group["row_start"],
                            "rows": [list(row) for row in group["rows"]],
                            "evidence": group["evidence"],
                        }
                        for group in snapshot.candidate_header_groups
                    ],
                    "merged_cells": [dict(cell) for cell in snapshot.merged_cells],
                    "table_bbox": (
                        list(snapshot.table_bbox)
                        if snapshot.table_bbox is not None
                        else None
                    ),
                }
            )
        return result

    def _load_saved(self) -> dict[str, ManualTableReview]:
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            reviews = [ManualTableReview.model_validate(item) for item in data]
        except (OSError, json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise ReviewWorkflowError(f"Could not load saved manual reviews: {exc}") from exc
        by_id = {review.original_table_id: review for review in reviews}
        if len(by_id) != len(reviews):
            raise ReviewWorkflowError("Saved review store contains duplicate table IDs.")
        return by_id

    def _require_table(self, table_id: str) -> dict[str, Any]:
        try:
            return self._tables[table_id]
        except KeyError as exc:
            raise ReviewWorkflowError(
                f"Unknown PDF table {table_id!r}; available IDs: {', '.join(self.table_ids)}"
            ) from exc

    def _draft_path(self, table_id: str) -> Path:
        self._require_table(table_id)
        return self.drafts_dir / f"{table_id}.json"

    def create_or_resume_draft(self, table_id: str) -> tuple[ManualTableReview, Path]:
        source = self._require_table(table_id)
        path = self._draft_path(table_id)
        if path.is_file():
            try:
                review = ManualTableReview.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValidationError, ValueError) as exc:
                raise ReviewWorkflowError(f"Could not load draft {path}: {exc}") from exc
            self._assert_source_matches(review, table_id, source)
        else:
            saved = self._load_saved().get(table_id)
            if saved is not None:
                review = saved
            else:
                review = ManualTableReview.new_pending(
                    original_table_id=table_id,
                    source_document=source["source_document"],
                    source_page_number=source["page_number"],
                    original_extraction=source["snapshot"],
                )
            self._write_json(path, review.model_dump(mode="json"))
        return review, path

    @staticmethod
    def _assert_source_matches(
        review: ManualTableReview, table_id: str, source: dict[str, Any]
    ) -> None:
        if (
            review.original_table_id != table_id
            or review.source_document != source["source_document"]
            or review.source_page_number != source["page_number"]
            or review.original_extraction != source["snapshot"]
        ):
            raise ReviewWorkflowError(
                f"Draft {table_id} provenance/raw extraction does not match the current source artifact."
            )

    def load_draft(self, table_id: str) -> ManualTableReview:
        path = self._draft_path(table_id)
        if not path.is_file():
            raise ReviewWorkflowError(
                f"No draft exists for {table_id}; run the review command first."
            )
        try:
            review = ManualTableReview.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise ReviewWorkflowError(f"Could not load draft {path}: {exc}") from exc
        self._assert_source_matches(review, table_id, self._require_table(table_id))
        return review

    def save_draft(
        self,
        table_id: str,
        status: ManualValidationStatus,
        rejection_reason: str | None = None,
    ) -> ManualTableReview:
        review = self.load_draft(table_id)
        if status == ManualValidationStatus.VALIDATED:
            self._validate_for_approval(review)
        if status == ManualValidationStatus.REJECTED and not (rejection_reason or "").strip():
            raise ReviewWorkflowError("Rejected tables require a non-empty rejection reason.")
        if status == ManualValidationStatus.PENDING and rejection_reason:
            raise ReviewWorkflowError("A rejection reason is only valid for rejected tables.")

        review.mark_saved(status, rejection_reason.strip() if rejection_reason else None)
        saved = self._load_saved()
        saved[table_id] = review
        ordered = [saved[key].model_dump(mode="json") for key in sorted(saved)]
        self._write_json(self.state_path, ordered)
        self._write_json(self._draft_path(table_id), review.model_dump(mode="json"))
        self.export_reports()
        return review

    @staticmethod
    def _validate_for_approval(review: ManualTableReview) -> None:
        problems: list[str] = []
        missing_checks = review.validation_checklist.outstanding_confirmations()
        if missing_checks:
            problems.append("Reviewer confirmations missing: " + ", ".join(missing_checks))
        columns = review.confirmed_columns
        if not columns:
            problems.append("At least one confirmed column is required.")
        raw_rows = review.original_extraction.raw_rows
        raw_width = max((len(row) for row in raw_rows), default=0)
        for column in columns:
            if not column.header.strip():
                problems.append(f"Column {column.column_id!r} has an empty confirmed header.")
            if not column.header_path or any(not part.strip() for part in column.header_path):
                problems.append(f"Column {column.column_id!r} requires a complete header_path.")
            if not column.source_column_indices:
                problems.append(f"Column {column.column_id!r} requires source_column_indices.")
            if not column.source_header_row_indices:
                problems.append(f"Column {column.column_id!r} requires source_header_row_indices.")
            if any(index < 0 or index >= raw_width for index in column.source_column_indices):
                problems.append(
                    f"Column {column.column_id!r} maps outside the extracted table width (0–{max(raw_width - 1, 0)})."
                )
            if any(
                index < 0 or index >= len(raw_rows)
                for index in column.source_header_row_indices
            ):
                problems.append(f"Column {column.column_id!r} has an invalid source header row index.")
        if not review.rows:
            problems.append("At least one manually reviewed row is required.")
        for row_number, row in enumerate(review.rows, start=1):
            if not row.source_row_indices:
                problems.append(f"Reviewed row {row_number} requires source_row_indices.")
            if not row.row_label.strip():
                problems.append(f"Reviewed row {row_number} requires a confirmed row_label.")
            if any(index < 0 or index >= len(raw_rows) for index in row.source_row_indices):
                problems.append(f"Reviewed row {row_number} refers to a nonexistent source row.")
            if len(row.values) != len(columns):
                problems.append(
                    f"Reviewed row {row_number} has {len(row.values)} values for {len(columns)} confirmed columns."
                )
        if review.outstanding_issues:
            problems.append("Outstanding issues remain: " + "; ".join(review.outstanding_issues))
        if not review.source_document.strip() or review.source_page_number < 1:
            problems.append("Source document and one-based page number are required.")
        if problems:
            raise ReviewWorkflowError(
                "Cannot mark table validated:\n- " + "\n- ".join(problems)
            )

    def export_reports(self) -> tuple[Path, Path, Path]:
        saved = self._load_saved()
        validated_path = self.output_dir / self.VALIDATED_FILENAME
        status_path = self.output_dir / self.STATUS_FILENAME
        markdown_path = self.output_dir / self.MARKDOWN_FILENAME

        validated = [
            review.model_dump(mode="json")
            for table_id, review in sorted(saved.items())
            if review.status == ManualValidationStatus.VALIDATED
        ]
        self._write_json(validated_path, validated)

        status_items = []
        for table_id, source in self._tables.items():
            review = saved.get(table_id)
            issues = self._outstanding_issues(source, review)
            status_items.append(
                {
                    "table_id": table_id,
                    "source_document": source["source_document"],
                    "source_page_number": source["page_number"],
                    "extraction_status": source["extraction_status"],
                    "validation_status": review.status.value if review else "pending",
                    "outstanding_issues": issues,
                    "reviewed_at": review.reviewed_at.isoformat() if review and review.reviewed_at else None,
                    "rejection_reason": review.rejection_reason if review else None,
                }
            )
        report = {
            "generated_at": datetime.now(UTC).isoformat(),
            "source_extraction": self.extraction_path.name,
            "tables": status_items,
        }
        self._write_json(status_path, report)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(markdown_path, self._render_markdown(status_items))
        return validated_path, status_path, markdown_path

    def _outstanding_issues(
        self, source: dict[str, Any], review: ManualTableReview | None
    ) -> list[str]:
        if review is None:
            return ["Manual source-page review has not been completed."] + [
                f"Extraction warning: {warning}" for warning in source["extraction_warnings"]
            ]
        if review.status == ManualValidationStatus.VALIDATED:
            return []
        issues = list(review.outstanding_issues)
        if review.status == ManualValidationStatus.REJECTED:
            issues.append(f"Rejected: {review.rejection_reason}")
        else:
            issues.extend(
                f"Reviewer confirmation missing: {item}"
                for item in review.validation_checklist.outstanding_confirmations()
            )
            if not review.confirmed_columns:
                issues.append("Confirmed column mappings are not recorded.")
            if not review.rows:
                issues.append("Reviewed row/value relationships are not recorded.")
        issues.extend(f"Extraction warning: {warning}" for warning in source["extraction_warnings"])
        return list(dict.fromkeys(issues))

    @staticmethod
    def _render_markdown(status_items: list[dict[str, Any]]) -> str:
        lines = [
            "# Manual PDF table validation report",
            "",
            "Statuses below are manual-review states. Extraction success alone never validates a table.",
            "",
            "| Table | Source page | Validation status | Outstanding review issues |",
            "|---|---|---|---|",
        ]
        for item in status_items:
            issues = item["outstanding_issues"]
            rendered_issues = "; ".join(issues) if issues else "None"
            rendered_issues = rendered_issues.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {item['table_id']} | {item['source_document']} p. {item['source_page_number']} "
                f"| {item['validation_status']} | {rendered_issues} |"
            )
        lines.append("")
        return "\n".join(lines)

    def list_status(self) -> list[dict[str, Any]]:
        saved = self._load_saved()
        rows = []
        for table_id, source in self._tables.items():
            review = saved.get(table_id)
            rows.append(
                {
                    "table_id": table_id,
                    "page_number": source["page_number"],
                    "source_document": source["source_document"],
                    "validation_status": review.status.value if review else "pending",
                }
            )
        self.export_reports()
        return rows

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        PDFTableReviewWorkflow._atomic_write(path, content)

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(content, encoding="utf-8")
        os.replace(temporary_path, path)
