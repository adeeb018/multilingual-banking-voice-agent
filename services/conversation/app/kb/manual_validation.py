"""Separate, source-linked models for manually reviewed PDF tables."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ManualValidationStatus(StrEnum):
    PENDING = "pending"
    VALIDATED = "validated"
    REJECTED = "rejected"


class ReviewedColumn(BaseModel):
    """A manually confirmed output column and its source/header mapping."""

    model_config = ConfigDict(extra="forbid")

    column_id: str
    header: str
    header_path: list[str] = Field(default_factory=list)
    source_column_indices: list[int]
    source_header_row_indices: list[int] = Field(default_factory=list)
    unit: str | None = None
    value_format: str | None = None
    customer_category: str | None = None
    tenure_or_slab: str | None = None
    callable_classification: str | None = None


class ReviewedValue(BaseModel):
    """A value kept with financial qualifiers needed to interpret it."""

    model_config = ConfigDict(extra="forbid")

    raw_value: str | None
    unit: str | None = None
    value_format: str | None = None
    customer_category: str | None = None
    tenure_or_slab: str | None = None
    callable_classification: str | None = None
    qualifiers: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    effective_date: str | None = None


class ReviewedRow(BaseModel):
    """A logical row mapped back to one or more extracted raw rows."""

    model_config = ConfigDict(extra="forbid")

    source_row_indices: list[int]
    row_label: str
    values: list[ReviewedValue]
    customer_category: str | None = None
    tenure_or_slab: str | None = None
    callable_classification: str | None = None
    qualifiers: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    effective_date: str | None = None


class ReviewChecklist(BaseModel):
    """Explicit reviewer attestations required before validation is allowed."""

    model_config = ConfigDict(extra="forbid")

    header_to_column_mapping_confirmed: bool = False
    row_labels_and_values_confirmed: bool = False
    multi_row_header_relationships_confirmed: bool = False
    merged_cell_associations_confirmed: bool = False
    units_and_percentage_interpretation_confirmed: bool = False
    customer_categories_and_conditions_confirmed: bool = False
    effective_date_and_source_provenance_confirmed: bool = False

    def outstanding_confirmations(self) -> list[str]:
        return [
            name.replace("_", " ")
            for name, confirmed in self.model_dump().items()
            if not confirmed
        ]


class OriginalTableSnapshot(BaseModel):
    """Read-only-by-convention copy of the extraction this review certifies."""

    model_config = ConfigDict(extra="forbid")

    raw_rows: list[list[str | None]]
    candidate_header_rows: list[list[str | None]] = Field(default_factory=list)
    candidate_header_groups: list[dict[str, Any]] = Field(default_factory=list)
    merged_cells: list[dict[str, Any]] = Field(default_factory=list)
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)
    table_bbox: list[float] | None = None


class ManualTableReview(BaseModel):
    """Canonical manually reviewed structure; never mutates the extraction."""

    model_config = ConfigDict(extra="forbid")

    original_table_id: str
    source_document: str
    source_page_number: int
    status: ManualValidationStatus = ManualValidationStatus.PENDING
    original_extraction: OriginalTableSnapshot
    confirmed_columns: list[ReviewedColumn] = Field(default_factory=list)
    rows: list[ReviewedRow] = Field(default_factory=list)
    effective_date: str | None = None
    validation_checklist: ReviewChecklist = Field(default_factory=ReviewChecklist)
    reviewer_notes: str = ""
    outstanding_issues: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None
    reviewed_at: datetime | None = None
    validation_timestamp: datetime | None = None

    @classmethod
    def new_pending(
        cls,
        *,
        original_table_id: str,
        source_document: str,
        source_page_number: int,
        original_extraction: OriginalTableSnapshot,
    ) -> "ManualTableReview":
        return cls(
            original_table_id=original_table_id,
            source_document=source_document,
            source_page_number=source_page_number,
            original_extraction=original_extraction,
        )

    def mark_saved(self, status: ManualValidationStatus, reason: str | None = None) -> None:
        now = datetime.now(UTC)
        self.status = status
        self.reviewed_at = now
        self.rejection_reason = reason if status == ManualValidationStatus.REJECTED else None
        self.validation_timestamp = now if status == ManualValidationStatus.VALIDATED else None
