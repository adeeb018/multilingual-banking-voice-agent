"""Pydantic models for traceable extracted knowledge-base content."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(StrEnum):
    DOCX = "docx"
    PDF = "pdf"


class ContentType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"


class TableValidationStatus(StrEnum):
    VALIDATED = "validated"
    EXTRACTED_UNVERIFIED = "extracted_unverified"
    FAILED = "failed"


class ExtractionWarning(BaseModel):
    code: str
    message: str
    page_number: int | None = None
    sequence_index: int | None = None
    severity: str = "review"


class TableHeaderGroup(BaseModel):
    row_start: int
    rows: list[list[str | None]]
    evidence: str


class StructuredTable(BaseModel):
    """A table retaining original rows plus parser-derived structure candidates."""

    headers: list[str | None]
    rows: list[list[str | None]]
    column_order: list[str | None]
    raw_rows: list[list[str | None]] = Field(default_factory=list)
    header_rows: list[list[str | None]] = Field(default_factory=list)
    header_groups: list[TableHeaderGroup] = Field(default_factory=list)
    merged_cells: list[dict[str, Any]] = Field(default_factory=list)
    table_identifier: str | None = None
    source_document: str | None = None
    page_number: int | None = None
    product_id: str | None = None
    section_path: list[str] = Field(default_factory=list)
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)
    validation_status: TableValidationStatus = TableValidationStatus.EXTRACTED_UNVERIFIED
    manual_review_required: bool = True


class ContentBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_document: str
    document_type: DocumentType
    section: str | None = None
    section_path: list[str] = Field(default_factory=list)
    section_id: str | None = None
    parent_section_id: str | None = None
    product_id: str | None = None
    page_number: int | None = None
    content_type: ContentType
    text: str
    structured_table: StructuredTable | None = None
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_eligible: bool = True


class ExtractionStatistics(BaseModel):
    heading_count: int = 0
    paragraph_count: int = 0
    page_count: int | None = None
    table_count: int = 0
    empty_paragraph_count: int = 0
    empty_page_count: int = 0
    validated_table_count: int = 0
    unverified_table_count: int = 0
    failed_table_count: int = 0


class TableAuditEntry(BaseModel):
    table_identifier: str
    source_document: str
    page_number: int
    table_index_on_page: int
    extracted_headers: list[str | None]
    extracted_header_rows: list[list[str | None]]
    extracted_header_groups: list[TableHeaderGroup] = Field(default_factory=list)
    row_count: int
    column_count: int
    validation_status: TableValidationStatus
    product_id: str | None = None
    section_path: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    manual_review_required: bool = True


class DocumentExtraction(BaseModel):
    source_document: str
    document_type: DocumentType
    content_blocks: list[ContentBlock]
    statistics: ExtractionStatistics
    empty_page_numbers: list[int] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)


class IngestionResult(BaseModel):
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_directory: str
    documents: list[DocumentExtraction]
    content_blocks: list[ContentBlock]
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    table_audit: list[TableAuditEntry] = Field(default_factory=list)
