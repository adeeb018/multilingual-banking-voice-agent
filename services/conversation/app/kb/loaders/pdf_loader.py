"""Page-by-page PDF text and table extraction with review warnings."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pdfplumber

from app.kb.processing.table_extractor import build_structured_table
from app.kb.schemas import (
    ContentBlock,
    ContentType,
    DocumentExtraction,
    DocumentType,
    ExtractionStatistics,
    ExtractionWarning,
    TableValidationStatus,
)

from app.kb.loaders.errors import DocumentLoadError

# The original PDF is ruled throughout. Experiments on every page showed this
# explicit line strategy matches pdfplumber defaults; text strategies merged
# unrelated sections/tables. Keep tolerances conservative to avoid swallowing
# adjacent columns or horizontal bands.
PDF_TABLE_SETTINGS: dict[str, Any] = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 3,
    "join_tolerance": 3,
    "intersection_tolerance": 3,
    "edge_min_length": 3,
    "text_tolerance": 3,
}


def load_pdf(path: Path) -> DocumentExtraction:
    """Extract each page independently, retaining one-based PDF page numbers."""
    blocks: list[ContentBlock] = []
    warnings: list[ExtractionWarning] = []
    empty_pages: list[int] = []
    table_count = 0
    sequence_index = 0
    page_count = 0

    try:
        with pdfplumber.open(path) as pdf:
            page_count = len(pdf.pages)
            for page_number, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                page_text_block_index: int | None = None
                page_table_ids: list[str] = []
                page_cells_by_table: dict[str, list[str]] = {}
                try:
                    page_tables = page.find_tables(table_settings=PDF_TABLE_SETTINGS)
                except Exception as exc:
                    page_tables = []
                    warnings.append(
                        ExtractionWarning(
                            code="pdf_table_discovery_failed",
                            message=f"Table discovery failed on page {page_number}: {exc}",
                            page_number=page_number,
                            severity="error",
                        )
                    )
                if raw_text.strip():
                    sequence_index += 1
                    page_text_block_index = len(blocks)
                    page_id = f"{path.name}:page:{page_number:04d}"
                    blocks.append(
                        ContentBlock(
                            source_document=path.name,
                            document_type=DocumentType.PDF,
                            page_number=page_number,
                            content_type=ContentType.PARAGRAPH,
                            text=raw_text,
                            extraction_metadata={
                                "sequence_index": sequence_index,
                                "page_text": True,
                                "page_id": page_id,
                                "source_document": path.name,
                                "page_contains_structured_tables": bool(page_tables),
                                "possible_table_text_overlap": bool(page_tables),
                                "overlapping_table_ids": [],
                                "table_text_overlap_ratio": None,
                                "retrieval_eligibility_note": (
                                    "Page text is retained for audit; may duplicate table cells."
                                    if page_tables
                                    else "Page-level text block."
                                ),
                                "raw_text": raw_text,
                            },
                            retrieval_eligible=True,
                        )
                    )
                elif not page_tables:
                    empty_pages.append(page_number)
                    warnings.append(
                        ExtractionWarning(
                            code="empty_pdf_page",
                            message="No text or tables were extracted from this PDF page.",
                            page_number=page_number,
                        )
                    )

                for page_table_index, pdf_table in enumerate(page_tables, start=1):
                    table_count += 1
                    sequence_index += 1
                    table_id = f"p{page_number:02d}-t{page_table_index:02d}"
                    page_table_ids.append(table_id)
                    try:
                        raw_rows = pdf_table.extract() or []
                        merged_cells, physical_empty_count = _extract_cell_geometry(
                            pdf_table, raw_rows
                        )
                        structured_table, table_warnings = build_structured_table(
                            raw_rows,
                            page_number=page_number,
                            sequence_index=sequence_index,
                            merged_cells=merged_cells,
                            physical_empty_cell_count=physical_empty_count,
                            pdf_validation=True,
                        )
                        if raw_rows:
                            page_cells_by_table[table_id] = [
                                str(cell).strip()
                                for row in raw_rows
                                for cell in row
                                if cell and str(cell).strip()
                            ]
                            validation_status = TableValidationStatus.EXTRACTED_UNVERIFIED
                            table_warnings.append(
                                ExtractionWarning(
                                    code="pdf_table_column_alignment_unverified",
                                    message=(
                                        "The extracted table was checked against its source page, but "
                                        "merged/blank grid cells prevent automatic certification of "
                                        "every value-to-column association."
                                    ),
                                    page_number=page_number,
                                    sequence_index=sequence_index,
                                )
                            )
                        else:
                            validation_status = TableValidationStatus.FAILED
                            table_warnings.append(
                                ExtractionWarning(
                                    code="pdf_table_extraction_failed",
                                    message="The table boundary was found but yielded no rows.",
                                    page_number=page_number,
                                    sequence_index=sequence_index,
                                    severity="error",
                                )
                            )
                    except Exception as exc:
                        raw_rows = []
                        merged_cells = []
                        structured_table, table_warnings = build_structured_table(
                            [],
                            page_number=page_number,
                            sequence_index=sequence_index,
                            pdf_validation=True,
                        )
                        validation_status = TableValidationStatus.FAILED
                        table_warnings.append(
                            ExtractionWarning(
                                code="pdf_table_extraction_failed",
                                message=f"Table extraction failed: {exc}",
                                page_number=page_number,
                                sequence_index=sequence_index,
                                severity="error",
                            )
                        )
                    structured_table = structured_table.model_copy(
                        update={
                            "table_identifier": table_id,
                            "source_document": path.name,
                            "page_number": page_number,
                            "product_id": None,
                            "section_path": [],
                            "extraction_metadata": {
                                "table_bbox": [round(float(value), 3) for value in pdf_table.bbox]
                                if validation_status != TableValidationStatus.FAILED
                                else None,
                                "table_settings": dict(PDF_TABLE_SETTINGS),
                                "raw_cell_values": raw_rows,
                                "validation_status": validation_status.value,
                            },
                            "validation_status": validation_status,
                            "manual_review_required": validation_status
                            != TableValidationStatus.VALIDATED,
                        }
                    )
                    warnings.extend(table_warnings)
                    blocks.append(
                        ContentBlock(
                            source_document=path.name,
                            document_type=DocumentType.PDF,
                            page_number=page_number,
                            content_type=ContentType.TABLE,
                            text=(
                                f"Table {table_id} on page {page_number} "
                                f"({len(structured_table.raw_rows)} extracted rows)."
                            ),
                            structured_table=structured_table,
                            extraction_metadata={
                                "sequence_index": sequence_index,
                                "table_identifier": table_id,
                                "table_index_on_page": page_table_index,
                                "raw_cell_values": raw_rows,
                                "warnings": [warning.code for warning in table_warnings],
                                "validation_status": validation_status.value,
                                "requires_manual_review": validation_status
                                != TableValidationStatus.VALIDATED,
                                "manual_review_reasons": [warning.code for warning in table_warnings],
                                "table_bbox": [round(float(value), 3) for value in pdf_table.bbox]
                                if validation_status != TableValidationStatus.FAILED
                                else None,
                                "table_settings": dict(PDF_TABLE_SETTINGS),
                                "candidate_header_row_count": len(structured_table.header_rows),
                                "header_detection": "conservative_prefix_candidate; raw rows remain authoritative",
                                "physical_empty_cell_count": physical_empty_count
                                if validation_status != TableValidationStatus.FAILED
                                else None,
                                "page_id": f"{path.name}:page:{page_number:04d}",
                                "source_document": path.name,
                                "product_id": None,
                                "section_path": [],
                            },
                            retrieval_eligible=True,
                        )
                    )

                if page_text_block_index is not None and page_table_ids:
                    normalized_page_text = _normalize_for_overlap(raw_text)
                    comparable_cells = [
                        _normalize_for_overlap(cell)
                        for cell_list in page_cells_by_table.values()
                        for cell in cell_list
                        if len(_normalize_for_overlap(cell)) >= 4
                    ]
                    matched_cells = sum(
                        cell in normalized_page_text for cell in comparable_cells
                    )
                    overlap_ratio = (
                        matched_cells / len(comparable_cells)
                        if comparable_cells
                        else None
                    )
                    overlapping_table_ids = [
                        table_id
                        for table_id, cell_list in page_cells_by_table.items()
                        if any(
                            len(normalized_cell := _normalize_for_overlap(cell)) >= 4
                            and normalized_cell in normalized_page_text
                            for cell in cell_list
                        )
                    ]
                    page_block = blocks[page_text_block_index]
                    metadata = dict(page_block.extraction_metadata)
                    metadata.update(
                        {
                            "table_ids_on_page": list(page_table_ids),
                            "overlapping_table_ids": overlapping_table_ids,
                            "table_text_overlap_ratio": overlap_ratio,
                            "possible_table_text_overlap": bool(overlapping_table_ids),
                            "table_overlap_assessment": (
                                "possible_overlap" if overlapping_table_ids else "not_detected"
                            ),
                        }
                    )
                    blocks[page_text_block_index] = page_block.model_copy(
                        update={"extraction_metadata": metadata}
                    )
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"Unable to parse PDF {path}: {exc}") from exc

    extraction = DocumentExtraction(
        source_document=path.name,
        document_type=DocumentType.PDF,
        content_blocks=blocks,
        statistics=ExtractionStatistics(
            heading_count=0,
            paragraph_count=sum(
                block.content_type == ContentType.PARAGRAPH for block in blocks
            ),
            page_count=page_count,
            table_count=table_count,
            empty_page_count=len(empty_pages),
            validated_table_count=sum(
                block.extraction_metadata.get("validation_status")
                == TableValidationStatus.VALIDATED.value
                for block in blocks
                if block.content_type == ContentType.TABLE
            ),
            unverified_table_count=sum(
                block.extraction_metadata.get("validation_status")
                == TableValidationStatus.EXTRACTED_UNVERIFIED.value
                for block in blocks
                if block.content_type == ContentType.TABLE
            ),
            failed_table_count=sum(
                block.extraction_metadata.get("validation_status")
                == TableValidationStatus.FAILED.value
                for block in blocks
                if block.content_type == ContentType.TABLE
            ),
        ),
        empty_page_numbers=empty_pages,
        warnings=warnings,
    )
    if page_count == 0:
        extraction.warnings.append(
            ExtractionWarning(
                code="empty_document_content",
                message="The PDF parsed successfully but contains no pages.",
            )
        )
    return extraction


def _extract_cell_geometry(
    table: Any,
    raw_rows: list[list[str | None]],
) -> tuple[list[dict[str, Any]], int]:
    """Record actual bounded cells, empty cells, and spans without filling cells."""
    table_rows = getattr(table, "rows", [])
    all_cells = [
        cell
        for row in table_rows
        for cell in getattr(row, "cells", [])
        if cell is not None
    ]
    x_edges = sorted({round(float(edge), 3) for cell in all_cells for edge in (cell[0], cell[2])})
    y_edges = sorted({round(float(edge), 3) for cell in all_cells for edge in (cell[1], cell[3])})
    merged_cells: list[dict[str, Any]] = []
    seen_bboxes: set[tuple[float, float, float, float]] = set()
    physical_empty_count = 0

    def edge_index(edges: list[float], value: float) -> int:
        rounded = round(float(value), 3)
        return min(range(len(edges)), key=lambda index: abs(edges[index] - rounded))

    for row_index, table_row in enumerate(table_rows):
        cell_bboxes = getattr(table_row, "cells", [])
        for column_index, bbox in enumerate(cell_bboxes):
            if bbox is None:
                # pdfplumber uses None for a slot covered by a merged rectangle.
                continue
            raw_value = (
                raw_rows[row_index][column_index]
                if row_index < len(raw_rows) and column_index < len(raw_rows[row_index])
                else None
            )
            if raw_value is None or not str(raw_value).strip():
                physical_empty_count += 1
            box = tuple(round(float(value), 3) for value in bbox)
            if box in seen_bboxes:
                continue
            seen_bboxes.add(box)
            x0, y0, x1, y1 = box
            column_start = edge_index(x_edges, x0)
            column_end = edge_index(x_edges, x1)
            row_start = edge_index(y_edges, y0)
            row_end = edge_index(y_edges, y1)
            row_span = max(1, row_end - row_start)
            column_span = max(1, column_end - column_start)
            if row_span > 1 or column_span > 1:
                merged_cells.append(
                    {
                        "row_start": row_index,
                        "row_span": row_span,
                        "column_start": column_index,
                        "column_span": column_span,
                        "bbox": list(box),
                        "value": raw_value,
                    }
                )
    return merged_cells, physical_empty_count


def _normalize_for_overlap(value: str) -> str:
    return " ".join(re.sub(r"\s+", " ", value).casefold().split())