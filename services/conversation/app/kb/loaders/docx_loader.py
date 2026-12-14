"""DOCX extraction preserving heading, paragraph, and table order."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocumentObject
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from docx.text.paragraph import Paragraph
from docx.table import Table

from app.kb.loaders.errors import DocumentLoadError
from app.kb.processing.product_hierarchy import (
    HeadingRole,
    classify_heading,
    is_standalone_bold_heading,
    make_product_id,
)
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

_HEADING_STYLE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)


def load_docx(path: Path) -> DocumentExtraction:
    """Extract a DOCX's body elements in their original XML order."""
    try:
        document = Document(path)
    except Exception as exc:
        raise DocumentLoadError(f"Unable to parse DOCX {path}: {exc}") from exc

    filename = path.name
    blocks: list[ContentBlock] = []
    warnings: list[ExtractionWarning] = []
    section_stack: list[dict[str, Any]] = []
    sequence_index = 0
    table_index = 0
    heading_count = 0
    paragraph_count = 0
    empty_paragraph_count = 0
    inferred_heading_count = 0
    product_id: str | None = None

    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            raw_text = paragraph.text
            style_name = paragraph.style.name if paragraph.style else ""
            heading_match = _HEADING_STYLE.match(style_name.strip())
            bold_heading = is_standalone_bold_heading(
                raw_text,
                [(run.text, run.bold) for run in paragraph.runs],
            )
            sequence_index += 1
            if heading_match or bold_heading:
                level = int(heading_match.group(1)) if heading_match else 2
                detection_method = "heading_style" if heading_match else "standalone_bold_label"
                if not heading_match:
                    inferred_heading_count += 1
                heading_text = raw_text.strip()
                role = classify_heading(filename, heading_text)
                if not heading_match and role == HeadingRole.SUBSECTION:
                    active_product_level = next(
                        (
                            entry["level"]
                            for entry in reversed(section_stack)
                            if entry["role"] == HeadingRole.PRODUCT.value
                        ),
                        None,
                    )
                    level = active_product_level + 1 if active_product_level else 2
                if role == HeadingRole.PRODUCT:
                    # Preserve a known category parent (e.g. Current Accounts),
                    # but never inherit an unrelated previous product's path.
                    category_parent = (
                        section_stack[-1]
                        if section_stack and section_stack[-1]["role"] == HeadingRole.CATEGORY.value
                        else None
                    )
                    section_stack = [category_parent] if category_parent else []
                    product_id = make_product_id(filename, heading_text)
                    level = 2 if category_parent else 1
                elif role == HeadingRole.CATEGORY:
                    section_stack = []
                    product_id = None
                    level = 1
                elif role == HeadingRole.UNCERTAIN:
                    section_stack = []
                    product_id = None
                    level = 1

                while section_stack and section_stack[-1]["level"] >= level:
                    section_stack.pop()

                parent_section_id = section_stack[-1]["section_id"] if section_stack else None
                section_id = f"{Path(filename).stem}:section:{sequence_index:06d}"
                if heading_text and role != HeadingRole.UNCERTAIN:
                    section_stack.append(
                        {
                            "level": level,
                            "text": heading_text,
                            "section_id": section_id,
                            "role": role.value,
                        }
                    )
                elif role == HeadingRole.UNCERTAIN:
                    # Avoid assigning subsequent content to the previous product
                    # when a product-like title is not in the source-confirmed list.
                    section_stack.append(
                        {
                            "level": level,
                            "text": heading_text,
                            "section_id": section_id,
                            "role": role.value,
                        }
                    )
                    warnings.append(
                        ExtractionWarning(
                            code="uncertain_product_boundary",
                            message=(
                                f"Product-like heading {heading_text!r} is not in the "
                                "source-confirmed product title list; following content "
                                "is not assigned a product ID until a known boundary."
                            ),
                            sequence_index=sequence_index,
                        )
                    )
                else:
                    warnings.append(
                        ExtractionWarning(
                            code="empty_heading",
                            message="An empty DOCX heading was extracted.",
                            sequence_index=sequence_index,
                        )
                    )
                heading_count += 1
                section_path = [entry["text"] for entry in section_stack]
                blocks.append(
                    ContentBlock(
                        source_document=filename,
                        document_type=DocumentType.DOCX,
                        section=" > ".join(section_path) or None,
                        section_path=section_path,
                        section_id=section_id,
                        parent_section_id=parent_section_id,
                        product_id=product_id,
                        content_type=ContentType.HEADING,
                        text=raw_text,
                        extraction_metadata={
                            "sequence_index": sequence_index,
                            "style": style_name,
                            "heading_level": level,
                            "heading_detection": detection_method,
                            "heading_role": role.value,
                            "product_boundary_confidence": (
                                "source_confirmed" if role == HeadingRole.PRODUCT else
                                "uncertain" if role == HeadingRole.UNCERTAIN else None
                            ),
                            "source_document": filename,
                            "retrieval_eligible": bool(heading_text),
                            "raw_text": raw_text,
                        },
                        retrieval_eligible=bool(heading_text),
                    )
                )
            else:
                paragraph_count += 1
                is_empty = not raw_text.strip()
                empty_paragraph_count += int(is_empty)
                section_path = [entry["text"] for entry in section_stack]
                parent_section_id = section_stack[-1]["section_id"] if section_stack else None
                blocks.append(
                    ContentBlock(
                        source_document=filename,
                        document_type=DocumentType.DOCX,
                        section=" > ".join(section_path) or None,
                        section_path=section_path,
                        parent_section_id=parent_section_id,
                        product_id=product_id,
                        content_type=ContentType.PARAGRAPH,
                        text=raw_text,
                        extraction_metadata={
                            "sequence_index": sequence_index,
                            "style": style_name,
                            "is_empty": is_empty,
                            "retrieval_eligible": not is_empty,
                            "source_document": filename,
                            "raw_text": raw_text,
                        },
                        retrieval_eligible=not is_empty,
                    )
                )
        elif isinstance(child, CT_Tbl):
            table_index += 1
            sequence_index += 1
            table = Table(child, document)
            raw_rows = [[cell.text for cell in row.cells] for row in table.rows]
            structured_table, table_warnings = build_structured_table(
                raw_rows,
                sequence_index=sequence_index,
            )
            section_path = [entry["text"] for entry in section_stack]
            parent_section_id = section_stack[-1]["section_id"] if section_stack else None
            table_id = f"docx:t{table_index:04d}"
            if product_id is None:
                table_warnings.append(
                    ExtractionWarning(
                        code="uncertain_table_product_association",
                        message=(
                            f"Table {table_id} has no source-confirmed product association; "
                            "its section path and source order are retained for review."
                        ),
                        sequence_index=sequence_index,
                    )
                )
            structured_table = structured_table.model_copy(
                update={
                    "raw_rows": raw_rows,
                    "table_identifier": table_id,
                    "source_document": filename,
                    "page_number": None,
                    "product_id": product_id,
                    "section_path": section_path,
                    "extraction_metadata": {
                        "sequence_index": sequence_index,
                        "table_index": table_index,
                        "parent_section_id": parent_section_id,
                        "raw_cell_values": raw_rows,
                        "validation_status": TableValidationStatus.EXTRACTED_UNVERIFIED,
                        "product_association_confidence": (
                            "source_confirmed" if product_id is not None else "unassigned"
                        ),
                        "manual_review_required": product_id is None,
                    },
                    "validation_status": TableValidationStatus.EXTRACTED_UNVERIFIED,
                    "manual_review_required": False,
                }
            )
            for warning in table_warnings:
                warnings.append(warning)
            blocks.append(
                ContentBlock(
                    source_document=filename,
                    document_type=DocumentType.DOCX,
                    section=" > ".join(section_path) or None,
                    section_path=section_path,
                    parent_section_id=parent_section_id,
                    product_id=product_id,
                    content_type=ContentType.TABLE,
                    text=f"Table {table_id} ({len(structured_table.rows)} data rows).",
                    structured_table=structured_table,
                    extraction_metadata={
                        "sequence_index": sequence_index,
                        "table_index": table_index,
                        "table_identifier": table_id,
                        "source_document": filename,
                        "parent_section_id": parent_section_id,
                        "product_id": product_id,
                        "section_path": section_path,
                        "validation_status": "extracted_unverified",
                        "product_association_confidence": (
                            "source_confirmed" if product_id is not None else "unassigned"
                        ),
                        "requires_manual_review": product_id is None,
                        "raw_cell_values": raw_rows,
                        "warnings": [warning.code for warning in table_warnings],
                    },
                    retrieval_eligible=True,
                )
            )

    extraction = DocumentExtraction(
        source_document=filename,
        document_type=DocumentType.DOCX,
        content_blocks=blocks,
        statistics=ExtractionStatistics(
            heading_count=heading_count,
            paragraph_count=paragraph_count,
            page_count=None,
            table_count=table_index,
            empty_paragraph_count=empty_paragraph_count,
        ),
        warnings=warnings,
    )
    if not any(
        block.text.strip()
        or (block.structured_table is not None and block.structured_table.rows)
        for block in blocks
    ):
        extraction.warnings.append(
            ExtractionWarning(
                code="empty_document_content",
                message="The DOCX parsed successfully but contains no non-empty extracted content.",
            )
        )
    if inferred_heading_count:
        extraction.warnings.append(
            ExtractionWarning(
                code="heading_hierarchy_inferred",
                message=(
                    f"Detected {inferred_heading_count} standalone bold label(s). "
                    "Product boundaries use a source-confirmed title list; remaining labels are subsection candidates."
                ),
            )
        )
    return extraction

