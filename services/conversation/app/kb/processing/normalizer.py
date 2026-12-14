"""Meaning-preserving whitespace normalization and repeated-heading checks."""

from __future__ import annotations

import hashlib
import json

from app.kb.schemas import (
    ContentBlock,
    ContentType,
    DocumentExtraction,
    ExtractionWarning,
)


def normalize_text(value: str) -> str:
    """Normalize line endings and outer whitespace, not internal values."""
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def normalize_extraction(extraction: DocumentExtraction) -> DocumentExtraction:
    """Normalize prose while preserving table cell contents and source values."""
    blocks: list[ContentBlock] = []
    warnings = list(extraction.warnings)
    heading_records: list[tuple[int, ContentBlock]] = []

    for block in extraction.content_blocks:
        raw_text = block.extraction_metadata.get("raw_text", block.text)
        text = normalize_text(raw_text) if isinstance(raw_text, str) else block.text
        metadata = dict(block.extraction_metadata)
        metadata.setdefault("raw_text", raw_text)
        normalized_block = block.model_copy(update={"text": text, "extraction_metadata": metadata})
        blocks.append(normalized_block)

        if normalized_block.content_type == ContentType.HEADING and text:
            heading_records.append((len(blocks) - 1, normalized_block))

    labels_by_text: dict[str, set[str | None]] = {}
    for _, heading in heading_records:
        labels_by_text.setdefault(heading.text.casefold(), set()).add(heading.product_id)

    for record_index, (block_index, heading) in enumerate(heading_records):
        other_products = labels_by_text[heading.text.casefold()] - {heading.product_id}
        if other_products:
            metadata = dict(heading.extraction_metadata)
            metadata["same_label_other_product_ids"] = sorted(
                product_id for product_id in other_products if product_id is not None
            )
            blocks[block_index] = heading.model_copy(update={"extraction_metadata": metadata})

        prior_matches = [
            prior
            for _, prior in heading_records[:record_index]
            if prior.text.casefold() == heading.text.casefold()
            and prior.product_id == heading.product_id
            and prior.parent_section_id == heading.parent_section_id
        ]
        if not prior_matches:
            continue

        current_fingerprint = _heading_subtree_fingerprint(
            heading_records,
            record_index,
            blocks,
        )
        duplicate_content = any(
            _fingerprint_for_heading(heading_records, prior, blocks) == current_fingerprint
            for prior in prior_matches
        )
        warnings.append(
            ExtractionWarning(
                code=(
                    "duplicate_heading_content"
                    if duplicate_content
                    else "repeated_heading_label_same_path"
                ),
                message=(
                    f"Heading {heading.text!r} repeats under the same product/parent path; "
                    + (
                        "the following extracted content is identical."
                        if duplicate_content
                        else "the following content differs."
                    )
                ),
                page_number=heading.page_number,
                sequence_index=heading.extraction_metadata.get("sequence_index"),
            )
        )

    return extraction.model_copy(update={"content_blocks": blocks, "warnings": warnings})


def _fingerprint_for_heading(
    heading_records: list[tuple[int, ContentBlock]],
    heading: ContentBlock,
    blocks: list[ContentBlock],
) -> str:
    position = next(
        index for index, (_, candidate) in enumerate(heading_records) if candidate is heading
    )
    return _heading_subtree_fingerprint(heading_records, position, blocks)


def _heading_subtree_fingerprint(
    heading_records: list[tuple[int, ContentBlock]],
    record_index: int,
    blocks: list[ContentBlock],
) -> str:
    """Hash the extracted content until the next sibling/product boundary."""
    block_index, heading = heading_records[record_index]
    end = len(blocks)
    for next_position in range(record_index + 1, len(heading_records)):
        next_block_index, following = heading_records[next_position]
        if following.product_id != heading.product_id:
            end = next_block_index
            break
        if following.parent_section_id == heading.parent_section_id:
            end = next_block_index
            break

    payload: list[object] = []
    for block in blocks[block_index + 1 : end]:
        payload.append(
            {
                "type": block.content_type.value,
                "text": block.text.strip().casefold(),
                "table": block.extraction_metadata.get("raw_cell_values"),
            }
        )
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()