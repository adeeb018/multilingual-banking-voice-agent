
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.kb.schemas import (
    ContentType,
    KnowledgeRecord,
    NormalizationResult,
    SourceLocation,
)

from app.kb.normalization.table_normalizer import normalize_table


class DocumentNormalizer:
    """
    Converts extracted DOCX JSON into normalized knowledge records.

    Handles:
    - Paragraphs
    - List items
    - Tables
    """

    def __init__(self, source_document: str):
        self.source_document = source_document
        self.records: list[KnowledgeRecord] = []

    def normalize_document(
        self,
        extracted_data: dict[str, Any],
    ) -> NormalizationResult:

        self.records = []

        document_info = extracted_data.get("document", {})

        self.source_document = document_info.get(
            "filename",
            self.source_document,
        )

        self._process_content_blocks(
            blocks=extracted_data.get("content", []),
            heading_path=[],
            product=None,
            section=None,
            subsection=None,
        )

        self._process_headings(
            headings=extracted_data.get("sections", []),
            heading_path=[],
            product=None,
            section=None,
            subsection=None,
        )

        return NormalizationResult(
            source_document=self.source_document,
            total_records=len(self.records),
            records=self.records,
        )

    # -----------------------------------------------------
    # Heading traversal
    # -----------------------------------------------------

    def _process_headings(
        self,
        headings: list[dict[str, Any]],
        heading_path: list[str],
        product: str | None,
        section: str | None,
        subsection: str | None,
    ) -> None:

        for heading in headings:

            if heading.get("type") != "heading":
                continue

            level = heading.get("level")
            title = heading.get("title", "").strip()

            if not title:
                continue

            current_path = heading_path + [title]

            current_product = product
            current_section = section
            current_subsection = subsection

            if level == 1:
                current_product = title
                current_section = None
                current_subsection = None

            elif level == 2:
                current_section = title
                current_subsection = None

            elif level in (3, 4):
                current_subsection = title

            self._process_content_blocks(
                blocks=heading.get("content", []),
                heading_path=current_path,
                product=current_product,
                section=current_section,
                subsection=current_subsection,
            )

            self._process_headings(
                headings=heading.get("children", []),
                heading_path=current_path,
                product=current_product,
                section=current_section,
                subsection=current_subsection,
            )

    # -----------------------------------------------------
    # Content processing
    # -----------------------------------------------------

    def _process_content_blocks(
        self,
        blocks: list[dict[str, Any]],
        heading_path: list[str],
        product: str | None,
        section: str | None,
        subsection: str | None,
    ) -> None:

        table_index = 0

        for block_index, block in enumerate(blocks):

            block_type = block.get("type")

            # ---------------------------------------------
            # Tables
            # ---------------------------------------------

            if block_type == "table":

                table_records = normalize_table(
                    table=block,
                    product=product,
                    section=section,
                    subsection=subsection,
                    heading_path=heading_path,
                    source_document=self.source_document,
                    block_index=block_index,
                    table_index=table_index,
                )

                self.records.extend(table_records)
                table_index += 1

                continue

            # ---------------------------------------------
            # Paragraphs and list items
            # ---------------------------------------------

            if block_type not in ("paragraph", "list_item"):
                continue

            text = block.get("text", "").strip()

            if not text:
                continue

            content_type = (
                ContentType.PARAGRAPH
                if block_type == "paragraph"
                else ContentType.LIST_ITEM
            )

            context = " > ".join(heading_path)

            retrieval_content = (
                f"{context}: {text}"
                if context
                else text
            )

            record = KnowledgeRecord(
                product=product,
                section=section,
                subsection=subsection,
                heading_path=heading_path.copy(),
                content_type=content_type,
                content=retrieval_content,
                source_document=self.source_document,
                source_location=SourceLocation(
                    block_index=block_index,
                ),
                metadata={
                    "original_text": text,
                },
            )

            self.records.append(record)


# ---------------------------------------------------------
# Public API
# ---------------------------------------------------------

def normalize_document(
    extracted_data: dict[str, Any],
) -> NormalizationResult:

    filename = (
        extracted_data.get("document", {}).get("filename")
        or "unknown.docx"
    )

    normalizer = DocumentNormalizer(
        source_document=filename,
    )

    return normalizer.normalize_document(extracted_data)


# ---------------------------------------------------------
# JSON output
# ---------------------------------------------------------

def save_normalized_json(
    result: NormalizationResult,
    output_path: str | Path,
) -> Path:

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result.model_dump(mode="json"),
            file,
            indent=2,
            ensure_ascii=False,
        )

    return output_path


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Normalize extracted banking knowledge JSON."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Path to extracted JSON file",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional output JSON path",
    )

    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}")

    try:
        with args.input.open(
            "r",
            encoding="utf-8",
        ) as file:
            extracted_data = json.load(file)

        result = normalize_document(extracted_data)

        output_path = args.output or (
            Path("data/processed/normalized")
            / args.input.name
        )

        saved_path = save_normalized_json(
            result,
            output_path,
        )

        print("Normalization completed successfully.")
        print(f"Source:  {result.source_document}")
        print(f"Records: {result.total_records}")
        print(f"Output:  {saved_path}")

        table_count = sum(
            record.content_type == ContentType.TABLE_ROW
            for record in result.records
        )

        print(f"Table records: {table_count}")

    except Exception as exc:
        parser.exit(
            status=1,
            message=f"Normalization failed: {exc}\n",
        )


if __name__ == "__main__":
    main()
