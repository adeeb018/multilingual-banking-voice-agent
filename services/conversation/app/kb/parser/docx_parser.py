from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator, Optional

from docx import Document
from docx.document import Document as DocumentObject
from docx.oxml.ns import qn
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DEFAULT_OUTPUT_DIR = Path("data/processed")

L1_FONT_SIZE = 14.0
L2_FONT_SIZE = 13.0
L3_FONT_SIZE = 12.0
L4_FONT_SIZE = 12.0

FONT_SIZE_TOLERANCE = 0.5


# ---------------------------------------------------------
# Document traversal
# ---------------------------------------------------------

def iter_block_items(parent) -> Iterator[Paragraph | Table]:
    """
    Yield paragraphs and tables in their original document order.

    Supports:
    - Main document body
    - Table cells
    - Nested tables
    """

    if isinstance(parent, DocumentObject):
        parent_element = parent.element.body
    elif isinstance(parent, _Cell):
        parent_element = parent._tc
    else:
        raise TypeError(f"Unsupported parent type: {type(parent)}")

    for child in parent_element.iterchildren():

        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)

        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


# ---------------------------------------------------------
# Formatting resolution
# ---------------------------------------------------------

def get_style_chain(style) -> Iterator[Any]:
    """
    Return a style and its base styles, from most specific
    to least specific.
    """

    current = style

    while current is not None:
        yield current
        current = current.base_style


def get_effective_boolean(
    run,
    paragraph,
    property_name: str,
) -> bool:
    """
    Resolve bold/underline from:

    1. Direct run formatting
    2. Character style inheritance
    3. Paragraph style inheritance

    Returns False when no explicit value is found.
    """

    # 1. Direct run formatting
    direct_value = getattr(run.font, property_name)

    if direct_value is not None:
        return bool(direct_value)

    # 2. Character style inheritance
    if run.style is not None:
        for style in get_style_chain(run.style):
            value = getattr(style.font, property_name)

            if value is not None:
                return bool(value)

    # 3. Paragraph style inheritance
    if paragraph.style is not None:
        for style in get_style_chain(paragraph.style):
            value = getattr(style.font, property_name)

            if value is not None:
                return bool(value)

    return False


def get_effective_font_size(run, paragraph) -> Optional[float]:
    """
    Resolve font size from direct run formatting,
    character styles and paragraph styles.

    Returns the size in points.
    """

    # 1. Direct run formatting
    if run.font.size is not None:
        return run.font.size.pt

    # 2. Character style inheritance
    if run.style is not None:
        for style in get_style_chain(run.style):
            if style.font.size is not None:
                return style.font.size.pt

    # 3. Paragraph style inheritance
    if paragraph.style is not None:
        for style in get_style_chain(paragraph.style):
            if style.font.size is not None:
                return style.font.size.pt

    return None


def get_paragraph_formatting(paragraph) -> dict[str, Any]:
    """
    Extract effective formatting for the text runs
    in a paragraph.

    Tab-only and empty runs are ignored.
    """

    text_runs = [
        run
        for run in paragraph.runs
        if run.text and run.text.strip()
    ]

    if not text_runs:
        return {
            "font_size": None,
            "is_bold": False,
            "is_underline": False,
        }

    bold_values = [
        get_effective_boolean(run, paragraph, "bold")
        for run in text_runs
    ]

    underline_values = [
        get_effective_boolean(run, paragraph, "underline")
        for run in text_runs
    ]

    font_sizes = [
        get_effective_font_size(run, paragraph)
        for run in text_runs
    ]

    # A paragraph is completely bold only when every
    # non-empty text run is bold.
    is_bold = all(bold_values)

    # A paragraph is completely underlined only when
    # every non-empty text run is underlined.
    is_underline = all(underline_values)

    # Use the most common effective font size.
    available_sizes = [
        size for size in font_sizes if size is not None
    ]

    font_size = None

    if available_sizes:
        font_size = max(
            set(available_sizes),
            key=available_sizes.count,
        )

    return {
        "font_size": font_size,
        "is_bold": is_bold,
        "is_underline": is_underline,
    }


# ---------------------------------------------------------
# Leading tab detection
# ---------------------------------------------------------

def get_leading_tab_count(paragraph) -> int:
    """
    Count actual leading <w:tab/> elements in the paragraph XML.

    This is important because these DOCX documents use tab
    characters for subsection indentation rather than
    paragraph left indentation.

    Only tabs appearing before the first text or line break
    are counted.
    """

    count = 0
    paragraph_started = False

    for child in paragraph._p.iterchildren():

        # Ignore paragraph properties.
        if child.tag == qn("w:pPr"):
            continue

        if child.tag != qn("w:r"):
            break

        for element in child.iterchildren():

            # Ignore run formatting.
            if element.tag == qn("w:rPr"):
                continue

            if element.tag == qn("w:tab"):
                if paragraph_started:
                    return count

                count += 1

            elif element.tag in (
                qn("w:t"),
                qn("w:br"),
                qn("w:cr"),
            ):
                paragraph_started = True
                return count

    return count


# ---------------------------------------------------------
# Heading classification
# ---------------------------------------------------------

def has_font_size(
    actual_size: Optional[float],
    expected_size: float,
) -> bool:

    if actual_size is None:
        return False

    return abs(actual_size - expected_size) <= FONT_SIZE_TOLERANCE


def classify_heading(
    formatting: dict[str, Any],
    leading_tabs: int,
) -> Optional[int]:
    """
    Classify paragraph into heading levels.

    Rules:

    L1:
        14 pt, completely bold, underlined, 0 tabs

    L2:
        13 pt, completely bold, not underlined, 0 tabs

    L3:
        12 pt, completely bold, not underlined, 1 tab

    L4:
        12 pt, completely bold, not underlined, 2 tabs

    Everything else is content.
    """

    font_size = formatting["font_size"]
    is_bold = formatting["is_bold"]
    is_underline = formatting["is_underline"]

    if not is_bold:
        return None

    # L1 - Product heading
    if (
        has_font_size(font_size, L1_FONT_SIZE)
        and is_underline
        and leading_tabs == 0
    ):
        return 1

    # L2 - Section heading
    if (
        has_font_size(font_size, L2_FONT_SIZE)
        and not is_underline
        and leading_tabs == 0
    ):
        return 2

    # L3 - Subsection
    if (
        has_font_size(font_size, L3_FONT_SIZE)
        and not is_underline
        and leading_tabs == 1
    ):
        return 3

    # L4 - Nested subsection
    if (
        has_font_size(font_size, L4_FONT_SIZE)
        and not is_underline
        and leading_tabs == 2
    ):
        return 4

    return None


# ---------------------------------------------------------
# Paragraph and list extraction
# ---------------------------------------------------------

def clean_paragraph_text(paragraph) -> str:
    """
    Return paragraph text without leading/trailing whitespace.
    """

    return paragraph.text.strip()


def is_list_paragraph(paragraph) -> bool:
    """
    Detect numbered or bulleted paragraphs.

    Checks both Word numbering properties and paragraph
    style names.
    """

    p_pr = paragraph._p.pPr

    if p_pr is not None:
        num_pr = p_pr.find(qn("w:numPr"))

        if num_pr is not None:
            return True

    style_name = ""

    if paragraph.style is not None:
        style_name = paragraph.style.name.lower()

    return (
        "list" in style_name
        or "bullet" in style_name
        or "number" in style_name
    )


def extract_paragraph(paragraph) -> Optional[dict[str, Any]]:
    """
    Extract a paragraph as either content or list item.
    """

    text = clean_paragraph_text(paragraph)

    if not text:
        return None

    formatting = get_paragraph_formatting(paragraph)
    leading_tabs = get_leading_tab_count(paragraph)

    heading_level = classify_heading(
        formatting,
        leading_tabs,
    )

    if heading_level is not None:
        return {
            "type": "heading",
            "level": heading_level,
            "text": text,
            "formatting": formatting,
            "leading_tabs": leading_tabs,
        }

    if is_list_paragraph(paragraph):
        return {
            "type": "list_item",
            "text": text,
            "formatting": formatting,
        }

    return {
        "type": "paragraph",
        "text": text,
        "formatting": formatting,
    }


# ---------------------------------------------------------
# Table extraction
# ---------------------------------------------------------

def extract_table(table) -> dict[str, Any]:
    """
    Extract a table while preserving its row and cell structure.

    Nested tables are extracted recursively.
    """

    extracted_rows = []

    for row in table.rows:
        extracted_cells = []

        for cell in row.cells:
            cell_content = []

            for block in iter_block_items(cell):

                if isinstance(block, Paragraph):
                    extracted = extract_paragraph(block)

                    if extracted is not None:
                        cell_content.append(extracted)

                elif isinstance(block, Table):
                    cell_content.append(
                        extract_table(block)
                    )

            extracted_cells.append({
                "content": cell_content,
            })

        extracted_rows.append({
            "cells": extracted_cells,
        })

    return {
        "type": "table",
        "rows": extracted_rows,
    }


# ---------------------------------------------------------
# Hierarchy construction
# ---------------------------------------------------------

def create_heading_node(
    text: str,
    level: int,
    formatting: dict[str, Any],
    leading_tabs: int,
) -> dict[str, Any]:

    return {
        "type": "heading",
        "level": level,
        "title": text,
        "formatting": formatting,
        "leading_tabs": leading_tabs,
        "content": [],
        "children": [],
    }


def build_hierarchy(
    blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a nested heading hierarchy.

    Example:

    Product
      Section
        Subsection
          Nested subsection

    Paragraphs, lists and tables are attached to the
    currently active heading.
    """

    root = {
        "content": [],
        "children": [],
    }

    # Each entry contains (heading level, heading node).
    heading_stack: list[tuple[int, dict[str, Any]]] = []

    for block in blocks:

        if block["type"] != "heading":

            if heading_stack:
                current_node = heading_stack[-1][1]
                current_node["content"].append(block)
            else:
                root["content"].append(block)

            continue

        level = block["level"]

        heading_node = create_heading_node(
            text=block["text"],
            level=level,
            formatting=block["formatting"],
            leading_tabs=block["leading_tabs"],
        )

        # Remove headings at the same or deeper level.
        while (
            heading_stack
            and heading_stack[-1][0] >= level
        ):
            heading_stack.pop()

        # Attach to the nearest preceding parent heading.
        if heading_stack:
            parent_node = heading_stack[-1][1]
            parent_node["children"].append(heading_node)
        else:
            root["children"].append(heading_node)

        heading_stack.append((level, heading_node))

    return root


# ---------------------------------------------------------
# Main document parser
# ---------------------------------------------------------

def parse_docx(input_path: str | Path) -> dict[str, Any]:
    """
    Parse a DOCX file into a structured hierarchical JSON object.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input DOCX file not found: {input_path}"
        )

    if input_path.suffix.lower() != ".docx":
        raise ValueError("Input file must be a .docx file")

    document = Document(str(input_path))

    extracted_blocks = []

    for block in iter_block_items(document):

        if isinstance(block, Paragraph):
            extracted = extract_paragraph(block)

            if extracted is not None:
                extracted_blocks.append(extracted)

        elif isinstance(block, Table):
            extracted_blocks.append(
                extract_table(block)
            )

    hierarchy = build_hierarchy(extracted_blocks)

    return {
        "document": {
            "filename": input_path.name,
            "format": "docx",
        },
        "content": hierarchy["content"],
        "sections": hierarchy["children"],
    }


# ---------------------------------------------------------
# JSON output
# ---------------------------------------------------------

def save_json(
    data: dict[str, Any],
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
            data,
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
        description="Extract structured content from a DOCX file."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Path to the input DOCX file",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional output JSON path",
    )

    args = parser.parse_args()

    input_path = args.input

    if args.output is not None:
        output_path = args.output
    else:
        output_path = (
            DEFAULT_OUTPUT_DIR
            / f"{input_path.stem}.json"
        )

    try:
        result = parse_docx(input_path)

        saved_path = save_json(
            result,
            output_path,
        )

        print("DOCX parsing completed successfully.")
        print(f"Input:  {input_path}")
        print(f"Output: {saved_path}")

        print(
            f"Top-level sections: {len(result['sections'])}"
        )

    except Exception as exc:
        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )


if __name__ == "__main__":
    main()
