
import pytest

from docx import Document
from docx.shared import Inches, Pt

from app.kb.parser.docx_parser import (
    classify_heading,
    get_leading_tab_count,
    get_paragraph_formatting,
    extract_paragraph,
    extract_table,
    build_hierarchy,
    parse_docx,
)


# ---------------------------------------------------------
# Heading classification tests
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "font_size,bold,underline,tabs,expected",
    [
        (14, True, True, 0, 1),
        (13, True, False, 0, 2),
        (12, True, False, 1, 3),
        (12, True, False, 2, 4),
        (12, False, False, 0, None),
        (12, True, False, 0, None),
        (14, True, False, 0, None),
        (12, True, True, 1, None),
    ],
)
def test_heading_classification(
    font_size,
    bold,
    underline,
    tabs,
    expected,
):
    formatting = {
        "font_size": float(font_size),
        "is_bold": bold,
        "is_underline": underline,
    }

    assert classify_heading(formatting, tabs) == expected


# ---------------------------------------------------------
# Leading tab detection tests
# ---------------------------------------------------------

def test_leading_tab_count_zero():
    document = Document()
    paragraph = document.add_paragraph("Normal paragraph")

    assert get_leading_tab_count(paragraph) == 0


def test_leading_tab_count_one():
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("\t")
    paragraph.add_run("Subsection")

    assert get_leading_tab_count(paragraph) == 1


def test_leading_tab_count_two():
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("\t\t")
    paragraph.add_run("Nested subsection")

    assert get_leading_tab_count(paragraph) == 2


def test_tabs_after_text_are_not_leading_tabs():
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Some text")
    paragraph.add_run("\t")
    paragraph.add_run("More text")

    assert get_leading_tab_count(paragraph) == 0


# ---------------------------------------------------------
# Formatting tests
# ---------------------------------------------------------

def test_paragraph_formatting_bold():
    document = Document()
    paragraph = document.add_paragraph()

    run = paragraph.add_run("Heading")
    run.bold = True
    run.font.size = Pt(13)

    formatting = get_paragraph_formatting(paragraph)

    assert formatting["is_bold"] is True
    assert formatting["font_size"] == 13.0


def test_mixed_bold_and_normal_text_is_not_fully_bold():
    document = Document()
    paragraph = document.add_paragraph()

    bold_run = paragraph.add_run("Important ")
    bold_run.bold = True

    paragraph.add_run("normal text")

    formatting = get_paragraph_formatting(paragraph)

    assert formatting["is_bold"] is False


# ---------------------------------------------------------
# Paragraph extraction tests
# ---------------------------------------------------------

def test_extract_normal_paragraph():
    document = Document()
    paragraph = document.add_paragraph("Normal content")

    result = extract_paragraph(paragraph)

    assert result is not None
    assert result["type"] == "paragraph"
    assert result["text"] == "Normal content"


def test_extract_empty_paragraph():
    document = Document()
    paragraph = document.add_paragraph("")

    assert extract_paragraph(paragraph) is None


def test_extract_heading():
    document = Document()
    paragraph = document.add_paragraph()

    run = paragraph.add_run("Product Heading")
    run.bold = True
    run.underline = True
    run.font.size = Pt(14)

    result = extract_paragraph(paragraph)

    assert result["type"] == "heading"
    assert result["level"] == 1
    assert result["text"] == "Product Heading"


# ---------------------------------------------------------
# Table extraction tests
# ---------------------------------------------------------

def test_extract_simple_table():
    document = Document()

    table = document.add_table(
        rows=2,
        cols=2,
    )

    table.cell(0, 0).text = "Parameter"
    table.cell(0, 1).text = "Details"
    table.cell(1, 0).text = "Balance"
    table.cell(1, 1).text = "Rs 2,000"

    result = extract_table(table)

    assert result["type"] == "table"
    assert len(result["rows"]) == 2

    assert len(result["rows"][0]["cells"]) == 2

    assert (
        result["rows"][0]["cells"][0]["content"][0]["text"]
        == "Parameter"
    )

    assert (
        result["rows"][1]["cells"][1]["content"][0]["text"]
        == "Rs 2,000"
    )


def test_extract_table_with_empty_cell():
    document = Document()

    table = document.add_table(
        rows=1,
        cols=2,
    )

    table.cell(0, 0).text = "Feature"

    result = extract_table(table)

    assert len(result["rows"]) == 1
    assert len(result["rows"][0]["cells"]) == 2


# ---------------------------------------------------------
# Hierarchy construction tests
# ---------------------------------------------------------

def make_heading(level, title):
    return {
        "type": "heading",
        "level": level,
        "text": title,
        "formatting": {
            "font_size": 12.0,
            "is_bold": True,
            "is_underline": False,
        },
        "leading_tabs": max(level - 2, 0),
    }


def test_build_heading_hierarchy():
    blocks = [
        make_heading(1, "Product"),
        make_heading(2, "Benefits"),
        make_heading(3, "Interest"),
        make_heading(4, "Monthly Payout"),
    ]

    result = build_hierarchy(blocks)

    l1 = result["children"][0]
    l2 = l1["children"][0]
    l3 = l2["children"][0]
    l4 = l3["children"][0]

    assert l1["title"] == "Product"
    assert l2["title"] == "Benefits"
    assert l3["title"] == "Interest"
    assert l4["title"] == "Monthly Payout"


def test_content_attached_to_current_heading():
    blocks = [
        make_heading(1, "Product"),
        make_heading(2, "Benefits"),
        {
            "type": "paragraph",
            "text": "Some benefit description",
        },
    ]

    result = build_hierarchy(blocks)

    section = result["children"][0]["children"][0]

    assert len(section["content"]) == 1
    assert (
        section["content"][0]["text"]
        == "Some benefit description"
    )


def test_new_section_closes_previous_subsection():
    blocks = [
        make_heading(1, "Product"),
        make_heading(2, "Benefits"),
        make_heading(3, "Interest"),
        make_heading(2, "Eligibility"),
    ]

    result = build_hierarchy(blocks)

    product = result["children"][0]

    assert len(product["children"]) == 2

    assert product["children"][0]["title"] == "Benefits"
    assert product["children"][1]["title"] == "Eligibility"


# ---------------------------------------------------------
# Full DOCX parsing test
# ---------------------------------------------------------

def test_parse_docx_file(tmp_path):
    document = Document()

    product = document.add_paragraph()
    run = product.add_run("Test Product")
    run.bold = True
    run.underline = True
    run.font.size = Pt(14)

    section = document.add_paragraph()
    run = section.add_run("Benefits")
    run.bold = True
    run.font.size = Pt(13)

    document.add_paragraph("Some product information")

    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Feature"
    table.cell(0, 1).text = "Details"

    file_path = tmp_path / "test.docx"
    document.save(file_path)

    result = parse_docx(file_path)

    assert result["document"]["filename"] == "test.docx"
    assert len(result["sections"]) == 1

    product_node = result["sections"][0]

    assert product_node["title"] == "Test Product"
    assert product_node["children"][0]["title"] == "Benefits"

    content = product_node["children"][0]["content"]

    assert any(
        item["type"] == "paragraph"
        for item in content
    )

    assert any(
        item["type"] == "table"
        for item in content
    )
