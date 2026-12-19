
from app.kb.schemas import ContentType
from app.kb.normalization.normalizer import normalize_document


def make_heading(level, title, content=None, children=None):
    return {
        "type": "heading",
        "level": level,
        "title": title,
        "formatting": {
            "font_size": 12.0,
            "is_bold": True,
            "is_underline": False,
        },
        "leading_tabs": max(level - 2, 0),
        "content": content or [],
        "children": children or [],
    }


def test_normalize_paragraph():
    extracted = {
        "document": {
            "filename": "test.docx",
        },
        "content": [],
        "sections": [
            make_heading(
                1,
                "Test Product",
                children=[
                    make_heading(
                        2,
                        "Eligibility",
                        content=[
                            {
                                "type": "paragraph",
                                "text": "Applicant must be an Indian citizen.",
                            }
                        ],
                    )
                ],
            )
        ],
    }

    result = normalize_document(extracted)

    assert result.total_records == 1

    record = result.records[0]

    assert record.product == "Test Product"
    assert record.section == "Eligibility"
    assert record.content_type == ContentType.PARAGRAPH

    assert record.content == (
        "Test Product > Eligibility: "
        "Applicant must be an Indian citizen."
    )


def test_normalize_list_item():
    extracted = {
        "document": {
            "filename": "test.docx",
        },
        "content": [],
        "sections": [
            make_heading(
                1,
                "Test Product",
                children=[
                    make_heading(
                        2,
                        "Benefits",
                        content=[
                            {
                                "type": "list_item",
                                "text": "Zero balance requirement.",
                            }
                        ],
                    )
                ],
            )
        ],
    }

    result = normalize_document(extracted)

    assert result.total_records == 1

    record = result.records[0]

    assert record.content_type == ContentType.LIST_ITEM
    assert "Zero balance requirement." in record.content


def test_normalize_l1_to_l4_hierarchy():
    extracted = {
        "document": {
            "filename": "test.docx",
        },
        "content": [],
        "sections": [
            make_heading(
                1,
                "Test Product",
                children=[
                    make_heading(
                        2,
                        "Charges",
                        children=[
                            make_heading(
                                3,
                                "Fund Transfer Charges",
                                children=[
                                    make_heading(
                                        4,
                                        "Online",
                                        content=[
                                            {
                                                "type": "paragraph",
                                                "text": "IMPS charges apply.",
                                            }
                                        ],
                                    )
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    }

    result = normalize_document(extracted)

    record = result.records[0]

    assert record.product == "Test Product"
    assert record.section == "Charges"
    assert record.subsection == "Online"

    assert record.heading_path == [
        "Test Product",
        "Charges",
        "Fund Transfer Charges",
        "Online",
    ]


def test_normalize_table():
    extracted = {
        "document": {
            "filename": "test.docx",
        },
        "content": [],
        "sections": [
            make_heading(
                1,
                "Test Product",
                children=[
                    make_heading(
                        2,
                        "Charges",
                        content=[
                            {
                                "type": "table",
                                "rows": [
                                    {
                                        "cells": [
                                            {
                                                "content": [
                                                    {
                                                        "type": "paragraph",
                                                        "text": "Parameter",
                                                    }
                                                ]
                                            },
                                            {
                                                "content": [
                                                    {
                                                        "type": "paragraph",
                                                        "text": "Details",
                                                    }
                                                ]
                                            },
                                        ]
                                    },
                                    {
                                        "cells": [
                                            {
                                                "content": [
                                                    {
                                                        "type": "paragraph",
                                                        "text": "Annual Fee",
                                                    }
                                                ]
                                            },
                                            {
                                                "content": [
                                                    {
                                                        "type": "paragraph",
                                                        "text": "Rs 349",
                                                    }
                                                ]
                                            },
                                        ]
                                    },
                                ],
                            }
                        ],
                    )
                ],
            )
        ],
    }

    result = normalize_document(extracted)

    assert result.total_records == 1

    record = result.records[0]

    assert record.content_type == ContentType.TABLE_ROW
    assert record.product == "Test Product"
    assert record.section == "Charges"
    assert record.table_headers == ["Parameter", "Details"]
    assert record.table_values == ["Annual Fee", "Rs 349"]


def test_normalize_multiple_content_types():
    extracted = {
        "document": {
            "filename": "test.docx",
        },
        "content": [
            {
                "type": "paragraph",
                "text": "Introduction.",
            }
        ],
        "sections": [
            make_heading(
                1,
                "Test Product",
                children=[
                    make_heading(
                        2,
                        "Benefits",
                        content=[
                            {
                                "type": "paragraph",
                                "text": "Paragraph content.",
                            },
                            {
                                "type": "list_item",
                                "text": "List content.",
                            },
                        ],
                    )
                ],
            )
        ],
    }

    result = normalize_document(extracted)

    assert result.total_records == 3

    types = [record.content_type for record in result.records]

    assert types == [
        ContentType.PARAGRAPH,
        ContentType.PARAGRAPH,
        ContentType.LIST_ITEM,
    ]


def test_source_document_is_preserved():
    extracted = {
        "document": {
            "filename": "CASA+TD KB.docx",
        },
        "content": [
            {
                "type": "paragraph",
                "text": "Some content.",
            }
        ],
        "sections": [],
    }

    result = normalize_document(extracted)

    assert result.source_document == "CASA+TD KB.docx"
    assert result.records[0].source_document == "CASA+TD KB.docx"


def test_empty_document():
    extracted = {
        "document": {
            "filename": "empty.docx",
        },
        "content": [],
        "sections": [],
    }

    result = normalize_document(extracted)

    assert result.total_records == 0
    assert result.records == []
