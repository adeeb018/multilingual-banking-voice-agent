
import json

import pytest

from app.kb.loaders.pdf_chunk_loader import (
    PDFChunkLoadError,
    load_pdf_chunks,
)


def test_load_valid_chunks(tmp_path):
    file_path = tmp_path / "chunks.jsonl"

    data = [
        {
            "id": "chunk_1",
            "text": "Savings account information",
            "metadata": {"source_file": "savings.json"},
            "payload": {"rate": 2.5},
        },
        {
            "id": "chunk_2",
            "text": "Deposit information",
            "metadata": {"source_file": "deposits.json"},
            "payload": None,
        },
    ]

    file_path.write_text(
        "\n".join(json.dumps(item) for item in data),
        encoding="utf-8",
    )

    chunks = load_pdf_chunks(file_path)

    assert len(chunks) == 2
    assert chunks[0].id == "chunk_1"
    assert chunks[0].payload == {"rate": 2.5}
    assert chunks[1].payload is None


def test_skip_blank_lines(tmp_path):
    file_path = tmp_path / "chunks.jsonl"

    valid_chunk = {
        "id": "chunk_1",
        "text": "Test content",
        "metadata": {},
        "payload": {},
    }

    file_path.write_text(
        "\n" + json.dumps(valid_chunk) + "\n\n",
        encoding="utf-8",
    )

    chunks = load_pdf_chunks(file_path)

    assert len(chunks) == 1



def test_invalid_json_reports_line_number(tmp_path):
    file_path = tmp_path / "chunks.jsonl"

    valid_chunk = {
        "id": "chunk_1",
        "text": "Valid first line",
        "metadata": {},
        "payload": None,
    }

    file_path.write_text(
        json.dumps(valid_chunk) + "\n" + "invalid json\n",
        encoding="utf-8",
    )

    with pytest.raises(PDFChunkLoadError, match="line 2"):
        load_pdf_chunks(file_path)



def test_duplicate_ids_are_rejected(tmp_path):
    file_path = tmp_path / "chunks.jsonl"

    chunk = {
        "id": "duplicate",
        "text": "Test",
        "metadata": {},
        "payload": None,
    }

    file_path.write_text(
        json.dumps(chunk) + "\n" + json.dumps(chunk),
        encoding="utf-8",
    )

    with pytest.raises(PDFChunkLoadError, match="Duplicate chunk ID"):
        load_pdf_chunks(file_path)


def test_missing_required_field_is_rejected(tmp_path):
    file_path = tmp_path / "chunks.jsonl"

    chunk = {
        "id": "chunk_1",
        "text": "Test",
        "metadata": {},
    }

    file_path.write_text(json.dumps(chunk), encoding="utf-8")

    with pytest.raises(PDFChunkLoadError, match="Missing fields"):
        load_pdf_chunks(file_path)


def test_non_object_json_is_rejected(tmp_path):
    file_path = tmp_path / "chunks.jsonl"
    file_path.write_text(json.dumps(["not", "an", "object"]))

    with pytest.raises(PDFChunkLoadError, match="Expected a JSON object"):
        load_pdf_chunks(file_path)
