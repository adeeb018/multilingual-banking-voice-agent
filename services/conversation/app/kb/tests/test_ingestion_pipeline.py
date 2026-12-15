
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.kb.chunking.chunk_schemas import KBChunk
from app.kb.ingestion.pipeline import KBIngestionPipeline


def make_chunk(
    chunk_id="chunk-001",
    text="Savings account information",
):
    return KBChunk(
        id=chunk_id,
        text=text,
        metadata={"product": "Savings Account"},
        payload={},
    )


@pytest.fixture
def pipeline():
    return KBIngestionPipeline(max_tokens=500)


def test_pipeline_rejects_missing_file(pipeline, tmp_path):
    result = pipeline.ingest(
        tmp_path / "missing.docx",
        document_type="docx",
    )

    assert result.status == "failed"
    assert "does not exist" in result.errors[0]


def test_pipeline_rejects_unsupported_file(pipeline, tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("test")

    result = pipeline.ingest(file_path)

    assert result.status == "failed"
    assert "Cannot infer document type" in result.errors[0]


def test_pipeline_rejects_invalid_docx_extension(pipeline, tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("test")

    result = pipeline.ingest(
        file_path,
        document_type="docx",
    )

    assert result.status == "failed"
    assert "requires a .docx file" in result.errors[0]


def test_pipeline_rejects_invalid_pdf_extension(pipeline, tmp_path):
    file_path = tmp_path / "document.pdf"
    file_path.write_text("test")

    result = pipeline.ingest(
        file_path,
        document_type="pdf_chunks",
    )

    assert result.status == "failed"
    assert "requires a reviewed .jsonl file" in result.errors[0]


def test_common_validation_rejects_empty_chunks():
    with pytest.raises(ValueError, match="zero chunks"):
        KBIngestionPipeline._validate_common([])


def test_common_validation_rejects_duplicate_ids():
    chunks = [
        make_chunk("duplicate"),
        make_chunk("duplicate"),
    ]

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        KBIngestionPipeline._validate_common(chunks)



def test_common_validation_rejects_empty_text():
    chunk = make_chunk()

    # Simulate invalid data after model construction.
    object.__setattr__(chunk, "text", "   ")

    with pytest.raises(ValueError, match="empty text"):
        KBIngestionPipeline._validate_common([chunk])



def test_docx_ingestion(
    pipeline,
    tmp_path,
    monkeypatch,
):
    from app.kb.ingestion import pipeline as pipeline_module

    file_path = tmp_path / "Assets_KB.docx"
    file_path.write_bytes(b"fake docx")

    normalized = SimpleNamespace(
        source_document="Assets_KB.docx",
        total_records=10,
    )

    expected_chunks = [
        make_chunk("docx-chunk-001"),
        make_chunk("docx-chunk-002"),
    ]

    monkeypatch.setattr(
        pipeline_module,
        "parse_docx",
        lambda path: {"document": {"filename": path.name}},
    )

    monkeypatch.setattr(
        pipeline_module,
        "normalize_document",
        lambda extracted: normalized,
    )

    monkeypatch.setattr(
        pipeline_module,
        "chunk_normalization_result",
        lambda result, max_tokens: expected_chunks,
    )

    result = pipeline.ingest(file_path)

    assert result.status == "success"
    assert result.document_type == "docx"
    assert result.source_document == "Assets_KB.docx"
    assert result.total_records == 10
    assert result.total_chunks == 2
    assert len(result.chunks) == 2


def test_pdf_chunk_ingestion(
    pipeline,
    tmp_path,
    monkeypatch,
):
    from app.kb.ingestion import pipeline as pipeline_module

    file_path = tmp_path / "chunks.jsonl"
    file_path.write_text("{}\n")

    expected_chunks = [
        KBChunk(
            id="pdf-chunk-001",
            text="Deposit interest rates",
            metadata={
                "source_file": "rates-at-a-glance.pdf",
                "topic": "deposit_rates",
            },
            payload={},
        )
    ]

    monkeypatch.setattr(
        pipeline_module,
        "load_pdf_chunks",
        lambda path: expected_chunks,
    )

    result = pipeline.ingest(file_path)

    assert result.status == "success"
    assert result.document_type == "pdf_chunks"
    assert result.source_document == "rates-at-a-glance.pdf"
    assert result.total_records is None
    assert result.total_chunks == 1


def test_pipeline_saves_output_jsonl(
    pipeline,
    tmp_path,
    monkeypatch,
):
    from app.kb.ingestion import pipeline as pipeline_module

    file_path = tmp_path / "Assets_KB.docx"
    file_path.write_bytes(b"fake docx")

    normalized = SimpleNamespace(
        source_document="Assets_KB.docx",
        total_records=1,
    )

    chunks = [make_chunk("output-001")]

    monkeypatch.setattr(
        pipeline_module,
        "parse_docx",
        lambda path: {},
    )
    monkeypatch.setattr(
        pipeline_module,
        "normalize_document",
        lambda extracted: normalized,
    )
    monkeypatch.setattr(
        pipeline_module,
        "chunk_normalization_result",
        lambda result, max_tokens: chunks,
    )

    output_path = tmp_path / "output" / "chunks.jsonl"

    result = pipeline.ingest(
        file_path,
        output_path=output_path,
    )

    assert result.status == "success"
    assert result.output_path == str(output_path)
    assert output_path.exists()

    saved = json.loads(output_path.read_text().strip())

    assert saved["id"] == "output-001"


def test_pipeline_handles_parser_exception(
    pipeline,
    tmp_path,
    monkeypatch,
):
    from app.kb.ingestion import pipeline as pipeline_module

    file_path = tmp_path / "Assets_KB.docx"
    file_path.write_bytes(b"fake docx")

    def raise_error(path):
        raise RuntimeError("Parser failed")

    monkeypatch.setattr(
        pipeline_module,
        "parse_docx",
        raise_error,
    )

    result = pipeline.ingest(file_path)

    assert result.status == "failed"
    assert "Parser failed" in result.errors[0]
