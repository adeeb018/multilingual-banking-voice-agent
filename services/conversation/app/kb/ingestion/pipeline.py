
import json
from pathlib import Path
from typing import Literal

from app.kb.chunking.chunk_schemas import KBChunk
from app.kb.chunking.docx_chunker import chunk_normalization_result
from app.kb.ingestion.schemas import IngestionResult
from app.kb.loaders.pdf_chunk_loader import load_pdf_chunks
from app.kb.normalization.normalizer import normalize_document
from app.kb.parser.docx_parser import parse_docx


DocumentType = Literal["docx", "pdf_chunks"]


class KBIngestionPipeline:
    """Unified ingestion pipeline for DOCX documents and reviewed PDF chunks."""

    def __init__(self, max_tokens: int = 500):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")

        self.max_tokens = max_tokens

    def ingest(
        self,
        input_path: str | Path,
        document_type: DocumentType | None = None,
        output_path: str | Path | None = None,
        pdf_source_dir: str | Path | None = None,
    ) -> IngestionResult:
        path = Path(input_path)

        if not path.exists():
            return IngestionResult.failure(
                document_type=document_type or "docx",
                source_path=path,
                error=f"Input file does not exist: {path}",
            )

        if document_type is None:
            if path.suffix.lower() == ".docx":
                document_type = "docx"
            elif path.suffix.lower() == ".jsonl":
                document_type = "pdf_chunks"
            else:
                return IngestionResult.failure(
                    document_type="docx",
                    source_path=path,
                    error=(
                        "Cannot infer document type. "
                        "Use document_type='docx' or 'pdf_chunks'."
                    ),
                )

        try:
            if document_type == "docx":
                result = self._ingest_docx(path)
            elif document_type == "pdf_chunks":
                result = self._ingest_pdf_chunks(path, pdf_source_dir)
            else:
                raise ValueError(
                    f"Unsupported document type: {document_type}"
                )

            self._validate_common(result.chunks)

            if output_path is not None:
                self._save_chunks(result.chunks, Path(output_path))
                result.output_path = str(Path(output_path))

            result.status = "success"
            result.total_chunks = len(result.chunks)

            return result

        except Exception as exc:
            return IngestionResult.failure(
                document_type=document_type,
                source_path=path,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _ingest_docx(self, path: Path) -> IngestionResult:
        if path.suffix.lower() != ".docx":
            raise ValueError("DOCX ingestion requires a .docx file")

        extracted_data = parse_docx(path)
        normalized = normalize_document(extracted_data)

        chunks = chunk_normalization_result(
            normalized,
            max_tokens=self.max_tokens,
        )

        return IngestionResult(
            status="success",
            document_type="docx",
            source_path=str(path),
            source_document=normalized.source_document,
            total_records=normalized.total_records,
            total_chunks=len(chunks),
            chunks=chunks,
        )

    def _ingest_pdf_chunks(
        self,
        path: Path,
        pdf_source_dir: str | Path | None = None,
    ) -> IngestionResult:
        if path.suffix.lower() != ".jsonl":
            raise ValueError(
                "PDF chunk ingestion requires a reviewed .jsonl file"
            )

        chunks = load_pdf_chunks(path)

        source_document = path.name

        if chunks:
            source_files = {
                chunk.metadata.get("source_file")
                for chunk in chunks
                if chunk.metadata.get("source_file")
            }

            if len(source_files) == 1:
                source_document = next(iter(source_files))

        result = IngestionResult(
            status="success",
            document_type="pdf_chunks",
            source_path=str(path),
            source_document=source_document,
            total_chunks=len(chunks),
            chunks=chunks,
        )

        if pdf_source_dir is not None:
            self._validate_pdf_sources(
                chunks=chunks,
                source_dir=Path(pdf_source_dir),
                result=result,
            )

        return result

    @staticmethod
    def _validate_common(chunks: list[KBChunk]) -> None:
        if not chunks:
            raise ValueError("Ingestion produced zero chunks")

        seen_ids = set()

        for index, chunk in enumerate(chunks):
            if not chunk.id or not chunk.id.strip():
                raise ValueError(
                    f"Chunk at index {index} has an empty ID"
                )

            if chunk.id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID found: {chunk.id}"
                )

            seen_ids.add(chunk.id)

            if not chunk.text or not chunk.text.strip():
                raise ValueError(
                    f"Chunk {chunk.id} has empty text"
                )

            if not isinstance(chunk.metadata, dict):
                raise ValueError(
                    f"Chunk {chunk.id} has invalid metadata"
                )

    @staticmethod
    def _validate_pdf_sources(
        chunks: list[KBChunk],
        source_dir: Path,
        result: IngestionResult,
    ) -> None:
        from app.kb.validation.pdf_chunk_validator import (
            validate_chunks,
        )

        chunk_data = [
            chunk.model_dump(mode="json")
            for chunk in chunks
        ]

        report = validate_chunks(chunk_data, source_dir)

        result.warnings.extend(report.get("warnings", []))
        result.errors.extend(report.get("errors", []))

        if report.get("errors"):
            raise ValueError(
                "PDF source validation failed. "
                + "; ".join(report["errors"])
            )

    @staticmethod
    def _save_chunks(
        chunks: list[KBChunk],
        output_path: Path,
    ) -> None:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                data = chunk.model_dump(mode="json")

                file.write(
                    json.dumps(
                        data,
                        ensure_ascii=False,
                    )
                    + "\n"
                )
