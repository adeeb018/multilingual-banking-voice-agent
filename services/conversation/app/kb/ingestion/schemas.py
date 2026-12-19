
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.kb.chunking.chunk_schemas import KBChunk


DocumentType = Literal["docx", "pdf_chunks"]
IngestionStatus = Literal["success", "failed"]


class IngestionResult(BaseModel):
    """Standardized result returned by the KB ingestion pipeline."""

    status: IngestionStatus

    document_type: DocumentType

    source_path: str
    source_document: str

    total_records: int | None = None
    total_chunks: int = 0

    chunks: list[KBChunk] = Field(default_factory=list)

    output_path: str | None = None

    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def successful(self) -> bool:
        return self.status == "success"

    @classmethod
    def failure(
        cls,
        *,
        document_type: DocumentType,
        source_path: str | Path,
        error: str,
    ) -> "IngestionResult":
        path = Path(source_path)

        return cls(
            status="failed",
            document_type=document_type,
            source_path=str(path),
            source_document=path.name,
            errors=[error],
        )
