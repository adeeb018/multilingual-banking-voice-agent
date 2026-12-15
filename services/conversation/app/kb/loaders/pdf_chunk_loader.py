
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.kb.chunking.chunk_schemas import KBChunk


class PDFChunkLoadError(Exception):
    """Raised when PDF chunk data cannot be loaded or validated."""


class PDFChunkLoader:
    """
    Loads pre-generated PDF chunks from a JSONL file.

    Expected JSONL structure per line:

    {
        "id": "...",
        "text": "...",
        "metadata": {},
        "payload": {}
    }
    """

    def load(self, path: str | Path) -> list[KBChunk]:
        file_path = Path(path)

        if not file_path.exists():
            raise PDFChunkLoadError(
                f"Chunk file does not exist: {file_path}"
            )

        if not file_path.is_file():
            raise PDFChunkLoadError(
                f"Path is not a file: {file_path}"
            )

        chunks: list[KBChunk] = []
        seen_ids: set[str] = set()

        try:
            with file_path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue

                    try:
                        raw_data: Any = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise PDFChunkLoadError(
                            f"Invalid JSON at line {line_number}: {exc}"
                        ) from exc

                    if not isinstance(raw_data, dict):
                        raise PDFChunkLoadError(
                            f"Expected a JSON object at line {line_number}"
                        )

                    required_fields = {
                        "id",
                        "text",
                        "metadata",
                        "payload",
                    }

                    missing_fields = required_fields - raw_data.keys()

                    if missing_fields:
                        raise PDFChunkLoadError(
                            f"Missing fields at line {line_number}: "
                            f"{sorted(missing_fields)}"
                        )

                    try:
                        chunk = KBChunk.model_validate(raw_data)
                    except Exception as exc:
                        raise PDFChunkLoadError(
                            f"Invalid chunk at line {line_number}: {exc}"
                        ) from exc

                    if chunk.id in seen_ids:
                        raise PDFChunkLoadError(
                            f"Duplicate chunk ID '{chunk.id}' "
                            f"at line {line_number}"
                        )

                    seen_ids.add(chunk.id)
                    chunks.append(chunk)

        except UnicodeDecodeError as exc:
            raise PDFChunkLoadError(
                f"Unable to decode file as UTF-8: {file_path}"
            ) from exc
        except OSError as exc:
            raise PDFChunkLoadError(
                f"Unable to read chunk file: {exc}"
            ) from exc

        return chunks


def load_pdf_chunks(path: str | Path) -> list[KBChunk]:
    """Convenience function to load PDF chunks."""
    return PDFChunkLoader().load(path)
