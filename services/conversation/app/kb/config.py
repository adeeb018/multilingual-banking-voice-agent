"""Paths and expected source files for knowledge-base ingestion."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict

EXPECTED_DOCUMENTS = (
    "Assets_KB.docx",
    "CASA+TD KB.docx",
    "MF HI LI 3IN1 KB.docx",
    "rates-at-a-glance_23rdApr'2026 - Copy.pdf",
)


def find_project_root(start: Path | None = None) -> Path:
    """Find the repository root using its docs and Section B directories."""
    origin = (start or Path(__file__)).resolve()
    candidates = (origin.parent, *origin.parents)
    for candidate in candidates:
        if (candidate / "docs" / "knowledge_base").is_dir() and (
            candidate / "services" / "conversation"
        ).is_dir():
            return candidate
    raise RuntimeError(
        f"Could not locate project root from {origin}; expected docs/knowledge_base "
        "and services/conversation directories."
    )


def _configured_path(value: str | None, default: Path, project_root: Path) -> Path:
    if not value:
        return default.resolve()
    path = Path(value).expanduser()
    return (path if path.is_absolute() else project_root / path).resolve()


class KBConfig(BaseModel):
    """Resolved input and output locations for a single ingestion run."""

    model_config = ConfigDict(frozen=True)

    project_root: Path
    source_dir: Path
    output_dir: Path
    expected_documents: tuple[str, ...] = EXPECTED_DOCUMENTS

    @classmethod
    def from_environment(cls) -> "KBConfig":
        project_root = find_project_root()
        return cls(
            project_root=project_root,
            source_dir=_configured_path(
                os.getenv("KB_SOURCE_DIR"),
                project_root / "docs" / "knowledge_base",
                project_root,
            ),
            output_dir=_configured_path(
                os.getenv("KB_OUTPUT_DIR"),
                project_root
                / "services"
                / "conversation"
                / "data"
                / "kb_processed",
                project_root,
            ),
        )