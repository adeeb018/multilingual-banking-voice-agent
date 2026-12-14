"""Validate, extract, normalize, and serialize all required KB documents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.kb.config import KBConfig
from app.kb.loaders.docx_loader import DocumentLoadError, load_docx
from app.kb.loaders.pdf_loader import load_pdf
from app.kb.processing.normalizer import normalize_extraction
from app.kb.schemas import (
    ContentType,
    DocumentExtraction,
    IngestionResult,
    TableAuditEntry,
    TableHeaderGroup,
    TableValidationStatus,
)


class MissingSourceDocumentsError(FileNotFoundError):
    """Raised with every expected source path that is absent or not a file."""

    def __init__(self, missing_paths: list[Path]) -> None:
        self.missing_paths = missing_paths
        paths = "\n".join(str(path) for path in missing_paths)
        super().__init__(f"Required knowledge-base document(s) missing:\n{paths}")


class IngestionService:
    """Orchestrate the supported DOCX and PDF source files."""

    def __init__(self, config: KBConfig | None = None) -> None:
        self.config = config or KBConfig.from_environment()

    def _validate_sources(self) -> list[Path]:
        paths = [self.config.source_dir / name for name in self.config.expected_documents]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise MissingSourceDocumentsError(missing)
        return paths

    @staticmethod
    def _load(path: Path) -> DocumentExtraction:
        suffix = path.suffix.casefold()
        if suffix == ".docx":
            return load_docx(path)
        if suffix == ".pdf":
            return load_pdf(path)
        raise DocumentLoadError(f"Unsupported document type for {path}")

    def ingest(self) -> IngestionResult:
        """Fail on any missing or malformed source; never produce partial output."""
        source_paths = self._validate_sources()
        documents = [
            normalize_extraction(self._load(path)) for path in source_paths
        ]
        all_blocks = [block for document in documents for block in document.content_blocks]
        all_warnings = [warning for document in documents for warning in document.warnings]
        table_audit = [
            TableAuditEntry(
                table_identifier=str(block.extraction_metadata.get("table_identifier", "unknown")),
                source_document=block.source_document,
                page_number=int(block.page_number or 0),
                table_index_on_page=int(block.extraction_metadata.get("table_index_on_page", 0)),
                extracted_headers=block.structured_table.headers if block.structured_table else [],
                extracted_header_rows=block.structured_table.header_rows if block.structured_table else [],
                extracted_header_groups=block.structured_table.header_groups if block.structured_table else [],
                row_count=len(block.structured_table.raw_rows) if block.structured_table else 0,
                column_count=len(block.structured_table.column_order) if block.structured_table else 0,
                validation_status=TableValidationStatus(
                    block.extraction_metadata.get(
                        "validation_status", TableValidationStatus.EXTRACTED_UNVERIFIED.value
                    )
                ),
                product_id=block.product_id,
                section_path=list(block.section_path),
                extraction_warnings=list(block.extraction_metadata.get("warnings", [])),
                manual_review_required=bool(
                    block.extraction_metadata.get("requires_manual_review", True)
                ),
            )
            for block in all_blocks
            if block.content_type == ContentType.TABLE
            and block.document_type.value == "pdf"
        ]
        try:
            source_directory = self.config.source_dir.relative_to(
                self.config.project_root
            ).as_posix()
        except ValueError:
            source_directory = self.config.source_dir.as_posix()
        return IngestionResult(
            source_directory=source_directory,
            documents=documents,
            content_blocks=all_blocks,
            warnings=all_warnings,
            table_audit=table_audit,
        )

    def write_outputs(self, result: IngestionResult) -> tuple[Path, Path]:
        """Write extraction JSON/JSONL and a table-by-table audit report."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.config.output_dir / "knowledge_base.json"
        jsonl_path = self.config.output_dir / "knowledge_base.jsonl"
        audit_json_path = self.config.output_dir / "knowledge_base_table_audit.json"
        audit_markdown_path = self.config.output_dir / "knowledge_base_table_audit.md"
        json_path.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        with jsonl_path.open("w", encoding="utf-8", newline="\n") as stream:
            for block in result.content_blocks:
                stream.write(block.model_dump_json() + "\n")
        audit_json_path.write_text(
            json.dumps(
                [entry.model_dump(mode="json") for entry in result.table_audit],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        audit_markdown_path.write_text(
            _render_table_audit_markdown(result),
            encoding="utf-8",
        )
        return json_path, jsonl_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract and validate the Section B banking knowledge-base documents."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Override KB_SOURCE_DIR (relative paths are resolved from repository root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override KB_OUTPUT_DIR (relative paths are resolved from repository root).",
    )
    args = parser.parse_args()
    config = KBConfig.from_environment()
    if args.source_dir is not None or args.output_dir is not None:
        updates: dict[str, Path] = {}
        for field, argument in (("source_dir", args.source_dir), ("output_dir", args.output_dir)):
            if argument is not None:
                updates[field] = (
                    argument.expanduser()
                    if argument.is_absolute()
                    else config.project_root / argument
                ).resolve()
        config = config.model_copy(update=updates)

    service = IngestionService(config)
    result = service.ingest()
    json_path, jsonl_path = service.write_outputs(result)
    audit_json_path = config.output_dir / "knowledge_base_table_audit.json"
    audit_markdown_path = config.output_dir / "knowledge_base_table_audit.md"
    summary = {
        "documents": [
            {
                "source_document": document.source_document,
                "document_type": document.document_type.value,
                **document.statistics.model_dump(),
                "warning_count": len(document.warnings),
                "warnings": [warning.model_dump() for warning in document.warnings],
            }
            for document in result.documents
        ],
        "total_content_blocks": len(result.content_blocks),
        "total_warnings": len(result.warnings),
        "json_output": str(json_path),
        "jsonl_output": str(jsonl_path),
        "table_audit_json": str(audit_json_path),
        "table_audit_markdown": str(audit_markdown_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _render_table_audit_markdown(result: IngestionResult) -> str:
    """Render table audit fields without implying visual validation."""
    lines = [
        "# PDF table extraction audit",
        "",
        "Statuses describe extraction/structural checks only. `validated` is reserved for an explicit source comparison; parsed tables remain unverified otherwise.",
        "",
        "| Table | Page | Source | Product | Section | Header groups (candidate) | Rows | Status | Warnings | Manual review |",
        "|---|---:|---|---|---|---|---:|---|---|---|",
    ]
    for entry in result.table_audit:
        headers = json.dumps(
            [group.model_dump(mode="json") for group in entry.extracted_header_groups],
            ensure_ascii=False,
        )
        warnings = ", ".join(entry.extraction_warnings) or "none"
        lines.append(
            f"| {entry.table_identifier} | {entry.page_number} | {entry.source_document} "
            f"| {entry.product_id or 'unassigned'} | {' > '.join(entry.section_path) or 'unassigned'} "
            f"| `{headers}` | {entry.row_count} | {entry.validation_status.value} "
            f"| {warnings} | {'yes' if entry.manual_review_required else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())