"""Command-line interface for manual validation of extracted PDF tables."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from app.kb.config import KBConfig
from app.kb.manual_validation import ManualValidationStatus
from app.kb.review_workflow import PDFTableReviewWorkflow, ReviewWorkflowError


def _build_workflow(args: argparse.Namespace) -> PDFTableReviewWorkflow:
    config = KBConfig.from_environment()
    source_dir = _resolve_path(args.source_dir, config.source_dir, config.project_root)
    output_dir = _resolve_path(args.output_dir, config.output_dir, config.project_root)
    return PDFTableReviewWorkflow(output_dir=output_dir, source_dir=source_dir)


def _resolve_path(value: Path | None, default: Path, project_root: Path) -> Path:
    if value is None:
        return default
    expanded = value.expanduser()
    return (expanded if expanded.is_absolute() else project_root / expanded).resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manually review PDF tables without changing the raw KB extraction."
    )
    parser.add_argument("--source-dir", type=Path, help="Override the source PDF directory.")
    parser.add_argument("--output-dir", type=Path, help="Override the extracted KB/review directory.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List PDF tables and export current status reports.")
    review = commands.add_parser("review", help="Create or resume an editable review JSON draft.")
    review.add_argument("table_id")
    review.add_argument(
        "--open-source",
        action="store_true",
        help="Open the source PDF in the default viewer (navigate to the printed page).",
    )
    save = commands.add_parser("save", help="Save the edited review JSON draft.")
    save.add_argument("table_id")
    save.add_argument("--status", choices=[status.value for status in ManualValidationStatus], required=True)
    save.add_argument("--rejection-reason", help="Required when saving with --status rejected.")

    page = commands.add_parser("page", help="Inspect all PDF tables on a given page.")
    page.add_argument("page_number", type=int, help="One-based PDF page number.")
    page.add_argument(
        "--open-source",
        action="store_true",
        help="Open the source PDF in the default viewer (navigate to the printed page).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        workflow = _build_workflow(args)
        if args.command == "list":
            for table in workflow.list_status():
                print(
                    f"{table['table_id']}  page {table['page_number']}  "
                    f"{table['validation_status']}  {table['source_document']}"
                )
            print(f"\nStatus: {workflow.output_dir / workflow.STATUS_FILENAME}")
            print(f"Report: {workflow.output_dir / workflow.MARKDOWN_FILENAME}")
            return 0

        if args.command == "page":
            tables = workflow.tables_on_page(args.page_number)
            if not tables:
                print(f"No PDF tables found on page {args.page_number}.")
                return 0

            source_document = tables[0]["source_document"]
            for table in tables:
                print(f"\n{'=' * 60}")
                print(f"Table: {table['table_id']}")
                print(f"Source: {table['source_document']} (page {table['page_number']})")
                print(f"Extraction status: {table['extraction_status']}")
                print(f"Manual review status: {table['review_status']}")
                print(f"Table bounding box: {table['table_bbox']}")
                if table["extraction_warnings"]:
                    print(f"Extraction warnings: {', '.join(table['extraction_warnings'])}")
                else:
                    print("Extraction warnings: none")

                print(f"\nRaw extracted rows (zero-based row index):")
                for row_index, row in enumerate(table["raw_rows"]):
                    print(f"  Row {row_index}: {json.dumps(row, ensure_ascii=False)}")

                print(f"\nCandidate headers:")
                if table["candidate_header_rows"]:
                    for row_index, row in enumerate(table["candidate_header_rows"]):
                        print(f"  Header row {row_index}: {json.dumps(row, ensure_ascii=False)}")
                else:
                    print("  (none)")

                print(f"\nCandidate header groups:")
                if table["header_groups"]:
                    for group in table["header_groups"]:
                        print(
                            f"  Group starting at row {group['row_start']} ({group['evidence']}):"
                        )
                        for row in group["rows"]:
                            print(f"    {json.dumps(row, ensure_ascii=False)}")
                else:
                    print("  (none)")

                print(f"\nMerged cells:")
                if table["merged_cells"]:
                    for cell in table["merged_cells"]:
                        print(
                            f"  row_start={cell['row_start']}, row_span={cell['row_span']}, "
                            f"column_start={cell['column_start']}, column_span={cell['column_span']}, "
                            f"bbox={cell.get('bbox')}, value={json.dumps(cell.get('value'), ensure_ascii=False)}"
                        )
                else:
                    print("  (none)")

            if args.open_source:
                source_pdf = workflow.source_dir / source_document
                if not source_pdf.is_file():
                    raise ReviewWorkflowError(f"Source PDF does not exist: {source_pdf}")
                subprocess.run(["open", str(source_pdf)], check=False)
                print(f"Opened PDF; compare page {args.page_number}.")

            return 0

        review, draft_path = workflow.create_or_resume_draft(args.table_id)
        source_pdf = workflow.source_dir / review.source_document
        if args.command == "review":
            print(f"Table: {review.original_table_id}")
            print(f"Source: {source_pdf} (page {review.source_page_number})")
            print("Raw extracted rows (zero-based row index):")
            print(json.dumps(review.original_extraction.raw_rows, ensure_ascii=False, indent=2))
            print("\nCandidate header rows/groups and merged-cell geometry are retained in the draft snapshot.")
            print(f"\nEditable/resumable draft: {draft_path}")
            print("Edit confirmed_columns, rows, checklist, reviewer_notes, and outstanding_issues in that JSON.")
            if args.open_source:
                if not source_pdf.is_file():
                    raise ReviewWorkflowError(f"Source PDF does not exist: {source_pdf}")
                subprocess.run(["open", str(source_pdf)], check=False)
                print(f"Opened PDF; compare page {review.source_page_number}.")
            return 0

        status = ManualValidationStatus(args.status)
        saved = workflow.save_draft(
            args.table_id,
            status,
            rejection_reason=args.rejection_reason,
        )
        print(f"Saved {saved.original_table_id} as {saved.status.value}.")
        print(f"Persistent reviews: {workflow.state_path}")
        print(f"Validated tables: {workflow.output_dir / workflow.VALIDATED_FILENAME}")
        print(f"Review status: {workflow.output_dir / workflow.STATUS_FILENAME}")
        print(f"Markdown report: {workflow.output_dir / workflow.MARKDOWN_FILENAME}")
        return 0
    except ReviewWorkflowError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
