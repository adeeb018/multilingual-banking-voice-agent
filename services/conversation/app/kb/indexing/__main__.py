"""Build the knowledge-base index from the source documents.

    python -m app.kb.indexing --database-url postgresql://...

Runs the ingestion pipeline on every DOCX in `data/source/` and on the
reviewed PDF chunks, then embeds and replaces the index in one transaction.
Stops without touching the index if any input fails.

`--if-missing` leaves an existing index for the same model in place, so a
normal Docker start can call this without rebuilding every time.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from app.kb.indexing.embedder import MODEL
from app.kb.indexing.store import IndexedChunk, build_index
from app.kb.ingestion import KBIngestionPipeline

BASE_DIR = Path(__file__).resolve().parents[3]
PDF_DOCUMENT = "rates-at-a-glance_23rdApr'2026.pdf"
PDF_SOURCE_FILES = ("charges.json", "deposit_savings_accounts.json", "loan_rates.json", "term_deposit_rates.json")


def resolve_data_dir(data_dir: Path) -> Path:
    """Use `data/` when present, or a nested `data/data/` extract of the same files."""
    candidates = (data_dir, data_dir / "data")
    for candidate in candidates:
        documents = list((candidate / "source").glob("*.docx"))
        reviewed = candidate / "kb_review_inputs" / "chunks.jsonl"
        if documents and reviewed.exists():
            return candidate
    expected = data_dir / "source"
    reviewed = data_dir / "kb_review_inputs" / "chunks.jsonl"
    raise SystemExit(
        f"expected DOCX files in {expected} and {reviewed}. "
        "Copy the knowledge-base source documents into services/conversation/data/."
    )


def current_index(database_url: str) -> tuple[str, int, int] | None:
    """Return `(model, dimensions, chunk_count)` when an index is already stored."""
    import psycopg
    from psycopg.errors import UndefinedTable

    try:
        with psycopg.connect(database_url) as conn:
            row = conn.execute(
                "SELECT model, dimensions, chunk_count FROM kb_index"
            ).fetchone()
    except UndefinedTable:
        return None
    if row is None:
        return None
    return str(row[0]), int(row[1]), int(row[2])


def collect(data_dir: Path, max_tokens: int = 420) -> list[IndexedChunk]:
    pipeline = KBIngestionPipeline(max_tokens=max_tokens)
    data_dir = resolve_data_dir(data_dir)
    documents = sorted((data_dir / "source").glob("*.docx"))
    reviewed = data_dir / "kb_review_inputs" / "chunks.jsonl"
    if not documents or not reviewed.exists():
        raise SystemExit(f"expected DOCX files in {data_dir / 'source'} and {reviewed}")

    items: list[IndexedChunk] = []
    for path in documents:
        result = pipeline.ingest(path, document_type="docx")
        if not result.successful:
            raise SystemExit(f"{path.name}: {'; '.join(result.errors)}")
        items += [IndexedChunk(chunk, result.source_document or path.name) for chunk in result.chunks]
        print(f"{path.name}: {result.total_chunks} chunks")

    # The source JSON behind the reviewed chunks is optional; check against it when present.
    source_dir = reviewed.parent
    has_sources = all((source_dir / name).exists() for name in PDF_SOURCE_FILES)
    result = pipeline.ingest(reviewed, document_type="pdf_chunks",
                             pdf_source_dir=source_dir if has_sources else None)
    if not result.successful:
        raise SystemExit(f"{reviewed.name}: {'; '.join(result.errors)}")
    items += [IndexedChunk(chunk, PDF_DOCUMENT) for chunk in result.chunks]
    print(f"{PDF_DOCUMENT}: {result.total_chunks} reviewed chunks"
          + ("" if has_sources else " (source JSON not present, not cross-checked)"))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="skip the build when Postgres already holds an index for this model",
    )
    args = parser.parse_args(argv)
    if not args.database_url:
        parser.error("set --database-url or KB_DATABASE_URL")

    if args.if_missing:
        existing = current_index(args.database_url)
        if existing and existing[0] == args.model and existing[2] > 0:
            print(f"knowledge index already built ({existing[2]} chunks); skipping")
            return 0

    items = collect(args.data_dir)

    import psycopg

    from app.kb.indexing.embedder import E5Embedder

    embedder = E5Embedder(args.model)
    with psycopg.connect(args.database_url) as conn:
        written = build_index(conn, items, embedder)
    print(f"indexed {written} chunks with {embedder.model} ({embedder.dimensions} dimensions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
