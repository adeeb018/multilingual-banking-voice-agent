"""The knowledge-base index in PostgreSQL, with pgvector.

These two tables are the interface to the control layer, which answers
`search_knowledge` and `get_rate` from them. Nothing else reads them, and the
control layer never writes them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.kb.chunking.chunk_schemas import KBChunk
from app.kb.indexing.embedder import Embedder

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id        text PRIMARY KEY,
    source_document text NOT NULL,
    product         text,
    section         text,
    chunk_type      text,
    topic           text,
    text            text NOT NULL,
    metadata        jsonb NOT NULL,
    payload         jsonb,
    embedding       vector NOT NULL,
    search          tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS kb_chunks_search ON kb_chunks USING gin (search);
CREATE INDEX IF NOT EXISTS kb_chunks_topic ON kb_chunks (topic);

CREATE TABLE IF NOT EXISTS kb_index (
    only_row    boolean PRIMARY KEY DEFAULT true CHECK (only_row),
    model       text NOT NULL,
    dimensions  integer NOT NULL,
    chunk_count integer NOT NULL,
    built_at    timestamptz NOT NULL DEFAULT now()
);
"""


@dataclass(frozen=True)
class IndexedChunk:
    chunk: KBChunk
    source_document: str


def chunk_row(item: IndexedChunk) -> dict[str, Any]:
    """Columns for one chunk. DOCX and PDF chunks name their fields differently."""
    metadata = item.chunk.metadata
    return {
        "chunk_id": item.chunk.id,
        "source_document": item.source_document,
        "product": metadata.get("product"),
        "section": metadata.get("section") or metadata.get("section_name"),
        "chunk_type": metadata.get("chunk_type") or metadata.get("content_type"),
        "topic": metadata.get("topic"),
        "text": item.chunk.text,
        "metadata": json.dumps(metadata, ensure_ascii=False, default=str),
        "payload": None if item.chunk.payload is None
        else json.dumps(item.chunk.payload, ensure_ascii=False, default=str),
    }


def _vector(values: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def build_index(conn: Any, items: Sequence[IndexedChunk], embedder: Embedder) -> int:
    """Replace the whole index in one transaction, so readers see the old or the new one.

    `conn` is a psycopg 3 connection. Returns the number of chunks written.
    """
    if not items:
        raise ValueError("refusing to replace the index with nothing")
    ids = [item.chunk.id for item in items]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate chunk IDs across sources: {duplicates[:5]}")

    vectors = embedder.passages([item.chunk.text for item in items])
    if len(vectors) != len(items) or any(len(v) != embedder.dimensions for v in vectors):
        raise ValueError("embedder returned the wrong number or size of vectors")

    rows = [{**chunk_row(item), "embedding": _vector(v)} for item, v in zip(items, vectors)]
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
            cur.execute("DELETE FROM kb_chunks")
            cur.executemany(
                """
                INSERT INTO kb_chunks (chunk_id, source_document, product, section, chunk_type,
                                       topic, text, metadata, payload, embedding)
                VALUES (%(chunk_id)s, %(source_document)s, %(product)s, %(section)s, %(chunk_type)s,
                        %(topic)s, %(text)s, %(metadata)s::jsonb, %(payload)s::jsonb, %(embedding)s::vector)
                """,
                rows,
            )
            cur.execute(
                """
                INSERT INTO kb_index (model, dimensions, chunk_count, built_at)
                VALUES (%s, %s, %s, now())
                ON CONFLICT (only_row) DO UPDATE
                SET model = EXCLUDED.model, dimensions = EXCLUDED.dimensions,
                    chunk_count = EXCLUDED.chunk_count, built_at = EXCLUDED.built_at
                """,
                (embedder.model, embedder.dimensions, len(rows)),
            )
    return len(rows)
