import hashlib
import json
import math
import os

import pytest

from app.kb.chunking.chunk_schemas import KBChunk
from app.kb.indexing.store import IndexedChunk, build_index, chunk_row


class WordHashEmbedder:
    """Stands in for E5: one dimension per hashed word, normalised."""

    model = "test/word-hash"
    dimensions = 32

    def passages(self, texts):
        return [self._vector(t) for t in texts]

    def query(self, text):
        return self._vector(text)

    def _vector(self, text):
        v = [0.0] * self.dimensions
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


DOCX = KBChunk(
    id="docx_1",
    text="AU Royale Savings Account offers 8 complimentary lounge accesses.",
    metadata={"product": "AU Royale Savings Account", "section": "Key Benefits",
              "content_type": "list_item", "source_document": "CASA+TD KB.docx"},
    payload={"records": []},
)
PDF = KBChunk(
    id="td_domestic_retail_fd_0",
    text="Domestic fixed deposit, tenure 7 Days to 1 Month 15 Days: regular rate 3.50% p.a.",
    metadata={"product": "domestic_retail_fd", "section_name": "Term Deposits", "chunk_type": "row",
              "topic": "term_deposit_rate", "source_file": "term_deposit_rates.json"},
    payload={"tenure": "7 Days to 1 Month 15 Days", "regular_callable_below_3cr": 3.5},
)
ITEMS = [IndexedChunk(DOCX, "CASA+TD KB.docx"), IndexedChunk(PDF, "rates.pdf")]


def test_docx_and_pdf_chunks_land_in_the_same_columns():
    docx, pdf = chunk_row(ITEMS[0]), chunk_row(ITEMS[1])
    assert (docx["section"], docx["chunk_type"], docx["topic"]) == ("Key Benefits", "list_item", None)
    assert (pdf["section"], pdf["chunk_type"], pdf["topic"]) == ("Term Deposits", "row", "term_deposit_rate")
    assert pdf["source_document"] == "rates.pdf"
    assert json.loads(pdf["payload"])["regular_callable_below_3cr"] == 3.5


def test_null_payload_stays_null():
    chunk = KBChunk(id="disclaimer", text="T&C apply.", metadata={}, payload=None)
    assert chunk_row(IndexedChunk(chunk, "rates.pdf"))["payload"] is None


class Unused:
    def transaction(self):
        raise AssertionError("the database must not be touched")


def test_empty_index_is_refused():
    with pytest.raises(ValueError, match="nothing"):
        build_index(Unused(), [], WordHashEmbedder())


def test_duplicate_ids_across_sources_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        build_index(Unused(), [ITEMS[0], IndexedChunk(DOCX, "other.docx")], WordHashEmbedder())


def test_wrong_size_vectors_are_refused():
    class Short(WordHashEmbedder):
        def passages(self, texts):
            return [v[:-1] for v in super().passages(texts)]

    with pytest.raises(ValueError, match="wrong number or size"):
        build_index(Unused(), ITEMS, Short())


DATABASE_URL = os.environ.get("KB_TEST_DATABASE_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="set KB_TEST_DATABASE_URL to a disposable database")
def test_index_is_replaced_whole_and_searchable():
    import psycopg

    embedder = WordHashEmbedder()
    with psycopg.connect(DATABASE_URL) as conn:
        assert build_index(conn, ITEMS, embedder) == 2
        assert build_index(conn, ITEMS[1:], embedder) == 1

        rows = conn.execute("SELECT chunk_id, source_document, topic FROM kb_chunks").fetchall()
        assert rows == [("td_domestic_retail_fd_0", "rates.pdf", "term_deposit_rate")]
        assert conn.execute("SELECT model, dimensions, chunk_count FROM kb_index").fetchall() == [
            ("test/word-hash", 32, 1)
        ]
        hit = conn.execute(
            "SELECT chunk_id FROM kb_chunks WHERE search @@ plainto_tsquery('english', 'deposits')"
        ).fetchall()
        assert hit == [("td_domestic_retail_fd_0",)]
        payload = conn.execute("SELECT payload->>'regular_callable_below_3cr' FROM kb_chunks").fetchone()
        assert payload == ("3.5",)
