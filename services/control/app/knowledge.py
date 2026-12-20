"""Reading the knowledge-base index that Section B builds.

The tables `kb_chunks` and `kb_index` are written by
`services/conversation/app/kb/indexing` and only read here.
"""

import threading
import time
from dataclasses import dataclass
from typing import Protocol

from .rates import RateRow
from .timing import log_stage_timing

MODEL = "intfloat/multilingual-e5-small"
MIN_SIMILARITY = 0.815
"""Below this, the best match is unrelated to banking. Measured on the real index:
off-topic questions peaked at 0.80, the weakest real question (in Kannada) at 0.83."""
CANDIDATES = 20
RRF_K = 60
RATE_TOPICS = ("term_deposit_rate", "interest_rate", "loan")


class KnowledgeUnavailable(Exception):
    """The index could not be read, or was built with a different model."""


class ModelLoading(Exception):
    """The embedding model is still loading in the background."""


@dataclass(frozen=True)
class Passage:
    source_id: str
    text: str
    source_document: str
    section: str | None


class KnowledgeBase(Protocol):
    def search(self, query: str, limit: int) -> list[Passage]: ...

    def rate_rows(self) -> list[RateRow]: ...


class QueryEmbedder(Protocol):
    model: str

    def query(self, text: str) -> list[float]: ...


class E5QueryEmbedder:
    """The model the index was built with, loaded on first use."""

    def __init__(self, model: str = MODEL) -> None:
        self.model = model
        self._encoder = None
        self._lock = threading.Lock()

    def warm(self) -> None:
        """Loading takes seconds, so the service starts it in the background rather than on the first caller."""
        try:
            self.query("warm up")
        except Exception:
            pass

    def query(self, text: str) -> list[float]:
        if self._encoder is None:
            # Control serves one request at a time, so a caller must not wait out a load or download.
            if not self._lock.acquire(blocking=False):
                raise ModelLoading("the embedding model is still loading")
            try:
                if self._encoder is None:
                    from sentence_transformers import SentenceTransformer

                    self._encoder = SentenceTransformer(self.model, device="cpu")
            finally:
                self._lock.release()
        vector = self._encoder.encode([f"query: {text}"], normalize_embeddings=True)[0]
        return [float(x) for x in vector]


_SEARCH = f"""
WITH vec AS (
    SELECT chunk_id, 1 - (embedding <=> %(v)s::vector) AS similarity,
           row_number() OVER (ORDER BY embedding <=> %(v)s::vector) AS r
    FROM kb_chunks ORDER BY embedding <=> %(v)s::vector LIMIT {CANDIDATES}
), q AS (
    SELECT to_tsquery('english', coalesce(nullif(array_to_string(array(
        SELECT quote_literal(lexeme) FROM unnest(tsvector_to_array(to_tsvector('english', %(text)s))) lexeme
    ), ' | '), ''), quote_literal('-'))) AS query
), kw AS (
    SELECT chunk_id, row_number() OVER (ORDER BY ts_rank(search, q.query) DESC) AS r
    FROM kb_chunks, q WHERE search @@ q.query
    ORDER BY ts_rank(search, q.query) DESC LIMIT {CANDIDATES}
)
SELECT c.chunk_id, c.text, c.source_document, c.section, v.similarity,
       coalesce(1.0 / ({RRF_K} + v.r), 0) + coalesce(1.0 / ({RRF_K} + k.r), 0) AS score
FROM vec v FULL JOIN kw k USING (chunk_id) JOIN kb_chunks c USING (chunk_id)
ORDER BY score DESC, c.chunk_id
"""


class PostgresKnowledge:
    """Meaning search, with keyword matches ranked in for exact names such as `NRO`.

    Keywords only reorder: if nothing is close in meaning, nothing is returned,
    so a stray word match can't answer an unrelated question.
    """

    def __init__(self, database_url: str, embedder: QueryEmbedder) -> None:
        self._database_url = database_url
        self._embedder = embedder

    def _connect(self):
        import psycopg

        return psycopg.connect(self._database_url, connect_timeout=3)

    def _check_index(self, conn, for_search: bool = True) -> None:
        row = conn.execute("SELECT model FROM kb_index").fetchone()
        if row is None:
            raise KnowledgeUnavailable("the index has not been built")
        if for_search and row[0] != self._embedder.model:
            raise KnowledgeUnavailable(f"index built with {row[0]}, questions embedded with {self._embedder.model}")

    def search(self, query: str, limit: int) -> list[Passage]:
        import psycopg

        search_started = time.perf_counter()
        search_outcome = "error"
        try:
            try:
                with self._connect() as conn:
                    self._check_index(conn)
                    emb_started = time.perf_counter()
                    emb_outcome = "error"
                    try:
                        vector = "[" + ",".join(repr(x) for x in self._embedder.query(query)) + "]"
                        emb_outcome = "success"
                    except Exception as exc:
                        raise KnowledgeUnavailable(f"embedding failed: {type(exc).__name__}") from exc
                    finally:
                        log_stage_timing(
                            stage="kb_embedding",
                            operation="SEARCH_KNOWLEDGE",
                            duration_ms=(time.perf_counter() - emb_started) * 1000.0,
                            outcome=emb_outcome,
                        )
                    vec_started = time.perf_counter()
                    vec_outcome = "error"
                    try:
                        rows = conn.execute(_SEARCH, {"v": vector, "text": query}).fetchall()
                        vec_outcome = "success"
                    finally:
                        log_stage_timing(
                            stage="kb_vector_query",
                            operation="SEARCH_KNOWLEDGE",
                            duration_ms=(time.perf_counter() - vec_started) * 1000.0,
                            outcome=vec_outcome,
                        )
            except psycopg.Error as exc:
                raise KnowledgeUnavailable(type(exc).__name__) from exc

            search_outcome = "success"
            best = max((r[4] for r in rows if r[4] is not None), default=None)
            if best is None or best < MIN_SIMILARITY:
                return []
            return [Passage(r[0], r[1], r[2], r[3]) for r in rows[:limit]]
        finally:
            log_stage_timing(
                stage="kb_search",
                operation="SEARCH_KNOWLEDGE",
                duration_ms=(time.perf_counter() - search_started) * 1000.0,
                outcome=search_outcome,
            )

    def rate_rows(self) -> list[RateRow]:
        import psycopg

        try:
            with self._connect() as conn:
                self._check_index(conn, for_search=False)
                rows = conn.execute(
                    "SELECT chunk_id, product, topic, chunk_type, payload, metadata->>'effective_date'"
                    " FROM kb_chunks WHERE topic = ANY(%s) AND payload IS NOT NULL",
                    (list(RATE_TOPICS),),
                ).fetchall()
        except psycopg.Error as exc:
            raise KnowledgeUnavailable(type(exc).__name__) from exc
        return [RateRow(*row) for row in rows]
