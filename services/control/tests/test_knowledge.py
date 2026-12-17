import os

import pytest

from app.knowledge import E5QueryEmbedder, KnowledgeUnavailable, ModelLoading, Passage
from app.service import ControlService
from contracts import ControlStatus, Operation

from conftest import ask, start
from rate_rows import ROWS

SEARCH = Operation.SEARCH_KNOWLEDGE
RATE = Operation.GET_RATE
ROYALE = Passage("docx_royale", "AU Royale Savings Account > Key Benefits: 8 lounge accesses.",
                 "CASA+TD KB.docx", "Key Benefits")


class FakeKnowledge:
    def __init__(self, passages=(ROYALE,), rows=ROWS):
        self.passages, self.rows = list(passages), list(rows)
        self.available = True
        self.queries = []

    def search(self, query, limit):
        if not self.available:
            raise KnowledgeUnavailable("down")
        self.queries.append((query, limit))
        return self.passages[:limit]

    def rate_rows(self):
        if not self.available:
            raise KnowledgeUnavailable("down")
        return self.rows


@pytest.fixture
def knowledge():
    return FakeKnowledge()


@pytest.fixture
def service(bank, audit, clock, knowledge):
    return ControlService(bank, audit, now=clock, knowledge=knowledge)


def test_anyone_can_search_and_the_sources_are_audited(service, knowledge, audit):
    start(service, caller_id=None)
    response = ask(service, SEARCH, turn_id="t2", query="  What does Royale give me? ")

    assert response.status is ControlStatus.SUCCESS
    assert response.data["passages"] == [{
        "source_id": "docx_royale", "text": ROYALE.text,
        "source_document": "CASA+TD KB.docx", "section": "Key Benefits",
    }]
    assert knowledge.queries == [("What does Royale give me?", 3)]
    record = audit.records[-1]
    assert (record.retrieval_source, record.retrieved_source_ids) == ("knowledge_base", ["docx_royale"])
    assert record.turn_id == "t2"


def test_no_match_is_an_empty_answer_not_a_guess(service, knowledge, audit):
    knowledge.passages = []
    start(service)
    response = ask(service, SEARCH, query="What is the capital of France?")
    assert response.status is ControlStatus.SUCCESS and response.data["passages"] == []
    assert audit.records[-1].retrieved_source_ids == []


@pytest.mark.parametrize("arguments", [
    {},
    {"query": "   "},
    {"query": 42},
    {"query": "x" * 501},
    {"query": "rates", "limit": 0},
    {"query": "rates", "limit": 6},
    {"query": "rates", "limit": True},
    {"query": "rates", "limit": "3"},
])
def test_bad_search_arguments_are_refused(service, knowledge, arguments):
    start(service)
    response = ask(service, SEARCH, **arguments)
    assert response.status is ControlStatus.REFUSED and response.error_code == "invalid_arguments"
    assert knowledge.queries == []


def test_fixed_deposit_rate_is_exact(service, audit):
    start(service, caller_id=None)
    response = ask(service, RATE, product="fixed_deposit", tenure_days=400, senior_citizen=True)

    assert response.status is ControlStatus.SUCCESS
    assert (response.data["tenure"], response.data["rate_pct"]) == ("12 Months 1 Day to 15 Months", 7.6)
    record = audit.records[-1]
    assert (record.retrieval_source, record.retrieved_source_ids) == ("rate_table", ["td_domestic_retail_fd_4"])


def test_loan_and_savings_rates(service):
    start(service)
    loan = ask(service, RATE, product="loan", loan="personal_loan").data
    assert (loan["max_rate_pct"], loan["rate_as_printed"]) == (30, "Up to 30% p. a.")
    assert ask(service, RATE, product="savings").data["slabs"][0]["rate_pct"] == 2.5


@pytest.mark.parametrize("arguments", [
    {},
    {"product": "crypto"},
    {"product": "fixed_deposit"},
    {"product": "fixed_deposit", "tenure_days": -1},
    {"product": "fixed_deposit", "tenure_days": True},
    {"product": "fixed_deposit", "tenure_days": 12.5},
    {"product": "fixed_deposit", "tenure_months": 121},
    {"product": "fixed_deposit", "tenure_days": 400, "senior_citizen": "yes"},
    {"product": "loan"},
    {"product": "loan", "loan": "space_loan"},
    {"product": "loan", "loan": ["personal_loan"]},
])
def test_bad_rate_arguments_are_refused(service, arguments):
    start(service)
    response = ask(service, RATE, **arguments)
    assert response.status is ControlStatus.REFUSED and response.error_code == "invalid_arguments"


def test_tenure_with_no_published_rate(service):
    start(service)
    response = ask(service, RATE, product="nre_fd", tenure_months=6)
    assert response.status is ControlStatus.FAILED and response.error_code == "no_rate"


def test_index_down_fails_softly(service, knowledge):
    knowledge.available = False
    start(service)
    for op, arguments in ((SEARCH, {"query": "lockers"}), (RATE, {"product": "savings"})):
        response = ask(service, op, **arguments)
        assert response.status is ControlStatus.FAILED and response.error_code == "knowledge_unavailable"


def test_malformed_rate_data_fails_softly(service, knowledge):
    broken = ROWS[0].__class__(**{**ROWS[0].__dict__, "payload": {"tenure": "whenever"}})
    knowledge.rows = [broken]
    start(service)
    response = ask(service, RATE, product="fixed_deposit", tenure_days=10)
    assert response.error_code == "knowledge_unavailable"


def test_without_an_index_it_is_not_available(bank, audit, clock):
    service = ControlService(bank, audit, now=clock)
    start(service)
    assert ask(service, SEARCH, query="lockers").error_code == "not_available"


def test_a_question_does_not_wait_for_the_model_to_load():
    embedder = E5QueryEmbedder()
    embedder._lock.acquire()
    try:
        with pytest.raises(ModelLoading):
            embedder.query("FD rates")
    finally:
        embedder._lock.release()


DATABASE_URL = os.environ.get("KB_TEST_DATABASE_URL")
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS kb_chunks; DROP TABLE IF EXISTS kb_index;
CREATE TABLE kb_chunks (
    chunk_id text PRIMARY KEY, source_document text NOT NULL, product text, section text,
    chunk_type text, topic text, text text NOT NULL, metadata jsonb NOT NULL, payload jsonb,
    embedding vector NOT NULL,
    search tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE TABLE kb_index (only_row boolean PRIMARY KEY DEFAULT true, model text NOT NULL,
    dimensions integer NOT NULL, chunk_count integer NOT NULL, built_at timestamptz NOT NULL DEFAULT now());
"""


class AxisEmbedder:
    """Questions about lockers point one way, about the NRO deposit another."""

    model = "test/axes"

    def query(self, text):
        text = text.lower()
        if "locker" in text:
            return [1.0, 0.0, 0.0]
        if "nro" in text or "deposit" in text:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


@pytest.mark.skipif(not DATABASE_URL, reason="set KB_TEST_DATABASE_URL to a disposable database")
def test_postgres_search_and_rate_rows():
    import psycopg

    from app.knowledge import PostgresKnowledge

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(SCHEMA)
        conn.execute(
            "INSERT INTO kb_chunks (chunk_id, source_document, section, topic, chunk_type, product, text,"
            " metadata, payload, embedding) VALUES"
            " ('locker', 'rates.pdf', 'Locker', 'locker', 'row', NULL, 'Locker rent is 2000 a year.',"
            "  '{}', NULL, '[1,0,0]'),"
            " ('nro', 'rates.pdf', 'Term Deposits', 'term_deposit_rate', 'row', 'nro_fd',"
            "  'NRO fixed deposit, 12 months: 6.35%.', '{\"effective_date\": \"2026-04-23\"}',"
            "  '{\"tenure\": \"12 months\", \"regular_below_3cr\": 6.35}', '[0,1,0]')"
        )

    kb = PostgresKnowledge(DATABASE_URL, AxisEmbedder())
    with pytest.raises(KnowledgeUnavailable, match="not been built"):
        kb.search("locker rent", 3)

    class LoadingEmbedder(AxisEmbedder):
        def query(self, text):
            raise ModelLoading("still loading")

    loading = PostgresKnowledge(DATABASE_URL, LoadingEmbedder())
    with pytest.raises(KnowledgeUnavailable, match="not been built"):
        loading.search("locker rent", 3)

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("INSERT INTO kb_index (model, dimensions, chunk_count) VALUES ('test/axes', 3, 2)")

    assert [p.source_id for p in kb.search("locker rent?", 3)] == ["locker", "nro"]
    assert [p.source_id for p in kb.search("locker rent?", 1)] == ["locker"]
    assert kb.search("tell me about the weather", 3) == []
    with pytest.raises(KnowledgeUnavailable, match="ModelLoading"):
        loading.search("locker rent", 3)
    assert [p.source_id for p in kb.search("O'Brien's NRO deposit & more", 3)][0] == "nro"

    rows = kb.rate_rows()
    assert [(r.chunk_id, r.effective_date, r.payload["regular_below_3cr"]) for r in rows] == [
        ("nro", "2026-04-23", 6.35)]

    other = PostgresKnowledge(DATABASE_URL, type("Other", (AxisEmbedder,), {"model": "other"})())
    with pytest.raises(KnowledgeUnavailable, match="index built with test/axes"):
        other.search("locker", 3)
    assert other.rate_rows()
