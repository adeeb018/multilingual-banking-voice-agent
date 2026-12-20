"""Stage 5.2.2 tests for PII-free Section C performance instrumentation."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest
from contracts import Channel, ControlRequest, ControlStatus, Operation

from app.http_bank import HttpBank, SIMULATED_HEADER
from app.knowledge import PostgresKnowledge
from app.service import ControlService


def test_section_c_control_service_and_http_bank_emit_pii_free_timing(
    service: ControlService,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.performance")

    service.start_session("CS-CTRL-PERF", Channel.PHONE)

    resp = service.handle(
        ControlRequest(
            call_session_id="CS-CTRL-PERF",
            turn_id="t1",
            operation=Operation.GET_RATE,
            arguments={"product": "savings"},
        )
    )
    assert resp.status is ControlStatus.REFUSED or resp.status is ControlStatus.FAILED or resp.status is ControlStatus.SUCCESS

    perf_records = [r for r in caplog.records if r.name == "app.performance"]
    stages = [getattr(r, "stage", None) for r in perf_records]
    assert "control_lock_wait" in stages
    assert "control_lock_hold" in stages
    assert "control_service_handle" in stages
    for r in perf_records:
        assert isinstance(getattr(r, "duration_ms"), float)
        assert getattr(r, "duration_ms") >= 0.0
        assert getattr(r, "call_session_id") == "CS-CTRL-PERF"
        assert getattr(r, "turn_id") == "t1"
        assert getattr(r, "operation") == "get_rate"

    # HttpBank._send redacts customer_id, account_no, card_id, and action_id across all endpoints
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={SIMULATED_HEADER: "true"}, json={"accounts": []})

    http_bank = HttpBank("http://bank.test", transport=httpx.MockTransport(handler))
    for method, path, expected_op, secrets in (
        ("GET", "/customers", "GET /customers", ()),
        ("GET", "/customers/CUST-SECRET-999/accounts", "GET /customers/{customer_id}/accounts", ("CUST-SECRET-999",)),
        (
            "GET",
            "/customers/C1/accounts/123456789012/transactions",
            "GET /customers/{customer_id}/accounts/{account_no}/transactions",
            ("C1", "123456789012"),
        ),
        (
            "POST",
            "/customers/CUST-42/cards/CARD-9988/block",
            "POST /customers/{customer_id}/cards/{card_id}/block",
            ("CUST-42", "CARD-9988"),
        ),
        (
            "PUT",
            "/customers/CUST-77/cards/CARD-123/controls",
            "PUT /customers/{customer_id}/cards/{card_id}/controls",
            ("CUST-77", "CARD-123"),
        ),
        ("GET", "/actions/ACT-555", "GET /actions/{action_id}", ("ACT-555",)),
    ):
        caplog.clear()
        http_bank._send(method, path)
        bank_recs = [r for r in caplog.records if r.name == "app.performance" and getattr(r, "stage", None) == "bank_http"]
        assert len(bank_recs) == 1
        assert getattr(bank_recs[0], "operation") == expected_op
        for secret in secrets:
            assert secret not in bank_recs[0].message
            assert secret not in getattr(bank_recs[0], "operation")


def test_section_c_knowledge_search_emits_embedding_vector_and_total_timing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.performance")

    class _FakeEmbedder:
        model = "intfloat/multilingual-e5-small"

        def query(self, text: str) -> list[float]:
            return [0.1, 0.2]

    class _FakeCursor:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def fetchone(self) -> Any:
            return ("intfloat/multilingual-e5-small",)

        def fetchall(self) -> list[Any]:
            return self._rows

    class _FakeConn:
        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            return _FakeCursor([("c1", "Zero balance savings", "doc.md", "Savings", 0.92)])

    kb = PostgresKnowledge("postgresql://fake", embedder=_FakeEmbedder())
    kb._connect = lambda: _FakeConn()  # type: ignore[method-assign]
    passages = kb.search("Secret customer query about FD?", limit=2)
    assert len(passages) == 1

    perf_records = [r for r in caplog.records if r.name == "app.performance"]
    stages = {getattr(r, "stage", None) for r in perf_records}
    assert {"kb_embedding", "kb_vector_query", "kb_search"}.issubset(stages)
    for r in perf_records:
        assert "Secret customer query" not in r.message


def test_section_c_logging_failure_never_breaks_control_service(
    service: ControlService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import timing as timing_mod

    monkeypatch.setattr(timing_mod.perf_logger, "info", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("log broke")))
    status = service.start_session("CS-CTRL-LOGFAIL", Channel.PHONE)
    assert status.call_session_id == "CS-CTRL-LOGFAIL"
    resp = service.handle(
        ControlRequest(
            call_session_id="CS-CTRL-LOGFAIL",
            turn_id="t1",
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
        )
    )
    assert resp.status is not None


def test_section_c_concurrent_lock_contention_correlation_and_exception_release(
    audit: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import threading
    import time
    from contracts import AuthLevel

    caplog.set_level(logging.INFO, logger="app.performance")

    a_entered = threading.Event()
    b_about_to_call = threading.Event()

    def contended_handler(request: httpx.Request) -> httpx.Response:
        if "/customers/CUST-A/accounts" in request.url.path:
            a_entered.set()
            b_about_to_call.wait(timeout=2.0)
            time.sleep(0.05)
            return httpx.Response(200, headers={SIMULATED_HEADER: "true"}, json={"accounts": []})
        if "/customers/CUST-B/accounts" in request.url.path:
            return httpx.Response(200, headers={SIMULATED_HEADER: "true"}, json={"accounts": []})
        return httpx.Response(404, headers={SIMULATED_HEADER: "true"}, json={"detail": "not_found"})

    http_bank = HttpBank("http://bank.test", transport=httpx.MockTransport(contended_handler))
    svc = ControlService(http_bank, audit)
    svc.start_session("CS-LOCK-A", Channel.PHONE)
    svc.start_session("CS-LOCK-B", Channel.PHONE)
    svc._sessions.get("CS-LOCK-A").customer_id = "CUST-A"
    svc._sessions.get("CS-LOCK-A").auth_level = AuthLevel.L2_VERIFIED
    svc._sessions.get("CS-LOCK-B").customer_id = "CUST-B"
    svc._sessions.get("CS-LOCK-B").auth_level = AuthLevel.L2_VERIFIED
    caplog.clear()

    results: dict[str, Any] = {}

    def run_a() -> None:
        results["A"] = svc.handle(
            ControlRequest(
                call_session_id="CS-LOCK-A",
                turn_id="turn-a",
                operation=Operation.GET_ACCOUNTS_SUMMARY,
                arguments={},
            )
        )

    def run_b() -> None:
        assert a_entered.wait(timeout=2.0)
        b_about_to_call.set()
        results["B"] = svc.handle(
            ControlRequest(
                call_session_id="CS-LOCK-B",
                turn_id="turn-b",
                operation=Operation.GET_ACCOUNTS_SUMMARY,
                arguments={},
            )
        )

    t_a = threading.Thread(target=run_a)
    t_b = threading.Thread(target=run_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=3.0)
    t_b.join(timeout=3.0)

    perf_recs = [r for r in caplog.records if r.name == "app.performance"]
    b_waits = [
        r for r in perf_recs
        if getattr(r, "stage", None) == "control_lock_wait" and getattr(r, "call_session_id", None) == "CS-LOCK-B"
    ]
    assert len(b_waits) == 1
    assert getattr(b_waits[0], "duration_ms") >= 25.0

    # Both threads' bank_http records must carry their own correlation IDs
    bank_a = [
        r for r in perf_recs
        if getattr(r, "stage", None) == "bank_http" and getattr(r, "call_session_id", None) == "CS-LOCK-A"
    ]
    bank_b = [
        r for r in perf_recs
        if getattr(r, "stage", None) == "bank_http" and getattr(r, "call_session_id", None) == "CS-LOCK-B"
    ]
    assert len(bank_a) == 1 and getattr(bank_a[0], "turn_id") == "turn-a"
    assert len(bank_b) == 1 and getattr(bank_b[0], "turn_id") == "turn-b"

    # Exception while holding lock must release lock so next request acquires it
    class _ExplodingAudit:
        def write(self, record: Any) -> None:
            if getattr(record, "turn_id", None) == "t-err":
                raise RuntimeError("boom inside lock")

    svc_err = ControlService(http_bank, _ExplodingAudit())  # type: ignore[arg-type]
    svc_err.start_session("CS-ERR", Channel.PHONE)
    svc_err._sessions.get("CS-ERR").customer_id = "CUST-B"
    svc_err._sessions.get("CS-ERR").auth_level = AuthLevel.L2_VERIFIED
    with pytest.raises(RuntimeError, match="boom inside lock"):
        svc_err.handle(
            ControlRequest(
                call_session_id="CS-ERR",
                turn_id="t-err",
                operation=Operation.GET_ACCOUNTS_SUMMARY,
                arguments={},
            )
        )
    # Lock must be released now and subsequent request succeeds
    assert svc_err._lock.acquire(blocking=False) is True
    svc_err._lock.release()
