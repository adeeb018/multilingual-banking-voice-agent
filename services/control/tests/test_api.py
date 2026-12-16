from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.audit import MemoryAuditSink
from app.demo_bank import demo_bank
from app.main import create_app

from conftest import ANJALI, PIN


@pytest.fixture
def audit():
    return MemoryAuditSink()


@pytest.fixture
def client(audit):
    return TestClient(create_app(demo_bank(PIN), audit))


def dtmf(digits, call="CS-1"):
    return {
        "event": "dtmf",
        "schema_version": 1,
        "message_id": str(uuid4()),
        "call_session_id": call,
        "turn_id": "t1",
        "occurred_at": datetime.now(UTC).isoformat(),
        "purpose": "tpin_entry",
        "digits": digits,
        "complete": True,
    }


def test_keypad_to_balance_over_http(client):
    started = client.post("/sessions", json={"call_session_id": "CS-1", "channel": "phone", "caller_id": ANJALI})
    assert started.json()["auth_level"] == "L1"

    request = {"call_session_id": "CS-1", "operation": "get_accounts_summary"}
    assert client.post("/control", json=request).json()["status"] == "requires"

    result = client.post("/dtmf", json=dtmf(PIN + "#")).json()
    assert result["verified"] and result["auth_level"] == "L2"

    summary = client.post("/control", json=request).json()
    assert summary["status"] == "success" and summary["simulated"] is True


def test_rejected_keypad_input_is_not_echoed(client):
    client.post("/sessions", json={"call_session_id": "CS-1", "channel": "phone", "caller_id": ANJALI})
    response = client.post("/dtmf", json=dtmf("48A1"))
    assert response.status_code == 422
    assert "48A1" not in response.text
    assert response.json() == {"error_code": "invalid_request", "fields": ["digits"]}


def test_section_b_cannot_assert_verification(client):
    client.post("/sessions", json={"call_session_id": "CS-1", "channel": "phone", "caller_id": ANJALI})
    request = {"call_session_id": "CS-1", "operation": "get_cards", "auth_level": "L2", "verified": True}
    assert client.post("/control", json=request).status_code == 422


def test_session_errors(client):
    assert client.get("/sessions/CS-404").status_code == 404
    body = {"call_session_id": "CS-1", "channel": "phone"}
    assert client.post("/sessions", json=body).status_code == 200
    assert client.post("/sessions", json=body).status_code == 409


def test_operation_outside_the_allow_list_is_rejected(client):
    client.post("/sessions", json={"call_session_id": "CS-1", "channel": "phone"})
    response = client.post("/control", json={"call_session_id": "CS-1", "operation": "request_card_unblock"})
    assert response.status_code == 422


def test_service_refuses_to_start_without_a_demo_pin(monkeypatch):
    monkeypatch.delenv("BANK_API_URL", raising=False)
    monkeypatch.delenv("BANK_DEMO_TPIN", raising=False)
    with pytest.raises(RuntimeError):
        create_app()


def test_service_refuses_to_start_without_the_bank_token(monkeypatch):
    monkeypatch.setenv("BANK_API_URL", "http://127.0.0.1:8002")
    monkeypatch.delenv("BANK_CONTROL_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="BANK_CONTROL_TOKEN"):
        create_app()


def test_service_refuses_to_start_without_an_audit_log(monkeypatch):
    monkeypatch.setenv("BANK_DEMO_TPIN", PIN)
    monkeypatch.delenv("AUDIT_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError):
        create_app()


def test_other_layers_write_their_own_records(client, audit):
    record = {
        "layer": "conversation",
        "call_session_id": "CS-1",
        "turn_id": "4",
        "occurred_at": datetime.now(UTC).isoformat(),
        "channel": "phone",
        "auth_level": "L0",
        "masked_transcript": "my number is 7107420369",
        "language": "en",
    }
    assert client.post("/audit", json=record).status_code == 201
    assert audit.records[-1].masked_transcript == "my number is XXXXXX0369"

    assert client.post("/audit", json={**record, "layer": "control"}).status_code == 403
    assert client.post("/audit", json={**record, "layer": "model"}).status_code == 422
