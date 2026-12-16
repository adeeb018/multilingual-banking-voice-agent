from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import psycopg

from app import operations

from test_reads import CUSTOMER, DEMO_PIN, OTHER_CUSTOMER, client, seeded_database

CONTROL_TOKEN = "synthetic-control-test-token"
CARD_URL = f"/customers/{CUSTOMER}/cards"


@pytest.fixture
def control_client(client, monkeypatch):
    monkeypatch.setenv("BANK_CONTROL_TOKEN", CONTROL_TOKEN)
    client.headers["Authorization"] = f"Bearer {CONTROL_TOKEN}"
    return client


def card_id(client, card_type):
    return next(card["card_id"] for card in client.get(CARD_URL).json() if card["card_type"] == card_type)


def test_operations_require_control_credentials(client, monkeypatch):
    monkeypatch.delenv("BANK_CONTROL_TOKEN", raising=False)
    assert client.get("/customers", params={"mobile_no": "7107420369"}).status_code == 503
    monkeypatch.setenv("BANK_CONTROL_TOKEN", CONTROL_TOKEN)
    for method, path, kwargs in [
        ("GET", "/customers", {"params": {"mobile_no": "7107420369"}}),
        ("POST", f"/customers/{CUSTOMER}/tpin/verify", {"json": {"tpin": DEMO_PIN}}),
        ("POST", f"{CARD_URL}/1/block", {"headers": {"Idempotency-Key": "call-01/action-01"}}),
        ("POST", f"{CARD_URL}/1/controls", {"json": {"channel": "POS", "enabled": False}}),
        ("GET", "/actions/call-01/action-01", {}),
    ]:
        response = client.request(method, path, **kwargs)
        assert response.status_code == 401
        assert response.headers["X-Simulated-Bank"] == "true"


def test_customer_lookup_and_pin_verification(control_client, seeded_database):
    match = control_client.get("/customers", params={"mobile_no": "7107420369"})
    assert match.status_code == 200
    assert match.json() == {"customer_id": CUSTOMER}
    assert control_client.get("/customers", params={"mobile_no": "7000000099"}).status_code == 404

    path = f"/customers/{CUSTOMER}/tpin/verify"
    assert control_client.post(path, json={"tpin": DEMO_PIN}).json() == {"verified": True}
    assert control_client.post(path, json={"tpin": "1234"}).json() == {"verified": False}
    assert control_client.post(path.replace(CUSTOMER, "CIF999999"), json={"tpin": DEMO_PIN}).json() == {
        "verified": False,
    }
    invalid = control_client.post(path, json={"tpin": {"value": DEMO_PIN}})
    assert invalid.status_code == 422
    assert DEMO_PIN not in invalid.text


def test_database_error_on_mutation_reports_unknown_outcome(control_client, monkeypatch):
    def lose_database_connection(*args, **kwargs):
        raise psycopg.OperationalError("connection lost before receiving commit result")

    monkeypatch.setattr(operations, "bank_connection", lose_database_connection)

    response = control_client.post(f"{CARD_URL}/1/block", headers={"Idempotency-Key": "call-05/action-01"})

    assert response.status_code == 500
    assert response.json() == {"detail": "action_outcome_unknown"}
    assert response.headers["X-Simulated-Bank"] == "true"


def test_block_can_be_replayed_and_reconciled(control_client, seeded_database):
    debit_id = card_id(control_client, "debit")
    url = f"{CARD_URL}/{debit_id}/block"
    key = "call-01/action-01"
    headers = {"Idempotency-Key": key}
    assert control_client.get(f"/actions/{key}").status_code == 404
    first = control_client.post(url, headers=headers)
    assert first.status_code == 200
    assert first.json()["reference_id"].startswith("BLK-")
    assert control_client.post(url, headers=headers).json() == first.json()
    assert control_client.get(f"/actions/{key}").json() == first.json()
    assert control_client.post(url, headers={"Idempotency-Key": "call-01/action-02"}).status_code == 409
    assert control_client.get("/actions/call-01/action-02").status_code == 404
    assert {card["card_type"]: card["status"] for card in control_client.get(CARD_URL).json()} == {
        "debit": "blocked", "credit": "active",
    }


def test_control_replay_does_not_overwrite_later_change(control_client, seeded_database):
    debit_id = card_id(control_client, "debit")
    path = f"{CARD_URL}/{debit_id}/controls"
    disabled = {"channel": "POS", "enabled": False}
    enabled = {"channel": "POS", "enabled": True}
    first_key = {"Idempotency-Key": "call-02/action-01"}
    first = control_client.post(path, json=disabled, headers=first_key)
    assert first.status_code == 200
    assert first.json()["reference_id"].startswith("CTL-")
    assert control_client.post(
        path, json=enabled, headers={"Idempotency-Key": "call-02/action-02"},
    ).status_code == 200
    assert control_client.post(path, json=disabled, headers=first_key).json() == first.json()
    assert control_client.post(path, json=enabled, headers=first_key).json() == {
        "detail": "idempotency_key_conflict",
    }
    debit = next(card for card in control_client.get(CARD_URL).json() if card["card_type"] == "debit")
    assert (debit["ecom_enabled"], debit["pos_enabled"], debit["atm_enabled"]) == (False, True, False)


def test_refused_actions_leave_no_result(control_client, seeded_database):
    debit_id = card_id(control_client, "debit")
    credit_id = card_id(control_client, "credit")
    key = "call-03/action-01"
    headers = {"Idempotency-Key": key}
    assert control_client.post(
        f"{CARD_URL}/{debit_id}/block".replace(CUSTOMER, OTHER_CUSTOMER), headers=headers,
    ).status_code == 404
    assert control_client.post(
        f"{CARD_URL}/{credit_id}/controls", headers=headers, json={"channel": "POS", "enabled": False},
    ).status_code == 409
    assert control_client.get(f"/actions/{key}").status_code == 404
    assert control_client.post(f"{CARD_URL}/{debit_id}/block", headers=headers).status_code == 200


def test_concurrent_retries_share_one_reference(control_client, seeded_database):
    debit_id = card_id(control_client, "debit")
    url = f"{CARD_URL}/{debit_id}/block"
    headers = {"Idempotency-Key": "call-04/action-01"}
    start = Barrier(2, timeout=5)

    def block():
        start.wait()
        return control_client.post(url, headers=headers)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(block)
        second = executor.submit(block)
        responses = [first.result(timeout=10), second.result(timeout=10)]
    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
