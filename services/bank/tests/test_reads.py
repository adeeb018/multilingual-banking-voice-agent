import os
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.main import app
from db.seed import load
from db.tpin import hash_tpin
from test_seed import parsed

CUSTOMER = "CIF100001"
OTHER_CUSTOMER = "CIF100002"
ACCOUNT = "10020030001"
DEMO_PIN = "4821"


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


def test_missing_database_configuration_is_labelled(client, monkeypatch):
    monkeypatch.delenv("BANK_DATABASE_URL", raising=False)

    response = client.get(f"/customers/{CUSTOMER}/cards")

    assert response.status_code == 503
    assert response.headers["X-Simulated-Bank"] == "true"


@pytest.fixture
def seeded_database(monkeypatch):
    database_url = os.environ.get("BANK_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("set BANK_TEST_DATABASE_URL to a throwaway database")
    import psycopg

    data = parsed()
    customer_id, name, mobile_no, _ = data.customers[0]
    data.customers[0] = (customer_id, name, mobile_no, hash_tpin(DEMO_PIN))
    data.customers.append((OTHER_CUSTOMER, "Synthetic Customer", "7000000002", hash_tpin("0000")))
    data.transactions.extend(
        (ACCOUNT, date(2026, 12, 14), description, "debit", Decimal("1.25"))
        for description in ("first", "second")
    )
    with psycopg.connect(database_url) as conn:
        load(conn, data)
    monkeypatch.setenv("BANK_DATABASE_URL", database_url)


def test_reads_return_seeded_products(client, seeded_database):
    fields_by_route = {
        "accounts": {"account_no", "account_type", "balance"},
        "cards": {"card_id", "card_type", "last4", "status"},
        "fds": {"fd_id", "amount", "interest_rate", "maturity_date"},
        "loans": {"loan_id", "outstanding", "emi_amount", "next_emi_date"},
    }
    for route, fields in fields_by_route.items():
        response = client.get(f"/customers/{CUSTOMER}/{route}")
        assert response.status_code == 200
        assert response.headers["X-Simulated-Bank"] == "true"
        assert response.json()
        assert fields <= response.json()[0].keys()
        assert "tpin_hash" not in response.json()[0]

    balance = client.get(f"/customers/{CUSTOMER}/accounts").json()[0]["balance"]
    assert balance == "946213.00"
    assert client.get(f"/customers/{OTHER_CUSTOMER}/cards").json() == []
    assert client.get("/customers/CIF999999/cards").status_code == 404


def test_transactions_order_and_ownership(client, seeded_database):
    route = f"/customers/{CUSTOMER}/accounts/{ACCOUNT}/transactions"
    response = client.get(route)
    assert response.status_code == 200
    assert [item["description"] for item in response.json()[:2]] == ["second", "first"]
    assert len(client.get(route, params={"count": 1}).json()) == 1

    denied = client.get(f"/customers/{OTHER_CUSTOMER}/accounts/{ACCOUNT}/transactions")
    assert denied.status_code == 404
    assert denied.headers["X-Simulated-Bank"] == "true"
    assert denied.json() == {"detail": "account_not_found"}

    empty = client.get(f"/customers/{CUSTOMER}/accounts/10020030002/transactions")
    assert empty.status_code == 200
    assert empty.json() == []

    invalid = client.get(route, params={"count": 6})
    assert invalid.status_code == 422
    assert invalid.headers["X-Simulated-Bank"] == "true"
