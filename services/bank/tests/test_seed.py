import os
from datetime import date, datetime
from decimal import Decimal

import pytest

from db.seed import BankData, SeedError, load, parse_customer, parse_transaction
from db.tpin import hash_tpin, verify_tpin

TEST_DATABASE_URL = os.environ.get("BANK_TEST_DATABASE_URL")


def customer_row(**overrides):
    row = {
        "Customer Name": "Anjali Sharma",
        "Mobile No": 7107420369,
        "CIF ID": "CIF100001",
        "Savings Acct 1": "10020030001",
        "Savings Acct 1 Type": "Digital",
        "Balance 1": 946213,
        "Savings Acct 2": "10020030002",
        "Savings Acct 2 Type": "Royale",
        "Balance 2": 439895,
        "Savings Acct 3": None,
        "Savings Acct 3 Type": None,
        "Balance 3": None,
        "FD Balance": 2337433,
        "FD Interest Rate": "6.62%",
        "FD Maturity Date": "14-May-2028",
        "Loan Balance": 246493,
        "EMI Amount": 9164,
        "EMIs Paid": 15,
        "EMIs Left": 37,
        "Emi Due Date": datetime(2027, 9, 9),
        "Debit Card Last4": "3257",
        "ECOM": "Disabled",
        "POS": "Enabled",
        "ATM": "Disabled",
        "Credit Card Last4": "0106",
        "Credit Card Type": "Zenith+",
        "CC Outstanding": 110785,
        "CC Limit": 200000,
        "CC Due Date": datetime(2026, 12, 15),
        "CC Bill Date": "23-May-2026",
    }
    row.update(overrides)
    return row


def parsed(**overrides):
    data = BankData(account_types=[("Digital", "RuPay Platinum"), ("Royale", "Royale Debit Card")])
    parse_customer(customer_row(**overrides), "scrypt$hash", data)
    return data


def test_customer_row_splits_into_products():
    data = parsed()

    assert data.customers == [("CIF100001", "Anjali Sharma", "7107420369", "scrypt$hash")]
    assert [a[0] for a in data.accounts] == ["10020030001", "10020030002"]
    assert data.fixed_deposits == [("CIF100001", Decimal("2337433"), Decimal("6.62"), date(2028, 5, 14))]
    assert data.loans == [("CIF100001", Decimal("246493"), Decimal("9164"), 15, 37, date(2027, 9, 9))]
    assert data.debit_cards == [("CIF100001", "3257", "10020030001", "Digital", False, True, False)]
    assert data.credit_cards[0][:3] == ("CIF100001", "0106", "Zenith+")


def test_missing_products_are_skipped():
    data = parsed(**{
        "Savings Acct 2": None, "Savings Acct 2 Type": None, "Balance 2": None,
        "FD Balance": None, "FD Interest Rate": None, "FD Maturity Date": None,
        "Loan Balance": None, "EMI Amount": None, "EMIs Paid": None, "EMIs Left": None, "Emi Due Date": None,
        "Debit Card Last4": None, "ECOM": None, "POS": None, "ATM": None,
        "Credit Card Last4": None,
    })

    assert len(data.accounts) == 1
    assert not (data.fixed_deposits or data.loans or data.debit_cards or data.credit_cards)


def test_last_four_keeps_leading_zeros():
    assert parsed(**{"Credit Card Last4": 106}).credit_cards[0][1] == "0106"


def test_fractional_rate_is_read_as_a_percentage():
    assert parsed(**{"FD Interest Rate": 0.0662}).fixed_deposits[0][2] == Decimal("6.62")


def test_unknown_control_value_is_rejected():
    with pytest.raises(SeedError):
        parsed(ECOM="Maybe")


def test_transaction_type_is_normalised():
    row = {"Account No": "10020030001", "Txn Date": "30-Jan-2026", "Txn Description": "Dividend Credit",
           "Txn Type": "Credit", "Amount": 15672}
    assert parse_transaction(row) == ("10020030001", date(2026, 1, 30), "Dividend Credit", "credit", Decimal("15672"))
    with pytest.raises(SeedError):
        parse_transaction({**row, "Txn Type": "Reversal"})


def test_tpin_hash_verifies_only_the_right_pin():
    stored = hash_tpin("4821")
    assert "4821" not in stored
    assert verify_tpin("4821", stored)
    assert not verify_tpin("4822", stored)
    assert not verify_tpin("4821", "not-a-hash")
    assert hash_tpin("4821") != stored


def test_tpin_must_be_four_digits():
    with pytest.raises(ValueError):
        hash_tpin("12345")


needs_db = pytest.mark.skipif(not TEST_DATABASE_URL, reason="set BANK_TEST_DATABASE_URL to a throwaway database")


@pytest.fixture
def conn():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(TEST_DATABASE_URL) as connection:
        yield connection


@needs_db
def test_load_is_repeatable(conn):
    data = parsed()
    data.transactions.append(("10020030001", date(2026, 1, 30), "Dividend Credit", "credit", Decimal("15672")))

    first = load(conn, data)
    second = load(conn, data)

    assert first == second
    assert first["customers"] == 1 and first["accounts"] == 2 and first["cards"] == 2
    debit = conn.execute("SELECT variant, linked_account_no FROM cards WHERE card_type = 'debit'").fetchone()
    assert debit == ("RuPay Platinum", "10020030001")


@needs_db
def test_debit_card_with_unmapped_account_type_fails(conn):
    data = parsed()
    data.account_types = [("Royale", "Royale Debit Card"), ("Digital-ish", "x")]
    data.accounts = [(a[0], a[1], a[2], "Royale", a[4]) for a in data.accounts]
    with pytest.raises(SeedError):
        load(conn, data)


@needs_db
def test_card_types_cannot_mix_fields(conn):
    load(conn, parsed())
    psycopg = pytest.importorskip("psycopg")
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        conn.execute("UPDATE cards SET credit_limit = 1 WHERE card_type = 'debit'")


@needs_db
def test_audit_log_is_append_only(conn):
    load(conn, parsed())
    psycopg = pytest.importorskip("psycopg")
    with conn.transaction():
        audit_id = conn.execute(
            "INSERT INTO audit_log (layer, call_session_id, turn_id, occurred_at, channel, auth_level,"
            " masked_transcript, language) VALUES ('conversation', 'CS-1', '1', now(), 'phone', 'L0', 'hello', 'en')"
            " RETURNING audit_id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO audit_log (layer, call_session_id, occurred_at, channel, auth_level)"
            " VALUES ('control', 'CS-1', now(), 'phone', 'L0')"
        )

    for statement in (
        f"UPDATE audit_log SET masked_transcript = 'x' WHERE audit_id = {audit_id}",
        f"DELETE FROM audit_log WHERE audit_id = {audit_id}",
        "TRUNCATE audit_log",
    ):
        with pytest.raises(psycopg.errors.RaiseException), conn.transaction():
            conn.execute(statement)

    for layer, mode in (("control", "live"), ("model", "simulated")):
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                "INSERT INTO audit_log (layer, call_session_id, occurred_at, channel, auth_level, bank_mode)"
                " VALUES (%s, 'CS-1', now(), 'phone', 'L0', %s)",
                (layer, mode),
            )
