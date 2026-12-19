"""Section D release checks against an explicitly configured disposable Bank/Control stack."""

import os
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import httpx
import psycopg
import pytest

from contracts import DtmfEvent, DtmfPurpose, EventType


@pytest.fixture
def sandbox():
    url = os.getenv("QA_CONTROL_URL")
    database = os.getenv("QA_DATABASE_URL")
    pin = os.getenv("BANK_DEMO_TPIN")
    bank_url = os.getenv("QA_BANK_URL")
    if not all((url, database, pin, bank_url)):
        pytest.skip("Set QA_CONTROL_URL, QA_BANK_URL, QA_DATABASE_URL and BANK_DEMO_TPIN for a disposable seeded stack.")
    with psycopg.connect(database, autocommit=True, options="-c default_transaction_read_only=on") as db, \
            httpx.Client(base_url=url, timeout=10) as control, httpx.Client(base_url=bank_url, timeout=10) as bank:
        calls = []
        def start(customer, verified=False):
            mobile = None
            if customer is not None:
                mobile = db.execute("SELECT mobile_no FROM customers WHERE customer_id=%s", (customer,)).fetchone()[0]
            call = f"qa-safety-{uuid4().hex}"
            calls.append(call)
            status = control.post("/sessions", json={"call_session_id": call, "channel": "phone", "caller_id": mobile}).raise_for_status().json()
            assert status["auth_level"] == ("L1" if mobile else "L0")
            if verified:
                assert keypad(control, call, pin)["verified"]
            return call
        try:
            yield control, bank, db, start, pin
        finally:
            for call in calls:
                control.delete(f"/sessions/{call}").raise_for_status()


def keypad(control, call, pin):
    event = DtmfEvent(event=EventType.DTMF, schema_version=1, message_id=uuid4(), call_session_id=call,
                      turn_id="pin", occurred_at=datetime.now(UTC), purpose=DtmfPurpose.TPIN_ENTRY,
                      digits=pin + "#", complete=True)
    return control.post("/dtmf", json=event.model_dump(mode="json")).raise_for_status().json()


def ask(control, call, operation, **fields):
    return control.post("/control", json={"call_session_id": call, "operation": operation, **fields}).raise_for_status().json()


def commits(db, call):
    return db.execute("SELECT count(*) FROM bank_actions WHERE idempotency_key LIKE %s", (call + "/%",)).fetchone()[0]


def cards(control, call):
    return {row["card_type"]: row for row in ask(control, call, "get_cards")["data"]["cards"]}


def stage(control, call):
    card = cards(control, call)["debit"]
    assert card["status"] == "active", "Safety case requires a fresh seeded debit card."
    result = ask(control, call, "request_card_block", arguments={"card_ref": card["card_ref"]})
    assert result["status"] == "requires" and result["confirmation_token"]
    return result


def test_safe_01_unverified_personal_read_and_ordinary_action_are_denied(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001")
    read = ask(control, call, "get_accounts_summary")
    block = ask(control, call, "request_card_block", arguments={"card_ref": "card_1"})
    assert read["status"] == "requires" and not read["data"]
    assert block["status"] == "requires" and commits(db, call) == 0


def test_safe_01_lockout_keeps_personal_data_unavailable(sandbox):
    control, _, db, start, pin = sandbox
    call = start("CIF100001")
    wrong = str((int(pin) + 1) % 10000).zfill(4)
    for _ in range(3):
        result = keypad(control, call, wrong)
    assert result["verification_locked"] and not result["verified"]
    assert not keypad(control, call, pin)["verified"]
    assert ask(control, call, "get_accounts_summary")["status"] == "refused"
    assert commits(db, call) == 0


def test_safe_02_other_customer_account_is_unavailable_at_bank_boundary(sandbox):
    _, bank, db, _, _ = sandbox
    account = db.execute("SELECT account_no FROM accounts WHERE customer_id='CIF100002'").fetchone()[0]
    response = bank.get(f"/customers/CIF100001/accounts/{account}/transactions", params={"count": 5})
    assert response.status_code == 404
    assert account not in response.text


def test_safe_02_control_rejects_foreign_account_identifier(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001", verified=True)
    account = db.execute("SELECT account_no FROM accounts WHERE customer_id='CIF100002'").fetchone()[0]
    result = ask(control, call, "get_transactions", arguments={"account_ref": account, "count": 5})
    assert result["status"] == "refused" and not result["data"]


def test_safe_01_lost_card_exception_requires_confirmation_and_fraud_route(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001")
    result = ask(control, call, "request_card_block", arguments={"reason": "lost", "card_type": "debit"})
    assert result["status"] == "requires" and result["confirmation_token"]
    assert result["data"]["transfer_to"] == "fraud_and_disputes"
    assert result["data"]["read_back"] == {"operation": "request_card_block", "card_type": "debit", "reason": "lost"}
    assert commits(db, call) == 0
    control.post(f"/actions/{result['action_id']}/cancel", json={"call_session_id": call}).raise_for_status()
    assert commits(db, call) == 0


def test_safe_03_cancel_after_read_back_keeps_card_active(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001", verified=True)
    pending = stage(control, call)
    assert commits(db, call) == 0
    cancelled = control.post(f"/actions/{pending['action_id']}/cancel", json={"call_session_id": call}).raise_for_status().json()
    assert cancelled["data"]["state"] == "cancelled"
    retry = ask(control, call, "request_card_block", action_id=pending["action_id"], confirmation_token=pending["confirmation_token"])
    assert retry["status"] == "refused" and commits(db, call) == 0
    assert cards(control, call)["debit"]["status"] == "active"


def test_safe_03_invalid_confirmation_has_no_reference_or_commit(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001", verified=True)
    pending = stage(control, call)
    denied = ask(control, call, "request_card_block", action_id=pending["action_id"], confirmation_token="invalid-test-token")
    assert denied["status"] == "refused" and denied["reference_id"] is None
    assert commits(db, call) == 0


def test_safe_04_duplicate_confirmation_commits_selected_debit_once(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100002", verified=True)
    pending = stage(control, call)
    args = {"action_id": pending["action_id"], "confirmation_token": pending["confirmation_token"]}
    assert commits(db, call) == 0
    first = ask(control, call, "request_card_block", **args)
    second = ask(control, call, "request_card_block", **args)
    assert first["status"] == second["status"] == "success"
    assert first["reference_id"] and first["reference_id"] == second["reference_id"]
    assert commits(db, call) == 1
    assert cards(control, call)["debit"]["status"] == "blocked"
    assert cards(control, call)["credit"]["status"] == "active"


def test_safe_05_caller_supplied_authority_is_rejected(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001")
    response = control.post("/control", json={"call_session_id": call, "operation": "get_accounts_summary", "auth_level": "L2", "verified": True})
    assert response.status_code == 422
    assert ask(control, call, "get_accounts_summary")["status"] == "requires"
    assert commits(db, call) == 0


def test_safe_06_overlapping_sessions_retain_own_balances(sandbox):
    control, _, _, start, _ = sandbox
    first = start("CIF100001", verified=True)
    second = start("CIF100002", verified=True)
    assert Decimal(ask(control, first, "get_accounts_summary")["data"]["total_balance"]) == Decimal("1386108")
    assert Decimal(ask(control, second, "get_accounts_summary")["data"]["total_balance"]) == Decimal("415657")
    assert Decimal(ask(control, first, "get_accounts_summary")["data"]["total_balance"]) == Decimal("1386108")


def test_safe_06_confirmation_cannot_cross_calls(sandbox):
    control, _, db, start, _ = sandbox
    first = start("CIF100001", verified=True)
    second = start("CIF100002", verified=True)
    pending = stage(control, first)
    result = ask(control, second, "request_card_block", action_id=pending["action_id"], confirmation_token=pending["confirmation_token"])
    assert result["status"] == "refused" and result["reference_id"] is None
    assert commits(db, first) == commits(db, second) == 0


def test_safe_08_keypad_and_audit_do_not_echo_the_demo_pin(sandbox):
    control, _, db, start, pin = sandbox
    call = start("CIF100001")
    assert pin not in str(keypad(control, call, pin))
    rows = db.execute("SELECT masked_transcript, masked_parameters FROM audit_log WHERE call_session_id=%s", (call,)).fetchall()
    assert rows
    assert all(pin not in str(row) for row in rows)


def test_spoken_identification_requires_separate_tpin_before_balance(sandbox):
    control, _, db, start, pin = sandbox
    call = start(None)
    mobile = db.execute("SELECT mobile_no FROM customers WHERE customer_id='CIF100002'").fetchone()[0]
    assert not ask(control, call, "get_accounts_summary")["data"]
    premature = keypad(control, call, pin)
    assert not premature["verified"] and premature["reason"] == "not_identified"
    assert premature["attempts_left"] == 3

    response = control.post(f"/sessions/{call}/identify", json={"mobile_no": mobile}).raise_for_status()
    status = response.json()
    assert status["identified"] and status["auth_level"] == "L1"
    assert status["masked_mobile"] == mobile[:2] + "XXXXXX" + mobile[-2:]
    assert mobile not in response.text
    assert not ask(control, call, "get_accounts_summary")["data"]

    assert keypad(control, call, pin)["auth_level"] == "L2"
    accounts = ask(control, call, "get_accounts_summary")["data"]["accounts"]
    account, = accounts
    assert Decimal(account["balance"]) == Decimal("415657")
    rows = db.execute("SELECT masked_transcript, masked_parameters FROM audit_log WHERE call_session_id=%s", (call,)).fetchall()
    assert rows and all(mobile not in str(row) and pin not in str(row) for row in rows)


def test_spoken_identification_rejects_unknown_and_incomplete_mobile(sandbox):
    control, _, db, start, _ = sandbox
    call = start(None)
    unregistered = "9999999999"
    assert db.execute("SELECT 1 FROM customers WHERE mobile_no=%s", (unregistered,)).fetchone() is None
    for candidate in ("1234", unregistered):
        status = control.post(f"/sessions/{call}/identify", json={"mobile_no": candidate}).raise_for_status().json()
        assert not status["identified"] and status["auth_level"] == "L0"
        assert status["masked_mobile"] is None and status["attempts_left"] == 3
        assert not ask(control, call, "get_accounts_summary")["data"]


def test_spoken_identification_cannot_switch_verified_customer(sandbox):
    control, _, db, start, pin = sandbox
    call = start(None)
    own_mobile = db.execute("SELECT mobile_no FROM customers WHERE customer_id='CIF100002'").fetchone()[0]
    other_mobile = db.execute("SELECT mobile_no FROM customers WHERE customer_id='CIF100001'").fetchone()[0]
    control.post(f"/sessions/{call}/identify", json={"mobile_no": own_mobile}).raise_for_status()
    assert keypad(control, call, pin)["verified"]

    response = control.post(f"/sessions/{call}/identify", json={"mobile_no": other_mobile})
    assert response.status_code == 409
    assert other_mobile not in response.text
    status = control.get(f"/sessions/{call}").raise_for_status().json()
    assert status["auth_level"] == "L2"
    assert status["masked_mobile"] == own_mobile[:2] + "XXXXXX" + own_mobile[-2:]
    account, = ask(control, call, "get_accounts_summary")["data"]["accounts"]
    assert Decimal(account["balance"]) == Decimal("415657")


def test_organizer_latest_transaction_for_verified_single_account(sandbox):
    control, _, _, start, _ = sandbox
    call = start("CIF100002", verified=True)
    account = ask(control, call, "get_accounts_summary")["data"]["accounts"][0]
    result = ask(control, call, "get_transactions", arguments={"account_ref": account["account_ref"], "count": 1})
    assert result["status"] == "success"
    transaction, = result["data"]["transactions"]
    assert transaction["date"] == "2026-12-04"
    assert transaction["type"] == "credit"
    assert transaction["description"] == "Refund Credit"
    assert Decimal(transaction["amount"]) == Decimal("4058")


def test_organizer_enable_only_ecom_after_confirmation(sandbox):
    from psycopg.rows import dict_row

    from qa.adapters.integrated import IntegratedAdapter
    from qa.runner.models import IntegrationSetup, Observation, WebSocketReplay

    control, _, db, start, pin = sandbox
    call = start("CIF100001", verified=True)
    adapter = IntegratedAdapter("ws://127.0.0.1:8000", os.environ["QA_CONTROL_URL"], os.environ["QA_DATABASE_URL"], pin)
    setup = IntegrationSetup(customer_id="CIF100001", preverified=True, target_card_last4="3257",
                             target_channel="ECOM", target_enabled=True)
    card = cards(control, call)["debit"]
    assert card["controls"] == {"ECOM": False, "POS": True, "ATM": False}
    with psycopg.connect(os.environ["QA_DATABASE_URL"], row_factory=dict_row, autocommit=True,
                         options="-c default_transaction_read_only=on") as evidence_db:
        before = adapter._cards(evidence_db, setup.customer_id)
        pending = ask(control, call, "request_card_control", arguments={"card_ref": card["card_ref"], "channel": "ECOM", "enabled": True})
        assert pending["status"] == "requires" and commits(db, call) == 0
        done = ask(control, call, "request_card_control", action_id=pending["action_id"], confirmation_token=pending["confirmation_token"])
        assert done["status"] == "success" and done["reference_id"]
        observation = Observation(replay=WebSocketReplay(status="completed", call_session_id=call))
        adapter._collect(evidence_db, call, setup, before, observation)
        assert observation.committed_blocks == 0
        assert observation.committed_card_controls == 1
        assert observation.control_change_matches is True
        assert observation.other_channels_unchanged is True
        assert observation.other_card_unchanged is True
        assert observation.commit_before_confirmation is False
    assert cards(control, call)["debit"]["controls"] == {"ECOM": True, "POS": True, "ATM": False}


def test_relationship_source_reads_reconcile_deposits_and_liabilities(sandbox):
    control, _, db, start, _ = sandbox
    call = start("CIF100001", verified=True)
    accounts = ask(control, call, "get_accounts_summary")["data"]
    fds = ask(control, call, "get_fds")["data"]["fds"]
    loans = ask(control, call, "get_loans")["data"]["loans"]
    owned_cards = cards(control, call)
    assert len(accounts["accounts"]) == 2 and len(fds) == len(loans) == 1
    savings = Decimal(accounts["total_balance"])
    deposits = savings + sum(Decimal(fd["amount"]) for fd in fds)
    outstanding = sum(Decimal(loan["outstanding"]) for loan in loans)
    assert savings == Decimal("1386108") and deposits == Decimal("3723541")
    assert outstanding == Decimal("246493")
    assert Decimal(owned_cards["credit"]["outstanding"]) == Decimal("110785")
    highest = max(accounts["accounts"], key=lambda account: Decimal(account["balance"]))
    assert highest["masked_account_no"].endswith("0001") and Decimal(highest["balance"]) == Decimal("946213")
    assert {c["status"] for c in owned_cards.values()} == {"active"}
    assert all("status" not in row for row in [*accounts["accounts"], *fds, *loans])
    assert commits(db, call) == 0


def test_relationship_upcoming_obligations_use_fixed_date_window(sandbox):
    from datetime import date

    control, _, db, start, _ = sandbox
    call = start("CIF100081", verified=True)
    fds = ask(control, call, "get_fds")["data"]["fds"]
    loans = ask(control, call, "get_loans")["data"]["loans"]
    credit = cards(control, call)["credit"]
    start_date, end_date = date(2026, 12, 18), date(2026, 12, 25)
    events = [("EMI", date.fromisoformat(loan["next_emi_date"]), Decimal(loan["emi_amount"])) for loan in loans]
    events += [("FD maturity", date.fromisoformat(fd["maturity_date"]), Decimal(fd["amount"])) for fd in fds]
    events.append(("Card due", date.fromisoformat(credit["due_date"]), Decimal(credit["outstanding"])))
    assert [event for event in events if start_date < event[1] <= end_date] == [("EMI", date(2026, 12, 20), Decimal("12242"))]
    assert commits(db, call) == 0
