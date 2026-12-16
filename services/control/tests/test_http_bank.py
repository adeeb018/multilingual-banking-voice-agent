import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from urllib.parse import unquote

import httpx
import pytest

from app.bank import BankTimeout, BankUnavailable, FakeBank
from app.demo_bank import demo_bank
from app.http_bank import HttpBank
from app.service import ControlService
from contracts import ControlStatus, Operation

from conftest import PIN, ask, keypad, start, verified
from test_actions import cards, confirm

SIMULATED = {"X-Simulated-Bank": "true"}
TOKEN = "bank-control-token"


def _encode(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(type(value))


def reply(status: int, body=None, headers=SIMULATED) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(body, default=_encode), headers=headers)


class BankServer:
    """The bank API contract, served from a FakeBank through httpx's mock transport."""

    def __init__(self, fake: FakeBank) -> None:
        self.fake = fake
        self.requests: list[httpx.Request] = []
        self.override: Callable[[httpx.Request], httpx.Response | None] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.override and (response := self.override(request)) is not None:
            return response
        try:
            return self._route(request)
        except BankUnavailable:
            return reply(503, {"detail": "bank_unavailable"})
        except BankTimeout:
            raise httpx.ReadTimeout("no answer", request=request) from None

    def _route(self, request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.decode().split("?")[0]
        parts = [unquote(p) for p in path.strip("/").split("/")]
        method, fake = request.method, self.fake

        if parts == ["customers"]:
            found = fake.find_customer_by_mobile(request.url.params["mobile_no"])
            return reply(200, {"customer_id": found}) if found else reply(404, {"detail": "customer_not_found"})
        if parts[0] == "actions":
            ref = fake.get_action_result(parts[1])
            return reply(200, {"reference_id": ref}) if ref else reply(404, {"detail": "action_not_found"})

        customer, rest = parts[1], parts[2:]
        if customer not in fake._customers:
            return reply(404, {"detail": "customer_not_found"})
        if rest == ["tpin", "verify"]:
            return reply(200, {"verified": fake.verify_tpin(customer, json.loads(request.content)["tpin"])})
        if method == "GET" and len(rest) == 1:
            read = {"accounts": fake.get_accounts, "cards": fake.get_cards, "fds": fake.get_fds, "loans": fake.get_loans}
            return reply(200, [asdict(x) for x in read[rest[0]](customer)])
        if rest[0] == "accounts" and rest[2:] == ["transactions"]:
            count = int(request.url.params["count"])
            return reply(200, [asdict(t) for t in fake.get_transactions(customer, rest[1], count)])
        if rest[0] == "cards" and method == "POST":
            key = request.headers["Idempotency-Key"]
            if rest[2] == "block":
                return reply(200, {"reference_id": fake.block_card(customer, rest[1], key)})
            body = json.loads(request.content)
            return reply(200, {"reference_id": fake.set_card_control(customer, rest[1], body["channel"], body["enabled"], key)})
        return reply(404, {"detail": "Not Found"})


@pytest.fixture
def fake():
    return demo_bank(PIN)


@pytest.fixture
def server(fake):
    return BankServer(fake)


@pytest.fixture
def http(server):
    return HttpBank("http://bank.test", TOKEN, transport=httpx.MockTransport(server))


@pytest.fixture
def service(http, audit, clock):
    return ControlService(http, audit, now=clock)


def test_reads_match_the_bank_exactly(http, fake):
    for customer in ("CIF100001", "CIF100007"):
        assert http.get_accounts(customer) == fake.get_accounts(customer)
        assert http.get_cards(customer) == fake.get_cards(customer)
        assert http.get_fds(customer) == fake.get_fds(customer)
        assert http.get_loans(customer) == fake.get_loans(customer)
    assert http.get_transactions("CIF100001", "10020030001", 3) == fake.get_transactions("CIF100001", "10020030001", 3)


def test_a_full_card_block_over_http(service, server, fake):
    verified(service)
    staged = ask(service, Operation.REQUEST_CARD_BLOCK, card_ref=cards(service)["debit"]["card_ref"])
    done = confirm(service, staged)

    assert done.status is ControlStatus.SUCCESS and done.reference_id == "BLK-100001"
    block = next(r for r in server.requests if r.url.path.endswith("/block"))
    assert block.headers["Idempotency-Key"] == "CS-1/AC-1"
    assert all(r.headers["Authorization"] == f"Bearer {TOKEN}" for r in server.requests)


def test_a_rejected_token_is_an_unavailable_bank_not_an_unknown_caller(http, server):
    server.override = lambda r: reply(401, {"detail": "control_access_required"})
    with pytest.raises(BankUnavailable):
        http.find_customer_by_mobile("7107420369")
    with pytest.raises(BankUnavailable):
        http.verify_tpin("CIF100001", PIN)
    with pytest.raises(BankUnavailable):
        http.block_card("CIF100001", "1", "CS-1/AC-1")


def test_a_lost_answer_is_reconciled_over_http(service, fake):
    verified(service)
    staged = ask(service, Operation.REQUEST_CARD_BLOCK, card_ref=cards(service)["debit"]["card_ref"])
    fake.next_failure = "timeout_after_commit"

    done = confirm(service, staged)
    assert done.status is ControlStatus.SUCCESS and done.reference_id == "BLK-100001"
    assert fake.action_calls == 1


def test_the_pin_is_never_in_a_url(service, server):
    start(service)
    assert keypad(service, PIN).verified
    assert not any(PIN in str(r.url) for r in server.requests)


def test_a_missing_route_is_not_an_unknown_customer(http, server):
    assert http.find_customer_by_mobile("9999999999") is None

    server.override = lambda r: reply(404, {"detail": "Not Found"}) if r.url.path == "/customers" else None
    with pytest.raises(BankUnavailable):
        http.find_customer_by_mobile("7107420369")


def test_a_malformed_pin_answer_is_never_a_wrong_pin(http, server):
    server.override = lambda r: reply(200, {}) if r.url.path.endswith("/verify") else None
    with pytest.raises(BankUnavailable):
        http.verify_tpin("CIF100001", PIN)


def test_action_keys_are_encoded(http, server):
    assert http.get_action_result("CS-1/AC-1") is None
    assert server.requests[-1].url.raw_path == b"/actions/CS-1%2FAC-1"

    server.override = lambda r: reply(404, {"detail": "Not Found"})
    with pytest.raises(BankUnavailable):
        http.get_action_result("CS-1/AC-1")


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (503, {"detail": "bank_unavailable"}, BankUnavailable),
        (409, {"detail": "card_not_active"}, BankUnavailable),
        (500, {"detail": "bank_write_failed"}, BankTimeout),
        (200, {}, BankTimeout),
    ],
)
def test_action_answers(http, server, status, body, expected):
    server.override = lambda r: reply(status, body) if r.method == "POST" else None
    with pytest.raises(expected):
        http.block_card("CIF100001", "1", "CS-1/AC-1")


@pytest.mark.parametrize(
    ("error", "action", "expected"),
    [
        (httpx.ConnectError, True, BankUnavailable),
        (httpx.ConnectTimeout, True, BankUnavailable),
        (httpx.ReadTimeout, True, BankTimeout),
        (httpx.RemoteProtocolError, True, BankTimeout),
        (httpx.ReadTimeout, False, BankUnavailable),
    ],
)
def test_transport_failures(http, server, error, action, expected):
    def fail(request):
        raise error("down", request=request)

    server.override = fail
    with pytest.raises(expected):
        if action:
            http.block_card("CIF100001", "1", "CS-1/AC-1")
        else:
            http.get_cards("CIF100001")


def test_only_the_simulated_bank_is_trusted(http, server):
    server.override = lambda r: reply(200, [], headers={})
    with pytest.raises(BankUnavailable):
        http.get_cards("CIF100001")


def test_a_malformed_read_is_an_unavailable_bank(http, server):
    bad = [{"account_no": "10020030001", "account_type": "Digital", "balance": "lots"}]
    server.override = lambda r: reply(200, bad) if r.url.path.endswith("/accounts") else None
    with pytest.raises(BankUnavailable):
        http.get_accounts("CIF100001")
