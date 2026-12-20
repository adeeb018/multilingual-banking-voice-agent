"""`BankClient` over the simulated bank's HTTP API (`services/bank`).

Reads are safe to fail: any error, timeout or unexpected answer is
`BankUnavailable`. For the two actions, a timeout or a server error other than
503 means the change may have happened, so it is `BankTimeout` and the control
layer reconciles with `get_action_result` instead of retrying.
"""

import functools
import time
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from typing import Any, TypeVar
from urllib.parse import quote

import httpx

from .bank import Account, BankTimeout, BankUnavailable, Card, FixedDeposit, Loan, Transaction
from .timing import log_stage_timing


def _safe_bank_operation(method: str, path: str) -> str:
    """Redact customer, account, card, and action identifiers from Bank API paths."""
    parts = path.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "customers":
        parts[1] = "{customer_id}"
        if len(parts) >= 4:
            if parts[2] == "accounts":
                parts[3] = "{account_no}"
            elif parts[2] == "cards":
                parts[3] = "{card_id}"
            elif parts[2] == "fds":
                parts[3] = "{fd_id}"
            elif parts[2] == "loans":
                parts[3] = "{loan_id}"
    elif len(parts) >= 2 and parts[0] == "actions":
        parts[1] = "{action_id}"
    return f"{method} /{'/'.join(parts)}"

SIMULATED_HEADER = "X-Simulated-Bank"
IDEMPOTENCY_HEADER = "Idempotency-Key"
_MALFORMED = (KeyError, TypeError, ValueError, ArithmeticError, AttributeError)

T = TypeVar("T", bound=Callable[..., Any])


def _read(method: T) -> T:
    """A reply that doesn't have the expected shape is an unavailable bank, not a crash."""

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return method(*args, **kwargs)
        except _MALFORMED:
            raise BankUnavailable(f"{method.__name__}: malformed reply") from None

    return wrapper  # type: ignore[return-value]


def _money(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def _date(value: Any) -> date | None:
    return None if value is None else date.fromisoformat(value)


class HttpBank:
    def __init__(
        self,
        base_url: str,
        token: str = "",
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """`token` is the bank's `BANK_CONTROL_TOKEN`, which gates lookup, PIN checks and actions."""
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport, headers=headers,
        )

    def close(self) -> None:
        self._http.close()

    # Transport

    def _send(self, method: str, path: str, *, action: bool = False, **kwargs: Any) -> httpx.Response:
        started = time.perf_counter()
        outcome = "error"
        safe_op = _safe_bank_operation(method, path)
        try:
            try:
                response = self._http.request(method, path, **kwargs)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                outcome = "unavailable"
                raise BankUnavailable(f"{method} {path}: unreachable") from None
            except httpx.TransportError:
                # The request may have reached the bank, so an action's outcome is unknown.
                if action:
                    outcome = "timeout"
                    raise BankTimeout(f"{method} {path}: no answer") from None
                outcome = "unavailable"
                raise BankUnavailable(f"{method} {path}: no answer") from None

            # Only ever talk to the simulated bank.
            if response.headers.get(SIMULATED_HEADER) != "true":
                outcome = "unavailable"
                raise BankUnavailable(f"{method} {path}: not the simulated bank")
            if action and response.status_code >= 500 and response.status_code != 503:
                outcome = "timeout"
                raise BankTimeout(f"{method} {path}: {response.status_code}")
            outcome = "success"
            return response
        finally:
            log_stage_timing(
                stage="bank_http",
                operation=safe_op,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                outcome=outcome,
            )

    def _json(self, response: httpx.Response) -> Any:
        if response.status_code != 200:
            raise BankUnavailable(f"{response.request.method} {response.request.url.path}: {response.status_code}")
        try:
            return response.json()
        except ValueError:
            raise BankUnavailable("bank returned invalid JSON") from None

    @staticmethod
    def _not_found(response: httpx.Response, code: str) -> bool:
        """A 404 that names what is missing. A bare 404 is a missing route, not a missing record."""
        if response.status_code != 404:
            return False
        try:
            return response.json().get("detail") == code
        except (ValueError, AttributeError):
            return False

    def _get(self, path: str, **params: Any) -> Any:
        return self._json(self._send("GET", path, params=params or None))

    @staticmethod
    def _customer_path(customer_id: str) -> str:
        return f"/customers/{quote(customer_id, safe='')}"

    def _reference(self, response: httpx.Response) -> str:
        body = self._json(response)
        reference = body.get("reference_id") if isinstance(body, dict) else None
        if not isinstance(reference, str) or not reference:
            # The bank answered 200 without a reference, so the outcome is unknown.
            raise BankTimeout("bank confirmed an action without a reference")
        return reference

    # Identity

    @_read
    def find_customer_by_mobile(self, mobile_no: str) -> str | None:
        response = self._send("GET", "/customers", params={"mobile_no": mobile_no})
        if self._not_found(response, "customer_not_found"):
            return None
        customer_id = self._json(response)["customer_id"]
        if not isinstance(customer_id, str) or not customer_id:
            raise ValueError("customer_id")
        return customer_id

    @_read
    def verify_tpin(self, customer_id: str, pin: str) -> bool:
        response = self._send("POST", f"{self._customer_path(customer_id)}/tpin/verify", json={"tpin": pin})
        verified = self._json(response)["verified"]
        if not isinstance(verified, bool):
            # Never count a malformed reply as a wrong PIN.
            raise TypeError("verified")
        return verified

    # Reads

    @_read
    def get_accounts(self, customer_id: str) -> list[Account]:
        return [
            Account(account_no=a["account_no"], account_type=a["account_type"], balance=_money(a["balance"]))
            for a in self._get(f"{self._customer_path(customer_id)}/accounts")
        ]

    @_read
    def get_cards(self, customer_id: str) -> list[Card]:
        return [
            Card(
                card_id=c["card_id"],
                card_type=c["card_type"],
                last4=c["last4"],
                variant=c.get("variant"),
                status=c["status"],
                ecom_enabled=c.get("ecom_enabled"),
                pos_enabled=c.get("pos_enabled"),
                atm_enabled=c.get("atm_enabled"),
                credit_limit=_money(c.get("credit_limit")),
                outstanding=_money(c.get("outstanding")),
                bill_date=_date(c.get("bill_date")),
                due_date=_date(c.get("due_date")),
            )
            for c in self._get(f"{self._customer_path(customer_id)}/cards")
        ]

    @_read
    def get_fds(self, customer_id: str) -> list[FixedDeposit]:
        return [
            FixedDeposit(
                fd_id=f["fd_id"],
                amount=_money(f["amount"]),
                interest_rate=_money(f["interest_rate"]),
                maturity_date=_date(f["maturity_date"]),
            )
            for f in self._get(f"{self._customer_path(customer_id)}/fds")
        ]

    @_read
    def get_loans(self, customer_id: str) -> list[Loan]:
        return [
            Loan(
                loan_id=loan["loan_id"],
                outstanding=_money(loan["outstanding"]),
                emi_amount=_money(loan["emi_amount"]),
                emis_paid=int(loan["emis_paid"]),
                emis_left=int(loan["emis_left"]),
                next_emi_date=_date(loan["next_emi_date"]),
            )
            for loan in self._get(f"{self._customer_path(customer_id)}/loans")
        ]

    @_read
    def get_transactions(self, customer_id: str, account_no: str, count: int) -> list[Transaction]:
        path = f"{self._customer_path(customer_id)}/accounts/{quote(account_no, safe='')}/transactions"
        return [
            Transaction(
                txn_date=_date(t["txn_date"]),
                description=t["description"],
                txn_type=t["txn_type"],
                amount=_money(t["amount"]),
            )
            for t in self._get(path, count=count)
        ]

    # Actions, idempotent on the key

    def block_card(self, customer_id: str, card_id: str, action_id: str) -> str:
        path = f"{self._customer_path(customer_id)}/cards/{quote(card_id, safe='')}/block"
        return self._reference(self._send("POST", path, action=True, headers={IDEMPOTENCY_HEADER: action_id}))

    def set_card_control(self, customer_id: str, card_id: str, channel: str, enabled: bool, action_id: str) -> str:
        path = f"{self._customer_path(customer_id)}/cards/{quote(card_id, safe='')}/controls"
        response = self._send(
            "POST", path, action=True,
            headers={IDEMPOTENCY_HEADER: action_id},
            json={"channel": channel, "enabled": enabled},
        )
        return self._reference(response)

    @_read
    def get_action_result(self, action_id: str) -> str | None:
        response = self._send("GET", f"/actions/{quote(action_id, safe='')}")
        if self._not_found(response, "action_not_found"):
            return None
        reference = self._json(response)["reference_id"]
        if not isinstance(reference, str) or not reference:
            raise ValueError("reference_id")
        return reference
