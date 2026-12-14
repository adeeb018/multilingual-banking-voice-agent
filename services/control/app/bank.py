"""What the control layer needs from the simulated bank's API.

Only the control layer talks to the bank. `FakeBank` stands in until the
bank's HTTP API exists; an HTTP client implementing `BankClient` replaces it.
"""

import hmac
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Protocol


class BankUnavailable(Exception):
    """The bank did not answer, or answered with an error."""


@dataclass(frozen=True)
class Account:
    account_no: str
    account_type: str
    balance: Decimal


@dataclass(frozen=True)
class Card:
    card_id: str
    card_type: str
    last4: str
    variant: str | None
    status: str
    ecom_enabled: bool | None = None
    pos_enabled: bool | None = None
    atm_enabled: bool | None = None
    credit_limit: Decimal | None = None
    outstanding: Decimal | None = None
    bill_date: date | None = None
    due_date: date | None = None


@dataclass(frozen=True)
class FixedDeposit:
    fd_id: str
    amount: Decimal
    interest_rate: Decimal
    maturity_date: date


@dataclass(frozen=True)
class Loan:
    loan_id: str
    outstanding: Decimal
    emi_amount: Decimal
    emis_paid: int
    emis_left: int
    next_emi_date: date


@dataclass(frozen=True)
class Transaction:
    txn_date: date
    description: str
    txn_type: str
    amount: Decimal


class BankClient(Protocol):
    def find_customer_by_mobile(self, mobile_no: str) -> str | None: ...
    def verify_tpin(self, customer_id: str, pin: str) -> bool: ...
    def get_accounts(self, customer_id: str) -> list[Account]: ...
    def get_cards(self, customer_id: str) -> list[Card]: ...
    def get_fds(self, customer_id: str) -> list[FixedDeposit]: ...
    def get_loans(self, customer_id: str) -> list[Loan]: ...
    def get_transactions(self, customer_id: str, account_no: str, count: int) -> list[Transaction]: ...


@dataclass
class FakeCustomer:
    customer_id: str
    mobile_no: str
    tpin: str
    accounts: list[Account] = field(default_factory=list)
    cards: list[Card] = field(default_factory=list)
    fds: list[FixedDeposit] = field(default_factory=list)
    loans: list[Loan] = field(default_factory=list)
    transactions: dict[str, list[Transaction]] = field(default_factory=dict)
    """Account number to transactions, newest first."""


class FakeBank:
    """In-memory `BankClient` for tests and for running before the bank API exists."""

    def __init__(self, customers: list[FakeCustomer]) -> None:
        self._customers = {c.customer_id: c for c in customers}
        self.available = True
        self.tpin_checks = 0

    def _customer(self, customer_id: str) -> FakeCustomer:
        if not self.available:
            raise BankUnavailable("simulated outage")
        return self._customers[customer_id]

    def find_customer_by_mobile(self, mobile_no: str) -> str | None:
        if not self.available:
            raise BankUnavailable("simulated outage")
        return next((c.customer_id for c in self._customers.values() if c.mobile_no == mobile_no), None)

    def verify_tpin(self, customer_id: str, pin: str) -> bool:
        self.tpin_checks += 1
        return hmac.compare_digest(self._customer(customer_id).tpin, pin)

    def get_accounts(self, customer_id: str) -> list[Account]:
        return list(self._customer(customer_id).accounts)

    def get_cards(self, customer_id: str) -> list[Card]:
        return list(self._customer(customer_id).cards)

    def get_fds(self, customer_id: str) -> list[FixedDeposit]:
        return list(self._customer(customer_id).fds)

    def get_loans(self, customer_id: str) -> list[Loan]:
        return list(self._customer(customer_id).loans)

    def get_transactions(self, customer_id: str, account_no: str, count: int) -> list[Transaction]:
        return list(self._customer(customer_id).transactions.get(account_no, []))[:count]
