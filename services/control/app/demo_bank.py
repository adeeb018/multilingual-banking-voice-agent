"""SIMULATED BANK – DEMO DATA. Two customers from the organisers' mock data.

Used only until the simulated bank's HTTP API is available.
"""

from datetime import date
from decimal import Decimal

from .bank import Account, Card, FakeBank, FakeCustomer, FixedDeposit, Loan, Transaction


def demo_bank(tpin: str) -> FakeBank:
    if not (len(tpin) == 4 and tpin.isdigit()):
        raise RuntimeError("Set BANK_DEMO_TPIN to the four-digit demo T-PIN.")

    return FakeBank([
        FakeCustomer(
            customer_id="CIF100001",
            mobile_no="7107420369",
            tpin=tpin,
            accounts=[
                Account("10020030001", "Digital", Decimal("946213")),
                Account("10020030002", "Digital", Decimal("439895")),
            ],
            cards=[
                Card("1", "debit", "3257", "RuPay Platinum", "active",
                     ecom_enabled=False, pos_enabled=True, atm_enabled=False),
                Card("80", "credit", "0106", "Zenith+", "active",
                     credit_limit=Decimal("200000"), outstanding=Decimal("110785"),
                     bill_date=date(2026, 5, 23), due_date=date(2026, 12, 15)),
            ],
            fds=[FixedDeposit("1", Decimal("2337433"), Decimal("6.62"), date(2028, 5, 14))],
            loans=[Loan("1", Decimal("246493"), Decimal("9164"), 15, 37, date(2027, 9, 9))],
            transactions={
                "10020030001": [
                    Transaction(date(2026, 10, 10), "IMPS Transfer", "debit", Decimal("7942")),
                    Transaction(date(2026, 9, 3), "EMI Debit", "debit", Decimal("14358")),
                    Transaction(date(2026, 7, 13), "UPI Transfer", "debit", Decimal("2219")),
                    Transaction(date(2026, 6, 20), "Bill Payment", "debit", Decimal("3622")),
                    Transaction(date(2026, 5, 11), "IMPS Transfer", "debit", Decimal("8057")),
                ],
            },
        ),
        FakeCustomer(
            customer_id="CIF100007",
            mobile_no="8558990517",
            tpin=tpin,
            accounts=[
                Account("10020030008", "Value", Decimal("1014335")),
                Account("10020030009", "Royale", Decimal("1020288")),
                Account("10020030010", "BSBDA", Decimal("340331")),
            ],
            cards=[
                Card("7", "debit", "7787", "Visa Gold", "active",
                     ecom_enabled=True, pos_enabled=False, atm_enabled=False),
            ],
            fds=[FixedDeposit("6", Decimal("2088391"), Decimal("7.64"), date(2028, 12, 26))],
        ),
    ])
