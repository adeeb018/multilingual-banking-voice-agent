"""Load the organisers' mock data into the simulated bank database.

    python -m db.seed --xlsx "path/to/Inbound_Voice_Agent_Dummy_Data.xlsx"

Re-running replaces all bank data and action results. The audit log is left untouched.
"""

import argparse
import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .tpin import hash_tpin

SCHEMA = Path(__file__).with_name("schema.sql")
BANK_TABLES = ("bank_actions", "transactions", "cards", "loans", "fixed_deposits", "accounts", "customers", "account_types")

CUSTOMER_SHEET = "Customer_Master"
MAPPING_SHEET = "Acct Debit card Mapping"
TRANSACTION_SHEET = "Last_5_Transactions"


class SeedError(ValueError):
    pass


@dataclass
class BankData:
    account_types: list[tuple] = field(default_factory=list)
    customers: list[tuple] = field(default_factory=list)
    accounts: list[tuple] = field(default_factory=list)
    fixed_deposits: list[tuple] = field(default_factory=list)
    loans: list[tuple] = field(default_factory=list)
    debit_cards: list[tuple] = field(default_factory=list)
    credit_cards: list[tuple] = field(default_factory=list)
    transactions: list[tuple] = field(default_factory=list)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _money(value: Any) -> Decimal | None:
    if value is None or _text(value) is None:
        return None
    return Decimal(str(value).replace(",", "").strip())


def _date(value: Any) -> date | None:
    if value is None or _text(value) is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value).strip(), "%d-%b-%Y").date()


def _rate(value: Any) -> Decimal | None:
    text = _text(value)
    if text is None:
        return None
    if text.endswith("%"):
        return Decimal(text[:-1].strip())
    rate = Decimal(text)
    return rate * 100 if rate < 1 else rate


def _last4(value: Any) -> str | None:
    text = _text(value)
    return text.zfill(4) if text is not None else None


def _switch(value: Any) -> bool:
    text = (_text(value) or "").lower()
    if text not in ("enabled", "disabled"):
        raise SeedError(f"expected Enabled or Disabled, got {value!r}")
    return text == "enabled"


def _rows(sheet) -> list[dict[str, Any]]:
    rows = sheet.iter_rows(values_only=True)
    header = [_text(h) for h in next(rows)]
    return [dict(zip(header, row)) for row in rows if any(v is not None for v in row)]


def parse_customer(row: dict[str, Any], tpin_hash: str, data: BankData) -> None:
    cif = _text(row["CIF ID"])
    data.customers.append((cif, _text(row["Customer Name"]), _text(row["Mobile No"]), tpin_hash))

    for slot in (1, 2, 3):
        account_no = _text(row[f"Savings Acct {slot}"])
        if account_no is None:
            continue
        data.accounts.append(
            (account_no, cif, slot, _text(row[f"Savings Acct {slot} Type"]), _money(row[f"Balance {slot}"]))
        )

    if _money(row["FD Balance"]) is not None:
        data.fixed_deposits.append(
            (cif, _money(row["FD Balance"]), _rate(row["FD Interest Rate"]), _date(row["FD Maturity Date"]))
        )

    if _money(row["Loan Balance"]) is not None:
        data.loans.append(
            (
                cif,
                _money(row["Loan Balance"]),
                _money(row["EMI Amount"]),
                int(row["EMIs Paid"]),
                int(row["EMIs Left"]),
                _date(row["Emi Due Date"]),
            )
        )

    # The sheet gives one debit card per customer without saying which account
    # it belongs to. It is linked to the primary account, and its variant comes
    # from that account's type via the mapping sheet.
    debit_last4 = _last4(row["Debit Card Last4"])
    if debit_last4 is not None:
        data.debit_cards.append(
            (
                cif,
                debit_last4,
                _text(row["Savings Acct 1"]),
                _text(row["Savings Acct 1 Type"]),
                _switch(row["ECOM"]),
                _switch(row["POS"]),
                _switch(row["ATM"]),
            )
        )

    credit_last4 = _last4(row["Credit Card Last4"])
    if credit_last4 is not None:
        data.credit_cards.append(
            (
                cif,
                credit_last4,
                _text(row["Credit Card Type"]),
                _money(row["CC Limit"]),
                _money(row["CC Outstanding"]),
                _date(row["CC Bill Date"]),
                _date(row["CC Due Date"]),
            )
        )


def parse_transaction(row: dict[str, Any]) -> tuple:
    txn_type = (_text(row["Txn Type"]) or "").lower()
    if txn_type not in ("credit", "debit"):
        raise SeedError(f"expected Credit or Debit, got {row['Txn Type']!r}")
    return (
        _text(row["Account No"]),
        _date(row["Txn Date"]),
        _text(row["Txn Description"]),
        txn_type,
        _money(row["Amount"]),
    )


def read_workbook(path: Path, demo_tpin: str) -> BankData:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    data = BankData()

    for row in _rows(workbook[MAPPING_SHEET]):
        data.account_types.append((_text(row["Account Type"]), _text(row["Debit Card"])))

    for number, row in enumerate(_rows(workbook[CUSTOMER_SHEET]), start=2):
        try:
            parse_customer(row, hash_tpin(demo_tpin), data)
        except (SeedError, ValueError, ArithmeticError, TypeError) as exc:
            raise SeedError(f"{CUSTOMER_SHEET} row {number}: {exc}") from exc

    for number, row in enumerate(_rows(workbook[TRANSACTION_SHEET]), start=2):
        try:
            data.transactions.append(parse_transaction(row))
        except (SeedError, ValueError, ArithmeticError, TypeError) as exc:
            raise SeedError(f"{TRANSACTION_SHEET} row {number}: {exc}") from exc

    return data


def load(conn, data: BankData) -> dict[str, int]:
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
        cur.execute(f"TRUNCATE {', '.join(BANK_TABLES)} RESTART IDENTITY")

        cur.executemany("INSERT INTO account_types VALUES (%s, %s)", data.account_types)
        cur.executemany(
            "INSERT INTO customers (customer_id, full_name, mobile_no, tpin_hash) VALUES (%s, %s, %s, %s)",
            data.customers,
        )
        cur.executemany(
            "INSERT INTO accounts (account_no, customer_id, slot, account_type, balance)"
            " VALUES (%s, %s, %s, %s, %s)",
            data.accounts,
        )
        cur.executemany(
            "INSERT INTO fixed_deposits (customer_id, amount, interest_rate, maturity_date)"
            " VALUES (%s, %s, %s, %s)",
            data.fixed_deposits,
        )
        cur.executemany(
            "INSERT INTO loans (customer_id, outstanding, emi_amount, emis_paid, emis_left, next_emi_date)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            data.loans,
        )
        cur.executemany(
            "INSERT INTO cards (customer_id, card_type, last4, linked_account_no, variant,"
            " ecom_enabled, pos_enabled, atm_enabled)"
            " SELECT %s, 'debit', %s, %s, debit_card_name, %s, %s, %s"
            " FROM account_types WHERE account_type = %s",
            [(c, l4, acct, e, p, a, kind) for c, l4, acct, kind, e, p, a in data.debit_cards],
        )
        cur.executemany(
            "INSERT INTO cards (customer_id, card_type, last4, variant, credit_limit, outstanding, bill_date, due_date)"
            " VALUES (%s, 'credit', %s, %s, %s, %s, %s, %s)",
            data.credit_cards,
        )
        cur.executemany(
            "INSERT INTO transactions (account_no, txn_date, description, txn_type, amount)"
            " VALUES (%s, %s, %s, %s, %s)",
            data.transactions,
        )

        counts = {}
        for table in reversed(BANK_TABLES):
            cur.execute(f"SELECT count(*) FROM {table}")
            counts[table] = cur.fetchone()[0]

        if counts["cards"] != len(data.debit_cards) + len(data.credit_cards):
            raise SeedError("a debit card's account type is missing from the mapping sheet")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xlsx", default=os.environ.get("BANK_SEED_XLSX"), help="defaults to $BANK_SEED_XLSX")
    parser.add_argument(
        "--database-url", default=os.environ.get("BANK_DATABASE_URL"), help="defaults to $BANK_DATABASE_URL"
    )
    args = parser.parse_args(argv)

    if not args.xlsx or not args.database_url:
        parser.error("both --xlsx and --database-url (or their environment variables) are required")

    demo_tpin = os.environ.get("BANK_DEMO_TPIN", "")
    if not demo_tpin:
        parser.error("set BANK_DEMO_TPIN to the four-digit demo T-PIN every customer will share")

    import psycopg

    data = read_workbook(Path(args.xlsx), demo_tpin)
    with psycopg.connect(args.database_url) as conn:
        counts = load(conn, data)

    for table, count in counts.items():
        print(f"{table:16} {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
