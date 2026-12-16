"""Internal HTTP API for the simulated bank."""

from datetime import date
from decimal import Decimal
from typing import Annotated, TypeAlias

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .database import BankConnection
from .operations import router as operations_router

app = FastAPI(title="Simulated Bank API")
app.include_router(operations_router)
SIMULATED_HEADER = "X-Simulated-Bank"


class Account(BaseModel):
    account_no: str
    account_type: str
    balance: Decimal


class Card(BaseModel):
    card_id: str
    card_type: str
    last4: str
    variant: str | None
    status: str
    ecom_enabled: bool | None
    pos_enabled: bool | None
    atm_enabled: bool | None
    credit_limit: Decimal | None
    outstanding: Decimal | None
    bill_date: date | None
    due_date: date | None


class FixedDeposit(BaseModel):
    fd_id: str
    amount: Decimal
    interest_rate: Decimal
    maturity_date: date


class Loan(BaseModel):
    loan_id: str
    outstanding: Decimal
    emi_amount: Decimal
    emis_paid: int
    emis_left: int
    next_emi_date: date


class Transaction(BaseModel):
    txn_date: date
    description: str
    txn_type: str
    amount: Decimal


@app.middleware("http")
async def label_simulated_response(request: Request, call_next):
    response = await call_next(request)
    response.headers[SIMULATED_HEADER] = "true"
    return response


@app.exception_handler(psycopg.OperationalError)
def database_unavailable(request: Request, error: psycopg.OperationalError):
    if request.method == "POST" and request.url.path.endswith(("/block", "/controls")):
        # A lost database connection during COMMIT may leave an applied action.
        return JSONResponse(status_code=500, content={"detail": "action_outcome_unknown"})
    return JSONResponse(status_code=503, content={"detail": "bank_unavailable"})


@app.exception_handler(Exception)
def internal_error(request: Request, error: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": "bank_operation_failed" if request.method == "POST" else "bank_read_failed"},
        headers={SIMULATED_HEADER: "true"},
    )


@app.exception_handler(RequestValidationError)
async def hide_invalid_pin(request: Request, error: RequestValidationError):
    if request.url.path.rstrip("/").endswith("/tpin/verify"):
        return JSONResponse(status_code=422, content={"detail": "invalid_tpin_request"})
    return await request_validation_exception_handler(request, error)


def require_customer(customer_id: str, conn: BankConnection) -> str:
    if conn.execute("SELECT 1 FROM customers WHERE customer_id = %s", (customer_id,)).fetchone() is None:
        raise HTTPException(status_code=404, detail="customer_not_found")
    return customer_id


Customer: TypeAlias = Annotated[str, Depends(require_customer)]


@app.get("/customers/{customer_id}/accounts", response_model=list[Account])
def read_accounts(customer_id: Customer, conn: BankConnection):
    return conn.execute(
        "SELECT account_no, account_type, balance FROM accounts WHERE customer_id = %s ORDER BY slot",
        (customer_id,),
    ).fetchall()


@app.get("/customers/{customer_id}/cards", response_model=list[Card])
def read_cards(customer_id: Customer, conn: BankConnection):
    return conn.execute(
        """
        SELECT card_id::text, card_type, last4, variant, status,
               ecom_enabled, pos_enabled, atm_enabled, credit_limit, outstanding, bill_date, due_date
        FROM cards WHERE customer_id = %s ORDER BY card_id
        """,
        (customer_id,),
    ).fetchall()


@app.get("/customers/{customer_id}/fds", response_model=list[FixedDeposit])
def read_fds(customer_id: Customer, conn: BankConnection):
    return conn.execute(
        "SELECT fd_id::text, amount, interest_rate, maturity_date "
        "FROM fixed_deposits WHERE customer_id = %s ORDER BY fd_id",
        (customer_id,),
    ).fetchall()


@app.get("/customers/{customer_id}/loans", response_model=list[Loan])
def read_loans(customer_id: Customer, conn: BankConnection):
    return conn.execute(
        "SELECT loan_id::text, outstanding, emi_amount, emis_paid, emis_left, next_emi_date "
        "FROM loans WHERE customer_id = %s ORDER BY loan_id",
        (customer_id,),
    ).fetchall()


@app.get("/customers/{customer_id}/accounts/{account_no}/transactions", response_model=list[Transaction])
def read_transactions(
    customer_id: str,
    account_no: str,
    conn: BankConnection,
    count: Annotated[int, Query(ge=1, le=5)] = 5,
):
    rows = conn.execute(
        """
        SELECT recent.txn_id, recent.txn_date, recent.description, recent.txn_type, recent.amount
        FROM accounts AS account
        LEFT JOIN LATERAL (
            SELECT txn_id, txn_date, description, txn_type, amount
            FROM transactions WHERE account_no = account.account_no
            ORDER BY txn_date DESC, txn_id DESC LIMIT %s
        ) AS recent ON TRUE
        WHERE account.customer_id = %s AND account.account_no = %s
        ORDER BY recent.txn_date DESC, recent.txn_id DESC
        """,
        (count, customer_id, account_no),
    ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="account_not_found")
    return [row for row in rows if row["txn_id"] is not None]
