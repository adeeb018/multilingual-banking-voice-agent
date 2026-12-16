"""Customer verification and idempotent card operations for Control."""

import hmac
import os
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import sql
from pydantic import BaseModel, ConfigDict, SecretStr, StrictBool

from db.tpin import verify_tpin
from .database import BankConnection, bank_connection

_bearer = HTTPBearer(auto_error=False)


def require_control(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    token = os.environ.get("BANK_CONTROL_TOKEN")
    if not token:
        raise HTTPException(status_code=503, detail="control_access_unconfigured")
    if credentials is None or not hmac.compare_digest(credentials.credentials.encode(), token.encode()):
        raise HTTPException(
            status_code=401, detail="control_access_required", headers={"WWW-Authenticate": "Bearer"},
        )


router = APIRouter(dependencies=[Depends(require_control)])

CardId = Annotated[int, Path(ge=1, le=2**63 - 1)]
MutationKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200)]
Channel = Literal["ECOM", "POS", "ATM"]
_CONTROL_COLUMNS = {"ECOM": "ecom_enabled", "POS": "pos_enabled", "ATM": "atm_enabled"}


class CustomerMatch(BaseModel):
    customer_id: str


class PinRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tpin: SecretStr


class PinVerification(BaseModel):
    verified: bool


class CardControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    channel: Channel
    enabled: StrictBool


class ActionResult(BaseModel):
    reference_id: str


@router.get("/customers", response_model=CustomerMatch)
def find_customer(mobile_no: Annotated[str, Query(pattern=r"^[0-9]{10}$")], conn: BankConnection):
    row = conn.execute("SELECT customer_id FROM customers WHERE mobile_no = %s", (mobile_no,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="customer_not_found")
    return row


@router.post("/customers/{customer_id}/tpin/verify", response_model=PinVerification)
def check_tpin(customer_id: str, body: PinRequest, conn: BankConnection) -> PinVerification:
    row = conn.execute("SELECT tpin_hash FROM customers WHERE customer_id = %s", (customer_id,)).fetchone()
    return PinVerification(verified=row is not None and verify_tpin(body.tpin.get_secret_value(), row["tpin_hash"]))


@router.post("/customers/{customer_id}/cards/{card_id}/block", response_model=ActionResult)
def block_card(customer_id: str, card_id: CardId, idempotency_key: MutationKey) -> ActionResult:
    return apply_card_action(customer_id, card_id, idempotency_key, control=None)


@router.post("/customers/{customer_id}/cards/{card_id}/controls", response_model=ActionResult)
def set_card_control(
    customer_id: str,
    card_id: CardId,
    body: CardControlRequest,
    idempotency_key: MutationKey,
) -> ActionResult:
    return apply_card_action(customer_id, card_id, idempotency_key, control=body)


@router.get("/actions/{idempotency_key:path}", response_model=ActionResult)
def get_action_result(
    idempotency_key: Annotated[str, Path(min_length=1, max_length=200)], conn: BankConnection,
):
    row = conn.execute(
        "SELECT reference_id FROM bank_actions WHERE idempotency_key = %s", (idempotency_key,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="action_not_found")
    return row


def apply_card_action(
    customer_id: str, card_id: int, idempotency_key: str, *, control: CardControlRequest | None,
) -> ActionResult:
    operation = "block" if control is None else "set_control"
    channel = None if control is None else control.channel
    enabled = None if control is None else control.enabled
    prefix = "BLK" if control is None else "CTL"
    reference_id = f"{prefix}-{uuid4().hex}"
    payload = (customer_id, card_id, operation, channel, enabled)

    # Commit the action record and card update together before replying.
    with bank_connection(writable=True) as conn:
        card = conn.execute(
            "SELECT card_type, status FROM cards "
            "WHERE customer_id = %s AND card_id = %s FOR UPDATE",
            (customer_id, card_id),
        ).fetchone()
        if card is None:
            raise HTTPException(status_code=404, detail="card_not_found")

        inserted = conn.execute(
            """
            INSERT INTO bank_actions
                (idempotency_key, customer_id, card_id, operation, channel, enabled, reference_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING reference_id
            """,
            (idempotency_key, *payload, reference_id),
        ).fetchone()
        if inserted is None:
            previous = conn.execute(
                "SELECT customer_id, card_id, operation, channel, enabled, reference_id "
                "FROM bank_actions WHERE idempotency_key = %s",
                (idempotency_key,),
            ).fetchone()
            if previous is None:
                raise RuntimeError("Conflicting bank action disappeared during the transaction.")
            previous_payload = tuple(
                previous[field] for field in ("customer_id", "card_id", "operation", "channel", "enabled")
            )
            if previous_payload != payload:
                raise HTTPException(status_code=409, detail="idempotency_key_conflict")
            return ActionResult(reference_id=previous["reference_id"])

        if card["status"] != "active":
            raise HTTPException(status_code=409, detail="card_not_active")
        if control is None:
            conn.execute(
                "UPDATE cards SET status = 'blocked' WHERE card_id = %s", (card_id,),
            )
        else:
            if card["card_type"] != "debit":
                raise HTTPException(status_code=409, detail="debit_card_controls_only")
            conn.execute(
                sql.SQL("UPDATE cards SET {} = %s WHERE card_id = %s").format(
                    sql.Identifier(_CONTROL_COLUMNS[control.channel]),
                ),
                (control.enabled, card_id),
            )
    return ActionResult(reference_id=reference_id)
