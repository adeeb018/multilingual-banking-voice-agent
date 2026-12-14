"""The control layer. Section B requests; this decides.

Every request runs the checks on slide 12, in order, and is refused unless all
of them pass. Nothing a caller says or a model writes can change these rules.
"""

import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from contracts import (
    AuthLevel,
    CardChannel,
    Channel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    DtmfEvent,
    DtmfPurpose,
    Operation,
    Requirement,
    meets,
)

from .bank import BankClient, BankUnavailable
from .masking import mask_account, mask_mobile
from .policy import RULES, required_level
from .sessions import CallSession, SessionStore

_TPIN = re.compile(r"[0-9]{4}")
_MOBILE = re.compile(r"[0-9]{10}")
MAX_TRANSACTIONS = 10
DEFAULT_TRANSACTIONS = 5

# Policy passes for these, but nothing behind them is built yet: actions are
# staged on Day 3, knowledge and transfer arrive with Section B's work on Day 4.
NOT_YET_AVAILABLE = frozenset({
    Operation.SEARCH_KNOWLEDGE,
    Operation.GET_RATE,
    Operation.TRANSFER_TO_AGENT,
    Operation.REQUEST_CARD_BLOCK,
    Operation.REQUEST_CARD_CONTROL,
})


class IdentityConflict(ValueError):
    """The call is already tied to a different customer."""


class SessionStatus(BaseModel):
    call_session_id: str
    auth_level: AuthLevel
    identified: bool
    masked_mobile: str | None = None
    verification_locked: bool
    attempts_left: int


class TpinResult(BaseModel):
    call_session_id: str
    auth_id: str | None = None
    verified: bool
    auth_level: AuthLevel
    attempts_left: int
    verification_locked: bool
    reason: str | None = None
    """Why nothing was verified: `incomplete`, `not_identified`, `locked`,
    `wrong_pin` or `bank_unavailable`. Never echoes the digits."""


class _Refusal(Exception):
    def __init__(self, response: ControlResponse) -> None:
        self.response = response


def _refused(code: str, message: str) -> _Refusal:
    return _Refusal(ControlResponse(status=ControlStatus.REFUSED, error_code=code, message=message))


def _money(value) -> str | None:
    return None if value is None else str(value)


class ControlService:
    def __init__(
        self,
        bank: BankClient,
        sessions: SessionStore | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._bank = bank
        self._sessions = sessions or SessionStore()
        self._now = now
        self._lock = threading.Lock()

    # Sessions and verification

    def start_session(self, call_session_id: str, channel: Channel, caller_id: str | None = None) -> SessionStatus:
        with self._lock:
            session = self._sessions.create(CallSession(call_session_id, channel, self._now()))
            if caller_id:
                self._identify(session, caller_id)
            return self._status(session)

    def identify(self, call_session_id: str, mobile_no: str) -> SessionStatus:
        """The spoken-number path to L1, after the caller confirms a masked read-back."""
        with self._lock:
            session = self._sessions.get(call_session_id)
            self._identify(session, mobile_no)
            return self._status(session)

    def end_session(self, call_session_id: str) -> None:
        with self._lock:
            self._sessions.end(call_session_id)

    def status(self, call_session_id: str) -> SessionStatus:
        with self._lock:
            return self._status(self._sessions.get(call_session_id))

    def submit_dtmf(self, event: DtmfEvent) -> TpinResult:
        with self._lock:
            session = self._sessions.get(event.call_session_id)

            def result(verified: bool, reason: str | None, auth_id: str | None = None) -> TpinResult:
                return TpinResult(
                    call_session_id=session.call_session_id,
                    auth_id=auth_id,
                    verified=verified,
                    auth_level=session.auth_level,
                    attempts_left=session.attempts_left,
                    verification_locked=session.locked,
                    reason=reason,
                )

            if event.purpose is not DtmfPurpose.TPIN_ENTRY or not event.complete:
                return result(False, "incomplete")
            if session.locked:
                return result(False, "locked")
            if session.customer_id is None:
                return result(False, "not_identified")

            pin = event.digits.removesuffix("#")
            session.tpin_attempts += 1
            auth_id = f"AU-{session.tpin_attempts}"

            try:
                verified = bool(_TPIN.fullmatch(pin)) and self._bank.verify_tpin(session.customer_id, pin)
            except BankUnavailable:
                session.tpin_attempts -= 1
                return result(False, "bank_unavailable")

            if not verified:
                session.failed_tpin_attempts += 1
                return result(False, "locked" if session.locked else "wrong_pin", auth_id)

            if not meets(session.auth_level, AuthLevel.L2_VERIFIED):
                session.auth_level = AuthLevel.L2_VERIFIED
            session.verified_at = self._now()
            return result(True, None, auth_id)

    def _identify(self, session: CallSession, mobile_no: str) -> None:
        mobile_no = re.sub(r"\D", "", mobile_no)[-10:]
        if not _MOBILE.fullmatch(mobile_no):
            return
        customer_id = self._bank.find_customer_by_mobile(mobile_no)
        if customer_id is None:
            return
        if session.customer_id is not None and session.customer_id != customer_id:
            raise IdentityConflict(session.call_session_id)
        session.customer_id = customer_id
        session.mobile_no = mobile_no
        if not meets(session.auth_level, AuthLevel.L1_IDENTIFIED):
            session.auth_level = AuthLevel.L1_IDENTIFIED

    def _status(self, session: CallSession) -> SessionStatus:
        return SessionStatus(
            call_session_id=session.call_session_id,
            auth_level=session.auth_level,
            identified=session.customer_id is not None,
            masked_mobile=mask_mobile(session.mobile_no) if session.mobile_no else None,
            verification_locked=session.locked,
            attempts_left=session.attempts_left,
        )

    # Operations

    def handle(self, request: ControlRequest) -> ControlResponse:
        with self._lock:
            try:
                session = self._sessions.get(request.call_session_id)
            except LookupError:
                return _refused("unknown_session", "This call could not be found.").response
            try:
                self._check_policy(session, request)
                return self._dispatch(session, request)
            except _Refusal as refusal:
                return refusal.response
            except BankUnavailable:
                return ControlResponse(
                    status=ControlStatus.FAILED,
                    error_code="bank_unavailable",
                    message="I couldn't reach the bank just now.",
                )

    def _check_policy(self, session: CallSession, request: ControlRequest) -> None:
        required = required_level(request.operation, request.arguments)
        if required is None:
            raise _refused("operation_not_allowed", "That isn't something I can do on this call.")

        needs_verification = meets(required, AuthLevel.L2_VERIFIED)
        if needs_verification and session.locked:
            raise _refused("verification_locked", "Verification is locked for this call. I can transfer you.")

        stale = (
            RULES[request.operation].is_action
            and needs_verification
            and not session.is_fresh(self._now())
        )
        if not meets(session.auth_level, required) or stale:
            raise _Refusal(ControlResponse(
                status=ControlStatus.REQUIRES,
                requires=Requirement.AUTH_LEVEL,
                required_auth_level=required,
                error_code="stale_verification" if meets(session.auth_level, required) else None,
            ))

        for kind, name in (("acct", "account_ref"), ("card", "card_ref")):
            if name in request.arguments:
                self._resolve(session, kind, request.arguments[name])

    def _resolve(self, session: CallSession, kind: str, ref: Any) -> str:
        """Bank ID for a session reference, checked against the bank on every use."""
        target = session.refs.get(ref) if isinstance(ref, str) else None
        if target is None or target[0] != kind or session.customer_id is None:
            raise _refused("not_owner", "I can't find that for your profile.")
        bank_id = target[1]
        if kind == "acct":
            owned = {a.account_no for a in self._bank.get_accounts(session.customer_id)}
        else:
            owned = {c.card_id for c in self._bank.get_cards(session.customer_id)}
        if bank_id not in owned:
            raise _refused("not_owner", "I can't find that for your profile.")
        return bank_id

    def _dispatch(self, session: CallSession, request: ControlRequest) -> ControlResponse:
        op, args = request.operation, request.arguments
        if op in NOT_YET_AVAILABLE:
            self._validate_action(session, op, args)
            return ControlResponse(
                status=ControlStatus.FAILED,
                error_code="not_available",
                message="I can't do that on this call yet.",
            )

        customer_id = session.customer_id
        assert customer_id is not None
        if op is Operation.GET_ACCOUNTS_SUMMARY:
            accounts = self._bank.get_accounts(customer_id)
            data = {
                "accounts": [
                    {
                        "account_ref": session.ref_for("acct", a.account_no),
                        "account_type": a.account_type,
                        "masked_account_no": mask_account(a.account_no),
                        "balance": _money(a.balance),
                    }
                    for a in accounts
                ],
                "total_balance": _money(sum((a.balance for a in accounts), start=0)),
            }
        elif op is Operation.GET_CARDS:
            data = {"cards": [self._card(session, c) for c in self._bank.get_cards(customer_id)]}
        elif op is Operation.GET_FDS:
            data = {
                "fds": [
                    {
                        "fd_ref": session.ref_for("fd", f.fd_id),
                        "amount": _money(f.amount),
                        "interest_rate": _money(f.interest_rate),
                        "maturity_date": f.maturity_date.isoformat(),
                    }
                    for f in self._bank.get_fds(customer_id)
                ]
            }
        elif op is Operation.GET_LOANS:
            data = {
                "loans": [
                    {
                        "loan_ref": session.ref_for("loan", loan.loan_id),
                        "outstanding": _money(loan.outstanding),
                        "emi_amount": _money(loan.emi_amount),
                        "emis_paid": loan.emis_paid,
                        "emis_left": loan.emis_left,
                        "next_emi_date": loan.next_emi_date.isoformat(),
                    }
                    for loan in self._bank.get_loans(customer_id)
                ]
            }
        elif op is Operation.GET_TRANSACTIONS:
            data = self._transactions(session, args)
        else:
            raise _refused("operation_not_allowed", "That isn't something I can do on this call.")

        return ControlResponse(status=ControlStatus.SUCCESS, data=data)

    def _card(self, session: CallSession, card) -> dict[str, Any]:
        out: dict[str, Any] = {
            "card_ref": session.ref_for("card", card.card_id),
            "card_type": card.card_type,
            "variant": card.variant,
            "last4": card.last4,
            "status": card.status,
        }
        if card.card_type == "debit":
            out["controls"] = {
                CardChannel.ECOM.value: card.ecom_enabled,
                CardChannel.POS.value: card.pos_enabled,
                CardChannel.ATM.value: card.atm_enabled,
            }
        else:
            out.update(
                credit_limit=_money(card.credit_limit),
                outstanding=_money(card.outstanding),
                available_limit=_money(card.credit_limit - card.outstanding),
                bill_date=card.bill_date.isoformat() if card.bill_date else None,
                due_date=card.due_date.isoformat() if card.due_date else None,
            )
        return out

    def _transactions(self, session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
        customer_id = session.customer_id
        assert customer_id is not None
        count = args.get("count", DEFAULT_TRANSACTIONS)
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= MAX_TRANSACTIONS:
            raise _refused("invalid_arguments", f"I can read between 1 and {MAX_TRANSACTIONS} transactions.")

        if "account_ref" in args:
            account_no = self._resolve(session, "acct", args["account_ref"])
        else:
            accounts = self._bank.get_accounts(customer_id)
            if len(accounts) != 1:
                raise _refused("account_ref_required", "Which account would you like me to check?")
            account_no = accounts[0].account_no
            session.ref_for("acct", account_no)

        return {
            "account_ref": session.ref_for("acct", account_no),
            "masked_account_no": mask_account(account_no),
            "transactions": [
                {
                    "date": t.txn_date.isoformat(),
                    "description": t.description,
                    "type": t.txn_type,
                    "amount": _money(t.amount),
                }
                for t in self._bank.get_transactions(customer_id, account_no, count)
            ],
        }

    def _validate_action(self, session: CallSession, op: Operation, args: dict[str, Any]) -> None:
        if op is Operation.REQUEST_CARD_BLOCK or op is Operation.REQUEST_CARD_CONTROL:
            if "card_ref" not in args:
                raise _refused("card_ref_required", "Which card is this about?")
            card_id = self._resolve(session, "card", args["card_ref"])
            card = next(c for c in self._bank.get_cards(session.customer_id) if c.card_id == card_id)
            if card.status != "active":
                raise _refused("card_not_active", "That card is already blocked.")
            if op is Operation.REQUEST_CARD_CONTROL:
                if card.card_type != "debit":
                    raise _refused("invalid_arguments", "Card controls are only for debit cards.")
                if args.get("channel") not in {c.value for c in CardChannel}:
                    raise _refused("invalid_arguments", "Online, shop or ATM use?")
                if not isinstance(args.get("enabled"), bool):
                    raise _refused("invalid_arguments", "Should I turn it on or off?")
