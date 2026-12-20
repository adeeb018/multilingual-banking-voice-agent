"""The control layer. Section B requests; this decides.

Every request runs the checks on slide 12, in order, and is refused unless all
of them pass. Nothing a caller says or a model writes can change these rules.
"""

import copy
import hmac
import re
import secrets
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from contracts import (
    AuditLayer,
    AuditRecord,
    AuthLevel,
    AuthMethod,
    BankResult,
    CardChannel,
    Channel,
    ConfirmationStatus,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    DtmfEvent,
    DtmfPurpose,
    HandoffQueue,
    Operation,
    PolicyDecision,
    Requirement,
    meets,
)

from .audit import AuditSink, AuditUnavailable, mask_parameters, scrub
from .bank import BankClient, BankTimeout, BankUnavailable, Card
from .masking import mask_account, mask_mobile
from .policy import (
    CONFIRMATION_TTL,
    LOST_OR_STOLEN,
    MAX_CARD_LOOKUP_MISSES,
    RULES,
    TRANSFER_REASONS,
    required_level,
    transfer_queue,
)
from .knowledge import KnowledgeBase, KnowledgeUnavailable
from .rates import FD_PRODUCTS, MAX_TENURE_DAYS, NoRate, fd_rate, loan_products, loan_rate, savings_rate, tenure_days
from .sessions import Action, ActionState, CallSession, SessionExists, SessionStore
from .timing import correlation_context, log_stage_timing

_TPIN = re.compile(r"[0-9]{4}")
_MOBILE = re.compile(r"[0-9]{10}")
MAX_TRANSACTIONS = 10
DEFAULT_TRANSACTIONS = 5
MAX_QUERY_LENGTH = 500
MAX_PASSAGES = 5
DEFAULT_PASSAGES = 3
KNOWLEDGE = frozenset({Operation.SEARCH_KNOWLEDGE, Operation.GET_RATE})
_INTENT = re.compile(r"[A-Z][A-Z_]{2,40}")
_LANGUAGE = re.compile(r"[a-z][a-z-]{1,15}")
ACTIONS = frozenset({Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL})


class IdentityConflict(ValueError):
    """The call is already tied to a different customer."""


class SessionStatus(BaseModel):
    call_session_id: str
    auth_level: AuthLevel
    identified: bool
    masked_mobile: str | None = None
    verification_locked: bool
    attempts_left: int


class OperatorSnapshot(SessionStatus):
    """Masked customer details for the Section A operator console.

    Financial fields stay empty until the caller is verified. Names, CIF IDs
    and full account numbers are never included.
    """

    accounts: list[dict[str, Any]] | None = None
    total_balance: str | None = None
    cards: list[dict[str, Any]] | None = None
    fds: list[dict[str, Any]] | None = None
    loans: list[dict[str, Any]] | None = None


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


_AUDIT_UNAVAILABLE = ControlResponse(
    status=ControlStatus.FAILED,
    error_code="audit_unavailable",
    message="I can't do that just now. Let me transfer you.",
)


def _money(value) -> str | None:
    return None if value is None else str(value)


class ControlService:
    def __init__(
        self,
        bank: BankClient,
        audit: AuditSink,
        sessions: SessionStore | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        knowledge: KnowledgeBase | None = None,
    ) -> None:
        self._bank = bank
        self._audit = audit
        self._knowledge = knowledge
        self._sessions = sessions or SessionStore()
        self._now = now
        self._lock = threading.Lock()
        self._trail: dict[str, Any] = {}
        """Facts about the request being handled, for its audit record. Guarded by the lock."""

    # Audit. Records are written before the state they describe is kept: if the
    # write fails, the session is restored and the request fails, except where
    # refusing or cancelling is the safe outcome anyway.

    def _record(self, session: CallSession, turn_id: str | None = None, **fields: Any) -> None:
        fields.setdefault("auth_method", session.auth_method)
        self._audit.write(AuditRecord(
            layer=AuditLayer.CONTROL,
            call_session_id=session.call_session_id,
            turn_id=turn_id,
            occurred_at=self._now(),
            channel=session.channel,
            auth_level=session.auth_level,
            **fields,
        ))

    def _try_record(self, session: CallSession, turn_id: str | None = None, **fields: Any) -> None:
        try:
            self._record(session, turn_id, **fields)
        except AuditUnavailable:
            pass

    def write_external(self, record: AuditRecord) -> None:
        """A record from the voice or conversation layer. Only this service writes control records."""
        if record.layer is AuditLayer.CONTROL:
            raise PermissionError("control records are written by the control layer only")
        self._audit.write(scrub(record))

    # Sessions and verification

    def start_session(self, call_session_id: str, channel: Channel, caller_id: str | None = None) -> SessionStatus:
        with self._lock:
            if self._sessions.exists(call_session_id):
                raise SessionExists(call_session_id)
            session = CallSession(call_session_id, channel, self._now())
            if caller_id:
                self._identify(session, caller_id)
            self._record(session, policy_rule="call_started")
            self._sessions.create(session)
            return self._status(session)

    def identify(self, call_session_id: str, mobile_no: str) -> SessionStatus:
        """The spoken-number path to L1, after the caller confirms a masked read-back."""
        with self._lock:
            session = self._sessions.get(call_session_id)
            snapshot = copy.deepcopy(session)
            spoken = {"mobile_no": mask_parameters({"m": re.sub(r"\D", "", mobile_no)})["m"]}
            try:
                matched = self._identify(session, mobile_no)
            except IdentityConflict:
                self._try_record(session, masked_parameters=spoken,
                                 policy_decision=PolicyDecision.DENIED, policy_rule="identity_conflict")
                raise
            try:
                self._record(
                    session,
                    masked_parameters=spoken,
                    policy_decision=PolicyDecision.ALLOWED if matched else PolicyDecision.DENIED,
                    policy_rule="identified" if matched else "not_registered",
                )
            except AuditUnavailable:
                self._sessions.replace(snapshot)
                raise
            return self._status(session)

    def end_session(self, call_session_id: str) -> None:
        with self._lock:
            if self._sessions.exists(call_session_id):
                self._try_record(self._sessions.get(call_session_id), policy_rule="call_ended")
            self._sessions.end(call_session_id)

    def status(self, call_session_id: str) -> SessionStatus:
        with self._lock:
            return self._status(self._sessions.get(call_session_id))

    def snapshot(self, call_session_id: str) -> OperatorSnapshot:
        """Read the verified customer's masked profile for the voice console."""
        with self._lock:
            session = self._sessions.get(call_session_id)
            status = self._status(session)
            revealed = (
                session.customer_id is not None
                and meets(session.auth_level, AuthLevel.L2_VERIFIED)
                and not session.locked
            )
            if not revealed:
                return OperatorSnapshot(**status.model_dump())

            customer_id = session.customer_id
            assert customer_id is not None
            try:
                accounts = self._bank.get_accounts(customer_id)
                cards = self._bank.get_cards(customer_id)
                fds = self._bank.get_fds(customer_id)
                loans = self._bank.get_loans(customer_id)
            except BankUnavailable:
                self._try_record(
                    session,
                    policy_decision=PolicyDecision.DENIED,
                    policy_rule="operator_snapshot",
                    bank_result=BankResult.FAILED,
                )
                raise

            self._record(
                session,
                policy_decision=PolicyDecision.ALLOWED,
                policy_rule="operator_snapshot",
                bank_result=BankResult.SUCCESS,
            )
            return OperatorSnapshot(
                **status.model_dump(),
                accounts=[
                    {
                        "account_type": account.account_type,
                        "masked_account_no": mask_account(account.account_no),
                        "balance": _money(account.balance),
                    }
                    for account in accounts
                ],
                total_balance=_money(sum((account.balance for account in accounts), start=0)),
                cards=[self._display_card(card) for card in cards],
                fds=[
                    {
                        "amount": _money(fd.amount),
                        "interest_rate": _money(fd.interest_rate),
                        "maturity_date": fd.maturity_date.isoformat(),
                    }
                    for fd in fds
                ],
                loans=[
                    {
                        "outstanding": _money(loan.outstanding),
                        "emi_amount": _money(loan.emi_amount),
                        "emis_paid": loan.emis_paid,
                        "emis_left": loan.emis_left,
                        "next_emi_date": loan.next_emi_date.isoformat(),
                    }
                    for loan in loans
                ],
            )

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

            snapshot = copy.deepcopy(session)

            def finish(verified: bool, reason: str | None, auth_id: str | None = None) -> TpinResult:
                escalate = reason == "locked" and auth_id is not None
                try:
                    self._record(
                        session,
                        event.turn_id,
                        auth_method=AuthMethod.KEYPAD_TPIN,
                        auth_id=auth_id,
                        policy_decision=PolicyDecision.ALLOWED if verified else PolicyDecision.DENIED,
                        policy_rule=reason or "verified",
                        escalation_target=HandoffQueue.CARD_AND_ACCOUNT_OPERATIONS if escalate else None,
                    )
                except AuditUnavailable:
                    self._sessions.replace(snapshot)
                    return TpinResult(
                        call_session_id=snapshot.call_session_id,
                        verified=False,
                        auth_level=snapshot.auth_level,
                        attempts_left=snapshot.attempts_left,
                        verification_locked=snapshot.locked,
                        reason="audit_unavailable",
                    )
                return result(verified, reason, auth_id)

            if session.locked:
                return finish(False, "locked")
            if session.customer_id is None:
                return finish(False, "not_identified")

            pin = event.digits.removesuffix("#")
            session.tpin_attempts += 1
            auth_id = f"AU-{session.tpin_attempts}"

            try:
                verified = bool(_TPIN.fullmatch(pin)) and self._bank.verify_tpin(session.customer_id, pin)
            except BankUnavailable:
                session.tpin_attempts -= 1
                return finish(False, "bank_unavailable")

            if not verified:
                session.failed_tpin_attempts += 1
                return finish(False, "locked" if session.locked else "wrong_pin", auth_id)

            if not meets(session.auth_level, AuthLevel.L2_VERIFIED):
                session.auth_level = AuthLevel.L2_VERIFIED
            session.auth_method = AuthMethod.KEYPAD_TPIN
            session.verified_at = self._now()
            return finish(True, None, auth_id)

    def _identify(self, session: CallSession, mobile_no: str) -> bool:
        mobile_no = re.sub(r"\D", "", mobile_no)[-10:]
        if not _MOBILE.fullmatch(mobile_no):
            return False
        customer_id = self._bank.find_customer_by_mobile(mobile_no)
        if customer_id is None:
            return False
        if session.customer_id is not None and session.customer_id != customer_id:
            raise IdentityConflict(session.call_session_id)
        session.customer_id = customer_id
        session.mobile_no = mobile_no
        if not meets(session.auth_level, AuthLevel.L1_IDENTIFIED):
            session.auth_level = AuthLevel.L1_IDENTIFIED
            session.auth_method = AuthMethod.CALLER_ID
        return True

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
        handle_started = time.perf_counter()
        lock_wait_started = time.perf_counter()
        outcome = "error"
        with correlation_context(
            call_session_id=request.call_session_id,
            turn_id=request.turn_id,
        ):
            self._lock.acquire()
            lock_wait_ms = (time.perf_counter() - lock_wait_started) * 1000.0
            lock_hold_started = time.perf_counter()
            try:
                try:
                    session = self._sessions.get(request.call_session_id)
                except LookupError:
                    outcome = "refused"
                    return _refused("unknown_session", "This call could not be found.").response

                snapshot = copy.deepcopy(session)
                self._trail = {"turn_id": request.turn_id, "arguments": request.arguments}
                try:
                    response = self._handle(session, request)
                except AuditUnavailable:
                    self._sessions.replace(snapshot)
                    outcome = "failed"
                    return _AUDIT_UNAVAILABLE

                denied = response.status is ControlStatus.REFUSED or response.requires is Requirement.AUTH_LEVEL
                try:
                    self._record_response(session, request, response, denied)
                except AuditUnavailable:
                    # Refusing and handing over to a person are safe without a record.
                    safe = denied or request.operation is Operation.TRANSFER_TO_AGENT
                    if not safe and not self._trail.get("bank_called"):
                        self._sessions.replace(snapshot)
                        outcome = "failed"
                        return _AUDIT_UNAVAILABLE
                outcome = response.status.value.lower()
                return response
            finally:
                lock_hold_ms = (time.perf_counter() - lock_hold_started) * 1000.0
                self._lock.release()
                total_ms = (time.perf_counter() - handle_started) * 1000.0
                log_stage_timing(
                    stage="control_lock_wait",
                    operation=request.operation.value,
                    call_session_id=request.call_session_id,
                    turn_id=request.turn_id,
                    duration_ms=lock_wait_ms,
                    outcome=outcome,
                )
                log_stage_timing(
                    stage="control_lock_hold",
                    operation=request.operation.value,
                    call_session_id=request.call_session_id,
                    turn_id=request.turn_id,
                    duration_ms=lock_hold_ms,
                    outcome=outcome,
                )
                log_stage_timing(
                    stage="control_service_handle",
                    operation=request.operation.value,
                    call_session_id=request.call_session_id,
                    turn_id=request.turn_id,
                    duration_ms=total_ms,
                    outcome=outcome,
                )

    def _handle(self, session: CallSession, request: ControlRequest) -> ControlResponse:
        try:
            action = self._find_action(session, request)
            if action is not None and action.state is ActionState.EXECUTED:
                return self._action_succeeded(action)
            arguments = action.arguments if action is not None else request.arguments
            self._trail["arguments"] = arguments
            self._check_policy(session, request.operation, arguments)
            if request.operation in ACTIONS:
                return self._act(session, request, action)
            return self._dispatch(session, request)
        except _Refusal as refusal:
            return refusal.response
        except (BankUnavailable, BankTimeout):
            self._trail["bank_result"] = BankResult.FAILED
            return ControlResponse(
                status=ControlStatus.FAILED,
                error_code="bank_unavailable",
                message="I couldn't reach the bank just now.",
            )

    def _record_response(
        self, session: CallSession, request: ControlRequest, response: ControlResponse, denied: bool
    ) -> None:
        if response.requires is Requirement.CONFIRMATION:
            confirmation = ConfirmationStatus.PENDING
        elif "confirmation_status" in self._trail:
            confirmation = self._trail["confirmation_status"]
        elif request.action_id is not None and response.status is not ControlStatus.REFUSED:
            confirmation = ConfirmationStatus.CONFIRMED
        else:
            confirmation = ConfirmationStatus.NOT_REQUIRED

        rule = response.error_code or self._trail.get("policy_rule")
        if rule is None and response.requires is Requirement.AUTH_LEVEL:
            rule = "auth_level_required"

        self._record(
            session,
            self._trail.get("turn_id"),
            operation_requested=request.operation,
            masked_parameters=mask_parameters(self._trail.get("arguments", {})),
            action_id=response.action_id or request.action_id,
            policy_decision=PolicyDecision.DENIED if denied else PolicyDecision.ALLOWED,
            policy_rule=rule,
            confirmation_status=confirmation,
            bank_result=self._trail.get("bank_result"),
            reference_id=response.reference_id,
            retrieval_source=self._trail.get("retrieval_source"),
            retrieved_source_ids=self._trail.get("retrieved_source_ids", []),
            escalation_target=response.data.get("transfer_to"),
            handoff_id=response.data.get("handoff", {}).get("handoff_id"),
        )

    def cancel_action(self, call_session_id: str, action_id: str, turn_id: str | None = None) -> ControlResponse:
        """The caller said no, went silent, or was unclear. Only a staged action can be cancelled.

        Cancelling is safe, so it happens even if its audit record can't be written.
        """
        with self._lock:
            session = self._sessions.get(call_session_id)
            action = session.actions.get(action_id)
            if action is None:
                return _refused("unknown_action", "I don't have that request.").response
            if action.state is not ActionState.STAGED:
                return _refused("action_closed", "That request is no longer waiting for a yes.").response
            action.state = ActionState.CANCELLED
            self._try_record(
                session,
                turn_id,
                operation_requested=action.operation,
                masked_parameters=mask_parameters(action.arguments),
                action_id=action_id,
                policy_decision=PolicyDecision.ALLOWED,
                confirmation_status=ConfirmationStatus.DECLINED,
            )
            return ControlResponse(status=ControlStatus.SUCCESS, action_id=action_id, data={"state": "cancelled"})

    def _check_policy(self, session: CallSession, operation: Operation, arguments: dict[str, Any]) -> None:
        required = required_level(operation, arguments)
        if required is None:
            raise _refused("operation_not_allowed", "That isn't something I can do on this call.")

        needs_verification = meets(required, AuthLevel.L2_VERIFIED)
        if needs_verification and session.locked:
            raise _refused("verification_locked", "Verification is locked for this call. I can transfer you.")

        stale = (
            RULES[operation].is_action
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
            if name in arguments:
                self._resolve(session, kind, arguments[name])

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
        if op in KNOWLEDGE:
            return self._look_up(op, args)
        if op is Operation.TRANSFER_TO_AGENT:
            return self._transfer(session, args)

        if op is Operation.GET_RELATIONSHIP_SUMMARY:
            # The composite operation is gated at L2 and all reads use the same
            # identified session. A failed read propagates rather than implying
            # an empty balance or an incomplete successful relationship summary.
            sections = {}
            for operation in (Operation.GET_ACCOUNTS_SUMMARY, Operation.GET_FDS, Operation.GET_LOANS, Operation.GET_CARDS):
                response = self._dispatch(session, request.model_copy(update={"operation": operation, "arguments": {}}))
                if response.status is not ControlStatus.SUCCESS:
                    return response
                sections.update(response.data)
            return ControlResponse(status=ControlStatus.SUCCESS, data=sections)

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

    def _display_card(self, card: Card) -> dict[str, Any]:
        out: dict[str, Any] = {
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
                available_limit=_money(
                    None if card.credit_limit is None or card.outstanding is None
                    else card.credit_limit - card.outstanding
                ),
                bill_date=card.bill_date.isoformat() if card.bill_date else None,
                due_date=card.due_date.isoformat() if card.due_date else None,
            )
        return out

    def _card(self, session: CallSession, card) -> dict[str, Any]:
        return {"card_ref": session.ref_for("card", card.card_id), **self._display_card(card)}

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

    # Actions: stage, read back, confirm, run once, report only a verified outcome.

    def _find_action(self, session: CallSession, request: ControlRequest) -> Action | None:
        if request.action_id is None:
            if request.confirmation_token is not None:
                raise _refused("invalid_confirmation", "Let me read that back to you first.")
            return None

        action = session.actions.get(request.action_id)
        if action is None or action.operation is not request.operation:
            raise _refused("unknown_action", "I don't have that request. Shall I start again?")

        token = request.confirmation_token or ""
        if not hmac.compare_digest(token.encode(), action.confirmation_token.encode()):
            self._cancel_staged(action)
            raise _refused("invalid_confirmation", "I couldn't match that confirmation, so I've cancelled it.")

        if request.arguments and request.arguments != action.arguments:
            self._cancel_staged(action)
            raise _refused("action_mismatch", "That isn't what was read back, so I've cancelled it.")
        return action

    def _cancel_staged(self, action: Action) -> None:
        if action.state is ActionState.STAGED:
            action.state = ActionState.CANCELLED
            self._trail["confirmation_status"] = ConfirmationStatus.DECLINED

    def _act(self, session: CallSession, request: ControlRequest, action: Action | None) -> ControlResponse:
        if action is None:
            return self._stage(session, request.operation, request.arguments)
        if action.state is ActionState.UNKNOWN:
            return self._reconcile(session, action)
        if action.state is not ActionState.STAGED:
            raise _refused("action_closed", "That request is no longer waiting for a yes. Shall I start again?")
        if self._now() > action.expires_at:
            action.state = ActionState.EXPIRED
            self._record(
                session,
                self._trail.get("turn_id"),
                operation_requested=action.operation,
                masked_parameters=mask_parameters(action.arguments),
                action_id=action.action_id,
                policy_decision=PolicyDecision.ALLOWED,
                confirmation_status=ConfirmationStatus.EXPIRED,
            )
            return self._stage(session, action.operation, action.arguments)

        card = self._validate_action(session, action.operation, action.arguments)
        if card.card_id != action.card_id:
            self._cancel_staged(action)
            raise _refused("action_mismatch", "That isn't the card that was read back, so I've cancelled it.")
        return self._execute(session, action, card)

    def _look_up(self, op: Operation, args: dict[str, Any]) -> ControlResponse:
        """Public information, open at L0. Every answer is audited with the chunks it came from."""
        if self._knowledge is None:
            return ControlResponse(
                status=ControlStatus.FAILED,
                error_code="not_available",
                message="I can't look that up on this call.",
            )
        try:
            return self._search(args) if op is Operation.SEARCH_KNOWLEDGE else self._rate(args)
        except (KnowledgeUnavailable, ValueError):
            return ControlResponse(
                status=ControlStatus.FAILED,
                error_code="knowledge_unavailable",
                message="I can't look that up just now.",
            )
        except NoRate:
            return ControlResponse(
                status=ControlStatus.FAILED,
                error_code="no_rate",
                message="The bank doesn't publish a rate for that.",
            )

    def _search(self, args: dict[str, Any]) -> ControlResponse:
        query, limit = args.get("query"), args.get("limit", DEFAULT_PASSAGES)
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH:
            raise _refused("invalid_arguments", "What would you like to know?")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_PASSAGES:
            raise _refused("invalid_arguments", f"I can read between 1 and {MAX_PASSAGES} passages.")

        assert self._knowledge is not None
        passages = self._knowledge.search(query.strip(), limit)
        self._trail["retrieval_source"] = "knowledge_base"
        self._trail["retrieved_source_ids"] = [p.source_id for p in passages]
        return ControlResponse(
            status=ControlStatus.SUCCESS,
            data={"passages": [
                {"source_id": p.source_id, "text": p.text,
                 "source_document": p.source_document, "section": p.section}
                for p in passages
            ]},
        )

    def _rate(self, args: dict[str, Any]) -> ControlResponse:
        product = args.get("product")
        if product in FD_PRODUCTS:
            months, days = args.get("tenure_months", 0), args.get("tenure_days", 0)
            senior = args.get("senior_citizen", False)
            whole = all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (months, days))
            if not whole or not 0 < tenure_days(months, days) <= MAX_TENURE_DAYS:
                raise _refused("invalid_arguments", "For how long would you like the deposit?")
            if not isinstance(senior, bool):
                raise _refused("invalid_arguments", "Is the deposit for a senior citizen?")
        elif product not in ("savings", "loan"):
            raise _refused("invalid_arguments", "Which product would you like the rate for?")

        assert self._knowledge is not None
        rows = self._knowledge.rate_rows()
        if product in FD_PRODUCTS:
            data = fd_rate(rows, product, months, days, senior)
        elif product == "savings":
            data = savings_rate(rows)
        else:
            loans, key = loan_products(rows), args.get("loan")
            if not isinstance(key, str) or key not in loans:
                raise _refused("invalid_arguments", "Which loan would you like the rate for?")
            data = loan_rate(loans[key], key)
        self._trail["retrieval_source"] = "rate_table"
        self._trail["retrieved_source_ids"] = [data["source_id"]]
        return ControlResponse(status=ControlStatus.SUCCESS, data=data)

    def _transfer(self, session: CallSession, args: dict[str, Any]) -> ControlResponse:
        """Hand the call to a human team, with a masked summary of what happened.

        The summary is built from what the control layer knows. Section B also
        provides a call_summary with conversation context for the human agent.
        """
        if session.handoff is None:
            reason = args.get("reason")
            known = reason if isinstance(reason, str) and reason in TRANSFER_REASONS else None
            # A lost card that was reported but not blocked needs that team most.
            flagged = next(
                (HandoffQueue(a.transfer_to) for a in session.actions.values() if a.transfer_to),
                None,
            )
            unresolved = any(a.state is ActionState.UNKNOWN for a in session.actions.values())
            queue = transfer_queue(known, flagged=flagged, locked=session.locked, unresolved=unresolved)

            intent, language = args.get("intent"), args.get("language")
            call_summary = args.get("call_summary")
            session.handoff = {
                "handoff_id": f"HO-{secrets.token_hex(4).upper()}",
                "queue": queue.value,
                "reason": known or "other",
                "requested_at": self._now().isoformat(),
                "caller": {
                    "identified": session.customer_id is not None,
                    "masked_mobile": mask_mobile(session.mobile_no) if session.mobile_no else None,
                    "auth_level": session.auth_level.value,
                    "verification_locked": session.locked,
                },
                "intent": intent if isinstance(intent, str) and _INTENT.fullmatch(intent) else None,
                "language": language if isinstance(language, str) and _LANGUAGE.fullmatch(language) else None,
                "call_summary": call_summary if isinstance(call_summary, str) else None,
                "actions": [
                    {
                        "action_id": a.action_id,
                        "operation": a.operation.value,
                        "state": a.state.value,
                        "read_back": a.read_back,
                        "reference_id": a.reference_id,
                    }
                    for a in session.actions.values()
                ],
            }
        self._trail["policy_rule"] = f"transfer_{session.handoff['reason']}"
        return ControlResponse(
            status=ControlStatus.SUCCESS,
            result_id=session.handoff["handoff_id"],
            data={"transfer_to": session.handoff["queue"], "handoff": session.handoff},
        )

    def _stage(self, session: CallSession, op: Operation, args: dict[str, Any]) -> ControlResponse:
        card = self._validate_action(session, op, args)

        # One action waits for a yes at a time; switching cards drops the first.
        for pending in session.actions.values():
            if pending.state is ActionState.STAGED:
                pending.state = ActionState.CANCELLED

        if "card_ref" in args:
            read_back: dict[str, Any] = {
                "operation": op.value,
                "card_type": card.card_type,
                "variant": card.variant,
                "last4": card.last4,
            }
        else:
            # Described by the caller, possibly without a PIN: repeat only what they said.
            read_back = {"operation": op.value, "card_type": card.card_type}
            if "last4" in args:
                read_back["last4"] = card.last4
        if op is Operation.REQUEST_CARD_CONTROL:
            read_back.update(channel=args["channel"], enabled=args["enabled"])
        if args.get("reason") in LOST_OR_STOLEN:
            read_back["reason"] = args["reason"]

        unverified = not meets(session.auth_level, AuthLevel.L2_VERIFIED)
        action = Action(
            action_id=f"AC-{len(session.actions) + 1}",
            operation=op,
            arguments=dict(args),
            card_id=card.card_id,
            confirmation_token=secrets.token_urlsafe(16),
            expires_at=self._now() + CONFIRMATION_TTL,
            read_back=read_back,
            transfer_to=HandoffQueue.FRAUD_AND_DISPUTES.value if unverified else None,
        )
        session.actions[action.action_id] = action
        data: dict[str, Any] = {
            "read_back": read_back,
            "expires_in_seconds": int(CONFIRMATION_TTL.total_seconds()),
        }
        if action.transfer_to:
            data["transfer_to"] = action.transfer_to
        return ControlResponse(
            status=ControlStatus.REQUIRES,
            requires=Requirement.CONFIRMATION,
            action_id=action.action_id,
            confirmation_token=action.confirmation_token,
            data=data,
        )

    def _execute(self, session: CallSession, action: Action, card: Card) -> ControlResponse:
        customer_id = session.customer_id
        assert customer_id is not None
        key = self._bank_key(session, action)

        # The confirmed action is on record before the bank is asked to do it.
        self._record(
            session,
            self._trail.get("turn_id"),
            operation_requested=action.operation,
            masked_parameters=mask_parameters(action.arguments),
            action_id=action.action_id,
            policy_decision=PolicyDecision.ALLOWED,
            confirmation_status=ConfirmationStatus.CONFIRMED,
            escalation_target=action.transfer_to,
        )
        self._trail["bank_called"] = True
        try:
            if action.operation is Operation.REQUEST_CARD_BLOCK:
                reference = self._bank.block_card(customer_id, card.card_id, key)
            else:
                reference = self._bank.set_card_control(
                    customer_id, card.card_id, action.arguments["channel"], action.arguments["enabled"], key
                )
        except BankUnavailable:
            action.state = ActionState.FAILED
            self._trail["bank_result"] = BankResult.FAILED
            return ControlResponse(
                status=ControlStatus.FAILED,
                action_id=action.action_id,
                error_code="bank_unavailable",
                message="The bank couldn't do that just now, and nothing was changed.",
            )
        except BankTimeout:
            action.state = ActionState.UNKNOWN
            return self._reconcile(session, action)

        action.state = ActionState.EXECUTED
        action.reference_id = reference
        self._trail["bank_result"] = BankResult.SUCCESS
        return self._action_succeeded(action)

    def _reconcile(self, session: CallSession, action: Action) -> ControlResponse:
        """Ask the bank whether it applied the action. Never re-runs it."""
        try:
            reference = self._bank.get_action_result(self._bank_key(session, action))
        except (BankUnavailable, BankTimeout):
            reference = None
        if reference is None:
            self._trail["bank_result"] = BankResult.UNKNOWN
            return ControlResponse(
                status=ControlStatus.UNKNOWN,
                action_id=action.action_id,
                error_code="outcome_unknown",
                message="I couldn't confirm whether that went through. Let me transfer you so someone can check.",
            )
        action.state = ActionState.EXECUTED
        action.reference_id = reference
        self._trail["bank_result"] = BankResult.SUCCESS
        return self._action_succeeded(action)

    def _action_succeeded(self, action: Action) -> ControlResponse:
        data = {**action.read_back, "state": ActionState.EXECUTED.value}
        if action.transfer_to:
            data["transfer_to"] = action.transfer_to
        return ControlResponse(
            status=ControlStatus.SUCCESS,
            action_id=action.action_id,
            result_id=action.action_id,
            reference_id=action.reference_id,
            data=data,
        )

    @staticmethod
    def _bank_key(session: CallSession, action: Action) -> str:
        """Action IDs restart in every call, so the bank's idempotency key includes the call."""
        return f"{session.call_session_id}/{action.action_id}"

    def _match_lost_card(self, session: CallSession, args: dict[str, Any]) -> Card:
        """Find a lost or stolen card from the caller's description, without listing any.

        Misses are counted so the last four digits can't be guessed one by one.
        """
        if session.card_lookup_misses >= MAX_CARD_LOOKUP_MISSES:
            raise _refused("card_lookup_locked", "I can't find the card this way. Let me transfer you to our fraud team.")
        card_type, last4 = args.get("card_type"), args.get("last4")
        if card_type not in ("debit", "credit"):
            raise _refused("invalid_arguments", "Is it your debit card or your credit card?")
        if last4 is not None and not (isinstance(last4, str) and re.fullmatch(r"[0-9]{4}", last4)):
            raise _refused("invalid_arguments", "Could you tell me the last four digits of that card?")

        matches = [
            c for c in self._bank.get_cards(session.customer_id)
            if c.status == "active" and c.card_type == card_type and last4 in (None, c.last4)
        ]
        if len(matches) == 1:
            return matches[0]
        session.card_lookup_misses += 1
        if not matches:
            raise _refused("card_not_found", "I couldn't find an active card like that.")
        raise _refused("which_card", "Could you tell me the last four digits of that card?")

    def _validate_action(self, session: CallSession, op: Operation, args: dict[str, Any]) -> Card:
        if "card_ref" in args:
            card_id = self._resolve(session, "card", args["card_ref"])
            card = next(c for c in self._bank.get_cards(session.customer_id) if c.card_id == card_id)
        elif op is Operation.REQUEST_CARD_BLOCK and args.get("reason") in LOST_OR_STOLEN:
            card = self._match_lost_card(session, args)
        else:
            raise _refused("card_ref_required", "Which card is this about?")
        if card.status != "active":
            raise _refused("card_not_active", "That card is already blocked.")
        if op is Operation.REQUEST_CARD_CONTROL:
            if card.card_type != "debit":
                raise _refused("invalid_arguments", "Card controls are only for debit cards.")
            channel = args.get("channel")
            if channel not in {c.value for c in CardChannel}:
                raise _refused("invalid_arguments", "Online, shop or ATM use?")
            if not isinstance(args.get("enabled"), bool):
                raise _refused("invalid_arguments", "Should I turn it on or off?")
            if getattr(card, f"{channel.lower()}_enabled") is args["enabled"]:
                raise _refused("no_change", "That's already set the way you asked.")
        return card
