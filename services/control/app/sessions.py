"""Per-call state held by the control layer.

Nothing here outlives the call, so verification never carries over to another
call. Section B never sees or sets any of it.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from contracts import AuthLevel, AuthMethod, Channel, Operation

from .policy import FRESHNESS, MAX_TPIN_ATTEMPTS


class ActionState(StrEnum):
    STAGED = "staged"
    EXECUTED = "executed"
    FAILED = "failed"
    UNKNOWN = "unknown"
    """The bank may or may not have applied it. Reconciled by action ID, never retried blind."""
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass
class Action:
    """One state-changing request, from staging to its outcome. Runs at most once."""

    action_id: str
    operation: Operation
    arguments: dict[str, Any]
    card_id: str
    confirmation_token: str
    expires_at: datetime
    read_back: dict[str, Any]
    """Exactly what the caller is asked to confirm, already masked."""
    state: ActionState = ActionState.STAGED
    reference_id: str | None = None
    transfer_to: str | None = None
    """Set for a lost-card block made without the PIN; the caller goes to this team next."""


@dataclass
class CallSession:
    call_session_id: str
    channel: Channel
    started_at: datetime
    customer_id: str | None = None
    mobile_no: str | None = None
    auth_level: AuthLevel = AuthLevel.L0_ANONYMOUS
    auth_method: AuthMethod | None = None
    verified_at: datetime | None = None
    tpin_attempts: int = 0
    failed_tpin_attempts: int = 0
    card_lookup_misses: int = 0
    """Lost-card descriptions that matched no card, or more than one."""
    refs: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Session-scoped reference, such as `card_2`, to (kind, bank ID)."""
    actions: dict[str, Action] = field(default_factory=dict)
    handoff: dict[str, Any] | None = None
    """Set once the call is handed to a human team. Asking again returns the same hand-off."""

    @property
    def locked(self) -> bool:
        return self.failed_tpin_attempts >= MAX_TPIN_ATTEMPTS

    @property
    def attempts_left(self) -> int:
        return max(0, MAX_TPIN_ATTEMPTS - self.failed_tpin_attempts)

    def is_fresh(self, now: datetime) -> bool:
        return self.verified_at is not None and now - self.verified_at <= FRESHNESS

    def ref_for(self, kind: str, bank_id: str) -> str:
        for ref, target in self.refs.items():
            if target == (kind, bank_id):
                return ref
        ref = f"{kind}_{sum(1 for k, _ in self.refs.values() if k == kind) + 1}"
        self.refs[ref] = (kind, bank_id)
        return ref


class UnknownSession(LookupError):
    pass


class SessionExists(ValueError):
    pass


class SessionStore:
    """In memory. One process for the demo; swap for Redis if it ever scales out."""

    def __init__(self) -> None:
        self._sessions: dict[str, CallSession] = {}

    def create(self, session: CallSession) -> CallSession:
        if session.call_session_id in self._sessions:
            raise SessionExists(session.call_session_id)
        self._sessions[session.call_session_id] = session
        return session

    def exists(self, call_session_id: str) -> bool:
        return call_session_id in self._sessions

    def replace(self, session: CallSession) -> None:
        """Put back an earlier copy, when the audit record for a change could not be written."""
        if session.call_session_id in self._sessions:
            self._sessions[session.call_session_id] = session

    def get(self, call_session_id: str) -> CallSession:
        try:
            return self._sessions[call_session_id]
        except KeyError:
            raise UnknownSession(call_session_id) from None

    def end(self, call_session_id: str) -> None:
        self._sessions.pop(call_session_id, None)
