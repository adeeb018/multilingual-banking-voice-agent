"""Per-call state held by the control layer.

Nothing here outlives the call, so verification never carries over to another
call. Section B never sees or sets any of it.
"""

from dataclasses import dataclass, field
from datetime import datetime

from contracts import AuthLevel, Channel

from .policy import FRESHNESS, MAX_TPIN_ATTEMPTS


@dataclass
class CallSession:
    call_session_id: str
    channel: Channel
    started_at: datetime
    customer_id: str | None = None
    mobile_no: str | None = None
    auth_level: AuthLevel = AuthLevel.L0_ANONYMOUS
    verified_at: datetime | None = None
    tpin_attempts: int = 0
    failed_tpin_attempts: int = 0
    refs: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Session-scoped reference, such as `card_2`, to (kind, bank ID)."""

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

    def get(self, call_session_id: str) -> CallSession:
        try:
            return self._sessions[call_session_id]
        except KeyError:
            raise UnknownSession(call_session_id) from None

    def end(self, call_session_id: str) -> None:
        self._sessions.pop(call_session_id, None)
