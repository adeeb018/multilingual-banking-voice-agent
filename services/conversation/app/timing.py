"""Lightweight, PII-free performance timing logger for Section B."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

perf_logger = logging.getLogger("app.performance")

_call_session_id_var: ContextVar[str | None] = ContextVar("perf_call_session_id", default=None)
_turn_id_var: ContextVar[str | None] = ContextVar("perf_turn_id", default=None)


@contextmanager
def correlation_context(
    *,
    call_session_id: str | None,
    turn_id: str | None,
) -> Iterator[None]:
    """Bind request-scoped correlation IDs and always reset them on exit."""
    session_token = _call_session_id_var.set(call_session_id)
    turn_token = _turn_id_var.set(turn_id)
    try:
        yield
    finally:
        _turn_id_var.reset(turn_token)
        _call_session_id_var.reset(session_token)


def log_stage_timing(
    *,
    stage: str,
    duration_ms: float,
    outcome: str,
    operation: str | None = None,
    call_session_id: str | None = None,
    turn_id: str | None = None,
) -> None:
    """Emit a structured, PII-free timing record without ever raising."""
    try:
        resolved_session_id = (
            call_session_id if call_session_id is not None else _call_session_id_var.get()
        )
        resolved_turn_id = turn_id if turn_id is not None else _turn_id_var.get()
        safe_duration = round(max(0.0, float(duration_ms)), 3)
        perf_logger.info(
            "stage_timing stage=%s operation=%s call_session_id=%s turn_id=%s duration_ms=%.3f outcome=%s",
            stage,
            operation or "none",
            resolved_session_id or "none",
            resolved_turn_id or "none",
            safe_duration,
            outcome,
            extra={
                "stage": stage,
                "operation": operation,
                "call_session_id": resolved_session_id,
                "turn_id": resolved_turn_id,
                "duration_ms": safe_duration,
                "outcome": outcome,
            },
        )
    except Exception:
        # Logging failures must never interrupt conversation or banking flows.
        pass
