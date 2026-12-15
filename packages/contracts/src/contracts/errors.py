"""Standardized, safe error event for the Section A/B protocol."""

from typing import Annotated, Literal

from pydantic import Field

from .enums import ErrorCode, EventType
from .events import EventEnvelope


class ErrorEvent(EventEnvelope):
    """Public error shape; never carries raw validation/provider diagnostics."""

    event: Literal[EventType.ERROR]
    turn_id: Annotated[str, Field(min_length=1)] | None = None
    code: ErrorCode
    detail: Annotated[str, Field(min_length=1)]
    retryable: bool
