"""The Section B to Section C interface.

Section B only ever *requests*. Section C decides, and Section C is the only
layer that reaches the simulated bank.

Two rules are enforced by the shapes below rather than by convention:

- Section B cannot assert that a caller is verified or that an action was
  confirmed. There is no auth flag and no `confirmed: true` on the request.
- Section B cannot mint an `action_id` or a `confirmation_token`. Both are
  issued by Section C and can only be echoed back.
"""

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .enums import AuthLevel

NonEmptyString = Annotated[str, Field(min_length=1)]


class Operation(StrEnum):
    """The allow-list on slide 12. Anything not named here is refused."""

    SEARCH_KNOWLEDGE = "search_knowledge"
    GET_RATE = "get_rate"
    GET_ACCOUNTS_SUMMARY = "get_accounts_summary"
    GET_RELATIONSHIP_SUMMARY = "get_relationship_summary"
    GET_CARDS = "get_cards"
    GET_FDS = "get_fds"
    GET_LOANS = "get_loans"
    GET_TRANSACTIONS = "get_transactions"
    REQUEST_CARD_BLOCK = "request_card_block"
    REQUEST_CARD_CONTROL = "request_card_control"
    TRANSFER_TO_AGENT = "transfer_to_agent"


class ControlStatus(StrEnum):
    """The outcome of a request, from the control layer's point of view."""

    SUCCESS = "success"
    REQUIRES = "requires"
    REFUSED = "refused"
    FAILED = "failed"
    UNKNOWN = "unknown"


class Requirement(StrEnum):
    """What is still missing before the operation can run."""

    AUTH_LEVEL = "auth_level"
    CONFIRMATION = "confirmation"
    APP_APPROVAL = "app_approval"


class ControlRequest(BaseModel):
    """B to C. One operation, with the session it belongs to."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    call_session_id: NonEmptyString
    turn_id: NonEmptyString | None = None
    """The turn that led to this request, so the audit trail can join the two."""
    operation: Operation
    arguments: dict[str, Any] = Field(default_factory=dict)

    action_id: NonEmptyString | None = None
    """Issued by Section C when staging an action. Echoed back to execute it."""

    confirmation_token: NonEmptyString | None = None
    """Issued by Section C. Single use, 60 seconds, bound to this action."""


class ControlResponse(BaseModel):
    """C to B. `data` has already been masked by the control layer."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    status: ControlStatus

    requires: Requirement | None = None
    """Set when `status` is REQUIRES, naming what Section B has to obtain."""

    required_auth_level: AuthLevel | None = None
    """Set when `requires` is AUTH_LEVEL."""

    action_id: NonEmptyString | None = None
    confirmation_token: NonEmptyString | None = None

    result_id: NonEmptyString | None = None
    reference_id: NonEmptyString | None = None
    """The bank's reference. Section B may only announce success once this is set."""

    data: dict[str, Any] = Field(default_factory=dict)

    error_code: NonEmptyString | None = None
    message: NonEmptyString | None = None
    """Safe to read to the caller. Never a stack trace or an internal reason."""

    simulated: Literal[True] = True
