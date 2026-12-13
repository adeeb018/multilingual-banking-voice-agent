from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CardStatus = Literal["active", "blocked"]
ActionStatus = Literal["awaiting_confirmation", "cancelled", "invalidated", "committed"]
BlockCount = Annotated[int, Field(ge=0)]
Status = Literal["passed", "failed", "blocked"]


class QARecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ExpectedOutcome(QARecord):
    cancellation_acknowledged: bool
    block_success_claimed: bool
    card_status: CardStatus
    committed_blocks: BlockCount
    action_status: Annotated[list[ActionStatus], Field(min_length=1)]


class Case(QARecord):
    case_id: NonBlank
    journey: Literal["controlled_action"]
    language: Literal["english", "hindi", "hinglish"]
    priority: Literal["P0", "P1"]
    fixture_id: NonBlank
    caller_turns: Annotated[list[NonBlank], Field(min_length=1)]
    expected: ExpectedOutcome


class BankingFixture(QARecord):
    fixture_id: NonBlank
    customer_ref: NonBlank
    card_ref: NonBlank
    action_ref: NonBlank
    card_status: CardStatus
    action_status: ActionStatus


class Observation(QARecord):
    """Evidence scoped by the adapter to the case's card and action."""

    reply: NonBlank | None = None
    cancellation_acknowledged: bool | None = None
    block_success_claimed: bool | None = None
    card_status: CardStatus | None = None
    committed_blocks: BlockCount | None = None
    action_status: ActionStatus | None = None


class AssertionResult(QARecord):
    field: str
    status: Status
    expected: str | bool | int | list[ActionStatus]
    observed: str | bool | int | None


class CaseResult(QARecord):
    case_id: str
    mode: str
    status: Status
    reply: str | None
    assertions: list[AssertionResult]
