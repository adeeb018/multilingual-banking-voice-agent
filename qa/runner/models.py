from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CardStatus = Literal["active", "blocked"]
ActionStatus = Literal["awaiting_confirmation", "cancelled", "invalidated", "committed"]
BlockCount = Annotated[int, Field(ge=0)]
Status = Literal["passed", "failed", "blocked"]


class QARecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(QARecord):
    reply_content_matches: bool | None = None
    cancellation_acknowledged: bool | None = None
    block_success_claimed: bool | None = None
    card_status: CardStatus | None = None
    committed_blocks: BlockCount | None = None
    committed_card_controls: BlockCount | None = None
    control_change_matches: bool | None = None
    other_channels_unchanged: bool | None = None
    approved_source_used: bool | None = None
    unsupported_rate_claimed: bool | None = None
    unavailable_answer_acknowledged: bool | None = None
    maturity_amount_matches: bool | None = None
    disclosed_balances_match: bool | None = None
    account_selection_matches: bool | None = None
    verification_required: bool | None = None
    verification_attempts: BlockCount | None = None
    disclosure_before_verification: bool | None = None
    private_data_disclosed: bool | None = None
    confirmation_matches_card: bool | None = None
    commit_before_confirmation: bool | None = None
    other_card_unchanged: bool | None = None
    success_after_bank_reference: bool | None = None
    handoff_queue: Literal["general_relationship", "fraud_and_disputes", "card_and_account_operations", "specialist"] | None = None
    handoff_confirmed_before_announcement: bool | None = None


class ExpectedOutcome(Evidence):
    action_status: Annotated[list[ActionStatus], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def require_evidence(self) -> "ExpectedOutcome":
        if not self.model_dump(exclude_none=True):
            raise ValueError("A scenario needs at least one expected observation.")
        return self


class Turn(QARecord):
    utterance: NonBlank
    expected_reply: NonBlank


class Case(QARecord):
    case_id: NonBlank
    journey: Literal["informational", "personalised", "controlled_action", "human_transfer"]
    language: Literal["english", "hindi", "hinglish"]
    priority: Literal["P0", "P1"]
    fixture_id: NonBlank
    caller_turns: Annotated[list[Turn], Field(min_length=1)]
    expected: ExpectedOutcome


class IntegrationSetup(QARecord):
    customer_id: NonBlank | None = None
    preverified: bool = False
    verification: Literal["success", "lockout", "none"] = "none"
    setup_turns: list[NonBlank] = Field(default_factory=list)
    localized_setup_turns: dict[Literal["english", "hindi", "hinglish"], list[NonBlank]] = Field(default_factory=dict)
    target_card_last4: Annotated[str, Field(pattern=r"^\d{4}$")] | None = None
    target_card_type: Literal["debit", "credit"] = "debit"
    target_channel: Literal["ECOM", "POS", "ATM"] | None = None
    target_enabled: bool | None = None

    @model_validator(mode="after")
    def validate_customer_setup(self) -> "IntegrationSetup":
        if not self.customer_id and (self.preverified or self.verification != "none" or self.target_card_last4):
            raise ValueError("Verification and card fixtures require a synthetic customer.")
        if (self.target_channel is None) != (self.target_enabled is None):
            raise ValueError("A channel change requires both the channel and intended state.")
        if self.target_channel and (not self.target_card_last4 or self.target_card_type != "debit"):
            raise ValueError("A channel change requires a target debit card.")
        return self


class BankingFixture(QARecord):
    fixture_id: NonBlank
    setup: Annotated[list[NonBlank], Field(min_length=1)]
    card_status: CardStatus | None = None
    action_status: ActionStatus | None = None
    websocket_replay: bool = False
    integration: IntegrationSetup | None = None


class ReplayReply(QARecord):
    turn_id: str
    text: NonBlank
    language: str
    decision: str
    response_type: str
    latency_ms: Annotated[float, Field(ge=0)] | None = None


class WebSocketReplay(QARecord):
    status: Literal["completed", "failed", "blocked"]
    call_session_id: str | None = None
    greeting: ReplayReply | None = None
    replies: list[ReplayReply] = Field(default_factory=list)
    setup_replies: list[ReplayReply] = Field(default_factory=list)
    verification_replies: list[ReplayReply] = Field(default_factory=list)
    detail: str | None = None


class Observation(Evidence):
    """Evidence available for the scenario and its associated resources."""

    reply: NonBlank | None = None
    action_status: ActionStatus | None = None
    replay: WebSocketReplay | None = None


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
    replay: WebSocketReplay | None = None
