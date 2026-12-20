"""Typed input and structured output contracts for NLU."""

from enum import StrEnum
from typing import Annotated

from contracts import CardChannel
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Intent(StrEnum):
    GREETING = "GREETING"
    KB_QUERY = "KB_QUERY"
    PERSONAL_BANKING_QUERY = "PERSONAL_BANKING_QUERY"
    BLOCK_CARD = "BLOCK_CARD"
    CARD_CONTROL = "CARD_CONTROL"
    OTHER_BANKING_ACTION = "OTHER_BANKING_ACTION"
    CONFIRMATION = "CONFIRMATION"
    CANCELLATION = "CANCELLATION"
    HUMAN_TRANSFER = "HUMAN_TRANSFER"
    FAREWELL = "FAREWELL"
    ACKNOWLEDGMENT = "ACKNOWLEDGMENT"
    UNKNOWN = "UNKNOWN"


class Sentiment(StrEnum):
    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    NEGATIVE = "NEGATIVE"


class ConfirmationSignal(StrEnum):
    YES = "YES"
    NO = "NO"
    UNCLEAR = "UNCLEAR"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CardType(StrEnum):
    DEBIT = "DEBIT"
    CREDIT = "CREDIT"
    PREPAID = "PREPAID"
    UNKNOWN = "UNKNOWN"


class AccountType(StrEnum):
    SAVINGS = "SAVINGS"
    CURRENT = "CURRENT"
    CHECKING = "CHECKING"
    CREDIT_CARD = "CREDIT_CARD"
    OTHER = "OTHER"


class CardBlockReason(StrEnum):
    LOST = "LOST"
    STOLEN = "STOLEN"
    OTHER = "OTHER"


class PersonalQueryType(StrEnum):
    ACCOUNTS_SUMMARY = "ACCOUNTS_SUMMARY"
    RELATIONSHIP_SUMMARY = "RELATIONSHIP_SUMMARY"
    CARDS = "CARDS"
    FDS = "FDS"
    LOANS = "LOANS"
    TRANSACTIONS = "TRANSACTIONS"


class RateProduct(StrEnum):
    FIXED_DEPOSIT = "fixed_deposit"
    NRE_FD = "nre_fd"
    NRO_FD = "nro_fd"
    SAVINGS = "savings"
    LOAN = "loan"


class ReferenceStatus(StrEnum):
    """Resolution status for contextual references in the caller's utterance."""

    NONE = "NONE"
    RESOLVED = "RESOLVED"
    AMBIGUOUS = "AMBIGUOUS"
    UNRESOLVED = "UNRESOLVED"


class NLUOptionSummary(BaseModel):
    """Compact sanitized product summary supplied to NLU for descriptor resolution."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    descriptors: list[str] = Field(default_factory=list, max_length=8)


class SemanticContextHints(BaseModel):
    """Optional semantic context understanding extracted during the existing NLU call."""

    model_config = ConfigDict(extra="forbid")

    resolved_query: str | None = Field(default=None, max_length=300)
    english_retrieval_query: str | None = Field(default=None, max_length=300)
    referenced_options: list[str] = Field(default_factory=list, max_length=5)
    reference_status: ReferenceStatus = ReferenceStatus.NONE
    is_comparison: bool = False
    is_correction: bool = False
    is_topic_switch: bool = False
    is_rate_query: bool = False
    frustration_detected: bool = False
    is_incomplete_fragment: bool = False
    requested_descriptor: str | None = Field(default=None, max_length=60)
    is_info_seeking_specialist: bool = False


class NLUEntities(BaseModel):
    """Banking-related values explicitly present or inferable from context."""

    model_config = ConfigDict(extra="forbid")

    card_type: CardType | None = None
    card_last4: Annotated[str, Field(pattern=r"^\d{4}$")] | None = None
    card_reason: CardBlockReason | None = None
    card_channel: CardChannel | None = None
    channel_enabled: bool | None = None
    account_type: AccountType | None = None
    personal_query_type: PersonalQueryType | None = None
    transaction_count: Annotated[int, Field(ge=1)] | None = None
    rate_product: RateProduct | None = None
    tenure_months: Annotated[int, Field(ge=0)] | None = None
    tenure_days: Annotated[int, Field(ge=0)] | None = None
    senior_citizen: bool | None = None
    loan_type: str | None = None
    amount: float | None = None
    currency: Annotated[str, Field(min_length=3, max_length=3)] | None = None

    @field_validator("amount")
    @classmethod
    def validate_positive_amount(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("Amount must be greater than zero.")
        return value

class NLUResult(BaseModel):
    """Validated classification and entities for one customer transcript."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    entities: NLUEntities = Field(default_factory=NLUEntities)
    language: Annotated[str, Field(min_length=1)]
    sentiment: Sentiment
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    confirmation_signal: ConfirmationSignal
    semantic: SemanticContextHints | None = None


class NLUWorkflowContext(BaseModel):
    """Non-sensitive workflow context supplied to contextual classification."""

    model_config = ConfigDict(extra="forbid")

    current_step: str
    current_intent: str | None = None
    confirmation_pending: bool = False
    pending_switch: bool = False
    proposed_switch_intent: str | None = None
    active_topic: str | None = None
    active_product: str | None = None
    mentioned_options: list[str] = Field(default_factory=list)
    option_summaries: list[NLUOptionSummary] = Field(default_factory=list)
    comparison_set: list[str] = Field(default_factory=list)
    pending_clarification: bool = False
    pending_escalation: bool = False


class NLUInput(BaseModel):
    """Safe subset of a turn and recent context sent to the model."""

    model_config = ConfigDict(extra="forbid")

    transcript: str
    detected_language: str
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    workflow_context: NLUWorkflowContext
