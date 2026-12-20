"""Pydantic model for the mutable state of one call session."""

import math
import re
from collections.abc import Mapping
from typing import Annotated, Any

from contracts import AuthLevel, HandoffQueue, Operation
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.nlu.schemas import Intent
from app.sanitization import (
    _ASCII_TRANSLATION,
    _LONG_DIGIT_SEQUENCE_PATTERN,
    _SPOKEN_MOBILE_SPAN_PATTERN,
    contains_explicit_credential,
    extract_mobile_number,
    is_ambiguous_four_digit_input,
)

_FORBIDDEN_STATE_ARG_KEYS = frozenset(
    {
        "mobile",
        "mobile_no",
        "phone",
        "phone_number",
        "pin",
        "tpin",
        "t_pin",
        "otp",
        "cvv",
        "mpin",
        "password",
        "secret",
        "api_key",
        "access_token",
        "auth_token",
        "bearer_token",
        "passcode",
        "passphrase",
        "card_no",
        "card_number",
        "full_card_number",
        "account_no",
        "account_number",
        "acct_no",
        "acct_number",
        "full_account_number",
    }
)
_AMOUNT_SAFE_KEYS = frozenset(
    {
        "amount",
        "balance",
        "total_balance",
        "credit_limit",
        "available_limit",
        "outstanding",
        "emi_amount",
    }
)
_NUMERIC_SAFE_KEYS = _AMOUNT_SAFE_KEYS | frozenset(
    {
        "count",
        "limit",
        "tenure_months",
        "tenure_days",
        "expires_in_seconds",
        "interest_rate",
        "emis_paid",
        "emis_left",
    }
)
_BARE_DIGITS_PATTERN = re.compile(r"^\s*\d(?:[ \t]*\d){2,7}\s*$")
_FOUR_DIGITS_PATTERN = re.compile(r"^\d{4}$")


_DEFAULT_SUFFIX_KEYS = frozenset({"last4"})
_ENTITY_SUFFIX_KEYS = frozenset({"last4", "card_last4"})
_ALLOWED_HANDOFF_REASONS = frozenset(
    {
        "fraud",
        "lost_or_stolen",
        "unauthorised_transaction",
        "dispute",
        "card_issue",
        "account_issue",
        "loan",
        "investment",
        "insurance",
        "customer_request",
        "complaint",
        "unsupported_request",
        "not_understood",
    }
)
_ALLOWED_HANDOFF_STATUSES = frozenset({"queued", "failed", "uncertain", "unavailable"})


def _validate_non_sensitive_value(
    value: Any,
    *,
    key_hint: str | None = None,
    allowed_suffix_keys: frozenset[str] = _DEFAULT_SUFFIX_KEYS,
) -> None:
    """Recursively ensure secrets, credentials, mobile numbers, and full numbers stay out of state."""
    if value is None or isinstance(value, bool):
        return

    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            if not isinstance(raw_key, str):
                raise ValueError("State mapping keys must be strings.")
            normalized_key = raw_key.strip().lower().replace("-", "_").replace(" ", "_")
            if normalized_key in _FORBIDDEN_STATE_ARG_KEYS:
                raise ValueError(
                    f"Sensitive key {raw_key!r} is not allowed in conversation state."
                )
            _validate_non_sensitive_value(
                nested,
                key_hint=normalized_key,
                allowed_suffix_keys=allowed_suffix_keys,
            )
        return

    if isinstance(value, (list, tuple, set)):
        for item in value:
            _validate_non_sensitive_value(
                item,
                key_hint=key_hint,
                allowed_suffix_keys=allowed_suffix_keys,
            )
        return

    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("Non-finite numbers are not allowed in conversation state.")
        int_digits = str(int(abs(value)))
        if (
            len(int_digits) >= 9
            or _SPOKEN_MOBILE_SPAN_PATTERN.search(int_digits)
            or _LONG_DIGIT_SEQUENCE_PATTERN.search(int_digits)
        ):
            raise ValueError("Mobile, card, or account-length numbers are not allowed in state.")
        if key_hint not in _NUMERIC_SAFE_KEYS and abs(value) >= 100:
            raise ValueError(
                f"Unclassified numeric value under key {key_hint!r} is not allowed in state."
            )
        return

    if isinstance(value, str):
        ascii_value = value.translate(_ASCII_TRANSLATION)
        if key_hint in allowed_suffix_keys:
            if not _FOUR_DIGITS_PATTERN.fullmatch(ascii_value):
                raise ValueError(f"Card suffix '{key_hint}' must contain exactly 4 digits.")
            return

        if (
            contains_explicit_credential(value)
            or extract_mobile_number(value) is not None
            or _SPOKEN_MOBILE_SPAN_PATTERN.search(ascii_value)
            or _LONG_DIGIT_SEQUENCE_PATTERN.search(ascii_value)
        ):
            raise ValueError("Sensitive credential, mobile, or account/card data is not allowed.")

        if is_ambiguous_four_digit_input(value):
            raise ValueError("Bare four-digit values are only allowed under 'last4'.")

        if _BARE_DIGITS_PATTERN.fullmatch(ascii_value):
            digits_only = re.sub(r"\D", "", ascii_value)
            if len(digits_only) >= 3 and key_hint not in _AMOUNT_SAFE_KEYS:
                raise ValueError(
                    "Bare numeric codes (PIN/OTP/CVV) are not allowed under innocent keys."
                )


def _validate_non_sensitive_mapping(
    value: dict[str, Any],
    *,
    allowed_suffix_keys: frozenset[str] = _DEFAULT_SUFFIX_KEYS,
) -> dict[str, Any]:
    _validate_non_sensitive_value(value, allowed_suffix_keys=allowed_suffix_keys)
    return value


class PendingControlRequest(BaseModel):
    """Typed Section C operation request awaiting auth, confirmation, or execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Operation
    arguments: dict[str, Any] = Field(default_factory=dict)
    origin_intent: Intent
    required_auth_level: AuthLevel
    origin_turn_id: str | None = Field(default=None, min_length=1)
    workflow_step: str | None = None
    entities: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments")
    @classmethod
    def validate_arguments_privacy(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_non_sensitive_mapping(value)

    @field_validator("entities")
    @classmethod
    def validate_entities_privacy(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_non_sensitive_mapping(value, allowed_suffix_keys=_ENTITY_SUFFIX_KEYS)


class PendingAction(BaseModel):
    """Typed staged Section C action awaiting customer confirmation or cancellation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = Field(min_length=1)
    confirmation_token: str = Field(min_length=1, repr=False)
    operation: Operation
    arguments: dict[str, Any] = Field(default_factory=dict)
    read_back: dict[str, Any] = Field(default_factory=dict)
    transfer_to: HandoffQueue | None = None

    @field_validator("arguments", "read_back")
    @classmethod
    def validate_mapping_privacy(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_non_sensitive_mapping(value)


class PendingWorkflowSwitch(BaseModel):
    """Snapshot of the workflow to restore if a proposed switch is rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_intent: Intent
    target_entities: dict[str, Any] = Field(default_factory=dict)
    previous_intent: Intent
    previous_step: str
    previous_entities: dict[str, Any] = Field(default_factory=dict)
    previous_pending_action: PendingAction | None = None
    previous_pending_control_request: PendingControlRequest | None = None
    previous_pending_auth_intent: str | None = None
    previous_card_suffix_turn_ids: tuple[str, ...] = ()
    target_query: str | None = None


class MentionedOption(BaseModel):
    """A product/option actually presented to the caller with evidence-backed descriptors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=80)
    topic: str | None = None
    source_order: int = Field(default=0, ge=0)
    descriptors: tuple[str, ...] = ()

    @field_validator("name", "topic")
    @classmethod
    def validate_option_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _validate_non_sensitive_value(value)
        return value

    @field_validator("descriptors")
    @classmethod
    def validate_descriptors(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        bounded = value[:12]
        _validate_non_sensitive_value(bounded)
        return bounded


class DialogueContext(BaseModel):
    """Bounded, privacy-validated structured context for continuous follow-up resolution."""

    model_config = ConfigDict(extra="forbid")

    topic: str | None = None
    active_product: str | None = None
    mentioned_options: list[MentionedOption] = Field(default_factory=list)
    comparison_set: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    last_resolved_question: str | None = Field(default=None, max_length=300)
    last_answer_was_list: bool = False
    context_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    ambiguity_reason: str | None = None

    @field_validator("topic", "active_product", "last_resolved_question", "ambiguity_reason")
    @classmethod
    def validate_dialogue_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _validate_non_sensitive_value(value)
        return value

    @field_validator("mentioned_options")
    @classmethod
    def validate_mentioned_options(cls, value: list[MentionedOption]) -> list[MentionedOption]:
        return value[:6]

    @field_validator("comparison_set")
    @classmethod
    def validate_comparison_set(cls, value: list[str]) -> list[str]:
        bounded = value[:5]
        _validate_non_sensitive_value(bounded)
        return bounded

    @field_validator("attributes")
    @classmethod
    def validate_attributes(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_non_sensitive_mapping(value)


class ConversationState(BaseModel):
    """State retained only for the lifetime of a single call connection."""

    model_config = ConfigDict(extra="forbid")

    call_session_id: str
    current_language: str = "en"
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    current_intent: str | None = None
    current_step: str = "awaiting_transcript"
    entities: dict[str, Any] = Field(default_factory=dict)
    greeting_sent: bool = False
    current_topic: str | None = None
    active_product: str | None = None
    active_context_entities: dict[str, Any] = Field(default_factory=dict)
    last_balance_last4: Annotated[str, Field(pattern=r"^[0-9]{4}$")] | None = None
    account_option_suffixes: list[Annotated[str, Field(pattern=r"^[0-9]{4}$")]] = Field(default_factory=list)
    fd_quote: dict[str, float | int] | None = None
    recent_options: list[str] = Field(default_factory=list)
    pending_clarification_product: str | None = None
    pending_clarification_query: str | None = None
    dialogue_context: DialogueContext = Field(default_factory=DialogueContext)
    saved_workflow: PendingWorkflowSwitch | None = None
    auth_status: str = "not_started"
    identified: bool = False
    masked_mobile: str | None = None
    verification_locked: bool = False
    attempts_left: int | None = None
    verification_ready_for_retry: bool = False
    control_retry_in_progress: bool = False
    control_retry_uncertain: bool = False
    action_confirmation_in_progress: bool = False
    action_confirmation_uncertain: bool = False
    pending_auth_intent: str | None = None
    pending_control_request: PendingControlRequest | None = None
    pending_action: PendingAction | None = None
    failed_turns: int = Field(default=0, ge=0)
    understanding_failures: int = Field(default=0, ge=0)
    nlu_failures: int = Field(default=0, ge=0)
    kb_failures: int = Field(default=0, ge=0)
    backend_failures: int = Field(default=0, ge=0)
    frustration_turns: int = Field(default=0, ge=0)
    frustration_offer_made: bool = False
    pending_escalation: bool = False
    escalation_reason: str | None = None
    escalation_declined_cooldown: int = Field(default=0, ge=0)
    pending_switch: PendingWorkflowSwitch | None = None
    card_suffix_turn_ids: list[str] = Field(default_factory=list)
    handoff_completed: bool = False
    handoff_id: str | None = None
    handoff_queue: str | None = None
    handoff_context_key: str | None = None
    handoff_status: str | None = None
    handoff_reason: str | None = None
    handoff_flow_active: bool = False

    @field_validator("active_context_entities")
    @classmethod
    def validate_active_context_entities_privacy(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_non_sensitive_mapping(value)

    @field_validator("active_product", "pending_clarification_product", "pending_clarification_query", "current_topic")
    @classmethod
    def validate_context_strings_privacy(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _validate_non_sensitive_value(value)
        return value

    @field_validator("recent_options")
    @classmethod
    def validate_recent_options_privacy(cls, value: list[str]) -> list[str]:
        bounded = value[:4]
        _validate_non_sensitive_value(bounded)
        return bounded

    @field_validator("escalation_reason", "handoff_reason")
    @classmethod
    def validate_handoff_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value not in _ALLOWED_HANDOFF_REASONS:
            raise ValueError(f"Unsupported handoff reason: {value!r}")
        return value

    @field_validator("handoff_status")
    @classmethod
    def validate_handoff_status(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value not in _ALLOWED_HANDOFF_STATUSES:
            raise ValueError(f"Unsupported handoff status: {value!r}")
        return value
