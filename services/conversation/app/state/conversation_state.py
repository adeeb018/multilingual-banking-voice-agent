"""Pydantic model for the mutable state of one call session."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.nlu.schemas import Intent


class PendingWorkflowSwitch(BaseModel):
    """Snapshot of the workflow to restore if a proposed switch is rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_intent: Intent
    target_entities: dict[str, Any] = Field(default_factory=dict)
    previous_intent: Intent
    previous_step: str
    previous_entities: dict[str, Any] = Field(default_factory=dict)
    previous_pending_action: dict[str, Any] | None = None


class ConversationState(BaseModel):
    """State retained only for the lifetime of a single call connection."""

    model_config = ConfigDict(extra="forbid")

    call_session_id: str
    current_language: str = "en"
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    current_intent: str | None = None
    current_step: str = "awaiting_transcript"
    entities: dict[str, Any] = Field(default_factory=dict)
    auth_status: str = "not_started"
    identified: bool = False
    masked_mobile: str | None = None
    verification_locked: bool = False
    attempts_left: int | None = None
    pending_auth_intent: str | None = None
    pending_action: dict[str, Any] | None = None
    failed_turns: int = Field(default=0, ge=0)
    pending_switch: PendingWorkflowSwitch | None = None
    card_suffix_turn_ids: list[str] = Field(default_factory=list)
