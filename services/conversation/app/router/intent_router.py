"""Pure deterministic routing rules for NLU results and call state."""

from enum import StrEnum
import re

from pydantic import BaseModel, ConfigDict

from app.nlu.schemas import Intent, NLUResult
from app.state.conversation_state import ConversationState

_INFO_QUESTION_RE = re.compile(
    r"(?:\b(?:how\s+(?:do|can|to)|what\s+is\s+the\s+process|kaise|kya\s+process)\b|कैसे|പ്രക്രിയ|എങ്ങനെ)",
    flags=re.IGNORECASE,
)
_UNBLOCK_CARD_REQUEST_RE = re.compile(
    r"(?:"
    r"\b(?:unblock|unfreeze|unlock|reactivate|re-activate)\b.{0,30}\b(?:card|debit|credit)\b"
    r"|\b(?:enable|activate)\s+(?:my\s+|the\s+)?(?:blocked|frozen|locked|deactivated)\s+(?:card|debit|credit)\b"
    r"|\bremove\s+(?:the\s+)?block\s+(?:from|on)\s+(?:my\s+)?(?:card|debit|credit)\b"
    r"|\b(?:card|debit|credit)\b.{0,20}\b(?:unblock|unfreeze|reactivate|re-activate)\b"
    r"|\b(?:block\s+(?:hata|hatado|hatao)|unblock\s+kar|reactivate\s+kar)\b"
    r"|(?:कार्ड|डेबिट|क्रेडिट).{0,25}(?:अनब्लॉक|अनलॉक|फिर\s*से\s*चालू|ब्लॉक\s*हटा)"
    r"|(?:കാർഡ്|ഡെബിറ്റ്|ക്രെഡിറ്റ്).{0,25}(?:അൺബ്ലോക്ക്|ആക്ടിവേറ്റ്|ബ്ലോക്ക്\s*മാറ്റ)"
    r")",
    flags=re.IGNORECASE,
)


def is_unblock_card_request(transcript: str) -> bool:
    """Return True for explicit action requests to unblock/reactivate a blocked card."""
    if not isinstance(transcript, str) or not transcript.strip():
        return False
    if _INFO_QUESTION_RE.search(transcript):
        return False
    return bool(_UNBLOCK_CARD_REQUEST_RE.search(transcript))

MIN_INTENT_CONFIDENCE = 0.65
_INACTIVE_STEPS = {
    "awaiting_transcript",
    "awaiting_intent_routing",
    "awaiting_control_retry",
    "control_retry_uncertain",
    "confirmation_received_pending_section_c",
    "confirmation_outcome_uncertain",
    "cancelled",
    "completed",
}


class RouteTarget(StrEnum):
    HUMAN_TRANSFER = "human_transfer"
    CANCEL_WORKFLOW = "cancel_workflow"
    CONTINUE_WORKFLOW = "continue_workflow"
    SWITCH_WORKFLOW_CONFIRMATION = "switch_workflow_confirmation"
    HANDLE_WORKFLOW_SWITCH_CONFIRMATION = "handle_workflow_switch_confirmation"
    LOW_CONFIDENCE = "low_confidence"
    GREETING = "greeting"
    KB_QUERY = "kb_query"
    PERSONAL_BANKING_QUERY = "personal_banking_query"
    BLOCK_CARD = "block_card"
    CARD_CONTROL = "card_control"
    OTHER_BANKING_ACTION = "other_banking_action"
    FAREWELL = "farewell"
    ACKNOWLEDGMENT = "acknowledgment"
    CLARIFICATION = "clarification"


class RouteDecision(BaseModel):
    """Routing destination and context; deliberately contains no action authority."""

    model_config = ConfigDict(frozen=True)

    target: RouteTarget
    intent: Intent
    workflow_intent: Intent | None = None
    reason: str


def route_intent(
    result: NLUResult,
    state: ConversationState,
    *,
    confidence_threshold: float = MIN_INTENT_CONFIDENCE,
    allow_specialist_info_route: bool = True,
    is_unblock_request: bool = False,
) -> RouteDecision:
    """Choose a deterministic route using the approved priority order."""
    confirmation_pending = (
        not state.action_confirmation_uncertain
        and (
            state.pending_action is not None
            or state.current_step == "awaiting_confirmation"
        )
    )
    if result.intent == Intent.HUMAN_TRANSFER:
        if (
            allow_specialist_info_route
            and not confirmation_pending
            and not state.pending_escalation
            and state.pending_switch is None
            and result.semantic is not None
            and result.semantic.is_info_seeking_specialist
        ):
            return RouteDecision(
                target=RouteTarget.KB_QUERY,
                intent=Intent.KB_QUERY,
                reason="Informational specialist question routed to KB instead of live handoff.",
            )
        return RouteDecision(
            target=RouteTarget.HUMAN_TRANSFER,
            intent=result.intent,
            reason="Human transfer requests take precedence over other routing.",
        )

    if result.intent == Intent.CANCELLATION:
        if state.pending_switch is not None:
            return RouteDecision(
                target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
                intent=result.intent,
                workflow_intent=_active_intent(state),
                reason="Cancellation while a switch is pending rejects the proposed switch.",
            )
        return RouteDecision(
            target=RouteTarget.CANCEL_WORKFLOW,
            intent=result.intent,
            workflow_intent=_active_intent(state),
            reason="Explicit cancellation takes precedence over workflow continuation.",
        )

    if state.pending_switch is not None:
        return RouteDecision(
            target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
            intent=result.intent,
            workflow_intent=_active_intent(state),
            reason="Pending workflow-switch confirmation takes precedence.",
        )

    workflow_intent = _active_intent(state)
    if workflow_intent is not None and confirmation_pending:
        return RouteDecision(
            target=RouteTarget.CONTINUE_WORKFLOW,
            intent=result.intent,
            workflow_intent=workflow_intent,
            reason="Pending confirmation is handled by the active workflow handler.",
        )

    if workflow_intent is not None:
        if (
            workflow_intent == Intent.CARD_CONTROL
            and state.current_step in {"collecting_control_details", "selecting_card"}
            and (
                (
                    result.intent == Intent.OTHER_BANKING_ACTION
                    and result.confidence >= confidence_threshold
                )
                or is_unblock_request
            )
        ):
            return RouteDecision(
                target=RouteTarget.OTHER_BANKING_ACTION,
                intent=Intent.OTHER_BANKING_ACTION,
                workflow_intent=workflow_intent,
                reason="Unsupported unblock/other banking action during card control collection.",
            )
        if result.intent not in {workflow_intent, Intent.UNKNOWN, Intent.CONFIRMATION}:
            if result.confidence < confidence_threshold:
                return RouteDecision(
                    target=RouteTarget.CONTINUE_WORKFLOW,
                    intent=result.intent,
                    workflow_intent=workflow_intent,
                    reason=(
                        "A competing intent is below threshold; preserve the active workflow."
                    ),
                )
            return RouteDecision(
                target=RouteTarget.SWITCH_WORKFLOW_CONFIRMATION,
                intent=result.intent,
                workflow_intent=workflow_intent,
                reason="A different intent arrived during an active workflow.",
            )
        return RouteDecision(
            target=RouteTarget.CONTINUE_WORKFLOW,
            intent=result.intent,
            workflow_intent=workflow_intent,
            reason="Active workflow state takes precedence over new-intent routing.",
        )

    if is_unblock_request:
        return RouteDecision(
            target=RouteTarget.OTHER_BANKING_ACTION,
            intent=Intent.OTHER_BANKING_ACTION,
            reason="Explicit card unblock/reactivation request is unsupported.",
        )

    if result.confidence < confidence_threshold:
        return RouteDecision(
            target=RouteTarget.LOW_CONFIDENCE,
            intent=result.intent,
            reason="Intent confidence is below the configured routing threshold.",
        )

    target_by_intent = {
        Intent.GREETING: RouteTarget.GREETING,
        Intent.KB_QUERY: RouteTarget.KB_QUERY,
        Intent.PERSONAL_BANKING_QUERY: RouteTarget.PERSONAL_BANKING_QUERY,
        Intent.BLOCK_CARD: RouteTarget.BLOCK_CARD,
        Intent.CARD_CONTROL: RouteTarget.CARD_CONTROL,
        Intent.OTHER_BANKING_ACTION: RouteTarget.OTHER_BANKING_ACTION,
        Intent.FAREWELL: RouteTarget.FAREWELL,
        Intent.ACKNOWLEDGMENT: RouteTarget.ACKNOWLEDGMENT,
    }
    target = target_by_intent.get(result.intent, RouteTarget.CLARIFICATION)
    return RouteDecision(
        target=target,
        intent=result.intent,
        reason="No active workflow; route the confident new intent.",
    )


def _active_intent(state: ConversationState) -> Intent | None:
    """Return a recognized workflow intent only while its step is active."""
    if state.current_intent is None:
        return None
    if state.current_step in _INACTIVE_STEPS:
        return None
    try:
        intent = Intent(state.current_intent)
    except ValueError:
        return None
    if state.current_step in {"awaiting_mobile_number", "awaiting_verification"}:
        return (
            intent
            if intent in {Intent.PERSONAL_BANKING_QUERY, Intent.BLOCK_CARD, Intent.CARD_CONTROL}
            else None
        )
    if intent == Intent.KB_QUERY:
        return Intent.KB_QUERY if state.current_step == "collecting_rate_parameters" else None
    if intent == Intent.PERSONAL_BANKING_QUERY:
        return (
            Intent.PERSONAL_BANKING_QUERY
            if state.current_step in {"selecting_account", "selecting_personal_query_type"}
            else None
        )
    if intent in {
        Intent.GREETING,
        Intent.OTHER_BANKING_ACTION,
        Intent.UNKNOWN,
        Intent.CONFIRMATION,
        Intent.CANCELLATION,
        Intent.HUMAN_TRANSFER,
        Intent.FAREWELL,
        Intent.ACKNOWLEDGMENT,
    }:
        return None
    return intent
