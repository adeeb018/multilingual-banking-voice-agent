"""Minimal deterministic response/state handlers for router destinations.

These handlers only update Section B's local conversation context. They do not
call Section C, authorize, prepare, or execute banking operations.
"""

from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult
from app.router.intent_router import RouteDecision, RouteTarget
from app.schemas import AgentResponseEvent, UserTranscriptEvent
from app.state.conversation_state import ConversationState

CLARIFICATION_TEXT = "Could you please clarify how I can help you with your banking request?"


def handle_route(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    """Handle a route with local state updates and safe, non-operative replies."""
    if decision.target == RouteTarget.HUMAN_TRANSFER:
        state.current_language = result.language
        return _response(event, "Human support transfer is not connected yet.", "human_transfer")

    if decision.target == RouteTarget.CANCEL_WORKFLOW:
        _clear_local_workflow(state)
        return _response(
            event,
            "I cleared the local conversation step. If an action was prepared, "
            "its cancellation must be confirmed by the banking service.",
            "cancelled",
        )

    if decision.target == RouteTarget.LOW_CONFIDENCE:
        state.current_language = result.language
        state.current_step = "awaiting_intent_routing"
        return _response(event, CLARIFICATION_TEXT, "clarification")

    if decision.target == RouteTarget.SWITCH_WORKFLOW_CONFIRMATION:
        state.current_language = result.language
        return _response(
            event,
            "We are in the middle of your current request. Would you like to "
            "continue it or switch to a different request?",
            "workflow_switch_confirmation",
        )

    if decision.target == RouteTarget.CONTINUE_WORKFLOW:
        return _continue_workflow(decision, event, result, state)

    return _handle_new_intent(decision, event, result, state)


def _continue_workflow(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    workflow_intent = decision.workflow_intent
    state.current_language = result.language
    _merge_entities(state, result)

    if workflow_intent == Intent.BLOCK_CARD:
        if state.current_step == "awaiting_confirmation" or state.pending_action is not None:
            if result.confirmation_signal == ConfirmationSignal.YES:
                state.current_step = "confirmation_received_pending_section_c"
                return _response(
                    event,
                    "I recorded your confirmation, but no card action has been "
                    "executed. The banking service must validate and process it.",
                    "confirmation_received",
                )
            if result.confirmation_signal == ConfirmationSignal.NO:
                _clear_local_workflow(state)
                return _response(
                    event,
                    "I cleared the local conversation step. If an action was "
                    "prepared, its cancellation must be confirmed by the banking service.",
                    "cancelled",
                )
            return _response(
                event,
                "Please answer yes or no so I can record your confirmation.",
                "confirmation_clarification",
            )

        if not _has_entity(state, "card_type"):
            state.current_step = "selecting_card"
            return _response(
                event,
                "Which card would you like help with? You can say debit or credit "
                "and, if helpful, its last four digits. Do not share the full card number or CVV.",
                "missing_information",
            )
        if not _has_entity(state, "card_last4"):
            state.current_step = "selecting_card"
            return _response(
                event,
                "Please identify the card by its last four digits only. Do not share "
                "the full card number or CVV.",
                "missing_information",
            )

        state.current_step = "awaiting_intent_routing"
        return _response(
            event,
            "I have the card-selection details. Card blocking is not connected, "
            "so no change has been made.",
            "workflow_unavailable",
        )

    state.current_step = "awaiting_intent_routing"
    return _response(
        event,
        "I can continue that request, but its workflow is not connected yet.",
        "workflow_unavailable",
    )


def _handle_new_intent(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    state.current_language = result.language
    state.current_intent = result.intent.value
    state.entities = result.entities.model_dump(mode="json", exclude_none=True)
    state.current_step = "awaiting_intent_routing"

    if decision.target == RouteTarget.GREETING:
        return _response(event, "Hello! How can I help you today?", "greeting")
    if decision.target == RouteTarget.KB_QUERY:
        return _response(
            event,
            "I can help with general banking information, but that service is not connected yet.",
            "kb_query",
        )
    if decision.target == RouteTarget.PERSONAL_BANKING_QUERY:
        return _response(
            event,
            "Personal account information is not connected yet. No account data was accessed.",
            "personal_banking_query",
        )
    if decision.target == RouteTarget.BLOCK_CARD:
        return _continue_workflow(
            decision.model_copy(update={"workflow_intent": Intent.BLOCK_CARD}),
            event,
            result,
            state,
        )
    if decision.target == RouteTarget.OTHER_BANKING_ACTION:
        return _response(
            event,
            "That banking workflow is not connected yet. No action has been taken.",
            "other_banking_action",
        )
    return _response(event, CLARIFICATION_TEXT, "clarification")


def _merge_entities(state: ConversationState, result: NLUResult) -> None:
    """Update known workflow entities without overwriting them with missing values."""
    incoming = result.entities.model_dump(mode="json", exclude_none=True)
    for key, value in incoming.items():
        if value != "UNKNOWN":
            state.entities[key] = value


def _has_entity(state: ConversationState, name: str) -> bool:
    value = state.entities.get(name)
    return value is not None and value != "UNKNOWN" and value != ""


def _clear_local_workflow(state: ConversationState) -> None:
    """Clear only Section B context; does not cancel any Section C preparation."""
    state.current_intent = None
    state.current_step = "awaiting_transcript"
    state.entities = {}
    state.pending_action = None


def _response(
    event: UserTranscriptEvent,
    spoken_response: str,
    response_type: str,
) -> AgentResponseEvent:
    decision = (
        "clarify"
        if response_type in {
            "clarification",
            "missing_information",
            "confirmation_clarification",
            "workflow_switch_confirmation",
        }
        else response_type
    )
    return AgentResponseEvent(
        event="agent_response",
        call_session_id=event.call_session_id,
        turn_id=event.turn_id,
        spoken_response=spoken_response,
        response_language="en",
        decision=decision,
        response_type=response_type,
    )
