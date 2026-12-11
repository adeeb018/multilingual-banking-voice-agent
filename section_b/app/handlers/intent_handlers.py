"""Minimal deterministic response/state handlers for router destinations.

These handlers only update Section B's local conversation context. They do not
call Section C, authorize, prepare, or execute banking operations.
"""

from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult
from app.response import ResponseKey, SupportedLanguage, response_service
from app.router.intent_router import RouteDecision, RouteTarget
from app.schemas import AgentResponseEvent, UserTranscriptEvent
from app.state.conversation_state import ConversationState


def handle_route(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    """Handle a route with local state updates and safe, non-operative replies."""
    if decision.target == RouteTarget.HUMAN_TRANSFER:
        return _response(
            event,
            result,
            state,
            ResponseKey.HUMAN_TRANSFER,
            "human_transfer",
        )

    if decision.target == RouteTarget.CANCEL_WORKFLOW:
        _clear_local_workflow(state)
        return _response(
            event,
            result,
            state,
            ResponseKey.LOCAL_CANCELLATION_NOTICE,
            "cancelled",
        )

    if decision.target == RouteTarget.LOW_CONFIDENCE:
        state.current_step = "awaiting_intent_routing"
        return _response(
            event,
            result,
            state,
            ResponseKey.CLARIFICATION,
            "clarification",
        )

    if decision.target == RouteTarget.SWITCH_WORKFLOW_CONFIRMATION:
        return _response(
            event,
            result,
            state,
            ResponseKey.WORKFLOW_SWITCH_CONFIRMATION,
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
    _merge_entities(state, result)

    if workflow_intent == Intent.BLOCK_CARD:
        if state.current_step == "awaiting_confirmation" or state.pending_action is not None:
            if result.confirmation_signal == ConfirmationSignal.YES:
                state.current_step = "confirmation_received_pending_section_c"
                return _response(
                    event,
                    result,
                    state,
                    ResponseKey.CONFIRMATION_RECORDED,
                    "confirmation_received",
                )
            if result.confirmation_signal == ConfirmationSignal.NO:
                _clear_local_workflow(state)
                return _response(
                    event,
                    result,
                    state,
                    ResponseKey.LOCAL_CANCELLATION_NOTICE,
                    "cancelled",
                )
            return _response(
                event,
                result,
                state,
                ResponseKey.CONFIRMATION_CLARIFICATION,
                "confirmation_clarification",
            )

        if not _has_entity(state, "card_type"):
            state.current_step = "selecting_card"
            return _response(
                event,
                result,
                state,
                ResponseKey.ASK_CARD_TYPE_OR_LAST_FOUR,
                "missing_information",
            )
        if not _has_entity(state, "card_last4"):
            state.current_step = "selecting_card"
            return _response(
                event,
                result,
                state,
                ResponseKey.ASK_CARD_LAST_FOUR,
                "missing_information",
            )

        state.current_step = "awaiting_intent_routing"
        return _response(
            event,
            result,
            state,
            ResponseKey.WORKFLOW_UNAVAILABLE,
            "workflow_unavailable",
        )

    state.current_step = "awaiting_intent_routing"
    return _response(
        event,
        result,
        state,
        ResponseKey.WORKFLOW_UNAVAILABLE,
        "workflow_unavailable",
    )


def _handle_new_intent(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
) -> AgentResponseEvent:
    state.current_intent = result.intent.value
    state.entities = result.entities.model_dump(mode="json", exclude_none=True)
    state.current_step = "awaiting_intent_routing"

    if decision.target == RouteTarget.GREETING:
        return _response(event, result, state, ResponseKey.GREETING, "greeting")
    if decision.target == RouteTarget.KB_QUERY:
        return _response(
            event,
            result,
            state,
            ResponseKey.KB_UNAVAILABLE,
            "kb_query",
        )
    if decision.target == RouteTarget.PERSONAL_BANKING_QUERY:
        return _response(
            event,
            result,
            state,
            ResponseKey.PERSONAL_DATA_UNAVAILABLE,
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
            result,
            state,
            ResponseKey.WORKFLOW_UNAVAILABLE,
            "other_banking_action",
        )
    response_key = (
        ResponseKey.UNKNOWN_INTENT
        if decision.target == RouteTarget.CLARIFICATION
        else ResponseKey.CLARIFICATION
    )
    return _response(event, result, state, response_key, "clarification")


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
    result: NLUResult,
    state: ConversationState,
    response_key: ResponseKey,
    response_type: str,
    **kwargs: object,
) -> AgentResponseEvent:
    requested_language = _preferred_language(
        result.language,
        event.detected_language,
    )
    localized = response_service.get_response(
        response_key,
        requested_language,
        **kwargs,
    )
    state.current_language = localized.language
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
        spoken_response=localized.text,
        response_language=localized.language,
        decision=decision,
        response_type=response_type,
    )


def _preferred_language(nlu_language: object, detected_language: str) -> str:
    supported = {language.value for language in SupportedLanguage}
    if isinstance(nlu_language, str) and nlu_language in supported:
        return nlu_language
    if detected_language in supported:
        return detected_language
    return "en"




