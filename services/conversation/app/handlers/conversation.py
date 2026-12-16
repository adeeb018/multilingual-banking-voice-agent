"""Deterministic conversation logic, independent of the API transport."""

from datetime import UTC, datetime
from uuid import uuid4

from contracts import (
    AgentResponseEvent,
    Decision,
    EventType,
    ResponseType,
    UserTranscriptEvent,
)

from app.handlers.intent_handlers import handle_route
from app.nlu import nlu_service
from app.response import ResponseKey, SupportedLanguage, response_service
from app.router.intent_router import route_intent
from app.state.conversation_state import ConversationState

MIN_STT_CONFIDENCE = 0.70
MIN_CONFIRMATION_STT_CONFIDENCE = 0.85


def create_initial_greeting(
    call_session_id: str,
) -> AgentResponseEvent:
    localized = response_service.get_response(ResponseKey.GREETING, "en")
    return AgentResponseEvent(
        event=EventType.AGENT_RESPONSE,
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id="initial",
        occurred_at=datetime.now(UTC),
        spoken_response=localized.text,
        response_language=localized.language,
        decision=Decision.GREETING,
        response_type=ResponseType.GREETING,
    )


def _clarify_low_stt(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    response_key: ResponseKey,
    response_type: ResponseType,
) -> AgentResponseEvent:
    supported = {language.value for language in SupportedLanguage}
    requested_language = (
        event.detected_language
        if event.detected_language in supported
        else state.current_language
        if state.current_language in supported
        else "en"
    )
    localized = response_service.get_response(response_key, requested_language)
    state.current_language = localized.language
    return AgentResponseEvent(
        event=EventType.AGENT_RESPONSE,
        schema_version=1,
        message_id=uuid4(),
        call_session_id=event.call_session_id,
        turn_id=event.turn_id,
        occurred_at=datetime.now(UTC),
        spoken_response=localized.text,
        response_language=localized.language,
        decision=Decision.CLARIFY,
        response_type=response_type,
    )


async def process_turn(
    event: UserTranscriptEvent,
    state: ConversationState,
) -> AgentResponseEvent:
    """Classify a turn, route deterministically, and invoke a safe placeholder handler."""
    confirmation_pending = (
        state.pending_switch is not None
        or state.pending_action is not None
        or state.current_step == "awaiting_confirmation"
    )
    if not event.transcript.strip() or event.stt_confidence < MIN_STT_CONFIDENCE:
        if state.pending_switch is not None:
            return _clarify_low_stt(
                event,
                state,
                response_key=ResponseKey.WORKFLOW_SWITCH_CLARIFICATION,
                response_type=ResponseType.CONFIRMATION_CLARIFICATION,
            )
        if confirmation_pending:
            return _clarify_low_stt(
                event,
                state,
                response_key=ResponseKey.CONFIRMATION_CLARIFICATION,
                response_type=ResponseType.CONFIRMATION_CLARIFICATION,
            )
        return _clarify_low_stt(
            event,
            state,
            response_key=ResponseKey.CLARIFICATION,
            response_type=ResponseType.CLARIFICATION,
        )

    if confirmation_pending and event.stt_confidence < MIN_CONFIRMATION_STT_CONFIDENCE:
        response_key = (
            ResponseKey.WORKFLOW_SWITCH_CLARIFICATION
            if state.pending_switch is not None
            else ResponseKey.CONFIRMATION_CLARIFICATION
        )
        return _clarify_low_stt(
            event,
            state,
            response_key=response_key,
            response_type=ResponseType.CONFIRMATION_CLARIFICATION,
        )

    result = await nlu_service.analyze(
        transcript=event.transcript,
        detected_language=event.detected_language,
        state=state,
    )
    decision = route_intent(result, state)
    return handle_route(decision, event, result, state)
