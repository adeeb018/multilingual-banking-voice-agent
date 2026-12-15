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

from app.nlu import nlu_service
from app.handlers.intent_handlers import handle_route
from app.response import ResponseKey, response_service
from app.router.intent_router import route_intent
from app.state.conversation_state import ConversationState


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


async def process_turn(
    event: UserTranscriptEvent,
    state: ConversationState,
) -> AgentResponseEvent:
    """Classify a turn, route deterministically, and invoke a safe placeholder handler."""
    result = await nlu_service.analyze(
        transcript=event.transcript,
        detected_language=event.detected_language,
        state=state,
    )
    decision = route_intent(result, state)
    return handle_route(decision, event, result, state)
