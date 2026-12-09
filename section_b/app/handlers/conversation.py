"""Deterministic conversation logic, independent of the API transport."""

from app.schemas import AgentResponseEvent, UserTranscriptEvent
from app.nlu import nlu_service
from app.handlers.intent_handlers import handle_route
from app.router.intent_router import route_intent
from app.state.conversation_state import ConversationState


def create_initial_greeting(
    call_session_id: str,
) -> AgentResponseEvent:
    return AgentResponseEvent(
        event="agent_response",
        call_session_id=call_session_id,
        turn_id="initial",
        spoken_response="Welcome to AU Bank. How can I help you today?",
        response_language="en",
        decision="greeting",
        response_type="greeting",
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
