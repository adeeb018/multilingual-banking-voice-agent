"""Deterministic conversation logic, independent of the API transport."""

from app.schemas import AgentResponseEvent, UserTranscriptEvent
from app.state.conversation_state import ConversationState

_CLARIFICATION_RESPONSE = (
    "Could you please clarify how I can help you with your banking request?"
)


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


def process_turn(
    event: UserTranscriptEvent,
    state: ConversationState,
) -> AgentResponseEvent:
    """Update per-call context and return the current deterministic clarification."""
    state.current_language = event.detected_language
    state.current_step = "clarification"

    return AgentResponseEvent(
        event="agent_response",
        call_session_id=event.call_session_id,
        turn_id=event.turn_id,
        spoken_response=_CLARIFICATION_RESPONSE,
        response_language="en",
        decision="clarify",
        response_type="clarification",
    )
