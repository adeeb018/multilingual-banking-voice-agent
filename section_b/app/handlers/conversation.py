"""Deterministic conversation logic, independent of the API transport."""

import re

from app.schemas import AgentResponseEvent, UserTranscriptEvent

# _GREETING_PATTERN = re.compile(
#     r"(?<!\w)(?:hello|hi|hey|good morning|good afternoon|good evening|"
#     r"greetings|hola|buenos días|buenas tardes|buenas noches|bonjour|salut|"
#     r"bonsoir|ciao|olá|bom dia|добрый день|здравствуйте|नमस्ते|مرحبا|"
#     r"السلام عليكم)(?!\w)",
#     flags=re.IGNORECASE,
# )

_GREETING_RESPONSE = "Hello! How can I help you today?"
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


def process_turn(event: UserTranscriptEvent) -> AgentResponseEvent:
    """Return a deterministic greeting or clarification for a transcript."""
    

    return AgentResponseEvent(
        event="agent_response",
        call_session_id=event.call_session_id,
        turn_id=event.turn_id,
        spoken_response=_CLARIFICATION_RESPONSE,
        response_language="en",
        decision="clarify",
        response_type="clarification",
    )
