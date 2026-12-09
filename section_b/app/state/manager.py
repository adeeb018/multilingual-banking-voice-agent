"""In-memory state manager for isolated call sessions."""

import re

from app.state.conversation_state import ConversationState

MAX_CONVERSATION_EXCHANGES = 6

# History is deliberately privacy-preserving: redact credential-labeled values
# and any numeric sequence of 3-19 digits, including space/dash separated card
# numbers. This may also redact ordinary numbers in transcripts.
_CREDENTIAL_VALUE_PATTERN = re.compile(
    r"\b(?:pin|otp|cvv|cvc|security code|one[- ]time (?:password|code))\b"
    r"\s*(?:is|:|=|of)?\s*(?:\d[\d -]{1,14}\d|\d{1,8})",
    flags=re.IGNORECASE,
)
_NUMERIC_SEQUENCE_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){2,18}\d(?!\d)")
_REDACTED = "[REDACTED]"


def _redact_history_text(text: str) -> str:
    """Remove credential values and card-like numeric sequences from text."""
    text = _CREDENTIAL_VALUE_PATTERN.sub(_REDACTED, text)
    return _NUMERIC_SEQUENCE_PATTERN.sub(_REDACTED, text)


def _copy_and_sanitize_state(state: ConversationState) -> ConversationState:
    """Copy state before storage and bound/sanitize its retained history."""
    stored_state = state.model_copy(deep=True)
    safe_history: list[dict[str, str]] = []
    for exchange in stored_state.conversation_history:
        safe_history.append(
            {
                key: (
                    value
                    if key in {"turn_id", "language"}
                    else _redact_history_text(value)
                )
                for key, value in exchange.items()
            }
        )
    stored_state.conversation_history = safe_history[-MAX_CONVERSATION_EXCHANGES:]
    return stored_state


class StateManager:
    """Create, retrieve, update, and delete per-call conversation state."""

    def __init__(self) -> None:
        self._states: dict[str, ConversationState] = {}
        self._owners: dict[str, object] = {}

    def create_state(
        self,
        call_session_id: str,
        *,
        owner_token: object | None = None,
    ) -> ConversationState | None:
        """Create state unless the call ID is already active; never replace it."""
        if call_session_id in self._states:
            return None

        state = ConversationState(call_session_id=call_session_id)
        self._states[call_session_id] = _copy_and_sanitize_state(state)
        self._owners[call_session_id] = owner_token if owner_token is not None else object()
        return state.model_copy(deep=True)

    def get_state(
        self,
        call_session_id: str,
        *,
        owner_token: object | None = None,
    ) -> ConversationState | None:
        """Return a state copy if present and, when provided, owned by caller."""
        if not self._owns(call_session_id, owner_token):
            return None
        state = self._states.get(call_session_id)
        return state.model_copy(deep=True) if state is not None else None

    def update_state(
        self,
        state: ConversationState,
        *,
        owner_token: object | None = None,
    ) -> bool:
        """Update existing state if present and, when provided, owned by caller."""
        if not self._owns(state.call_session_id, owner_token):
            return False
        self._states[state.call_session_id] = _copy_and_sanitize_state(state)
        return True

    def delete_state(
        self,
        call_session_id: str,
        *,
        owner_token: object | None = None,
    ) -> bool:
        """Delete state if present and, when provided, owned by caller."""
        if not self._owns(call_session_id, owner_token):
            return False
        existed = self._states.pop(call_session_id, None) is not None
        if existed:
            self._owners.pop(call_session_id, None)
        return existed

    def _owns(self, call_session_id: str, owner_token: object | None) -> bool:
        """Check session existence and optional connection ownership."""
        if call_session_id not in self._states:
            return False
        return owner_token is None or self._owners.get(call_session_id) is owner_token

    def record_exchange(
        self,
        state: ConversationState,
        *,
        turn_id: str,
        customer_transcript: str,
        agent_response: str,
        language: str,
        owner_token: object | None = None,
    ) -> bool:
        """Append a sanitized exchange and retain only the most recent turns."""
        if not self._owns(state.call_session_id, owner_token):
            return False

        exchange: dict[str, str] = {
            "turn_id": turn_id,
            "customer_transcript": customer_transcript,
            "agent_response": agent_response,
            "language": language,
        }
        state.conversation_history.append(exchange)
        return self.update_state(state, owner_token=owner_token)


state_manager = StateManager()
