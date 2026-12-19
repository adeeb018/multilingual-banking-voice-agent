"""In-memory state manager for isolated call sessions."""

import asyncio
from collections import OrderedDict
from uuid import UUID

from contracts import AgentResponseEvent

from app.nlu.schemas import Intent
from app.sanitization import extract_card_suffix, sanitize_text
from app.state.conversation_state import ConversationState

MAX_CONVERSATION_EXCHANGES = 6
MAX_DEDUP_MESSAGES = 64


def _redact_history_text(
    text: str,
    *,
    allow_explicit_card_suffix: bool = False,
) -> str:
    """Apply the unified sanitization policy to persisted conversation history."""
    return sanitize_text(
        text,
        allow_explicit_card_suffix=allow_explicit_card_suffix,
        preserve_amounts=True,
    )


def _copy_and_sanitize_state(state: ConversationState) -> ConversationState:
    """Copy state before storage and bound/sanitize its retained history."""
    stored_state = state.model_copy(deep=True)
    recent_exchanges = stored_state.conversation_history[-MAX_CONVERSATION_EXCHANGES:]
    retained_turn_ids = {
        exchange["turn_id"]
        for exchange in recent_exchanges
        if isinstance(exchange.get("turn_id"), str)
    }
    stored_state.card_suffix_turn_ids = [
        turn_id
        for turn_id in stored_state.card_suffix_turn_ids
        if turn_id in retained_turn_ids
    ]
    if stored_state.pending_switch is not None:
        stored_state.pending_switch = stored_state.pending_switch.model_copy(
            update={
                "previous_card_suffix_turn_ids": tuple(
                    turn_id
                    for turn_id in stored_state.pending_switch.previous_card_suffix_turn_ids
                    if turn_id in retained_turn_ids
                )
            }
        )
    if stored_state.saved_workflow is not None:
        stored_state.saved_workflow = stored_state.saved_workflow.model_copy(
            update={
                "previous_card_suffix_turn_ids": tuple(
                    turn_id
                    for turn_id in stored_state.saved_workflow.previous_card_suffix_turn_ids
                    if turn_id in retained_turn_ids
                )
            }
        )
    allowed_suffix_turns = set(stored_state.card_suffix_turn_ids)

    safe_history: list[dict[str, str]] = []
    for exchange in recent_exchanges:
        turn_id = exchange.get("turn_id")
        allow_suffix = bool(turn_id and turn_id in allowed_suffix_turns)
        safe_history.append(
            {
                key: (
                    value
                    if key in {"turn_id", "language"}
                    else _redact_history_text(
                        value,
                        allow_explicit_card_suffix=allow_suffix,
                    )
                )
                for key, value in exchange.items()
            }
        )
    stored_state.conversation_history = safe_history
    return stored_state


class StateManager:
    """Create, retrieve, update, and delete per-call conversation state."""

    def __init__(self) -> None:
        self._states: dict[str, ConversationState] = {}
        self._owners: dict[str, object] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._dedup_responses: dict[str, OrderedDict[tuple[str | None, UUID], AgentResponseEvent]] = {}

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
        self._locks[call_session_id] = asyncio.Lock()
        self._dedup_responses[call_session_id] = OrderedDict()
        return state.model_copy(deep=True)

    def get_lock(
        self,
        call_session_id: str,
        *,
        owner_token: object | None = None,
    ) -> asyncio.Lock | None:
        """Return the per-session asyncio lock if present and owned by caller."""
        if not self._owns(call_session_id, owner_token):
            return None
        return self._locks.get(call_session_id)

    def get_cached_response(
        self,
        call_session_id: str,
        message_id: UUID,
        *,
        event_type: str | None = None,
        owner_token: object | None = None,
    ) -> AgentResponseEvent | None:
        """Return a cached response for a repeated message ID within the session."""
        if not self._owns(call_session_id, owner_token):
            return None
        cache = self._dedup_responses.get(call_session_id)
        cache_key = (event_type, message_id)
        if cache is None or cache_key not in cache:
            return None
        cache.move_to_end(cache_key)
        return cache[cache_key].model_copy(deep=True)

    def cache_response(
        self,
        call_session_id: str,
        message_id: UUID,
        response: AgentResponseEvent,
        *,
        event_type: str | None = None,
        owner_token: object | None = None,
    ) -> bool:
        """Record a sent response in the bounded per-session deduplication cache."""
        if not self._owns(call_session_id, owner_token):
            return False
        cache = self._dedup_responses.setdefault(call_session_id, OrderedDict())
        cache_key = (event_type, message_id)
        cache[cache_key] = response.model_copy(deep=True)
        cache.move_to_end(cache_key)
        while len(cache) > MAX_DEDUP_MESSAGES:
            cache.popitem(last=False)
        return True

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
            self._locks.pop(call_session_id, None)
            self._dedup_responses.pop(call_session_id, None)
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

        if (
            state.current_intent in {Intent.BLOCK_CARD.value, Intent.CARD_CONTROL.value}
            and extract_card_suffix(customer_transcript) is not None
            and turn_id not in state.card_suffix_turn_ids
        ):
            state.card_suffix_turn_ids.append(turn_id)

        exchange: dict[str, str] = {
            "turn_id": turn_id,
            "customer_transcript": customer_transcript,
            "agent_response": agent_response,
            "language": language,
        }
        state.conversation_history.append(exchange)
        return self.update_state(state, owner_token=owner_token)


state_manager = StateManager()
