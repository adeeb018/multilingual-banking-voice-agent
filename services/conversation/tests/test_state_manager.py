"""Unit tests for isolated, bounded in-memory conversation state."""

from app.nlu.schemas import Intent
from app.state.conversation_state import ConversationState, PendingWorkflowSwitch
from app.state.manager import MAX_CONVERSATION_EXCHANGES, StateManager


def test_create_state_uses_sensible_defaults() -> None:
    manager = StateManager()

    state = manager.create_state("call-123")

    assert state.call_session_id == "call-123"
    assert state.current_language == "en"
    assert state.conversation_history == []
    assert state.current_intent is None
    assert state.current_step == "awaiting_transcript"
    assert state.entities == {}
    assert state.auth_status == "not_started"
    assert state.pending_action is None
    assert state.failed_turns == 0
    assert state.pending_switch is None


def test_retrieve_existing_state() -> None:
    manager = StateManager()
    manager.create_state("call-123")

    state = manager.get_state("call-123")

    assert state is not None
    assert state.call_session_id == "call-123"


def test_update_existing_state() -> None:
    manager = StateManager()
    state = manager.create_state("call-123")
    state.current_language = "es"
    state.current_intent = "greeting"

    assert manager.update_state(state)
    updated_state = manager.get_state("call-123")

    assert updated_state is not None
    assert updated_state.current_language == "es"
    assert updated_state.current_intent == "greeting"


def test_delete_state() -> None:
    manager = StateManager()
    manager.create_state("call-123")

    assert manager.delete_state("call-123")
    assert manager.get_state("call-123") is None
    assert not manager.delete_state("call-123")


def test_two_sessions_remain_isolated() -> None:
    manager = StateManager()
    first = manager.create_state("call-123")
    second = manager.create_state("call-456")
    first.current_language = "es"
    first.entities["topic"] = "cards"
    manager.update_state(first)

    stored_first = manager.get_state("call-123")
    stored_second = manager.get_state("call-456")

    assert stored_first is not None
    assert stored_first.current_language == "es"
    assert stored_first.entities == {"topic": "cards"}
    assert stored_second is not None
    assert stored_second.current_language == "en"
    assert stored_second.entities == {}


def test_state_and_nested_fields_are_not_shared() -> None:
    manager = StateManager()
    first = manager.create_state("call-123")
    second = manager.create_state("call-456")

    first.conversation_history.append({"turn_id": "one"})
    first.entities["account"] = "masked"
    retrieved = manager.get_state("call-123")
    assert retrieved is not None
    retrieved.entities["mutated_copy"] = "yes"

    assert second.conversation_history == []
    assert second.entities == {}
    saved_first = manager.get_state("call-123")
    assert saved_first is not None
    assert saved_first.entities == {}


def test_history_is_limited_and_sensitive_numbers_are_redacted() -> None:
    manager = StateManager()
    state = manager.create_state("call-123")
    for index in range(MAX_CONVERSATION_EXCHANGES + 2):
        state.conversation_history.append(
            {
                "turn_id": str(index),
                "customer_transcript": f"My OTP is 123456, card 4111 1111 1111 1111, turn {index}",
                "agent_response": "Please do not share credentials.",
                "language": "en",
            }
        )

    assert manager.update_state(state)
    saved = manager.get_state("call-123")

    assert saved is not None
    assert len(saved.conversation_history) == MAX_CONVERSATION_EXCHANGES
    assert saved.conversation_history[0]["turn_id"] == "2"
    for exchange in saved.conversation_history:
        assert "123456" not in exchange["customer_transcript"]
        assert "4111 1111 1111 1111" not in exchange["customer_transcript"]
        assert "[REDACTED]" in exchange["customer_transcript"]


def test_update_missing_state_returns_false() -> None:
    manager = StateManager()

    assert not manager.update_state(ConversationState(call_session_id="missing"))


def test_pending_switch_is_preserved_and_isolated_between_sessions() -> None:
    manager = StateManager()
    first = manager.create_state("call-123")
    second = manager.create_state("call-456")

    first.pending_switch = PendingWorkflowSwitch(
        target_intent=Intent.PERSONAL_BANKING_QUERY,
        previous_intent=Intent.BLOCK_CARD,
        previous_step="selecting_card",
        previous_entities={"card_type": "DEBIT"},
    )
    assert manager.update_state(first)

    stored_first = manager.get_state("call-123")
    stored_second = manager.get_state("call-456")

    assert stored_first is not None
    assert stored_first.pending_switch is not None
    assert stored_first.pending_switch.target_intent == Intent.PERSONAL_BANKING_QUERY
    assert stored_first.pending_switch.previous_entities == {"card_type": "DEBIT"}
    assert stored_second is not None
    assert stored_second.pending_switch is None


def test_state_manager_uses_unified_sanitization_for_amounts_credentials_and_card_suffixes() -> None:
    manager = StateManager()
    state = manager.create_state("call-sanitization")
    assert state is not None

    # Turn 1: financial amount preserved, credential & account number redacted.
    state.current_intent = "OTHER_BANKING_ACTION"
    assert manager.record_exchange(
        state,
        turn_id="t1",
        customer_transcript="Transfer ₹25,000 from account 123456789012, my PIN is 4321",
        agent_response="That service isn't available right now.",
        language="en",
    )

    # Turn 2: explicit card suffix during BLOCK_CARD is preserved, ambiguous bare 4 digits are not.
    state.current_intent = "BLOCK_CARD"
    state.current_step = "selecting_card"
    assert manager.record_exchange(
        state,
        turn_id="t2",
        customer_transcript="4821",
        agent_response="Please clarify.",
        language="en",
    )
    assert manager.record_exchange(
        state,
        turn_id="t3",
        customer_transcript="4821 wala debit card",
        agent_response="Got it.",
        language="en",
    )

    saved = manager.get_state("call-sanitization")
    assert saved is not None
    assert "₹25,000" in saved.conversation_history[0]["customer_transcript"]
    assert "123456789012" not in saved.conversation_history[0]["customer_transcript"]
    assert "4321" not in saved.conversation_history[0]["customer_transcript"]
    assert saved.conversation_history[1]["customer_transcript"] == "[REDACTED]"
    assert saved.conversation_history[2]["customer_transcript"] == "4821 wala debit card"
    assert saved.card_suffix_turn_ids == ["t3"]
