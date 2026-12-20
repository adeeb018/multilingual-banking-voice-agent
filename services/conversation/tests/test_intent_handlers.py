"""Unit tests for local-only deterministic intent handlers."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from contracts import Decision, Operation, ResponseType, UserTranscriptEvent

from app.handlers.intent_handlers import (
    _DECISION_BY_RESPONSE_TYPE,
    handle_route,
)
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    Sentiment,
)
from app.router.intent_router import RouteDecision, RouteTarget
from app.state.conversation_state import ConversationState, PendingAction


def make_pending_action(
    operation: Operation = Operation.REQUEST_CARD_BLOCK,
) -> PendingAction:
    return PendingAction(
        action_id="AC-1",
        confirmation_token="tok-1",
        operation=operation,
    )


@pytest.mark.parametrize(
    ("response_type", "decision"),
    [
        (ResponseType.GREETING, Decision.GREETING),
        (ResponseType.HUMAN_TRANSFER, Decision.HUMAN_TRANSFER),
        (ResponseType.CANCELLED, Decision.CANCELLED),
        (ResponseType.CLARIFICATION, Decision.CLARIFY),
        (ResponseType.WORKFLOW_SWITCH_CONFIRMATION, Decision.CLARIFY),
        (ResponseType.CONFIRMATION_RECEIVED, Decision.CONFIRMATION_RECEIVED),
        (ResponseType.CONFIRMATION_CLARIFICATION, Decision.CLARIFY),
        (ResponseType.MISSING_INFORMATION, Decision.CLARIFY),
        (ResponseType.VERIFICATION_REQUIRED, Decision.CLARIFY),
        (ResponseType.WORKFLOW_UNAVAILABLE, Decision.WORKFLOW_UNAVAILABLE),
        (ResponseType.KB_QUERY, Decision.KB_QUERY),
        (ResponseType.PERSONAL_BANKING_QUERY, Decision.PERSONAL_BANKING_QUERY),
        (ResponseType.OTHER_BANKING_ACTION, Decision.OTHER_BANKING_ACTION),
    ],
)
def test_every_response_type_has_its_intended_decision(
    response_type: ResponseType,
    decision: Decision,
) -> None:
    assert _DECISION_BY_RESPONSE_TYPE[response_type] is decision


def test_decision_mapping_covers_every_response_type() -> None:
    assert set(_DECISION_BY_RESPONSE_TYPE) == set(ResponseType)


def make_event(transcript: str = "Please help") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="call-1",
        turn_id="turn-1",
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.98,
        detected_language="en",
        barge_in=False,
    )


def make_result(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
    language: str = "en",
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=signal,
    )


def test_block_card_handler_requests_missing_information_without_action() -> None:
    state = ConversationState(call_session_id="call-1")
    result = make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT"))
    decision = RouteDecision(
        target=RouteTarget.BLOCK_CARD,
        intent=Intent.BLOCK_CARD,
        reason="test",
    )

    response = handle_route(decision, make_event("Block my debit card"), result, state)

    assert response.response_type == "card_selection_required"
    assert "last four digits" in response.spoken_response
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "selecting_card"
    assert state.pending_action is None


def test_active_block_card_handler_merges_context_and_does_not_execute() -> None:
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )
    decision = RouteDecision(
        target=RouteTarget.CONTINUE_WORKFLOW,
        intent=Intent.BLOCK_CARD,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event("The one ending in 4821"),
        make_result(
            Intent.BLOCK_CARD,
            entities=NLUEntities(card_last4="4821"),
        ),
        state,
    )

    assert response.response_type == "workflow_unavailable"
    assert "No changes have been made" in response.spoken_response
    assert state.entities == {"card_type": "DEBIT", "card_last4": "4821"}
    assert state.pending_action is None


def test_yes_confirmation_is_handled_by_active_workflow_not_authorized() -> None:
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        pending_action=make_pending_action(),
    )
    decision = RouteDecision(
        target=RouteTarget.CONTINUE_WORKFLOW,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event("Yes"),
        make_result(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
        state,
    )

    assert response.response_type == "confirmation_received"
    assert "no card action has been executed" in response.spoken_response
    assert state.pending_action is None
    assert state.current_intent is None
    assert state.current_step == "confirmation_received_pending_section_c"


def test_confirmation_no_clears_only_local_state_with_section_c_warning() -> None:
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        entities={"card_type": "DEBIT"},
        pending_action=make_pending_action(),
    )
    decision = RouteDecision(
        target=RouteTarget.CONTINUE_WORKFLOW,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event("No"),
        make_result(Intent.CONFIRMATION, signal=ConfirmationSignal.NO),
        state,
    )

    assert response.response_type == "cancelled"
    assert "banking service" in response.spoken_response
    assert state.current_intent is None
    assert state.current_step == "awaiting_transcript"
    assert state.entities == {}
    assert state.pending_action is None


def test_explicit_cancellation_resets_local_workflow_only() -> None:
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
        pending_action=make_pending_action(),
    )
    decision = RouteDecision(
        target=RouteTarget.CANCEL_WORKFLOW,
        intent=Intent.CANCELLATION,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event("Cancel"),
        make_result(Intent.CANCELLATION),
        state,
    )

    assert response.response_type == "cancelled"
    assert state.current_intent is None
    assert state.current_step == "awaiting_transcript"
    assert state.entities == {}
    assert state.pending_action is None


def test_confident_competing_intent_asks_before_switching_and_preserves_state() -> None:
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )
    decision = RouteDecision(
        target=RouteTarget.SWITCH_WORKFLOW_CONFIRMATION,
        intent=Intent.PERSONAL_BANKING_QUERY,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event("What is my balance?"),
        make_result(Intent.PERSONAL_BANKING_QUERY),
        state,
    )

    assert response.response_type == "workflow_switch_confirmation"
    assert "trying to block your debit card" in response.spoken_response
    assert "check your account details" in response.spoken_response
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "awaiting_workflow_switch_confirmation"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_switch is not None
    assert state.pending_switch.target_intent == Intent.PERSONAL_BANKING_QUERY


def test_human_transfer_is_placeholder_without_state_reset() -> None:
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    decision = RouteDecision(
        target=RouteTarget.HUMAN_TRANSFER,
        intent=Intent.HUMAN_TRANSFER,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event("Talk to a person"),
        make_result(Intent.HUMAN_TRANSFER),
        state,
    )

    assert response.response_type == "human_transfer"
    assert "not connected" in response.spoken_response
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "selecting_card"


@pytest.mark.parametrize(
    ("language", "expected_fragment"),
    [
        ("en", "Welcome to AU Small Finance Bank. I'm Shreya."),
        ("ml", "ശ്രേയ"),
        ("hi", "श्रेया"),
        ("hinglish", "Shreya"),
    ],
)
def test_handler_uses_nlu_language_and_reports_actual_response_language(
    language: str,
    expected_fragment: str,
) -> None:
    state = ConversationState(call_session_id="call-1")
    decision = RouteDecision(
        target=RouteTarget.GREETING,
        intent=Intent.GREETING,
        reason="test",
    )

    response = handle_route(
        decision,
        make_event(),
        make_result(Intent.GREETING, language=language),
        state,
    )

    assert response.response_language == language
    assert expected_fragment in response.spoken_response
    assert state.current_language == language


@pytest.mark.parametrize(
    ("nlu_language", "detected_language", "expected_language", "expected_fragment"),
    [
        ("unsupported", "hi", "hi", "श्रेया"),
        (None, "hinglish", "hinglish", "Shreya"),
        ("unsupported", "also-unsupported", "en", "Welcome to AU Small Finance Bank. I'm Shreya."),
    ],
)
def test_invalid_nlu_language_falls_back_to_detected_then_english(
    nlu_language: str | None,
    detected_language: str,
    expected_language: str,
    expected_fragment: str,
) -> None:
    state = ConversationState(call_session_id="call-1")
    result = make_result(Intent.GREETING)
    # Construct with an invalid/missing language to verify defensive boundary
    # behavior even though normal NLU output validation requires a nonempty string.
    result = NLUResult.model_construct(
        intent=result.intent,
        entities=NLUEntities(),
        language=nlu_language,
        sentiment=result.sentiment,
        confidence=result.confidence,
        confirmation_signal=result.confirmation_signal,
    )
    event = make_event()
    event = event.model_copy(update={"detected_language": detected_language})
    decision = RouteDecision(
        target=RouteTarget.GREETING,
        intent=Intent.GREETING,
        reason="test",
    )

    response = handle_route(decision, event, result, state)

    assert response.response_language == expected_language
    assert expected_fragment in response.spoken_response
    assert state.current_language == expected_language
