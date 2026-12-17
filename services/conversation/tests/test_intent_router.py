"""Unit tests for routing priority and active workflow detection."""

import pytest
from contracts import Operation

from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUResult,
    Sentiment,
)
from app.router.intent_router import (
    MIN_INTENT_CONFIDENCE,
    RouteTarget,
    route_intent,
)
from app.state.conversation_state import ConversationState, PendingAction, PendingWorkflowSwitch


def make_pending_action() -> PendingAction:
    return PendingAction(
        action_id="AC-1",
        confirmation_token="tok-1",
        operation=Operation.REQUEST_CARD_BLOCK,
    )


def make_result(
    intent: Intent,
    *,
    confidence: float = 0.9,
    confirmation: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        language="en",
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=confirmation,
    )


def active_card_state(**overrides: object) -> ConversationState:
    state_fields: dict[str, object] = {
        "call_session_id": "call-1",
        "current_intent": "BLOCK_CARD",
        "current_step": "selecting_card",
    }
    state_fields.update(overrides)
    return ConversationState.model_validate(state_fields)


def test_human_transfer_has_highest_priority_even_during_pending_confirmation() -> None:
    state = active_card_state(
        current_step="awaiting_confirmation",
        pending_action=make_pending_action(),
    )

    decision = route_intent(make_result(Intent.HUMAN_TRANSFER, confidence=0.1), state)

    assert decision.target == RouteTarget.HUMAN_TRANSFER


def test_explicit_cancellation_precedes_pending_confirmation() -> None:
    state = active_card_state(
        current_step="awaiting_confirmation",
        pending_action=make_pending_action(),
    )

    decision = route_intent(make_result(Intent.CANCELLATION, confidence=0.2), state)

    assert decision.target == RouteTarget.CANCEL_WORKFLOW
    assert decision.workflow_intent == Intent.BLOCK_CARD


def test_pending_confirmation_is_delegated_to_active_workflow() -> None:
    state = active_card_state(
        current_step="awaiting_confirmation",
        pending_action=make_pending_action(),
    )

    decision = route_intent(
        make_result(Intent.CONFIRMATION, confidence=0.2, confirmation=ConfirmationSignal.YES),
        state,
    )

    assert decision.target == RouteTarget.CONTINUE_WORKFLOW
    assert decision.workflow_intent == Intent.BLOCK_CARD


def test_active_workflow_precedes_low_confidence_threshold() -> None:
    decision = route_intent(
        make_result(Intent.UNKNOWN, confidence=MIN_INTENT_CONFIDENCE - 0.1),
        active_card_state(),
    )

    assert decision.target == RouteTarget.CONTINUE_WORKFLOW
    assert decision.workflow_intent == Intent.BLOCK_CARD


def test_low_confidence_competing_intent_keeps_current_workflow() -> None:
    decision = route_intent(
        make_result(Intent.PERSONAL_BANKING_QUERY, confidence=0.2),
        active_card_state(),
    )

    assert decision.target == RouteTarget.CONTINUE_WORKFLOW
    assert decision.workflow_intent == Intent.BLOCK_CARD


def test_confident_different_intent_prompts_before_switching() -> None:
    decision = route_intent(
        make_result(Intent.PERSONAL_BANKING_QUERY),
        active_card_state(),
    )

    assert decision.target == RouteTarget.SWITCH_WORKFLOW_CONFIRMATION
    assert decision.workflow_intent == Intent.BLOCK_CARD


@pytest.mark.parametrize(
    ("intent", "target"),
    [
        (Intent.GREETING, RouteTarget.GREETING),
        (Intent.KB_QUERY, RouteTarget.KB_QUERY),
        (Intent.PERSONAL_BANKING_QUERY, RouteTarget.PERSONAL_BANKING_QUERY),
        (Intent.BLOCK_CARD, RouteTarget.BLOCK_CARD),
        (Intent.OTHER_BANKING_ACTION, RouteTarget.OTHER_BANKING_ACTION),
        (Intent.UNKNOWN, RouteTarget.CLARIFICATION),
        (Intent.CONFIRMATION, RouteTarget.CLARIFICATION),
    ],
)
def test_confident_new_intents_map_to_targets(intent: Intent, target: RouteTarget) -> None:
    state = ConversationState(call_session_id="call-1")

    assert route_intent(make_result(intent), state).target == target


def test_unknown_or_low_confidence_intent_is_safe() -> None:
    state = ConversationState(call_session_id="call-1")

    decision = route_intent(make_result(Intent.BLOCK_CARD, confidence=0.1), state)

    assert decision.target == RouteTarget.LOW_CONFIDENCE


def test_pending_switch_confirmation_takes_precedence_over_old_workflow() -> None:
    state = active_card_state(
        current_step="awaiting_workflow_switch_confirmation",
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.PERSONAL_BANKING_QUERY,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="selecting_card",
            previous_entities={"card_type": "DEBIT"},
        ),
    )

    decision = route_intent(
        make_result(Intent.CONFIRMATION, confirmation=ConfirmationSignal.YES),
        state,
    )

    assert decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION


def test_pending_action_prevents_new_switch_and_is_preserved() -> None:
    state = active_card_state(
        current_step="awaiting_confirmation",
        pending_action=make_pending_action(),
    )

    decision = route_intent(make_result(Intent.PERSONAL_BANKING_QUERY), state)

    assert decision.target == RouteTarget.CONTINUE_WORKFLOW
    assert state.pending_action is not None
