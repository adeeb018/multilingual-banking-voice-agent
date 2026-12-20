"""Integration tests connecting NLU results, routing, handlers, and state."""

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from contracts import Operation, UserTranscriptEvent

from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    Sentiment,
)
from app.state.conversation_state import ConversationState, PendingAction


def make_event(transcript: str, turn_id: str = "turn-1") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="call-routing",
        turn_id=turn_id,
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
    confidence: float = 0.95,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
    language: str = "en",
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=signal,
    )


def install_results(
    monkeypatch: pytest.MonkeyPatch,
    results: Sequence[NLUResult],
) -> list[tuple[str, str, str | None]]:
    calls: list[tuple[str, str, str | None]] = []
    remaining = iter(results)

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        calls.append((transcript, detected_language, state.current_intent))
        return next(remaining)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)
    return calls


def test_new_block_card_intent_enters_selection_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_results(
        monkeypatch,
        [make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT"))],
    )
    state = ConversationState(call_session_id="call-routing")

    response = asyncio.run(process_turn(make_event("Block my debit card"), state))

    assert len(calls) == 1
    assert response.response_type == "card_selection_required"
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "selecting_card"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_action is None


def test_next_turn_continues_active_workflow_with_contextual_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_results(
        monkeypatch,
        [
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_last4="4821")),
        ],
    )
    state = ConversationState(call_session_id="call-routing")

    first = asyncio.run(process_turn(make_event("Block my debit card"), state))
    second = asyncio.run(
        process_turn(make_event("The one ending in 4821", "turn-2"), state)
    )

    assert first.response_type == "card_selection_required"
    assert second.response_type == "workflow_unavailable"
    assert "No changes have been made" in second.spoken_response
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "awaiting_intent_routing"
    assert state.entities == {"card_type": "DEBIT", "card_last4": "4821"}
    assert len(calls) == 2  # one NLU call per customer transcript


def test_pending_confirmation_is_delegated_and_does_not_authorize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_results(
        monkeypatch,
        [make_result(Intent.CONFIRMATION, signal=ConfirmationSignal.YES)],
    )
    state = ConversationState(
        call_session_id="call-routing",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
        ),
    )

    response = asyncio.run(process_turn(make_event("Yes"), state))

    assert response.response_type == "confirmation_received"
    assert "no card action has been executed" in response.spoken_response
    assert state.pending_action is None
    assert state.current_intent is None
    assert state.current_step == "confirmation_received_pending_section_c"


def test_confident_different_intent_prompts_to_switch_without_losing_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_results(monkeypatch, [make_result(Intent.PERSONAL_BANKING_QUERY)])
    state = ConversationState(
        call_session_id="call-routing",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )

    response = asyncio.run(process_turn(make_event("What is my balance?"), state))

    assert response.response_type == "workflow_switch_confirmation"
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "awaiting_workflow_switch_confirmation"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_switch is not None
    assert state.pending_switch.target_intent == Intent.PERSONAL_BANKING_QUERY


def test_cancellation_resets_local_workflow_without_claiming_external_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_results(monkeypatch, [make_result(Intent.CANCELLATION)])
    state = ConversationState(
        call_session_id="call-routing",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        entities={"card_type": "DEBIT"},
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
        ),
    )

    response = asyncio.run(process_turn(make_event("Cancel"), state))

    assert response.response_type == "cancelled"
    assert "banking service" in response.spoken_response
    assert state.current_intent is None
    assert state.current_step == "awaiting_transcript"
    assert state.entities == {}
    assert state.pending_action is None


@pytest.mark.parametrize(
    ("language", "expected_fragment"),
    [
        ("en", "Welcome to AU Small Finance Bank. I'm Shreya."),
        ("ml", "ശ്രേയ"),
        ("hi", "श्रेया"),
        ("hinglish", "Shreya"),
    ],
)
def test_process_turn_returns_localized_response_for_nlu_language(
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    expected_fragment: str,
) -> None:
    install_results(
        monkeypatch,
        [make_result(Intent.GREETING, language=language)],
    )
    state = ConversationState(call_session_id="call-routing")

    response = asyncio.run(process_turn(make_event("Hello"), state))

    assert response.response_language == language
    assert expected_fragment in response.spoken_response
    assert response.response_type == "greeting"
    assert state.current_language == language


def test_yes_accepts_switch_and_resets_old_entities(monkeypatch: pytest.MonkeyPatch) -> None:
    install_results(
        monkeypatch,
        [
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_result(Intent.PERSONAL_BANKING_QUERY),
            make_result(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
        ],
    )
    state = ConversationState(call_session_id="call-routing")

    asyncio.run(process_turn(make_event("I want to block my debit card"), state))
    asyncio.run(process_turn(make_event("What is my account balance?", "turn-2"), state))
    response = asyncio.run(process_turn(make_event("Yes", "turn-3"), state))

    assert response.response_type == "personal_banking_query"
    assert state.current_intent is None
    assert state.current_step == "completed"
    assert state.pending_switch is None
    assert state.entities == {}


def test_no_rejects_switch_and_restores_previous_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    install_results(
        monkeypatch,
        [
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_result(Intent.PERSONAL_BANKING_QUERY),
            make_result(Intent.CONFIRMATION, signal=ConfirmationSignal.NO),
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_last4="1234")),
        ],
    )
    state = ConversationState(call_session_id="call-routing")

    asyncio.run(process_turn(make_event("I want to block my debit card"), state))
    asyncio.run(process_turn(make_event("What is my account balance?", "turn-2"), state))
    response = asyncio.run(process_turn(make_event("No", "turn-3"), state))

    assert response.response_type == "card_selection_required"
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "selecting_card"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_switch is None

    response = asyncio.run(process_turn(make_event("1234", "turn-4"), state))

    assert response.response_type != "missing_information"
    assert state.current_intent == "BLOCK_CARD"
    assert state.entities == {"card_type": "DEBIT", "card_last4": "1234"}


@pytest.mark.parametrize(
    ("transcript", "signal", "expected_intent"),
    [
        ("I'm not sure", ConfirmationSignal.UNCLEAR, Intent.CONFIRMATION),
        ("I don't understand", ConfirmationSignal.NOT_APPLICABLE, Intent.UNKNOWN),
    ],
)
def test_unclear_or_unknown_retains_pending_switch(
    monkeypatch: pytest.MonkeyPatch,
    transcript: str,
    signal: ConfirmationSignal,
    expected_intent: Intent,
) -> None:
    install_results(
        monkeypatch,
        [
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_result(Intent.PERSONAL_BANKING_QUERY),
            make_result(expected_intent, signal=signal),
        ],
    )
    state = ConversationState(call_session_id="call-routing")

    asyncio.run(process_turn(make_event("I want to block my debit card"), state))
    asyncio.run(process_turn(make_event("What is my account balance?", "turn-2"), state))
    response = asyncio.run(process_turn(make_event(transcript, "turn-3"), state))

    assert response.response_type == "confirmation_clarification"
    assert state.pending_switch is not None
    assert state.current_intent == "BLOCK_CARD"


def test_cancellation_during_switch_restores_previous_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    install_results(
        monkeypatch,
        [
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_result(Intent.PERSONAL_BANKING_QUERY),
            make_result(Intent.CANCELLATION),
        ],
    )
    state = ConversationState(call_session_id="call-routing")

    asyncio.run(process_turn(make_event("I want to block my debit card"), state))
    asyncio.run(process_turn(make_event("What is my account balance?", "turn-2"), state))
    response = asyncio.run(process_turn(make_event("Cancel", "turn-3"), state))

    assert response.response_type == "card_selection_required"
    assert state.pending_switch is None
    assert state.current_intent == "BLOCK_CARD"
    assert state.entities == {"card_type": "DEBIT"}


def test_completed_kb_request_is_not_retained_as_active_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    install_results(
        monkeypatch,
        [make_result(Intent.KB_QUERY), make_result(Intent.KB_QUERY)],
    )
    state = ConversationState(call_session_id="call-routing")

    first = asyncio.run(process_turn(make_event("Tell me about fixed deposits"), state))
    assert first.response_type == "kb_query"
    assert state.current_intent is None
    assert state.current_step == "completed"
    assert state.pending_switch is None

    second = asyncio.run(process_turn(make_event("What is a savings account?", "turn-2"), state))
    assert second.response_type == "kb_query"
    assert state.current_intent is None
    assert state.pending_switch is None


@pytest.mark.parametrize(
    ("transcript", "language"),
    [
        ("The one ending in 4821", "en"),
        ("4821 wala debit card", "hinglish"),
        ("अंतिम चार अंक 4821 वाला कार्ड", "hi"),
        ("അവസാന നാല് അക്കം 4821 കാർഡ്", "ml"),
    ],
)
def test_block_card_deterministically_extracts_multilingual_card_suffix(
    monkeypatch: pytest.MonkeyPatch,
    transcript: str,
    language: str,
) -> None:
    install_results(
        monkeypatch,
        [
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT"), language=language),
            # Even if NLU omits card_last4, deterministic extraction populates it.
            make_result(Intent.BLOCK_CARD, entities=NLUEntities(), language=language),
        ],
    )
    state = ConversationState(call_session_id="call-routing")

    asyncio.run(process_turn(make_event("Block my debit card"), state))
    asyncio.run(process_turn(make_event(transcript, "turn-2"), state))

    assert state.entities["card_last4"] == "4821"


def test_ambiguous_four_digits_during_card_selection_clarifies_without_calling_provider() -> None:
    class FailingProvider:
        async def generate_json(self, nlu_input: object) -> str:
            raise AssertionError("Provider must not receive ambiguous bare 4-digit input")

    from app.nlu.service import NLUService

    state = ConversationState(
        call_session_id="call-ambig",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )
    real_nlu = NLUService(provider_client=FailingProvider())
    result = asyncio.run(real_nlu.analyze("4821", "en", state))

    assert result.intent == Intent.UNKNOWN
    assert result.entities.card_last4 is None

    from app.handlers.intent_handlers import handle_route
    from app.router.intent_router import route_intent

    decision = route_intent(result, state)
    response = handle_route(decision, make_event("4821"), result, state)
    assert response.response_type == "workflow_unavailable"
    assert state.entities["card_last4"] == "4821"


def test_pin_entered_during_card_selection_returns_security_warning_and_redacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.nlu.service import NLUService

    captured: list[str] = []

    class SpyProvider:
        async def generate_json(self, nlu_input: object) -> str:
            captured.append(nlu_input.transcript)
            return make_result(Intent.UNKNOWN).model_dump_json()

    spy = NLUService(provider_client=SpyProvider())
    monkeypatch.setattr(nlu_service, "_provider_client", spy._provider_client)

    state = ConversationState(
        call_session_id="call-pin-selecting",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )

    response = asyncio.run(process_turn(make_event("My PIN is 4321"), state))

    assert captured == ["My [REDACTED]"]
    assert "4321" not in captured[0]
    assert response.response_type == "missing_information"
    assert "never share your PIN" in response.spoken_response
    assert "card_last4" not in state.entities


def test_money_transfer_remains_unsupported_other_banking_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.nlu.service import NLUService

    captured: list[str] = []

    class SpyProvider:
        async def generate_json(self, nlu_input: object) -> str:
            captured.append(nlu_input.transcript)
            return make_result(
                Intent.OTHER_BANKING_ACTION,
                entities=NLUEntities(amount=2000.0, currency="INR"),
            ).model_dump_json()

    spy = NLUService(provider_client=SpyProvider())
    monkeypatch.setattr(nlu_service, "_provider_client", spy._provider_client)

    state = ConversationState(call_session_id="call-transfer")
    response = asyncio.run(process_turn(make_event("Transfer 2000 INR to my friend"), state))

    assert "2000" in captured[0]
    assert response.decision == "other_banking_action"
    assert response.response_type == "other_banking_action"
    assert "isn't available" in response.spoken_response
    assert state.current_intent is None
    assert state.pending_action is None
