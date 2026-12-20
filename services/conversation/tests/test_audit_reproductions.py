"""Regression verification tests for Section B state, routing, and WebSocket reliability."""

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient

from contracts import AgentResponseEvent, Operation, UserTranscriptEvent

from app.handlers import intent_handlers as intent_handlers_module
from app.handlers.conversation import process_turn
from app.main import app
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    Sentiment,
)
from app.nlu.service import NLUService, _sanitize_for_model
from app.state import state_manager
from app.state.conversation_state import ConversationState, PendingAction
from app.state.manager import MAX_DEDUP_MESSAGES, StateManager


def make_transcript_event(
    *,
    call_session_id: str = "audit-call",
    turn_id: str = "turn-1",
    transcript: str = "Hello",
    detected_language: str = "en",
    stt_confidence: float = 0.98,
    barge_in: bool = False,
    message_id: str | None = None,
) -> dict[str, Any]:
    return {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": message_id or str(uuid4()),
        "call_session_id": call_session_id,
        "turn_id": turn_id,
        "occurred_at": datetime.now(UTC).isoformat(),
        "transcript": transcript,
        "stt_confidence": stt_confidence,
        "detected_language": detected_language,
        "barge_in": barge_in,
    }


def to_user_event(
    call_session_id: str,
    turn_id: str,
    transcript: str,
    *,
    stt_confidence: float = 0.98,
    barge_in: bool = False,
) -> UserTranscriptEvent:
    return UserTranscriptEvent.model_validate(
        make_transcript_event(
            call_session_id=call_session_id,
            turn_id=turn_id,
            transcript=transcript,
            stt_confidence=stt_confidence,
            barge_in=barge_in,
        )
    )


def make_nlu_result(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
    confidence: float = 0.95,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=signal,
    )


class RecordingProvider:
    def __init__(self, result: NLUResult) -> None:
        self.result = result
        self.inputs: list[NLUInput] = []

    async def generate_json(self, nlu_input: NLUInput) -> str:
        self.inputs.append(nlu_input)
        return self.result.model_dump_json()


# ---------------------------------------------------------------------------
# Issue 1: Transaction amounts being redacted during NLU sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "expected_amount_token"),
    [
        ("Transfer 2000 rupees to my friend", "2000"),
        ("I want to send 500 INR", "500"),
    ],
)
def test_issue1_transaction_amount_preserved_for_nlu(
    transcript: str,
    expected_amount_token: str,
) -> None:
    provider = RecordingProvider(
        make_nlu_result(
            Intent.OTHER_BANKING_ACTION,
            entities=NLUEntities(amount=float(expected_amount_token), currency="INR"),
        )
    )
    service = NLUService(provider_client=provider)
    state = ConversationState(call_session_id="audit-issue1")

    asyncio.run(service.analyze(transcript, "en", state))

    assert expected_amount_token in provider.inputs[0].transcript


# ---------------------------------------------------------------------------
# Issue 2: Card suffix being lost across conversation turns
# ---------------------------------------------------------------------------


def test_issue2_card_suffix_preserved_in_history_across_websocket_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_histories: list[list[dict[str, str]]] = []

    class SpyProvider:
        def __init__(self) -> None:
            self._turn = 0

        async def generate_json(self, nlu_input: NLUInput) -> str:
            self._turn += 1
            observed_histories.append(nlu_input.conversation_history)
            if self._turn == 1:
                return make_nlu_result(
                    Intent.BLOCK_CARD,
                    entities=NLUEntities(card_type="DEBIT"),
                ).model_dump_json()
            return make_nlu_result(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_last4="4821"),
            ).model_dump_json()

    spy_nlu = NLUService(provider_client=SpyProvider())
    monkeypatch.setattr(nlu_service, "_provider_client", spy_nlu._provider_client)

    client = TestClient(app)
    call_id = "audit-issue2-card-history"
    with client.websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        ws.send_json(
            make_transcript_event(
                call_session_id=call_id,
                turn_id="t1",
                transcript="Block my debit card",
            )
        )
        ws.receive_json()

        ws.send_json(
            make_transcript_event(
                call_session_id=call_id,
                turn_id="t2",
                transcript="The one ending in 4821",
            )
        )
        ws.receive_json()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.entities.get("card_last4") == "4821"
        state.current_step = "selecting_card"
        asyncio.run(nlu_service.analyze("Confirming that card", "en", state))

    assert observed_histories[2][1]["customer_transcript"] == "The one ending in 4821"


# ---------------------------------------------------------------------------
# Issue 3: Sensitive credentials potentially reaching the LLM
# ---------------------------------------------------------------------------


def test_issue3_unlabeled_4digit_pin_in_selecting_card_reaches_llm() -> None:
    sanitized = _sanitize_for_model(
        "4321",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    assert sanitized == "[REDACTED]"


def test_issue3_labeled_secret_key_and_prefixed_env_key_reach_llm() -> None:
    secret_key_msg = _sanitize_for_model("My secret key is sk_proj_abcdefGhIjKlMn")
    prefixed_env_msg = _sanitize_for_model("OPENROUTER_API_KEY=abcdefGhIjKlMnOp")
    assert "sk_proj_abcdefGhIjKlMn" not in secret_key_msg
    assert "abcdefGhIjKlMnOp" not in prefixed_env_msg


# ---------------------------------------------------------------------------
# Issue 4: Incorrect sanitization of multilingual credential phrases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "expected_suffix"),
    [
        ("4821 wala debit card block karo", "4821"),
        ("Aakhri 4 digit 4821 hai", "4821"),
        ("अंतिम चार अंक 4821 वाला कार्ड", "4821"),
        ("അവസാന നാല് അക്കം 4821 കാർഡ്", "4821"),
    ],
)
def test_issue4_multilingual_card_suffix_phrases_preserved_during_card_selection(
    transcript: str,
    expected_suffix: str,
) -> None:
    sanitized = _sanitize_for_model(
        transcript,
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    assert expected_suffix in sanitized


def test_issue4_hindi_2digit_credential_not_matched_by_credential_pattern() -> None:
    sanitized = _sanitize_for_model("मेरा पिन 12 है")
    assert "12" not in sanitized


# ---------------------------------------------------------------------------
# Issue 5: Pending action confirmation not being cleared
# ---------------------------------------------------------------------------


def test_issue5_post_yes_confirmation_does_not_trap_subsequent_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            make_nlu_result(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            make_nlu_result(Intent.PERSONAL_BANKING_QUERY),
        ]
    )

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    state = ConversationState(
        call_session_id="audit-issue5",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
        ),
    )

    turn1 = asyncio.run(process_turn(to_user_event("audit-issue5", "t1", "Yes"), state))
    assert turn1.response_type == "confirmation_received"
    assert "no card action has been executed" in turn1.spoken_response
    assert state.pending_action is None
    assert state.current_intent is None
    assert state.current_step == "confirmation_received_pending_section_c"

    turn2 = asyncio.run(
        process_turn(to_user_event("audit-issue5", "t2", "What is my account balance?"), state)
    )
    assert turn2.response_type == "personal_banking_query"


# ---------------------------------------------------------------------------
# Issue 6: Workflow switching with confirmation_signal and a target intent
# ---------------------------------------------------------------------------


def test_issue6a_workflow_switch_yes_classified_as_target_intent_should_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            make_nlu_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_nlu_result(Intent.PERSONAL_BANKING_QUERY),
            make_nlu_result(
                Intent.PERSONAL_BANKING_QUERY,
                signal=ConfirmationSignal.YES,
            ),
        ]
    )

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)
    state = ConversationState(call_session_id="audit-issue6a")

    asyncio.run(process_turn(to_user_event("audit-issue6a", "t1", "Block my debit card"), state))
    asyncio.run(process_turn(to_user_event("audit-issue6a", "t2", "What is my balance?"), state))
    turn3 = asyncio.run(
        process_turn(to_user_event("audit-issue6a", "t3", "Yes, check my balance"), state)
    )

    assert turn3.response_type == "personal_banking_query"
    assert state.pending_switch is None
    assert state.current_intent is None
    assert state.current_step == "completed"


def test_issue6b_workflow_switch_preserves_target_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            make_nlu_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            make_nlu_result(
                Intent.OTHER_BANKING_ACTION,
                entities=NLUEntities(account_type="SAVINGS", amount=500.0, currency="INR"),
            ),
            make_nlu_result(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
        ]
    )

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    observed_target_entities: list[dict[str, Any]] = []
    real_complete = intent_handlers_module._complete_workflow

    def spy_complete(state: ConversationState) -> None:
        observed_target_entities.append(dict(state.entities))
        real_complete(state)

    monkeypatch.setattr(intent_handlers_module, "_complete_workflow", spy_complete)

    state = ConversationState(call_session_id="audit-issue6b")

    asyncio.run(process_turn(to_user_event("audit-issue6b", "t1", "Block my debit card"), state))
    asyncio.run(
        process_turn(
            to_user_event("audit-issue6b", "t2", "Actually transfer 500 INR from savings"),
            state,
        )
    )
    assert state.pending_switch is not None
    assert state.pending_switch.target_entities == {
        "account_type": "SAVINGS",
        "amount": 500.0,
        "currency": "INR",
    }

    turn3 = asyncio.run(process_turn(to_user_event("audit-issue6b", "t3", "Yes"), state))

    assert turn3.response_type == "other_banking_action"
    assert observed_target_entities == [
        {"account_type": "SAVINGS", "amount": 500.0, "currency": "INR"}
    ]
    # Once the single-turn OTHER_BANKING_ACTION finishes, stale entities are cleared.
    assert state.entities == {}
    assert state.current_intent is None


# ---------------------------------------------------------------------------
# Issue 7: Stale workflow state after PERSONAL_BANKING_QUERY
# ---------------------------------------------------------------------------


def test_issue7_personal_banking_query_clears_completed_workflow_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_contexts: list[tuple[str | None, str]] = []

    class SpyProvider:
        def __init__(self) -> None:
            self._turn = 0

        async def generate_json(self, nlu_input: NLUInput) -> str:
            self._turn += 1
            seen_contexts.append(
                (
                    nlu_input.workflow_context.current_intent,
                    nlu_input.workflow_context.current_step,
                )
            )
            if self._turn == 1:
                return make_nlu_result(
                    Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(account_type="SAVINGS"),
                ).model_dump_json()
            return make_nlu_result(Intent.KB_QUERY).model_dump_json()

    spy = NLUService(provider_client=SpyProvider())
    monkeypatch.setattr(nlu_service, "_provider_client", spy._provider_client)

    state = ConversationState(call_session_id="audit-issue7")
    asyncio.run(
        process_turn(
            to_user_event("audit-issue7", "t1", "What is my savings account balance?"),
            state,
        )
    )
    asyncio.run(
        process_turn(
            to_user_event("audit-issue7", "t2", "Tell me about fixed deposits"),
            state,
        )
    )

    assert state.current_intent is None
    assert state.entities == {}
    assert seen_contexts[1][0] is None


# ---------------------------------------------------------------------------
# Issue 8: barge_in and stt_confidence being ignored
# ---------------------------------------------------------------------------


def test_issue8_low_stt_confidence_and_barge_in_affect_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return make_nlu_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT"))

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    normal_state = ConversationState(call_session_id="audit-issue8-a")
    degraded_state = ConversationState(call_session_id="audit-issue8-b")

    normal_resp = asyncio.run(
        process_turn(
            to_user_event("audit-issue8-a", "t1", "Block debit", stt_confidence=0.98, barge_in=False),
            normal_state,
        )
    )
    degraded_resp = asyncio.run(
        process_turn(
            to_user_event("audit-issue8-b", "t1", "Block debit", stt_confidence=0.05, barge_in=True),
            degraded_state,
        )
    )

    assert degraded_resp.response_type == "clarification"
    assert (degraded_resp.response_type, degraded_resp.spoken_response) != (
        normal_resp.response_type,
        normal_resp.spoken_response,
    )


# ---------------------------------------------------------------------------
# Issue 9: Message ID deduplication being absent
# ---------------------------------------------------------------------------


def test_issue9_duplicate_message_id_is_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyze_calls = 0

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        nonlocal analyze_calls
        analyze_calls += 1
        return make_nlu_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client = TestClient(app)
    call_id = "audit-issue9"
    duplicate_msg_id = str(uuid4())
    payload = make_transcript_event(
        call_session_id=call_id,
        turn_id="turn-dup",
        transcript="What are savings interest rates?",
        message_id=duplicate_msg_id,
    )

    with client.websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(payload)
        first = ws.receive_json()
        ws.send_json(payload)
        second = ws.receive_json()

        state = state_manager.get_state(call_id)
        assert state is not None
        history_len = len(state.conversation_history)

    assert analyze_calls == 1
    assert history_len == 1
    assert first["message_id"] == second["message_id"]


# ---------------------------------------------------------------------------
# Issue 10: Conversation state divergence if WebSocket sending fails
# ---------------------------------------------------------------------------


def test_issue10_state_recorded_before_websocket_send_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return make_nlu_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    recorded_before_delete: list[int] = []
    real_delete = state_manager.delete_state

    def spy_delete(call_session_id: str, *, owner_token: object | None = None) -> bool:
        snapshot = state_manager.get_state(call_session_id, owner_token=owner_token)
        if snapshot is not None:
            recorded_before_delete.append(len(snapshot.conversation_history))
        return real_delete(call_session_id, owner_token=owner_token)

    monkeypatch.setattr(state_manager, "delete_state", spy_delete)

    orig_send_json = WebSocket.send_json

    async def fail_on_turn_send(self_ws: Any, data: Any, mode: str = "text") -> None:
        if isinstance(data, dict) and data.get("turn_id") == "turn-fail-send":
            raise RuntimeError("Simulated WebSocket send failure")
        return await orig_send_json(self_ws, data, mode=mode)

    monkeypatch.setattr(WebSocket, "send_json", fail_on_turn_send)

    client = TestClient(app, raise_server_exceptions=False)
    call_id = "audit-issue10"
    with pytest.raises(RuntimeError, match="Simulated WebSocket send failure"):
        with client.websocket_connect(f"/ws/call/{call_id}") as ws:
            ws.receive_json()
            ws.send_json(
                make_transcript_event(
                    call_session_id=call_id,
                    turn_id="turn-fail-send",
                    transcript="Tell me about fixed deposits",
                )
            )

    assert state_manager.get_state(call_id) is None
    assert recorded_before_delete == [0]


# ---------------------------------------------------------------------------
# Phase A additional reliability, concurrency, and workflow regression tests
# ---------------------------------------------------------------------------


def test_dedup_cache_is_bounded_and_scoped_per_session() -> None:
    manager = StateManager()
    manager.create_state("call-a")
    manager.create_state("call-b")

    sample_response = AgentResponseEvent(
        event="agent_response",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="call-a",
        turn_id="t0",
        occurred_at=datetime.now(UTC),
        spoken_response="ok",
        response_language="en",
        decision="kb_query",
        response_type="kb_query",
    )

    ids = [uuid4() for _ in range(MAX_DEDUP_MESSAGES + 5)]
    for idx, msg_id in enumerate(ids):
        resp = sample_response.model_copy(update={"turn_id": f"t{idx}", "message_id": uuid4()})
        assert manager.cache_response("call-a", msg_id, resp)

    # Oldest 5 entries were evicted; newest MAX_DEDUP_MESSAGES are retained.
    for old_id in ids[:5]:
        assert manager.get_cached_response("call-a", old_id) is None
    for recent_id in ids[5:]:
        assert manager.get_cached_response("call-a", recent_id) is not None

    # Scoped per session: call-b cannot see call-a's cached message IDs.
    assert manager.get_cached_response("call-b", ids[-1]) is None


def test_concurrent_same_session_updates_are_serialized() -> None:
    manager = StateManager()
    manager.create_state("call-concurrent")

    async def run_two_turns() -> None:
        async def apply_turn(turn_id: str, delay: float) -> None:
            lock = manager.get_lock("call-concurrent")
            assert lock is not None
            async with lock:
                snapshot = manager.get_state("call-concurrent")
                assert snapshot is not None
                await asyncio.sleep(delay)
                snapshot.entities[turn_id] = "ok"
                assert manager.record_exchange(
                    snapshot,
                    turn_id=turn_id,
                    customer_transcript=f"transcript {turn_id}",
                    agent_response=f"reply {turn_id}",
                    language="en",
                )

        await asyncio.gather(
            apply_turn("turn-1", 0.03),
            apply_turn("turn-2", 0.01),
        )

    asyncio.run(run_two_turns())
    final_state = manager.get_state("call-concurrent")
    assert final_state is not None
    assert final_state.entities == {"turn-1": "ok", "turn-2": "ok"}
    assert [ex["turn_id"] for ex in final_state.conversation_history] == ["turn-1", "turn-2"]


def test_independent_sessions_are_not_serialized_by_global_lock() -> None:
    manager = StateManager()
    manager.create_state("call-slow")
    manager.create_state("call-fast")

    async def run_independent() -> list[str]:
        slow_entered = asyncio.Event()
        release_slow = asyncio.Event()
        completion_order: list[str] = []

        async def slow_session() -> None:
            lock = manager.get_lock("call-slow")
            assert lock is not None
            async with lock:
                slow_entered.set()
                await release_slow.wait()
                completion_order.append("slow")

        async def fast_session() -> None:
            await slow_entered.wait()
            lock = manager.get_lock("call-fast")
            assert lock is not None
            async with lock:
                completion_order.append("fast")
            release_slow.set()

        await asyncio.gather(slow_session(), fast_session())
        return completion_order

    assert asyncio.run(run_independent()) == ["fast", "slow"]


def test_record_exchange_failure_allows_safe_retry_with_same_message_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyze_calls = 0

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        nonlocal analyze_calls
        analyze_calls += 1
        return make_nlu_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    real_record = state_manager.record_exchange
    attempts = 0

    def fail_once_record(*args: Any, **kwargs: Any) -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return False
        return real_record(*args, **kwargs)

    monkeypatch.setattr(state_manager, "record_exchange", fail_once_record)

    client = TestClient(app)
    call_id = "audit-retry-record-fail"
    msg_id = str(uuid4())
    payload = make_transcript_event(
        call_session_id=call_id,
        turn_id="turn-retry",
        transcript="What are FD rates?",
        message_id=msg_id,
    )

    with client.websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(payload)
        first = ws.receive_json()
        assert first["event"] == "error"
        assert first["retryable"] is True

        # Retry with same message_id after persistence recovers: succeeds and gets cached.
        ws.send_json(payload)
        second = ws.receive_json()
        assert second["event"] == "agent_response"
        assert second["response_type"] == "kb_query"

        # Third delivery hits dedup cache without calling NLU again.
        ws.send_json(payload)
        third = ws.receive_json()
        assert third["message_id"] == second["message_id"]

    assert analyze_calls == 2


def test_workflow_switch_rejection_restores_previous_workflow_and_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            make_nlu_result(
                Intent.OTHER_BANKING_ACTION,
                entities=NLUEntities(account_type="SAVINGS", amount=1500.0, currency="INR"),
            ),
            make_nlu_result(Intent.CONFIRMATION, signal=ConfirmationSignal.NO),
        ]
    )

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    state = ConversationState(
        call_session_id="audit-switch-reject",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )

    switch_prompt = asyncio.run(
        process_turn(to_user_event("audit-switch-reject", "t1", "Transfer 1500 INR"), state)
    )
    assert switch_prompt.response_type == "workflow_switch_confirmation"
    assert state.pending_switch is not None
    assert state.pending_switch.target_entities == {
        "account_type": "SAVINGS",
        "amount": 1500.0,
        "currency": "INR",
    }

    rejected = asyncio.run(process_turn(to_user_event("audit-switch-reject", "t2", "No"), state))
    assert rejected.response_type == "card_selection_required"
    assert state.pending_switch is None
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "selecting_card"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_action is None


def test_low_stt_confidence_preserves_pending_confirmation_and_high_barge_in_proceeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nlu_calls = 0

    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        nonlocal nlu_calls
        nlu_calls += 1
        return make_nlu_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    expected_pending = PendingAction(
        action_id="AC-1",
        confirmation_token="tok-1",
        operation=Operation.REQUEST_CARD_BLOCK,
    )
    pending_state = ConversationState(
        call_session_id="audit-stt-confirm",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        entities={"card_type": "DEBIT", "card_last4": "4821"},
        pending_action=expected_pending,
    )
    clarify = asyncio.run(
        process_turn(
            to_user_event("audit-stt-confirm", "t1", "Yes", stt_confidence=0.80, barge_in=False),
            pending_state,
        )
    )
    assert clarify.response_type == "confirmation_clarification"
    assert nlu_calls == 0
    assert pending_state.pending_action == expected_pending
    assert pending_state.current_step == "awaiting_confirmation"

    barge_state = ConversationState(call_session_id="audit-barge-high")
    barge_resp = asyncio.run(
        process_turn(
            to_user_event(
                "audit-barge-high",
                "t1",
                "Tell me FD rates",
                stt_confidence=0.95,
                barge_in=True,
            ),
            barge_state,
        )
    )
    assert barge_resp.response_type == "kb_query"
    assert nlu_calls == 1
