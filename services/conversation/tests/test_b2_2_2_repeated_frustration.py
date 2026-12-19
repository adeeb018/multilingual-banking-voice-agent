"""Tests for B2.2.2 — Repeated frustration handling in Section B."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    SemanticContextHints,
    Sentiment,
)
from app.response import kb_responder, response_service
from app.response.kb_responder import KBGroundedAnswer
from app.response.template_responses import ResponseKey
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingWorkflowSwitch,
)


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-B222",
    turn_id: str = "t1",
    language: str = "en",
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        transcript=transcript,
        detected_language=language,
        stt_confidence=0.96,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _nlu(
    intent: Intent = Intent.KB_QUERY,
    *,
    language: str = "en",
    sentiment: Sentiment = Sentiment.NEUTRAL,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
    frustration_detected: bool = False,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        confidence=0.95,
        language=language,
        entities=NLUEntities(),
        sentiment=sentiment,
        confirmation_signal=signal,
        semantic=SemanticContextHints(frustration_detected=frustration_detected),
    )


def _mock_control(handler: Any) -> tuple[ControlClient, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        parsed = json.loads(body) if body else {}
        requests.append({"method": request.method, "path": request.url.path, "body": parsed})
        return handler(request, parsed)

    transport = httpx.MockTransport(_dispatch)
    client = ControlClient(base_url="http://control.test", transport=transport)
    return client, requests


class _StubKBProvider:
    def __init__(self, answer: str = "Vetta credit card annual fee is Rs. 2,999 plus taxes.") -> None:
        self.answer = answer

    async def generate_structured(self, **kwargs: Any) -> str:
        return KBGroundedAnswer(
            answer=self.answer,
            grounded=True,
            insufficient_evidence=False,
            used_source_ids=["kb-1"],
        ).model_dump_json()


def _kb_and_handoff_handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
    if body["operation"] == Operation.TRANSFER_TO_AGENT.value:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-FRUST-1",
                data={
                    "transfer_to": "general_banking_support",
                    "handoff": {"handoff_id": "HO-FRUST-1", "queue": "general_banking_support"},
                },
            ).model_dump(mode="json"),
        )
    if body["operation"] == Operation.REQUEST_CARD_BLOCK.value:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                reference_id="BLK-222",
                data={"operation": "request_card_block", "state": "executed"},
            ).model_dump(mode="json"),
        )
    return httpx.Response(
        200,
        json=ControlResponse(
            status=ControlStatus.SUCCESS,
            data={
                "passages": [
                    {
                        "source_id": "kb-1",
                        "text": "Vetta credit card annual fee is Rs. 2,999 plus taxes.",
                        "source_document": "cards.md",
                        "section": "Fees",
                    }
                ]
            },
        ).model_dump(mode="json"),
    )


def test_1_first_frustrated_kb_turn_answers_normally_and_tracks_count_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, sentiment=Sentiment.NEGATIVE, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F1")

    resp = asyncio.run(
        process_turn(_event("I'm frustrated, what is the Vetta annual fee?", call_session_id="CS-F1"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "two thousand nine hundred ninety nine rupees" in resp.spoken_response.lower()
    assert "record a request" not in resp.spoken_response.lower()
    assert state.frustration_turns == 1
    assert state.pending_escalation is False


def test_2_second_consecutive_frustrated_kb_turn_answers_and_appends_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, sentiment=Sentiment.NEGATIVE, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F2")

    asyncio.run(process_turn(_event("I'm frustrated, Vetta fee?", call_session_id="CS-F2", turn_id="t1"), state, control_client=client))
    assert state.frustration_turns == 1

    r2 = asyncio.run(process_turn(_event("This is annoying, tell me the Vetta fee again.", call_session_id="CS-F2", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    assert "two thousand nine hundred ninety nine rupees" in r2.spoken_response.lower()
    assert "record a request for customer support" in r2.spoken_response.lower()
    assert state.pending_escalation is True
    assert state.escalation_reason == "complaint"
    assert state.frustration_turns == 0


def test_3_accepting_repeated_frustration_offer_triggers_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, reqs = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F3", frustration_turns=1)

    r2 = asyncio.run(process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F3", turn_id="t2"), state, control_client=client))
    assert state.pending_escalation is True
    assert "record a request" in r2.spoken_response.lower()

    r3 = asyncio.run(process_turn(_event("Yes", call_session_id="CS-F3", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-FRUST-1" in r3.spoken_response
    assert state.handoff_completed is True
    assert state.frustration_turns == 0
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["body"]["arguments"]["reason"] == "complaint"


def test_4_declining_repeated_frustration_offer_applies_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F4", frustration_turns=1)

    asyncio.run(process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F4", turn_id="t2"), state, control_client=client))
    assert state.pending_escalation is True

    r3 = asyncio.run(process_turn(_event("No", call_session_id="CS-F4", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.CLARIFICATION
    assert state.pending_escalation is False
    assert state.escalation_declined_cooldown == 2


def test_5_ignoring_offer_does_not_repeat_offer_on_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F5", frustration_turns=1)

    r2 = asyncio.run(process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F5", turn_id="t2"), state, control_client=client))
    assert state.pending_escalation is True
    assert "record a request" in r2.spoken_response.lower()

    # Customer ignores the yes/no offer and asks another frustrated KB question
    r3 = asyncio.run(process_turn(_event("Still annoying, tell me Vetta fee again?", call_session_id="CS-F5", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.KB_QUERY
    assert state.pending_escalation is False
    assert state.frustration_turns == 1
    assert "record a request" not in r3.spoken_response.lower()


def test_6_calm_answered_turn_resets_frustration_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        nonlocal calls
        calls += 1
        return _nlu(Intent.KB_QUERY, frustration_detected=("frustrated" in transcript.lower()))

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F6")

    asyncio.run(process_turn(_event("I'm frustrated, Vetta fee?", call_session_id="CS-F6", turn_id="t1"), state, control_client=client))
    assert state.frustration_turns == 1

    asyncio.run(process_turn(_event("Thanks, what is the Vetta fee?", call_session_id="CS-F6", turn_id="t2"), state, control_client=client))
    assert state.frustration_turns == 0
    assert state.pending_escalation is False

    asyncio.run(process_turn(_event("I'm frustrated again, Vetta fee?", call_session_id="CS-F6", turn_id="t3"), state, control_client=client))
    assert state.frustration_turns == 1
    assert state.pending_escalation is False


def test_7_pending_action_confirmation_prevents_optional_offer() -> None:
    from contracts import AgentResponseEvent
    from app.handlers.conversation import _finalize_frustration_state

    state = ConversationState(
        call_session_id="CS-F7",
        frustration_turns=1,
        pending_action=PendingAction(
            action_id="ACT-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
            read_back={"operation": "request_card_block", "card_type": "DEBIT", "last4": "4821"},
        ),
    )

    sample_resp = AgentResponseEvent(
        event="agent_response",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-F7",
        turn_id="t2",
        response_language="en",
        spoken_response="Vetta card annual fee is two thousand nine hundred ninety nine rupees.",
        decision="kb_query",
        response_type=ResponseType.KB_QUERY,
        occurred_at=datetime.now(UTC),
    )
    out = _finalize_frustration_state(
        _event("I'm frustrated, Vetta fee?", call_session_id="CS-F7", turn_id="t2"),
        state,
        sample_resp,
        turn_frustrated=True,
    )
    assert out.spoken_response == sample_resp.spoken_response
    assert state.pending_escalation is False


def test_8_pending_switch_prevents_optional_offer() -> None:
    from contracts import AgentResponseEvent
    from app.handlers.conversation import _finalize_frustration_state

    state = ConversationState(
        call_session_id="CS-F8",
        frustration_turns=1,
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="collecting_entities",
        ),
    )
    sample_resp = AgentResponseEvent(
        event="agent_response",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-F8",
        turn_id="t2",
        response_language="en",
        spoken_response="Vetta card annual fee is two thousand nine hundred ninety nine rupees.",
        decision="kb_query",
        response_type=ResponseType.KB_QUERY,
        occurred_at=datetime.now(UTC),
    )
    out = _finalize_frustration_state(
        _event("I'm frustrated, Vetta fee?", call_session_id="CS-F8", turn_id="t2"),
        state,
        sample_resp,
        turn_frustrated=True,
    )
    assert out.spoken_response == sample_resp.spoken_response
    assert state.pending_escalation is False


def test_9_completed_handoff_prevents_another_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(
        call_session_id="CS-F9",
        frustration_turns=1,
        handoff_completed=True,
        handoff_id="HO-1",
        handoff_queue="general_banking_support",
    )

    resp = asyncio.run(
        process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F9", turn_id="t2"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "record a request" not in resp.spoken_response.lower()
    assert state.pending_escalation is False


def test_10_declined_offer_cooldown_prevents_another_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(
        call_session_id="CS-F10",
        frustration_turns=1,
        escalation_declined_cooldown=2,
    )

    resp = asyncio.run(
        process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F10", turn_id="t2"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "record a request" not in resp.spoken_response.lower()
    assert state.pending_escalation is False


def test_11_explicit_human_request_retains_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def should_not_run(*args: Any, **kwargs: Any) -> NLUResult:
        raise AssertionError("NLU should not run for explicit human request")

    monkeypatch.setattr(nlu_service, "analyze", should_not_run)
    client, reqs = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(
        call_session_id="CS-F11",
        frustration_turns=1,
        escalation_declined_cooldown=2,
    )

    resp = asyncio.run(
        process_turn(_event("Connect me to customer care", call_session_id="CS-F11", turn_id="t2"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-FRUST-1" in resp.spoken_response
    assert len(reqs) == 1


def test_12_all_four_languages_render_naturally() -> None:
    expected = {
        "en": "record a request",
        "hi": "दर्ज कर दूँ",
        "hinglish": "record kar doon",
        "ml": "രേഖപ്പെടുത്തട്ടേയോ",
    }
    for lang, marker in expected.items():
        txt = response_service.get_response(
            ResponseKey.FRUSTRATION_SUPPORT_OFFER_SUFFIX,
            lang,
        ).text
        assert marker in txt.lower() if lang in {"en", "hinglish"} else marker in txt
        assert "connect you" not in txt.lower()
        assert "जोड़" not in txt
        assert "ബന്ധിപ്പിക്ക" not in txt


def test_13_single_turn_frustrated_unknown_behavior_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.UNKNOWN, sentiment=Sentiment.NEGATIVE, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F13")

    resp = asyncio.run(
        process_turn(_event("I'm frustrated, nothing works", call_session_id="CS-F13", turn_id="t1"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.CLARIFICATION
    assert state.pending_escalation is True
    assert state.escalation_reason == "complaint"
    assert state.frustration_turns == 0


def test_14_spoken_number_formatting_remains_active_with_appended_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F14", frustration_turns=1)

    resp = asyncio.run(
        process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F14", turn_id="t2"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "two thousand nine hundred ninety nine rupees" in resp.spoken_response.lower()
    assert "2,999" not in resp.spoken_response
    assert "record a request for customer support" in resp.spoken_response.lower()


def test_15_ignoring_offer_blocks_repeated_offers_across_same_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F15")

    # Turn 1 & 2: offer created once
    asyncio.run(process_turn(_event("I'm frustrated, Vetta fee?", call_session_id="CS-F15", turn_id="t1"), state, control_client=client))
    r2 = asyncio.run(process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F15", turn_id="t2"), state, control_client=client))
    assert state.pending_escalation is True
    assert state.frustration_offer_made is True
    assert "record a request" in r2.spoken_response.lower()

    # Turn 3 & 4: customer ignores offer and keeps asking frustrated KB questions -> no repeated offer
    r3 = asyncio.run(process_turn(_event("Annoying, Vetta fee?", call_session_id="CS-F15", turn_id="t3"), state, control_client=client))
    assert state.pending_escalation is False
    assert state.frustration_offer_made is True
    assert "record a request" not in r3.spoken_response.lower()

    r4 = asyncio.run(process_turn(_event("Still annoyed, Vetta fee?", call_session_id="CS-F15", turn_id="t4"), state, control_client=client))
    assert state.pending_escalation is False
    assert state.frustration_offer_made is True
    assert "record a request" not in r4.spoken_response.lower()


def test_16_calm_turn_resets_offer_flag_allowing_later_separate_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=("frustrated" in transcript.lower()))

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(
        call_session_id="CS-F16",
        frustration_turns=1,
        frustration_offer_made=True,
    )

    # Calm answered turn ends episode and resets flag + counter
    r_calm = asyncio.run(process_turn(_event("Thank you, what is the Vetta fee?", call_session_id="CS-F16", turn_id="t1"), state, control_client=client))
    assert r_calm.response_type == ResponseType.KB_QUERY
    assert state.frustration_turns == 0
    assert state.frustration_offer_made is False

    # Later separate frustration episode can offer support again
    asyncio.run(process_turn(_event("I'm frustrated, Vetta fee?", call_session_id="CS-F16", turn_id="t2"), state, control_client=client))
    assert state.frustration_turns == 1
    r_offer = asyncio.run(process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F16", turn_id="t3"), state, control_client=client))
    assert state.pending_escalation is True
    assert state.frustration_offer_made is True
    assert "record a request" in r_offer.spoken_response.lower()


def test_17_unrelated_kb_empty_escalation_unaffected_by_frustration_offer_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=False)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    def _empty_kb(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(mode="json"),
        )

    client, _ = _mock_control(_empty_kb)
    state = ConversationState(
        call_session_id="CS-F17",
        frustration_offer_made=True,
    )

    resp = asyncio.run(process_turn(_event("Do you offer space banking?", call_session_id="CS-F17", turn_id="t1"), state, control_client=client))
    assert resp.response_type == ResponseType.KB_QUERY
    assert state.pending_escalation is True
    assert state.escalation_reason == "not_understood"
    assert "record a request for human support" in resp.spoken_response.lower()


def test_18_kb_answer_ending_with_question_skips_offer_and_defers_to_next_suitable_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, frustration_detected=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    question_provider = _StubKBProvider(
        answer="FD rates vary by tenure. Are you asking about regular or senior citizen rates?"
    )
    monkeypatch.setattr(kb_responder, "_provider_client", question_provider)
    client, _ = _mock_control(_kb_and_handoff_handler)
    state = ConversationState(call_session_id="CS-F18", frustration_turns=1)

    # Turn 2 ends with '?' -> no second question appended, no pending_escalation, counter preserved (>= 2)
    r2 = asyncio.run(process_turn(_event("Still frustrated, what are FD rates?", call_session_id="CS-F18", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    assert r2.spoken_response.endswith("senior citizen rates?")
    assert "record a request" not in r2.spoken_response.lower()
    assert state.pending_escalation is False
    assert state.frustration_offer_made is False
    assert state.frustration_turns == 2

    # Turn 3 returns a declarative KB answer -> deferred offer is now appended cleanly
    monkeypatch.setattr(kb_responder, "_provider_client", _StubKBProvider())
    r3 = asyncio.run(process_turn(_event("Still frustrated, Vetta fee?", call_session_id="CS-F18", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.KB_QUERY
    assert "two thousand nine hundred ninety nine rupees" in r3.spoken_response.lower()
    assert "record a request for customer support" in r3.spoken_response.lower()
    assert state.pending_escalation is True
    assert state.frustration_offer_made is True
    assert state.frustration_turns == 0
