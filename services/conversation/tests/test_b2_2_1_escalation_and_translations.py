"""Tests for B2.2.1 — Escalation correctness and multilingual response fixes."""

from __future__ import annotations

import asyncio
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
from app.nlu.schemas import ConfirmationSignal, Intent, NLUEntities, NLUResult, Sentiment
from app.response import kb_responder, response_service
from app.response.template_responses import ResponseKey
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingWorkflowSwitch,
)


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-B221",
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


def _kb_nlu(language: str = "en") -> NLUResult:
    return NLUResult(
        intent=Intent.KB_QUERY,
        confidence=0.95,
        language=language,
        entities=NLUEntities(),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def _mock_control(handler: Any) -> tuple[ControlClient, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        import json

        parsed = json.loads(body) if body else {}
        requests.append({"method": request.method, "path": request.url.path, "body": parsed})
        return handler(request, parsed)

    transport = httpx.MockTransport(_dispatch)
    client = ControlClient(base_url="http://control.test", transport=transport)
    return client, requests


def _empty_kb_handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
    if body["operation"] == Operation.TRANSFER_TO_AGENT.value:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-B221",
                data={
                    "transfer_to": "general_banking_support",
                    "handoff": {"handoff_id": "HO-B221", "queue": "general_banking_support"},
                },
            ).model_dump(mode="json"),
        )
    return httpx.Response(
        200,
        json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(
            mode="json"
        ),
    )


def test_1_kb_empty_during_escalation_cooldown_has_no_escalation_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    client, _ = _mock_control(_empty_kb_handler)
    state = ConversationState(
        call_session_id="CS-COOL",
        escalation_declined_cooldown=2,
    )

    resp = asyncio.run(
        process_turn(_event("What is the unicorn account fee?", call_session_id="CS-COOL"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert state.pending_escalation is False
    assert "?" not in resp.spoken_response
    assert "record a request" not in resp.spoken_response.lower()
    assert "connect" not in resp.spoken_response.lower()


def test_2_kb_empty_after_completed_handoff_no_duplicate_and_notes_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    client, reqs = _mock_control(_empty_kb_handler)
    state = ConversationState(
        call_session_id="CS-DONE-HO",
        handoff_completed=True,
        handoff_id="HO-PREV-1",
        handoff_queue="general_banking_support",
        handoff_context_key="not_understood:HUMAN_TRANSFER",
    )

    resp = asyncio.run(
        process_turn(_event("Tell me about Mars card", call_session_id="CS-DONE-HO"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert state.pending_escalation is False
    assert "already been recorded" in resp.spoken_response.lower()
    assert "?" not in resp.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 0


def test_3_kb_empty_while_banking_action_pending_has_no_escalation_question() -> None:
    from app.handlers.step3c_handlers import _execute_kb_search

    client, _ = _mock_control(_empty_kb_handler)
    pending_act = PendingAction(
        action_id="ACT-1",
        confirmation_token="tok-1",
        operation=Operation.REQUEST_CARD_BLOCK,
        read_back={"operation": "request_card_block", "card_type": "DEBIT", "last4": "4821"},
    )
    state = ConversationState(
        call_session_id="CS-PEND-ACT",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=pending_act,
    )

    resp = asyncio.run(
        _execute_kb_search(
            _event("Do you offer crypto wallets?", call_session_id="CS-PEND-ACT"),
            _kb_nlu(),
            state,
            client,
            query_override="Do you offer crypto wallets?",
        )
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert state.pending_escalation is False
    assert state.pending_action == pending_act
    assert "record a request" not in resp.spoken_response.lower()
    assert "?" not in resp.spoken_response


def test_4_no_escalation_question_when_stateless_kb_fallback_empty_used() -> None:
    res = kb_responder._fallback_empty("en")
    assert res.insufficient_evidence is True
    assert "?" not in res.text
    assert "support" not in res.text.lower()
    assert "connect" not in res.text.lower()


def test_5_first_kb_miss_uses_not_understood_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    client, reqs = _mock_control(_empty_kb_handler)
    state = ConversationState(call_session_id="CS-FIRST-MISS")

    r1 = asyncio.run(
        process_turn(_event("Do you have space banking?", call_session_id="CS-FIRST-MISS", turn_id="t1"), state, control_client=client)
    )
    assert state.kb_failures == 1
    assert state.pending_escalation is True
    assert state.escalation_reason == "not_understood"
    assert "human support" in r1.spoken_response.lower()

    r2 = asyncio.run(
        process_turn(_event("Yes", call_session_id="CS-FIRST-MISS", turn_id="t2"), state, control_client=client)
    )
    assert r2.response_type == ResponseType.HUMAN_TRANSFER
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["body"]["arguments"]["reason"] == "not_understood"


def test_6_subsequent_kb_miss_uses_not_understood_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    client, reqs = _mock_control(_empty_kb_handler)
    state = ConversationState(
        call_session_id="CS-SECOND-MISS",
        kb_failures=1,
        escalation_declined_cooldown=0,
    )

    r2 = asyncio.run(
        process_turn(_event("Still unclear policy?", call_session_id="CS-SECOND-MISS", turn_id="t2"), state, control_client=client)
    )
    assert state.kb_failures == 2
    assert state.pending_escalation is True
    assert state.escalation_reason == "not_understood"
    assert "customer support" in r2.spoken_response.lower()

    r3 = asyncio.run(
        process_turn(_event("Yes", call_session_id="CS-SECOND-MISS", turn_id="t3"), state, control_client=client)
    )
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["body"]["arguments"]["reason"] == "not_understood"


def test_7_backend_kb_fallback_uses_not_understood_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    def _timeout_kb(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.TRANSFER_TO_AGENT.value:
            return _empty_kb_handler(req, body)
        raise httpx.ReadTimeout("timeout", request=req)

    client, reqs = _mock_control(_timeout_kb)
    state = ConversationState(call_session_id="CS-BE-REASON")

    asyncio.run(process_turn(_event("Check A", call_session_id="CS-BE-REASON", turn_id="t1"), state, control_client=client))
    assert state.backend_failures == 1
    assert state.pending_escalation is False

    asyncio.run(process_turn(_event("Check B", call_session_id="CS-BE-REASON", turn_id="t2"), state, control_client=client))
    assert state.backend_failures == 2
    assert state.pending_escalation is True
    assert state.escalation_reason == "not_understood"

    asyncio.run(process_turn(_event("Yes", call_session_id="CS-BE-REASON", turn_id="t3"), state, control_client=client))
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["body"]["arguments"]["reason"] == "not_understood"


def test_8_translations_do_not_claim_unsupported_live_transfer() -> None:
    checked_keys = (
        ResponseKey.KB_EMPTY,
        ResponseKey.KB_EMPTY_OFFER,
        ResponseKey.KB_EMPTY_HANDOFF_RECORDED,
        ResponseKey.ESCALATION_OFFER_UNDERSTANDING,
        ResponseKey.ESCALATION_OFFER_TECHNICAL,
        ResponseKey.ESCALATION_OFFER_KB,
        ResponseKey.ESCALATION_OFFER_BACKEND,
        ResponseKey.ESCALATION_OFFER_FRUSTRATION,
        ResponseKey.VERIFICATION_LOCKED,
        ResponseKey.ACTION_UNKNOWN_OUTCOME,
        ResponseKey.ACTION_CANCELLATION_UNCERTAIN,
        ResponseKey.HUMAN_TRANSFER_UNAVAILABLE,
    )
    forbidden_substrings = (
        "connect you",
        "couldn't connect",
        "जोड़ दूँ",
        "जोड़ रही",
        "जोड़ सकती",
        "जोड़ पाया",
        "आगे बढ़ा दूँ",
        "connect kar",
        "ബന്ധിപ്പിക്ക",
    )
    for lang in ("en", "hi", "hinglish", "ml"):
        for key in checked_keys:
            text = response_service.get_response(key, lang).text
            lowered = text.lower()
            for bad in forbidden_substrings:
                assert bad not in lowered, f"Live-transfer claim {bad!r} in ({lang}, {key.value}): {text}"


def test_9_hindi_hinglish_feminine_grammar_in_human_transfer_unavailable() -> None:
    hi_text = response_service.get_response(ResponseKey.HUMAN_TRANSFER_UNAVAILABLE, "hi").text
    assert "पाया" not in hi_text
    assert "पाई" in hi_text

    hl_text = response_service.get_response(ResponseKey.HUMAN_TRANSFER_UNAVAILABLE, "hinglish").text
    assert "paaya" not in hl_text.lower()
    assert "paayi" in hl_text.lower()


def test_10_descriptor_clarification_renders_naturally_across_hi_hinglish_ml() -> None:
    for lang in ("hi", "hinglish", "ml"):
        rendered = response_service.get_response(
            ResponseKey.CLARIFICATION_DESCRIPTOR_UNVERIFIED,
            lang,
            descriptor="student",
            options="AU Women Savings Account, AU Swadesh Savings Account",
        ).text
        assert '"student"' in rendered
        assert "AU Women Savings Account" in rendered
        assert "AU Swadesh Savings Account" in rendered


def _kb_success_and_numbered_handoffs() -> tuple[Any, list[str]]:
    issued_ids: list[str] = []

    def _handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.TRANSFER_TO_AGENT.value:
            hid = f"HO-{len(issued_ids) + 1}"
            issued_ids.append(hid)
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    result_id=hid,
                    data={
                        "transfer_to": "general_banking_support",
                        "handoff": {"handoff_id": hid, "queue": "general_banking_support"},
                    },
                ).model_dump(mode="json"),
            )
        query = (body.get("arguments") or {}).get("query", "")
        if "zenith" in query.lower():
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "passages": [
                            {
                                "source_id": "kb-zenith",
                                "text": "Zenith Plus annual fee is INR 4999 plus taxes.",
                                "source_document": "cards.md",
                                "section": "Fees",
                            }
                        ]
                    },
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(
                mode="json"
            ),
        )

    return _handler, issued_ids


def test_11_immediate_duplicate_generic_request_after_not_understood_handoff_is_deduped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    handler, _ = _kb_success_and_numbered_handoffs()
    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-DEDUP-1")

    asyncio.run(process_turn(_event("Unknown policy?", call_session_id="CS-DEDUP-1", turn_id="t1"), state, control_client=client))
    r2 = asyncio.run(process_turn(_event("Yes", call_session_id="CS-DEDUP-1", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-1" in r2.spoken_response
    assert state.handoff_flow_active is True

    r3 = asyncio.run(process_turn(_event("Connect me to customer care", call_session_id="CS-DEDUP-1", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-1" in r3.spoken_response
    assert state.handoff_flow_active is True
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1


def test_12_new_generic_human_request_after_unrelated_kb_turn_creates_new_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    handler, _ = _kb_success_and_numbered_handoffs()
    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-NEW-AFTER-KB")

    asyncio.run(process_turn(_event("Unknown policy?", call_session_id="CS-NEW-AFTER-KB", turn_id="t1"), state, control_client=client))
    r2 = asyncio.run(process_turn(_event("Yes", call_session_id="CS-NEW-AFTER-KB", turn_id="t2"), state, control_client=client))
    assert "HO-1" in r2.spoken_response
    assert state.handoff_flow_active is True

    # Unrelated KB turn clears handoff_flow_active
    r3 = asyncio.run(process_turn(_event("Tell me about Zenith Plus annual fee", call_session_id="CS-NEW-AFTER-KB", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.KB_QUERY
    assert state.handoff_flow_active is False

    # Later generic human request creates a new handoff
    r4 = asyncio.run(process_turn(_event("Connect me to customer care", call_session_id="CS-NEW-AFTER-KB", turn_id="t4"), state, control_client=client))
    assert r4.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-2" in r4.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 2
    assert handoff_calls[0]["body"]["arguments"]["reason"] == "not_understood"
    assert handoff_calls[1]["body"]["arguments"]["reason"] == "customer_request"


def test_13_new_complaint_after_not_understood_handoff_creates_complaint_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    handler, _ = _kb_success_and_numbered_handoffs()
    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-COMPLAINT-AFTER")

    asyncio.run(process_turn(_event("Unknown policy?", call_session_id="CS-COMPLAINT-AFTER", turn_id="t1"), state, control_client=client))
    asyncio.run(process_turn(_event("Yes", call_session_id="CS-COMPLAINT-AFTER", turn_id="t2"), state, control_client=client))

    r3 = asyncio.run(
        process_turn(
            _event("I want to complain about hidden fees, connect me to human", call_session_id="CS-COMPLAINT-AFTER", turn_id="t3"),
            state,
            control_client=client,
        )
    )
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-2" in r3.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 2
    assert handoff_calls[1]["body"]["arguments"]["reason"] == "complaint"


def test_14_repeated_acceptance_of_pending_escalation_makes_one_control_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.CONFIRMATION,
            confidence=0.95,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.YES,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    handler, _ = _kb_success_and_numbered_handoffs()
    client, reqs = _mock_control(handler)
    state = ConversationState(
        call_session_id="CS-REPEAT-YES",
        pending_escalation=True,
        escalation_reason="not_understood",
    )

    r1 = asyncio.run(process_turn(_event("Yes", call_session_id="CS-REPEAT-YES", turn_id="t1"), state, control_client=client))
    assert r1.response_type == ResponseType.HUMAN_TRANSFER
    assert state.pending_escalation is False

    r2 = asyncio.run(process_turn(_event("Yes", call_session_id="CS-REPEAT-YES", turn_id="t2"), state, control_client=client))
    assert r2.response_type != ResponseType.HUMAN_TRANSFER
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1


def test_15_explicit_human_request_after_declining_proactive_offer_still_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    handler, _ = _kb_success_and_numbered_handoffs()
    client, reqs = _mock_control(handler)
    state = ConversationState(
        call_session_id="CS-DECLINE-THEN-ASK",
        pending_escalation=True,
        escalation_reason="not_understood",
    )

    r1 = asyncio.run(process_turn(_event("No", call_session_id="CS-DECLINE-THEN-ASK", turn_id="t1"), state, control_client=client))
    assert r1.response_type == ResponseType.CLARIFICATION
    assert state.escalation_declined_cooldown > 0

    r2 = asyncio.run(process_turn(_event("Connect me to customer care", call_session_id="CS-DECLINE-THEN-ASK", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-1" in r2.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["body"]["arguments"]["reason"] == "customer_request"


def test_16_same_handoff_context_key_remains_deduplicated_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    handler, _ = _kb_success_and_numbered_handoffs()
    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-SAME-KEY")

    r1 = asyncio.run(process_turn(_event("Connect me to customer care", call_session_id="CS-SAME-KEY", turn_id="t1"), state, control_client=client))
    assert "HO-1" in r1.spoken_response

    r2 = asyncio.run(process_turn(_event("Tell me about Zenith Plus annual fee", call_session_id="CS-SAME-KEY", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    assert state.handoff_flow_active is False

    # Same context key ("customer_request:HUMAN_TRANSFER") stays deduplicated
    r3 = asyncio.run(process_turn(_event("Connect me to customer care", call_session_id="CS-SAME-KEY", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-1" in r3.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
