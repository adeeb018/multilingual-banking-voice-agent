"""Stage 1 tests for KbProcessingStartedEvent contract and Section B emission."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from contracts import (
    AgentResponseEvent,
    ControlResponse,
    ControlStatus,
    EventType,
    KbProcessingStartedEvent,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.main import app
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    RateProduct,
    ReferenceStatus,
    SemanticContextHints,
    Sentiment,
)
from app.response.kb_responder import KBResponseResult, kb_responder
from app.state import state_manager
from app.state.conversation_state import ConversationState


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-KB-PROG",
    turn_id: str = "t1",
    language: str = "en",
    message_id: UUID | None = None,
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=message_id or uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        transcript=transcript,
        detected_language=language,
        stt_confidence=0.95,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _kb_nlu(
    *,
    language: str = "en",
    rate_product: RateProduct | None = None,
    incomplete: bool = False,
    reference_status: ReferenceStatus = ReferenceStatus.NONE,
) -> NLUResult:
    return NLUResult(
        intent=Intent.KB_QUERY,
        language=language,
        confidence=0.95,
        entities=NLUEntities(rate_product=rate_product),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        semantic=SemanticContextHints(
            reference_status=reference_status,
            is_incomplete_fragment=incomplete,
        ),
    )


def test_1_contract_validation_and_serialization() -> None:
    msg_id = uuid4()
    now = datetime.now(UTC)
    ev = KbProcessingStartedEvent(
        event=EventType.KB_PROCESSING_STARTED,
        schema_version=1,
        message_id=msg_id,
        call_session_id="CS-1",
        turn_id="t1",
        occurred_at=now,
        response_language="hi",
    )
    dumped = ev.model_dump(mode="json")
    assert dumped["event"] == "kb_processing_started"
    assert dumped["schema_version"] == 1
    assert dumped["message_id"] == str(msg_id)
    assert dumped["call_session_id"] == "CS-1"
    assert dumped["turn_id"] == "t1"
    assert dumped["response_language"] == "hi"
    round_trip = KbProcessingStartedEvent.model_validate(dumped)
    assert round_trip.event is EventType.KB_PROCESSING_STARTED
    assert round_trip.turn_id == "t1"


def test_2_contract_requires_correlation_fields_and_forbids_extra() -> None:
    with pytest.raises(ValidationError):
        KbProcessingStartedEvent(
            event=EventType.KB_PROCESSING_STARTED,
            schema_version=1,
            message_id=uuid4(),
            call_session_id="CS-1",
            turn_id="",
            occurred_at=datetime.now(UTC),
            response_language="en",
        )
    with pytest.raises(ValidationError):
        KbProcessingStartedEvent(
            event=EventType.KB_PROCESSING_STARTED,
            schema_version=1,
            message_id=uuid4(),
            call_session_id="CS-1",
            turn_id="t1",
            occurred_at=datetime.now(UTC),
            response_language="en",
            unexpected_field="nope",
        )


def test_3_notification_emitted_once_before_search_knowledge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        order.append(f"control:{body['operation']}")
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "src-1",
                            "text": "AU Savings Account has zero balance option.",
                            "source_document": "savings.pdf",
                            "section": "Overview",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu(language="hi")

    async def fake_gen(*args: Any, **kwargs: Any) -> KBResponseResult:
        order.append("generate_answer")
        return KBResponseResult(
            text="AU बचत खाता उपलब्ध है।",
            language="hi",
            used_fallback=False,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "generate_answer", fake_gen)

    emitted_langs: list[str] = []

    async def on_progress(lang: str) -> None:
        order.append(f"progress:{lang}")
        emitted_langs.append(lang)

    state = ConversationState(call_session_id="CS-KB-PROG")
    resp = asyncio.run(
        process_turn(
            _event("Savings account features?", language="hi"),
            state,
            control_client=client,
            on_kb_processing_started=on_progress,
        )
    )
    assert resp.response_type is ResponseType.KB_QUERY
    assert emitted_langs == ["hi"]
    assert order == ["progress:hi", "control:search_knowledge", "generate_answer"]


def test_4_no_notification_for_get_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product_name": "Fixed Deposit",
                    "tenure": "1 year",
                    "rate_pct": "7.25",
                    "applies_to": "regular citizens",
                    "effective_date": "2026-01-01",
                },
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu(rate_product=RateProduct.SAVINGS)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    emitted: list[str] = []

    async def on_progress(lang: str) -> None:
        emitted.append(lang)

    state = ConversationState(call_session_id="CS-RATE-NO-PROG")
    resp = asyncio.run(
        process_turn(
            _event("What is the FD rate for 1 year?"),
            state,
            control_client=client,
            on_kb_processing_started=on_progress,
        )
    )
    assert resp.response_type is ResponseType.KB_QUERY
    assert emitted == []


def test_5_no_notification_for_kb_clarification_or_empty_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ControlClient(
        base_url="http://control.test",
        transport=httpx.MockTransport(lambda req: httpx.Response(500)),
    )

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu(incomplete=True)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    emitted: list[str] = []

    async def on_progress(lang: str) -> None:
        emitted.append(lang)

    state = ConversationState(call_session_id="CS-CLARIFY-NO-PROG")
    resp = asyncio.run(
        process_turn(
            _event("Tell me about"),
            state,
            control_client=client,
            on_kb_processing_started=on_progress,
        )
    )
    assert resp.response_type is ResponseType.CLARIFICATION
    assert emitted == []


def test_6_no_notification_for_banking_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-BANK-NO-PROG",
                    "identified": True,
                    "auth_level": "L1",
                    "masked_mobile": "98XXXXXX10",
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "accounts": [
                        {"account_type": "savings", "masked_account_no": "XXXXXX0001", "balance": "5000.00"}
                    ],
                    "total_balance": "5000.00",
                },
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.PERSONAL_BANKING_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    emitted: list[str] = []

    async def on_progress(lang: str) -> None:
        emitted.append(lang)

    state = ConversationState(call_session_id="CS-BANK-NO-PROG", identified=True)
    resp = asyncio.run(
        process_turn(
            _event("Check my balance", call_session_id="CS-BANK-NO-PROG"),
            state,
            control_client=client,
            on_kb_processing_started=on_progress,
        )
    )
    assert resp.response_type is ResponseType.PERSONAL_BANKING_QUERY
    assert emitted == []


def test_7_websocket_delivers_progress_under_lock_without_history_or_cache_pollution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = f"CS-WS-KB-{uuid4().hex[:8]}"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": False,
                    "auth_level": "L0",
                    "masked_mobile": None,
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "src-1",
                            "text": "AU Royale offers priority banking.",
                            "source_document": "royale.pdf",
                            "section": "Benefits",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu(language="en")

    async def fake_gen(*args: Any, **kwargs: Any) -> KBResponseResult:
        return KBResponseResult(
            text="AU Royale offers priority banking benefits.",
            language="en",
            used_fallback=False,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "generate_answer", fake_gen)

    msg_id = uuid4()
    with TestClient(app) as tc:
        with tc.websocket_connect(f"/ws/call/{call_id}") as ws:
            greeting = ws.receive_json()
            assert greeting["event"] == "agent_response"
            assert greeting["turn_id"] == "initial"

            ws.send_json(_event("Tell me about AU Royale", call_session_id=call_id, turn_id="t1", message_id=msg_id).model_dump(mode="json"))

            progress_raw = ws.receive_json()
            progress = KbProcessingStartedEvent.model_validate(progress_raw)
            assert progress.event is EventType.KB_PROCESSING_STARTED
            assert progress.call_session_id == call_id
            assert progress.turn_id == "t1"
            assert progress.response_language == "en"

            final_raw = ws.receive_json()
            final = AgentResponseEvent.model_validate(final_raw)
            assert final.event is EventType.AGENT_RESPONSE
            assert final.turn_id == "t1"
            assert "AU Royale" in final.spoken_response

            # Verify notification did not enter history or response cache
            st = state_manager.get_state(call_id)
            assert st is not None
            assert len(st.conversation_history) == 1
            assert st.conversation_history[0]["agent_response"] == final.spoken_response

            # Duplicate message_id returns only cached final AgentResponseEvent
            ws.send_json(_event("Tell me about AU Royale", call_session_id=call_id, turn_id="t1", message_id=msg_id).model_dump(mode="json"))
            replayed = ws.receive_json()
            assert replayed["event"] == "agent_response"
            assert replayed["message_id"] == str(final.message_id)


def test_8_disconnect_during_notification_cleans_up_without_control_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = f"CS-WS-DISC-{uuid4().hex[:8]}"
    control_ops: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": False,
                    "auth_level": "L0",
                    "masked_mobile": None,
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        body = json.loads(request.content.decode())
        control_ops.append(body["operation"])
        return httpx.Response(200, json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(mode="json"))

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu(language="en")

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    from app.api import websocket as ws_module

    class _DisconnectingWebSocket:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload
            self._received = False
            self.sent: list[dict[str, Any]] = []

        async def accept(self) -> None:
            return None

        async def close(self, code: int = 1000, reason: str | None = None) -> None:
            return None

        async def receive_json(self) -> dict[str, Any]:
            if not self._received:
                self._received = True
                return self._payload
            raise WebSocketDisconnect()

        async def send_json(self, data: dict[str, Any]) -> None:
            if data.get("event") == "kb_processing_started":
                raise WebSocketDisconnect()
            self.sent.append(data)

    fake_ws = _DisconnectingWebSocket(
        _event("Tell me about AU Royale", call_session_id=call_id, turn_id="t1").model_dump(mode="json")
    )
    asyncio.run(ws_module.call_websocket(fake_ws, call_id))

    assert control_ops == []
    assert len(fake_ws.sent) == 1
    assert fake_ws.sent[0]["turn_id"] == "initial"
    assert state_manager.get_state(call_id) is None


def test_9_runtime_error_during_notification_does_not_block_kb_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = f"CS-WS-ERR-{uuid4().hex[:8]}"
    control_ops: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": False,
                    "auth_level": "L0",
                    "masked_mobile": None,
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        body = json.loads(request.content.decode())
        control_ops.append(body["operation"])
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "src-1",
                            "text": "AU Royale offers priority banking.",
                            "source_document": "royale.pdf",
                            "section": "Benefits",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _kb_nlu(language="en")

    async def fake_gen(*args: Any, **kwargs: Any) -> KBResponseResult:
        return KBResponseResult(
            text="AU Royale offers priority banking benefits.",
            language="en",
            used_fallback=False,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "generate_answer", fake_gen)

    from app.api import websocket as ws_module

    class _ProgressFailingWebSocket:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload
            self._received = False
            self.progress_attempts = 0
            self.sent: list[dict[str, Any]] = []

        async def accept(self) -> None:
            return None

        async def close(self, code: int = 1000, reason: str | None = None) -> None:
            return None

        async def receive_json(self) -> dict[str, Any]:
            if not self._received:
                self._received = True
                return self._payload
            raise WebSocketDisconnect()

        async def send_json(self, data: dict[str, Any]) -> None:
            if data.get("event") == "kb_processing_started":
                self.progress_attempts += 1
                raise RuntimeError("transient send failure")
            self.sent.append(data)

    fake_ws = _ProgressFailingWebSocket(
        _event("Tell me about AU Royale", call_session_id=call_id, turn_id="t1").model_dump(mode="json")
    )
    asyncio.run(ws_module.call_websocket(fake_ws, call_id))

    assert fake_ws.progress_attempts == 1
    assert control_ops == [Operation.SEARCH_KNOWLEDGE.value]
    assert len(fake_ws.sent) == 2
    assert fake_ws.sent[0]["turn_id"] == "initial"
    assert fake_ws.sent[1]["event"] == "agent_response"
    assert fake_ws.sent[1]["turn_id"] == "t1"
    assert "AU Royale" in fake_ws.sent[1]["spoken_response"]
    assert state_manager.get_state(call_id) is None
