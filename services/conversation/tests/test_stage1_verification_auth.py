"""Stage 1 tests for Section C REQUIRES(auth_level) handling and pending request preservation."""

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AgentResponseEvent,
    AuthLevel,
    CardChannel,
    ControlResponse,
    ControlStatus,
    Operation,
    Requirement,
    UserTranscriptEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import (
    VERIFICATION_REQUIRED_RESPONSE_TYPE,
    _complete_workflow,
    handle_requires_auth_level,
    submit_control_for_operation,
)
from app.main import app
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.response import ResponseKey, banking_formatter, response_service
from app.router.intent_router import RouteTarget, route_intent
from app.state import state_manager
from app.state.conversation_state import ConversationState, PendingControlRequest


def _make_event(
    transcript: str,
    *,
    call_session_id: str = "CS-STAGE1",
    turn_id: str = "t1",
    language: str = "en",
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.96,
        detected_language=language,
        barge_in=False,
    )


def _ws_payload(
    transcript: str,
    *,
    call_session_id: str = "CS-STAGE1-WS",
    turn_id: str = "t1",
    language: str = "en",
) -> dict[str, Any]:
    return {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": str(uuid4()),
        "call_session_id": call_session_id,
        "turn_id": turn_id,
        "occurred_at": datetime.now(UTC).isoformat(),
        "transcript": transcript,
        "stt_confidence": 0.96,
        "detected_language": language,
        "barge_in": False,
    }


def _make_nlu_result(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
    confidence: float = 0.95,
    confirmation_signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=confirmation_signal,
    )


def _mock_control(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[ControlClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(recording_handler),
    )
    return client, requests


def test_personal_banking_requires_auth_level_preserves_request_and_prompts_keypad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nlu_inputs: list[NLUInput] = []

    class _SpyProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            nlu_inputs.append(nlu_input)
            return _make_nlu_result(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(
                    personal_query_type=PersonalQueryType.TRANSACTIONS,
                    transaction_count=3,
                ),
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", _SpyProvider())

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/sessions/CS-L1-REQ":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-L1-REQ",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.method == "POST" and req.url.path == "/control":
            body = json.loads(req.content)
            assert body["operation"] == "get_transactions"
            assert body["arguments"] == {"count": 3}
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client, requests = _mock_control(handler)
    state = ConversationState(call_session_id="CS-L1-REQ")

    resp = asyncio.run(
        process_turn(
            _make_event("Show my last 3 transactions", call_session_id="CS-L1-REQ"),
            state,
            control_client=client,
        )
    )

    # Validates AgentResponseEvent envelope and coordinated response_type fallback/value
    assert isinstance(resp, AgentResponseEvent)
    assert resp.response_type == VERIFICATION_REQUIRED_RESPONSE_TYPE
    assert resp.response_language == "en"
    assert "keypad" in resp.spoken_response.lower()
    assert "t-pin" in resp.spoken_response.lower()

    # Pending request, originating intent, and workflow context are preserved
    assert state.current_step == "awaiting_verification"
    assert state.current_intent == Intent.PERSONAL_BANKING_QUERY.value
    assert state.pending_auth_intent == Intent.PERSONAL_BANKING_QUERY.value
    assert state.entities == {
        "personal_query_type": "TRANSACTIONS",
        "transaction_count": 3,
    }
    assert state.pending_control_request == PendingControlRequest(
        operation=Operation.GET_TRANSACTIONS,
        arguments={"count": 3},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        required_auth_level=AuthLevel.L2_VERIFIED,
        origin_turn_id="t1",
        workflow_step="submitting_personal_banking_query",
        entities={
            "personal_query_type": "TRANSACTIONS",
            "transaction_count": 3,
        },
    )

    # Control /control called strictly once; NLU called once for user utterance only
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", "/sessions/CS-L1-REQ"),
        ("POST", "/control"),
    ]
    assert len(nlu_inputs) == 1

    # Subsequent non-credential utterance while awaiting_verification re-prompts keypad
    # without re-executing the banking operation against Section C
    follow_up = asyncio.run(
        process_turn(
            _make_event("Okay, wait a second", call_session_id="CS-L1-REQ", turn_id="t2"),
            state,
            control_client=client,
        )
    )
    assert follow_up.response_type == VERIFICATION_REQUIRED_RESPONSE_TYPE
    assert "keypad" in follow_up.spoken_response.lower()
    assert state.current_step == "awaiting_verification"
    assert state.pending_control_request is not None
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("language", "expected_fragment"),
    [
        ("en", "keypad"),
        ("hi", "कीपैड"),
        ("hinglish", "keypad"),
        ("ml", "കീപാഡ്"),
    ],
)
def test_requires_auth_level_localized_across_all_four_languages(
    language: str,
    expected_fragment: str,
) -> None:
    ctrl_resp = ControlResponse(
        status=ControlStatus.REQUIRES,
        requires=Requirement.AUTH_LEVEL,
        required_auth_level=AuthLevel.L2_VERIFIED,
    )
    formatted = banking_formatter.format_control_response(
        Operation.REQUEST_CARD_CONTROL,
        ctrl_resp,
        language,
    )
    assert formatted.language == language
    assert expected_fragment in formatted.text
    assert (
        formatted.text
        == response_service.get_response(ResponseKey.ASK_KEYPAD_TPIN, language).text
    )

    state = ConversationState(
        call_session_id="CS-LOC",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="collecting_control_details",
        entities={"card_type": "DEBIT", "card_channel": "ECOM", "channel_enabled": False},
    )
    event_resp = handle_requires_auth_level(
        _make_event("Disable ECOM", call_session_id="CS-LOC", language=language),
        state,
        operation=Operation.REQUEST_CARD_CONTROL,
        arguments={"card_ref": "card_1", "channel": CardChannel.ECOM.value, "enabled": False},
        origin_intent=Intent.CARD_CONTROL,
        control_response=ctrl_resp,
        language=language,
    )
    assert event_resp.response_language == language
    assert event_resp.response_type == VERIFICATION_REQUIRED_RESPONSE_TYPE
    assert expected_fragment in event_resp.spoken_response
    assert state.pending_control_request is not None
    assert state.pending_control_request.operation is Operation.REQUEST_CARD_CONTROL
    assert state.pending_control_request.origin_intent is Intent.CARD_CONTROL


def test_spoken_pin_during_awaiting_verification_blocked_from_llm_history_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    nlu_inputs: list[NLUInput] = []

    class _SpyProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            nlu_inputs.append(nlu_input)
            return _make_nlu_result(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", _SpyProvider())

    control_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal control_calls
        if req.method == "GET" and req.url.path == "/sessions/CS-PIN-SEC":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-PIN-SEC",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.method == "POST" and req.url.path == "/control":
            control_calls += 1
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client, _ = _mock_control(handler)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect("/ws/call/CS-PIN-SEC") as ws:
        ws.receive_json()

        ws.send_json(_ws_payload("What is my balance?", call_session_id="CS-PIN-SEC", turn_id="t1"))
        t1 = ws.receive_json()
        assert t1["response_type"] == VERIFICATION_REQUIRED_RESPONSE_TYPE.value

        # Caller mistakenly speaks a 4-digit PIN -> blocked before LLM, history scrubbed
        ws.send_json(_ws_payload("4821", call_session_id="CS-PIN-SEC", turn_id="t2"))
        t2 = ws.receive_json()
        assert t2["response_type"] == "missing_information"
        assert "never share your pin" in t2["spoken_response"].lower()

        # Caller mistakenly says "my pin is 9876" -> blocked before LLM, history scrubbed
        ws.send_json(_ws_payload("My PIN is 9876", call_session_id="CS-PIN-SEC", turn_id="t3"))
        t3 = ws.receive_json()
        assert t3["response_type"] == "missing_information"

        stored_state = state_manager.get_state("CS-PIN-SEC")
        assert stored_state is not None
        assert stored_state.current_step == "awaiting_verification"
        assert stored_state.pending_control_request is not None
        serialized = stored_state.model_dump_json()
        assert "4821" not in serialized
        assert "9876" not in serialized

    assert len(nlu_inputs) == 1
    assert control_calls == 1
    assert "4821" not in caplog.text
    assert "9876" not in caplog.text


def test_pending_request_survives_workflow_completion_and_identification_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pending_req = PendingControlRequest(
        operation=Operation.GET_ACCOUNTS_SUMMARY,
        arguments={},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        required_auth_level=AuthLevel.L2_VERIFIED,
        origin_turn_id="t1",
        workflow_step="submitting_personal_banking_query",
        entities={"personal_query_type": "ACCOUNTS_SUMMARY"},
    )
    state = ConversationState(
        call_session_id="CS-PRESERVE",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_verification",
        pending_auth_intent=Intent.PERSONAL_BANKING_QUERY.value,
        pending_control_request=pending_req,
    )

    # Normal workflow completion must NOT clear pending_control_request
    _complete_workflow(state)
    assert state.pending_control_request == pending_req
    assert state.pending_auth_intent == Intent.PERSONAL_BANKING_QUERY.value

    # Mobile identification transition must NOT clear pending_control_request
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/sessions/CS-PRESERVE/identify":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-PRESERVE",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.method == "GET" and req.url.path == "/sessions/CS-PRESERVE":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-PRESERVE",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client, _ = _mock_control(handler)
    state.current_step = "awaiting_mobile_number"
    monkeypatch.setattr(
        nlu_service,
        "analyze",
        lambda *a, **kw: pytest.fail("NLU should not run for identification step"),
    )

    ident_resp = asyncio.run(
        process_turn(
            _make_event("7107420369", call_session_id="CS-PRESERVE", turn_id="t-id"),
            state,
            control_client=client,
        )
    )
    assert "71XXXXXX69" in ident_resp.spoken_response
    assert state.pending_control_request == pending_req
    assert "7107420369" not in state.model_dump_json()


def test_awaiting_verification_workflow_switch_rejection_and_explicit_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pending_req = PendingControlRequest(
        operation=Operation.GET_CARDS,
        arguments={},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        required_auth_level=AuthLevel.L2_VERIFIED,
        origin_turn_id="t1",
        workflow_step="submitting_personal_banking_query",
        entities={"personal_query_type": "CARDS"},
    )
    state = ConversationState(
        call_session_id="CS-SW-VER",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_verification",
        entities={"personal_query_type": "CARDS"},
        pending_auth_intent=Intent.PERSONAL_BANKING_QUERY.value,
        pending_control_request=pending_req,
    )

    results = iter(
        [
            _make_nlu_result(Intent.BLOCK_CARD, entities=NLUEntities(card_type="DEBIT")),
            _make_nlu_result(Intent.CONFIRMATION, confirmation_signal=ConfirmationSignal.NO),
            _make_nlu_result(Intent.CANCELLATION),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    # Competing confident intent triggers switch confirmation, preserving pending_control_request
    switch_resp = asyncio.run(
        process_turn(
            _make_event("Block my debit card", call_session_id="CS-SW-VER", turn_id="t1"),
            state,
        )
    )
    assert switch_resp.response_type == "workflow_switch_confirmation"
    assert state.pending_switch is not None
    assert state.pending_switch.previous_pending_control_request == pending_req

    # Rejecting switch restores awaiting_verification and re-prompts keypad PIN
    reject_resp = asyncio.run(
        process_turn(
            _make_event("No", call_session_id="CS-SW-VER", turn_id="t2"),
            state,
        )
    )
    assert reject_resp.response_type == VERIFICATION_REQUIRED_RESPONSE_TYPE
    assert state.current_step == "awaiting_verification"
    assert state.pending_control_request == pending_req

    # Explicit cancellation clears pending_control_request
    cancel_resp = asyncio.run(
        process_turn(
            _make_event("Cancel", call_session_id="CS-SW-VER", turn_id="t3"),
            state,
        )
    )
    assert cancel_resp.response_type == "cancelled"
    assert state.pending_control_request is None
    assert state.current_step == "awaiting_transcript"


def test_submit_control_for_operation_direct_card_block_requires_auth() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/control"
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REQUIRES,
                requires=Requirement.AUTH_LEVEL,
                required_auth_level=AuthLevel.L2_VERIFIED,
            ).model_dump(mode="json"),
        )

    client, _ = _mock_control(handler)
    state = ConversationState(
        call_session_id="CS-DIRECT-ACT",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="selecting_card",
        entities={"card_type": "DEBIT", "card_last4": "4821"},
    )
    nlu_res = _make_nlu_result(Intent.BLOCK_CARD)

    resp = asyncio.run(
        submit_control_for_operation(
            _make_event("Block card 4821", call_session_id="CS-DIRECT-ACT"),
            nlu_res,
            state,
            client,
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_type": "debit", "last4": "4821"},
            origin_intent=Intent.BLOCK_CARD,
            response_type=VERIFICATION_REQUIRED_RESPONSE_TYPE,
            workflow_step="selecting_card",
        )
    )

    assert resp.response_type == VERIFICATION_REQUIRED_RESPONSE_TYPE
    assert state.current_step == "awaiting_verification"
    assert state.pending_control_request is not None
    assert state.pending_control_request.operation is Operation.REQUEST_CARD_BLOCK
    assert state.pending_control_request.arguments == {"card_type": "debit", "last4": "4821"}
    assert route_intent(_make_nlu_result(Intent.UNKNOWN), state).target == RouteTarget.CONTINUE_WORKFLOW
