"""Stage 2 tests for Section B WebSocket VerificationResultEvent dispatch and safe state transitions."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from contracts import (
    AgentResponseEvent,
    AuthLevel,
    ControlResponse,
    ControlStatus,
    Decision,
    ErrorCode,
    ErrorEvent,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers import conversation as conversation_module
from app.handlers.intent_handlers import VERIFICATION_REQUIRED_RESPONSE_TYPE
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
from app.state import state_manager
from app.state.conversation_state import ConversationState, PendingControlRequest


def _transcript_payload(
    transcript: str,
    *,
    call_session_id: str,
    turn_id: str = "t1",
    language: str = "en",
    message_id: UUID | None = None,
) -> dict[str, Any]:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=message_id or uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.96,
        detected_language=language,
        barge_in=False,
    ).model_dump(mode="json")


def _verification_payload(
    *,
    call_session_id: str,
    turn_id: str = "t1",
    verified: bool = True,
    auth_level: str = "L2",
    attempts_left: int = 3,
    verification_locked: bool = False,
    reason: str | None = None,
    message_id: UUID | None = None,
) -> dict[str, Any]:
    return VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=message_id or uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        verified=verified,
        auth_level=AuthLevel(auth_level),
        attempts_left=attempts_left,
        verification_locked=verification_locked,
        reason=reason,
    ).model_dump(mode="json")


def _make_nlu_result(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def _mock_l1_requires_l2_control(
    call_session_id: str,
) -> tuple[ControlClient, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if req.method == "GET" and req.url.path == f"/sessions/{call_session_id}":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_session_id,
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.method == "POST" and req.url.path == "/control":
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected Control API call: {req.method} {req.url}")

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    return client, calls


def _install_balance_nlu_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> list[NLUInput]:
    nlu_inputs: list[NLUInput] = []

    class _SpyProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            nlu_inputs.append(nlu_input)
            return _make_nlu_result(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", _SpyProvider())
    return nlu_inputs


def _enter_awaiting_verification(
    ws: Any,
    *,
    call_session_id: str,
    turn_id: str = "t1",
) -> dict[str, Any]:
    greeting = ws.receive_json()
    assert greeting["event"] == "agent_response"
    ws.send_json(
        _transcript_payload(
            "Show my account balance",
            call_session_id=call_session_id,
            turn_id=turn_id,
        )
    )
    prompt = ws.receive_json()
    assert prompt["response_type"] == VERIFICATION_REQUIRED_RESPONSE_TYPE.value
    assert prompt["turn_id"] == turn_id
    return prompt


def test_valid_verification_result_accepted_without_nlu_history_or_control_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-OK"
    nlu_inputs = _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        calls_before_verification = list(control_calls)

        state_before = state_manager.get_state(call_id)
        assert state_before is not None
        assert len(state_before.conversation_history) == 1
        assert state_before.pending_control_request is not None
        assert state_before.pending_control_request.origin_turn_id == "t1"

        working_state = state_before.model_copy(deep=True)
        event = VerificationResultEvent.model_validate(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=True,
                auth_level="L2",
                attempts_left=3,
                verification_locked=False,
                reason=None,
            )
        )
        parsed_reply = conversation_module.handle_verification_result(event, working_state)

        # Correlation with Section A turn_id and non-completion phrasing
        assert parsed_reply.call_session_id == call_id
        assert parsed_reply.turn_id == "t1"
        assert parsed_reply.response_type is ResponseType.CLARIFICATION
        assert parsed_reply.decision is Decision.CLARIFY
        assert "completed successfully" not in parsed_reply.spoken_response.lower()

        # No NLU call and no extra Section C /sessions GET or /control retry in handle_verification_result
        assert len(nlu_inputs) == 1
        assert control_calls == calls_before_verification

        # Never promote authoritative auth_status from Section A event
        assert working_state.auth_status == "L1"
        # Minimal internal retry readiness recorded while preserving pending_control_request
        assert working_state.verification_ready_for_retry is True
        assert working_state.current_step == "awaiting_control_retry"
        assert working_state.pending_control_request == state_before.pending_control_request
        # Never recorded into conversation_history
        assert working_state.conversation_history == state_before.conversation_history


def test_wrong_pin_keeps_pending_request_prompts_retry_and_skips_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-WRONG-PIN"
    nlu_inputs = _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        calls_before = list(control_calls)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=False,
                auth_level="L1",
                attempts_left=2,
                verification_locked=False,
                reason="wrong_pin",
            )
        )
        reply_two = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply_two.turn_id == "t1"
        assert reply_two.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "2" in reply_two.spoken_response
        assert "keypad" in reply_two.spoken_response.lower()

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=False,
                auth_level="L1",
                attempts_left=1,
                verification_locked=False,
                reason="wrong_pin",
            )
        )
        reply_one = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply_one.turn_id == "t1"
        assert reply_one.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "1 attempt" in reply_one.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.current_step == "awaiting_verification"
        assert state.verification_ready_for_retry is False
        assert state.attempts_left == 1
        assert state.pending_control_request is not None
        assert state.auth_status == "L1"
        assert len(state.conversation_history) == 1

    assert len(nlu_inputs) == 1
    assert control_calls == calls_before


def test_locked_result_clears_l2_pending_request_without_retrying_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-LOCKED-L2"
    nlu_inputs = _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        calls_before = list(control_calls)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=False,
                auth_level="L1",
                attempts_left=0,
                verification_locked=True,
                reason="locked",
            )
        )
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "locked" in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.verification_locked is True
        assert state.attempts_left == 0
        assert state.verification_ready_for_retry is False
        assert state.pending_control_request is None
        assert state.current_step == "completed"
        assert len(state.conversation_history) == 1

    assert len(nlu_inputs) == 1
    assert control_calls == calls_before


def test_locked_result_preserves_l1_lost_or_stolen_card_block_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-LOCKED-L1-LOST"
    _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        state = state_manager.get_state(call_id)
        assert state is not None
        lost_card_req = PendingControlRequest(
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1", "reason": "lost"},
            origin_intent=Intent.BLOCK_CARD,
            required_auth_level=AuthLevel.L1_IDENTIFIED,
            origin_turn_id="t-lost",
            workflow_step="awaiting_verification",
            entities={"card_type": "DEBIT", "card_reason": "LOST"},
        )
        state.current_intent = Intent.BLOCK_CARD.value
        state.current_step = "awaiting_verification"
        state.pending_auth_intent = Intent.BLOCK_CARD.value
        state.pending_control_request = lost_card_req
        assert state_manager.update_state(state)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t-lost",
                verified=False,
                auth_level="L1",
                attempts_left=0,
                verification_locked=True,
                reason="locked",
            )
        )
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.turn_id == "t-lost"
        assert reply.response_type is ResponseType.CLARIFICATION
        assert "lost or stolen" in reply.spoken_response.lower()

        updated = state_manager.get_state(call_id)
        assert updated is not None
        assert updated.verification_locked is True
        assert updated.pending_control_request == lost_card_req

    assert control_calls == [("GET", f"/sessions/{call_id}")]


def test_bank_unavailable_not_treated_as_wrong_pin_and_clears_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-BANK-DOWN"
    _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        calls_before = list(control_calls)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=False,
                auth_level="L1",
                attempts_left=3,
                verification_locked=False,
                reason="bank_unavailable",
            )
        )
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "incorrect" not in reply.spoken_response.lower()
        assert "temporarily unavailable" in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.attempts_left == 3
        assert state.verification_locked is False
        assert state.verification_ready_for_retry is False
        assert state.pending_control_request is None
        assert state.current_step == "completed"
        assert len(state.conversation_history) == 1

    assert control_calls == calls_before


def test_verification_result_without_pending_request_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-NO-PENDING"
    _install_balance_nlu_spy(monkeypatch)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        state = state_manager.get_state(call_id)
        assert state is not None
        state.current_step = "awaiting_verification"
        state.pending_control_request = None
        assert state_manager.update_state(state)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=True,
                auth_level="L2",
            )
        )
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE
        assert err.turn_id == "t1"

        after = state_manager.get_state(call_id)
        assert after is not None
        assert after.verification_ready_for_retry is False
        assert after.conversation_history == []


def test_verification_result_wrong_call_session_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-WRONG-SESSION"
    _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        calls_before = list(control_calls)

        ws.send_json(
            _verification_payload(
                call_session_id="OTHER-CALL-SESSION",
                turn_id="t1",
                verified=True,
                auth_level="L2",
            )
        )
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE
        assert err.call_session_id == call_id
        assert err.turn_id == "t1"

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.current_step == "awaiting_verification"
        assert state.pending_control_request is not None
        assert state.verification_ready_for_retry is False

    assert control_calls == calls_before


def test_verification_result_wrong_turn_id_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-WRONG-TURN"
    _install_balance_nlu_spy(monkeypatch)
    client, control_calls = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        calls_before = list(control_calls)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t-mismatch",
                verified=True,
                auth_level="L2",
            )
        )
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE
        assert err.turn_id == "t-mismatch"

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.current_step == "awaiting_verification"
        assert state.pending_control_request is not None
        assert state.pending_control_request.origin_turn_id == "t1"
        assert state.verification_ready_for_retry is False

    assert control_calls == calls_before


def test_duplicate_verification_message_id_replays_cached_response_and_avoids_cross_event_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-DEDUP"
    _install_balance_nlu_spy(monkeypatch)
    control_post_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal control_post_calls
        if req.method == "GET" and req.url.path == f"/sessions/{call_id}":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.method == "POST" and req.url.path == "/control":
            control_post_calls += 1
            if control_post_calls == 1:
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.REQUIRES,
                        requires=Requirement.AUTH_LEVEL,
                        required_auth_level=AuthLevel.L2_VERIFIED,
                    ).model_dump(mode="json"),
                )
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "accounts": [
                            {
                                "account_type": "savings",
                                "masked_account_no": "XXXXXX4321",
                                "balance": 25000.0,
                            }
                        ]
                    },
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    handler_calls = 0
    real_handler = conversation_module.handle_verification_result

    def spy_handler(event: VerificationResultEvent, state: ConversationState) -> AgentResponseEvent:
        nonlocal handler_calls
        handler_calls += 1
        return real_handler(event, state)

    monkeypatch.setattr("app.api.websocket.handle_verification_result", spy_handler)

    shared_id = uuid4()
    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        # Use shared_id for the transcript event first to prove distinct event types do not collide.
        ws.send_json(
            _transcript_payload(
                "Show my account balance",
                call_session_id=call_id,
                turn_id="t1",
                message_id=shared_id,
            )
        )
        t1_reply = ws.receive_json()
        assert t1_reply["response_type"] == ResponseType.VERIFICATION_REQUIRED.value

        payload = _verification_payload(
            call_session_id=call_id,
            turn_id="t1",
            verified=True,
            auth_level="L2",
            message_id=shared_id,
        )
        ws.send_json(payload)
        first = ws.receive_json()
        ws.send_json(payload)
        second = ws.receive_json()

    assert first == second
    assert first["turn_id"] == "t1"
    assert first["response_type"] == ResponseType.PERSONAL_BANKING_QUERY.value
    assert handler_calls == 1
    assert control_post_calls == 2


def test_verification_result_outside_awaiting_verification_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-WRONG-STEP"
    _install_balance_nlu_spy(monkeypatch)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        state = state_manager.get_state(call_id)
        assert state is not None
        state.current_step = "awaiting_mobile_number"
        state.pending_control_request = PendingControlRequest(
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            required_auth_level=AuthLevel.L2_VERIFIED,
            origin_turn_id="t1",
        )
        assert state_manager.update_state(state)

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=True,
                auth_level="L2",
            )
        )
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE
        assert err.turn_id == "t1"

        after = state_manager.get_state(call_id)
        assert after is not None
        assert after.current_step == "awaiting_mobile_number"
        assert after.verification_ready_for_retry is False


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"verified": True, "verification_locked": True},
        {"verified": True, "auth_level": "L1"},
        {"verified": True, "reason": "wrong_pin"},
        {"verified": False, "verification_locked": False, "reason": "locked"},
        {"verified": False, "verification_locked": False, "attempts_left": 0, "reason": "wrong_pin"},
    ],
)
def test_contradictory_verification_results_rejected(
    monkeypatch: pytest.MonkeyPatch,
    bad_overrides: dict[str, Any],
) -> None:
    call_id = "CS-STAGE2-CONTRADICTORY"
    _install_balance_nlu_spy(monkeypatch)
    client, _ = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")

        payload = _verification_payload(
            call_session_id=call_id,
            turn_id="t1",
            verified=True,
            auth_level="L2",
            attempts_left=3,
            verification_locked=False,
        )
        payload.update(bad_overrides)
        ws.send_json(payload)

        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE
        assert err.turn_id == "t1"

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.current_step == "awaiting_verification"
        assert state.pending_control_request is not None
        assert state.verification_ready_for_retry is False


@pytest.mark.parametrize(
    "extra_payload",
    [
        {"digits": "4821"},
        {"auth_id": "AU-1"},
        {"event": "dtmf", "purpose": "tpin_entry", "digits": "4821", "complete": True},
    ],
)
def test_verification_secrets_and_dtmf_rejected_at_websocket(
    monkeypatch: pytest.MonkeyPatch,
    extra_payload: dict[str, Any],
) -> None:
    call_id = "CS-STAGE2-SECRETS"
    _install_balance_nlu_spy(monkeypatch)
    client, _ = _mock_l1_requires_l2_control(call_id)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        _enter_awaiting_verification(ws, call_session_id=call_id, turn_id="t1")
        payload = _verification_payload(call_session_id=call_id, turn_id="t1")
        payload.update(extra_payload)
        ws.send_json(payload)

        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE


def test_concurrent_duplicate_verification_events_are_serialized_and_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE2-CONCURRENT"
    assert state_manager.create_state(call_id, owner_token="owner") is not None
    state = state_manager.get_state(call_id, owner_token="owner")
    assert state is not None
    state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
    state.current_step = "awaiting_verification"
    state.pending_auth_intent = Intent.PERSONAL_BANKING_QUERY.value
    state.pending_control_request = PendingControlRequest(
        operation=Operation.GET_ACCOUNTS_SUMMARY,
        arguments={},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        required_auth_level=AuthLevel.L2_VERIFIED,
        origin_turn_id="t1",
    )
    assert state_manager.update_state(state, owner_token="owner")

    msg_id = uuid4()
    event = VerificationResultEvent.model_validate(
        _verification_payload(
            call_session_id=call_id,
            turn_id="t1",
            verified=True,
            auth_level="L2",
            message_id=msg_id,
        )
    )

    handler_calls = 0

    async def process_locked_verification() -> AgentResponseEvent:
        nonlocal handler_calls
        lock = state_manager.get_lock(call_id, owner_token="owner")
        assert lock is not None
        async with lock:
            cached = state_manager.get_cached_response(
                call_id,
                event.message_id,
                event_type=event.event.value,
                owner_token="owner",
            )
            if cached is not None:
                return cached
            current = state_manager.get_state(call_id, owner_token="owner")
            assert current is not None
            await asyncio.sleep(0.02)
            handler_calls += 1
            response = conversation_module.handle_verification_result(event, current)
            assert state_manager.update_state(current, owner_token="owner")
            assert state_manager.cache_response(
                call_id,
                event.message_id,
                response,
                event_type=event.event.value,
                owner_token="owner",
            )
            return response

    async def run_concurrent() -> tuple[AgentResponseEvent, AgentResponseEvent]:
        r1, r2 = await asyncio.gather(
            process_locked_verification(),
            process_locked_verification(),
        )
        return r1, r2

    try:
        r1, r2 = asyncio.run(run_concurrent())
    finally:
        state_manager.delete_state(call_id, owner_token="owner")

    assert handler_calls == 1
    assert r1 == r2
    assert r1.turn_id == "t1"
    assert r1.response_type is ResponseType.CLARIFICATION


@pytest.mark.parametrize("language", ["en", "hi", "hinglish", "ml"])
def test_verification_outcome_responses_localized_for_all_languages(language: str) -> None:
    state = ConversationState(
        call_session_id="CS-LOC",
        current_language=language,
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_verification",
        pending_auth_intent=Intent.PERSONAL_BANKING_QUERY.value,
        pending_control_request=PendingControlRequest(
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            required_auth_level=AuthLevel.L2_VERIFIED,
            origin_turn_id="t1",
        ),
    )

    wrong_event = VerificationResultEvent.model_validate(
        _verification_payload(
            call_session_id="CS-LOC",
            turn_id="t1",
            verified=False,
            auth_level="L1",
            attempts_left=2,
            verification_locked=False,
            reason="wrong_pin",
        )
    )
    wrong_resp = conversation_module.handle_verification_result(wrong_event, state.model_copy(deep=True))
    assert wrong_resp.response_language == language
    assert "2" in wrong_resp.spoken_response

    ok_event = VerificationResultEvent.model_validate(
        _verification_payload(
            call_session_id="CS-LOC",
            turn_id="t1",
            verified=True,
            auth_level="L2",
            attempts_left=3,
            verification_locked=False,
        )
    )
    ok_resp = conversation_module.handle_verification_result(ok_event, state.model_copy(deep=True))
    assert ok_resp.response_language == language
    assert ok_resp.spoken_response.strip()
