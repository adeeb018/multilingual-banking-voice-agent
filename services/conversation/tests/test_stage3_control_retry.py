"""Stage 3 tests for retrying PendingControlRequest against /control after verification."""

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
    CardChannel,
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
from app.state.conversation_state import ConversationState, PendingAction, PendingControlRequest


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


def _install_tx_nlu_spy(
    monkeypatch: pytest.MonkeyPatch,
    *,
    count: int = 3,
) -> list[NLUInput]:
    nlu_inputs: list[NLUInput] = []

    class _SpyProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            nlu_inputs.append(nlu_input)
            return _make_nlu_result(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(
                    personal_query_type=PersonalQueryType.TRANSACTIONS,
                    transaction_count=count,
                ),
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", _SpyProvider())
    return nlu_inputs


def _mock_control_flow(
    call_session_id: str,
    on_retry_control: Callable[[dict[str, Any]], httpx.Response],
) -> tuple[ControlClient, list[tuple[str, str, dict[str, Any] | None]]]:
    recorded: list[tuple[str, str, dict[str, Any] | None]] = []
    control_post_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal control_post_count
        body = json.loads(req.content) if req.content else None
        recorded.append((req.method, req.url.path, body))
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
            control_post_count += 1
            if control_post_count == 1:
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.REQUIRES,
                        requires=Requirement.AUTH_LEVEL,
                        required_auth_level=AuthLevel.L2_VERIFIED,
                    ).model_dump(mode="json"),
                )
            assert body is not None
            return on_retry_control(body)
        raise AssertionError(f"Unexpected request: {req.method} {req.url}")

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    return client, recorded


def _seed_pending_request(
    call_session_id: str,
    *,
    operation: Operation = Operation.GET_TRANSACTIONS,
    arguments: dict[str, Any] | None = None,
    origin_intent: Intent = Intent.PERSONAL_BANKING_QUERY,
    required_auth_level: AuthLevel = AuthLevel.L2_VERIFIED,
    origin_turn_id: str = "t1",
    entities: dict[str, Any] | None = None,
    language: str = "en",
) -> PendingControlRequest:
    state = state_manager.get_state(call_session_id)
    assert state is not None
    pending = PendingControlRequest(
        operation=operation,
        arguments=arguments if arguments is not None else {"count": 3},
        origin_intent=origin_intent,
        required_auth_level=required_auth_level,
        origin_turn_id=origin_turn_id,
        workflow_step="awaiting_verification",
        entities=entities if entities is not None else {},
    )
    state.current_language = language
    state.current_intent = origin_intent.value
    state.current_step = "awaiting_verification"
    state.pending_auth_intent = origin_intent.value
    state.pending_control_request = pending
    assert state_manager.update_state(state)
    return pending


def test_successful_verification_triggers_single_exact_control_retry_and_clears_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-SUCCESS"
    nlu_inputs = _install_tx_nlu_spy(monkeypatch, count=3)

    def on_retry(body: dict[str, Any]) -> httpx.Response:
        assert body["call_session_id"] == call_id
        assert body["turn_id"] == "t1"
        if body["operation"] == "get_accounts_summary":
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "accounts": [
                            {
                                "account_ref": "acct_1",
                                "account_type": "SAVINGS",
                                "masked_account_no": "XXXXXX4321",
                                "balance": 10000.0,
                            }
                        ],
                        "total_balance": 10000.0,
                    },
                ).model_dump(mode="json"),
            )
        assert body["operation"] == "get_transactions"
        assert body["arguments"] == {"count": 3, "account_ref": "acct_1"}
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "masked_account_no": "XXXXXX4321",
                    "transactions": [
                        {
                            "date": "2026-12-10",
                            "type": "debit",
                            "amount": 1500.0,
                            "description": "UPI Payment",
                        }
                    ],
                },
            ).model_dump(mode="json"),
        )

    client, recorded = _mock_control_flow(call_id, on_retry)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(
            _transcript_payload(
                "Show my last 3 transactions",
                call_session_id=call_id,
                turn_id="t1",
            )
        )
        t1_prompt = ws.receive_json()
        assert t1_prompt["response_type"] == ResponseType.VERIFICATION_REQUIRED.value

        get_calls_before_retry = [r for r in recorded if r[0] == "GET"]
        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=True,
                auth_level="L2",
                attempts_left=3,
                verification_locked=False,
            )
        )
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.call_session_id == call_id
        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert reply.decision is Decision.PERSONAL_BANKING_QUERY
        assert "one thousand five hundred rupees" in reply.spoken_response.lower()
        assert "UPI Payment" in reply.spoken_response

        # Retry triggered exactly once (resolving account_ref via GET_ACCOUNTS_SUMMARY,
        # then submitting GET_TRANSACTIONS), never called NLU or GET /sessions/{id} during retry
        post_calls = [r for r in recorded if r[0] == "POST" and r[1] == "/control"]
        assert [c[2]["operation"] for c in post_calls] == [
            "get_transactions",
            "get_accounts_summary",
            "get_transactions",
        ]
        assert post_calls[2][2]["arguments"] == {"count": 3, "account_ref": "acct_1"}
        assert [r for r in recorded if r[0] == "GET"] == get_calls_before_retry
        assert len(nlu_inputs) == 1

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.pending_control_request is None
        assert state.pending_auth_intent is None
        assert state.verification_ready_for_retry is False
        assert state.control_retry_in_progress is False
        assert state.control_retry_uncertain is False
        assert state.current_step == "completed"
        # Verification event was never recorded as transcript history and never forged auth_status
        assert len(state.conversation_history) == 1
        assert state.auth_status == "L1"


def test_section_c_refused_after_verified_clears_pending_and_handles_lock_or_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-REFUSED"
    _install_tx_nlu_spy(monkeypatch)

    def on_retry(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REFUSED,
                error_code="verification_locked",
                message="Verification is locked for this call.",
            ).model_dump(mode="json"),
        )

    client, recorded = _mock_control_flow(call_id, on_retry)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_payload("Show transactions", call_session_id=call_id, turn_id="t1"))
        ws.receive_json()

        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "locked" in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.verification_locked is True
        assert state.pending_control_request is None
        assert state.verification_ready_for_retry is False
        assert state.control_retry_in_progress is False
        assert state.current_step == "completed"

    assert len([r for r in recorded if r[1] == "/control"]) == 2


def test_general_refused_after_verified_uses_localized_refusal_and_clears_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-REFUSED-GENERAL"
    _install_tx_nlu_spy(monkeypatch)

    def on_retry(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REFUSED,
                error_code="not_owner",
                message="I can't find that for your profile.",
            ).model_dump(mode="json"),
        )

    client, _ = _mock_control_flow(call_id, on_retry)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_payload("Show transactions", call_session_id=call_id, turn_id="t1"))
        ws.receive_json()

        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "cannot complete" in reply.spoken_response.lower()
        assert "done." not in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.pending_control_request is None
        assert state.current_step == "completed"


def test_unexpected_repeated_requires_auth_level_does_not_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-REPEAT-AUTH"
    _install_tx_nlu_spy(monkeypatch)

    def on_retry(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REQUIRES,
                requires=Requirement.AUTH_LEVEL,
                required_auth_level=AuthLevel.L2_VERIFIED,
            ).model_dump(mode="json"),
        )

    client, recorded = _mock_control_flow(call_id, on_retry)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_payload("Show transactions", call_session_id=call_id, turn_id="t1"))
        ws.receive_json()

        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "no changes were made" in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.pending_control_request is None
        assert state.verification_ready_for_retry is False
        assert state.current_step == "completed"

        # A follow-up VerificationResultEvent cannot loop back into /control
        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE

    assert len([r for r in recorded if r[1] == "/control"]) == 2


def test_requires_confirmation_stages_pending_action_without_claiming_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-CONFIRMATION"
    action_calls = 0
    get_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal action_calls, get_calls
        if req.method == "GET" and req.url.path == f"/sessions/{call_id}":
            get_calls += 1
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
            action_calls += 1
            body = json.loads(req.content)
            assert body["operation"] == "request_card_control"
            assert body["arguments"] == {
                "card_ref": "card_1",
                "channel": CardChannel.ECOM.value,
                "enabled": False,
            }
            assert "action_id" not in body or body["action_id"] is None
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.CONFIRMATION,
                    action_id="AC-1",
                    confirmation_token="tok-123",
                    data={
                        "read_back": {
                            "operation": "request_card_control",
                            "card_type": "debit",
                            "last4": "4821",
                            "channel": "ECOM",
                            "enabled": False,
                        },
                        "expires_in_seconds": 60,
                    },
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected request: {req.method} {req.url}")

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        _seed_pending_request(
            call_id,
            operation=Operation.REQUEST_CARD_CONTROL,
            arguments={"card_ref": "card_1", "channel": CardChannel.ECOM.value, "enabled": False},
            origin_intent=Intent.CARD_CONTROL,
            origin_turn_id="t-ctrl",
            entities={"card_type": "DEBIT", "card_channel": "ECOM", "channel_enabled": False},
        )

        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t-ctrl",
                verified=True,
                auth_level="L2",
            )
        )
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.turn_id == "t-ctrl"
        assert reply.response_type is ResponseType.MISSING_INFORMATION
        assert "confirm" in reply.spoken_response.lower()
        assert "4821" in reply.spoken_response
        assert "done." not in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.current_step == "awaiting_confirmation"
        assert state.pending_control_request is None
        assert state.pending_action == PendingAction(
            action_id="AC-1",
            confirmation_token="tok-123",
            operation=Operation.REQUEST_CARD_CONTROL,
            arguments={"card_ref": "card_1", "channel": "ECOM", "enabled": False},
            read_back={
                "operation": "request_card_control",
                "card_type": "debit",
                "last4": "4821",
                "channel": "ECOM",
                "enabled": False,
            },
        )

    # Staged only; confirmation execution is NOT submitted in Stage 3
    assert action_calls == 1
    assert get_calls == 1


@pytest.mark.parametrize(
    ("retry_builder", "expected_fragment"),
    [
        (
            lambda: httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.FAILED,
                    error_code="bank_unavailable",
                    message="Couldn't reach bank.",
                ).model_dump(mode="json"),
            ),
            "couldn't complete",
        ),
        (
            lambda: httpx.Response(503, json={"detail": "bank_unavailable"}),
            "temporarily unavailable",
        ),
    ],
)
def test_failed_and_unavailable_retry_outcomes_are_localized_and_exit_retry_state(
    monkeypatch: pytest.MonkeyPatch,
    retry_builder: Callable[[], httpx.Response],
    expected_fragment: str,
) -> None:
    call_id = "CS-STAGE3-FAILED"
    _install_tx_nlu_spy(monkeypatch)
    client, _ = _mock_control_flow(call_id, lambda _body: retry_builder())
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_payload("Show transactions", call_session_id=call_id, turn_id="t1"))
        ws.receive_json()

        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert expected_fragment in reply.spoken_response.lower()
        assert "done." not in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.pending_control_request is None
        assert state.verification_ready_for_retry is False
        assert state.control_retry_in_progress is False
        assert state.current_step == "completed"


def test_duplicate_and_distinct_verification_events_cannot_submit_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-NO-DOUBLE-SUBMIT"
    _install_tx_nlu_spy(monkeypatch)
    control_post_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal control_post_count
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
            control_post_count += 1
            if control_post_count == 1:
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
                    data={"accounts": []},
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_payload("Show accounts", call_session_id=call_id, turn_id="t1"))
        ws.receive_json()

        msg_id = uuid4()
        payload = _verification_payload(
            call_session_id=call_id,
            turn_id="t1",
            verified=True,
            message_id=msg_id,
        )
        ws.send_json(payload)
        first = ws.receive_json()
        ws.send_json(payload)
        second = ws.receive_json()
        assert first == second

        # Distinct message_id for the same turn is rejected once retry completed
        ws.send_json(
            _verification_payload(
                call_session_id=call_id,
                turn_id="t1",
                verified=True,
                message_id=uuid4(),
            )
        )
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE

    assert control_post_count == 2


def test_concurrent_verification_events_submit_control_strictly_once() -> None:
    call_id = "CS-STAGE3-CONCURRENT"
    assert state_manager.create_state(call_id, owner_token="owner") is not None
    _seed_pending_request(
        call_id,
        operation=Operation.GET_ACCOUNTS_SUMMARY,
        arguments={},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        origin_turn_id="t1",
    )

    submit_calls = 0

    class _SlowControlClient:
        is_configured = True

        async def submit_control(self, request: object) -> ControlResponse:
            nonlocal submit_calls
            submit_calls += 1
            await asyncio.sleep(0.03)
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"accounts": []},
            )

    msg_1 = uuid4()
    msg_2 = uuid4()
    ev_1 = VerificationResultEvent.model_validate(
        _verification_payload(call_session_id=call_id, turn_id="t1", verified=True, message_id=msg_1)
    )
    ev_2 = VerificationResultEvent.model_validate(
        _verification_payload(call_session_id=call_id, turn_id="t1", verified=True, message_id=msg_2)
    )
    slow_client = _SlowControlClient()

    async def process_ws_like(event: VerificationResultEvent) -> AgentResponseEvent | str:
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
            try:
                conversation_module.handle_verification_result(event, current)
                response = await conversation_module.retry_pending_control_request(
                    event,
                    current,
                    control_client=slow_client,  # type: ignore[arg-type]
                    on_before_submit=lambda st: state_manager.update_state(st, owner_token="owner"),
                )
            except conversation_module.InvalidVerificationResultError:
                return "rejected"
            state_manager.update_state(current, owner_token="owner")
            state_manager.cache_response(
                call_id,
                event.message_id,
                response,
                event_type=event.event.value,
                owner_token="owner",
            )
            return response

    async def run_all() -> tuple[Any, Any, Any]:
        return await asyncio.gather(
            process_ws_like(ev_1),
            process_ws_like(ev_1),
            process_ws_like(ev_2),
        )

    try:
        r1, r2, r3 = asyncio.run(run_all())
    finally:
        state_manager.delete_state(call_id, owner_token="owner")

    assert submit_calls == 1
    assert isinstance(r1, AgentResponseEvent)
    assert r2 == r1
    assert r3 == "rejected"


def test_network_timeout_marks_uncertain_preserves_pending_and_blocks_duplicate_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-TIMEOUT"
    _install_tx_nlu_spy(monkeypatch)
    control_post_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal control_post_count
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
            control_post_count += 1
            if control_post_count == 1:
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.REQUIRES,
                        requires=Requirement.AUTH_LEVEL,
                        required_auth_level=AuthLevel.L2_VERIFIED,
                    ).model_dump(mode="json"),
                )
            raise httpx.ReadTimeout("Control timed out after send", request=req)
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_payload("Show transactions", call_session_id=call_id, turn_id="t1"))
        ws.receive_json()

        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "could not confirm" in reply.spoken_response.lower()

        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.control_retry_uncertain is True
        assert state.control_retry_in_progress is False
        assert state.verification_ready_for_retry is False
        assert state.current_step == "control_retry_uncertain"
        assert state.pending_control_request is not None

        # A subsequent VerificationResultEvent cannot trigger a duplicate retry
        ws.send_json(_verification_payload(call_session_id=call_id, turn_id="t1", verified=True))
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE

    assert control_post_count == 2


def test_websocket_send_failure_after_control_retry_does_not_rollback_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-NO-ROLLBACK"
    assert state_manager.create_state(call_id, owner_token="owner") is not None
    _seed_pending_request(
        call_id,
        operation=Operation.GET_ACCOUNTS_SUMMARY,
        arguments={},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        origin_turn_id="t1",
    )

    pre_turn_state = state_manager.get_state(call_id, owner_token="owner")
    assert pre_turn_state is not None

    from app.api import websocket as websocket_module

    class _FailingWebSocket:
        async def send_json(self, _data: dict[str, Any]) -> None:
            raise RuntimeError("socket dropped during send")

    async def run_deliver() -> None:
        after_retry = pre_turn_state.model_copy(deep=True)
        after_retry.pending_control_request = None
        after_retry.current_step = "completed"
        assert state_manager.update_state(after_retry, owner_token="owner")
        resp = AgentResponseEvent(
            event="agent_response",
            schema_version=1,
            message_id=uuid4(),
            call_session_id=call_id,
            turn_id="t1",
            occurred_at=datetime.now(UTC),
            spoken_response="Here is your account summary.",
            response_language="en",
            decision=Decision.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
        )
        with pytest.raises(RuntimeError):
            await websocket_module._deliver_and_cache_response(
                _FailingWebSocket(),  # type: ignore[arg-type]
                call_session_id=call_id,
                message_id=uuid4(),
                event_type="verification_result",
                response=resp,
                rollback_state=None,
                owner_token="owner",
            )

    try:
        asyncio.run(run_deliver())
        persisted = state_manager.get_state(call_id, owner_token="owner")
        assert persisted is not None
        assert persisted.pending_control_request is None
        assert persisted.current_step == "completed"
    finally:
        state_manager.delete_state(call_id, owner_token="owner")


def test_cancellation_during_verification_or_uncertain_outcome_clears_pending_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-CANCEL"

    async def fake_analyze(*_args: Any, **_kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.CANCELLATION)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        _seed_pending_request(call_id, origin_turn_id="t1")
        state = state_manager.get_state(call_id)
        assert state is not None
        state.control_retry_uncertain = True
        state.current_step = "control_retry_uncertain"
        assert state_manager.update_state(state)

        ws.send_json(_transcript_payload("Cancel", call_session_id=call_id, turn_id="t2"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.CANCELLED

        after = state_manager.get_state(call_id)
        assert after is not None
        assert after.pending_control_request is None
        assert after.control_retry_uncertain is False
        assert after.control_retry_in_progress is False
        assert after.verification_ready_for_retry is False


def test_l1_lost_stolen_card_block_preserved_on_lock_and_section_c_decides_when_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-STAGE3-L1-LOST"
    assert state_manager.create_state(call_id, owner_token="owner") is not None
    lost_req = _seed_pending_request(
        call_id,
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_ref": "card_1", "reason": "lost"},
        origin_intent=Intent.BLOCK_CARD,
        required_auth_level=AuthLevel.L1_IDENTIFIED,
        origin_turn_id="t1",
        entities={"card_type": "DEBIT", "card_reason": "LOST"},
    )

    try:
        # Locked verification event preserves L1 lost/stolen card block and does NOT retry
        st = state_manager.get_state(call_id, owner_token="owner")
        assert st is not None
        locked_ev = VerificationResultEvent.model_validate(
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
        conversation_module.handle_verification_result(locked_ev, st)
        assert st.pending_control_request == lost_req
        assert st.verification_ready_for_retry is False

        # Direct retry with Section C staging lost/stolen card block (Section C decides)
        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            assert body["operation"] == "request_card_block"
            assert body["arguments"] == {"card_ref": "card_1", "reason": "lost"}
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.CONFIRMATION,
                    action_id="AC-LOST-1",
                    confirmation_token="tok-lost-1",
                    data={
                        "read_back": {
                            "operation": "request_card_block",
                            "card_type": "debit",
                            "last4": "4821",
                            "reason": "lost",
                        },
                        "expires_in_seconds": 60,
                    },
                ).model_dump(mode="json"),
            )

        client = ControlClient(
            base_url="http://control.test",
            timeout_seconds=2.0,
            transport=httpx.MockTransport(handler),
        )
        st.current_step = "awaiting_control_retry"
        st.verification_ready_for_retry = True
        verified_ev = VerificationResultEvent.model_validate(
            _verification_payload(call_session_id=call_id, turn_id="t1", verified=True, auth_level="L2")
        )
        resp = asyncio.run(
            conversation_module.retry_pending_control_request(
                verified_ev,
                st,
                control_client=client,
            )
        )
        assert resp.response_type is ResponseType.MISSING_INFORMATION
        assert "4821" in resp.spoken_response
        assert st.pending_action is not None
        assert st.pending_action.action_id == "AC-LOST-1"
    finally:
        state_manager.delete_state(call_id, owner_token="owner")


def test_action_success_without_reference_id_is_treated_as_uncertain() -> None:
    call_id = "CS-STAGE3-NO-REF"
    state = ConversationState(
        call_session_id=call_id,
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_control_retry",
        verification_ready_for_retry=True,
        pending_auth_intent=Intent.BLOCK_CARD.value,
        pending_control_request=PendingControlRequest(
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            origin_intent=Intent.BLOCK_CARD,
            required_auth_level=AuthLevel.L2_VERIFIED,
            origin_turn_id="t1",
        ),
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id="AC-1",
                data={"operation": "request_card_block"},
            ).model_dump(mode="json"),
        )

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    ev = VerificationResultEvent.model_validate(
        _verification_payload(call_session_id=call_id, turn_id="t1", verified=True, auth_level="L2")
    )
    resp = asyncio.run(
        conversation_module.retry_pending_control_request(ev, state, control_client=client)
    )
    assert resp.response_type is ResponseType.WORKFLOW_UNAVAILABLE
    assert "could not confirm" in resp.spoken_response.lower()
    assert state.control_retry_uncertain is True
    assert state.current_step == "control_retry_uncertain"
    assert state.pending_control_request is not None
