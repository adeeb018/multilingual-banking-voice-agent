"""Stage 6 tests for Section C confirmation execution and cancellation in Section B."""

import asyncio
import importlib
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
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
    DtmfEvent,
    DtmfPurpose,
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
from app.main import app as conversation_app
from app.nlu import nlu_service
from app.nlu.schemas import (
    CardBlockReason,
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    Sentiment,
)
from app.state import state_manager
from app.state.conversation_state import ConversationState, PendingAction

from tests.test_stage4_cross_service_integration import (
    _load_control_package,
    _TestKnowledgeBase,
    _ToggleableBank,
)

_load_control_package()
control_audit_mod = importlib.import_module("control_app.audit")
control_demo_mod = importlib.import_module("control_app.demo_bank")
control_main_mod = importlib.import_module("control_app.main")


@pytest.fixture()
def real_bc_stack(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    audit_sink = control_audit_mod.MemoryAuditSink()
    bank = _ToggleableBank(control_demo_mod.demo_bank("4821"))
    control_app = control_main_mod.create_app(
        bank=bank,
        audit=audit_sink,
        knowledge=_TestKnowledgeBase(),
    )
    async_http = httpx.AsyncClient(
        base_url="http://control.local",
        transport=httpx.ASGITransport(app=control_app),
        timeout=5.0,
    )
    client = ControlClient(
        base_url="http://control.local",
        timeout_seconds=5.0,
        http_client=async_http,
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    try:
        yield {
            "control_app": control_app,
            "audit_sink": audit_sink,
            "bank": bank,
            "section_a": TestClient(control_app),
            "ws_client": TestClient(conversation_app),
            "b_to_c_client": client,
        }
    finally:
        asyncio.run(async_http.aclose())


def _transcript(
    text: str,
    *,
    call_session_id: str,
    turn_id: str,
    language: str = "en",
    message_id: Any | None = None,
) -> dict[str, Any]:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=message_id or uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=text,
        stt_confidence=0.97,
        detected_language=language,
        barge_in=False,
    ).model_dump(mode="json")


def _dtmf(call_session_id: str, turn_id: str, digits: str) -> dict[str, Any]:
    return DtmfEvent(
        event="dtmf",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        purpose=DtmfPurpose.TPIN_ENTRY,
        digits=digits,
        complete=True,
    ).model_dump(mode="json")


def _verification_event(tpin_result: dict[str, Any], *, turn_id: str) -> dict[str, Any]:
    return VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=tpin_result["call_session_id"],
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        verified=tpin_result["verified"],
        auth_level=AuthLevel(tpin_result["auth_level"]),
        attempts_left=tpin_result["attempts_left"],
        verification_locked=tpin_result["verification_locked"],
        reason=tpin_result.get("reason"),
    ).model_dump(mode="json")


def _make_nlu(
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
        confidence=0.96,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def _stub_nlu(monkeypatch: pytest.MonkeyPatch, results: list[NLUResult]) -> list[NLUInput]:
    seen: list[NLUInput] = []
    it = iter(results)

    class _Provider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            seen.append(nlu_input)
            return next(it).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", _Provider())
    return seen


def _stage_debit_control_via_real_flow(
    ws: Any,
    section_a: TestClient,
    *,
    call_id: str,
) -> PendingAction:
    ws.receive_json()
    ws.send_json(_transcript("Enable online transactions on my debit card 3257", call_session_id=call_id, turn_id="t1"))
    verify_prompt = AgentResponseEvent.model_validate(ws.receive_json())
    assert verify_prompt.response_type is ResponseType.VERIFICATION_REQUIRED

    tpin = section_a.post("/dtmf", json=_dtmf(call_id, "t1", "4821")).json()
    ws.send_json(_verification_event(tpin, turn_id="t1"))
    confirm_prompt = AgentResponseEvent.model_validate(ws.receive_json())
    assert confirm_prompt.response_type is ResponseType.MISSING_INFORMATION

    st = state_manager.get_state(call_id)
    assert st is not None and st.pending_action is not None
    assert st.current_step == "awaiting_confirmation"
    return st.pending_action


def test_1_and_2_and_12_yes_executes_with_stored_token_reports_ref_and_never_leaks_token(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    call_id = "CALL-STAGE6-CONFIRM-OK"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    nlu_inputs = _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.CARD_CONTROL,
                entities=NLUEntities(
                    card_type=CardType.DEBIT,
                    card_last4="3257",
                    card_channel=CardChannel.ECOM,
                    channel_enabled=True,
                ),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        staged = _stage_debit_control_via_real_flow(ws, section_a, call_id=call_id)
        secret_token = staged.confirmation_token
        assert secret_token not in repr(staged)

        # User says YES (no NLU call should happen!)
        ws.send_json(_transcript("Yes, go ahead", call_session_id=call_id, turn_id="t2"))
        done_reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert done_reply.turn_id == "t2"
        assert done_reply.response_type is ResponseType.OTHER_BANKING_ACTION
        assert "done." in done_reply.spoken_response.lower()
        assert "reference id:" in done_reply.spoken_response.lower()
        assert done_reply.card_display is not None
        assert done_reply.card_display.last4 == "3257"
        assert done_reply.card_display.channels == {"ECOM": True}
        assert done_reply.card_display.reference_id is not None
        assert secret_token not in done_reply.spoken_response

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_action is None
        assert st.current_step == "completed"
        assert secret_token not in st.model_dump_json()
        assert secret_token not in repr(st)

    # NLU ran strictly once (for turn 1), never on confirmation YES turn
    assert len(nlu_inputs) == 1
    assert secret_token not in caplog.text
    assert any(
        rec.operation_requested is Operation.REQUEST_CARD_CONTROL
        and rec.action_id == staged.action_id
        and rec.confirmation_status == "confirmed"
        and rec.bank_result == "success"
        and rec.reference_id is not None
        for rec in audit_sink.records
    )


def test_3_and_4_no_calls_cancel_api_and_clears_pending_state(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE6-CANCEL-OK"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    nlu_inputs = _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.CARD_CONTROL,
                entities=NLUEntities(
                    card_type=CardType.DEBIT,
                    card_last4="3257",
                    card_channel=CardChannel.ECOM,
                    channel_enabled=True,
                ),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        staged = _stage_debit_control_via_real_flow(ws, section_a, call_id=call_id)

        ws.send_json(_transcript("No, cancel it", call_session_id=call_id, turn_id="t2"))
        cancel_reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert cancel_reply.turn_id == "t2"
        assert cancel_reply.response_type is ResponseType.CANCELLED
        assert "cancelled" in cancel_reply.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_action is None
        assert st.current_step == "completed"

    assert len(nlu_inputs) == 1
    assert any(
        rec.operation_requested is Operation.REQUEST_CARD_CONTROL
        and rec.action_id == staged.action_id
        and rec.confirmation_status == "declined"
        for rec in audit_sink.records
    )
    assert not any(rec.bank_result == "success" for rec in audit_sink.records)


@pytest.mark.parametrize(
    ("language", "ambiguous_text"),
    [
        ("en", "Maybe, what are the fees?"),
        ("hi", "शायद, पहले शुल्क बताइए?"),
        ("hinglish", "Pata nahi, ruko ek second"),
        ("ml", "അറിയാം പക്ഷെ ഫീസ് എത്രയാണ്?"),
    ],
)
def test_5_ambiguous_or_unrelated_response_makes_no_api_call_and_localizes_clarification(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    ambiguous_text: str,
) -> None:
    call_id = f"CALL-STAGE6-AMBIG-{language}"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    nlu_inputs = _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.LOST),
                language=language,
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Lost debit card", call_session_id=call_id, turn_id="t1", language=language))
        AgentResponseEvent.model_validate(ws.receive_json())
        records_before = len(audit_sink.records)

        st_before = state_manager.get_state(call_id)
        assert st_before is not None and st_before.pending_action is not None

        ws.send_json(_transcript(ambiguous_text, call_session_id=call_id, turn_id="t2", language=language))
        clarify = AgentResponseEvent.model_validate(ws.receive_json())
        assert clarify.turn_id == "t2"
        assert clarify.response_type is ResponseType.CONFIRMATION_CLARIFICATION
        assert clarify.response_language == language
        assert len(audit_sink.records) == records_before

        st_after = state_manager.get_state(call_id)
        assert st_after is not None
        assert st_after.pending_action == st_before.pending_action
        assert st_after.current_step == "awaiting_confirmation"

    assert len(nlu_inputs) == 1


def test_6_repeated_yes_same_and_different_message_ids_never_execute_twice(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE6-REPEAT-YES"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.CARD_CONTROL,
                entities=NLUEntities(
                    card_type=CardType.DEBIT,
                    card_last4="3257",
                    card_channel=CardChannel.ECOM,
                    channel_enabled=True,
                ),
            ),
            # Turn t3 ("Yes" with a brand new message_id after completion) goes to normal NLU/routing, NOT execution
            _make_nlu(Intent.CONFIRMATION),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        _stage_debit_control_via_real_flow(ws, section_a, call_id=call_id)

        yes_id = uuid4()
        yes_payload = _transcript("Yes", call_session_id=call_id, turn_id="t2", message_id=yes_id)
        ws.send_json(yes_payload)
        r1 = ws.receive_json()
        ws.send_json(yes_payload)
        r2 = ws.receive_json()
        assert r1 == r2

        ws.send_json(_transcript("Yes", call_session_id=call_id, turn_id="t3"))
        r3 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r3.response_type is not ResponseType.OTHER_BANKING_ACTION

    executed = [
        rec for rec in audit_sink.records
        if rec.operation_requested is Operation.REQUEST_CARD_CONTROL and rec.bank_result == "success"
    ]
    assert len(executed) == 1


def test_7_concurrent_yes_requests_do_not_execute_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_yes_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.CONFIRMATION,
            confidence=0.98,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.YES,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_yes_nlu)
    call_id = "CALL-STAGE6-CONCURRENT-YES"
    assert state_manager.create_state(call_id, owner_token="owner") is not None
    st = state_manager.get_state(call_id, owner_token="owner")
    assert st is not None
    st.current_intent = Intent.BLOCK_CARD.value
    st.current_step = "awaiting_confirmation"
    st.pending_action = PendingAction(
        action_id="AC-1",
        confirmation_token="tok-secret-1",
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_ref": "card_1"},
        read_back={"operation": "request_card_block", "card_type": "debit", "last4": "3257"},
    )
    assert state_manager.update_state(st, owner_token="owner")

    submit_calls = 0

    class _SlowControlClient:
        is_configured = True

        async def submit_control(self, _req: object) -> ControlResponse:
            nonlocal submit_calls
            submit_calls += 1
            await asyncio.sleep(0.03)
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id="AC-1",
                reference_id="REF-900",
                data={"operation": "request_card_block"},
            )

    slow_client = _SlowControlClient()
    ev_1 = UserTranscriptEvent.model_validate(_transcript("Yes", call_session_id=call_id, turn_id="t2"))
    ev_2 = UserTranscriptEvent.model_validate(_transcript("Yes", call_session_id=call_id, turn_id="t3"))

    async def send_yes(ev: UserTranscriptEvent) -> AgentResponseEvent:
        lock = state_manager.get_lock(call_id, owner_token="owner")
        assert lock is not None
        async with lock:
            current = state_manager.get_state(call_id, owner_token="owner")
            assert current is not None
            resp = await conversation_module.process_turn(
                ev,
                current,
                control_client=slow_client,  # type: ignore[arg-type]
                on_before_action_submit=lambda s: state_manager.update_state(s, owner_token="owner"),
            )
            state_manager.update_state(current, owner_token="owner")
            return resp

    async def run_all() -> tuple[AgentResponseEvent, AgentResponseEvent]:
        return await asyncio.gather(send_yes(ev_1), send_yes(ev_2))

    try:
        r1, r2 = asyncio.run(run_all())
    finally:
        state_manager.delete_state(call_id, owner_token="owner")

    assert submit_calls == 1
    assert "REF-900" in r1.spoken_response
    assert "REF-900" not in r2.spoken_response


def test_8_timeout_during_confirmation_fails_closed_and_blocks_fresh_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE6-CONF-TIMEOUT"
    control_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal control_calls
        if req.method == "GET":
            return httpx.Response(200, json={"call_session_id": call_id, "auth_level": "L2", "identified": True, "masked_mobile": "71XXXXXX69", "verification_locked": False, "attempts_left": 3})
        control_calls += 1
        raise httpx.ReadTimeout("Timeout during execution", request=req)

    client = ControlClient(base_url="http://control.test", timeout_seconds=2.0, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(conversation_app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        st = state_manager.get_state(call_id)
        assert st is not None
        st.current_intent = Intent.BLOCK_CARD.value
        st.current_step = "awaiting_confirmation"
        st.pending_action = PendingAction(
            action_id="AC-1",
            confirmation_token="tok-secret-timeout",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"operation": "request_card_block", "card_type": "debit", "last4": "3257"},
        )
        assert state_manager.update_state(st)

        ws.send_json(_transcript("Yes", call_session_id=call_id, turn_id="t1"))
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "could not confirm" in r1.spoken_response.lower()

        st_mid = state_manager.get_state(call_id)
        assert st_mid is not None
        assert st_mid.action_confirmation_uncertain is True
        assert st_mid.pending_action is not None

        # A second YES must NOT blindly resubmit the timed-out confirmation
        ws.send_json(_transcript("Yes", call_session_id=call_id, turn_id="t2"))
        r2 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r2.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "could not confirm" in r2.spoken_response.lower()

    assert control_calls == 1


def test_9_timeout_during_cancellation_never_falsely_reports_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE6-CANCEL-TIMEOUT"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"call_session_id": call_id, "auth_level": "L2", "identified": True, "masked_mobile": "71XXXXXX69", "verification_locked": False, "attempts_left": 3})
        raise httpx.ReadTimeout("Timeout during cancel", request=req)

    client = ControlClient(base_url="http://control.test", timeout_seconds=2.0, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(conversation_app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        st = state_manager.get_state(call_id)
        assert st is not None
        st.current_intent = Intent.BLOCK_CARD.value
        st.current_step = "awaiting_confirmation"
        st.pending_action = PendingAction(
            action_id="AC-1",
            confirmation_token="tok-secret-cancel",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
        )
        assert state_manager.update_state(st)

        ws.send_json(_transcript("No", call_session_id=call_id, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "could not confirm whether your cancellation" in reply.spoken_response.lower()
        assert "has been cancelled" not in reply.spoken_response.lower()


def test_10_refused_failed_expired_and_already_cancelled_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE6-OUTCOMES"

    # Case A: Expired confirmation -> Section C re-stages AC-2 -> Section B asks again with CONFIRMATION_EXPIRED
    def handler_expired(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/control":
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.CONFIRMATION,
                    action_id="AC-2",
                    confirmation_token="tok-new-2",
                    data={
                        "read_back": {
                            "operation": "request_card_block",
                            "card_type": "debit",
                            "last4": "3257",
                        },
                        "expires_in_seconds": 60,
                    },
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client_exp = ControlClient(base_url="http://control.test", timeout_seconds=2.0, transport=httpx.MockTransport(handler_expired))
    st_exp = ConversationState(
        call_session_id=call_id,
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-old-1",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
        ),
    )
    ev_yes = UserTranscriptEvent.model_validate(_transcript("Yes", call_session_id=call_id, turn_id="t1"))
    resp_exp = asyncio.run(conversation_module.process_turn(ev_yes, st_exp, control_client=client_exp))
    assert resp_exp.response_type is ResponseType.MISSING_INFORMATION
    assert "expired" in resp_exp.spoken_response.lower()
    assert st_exp.pending_action is not None
    assert st_exp.pending_action.action_id == "AC-2"
    assert st_exp.pending_action.confirmation_token == "tok-new-2"

    # Case B: Already closed on cancel -> ACTION_ALREADY_CLOSED
    def handler_closed(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/actions/AC-1/cancel":
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REFUSED,
                    error_code="action_closed",
                    message="That request is no longer waiting for a yes.",
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected call: {req.method} {req.url}")

    client_closed = ControlClient(base_url="http://control.test", timeout_seconds=2.0, transport=httpx.MockTransport(handler_closed))
    st_closed = st_exp.model_copy(
        update={
            "pending_action": PendingAction(
                action_id="AC-1",
                confirmation_token="tok-old-1",
                operation=Operation.REQUEST_CARD_BLOCK,
                arguments={"card_ref": "card_1"},
            )
        }
    )
    ev_no = UserTranscriptEvent.model_validate(_transcript("No", call_session_id=call_id, turn_id="t2"))
    resp_closed = asyncio.run(conversation_module.process_turn(ev_no, st_closed, control_client=client_closed))
    assert resp_closed.response_type is ResponseType.CANCELLED
    assert "no longer active or was already cancelled" in resp_closed.spoken_response.lower()
    assert st_closed.pending_action is None

    # Case C: Refused & Failed on confirm -> cleared cleanly, never reports completion
    for status_val in (ControlStatus.REFUSED, ControlStatus.FAILED):
        def handler_err(req: httpx.Request, sv: ControlStatus = status_val) -> httpx.Response:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=sv,
                    error_code="bank_unavailable" if sv is ControlStatus.FAILED else "invalid_confirmation",
                    message="Cannot proceed.",
                ).model_dump(mode="json"),
            )

        client_err = ControlClient(base_url="http://control.test", timeout_seconds=2.0, transport=httpx.MockTransport(handler_err))
        st_err = ConversationState(
            call_session_id=call_id,
            current_intent=Intent.BLOCK_CARD.value,
            current_step="awaiting_confirmation",
            pending_action=PendingAction(
                action_id="AC-1",
                confirmation_token="tok-1",
                operation=Operation.REQUEST_CARD_BLOCK,
                arguments={"card_ref": "card_1"},
            ),
        )
        resp_err = asyncio.run(conversation_module.process_turn(ev_yes, st_err, control_client=client_err))
        assert resp_err.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "done." not in resp_err.spoken_response.lower()
        assert st_err.pending_action is None


def test_11_missing_or_invalid_pending_action_fields_fail_safely() -> None:
    def fail_if_called(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Section C should not be called: {req.method} {req.url}")

    client = ControlClient(base_url="http://control.test", timeout_seconds=2.0, transport=httpx.MockTransport(fail_if_called))
    ev_yes = UserTranscriptEvent.model_validate(_transcript("Yes", call_session_id="CS-BAD", turn_id="t1"))

    # Missing pending_action while step == awaiting_confirmation
    st_missing = ConversationState(call_session_id="CS-BAD", current_intent=Intent.BLOCK_CARD.value, current_step="awaiting_confirmation")
    resp_missing = asyncio.run(conversation_module.process_turn(ev_yes, st_missing, control_client=client))
    assert resp_missing.response_type is ResponseType.WORKFLOW_UNAVAILABLE
    assert st_missing.current_step == "completed"

    # Whitespace-only token
    st_blank = ConversationState(
        call_session_id="CS-BAD",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="   ",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
        ),
    )
    resp_blank = asyncio.run(conversation_module.process_turn(ev_yes, st_blank, control_client=client))
    assert resp_blank.response_type is ResponseType.WORKFLOW_UNAVAILABLE
    assert st_blank.pending_action is None


def test_14_no_money_transfer_during_or_after_confirmation(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE6-NO-TRANSFER"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post("/sessions", json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"}).status_code == 200

    _stub_nlu(
        monkeypatch,
        [_make_nlu(Intent.OTHER_BANKING_ACTION, entities=NLUEntities(amount=1000.0, currency="INR"))],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Send 1000 rupees to my friend", call_session_id=call_id, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.OTHER_BANKING_ACTION

    assert not any(rec.operation_requested is not None for rec in audit_sink.records)
