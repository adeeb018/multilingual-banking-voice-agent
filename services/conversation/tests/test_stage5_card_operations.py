"""Stage 5 tests wiring live BLOCK_CARD and CARD_CONTROL turns through Section C /control."""

import importlib
import sys
from collections.abc import Iterator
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
    DtmfEvent,
    DtmfPurpose,
    Operation,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import ControlClient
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
from app.state.conversation_state import PendingAction

# Reuse the isolated Section C loaders from Stage 4 integration tests.
from tests.test_stage4_cross_service_integration import (
    _load_control_package,
    _TestKnowledgeBase,
    _ToggleableBank,
)

_load_control_package()
control_audit_mod = importlib.import_module("control_app.audit")
control_bank_mod = importlib.import_module("control_app.bank")
control_demo_mod = importlib.import_module("control_app.demo_bank")
control_main_mod = importlib.import_module("control_app.main")


@pytest.fixture()
def real_bc_stack(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    import asyncio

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
            "audit_sink": audit_sink,
            "bank": bank,
            "section_a": TestClient(control_app),
            "ws_client": TestClient(conversation_app),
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


def _verification_event(
    tpin_result: dict[str, Any],
    *,
    turn_id: str,
    message_id: Any | None = None,
) -> dict[str, Any]:
    return VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=message_id or uuid4(),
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
    confirmation_signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.96,
        confirmation_signal=confirmation_signal,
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


def test_1_normal_debit_card_block_requires_l2_then_stages_confirmation(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-DEBIT-BLOCK"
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
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_last4="3257"),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Block my debit card ending in 3257", call_session_id=call_id, turn_id="t1"))
        verify_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert verify_prompt.turn_id == "t1"
        assert verify_prompt.response_type is ResponseType.VERIFICATION_REQUIRED

        tpin = section_a.post("/dtmf", json=_dtmf(call_id, "t1", "4821")).json()
        assert tpin["verified"] is True

        ws.send_json(_verification_event(tpin, turn_id="t1"))
        confirm_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm_prompt.turn_id == "t1"
        assert confirm_prompt.response_type is ResponseType.MISSING_INFORMATION
        assert "3257" in confirm_prompt.spoken_response
        assert "confirm" in confirm_prompt.spoken_response.lower()
        assert "done." not in confirm_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.current_step == "awaiting_confirmation"
        assert isinstance(st.pending_action, PendingAction)
        assert st.pending_action.operation is Operation.REQUEST_CARD_BLOCK
        assert st.pending_action.read_back["last4"] == "3257"

    assert not any(
        rec.operation_requested is Operation.REQUEST_CARD_BLOCK and rec.bank_result == "success"
        for rec in audit_sink.records
    )


def test_2_credit_card_block_resolves_credit_card_and_stages_confirmation(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-CREDIT-BLOCK"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.CREDIT, card_last4="0106"),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Block my credit card ending in 0106", call_session_id=call_id, turn_id="t1"))
        confirm_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm_prompt.response_type is ResponseType.MISSING_INFORMATION
        assert "0106" in confirm_prompt.spoken_response
        assert "credit" in confirm_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_action is not None
        assert st.pending_action.operation is Operation.REQUEST_CARD_BLOCK
        assert st.pending_action.read_back["card_type"] == "credit"


def test_3_missing_required_card_details_collects_inputs_before_calling_control(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-MISSING"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(Intent.CARD_CONTROL, entities=NLUEntities()),
            _make_nlu(Intent.CARD_CONTROL, entities=NLUEntities(card_channel=CardChannel.ECOM)),
            _make_nlu(Intent.CARD_CONTROL, entities=NLUEntities(channel_enabled=True)),
            _make_nlu(Intent.CARD_CONTROL, entities=NLUEntities(card_last4="3257")),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        ws.send_json(_transcript("Change my card settings", call_session_id=call_id, turn_id="t1"))
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.MISSING_INFORMATION
        assert "ecom" in r1.spoken_response.lower()

        ws.send_json(_transcript("Online ECOM payments", call_session_id=call_id, turn_id="t2"))
        r2 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r2.response_type is ResponseType.MISSING_INFORMATION
        assert "enable or disable" in r2.spoken_response.lower()

        ws.send_json(_transcript("Enable it", call_session_id=call_id, turn_id="t3"))
        r3 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r3.response_type is ResponseType.CARD_SELECTION_REQUIRED
        assert "last four digits" in r3.spoken_response.lower()
        assert not any(rec.operation_requested is Operation.REQUEST_CARD_CONTROL for rec in audit_sink.records)

        ws.send_json(_transcript("Card ending in 3257", call_session_id=call_id, turn_id="t4"))
        r4 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r4.response_type is ResponseType.MISSING_INFORMATION
        assert "confirm" in r4.spoken_response.lower()
        assert "3257" in r4.spoken_response


def test_4_lost_stolen_l1_exception_works_without_tpin_even_when_locked_and_prompts_if_ambiguous(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-LOST-L1"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    # Lock T-PIN on real Section C (session remains L1_IDENTIFIED)
    for _ in range(3):
        section_a.post("/dtmf", json=_dtmf(call_id, "t0", "0000"))

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.STOLEN),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("My debit card was stolen, block it immediately", call_session_id=call_id, turn_id="t1"))
        confirm_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm_prompt.response_type is ResponseType.MISSING_INFORMATION
        assert "stolen" in confirm_prompt.spoken_response.lower()
        assert "confirm" in confirm_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_action is not None
        assert st.pending_action.transfer_to == "fraud_and_disputes"


def test_4b_lost_stolen_which_card_refusal_keeps_workflow_and_asks_last_four(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.LOST),
            ),
        ],
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-STAGE5-WHICH-CARD",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REFUSED,
                error_code="which_card",
                message="Could you tell me the last four digits of that card?",
            ).model_dump(mode="json"),
        )

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(conversation_app).websocket_connect("/ws/call/CS-STAGE5-WHICH-CARD") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Lost my debit card", call_session_id="CS-STAGE5-WHICH-CARD", turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.CARD_SELECTION_REQUIRED
        assert "last four digits" in reply.spoken_response.lower()

        st = state_manager.get_state("CS-STAGE5-WHICH-CARD")
        assert st is not None
        assert st.current_intent == Intent.BLOCK_CARD.value
        assert st.current_step == "selecting_card"


def test_5_card_control_requires_l2_and_resumes_after_tpin_verification(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-CTRL-L2"
    section_a = real_bc_stack["section_a"]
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
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Enable online transactions on my debit card 3257", call_session_id=call_id, turn_id="t1"))
        verify_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert verify_prompt.response_type is ResponseType.VERIFICATION_REQUIRED

        tpin = section_a.post("/dtmf", json=_dtmf(call_id, "t1", "4821")).json()
        ws.send_json(_verification_event(tpin, turn_id="t1"))
        confirm_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm_prompt.response_type is ResponseType.MISSING_INFORMATION
        assert "3257" in confirm_prompt.spoken_response
        assert "enable" in confirm_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_action is not None
        assert st.pending_action.operation is Operation.REQUEST_CARD_CONTROL
        assert st.pending_action.read_back["channel"] == "ECOM"
        assert st.pending_action.read_back["enabled"] is True


def test_6_section_c_refusal_on_credit_card_control_returns_localized_refusal(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-REFUSED"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.CARD_CONTROL,
                entities=NLUEntities(
                    card_type=CardType.CREDIT,
                    card_last4="0106",
                    card_channel=CardChannel.ECOM,
                    channel_enabled=False,
                ),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Disable ECOM on my credit card 0106", call_session_id=call_id, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "only available for debit cards" in reply.spoken_response.lower()
        assert "done." not in reply.spoken_response.lower()


def test_8_and_11_bank_unavailable_and_success_without_reference_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(
                    card_type=CardType.DEBIT,
                    card_last4="3257",
                    card_reason=CardBlockReason.LOST,
                ),
            ),
        ],
    )

    def handler_unavailable(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-STAGE5-503",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(503, json={"detail": "bank_unavailable"})

    client_503 = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler_unavailable),
    )
    monkeypatch.setattr(control_client_module, "control_client", client_503)

    with TestClient(conversation_app).websocket_connect("/ws/call/CS-STAGE5-503") as ws:
        ws.receive_json()
        ws.send_json(_transcript("My debit card 3257 is lost", call_session_id="CS-STAGE5-503", turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "temporarily unavailable" in reply.spoken_response.lower()
        assert "done." not in reply.spoken_response.lower()

    # Also verify SUCCESS without reference_id on a card mutation fails closed (no false success)
    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(
                    card_type=CardType.DEBIT,
                    card_last4="3257",
                    card_reason=CardBlockReason.LOST,
                ),
            ),
        ],
    )

    def handler_missing_ref(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-STAGE5-NO-REF",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id="AC-1",
                data={"operation": "request_card_block"},
            ).model_dump(mode="json"),
        )

    client_no_ref = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(handler_missing_ref),
    )
    monkeypatch.setattr(control_client_module, "control_client", client_no_ref)

    with TestClient(conversation_app).websocket_connect("/ws/call/CS-STAGE5-NO-REF") as ws:
        ws.receive_json()
        ws.send_json(_transcript("My debit card 3257 is lost", call_session_id="CS-STAGE5-NO-REF", turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "could not confirm" in reply.spoken_response.lower()
        assert "done." not in reply.spoken_response.lower()


def test_9_duplicate_transcript_and_verification_do_not_submit_twice(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-DUP"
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
                    card_channel=CardChannel.ATM,
                    channel_enabled=True,
                ),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        t_msg_id = uuid4()
        t_payload = _transcript("Enable ATM on debit card 3257", call_session_id=call_id, turn_id="t1", message_id=t_msg_id)
        ws.send_json(t_payload)
        p1 = ws.receive_json()
        ws.send_json(t_payload)
        p2 = ws.receive_json()
        assert p1 == p2

        tpin = section_a.post("/dtmf", json=_dtmf(call_id, "t1", "4821")).json()
        v_msg_id = uuid4()
        v_payload = _verification_event(tpin, turn_id="t1", message_id=v_msg_id)
        ws.send_json(v_payload)
        c1 = ws.receive_json()
        ws.send_json(v_payload)
        c2 = ws.receive_json()
        assert c1 == c2

    staged_controls = [
        rec for rec in audit_sink.records
        if rec.operation_requested is Operation.REQUEST_CARD_CONTROL and rec.confirmation_status == "pending"
    ]
    assert len(staged_controls) == 1


def test_12_money_transfer_remains_unsupported_with_zero_control_execution(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-NO-TRANSFER"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    _stub_nlu(
        monkeypatch,
        [_make_nlu(Intent.OTHER_BANKING_ACTION, entities=NLUEntities(amount=5000.0, currency="INR"))],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Transfer 5000 rupees to my friend", call_session_id=call_id, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.OTHER_BANKING_ACTION

    assert not any(rec.operation_requested is not None for rec in audit_sink.records)


def test_13_l0_mobile_identification_resumes_block_card_with_missing_details(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-L0-MISSING"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone"},
    ).status_code == 200

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        # Turn 1 (L0): ask to block debit card without last4 -> Section B asks for mobile
        ws.send_json(_transcript("Block my debit card", call_session_id=call_id, turn_id="t1"))
        ask_mobile = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_mobile.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "10-digit registered mobile number" in ask_mobile.spoken_response

        # Turn 2: unregistered mobile rejected while keeping pending_auth_intent & entities
        ws.send_json(_transcript("9999999999", call_session_id=call_id, turn_id="t2"))
        unreg = AgentResponseEvent.model_validate(ws.receive_json())
        assert unreg.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "not registered" in unreg.spoken_response.lower()

        # Turn 3: registered mobile -> L1 achieved -> immediately asks missing card last4
        ws.send_json(_transcript("7107420369", call_session_id=call_id, turn_id="t3"))
        ask_last4 = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_last4.response_type is ResponseType.CARD_SELECTION_REQUIRED
        assert "last four digits" in ask_last4.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.identified is True
        assert st.auth_status == "L1"
        assert st.current_intent == Intent.BLOCK_CARD.value
        assert st.pending_auth_intent == Intent.BLOCK_CARD.value
        assert st.current_step == "selecting_card"
        assert st.entities == {"card_type": "DEBIT"}


def test_14_l0_mobile_identification_resumes_block_card_to_verification_required_and_blocks_yes_bypass(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-L0-VERIFY"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone"},
    ).status_code == 200

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_last4="3257"),
            ),
            # Turn 3: customer replies "yes" instead of using keypad T-PIN
            _make_nlu(
                Intent.CONFIRMATION,
                confirmation_signal=ConfirmationSignal.YES,
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        # Turn 1 (L0): sufficient card details -> asks for mobile
        ws.send_json(_transcript("Block my debit card ending in 3257", call_session_id=call_id, turn_id="t1"))
        ask_mobile = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_mobile.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "mobile number" in ask_mobile.spoken_response.lower()

        # Turn 2: registered mobile -> Section C GET_CARDS returns REQUIRES(AUTH_LEVEL) -> VERIFICATION_REQUIRED
        ws.send_json(_transcript("7107420369", call_session_id=call_id, turn_id="t2"))
        verify_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert verify_prompt.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "keypad" in verify_prompt.spoken_response.lower()
        assert "t-pin" in verify_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.identified is True
        assert st.auth_status == "L1"
        assert st.current_intent == Intent.BLOCK_CARD.value
        assert st.pending_auth_intent == Intent.BLOCK_CARD.value
        assert st.current_step == "awaiting_verification"
        assert st.entities == {"card_type": "DEBIT", "card_last4": "3257"}
        assert st.pending_control_request is not None
        assert st.pending_control_request.operation is Operation.REQUEST_CARD_BLOCK
        assert st.pending_control_request.origin_turn_id == "t2"

        # Turn 3: spoken "yes" cannot bypass Section C keypad authorization
        ws.send_json(_transcript("yes", call_session_id=call_id, turn_id="t3"))
        still_verify = AgentResponseEvent.model_validate(ws.receive_json())
        assert still_verify.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "keypad" in still_verify.spoken_response.lower()

        st_after_yes = state_manager.get_state(call_id)
        assert st_after_yes is not None
        assert st_after_yes.current_step == "awaiting_verification"
        assert st_after_yes.pending_control_request == st.pending_control_request
        assert st_after_yes.pending_action is None

    assert not any(
        rec.operation_requested is Operation.REQUEST_CARD_BLOCK
        for rec in audit_sink.records
    )


def test_15_l0_mobile_identification_resumes_lost_stolen_block_to_confirmation_required(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-L0-STOLEN"
    section_a = real_bc_stack["section_a"]
    audit_sink = real_bc_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone"},
    ).status_code == 200

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.STOLEN),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        # Turn 1 (L0): stolen debit card -> asks for mobile
        ws.send_json(_transcript("My debit card is stolen, block it", call_session_id=call_id, turn_id="t1"))
        ask_mobile = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_mobile.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "mobile number" in ask_mobile.spoken_response.lower()

        # Turn 2: registered mobile -> L1 allowed for stolen card -> Section C stages REQUIRES(CONFIRMATION)
        ws.send_json(_transcript("7107420369", call_session_id=call_id, turn_id="t2"))
        confirm_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm_prompt.response_type is ResponseType.MISSING_INFORMATION
        assert "stolen" in confirm_prompt.spoken_response.lower()
        assert "confirm" in confirm_prompt.spoken_response.lower()
        assert "done." not in confirm_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.identified is True
        assert st.auth_status == "L1"
        assert st.current_intent == Intent.BLOCK_CARD.value
        assert st.current_step == "awaiting_confirmation"
        assert st.pending_action is not None
        assert st.pending_action.operation is Operation.REQUEST_CARD_BLOCK
        assert st.pending_action.read_back["reason"] == "stolen"
        assert st.pending_action.transfer_to == "fraud_and_disputes"

    assert any(
        rec.operation_requested is Operation.REQUEST_CARD_BLOCK
        and rec.confirmation_status == "pending"
        and rec.bank_result is None
        for rec in audit_sink.records
    )
    assert not any(
        rec.operation_requested is Operation.REQUEST_CARD_BLOCK
        and rec.bank_result == "success"
        for rec in audit_sink.records
    )


def test_16_bare_four_digits_accepted_during_selecting_card_without_llm_or_history_leak(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-BARE-LAST4"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    nlu_seen = _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        # Turn 1: missing last4 -> Section B enters selecting_card and asks for last 4 digits
        ws.send_json(_transcript("Block my debit card", call_session_id=call_id, turn_id="t1"))
        ask_last4 = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_last4.response_type is ResponseType.CARD_SELECTION_REQUIRED
        assert "last four digits" in ask_last4.spoken_response.lower()

        # Turn 2: bare "3257" accepted into state.entities["card_last4"], never sent to LLM,
        # never stored raw in conversation_history, and advances to Section C -> VERIFICATION_REQUIRED
        ws.send_json(_transcript("3257", call_session_id=call_id, turn_id="t2"))
        verify_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert verify_prompt.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "keypad" in verify_prompt.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.entities["card_last4"] == "3257"
        assert st.current_step == "awaiting_verification"
        assert st.pending_control_request is not None
        assert st.pending_control_request.entities["card_last4"] == "3257"
        assert st.conversation_history[-1]["customer_transcript"] == "[REDACTED]"
        assert "3257" not in st.conversation_history[-1]["customer_transcript"]

        # Turn 3: bare "3257" during awaiting_verification is STILL rejected with SECURITY_WARNING
        ws.send_json(_transcript("3257", call_session_id=call_id, turn_id="t3"))
        warn = AgentResponseEvent.model_validate(ws.receive_json())
        assert warn.response_type is ResponseType.MISSING_INFORMATION
        assert "never share your pin" in warn.spoken_response.lower()

    assert len(nlu_seen) == 1
    assert "3257" not in nlu_seen[0].transcript


@pytest.mark.parametrize(
    "bad_input",
    [
        "PIN 3257",
        "OTP 3257",
        "CVV 3257",
        "4111222233334444",
    ],
)
def test_17_credential_labeled_and_full_card_inputs_still_rejected_during_selecting_card(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    bad_input: str,
) -> None:
    call_id = f"CALL-STAGE5-BAD-{uuid4().hex[:6]}"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(Intent.BLOCK_CARD, entities=NLUEntities(card_type=CardType.DEBIT)),
            _make_nlu(Intent.UNKNOWN),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Block my debit card", call_session_id=call_id, turn_id="t1"))
        AgentResponseEvent.model_validate(ws.receive_json())

        ws.send_json(_transcript(bad_input, call_session_id=call_id, turn_id="t2"))
        warn = AgentResponseEvent.model_validate(ws.receive_json())
        assert warn.response_type is ResponseType.MISSING_INFORMATION
        assert "never share your pin" in warn.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert "card_last4" not in st.entities
        assert st.current_step == "selecting_card"
        assert "3257" not in st.conversation_history[-1]["customer_transcript"]
        assert "4111222233334444" not in st.conversation_history[-1]["customer_transcript"]


def test_18_bare_four_digits_accepted_during_card_control_selecting_card(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE5-CTRL-BARE"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    nlu_seen = _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.CARD_CONTROL,
                entities=NLUEntities(card_channel=CardChannel.ECOM, channel_enabled=True),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Enable online payments on my card", call_session_id=call_id, turn_id="t1"))
        ask_last4 = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_last4.response_type is ResponseType.CARD_SELECTION_REQUIRED
        assert "last four digits" in ask_last4.spoken_response.lower()

        ws.send_json(_transcript("3257", call_session_id=call_id, turn_id="t2"))
        confirm = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm.response_type is ResponseType.MISSING_INFORMATION
        assert "confirm" in confirm.spoken_response.lower()
        assert "3257" in confirm.spoken_response

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.current_step == "awaiting_confirmation"
        assert st.pending_action is not None
        assert st.pending_action.operation is Operation.REQUEST_CARD_CONTROL
        assert st.pending_action.read_back["last4"] == "3257"
        assert st.conversation_history[-1]["customer_transcript"] == "[REDACTED]"

    assert len(nlu_seen) == 1


@pytest.mark.parametrize(
    "card_reply",
    [
        "0106",
        "0 1 0 6",
        "0106.",
        "The last four digits are 0106.",
        "credit card 0106",
    ],
)
def test_19_credit_card_block_selection_accepts_spaced_punctuated_and_phrased_last4(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    card_reply: str,
) -> None:
    call_id = f"CALL-STAGE5-CC-{uuid4().hex[:6]}"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.CREDIT),
            ),
            _make_nlu(Intent.UNKNOWN),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("I want to block my credit card", call_session_id=call_id, turn_id="t1"))
        ask_last4 = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_last4.response_type is ResponseType.CARD_SELECTION_REQUIRED
        assert "last four digits" in ask_last4.spoken_response.lower()

        ws.send_json(_transcript(card_reply, call_session_id=call_id, turn_id="t2"))
        confirm = AgentResponseEvent.model_validate(ws.receive_json())
        assert confirm.response_type is ResponseType.MISSING_INFORMATION
        assert "confirm" in confirm.spoken_response.lower()
        assert "0106" in confirm.spoken_response

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.current_step == "awaiting_confirmation"
        assert st.entities["card_type"] == "CREDIT"
        assert st.entities["card_last4"] == "0106"
        assert st.pending_action is not None
        assert st.pending_action.operation is Operation.REQUEST_CARD_BLOCK
        assert st.pending_action.read_back["last4"] == "0106"
        if card_reply != "The last four digits are 0106.":
            assert "0106" not in st.conversation_history[-1]["customer_transcript"]


def test_20_credit_card_block_unmatched_last4_stops_without_repeating_clarification(
    real_bc_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = f"CALL-STAGE5-CC-UNMATCHED-{uuid4().hex[:6]}"
    section_a = real_bc_stack["section_a"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200
    assert section_a.post("/dtmf", json=_dtmf(call_id, "t0", "4821")).json()["verified"] is True

    _stub_nlu(
        monkeypatch,
        [
            _make_nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.CREDIT),
            ),
        ],
    )

    with real_bc_stack["ws_client"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("I want to block my credit card", call_session_id=call_id, turn_id="t1"))
        ask_last4 = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_last4.response_type is ResponseType.CARD_SELECTION_REQUIRED

        ws.send_json(_transcript("9999", call_session_id=call_id, turn_id="t2"))
        not_found = AgentResponseEvent.model_validate(ws.receive_json())
        assert not_found.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "last four digits" not in not_found.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.current_step == "completed"
