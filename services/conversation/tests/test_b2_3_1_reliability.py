"""Tests for B2.3.1 — NLU failure escalation eligibility and Hindi human_transfer wording."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from contracts import Operation, ResponseType
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.main import app
from app.nlu import nlu_service
from app.nlu.errors import NLUNetworkError
from app.nlu.schemas import Intent
from app.response import response_service
from app.response.template_responses import ResponseKey
from app.state import state_manager
from app.state.conversation_state import PendingAction, PendingWorkflowSwitch


def _ws_transcript(transcript: str, *, call_session_id: str, turn_id: str) -> dict[str, Any]:
    return {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": str(uuid4()),
        "call_session_id": call_session_id,
        "turn_id": turn_id,
        "transcript": transcript,
        "detected_language": "en",
        "stt_confidence": 0.96,
        "barge_in": False,
        "occurred_at": datetime.now(UTC).isoformat(),
    }


def _run_nlu_threshold_over_ws(
    monkeypatch: pytest.MonkeyPatch,
    *,
    call_session_id: str,
    mutate_state: Any = None,
) -> tuple[dict[str, Any], bool]:
    async def failing_nlu(*args: Any, **kwargs: Any) -> Any:
        raise NLUNetworkError("provider unreachable")

    monkeypatch.setattr(nlu_service, "analyze", failing_nlu)

    class _NoControl:
        is_configured = False

    monkeypatch.setattr(control_client_module, "control_client", _NoControl())

    with TestClient(app).websocket_connect(f"/ws/call/{call_session_id}") as ws:
        ws.receive_json()  # greeting

        owner = state_manager._owners[call_session_id]
        state = state_manager.get_state(call_session_id, owner_token=owner)
        assert state is not None
        if mutate_state is not None:
            mutate_state(state)
            assert state_manager.update_state(state, owner_token=owner)

        ws.send_json(_ws_transcript("What is my savings rate?", call_session_id=call_session_id, turn_id="t1"))
        t1 = ws.receive_json()
        assert t1["event"] == "error"

        ws.send_json(_ws_transcript("Tell me the fee?", call_session_id=call_session_id, turn_id="t2"))
        t2 = ws.receive_json()

        final_state = state_manager.get_state(call_session_id, owner_token=owner)
        assert final_state is not None
        return t2, final_state.pending_escalation


def test_1_nlu_failure_threshold_during_declined_cooldown_returns_neutral_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _set_cooldown(st: Any) -> None:
        st.escalation_declined_cooldown = 2

    resp, pending_esc = _run_nlu_threshold_over_ws(
        monkeypatch,
        call_session_id="CS-B231-COOL",
        mutate_state=_set_cooldown,
    )
    assert resp["response_type"] == ResponseType.WORKFLOW_UNAVAILABLE.value
    assert pending_esc is False
    assert "?" not in resp["spoken_response"]
    assert "record a request" not in resp["spoken_response"].lower()


def test_2_nlu_failure_threshold_after_completed_handoff_returns_neutral_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _set_handoff_done(st: Any) -> None:
        st.handoff_completed = True
        st.handoff_id = "HO-1"
        st.handoff_queue = "general_banking_support"

    resp, pending_esc = _run_nlu_threshold_over_ws(
        monkeypatch,
        call_session_id="CS-B231-HO",
        mutate_state=_set_handoff_done,
    )
    assert resp["response_type"] == ResponseType.WORKFLOW_UNAVAILABLE.value
    assert pending_esc is False
    assert "?" not in resp["spoken_response"]
    assert "record a request" not in resp["spoken_response"].lower()


def test_3_nlu_failure_threshold_while_pending_action_active_returns_neutral_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _set_pending_action(st: Any) -> None:
        st.current_intent = Intent.BLOCK_CARD.value
        st.current_step = "awaiting_confirmation"
        st.pending_action = PendingAction(
            action_id="ACT-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
            read_back={"operation": "request_card_block", "card_type": "DEBIT", "last4": "4821"},
        )

    resp, pending_esc = _run_nlu_threshold_over_ws(
        monkeypatch,
        call_session_id="CS-B231-ACT",
        mutate_state=_set_pending_action,
    )
    assert resp["response_type"] == ResponseType.WORKFLOW_UNAVAILABLE.value
    assert pending_esc is False
    assert "?" not in resp["spoken_response"]
    assert "record a request" not in resp["spoken_response"].lower()


def test_4_nlu_failure_threshold_while_pending_switch_active_returns_neutral_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _set_pending_switch(st: Any) -> None:
        st.current_intent = Intent.BLOCK_CARD.value
        st.current_step = "awaiting_workflow_switch_confirmation"
        st.pending_switch = PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="collecting_entities",
        )

    resp, pending_esc = _run_nlu_threshold_over_ws(
        monkeypatch,
        call_session_id="CS-B231-SW",
        mutate_state=_set_pending_switch,
    )
    assert resp["response_type"] == ResponseType.WORKFLOW_UNAVAILABLE.value
    assert pending_esc is False
    assert "?" not in resp["spoken_response"]
    assert "record a request" not in resp["spoken_response"].lower()


def test_5_nlu_failure_threshold_when_eligible_creates_pending_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp, pending_esc = _run_nlu_threshold_over_ws(
        monkeypatch,
        call_session_id="CS-B231-OK",
    )
    assert resp["response_type"] == ResponseType.WORKFLOW_UNAVAILABLE.value
    assert pending_esc is True
    assert "record a request for customer support" in resp["spoken_response"].lower()


def test_6_technical_unavailable_localized_in_all_four_languages() -> None:
    for lang in ("en", "hi", "hinglish", "ml"):
        txt = response_service.get_response(ResponseKey.TECHNICAL_UNAVAILABLE, lang).text
        assert txt.strip()
        assert "?" not in txt
        assert "connect" not in txt.lower()


def test_7_hindi_human_transfer_uses_request_recording_wording() -> None:
    txt = response_service.get_response(ResponseKey.HUMAN_TRANSFER, "hi").text
    assert "जोड़ने" not in txt
    assert "अनुरोध दर्ज" in txt
