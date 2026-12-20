"""Tests for B2.3.4 — ResponseType.IDENTIFICATION_REQUIRED across all identification paths."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AgentResponseEvent,
    AuthLevel,
    Decision,
    Operation,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import handle_verification_result, process_turn
from app.nlu import nlu_service
from app.nlu.schemas import ConfirmationSignal, Intent, NLUEntities, NLUResult, Sentiment
from app.state.conversation_state import (
    ConversationState,
    PendingControlRequest,
    PendingWorkflowSwitch,
)


def _event(transcript: str, *, call_session_id: str = "CS-ID-REQ", turn_id: str = "t1") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        transcript=transcript,
        detected_language="en",
        stt_confidence=0.96,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _mock_control(*, identified: bool = False) -> ControlClient:
    def _dispatch(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/sessions/"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-ID-REQ",
                    "auth_level": "L0",
                    "identified": identified,
                    "masked_mobile": None,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json={
                "call_session_id": "CS-ID-REQ",
                "auth_level": "L0",
                "identified": False,
                "masked_mobile": None,
                "verification_locked": False,
                "attempts_left": 3,
            },
        )

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(_dispatch))


def test_cancel_during_identification_does_not_submit_mobile(monkeypatch):
    calls = []

    def dispatch(request):
        calls.append(request.method)
        raise AssertionError("Cancellation must not call Control identification")

    state = ConversationState(call_session_id="CS-ID-REQ", current_step="awaiting_mobile_number")
    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(dispatch))
    response = asyncio.run(process_turn(_event("Cancel the request, my mobile is 7107420369."), state, control_client=client))
    assert response.response_type is ResponseType.CANCELLED
    assert state.current_step == "awaiting_transcript"
    assert not calls


def test_1_all_ask_mobile_number_paths_emit_identification_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Path 1: Unidentified caller starting authenticated intent
    async def personal_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.PERSONAL_BANKING_QUERY,
            confidence=0.95,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", personal_nlu)
    client = _mock_control(identified=False)
    st1 = ConversationState(call_session_id="CS-ID-1")
    r1 = asyncio.run(process_turn(_event("Check my balance", call_session_id="CS-ID-1"), st1, control_client=client))
    assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r1.decision is Decision.CLARIFY
    assert st1.current_step == "awaiting_mobile_number"

    # Verify serialized AgentResponseEvent structure has no extra fields
    dumped = r1.model_dump(mode="json")
    assert set(dumped) == set(AgentResponseEvent.model_fields) - {"card_display"}
    assert dumped["response_type"] == "identification_required"
    assert dumped["decision"] == "clarify"

    # Path 2: VerificationResultEvent with reason="not_identified"
    st2 = ConversationState(
        call_session_id="CS-ID-2",
        current_step="awaiting_verification",
        pending_control_request=PendingControlRequest(
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            required_auth_level="L2",
        ),
    )
    ver_ev = VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-ID-2",
        turn_id="t1",
        verified=False,
        auth_level="L0",
        reason="not_identified",
        attempts_left=3,
        verification_locked=False,
        occurred_at=datetime.now(UTC),
    )
    r2 = handle_verification_result(ver_ev, st2)
    assert r2.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r2.decision is Decision.CLARIFY
    assert st2.current_step == "awaiting_mobile_number"

    # Path 3: Continue workflow while awaiting_mobile_number (non-mobile utterance)
    st3 = ConversationState(
        call_session_id="CS-ID-3",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_mobile_number",
    )
    r3 = asyncio.run(process_turn(_event("Yes please", call_session_id="CS-ID-3"), st3, control_client=client))
    assert r3.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r3.decision is Decision.CLARIFY

    # Path 4: Restoring suspended workflow at awaiting_mobile_number (declining switch)
    async def no_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.CONFIRMATION,
            confidence=0.95,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NO,
        )

    monkeypatch.setattr(nlu_service, "analyze", no_nlu)
    st4 = ConversationState(
        call_session_id="CS-ID-4",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_workflow_switch_confirmation",
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            previous_intent=Intent.PERSONAL_BANKING_QUERY,
            previous_step="awaiting_mobile_number",
        ),
    )
    r4 = asyncio.run(process_turn(_event("No", call_session_id="CS-ID-4"), st4, control_client=client))
    assert r4.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r4.decision is Decision.CLARIFY


def test_2_mobile_retry_and_security_warning_keep_identification_required() -> None:
    def _dispatch(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/control":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-ID-RETRY",
                    "auth_level": "L0",
                    "identified": True,
                    "masked_mobile": "XXXXXX0369",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json={
                "call_session_id": "CS-ID-RETRY",
                "auth_level": "L0",
                "identified": True,
                "masked_mobile": "XXXXXX0369",
                "verification_locked": False,
                "attempts_left": 3,
            },
        )

    client_unreg = _mock_control(identified=False)
    state = ConversationState(
        call_session_id="CS-ID-RETRY",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_mobile_number",
    )

    r_invalid = asyncio.run(process_turn(_event("12345", call_session_id="CS-ID-RETRY", turn_id="t1"), state, control_client=client_unreg))
    assert r_invalid.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r_invalid.decision is Decision.CLARIFY

    r_unreg = asyncio.run(process_turn(_event("9999999999", call_session_id="CS-ID-RETRY", turn_id="t2"), state, control_client=client_unreg))
    assert r_unreg.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r_unreg.decision is Decision.CLARIFY

    # Security warning during awaiting_mobile_number must still emit IDENTIFICATION_REQUIRED
    r_sec = asyncio.run(process_turn(_event("1234", call_session_id="CS-ID-RETRY", turn_id="t3"), state, control_client=client_unreg))
    assert r_sec.response_type is ResponseType.IDENTIFICATION_REQUIRED
    assert r_sec.decision is Decision.CLARIFY
    assert "pin" in r_sec.spoken_response.lower()
    assert state.current_step == "awaiting_mobile_number"

    # Next turn: caller provides valid 10-digit mobile number -> Section C identification succeeds
    client_ok = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(_dispatch))
    r_ok = asyncio.run(process_turn(_event("7107420369", call_session_id="CS-ID-RETRY", turn_id="t4"), state, control_client=client_ok))
    assert state.identified is True
    assert "0369" in r_ok.spoken_response
    history_dump = json.dumps(state.conversation_history)
    assert "1234" not in history_dump
    assert "7107420369" not in history_dump


def test_3_ordinary_missing_information_and_tpin_verification_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def rate_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.KB_QUERY,
            confidence=0.95,
            language="en",
            entities=NLUEntities(rate_product="fixed_deposit"),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", rate_nlu)
    client = _mock_control(identified=False)
    st_rate = ConversationState(call_session_id="CS-RATE-MI")
    r_rate = asyncio.run(process_turn(_event("What is the FD rate?", call_session_id="CS-RATE-MI"), st_rate, control_client=client))
    assert r_rate.response_type is ResponseType.MISSING_INFORMATION
    assert r_rate.decision is Decision.CLARIFY

    # T-PIN verification prompt still emits VERIFICATION_REQUIRED
    st_ver = ConversationState(
        call_session_id="CS-VER-REQ",
        current_step="awaiting_verification",
        pending_control_request=PendingControlRequest(
            operation=Operation.GET_ACCOUNTS_SUMMARY,
            arguments={},
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            required_auth_level="L2",
        ),
    )
    ver_ev = VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-VER-REQ",
        turn_id="t1",
        verified=False,
        auth_level="L0",
        reason="incomplete",
        attempts_left=3,
        verification_locked=False,
        occurred_at=datetime.now(UTC),
    )
    r_ver = handle_verification_result(ver_ev, st_ver)
    assert r_ver.response_type is ResponseType.VERIFICATION_REQUIRED
    assert r_ver.decision is Decision.CLARIFY
