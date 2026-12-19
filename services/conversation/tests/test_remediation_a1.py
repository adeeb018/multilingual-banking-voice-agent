"""End-to-end regression tests for Remediation A.1 (B1, B2, B3)."""

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AuthLevel,
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import MIN_STT_CONFIDENCE, process_turn
from app.handlers.step3c_handlers import handle_step3c_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    RateProduct,
    Sentiment,
)
from app.response import kb_responder
from app.response.kb_responder import KBGroundedAnswer
from app.router.intent_router import RouteDecision, RouteTarget
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingControlRequest,
    PendingWorkflowSwitch,
)
from app.state.manager import _copy_and_sanitize_state


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-REM-A1",
    turn_id: str = "t1",
    language: str = "en",
    stt_confidence: float = 0.96,
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=stt_confidence,
        detected_language=language,
        barge_in=False,
    )


def _nlu(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
    sentiment: Sentiment = Sentiment.NEUTRAL,
    confidence: float = 0.95,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=sentiment,
        confidence=confidence,
        confirmation_signal=signal,
    )


def _mock_control(handler: Any) -> tuple[ControlClient, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append({"method": request.method, "path": request.url.path, "body": body})
        return handler(request, body)

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(dispatch),
    )
    return client, recorded


def _session_status_response(
    *,
    identified: bool = True,
    auth_level: AuthLevel = AuthLevel.L0_ANONYMOUS,
    verification_locked: bool = False,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "call_session_id": "CS-REM-A1",
            "identified": identified,
            "auth_level": auth_level.value,
            "verification_locked": verification_locked,
            "attempts_left": 3,
        },
    )


# ---------------------------------------------------------------------------
# Priority 1 — B1: Suspended workflow state preservation & lifecycle
# ---------------------------------------------------------------------------


def test_b1_block_card_side_turn_product_clarification_resumes_with_auth_and_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BLOCK_CARD -> KB side-turn -> product typo clarification -> YES -> original workflow resumes."""

    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        low = transcript.lower()
        if "zenit" in low or "zenith" in low:
            return _nlu(Intent.KB_QUERY)
        return _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Zenith Plus annual fee is Rs. 4,999 plus applicable taxes.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["card-zp"],
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "card-zp",
                            "text": "Zenith Plus credit card annual fee is Rs. 4,999 plus applicable taxes.",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )
    )

    state = ConversationState(
        call_session_id="CS-B1-BLOCK",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_mobile_number",
        entities={"card_type": "DEBIT"},
        pending_auth_intent=Intent.BLOCK_CARD.value,
        card_suffix_turn_ids=["t0"],
    )

    # Turn 1: Ask KB side question -> workflow switch confirmation
    r1 = asyncio.run(
        process_turn(
            _event("What are the annual charges for Zenit Plus card?", call_session_id="CS-B1-BLOCK", turn_id="t1"),
            state,
            control_client=client,
        )
    )
    assert r1.response_type == ResponseType.WORKFLOW_SWITCH_CONFIRMATION
    assert state.pending_switch is not None
    assert state.pending_switch.previous_pending_auth_intent == Intent.BLOCK_CARD.value
    assert state.pending_switch.previous_card_suffix_turn_ids == ("t0",)

    # Turn 2: Confirm side-turn -> opens product clarification, retains full saved_workflow
    r2 = asyncio.run(
        process_turn(
            _event("Yes", call_session_id="CS-B1-BLOCK", turn_id="t2"),
            state,
            control_client=client,
        )
    )
    assert r2.response_type == ResponseType.MISSING_INFORMATION
    assert state.pending_clarification_product == "Zenith Plus credit card"
    assert state.current_step != "awaiting_mobile_number"
    assert state.saved_workflow is not None
    assert state.saved_workflow.previous_pending_auth_intent == Intent.BLOCK_CARD.value
    assert state.saved_workflow.previous_card_suffix_turn_ids == ("t0",)

    # Turn 3: Confirm typo -> KB answer + original BLOCK_CARD workflow restored cleanly
    r3 = asyncio.run(
        process_turn(
            _event("Yes", call_session_id="CS-B1-BLOCK", turn_id="t3"),
            state,
            control_client=client,
        )
    )
    assert r3.response_type == ResponseType.KB_QUERY
    assert "four thousand nine hundred ninety nine rupees" in r3.spoken_response
    assert "block your debit card" in r3.spoken_response.lower()
    assert state.saved_workflow is None
    assert state.pending_clarification_product is None
    assert state.current_intent == Intent.BLOCK_CARD.value
    assert state.current_step == "awaiting_mobile_number"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_auth_intent == Intent.BLOCK_CARD.value
    assert state.card_suffix_turn_ids == ["t0"]
    assert all(r["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value for r in reqs)


def test_b1_card_control_side_turn_escalation_declined_restores_pending_action_without_executing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CARD_CONTROL (pending_action) -> KB side-turn -> escalation offer -> NO -> restores without replaying."""

    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(
                mode="json"
            ),
        )
    )
    pending_action = PendingAction(
        action_id="ACT-1",
        confirmation_token="tok-1",
        operation=Operation.REQUEST_CARD_CONTROL,
        arguments={"card_ref": "card-1", "channel": "INTERNATIONAL", "enabled": False},
        read_back={"last4": "4321", "channel": "INTERNATIONAL", "enabled": False},
    )
    state = ConversationState(
        call_session_id="CS-B1-CC",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="awaiting_workflow_switch_confirmation",
        entities={"card_type": "CREDIT"},
        pending_auth_intent=Intent.CARD_CONTROL.value,
        card_suffix_turn_ids=["t0"],
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={},
            target_query="What is an obscure unindexed feature?",
            previous_intent=Intent.CARD_CONTROL,
            previous_step="awaiting_confirmation",
            previous_entities={"card_type": "CREDIT"},
            previous_pending_action=pending_action,
            previous_pending_auth_intent=Intent.CARD_CONTROL.value,
            previous_card_suffix_turn_ids=("t0",),
        ),
    )

    # Confirm side-turn -> insufficient evidence sets pending_escalation=True, retains saved_workflow
    decision = RouteDecision(
        target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.CARD_CONTROL,
        reason="test",
    )
    r1 = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes", call_session_id="CS-B1-CC", turn_id="t1"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            state,
            client,
        )
    )
    assert r1 is not None
    assert state.pending_escalation is True
    assert state.saved_workflow is not None
    assert state.pending_action is None

    # Caller declines escalation -> original CARD_CONTROL + pending_action restored, NOT executed
    r2 = asyncio.run(
        process_turn(
            _event("No", call_session_id="CS-B1-CC", turn_id="t2"),
            state,
            control_client=client,
        )
    )
    assert r2.response_type == ResponseType.CLARIFICATION
    assert "credit card controls" in r2.spoken_response.lower()
    assert state.pending_escalation is False
    assert state.saved_workflow is None
    assert state.current_intent == Intent.CARD_CONTROL.value
    assert state.current_step == "awaiting_confirmation"
    assert state.pending_action is not None
    assert state.pending_action.operation == Operation.REQUEST_CARD_CONTROL
    assert state.pending_auth_intent == Intent.CARD_CONTROL.value
    assert state.card_suffix_turn_ids == ["t0"]
    assert all(r["body"]["operation"] != Operation.REQUEST_CARD_CONTROL.value for r in reqs)


def test_b1_personal_banking_query_side_turn_completion_resumes_verification_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PERSONAL_BANKING_QUERY (awaiting_verification) -> KB side-turn -> completes -> restores state."""

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Savings account offers quarterly interest payout.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["sa-1"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "sa-1", "text": "Savings account pays interest quarterly."}]},
            ).model_dump(mode="json"),
        )
    )
    pending_ctrl = PendingControlRequest(
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        operation=Operation.GET_LOANS,
        arguments={},
        required_auth_level=AuthLevel.L1_IDENTIFIED,
    )
    state = ConversationState(
        call_session_id="CS-B1-PBQ",
        current_intent=Intent.PERSONAL_BANKING_QUERY.value,
        current_step="awaiting_workflow_switch_confirmation",
        entities={"personal_query_type": "LOANS"},
        pending_auth_intent=Intent.PERSONAL_BANKING_QUERY.value,
        pending_control_request=pending_ctrl,
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={},
            target_query="Tell me about savings account interest payout",
            previous_intent=Intent.PERSONAL_BANKING_QUERY,
            previous_step="awaiting_verification",
            previous_entities={"personal_query_type": "LOANS"},
            previous_pending_control_request=pending_ctrl,
            previous_pending_auth_intent=Intent.PERSONAL_BANKING_QUERY.value,
        ),
    )

    decision = RouteDecision(
        target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.PERSONAL_BANKING_QUERY,
        reason="test",
    )
    resp = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes", call_session_id="CS-B1-PBQ", turn_id="t1"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            state,
            client,
        )
    )
    assert resp is not None
    assert "quarterly" in resp.spoken_response.lower()
    assert "loan details" in resp.spoken_response.lower()
    assert state.saved_workflow is None
    assert state.current_intent == Intent.PERSONAL_BANKING_QUERY.value
    assert state.current_step == "awaiting_verification"
    assert state.pending_auth_intent == Intent.PERSONAL_BANKING_QUERY.value
    assert state.pending_control_request is not None
    assert state.pending_control_request.operation == Operation.GET_LOANS
    assert all(r["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value for r in reqs)


def test_b1_explicit_new_topic_switch_discards_saved_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a KB side-turn opens a prompt, an explicit new non-KB topic discards saved_workflow."""

    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(
            Intent.PERSONAL_BANKING_QUERY,
            entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    client, _ = _mock_control(
        lambda req, body: _session_status_response(identified=False)
        if req.url.path.startswith("/sessions/")
        else httpx.Response(200, json={})
    )
    state = ConversationState(
        call_session_id="CS-B1-SWITCH",
        current_intent=Intent.KB_QUERY.value,
        current_step="completed",
        pending_clarification_product="Zenith Plus credit card",
        pending_clarification_query="What are the annual charges for Zenit Plus card?",
        saved_workflow=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={},
            target_query="What are the annual charges for Zenit Plus card?",
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "DEBIT"},
            previous_pending_auth_intent=Intent.BLOCK_CARD.value,
            previous_card_suffix_turn_ids=("t0",),
        ),
    )

    resp = asyncio.run(
        process_turn(
            _event("Actually, show me my loan balance.", call_session_id="CS-B1-SWITCH", turn_id="t2"),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.IDENTIFICATION_REQUIRED
    assert state.saved_workflow is None
    assert state.pending_clarification_product is None
    assert state.current_intent == Intent.PERSONAL_BANKING_QUERY.value
    assert state.current_step == "awaiting_mobile_number"


def test_b1_fd_rate_side_turn_collecting_tenure_retains_and_resumes_saved_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate side-turn waiting for FD tenure keeps saved_workflow and restores once GET_RATE completes."""

    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(
            Intent.KB_QUERY,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "rate_percent": 7.25,
                    "tenure_months": 12,
                    "tenure_days": 0,
                    "senior_citizen": False,
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-B1-RATE-WAIT",
        current_intent=Intent.KB_QUERY.value,
        current_step="collecting_rate_parameters",
        entities={"rate_product": "fixed_deposit"},
        saved_workflow=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={"rate_product": "fixed_deposit"},
            target_query=None,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "CREDIT"},
            previous_pending_auth_intent=Intent.BLOCK_CARD.value,
            previous_card_suffix_turn_ids=("t0",),
        ),
    )

    resp = asyncio.run(
        process_turn(
            _event("For 1 year", call_session_id="CS-B1-RATE-WAIT", turn_id="t2"),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value
    assert "credit card" in resp.spoken_response.lower()
    assert state.saved_workflow is None
    assert state.current_intent == Intent.BLOCK_CARD.value
    assert state.current_step == "awaiting_mobile_number"
    assert state.pending_auth_intent == Intent.BLOCK_CARD.value
    assert state.card_suffix_turn_ids == ["t0"]


def test_b1_state_sanitization_prunes_stale_saved_workflow_suffix_turn_ids() -> None:
    state = ConversationState(
        call_session_id="CS-B1-SAN",
        conversation_history=[
            {"turn_id": "t5", "user": "hello", "agent": "hi", "language": "en"},
        ],
        card_suffix_turn_ids=["t0", "t5"],
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_confirmation",
            previous_pending_auth_intent=Intent.BLOCK_CARD.value,
            previous_card_suffix_turn_ids=("t0", "t5"),
        ),
        saved_workflow=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_confirmation",
            previous_pending_auth_intent=Intent.BLOCK_CARD.value,
            previous_card_suffix_turn_ids=("t0", "t5"),
        ),
    )
    sanitized = _copy_and_sanitize_state(state)
    assert sanitized.card_suffix_turn_ids == ["t5"]
    assert sanitized.pending_switch is not None
    assert sanitized.pending_switch.previous_card_suffix_turn_ids == ("t5",)
    assert sanitized.saved_workflow is not None
    assert sanitized.saved_workflow.previous_card_suffix_turn_ids == ("t5",)


# ---------------------------------------------------------------------------
# Priority 2 — B2: STT confidence gate ordering & NLU failure telemetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("low_conf", [0.40, MIN_STT_CONFIDENCE - 0.01])
def test_b2_low_confidence_yes_does_not_confirm_typo_or_call_get_rate(
    monkeypatch: pytest.MonkeyPatch,
    low_conf: float,
) -> None:
    nlu_called = False

    async def spy_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        nonlocal nlu_called
        nlu_called = True
        return _nlu(
            Intent.KB_QUERY,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
        )

    monkeypatch.setattr(nlu_service, "analyze", spy_nlu)
    client, reqs = _mock_control(lambda req, body: httpx.Response(200, json={}))
    state = ConversationState(
        call_session_id="CS-B2-LOW",
        pending_clarification_product="Fixed Deposit",
        pending_clarification_query="What is the interest rate for Fixd Deposit for 1 year?",
    )

    resp = asyncio.run(
        process_turn(
            _event("Yes", call_session_id="CS-B2-LOW", stt_confidence=low_conf),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.CONFIRMATION_CLARIFICATION
    assert nlu_called is False
    assert reqs == []
    assert state.pending_clarification_product == "Fixed Deposit"
    assert state.pending_clarification_query == "What is the interest rate for Fixd Deposit for 1 year?"


def test_b2_low_confidence_yes_does_not_trigger_pending_escalation() -> None:
    client, reqs = _mock_control(lambda req, body: httpx.Response(200, json={}))
    state = ConversationState(
        call_session_id="CS-B2-ESC",
        pending_escalation=True,
        escalation_reason="not_understood",
    )

    resp = asyncio.run(
        process_turn(
            _event("Yes", call_session_id="CS-B2-ESC", stt_confidence=0.40),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.CONFIRMATION_CLARIFICATION
    assert reqs == []
    assert state.pending_escalation is True


def test_b2_acceptable_confidence_yes_follows_normal_rate_correction_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fd_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(
            Intent.KB_QUERY,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
        )

    monkeypatch.setattr(nlu_service, "analyze", fd_nlu)
    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "rate_percent": 7.25,
                    "tenure_months": 12,
                    "tenure_days": 0,
                    "senior_citizen": False,
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-B2-OK",
        pending_clarification_product="Fixed Deposit",
        pending_clarification_query="What is the interest rate for Fixd Deposit for 1 year?",
    )

    resp = asyncio.run(
        process_turn(
            _event("Yes", call_session_id="CS-B2-OK", stt_confidence=0.92),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value


def test_b2_nlu_failure_during_typo_confirmation_increments_counter_and_falls_back_safely(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def failing_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        raise RuntimeError("provider timeout")

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Zenith Plus annual fee is Rs. 4,999 plus taxes.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["card-zp"],
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "analyze", failing_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "card-zp",
                            "text": "Zenith Plus credit card annual fee is Rs. 4,999 plus taxes.",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-B2-NLU-FAIL",
        pending_clarification_product="Zenith Plus credit card",
        pending_clarification_query="What are the annual charges for Zenit Plus card?",
    )

    with caplog.at_level(logging.WARNING):
        resp = asyncio.run(
            process_turn(
                _event("Yes", call_session_id="CS-B2-NLU-FAIL", stt_confidence=0.95),
                state,
                control_client=client,
            )
        )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "four thousand nine hundred ninety nine rupees" in resp.spoken_response
    assert state.nlu_failures == 1
    assert reqs[0]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value
    # Ensure raw query/transcript is not logged in warning message.
    assert "Zenit Plus" not in caplog.text


# ---------------------------------------------------------------------------
# Priority 3 — B3: Empty rate-targeted switch never searches "yes"
# ---------------------------------------------------------------------------


def test_b3_empty_rate_target_without_tenure_asks_tenure_and_never_searches_yes() -> None:
    client, reqs = _mock_control(lambda req, body: httpx.Response(200, json={}))
    state = ConversationState(
        call_session_id="CS-B3-NO-TENURE",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_workflow_switch_confirmation",
        pending_auth_intent=Intent.BLOCK_CARD.value,
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={"rate_product": "fixed_deposit"},
            target_query=None,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "DEBIT"},
            previous_pending_auth_intent=Intent.BLOCK_CARD.value,
        ),
    )
    decision = RouteDecision(
        target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    resp = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes", call_session_id="CS-B3-NO-TENURE"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            state,
            client,
        )
    )
    assert resp is not None
    assert resp.response_type == ResponseType.MISSING_INFORMATION
    assert state.current_step == "collecting_rate_parameters"
    assert state.saved_workflow is not None
    assert reqs == []


def test_b3_valid_rate_target_with_none_query_calls_get_rate_and_restores_workflow() -> None:
    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "rate_percent": 7.25,
                    "tenure_months": 12,
                    "tenure_days": 0,
                    "senior_citizen": False,
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-B3-VALID-FD",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_workflow_switch_confirmation",
        pending_auth_intent=Intent.BLOCK_CARD.value,
        card_suffix_turn_ids=["t0"],
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={"rate_product": "fixed_deposit", "tenure_months": 12},
            target_query=None,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "CREDIT"},
            previous_pending_auth_intent=Intent.BLOCK_CARD.value,
            previous_card_suffix_turn_ids=("t0",),
        ),
    )
    decision = RouteDecision(
        target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )

    resp = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes", call_session_id="CS-B3-VALID-FD"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            state,
            client,
        )
    )
    assert resp is not None
    assert resp.response_type == ResponseType.KB_QUERY
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value
    assert reqs[0]["body"]["arguments"]["tenure_months"] == 12
    assert "credit card" in resp.spoken_response.lower()
    assert state.saved_workflow is None
    assert state.current_intent == Intent.BLOCK_CARD.value
    assert state.current_step == "awaiting_mobile_number"
    assert state.pending_auth_intent == Intent.BLOCK_CARD.value
    assert state.card_suffix_turn_ids == ["t0"]


def test_b3_valid_savings_rate_target_and_missing_target_never_search_yes() -> None:
    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"product": "savings", "slabs": [{"min_balance": 0, "rate_percent": 3.5}]},
            ).model_dump(mode="json"),
        )
    )
    decision = RouteDecision(
        target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.CARD_CONTROL,
        reason="test",
    )

    # Valid savings rate target
    s_ok = ConversationState(
        call_session_id="CS-B3-SAV",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="awaiting_workflow_switch_confirmation",
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={"rate_product": "savings"},
            target_query=None,
            previous_intent=Intent.CARD_CONTROL,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "DEBIT"},
        ),
    )
    r_ok = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes", call_session_id="CS-B3-SAV"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            s_ok,
            client,
        )
    )
    assert r_ok is not None
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value
    assert reqs[0]["body"]["arguments"] == {"product": "savings"}

    # Missing target_query and unrecognized rate_product -> clarification, no KB/rate call
    reqs.clear()
    s_bad = ConversationState(
        call_session_id="CS-B3-BAD",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="awaiting_workflow_switch_confirmation",
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            target_entities={"rate_product": "unknown_rate"},
            target_query=None,
            previous_intent=Intent.CARD_CONTROL,
            previous_step="awaiting_mobile_number",
            previous_entities={},
        ),
    )
    r_bad = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes", call_session_id="CS-B3-BAD"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            s_bad,
            client,
        )
    )
    assert r_bad is not None
    assert r_bad.response_type == ResponseType.CLARIFICATION
    assert reqs == []
