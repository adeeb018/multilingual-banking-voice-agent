"""Comprehensive Stage 2 tests for reliable human escalation in Section B."""

import asyncio
import json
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
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.handlers.escalation import (
    build_sanitized_local_handoff_context,
    derive_handoff_reason,
    detect_explicit_human_request,
    detect_frustration_signal,
    detect_handoff_reason_from_text,
)
from app.main import app
from app.nlu import nlu_service
from app.nlu.errors import NLUNetworkError, NLUTimeoutError
from app.nlu.schemas import (
    CardBlockReason,
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    Sentiment,
)
from app.response import kb_responder
from app.state import state_manager
from app.state.conversation_state import ConversationState, PendingAction


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-ESC",
    turn_id: str = "t1",
    language: str = "en",
    stt_confidence: float = 0.97,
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


def _handoff_ok_response(
    *,
    handoff_id: str = "HO-ESC-1",
    queue: str = "general_relationship",
) -> httpx.Response:
    return httpx.Response(
        200,
        json=ControlResponse(
            status=ControlStatus.SUCCESS,
            result_id=handoff_id,
            data={
                "transfer_to": queue,
                "handoff": {"handoff_id": handoff_id, "queue": queue},
            },
        ).model_dump(mode="json"),
    )


@pytest.mark.parametrize(
    "utterance",
    [
        # English
        "I want to talk to a human.",
        "Can you connect me to a human?",
        "Connect me to customer care.",
        "Please transfer me to an executive.",
        "Transfer my call to customer care.",
        "I need to speak with an agent.",
        "I don't want to talk to AI.",
        "Please connect me to someone.",
        "Can I speak with a real person?",
        "human agent please",
        # Hinglish
        "Mujhe customer care se baat karni hai.",
        "Mujhe agent se connect karo.",
        "Executive se baat karao.",
        "Real person se connect karo.",
        "Bot se nahi baat karni.",
        # Hindi
        "मुझे कस्टमर केयर से बात करनी है।",
        "मुझे एजेंट से कनेक्ट करो।",
        "प्रतिनिधि से बात कराइए।",
        "मैं एआई से बात नहीं करना चाहती।",
        "किसी असली इंसान से बात करनी है।",
        # Malayalam
        "എനിക്ക് കസ്റ്റമർ കെയറുമായി സംസാരിക്കണം.",
        "കസ്റ്റമർ എക്സിക്യൂട്ടീവുമായി കണക്ട് ചെയ്യൂ.",
        "ഒരു ഏജന്റുമായി സംസാരിക്കണം.",
        "മനുഷ്യനുമായി സംസാരിക്കണം.",
        "ബോട്ടുമായി സംസാരിക്കേണ്ട.",
    ],
)
def test_explicit_human_request_detector_multilingual_positive(utterance: str) -> None:
    assert detect_explicit_human_request(utterance) is True


@pytest.mark.parametrize(
    "utterance",
    [
        "",
        "yes",
        "no",
        "cancel",
        "Transfer 5000 rupees to my friend",
        "Send money to Rahul",
        "Don't transfer me to an agent",
        "I don't need a human",
        "What is the FD interest rate for 1 year?",
        "Block my debit card",
        "agent nahi chahiye",
        "ഏജന്റ് വേണ്ട",
        "मुझे एजेंट नहीं चाहिए",
        "4821",
    ],
)
def test_explicit_human_request_detector_avoids_false_positives(utterance: str) -> None:
    assert detect_explicit_human_request(utterance) is False


def test_explicit_human_request_in_normal_conversation_skips_nlu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_called(*args: Any, **kwargs: Any) -> NLUResult:
        raise AssertionError("NLU should not be called for explicit human request.")

    monkeypatch.setattr(nlu_service, "analyze", fail_if_called)

    client, reqs = _mock_control(lambda req, body: _handoff_ok_response(handoff_id="HO-NORM-1"))
    state = ConversationState(call_session_id="CS-HO-NORM")
    resp = asyncio.run(
        process_turn(
            _event("I want to talk to a human.", call_session_id="CS-HO-NORM"),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.HUMAN_TRANSFER
    assert "recorded for human support" in resp.spoken_response.lower()
    assert "HO-NORM-1" in resp.spoken_response
    assert "i am connecting you" not in resp.spoken_response.lower()
    assert state.handoff_completed is True
    assert state.handoff_status == "queued"
    assert state.handoff_reason == "customer_request"
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value


def test_explicit_human_request_during_pending_action_confirmation_preserves_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_called(*args: Any, **kwargs: Any) -> NLUResult:
        raise AssertionError("NLU should not be called.")

    monkeypatch.setattr(nlu_service, "analyze", fail_if_called)

    client, reqs = _mock_control(
        lambda req, body: _handoff_ok_response(
            handoff_id="HO-CONF-1", queue="card_and_account_operations"
        )
    )
    pending = PendingAction(
        action_id="AC-1",
        confirmation_token="secret-tok-123",
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_ref": "card_1"},
        read_back={"operation": "request_card_block", "card_type": "debit", "last4": "3257"},
    )
    state = ConversationState(
        call_session_id="CS-HO-CONF",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=pending,
    )
    resp = asyncio.run(
        process_turn(
            _event("Connect me to customer care", call_session_id="CS-HO-CONF"),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-CONF-1" in resp.spoken_response
    assert state.pending_action == pending
    assert state.current_step == "awaiting_confirmation"
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value
    assert reqs[0]["body"]["arguments"]["reason"] == "card_issue"


def test_explicit_human_request_during_verification_and_mobile_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_called(*args: Any, **kwargs: Any) -> NLUResult:
        raise AssertionError("NLU should not be called.")

    monkeypatch.setattr(nlu_service, "analyze", fail_if_called)

    client, reqs = _mock_control(
        lambda req, body: _handoff_ok_response(
            handoff_id="HO-VER-1", queue="card_and_account_operations"
        )
    )
    for step in ("awaiting_verification", "awaiting_mobile_number"):
        state = ConversationState(
            call_session_id=f"CS-HO-{step}",
            current_intent=Intent.PERSONAL_BANKING_QUERY.value,
            current_step=step,
        )
        resp = asyncio.run(
            process_turn(
                _event("Mujhe agent se connect karo.", call_session_id=f"CS-HO-{step}", language="hinglish"),
                state,
                control_client=client,
            )
        )
        assert resp.response_type == ResponseType.HUMAN_TRANSFER
        assert resp.response_language == "hinglish"
        assert "HO-VER-1" in resp.spoken_response
        assert state.handoff_completed is True
    assert len(reqs) == 2
    assert all(r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value for r in reqs)


def test_one_misunderstanding_does_not_escalate_repeated_triggers_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unknown_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.UNKNOWN, confidence=0.40)

    monkeypatch.setattr(nlu_service, "analyze", unknown_nlu)

    client, reqs = _mock_control(lambda req, body: pytest.fail("Should not call Control yet"))
    state = ConversationState(call_session_id="CS-RETRY")

    # 1st misunderstanding: normal clarification, NO escalation offer
    r1 = asyncio.run(process_turn(_event("hmm mmm", turn_id="t1"), state, control_client=client))
    assert r1.response_type == ResponseType.CLARIFICATION
    assert state.understanding_failures == 1
    assert state.pending_escalation is False
    assert "customer support" not in r1.spoken_response.lower()

    # 2nd misunderstanding: gentler second retry, still NO escalation offer
    r2 = asyncio.run(process_turn(_event("uhh blur", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.CLARIFICATION
    assert r2.spoken_response != r1.spoken_response
    assert state.understanding_failures == 2
    assert state.pending_escalation is False

    # 3rd misunderstanding: proactive escalation offer
    r3 = asyncio.run(process_turn(_event("still unclear", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.CLARIFICATION
    assert state.understanding_failures == 3
    assert state.pending_escalation is True
    assert state.escalation_reason == "not_understood"
    assert "customer support" in r3.spoken_response.lower()
    assert reqs == []


def test_accept_and_decline_proactive_escalation_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.UNKNOWN, confidence=0.9)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    # 1. Customer accepts proactive offer -> invokes TRANSFER_TO_AGENT with stored reason
    client_ok, reqs = _mock_control(lambda req, body: _handoff_ok_response(handoff_id="HO-ACC-1"))
    accept_state = ConversationState(
        call_session_id="CS-ACC",
        pending_escalation=True,
        escalation_reason="not_understood",
    )
    accepted = asyncio.run(
        process_turn(_event("Yes", call_session_id="CS-ACC", turn_id="t2"), accept_state, control_client=client_ok)
    )
    assert accepted.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-ACC-1" in accepted.spoken_response
    assert accept_state.pending_escalation is False
    assert accept_state.handoff_completed is True
    assert len(reqs) == 1
    assert reqs[0]["body"]["arguments"]["reason"] == "not_understood"

    # 2. Customer declines proactive offer -> clears pending_escalation, applies cooldown, continues
    decline_state = ConversationState(
        call_session_id="CS-DEC",
        pending_escalation=True,
        escalation_reason="not_understood",
        understanding_failures=3,
    )
    declined = asyncio.run(
        process_turn(_event("No", call_session_id="CS-DEC", turn_id="t2"), decline_state, control_client=client_ok)
    )
    assert declined.response_type == ResponseType.CLARIFICATION
    assert decline_state.pending_escalation is False
    assert decline_state.escalation_declined_cooldown == 2
    assert len(reqs) == 1  # No extra call

    # Next turn during cooldown does not immediately re-offer escalation
    during_cooldown = asyncio.run(
        process_turn(_event("unclear", call_session_id="CS-DEC", turn_id="t3"), decline_state, control_client=client_ok)
    )
    assert decline_state.pending_escalation is False
    assert decline_state.escalation_declined_cooldown == 1
    assert "customer support" not in during_cooldown.spoken_response.lower()


def test_pending_escalation_does_not_interfere_with_banking_action_confirmation() -> None:
    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        assert body["operation"] == Operation.REQUEST_CARD_BLOCK.value
        assert body["action_id"] == "AC-1"
        assert body["confirmation_token"] == "tok-123"
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id="AC-1",
                reference_id="BLK-999",
                data={"operation": "request_card_block", "state": "executed"},
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(handler)
    state = ConversationState(
        call_session_id="CS-NO-CONFLICT",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-123",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"operation": "request_card_block", "card_type": "debit", "last4": "3257"},
        ),
        # Even if stale pending_escalation were somehow present, action confirmation wins
        pending_escalation=True,
        escalation_reason="not_understood",
    )
    resp = asyncio.run(
        process_turn(_event("Yes", call_session_id="CS-NO-CONFLICT"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.OTHER_BANKING_ACTION
    assert "BLK-999" in resp.spoken_response
    assert state.handoff_completed is False
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.REQUEST_CARD_BLOCK.value


def test_nlu_failure_preserves_deterministic_human_path_and_offers_escalation_on_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        raise NLUTimeoutError("Provider timed out")

    monkeypatch.setattr(nlu_service, "analyze", failing_nlu)

    def handler(req: httpx.Request, body: dict[str, Any] | None) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-NLU-FAIL",
                    "auth_level": "L0",
                    "identified": False,
                    "masked_mobile": None,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return _handoff_ok_response(handoff_id="HO-NLU-1")

    client, reqs = _mock_control(handler)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect("/ws/call/CS-NLU-FAIL") as ws:
        ws.receive_json()  # greeting

        # Turn 1: NLU down, non-human text -> preserves ErrorEvent contract
        ws.send_json(
            {
                "event": "user_transcript",
                "schema_version": 1,
                "message_id": str(uuid4()),
                "call_session_id": "CS-NLU-FAIL",
                "turn_id": "t1",
                "occurred_at": datetime.now(UTC).isoformat(),
                "transcript": "Tell me about savings accounts",
                "stt_confidence": 0.96,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        t1 = ws.receive_json()
        assert t1["event"] == "error"

        # Turn 2: repeated NLU failure -> localized escalation offer, NOT raw error
        ws.send_json(
            {
                "event": "user_transcript",
                "schema_version": 1,
                "message_id": str(uuid4()),
                "call_session_id": "CS-NLU-FAIL",
                "turn_id": "t2",
                "occurred_at": datetime.now(UTC).isoformat(),
                "transcript": "What are my benefits?",
                "stt_confidence": 0.96,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        t2 = ws.receive_json()
        assert t2["event"] == "agent_response"
        assert t2["response_type"] == ResponseType.WORKFLOW_UNAVAILABLE.value
        assert "customer support" in t2["spoken_response"].lower()

        # Turn 3: caller accepts escalation -> invokes TRANSFER_TO_AGENT without NLU
        ws.send_json(
            {
                "event": "user_transcript",
                "schema_version": 1,
                "message_id": str(uuid4()),
                "call_session_id": "CS-NLU-FAIL",
                "turn_id": "t3",
                "occurred_at": datetime.now(UTC).isoformat(),
                "transcript": "Yes",
                "stt_confidence": 0.96,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        t3 = ws.receive_json()
        assert t3["event"] == "agent_response"
        assert t3["response_type"] == ResponseType.HUMAN_TRANSFER.value
        assert "HO-NLU-1" in t3["spoken_response"]

    control_posts = [r for r in reqs if r["path"] == "/control"]
    assert len(control_posts) == 1
    assert control_posts[0]["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value

    # Explicit human request on Turn 1 during NLU outage also works immediately
    direct_state = ConversationState(call_session_id="CS-NLU-DIRECT")
    direct_resp = asyncio.run(
        process_turn(
            _event("Please transfer me to an executive", call_session_id="CS-NLU-DIRECT"),
            direct_state,
            control_client=client,
        )
    )
    assert direct_resp.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-NLU-1" in direct_resp.spoken_response


def test_handoff_control_error_refused_and_unknown_outcomes_are_honest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_called(*args: Any, **kwargs: Any) -> NLUResult:
        raise AssertionError("NLU should not be called.")

    monkeypatch.setattr(nlu_service, "analyze", fail_if_called)

    # 1. ControlClient transport error
    def fail_conn(req: httpx.Request, body: Any) -> httpx.Response:
        raise httpx.ConnectError("down", request=req)

    err_client, _ = _mock_control(fail_conn)
    err_state = ConversationState(call_session_id="CS-HO-ERR")
    err_resp = asyncio.run(
        process_turn(_event("Connect me to customer care"), err_state, control_client=err_client)
    )
    assert err_resp.response_type == ResponseType.WORKFLOW_UNAVAILABLE
    assert err_state.handoff_completed is False
    assert err_state.handoff_status == "failed"
    assert "recorded" not in err_resp.spoken_response.lower()

    # 2. REFUSED
    ref_client, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.REFUSED, error_code="denied").model_dump(mode="json"),
        )
    )
    ref_state = ConversationState(call_session_id="CS-HO-REF2")
    ref_resp = asyncio.run(
        process_turn(_event("Connect me to customer care"), ref_state, control_client=ref_client)
    )
    assert ref_resp.response_type == ResponseType.WORKFLOW_UNAVAILABLE
    assert ref_state.handoff_completed is False
    assert ref_state.handoff_status == "failed"

    # 3. UNKNOWN outcome must NOT claim connected or promise connecting
    unk_client, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.UNKNOWN, error_code="outcome_unknown").model_dump(
                mode="json"
            ),
        )
    )
    unk_state = ConversationState(call_session_id="CS-HO-UNK")
    unk_resp = asyncio.run(
        process_turn(_event("Connect me to customer care"), unk_state, control_client=unk_client)
    )
    assert unk_resp.response_type == ResponseType.WORKFLOW_UNAVAILABLE
    assert unk_state.handoff_completed is False
    assert unk_state.handoff_status == "uncertain"
    assert "could not confirm" in unk_resp.spoken_response.lower()
    assert "let me connect you" not in unk_resp.spoken_response.lower()


def test_expanded_handoff_reasons_and_frustration_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert detect_handoff_reason_from_text("This is fraud on my card") == "fraud"
    assert (
        detect_handoff_reason_from_text("There is an unauthorized transaction on my account")
        == "unauthorised_transaction"
    )
    assert detect_handoff_reason_from_text("I want to raise a dispute for wrong debit") == "dispute"
    assert detect_handoff_reason_from_text("I want to file a complaint") == "complaint"
    assert detect_frustration_signal("I've already explained this twice, you're wasting my time") is True

    # Priority: fraud overrides generic customer_request
    state = ConversationState(call_session_id="CS-REASONS")
    assert derive_handoff_reason(state, transcript="Connect me to an agent about fraud") == "fraud"
    assert derive_handoff_reason(state, transcript="I have a complaint, connect me to human") == "complaint"
    assert derive_handoff_reason(state, explicit_reason="not_understood") == "not_understood"

    # Frustration offers escalation without blocking urgent card-block intents
    async def stub_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        if "lost my card" in transcript.lower():
            return _nlu(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.LOST),
                sentiment=Sentiment.NEGATIVE,
            )
        return _nlu(Intent.UNKNOWN, sentiment=Sentiment.NEGATIVE)

    monkeypatch.setattr(nlu_service, "analyze", stub_nlu)
    client, _ = _mock_control(lambda req, body: _handoff_ok_response())

    frust_state = ConversationState(call_session_id="CS-FRUST")
    frust_resp = asyncio.run(
        process_turn(
            _event("I've already explained this twice, why aren't you understanding?"),
            frust_state,
            control_client=client,
        )
    )
    assert frust_state.pending_escalation is True
    assert frust_state.escalation_reason == "complaint"
    assert "customer support" in frust_resp.spoken_response.lower()


def test_repeated_kb_failures_offer_escalation_and_accept_triggers_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.SEARCH_KNOWLEDGE.value:
            return httpx.Response(
                200,
                json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(
                    mode="json"
                ),
            )
        return _handoff_ok_response(handoff_id="HO-KB-1")

    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-KB-ESC")

    r1 = asyncio.run(process_turn(_event("Special unindexed rate?", turn_id="t1"), state, control_client=client))
    assert r1.response_type == ResponseType.KB_QUERY
    assert state.kb_failures == 1
    assert state.pending_escalation is True  # kb_empty asks about connecting to support agent

    # Caller ignores offer and asks another unindexed question -> triggers ESCALATION_OFFER_KB
    r2 = asyncio.run(process_turn(_event("Another missing policy?", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    assert state.kb_failures == 2
    assert state.pending_escalation is True
    assert state.escalation_reason == "not_understood"
    assert "customer support" in r2.spoken_response.lower()

    # Caller accepts -> TRANSFER_TO_AGENT
    r3 = asyncio.run(process_turn(_event("Yes", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-KB-1" in r3.spoken_response
    assert reqs[-1]["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value
    assert reqs[-1]["body"]["arguments"]["reason"] == "not_understood"


def test_sensitive_data_never_enters_handoff_context_or_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_called(*args: Any, **kwargs: Any) -> NLUResult:
        raise AssertionError("NLU should not be called.")

    monkeypatch.setattr(nlu_service, "analyze", fail_if_called)

    # ConversationState rejects non-allowlisted escalation_reason/handoff_reason/handoff_status
    with pytest.raises(ValidationError):
        ConversationState(call_session_id="CS-BAD", escalation_reason="my pin is 4821")
    with pytest.raises(ValidationError):
        ConversationState(call_session_id="CS-BAD", handoff_reason="otp 654321")
    with pytest.raises(ValidationError):
        ConversationState(call_session_id="CS-BAD", handoff_status="connected_live")

    client, reqs = _mock_control(lambda req, body: _handoff_ok_response(handoff_id="HO-SEC-1"))
    state = ConversationState(call_session_id="CS-SEC-HO")
    asyncio.run(
        process_turn(
            _event(
                "Connect me to customer care, my T-PIN is 4821 OTP 654321 CVV 999 mobile 9876543210 account 123456789012"
            ),
            state,
            control_client=client,
        )
    )
    assert len(reqs) == 1
    sent_json = json.dumps(reqs[0]["body"])
    for secret in ("4821", "654321", "999", "9876543210", "123456789012"):
        assert secret not in sent_json

    summary = build_sanitized_local_handoff_context(
        state, reason="customer_request", intent="HUMAN_TRANSFER", language="en"
    )
    summary_json = json.dumps(summary)
    for secret in ("4821", "654321", "999", "9876543210", "123456789012"):
        assert secret not in summary_json


def test_duplicate_handoff_not_resubmitted_and_backend_errors_offer_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    def fail_backend(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.TRANSFER_TO_AGENT.value:
            return _handoff_ok_response(handoff_id="HO-DUP-1")
        raise httpx.ReadTimeout("timeout", request=req)

    client, reqs = _mock_control(fail_backend)
    state = ConversationState(call_session_id="CS-BE-ESC")

    r1 = asyncio.run(process_turn(_event("Check policy A", turn_id="t1"), state, control_client=client))
    assert state.backend_failures == 1
    assert state.pending_escalation is False

    r2 = asyncio.run(process_turn(_event("Check policy B", turn_id="t2"), state, control_client=client))
    assert state.backend_failures == 2
    assert state.pending_escalation is True
    assert "customer support" in r2.spoken_response.lower()

    # Accept twice -> TRANSFER_TO_AGENT sent only once
    r3 = asyncio.run(process_turn(_event("Yes", turn_id="t3"), state, control_client=client))
    assert r3.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-DUP-1" in r3.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1

    r4 = asyncio.run(process_turn(_event("Connect me to customer care", turn_id="t4"), state, control_client=client))
    assert r4.response_type == ResponseType.HUMAN_TRANSFER
    assert "HO-DUP-1" in r4.spoken_response
    handoff_calls = [r for r in reqs if r["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value]
    assert len(handoff_calls) == 1
