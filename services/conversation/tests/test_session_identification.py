"""Tests for Phase B Step 2: Section C session retrieval and mobile identification."""

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from contracts import AuthLevel, UserTranscriptEvent

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers.conversation import process_turn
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
from app.sanitization import extract_mobile_number
from app.state import state_manager
from app.state.conversation_state import ConversationState


def _make_event(
    transcript: str,
    *,
    call_session_id: str = "CS-STEP2",
    turn_id: str = "turn-1",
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
        stt_confidence=0.98,
        detected_language=language,
        barge_in=False,
    )


def _ws_payload(
    transcript: str,
    *,
    call_session_id: str = "CS-STEP2",
    turn_id: str = "turn-1",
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
        "stt_confidence": 0.98,
        "detected_language": language,
        "barge_in": False,
    }


def _make_nlu_result(
    intent: Intent,
    *,
    language: str = "en",
    entities: NLUEntities | None = None,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=signal,
    )


def _session_payload(
    call_session_id: str = "CS-STEP2",
    *,
    auth_level: AuthLevel = AuthLevel.L0_ANONYMOUS,
    identified: bool = False,
    masked_mobile: str | None = None,
    verification_locked: bool = False,
    attempts_left: int = 3,
) -> dict[str, Any]:
    return {
        "call_session_id": call_session_id,
        "auth_level": auth_level.value,
        "identified": identified,
        "masked_mobile": masked_mobile,
        "verification_locked": verification_locked,
        "attempts_left": attempts_left,
    }


def _mock_control(handler) -> tuple[ControlClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def transport(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = ControlClient(
        base_url="http://control.test",
        transport=httpx.MockTransport(transport),
    )
    return client, requests


def test_deterministic_mobile_extractor_accepts_valid_and_rejects_credentials() -> None:
    assert extract_mobile_number("7107420369") == "7107420369"
    assert extract_mobile_number("My number is +91 71074 20369") == "7107420369"
    assert extract_mobile_number("07107420369") == "7107420369"
    assert extract_mobile_number("७१०७४२०३६९") == "7107420369"

    assert extract_mobile_number("4821") is None
    assert extract_mobile_number("My PIN is 7107420369") is None
    assert extract_mobile_number("My OTP is 123456") is None
    assert extract_mobile_number("4111111111111111") is None
    assert extract_mobile_number("12345") is None


def test_initial_session_status_retrieved_on_websocket_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, requests = _mock_control(
        lambda req: httpx.Response(
            200,
            json=_session_payload(
                "CS-WS-INIT",
                auth_level=AuthLevel.L1_IDENTIFIED,
                identified=True,
                masked_mobile="71XXXXXX69",
            ),
        )
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect("/ws/call/CS-WS-INIT") as ws:
        greeting = ws.receive_json()
        state = state_manager.get_state("CS-WS-INIT")
        assert state is not None
        assert state.auth_status == "L1"
        assert state.identified is True
        assert state.masked_mobile == "71XXXXXX69"
        assert state.verification_locked is False
        assert state.attempts_left == 3

    assert greeting["response_type"] == "greeting"
    assert [(r.method, r.url.path) for r in requests] == [("GET", "/sessions/CS-WS-INIT")]


def test_successful_mobile_identification_flow_without_exposing_raw_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nlu_inputs: list[NLUInput] = []

    class SpyProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            nlu_inputs.append(nlu_input)
            return _make_nlu_result(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", SpyProvider())

    identified_on_c = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal identified_on_c
        if request.method == "GET" and request.url.path == "/sessions/CS-IDENT":
            if identified_on_c:
                return httpx.Response(
                    200,
                    json=_session_payload(
                        "CS-IDENT",
                        auth_level=AuthLevel.L1_IDENTIFIED,
                        identified=True,
                        masked_mobile="71XXXXXX69",
                    ),
                )
            return httpx.Response(200, json=_session_payload("CS-IDENT"))
        if request.method == "POST" and request.url.path == "/sessions/CS-IDENT/identify":
            assert json.loads(request.content) == {"mobile_no": "7107420369"}
            identified_on_c = True
            return httpx.Response(
                200,
                json=_session_payload(
                    "CS-IDENT",
                    auth_level=AuthLevel.L1_IDENTIFIED,
                    identified=True,
                    masked_mobile="71XXXXXX69",
                ),
            )
        if request.method == "POST" and request.url.path == "/control":
            payload = json.loads(request.content)
            assert payload["operation"] == "get_accounts_summary"
            assert payload["turn_id"] == "t2"
            assert "7107420369" not in request.content.decode()
            return httpx.Response(
                200,
                json={
                    "status": "requires",
                    "requires": "auth_level",
                    "required_auth_level": AuthLevel.L2_VERIFIED.value,
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client, requests = _mock_control(handler)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect("/ws/call/CS-IDENT") as ws:
        ws.receive_json()

        # Turn 1: User requests balance while L0 -> Section B asks for mobile number.
        ws.send_json(_ws_payload("What is my balance?", call_session_id="CS-IDENT", turn_id="t1"))
        turn1 = ws.receive_json()
        assert turn1["response_type"] == "identification_required"
        assert "registered mobile number" in turn1["spoken_response"]

        mid_state = state_manager.get_state("CS-IDENT")
        assert mid_state is not None
        assert mid_state.current_step == "awaiting_mobile_number"
        assert mid_state.identified is False

        # Turn 2: User speaks mobile number (even with double spaces) -> deterministic extraction.
        ws.send_json(
            _ws_payload(
                "My number is +91 71074  20369",
                call_session_id="CS-IDENT",
                turn_id="t2",
            )
        )
        turn2 = ws.receive_json()
        assert turn2["response_type"] == "verification_required"
        assert "keypad" in turn2["spoken_response"]
        assert "7107420369" not in turn2["spoken_response"]

        final_state = state_manager.get_state("CS-IDENT")
        assert final_state is not None
        assert final_state.auth_status == "L1"
        assert final_state.identified is True
        assert final_state.masked_mobile == "71XXXXXX69"
        assert final_state.current_step == "awaiting_verification"
        assert final_state.pending_control_request is not None
        assert final_state.pending_control_request.origin_turn_id == "t2"

        # Raw mobile number must never exist in conversation state or history.
        serialized_state = final_state.model_dump_json()
        assert "7107420369" not in serialized_state
        assert "71074" not in serialized_state
        assert "20369" not in serialized_state

    # LLM was called only for Turn 1 ("What is my balance?"), never for Turn 2 mobile input.
    assert len(nlu_inputs) == 1
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", "/sessions/CS-IDENT"),  # initial connect
        ("GET", "/sessions/CS-IDENT"),  # personal banking check
        ("POST", "/sessions/CS-IDENT/identify"),  # identification
        ("GET", "/sessions/CS-IDENT"),  # post-identify authoritative validation
        ("POST", "/control"),  # resume original balance request
    ]


def test_mobile_number_is_not_submitted_outside_identification_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_transcripts: list[str] = []

    class SpyProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            seen_transcripts.append(nlu_input.transcript)
            return _make_nlu_result(Intent.KB_QUERY).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", SpyProvider())

    client, requests = _mock_control(
        lambda req: httpx.Response(200, json=_session_payload("CS-OUTSIDE"))
    )
    state = ConversationState(call_session_id="CS-OUTSIDE")

    resp = asyncio.run(
        process_turn(
            _make_event("My number is 7107420369, what are FD rates?", call_session_id="CS-OUTSIDE"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "kb_query"
    # L0 KB query may call POST /control (search_knowledge), but never /sessions or /identify.
    assert not any(
        r.url.path.startswith("/sessions/") or r.url.path.endswith("/identify")
        for r in requests
    )
    assert all("7107420369" not in r.content.decode("utf-8") for r in requests)
    assert "7107420369" not in seen_transcripts[0]
    assert state.identified is False


def test_auth_state_not_promoted_unless_post_identify_get_session_confirms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.PERSONAL_BANKING_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200,
                json=_session_payload(
                    "CS-VALIDATE",
                    auth_level=AuthLevel.L1_IDENTIFIED,
                    identified=True,
                    masked_mobile="71XXXXXX69",
                ),
            )
        # Simulate Section C GET returning un-identified or failing validation.
        return httpx.Response(200, json=_session_payload("CS-VALIDATE", identified=False))

    client, _ = _mock_control(handler)
    state = ConversationState(
        call_session_id="CS-VALIDATE",
        current_intent="PERSONAL_BANKING_QUERY",
        current_step="awaiting_mobile_number",
    )

    resp = asyncio.run(
        process_turn(
            _make_event("7107420369", call_session_id="CS-VALIDATE"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "identification_required"
    assert state.identified is False
    assert state.auth_status == "L0"
    assert state.current_step == "awaiting_mobile_number"


def test_identification_conflict_handled_safely() -> None:
    client, _ = _mock_control(
        lambda req: httpx.Response(409, json={"detail": "IdentityConflict"})
    )
    state = ConversationState(
        call_session_id="CS-CONFLICT",
        current_intent="PERSONAL_BANKING_QUERY",
        current_step="awaiting_mobile_number",
    )

    resp = asyncio.run(
        process_turn(
            _make_event("8558990517", call_session_id="CS-CONFLICT"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "workflow_unavailable"
    assert "different customer profile" in resp.spoken_response
    assert state.current_step == "completed"
    assert state.identified is False


def test_unknown_session_handled_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.PERSONAL_BANKING_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, _ = _mock_control(
        lambda req: httpx.Response(404, json={"detail": "unknown_session"})
    )
    state = ConversationState(call_session_id="CS-UNKNOWN")

    resp = asyncio.run(
        process_turn(
            _make_event("Check my balance", call_session_id="CS-UNKNOWN"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "workflow_unavailable"
    assert "active banking session" in resp.spoken_response
    assert state.identified is False


def test_verification_locked_handled_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.PERSONAL_BANKING_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, _ = _mock_control(
        lambda req: httpx.Response(
            200,
            json=_session_payload(
                "CS-LOCKED",
                auth_level=AuthLevel.L1_IDENTIFIED,
                identified=True,
                masked_mobile="71XXXXXX69",
                verification_locked=True,
                attempts_left=0,
            ),
        )
    )
    state = ConversationState(call_session_id="CS-LOCKED")

    resp = asyncio.run(
        process_turn(
            _make_event("Check my balance", call_session_id="CS-LOCKED"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "workflow_unavailable"
    assert "Verification is locked" in resp.spoken_response
    assert state.verification_locked is True
    assert state.attempts_left == 0


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("connection refused"),
    ],
)
def test_control_timeout_and_connection_failure_handled_safely(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.PERSONAL_BANKING_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def fail(request: httpx.Request) -> httpx.Response:
        raise exc

    client, _ = _mock_control(fail)
    state = ConversationState(call_session_id="CS-NETFAIL")

    resp = asyncio.run(
        process_turn(
            _make_event("Check my balance", call_session_id="CS-NETFAIL"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "workflow_unavailable"
    assert "temporarily unavailable" in resp.spoken_response
    assert state.identified is False
    assert state.auth_status == "not_started"


@pytest.mark.parametrize(
    "transcript",
    [
        "4821",
        "My PIN is 4821",
        "My OTP is 654321",
        "CVV 999",
    ],
)
def test_no_tpin_or_otp_exposure_to_nlu_during_identification(
    monkeypatch: pytest.MonkeyPatch,
    transcript: str,
) -> None:
    class FailingProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            raise AssertionError("LLM must never receive T-PIN, OTP, or CVV during identification")

    monkeypatch.setattr(nlu_service, "_provider_client", FailingProvider())

    client, requests = _mock_control(
        lambda req: httpx.Response(200, json=_session_payload("CS-NOSECRET"))
    )
    state = ConversationState(
        call_session_id="CS-NOSECRET",
        current_intent="PERSONAL_BANKING_QUERY",
        current_step="awaiting_mobile_number",
    )

    resp = asyncio.run(
        process_turn(
            _make_event(transcript, call_session_id="CS-NOSECRET"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "identification_required"
    assert "never share your PIN" in resp.spoken_response
    assert requests == []
    assert state.current_step == "awaiting_mobile_number"


def test_unregistered_and_invalid_mobile_numbers_prompt_retry() -> None:
    client, requests = _mock_control(
        lambda req: httpx.Response(200, json=_session_payload("CS-RETRY", identified=False))
    )
    state = ConversationState(
        call_session_id="CS-RETRY",
        current_intent="PERSONAL_BANKING_QUERY",
        current_step="awaiting_mobile_number",
    )

    invalid_resp = asyncio.run(
        process_turn(
            _make_event("12345", call_session_id="CS-RETRY"),
            state,
            control_client=client,
        )
    )
    assert invalid_resp.response_type == "identification_required"
    assert "valid" in invalid_resp.spoken_response and "mobile number" in invalid_resp.spoken_response
    assert requests == []

    unreg_resp = asyncio.run(
        process_turn(
            _make_event("9999999999", call_session_id="CS-RETRY"),
            state,
            control_client=client,
        )
    )
    assert unreg_resp.response_type == "identification_required"
    assert "not registered" in unreg_resp.spoken_response
    assert len(requests) == 1
    assert state.current_step == "awaiting_mobile_number"
    assert state.identified is False


@pytest.mark.parametrize(
    ("language", "expected_fragment"),
    [
        ("en", "ten digit registered mobile number"),
        ("hi", "10 अंकों का पंजीकृत मोबाइल नंबर"),
        ("hinglish", "das digit registered mobile number"),
        ("ml", "10 അക്ക മൊബൈൽ നമ്പർ"),
    ],
)
def test_mobile_prompt_is_localized_and_never_asks_for_tpin(
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    expected_fragment: str,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.PERSONAL_BANKING_QUERY, language=language)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, _ = _mock_control(
        lambda req: httpx.Response(200, json=_session_payload("CS-LOCALE"))
    )
    state = ConversationState(call_session_id="CS-LOCALE")

    resp = asyncio.run(
        process_turn(
            _make_event("Balance check", call_session_id="CS-LOCALE", language=language),
            state,
            control_client=client,
        )
    )

    assert resp.response_language == language
    assert expected_fragment in resp.spoken_response


@pytest.mark.parametrize(
    "bad_mobile",
    [
        "1234567890",
        "01234567890",
        "12345678901",
        "98765432101",
        "+91 1234567890",
        "911234567890",
        "5999999999",
    ],
)
def test_extract_mobile_number_rejects_arbitrary_11_digit_and_non_indian_numbers(
    bad_mobile: str,
) -> None:
    assert extract_mobile_number(bad_mobile) is None


def test_cancellation_with_digits_and_workflow_switch_while_awaiting_mobile_do_not_identify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _make_nlu_result(Intent.KB_QUERY),
            _make_nlu_result(Intent.UNKNOWN),
            _make_nlu_result(Intent.CONFIRMATION, signal=ConfirmationSignal.NO),
            _make_nlu_result(Intent.CANCELLATION),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, requests = _mock_control(
        lambda req: httpx.Response(200, json=_session_payload("CS-SW"))
    )
    state = ConversationState(
        call_session_id="CS-SW",
        current_intent="PERSONAL_BANKING_QUERY",
        current_step="awaiting_mobile_number",
        pending_auth_intent="PERSONAL_BANKING_QUERY",
    )

    # 1. Competing KB query prompts workflow switch.
    sw_resp = asyncio.run(
        process_turn(
            _make_event("What are FD rates?", call_session_id="CS-SW"),
            state,
            control_client=client,
        )
    )
    assert sw_resp.response_type == "workflow_switch_confirmation"
    assert state.current_step == "awaiting_workflow_switch_confirmation"

    # 2. Sending a valid mobile while switch confirmation is pending must NOT identify.
    during_switch = asyncio.run(
        process_turn(
            _make_event("7107420369", call_session_id="CS-SW"),
            state,
            control_client=client,
        )
    )
    assert during_switch.response_type == "confirmation_clarification"
    assert requests == []

    # 3. Rejecting the switch restores awaiting_mobile_number.
    rejected = asyncio.run(
        process_turn(
            _make_event("No", call_session_id="CS-SW"),
            state,
            control_client=client,
        )
    )
    assert rejected.response_type == "identification_required"
    assert state.current_step == "awaiting_mobile_number"

    # 4. Cancellation utterance containing digits must NOT call identify_customer.
    cancelled = asyncio.run(
        process_turn(
            _make_event("Cancel, do not use 7107420369", call_session_id="CS-SW"),
            state,
            control_client=client,
        )
    )
    assert cancelled.response_type == "cancelled"
    assert state.pending_auth_intent is None
    assert requests == []


def test_duplicate_message_id_in_awaiting_mobile_number_does_not_reidentify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.PERSONAL_BANKING_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    identified_on_c = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal identified_on_c
        if request.method == "POST" and request.url.path.endswith("/identify"):
            identified_on_c = True
            return httpx.Response(
                200,
                json=_session_payload(
                    "CS-DUP-ID",
                    auth_level=AuthLevel.L1_IDENTIFIED,
                    identified=True,
                    masked_mobile="71XXXXXX69",
                ),
            )
        return httpx.Response(
            200,
            json=_session_payload(
                "CS-DUP-ID",
                auth_level=AuthLevel.L1_IDENTIFIED if identified_on_c else AuthLevel.L0_ANONYMOUS,
                identified=identified_on_c,
                masked_mobile="71XXXXXX69" if identified_on_c else None,
            ),
        )

    client, requests = _mock_control(handler)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect("/ws/call/CS-DUP-ID") as ws:
        ws.receive_json()
        ws.send_json(_ws_payload("What is my balance?", call_session_id="CS-DUP-ID", turn_id="t1"))
        ws.receive_json()

        dup_payload = _ws_payload("7107420369", call_session_id="CS-DUP-ID", turn_id="t2")
        ws.send_json(dup_payload)
        first = ws.receive_json()
        ws.send_json(dup_payload)
        second = ws.receive_json()

    assert first["message_id"] == second["message_id"]
    identify_calls = [r for r in requests if r.method == "POST" and r.url.path.endswith("/identify")]
    assert len(identify_calls) == 1


def test_l0_kb_query_remains_functional_when_section_c_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def fail_control(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Section C unreachable", request=request)

    client, _ = _mock_control(fail_control)
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app).websocket_connect("/ws/call/CS-KB-OFFLINE") as ws:
        greeting = ws.receive_json()
        assert greeting["response_type"] == "greeting"

        ws.send_json(
            _ws_payload(
                "What is the minimum balance for savings account?",
                call_session_id="CS-KB-OFFLINE",
                turn_id="t1",
            )
        )
        progress = ws.receive_json()
        assert progress["event"] == "kb_processing_started"
        kb_reply = ws.receive_json()
        assert kb_reply["response_type"] == "kb_query"
        state = state_manager.get_state("CS-KB-OFFLINE")
        assert state is not None
        assert state.identified is False
        assert state.auth_status == "not_started"


def test_verification_locked_does_not_block_card_block_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_nlu_result(
            Intent.BLOCK_CARD,
            entities=NLUEntities(card_type="DEBIT"),
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, _ = _mock_control(
        lambda req: httpx.Response(
            200,
            json=_session_payload(
                "CS-LOCKED-CARD",
                auth_level=AuthLevel.L1_IDENTIFIED,
                identified=True,
                masked_mobile="71XXXXXX69",
                verification_locked=True,
                attempts_left=0,
            ),
        )
    )
    state = ConversationState(call_session_id="CS-LOCKED-CARD")

    resp = asyncio.run(
        process_turn(
            _make_event("My debit card is stolen, block it", call_session_id="CS-LOCKED-CARD"),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "card_selection_required"
    assert state.current_intent == "BLOCK_CARD"
    assert state.current_step == "selecting_card"
    assert state.identified is True
    assert state.verification_locked is True


def test_lifespan_closes_shared_control_client_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_control(
        lambda req: httpx.Response(200, json=_session_payload("CS-LIFE"))
    )
    monkeypatch.setattr(control_client_module, "control_client", client)

    with TestClient(app) as http_client:
        assert http_client.get("/health").status_code == 200
        # Trigger client creation inside the running app.
        asyncio.run(client.get_session_status("CS-LIFE"))
        assert client._http_client is not None

    assert client._http_client is None
