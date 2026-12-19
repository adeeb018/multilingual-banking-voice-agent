
"""Tests for the FastAPI health endpoint and stateful WebSocket flow."""

from collections.abc import Callable
from datetime import UTC, datetime
import logging
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from contracts import (
    AgentResponseEvent,
    Decision,
    ErrorCode,
    ErrorEvent,
    EventType,
    ResponseType,
)

from app.main import app
from app.nlu import nlu_service
from app.nlu.errors import (
    NLUConfigurationError,
    NLUInvalidOutputError,
    NLUNetworkError,
    NLURateLimitError,
    NLUTimeoutError,
)
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUResult,
    Sentiment,
)
from app.state import state_manager
from app.state.conversation_state import ConversationState

client = TestClient(app)
AGENT_RESPONSE_FIELDS = {
    "event",
    "schema_version",
    "message_id",
    "call_session_id",
    "turn_id",
    "occurred_at",
    "spoken_response",
    "response_language",
    "decision",
    "response_type",
}
ERROR_FIELDS = {
    "event",
    "schema_version",
    "message_id",
    "call_session_id",
    "turn_id",
    "occurred_at",
    "code",
    "detail",
    "retryable",
}


def wire_envelope() -> dict[str, object]:
    return {
        "schema_version": 1,
        "message_id": str(uuid4()),
        "occurred_at": datetime.now(UTC).isoformat(),
    }


def valid_agent_response_payload(call_session_id: str) -> dict[str, object]:
    return AgentResponseEvent(
        event=EventType.AGENT_RESPONSE,
        **wire_envelope(),
        call_session_id=call_session_id,
        turn_id="incoming-response-turn",
        spoken_response="A valid response event.",
        response_language="en",
        decision=Decision.CLARIFY,
        response_type=ResponseType.CLARIFICATION,
    ).model_dump(mode="json")


def valid_error_payload(call_session_id: str) -> dict[str, object]:
    return ErrorEvent(
        event=EventType.ERROR,
        **wire_envelope(),
        call_session_id=call_session_id,
        turn_id=None,
        code=ErrorCode.INVALID_MESSAGE,
        detail="A valid error event.",
        retryable=False,
    ).model_dump(mode="json")


def assert_error_event(
    response: dict[str, object],
    *,
    code: ErrorCode,
    call_session_id: str,
) -> None:
    assert set(response) == ERROR_FIELDS
    error = ErrorEvent.model_validate(response)
    assert error.code is code
    assert error.call_session_id == call_session_id
    assert error.event == "error"
    assert error.detail
    assert isinstance(error.retryable, bool)


@pytest.fixture(autouse=True)
def mock_nlu_for_websocket_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        return NLUResult(
            intent=Intent.UNKNOWN,
            language=detected_language,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.5,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_new_websocket_creates_state_and_sends_initial_greeting() -> None:
    call_id = "call-initial-greeting"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        state = state_manager.get_state(call_id)
        response = websocket.receive_json()

        assert state is not None
        assert state.call_session_id == call_id
        assert state.conversation_history == []

    assert response["event"] == "agent_response"
    assert set(response) == AGENT_RESPONSE_FIELDS
    assert response["call_session_id"] == call_id
    assert response["turn_id"] == "initial"
    assert response["decision"] == "greeting"
    assert response["response_type"] == "greeting"
    assert response["spoken_response"] == "Welcome to AU Small Finance Bank. I'm Shreya. How may I help you today?"
    assert response["response_language"] == "en"
    assert response["schema_version"] == 1
    assert state_manager.get_state(call_id) is None


def test_transcript_uses_existing_state_and_updates_history() -> None:
    call_id = "call-existing-state"
    transcript_event = {
        "event": "user_transcript",
        **wire_envelope(),
        "call_session_id": call_id,
        "turn_id": "turn-12",
        "transcript": "I want to block my debit card",
        "stt_confidence": 0.97,
        "detected_language": "es",
        "barge_in": False,
    }

    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        greeting = websocket.receive_json()
        websocket.send_json(transcript_event)
        response = websocket.receive_json()

        state = state_manager.get_state(call_id)
        assert state is not None
        # Unsupported detected language falls back to the English catalog.
        assert state.current_language == "en"
        assert len(state.conversation_history) == 1
        assert state.conversation_history[0] == {
            "turn_id": "turn-12",
            "customer_transcript": "I want to block my debit card",
            "agent_response": "Sorry, I didn't quite understand. Could you please tell me how I can help?",
            "language": "en",
        }

    assert greeting["decision"] == "greeting"
    assert response["event"] == "agent_response"
    assert set(response) == AGENT_RESPONSE_FIELDS
    assert response["call_session_id"] == call_id
    assert response["turn_id"] == "turn-12"
    assert response["decision"] == "clarify"
    assert response["response_type"] == "clarification"
    assert state_manager.get_state(call_id) is None


def test_agent_message_ids_differ_across_greeting_and_consecutive_responses() -> None:
    call_id = "call-unique-agent-message-ids"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        greeting = websocket.receive_json()
        responses = []
        for turn_id in ("turn-one", "turn-two"):
            websocket.send_json(
                {
                    "event": "user_transcript",
                    **wire_envelope(),
                    "call_session_id": call_id,
                    "turn_id": turn_id,
                    "transcript": "Please help",
                    "stt_confidence": 0.97,
                    "detected_language": "en",
                    "barge_in": False,
                }
            )
            responses.append(websocket.receive_json())

    message_ids = [
        UUID(message["message_id"])
        for message in (greeting, *responses)
    ]
    assert len(set(message_ids)) == 3


def test_separate_error_events_receive_different_message_ids() -> None:
    call_id = "call-unique-error-message-ids"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        errors = []
        for malformed_json in ("{", "not-json"):
            websocket.send_text(malformed_json)
            errors.append(websocket.receive_json())

    for error in errors:
        assert_error_event(
            error,
            code=ErrorCode.INVALID_MESSAGE,
            call_session_id=call_id,
        )
    assert errors[0]["message_id"] != errors[1]["message_id"]


def test_disconnect_cleans_up_call_state() -> None:
    call_id = "call-cleanup"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        assert state_manager.get_state(call_id) is not None

    assert state_manager.get_state(call_id) is None


def test_disconnect_does_not_remove_another_sessions_state() -> None:
    first_call = "call-stays-open"
    second_call = "call-disconnects"
    with client.websocket_connect(f"/ws/call/{first_call}") as first_websocket:
        first_websocket.receive_json()
        with client.websocket_connect(f"/ws/call/{second_call}") as second_websocket:
            second_websocket.receive_json()
            assert state_manager.get_state(first_call) is not None
            assert state_manager.get_state(second_call) is not None

            second_websocket.send_json(
                {
                    "event": "user_transcript",
                    **wire_envelope(),
                    "call_session_id": second_call,
                    "turn_id": "second-turn",
                    "transcript": "Second session",
                    "stt_confidence": 0.9,
                    "detected_language": "es",
                    "barge_in": False,
                }
            )
            second_websocket.receive_json()
            second_state = state_manager.get_state(second_call)
            assert second_state is not None
            assert len(second_state.conversation_history) == 1
            assert second_state.conversation_history[0]["turn_id"] == "second-turn"

        assert state_manager.get_state(first_call) is not None
        assert state_manager.get_state(second_call) is None

        first_websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": first_call,
                "turn_id": "first-turn",
                "transcript": "First session",
                "stt_confidence": 0.9,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        first_websocket.receive_json()
        first_state = state_manager.get_state(first_call)
        assert first_state is not None
        assert len(first_state.conversation_history) == 1
        assert first_state.conversation_history[0]["turn_id"] == "first-turn"

    assert state_manager.get_state(first_call) is None


def test_duplicate_connection_is_rejected_without_affecting_original_state() -> None:
    call_id = "call-duplicate-connection"
    with client.websocket_connect(f"/ws/call/{call_id}") as original:
        original.receive_json()
        original_state = state_manager.get_state(call_id)
        assert original_state is not None
        original_state.current_language = "fr"
        assert state_manager.update_state(original_state)

        # A second live connection with the same ID is accepted only far enough
        # to receive a clear rejection, then closed with policy code 1008.
        with client.websocket_connect(f"/ws/call/{call_id}") as duplicate:
            rejection = duplicate.receive_json()
            assert_error_event(
                rejection,
                code=ErrorCode.SESSION_CONFLICT,
                call_session_id=call_id,
            )
            with pytest.raises(WebSocketDisconnect):
                duplicate.receive_json()

        state_after_rejection = state_manager.get_state(call_id)
        assert state_after_rejection is not None
        assert state_after_rejection.current_language == "fr"
        assert state_after_rejection.conversation_history == []

        # The original connection remains usable after duplicate rejection.
        original.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "original-turn",
                "transcript": "Please help",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = original.receive_json()
        assert response["turn_id"] == "original-turn"
        assert state_manager.get_state(call_id) is not None

    assert state_manager.get_state(call_id) is None


def test_invalid_transcript_event_returns_error_and_connection_continues() -> None:
    call_id = "call-validation"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_json({"event": "user_transcript", "call_session_id": call_id})
        error_response = websocket.receive_json()

        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-valid",
                "transcript": "Please help",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        valid_response = websocket.receive_json()

    assert_error_event(
        error_response,
        code=ErrorCode.INVALID_MESSAGE,
        call_session_id=call_id,
    )
    assert valid_response["response_type"] == "clarification"


@pytest.mark.parametrize(
    "payload_builder",
    [valid_agent_response_payload, valid_error_payload],
    ids=["agent-response", "error-event"],
)
def test_non_transcript_events_are_rejected_as_incoming_messages(
    payload_builder: Callable[[str], dict[str, object]],
) -> None:
    call_id = "call-wrong-event-type"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_json(payload_builder(call_id))
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INVALID_MESSAGE,
        call_session_id=call_id,
    )
    assert "errors" not in response


def test_malformed_json_returns_public_invalid_message_error() -> None:
    call_id = "call-malformed-json"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_text("{")
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INVALID_MESSAGE,
        call_session_id=call_id,
    )


def test_invalid_binary_frame_returns_public_invalid_message_error() -> None:
    call_id = "call-invalid-binary-frame"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_bytes(b"\xff")
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INVALID_MESSAGE,
        call_session_id=call_id,
    )


def test_state_creation_failure_returns_safe_internal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "call-state-creation-failure"
    create_state = state_manager.create_state

    def fail_create_state(
        *args: object,
        **kwargs: object,
    ) -> None:
        create_state(*args, **kwargs)
        raise RuntimeError("private state creation detail")

    monkeypatch.setattr(state_manager, "create_state", fail_create_state)
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        response = websocket.receive_json()
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INTERNAL_ERROR,
        call_session_id=call_id,
    )
    assert response["detail"] == "The call session could not be initialized."
    assert state_manager.get_state(call_id) is None


def test_initial_greeting_failure_returns_safe_internal_error_and_cleans_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import websocket as websocket_module

    call_id = "call-greeting-creation-failure"

    def fail_greeting(call_session_id: str) -> None:
        raise RuntimeError("private greeting construction detail")

    monkeypatch.setattr(websocket_module, "create_initial_greeting", fail_greeting)
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        response = websocket.receive_json()
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INTERNAL_ERROR,
        call_session_id=call_id,
    )
    assert response["detail"] == "The initial response could not be created."
    assert state_manager.get_state(call_id) is None


def test_state_lookup_failure_returns_safe_internal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "call-state-lookup-failure"

    def fail_get_state(*args: object, **kwargs: object) -> None:
        raise RuntimeError("private state lookup detail")

    monkeypatch.setattr(state_manager, "get_state", fail_get_state)
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-1",
                "transcript": "Hello",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INTERNAL_ERROR,
        call_session_id=call_id,
    )
    assert response["detail"] == "Conversation state is unavailable for this call."


def test_mismatched_call_id_returns_error() -> None:
    with client.websocket_connect("/ws/call/call-path-id") as websocket:
        websocket.receive_json()
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": "different-id",
                "turn_id": "turn-1",
                "transcript": "Hello",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INVALID_MESSAGE,
        call_session_id="call-path-id",
    )
    assert response["turn_id"] == "turn-1"


@pytest.mark.parametrize(
    ("error_type", "retryable"),
    [
        (NLUTimeoutError, True),
        (NLUConfigurationError, False),
        (NLURateLimitError, True),
        (NLUNetworkError, True),
        (NLUInvalidOutputError, True),
    ],
)
def test_nlu_failure_returns_error_without_recording_turn(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    retryable: bool,
) -> None:
    call_id = f"call-nlu-{error_type.__name__}"

    async def timeout_nlu(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        raise error_type("Private provider-specific detail.")

    monkeypatch.setattr(nlu_service, "analyze", timeout_nlu)
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-timeout",
                "transcript": "Yes",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = websocket.receive_json()
        state = state_manager.get_state(call_id)
        assert state is not None
        assert state.conversation_history == []

    assert_error_event(
        response,
        code=ErrorCode.SERVICE_UNAVAILABLE,
        call_session_id=call_id,
    )
    assert response["turn_id"] == "turn-timeout"
    assert response["retryable"] is retryable
    assert response["detail"] == "Conversation processing is temporarily unavailable."
    assert "Private provider-specific detail." not in response["detail"]
    assert state_manager.get_state(call_id) is None


def test_missing_session_state_returns_error() -> None:
    call_id = "call-state-removed"
    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        assert state_manager.delete_state(call_id)
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-1",
                "transcript": "Please help",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INTERNAL_ERROR,
        call_session_id=call_id,
    )
    assert response["turn_id"] == "turn-1"


def test_exchange_persistence_failure_returns_normalized_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "call-record-failure"
    monkeypatch.setattr(state_manager, "record_exchange", lambda *args, **kwargs: False)

    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-1",
                "transcript": "Please help",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INTERNAL_ERROR,
        call_session_id=call_id,
    )
    assert response["turn_id"] == "turn-1"


def test_unexpected_processing_error_returns_safe_error_and_cleans_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import websocket as websocket_module

    call_id = "call-processing-error"

    def raise_processing_error(event: object, state: object) -> None:
        raise RuntimeError("unexpected processing error")

    monkeypatch.setattr(websocket_module, "process_turn", raise_processing_error)

    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-1",
                "transcript": "Please help",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.INTERNAL_ERROR,
        call_session_id=call_id,
    )
    assert response["turn_id"] == "turn-1"
    assert "unexpected processing error" not in response["detail"]
    assert state_manager.get_state(call_id) is None


@pytest.mark.parametrize(
    ("http_status", "body", "expected_class", "expected_retryable", "expected_log_status"),
    [
        (
            402,
            {
                "error": {
                    "code": 402,
                    "message": "Insufficient credits sk-or-v1-secret-12345678",
                    "metadata": {"reason": "insufficient_credits"},
                }
            },
            "NLUConfigurationError",
            False,
            "402",
        ),
        (
            402,
            {
                "error": {
                    "code": 402,
                    "message": "Retry after in-flight requests settle sk-or-v1-secret-12345678",
                    "metadata": {"reason": "in_flight_budget_exhausted"},
                }
            },
            "NLURateLimitError",
            True,
            "402",
        ),
        (429, None, "NLURateLimitError", True, "429"),
        (None, None, "NLUTimeoutError", True, "none"),
    ],
)
def test_nlu_provider_failures_log_safely_and_preserve_error_contract(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    http_status: int | None,
    body: dict[str, object] | None,
    expected_class: str,
    expected_retryable: bool,
    expected_log_status: str,
) -> None:
    from app.nlu.openrouter_client import OpenRouterClient
    from app.nlu.service import NLUService

    class _ProviderSDKError(Exception):
        def __init__(self) -> None:
            super().__init__("sdk error sk-or-v1-secret-12345678 raw transcript pin 4821")
            if http_status is not None:
                self.status_code = http_status
            if body is not None:
                self.body = body

    class _TimeoutSDKError(Exception):
        def __init__(self) -> None:
            super().__init__("Request timed out sk-or-v1-secret-12345678")

    class _FailingCompletions:
        async def create(self, **kwargs: object) -> object:
            if http_status is None:
                raise _TimeoutSDKError()
            raise _ProviderSDKError()

    or_client = OpenRouterClient(
        api_key="sk-or-v1-secret-12345678",
        sdk_client=SimpleNamespace(chat=SimpleNamespace(completions=_FailingCompletions())),
    )
    real_nlu = NLUService(provider_client=or_client)
    monkeypatch.setattr(nlu_service, "_provider_client", or_client)
    monkeypatch.setattr(nlu_service, "analyze", real_nlu.analyze)

    call_id = f"call-nlu-log-{expected_class}-{http_status}"
    raw_transcript = "Check FD rate my secret PIN 4821"
    with caplog.at_level(logging.WARNING, logger="app.api.websocket"):
        with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
            websocket.receive_json()
            websocket.send_json(
                {
                    "event": "user_transcript",
                    **wire_envelope(),
                    "call_session_id": call_id,
                    "turn_id": "turn-fail",
                    "transcript": raw_transcript,
                    "stt_confidence": 0.97,
                    "detected_language": "en",
                    "barge_in": False,
                }
            )
            response = websocket.receive_json()

    assert_error_event(
        response,
        code=ErrorCode.SERVICE_UNAVAILABLE,
        call_session_id=call_id,
    )
    assert response["turn_id"] == "turn-fail"
    assert response["retryable"] is expected_retryable
    assert response["detail"] == "Conversation processing is temporarily unavailable."

    relevant_logs = [rec.getMessage() for rec in caplog.records if call_id in rec.getMessage()]
    assert len(relevant_logs) == 1
    log_text = relevant_logs[0]
    assert f"error_class={expected_class}" in log_text
    assert "provider=openrouter" in log_text
    assert f"http_status={expected_log_status}" in log_text
    assert "turn_id=turn-fail" in log_text
    assert "sk-or-v1-secret-12345678" not in log_text
    assert raw_transcript not in log_text
    assert "4821" not in log_text


def test_nlu_provider_failure_mid_session_does_not_corrupt_conversation_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contracts import AuthLevel, ControlResponse, ControlStatus

    from app import control_client as control_client_module
    from app.control_client import ControlClient, SessionStatus
    from app.handlers import conversation as conversation_handlers
    from app.nlu.openrouter_client import OpenRouterClient
    from app.nlu.schemas import NLUEntities, RateProduct
    from app.nlu.service import NLUService

    call_id = "call-nlu-state-preserved"

    class _TwoStepCompletions:
        def __init__(self) -> None:
            self.calls = 0

        async def create(self, **kwargs: object) -> object:
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=NLUResult(
                                    intent=Intent.KB_QUERY,
                                    entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT),
                                    language="en",
                                    sentiment=Sentiment.NEUTRAL,
                                    confidence=0.95,
                                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                                ).model_dump_json()
                            )
                        )
                    ]
                )
            if self.calls == 2:
                err = Exception("Insufficient credits")
                setattr(err, "status_code", 402)
                raise err
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=NLUResult(
                                intent=Intent.KB_QUERY,
                                entities=NLUEntities(tenure_months=24),
                                language="en",
                                sentiment=Sentiment.NEUTRAL,
                                confidence=0.95,
                                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                            ).model_dump_json()
                        )
                    )
                ]
            )

    class _FakeControlClient(ControlClient):
        @property
        def is_configured(self) -> bool:
            return True

        async def get_session_status(self, call_session_id: str) -> SessionStatus:
            return SessionStatus(
                call_session_id=call_session_id,
                identified=False,
                auth_level=AuthLevel.L0_ANONYMOUS,
                attempts_left=3,
                verification_locked=False,
            )

        async def submit_control(self, request: object) -> ControlResponse:
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "tenure": "18 Months 1 Day to 24 Months",
                    "rate_pct": 7.0,
                    "senior_citizen_rate_applied": False,
                    "senior_citizen_rate_pct": 7.5,
                    "applies_to": "deposits below 3 crore",
                    "effective_date": "2026-04-23",
                    "source_id": "td_domestic_retail_fd_6",
                },
            )

    fake_control = _FakeControlClient()
    or_client = OpenRouterClient(
        api_key="test-key",
        sdk_client=SimpleNamespace(chat=SimpleNamespace(completions=_TwoStepCompletions())),
    )
    real_nlu = NLUService(provider_client=or_client)
    monkeypatch.setattr(nlu_service, "_provider_client", or_client)
    monkeypatch.setattr(nlu_service, "analyze", real_nlu.analyze)
    monkeypatch.setattr(control_client_module, "control_client", fake_control)
    monkeypatch.setattr(conversation_handlers.control_client_module, "control_client", fake_control)

    with client.websocket_connect(f"/ws/call/{call_id}") as websocket:
        websocket.receive_json()

        # Turn 1 succeeds and establishes workflow state.
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-1",
                "transcript": "What is the FD rate?",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        turn1 = websocket.receive_json()
        assert turn1["event"] == "agent_response"
        assert turn1["response_type"] == "missing_information"

        state_after_t1 = state_manager.get_state(call_id)
        assert state_after_t1 is not None
        snapshot_history = list(state_after_t1.conversation_history)
        snapshot_step = state_after_t1.current_step
        snapshot_intent = state_after_t1.current_intent
        snapshot_entities = dict(state_after_t1.entities)

        # Turn 2 hits OpenRouter 402; error returned and prior state must remain intact.
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-2",
                "transcript": "For 2 years and 25 crores",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        turn2 = websocket.receive_json()
        assert_error_event(
            turn2,
            code=ErrorCode.SERVICE_UNAVAILABLE,
            call_session_id=call_id,
        )
        assert turn2["retryable"] is False

        state_after_t2 = state_manager.get_state(call_id)
        assert state_after_t2 is not None
        assert state_after_t2.conversation_history == snapshot_history
        assert state_after_t2.current_step == snapshot_step
        assert state_after_t2.current_intent == snapshot_intent
        assert state_after_t2.entities == snapshot_entities

        # Turn 3 recovers cleanly in the same session.
        websocket.send_json(
            {
                "event": "user_transcript",
                **wire_envelope(),
                "call_session_id": call_id,
                "turn_id": "turn-3",
                "transcript": "For 2 years",
                "stt_confidence": 0.97,
                "detected_language": "en",
                "barge_in": False,
            }
        )
        turn3 = websocket.receive_json()
        assert turn3["event"] == "agent_response"
        state_after_t3 = state_manager.get_state(call_id)
        assert state_after_t3 is not None
        assert len(state_after_t3.conversation_history) == 2
