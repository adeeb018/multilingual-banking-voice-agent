
"""Tests for the FastAPI health endpoint and stateful WebSocket flow."""

from collections.abc import Callable
from datetime import UTC, datetime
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
    assert response["spoken_response"] == "Hello! Welcome to AU Bank. How can I help you today?"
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
