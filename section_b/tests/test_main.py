
"""Tests for the FastAPI health and WebSocket endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_new_websocket_connection_receives_initial_greeting() -> None:
    with client.websocket_connect("/ws/call/call-123") as websocket:
        # The server should greet immediately after connection.
        response = websocket.receive_json()

    assert response["event"] == "agent_response"
    assert response["call_session_id"] == "call-123"
    assert response["turn_id"]
    assert response["decision"] == "greeting"
    assert response["response_type"] == "greeting"
    assert response["spoken_response"]


def test_customer_transcript_receives_normal_response() -> None:
    transcript_event = {
        "event": "user_transcript",
        "call_session_id": "call-123",
        "turn_id": "turn-1",
        "transcript": "I want to block my debit card",
        "stt_confidence": 0.97,
        "detected_language": "en",
        "barge_in": False,
    }

    with client.websocket_connect("/ws/call/call-123") as websocket:
        # First receive the automatic greeting.
        greeting = websocket.receive_json()

        # Then send the customer's message.
        websocket.send_json(transcript_event)

        response = websocket.receive_json()

    assert greeting["decision"] == "greeting"
    assert response["event"] == "agent_response"
    assert response["call_session_id"] == "call-123"
    assert response["turn_id"] == "turn-1"

    # A customer transcript must not trigger another initial greeting.
    assert response["decision"] != "greeting"
    assert response["response_type"] != "greeting"


def test_each_new_connection_receives_its_own_greeting() -> None:
    with client.websocket_connect("/ws/call/call-123") as websocket:
        first_greeting = websocket.receive_json()

    with client.websocket_connect("/ws/call/call-456") as websocket:
        second_greeting = websocket.receive_json()

    assert first_greeting["decision"] == "greeting"
    assert first_greeting["call_session_id"] == "call-123"

    assert second_greeting["decision"] == "greeting"
    assert second_greeting["call_session_id"] == "call-456"
