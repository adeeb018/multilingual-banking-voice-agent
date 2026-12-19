from datetime import UTC, datetime
from uuid import uuid4

import httpx

from qa.adapters.integrated import IntegratedAdapter, VerificationResult


def test_verification_event_uses_shared_prompt_turn_and_no_pin():
    adapter = IntegratedAdapter("ws://127.0.0.1:8000", "http://127.0.0.1:8001", "unused", "4821")

    def control(request):
        import json

        event = json.loads(request.content)
        assert request.url.path == "/dtmf"
        assert event["digits"] == "4821#" and event["turn_id"] == "7"
        return httpx.Response(200, json={"call_session_id": "qa-test", "auth_id": "auth-secret-internal",
                                         "verified": True, "auth_level": "L2", "attempts_left": 3,
                                         "verification_locked": False, "reason": None})

    with httpx.Client(base_url="http://control.test", transport=httpx.MockTransport(control)) as client:
        result = adapter._keypad(client, "qa-test", "7", "4821")
    event = VerificationResult(event="verification_result", schema_version=1, message_id=uuid4(),
                               call_session_id="qa-test", turn_id="7", occurred_at=datetime.now(UTC),
                               **result.model_dump(exclude={"call_session_id"}))
    wire = event.model_dump(mode="json")
    assert wire["verified"] and wire["turn_id"] == "7"
    assert "digits" not in wire and "auth_id" not in wire and "4821" not in str(wire)


def test_adapter_accepts_the_pending_verification_prompt():
    adapter = IntegratedAdapter("ws://127.0.0.1:8000", "http://127.0.0.1:8001", "unused", "4821")

    class Socket:
        def recv(self, timeout):
            import json

            return json.dumps({"event": "agent_response", "schema_version": 1, "message_id": str(uuid4()),
                               "call_session_id": "qa-test", "turn_id": "7", "occurred_at": datetime.now(UTC).isoformat(),
                               "spoken_response": "Enter your PIN securely.", "response_language": "en",
                               "decision": "clarify", "response_type": "verification_required"})

    assert adapter._receive(Socket(), "qa-test", "7").response_type == "verification_required"
