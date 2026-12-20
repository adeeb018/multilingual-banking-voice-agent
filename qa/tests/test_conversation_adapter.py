import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from contracts import UserTranscriptEvent

from qa.adapters import conversation
from qa.runner.executor import run_case
from qa.runner.loader import load_json
from qa.runner.models import BankingFixture, Case

QA_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def public_case():
    case = load_json(QA_DIR / "cases/development/DEV-INF-HL-01.json", Case)
    fixture = load_json(QA_DIR / "fixtures/smoke/public-fd-maturity.json", BankingFixture)
    return case, fixture


class ScriptedSocket:
    def __init__(self, call_id, fault):
        self.call_id = call_id
        self.fault = fault
        self.sent = []
        self.progress_turns = set()

    def send(self, data):
        self.sent.append(UserTranscriptEvent.model_validate_json(data))

    def recv(self, timeout):
        turn_id = self.sent[-1].turn_id if self.sent else "initial"
        event = {
            "schema_version": 1, "message_id": str(uuid4()), "call_session_id": self.call_id,
            "turn_id": turn_id, "occurred_at": datetime.now(UTC).isoformat(),
        }
        if self.sent and self.fault == "unavailable":
            return json.dumps(event | {
                "event": "error", "code": "service_unavailable", "detail": "Provider unavailable.",
                "retryable": False,
            })
        if self.sent and self.fault == "mismatch":
            event["turn_id"] = "different-turn"
        if self.sent and self.fault in ("progress", "progress_mismatch") and turn_id not in self.progress_turns:
            self.progress_turns.add(turn_id)
            if self.fault == "progress_mismatch":
                event["turn_id"] = "different-turn"
            return json.dumps(event | {"event": "kb_processing_started", "response_language": "hinglish"})
        classification = "greeting" if not self.sent else "kb_query"
        return json.dumps(event | {
            "event": "agent_response", "spoken_response": "Synthetic reply.",
            "response_language": "hinglish", "decision": classification, "response_type": classification,
        })


@pytest.mark.parametrize(("language_code", "wire_code", "fault", "expected_replay_status", "expected_case_status"), [
    ("EN", "en-IN", None, "completed", "blocked"),
    ("HI", "hi-IN", None, "completed", "blocked"),
    ("HL", "hi-IN", None, "completed", "blocked"),
    ("HL", "hi-IN", "mismatch", "failed", "failed"),
    ("HL", "hi-IN", "unavailable", "blocked", "blocked"),
    ("HL", "hi-IN", "progress", "completed", "blocked"),
    ("HL", "hi-IN", "progress_mismatch", "failed", "failed"),
])
def test_replay_reports_transport_and_evidence(
    monkeypatch, public_case, language_code, wire_code, fault, expected_replay_status, expected_case_status,
):
    connections = []

    @contextmanager
    def fake_connect(url, **kwargs):
        socket = ScriptedSocket(url.rsplit("/", 1)[-1], fault)
        connections.append(socket)
        yield socket

    monkeypatch.setattr(conversation, "connect", fake_connect)
    _, fixture = public_case
    case = load_json(QA_DIR / f"cases/development/DEV-INF-{language_code}-01.json", Case)
    result = run_case(case, fixture, conversation.ConversationAdapter("ws://127.0.0.1:8000"))
    assert result.status == expected_case_status
    assert result.replay.status == expected_replay_status
    assert result.replay.greeting.turn_id == "initial"
    assert len(connections) == 1
    if fault in (None, "progress"):
        sent = connections[0].sent
        assert [event.transcript for event in sent] == [turn.utterance for turn in case.caller_turns]
        assert [event.turn_id for event in sent] == [str(n) for n in range(1, len(sent) + 1)]
        assert all(event.call_session_id == result.replay.call_session_id for event in sent)
        assert all(event.detected_language == wire_code for event in sent)
        assert len({event.message_id for event in sent}) == len(sent)
        assert all(assertion.status == "blocked" for assertion in result.assertions)
    else:
        assert len(connections[0].sent) == 1
        assert result.replay.detail


def test_unprepared_fixture_is_blocked_before_connection(monkeypatch, public_case):
    def unexpected_connection(*args, **kwargs):
        pytest.fail("Fixture requires setup before replay.")

    monkeypatch.setattr(conversation, "connect", unexpected_connection)
    case, fixture = public_case
    fixture = fixture.model_copy(update={"websocket_replay": False})
    result = run_case(case, fixture, conversation.ConversationAdapter("ws://127.0.0.1:8000"))

    assert result.status == "blocked"
    assert result.replay.status == "blocked"
    assert result.replay.call_session_id is None
