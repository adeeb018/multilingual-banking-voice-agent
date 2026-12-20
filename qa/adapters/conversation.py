"""Replay synthetic caller turns against Section B's public WebSocket."""

from datetime import UTC, datetime
from math import isfinite
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from contracts import AgentResponseEvent, Decision, ErrorCode, ErrorEvent, EventType, KbProcessingStartedEvent, UserTranscriptEvent
from pydantic import TypeAdapter, ValidationError
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from qa.runner.models import BankingFixture, Case, Observation, ReplayReply, WebSocketReplay

# Section A labels both Hindi and code-mixed Hindi speech as hi-IN.
_LANGUAGES = {"english": "en-IN", "hindi": "hi-IN", "hinglish": "hi-IN"}
_RESPONSE = TypeAdapter(AgentResponseEvent | ErrorEvent | KbProcessingStartedEvent)


class ReplayProtocolError(Exception):
    """Section B did not produce the expected wire event."""


class ReplayDependencyError(Exception):
    """Section B reported an unavailable dependency."""


class ConversationAdapter:
    mode = "websocket"
    _response = _RESPONSE

    def __init__(self, base_url: str, timeout: float = 25.0) -> None:
        url = urlsplit(base_url)
        if (
            url.scheme not in {"ws", "wss"} or not url.hostname
            or url.username is not None or url.query or url.fragment
        ):
            raise ValueError("Use a ws:// or wss:// base URL without credentials, query, or fragment.")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("WebSocket timeout must be a finite positive number.")
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def observe(self, case: Case, fixture: BankingFixture) -> Observation:
        if not fixture.websocket_replay:
            return Observation(replay=WebSocketReplay(
                status="blocked",
                detail="The transcript adapter cannot prepare this fixture's Control or handoff state.",
            ))

        session_id = f"qa-{uuid4().hex}"
        replay = WebSocketReplay(status="completed", call_session_id=session_id)
        try:
            with connect(
                f"{self._base_url}/ws/call/{session_id}",
                open_timeout=self._timeout,
                close_timeout=self._timeout,
            ) as socket:
                replay.greeting = self._receive(socket, session_id, "initial")
                if replay.greeting.decision != Decision.GREETING:
                    raise ReplayProtocolError("The initial event is not a greeting.")
                for number, turn in enumerate(case.caller_turns, start=1):
                    replay.replies.append(self._turn(socket, session_id, str(number), case.language, turn.utterance))
        except ReplayProtocolError as error:
            replay.status = "failed"
            replay.detail = str(error)
        except (ReplayDependencyError, InvalidHandshake, OSError, TimeoutError, ConnectionClosed) as error:
            replay.status = "blocked"
            replay.detail = str(error) if isinstance(error, ReplayDependencyError) else type(error).__name__

        reply = replay.replies[-1].text if replay.replies else None
        return Observation(reply=reply, replay=replay)

    def _turn(self, socket: ClientConnection, session_id: str, turn_id: str, language: str, utterance: str) -> ReplayReply:
        event = UserTranscriptEvent(
            event=EventType.USER_TRANSCRIPT, schema_version=1, message_id=uuid4(),
            call_session_id=session_id, turn_id=turn_id, occurred_at=datetime.now(UTC),
            transcript=utterance, stt_confidence=1.0, detected_language=_LANGUAGES[language], barge_in=False,
        )
        started = perf_counter()
        socket.send(event.model_dump_json())
        reply = self._receive(socket, session_id, turn_id)
        reply.latency_ms = round((perf_counter() - started) * 1000, 3)
        return reply

    def _receive(self, socket: ClientConnection, session_id: str, turn_id: str) -> ReplayReply:
        deadline = perf_counter() + self._timeout
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"Turn {turn_id}: final response timed out.")
            try:
                event = self._response.validate_json(socket.recv(timeout=remaining))
            except ValidationError:
                raise ReplayProtocolError(f"Turn {turn_id}: invalid response event.") from None
            if event.call_session_id != session_id:
                raise ReplayProtocolError(f"Turn {turn_id}: response session does not match the request.")
            if not isinstance(event, KbProcessingStartedEvent):
                break
            if event.turn_id != turn_id or turn_id == "initial":
                raise ReplayProtocolError(f"Turn {turn_id}: progress event does not match the request.")
        if isinstance(event, ErrorEvent):
            if event.turn_id is not None and event.turn_id != turn_id:
                raise ReplayProtocolError(f"Turn {turn_id}: error turn ID does not match the request.")
            detail = f"Turn {turn_id}: Section B returned {event.code.value}."
            if event.code == ErrorCode.SERVICE_UNAVAILABLE:
                raise ReplayDependencyError(detail)
            raise ReplayProtocolError(detail)
        if event.turn_id != turn_id or not event.spoken_response.strip():
            raise ReplayProtocolError(f"Turn {turn_id}: missing reply text or mismatched turn ID.")
        return ReplayReply(
            turn_id=event.turn_id, text=event.spoken_response, language=event.response_language,
            decision=event.decision.value, response_type=str(event.response_type),
        )
