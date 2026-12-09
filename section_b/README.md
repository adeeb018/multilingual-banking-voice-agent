# Section B: Conversation Backend

A small FastAPI service that accepts transcript events from Section A, keeps
per-call conversation state in memory, runs deterministic conversation logic,
and sends response events back over a WebSocket. This stage intentionally has
no LLM, NLU, banking operations, authentication, Redis, or workflow framework.

## Modules

- `app/main.py` creates the FastAPI application and exposes `GET /health`.
- `app/api/websocket.py` implements `WS /ws/call/{call_session_id}`. It validates
  incoming JSON, checks the session ID, creates state on connect, delegates
  each turn, records history, and cleans up state when the connection ends.
- `app/schemas.py` defines the Pydantic `UserTranscriptEvent` and
  `AgentResponseEvent` protocol models. The repository's shared schema modules
  are currently empty, so these Section B models live alongside this service
  rather than duplicating an existing shared model.
- `app/state/conversation_state.py` defines `ConversationState`, including
  language, recent history, intent/step placeholders, entities, authentication
  status, pending action, and failed-turn count.
- `app/state/manager.py` implements `StateManager` over an in-memory dictionary.
  It creates, retrieves, updates, and deletes independent state snapshots,
  limits history to six exchanges, and redacts credential-like values and
  numeric sequences from history text before storing it.
- `app/handlers/conversation.py` implements the initial greeting and
  `process_turn(event, state)` independently of HTTP/WebSocket handling. The
  current turn behavior is a fixed English clarification; the initial greeting
  is sent once when a WebSocket connects.
- `tests/test_main.py` checks health, greeting, state-aware WebSocket processing,
  history, cleanup, per-call isolation, and validation/error handling.
- `tests/test_state_manager.py` checks state defaults, retrieval, update, delete,
  isolation, copy behavior, bounded history, and redaction.
- `tests/test_conversation.py` checks clarification and the handling of greeting
  transcripts.
- `requirements.txt` lists runtime and test dependencies; `pytest.ini` makes
  tests discoverable from either this directory or the repository root.

## Conversation state flow and storage

When a WebSocket connects, the API creates a fresh `ConversationState` keyed by
`call_session_id`, then sends the initial greeting. For each valid transcript,
the API retrieves an independent copy of that session's state and passes it
with the event to `process_turn()`. It then records the customer transcript,
agent response, turn ID, and detected language before sending the response.
The manager sanitizes history text and retains only the latest six exchanges.
When the socket closes—or handling exits because of an unexpected exception—a
`finally` block deletes that session's state. Missing state is reported as a
JSON error instead of being used or recreated implicitly.

State storage is process-local and in-memory only. It is lost on restart and is
not shared across multiple server worker processes. This is intentionally a
development-stage implementation, not durable storage. History sanitization is
conservative: it redacts labeled PIN/OTP/CVV-like values and all 3–19 digit
numeric sequences (including spaced or dashed sequences), so ordinary numbers
in transcript text may also be redacted. The initial greeting is not stored as
a customer/agent exchange.

## Install and run

From the repository root:

```bash
python3 -m pip install -r section_b/requirements.txt
cd section_b
uvicorn app.main:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health`. Connect a
WebSocket client to `ws://127.0.0.1:8000/ws/call/{call_session_id}` and send a
JSON object matching `UserTranscriptEvent`; the server replies with an
`AgentResponseEvent` JSON object. Invalid events receive a JSON error response.

## Run tests

From the repository root:

```bash
python3 -m pytest -c section_b/pytest.ini
```

Or, from `section_b`:

```bash
python3 -m pytest
```
