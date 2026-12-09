# Section B: Conversation Backend

A small FastAPI service that accepts transcript events from Section A, runs
deterministic conversation logic, and sends response events back over a
WebSocket. This first version intentionally has no LLM, banking operations,
authentication, Redis, or workflow framework.

## Modules

- `app/main.py` creates the FastAPI application and exposes `GET /health`.
- `app/api/websocket.py` implements `WS /ws/call/{call_session_id}`. It validates
  incoming JSON, checks the session ID, and delegates to conversation logic.
- `app/schemas.py` defines the Pydantic `UserTranscriptEvent` and
  `AgentResponseEvent` protocol models. The repository's shared schema modules
  are currently empty, so these Section B models live alongside this service
  rather than duplicating an existing shared model.
- `app/handlers/conversation.py` implements `process_turn()` independently of
  HTTP/WebSocket handling. It returns a fixed English greeting for recognized
  greetings and a generic clarification otherwise.
- `tests/test_main.py` checks the health endpoint and WebSocket request/response
  contract.
- `tests/test_conversation.py` checks greeting and clarification behavior.
- `requirements.txt` lists runtime and test dependencies; `pytest.ini` makes
  tests discoverable from either this directory or the repository root.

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
