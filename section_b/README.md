# Section B: Conversation Backend

A small FastAPI service that accepts transcript events from Section A, keeps
per-call conversation state in memory, classifies each transcript with Gemini
NLU, and sends response events back over a WebSocket. NLU is not an intent
router: this stage still does not implement banking operations, authentication,
RAG, Redis, or workflow execution.

## Modules

- `app/main.py` creates the FastAPI application and exposes `GET /health`.
- `app/settings.py` defines central Pydantic Settings, loading environment
  variables and the absolute `section_b/.env` path derived from its location.
- `app/api/websocket.py` implements `WS /ws/call/{call_session_id}`. It validates
  incoming JSON, protects session ownership, creates state on connect, awaits
  turn processing, records history, and cleans up state on disconnect.
- `app/schemas.py` defines the Pydantic `UserTranscriptEvent` and
  `AgentResponseEvent` protocol models. The repository's shared schema modules
  are currently empty, so these models stay local to Section B.
- `app/state/conversation_state.py` defines per-call `ConversationState`.
- `app/state/manager.py` keeps independent state snapshots in memory, limits
  history to six exchanges, and sanitizes retained text.
- `app/handlers/conversation.py` sends the initial greeting and implements
  asynchronous `process_turn(event, state)`. It runs NLU and updates state, then
  returns a fixed English clarification; no intent router or operation exists.
- `app/nlu/schemas.py` defines controlled intent, sentiment, and confirmation
  enums plus typed banking entities and the `NLUResult` output schema.
- `app/nlu/prompts.py` contains Gemini instructions for English, Malayalam,
  Hindi, and Hinglish understanding, context use, and safe entity extraction.
- `app/nlu/gemini_client.py` wraps Google's official async `google-genai` SDK,
  structured JSON output, model selection, and request timeouts.
- `app/nlu/service.py` builds sanitized per-turn context, calls Gemini, and
  validates its output. API failures do not produce fabricated NLU results.
- `app/nlu/errors.py` defines controlled configuration, timeout, rate-limit,
  API, and invalid-output errors returned by the WebSocket as error events.
- `tests/test_main.py` covers health, greeting, stateful WebSocket processing,
  cleanup, isolation, and validation with NLU mocked.
- `tests/test_state_manager.py` covers state defaults, lifecycle, isolation,
  copy behavior, bounded history, and redaction.
- `tests/test_conversation.py` covers clarification and state updates with NLU
  mocked.
- `tests/test_nlu.py` covers classification schemas, multilingual samples,
  contextual card selection, confirmation signals, missing entities,
  sanitization, invalid output, and controlled Gemini errors using mocks.
- `tests/test_gemini_integration.py` contains a separate opt-in live API test.
- `requirements.txt` lists runtime/test dependencies; `pytest.ini` configures
  test discovery and the integration-test marker.

## Gemini configuration and NLU contract

Set these environment variables for live use:

- `GEMINI_API_KEY` is required. Do not commit or log this secret.
- `GEMINI_MODEL` optionally overrides the model; the default is
  `gemini-3.8-flash`.
- `GEMINI_TIMEOUT_SECONDS` optionally sets the positive request timeout in
  seconds; it defaults to `20`.

For local development, copy `section_b/.env.example` to `section_b/.env` and
replace the placeholder API key. The actual `.env` is ignored by Git. Settings
are centrally loaded by `app/settings.py`; the API key is held as Pydantic
`SecretStr` and is revealed only when passed to the SDK client. Tests can
override settings directly or supply a fake SDK client without accessing or
printing a real key.

`NLUResult` contains a controlled `intent`, structured optional entities
(`card_type`, `card_last4`, `account_type`, `amount`, `currency`), `language`,
controlled `sentiment`, confidence from 0 to 1, and a controlled
`confirmation_signal`. YES/NO is classification only; this NLU stage never
approves or executes banking operations.

The service sends the current transcript, detected language, up to six recent
sanitized exchanges, and a limited workflow context: current step, current
intent, and whether a confirmation is pending. It excludes authentication
status, pending-action contents, API keys, and unrelated state. Labeled PIN,
OTP, and CVV values are redacted; all multi-digit numeric sequences are also
redacted before model submission unless explicitly identified as the card's
last four digits. Labeled API secrets and Google API key formats are redacted as
well. A clearly stated card suffix can remain available for card-selection
context.

Missing keys, timeouts, rate limits, API/network errors, and malformed or
schema-invalid output become controlled NLU errors. The WebSocket sends an
error event and does not record an invented response or interpret an API
failure as confirmation. Unexpected errors still propagate through the
existing cleanup path.

## Conversation state flow and storage

On connect, the API creates a fresh state for the call and sends the initial
greeting without calling Gemini. For each valid transcript it retrieves that
call's state, calls asynchronous NLU processing, persists the updated state
and sanitized history, then sends the existing clarification response. Session
ownership prevents duplicate call IDs from overwriting or deleting another
connection's state. Disconnect cleanup remains in `finally`.

State is process-local and in-memory only. It is lost on restart and is not
shared among multiple server worker processes. History retention is limited to
six exchanges; existing storage sanitization may also redact ordinary numbers.

## Install and run

From the repository root:

```bash
python3 -m pip install -r section_b/requirements.txt
cp section_b/.env.example section_b/.env  # then edit section_b/.env locally
cd section_b
uvicorn app.main:app --reload
```

The health endpoint is at `http://127.0.0.1:8000/health`. Connect to
`ws://127.0.0.1:8000/ws/call/{call_session_id}` and send a JSON object matching
`UserTranscriptEvent` to receive an `AgentResponseEvent`.

## Run tests

The regular suite uses mocked Gemini responses and does not require an API key
or network access:

```bash
python3 -m pytest -c section_b/pytest.ini
```

To opt into the separate live API test, configure `GEMINI_API_KEY` and set
`RUN_GEMINI_INTEGRATION=1` in the test process environment, then run:

```bash
python3 -m pytest -c section_b/pytest.ini -m gemini_integration
```
