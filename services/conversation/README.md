# Section B: Conversation Backend

A small FastAPI service that accepts transcript events from Section A, keeps
per-call conversation state in memory, classifies each transcript with an
alternative Gemini/OpenRouter NLU provider, routes the result deterministically,
and sends response events back over a WebSocket. Routing and handlers are
placeholders only: banking operations, authentication, RAG, and workflow
execution remain out of scope.

## Modules

- `app/main.py` creates the FastAPI application and exposes `GET /health`.
- `app/settings.py` defines central Pydantic Settings, loading environment
  variables and the absolute `services/conversation/.env` path derived from its location.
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
  asynchronous `process_turn(event, state)`. It runs NLU, passes the result and
  state to the deterministic router, then calls the matching local handler.
- `app/router/intent_router.py` is a pure routing layer with the priority:
  human transfer, explicit cancellation, pending confirmation, active workflow,
  confidence threshold, and new intent. It never authorizes or executes actions.
- `app/handlers/intent_handlers.py` contains minimal response/state placeholders.
  The card-blocking placeholder collects only card type/last-four context;
  confirmations are handled in that active workflow. Local cancellation clears
  Section B state only and does not claim to cancel a Section C prepared action.
- `app/response/response_service.py` resolves predefined text from JSON catalogs
  for English, Malayalam, Hindi, and Hinglish, with safe English fallback and
  the actual selected language returned alongside response text.
- `app/response/template_responses.py` defines supported languages and response
  keys; `app/response/translations/` contains the localized catalogs.
- `app/nlu/schemas.py` defines controlled intent, sentiment, and confirmation
  enums plus typed banking entities and the `NLUResult` output schema.
- `app/nlu/prompts.py` contains Gemini instructions for English, Malayalam,
  Hindi, and Hinglish understanding, context use, and safe entity extraction.
- `app/nlu/provider.py` defines the provider-independent async `generate_json()`
  interface; `provider_factory.py` selects Gemini or OpenRouter from settings.
- `app/nlu/gemini_client.py` wraps Google's official async `google-genai` SDK.
- `app/nlu/openrouter_client.py` wraps the official `openai` SDK's
  `AsyncOpenAI` client pointed at OpenRouter, requesting strict JSON Schema
  output and requiring providers to support the requested parameters.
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
- `tests/test_intent_router.py` and `tests/test_intent_handlers.py` cover route
  priority, workflow continuation/switch prompts, confirmation, cancellation,
  non-operative response behavior, and response language selection.
- `tests/test_response_service.py` checks catalog completeness, locale lookup,
  fallbacks, and safe template formatting.
- `tests/test_conversation_routing.py` covers the async NLU-to-router-to-handler
  flow and state updates without additional model calls.
- `tests/test_nlu.py` covers classification schemas, multilingual samples,
  contextual card selection, confirmation signals, missing entities,
  sanitization, invalid output, and controlled Gemini errors using mocks.
- `tests/test_gemini_integration.py` contains a separate opt-in live API test.
- `tests/test_openrouter_client.py` and `tests/test_provider_factory.py` mock
  OpenRouter requests and check provider selection; the separate
  `tests/test_openrouter_integration.py` is opt-in.
- `requirements.txt` lists runtime/test dependencies; `pytest.ini` configures
  test discovery and the integration-test marker.

## Provider configuration and NLU contract

Select the NLU provider with `NLU_PROVIDER=gemini` or
`NLU_PROVIDER=openrouter`. Gemini remains the default. Configure credentials
and model/timeouts for the selected provider:

- Gemini: `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.8-flash`), and
  `GEMINI_TIMEOUT_SECONDS` (default `20`).
- OpenRouter: `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` (default
  `openrouter/free`), and `OPENROUTER_TIMEOUT_SECONDS` (default `20`).

Both API keys use Pydantic `SecretStr`, are never logged, and must be kept out
of source control. OpenRouter uses `https://openrouter.ai/api/v1` through the
official OpenAI `AsyncOpenAI` SDK. Its request includes `NLUResult`'s generated
JSON Schema and provider routing with `require_parameters=true`, so routing
requires support for the requested structured-output parameters.

For local development, copy `services/conversation/.env.example` to `services/conversation/.env` and
replace only the provider key you intend to use. The actual `.env` is ignored
by Git. Settings are centrally loaded by `app/settings.py`; each API key is
held as Pydantic `SecretStr` and is revealed only when passed to its SDK client.
Tests can override settings directly or supply a fake SDK client without
accessing or printing a real key.

### Install and run

The shared contracts package requires Python 3.11 or newer. The repository has
no declared Python floor; Section B uses `enum.StrEnum`, which requires Python
3.11, so the shared package declares `requires-python = ">=3.11"`. Its Pydantic
dependency is compatible with Section B's existing Pydantic 2 dependency.

For standalone Section B work, run these commands from
`services/conversation`:

```sh
python -m pip install -r requirements-standalone.txt
python -m uvicorn app.main:app --reload
python -m pytest
```

From the monorepo root, install the Section B and local contracts dependencies,
then run the service and its tests with the service directory on the import
path:

```sh
python -m pip install -r requirements-conversation.txt
python -m uvicorn app.main:app --app-dir services/conversation --reload
python -m pytest -c services/conversation/pytest.ini services/conversation/tests
```

The two dependency manifests use paths appropriate to their respective
working directories. Section B's `app.*` imports, absolute `.env` resolution,
and existing `pytest.ini` are unchanged.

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

Missing provider keys, timeouts, rate limits, API/network errors, and malformed
or schema-invalid output become controlled NLU errors. The WebSocket sends an
error event and does not record an invented response or interpret an API
failure as confirmation. Unexpected errors still propagate through the
existing cleanup path.

## Conversation state flow and storage

On connect, the API creates a fresh state for the call and sends the initial
greeting without calling Gemini. For each valid transcript it retrieves that
call's state, calls asynchronous NLU processing, routes the result using current
workflow context, invokes a local placeholder handler, and persists the updated
state and sanitized history before sending its localized response. The NLU
language is preferred; Section A's detected language is used only when the NLU
language is missing or unsupported. The response event reports the actual
catalog language selected. Session ownership
prevents duplicate call IDs from overwriting or deleting another connection's
state. Disconnect cleanup remains in `finally`.

State is process-local and in-memory only. It is lost on restart and is not
shared among multiple server worker processes. History retention is limited to
six exchanges; existing storage sanitization may also redact ordinary numbers.

## Install and run

From the repository root:

```bash
python3 -m pip install -r services/conversation/requirements.txt
cp services/conversation/.env.example services/conversation/.env  # then edit services/conversation/.env locally
cd services/conversation
uvicorn app.main:app --reload
```

The health endpoint is at `http://127.0.0.1:8000/health`. Connect to
`ws://127.0.0.1:8000/ws/call/{call_session_id}` and send a JSON object matching
`UserTranscriptEvent` to receive an `AgentResponseEvent`.

## Run tests

The regular suite uses mocked provider responses and does not require API keys
or network access:

```bash
python3 -m pytest -c services/conversation/pytest.ini
```

To opt into the separate live API test, configure `GEMINI_API_KEY` and set
`RUN_GEMINI_INTEGRATION=1` in the test process environment, then run:

```bash
python3 -m pytest -c services/conversation/pytest.ini -m gemini_integration
```

For the separate live OpenRouter test, set `OPENROUTER_API_KEY` and
`RUN_OPENROUTER_INTEGRATION=1`, then run:

```bash
python3 -m pytest -c services/conversation/pytest.ini -m openrouter_integration
```
