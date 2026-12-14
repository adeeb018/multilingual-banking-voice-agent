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
- `packages/contracts/src/contracts/` defines the shared Section A/B event
  envelope, event models, and public wire enums. Section B imports these models
  from `contracts`; its NLU, routing, and workflow schemas remain local.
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
- `tests/test_contract_events.py` pins the shared envelope, enum vocabularies,
  serialization, timestamp/UUID validation, optional error turn ID, and strict
  unknown-field handling.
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
`ErrorEvent` and does not record an invented response or interpret an API
failure as confirmation. Unexpected turn-processing and persistence errors
also return the same safe error envelope; connection cleanup remains in
`finally`.

## Shared Section A/B WebSocket contract

Every event uses a common JSON envelope:

- `event`: required discriminator: `user_transcript`, `agent_response`, or
  `error`.
- `schema_version`: required integer literal `1` for this initial protocol.
- `message_id`: required UUID identifying this individual message.
- `call_session_id`: required nonempty call identifier.
- `turn_id`: required nonempty turn identifier for transcript and response
  messages; nullable/omitted only for connection-level errors.
- `occurred_at`: required timezone-aware ISO-8601 datetime with UTC offset.
  Send UTC, conventionally using the `Z` suffix.

Models reject unrecognized fields. All timestamps are normalized to UTC for
Python consumers. `detected_language` means the language identified for the
incoming transcript; `response_language` means the catalog language actually
selected for speech. Both are nonempty strings, not a closed enum, so new
language identifiers can be introduced without changing this contract.

### A → B: user transcript

`stt_confidence` is required and inclusive from 0 to 1. `barge_in` is required
and indicates whether the caller interrupted speech. `transcript` is the
recognized text; `detected_language` is its language identifier.

```json
{
  "event": "user_transcript",
  "schema_version": 1,
  "message_id": "c0a80123-4567-7890-abcd-ef0123456789",
  "call_session_id": "CS-8841",
  "turn_id": "7",
  "occurred_at": "2026-12-13T10:15:30Z",
  "transcript": "Mera debit card kho gaya hai",
  "stt_confidence": 0.94,
  "detected_language": "hinglish",
  "barge_in": false
}
```

### B → A: agent response

`decision` is the high-level outcome (a client may use it for coarse UI
behavior). `response_type` is the more specific category of this response.
They are separate informational fields; neither authorizes or executes an
operation, and Section A may consume either, both, or neither.

Exact `decision` values: `greeting`, `human_transfer`, `cancelled`, `clarify`,
`confirmation_received`, `workflow_unavailable`, `kb_query`,
`personal_banking_query`, `other_banking_action`.

Exact `response_type` values: `greeting`, `human_transfer`, `cancelled`,
`clarification`, `workflow_switch_confirmation`, `confirmation_received`,
`confirmation_clarification`, `missing_information`, `workflow_unavailable`,
`kb_query`, `personal_banking_query`, `other_banking_action`.

```json
{
  "event": "agent_response",
  "schema_version": 1,
  "message_id": "d0a80123-4567-7890-abcd-ef0123456789",
  "call_session_id": "CS-8841",
  "turn_id": "7",
  "occurred_at": "2026-12-13T10:15:31Z",
  "spoken_response": "Do debit card hain. Kaunsa block karun?",
  "response_language": "hinglish",
  "decision": "clarify",
  "response_type": "missing_information"
}
```

### Error event

All WebSocket error branches use the same schema; internal Pydantic details and
provider exception names are not sent to Section A. `turn_id` is `null` when an
error cannot be associated with a turn. `retryable` is advisory.

Exact public `code` values: `invalid_message`, `session_conflict`,
`service_unavailable`, `internal_error`.

```json
{
  "event": "error",
  "schema_version": 1,
  "message_id": "e0a80123-4567-7890-abcd-ef0123456789",
  "call_session_id": "CS-8841",
  "turn_id": null,
  "occurred_at": "2026-12-13T10:15:32Z",
  "code": "invalid_message",
  "detail": "The message is not a valid user transcript event.",
  "retryable": false
}
```

`invalid_message` covers malformed JSON, invalid event payloads, and call-ID
mismatches. `session_conflict` means the call ID is already active.
`service_unavailable` covers failures in Section B's NLU dependency.
`internal_error` covers conversation-state, processing, or persistence failures.

## Conversation state flow and storage

On connect, the API creates a fresh state for the call and sends the initial
greeting without calling Gemini. For each valid transcript it retrieves that
call's state, calls asynchronous NLU processing, routes the result using current
workflow context, invokes a local placeholder handler, and persists the updated
state and sanitized history before sending its localized response. The NLU
language is preferred; Section A's detected language is used when the NLU
language is unsupported by the response catalog. The response event reports
the actual catalog language selected. Session ownership
prevents duplicate call IDs from overwriting or deleting another connection's
state. Disconnect cleanup remains in `finally`.

State is process-local and in-memory only. It is lost on restart and is not
shared among multiple server worker processes. History retention is limited to
six exchanges; existing storage sanitization may also redact ordinary numbers.

## Install and run

From the monorepo root, install the service plus editable shared contract:

```bash
python3 -m pip install -r requirements-conversation.txt
cp services/conversation/.env.example services/conversation/.env  # then edit services/conversation/.env locally
python3 -m uvicorn app.main:app --app-dir services/conversation --reload
```

The health endpoint is at `http://127.0.0.1:8000/health`. Connect to
`ws://127.0.0.1:8000/ws/call/{call_session_id}` and send a JSON object matching
the shared `UserTranscriptEvent` envelope to receive an `AgentResponseEvent` or
the standardized `ErrorEvent`.

## Knowledge-base document ingestion

The KB ingestion module extracts the four required files from
`docs/knowledge_base/` using `python-docx` and `pdfplumber`. It only extracts and
validates content; it does not chunk documents, create embeddings, or answer
queries. Run it from the monorepo root after installing
`requirements-conversation.txt`:

```bash
python3 -m services.conversation.app.kb
```

The command fails before writing output if any required source document is
missing or malformed. By default it writes `knowledge_base.json` and
`knowledge_base.jsonl` under
`services/conversation/data/kb_processed/`. Override paths with `KB_SOURCE_DIR`
and `KB_OUTPUT_DIR`, or use `--source-dir` and `--output-dir`; relative paths
are resolved from the repository root. DOCX headings that have no semantic
Word heading styles are recognized as standalone bold labels. Product roots
use source-confirmed title lists for the three source documents; unknown
product-like AU headings are flagged and stop inheriting the prior product ID.
Section IDs and parent references retain the order relationship between
paragraphs, tables, and their nearest heading. Empty paragraphs remain in the
source output with `retrieval_eligible=false`. DOCX and PDF table blocks expose
the same `StructuredTable` raw-row and provenance fields; uncertain PDF headers
are still not certified. PDF page text remains present and carries table IDs
plus possible-overlap metadata. PDF extraction uses a line-based table strategy checked against
the source pages; text-based settings were rejected because they combined
separate sections. PDF outputs retain every raw row, candidate multi-row header
bands, bounded cell geometry, and merged-cell spans. Structural checks report
incomplete headers, bounded empty cells, ragged rows, unusual column counts,
suspicious percentages, and possible leading-column shifts. The generated
`knowledge_base_table_audit.json` and `knowledge_base_table_audit.md` identify
each table by page and source. Tables remain `extracted_unverified` until a
reviewer certifies cell-to-source alignment; parser success alone never means
financial data is validated.

### Manual PDF table validation

After ingestion, use the separate review CLI from the repository root:

```bash
python3 services/conversation/review_pdf_tables.py list
python3 services/conversation/review_pdf_tables.py review p01-t02 --open-source
```

`list` shows every extracted PDF table and exports the current review-status
reports. `review TABLE_ID` prints the source PDF path and page, displays the raw
extracted rows, and creates or resumes an editable JSON draft under
`services/conversation/data/kb_processed/table_review_drafts/`. Compare it with
the PDF in the viewer, then edit `confirmed_columns`, `rows`, the explicit
`validation_checklist`, `reviewer_notes`, and `outstanding_issues` in that draft.
Each value is represented alongside its unit/format, category, tenure, callable
classification, qualifiers, conditions, and effective date as applicable.
Keep uncertain mappings in `pending`; a rejected review must include its reason.

Save a draft and regenerate all reports with:

```bash
python3 services/conversation/review_pdf_tables.py save p01-t02 --status pending
python3 services/conversation/review_pdf_tables.py save p01-t02 --status validated
python3 services/conversation/review_pdf_tables.py save p01-t02 --status rejected --rejection-reason "Explain the source mismatch"
```

Validation is refused until every source-review checklist item is confirmed,
column and row mappings are present and in range, value counts match columns,
and no outstanding issues remain. The workflow never changes
`knowledge_base.json` or `knowledge_base.jsonl`. It keeps resumable review state
in `manual_table_reviews.json`, drafts in `table_review_drafts/`, and writes
`validated_tables.json`, `review_status.json`, and
`manual_table_validation_report.md` beside the original extraction. Use the
same output directory to resume work; `--output-dir` and `--source-dir` can
override the defaults.

The actual-source integration test is opt-in and runs only when explicitly
enabled:

```bash
RUN_KB_INTEGRATION=1 python3 -m pytest -c services/conversation/pytest.ini -m kb_integration
```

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
