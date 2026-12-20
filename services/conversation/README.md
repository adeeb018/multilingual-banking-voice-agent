# Section B: Conversation Service (`services/conversation/`)

FastAPI conversation and dialogue orchestration backend for the multilingual inbound banking voice agent (`en`, `hi`, `hinglish`, `ml`). Section B receives transcripts and verification outcomes over a per-call WebSocket from Section A, manages sanitized in-memory dialogue state, classifies intent via Gemini or OpenRouter, coordinates banking requests and confirmations with Section C (`services/control/`), generates grounded knowledge-base and deterministic financial/rate responses, and returns localized speech responses.

> **Authority & Boundaries**
>
> - **Section C is the sole authority** for caller authentication status (`auth_level`, `identified`, lockout), banking policy, confirmation tokens, and execution against `services/bank/`. Section B never authorizes or executes banking operations, never promotes authentication status on its own, and never claims an action succeeded without an authoritative Section C `SUCCESS` response (plus a non-empty `reference_id` for card mutations).
> - **Keypad T-PIN / DTMF digits never enter Section B.** Section A captures keypad input and submits `DtmfEvent` directly to Section C `POST /dtmf`. Section B only receives non-secret `VerificationResultEvent` metadata and triggers a single replay of the staged `/control` request when verified.

---

## A. Overview

The Conversation Service (Section B) owns dialogue orchestration between the voice pipeline (Section A) and the banking control layer (Section C). Its responsibilities are:

- **Conversation & dialogue management:** Per-call WebSocket session lifecycle (`WS /ws/call/{call_session_id}`), STT confidence gating, workflow continuation, workflow switching, and localized clarification prompts.
- **Multilingual NLU & intent routing:** Strict structured JSON extraction across English, Hindi, Hinglish, and Malayalam (`app/nlu/`) followed by pure deterministic routing (`app/router/intent_router.py`).
- **Conversation state management:** Bounded, privacy-validated in-memory dialogue state, per-session concurrency locking, `(event_type, message_id)` deduplication, and pre-turn state rollback.
- **Knowledge-base question answering & rate lookup:** Anonymous (`L0`) passage retrieval (`search_knowledge`) with grounded LLM answering and deterministic fallback, plus deterministic rate formatting (`get_rate`).
- **Coordination with Section C:** Submitting read queries, card-block requests, and card-channel control requests via `ControlClient` (`POST /control`), and forwarding spoken customer mobile numbers (`POST /sessions/{id}/identify`).
- **Authentication challenge & verification-result handling:** Preserving pending requests across `REQUIRES / AUTH_LEVEL` keypad challenges (`verification_required`), validating correlated `VerificationResultEvent` payloads, and replaying the saved request once to Section C.
- **Confirmation & cancellation execution:** Staging Section C `PendingAction` read-backs (`REQUIRES / CONFIRMATION`), executing confirmed actions via `POST /control`, and cancelling declined actions via `POST /actions/{action_id}/cancel`.
- **Human handoff & localized responses:** Escalating to Section C queues (`transfer_to_agent`) and rendering `85` localized response templates across 4 languages.

---

## B. Architecture

```mermaid
flowchart LR
    A["Section A: Voice UI / STT / TTS"] -- "WS UserTranscriptEvent & VerificationResultEvent" --> B["Section B: Conversation Service"]
    B -- "WS AgentResponseEvent & ErrorEvent" --> A
    A -- "Direct REST: POST /sessions, DELETE /sessions/{id}, POST /dtmf (T-PIN)" --> C["Section C: Control Layer"]
    B -- "REST via ControlClient: GET /sessions/{id}, POST /identify, POST /control, POST /cancel" --> C
    B -- "Sanitized Prompts & Schema NLU" --> LLM["NLU Provider (Gemini / OpenRouter)"]
    B -- "KB Query -> Passages -> Grounded Answer" --> LLM
    C -- "Authorized Operations & Bank Policy" --> Bank["Simulated Bank Service"]
    C -- "Vector Search (pgvector / KB Index)" --> KB["Section B Ingested KB Index"]
```

### Component Interactions

| Layer | Repository Location | Responsibilities |
| --- | --- | --- |
| **Section A (Voice / Telephony)** | `services/voice/` | Audio capture, STT/TTS, WebSocket client to Section B, direct Section C session lifecycle and keypad `POST /dtmf` submission. *(See [Section J](#j-current-limitations-and-integration-status) for remaining frontend integration work.)* |
| **Section B (Conversation Service)** | `services/conversation/` | WebSocket event handling, sensitive-data redaction, multilingual NLU, routing, state management, L0 KB/rate orchestration, L1/L2 Section C coordination, confirmation/cancellation orchestration, localized formatting. |
| **Section C (Control Layer)** | `services/control/` | Authoritative session auth (`L0`–`L3`), customer mobile identification, DTMF T-PIN verification (3-attempt lockout, 5-minute verification freshness), operation allowlist, `card_ref` masking, single-use 60s confirmation staging, audit logging, KB/rate lookup, bank client. |
| **NLU & Grounded Responder** | `app/nlu/`, `app/response/kb_responder.py` | Shared Gemini (`google-genai`) or OpenRouter (`openai`) structured-output client using sanitized inputs only. |
| **Knowledge Base Pipeline** | `app/kb/` | Offline/batch ingestion, DOCX/PDF normalization, chunking, and pgvector indexing queried by Section C (`KB_DATABASE_URL`). |
| **Shared Contracts** | `packages/contracts/` | Strict (`extra="forbid"`) wire envelopes, enums (`EventType`, `Decision`, `ResponseType`, `AuthLevel`, `Operation`), `ControlRequest`/`ControlResponse`, `DtmfEvent`, `VerificationResultEvent`. |

---

## C. Main Conversation Flows

In every flow, **Section B** manages language, intent, entities, and dialogue state while **Section C** enforces authentication, policy, confirmation tokens, and bank execution.

### 1. General banking question at anonymous L0
- **Customer:** *"What is the minimum balance for a digital savings account?"* or *"What is the FD rate for 1 year for a senior citizen?"*
- **Section B:** Classifies `KB_QUERY` (`KB` or `get_rate` product). For general questions, sanitizes the query (max 500 chars) and sends `Operation.SEARCH_KNOWLEDGE` to `POST /control`. Runs `KBResponseGenerator` over the returned passages with strict numeric/source verification and localized deterministic fallback. For rate questions, collects missing FD tenure or `loan_type` if absent, sends `Operation.GET_RATE` to `POST /control`, and formats numbers deterministically with `BankingResponseFormatter.format_rate()` (no LLM rate calculation).
- **Section C:** Executes L0 `search_knowledge` (pgvector KB) or `get_rate` (published rate rows) without customer identification or T-PIN.

### 2. Personal banking request requiring identification
- **Customer:** *"What is my account balance?"* (session unidentified).
- **Section B:** Calls `GET /sessions/{id}`. Seeing `identified=False`, enters `awaiting_mobile_number`, saves intent/entities, and asks for the registered mobile number. When spoken, extracts a 10-digit Indian mobile deterministically outside the LLM (`extract_mobile_number`), calls `POST /sessions/{id}/identify`, immediately re-verifies via `GET /sessions/{id}`, syncs only `masked_mobile` and `auth_status`, and prompts the caller to proceed with their request. *(Raw mobile digits are stripped from history and state.)*
- **Section C:** Matches the mobile number against customer records, transitions the session to `L1` (`L1_IDENTIFIED`), and returns `SessionStatus`.

### 3. L2 authentication challenge and T-PIN verification
- **Customer:** *"Check my recent transactions."* (session is `L1_IDENTIFIED`, not `L2_VERIFIED`).
- **Section B:** Maps `PERSONAL_BANKING_QUERY` (`TRANSACTIONS`, capped at `5`) to `Operation.GET_TRANSACTIONS` and submits `POST /control`. Receiving `ControlStatus.REQUIRES` with `requires=Requirement.AUTH_LEVEL`, Section B saves `PendingControlRequest` (including `operation`, `arguments`, `origin_intent`, `origin_turn_id`, `workflow_step`, and cleaned `entities`), transitions to `awaiting_verification`, and emits `AgentResponseEvent(response_type=ResponseType.VERIFICATION_REQUIRED, decision=Decision.CLARIFY)` instructing the caller to enter their T-PIN on the keypad. During `awaiting_verification`, spoken PINs/digits are blocked before NLU with `SECURITY_WARNING`.
- **Section C:** Denies `GET_TRANSACTIONS` at L1 (`REQUIRES / AUTH_LEVEL`), then receives `DtmfEvent` directly from Section A on `POST /dtmf`, verifies T-PIN against the bank service (enforcing 3-strike lockout), and upgrades the Section C session to `L2_VERIFIED`.

### 4. `VerificationResultEvent` and retry of the original request
- **Inbound event (A → B):** Non-secret `VerificationResultEvent` carrying `verified`, `auth_level`, `attempts_left`, `verification_locked`, `reason`, and matching `turn_id`.
- **Section B:** Validates call session ownership, active `awaiting_verification` step, non-null `pending_control_request`, `origin_turn_id` match, and payload consistency without calling NLU or recording a conversation exchange.
  - If `verified=False` (wrong PIN / incomplete): updates `attempts_left` and re-prompts `VERIFICATION_REQUIRED` (or clears L2 request on `verification_locked`, or clears dangling workflow on `bank_unavailable`).
  - If `verified=True`: moves to `awaiting_control_retry`, persists `control_retry_in_progress=True` before awaiting HTTP, and calls `POST /control` **once** with the exact saved `operation` and `arguments` (`retry_pending_control_request`). If `control_retry_in_progress` was already persisted, rollback is disabled and transport timeouts move to `control_retry_uncertain` so duplicate events cannot re-execute.
- **Section C:** Independently verifies that the session now satisfies `L2_VERIFIED` and executes the retried `Operation`, returning `SUCCESS`, `REQUIRES / CONFIRMATION`, `REFUSED`, `FAILED`, or `UNKNOWN`.

### 5. Lost/stolen card blocking through the L1 exception
- **Customer:** *"My debit card was stolen, block it."*
- **Section B:** When `card_reason` is `LOST` or `STOLEN` and `card_type` is known (`DEBIT`/`CREDIT`; `PREPAID` refused), submits `Operation.REQUEST_CARD_BLOCK` with `{"card_type", "reason", optional "last4"}` without requiring `GET_CARDS`. Even if `verification_locked=True` on T-PIN attempts, Section B does **not** reject `BLOCK_CARD` (unlike `PERSONAL_BANKING_QUERY` and `CARD_CONTROL`), and `handle_verification_result` preserves a pending L1 lost/stolen card block on lockout (`VERIFICATION_LOCKED_LOST_CARD_PRESERVED`).
- **Section C:** Applies the L1 lost/stolen exception, resolves the card policy, and stages confirmation (`REQUIRES / CONFIRMATION`).

### 6. Normal card blocking
- **Customer:** *"Block my credit card ending 4821."* (no lost/stolen reason).
- **Section B:** Collects `card_type` and `card_last4` (`extract_card_suffix()` only accepts explicit suffix phrasing; bare 4-digit utterances hit `SECURITY_WARNING`). Calls `Operation.GET_CARDS` first to obtain Section C's opaque `card_ref`. If `GET_CARDS` returns `REQUIRES / AUTH_LEVEL`, stores `workflow_step="awaiting_auth_for_card_action"` and triggers keypad T-PIN verification; on `VerificationResultEvent(verified=True)`, re-fetches `GET_CARDS`, matches `card_ref`, and submits `Operation.REQUEST_CARD_BLOCK`.
- **Section C:** Requires `L2_VERIFIED` for `GET_CARDS` and non-lost/stolen `REQUEST_CARD_BLOCK`, validates `card_ref`, and stages a confirmation action.

### 7. Card-channel control
- **Customer:** *"Disable ATM transactions on my debit card ending in 4821."*
- **Section B:** Collects `card_channel` (`ECOM`, `POS`, or `ATM`), boolean `channel_enabled`, and `card_last4`, resolves opaque `card_ref` via `GET_CARDS` (handling `REQUIRES / AUTH_LEVEL` and retry if unverified), and submits `Operation.REQUEST_CARD_CONTROL`.
- **Section C:** Enforces `L2_VERIFIED` (and refuses if `verification_locked`), validates card channel rules, and stages confirmation (`REQUIRES / CONFIRMATION`).

### 8. Confirmation-required action
- **Trigger:** Section C returns `ControlStatus.REQUIRES` with `requires=Requirement.CONFIRMATION`, `action_id`, single-use `confirmation_token`, and masked `data.read_back`.
- **Section B:** Validates the payload into a typed `PendingAction`, sets `current_step = "awaiting_confirmation"`, clears `PendingControlRequest`, and speaks the localized read-back (`BankingResponseFormatter.format_confirmation_read_back`). `confirmation_token` is marked `repr=False` and never passed to NLU or stored in conversation history.
- **Section C:** Holds the staged action in memory (60-second TTL) bound to the call session and turn.

### 9. Customer confirms or cancels an action
- **Customer:** *"Yes, confirm it"* or *"No, cancel"*.
- **Section B:** Intercepts utterances during active `awaiting_confirmation` before NLU via `classify_confirmation_utterance()` (`YES` / `NO` / `UNCLEAR`). Sets `action_confirmation_in_progress = True` before any HTTP await with rollback disabled once sent:
  - On `YES`: submits `POST /control` with the exact saved `action_id`, `confirmation_token`, `operation`, and `arguments`. Announces success only when `ControlStatus.SUCCESS` includes a non-empty `reference_id`; missing `reference_id`, `UNKNOWN`, or HTTP timeouts transition to `confirmation_outcome_uncertain` (`ACTION_UNKNOWN_OUTCOME`) and block further `"Yes"` retries. Expired `REQUIRES / AUTH_LEVEL` re-enters keypad verification; expired confirmation read-backs re-stage cleanly.
  - On `NO`: calls `POST /actions/{action_id}/cancel` (`ControlClient.cancel_action()`) and clears `PendingAction` only on `SUCCESS` or `REFUSED` (`action_closed`/`unknown_action`). Timeouts or `UNKNOWN` move to `confirmation_outcome_uncertain` (`ACTION_CANCELLATION_UNCERTAIN`) without falsely claiming cancellation.
- **Section C:** Validates the single-use `confirmation_token` and 60s expiry, executes the mutation on `services/bank/`, returns a bank `reference_id`, or marks the action cancelled.

### 10. Human handoff
- **Customer:** *"Transfer me to a human agent."*
- **Section B:** Routes `HUMAN_TRANSFER` with highest router priority to `_handle_human_handoff()`, submitting `Operation.TRANSFER_TO_AGENT` with strictly non-sensitive metadata (`reason`, active/pending `intent`, `language` — never transcripts, mobile numbers, or credentials). Deduplicates repeated requests sharing the same `handoff_context_key` (`reason:intent`), restores prior pending workflow if triggered during a switch prompt, and reports Section C's returned queue and `handoff_id` (falling back to `ACTION_UNKNOWN_OUTCOME` on `UNKNOWN`). *(While Section C `awaiting_confirmation` is active, Section B first prompts the customer to confirm `"yes"` or cancel `"no"` before starting a new workflow.)*
- **Section C:** Assigns one of `fraud_and_disputes`, `card_and_account_operations`, `general_relationship`, or `specialist` and records the handoff.

---

## D. Authentication & Security Boundaries

1. **Authoritative authentication:** Section C owns `SessionStatus` (`L0`, `L1`, `L2`, `L3`). Section B synchronizes local auth mirror fields strictly through `apply_session_status()` (`GET /sessions/{id}` / `POST /sessions/{id}/identify`) and never promotes `state.auth_status` from NLU output, transcripts, or `VerificationResultEvent`.
2. **Direct Section A → Section C DTMF isolation:** T-PIN digits go directly from Section A to Section C `POST /dtmf`. Section B has no `/dtmf` route and rejects `event: "dtmf"` on WebSocket with `ErrorCode.INVALID_MESSAGE`.
3. **Secret-free `VerificationResultEvent`:** Carries only `verified`, `auth_level`, `attempts_left`, `verification_locked`, optional `reason`, and `turn_id`. `extra="forbid"` rejects `digits`, `pin`, `otp`, `cvv`, or `auth_id`.
4. **Sanitization before LLM and history (`app/sanitization.py` & `app/state/manager.py`):**
   - Redacts API tokens (`AIza...`, `sk-...`, `gh..._`, JWTs), labeled secrets, multilingual passwords, labeled PIN/T-PIN/MPIN/OTP/CVV/card/account numbers, 9+ digit spans, mobile numbers (`redact_mobile_numbers`), and residual unlabeled 3+ digit spans.
   - `NLUService.analyze()` short-circuits bare 4-digit inputs to `Intent.UNKNOWN` (`confidence=0.0`) without calling Gemini/OpenRouter, and `record_exchange()` bounds retained history to `MAX_CONVERSATION_EXCHANGES = 6` sanitized entries.
5. **Typed state privacy (`PendingControlRequest` & `PendingAction`):** Recursive validators (`_validate_non_sensitive_value`) block sensitive keys, mobile numbers, 9+ digit numbers, bare PIN/OTP/CVV digits (except `last4`), and unclassified `>= 100` integers inside `arguments`, `entities`, and `read_back`. `confirmation_token` is excluded from `repr` and never passed in `NLUWorkflowContext` or `conversation_history`.
6. **Card-mutation fail-closed guard:** Missing `reference_id` on `REQUEST_CARD_BLOCK` / `REQUEST_CARD_CONTROL` `SUCCESS` responses never produces success wording and transitions to uncertain state.

---

## E. State Management

- **`ConversationState` (`app/state/conversation_state.py`):** Holds per-call language, sanitized `conversation_history` (`<= 6` turns), `current_intent`, `current_step`, `entities`, Section C auth mirror (`auth_status`, `identified`, `masked_mobile`, `verification_locked`, `attempts_left`), retry/confirmation guards (`verification_ready_for_retry`, `control_retry_in_progress`, `control_retry_uncertain`, `action_confirmation_in_progress`, `action_confirmation_uncertain`), typed `PendingControlRequest`, typed `PendingAction`, `PendingWorkflowSwitch`, and handoff deduplication fields.
- **`PendingControlRequest`:** Frozen model storing `operation`, `arguments`, `origin_intent`, `required_auth_level`, `origin_turn_id`, `workflow_step`, and non-sensitive `entities` across `awaiting_mobile_number`, `awaiting_verification`, and `awaiting_control_retry`.
- **`PendingAction`:** Frozen model storing Section C's `action_id`, `confirmation_token`, `operation`, `arguments`, masked `read_back`, and optional `transfer_to` across `awaiting_confirmation` and `confirmation_outcome_uncertain`.
- **Workflow states (`current_step`):** Includes `awaiting_transcript`, `awaiting_intent_routing`, `awaiting_mobile_number`, `awaiting_verification`, `awaiting_control_retry`, `control_retry_uncertain`, `selecting_card`, `collecting_control_details`, `collecting_rate_parameters`, `awaiting_confirmation`, `confirmation_outcome_uncertain`, `awaiting_workflow_switch_confirmation`, `cancelled`, and `completed`.
- **Per-session locking & ownership (`StateManager`):** Assigns an exclusive `owner_token` per WebSocket connection (`ErrorCode.SESSION_CONFLICT` on concurrent connection to the same `call_session_id`) and serializes turns with a per-session `asyncio.Lock`.
- **Event deduplication:** Maintains a bounded per-session LRU `OrderedDict` (`MAX_DEDUP_MESSAGES = 64`) keyed by `(event_type, message_id)` so duplicate `UserTranscriptEvent` and `VerificationResultEvent` deliveries replay the cached `AgentResponseEvent` without re-invoking NLU or `/control`, while keeping distinct event types with colliding UUIDs isolated.
- **In-memory persistence limitation:** All `ConversationState` records, locks, and dedup caches live strictly in single-process Python memory (`uvicorn --workers 1`) and are deleted in the WebSocket `finally` block on disconnect. There is no durable Redis/Postgres session storage for Section B state across worker restarts or reconnects.

---

## F. API & WebSocket Integration

### Section B Endpoints (`app/main.py`, `app/api/websocket.py`)

| Method / Route | Purpose | Notes |
| --- | --- | --- |
| `GET /health` | Liveness probe | Returns `{"status": "ok"}`. |
| `WS /ws/call/{call_session_id}` | Per-call bidirectional event stream | Syncs `GET /sessions/{id}` on connect (best-effort if `CONTROL_API_URL` configured) and emits an initial English greeting `AgentResponseEvent`. |

### WebSocket Events (`packages/contracts/src/contracts/events.py`)

All wire events enforce `extra="forbid"` and share `event`, `schema_version` (`1`), `message_id` (UUID), `call_session_id`, `turn_id`, and UTC `occurred_at`.

- **`UserTranscriptEvent` (A → B):** Carries `transcript`, `stt_confidence` (`0.0–1.0`), `detected_language`, and `barge_in`.
- **`VerificationResultEvent` (A → B):** Carries `turn_id` (correlated with the originating turn's `PendingControlRequest.origin_turn_id`), `verified` (`bool`), `auth_level` (`"L0"` | `"L1"` | `"L2"` | `"L3"`), `attempts_left` (`>= 0`), `verification_locked` (`bool`), and optional `reason`. Does **not** carry PIN digits or `auth_id`.
- **`AgentResponseEvent` (B → A):** Carries `turn_id`, `spoken_response`, `response_language`, `decision` (`contracts.Decision`), and `response_type` (`contracts.ResponseType`). When Section C returns `REQUIRES / AUTH_LEVEL`, Section B emits `decision: "clarify"` and `response_type: "verification_required"` with the originating `turn_id`.
- **`ErrorEvent` (B → A):** Normalized public errors (`invalid_message`, `session_conflict`, `service_unavailable`, `internal_error`) without internal tracebacks or raw validation values.

### Section C Endpoints Called via `ControlClient` (`app/control_client.py`)

| Section C Route | `ControlClient` Method | Payload / Behavior |
| --- | --- | --- |
| `GET /sessions/{call_session_id}` | `get_session_status()` | Returns `SessionStatus` (`auth_level`, `identified`, `masked_mobile`, `verification_locked`, `attempts_left`). |
| `POST /sessions/{call_session_id}/identify` | `identify_customer()` | Sends `{"mobile_no": "<10-digit Indian mobile>"}`; rejects credential keywords client-side. |
| `POST /control` | `submit_control()` | Sends `ControlRequest` (`call_session_id`, `turn_id`, `operation`, `arguments`, optional `action_id`, `confirmation_token`); returns `ControlResponse`. |
| `POST /actions/{action_id}/cancel` | `cancel_action()` | Sends `{"call_session_id", "turn_id"}` when the caller rejects a staged `PendingAction`. |
| `POST /audit` | `write_audit()` | Client method implemented & unit-tested (enforces `AuditLayer.CONVERSATION` and redaction); not yet called from conversation turn handlers. |

Supported `contracts.Operation` allowlist values invoked by Section B: `search_knowledge`, `get_rate`, `get_accounts_summary`, `get_cards`, `get_fds`, `get_loans`, `get_transactions`, `request_card_block`, `request_card_control`, `transfer_to_agent`.

---

## G. Knowledge Base & Multilingual Support

- **KB retrieval & grounded answering (`app/kb/`, `app/handlers/step3c_handlers.py`, `app/response/kb_responder.py`):**
  1. `app/kb/` parses, normalizes, chunks, and indexes bank DOCX/PDF documents into Postgres (`KB_DATABASE_URL`) queried by Section C.
  2. At runtime, `_sanitize_kb_query()` strips mobile numbers/credentials and submits `Operation.SEARCH_KNOWLEDGE` (`limit=3`).
  3. `KBResponseGenerator` cleans retrieved passages (`sanitize_kb_passage_text`, dropping credential-bearing or prompt-injection sentences and zero-width obfuscation), runs pre-LLM conflict checks (`detect_conflicting_passages`), generates a 1–3 sentence grounded reply via the configured NLU provider, verifies every cited `source_id` and numeric claim strictly against **cited passages only**, and falls back deterministically to sanitized `BankingResponseFormatter.format_knowledge_search()`, `KB_EMPTY`, or `KB_UNAVAILABLE` on any LLM failure or ungrounded claim.
- **Deterministic rates (`BankingResponseFormatter.format_rate`):** Formats FD, NRE/NRO FD, savings slab, and loan rate responses using `Decimal` Indian currency grouping (`₹1,25,000.50`), effective dates, and optional senior/non-callable rates without involving an LLM.
- **Multilingual support (`app/response/translations/`):** All `85` keys in `ResponseKey` (`app/response/template_responses.py`) are translated with verified placeholder parity across **`en` (English)**, **`hi` (Hindi)**, **`hinglish` (Hinglish)**, and **`ml` (Malayalam)**, with English and `EMERGENCY_RESPONSE` fallbacks.

---

## H. Running the Service

Requires Python `>= 3.11` (required by `enum.StrEnum` and `packages/contracts`).

### Configuration (`app/settings.py`, `.env.example`)

Copy `services/conversation/.env.example` to `services/conversation/.env` and set your own keys (never commit `.env`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `NLU_PROVIDER` | `"gemini"` | Active LLM backend (`"gemini"` or `"openrouter"`) shared by NLU and `KBResponseGenerator` |
| `GEMINI_API_KEY` | `None` (`SecretStr`) | Google Gemini API key |
| `GEMINI_MODEL` | `"gemini-3.8-flash"` | Gemini model identifier |
| `GEMINI_TIMEOUT_SECONDS` | `20.0` | Gemini request timeout in seconds (`> 0`) |
| `OPENROUTER_API_KEY` | `None` (`SecretStr`) | OpenRouter API key |
| `OPENROUTER_MODEL` | `"openrouter/free"` | OpenRouter model identifier |
| `OPENROUTER_TIMEOUT_SECONDS` | `20.0` | OpenRouter request timeout in seconds (`> 0`) |
| `CONTROL_API_URL` | `None` | Section C base URL (e.g. `http://127.0.0.1:8001`); when unset, Section B runs standalone without Control API calls |
| `CONTROL_TIMEOUT_SECONDS` | `10.0` | HTTP timeout for Section C requests in seconds (`> 0`) |

### Installation & Local Startup

From `services/conversation/`:
```sh
python3 -m pip install -r requirements-standalone.txt
cp .env.example .env
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Or from the repository root:
```sh
python3 -m pip install -r requirements-conversation.txt
cp services/conversation/.env.example services/conversation/.env
python3 -m uvicorn app.main:app --app-dir services/conversation --host 127.0.0.1 --port 8000 --workers 1
```

To run Section B alongside Section C locally (`services/control/` in demo-bank mode):
```sh
# Terminal 1 (from services/control/)
BANK_DEMO_TPIN=4821 AUDIT_DATABASE_URL=memory python3 -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8001

# Terminal 2 (from services/conversation/)
CONTROL_API_URL=http://127.0.0.1:8001 python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
*(For Postgres-backed Bank/Audit/KB instead of in-memory demo mode, configure `BANK_DATABASE_URL` / `BANK_CONTROL_TOKEN` per `services/bank/README.md` and `services/control/README.md`. Docker Compose builds the knowledge-base index on first start; to rebuild it by hand, run `python -m app.kb.indexing --database-url ...`.)*

### Test Commands

```sh
# Stage 1–6 verification, retry, card operations, and confirmation suite
cd services/conversation && ../../.venv/bin/pytest \
  tests/test_stage1_verification_auth.py \
  tests/test_stage2_websocket_verification.py \
  tests/test_stage3_control_retry.py \
  tests/test_stage4_cross_service_integration.py \
  tests/test_stage5_card_operations.py \
  tests/test_stage6_confirmation_execution.py -q

# Shared event contract tests
cd services/conversation && ../../.venv/bin/pytest tests/test_contract_events.py -q

# Full Section B suite (offline unit, KB, formatter, state, NLU & Stage 1–6 tests)
cd services/conversation && ../../.venv/bin/pytest -rsx -q

# Section C regression suite
cd services/control && ../../.venv/bin/pytest -rsx -q

# Manual standalone WebSocket smoke test (against running ws://127.0.0.1:8000)
cd services/conversation && python3 tests/manual_websocket_test.py
```

Opt-in live LLM and database tests (skipped by default):
```sh
RUN_GEMINI_INTEGRATION=1 GEMINI_API_KEY=... python3 -m pytest -c services/conversation/pytest.ini -m gemini_integration
RUN_OPENROUTER_INTEGRATION=1 OPENROUTER_API_KEY=... python3 -m pytest -c services/conversation/pytest.ini -m openrouter_integration
KB_TEST_DATABASE_URL=postgresql://... python3 -m pytest -c services/conversation/pytest.ini services/conversation/app/kb/tests/test_indexing.py
cd services/conversation && RUN_NLU_EVALUATION=1 python3 -m app.nlu.evaluation --live --output evaluation/latest_report.json
```

---

## I. Testing

Latest verified test results on the working branch:

| Suite | Command | Result | Details |
| --- | --- | --- | --- |
| **Stage 1–6 focused suite** | `pytest tests/test_stage1..6 -q` | **79 passed** | Covers L2 auth challenge, `VerificationResultEvent` validation, single `/control` retry, real B+C integration, card block/control wiring, and confirmation/cancellation execution. |
| **Shared contract events** | `pytest tests/test_contract_events.py -q` | **97 passed** | Covers strict envelopes, enums, secret-field rejection (`digits`, `auth_id`), and `VerificationResultEvent` schema rules. |
| **Full Section B** | `cd services/conversation && ../../.venv/bin/pytest -rsx -q` | **588 passed, 4 skipped** | Skips require `RUN_GEMINI_INTEGRATION=1`, `RUN_OPENROUTER_INTEGRATION=1`, `RUN_NLU_EVALUATION=1`, or `KB_TEST_DATABASE_URL`. |
| **Section C regression** | `cd services/control && ../../.venv/bin/pytest -rsx -q` | **171 passed, 2 skipped** | Skips require `AUDIT_TEST_DATABASE_URL` and `KB_TEST_DATABASE_URL`. |

**Important testing scope disclaimer:** Stage 4–6 integration tests run real Section B and Section C FastAPI/ASGI applications in-process, using Section C's in-memory `demo_bank` (plus a test toggle for bank outage scenarios), `MemoryAuditSink`, an in-memory `_TestKnowledgeBase`, and deterministic `nlu_service` test stubs. They do **not** exercise live browser audio/STT, PostgreSQL persistence, live Gemini/OpenRouter calls, or an external Section A process.

*(Historical NLU benchmark in `evaluation/latest_report.json`: 101/101 utterances via OpenRouter `openai/gpt-4o-mini` — 92.08% strict intent accuracy, 97.03% acceptable intent accuracy, 100% language accuracy, 97.03% entity exact match, 100% valid structured output, 0 sensitive leaks, 0 architecture violations. See `evaluation/README.md`.)*

---

## J. Current Limitations & Integration Status

### Section A Frontend Integration Gaps (`services/voice/`)

End-to-end browser-to-bank voice + T-PIN verification is **not complete** on this branch because Section A requires the following updates:

1. **Transcript envelope mismatch:** `services/voice/src/useVoiceDesk.js` omits required `schema_version`, `message_id`, and `occurred_at` fields on outbound `UserTranscriptEvent` payloads, causing Section B WebSocket validation to reject them with `invalid_message`.
2. **Session lifecycle & direct `/dtmf` not merged:** `POST /sessions`, `DELETE /sessions/{id}`, and `POST /dtmf` calls are absent from `useVoiceDesk.js` on the current branch (partial session/DTMF proxy work exists on unmerged remote branch `origin/feature/voice-tpin-control`).
3. **`verification_required` not handled:** The frontend does not watch for `AgentResponseEvent.response_type === "verification_required"` to open the T-PIN keypad.
4. **No `VerificationResultEvent` or `turn_id` correlation:** The frontend does not retain the `turn_id` from `verification_required` when calling `/dtmf`, and does not emit `VerificationResultEvent` back to Section B over the WebSocket.
5. **No mic/STT suppression during keypad entry:** Voice transcripts are not suppressed while the caller enters their T-PIN on the keypad.
6. **No post-identification session refresh:** After spoken mobile identification completes in Section B, the frontend does not query `GET /sessions/{id}` to synchronize session readiness.
7. **Live browser-to-bank E2E untested:** Live testing across Section A + Section B + Section C + Postgres Bank/KB remains outstanding once the frontend gaps above are closed.

### Section B Architectural & Runtime Limitations

- **In-memory single-worker state:** `StateManager` stores call states, locks, and dedup caches in single-process memory (`--workers 1`) and deletes state when the WebSocket disconnects.
- **Audit hook not called on conversation turns:** `ControlClient.write_audit()` (`POST /audit`) is implemented and unit-tested, but conversation turn handlers do not emit Section B audit records yet (Section C audits its own `/sessions`, `/dtmf`, `/control`, and `/actions/{id}/cancel` calls).
- **Post-identification turn restatement:** Completing spoken mobile identification clears pre-staging `entities` when Section C hasn't staged a `PendingControlRequest` yet, so the caller restates their requested personal/card operation on the following turn.
- **Active confirmation precedence:** While Section C `awaiting_confirmation` is active (`pending_action` present), utterances are classified strictly as confirm/cancel/unclear rather than interrupting immediately to `HUMAN_TRANSFER` or a new workflow.
- **KB deterministic conflict scope:** `detect_conflicting_passages()` uses English-keyword matching (`[a-z]{2,}`), so numeric contradictions phrased purely in Hindi or Malayalam scripts rely on the LLM responder's contradiction flag.
- **Money transfers unsupported:** Intentionally excluded across NLU, routing, contracts, and handlers.

---

## K. Directory Structure (`services/conversation/`)

```text
services/conversation/
├── .env.example
├── README.md
├── pytest.ini
├── requirements.txt
├── requirements-standalone.txt
├── review_pdf_tables.py
├── app/
│   ├── main.py                        # FastAPI app, lifespan shutdown cleanup, GET /health
│   ├── settings.py                    # Central Pydantic BaseSettings
│   ├── control_client.py              # Async Section C ControlClient + typed errors
│   ├── sanitization.py                # Multilingual credential/mobile redaction & card suffix parser
│   ├── schemas.py
│   ├── api/
│   │   └── websocket.py               # WS /ws/call/{call_session_id}, UserTranscript/VerificationResult dispatch, dedup & locks
│   ├── handlers/
│   │   ├── conversation.py            # STT/credential gates, mobile ID, verification retry, card & confirmation execution
│   │   ├── intent_handlers.py         # Non-auth ControlResponse application, PendingAction staging, card input collection
│   │   └── step3c_handlers.py         # Live L0 KB search, rate lookup, human handoff handlers
│   ├── kb/                            # Document ingestion, DOCX/PDF normalization, table review, pgvector indexer
│   ├── nlu/                           # Intent/entity schemas, multilingual prompts, Gemini/OpenRouter NLU service & eval
│   ├── response/                      # Grounded KB responder, deterministic banking formatter, 4-language catalogs (85 keys)
│   ├── router/                        # Pure priority-ordered routing engine
│   └── state/                         # ConversationState, privacy-validated Pending* models, StateManager
├── data/                              # Source KB files, processed chunks, PDF review outputs
├── evaluation/                        # NLU benchmark dataset & reports
├── scripts/                           # Ingestion & chunking helper scripts
└── tests/                             # Unit, contract, Stage 1–6 verification/card/confirmation & manual WS tests
```
