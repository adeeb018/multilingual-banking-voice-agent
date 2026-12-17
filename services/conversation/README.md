# Section B: Conversation Backend

FastAPI conversation orchestration service for the multilingual inbound banking voice agent. Section B receives sanitized or raw transcripts over a per-call WebSocket from Section A, protects and tracks bounded in-memory dialogue state, performs multilingual NLU (`en`, `hi`, `hinglish`, `ml`) via Gemini or OpenRouter, delegates policy-governed banking requests to Section C's Control API, generates grounded KB responses and deterministic financial/rate responses, and returns localized speech responses.

> **Authority & Implementation Boundary**
>
> - **Section B never authorizes or executes banking operations**, never inspects or stores keypad T-PIN/DTMF digits, and never claims an action succeeded without an authoritative Section C confirmation and bank reference.
> - **Money transfers are strictly unsupported** (`OTHER_BANKING_ACTION` routes to a localized unavailable response; no beneficiary collection, transfer staging, or transfer execution exists).
> - **Implemented end-to-end today:** WebSocket transport, per-call state/concurrency/deduplication, multilingual NLU & routing, sensitive-data sanitization, `ControlClient`, Section C session lookup & L1 mobile identification, L0 knowledge-base retrieval (`search_knowledge`) with grounded LLM answer generation + deterministic fallback, L0 interest-rate lookup (`get_rate`) with deterministic formatting, and human handoff (`transfer_to_agent`).
> - **Implemented as foundation / formatters (not yet live-wired to Section C):** `BankingResponseFormatter` methods and templates for L2 personal banking reads (`get_accounts_summary`, `get_cards`, `get_fds`, `get_loans`, `get_transactions`) and card confirmation read-backs/outcomes, typed `PendingControlRequest`/`PendingAction` state models, `ControlClient.cancel_action()`, and `ControlClient.write_audit()`. L2 T-PIN DTMF completion/resume handshake, live personal-banking execution, and live Section C card blocking/card-control submission are planned follow-up work.

---

## 1. System Ownership: Section A / Section B / Section C

| Layer | Repository Location | Responsibilities | Explicit Boundaries |
| --- | --- | --- | --- |
| **Section A (Voice / Telephony)** | External / voice pipeline (wires via `contracts`) | Audio STT/TTS, `POST /sessions` & `DELETE /sessions/{id}` on Section C, WebSocket `UserTranscriptEvent` streaming to Section B, direct keypad `POST /dtmf` (`DtmfEvent`) submission to Section C. | Raw keypad DTMF/T-PIN digits travel directly from A to C and never enter Section B. |
| **Section B (Conversation Backend)** | `services/conversation/` | WebSocket session handling (`/ws/call/{call_session_id}`), transcript/state/history sanitization, multilingual NLU classification & entity extraction, deterministic routing & workflow management, L1 mobile capture & identification calls, L0 KB grounded answering, deterministic rate/financial formatting, human handoff triggers, localized 4-language templates. | Cannot verify T-PINs, mint `action_id`/`confirmation_token`, set `auth_level`, claim operation success independently, or call `services/bank/` directly. |
| **Section C (Control Layer & Simulated Bank)** | `services/control/` & `services/bank/` | Authoritative L0/L1/L2 session state, customer mobile lookup, keypad T-PIN verification & 3-strike lockout, 5-minute verification freshness, per-call reference masking (`card_ref`), allowlist enforcement (`contracts.Operation`), single-use 60s confirmation staging, PostgreSQL audit log (`audit_log`), pgvector KB retrieval, published rate-table lookup, simulated bank HTTP/demo execution. | Only layer that communicates with the simulated bank. |

Shared wire envelopes, public enums, control request/response schemas, and audit schemas live in `packages/contracts/src/contracts/` (imported as `contracts`). Section B's internal NLU, routing, workflow, and formatter models remain local to `services/conversation/`.

---

## 2. Architecture & Request-Response Flow

```text
Section A (Voice)                                Section B (`services/conversation/`)                     Section C (`services/control/`)
-----------------                                ------------------------------------                     -----------------------------
WS connect /ws/call/{id}  ---------------------> 1. Claim session (`owner_token`), create state
                                                 2. If CONTROL_API_URL set: GET /sessions/{id} ---------> Synchronize auth/identified state
WS initial AgentResponse  <--------------------- 3. Emit localized English greeting (no NLU call)

UserTranscriptEvent       ---------------------> 4. Acquire per-session asyncio.Lock
                                                 5. Check bounded message_id dedup cache (64 max)
                                                    (if duplicate, resend cached AgentResponse)
                                                 6. Snapshot state (`pre_turn_state`)
                                                 7. STT confidence check (<0.70, or <0.85 if confirming)
                                                 8. If step == awaiting_mobile_number:
                                                    extract Indian 10-digit mobile deterministically
                                                    (unless cancel/credential) -> identify_customer() --> POST /sessions/{id}/identify
                                                                               -> get_session_status() -> GET /sessions/{id}
                                                 9. Else sanitize transcript -> NLUService.analyze()
                                                    (short-circuits bare 4-digit inputs before LLM)
                                                10. route_intent(NLUResult, ConversationState)
                                                11. If gated target (`PERSONAL_BANKING_QUERY`,
                                                    `BLOCK_CARD`) and CONTROL_API_URL set:
                                                    GET /sessions/{id} ---------------------------------> Check `identified` / `verification_locked`
                                                    (if not identified -> prompt awaiting_mobile_number;
                                                     lost/stolen card block preserved even if locked)
                                                12. Dispatch:
                                                    - handle_step3c_turn() for KB_QUERY / GET_RATE /
                                                      HUMAN_TRANSFER:
                                                      * SEARCH_KNOWLEDGE -> POST /control --------------> Semantic pgvector KB passages
                                                        -> KBResponseGenerator (LLM + strict verifier)
                                                        -> deterministic fallback on timeout/error
                                                      * GET_RATE -> POST /control ----------------------> Exact bank rate-table lookup
                                                        -> BankingResponseFormatter.format_rate()
                                                      * TRANSFER_TO_AGENT -> POST /control -------------> Handoff queue & handoff_id
                                                    - Else handle_route() (GREETING, local workflow /
                                                      confirm / cancel / card placeholders / unsupported)
                                                13. Record sanitized history (`max 6 exchanges`,
                                                    mobile-redacted)
AgentResponseEvent        <--------------------- 14. `websocket.send_json()`; on send failure roll back
                                                    to `pre_turn_state`; on success cache message_id
WS close / disconnect     ---------------------> 15. Clean up session state, lock & dedup cache in `finally`
```

---

## 3. HTTP & WebSocket Contract

- **Health endpoint:** `GET /health` -> `200 OK` `{"status": "ok"}`
- **WebSocket endpoint:** `WS /ws/call/{call_session_id}`

### Common Envelope (`contracts.events`)
All `UserTranscriptEvent`, `AgentResponseEvent`, and `ErrorEvent` payloads validate `extra="forbid"` and share:
- `event`: `"user_transcript"` | `"agent_response"` | `"error"` (Note: `contracts.EventType` also defines `"dtmf"`, which Section A sends only to Section C `POST /dtmf`).
- `schema_version`: integer literal `1`
- `message_id`: UUID string per message
- `call_session_id`: non-empty call identifier string (must match the WebSocket path)
- `turn_id`: non-empty string (`null` allowed only on connection/unparsed `ErrorEvent`)
- `occurred_at`: timezone-aware ISO-8601 datetime normalized to UTC

### A → B: `UserTranscriptEvent`

Required additional fields: `transcript` (string), `stt_confidence` (float `[0.0, 1.0]`), `detected_language` (non-empty string), `barge_in` (boolean).

```json
{
  "event": "user_transcript",
  "schema_version": 1,
  "message_id": "c0a80123-4567-7890-abcd-ef0123456789",
  "call_session_id": "CS-8841",
  "turn_id": "7",
  "occurred_at": "2026-12-17T10:15:30Z",
  "transcript": "What is the minimum balance for savings account?",
  "stt_confidence": 0.94,
  "detected_language": "en",
  "barge_in": false
}
```

### B → A: `AgentResponseEvent`

`decision` (`contracts.Decision`) and `response_type` (`contracts.ResponseType`) are informational labels; neither executes or authorizes an action:
- Exact `Decision` values: `greeting`, `human_transfer`, `cancelled`, `clarify`, `confirmation_received`, `workflow_unavailable`, `kb_query`, `personal_banking_query`, `other_banking_action`.
- Exact `ResponseType` values: `greeting`, `human_transfer`, `cancelled`, `clarification`, `workflow_switch_confirmation`, `confirmation_received`, `confirmation_clarification`, `missing_information`, `workflow_unavailable`, `kb_query`, `personal_banking_query`, `other_banking_action`.

```json
{
  "event": "agent_response",
  "schema_version": 1,
  "message_id": "d0a80123-4567-7890-abcd-ef0123456789",
  "call_session_id": "CS-8841",
  "turn_id": "7",
  "occurred_at": "2026-12-17T10:15:31Z",
  "spoken_response": "The minimum average balance for urban savings accounts is ₹5,000. (Source: CASA+TD KB.docx - Minimum Balance)",
  "response_language": "en",
  "decision": "kb_query",
  "response_type": "kb_query"
}
```

### B → A: `ErrorEvent`

Exact `ErrorCode` values: `invalid_message`, `session_conflict`, `service_unavailable`, `internal_error`. Internal stack traces, Pydantic validation details, and provider exception messages are never exposed over the socket.

```json
{
  "event": "error",
  "schema_version": 1,
  "message_id": "e0a80123-4567-7890-abcd-ef0123456789",
  "call_session_id": "CS-8841",
  "turn_id": null,
  "occurred_at": "2026-12-17T10:15:32Z",
  "code": "invalid_message",
  "detail": "The message is not a valid user transcript event.",
  "retryable": false
}
```

---

## 4. Supported NLU Intents & Entities (`app/nlu/schemas.py`)

NLU runs asynchronously through `NLUService.analyze()` using a strict JSON-schema contract (`NLUResult`). It extracts customer intent and non-sensitive entities only; it never decides auth state.

### `Intent` Enum
- `GREETING`: Conversation greeting.
- `KB_QUERY`: General product/policy knowledge questions and published interest-rate queries.
- `PERSONAL_BANKING_QUERY`: Account summary, cards, fixed deposits, loans, or recent transactions.
- `BLOCK_CARD`: Request to block/freeze a card (distinguished from channel controls).
- `CARD_CONTROL`: Enable/disable card channels (`ECOM`, `POS`, `ATM` / international/online mapped appropriately).
- `OTHER_BANKING_ACTION`: Unsupported banking actions, including **all money transfer requests**.
- `CONFIRMATION`: Affirmative/negative response to a pending confirmation or workflow switch.
- `CANCELLATION`: Explicit request to stop/cancel the current workflow.
- `HUMAN_TRANSFER`: Request to speak with a human agent.
- `UNKNOWN`: Ambiguous, bare 4-digit, or out-of-scope utterance requiring clarification.

### Additional NLU Output Fields
- `sentiment`: `POSITIVE` | `NEUTRAL` | `NEGATIVE`
- `confidence`: float `[0.0, 1.0]`
- `confirmation_signal`: `YES` | `NO` | `UNCLEAR` | `NOT_APPLICABLE`
- `language`: non-empty language identifier (`en`, `hi`, `hinglish`, `ml`)
- `entities` (`NLUEntities`):
  - `card_type`: `DEBIT` | `CREDIT` | `PREPAID` | `UNKNOWN`
  - `card_last4`: 4-digit string (`^\d{4}$`), extracted from explicit suffix phrasing only
  - `card_reason`: `LOST` | `STOLEN` | `OTHER` (only `LOST`/`STOLEN` when explicitly stated)
  - `card_channel`: `contracts.CardChannel` (`ECOM` | `POS` | `ATM`)
  - `channel_enabled`: `bool`
  - `account_type`: `SAVINGS` | `CURRENT` | `CHECKING` | `CREDIT_CARD` | `OTHER`
  - `personal_query_type`: `ACCOUNTS_SUMMARY` | `CARDS` | `FDS` | `LOANS` | `TRANSACTIONS`
  - `transaction_count`: integer `>= 1`
  - `rate_product`: `fixed_deposit` | `nre_fd` | `nro_fd` | `savings` | `loan`
  - `tenure_months`: integer `>= 0`
  - `tenure_days`: integer `>= 0` (kept exact when days are stated)
  - `senior_citizen`: `bool`
  - `loan_type`: string identifier (e.g., `personal_loan`, `gold_loan`, `housing_lap`, `car_new`, `educational_loan`)
  - `amount`: positive float (`> 0`)
  - `currency`: 3-character code

---

## 5. Conversation State & Workflow Management

### State Models (`app/state/conversation_state.py`)
- `ConversationState`: Process-local state for one call session:
  - Session metadata & bounded history (`current_language`, `conversation_history` up to `6` turns, `card_suffix_turn_ids`).
  - Active dialogue tracking (`current_intent`, `current_step`, `entities`, `failed_turns`).
  - Section C auth mirror synced strictly via `apply_session_status()` (`auth_status`, `identified`, `masked_mobile`, `verification_locked`, `attempts_left`).
  - Typed pending state (`pending_auth_intent`, `pending_control_request: PendingControlRequest`, `pending_action: PendingAction`, `pending_switch: PendingWorkflowSwitch`).
  - Handoff idempotency state (`handoff_completed`, `handoff_id`, `handoff_queue`, `handoff_context_key`).
- **Typed pending models & recursive privacy guard:** Both `PendingControlRequest` and `PendingAction` validate nested dictionaries/lists recursively (`_validate_non_sensitive_value`) so sensitive keys (`pin`, `tpin`, `otp`, `cvv`, `mobile`, `card_number`, `account_number`, etc.), credentials, 9+ digit numbers, bare 4-digit PIN codes (outside `last4`), and unclassified `>= 100` integers cannot enter state.
- **StateManager (`app/state/manager.py`):**
  - Exclusive `owner_token` check per call session (`session_conflict` on duplicate connect; `finally` cleanup on disconnect).
  - Per-session `asyncio.Lock` prevents concurrent same-session overwrites without blocking independent sessions or holding global locks across network/LLM calls.
  - Bounded `message_id` deduplication cache (`MAX_DEDUP_MESSAGES = 64`): repeated transcripts resend the cached `AgentResponseEvent` without re-calling NLU or handlers.
  - Pre-turn state snapshot & rollback in `websocket.py`: if `websocket.send_json()` fails after `record_exchange()`, state rolls back to `pre_turn_state`.

### Deterministic Routing Priority (`app/router/intent_router.py`)
With `MIN_INTENT_CONFIDENCE = 0.65` (and STT gates `MIN_STT_CONFIDENCE = 0.70`, `MIN_CONFIRMATION_STT_CONFIDENCE = 0.85`):
1. `HUMAN_TRANSFER` (always takes highest priority)
2. Explicit `CANCELLATION` (rejects `pending_switch` or clears local workflow)
3. Pending workflow switch (`pending_switch is not None` -> `HANDLE_WORKFLOW_SWITCH_CONFIRMATION`)
4. Pending confirmation (`pending_action is not None` or `current_step == "awaiting_confirmation"` -> `CONTINUE_WORKFLOW`)
5. Active workflow (`collecting_rate_parameters`, `awaiting_mobile_number`, `selecting_card`, etc.) -> either `CONTINUE_WORKFLOW` or, for a confident competing intent, `SWITCH_WORKFLOW_CONFIRMATION` (preserving `target_entities` and `target_query` in `PendingWorkflowSwitch`)
6. Confidence threshold check -> `LOW_CONFIDENCE`
7. Confident new intent dispatch (`GREETING`, `KB_QUERY`, `PERSONAL_BANKING_QUERY`, `BLOCK_CARD`, `CARD_CONTROL`, `OTHER_BANKING_ACTION`, else `CLARIFICATION`).

---

## 6. Section C `ControlClient` & Supported Operations

`ControlClient` (`app/control_client.py`) manages a reusable `httpx.AsyncClient` closed cleanly during FastAPI shutdown (`lifespan` in `app/main.py`). Requests use `CONTROL_API_URL` and `CONTROL_TIMEOUT_SECONDS` (default `10.0`s). Connection errors, timeouts, HTTP 404/409/503/errors, and invalid JSON/schema payloads map to explicit `ControlClientError` subclasses (`ControlSessionNotFoundError`, `ControlIdentityConflictError`, `ControlServiceUnavailableError`, `ControlTimeoutError`, `ControlConnectionError`, `ControlInvalidResponseError`).

| Section C Endpoint | `ControlClient` Method | Section B Status | Notes |
| --- | --- | --- | --- |
| `GET /sessions/{call_session_id}` | `get_session_status()` | **Live-wired** | Called on WS connect and before auth-gated routes (`PERSONAL_BANKING_QUERY`, `BLOCK_CARD`), plus post-identification re-check. |
| `POST /sessions/{call_session_id}/identify` | `identify_customer()` | **Live-wired** | Normalizes & validates 10-digit Indian mobile; rejects credentials; returns `SessionStatus`. |
| `POST /control` | `submit_control()` | **Live-wired (L0/Handoff)** | Validates `contracts.ControlRequest` -> `contracts.ControlResponse`. Currently invoked for `search_knowledge`, `get_rate`, and `transfer_to_agent`. |
| `POST /actions/{action_id}/cancel` | `cancel_action()` | **Implemented in client only** | Unit-tested in `test_control_client.py`; not yet called by conversation cancellation handlers. |
| `POST /audit` | `write_audit()` | **Implemented in client only** | Enforces `AuditLayer.CONVERSATION`, forbids sensitive keys, sanitizes transcript; not yet called on turns. |

### `contracts.Operation` Matrix

| `contracts.Operation` | Section C Auth Policy | Section B Handler Wiring Status | Response Formatting Status |
| --- | --- | --- | --- |
| `search_knowledge` | L0 (Anonymous) | **Live-wired** (`step3c_handlers.py`) | `KBResponseGenerator` + `BankingResponseFormatter.format_knowledge_search()` |
| `get_rate` | L0 (Anonymous) | **Live-wired** (`step3c_handlers.py`) | `BankingResponseFormatter.format_rate()` (deterministic) |
| `transfer_to_agent` | L0 (Anonymous) | **Live-wired** (`step3c_handlers.py`) | `BankingResponseFormatter.format_human_handoff()` / `format_action_outcome()` |
| `get_accounts_summary` | L2 (Verified) | **Not wired yet** (returns `PERSONAL_DATA_UNAVAILABLE`) | `format_account_summary()` implemented & unit-tested |
| `get_cards` | L2 (Verified) | **Not wired yet** | `format_cards()` implemented & unit-tested |
| `get_fds` | L2 (Verified) | **Not wired yet** | `format_fds()` implemented & unit-tested |
| `get_loans` | L2 (Verified) | **Not wired yet** | `format_loans()` implemented & unit-tested |
| `get_transactions` | L2 (Verified) | **Not wired yet** | `format_transactions()` (max 5) implemented & unit-tested |
| `request_card_block` | L1 (`lost`/`stolen`) or L2 | **Placeholder only** (local card entity prompts; not calling `/control`) | `format_confirmation_read_back()` & `format_action_outcome()` unit-tested |
| `request_card_control` | L2 (Verified) | **Placeholder only** (not in `_AUTH_REQUIRED_TARGETS`; not calling `/control`) | `format_confirmation_read_back()` & `format_action_outcome()` unit-tested |

---

## 7. Authentication, Identification & L0/L1/L2 Boundaries

- **Authoritative source of truth:** Section B never infers auth status from NLU output or transcript history. `apply_session_status()` copies `auth_level`, `identified`, `masked_mobile`, `verification_locked`, and `attempts_left` strictly from Section C `SessionStatus`.
- **L0 Behavior:** General KB questions (`search_knowledge`), rate queries (`get_rate`), greetings, unsupported action refusals (`OTHER_BANKING_ACTION`), and human transfers (`transfer_to_agent`) run at L0 without customer identification or T-PIN.
- **L1 Mobile Identification (`awaiting_mobile_number`):**
  1. When `PERSONAL_BANKING_QUERY` or `BLOCK_CARD` arrives and Section C reports `identified=False`, Section B prompts `ASK_MOBILE_NUMBER` and preserves original entities.
  2. Spoken mobile capture is **gated strictly to `current_step == "awaiting_mobile_number"`** and performed deterministically outside the LLM via `extract_mobile_number()` (Indian `^[6-9][0-9]{9}$` with optional `+91`/`91`/`0`). Cancel/stop keywords bypass mobile capture so cancellation works normally.
  3. Section B submits the number only to `ControlClient.identify_customer()`, immediately re-checks `ControlClient.get_session_status()`, stores only `masked_mobile`, and **never persists raw mobile digits** in conversation history (`redact_mobile_numbers` in `websocket.py` & `manager.py`), state, logs, or audit payloads.
- **L1 Lost/Stolen Exception:** Section C permits blocking a lost or stolen card at L1 without T-PIN even if keypad T-PIN verification is locked after 3 wrong attempts. In `conversation.py`, `verification_locked` blocks `PERSONAL_BANKING_QUERY` (`ResponseKey.VERIFICATION_LOCKED`), explicitly preserving `BLOCK_CARD` eligibility.
- **L2 & T-PIN / DTMF Security Boundary:**
  - Keypad `DtmfEvent` submission goes strictly from **Section A -> Section C (`POST /dtmf`)**. Section B has no DTMF endpoint, does not collect T-PIN/OTP/CVV digits, and rejects credential keywords during card/mobile steps with `SECURITY_WARNING`.
  - Once identified in Section B today, L2 execution is **not yet wired** (`PERSONAL_BANKING_QUERY` currently completes with `PERSONAL_DATA_UNAVAILABLE`, and no T-PIN completion/resume signal from Section A/C is implemented yet).

---

## 8. KB Grounded Generation, Rates & Response Formatting

### L0 Knowledge Base & Grounded Responder (`app/response/kb_responder.py`)
1. `_sanitize_kb_query()` strips credentials and mobile numbers (max 500 chars) before submitting `Operation.SEARCH_KNOWLEDGE` to Section C.
2. `KBResponseGenerator.generate_answer()` runs on returned passages:
   - Treats `question` and `passages` strictly as `UNTRUSTED DATA` via typed `KBGenerationInput`.
   - `sanitize_kb_passage_text()` strips zero-width format characters (`U+200B`–`U+200D`, `U+2060`, `U+FEFF` for detection while preserving valid Indic ZWNJ/ZWJ in clean text), collapses newlines before splitting sentence terminators (including Devanagari danda `।` / `॥`), quarantines multi-line/English/Hinglish prompt-injection sentences without removing ordinary terms (`"standing instructions"`, `"KYC rules"`), and drops credential-, mobile-, or unclassified 8+/9+ digit-bearing sentences fail-closed while preserving valid INR amounts and ISO dates.
   - `detect_conflicting_passages()` checks pre-LLM for conflicting numeric figures across matching English product/metric/condition profiles (without suppressing distinct products/channels/metrics/tenures such as `RD` vs `PPF`, `minimum` vs `maximum`, `ATM` vs `POS`, or `1 year` vs `2 year` FDs) and returns `KB_EMPTY` when a clear numeric conflict is found.
   - Reuses the configured Gemini or OpenRouter client (`generate_structured()`) for concise 1–3 sentence answers in `en`, `hi`, `hinglish`, or `ml`.
   - `_verify_and_build_result()` rejects ungrounded answers, unknown `source_id` citations, prompt/schema leakage markers (including zero-width obfuscated markers), sensitive output patterns, and any unverified numeric claims (`extract_numeric_tokens` checks single digits, `.5`, comma-grouped INR amounts, percentages, and Devanagari/Malayalam numerals strictly against **cited passages only**, never caller `question` numbers).
   - Preserves source attribution via `KB_GROUNDED_SOURCE` (`(Source: doc - section)`).
   - On provider timeout/error, malformed LLM output, or unverified claims, falls back deterministically to sanitized `BankingResponseFormatter.format_knowledge_search()` or localized `KB_EMPTY`/`KB_UNAVAILABLE`.

### L0 Interest-Rate Lookup (`step3c_handlers.py` + `banking_formatter.py`)
- Supports `fixed_deposit`, `nre_fd`, `nro_fd` (collects tenure via `ASK_FD_TENURE` if missing; enforces non-negative tenure `<= 3650` days; preserves optional `senior_citizen`), `savings`, and `loan` (collects loan identifier via `ASK_LOAN_TYPE` if missing).
- Never uses an LLM to interpret or calculate rates; formats exact Section C payloads via `BankingResponseFormatter.format_rate()` (Indian comma formatting using `Decimal`, senior-citizen & non-callable rates only when present, savings slabs, published loan rate text/fees, effective date).

### Personal Banking & Action Formatters (`app/response/banking_formatter.py`)
Ready and tested across all four languages (`en`, `hi`, `hinglish`, `ml`) for when Steps 3D–3F handlers are wired:
- `format_account_summary()`, `format_cards()`, `format_fds()`, `format_loans()`, `format_transactions()` (capped at `MAX_TRANSACTIONS_DISPLAY = 5`).
- `format_confirmation_read_back()` (`CONFIRM_CARD_BLOCK`, `CONFIRM_CARD_BLOCK_WITH_REASON`, `CONFIRM_CARD_CONTROL`).
- `format_action_outcome()` (`ACTION_SUCCESS_WITH_REF` only when `reference_id` exists, `CONFIRMATION_EXPIRED`, `ACTION_REFUSED`, `ACTION_FAILURE`, `ACTION_UNKNOWN_OUTCOME`).

---

## 9. Human Handoff, Cancellation & Localization

- **Human Handoff (`_handle_human_handoff`):** Routes explicit `HUMAN_TRANSFER` to `Operation.TRANSFER_TO_AGENT` with strictly enum/safe parameters (`reason`, `intent`, `language` — never transcripts, mobile numbers, or credentials). Deduplicates repeated handoffs per `handoff_context_key`, preserves Section C's returned queue (`fraud_and_disputes`, `card_and_account_operations`, `general_relationship`, `specialist`) and `handoff_id`, and surfaces `ControlStatus.UNKNOWN` safely via `ACTION_UNKNOWN_OUTCOME`.
- **Cancellation:** Explicit `CANCELLATION` or `NO` confirmation clears Section B's active workflow (`_clear_local_workflow`) and responds with `LOCAL_CANCELLATION_NOTICE`. Section C remote cancellation (`ControlClient.cancel_action()`) is implemented in the client and will be called once action staging is wired into handlers.
- **Localization (`app/response/`):** Supports `en`, `hi`, `hinglish`, and `ml` with `74` template keys in `app/response/translations/{en,hi,hinglish,ml}.json` (parity-validated across all four catalogs), selected via `_preferred_language()` with English and `EMERGENCY_RESPONSE` fallbacks.

---

## 10. LLM Provider Configuration & Sanitization

### Settings (`app/settings.py`)
Loaded centrally from environment variables and `services/conversation/.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `NLU_PROVIDER` | `"gemini"` | Active LLM backend: `"gemini"` or `"openrouter"` (shared by NLU and KB responder) |
| `GEMINI_API_KEY` | `None` (`SecretStr`) | Google Gemini API key |
| `GEMINI_MODEL` | `"gemini-3.8-flash"` | Gemini model ID |
| `GEMINI_TIMEOUT_SECONDS` | `20.0` | Timeout in seconds (`> 0`) |
| `OPENROUTER_API_KEY` | `None` (`SecretStr`) | OpenRouter API key |
| `OPENROUTER_MODEL` | `"openrouter/free"` | OpenRouter model ID (evaluated with `openai/gpt-4o-mini`) |
| `OPENROUTER_TIMEOUT_SECONDS` | `20.0` | OpenRouter request timeout (`> 0`) |
| `CONTROL_API_URL` | `None` | Optional Section C base URL (e.g. `http://127.0.0.1:8001`); when unset, Section B runs standalone without Control API calls |
| `CONTROL_TIMEOUT_SECONDS` | `10.0` | HTTP timeout for Section C requests (`> 0`) |

Copy `services/conversation/.env.example` to `services/conversation/.env` and replace only the keys you need. Never commit `.env` or real secrets.

### Sanitization Boundaries (`app/sanitization.py`)
- Redacts Google/OpenAI/GitHub/JWT token patterns, labeled secrets, passwords (EN/HI/Hinglish/ML), labeled PIN/T-PIN/MPIN/OTP/CVV/card/account numbers, 9+ digit card/account spans, mobile-length spans (`redact_mobile_numbers`), and residual unlabeled 3+ digit sequences.
- Bare 4-digit inputs short-circuit in `NLUService.analyze()` to `UNKNOWN` (confidence `0.0`) without calling the LLM; explicit multilingual card-suffix phrases (`extract_card_suffix()`) are preserved only in `BLOCK_CARD`/`CARD_CONTROL` card-selection context.
- Legitimate currency/financial expressions (`preserve_amounts=True`, up to 8 integer digits) stay available for NLU/KB without enabling credential exposure.

---

## 11. Directory Structure (`services/conversation/`)

```text
services/conversation/
├── .env.example
├── README.md
├── pytest.ini
├── pyproject.toml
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
│   │   └── websocket.py               # WS /ws/call/{call_session_id}, dedup lock, rollback
│   ├── handlers/
│   │   ├── conversation.py            # STT/confidence gates, mobile ID flow, process_turn()
│   │   ├── intent_handlers.py         # Routing execution, switch/cancel/local card placeholders
│   │   └── step3c_handlers.py         # Live L0 KB search, rate lookup, human handoff handlers
│   ├── kb/                            # Document ingestion, DOCX/PDF normalization, table review, pgvector indexer
│   ├── nlu/
│   │   ├── schemas.py                 # Intent, NLUEntities, NLUResult, NLUInput
│   │   ├── prompts.py                 # Multilingual NLU prompt instructions
│   │   ├── service.py                 # Context sanitization & schema validation
│   │   ├── provider.py / provider_factory.py
│   │   ├── gemini_client.py / openrouter_client.py / errors.py
│   │   └── evaluation.py              # Reproducible NLU benchmark & safety runner
│   ├── response/
│   │   ├── kb_responder.py            # Grounded KB LLM answer generator + verification + fallback
│   │   ├── banking_formatter.py       # Deterministic financial/rate/KB/handoff/action formatters
│   │   ├── response_service.py        # Catalog loader & interpolation
│   │   ├── template_responses.py      # SupportedLanguage & ResponseKey (74 keys)
│   │   └── translations/              # en.json, hi.json, hinglish.json, ml.json
│   ├── router/
│   │   └── intent_router.py           # Pure priority-ordered routing engine
│   └── state/
│       ├── conversation_state.py      # ConversationState & privacy-validated Pending* models
│       └── manager.py                 # Per-call isolation, locks, dedup & history sanitization
├── data/                              # Source KB files, processed chunks, PDF review outputs
├── evaluation/                        # nlu_eval_dataset.json (101 cases), reports, README.md
├── scripts/                           # Ingestion & chunking helper scripts
└── tests/                             # Unit, state, contract, formatter, Step 3A/3C, KB & manual WS tests
```

---

## 12. Installation, Running Locally & Section B + C End-to-End Testing

Requires Python `>= 3.11` (needed by `enum.StrEnum` and `packages/contracts`).

### Standalone Section B Startup
From `services/conversation/`:
```sh
python3 -m pip install -r requirements-standalone.txt
cp .env.example .env   # add GEMINI_API_KEY or OPENROUTER_API_KEY
python3 -m uvicorn app.main:app --reload
```
Or from the monorepo root:
```sh
python3 -m pip install -r requirements-conversation.txt
cp services/conversation/.env.example services/conversation/.env
python3 -m uvicorn app.main:app --app-dir services/conversation --reload
```
Health check: `http://127.0.0.1:8000/health` · WebSocket: `ws://127.0.0.1:8000/ws/call/{call_session_id}`.

### Full Local Section B + Section C (+ Simulated Bank) End-to-End Setup
Run each service from its own directory in separate terminals:

1. **(Optional, required if using real simulated Bank & KB Postgres instead of in-memory Demo Bank)** Start PostgreSQL (`14+`), seed `services/bank/`, build the KB pgvector index from `services/conversation/`, and start the Bank API on port `8002` (see `services/bank/README.md`):
   ```sh
   # In services/bank/ with BANK_DATABASE_URL, BANK_CONTROL_TOKEN, BANK_DEMO_TPIN set
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8002

   # In services/conversation/ (optional KB pgvector indexing when KB_DATABASE_URL is ready)
   python -m app.kb.indexing --database-url postgresql://...
   ```
2. **Start Section C Control API on port `8001`** (from `services/control/`, see `services/control/README.md`):
   ```sh
   # In-memory demo mode (uses BANK_DEMO_TPIN & AUDIT_DATABASE_URL=memory; add BANK_API_URL / BANK_CONTROL_TOKEN / KB_DATABASE_URL if using Postgres):
   BANK_DEMO_TPIN=4821 AUDIT_DATABASE_URL=memory uvicorn app.main:create_app --factory --port 8001
   ```
3. **Start Section B Conversation Backend on port `8000`** with `CONTROL_API_URL=http://127.0.0.1:8001`:
   ```sh
   # From services/conversation/ (with GEMINI_API_KEY or OPENROUTER_API_KEY in .env)
   CONTROL_API_URL=http://127.0.0.1:8001 python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
4. **Drive a call session over REST + WebSocket:**
   - Start a call session in Section C (`POST http://127.0.0.1:8001/sessions` with `call_session_id`, `channel`, optional `caller_id`), then connect a WebSocket client to `ws://127.0.0.1:8000/ws/call/{call_session_id}` sending `UserTranscriptEvent` payloads for L0 KB/rate/handoff and L1 mobile identification turns (for L2 verification testing, Section A posts `DtmfEvent` directly to `POST http://127.0.0.1:8001/dtmf`).
   - For quick standalone WebSocket smoke tests without pre-registering a Section C session ID, run `python tests/manual_websocket_test.py` from `services/conversation/` (it generates a random `manual-...` session ID against `ws://127.0.0.1:8000`).

---

## 13. Tests & Verified Results

### Test Commands
- **Offline Section B suite (mocked NLU/Control/LLM; no API keys required):**
  ```sh
  python3 -m pytest -c services/conversation/pytest.ini services/conversation/tests services/conversation/app/kb/tests -rsx -q
  ```
  (Or inside `services/conversation/`: `pytest -rsx -q`.)
- **Opt-in live / DB integration tests:**
  ```sh
  RUN_GEMINI_INTEGRATION=1 python3 -m pytest -c services/conversation/pytest.ini -m gemini_integration
  RUN_OPENROUTER_INTEGRATION=1 python3 -m pytest -c services/conversation/pytest.ini -m openrouter_integration
  RUN_KB_INTEGRATION=1 python3 -m pytest -c services/conversation/pytest.ini -m kb_integration
  ```
- **Reproducible NLU evaluation (see `evaluation/README.md`):**
  ```sh
  # Offline NLU evaluation suite checks
  python3 -m pytest -c services/conversation/pytest.ini services/conversation/tests/test_nlu_evaluation_suite.py -v

  # Opt-in live evaluation against configured NLU_PROVIDER
  cd services/conversation && RUN_NLU_EVALUATION=1 python -m app.nlu.evaluation --live --output evaluation/latest_report.json
  ```

### Latest Verified Test & Evaluation Results
- **Full Section B pytest run** (`pytest -rsx -q` inside `services/conversation/`):
  - **`481 passed, 4 skipped`** (0 failures)
  - Skipped (4 env-gated external integration/DB tests):
    1. `tests/test_gemini_integration.py:15` — requires `RUN_GEMINI_INTEGRATION=1` and `GEMINI_API_KEY`
    2. `tests/test_openrouter_integration.py:16` — requires `RUN_OPENROUTER_INTEGRATION=1` and `OPENROUTER_API_KEY`
    3. `tests/test_nlu_evaluation_suite.py:182` — requires `RUN_NLU_EVALUATION=1`
    4. `app/kb/tests/test_indexing.py:89` — requires `KB_TEST_DATABASE_URL` pointing to a disposable database
- **Translation catalog parity check:** `74` keys and matching interpolation placeholders verified across `en`, `hi`, `hinglish`, and `ml`.
- **NLU live baseline evaluation (`evaluation/latest_report.json`):** `101/101` utterances evaluated via OpenRouter (`openai/gpt-4o-mini`): `92.08%` strict intent accuracy, `97.03%` acceptable intent accuracy, `100%` language accuracy, `97.03%` entity exact match, `100%` structured-output validity, `0` sensitive leakage failures, `0` architecture violations. *(Note: `evaluation/prompt_v2_report.json` records a partial run that hit OpenRouter `NLUNetworkError` on later cases; a full clean live re-run after prompt v2 edits has not been completed.)*

---

## 14. Known Limitations & Planned Work

1. **Pending Section C operation handlers (Steps 3D–3F):** `PERSONAL_BANKING_QUERY` (once identified), `BLOCK_CARD`, and `CARD_CONTROL` still execute local placeholder state prompts in `intent_handlers.py` rather than submitting `get_accounts_summary`, `get_cards`, `get_fds`, `get_loans`, `get_transactions`, `request_card_block`, or `request_card_control` to Section C `POST /control`.
2. **T-PIN / DTMF resume handshake:** Section B does not yet receive an L2 T-PIN completion event/notification from Section A or C to automatically resume staged/blocked L2 workflows after keypad verification.
3. **`CARD_CONTROL` session check gap:** `CARD_CONTROL` is not yet included in `_AUTH_REQUIRED_TARGETS` in `app/handlers/conversation.py`.
4. **Remote cancellation & conversation audit hooks:** `ControlClient.cancel_action()` and `ControlClient.write_audit()` are implemented and unit-tested but not yet called during conversation turn handling.
5. **Process-local in-memory state:** `StateManager` stores call states, locks, and `message_id` dedup caches in single-process memory (`--workers 1`); multi-worker deployments require shared external state.
6. **KB conflict & sentence-quarantine scope:** Deterministic conflict detection (`detect_conflicting_passages`) uses English-keyword matching (`[a-z]{2,}`), so numeric contradictions solely in Hindi/Malayalam script rely on the LLM's `contradictory` flag; within `sanitize_kb_passage_text()`, any sentence containing both safe text and a credential/injection/unclassified 8-digit sequence without a sentence separator is dropped fail-closed.
7. **Money transfers permanently unsupported:** No transfer execution, beneficiary collection, or transfer API exists.
