# Team Vyuha — Multilingual Inbound Voice Agent

A phone agent for bank customers that speaks their language, checks who they
are before sharing anything, asks before it changes anything, and keeps a
record of every call. Built for the AUreka Hackathon, UC3.

Everything here is simulated. We use only the mock and synthetic data the
organisers provided.

---

## The one idea you need

Each person gets their own room, and nobody walks into anyone else's room. In
the middle of the house there is one small shelf holding the **shared
rulebook**, and everyone reads from that same shelf.

The rulebook says what a message looks like. As long as everyone writes
messages the way the rulebook says, the four rooms snap together at the end
without anyone having to see inside the others.

That shelf is `packages/contracts`. It is the only thing every section
imports.

```mermaid
flowchart TB
    CON["<b>packages/contracts</b><br/>enums · events · control · audit"]
    A["Section A<br/>voice"]
    B["Section B<br/>conversation"]
    C["Section C<br/>control + bank"]
    D["Section D<br/>testing"]

    A -->|imports| CON
    B -->|imports| CON
    C -->|imports| CON
    D -->|imports| CON

    A -.->|"never imports"| B
    B -.->|"never imports"| C
```

If you ever write `from services.control import ...` inside Section B, the
design is broken. Ask the other service over the network instead.

---

## Who owns what

| Folder                   | Section | Owner         | What it does                                                       |
| ------------------------ | ------- | ------------- | ------------------------------------------------------------------ |
| `services/voice/`        | A       | Junaid        | Audio in, audio out. Speech to text, text to speech, interruptions |
| `services/conversation/` | B       | Adeeb         | Understands the request and decides the next step                  |
| `services/control/`      | C       | Supriya Dutta | Verifies, checks ownership, confirms, and acts                     |
| `services/bank/`         | C       | Supriya Dutta | The simulated bank and its PostgreSQL data                         |
| `qa/`                    | D       | Sambit        | Scripted conversations, benchmarks, security and failure testing   |
| `packages/contracts/`    | —       | everyone      | The shared rulebook. Changes need all four approvals               |

`packages/` holds what gets imported. `services/` holds what gets run.

You edit inside your own folder, freely. The one shared folder is
`packages/contracts`, and a change there needs a pull request everyone
approves — because a change there can break three other people.

---

## How a call flows

```mermaid
flowchart LR
    Caller(["Caller"])
    A["<b>A · voice</b><br/>Junaid"]
    B["<b>B · conversation</b><br/>Adeeb"]
    C["<b>C · control</b><br/>Supriya"]
    Bank[("<b>bank + audit</b><br/>PostgreSQL")]

    Caller <--> A
    A <-->|"WebSocket<br/>UserTranscriptEvent ⇄ AgentResponseEvent"| B
    B -->|"HTTP · ControlRequest"| C
    C -->|"ControlResponse"| B
    C <--> Bank
    A -.->|"keypad PIN goes straight here,<br/>never through B"| C
```

Section B only ever **asks**. Section C **decides**, and Section C is the only
thing that may reach the bank. The keypad PIN skips Section B entirely, so a
secret never reaches the language model.

### One real turn

```mermaid
sequenceDiagram
    participant Caller
    participant A as A · voice
    participant B as B · conversation
    participant C as C · control
    participant Bank as bank

    Caller->>A: "Mera debit card kho gaya hai"
    A->>B: UserTranscriptEvent
    Note over B: the model reads intent only
    B->>C: ControlRequest · get_cards
    C->>Bank: who owns these cards?
    Bank-->>C: two debit cards
    C-->>B: ControlResponse · masked
    B-->>A: AgentResponseEvent · "kaunsa card?"
    A-->>Caller: speaks the question
```

---

## What a message will look like

The A↔B event models are implemented in `packages/contracts`. Each wire event
has `schema_version` 1, a UUID `message_id`, `call_session_id`, a UTC-compatible
ISO-8601 `occurred_at`, and an event discriminator. Transcript and response
events require `turn_id`; errors may use `null` when they occur outside a turn.
Models reject unexpected fields.

Section A sends this to Section B once per transcript turn. The detected
transcript language is a string so identifiers can grow without a closed enum.

```python
from contracts import EventType, UserTranscriptEvent

UserTranscriptEvent(
    event=EventType.USER_TRANSCRIPT,
    schema_version=1,
    message_id="c0a80123-4567-7890-abcd-ef0123456789",
    call_session_id="CS-8841",
    turn_id="7",
    occurred_at="2026-12-13T10:15:30Z",
    transcript="Mera debit card kho gaya hai",
    stt_confidence=0.94,
    detected_language="hinglish",
    barge_in=False,
)
```

Section B responds with distinct high-level `decision` and specific
`response_type` values. Both are informational; neither represents
authorization or successful execution. Section A may consume either, both, or
neither.

```python
from contracts import AgentResponseEvent, Decision, EventType, ResponseType

AgentResponseEvent(
    event=EventType.AGENT_RESPONSE,
    schema_version=1,
    message_id="d0a80123-4567-7890-abcd-ef0123456789",
    call_session_id="CS-8841",
    turn_id="7",
    occurred_at="2026-12-13T10:15:31Z",
    spoken_response="Do debit card hain. Kaunsa block karun?",
    response_language="hinglish",
    decision=Decision.CLARIFY,
    response_type=ResponseType.MISSING_INFORMATION,
)
```

`Decision` values: `greeting`, `human_transfer`, `cancelled`, `clarify`,
`confirmation_received`, `workflow_unavailable`, `kb_query`,
`personal_banking_query`, `other_banking_action`.

`ResponseType` values: `greeting`, `human_transfer`, `cancelled`,
`clarification`, `workflow_switch_confirmation`, `confirmation_received`,
`confirmation_clarification`, `missing_information`, `workflow_unavailable`,
`kb_query`, `personal_banking_query`, `other_banking_action`.

All WebSocket errors share one model; internal validation diagnostics and
provider exception taxonomies are not exposed:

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

Public error codes are `invalid_message`, `session_conflict`,
`service_unavailable`, and `internal_error`.

---

## What goes in the rulebook

| Module      | Current responsibility                                       |
| ----------- | ------------------------------------------------------------ |
| `enums.py`  | A/B `EventType`, `Decision`, `ResponseType`, and `ErrorCode` |
| `events.py` | Common event envelope and A↔B event payload models           |
| `errors.py` | Public A↔B `ErrorEvent` model                                |

Section B's NLU, routing, sentiment, and workflow enums remain internal.
These strict, versioned event schemas require coordinated A/B changes whenever
wire compatibility is broken. Section A's implementation is not present in
this repository, so runtime compatibility has not been verified.

Section B installs the local package with `requirements-conversation.txt`
from the repository root or `services/conversation/requirements-standalone.txt`
from the service directory. Other sections should install the same package
using a path appropriate to their working directory.

---

## Run it with Docker

One command starts Postgres (with pgvector), the simulated bank, the control
layer and the conversation service, wired together. You need Docker Desktop.

1. Copy `.env.example` to `.env` at the repository root and fill in
   `BANK_CONTROL_TOKEN` and `BANK_DEMO_TPIN`. For the conversation service,
   copy `services/conversation/.env.example` to `services/conversation/.env`
   and add your model key.
2. Copy `Inbound_Voice_Agent_Dummy_Data.xlsx` from the organisers' Use Case 3
   folder into `services/bank/data/`. It is not committed.
3. Copy the knowledge-base source documents into `services/conversation/data/`.
   That folder needs the DOCX files under `source/` and the reviewed rate
   chunks under `kb_review_inputs/`. These files are shared outside Git.
4. Start everything, then load the demo customers:

   ```
   docker compose up -d --build
   docker compose run --rm seed
   ```

   The first start builds the knowledge-base index if it is missing. Later
   starts reuse the index already stored in Postgres.

| Service | Address | Notes |
| --- | --- | --- |
| Conversation (B) | `ws://127.0.0.1:8000` | Point the voice app's `VITE_CONVERSATION_WS_URL` here |
| Control (C) | `http://127.0.0.1:8001` | Talks to the bank with `BANK_CONTROL_TOKEN` |
| Simulated bank (C) | `http://127.0.0.1:8002` | |
| Postgres | `127.0.0.1:5432`, database `au_bank_sim`, user and password `postgres` | Bank data, audit log and knowledge-base index. Set `POSTGRES_PORT` if 5432 is taken |

The voice app (`services/voice`) runs outside Docker with `npm run dev`,
because it needs the browser's microphone.

Rerun the seed step to reset the demo customers; it clears card actions but
keeps the audit log. `docker compose down` stops everything and keeps the
data; `docker compose down -v` also deletes the database and the downloaded
model. Ports are bound to `127.0.0.1`, and the password is for local use only.

The first start downloads the embedding model (about 470 MB) and builds the
knowledge-base index. That can take a few minutes. Later starts skip indexing
when the Postgres index is already present. Until the model has loaded,
knowledge questions return `knowledge_unavailable`; everything else works.

---

## How we work

Branch per change, named for your section: `section-b/multi-card-selection`.
Open a pull request, and the section owner reviews. A pull request that
touches `packages/contracts` needs all four owners, because it can break
everyone.
