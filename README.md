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

Nothing in `packages/contracts` is written yet — the files are empty, waiting
for the four owners to agree on them. These examples show the shape we are
aiming at.

Section A sends this to Section B, once per turn:

```python
from contracts import UserTranscriptEvent, Language

event = UserTranscriptEvent(
    call_session_id="CS-8841",
    turn_id="7",
    transcript="Mera debit card kho gaya hai",
    stt_confidence=0.94,
    detected_language=Language.HINGLISH,
    barge_in=False,
)
```

Section B sends this back:

```python
from contracts import AgentResponseEvent, Decision, ResponseType, Language

AgentResponseEvent(
    call_session_id="CS-8841",
    turn_id="7",
    spoken_response="Do debit card hain. Kaunsa block karun?",
    response_language=Language.HINGLISH,
    decision=Decision.CLARIFY,
    response_type=ResponseType.LLM_GENERATED,
)
```

Section B asks Section C for something:

```python
from contracts import ControlRequest, Operation

ControlRequest(
    call_session_id="CS-8841",
    operation=Operation.REQUEST_CARD_BLOCK,
    arguments={"card_ref": "card_1", "reason": "lost"},
)
```

Notice three things. There is no `block_type` — the agent asks _which card_,
never temporary versus permanent. Section B does not send an auth flag or a
confirmation flag, because it is not allowed to decide those. And every model
sets `extra="forbid"`, so a misspelled field fails loudly instead of being
silently ignored.

---

## What goes in the rulebook

| Module       | Will hold                                                                  |
| ------------ | -------------------------------------------------------------------------- |
| `enums.py`   | The 16 intents, 8 languages, auth levels L0–L3, decisions, handoff queues  |
| `events.py`  | `UserTranscriptEvent` (A→B), `AgentResponseEvent` (B→A), `DtmfEvent` (A→C) |
| `control.py` | `ControlRequest` (B→C), `ControlResponse` (C→B), the operation allow-list  |
| `audit.py`   | `AuditRecord`, one row per turn                                            |

Once it is filled in, adding a field with a default is safe. Renaming or
removing a field is not — that is a coordinated change across all four
sections.

Each section will also need its own `requirements.txt` depending on
`packages/contracts`, and the package needs a `pyproject.toml` before it can
be installed. Section B already has its own; the other three are empty
folders waiting for their owners.

---

## How we work

Branch per change, named for your section: `section-b/multi-card-selection`.
Open a pull request, and the section owner reviews. A pull request that
touches `packages/contracts` needs all four owners, because it can break
everyone.
