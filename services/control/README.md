# Control layer (Section C)

Section B requests; the control layer decides. Every request for customer data
or an action passes through here, and only this service talks to the simulated
bank. The rules are in code, so nothing said on a call can change them.

## What it does today

- **Deny by default.** An operation missing from `RULES` in `app/policy.py` is
  refused. The allow-list itself is `contracts.Operation`.
- **Auth levels, from slide 13.** L0 at the start of a call. L1 when caller ID
  or a spoken number matches a registered mobile. L2 after the keypad T-PIN.
  Caller ID alone never unlocks personal data.
- **T-PIN from the keypad.** Section A posts a `DtmfEvent` straight here. The
  digits go to the bank for checking and are never returned, logged or passed
  to Section B. A 422 response never echoes them either.
- **Lockout.** Three wrong PINs lock verification for the rest of the call.
  After that, nothing that needs L2 runs, and the caller should be offered a
  transfer.
- **Freshness.** Actions need verification from the last five minutes,
  otherwise the response asks for the PIN again (`stale_verification`).
- **Ownership.** Cards and accounts are referred to by per-call references
  such as `card_2`, handed out only when the verified customer's own list is
  read. Every use is checked against the bank again, reads included. A
  reference from another call, or a made-up one, gets `not_owner`.
- **Masking.** Account numbers come back as `XXXXXX7890`, cards as last four,
  mobiles as `98XXXXXX10`. CIF IDs and names are not returned at all.
- **Actions, from slide 14.** Card blocks and card controls (ECOM, POS, ATM)
  are staged, read back, confirmed, and run at most once. See below.
- **Audit.** Every decision is written to the Postgres audit log first. If it
  can't be written, the request is refused. See below.
- **Transfer to a person.** Open to anyone at L0. Picks one of the four teams
  and hands over a masked summary. See below.
- **Knowledge and rates.** Open to anyone at L0. Product questions are answered
  from Section B's knowledge-base index, rates by exact lookup in the bank's
  published tables. See below.

## How an action runs

1. **Stage.** Section B sends `request_card_block` with a `card_ref` (or
   `request_card_control` with `card_ref`, `channel` and `enabled`). After
   every check passes, the response is `requires: confirmation` with an
   `action_id`, a `confirmation_token` and a masked `read_back` to say to the
   caller. Nothing has changed yet.
2. **Confirm.** After a clear yes, Section B sends the same operation with the
   `action_id` and `confirmation_token`. Arguments can be left out; if they are
   sent, they must match the read-back exactly.
3. **Run.** The checks run again, including five-minute freshness and whether
   the card is still active, and then the bank is called once.
4. **Report.** `success` always carries the bank's `reference_id`. Section B
   may only say it's done when that is set.

What closes an action:

| Event | Result |
| --- | --- |
| A no, silence or anything unclear | Section B calls `POST /actions/{action_id}/cancel` |
| Token older than 60 seconds | A new action and token come back with a fresh read-back |
| A new action staged in the same call, such as a different card | The first one is cancelled |
| Wrong token, or arguments that don't match | Refused, and the action is cancelled |
| The call ends | Every action in it is dropped |
| The same confirmation sent again after success | The stored result comes back; the bank is not called again |

When the bank fails:

| Bank outcome | Response |
| --- | --- |
| Error | `failed`, nothing changed, the action is closed |
| No answer | The control layer asks the bank whether that action was applied. Applied: `success` with the reference. No record: `unknown`, and the caller should be transferred. It is never retried blind and never reported as success |

## Endpoints

| Method and path | Caller | Body | Returns |
| --- | --- | --- | --- |
| `POST /sessions` | Section A, when the call starts | `call_session_id`, `channel`, `caller_id?` | Session status |
| `POST /sessions/{id}/identify` | Section B, after a masked read-back of a spoken number | `mobile_no` | Session status |
| `POST /dtmf` | Section A only | `contracts.DtmfEvent` | `verified`, `auth_level`, `attempts_left`, `verification_locked` |
| `POST /control` | Section B | `contracts.ControlRequest` | `contracts.ControlResponse` |
| `POST /actions/{action_id}/cancel` | Section B, on a no | `call_session_id`, `turn_id?` | `contracts.ControlResponse` |
| `GET /sessions/{id}` | Anyone | — | Session status |
| `GET /sessions/{id}/snapshot` | Section A, for the operator console | — | Session status, plus masked accounts, cards, FDs and loans after L2 |
| `DELETE /sessions/{id}` | Section A, when the call ends | — | 204 |
| `POST /audit` | Sections A and B, for their own turn records | `contracts.AuditRecord` with `layer` `voice` or `conversation` | 201, or 403 for a `control` record, 503 if the log is down |

Session status, the T-PIN result, the operator snapshot and the cancel call are
local to this service for now. They belong in `packages/contracts` once all four
owners agree. The snapshot is for the voice console only: before L2 it returns
session status, and after L2 it returns the same masked reads Section B can ask
for.

## What the bank API needs to provide

The control layer reaches the bank only through `BankClient` in `app/bank.py`.
`HttpBank` in `app/http_bank.py` implements it over the simulated bank's API
(`services/bank`); set `BANK_API_URL` to use it. Without it the service runs
on `FakeBank` with two customers from the organisers' data.

Lookup, PIN checks and actions are gated by the bank's `BANK_CONTROL_TOKEN`,
which `HttpBank` sends as a bearer token on every request. Set the same value
for both services; the control layer will not start with `BANK_API_URL` and no
token. A rejected token is treated as the bank being unavailable.

| Need | Endpoint | Reply | Status |
| --- | --- | --- | --- |
| Accounts, cards, FDs, loans | `GET /customers/{id}/accounts`, `/cards`, `/fds`, `/loans` | JSON arrays | In the bank API |
| Latest transactions for one account | `GET /customers/{id}/accounts/{account_no}/transactions?count=5` | JSON array, newest first | In the bank API |
| Find a customer by registered mobile | `GET /customers?mobile_no=...` | `{"customer_id": "CIF100001"}`, or 404 `{"detail": "customer_not_found"}` | In the bank API (#11) |
| Check a T-PIN | `POST /customers/{id}/tpin/verify` with `{"tpin": "1234"}` | `{"verified": true}` or `false`, nothing else | In the bank API (#11) |
| Block a card | `POST /customers/{id}/cards/{card_id}/block` with an `Idempotency-Key` header | `{"reference_id": "BLK-102938"}` | In the bank API (#11) |
| Turn ECOM, POS or ATM on or off | `POST /customers/{id}/cards/{card_id}/controls` with `{"channel": "ECOM", "enabled": false}` and an `Idempotency-Key` header | `{"reference_id": "CTL-..."}` | In the bank API (#11) |
| Was this action applied? | `GET /actions/{idempotency_key}`, key URL-encoded | `{"reference_id": "..."}`, or 404 `{"detail": "action_not_found"}` | In the bank API (#11) |

The two action endpoints must be idempotent: the same key applies the change
at most once and returns the same reference every time. The key is the call
session ID and the action ID, such as `CS-8841/AC-1`. They change the `status`
and control columns of the `cards` table, and the bank records applied keys in
`bank_actions` so it can answer the status check.

How the client reads answers:

- Every reply must carry `X-Simulated-Bank: true`; anything else is refused.
- A 404 means "not found" only with the codes above. A bare 404 is a missing
  route and is treated as the bank being unavailable, so an unbuilt endpoint
  never makes a registered caller look unregistered.
- For an action, 503 or a 4xx means nothing changed. A timeout, a dropped
  connection, any other 5xx, or a 200 without a reference means the outcome is
  unknown, and the control layer asks `GET /actions/{key}` instead of retrying.
- A malformed PIN reply is an outage, never a wrong PIN.

Full numbers are fine between the bank and the control layer; masking happens
here, before anything reaches Section B.

## Audit log

Every decision the control layer makes is written to the append-only
`audit_log` table in PostgreSQL (`services/bank/db/schema.sql`), one
`contracts.AuditRecord` each, with `layer = control`:

| When | Recorded as |
| --- | --- |
| Call starts or ends | `policy_rule` `call_started`, `call_ended` |
| Caller identified by spoken number | `identified`, `not_registered` or `identity_conflict` |
| Each keypad PIN attempt | `auth_method` `keypad_tpin`, `auth_id`, allowed or denied with the reason; a lockout carries `escalation_target` |
| Each `/control` request | The operation, masked parameters, allowed or denied with the rule, and the bank result |
| An action | `pending` when read back, `confirmed` **before** the bank is called, then `confirmed` again with `bank_result` and `reference_id`; `declined` on a no, `expired` when the yes came too late |

No PIN digit, full account, card or mobile number, or customer ID is recorded.
Parameters are cut to 64 characters, and any run of five or more digits keeps
only its last four.

If the log cannot be written, nothing reaches the caller unrecorded:
verification, reads and actions fail with `audit_unavailable` (HTTP 503 on the
session endpoints) and the session is left as it was. For verification and
reads the bank has already been asked, because the record describes the
result; that result is discarded, and a PIN attempt is not counted. An action
is never sent to the bank, because its `confirmed` record is written first.
Refusing and cancelling still go ahead, because they are the safe outcome. Once the bank has been called,
its result is reported to the caller even if the outcome record fails, because
the `confirmed` record already marks the attempt.

The voice and conversation layers send their own records to `POST /audit`.
Transcripts and parameters are masked again on the way in. A `control` record
from outside is refused.

## Run it

```
pip install -r requirements-standalone.txt
BANK_DEMO_TPIN=4821 AUDIT_DATABASE_URL=postgresql://... uvicorn app.main:create_app --factory --port 8001
pytest
```

To use the simulated bank instead of the in-memory demo customers, start the
bank API (port 8002, see `services/bank/README.md`) and add
`BANK_API_URL=http://127.0.0.1:8002` and the bank's `BANK_CONTROL_TOKEN`. The
conversation service uses port 8000.

`AUDIT_DATABASE_URL=memory` keeps records in memory for a local run without
Postgres. The service will not start if it is unset. To run the Postgres test,
point `AUDIT_TEST_DATABASE_URL` at a database where the bank schema is loaded.

The demo customers are Anjali Sharma (caller ID `7107420369`, two accounts)
and Rahul Pillai (`8558990517`, three accounts). Both use `BANK_DEMO_TPIN`.

`KB_DATABASE_URL` points at the Postgres holding the knowledge-base index (see
below). Without it, `search_knowledge` and `get_rate` return `not_available`.
To run the knowledge Postgres test, set `KB_TEST_DATABASE_URL` to a disposable
database with pgvector available.

## Lost or stolen card without the PIN

Blocking is protective, so the deck lets an identified caller (L1) block a lost
or stolen card without the PIN, including after three wrong PINs. The card list
still needs L2, so the caller describes the card instead of picking from a list:

```
{"operation": "request_card_block",
 "arguments": {"reason": "lost", "card_type": "debit", "last4": "4821"}}
```

- `reason` must be `lost` or `stolen`, and `card_type` `debit` or `credit`.
  `last4` is optional, and needed only when more than one active card of that
  type matches (`which_card`).
- The read-back repeats only what the caller said: the card type, and the last
  four only if they gave them. Nothing new about their cards is revealed.
- A description that matches no card, or more than one, counts as a miss.
  After three misses, lookups stop for the call (`card_lookup_locked`), so the
  last four can't be guessed.
- Confirmation works as for any other action. Both the staged and the success
  response carry `transfer_to: fraud_and_disputes`, and Section B transfers
  the caller there once the block is done.

A verified caller can use the same description, or a `card_ref`, and is not
sent to the fraud team.

## Transfer to a person

Anyone can ask for a person, verified or not:

```
{"operation": "transfer_to_agent",
 "arguments": {"reason": "dispute", "intent": "DISPUTE_TRANSACTION", "language": "hi"}}
```

All three arguments are optional. The team, from slide 22, is decided in this
order:

1. `fraud`, `lost_or_stolen`, `unauthorised_transaction` or `dispute` go to
   `fraud_and_disputes`.
2. A lost or stolen card reported on this call goes to `fraud_and_disputes`,
   whether or not the block was confirmed.
3. A locked PIN, or a card action whose outcome is unknown, goes to
   `card_and_account_operations`.
4. `card_issue` and `account_issue` go to `card_and_account_operations`;
   `loan`, `investment` and `insurance` go to `specialist`.
5. Anything else, including `customer_request`, `complaint`,
   `unsupported_request`, `not_understood` or no reason, goes to
   `general_relationship`.

The response is `success`, with `result_id` set to the hand-off ID:

```
{"transfer_to": "fraud_and_disputes",
 "handoff": {
   "handoff_id": "HO-1A2B3C4D", "queue": "fraud_and_disputes", "reason": "dispute",
   "requested_at": "2026-12-15T10:00:00+00:00",
   "caller": {"identified": true, "masked_mobile": "71XXXXXX69",
              "auth_level": "L2", "verification_locked": false},
   "intent": "DISPUTE_TRANSACTION", "language": "hi",
   "actions": [{"action_id": "AC-1", "operation": "request_card_block", "state": "executed",
                "read_back": {...}, "reference_id": "BLK-100001"}]}}
```

- The summary is built from what the control layer knows. Section B's
  arguments only choose from fixed values: an unknown reason is recorded as
  `other`, and an `intent` or `language` that isn't a plain code is dropped.
  Free text from the call never reaches the agent.
- No CIF ID, name, full number or PIN is in it. Actions carry the same masked
  read-back the caller confirmed.
- Asking again on the same call returns the same hand-off, so a retry doesn't
  queue the caller twice.
- The audit record has `escalation_target` set to the team and `policy_rule`
  set to `transfer_<reason>`. Like a refusal, the transfer goes ahead even if
  the audit log is down, because sending the caller to a person is the safe
  outcome.

## Knowledge and rates

Section B builds the index from the bank's documents
(`python -m app.kb.indexing` in `services/conversation`) into two Postgres
tables, `kb_chunks` and `kb_index`. The control layer only reads them. Both
operations are open at L0, and every answer is audited with
`retrieval_source` and the `retrieved_source_ids` it was built from.

### `search_knowledge`

```
{"operation": "search_knowledge", "arguments": {"query": "What does the Royale account give me?", "limit": 3}}
```

`query` is the caller's question in any of the eight languages, up to 500
characters. `limit` is 1 to 5, default 3. The answer is passages from the
documents, best first:

```
{"passages": [{"source_id": "docx_9bc68b0d55d4fae7",
               "text": "AU Royale Savings Account > Key Benefits: Interest rate up to 6.75% p.a. ...",
               "source_document": "CASA+TD KB.docx", "section": "Key Benefits"}]}
```

- The question is matched by meaning with `intfloat/multilingual-e5-small`,
  run locally, so a question in Hindi or Kannada finds the English text.
  Keyword matches are ranked in, for exact names such as `NRO` or `ABC Nxt`.
- If nothing is close in meaning, `passages` is empty. Section B should say it
  doesn't have that information, not guess. The cut-off (0.815) was measured
  on the real index: off-topic questions scored up to 0.80, the weakest real
  question 0.83.
- Section B answers only from the passages, and should use `get_rate` for any
  rate, never a rate read out of a passage.

### `get_rate`

Rates come from the rows the bank published in rates-at-a-glance, never from a
similarity search, so a neighbouring slab can't be quoted by mistake.

| `product` | Other arguments | Answer |
| --- | --- | --- |
| `fixed_deposit`, `nre_fd`, `nro_fd` | `tenure_months` and/or `tenure_days` (whole numbers, up to 120 months); `senior_citizen` (default false) | `tenure` (the published band), `rate_pct`, `senior_citizen_rate_pct`, `senior_citizen_rate_applied`, `non_callable_rate_pct` |
| `savings` | none | `slabs`, each with `from_inr`, `to_inr_exclusive`, `slab_type`, `rate_pct` |
| `loan` | `loan`: the published ID without its numbering, such as `personal_loan`, `gold_loan`, `housing_lap`, `car_new` | `name`, `max_rate_pct`, `rate_as_printed`, `processing_fee_as_printed` |

Every answer also has `effective_date` and `source_id`.

```
{"operation": "get_rate", "arguments": {"product": "fixed_deposit", "tenure_months": 18, "senior_citizen": true}}
-> {"product": "fixed_deposit", "tenure": "15 Months 1 Day to 18 Months", "rate_pct": 7.5, ...}
```

- A tenure is placed in the band it falls in, with a month as 365/12 days:
  "1 year" is the 6-to-12-month band, "400 days" the 12-to-15-month band.
- NRE and NRO deposits have no senior-citizen rate, so the regular rate is
  given and `senior_citizen_rate_applied` is false.
- A tenure outside the published bands, such as an NRE deposit under 12 months,
  is `failed` with `no_rate`. Missing or malformed arguments are `refused`
  with `invalid_arguments`, and a spoken question to ask the caller.
- If the index can't be read, or was built with a different model, both
  operations fail with `knowledge_unavailable`. So does a search while the
  embedding model is still loading after startup, rather than holding up
  every other request until it finishes.
