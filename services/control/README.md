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

Policy runs for every operation in the allow-list, but only the reads execute
so far. `request_card_block` and `request_card_control` pass all their checks
and then return `not_available`, until action staging and confirmation tokens
land on Day 3. `search_knowledge`, `get_rate` and `transfer_to_agent` do the
same until their backends exist.

## Endpoints

| Method and path | Caller | Body | Returns |
| --- | --- | --- | --- |
| `POST /sessions` | Section A, when the call starts | `call_session_id`, `channel`, `caller_id?` | Session status |
| `POST /sessions/{id}/identify` | Section B, after a masked read-back of a spoken number | `mobile_no` | Session status |
| `POST /dtmf` | Section A only | `contracts.DtmfEvent` | `verified`, `auth_level`, `attempts_left`, `verification_locked` |
| `POST /control` | Section B | `contracts.ControlRequest` | `contracts.ControlResponse` |
| `GET /sessions/{id}` | Anyone | — | Session status |
| `DELETE /sessions/{id}` | Section A, when the call ends | — | 204 |

Session status and the T-PIN result are local to this service for now. They
belong in `packages/contracts` once all four owners agree.

## What the bank API needs to provide

The control layer reaches the bank only through `BankClient` in `app/bank.py`.
Until the simulated bank's HTTP API exists, it runs on `FakeBank` with two
customers from the organisers' data. The API needs to cover:

| Need | Suggested endpoint |
| --- | --- |
| Find a customer by registered mobile | `GET /customers?mobile_no=...` |
| Check a T-PIN | `POST /customers/{id}/tpin/verify`, returns true or false only |
| Accounts, cards, FDs, loans for a customer | `GET /customers/{id}/accounts`, `/cards`, `/fds`, `/loans` |
| Latest transactions for one account | `GET /customers/{id}/accounts/{account_no}/transactions?count=5` |

Full numbers are fine between the bank and the control layer; masking happens
here, before anything reaches Section B.

## Run it

```
pip install -r requirements-standalone.txt
BANK_DEMO_TPIN=4821 uvicorn app.main:create_app --factory --port 8002
pytest
```

The demo customers are Anjali Sharma (caller ID `7107420369`, two accounts)
and Rahul Pillai (`8558990517`, three accounts). Both use `BANK_DEMO_TPIN`.

## Open for Day 3

The deck lets a lost or stolen card be blocked at L1, and `policy.py` already
allows that. But reading the card list needs L2, so an L1 caller has no
`card_ref` to block yet. Day 3 has to decide how an unverified caller picks the
card, for example blocking every active card after the masked read-back, or
listing only card type and last four at L1.
