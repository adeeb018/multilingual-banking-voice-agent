# Simulated bank (Section C)

**SIMULATED BANK – DEMO DATA.** The PostgreSQL schema for the mock bank and the
append-only audit log, a loader for the organisers' dummy data, and an
internal API for the control service.

## Run it

You need PostgreSQL 14 or newer. Either install it locally, or with Docker:

```
docker run -d --name au-bank-sim -p 5432:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=au_bank_sim postgres:16
```

Then, from `services/bank/`:

```
pip install -r requirements.txt
cp .env.example .env        # fill in the relevant values, then load them into your shell
python -m db.seed
```

`BANK_SEED_XLSX` points at `Inbound_Voice_Agent_Dummy_Data.xlsx` from the
organisers' Use Case 3 folder; the file is not committed. `BANK_DEMO_TPIN` is
the four-digit keypad PIN every demo customer shares. Only its salted scrypt
hash is stored.

The loader creates the tables if they are missing, replaces all bank data and
action results, and prints a row count per table. It leaves `audit_log` intact. A changed table
definition needs a fresh database, because `CREATE TABLE IF NOT EXISTS` does
not alter an existing table.

## Read API

After loading the data, start the API from `services/bank/` with
`BANK_DATABASE_URL` set:

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

| Method and path | Result |
| --- | --- |
| GET `/customers/{customer_id}/accounts` | Savings accounts in workbook slot order |
| GET `/customers/{customer_id}/cards` | Debit and credit cards, including status and applicable controls or credit details |
| GET `/customers/{customer_id}/fds` | Fixed deposits |
| GET `/customers/{customer_id}/loans` | Loans and EMI details |
| GET `/customers/{customer_id}/accounts/{account_no}/transactions?count=5` | Up to five transactions for an owned account, newest first |

Responses carry `X-Simulated-Bank: true`. Successful reads return JSON arrays,
including an empty array for an existing resource with no results. Monetary
values and rates use decimal strings, dates use ISO format, and card, deposit,
and loan IDs are strings. An unknown customer or an account outside the
specified customer returns 404. The transaction count can range from 1 to 5.

This internal API is for the control service in the simulated environment.
Keep it private. The control service owns caller verification and masks results
before forwarding them to conversation or voice.

## Customer verification and card actions

Set `BANK_CONTROL_TOKEN` on the bank service and send the same value from
Control in `Authorization: Bearer <token>` on the five routes below. This
credential gates service access. Control still owns caller verification,
attempt limits, and action confirmation.

| Method and path | Request and response |
| --- | --- |
| GET `/customers?mobile_no=...` | A ten-digit registered mobile number. Returns `{"customer_id":"CIF..."}` or `404`. |
| POST `/customers/{customer_id}/tpin/verify` | Body `{"tpin":"..."}`. Returns `{"verified":true}` or `{"verified":false}`. An unknown customer returns `{"verified":false}`. |
| POST `/customers/{customer_id}/cards/{card_id}/block` | Send an `Idempotency-Key` header. Returns `{"reference_id":"BLK-..."}`. |
| POST `/customers/{customer_id}/cards/{card_id}/controls` | Send the same header and a body such as `{"channel":"ECOM","enabled":false}`. Returns `{"reference_id":"CTL-..."}` for an active debit card. Channels are `ECOM`, `POS`, and `ATM`. |
| GET `/actions/{idempotency_key}` | Returns the committed reference or `404`. Use the exact key sent with the mutation. A key such as `call-01/action-01` is valid. |

Reuse the key when retrying the same operation. The bank commits the card
change and its result together. Replaying a committed request returns its
original reference. Reusing the key with different arguments returns `409`.
After a lost reply, Control can check the action result before announcing
success. Treat a mutation timeout, lost connection, or server error as an
unknown outcome and reconcile with the same key. A `404` from the result
lookup means no committed result is visible at that moment. A request may
still be in flight. A rejected operation leaves no action record.

For a database created before these endpoints were added, apply
`db/schema.sql` to create `bank_actions` without reseeding. Resetting the
demo via the seed loader clears action results, so coordinate the reset
with Control and QA.

## Tables

| Table | From the sheet | Notes |
| --- | --- | --- |
| `customers` | Customer Master | CIF ID is the key. `tpin_hash` is synthetic |
| `account_types` | Acct Debit card Mapping | Six account types and their debit card |
| `accounts` | Savings Acct 1 to 3 | `slot` keeps the sheet's 1, 2, 3 order |
| `fixed_deposits` | FD columns | One per customer in the sheet, but the table allows more |
| `loans` | Loan and EMI columns | Same |
| `cards` | Debit and credit card columns | `card_type` is `debit` or `credit`; `status` starts `active` |
| `transactions` | Last_5_Transactions | Indexed for "latest N for an account" |
| `bank_actions` | — | One committed result per idempotency key |
| `audit_log` | — | Mirrors `contracts.audit.AuditRecord`. Updates, deletes and truncates are rejected |

Loaded today: 100 customers, 177 accounts, 67 FDs, 52 loans, 161 cards (79
debit, 82 credit) and 1,742 transactions.

## Assumptions about the data

- The sheet gives each customer one debit card without naming its account. It
  is linked to Savings Account 1, and its variant comes from that account's
  type.
- 25 credit cards have no card type, so `variant` is null for them.
- ECOM, POS and ATM exist only on debit cards. The sheet has no controls for
  credit cards, nor for contactless or international use.
- The sheet has no salary-account flag. The account receiving `Salary Credit`
  transactions is the nearest signal.
- Transaction dates run through 31 Dec 2026, and some FD maturity and EMI
  dates are already in the past. They are loaded as given.

## Tests

```
pytest
```

The parsing tests always run. The database tests run only when
`BANK_TEST_DATABASE_URL` points at a throwaway database, because they replace
its bank data.
