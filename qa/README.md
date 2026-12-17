# Section D QA

Section D owns test scenarios, synthetic fixtures, evaluation, and reporting for Team Vyuha's multilingual inbound banking voice agent. The [coverage map](coverage.md) records the planned cases, their requirements, and the observations needed to judge them.

The [root README](../README.md) defines section ownership, and the [conversation README](../services/conversation/README.md) describes the interface available on the base branch.

The development suite contains 24 JSON scenarios across four journeys and three languages. Each case has ordered caller turns, an expected reply for each turn, and structured expectations for the observations the adapter can verify. Fixture files describe the required synthetic starting state and any control-layer events to arrange during replay.

## Run the case

From the repository root with Python 3.11 or newer:

```sh
python -m pip install -r qa/requirements.txt
python -m qa.runner --validate-suite
python -m qa.runner qa/cases/development/DEV-ACT-HL-02.json qa/fixtures/smoke/pending-debit-card-block.json
python -m pytest qa/tests
```

Suite validation checks the JSON schemas, all 24 expected case IDs, and fixture references. The mock run prints each assertion. Exit codes are `0` passed or validated, `1` failed, and `2` blocked or invalid input. An observed failure takes precedence when other assertions are blocked.

The mock adapter runs only `DEV-ACT-HL-02`, a Hinglish cancellation after the card read-back. It supplies scripted reply, bank, and audit observations. The expected reply for each turn is a review criterion. Automated grading uses the structured observations the adapter supplies. Missing observations block their assertions.

## Replay through Section B

Start the Conversation service with its configured model provider. Run these commands from the repository root:

```sh
python -m qa.runner qa/cases/development/DEV-INF-HL-02.json qa/fixtures/smoke/unpublished-future-rate.json --ws-url ws://127.0.0.1:8000
python -m qa.runner --run-suite --ws-url ws://127.0.0.1:8000
```

The adapter opens one `/ws/call/{call_session_id}` socket per case, reads the
greeting, and exchanges versioned transcript and reply events in turn order.
It records replies and routing decisions for review. A completed replay means
the transport worked. Assertion results still require their own evidence.

The two public FD fixtures allow transcript replay on a fresh session. The
other fixtures require Control, card, or handoff setup and are reported as
blocked. The adapter does not seed or verify those fixtures. Bank commits,
audit records, and source correctness need evidence from their respective
services. A provider outage blocks the replay and a mismatched response
session or turn fails it. Use synthetic data for replay.
