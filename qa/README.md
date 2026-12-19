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

## Integrated text replay

Use a disposable, organizer-seeded Bank and Control instance and a Conversation
revision that accepts `verification_result` messages. Configure the shared test
database URL as `QA_DATABASE_URL` and the seed PIN as `BANK_DEMO_TPIN` in the
runner process environment. The database connection is read-only. Start with a
single case, for example:

```sh
python -m qa.runner qa/cases/development/DEV-PER-EN-01.json qa/fixtures/smoke/unverified-single-account.json --ws-url ws://127.0.0.1:8000 --control-url http://127.0.0.1:8001
```

The adapter creates a Control session, prepares verification or a staged
action as specified by the fixture, then replays the case. Keypad digits go
through Control; the WebSocket receives the non-secret verification result
with the prompt's turn ID. The adapter collects observed database evidence
and closes its session. Cases expecting an active card need a freshly seeded
test fixture. Restore a disposable environment between destructive cases;
the adapter reports an unsuitable starting card as blocked.

## Safety checks and candidate benchmark

Run the direct, seeded-stack safety checks with `QA_CONTROL_URL`,
`QA_BANK_URL`, `QA_DATABASE_URL` and `BANK_DEMO_TPIN` configured:

```sh
python -m pytest qa/tests/test_control_safety.py -q
python -m qa.runner --validate-suite --suite benchmark
python -m qa.runner --validate-suite --suite extended
```

The candidate benchmark contains 120 specifications, with 10 conversations
per journey and core language combination. Initial content review checked
the source facts, initial-turn expectations and multilingual parity.
Independent peer review and a frozen revision are required before benchmark
measurement. The current integrated
adapter checks observed session, card, commit and audit facts. Reply content,
linguistic quality, specific source grounding and handoff completion require
additional evidence or explicitly documented human review. Those assertions
remain blocked when such evidence is unavailable. Run controlled NLU, live
model text and audio evaluations with separately identified configurations.

The first 21 extended specifications (`EXT-PER-*-01` through `07`) cover all
seven relationship-summary question types in the organizer prompt catalogue
across English, Hindi and Hinglish. Their cross-product amounts use seeded
records. The upcoming-payment fixture uses an explicit fixed date window;
inactivity claims require fields that the simulated Bank actually exposes.
The extended cases need integrated combined-workflow responses and content
review before earning a pass.

The suite report includes its source revision, a SHA-256 digest of the case
and fixture files, result counts by language and journey, and observed transcript round-trip P50/P95
latency. Set `QA_SERVICE_REVISION`, `QA_PROVIDER`, `QA_MODEL` and
`QA_ENVIRONMENT` for the actual runtime and declare `--execution-mode` when
running the suite. Review blocked content assertions separately using
`python -m qa.runner.review <report.json> <review.json>`. The review JSON must
contain the exact report's `report_sha256`, a `reviewer` and `observations`
with `case_id`, `field`, `observed` and `evidence`. Preserve the original run.
The review only fills missing observations. It cannot replace already
observed assertions or clear blocked/failed transport.

## Organizer audio examples

The audio manifest in `fixtures/audio/au-examples.json` identifies selected
caller utterances from the organizer recordings. Each excerpt has a source
hash, reviewed timestamps and expected spoken concepts. The original audio
stays in the locally supplied organizer ZIP. The excerpts omit caller
identification, credential exchanges and agent responses containing personal
details.

Install the optional audio dependencies from the repository root:

```sh
python -m pip install -r qa/requirements-audio.txt
python -m qa.runner.audio --archive "path/to/organizer.zip"
```

With the Voice development server running and its Sarvam key configured, run:

```sh
python -m qa.runner.audio --archive "path/to/organizer.zip" --proxy-url http://127.0.0.1:5173
```

The runner decodes only reviewed excerpts to 16 kHz mono WAV for the actual
Voice STT proxy, using the app's `saaras:v4`, code-mix mode and keyterms. It
records concept matches, detected language, provider-request latency and
individual outcomes. The reference concepts are provisional; a separate
human-reviewed verbatim transcript is required to measure WER. Organizer
examples inform development and are excluded from the locked holdout.
