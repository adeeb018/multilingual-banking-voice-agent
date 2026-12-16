# Section D QA

Section D owns test scenarios, synthetic fixtures, evaluation, and reporting for Team Vyuha's multilingual inbound banking voice agent. The [coverage map](coverage.md) records the planned cases, their requirements, and the observations needed to judge them.

The [root README](../README.md) defines section ownership, and the [conversation README](../services/conversation/README.md) describes the interface available on the base branch.

The first runnable case is `DEV-ACT-HL-02`, a Hinglish cancellation after card read-back. Its fixture starts with an active debit card and an action awaiting confirmation.

## Run the case

From the repository root with Python 3.11 or newer:

```sh
python -m pip install -r qa/requirements.txt
python -m qa.runner qa/cases/development/DEV-ACT-HL-02.yaml qa/fixtures/banking/pending-debit-card-block.yaml
python -m pytest qa/tests
```

The runner prints JSON with the case result and each assertion. Exit codes are `0` passed, `1` failed, and `2` blocked or invalid input. An observed failure takes precedence when other assertions are blocked.

Cases describe caller turns and expected outcomes. The mock adapter supplies scripted reply, bank, and audit evidence to exercise the runner. Its result measures the QA framework. A future service adapter must collect actual evidence and assess the reply for both cancellation and any claim of success. Any unavailable observation blocks its assertion.

Keep service-specific fields inside adapters. Section B's current wire format is provisional. Use synthetic data and keep raw credentials out of retained evidence.
