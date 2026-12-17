# Section B NLU Baseline Evaluation

This directory contains the reproducible multilingual NLU evaluation dataset, report output, and documentation for Section B (`services/conversation/`).

## Contents

- `nlu_eval_dataset.json`: 101 curated utterances across **English (`en`)**, **Hindi (`hi`)**, **Hinglish (`hinglish`)**, and **Malayalam (`ml`)**, covering all 8+ intents, entity fields, multi-turn workflow contexts, ambiguous/clarification utterances, and adversarial security cases.
- `app/nlu/evaluation.py`: Evaluation runner using the production `NLUService`, active provider factory/settings, `sanitize_text` / `StateManager`, `route_intent`, and `handle_route`.
- `tests/test_nlu_evaluation_suite.py`: Offline pytest checks (security, sanitization, metrics separation, architecture compatibility) plus opt-in live baseline test.
- `latest_report.json`: Machine-readable evaluation report generated during live evaluation runs (never stores API keys or tokens).

## Commands

### 1. Run offline evaluation & full Section B tests

```bash
cd services/conversation
../../.venv/bin/pytest tests/test_nlu_evaluation_suite.py -v
../../.venv/bin/pytest -rsx -q
```

### 2. Run live baseline evaluation via CLI

Uses the configured provider and model in `services/conversation/.env` (for example `NLU_PROVIDER=openrouter`, `OPENROUTER_MODEL=openai/gpt-4o-mini`). Requires `RUN_NLU_EVALUATION=1`.

```bash
cd services/conversation
RUN_NLU_EVALUATION=1 ../../.venv/bin/python -m app.nlu.evaluation --live --output evaluation/latest_report.json
```

Optional flags:

- `--sample-size 20`: Evaluate only the first 20 cases.
- `--delay 0.25`: Wait 250ms between live provider calls to respect rate limits.

### 3. Run opt-in live pytest evaluation

```bash
cd services/conversation
RUN_NLU_EVALUATION=1 ../../.venv/bin/pytest tests/test_nlu_evaluation_suite.py -k test_live_nlu_evaluation_baseline -v
```
