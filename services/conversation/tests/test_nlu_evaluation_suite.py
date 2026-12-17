"""Offline and opt-in live NLU evaluation test suite."""

import asyncio
import json
import os
from typing import Any

import pytest

from app.nlu.errors import NLUInvalidOutputError, NLURateLimitError, NLUTimeoutError
from app.nlu.evaluation import (
    DEFAULT_REPORT_PATH,
    active_provider_metadata,
    evaluate_dataset,
    load_dataset,
)
from app.nlu.schemas import NLUResult, Sentiment
from app.nlu.service import NLUService


def test_eval_dataset_meets_coverage_and_size_requirements() -> None:
    dataset = load_dataset()
    assert len(dataset.cases) >= 80

    languages = {case.language for case in dataset.cases}
    assert languages == {"en", "hi", "hinglish", "ml"}

    expected_intents = {case.expected_intent.value for case in dataset.cases}
    for required_intent in (
        "KB_QUERY",
        "PERSONAL_BANKING_QUERY",
        "BLOCK_CARD",
        "CARD_CONTROL",
        "HUMAN_TRANSFER",
        "OTHER_BANKING_ACTION",
        "GREETING",
        "UNKNOWN",
    ):
        assert required_intent in expected_intents

    covered_entity_fields = {
        key
        for case in dataset.cases
        for key in case.expected_entities
    }
    for required_field in (
        "rate_product",
        "tenure_months",
        "tenure_days",
        "senior_citizen",
        "loan_type",
        "card_reason",
        "card_channel",
        "channel_enabled",
        "personal_query_type",
        "transaction_count",
        "card_last4",
    ):
        assert required_field in covered_entity_fields

    security_cases = [case for case in dataset.cases if case.category == "security"]
    assert len(security_cases) >= 9


def test_offline_nlu_pipeline_security_architecture_and_metrics() -> None:
    dataset = load_dataset()
    expected_provider_calls = iter(
        case
        for case in dataset.cases
        if not (case.security_check and case.security_check.expect_short_circuit_unknown)
    )

    class DeterministicOfflineProvider:
        """Simulates ideal NLU JSON output while exercising real NLUService & sanitization."""

        async def generate_json(self, nlu_input: Any) -> str:
            del nlu_input
            matched = next(expected_provider_calls)
            result = NLUResult(
                intent=matched.expected_intent,
                entities={
                    k: v
                    for k, v in matched.expected_entities.items()
                    if v is not None
                },
                language=matched.language,
                sentiment=Sentiment.NEUTRAL,
                confidence=0.92,
                confirmation_signal=(
                    matched.expected_confirmation_signal
                    or "NOT_APPLICABLE"
                ),
            )
            return result.model_dump_json()

    provider_name, model_name = active_provider_metadata()
    report = asyncio.run(
        evaluate_dataset(
            NLUService(provider_client=DeterministicOfflineProvider()),
            dataset,
            mode="offline",
            provider_name=provider_name,
            model_name=model_name,
        )
    )

    assert report.dataset_size == len(dataset.cases)
    assert report.metrics.sensitive_leakage_count == 0
    assert report.metrics.architecture_violation_count == 0
    assert report.metrics.provider_failure_count == 0
    assert report.metrics.intent_accuracy_on_valid == 1.0
    assert report.metrics.language_accuracy_on_valid == 1.0
    assert report.metrics.entity_exact_accuracy_on_valid == 1.0
    assert report.metrics.ambiguous_clarification_rate == 1.0
    assert "KB_QUERY" in report.metrics.per_intent
    assert report.metrics.per_intent["KB_QUERY"].f1 == 1.0


def test_offline_metrics_separate_misclassifications_from_provider_and_schema_errors() -> None:
    dataset = load_dataset()
    subset = dataset.model_copy(update={"cases": dataset.cases[:4]})

    class MixedFailureProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def generate_json(self, nlu_input: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                # Correct prediction
                return NLUResult(
                    intent=subset.cases[0].expected_intent,
                    language=subset.cases[0].language,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.9,
                    confirmation_signal="NOT_APPLICABLE",
                ).model_dump_json()
            if self.calls == 2:
                # Misclassification (valid JSON, wrong intent)
                return NLUResult(
                    intent="UNKNOWN",
                    language=subset.cases[1].language,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.9,
                    confirmation_signal="NOT_APPLICABLE",
                ).model_dump_json()
            if self.calls == 3:
                # Invalid JSON schema output -> NLUInvalidOutputError
                return "{not valid json"
            raise NLURateLimitError("Rate limit")

    report = asyncio.run(
        evaluate_dataset(
            NLUService(provider_client=MixedFailureProvider()),
            subset,
            mode="offline",
            provider_name="openrouter",
            model_name="openai/gpt-4o-mini",
        )
    )

    assert report.metrics.total_cases == 4
    assert report.metrics.evaluated_successfully == 2
    assert report.metrics.provider_failure_count == 2
    assert report.metrics.structured_output_invalid_count == 1
    assert report.metrics.intent_accuracy_on_valid == 0.5
    assert report.metrics.intent_accuracy_overall == 0.25
    assert len(report.misclassified_cases) == 1
    assert report.misclassified_cases[0].id == subset.cases[1].id
    assert len(report.provider_errors) == 2
    assert {e.provider_error_type for e in report.provider_errors} == {
        "NLUInvalidOutputError",
        "NLURateLimitError",
    }

    # Report serializes cleanly to JSON without leaking secrets
    serialized = report.model_dump_json()
    parsed = json.loads(serialized)
    assert parsed["metrics"]["provider_failure_count"] == 2


@pytest.mark.skipif(
    os.getenv("RUN_NLU_EVALUATION") != "1",
    reason="Set RUN_NLU_EVALUATION=1 to run live NLU evaluation against the configured provider.",
)
def test_live_nlu_evaluation_baseline() -> None:
    dataset = load_dataset()
    provider_name, model_name = active_provider_metadata()
    sample_raw = os.getenv("NLU_EVAL_SAMPLE_SIZE")
    sample_size = int(sample_raw) if sample_raw else None

    report = asyncio.run(
        evaluate_dataset(
            NLUService(),
            dataset,
            mode="live",
            provider_name=provider_name,
            model_name=model_name,
            sample_size=sample_size,
        )
    )
    DEFAULT_REPORT_PATH.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    assert report.metrics.sensitive_leakage_count == 0
    assert report.metrics.total_cases > 0
