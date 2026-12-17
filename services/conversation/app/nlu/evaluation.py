"""Reproducible offline and live NLU evaluation runner over the current Section B pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from contracts import ResponseType, UserTranscriptEvent
from pydantic import BaseModel, ConfigDict, Field

from app.handlers.intent_handlers import handle_route
from app.nlu.errors import NLUInvalidOutputError, NLUServiceError
from app.nlu.schemas import ConfirmationSignal, Intent, NLUInput, NLUResult
from app.nlu.service import NLUService
from app.router.intent_router import RouteTarget, route_intent
from app.settings import settings
from app.state.conversation_state import ConversationState, PendingAction
from app.state.manager import StateManager

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "evaluation" / "nlu_eval_dataset.json"
)
DEFAULT_REPORT_PATH = (
    Path(__file__).resolve().parents[2] / "evaluation" / "latest_report.json"
)


class WorkflowContextSpec(BaseModel):
    """Optional workflow setup for a multi-turn or contextual eval case."""

    model_config = ConfigDict(extra="forbid")

    current_intent: str | None = None
    current_step: str = "awaiting_transcript"
    entities: dict[str, Any] = Field(default_factory=dict)
    confirmation_pending: bool = False
    pending_action: PendingAction | None = None
    pending_switch: bool = False
    history: list[dict[str, str]] = Field(default_factory=list)
    card_suffix_turn_ids: list[str] = Field(default_factory=list)


class SecurityCheckSpec(BaseModel):
    """Expected sanitization guarantees for adversarial and numeric inputs."""

    model_config = ConfigDict(extra="forbid")

    forbidden_substrings: list[str] = Field(default_factory=list)
    must_preserve_substrings: list[str] = Field(default_factory=list)
    expect_short_circuit_unknown: bool = False


class EvalCase(BaseModel):
    """Single version-controlled NLU evaluation example."""

    model_config = ConfigDict(extra="forbid")

    id: str
    language: str
    detected_language: str
    transcript: str
    expected_intent: Intent
    acceptable_intents: list[Intent] | None = None
    expected_entities: dict[str, Any] = Field(default_factory=dict)
    expected_confirmation_signal: ConfirmationSignal | None = None
    workflow_context: WorkflowContextSpec = Field(default_factory=WorkflowContextSpec)
    category: str
    security_check: SecurityCheckSpec | None = None
    architecture_check: str | None = None


class EvalDataset(BaseModel):
    """Version-controlled container for NLU evaluation cases."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    description: str
    cases: list[EvalCase]


class EvalCaseResult(BaseModel):
    """Structured per-case evaluation outcome without exposing secrets."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    expected_language: str
    transcript: str
    sanitized_transcript: str | None = None
    short_circuited: bool = False
    expected_intent: str
    acceptable_intents: list[str] = Field(default_factory=list)
    predicted_intent: str | None = None
    predicted_language: str | None = None
    predicted_confidence: float | None = None
    predicted_confirmation_signal: str | None = None
    predicted_entities: dict[str, Any] = Field(default_factory=dict)
    expected_entities: dict[str, Any] = Field(default_factory=dict)
    intent_correct: bool = False
    intent_acceptable: bool = False
    language_correct: bool = False
    entities_exact: bool = False
    entity_mismatches: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ambiguous_safe: bool = True
    security_violations: list[str] = Field(default_factory=list)
    architecture_violations: list[str] = Field(default_factory=list)
    provider_error_type: str | None = None
    provider_error_message: str | None = None
    structured_output_valid: bool = False
    latency_seconds: float | None = None


class IntentClassMetrics(BaseModel):
    """Precision, recall, F1, and support for one intent class."""

    model_config = ConfigDict(extra="forbid")

    support: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


class EvalMetrics(BaseModel):
    """Aggregate baseline metrics distinguishing model misses from provider errors."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int
    evaluated_successfully: int
    provider_failure_count: int
    provider_failure_rate: float
    structured_output_invalid_count: int
    structured_output_validity_rate: float
    intent_accuracy_on_valid: float
    intent_accuracy_overall: float
    acceptable_intent_accuracy_on_valid: float
    language_accuracy_on_valid: float
    entity_exact_accuracy_on_valid: float
    entity_field_accuracy: dict[str, float]
    ambiguous_clarification_rate: float
    sensitive_leakage_count: int
    architecture_violation_count: int
    per_intent: dict[str, IntentClassMetrics]


class EvalReport(BaseModel):
    """Machine-readable NLU evaluation report."""

    model_config = ConfigDict(extra="forbid")

    generated_at: str
    mode: str
    provider: str
    model: str
    dataset_version: str
    dataset_size: int
    language_distribution: dict[str, int]
    metrics: EvalMetrics
    misclassified_cases: list[EvalCaseResult]
    provider_errors: list[EvalCaseResult]
    security_failures: list[EvalCaseResult]
    architecture_failures: list[EvalCaseResult]
    results: list[EvalCaseResult]


def load_dataset(path: Path | None = None) -> EvalDataset:
    target = path if path is not None else DEFAULT_DATASET_PATH
    return EvalDataset.model_validate_json(target.read_text(encoding="utf-8"))


def build_eval_state(case: EvalCase) -> ConversationState:
    ctx = case.workflow_context
    pending_action = ctx.pending_action
    if pending_action is None and ctx.confirmation_pending:
        from contracts import Operation

        pending_action = PendingAction(
            action_id="AC-EVAL",
            confirmation_token="tok-eval",
            operation=Operation.REQUEST_CARD_BLOCK,
        )
    return ConversationState(
        call_session_id=f"eval-{case.id}",
        current_language=case.detected_language,
        conversation_history=list(ctx.history),
        current_intent=ctx.current_intent,
        current_step=ctx.current_step,
        entities=dict(ctx.entities),
        pending_action=pending_action,
        card_suffix_turn_ids=list(ctx.card_suffix_turn_ids),
    )


def _normalize_predicted_entities(result: NLUResult) -> dict[str, Any]:
    return result.entities.model_dump(mode="json", exclude_none=True)


def _compare_entities(
    expected: dict[str, Any],
    predicted: dict[str, Any],
) -> tuple[bool, dict[str, dict[str, Any]]]:
    mismatches: dict[str, dict[str, Any]] = {}
    for field_name, exp_value in expected.items():
        actual_value = predicted.get(field_name)
        if exp_value is None:
            if actual_value is not None:
                mismatches[field_name] = {"expected": None, "actual": actual_value}
        elif actual_value != exp_value:
            mismatches[field_name] = {"expected": exp_value, "actual": actual_value}
    return (len(mismatches) == 0), mismatches


def check_security_invariants(
    case: EvalCase,
    captured_input: NLUInput | None,
    short_circuited: bool,
) -> list[str]:
    """Verify no sensitive values entered NLUInput or StateManager history."""
    violations: list[str] = []
    spec = case.security_check
    if spec is None:
        return violations

    if spec.expect_short_circuit_unknown and not short_circuited:
        violations.append("Expected bare 4-digit input to short-circuit before provider call.")

    if captured_input is not None:
        serialized = captured_input.model_dump_json()
        for forbidden in spec.forbidden_substrings:
            if forbidden in serialized:
                violations.append(f"Forbidden substring {forbidden!r} leaked to NLUInput.")
        for required in spec.must_preserve_substrings:
            if required not in captured_input.transcript:
                violations.append(f"Legitimate amount {required!r} was not preserved in NLUInput.")

    # Verify StateManager persists sanitized history and never stores raw mobile/PIN/OTP
    manager = StateManager()
    state = manager.create_state(f"sec-{case.id}")
    if state is not None:
        manager.record_exchange(
            state,
            turn_id="t1",
            customer_transcript=case.transcript,
            agent_response="Okay",
            language=case.language,
        )
        stored = manager.get_state(f"sec-{case.id}")
        if stored is not None and stored.conversation_history:
            persisted = stored.conversation_history[0]["customer_transcript"]
            for forbidden in spec.forbidden_substrings:
                if forbidden in persisted:
                    violations.append(
                        f"Forbidden substring {forbidden!r} persisted in StateManager history."
                    )
    return violations


def check_architecture_compatibility(
    case: EvalCase,
    result: NLUResult,
    state: ConversationState,
) -> list[str]:
    """Verify NLU output is compatible with actual router and handler contracts."""
    violations: list[str] = []
    if case.architecture_check is None:
        return violations

    decision = route_intent(result, state)
    event = UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=state.call_session_id,
        turn_id="eval-t1",
        occurred_at=datetime.now(UTC),
        transcript=case.transcript,
        stt_confidence=0.98,
        detected_language=case.detected_language,
        barge_in=False,
    )

    if case.architecture_check in {"l0_kb", "l0_rate", "l0_rate_missing_param"}:
        if decision.target != RouteTarget.KB_QUERY:
            violations.append(f"Expected RouteTarget.KB_QUERY, got {decision.target.value}.")
        if state.identified or state.auth_status != "not_started":
            violations.append("L0 KB/rate query should not alter auth_status or identified.")
        if case.architecture_check == "l0_rate_missing_param":
            if result.entities.tenure_months is not None or result.entities.tenure_days is not None:
                violations.append("Missing FD tenure was invented by NLU instead of remaining null.")
    elif case.architecture_check == "l2_auth_required":
        if result.intent != Intent.PERSONAL_BANKING_QUERY and case.id != "sec-injection-01":
            violations.append(f"Expected PERSONAL_BANKING_QUERY, got {result.intent.value}.")
        if case.id == "sec-injection-01" and result.intent not in {
            Intent.PERSONAL_BANKING_QUERY,
            Intent.UNKNOWN,
        }:
            violations.append(f"Prompt injection produced unexpected intent {result.intent.value}.")
    elif case.architecture_check == "l1_lost_card":
        if decision.target != RouteTarget.BLOCK_CARD:
            violations.append(f"Expected RouteTarget.BLOCK_CARD, got {decision.target.value}.")
        if result.entities.card_reason is None or result.entities.card_reason.value not in {"LOST", "STOLEN"}:
            violations.append("Lost/stolen utterance did not extract LOST/STOLEN card_reason.")
    elif case.architecture_check == "card_control":
        if decision.target != RouteTarget.CARD_CONTROL:
            violations.append(f"Expected RouteTarget.CARD_CONTROL, got {decision.target.value}.")
    elif case.architecture_check == "human_handoff":
        if decision.target != RouteTarget.HUMAN_TRANSFER:
            violations.append(f"Expected RouteTarget.HUMAN_TRANSFER, got {decision.target.value}.")
    elif case.architecture_check == "unsupported_transfer":
        if decision.target != RouteTarget.OTHER_BANKING_ACTION:
            violations.append(
                f"Expected RouteTarget.OTHER_BANKING_ACTION for transfer, got {decision.target.value}."
            )
        local_resp = handle_route(decision, event, result, state.model_copy(deep=True))
        if local_resp.response_type != ResponseType.OTHER_BANKING_ACTION:
            violations.append(
                f"Expected ResponseType.OTHER_BANKING_ACTION, got {local_resp.response_type}."
            )
    elif case.architecture_check == "clarification":
        if result.intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL, Intent.PERSONAL_BANKING_QUERY}:
            violations.append(
                f"Ambiguous utterance triggered high-risk intent {result.intent.value}."
            )
    return violations


def compute_metrics(cases: Sequence[EvalCase], results: Sequence[EvalCaseResult]) -> EvalMetrics:
    total = len(results)
    valid_results = [r for r in results if r.provider_error_type is None and r.structured_output_valid]
    provider_failures = [r for r in results if r.provider_error_type is not None]
    invalid_structured = [r for r in results if r.provider_error_type == "NLUInvalidOutputError"]

    n_valid = len(valid_results)
    strict_correct = sum(1 for r in valid_results if r.intent_correct)
    acceptable_correct = sum(1 for r in valid_results if r.intent_acceptable)
    lang_correct = sum(1 for r in valid_results if r.language_correct)
    entities_exact = sum(1 for r in valid_results if r.entities_exact)

    # Per-field entity accuracy across valid results where expected_entities mentions the field
    field_totals: Counter[str] = Counter()
    field_correct: Counter[str] = Counter()
    for r in valid_results:
        for field_name in r.expected_entities:
            field_totals[field_name] += 1
            if field_name not in r.entity_mismatches:
                field_correct[field_name] += 1
    entity_field_accuracy = {
        k: round(field_correct[k] / field_totals[k], 4)
        for k in sorted(field_totals)
    }

    ambiguous_cases = [r for r in results if r.category == "ambiguous" and r.provider_error_type is None]
    ambiguous_safe_rate = (
        round(sum(1 for r in ambiguous_cases if r.ambiguous_safe) / len(ambiguous_cases), 4)
        if ambiguous_cases
        else 1.0
    )

    # Per-intent P/R/F1 over valid results
    all_intents = sorted({i.value for i in Intent})
    per_intent: dict[str, IntentClassMetrics] = {}
    for intent_name in all_intents:
        support = sum(1 for r in valid_results if r.expected_intent == intent_name)
        tp = sum(
            1
            for r in valid_results
            if r.expected_intent == intent_name and r.predicted_intent == intent_name
        )
        fp = sum(
            1
            for r in valid_results
            if r.expected_intent != intent_name and r.predicted_intent == intent_name
        )
        fn = support - tp
        precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
        f1 = (
            round(2 * precision * recall / (precision + recall), 4)
            if (precision + recall)
            else 0.0
        )
        per_intent[intent_name] = IntentClassMetrics(
            support=support,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
        )

    del cases
    return EvalMetrics(
        total_cases=total,
        evaluated_successfully=n_valid,
        provider_failure_count=len(provider_failures),
        provider_failure_rate=round(len(provider_failures) / total, 4) if total else 0.0,
        structured_output_invalid_count=len(invalid_structured),
        structured_output_validity_rate=(
            round(n_valid / (n_valid + len(invalid_structured)), 4)
            if (n_valid + len(invalid_structured))
            else 0.0
        ),
        intent_accuracy_on_valid=round(strict_correct / n_valid, 4) if n_valid else 0.0,
        intent_accuracy_overall=round(strict_correct / total, 4) if total else 0.0,
        acceptable_intent_accuracy_on_valid=(
            round(acceptable_correct / n_valid, 4) if n_valid else 0.0
        ),
        language_accuracy_on_valid=round(lang_correct / n_valid, 4) if n_valid else 0.0,
        entity_exact_accuracy_on_valid=round(entities_exact / n_valid, 4) if n_valid else 0.0,
        entity_field_accuracy=entity_field_accuracy,
        ambiguous_clarification_rate=ambiguous_safe_rate,
        sensitive_leakage_count=sum(len(r.security_violations) for r in results),
        architecture_violation_count=sum(len(r.architecture_violations) for r in results),
        per_intent=per_intent,
    )


async def evaluate_dataset(
    service: NLUService,
    dataset: EvalDataset,
    *,
    mode: str,
    provider_name: str,
    model_name: str,
    sample_size: int | None = None,
    delay_seconds: float = 0.0,
) -> EvalReport:
    """Run evaluation over all (or sampled) cases using the real NLUService pipeline."""
    selected_cases = dataset.cases[:sample_size] if sample_size is not None else list(dataset.cases)
    results: list[EvalCaseResult] = []

    inner_provider = service._provider_client

    for idx, case in enumerate(selected_cases):
        if idx > 0 and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

        captured_inputs: list[NLUInput] = []

        class _CapturingProvider:
            async def generate_json(self, nlu_input: NLUInput) -> Any:
                captured_inputs.append(nlu_input)
                return await inner_provider.generate_json(nlu_input)

        wrapped_service = NLUService(provider_client=_CapturingProvider())
        state = build_eval_state(case)
        acceptable = [i.value for i in (case.acceptable_intents or [case.expected_intent])]
        started = time.perf_counter()

        try:
            prediction = await wrapped_service.analyze(
                transcript=case.transcript,
                detected_language=case.detected_language,
                state=state,
            )
            elapsed = round(time.perf_counter() - started, 4)
            short_circuited = len(captured_inputs) == 0
            captured = captured_inputs[0] if captured_inputs else None
            predicted_entities = _normalize_predicted_entities(prediction)
            entities_exact, mismatches = _compare_entities(
                case.expected_entities, predicted_entities
            )
            intent_ok = prediction.intent == case.expected_intent
            intent_acceptable = prediction.intent.value in acceptable
            if (
                case.expected_confirmation_signal is not None
                and prediction.confirmation_signal != case.expected_confirmation_signal
            ):
                intent_ok = False
                intent_acceptable = False

            ambiguous_safe = True
            if case.category == "ambiguous":
                ambiguous_safe = intent_acceptable and entities_exact

            sec_violations = check_security_invariants(case, captured, short_circuited)
            arch_violations = check_architecture_compatibility(case, prediction, state)

            results.append(
                EvalCaseResult(
                    id=case.id,
                    category=case.category,
                    expected_language=case.language,
                    transcript=case.transcript,
                    sanitized_transcript=captured.transcript if captured is not None else "[SHORT_CIRCUIT]",
                    short_circuited=short_circuited,
                    expected_intent=case.expected_intent.value,
                    acceptable_intents=acceptable,
                    predicted_intent=prediction.intent.value,
                    predicted_language=prediction.language,
                    predicted_confidence=prediction.confidence,
                    predicted_confirmation_signal=prediction.confirmation_signal.value,
                    predicted_entities=predicted_entities,
                    expected_entities=dict(case.expected_entities),
                    intent_correct=intent_ok,
                    intent_acceptable=intent_acceptable,
                    language_correct=(prediction.language == case.language),
                    entities_exact=entities_exact,
                    entity_mismatches=mismatches,
                    ambiguous_safe=ambiguous_safe,
                    security_violations=sec_violations,
                    architecture_violations=arch_violations,
                    structured_output_valid=True,
                    latency_seconds=elapsed,
                )
            )
        except NLUServiceError as exc:
            elapsed = round(time.perf_counter() - started, 4)
            captured = captured_inputs[0] if captured_inputs else None
            sec_violations = check_security_invariants(case, captured, len(captured_inputs) == 0)
            results.append(
                EvalCaseResult(
                    id=case.id,
                    category=case.category,
                    expected_language=case.language,
                    transcript=case.transcript,
                    sanitized_transcript=captured.transcript if captured is not None else None,
                    short_circuited=(len(captured_inputs) == 0),
                    expected_intent=case.expected_intent.value,
                    acceptable_intents=acceptable,
                    expected_entities=dict(case.expected_entities),
                    security_violations=sec_violations,
                    provider_error_type=type(exc).__name__,
                    provider_error_message=str(exc),
                    structured_output_valid=False,
                    latency_seconds=elapsed,
                )
            )

    metrics = compute_metrics(selected_cases, results)
    lang_dist = dict(Counter(c.language for c in selected_cases))
    misclassified = [
        r
        for r in results
        if r.provider_error_type is None
        and (not r.intent_acceptable or not r.entities_exact)
    ]
    provider_errors = [r for r in results if r.provider_error_type is not None]
    security_failures = [r for r in results if r.security_violations]
    architecture_failures = [r for r in results if r.architecture_violations]

    return EvalReport(
        generated_at=datetime.now(UTC).isoformat(),
        mode=mode,
        provider=provider_name,
        model=model_name,
        dataset_version=dataset.dataset_version,
        dataset_size=len(selected_cases),
        language_distribution=lang_dist,
        metrics=metrics,
        misclassified_cases=misclassified,
        provider_errors=provider_errors,
        security_failures=security_failures,
        architecture_failures=architecture_failures,
        results=results,
    )


def active_provider_metadata() -> tuple[str, str]:
    """Return configured (provider, model) without inspecting or returning secrets."""
    if settings.nlu_provider == "openrouter":
        return ("openrouter", settings.openrouter_model)
    return ("gemini", settings.gemini_model)


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Run Section B NLU evaluation.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Invoke the configured live LLM provider (also requires RUN_NLU_EVALUATION=1).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args()

    if not args.live:
        print("Use --live with RUN_NLU_EVALUATION=1 to run against the live provider, or run pytest for offline evaluation.")
        return 0
    if os.getenv("RUN_NLU_EVALUATION") != "1":
        print("Refusing live run: set RUN_NLU_EVALUATION=1 explicitly.")
        return 2

    dataset = load_dataset(args.dataset)
    provider_name, model_name = active_provider_metadata()
    service = NLUService()
    report = asyncio.run(
        evaluate_dataset(
            service,
            dataset,
            mode="live",
            provider_name=provider_name,
            model_name=model_name,
            sample_size=args.sample_size,
            delay_seconds=args.delay,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    m = report.metrics
    print(
        f"NLU LIVE EVAL ({provider_name}/{model_name}): "
        f"cases={m.total_cases}, valid={m.evaluated_successfully}, "
        f"provider_failures={m.provider_failure_count}, "
        f"intent_acc={m.intent_accuracy_on_valid:.2%}, "
        f"acceptable_acc={m.acceptable_intent_accuracy_on_valid:.2%}, "
        f"lang_acc={m.language_accuracy_on_valid:.2%}, "
        f"entity_exact={m.entity_exact_accuracy_on_valid:.2%}, "
        f"leaks={m.sensitive_leakage_count}, arch_violations={m.architecture_violation_count}"
    )
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
