"""Build safe NLU context, call Gemini/OpenRouter, and validate structured results."""

import asyncio
import json
import time

from pydantic import ValidationError

from app.nlu.errors import NLUInvalidOutputError, NLUTimeoutError
from app.nlu.provider import NLUProvider
from app.nlu.provider_factory import create_nlu_provider
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUOptionSummary,
    NLUResult,
    NLUWorkflowContext,
    SemanticContextHints,
    Sentiment,
)
from app.sanitization import (
    contains_explicit_credential,
    is_ambiguous_four_digit_input,
    redact_mobile_numbers,
    sanitize_text,
)
from app.state.conversation_state import ConversationState
from app.timing import log_stage_timing

_INACTIVE_STEPS = frozenset(
    {
        "awaiting_transcript",
        "awaiting_intent_routing",
        "confirmation_received_pending_section_c",
        "completed",
        "cancelled",
    }
)


def _sanitize_for_model(
    text: str,
    *,
    current_intent: str | Intent | None = None,
    current_step: str | None = None,
    allow_explicit_card_suffix: bool | None = None,
) -> str:
    """Redact credentials, secrets, and ambiguous numbers using the unified policy.

    Bare four-digit numbers are always redacted (even during card selection)
    because they are ambiguous with PINs. Only explicit multilingual card-suffix
    phrases are preserved when card-suffix context applies.
    """
    if allow_explicit_card_suffix is None:
        intent_value = (
            current_intent.value
            if isinstance(current_intent, Intent)
            else current_intent
        )
        allow_explicit_card_suffix = (
            (
                intent_value in {Intent.BLOCK_CARD.value, Intent.CARD_CONTROL.value}
                and current_step != "awaiting_confirmation"
            )
            or (
                intent_value == Intent.PERSONAL_BANKING_QUERY.value
                and current_step == "selecting_account"
            )
            or intent_value is None
            or current_step in _INACTIVE_STEPS
        )

    return sanitize_text(
        text,
        allow_explicit_card_suffix=allow_explicit_card_suffix,
        preserve_amounts=True,
    )


def _sanitize_semantic_text(text: str | None, *, max_length: int) -> str | None:
    if not isinstance(text, str):
        return None
    cleaned = sanitize_text(
        redact_mobile_numbers(text),
        allow_explicit_card_suffix=False,
        preserve_amounts=True,
    ).strip()
    if not cleaned or "[REDACTED]" in cleaned and not cleaned.replace("[REDACTED]", "").strip(" .,;:!?-"):
        return None
    if contains_explicit_credential(cleaned):
        return None
    return cleaned[:max_length].strip() or None


def _sanitize_semantic_hints(semantic: SemanticContextHints | None) -> SemanticContextHints | None:
    if semantic is None:
        return None
    safe_query = _sanitize_semantic_text(semantic.resolved_query, max_length=300)
    safe_english_query = _sanitize_semantic_text(semantic.english_retrieval_query, max_length=300)
    safe_descriptor = _sanitize_semantic_text(semantic.requested_descriptor, max_length=60)
    safe_refs: list[str] = []
    seen_refs: set[str] = set()
    for raw_ref in semantic.referenced_options[:5]:
        cleaned = _sanitize_semantic_text(raw_ref, max_length=80)
        if cleaned and cleaned.lower() not in seen_refs:
            seen_refs.add(cleaned.lower())
            safe_refs.append(cleaned)
    return SemanticContextHints(
        resolved_query=safe_query,
        english_retrieval_query=safe_english_query,
        referenced_options=safe_refs,
        reference_status=semantic.reference_status,
        is_comparison=semantic.is_comparison,
        is_correction=semantic.is_correction,
        is_topic_switch=semantic.is_topic_switch,
        is_rate_query=semantic.is_rate_query,
        frustration_detected=semantic.frustration_detected,
        is_incomplete_fragment=semantic.is_incomplete_fragment,
        requested_descriptor=safe_descriptor,
        is_info_seeking_specialist=semantic.is_info_seeking_specialist,
    )


def _build_option_summaries(state: ConversationState) -> list[NLUOptionSummary]:
    summaries: list[NLUOptionSummary] = []
    for opt in state.dialogue_context.mentioned_options[:6]:
        safe_name = _sanitize_semantic_text(opt.name, max_length=80)
        if not safe_name:
            continue
        safe_descs: list[str] = []
        for desc in opt.descriptors[:8]:
            clean_desc = _sanitize_semantic_text(desc, max_length=32)
            if clean_desc:
                safe_descs.append(clean_desc.lower())
        summaries.append(NLUOptionSummary(name=safe_name, descriptors=safe_descs))
    return summaries


class NLUService:
    """Asynchronous NLU facade; failures are explicit and never fabricated."""

    def __init__(self, provider_client: NLUProvider | None = None) -> None:
        self._provider_client = (
            provider_client if provider_client is not None else create_nlu_provider()
        )

    async def analyze(
        self,
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        """Classify one turn using sanitized transcript and relevant context."""
        if is_ambiguous_four_digit_input(transcript):
            return NLUResult(
                intent=Intent.UNKNOWN,
                entities=NLUEntities(),
                language=detected_language or state.current_language or "en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.0,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )

        nlu_input = NLUInput(
            transcript=_sanitize_for_model(
                transcript,
                current_intent=state.current_intent,
                current_step=state.current_step,
            ),
            detected_language=detected_language,
            conversation_history=self._safe_history(
                state.conversation_history,
                current_intent=state.current_intent,
                card_suffix_turn_ids=state.card_suffix_turn_ids,
            ),
            workflow_context=NLUWorkflowContext(
                current_step=state.current_step,
                current_intent=state.current_intent,
                confirmation_pending=(
                    state.pending_action is not None
                    or state.current_step == "awaiting_confirmation"
                ),
                pending_switch=state.pending_switch is not None,
                proposed_switch_intent=(
                    state.pending_switch.target_intent.value
                    if state.pending_switch is not None
                    else None
                ),
                active_topic=state.dialogue_context.topic or state.current_topic,
                active_product=state.dialogue_context.active_product or state.active_product,
                mentioned_options=(
                    [opt.name for opt in state.dialogue_context.mentioned_options[:6]]
                    if state.dialogue_context.mentioned_options
                    else list(state.recent_options[:6])
                ),
                option_summaries=_build_option_summaries(state),
                comparison_set=list(state.dialogue_context.comparison_set[:5]),
                pending_clarification=state.pending_clarification_product is not None,
                pending_escalation=state.pending_escalation,
            ),
        )

        started = time.perf_counter()
        outcome = "error"
        try:
            raw_result = await self._provider_client.generate_json(nlu_input)
            if isinstance(raw_result, NLUResult):
                validated = raw_result
            elif isinstance(raw_result, dict):
                validated = NLUResult.model_validate(raw_result)
            elif not isinstance(raw_result, str) or not raw_result.strip():
                raise NLUInvalidOutputError("NLU provider returned empty output.")
            else:
                validated = NLUResult.model_validate_json(raw_result)
            outcome = "success"
            if validated.semantic is not None:
                return validated.model_copy(
                    update={"semantic": _sanitize_semantic_hints(validated.semantic)}
                )
            return validated
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except (NLUTimeoutError, TimeoutError):
            outcome = "timeout"
            raise
        except NLUInvalidOutputError:
            outcome = "error"
            raise
        except (ValidationError, json.JSONDecodeError, TypeError, ValueError) as exc:
            outcome = "error"
            raise NLUInvalidOutputError(
                "NLU provider output does not match the NLU schema."
            ) from exc
        finally:
            log_stage_timing(
                stage="nlu_analyze",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                outcome=outcome,
                call_session_id=state.call_session_id,
            )

    @staticmethod
    def _safe_history(
        history: list[dict[str, str]],
        *,
        current_intent: str | Intent | None = None,
        current_step: str | None = None,
        card_suffix_turn_ids: list[str] | None = None,
    ) -> list[dict[str, str]]:
        """Pass at most six exchanges, applying per-turn card-suffix policy."""
        del current_step  # Do not apply the active step indiscriminately to past turns.
        intent_value = (
            current_intent.value
            if isinstance(current_intent, Intent)
            else current_intent
        )
        allowed_turns = set(card_suffix_turn_ids or ())
        safe_history: list[dict[str, str]] = []
        for exchange in history[-6:]:
            turn_id = exchange.get("turn_id")
            allow_suffix = (
                intent_value in {Intent.BLOCK_CARD.value, Intent.CARD_CONTROL.value}
                and isinstance(turn_id, str)
                and turn_id in allowed_turns
            )
            safe_history.append(
                {
                    key: value
                    if key in {"turn_id", "language"}
                    else _sanitize_for_model(
                        value,
                        allow_explicit_card_suffix=allow_suffix,
                    )
                    for key, value in exchange.items()
                }
            )
        return safe_history


nlu_service = NLUService()
