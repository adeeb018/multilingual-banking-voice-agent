"""Build safe NLU context, call Gemini/OpenRouter, and validate structured results."""

import json

from pydantic import ValidationError

from app.nlu.errors import NLUInvalidOutputError
from app.nlu.provider import NLUProvider
from app.nlu.provider_factory import create_nlu_provider
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    NLUWorkflowContext,
    Sentiment,
)
from app.sanitization import is_ambiguous_four_digit_input, sanitize_text
from app.state.conversation_state import ConversationState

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
            or intent_value is None
            or current_step in _INACTIVE_STEPS
        )

    return sanitize_text(
        text,
        allow_explicit_card_suffix=allow_explicit_card_suffix,
        preserve_amounts=True,
    )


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
                comparison_set=list(state.dialogue_context.comparison_set[:5]),
                pending_clarification=state.pending_clarification_product is not None,
                pending_escalation=state.pending_escalation,
            ),
        )

        try:
            raw_result = await self._provider_client.generate_json(nlu_input)
            if isinstance(raw_result, NLUResult):
                return raw_result
            if isinstance(raw_result, dict):
                return NLUResult.model_validate(raw_result)
            if not isinstance(raw_result, str) or not raw_result.strip():
                raise NLUInvalidOutputError("NLU provider returned empty output.")
            return NLUResult.model_validate_json(raw_result)
        except NLUInvalidOutputError:
            raise
        except (ValidationError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise NLUInvalidOutputError(
                "NLU provider output does not match the NLU schema."
            ) from exc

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
