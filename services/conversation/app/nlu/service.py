"""Build safe NLU context, call Gemini, and validate its structured result."""

import json
import re

from pydantic import ValidationError

from app.nlu.errors import NLUInvalidOutputError
from app.nlu.provider import NLUProvider
from app.nlu.provider_factory import create_nlu_provider
from app.nlu.schemas import Intent, NLUInput, NLUResult, NLUWorkflowContext
from app.state.conversation_state import ConversationState

_CREDENTIAL_PATTERN = re.compile(
    r"\b(?:pin|otp|cvv|cvc|security code|one[- ]time (?:password|code)|"
    r"card number|full card number)\b"
    r"\s*(?:(?:code|number|password)\b\s*)?"
    r"(?:is|:|=|of)?\s*(?:\d[\d -]{0,18}\d|\d{1,8})",
    flags=re.IGNORECASE,
)
_CREDENTIAL_AFTER_VALUE_PATTERN = re.compile(
    r"\b(?:\d[\d -]{0,18}\d|\d{1,8})\s*(?:is|as)?\s*"
    r"(?:my\s+)?(?:pin|otp|cvv|cvc)\b",
    flags=re.IGNORECASE,
)
_CARD_SUFFIX_PATTERN = re.compile(
    r"\b(?:ending\s+(?:in|with)|last\s+(?:four|4)\s+(?:digits?\s*)?(?:are|is)?)\s*"
    r"(\d{4})(?![\d -]*\d)",
    flags=re.IGNORECASE,
)
_NUMERIC_SEQUENCE_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){2,18}\d(?!\d)")
_LABELED_SECRET_PATTERN = re.compile(
    r"\b(?:api[\s_-]?key|access token|bearer token|secret)\b"
    r"\s*(?:is|:|=)?\s*[A-Za-z0-9_./+=-]{12,}",
    flags=re.IGNORECASE,
)
_GOOGLE_API_KEY_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_REDACTED = "[REDACTED]"


def _sanitize_for_model(
    text: str,
    *,
    current_intent: str | Intent | None = None,
    current_step: str | None = None,
) -> str:
    """Redact sensitive text, preserving a standalone card suffix only in card selection context."""
    intent_value = (
        current_intent.value
        if isinstance(current_intent, Intent)
        else current_intent
    )
    standalone_card_suffix = re.fullmatch(r"\s*\d{4}\s*", text)
    if (
        standalone_card_suffix
        and intent_value == Intent.BLOCK_CARD.value
        and current_step == "selecting_card"
    ):
        return text.strip()

    text = _CREDENTIAL_PATTERN.sub(_REDACTED, text)
    text = _CREDENTIAL_AFTER_VALUE_PATTERN.sub(_REDACTED, text)
    text = _LABELED_SECRET_PATTERN.sub(_REDACTED, text)
    text = _GOOGLE_API_KEY_PATTERN.sub(_REDACTED, text)

    suffixes: list[str] = []

    def protect_card_suffix(match: re.Match[str]) -> str:
        suffixes.append(match.group(1))
        token = f"CARDSUFFIXTOKEN{chr(65 + len(suffixes) - 1)}"
        return match.group(0).replace(match.group(1), token)

    text = _CARD_SUFFIX_PATTERN.sub(protect_card_suffix, text)
    text = _NUMERIC_SEQUENCE_PATTERN.sub(_REDACTED, text)
    for index, suffix in enumerate(suffixes):
        text = text.replace(f"CARDSUFFIXTOKEN{chr(65 + index)}", suffix)
    return text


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
                current_step=state.current_step,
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
    ) -> list[dict[str, str]]:
        """Pass at most six exchanges, with credentials removed from text."""
        safe_history: list[dict[str, str]] = []
        for exchange in history[-6:]:
            safe_history.append(
                {
                    key: value
                    if key in {"turn_id", "language"}
                    else _sanitize_for_model(
                        value,
                        current_intent=(
                            current_intent
                            if key == "customer_transcript"
                            else None
                        ),
                        current_step=(
                            current_step
                            if key == "customer_transcript"
                            else None
                        ),
                    )
                    for key, value in exchange.items()
                }
            )
        return safe_history


nlu_service = NLUService()
