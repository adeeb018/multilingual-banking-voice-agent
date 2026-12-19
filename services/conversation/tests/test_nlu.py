"""Offline tests for schema validation, safe context, and Gemini failures."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from contracts import Operation
from pydantic import ValidationError

from app.nlu.errors import (
    NLUConfigurationError,
    NLUInvalidOutputError,
    NLUNetworkError,
    NLURateLimitError,
    NLUTimeoutError,
)
from app.nlu.gemini_client import GeminiClient
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    Sentiment,
)
from app.nlu.service import NLUService, _sanitize_for_model
from app.state.conversation_state import ConversationState, PendingAction, PendingWorkflowSwitch


def make_result(
    intent: Intent,
    *,
    language: str = "en",
    entities: NLUEntities | None = None,
    confirmation: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> dict[str, Any]:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.93,
        confirmation_signal=confirmation,
    ).model_dump(mode="json")


class FakeGemini:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.last_input: NLUInput | None = None

    async def generate_json(self, nlu_input: NLUInput) -> Any:
        self.last_input = nlu_input
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.mark.parametrize(
    ("transcript", "detected_language", "result"),
    [
        ("Hello, how are you?", "en", make_result(Intent.GREETING)),
        (
            "I want to block my debit card",
            "en",
            make_result(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type="DEBIT"),
            ),
        ),
        (
            "What is my account balance?",
            "en",
            make_result(Intent.PERSONAL_BANKING_QUERY),
        ),
        ("എന്റെ ബാലൻസ് എത്രയാണ്?", "ml", make_result(Intent.PERSONAL_BANKING_QUERY, language="ml")),
        ("Mera balance check karna hai", "hi-en", make_result(Intent.PERSONAL_BANKING_QUERY, language="hi-en")),
    ],
)
def test_common_multilingual_classifications(
    transcript: str,
    detected_language: str,
    result: dict[str, Any],
) -> None:
    service = NLUService(FakeGemini(json.dumps(result)))

    nlu_result = asyncio.run(
        service.analyze(
            transcript,
            detected_language,
            ConversationState(call_session_id="call-1"),
        )
    )

    assert nlu_result.intent.value == result["intent"]
    assert nlu_result.language == result["language"]


def test_context_dependent_card_selection_extracts_last_four() -> None:
    fake = FakeGemini(
        json.dumps(
            make_result(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type="DEBIT", card_last4="4821"),
            )
        )
    )
    service = NLUService(fake)
    state = ConversationState(
        call_session_id="call-1",
        current_step="selecting_card",
        current_intent="BLOCK_CARD",
        conversation_history=[
            {
                "turn_id": "t1",
                "customer_transcript": "I want to block my debit card",
                "agent_response": "Which debit card?",
                "language": "en",
            }
        ],
    )

    result = asyncio.run(service.analyze("The one ending in 4821", "en", state))

    assert result.intent == Intent.BLOCK_CARD
    assert result.entities.card_last4 == "4821"
    assert fake.last_input is not None
    assert fake.last_input.workflow_context.current_intent == "BLOCK_CARD"
    assert fake.last_input.workflow_context.current_step == "selecting_card"
    assert fake.last_input.conversation_history[0]["turn_id"] == "t1"


def test_yes_and_no_are_signals_not_authorization() -> None:
    for signal in (ConfirmationSignal.YES, ConfirmationSignal.NO):
        service = NLUService(
            FakeGemini(json.dumps(make_result(Intent.CONFIRMATION, confirmation=signal)))
        )
        result = asyncio.run(
            service.analyze(
                "Yes" if signal == ConfirmationSignal.YES else "No",
                "en",
                ConversationState(
                    call_session_id="call-1",
                    current_step="confirmation",
                    current_intent="BLOCK_CARD",
                    pending_action=PendingAction(
                        action_id="AC-1",
                        confirmation_token="tok-1",
                        operation=Operation.REQUEST_CARD_BLOCK,
                    ),
                ),
            )
        )
        assert result.intent == Intent.CONFIRMATION
        assert result.confirmation_signal == signal


def test_unknown_intent_and_missing_entities_are_valid() -> None:
    service = NLUService(FakeGemini(json.dumps(make_result(Intent.UNKNOWN))))

    result = asyncio.run(
        service.analyze(
            "That thing from before",
            "en",
            ConversationState(call_session_id="call-1"),
        )
    )

    assert result.intent == Intent.UNKNOWN
    assert result.entities.card_type is None
    assert result.entities.account_type is None
    assert result.entities.amount is None
    assert result.entities.currency is None
    assert result.confirmation_signal == ConfirmationSignal.NOT_APPLICABLE


def test_nlu_input_redacts_secrets_and_full_card_numbers_but_keeps_last_four() -> None:
    fake = FakeGemini(json.dumps(make_result(Intent.BLOCK_CARD)))
    service = NLUService(fake)
    state = ConversationState(
        call_session_id="call-1",
        conversation_history=[
            {
                "turn_id": "t1",
                "customer_transcript": "My OTP is 123456 and card 4111 1111 1111 1111",
                "agent_response": "",
                "language": "en",
            }
        ],
    )

    asyncio.run(
        service.analyze(
            "My CVV is 123, OTP code is 5678, 9876 is my PIN; "
            "use card ending in 4821, full number 4111111111111111, "
            "API key: abcdefghijklmnop, Google key AIza123456789012345678901234567890123",
            "en",
            state,
        )
    )

    assert fake.last_input is not None
    assert "123" not in fake.last_input.transcript
    assert "5678" not in fake.last_input.transcript
    assert "9876" not in fake.last_input.transcript
    assert "4111111111111111" not in fake.last_input.transcript
    assert "abcdefghijklmnop" not in fake.last_input.transcript
    assert "AIza123456789012345678901234567890123" not in fake.last_input.transcript
    assert "4821" in fake.last_input.transcript
    safe_history = fake.last_input.conversation_history[0]["customer_transcript"]
    assert "123456" not in safe_history
    assert "4111 1111 1111 1111" not in safe_history


def test_invalid_model_output_raises_controlled_error() -> None:
    service = NLUService(FakeGemini('{"intent":"NOT_AN_INTENT"}'))

    with pytest.raises(NLUInvalidOutputError):
        asyncio.run(
            service.analyze(
                "Hello",
                "en",
                ConversationState(call_session_id="call-1"),
            )
        )


def test_incomplete_model_output_raises_controlled_error() -> None:
    service = NLUService(FakeGemini('{"intent":"GREETING"}'))

    with pytest.raises(NLUInvalidOutputError):
        asyncio.run(
            service.analyze(
                "Hello",
                "en",
                ConversationState(call_session_id="call-1"),
            )
        )


def test_nlu_result_rejects_out_of_range_confidence() -> None:
    with pytest.raises(ValidationError):
        NLUResult.model_validate(
            {
                "intent": "GREETING",
                "entities": {},
                "language": "en",
                "sentiment": "POSITIVE",
                "confidence": 1.5,
                "confirmation_signal": "NOT_APPLICABLE",
            }
        )


def test_no_api_key_is_a_controlled_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiClient(api_key="")

    with pytest.raises(NLUConfigurationError):
        asyncio.run(
            client.generate_json(
                NLUInput(
                    transcript="Hello",
                    detected_language="en",
                    workflow_context={"current_step": "awaiting_transcript"},
                )
            )
        )


class FakeModels:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        raise self.error


class RateLimitError(Exception):
    status_code = 429


class AuthenticationError(Exception):
    status_code = 401


@pytest.mark.parametrize(
    ("error", "expected_error"),
    [
        (TimeoutError("late"), NLUTimeoutError),
        (RateLimitError("quota exceeded"), NLURateLimitError),
        (ConnectionError("offline"), NLUNetworkError),
        (AuthenticationError("invalid API key: test-key"), NLUNetworkError),
    ],
)
def test_gemini_timeout_and_api_errors_are_controlled(
    error: Exception,
    expected_error: type[Exception],
) -> None:
    models = FakeModels(error)
    client = GeminiClient(
        api_key="test-key",
        sdk_client=SimpleNamespace(
            aio=SimpleNamespace(models=models),
        ),
    )
    nlu_input = NLUInput(
        transcript="Hello",
        detected_language="en",
        workflow_context={"current_step": "awaiting_transcript"},
    )

    with pytest.raises(expected_error) as caught:
        asyncio.run(client.generate_json(nlu_input))
    assert "test-key" not in str(caught.value)

    if models.calls:
        config = models.calls[0]["config"]
        assert config.response_schema is NLUResult
        assert config.response_mime_type == "application/json"
        assert config.http_options.timeout > 0


def test_pending_switch_context_is_passed_to_nlu() -> None:
    fake = FakeGemini(json.dumps(make_result(Intent.CONFIRMATION, confirmation=ConfirmationSignal.YES)))
    service = NLUService(fake)
    state = ConversationState(
        call_session_id="call-1",
        current_intent="BLOCK_CARD",
        current_step="awaiting_workflow_switch_confirmation",
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.PERSONAL_BANKING_QUERY,
            previous_intent=Intent.BLOCK_CARD,
            previous_step="selecting_card",
            previous_entities={"card_type": "DEBIT"},
        ),
    )

    asyncio.run(service.analyze("Yes", "en", state))

    assert fake.last_input is not None
    assert fake.last_input.workflow_context.pending_switch is True
    assert fake.last_input.workflow_context.proposed_switch_intent == "PERSONAL_BANKING_QUERY"
    assert fake.last_input.workflow_context.current_intent == "BLOCK_CARD"


@pytest.mark.parametrize("ambiguous_digits", ["1234", "4821", " 1234 "])
def test_ambiguous_bare_four_digits_are_redacted_even_while_selecting_card(
    ambiguous_digits: str,
) -> None:
    assert _sanitize_for_model(
        ambiguous_digits,
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    ) == "[REDACTED]"


@pytest.mark.parametrize(
    ("phrase", "expected_suffix"),
    [
        ("The one ending in 4821", "4821"),
        ("last four digits are 1234", "1234"),
        ("4821 wala debit card", "4821"),
        ("Aakhri 4 digit 4821 hai", "4821"),
        ("अंतिम चार अंक 4821 वाला कार्ड", "4821"),
        ("അവസാന നാല് അക്കം 4821 കാർഡ്", "4821"),
    ],
)
def test_explicit_multilingual_card_suffix_is_preserved_while_selecting_card(
    phrase: str,
    expected_suffix: str,
) -> None:
    sanitized = _sanitize_for_model(
        phrase,
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    assert expected_suffix in sanitized


@pytest.mark.parametrize(
    ("text", "current_intent", "current_step"),
    [
        ("1234", None, "awaiting_transcript"),
        ("1234", "PERSONAL_BANKING_QUERY", "awaiting_intent_routing"),
        ("1234", "BLOCK_CARD", "awaiting_confirmation"),
        ("1234", "BLOCK_CARD", "awaiting_intent_routing"),
    ],
)
def test_standalone_four_digits_are_redacted_outside_card_selection(
    text: str,
    current_intent: str | None,
    current_step: str,
) -> None:
    assert _sanitize_for_model(
        text,
        current_intent=current_intent,
        current_step=current_step,
    ) == "[REDACTED]"


def test_full_card_pin_and_otp_values_remain_redacted() -> None:
    assert "4111111111111111" not in _sanitize_for_model(
        "4111111111111111",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    assert "1234" not in _sanitize_for_model(
        "My PIN is 1234",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    assert "5678" not in _sanitize_for_model(
        "My OTP is 5678",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )
    assert "321" not in _sanitize_for_model(
        "My CVV is 321",
        current_intent="BLOCK_CARD",
        current_step="selecting_card",
    )


def test_ambiguous_four_digit_input_is_not_forwarded_to_nlu_in_card_selection() -> None:
    fake = FakeGemini(
        json.dumps(make_result(Intent.BLOCK_CARD, entities=NLUEntities(card_last4="1234")))
    )
    service = NLUService(fake)
    state = ConversationState(
        call_session_id="call-1",
        current_step="selecting_card",
        current_intent="BLOCK_CARD",
    )

    result = asyncio.run(service.analyze("  1234  ", "en", state))

    assert result.intent == Intent.UNKNOWN
    assert result.entities.card_last4 is None
    assert fake.last_input is None


def test_explicit_card_suffix_history_is_preserved_only_for_block_card_turns() -> None:
    fake = FakeGemini(json.dumps(make_result(Intent.BLOCK_CARD)))
    service = NLUService(fake)
    history = [
        {
            "turn_id": "turn-other",
            "customer_transcript": "ending in 9999",
            "agent_response": "Okay.",
            "language": "en",
        },
        {
            "turn_id": "turn-card",
            "customer_transcript": "The one ending in 1234",
            "agent_response": "Which card do you mean?",
            "language": "en",
        },
    ]

    selecting_state = ConversationState(
        call_session_id="call-1",
        current_step="selecting_card",
        current_intent="BLOCK_CARD",
        conversation_history=history,
        card_suffix_turn_ids=["turn-card"],
    )
    asyncio.run(service.analyze("Continue", "en", selecting_state))
    assert fake.last_input is not None
    # Per-turn policy: unrelated past turn stays redacted even while BLOCK_CARD is active.
    assert fake.last_input.conversation_history[0]["customer_transcript"] == "ending in [REDACTED]"
    assert fake.last_input.conversation_history[1]["customer_transcript"] == "The one ending in 1234"

    other_state = ConversationState(
        call_session_id="call-1",
        current_step="awaiting_intent_routing",
        current_intent="PERSONAL_BANKING_QUERY",
        conversation_history=history,
        card_suffix_turn_ids=["turn-card"],
    )
    asyncio.run(service.analyze("Continue", "en", other_state))
    assert fake.last_input is not None
    assert fake.last_input.conversation_history[1]["customer_transcript"] == "The one ending in [REDACTED]"


@pytest.mark.parametrize(
    ("transcript", "expected_fragment"),
    [
        ("Send 500 rupees", "500"),
        ("Transfer 2000 INR", "2000"),
        ("What about ₹25,000 fixed deposit?", "₹25,000"),
        ("Mere dost ko 2000 bhejo", "2000"),
        ("मुझे 25000 रुपये भेजने हैं", "25000"),
        ("എനിക്ക് 2000 രൂപ അയയ്ക്കണം", "2000"),
    ],
)
def test_legitimate_financial_amounts_reach_nlu(
    transcript: str,
    expected_fragment: str,
) -> None:
    fake = FakeGemini(json.dumps(make_result(Intent.OTHER_BANKING_ACTION)))
    service = NLUService(fake)

    asyncio.run(service.analyze(transcript, "en", ConversationState(call_session_id="call-1")))

    assert fake.last_input is not None
    assert expected_fragment in fake.last_input.transcript


@pytest.mark.parametrize(
    ("transcript", "secret_token"),
    [
        ("My password is mySecretPass99", "mySecretPass99"),
        ("My secret key is sk_proj_abcdefGhIjKlMn", "sk_proj_abcdefGhIjKlMn"),
        ("OPENROUTER_API_KEY=abcdefGhIjKlMnOp", "abcdefGhIjKlMnOp"),
        ("My account number is 123456789012", "123456789012"),
        ("Mera ATM pin 9876 hai", "9876"),
        ("मेरा पिन 12 है", "12"),
        ("मेरा ओटीपी 654321 है", "654321"),
        ("എന്റെ പിൻ 4321 ആണ്", "4321"),
        ("എന്റെ ഒടിപി 456789 ആണ്", "456789"),
        ("എന്റെ പാസ്‌വേഡ് secret123 ആണ്", "secret123"),
    ],
)
def test_multilingual_credentials_and_secrets_never_reach_nlu_provider(
    transcript: str,
    secret_token: str,
) -> None:
    fake = FakeGemini(json.dumps(make_result(Intent.UNKNOWN)))
    service = NLUService(fake)

    asyncio.run(
        service.analyze(
            transcript,
            "en",
            ConversationState(
                call_session_id="call-1",
                current_intent="BLOCK_CARD",
                current_step="selecting_card",
            ),
        )
    )

    assert fake.last_input is not None
    assert secret_token not in fake.last_input.transcript
