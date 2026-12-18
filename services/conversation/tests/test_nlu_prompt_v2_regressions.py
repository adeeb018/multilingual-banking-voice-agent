"""Targeted offline regression tests for Phase 2 Prompt v2 improvements."""

import asyncio
from typing import Any

import pytest

from app.nlu.prompts import SYSTEM_INSTRUCTIONS
from app.nlu.schemas import (
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    RateProduct,
    Sentiment,
)
from app.nlu.service import NLUService
from app.router.intent_router import RouteTarget, route_intent
from app.state.conversation_state import ConversationState


def test_prompt_v2_rules_cover_all_identified_baseline_weaknesses() -> None:
    # A. Freeze/block entire card vs card channel controls across 4 languages
    assert "freeze my debit card" in SYSTEM_INSTRUCTIONS.lower()
    assert "मेरा डेबिट कार्ड ब्लॉक या फ्रीज" in SYSTEM_INSTRUCTIONS
    assert "Mera card freeze kar do" in SYSTEM_INSTRUCTIONS
    assert "ഡെബിറ്റ് കാർഡ് ഫ്രീസ് ചെയ്യണം" in SYSTEM_INSTRUCTIONS

    # B & E. Confirmation requires pending context; explicit refusals avoid UNCLEAR
    assert "workflow_context.confirmation_pending == true" in SYSTEM_INSTRUCTIONS
    assert "Block it." in SYSTEM_INSTRUCTIONS
    assert "പता नहीं क्या करना है" in SYSTEM_INSTRUCTIONS or "पता नहीं क्या करना है" in SYSTEM_INSTRUCTIONS
    assert "വേണ്ട" in SYSTEM_INSTRUCTIONS
    assert "Nahi, cancel kar do" in SYSTEM_INSTRUCTIONS

    # C. Exact supported loan_type mappings
    for loan_key in (
        "personal_loan",
        "gold_loan",
        "housing_lap",
        "car_new",
        "educational_loan",
    ):
        assert f'"{loan_key}"' in SYSTEM_INSTRUCTIONS

    # D. Exact tenure_days preservation (90, 180, 365 days) without converting days to months
    assert "tenure_days=90" in SYSTEM_INSTRUCTIONS
    assert "tenure_days=180" in SYSTEM_INSTRUCTIONS
    assert "tenure_days=365" in SYSTEM_INSTRUCTIONS
    assert "never convert days into months" in SYSTEM_INSTRUCTIONS
    assert 'loan_type="personal_loan"' in SYSTEM_INSTRUCTIONS
    assert 'loan_type="gold_loan"' in SYSTEM_INSTRUCTIONS

    # F. Non-rate savings/FD/loan questions keep rate_product=null
    assert "Keep `rate_product=null`" in SYSTEM_INSTRUCTIONS or "keep `rate_product=null`" in SYSTEM_INSTRUCTIONS
    assert "What are the benefits of AU Swadesh Savings Account?" in SYSTEM_INSTRUCTIONS
    assert "What are the benefits of a savings account?" in SYSTEM_INSTRUCTIONS
    assert "What are the benefits of AU Home Loan?" in SYSTEM_INSTRUCTIONS


@pytest.mark.parametrize(
    ("transcript", "language", "expected_intent", "entities_kwargs", "expected_target"),
    [
        (
            "Please freeze my debit card.",
            "en",
            Intent.BLOCK_CARD,
            {"card_type": CardType.DEBIT},
            RouteTarget.BLOCK_CARD,
        ),
        (
            "Tell me NRE fixed deposit rate for 180 days for a senior citizen",
            "en",
            Intent.KB_QUERY,
            {
                "rate_product": RateProduct.NRE_FD,
                "tenure_days": 180,
                "senior_citizen": True,
            },
            RouteTarget.KB_QUERY,
        ),
        (
            "What is the personal loan interest rate?",
            "en",
            Intent.KB_QUERY,
            {"rate_product": RateProduct.LOAN, "loan_type": "personal_loan"},
            RouteTarget.KB_QUERY,
        ),
        (
            "90 days FD interest rate",
            "en",
            Intent.KB_QUERY,
            {"rate_product": RateProduct.FIXED_DEPOSIT, "tenure_days": 90},
            RouteTarget.KB_QUERY,
        ),
        (
            "365 ദിവസത്തെ FD പലിശ",
            "ml",
            Intent.KB_QUERY,
            {"rate_product": RateProduct.FIXED_DEPOSIT, "tenure_days": 365},
            RouteTarget.KB_QUERY,
        ),
        (
            "Gold loan ka rate kitna chal raha hai?",
            "hinglish",
            Intent.KB_QUERY,
            {"rate_product": RateProduct.LOAN, "loan_type": "gold_loan"},
            RouteTarget.KB_QUERY,
        ),
        (
            "पता नहीं क्या करना है",
            "hi",
            Intent.UNKNOWN,
            {},
            RouteTarget.CLARIFICATION,
        ),
        (
            "വേണ്ട.",
            "ml",
            Intent.CANCELLATION,
            {},
            RouteTarget.CANCEL_WORKFLOW,
        ),
    ],
)
def test_prompt_v2_target_cases_route_cleanly(
    transcript: str,
    language: str,
    expected_intent: Intent,
    entities_kwargs: dict[str, Any],
    expected_target: RouteTarget,
) -> None:
    expected = NLUResult(
        intent=expected_intent,
        entities=NLUEntities(**entities_kwargs),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.92,
        confirmation_signal=(
            ConfirmationSignal.NO
            if expected_intent == Intent.CANCELLATION
            else ConfirmationSignal.NOT_APPLICABLE
        ),
    )

    class StubProvider:
        async def generate_json(self, nlu_input: Any) -> str:
            assert nlu_input.workflow_context.confirmation_pending is False
            return expected.model_dump_json()

    state = ConversationState(call_session_id="prompt-v2-reg")
    result = asyncio.run(NLUService(StubProvider()).analyze(transcript, language, state))
    decision = route_intent(result, state)

    assert result.intent == expected_intent
    assert decision.target == expected_target
    if "tenure_days" in entities_kwargs:
        assert result.entities.tenure_days == entities_kwargs["tenure_days"]
        assert result.entities.tenure_months is None
