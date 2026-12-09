"""Opt-in live OpenRouter integration test; never runs in the default suite."""

import asyncio
import os

import pytest

from app.nlu.openrouter_client import OpenRouterClient
from app.nlu.service import NLUService
from app.settings import settings
from app.state.conversation_state import ConversationState

pytestmark = pytest.mark.openrouter_integration


@pytest.mark.skipif(
    os.getenv("RUN_OPENROUTER_INTEGRATION") != "1"
    or settings.openrouter_api_key is None,
    reason=(
        "Set RUN_OPENROUTER_INTEGRATION=1 and OPENROUTER_API_KEY to run "
        "the live OpenRouter test."
    ),
)
def test_live_openrouter_returns_structured_nlu_result() -> None:
    config = settings.model_copy(update={"nlu_provider": "openrouter"})
    result = asyncio.run(
        NLUService(OpenRouterClient(settings_override=config)).analyze(
            "I want to block my debit card",
            "en",
            ConversationState(call_session_id="openrouter-integration-test"),
        )
    )

    assert result.intent.value in {"BLOCK_CARD", "OTHER_BANKING_ACTION"}
    assert 0.0 <= result.confidence <= 1.0
