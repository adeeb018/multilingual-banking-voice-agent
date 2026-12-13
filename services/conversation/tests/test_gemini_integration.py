"""Opt-in live Gemini integration test; excluded unless explicitly enabled."""

import asyncio
import os

import pytest

from app.nlu.gemini_client import GeminiClient
from app.nlu.service import NLUService
from app.state.conversation_state import ConversationState

pytestmark = pytest.mark.gemini_integration


@pytest.mark.skipif(
    os.getenv("RUN_GEMINI_INTEGRATION") != "1"
    or not os.getenv("GEMINI_API_KEY"),
    reason="Set RUN_GEMINI_INTEGRATION=1 and GEMINI_API_KEY to run live Gemini test.",
)
def test_live_gemini_returns_structured_nlu_result() -> None:
    result = asyncio.run(
        NLUService(GeminiClient()).analyze(
            "I want to block my debit card",
            "en",
            ConversationState(call_session_id="integration-test"),
        )
    )

    assert result.intent.value in {"BLOCK_CARD", "OTHER_BANKING_ACTION"}
    assert 0.0 <= result.confidence <= 1.0
