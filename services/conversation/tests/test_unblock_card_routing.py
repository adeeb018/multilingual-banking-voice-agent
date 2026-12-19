"""Regression tests for unblock-card requests during active CARD_CONTROL workflow."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    ControlResponse,
    ControlStatus,
    Decision,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.prompts import SYSTEM_INSTRUCTIONS
from app.nlu.schemas import (
    CardChannel,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    Sentiment,
)
from app.response import response_service
from app.response.template_responses import ResponseKey
from app.router.intent_router import RouteTarget, is_unblock_card_request, route_intent
from app.state.conversation_state import ConversationState


def _event(transcript: str, *, call_session_id: str = "CS-UNBLOCK", turn_id: str = "t2", language: str = "en") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        transcript=transcript,
        detected_language=language,
        stt_confidence=0.96,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _nlu(
    intent: Intent,
    *,
    confidence: float = 0.95,
    language: str = "en",
    entities: NLUEntities | None = None,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        confidence=confidence,
        language=language,
        entities=entities or NLUEntities(),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def _mock_control_forbid_action() -> tuple[ControlClient, list[dict[str, Any]]]:
    reqs: list[dict[str, Any]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected Control call: {request.method} {request.url.path}")

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(_dispatch)), reqs


@pytest.mark.parametrize(
    "utterance",
    [
        "I want to unblock my credit card.",
        "Unblock my card.",
        "Reactivate my credit card.",
        "Enable my blocked card.",
        "Remove the block from my card.",
        "Mera credit card unblock kar do",
        "मेरा क्रेडिट कार्ड अनब्लॉक कर दो",
        "എന്റെ ക്രെഡിറ്റ് കാർഡ് അൺബ്ലോക്ക് ചെയ്യണം",
    ],
)
@pytest.mark.parametrize("nlu_intent", [Intent.OTHER_BANKING_ACTION, Intent.CARD_CONTROL, Intent.UNKNOWN])
def test_1_unblock_card_during_ask_card_channel_does_not_repeat_clarification(
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    nlu_intent: Intent,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(nlu_intent)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    client, reqs = _mock_control_forbid_action()
    state = ConversationState(
        call_session_id="CS-UNBLOCK",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="collecting_control_details",
        entities={"card_type": "CREDIT"},
    )

    resp = asyncio.run(process_turn(_event(utterance), state, control_client=client))
    assert resp.response_type is ResponseType.OTHER_BANKING_ACTION
    assert resp.decision is Decision.OTHER_BANKING_ACTION
    assert "which card setting would you like to change" not in resp.spoken_response.lower()
    assert "not supported" in resp.spoken_response.lower()
    assert "no changes have been made" in resp.spoken_response.lower()
    assert state.current_step == "completed"
    assert state.current_intent is None
    assert reqs == []


def test_2_prompt_and_detector_distinguish_unblock_from_block_channel_and_info() -> None:
    assert "OTHER_BANKING_ACTION" in SYSTEM_INSTRUCTIONS
    assert "unblock my credit card" in SYSTEM_INSTRUCTIONS.lower()
    assert "reactivate my credit card" in SYSTEM_INSTRUCTIONS.lower()
    assert "enable my blocked card" in SYSTEM_INSTRUCTIONS.lower()

    assert is_unblock_card_request("I want to unblock my credit card.") is True
    assert is_unblock_card_request("Unblock my card.") is True
    assert is_unblock_card_request("Reactivate my credit card.") is True
    assert is_unblock_card_request("Enable my blocked card.") is True
    assert is_unblock_card_request("Remove the block from my card.") is True

    # Normal BLOCK_CARD, CARD_CONTROL channel toggle, and info-seeking KB questions must NOT match
    assert is_unblock_card_request("Block my credit card.") is False
    assert is_unblock_card_request("Enable online payments on my debit card.") is False
    assert is_unblock_card_request("Turn on ECOM on my card.") is False
    assert is_unblock_card_request("How do I unblock my blocked card?") is False


def test_3_normal_card_control_and_block_card_and_switch_confirmation_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Normal ECOM answer during collecting_control_details continues CARD_CONTROL
    state_cc = ConversationState(
        call_session_id="CS-CC-OK",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="collecting_control_details",
        entities={"card_type": "DEBIT"},
    )
    dec_cc = route_intent(
        _nlu(Intent.CARD_CONTROL, entities=NLUEntities(card_channel=CardChannel.ECOM)),
        state_cc,
        is_unblock_request=is_unblock_card_request("Online payments"),
    )
    assert dec_cc.target == RouteTarget.CONTINUE_WORKFLOW

    # 2. Normal KB_QUERY during collecting_control_details still asks SWITCH_WORKFLOW_CONFIRMATION
    dec_sw = route_intent(
        _nlu(Intent.KB_QUERY),
        state_cc,
        is_unblock_request=is_unblock_card_request("What is the savings rate?"),
    )
    assert dec_sw.target == RouteTarget.SWITCH_WORKFLOW_CONFIRMATION

    # 3. Normal BLOCK_CARD still routes to BLOCK_CARD
    state_blk = ConversationState(call_session_id="CS-BLK-OK")
    dec_blk = route_intent(
        _nlu(Intent.BLOCK_CARD),
        state_blk,
        is_unblock_request=is_unblock_card_request("Please block my debit card"),
    )
    assert dec_blk.target == RouteTarget.BLOCK_CARD


def test_4_card_unblock_unsupported_localized_in_all_four_languages() -> None:
    for lang in ("en", "hi", "hinglish", "ml"):
        txt = response_service.get_response(ResponseKey.CARD_UNBLOCK_UNSUPPORTED, lang).text
        assert txt.strip()
        assert "?" not in txt
