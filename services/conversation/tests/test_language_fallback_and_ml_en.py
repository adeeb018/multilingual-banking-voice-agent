"""Tests for ml-en input normalization and unsupported-language English fallback."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AuthLevel,
    ControlResponse,
    ControlStatus,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import _preferred_language
from app.nlu import nlu_service
from app.nlu.prompts import SYSTEM_INSTRUCTIONS
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUResult,
    NLUEntities,
    PersonalQueryType,
    RateProduct,
    Sentiment,
)
from app.response.kb_responder import KBGroundedAnswer, kb_responder
from app.response.rate_responder import RateGroundedAnswer, rate_responder
from app.state.conversation_state import ConversationState


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-LANG",
    turn_id: str = "t1",
    detected_language: str = "en-IN",
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        transcript=transcript,
        detected_language=detected_language,
        stt_confidence=0.95,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _mock_client() -> ControlClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/sessions/" in request.url.path:
            sid = request.url.path.rsplit("/", 1)[-1]
            is_identified = sid == "CS-MLEN-3"
            return httpx.Response(
                200,
                json={
                    "call_session_id": sid,
                    "identified": is_identified,
                    "auth_level": AuthLevel.L1_IDENTIFIED.value if is_identified else AuthLevel.L0_ANONYMOUS.value,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        body = json.loads(request.content.decode("utf-8") or "{}")
        op = body.get("operation")
        if op == Operation.GET_RATE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "product": "fixed_deposit",
                        "tenure": "2 Years",
                        "rate_pct": 7.25,
                        "applies_to": "deposits below 3 crore",
                        "effective_date": "2026-01-01",
                    },
                ).model_dump(mode="json"),
            )
        if op == Operation.SEARCH_KNOWLEDGE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={"passages": [{"text": "AU Digital Savings Account has zero minimum balance.", "source_id": "kb-1"}]},
                ).model_dump(mode="json"),
            )
        if op == Operation.GET_ACCOUNTS_SUMMARY.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={}).model_dump(mode="json"),
        )

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))


def test_preferred_language_normalization_and_english_fallback() -> None:
    # Supported canonical & ml-en aliases
    assert _preferred_language("en", "en-IN", "en") == "en"
    assert _preferred_language("hi", "hi-IN", "en") == "hi"
    assert _preferred_language("hinglish", "hi-IN", "en") == "hinglish"
    assert _preferred_language("ml", "ml-IN", "en") == "ml"
    assert _preferred_language("ml-en", "ml-IN", "en") == "ml"
    assert _preferred_language("ml_en", "en-IN", "en") == "ml"
    assert _preferred_language("en-IN", "hi-IN", "hi") == "en"
    assert _preferred_language("hi-IN", "en-IN", "en") == "hi"
    assert _preferred_language("ml-IN", "en-IN", "en") == "ml"

    # Unsupported NLU language must fall back to "en", even if prior state was hi/ml
    assert _preferred_language("ta", "ta-IN", "hi") == "en"
    assert _preferred_language("kn", "kn-IN", "ml") == "en"
    assert _preferred_language("fr", "fr-FR", "hinglish") == "en"

    # Deterministic pre-NLU turn (nlu_language=None)
    assert _preferred_language(None, "ml-en", "en") == "ml"
    assert _preferred_language(None, "ml-IN", "en") == "ml"
    assert _preferred_language(None, "ta-IN", "hi") == "en"
    assert _preferred_language(None, "unknown", "hi") == "hi"
    assert _preferred_language(None, "", "ml") == "ml"


def test_nlu_prompt_includes_ml_en_and_unsupported_language_rules() -> None:
    assert "ml-en" in SYSTEM_INSTRUCTIONS
    assert "Ente account balance check cheyyanam." in SYSTEM_INSTRUCTIONS
    assert "My debit card block cheyyanam." in SYSTEM_INSTRUCTIONS
    assert "Last five transactions parayamo?" in SYSTEM_INSTRUCTIONS
    assert "FD interest rate ethra aanu?" in SYSTEM_INSTRUCTIONS


def test_ml_en_produces_malayalam_across_rate_kb_and_banking_flows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _mock_client()

    class _MlRateProv:
        async def generate_structured(self, **kwargs: Any) -> str:
            return RateGroundedAnswer(
                answer="2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ).",
                grounded=True,
                primary_rate_pct="7.25",
                rate_category="regular_callable",
            ).model_dump_json()

    class _MlKBProv:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="AU Digital Savings Account-ൽ മിനിമം ബാലൻസ് പൂജ്യം ആണ്.",
                grounded=True,
                used_source_ids=["kb-1"],
            ).model_dump_json()

    monkeypatch.setattr(rate_responder, "_provider_client", _MlRateProv())
    monkeypatch.setattr(kb_responder, "_provider_client", _MlKBProv())

    nlu_queue = [
        # 1. GET_RATE in ml-en
        NLUResult(
            intent=Intent.KB_QUERY,
            confidence=0.95,
            language="ml-en",
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        # 2. KB_QUERY in ml-en
        NLUResult(
            intent=Intent.KB_QUERY,
            confidence=0.95,
            language="ml-en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        # 3. PERSONAL_BANKING_QUERY in ml-en -> L2 prompt in Malayalam
        NLUResult(
            intent=Intent.PERSONAL_BANKING_QUERY,
            confidence=0.95,
            language="ml-en",
            entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        # 4. BLOCK_CARD in ml-en -> identification prompt in Malayalam
        NLUResult(
            intent=Intent.BLOCK_CARD,
            confidence=0.95,
            language="ml-en",
            entities=NLUEntities(card_type="DEBIT"),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
    ]

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return nlu_queue.pop(0)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    st1 = ConversationState(call_session_id="CS-MLEN-1", current_language="en")
    r_rate = asyncio.run(
        process_turn(
            _event("FD interest rate ethra aanu? 2 years", call_session_id="CS-MLEN-1", detected_language="ml-IN"),
            st1,
            control_client=client,
        )
    )
    assert r_rate.response_language == "ml"
    assert st1.current_language == "ml"

    st2 = ConversationState(call_session_id="CS-MLEN-2", current_language="en")
    r_kb = asyncio.run(
        process_turn(
            _event("Digital savings account features enthanu?", call_session_id="CS-MLEN-2", detected_language="ml-IN"),
            st2,
            control_client=client,
        )
    )
    assert r_kb.response_language == "ml"

    st3 = ConversationState(call_session_id="CS-MLEN-3", current_language="en")
    r_bank = asyncio.run(
        process_turn(
            _event("Ente account balance check cheyyanam.", call_session_id="CS-MLEN-3", detected_language="ml-IN"),
            st3,
            control_client=client,
        )
    )
    assert r_bank.response_language == "ml"
    assert r_bank.response_type == ResponseType.VERIFICATION_REQUIRED

    st4 = ConversationState(call_session_id="CS-MLEN-4", current_language="en")
    r_card = asyncio.run(
        process_turn(
            _event("My debit card block cheyyanam.", call_session_id="CS-MLEN-4", detected_language="ml-IN"),
            st4,
            control_client=client,
        )
    )
    assert r_card.response_language == "ml"
    assert r_card.response_type == ResponseType.IDENTIFICATION_REQUIRED


def test_language_switching_and_unsupported_fallback_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _mock_client()
    nlu_queue = [
        NLUResult(
            intent=Intent.GREETING,
            confidence=0.95,
            language="hi",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        NLUResult(
            intent=Intent.GREETING,
            confidence=0.95,
            language="ta",  # Unsupported language after Hindi -> must fall back to "en"
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        NLUResult(
            intent=Intent.GREETING,
            confidence=0.95,
            language="hinglish",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        NLUResult(
            intent=Intent.GREETING,
            confidence=0.95,
            language="ml-en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
    ]

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return nlu_queue.pop(0)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    state = ConversationState(call_session_id="CS-SWITCH", current_language="en")
    r1 = asyncio.run(process_turn(_event("नमस्ते", call_session_id="CS-SWITCH", turn_id="t1", detected_language="hi-IN"), state, control_client=client))
    assert r1.response_language == "hi"

    r2 = asyncio.run(process_turn(_event("வணக்கம்", call_session_id="CS-SWITCH", turn_id="t2", detected_language="ta-IN"), state, control_client=client))
    assert r2.response_language == "en"
    assert state.current_language == "en"

    r3 = asyncio.run(process_turn(_event("Hello ji", call_session_id="CS-SWITCH", turn_id="t3", detected_language="hi-IN"), state, control_client=client))
    assert r3.response_language == "hinglish"

    r4 = asyncio.run(process_turn(_event("Hello, ente balance parayamo", call_session_id="CS-SWITCH", turn_id="t4", detected_language="ml-IN"), state, control_client=client))
    assert r4.response_language == "ml"
