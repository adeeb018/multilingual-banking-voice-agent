"""Stage 3 tests for Shreya persona, continuous context, follow-ups, and topic switching."""

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)
from pydantic import ValidationError

from app.control_client import ControlClient
from app.handlers.context_manager import (
    detect_likely_product_typo,
    extract_product_from_text,
    resolve_followup_query,
    update_topic_context,
)
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import _workflow_description
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    RateProduct,
    Sentiment,
)
from app.response import ResponseKey, kb_responder, response_service
from app.response.kb_responder import KBGroundedAnswer
from app.state.conversation_state import ConversationState, PendingAction, PendingControlRequest


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-S3",
    turn_id: str = "t1",
    language: str = "en",
    stt_confidence: float = 0.97,
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=stt_confidence,
        detected_language=language,
        barge_in=False,
    )


def _nlu(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
    sentiment: Sentiment = Sentiment.NEUTRAL,
    confidence: float = 0.95,
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=sentiment,
        confidence=confidence,
        confirmation_signal=signal,
    )


def _mock_control(handler: Any) -> tuple[ControlClient, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append({"method": request.method, "path": request.url.path, "body": body})
        return handler(request, body)

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(dispatch),
    )
    return client, recorded


@pytest.mark.parametrize(
    ("language", "expected_name"),
    [
        ("en", "Shreya"),
        ("hi", "श्रेया"),
        ("hinglish", "Shreya"),
        ("ml", "ശ്രേയ"),
    ],
)
def test_localized_shreya_greeting_and_no_repeat_intro(
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    expected_name: str,
) -> None:
    greeting = response_service.get_response(ResponseKey.GREETING, language)
    assert expected_name in greeting.text
    assert "AU" in greeting.text

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.GREETING, language=language)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    state = ConversationState(call_session_id=f"CS-GR-{language}", greeting_sent=True)
    returning = asyncio.run(
        process_turn(_event("Hi", call_session_id=f"CS-GR-{language}", language=language), state)
    )
    assert returning.response_type == ResponseType.GREETING
    assert expected_name not in returning.spoken_response


def test_feminine_hindi_and_hinglish_forms_and_no_workflow_leak() -> None:
    hi_keys = [
        ResponseKey.GREETING,
        ResponseKey.CLARIFICATION,
        ResponseKey.IDENTITY_CONFLICT,
        ResponseKey.VERIFICATION_LOCKED,
        ResponseKey.ACTION_REFUSED,
        ResponseKey.ACTION_UNKNOWN_OUTCOME,
        ResponseKey.ACTION_CANCELLATION_UNCERTAIN,
        ResponseKey.ESCALATION_OFFER_UNDERSTANDING,
        ResponseKey.ESCALATION_DECLINED_RESUME,
        ResponseKey.HUMAN_TRANSFER_UNCERTAIN,
        ResponseKey.WORKFLOW_SWITCH_ACCEPTED,
    ]
    for key in hi_keys:
        hi_text = response_service.get_response(key, "hi").text
        for masc in ("समझ नहीं पाया", "कर सकता", "जोड़ रहा", "पुष्टि नहीं कर सका", "बढ़ा सकता", "जा रहा हूँ", "समझ नहीं पा रहा"):
            assert masc not in hi_text, f"Masculine Hindi phrase {masc!r} found in {key}: {hi_text}"

    hinglish_keys = [
        ResponseKey.GREETING,
        ResponseKey.CLARIFICATION,
        ResponseKey.IDENTITY_CONFLICT,
        ResponseKey.VERIFICATION_LOCKED,
        ResponseKey.ACTION_REFUSED,
        ResponseKey.ACTION_UNKNOWN_OUTCOME,
        ResponseKey.ACTION_CANCELLATION_UNCERTAIN,
        ResponseKey.ESCALATION_DECLINED_RESUME,
        ResponseKey.HUMAN_TRANSFER_UNCERTAIN,
        ResponseKey.WORKFLOW_SWITCH_ACCEPTED,
    ]
    for key in hinglish_keys:
        hl_text = response_service.get_response(key, "hinglish").text
        for masc in ("samajh nahi paaya", "kar sakta", "kar raha hoon", "badha sakta", "confirm nahi kar paaya", "ja raha hoon"):
            assert masc not in hl_text.lower(), f"Masculine Hinglish phrase {masc!r} found in {key}: {hl_text}"

    for lang in ("hi", "hinglish", "ml"):
        txt = response_service.get_response(ResponseKey.WORKFLOW_SWITCH_CLARIFICATION, lang).text
        assert "workflow" not in txt.lower()
        assert "kb_result" != ""
        kb_prefix = response_service.get_response(ResponseKey.KB_RESULT, lang, answer="OK").text
        assert kb_prefix == "OK"

    # Localized workflow descriptions never leak English into hi/hinglish/ml
    for lang in ("hi", "hinglish", "ml"):
        desc = _workflow_description(Intent.BLOCK_CARD, lang)
        assert "block your card" not in desc.lower()


def test_followup_pronoun_and_product_resolution_in_kb_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    captured_active_products: list[str | None] = []

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            payload = json.loads(kwargs["user_content"])
            captured_active_products.append(payload.get("active_product"))
            return KBGroundedAnswer(
                answer="The joining and annual fee for Zenith Plus credit card is ₹4,999 plus taxes.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["card-1"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "card-1",
                            "text": "Zenith Plus credit card joining and annual fee is Rs. 4,999 plus applicable taxes.",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-FU-CARD")

    # Turn 1: explicit product
    r1 = asyncio.run(process_turn(_event("Tell me about Zenith Plus", turn_id="t1"), state, control_client=client))
    assert r1.response_type == ResponseType.KB_QUERY
    assert state.active_product == "Zenith Plus credit card"
    assert state.current_topic == "credit_card"

    # Turn 2: pronoun follow-up ("What about its joining fee?")
    r2 = asyncio.run(process_turn(_event("What about its joining fee?", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    rewritten_q = reqs[1]["body"]["arguments"]["query"]
    assert "Zenith Plus credit card" in rewritten_q
    assert captured_active_products[-1] == "Zenith Plus credit card"

    # Turn 3: elliptical "Tell me more"
    asyncio.run(process_turn(_event("Tell me more", turn_id="t3"), state, control_client=client))
    assert "Zenith Plus credit card" in reqs[2]["body"]["arguments"]["query"]


def test_savings_options_and_premium_one_reference_resolution() -> None:
    state = ConversationState(call_session_id="CS-OPT")
    update_topic_context(
        state,
        topic="savings",
        product="Savings Account",
        recent_options=["Regular Savings Account", "Premium Savings Account (AU Royale)"],
    )
    res = resolve_followup_query("Tell me about the premium one.", state)
    assert res.was_rewritten is True
    assert res.ambiguous is False
    assert "Premium Savings Account" in res.resolved_query
    assert res.inferred_product == "Premium Savings Account (AU Royale)"


def test_contextual_fixed_deposit_period_followup_after_completed_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _nlu(Intent.KB_QUERY, entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT)),
            _nlu(Intent.KB_QUERY, entities=NLUEntities(tenure_months=12)),
            # After completion, user asks "What about 2 years?" with no rate_product repeated
            _nlu(Intent.KB_QUERY, entities=NLUEntities(tenure_months=24)),
        ]
    )

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        months = body["arguments"]["tenure_months"]
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "tenure": f"{months} Months",
                    "rate_pct": 7.25 if months == 12 else 7.5,
                    "applies_to": "deposits below 3 crore",
                    "effective_date": "2026-04-23",
                },
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-FD-FU")

    r1 = asyncio.run(process_turn(_event("What is the interest rate on fixed deposits?", turn_id="t1"), state, control_client=client))
    assert r1.response_type == ResponseType.MISSING_INFORMATION

    r2 = asyncio.run(process_turn(_event("What about for one year?", turn_id="t2"), state, control_client=client))
    assert "seven point two five percent" in r2.spoken_response
    assert state.active_context_entities.get("rate_product") == "fixed_deposit"

    r3 = asyncio.run(process_turn(_event("What about for 2 years?", turn_id="t3"), state, control_client=client))
    assert "seven point five percent" in r3.spoken_response
    assert reqs[-1]["body"]["operation"] == Operation.GET_RATE.value
    assert reqs[-1]["body"]["arguments"]["product"] == "fixed_deposit"
    assert reqs[-1]["body"]["arguments"]["tenure_months"] == 24


def test_ambiguous_followup_and_incomplete_fragment_ask_clarification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)
    client, reqs = _mock_control(lambda req, body: pytest.fail("Should clarify locally without calling Control"))

    # 1. Pronoun with no prior product -> asks which product
    empty_state = ConversationState(call_session_id="CS-AMB-1")
    amb = asyncio.run(process_turn(_event("What about its charges?", turn_id="t1"), empty_state, control_client=client))
    assert amb.response_type == ResponseType.CLARIFICATION
    assert "which product" in amb.spoken_response.lower()

    # 2. "What about the other card?" with no options list -> asks which product
    card_state = ConversationState(call_session_id="CS-AMB-2", current_topic="credit_card", active_product="Zenith Plus credit card")
    other = asyncio.run(process_turn(_event("What about the other card?", turn_id="t1"), card_state, control_client=client))
    assert other.response_type == ResponseType.CLARIFICATION
    assert "which product" in other.spoken_response.lower()

    # 3. Incomplete fragment -> targeted options prompt
    frag_state = ConversationState(call_session_id="CS-FRAG")
    frag = asyncio.run(process_turn(_event("I want to know about the...", turn_id="t1"), frag_state, control_client=client))
    assert frag.response_type == ResponseType.CLARIFICATION
    assert "savings account" in frag.spoken_response.lower()
    assert reqs == []


def test_asr_product_typo_asks_confirmation_and_resumes_on_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert detect_likely_product_typo("What are the annual charges for Zenit Plus card?") == "Zenith Plus credit card"
    assert detect_likely_product_typo("What are the annual charges for Zainab's Plus card?") is None

    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Zenith Plus credit card annual fee is ₹4,999 plus taxes.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["card-zp"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "card-zp", "text": "Zenith Plus credit card annual fee is Rs. 4,999 plus taxes."}]},
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-TYPO")

    ask = asyncio.run(
        process_turn(_event("What are the annual charges for Zenit Plus card?", turn_id="t1"), state, control_client=client)
    )
    assert ask.response_type == ResponseType.MISSING_INFORMATION
    assert "Zenith Plus credit card" in ask.spoken_response
    assert state.pending_clarification_product == "Zenith Plus credit card"
    assert reqs == []

    confirmed = asyncio.run(process_turn(_event("Yes", turn_id="t2"), state, control_client=client))
    assert confirmed.response_type == ResponseType.KB_QUERY
    assert "four thousand nine hundred ninety nine rupees" in confirmed.spoken_response
    assert state.pending_clarification_product is None
    assert state.active_product == "Zenith Plus credit card"
    assert len(reqs) == 1
    assert "Zenith Plus credit card" in reqs[0]["body"]["arguments"]["query"]


def test_topic_change_after_completed_kb_question_routes_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _nlu(Intent.KB_QUERY, entities=NLUEntities(rate_product=RateProduct.SAVINGS)),
            _nlu(Intent.KB_QUERY),
        ]
    )

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    class _MockBlockKB:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="You can say block my debit card or call customer care.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["kb-blk"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockBlockKB())

    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.GET_RATE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={"product": "savings", "slabs": [{"from_inr": 0, "to_inr_exclusive": 100000, "rate_pct": 3.0}]},
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "kb-blk", "text": "You can say block my debit card or call customer care."}]},
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-SWITCH-CLEAN")

    r1 = asyncio.run(process_turn(_event("What is the interest rate on savings accounts?", turn_id="t1"), state, control_client=client))
    assert "three percent" in r1.spoken_response

    r2 = asyncio.run(process_turn(_event("Actually, I want to know how to block my debit card", turn_id="t2"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    assert "block my debit card" in r2.spoken_response.lower()
    assert state.current_topic == "debit_card"
    assert reqs[1]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value


def test_kb_side_question_preserves_and_resumes_active_banking_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _nlu(Intent.KB_QUERY),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
        ]
    )

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    class _MockHoursKB:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Branches operate 9:30 AM to 4:00 PM.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["kb-hrs"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockHoursKB())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "kb-hrs", "text": "Branches operate 9:30 AM to 4:00 PM."}]},
            ).model_dump(mode="json"),
        )
    )
    pending_ctrl = PendingControlRequest(
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={},
        origin_intent=Intent.BLOCK_CARD,
        required_auth_level="L2",
        origin_turn_id="t0",
        entities={"card_type": "DEBIT"},
    )
    state = ConversationState(
        call_session_id="CS-SIDE-PRESERVE",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
        pending_auth_intent=Intent.BLOCK_CARD.value,
        pending_control_request=pending_ctrl,
    )

    ask_switch = asyncio.run(
        process_turn(_event("What are your branch timings?", turn_id="t1"), state, control_client=client)
    )
    assert ask_switch.response_type == ResponseType.WORKFLOW_SWITCH_CONFIRMATION

    side_ans = asyncio.run(process_turn(_event("Yes", turn_id="t2"), state, control_client=client))
    assert side_ans.response_type == ResponseType.KB_QUERY
    assert "9:30 AM to 4:00 PM" in side_ans.spoken_response
    assert "continue with" in side_ans.spoken_response.lower()
    # Active banking workflow and pending_control_request are preserved, NOT silently discarded!
    assert state.current_intent == Intent.BLOCK_CARD.value
    assert state.current_step == "selecting_card"
    assert state.entities == {"card_type": "DEBIT"}
    assert state.pending_control_request == pending_ctrl
    assert state.pending_auth_intent == Intent.BLOCK_CARD.value
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value


def test_pending_clarification_never_interferes_with_banking_action_confirmation() -> None:
    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id="AC-1",
                reference_id="BLK-777",
                data={"operation": "request_card_block", "state": "executed"},
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-CLARIFY-SAFE",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-safe",
            operation=Operation.REQUEST_CARD_BLOCK,
            arguments={"card_ref": "card_1"},
            read_back={"operation": "request_card_block", "card_type": "debit", "last4": "3257"},
        ),
        pending_clarification_product="Zenith Plus credit card",
        pending_clarification_query="annual charges",
    )
    resp = asyncio.run(process_turn(_event("Yes", call_session_id="CS-CLARIFY-SAFE"), state, control_client=client))
    assert resp.response_type == ResponseType.OTHER_BANKING_ACTION
    assert "BLK-777" in resp.spoken_response
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.REQUEST_CARD_BLOCK.value


def test_sensitive_data_blocked_from_context_state_and_rewritten_queries() -> None:
    with pytest.raises(ValidationError):
        ConversationState(call_session_id="CS-SENS", active_product="T-PIN 4821")
    with pytest.raises(ValidationError):
        ConversationState(call_session_id="CS-SENS", pending_clarification_query="mobile 9876543210")

    state = ConversationState(call_session_id="CS-SENS-RW", current_topic="credit_card", active_product="Zenith Plus credit card")
    res = resolve_followup_query("What about its fee? My T-PIN is 4821 mobile 9876543210", state)
    assert "4821" not in res.resolved_query
    assert "9876543210" not in res.resolved_query
    assert "Zenith Plus credit card" in res.resolved_query
