"""Regression tests for Remediation A correctness fixes and hardcoding cleanup."""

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

from app.control_client import ControlClient
from app.handlers import context_manager
from app.handlers.context_manager import (
    ResolutionStatus,
    detect_likely_product_typo,
    extract_all_products_from_text,
    extract_mentioned_options,
    record_kb_turn_context,
    resolve_followup_query,
)
from app.handlers.conversation import process_turn
from app.handlers.escalation import detect_explicit_human_request
from app.handlers.intent_handlers import _resume_action_text, _workflow_description
from app.handlers.step3c_handlers import handle_step3c_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    RateProduct,
    Sentiment,
)
from app.response import kb_responder
from app.response.kb_responder import KBGroundedAnswer
from app.router.intent_router import RouteDecision, RouteTarget
from app.state.conversation_state import ConversationState, PendingWorkflowSwitch


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-REM-A",
    turn_id: str = "t1",
    language: str = "en",
    stt_confidence: float = 0.96,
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


# ---------------------------------------------------------------------------
# Fix 1: Stale context & incorrect topic switching
# ---------------------------------------------------------------------------


def test_foreclosure_charges_after_savings_does_not_attach_stale_product() -> None:
    state = ConversationState(call_session_id="CS-FIX1")
    record_kb_turn_context(
        state,
        resolved_query="Tell me about AU Swadesh Savings Account",
        answer_text="AU Swadesh Savings Account is designed for rural and semi-urban customers.",
        passages=[],
        inferred_topic="savings",
        inferred_product="AU Swadesh Savings Account",
    )

    res = resolve_followup_query("Are there any foreclosure charges?", state)
    assert res.status is ResolutionStatus.RESOLVED
    assert res.was_rewritten is False
    assert "Swadesh" not in res.resolved_query
    assert res.inferred_product is None
    assert res.inferred_topic == "loan"

    # Cross-domain card attribute after savings also does not attach savings product.
    markup = resolve_followup_query("What is the forex markup fee?", state)
    assert markup.was_rewritten is False
    assert "Swadesh" not in markup.resolved_query
    assert markup.inferred_product is None

    # Standalone UPI question with generic "free" does not attach savings product.
    upi = resolve_followup_query("Is UPI free?", state)
    assert upi.was_rewritten is False
    assert "Swadesh" not in upi.resolved_query

    # Genuine pronoun follow-up and same-domain attribute still resolve normally.
    pronoun = resolve_followup_query("What are its charges?", state)
    assert pronoun.was_rewritten is True
    assert "AU Swadesh Savings Account" in pronoun.resolved_query

    same_domain = resolve_followup_query("What is the minimum balance?", state)
    assert same_domain.was_rewritten is True
    assert "AU Swadesh Savings Account" in same_domain.resolved_query


# ---------------------------------------------------------------------------
# Fix 2: Frustration must not suppress a valid banking question
# ---------------------------------------------------------------------------


def test_frustration_does_not_suppress_valid_kb_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, sentiment=Sentiment.NEGATIVE)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="The Vetta credit card annual fee is Rs. 2,999 plus applicable taxes.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["card-vetta"],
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
                            "source_id": "card-vetta",
                            "text": "Vetta credit card annual fee is Rs. 2,999 plus applicable taxes.",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-FIX2")

    resp = asyncio.run(
        process_turn(
            _event("I'm frustrated. Just tell me the annual fee for my Vetta card."),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "two thousand nine hundred ninety nine rupees" in resp.spoken_response
    assert state.pending_escalation is False
    assert any(r["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value for r in reqs)


# ---------------------------------------------------------------------------
# Fix 3: Human request vs. info-seeking request
# ---------------------------------------------------------------------------


def test_human_request_vs_info_seeking_question(monkeypatch: pytest.MonkeyPatch) -> None:
    assert detect_explicit_human_request("Connect me to a human.") is True
    assert detect_explicit_human_request("Transfer me to customer support.") is True
    assert detect_explicit_human_request("Can I speak with a real person?") is True
    assert detect_explicit_human_request("Can I speak with a human about my home loan?") is True
    assert detect_explicit_human_request("Connect me to a specialist about home loans.") is True
    assert detect_explicit_human_request("Can I speak with a specialist about home loans?") is False
    assert detect_explicit_human_request("Can I talk to an advisor regarding FD interest rates?") is False

    # End-to-end: info-seeking sentence goes to NLU instead of immediately transferring.
    nlu_called = False

    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        nonlocal nlu_called
        nlu_called = True
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Home loan details are available from our lending desk.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["hl-1"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "hl-1", "text": "Home loan overview."}]},
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-FIX3")
    resp = asyncio.run(
        process_turn(
            _event("Can I speak with a specialist about home loans?"),
            state,
            control_client=client,
        )
    )
    assert nlu_called is True
    assert resp.response_type == ResponseType.KB_QUERY
    assert all(r["body"]["operation"] != Operation.TRANSFER_TO_AGENT.value for r in reqs)


def test_low_stt_does_not_pre_nlu_transfer_unless_confirmation_pending() -> None:
    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-1",
                data={"transfer_to": "general_relationship", "handoff": {"handoff_id": "HO-1"}},
            ).model_dump(mode="json"),
        )
    )
    normal_state = ConversationState(call_session_id="CS-FIX3-LOW")
    resp = asyncio.run(
        process_turn(
            _event("Connect me to a human.", stt_confidence=0.50),
            normal_state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.CLARIFICATION
    assert reqs == []

    # Confirmation pending retains the strict deterministic explicit-human safety net.
    confirm_state = ConversationState(
        call_session_id="CS-FIX3-CONF",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
    )
    conf_resp = asyncio.run(
        process_turn(
            _event("Connect me to a human.", stt_confidence=0.50),
            confirm_state,
            control_client=client,
        )
    )
    assert conf_resp.response_type == ResponseType.HUMAN_TRANSFER
    assert reqs[0]["body"]["operation"] == Operation.TRANSFER_TO_AGENT.value


# ---------------------------------------------------------------------------
# Fix 4: Explicit multi-product comparisons
# ---------------------------------------------------------------------------


def test_explicit_multi_product_comparison_preserves_all_options_and_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = ConversationState(call_session_id="CS-FIX4")
    found = extract_all_products_from_text("Compare Zenith Plus and Altura annual fees.")
    assert [name for _, name in found] == ["Zenith Plus credit card", "Altura credit card"]

    res = resolve_followup_query("Compare Zenith Plus and Altura annual fees.", state)
    assert res.status is ResolutionStatus.RESOLVED
    assert res.is_comparison is True
    assert res.comparison_options == ("Zenith Plus credit card", "Altura credit card")

    captured_comparison: list[Any] = []
    orig_generate = kb_responder.generate_answer

    async def spy_generate(*args: Any, **kwargs: Any) -> Any:
        captured_comparison.append(kwargs.get("comparison_options"))
        return await orig_generate(*args, **kwargs)

    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Zenith Plus annual fee is Rs. 4,999 and Altura annual fee is Rs. 199.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["zp", "al"],
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())
    monkeypatch.setattr(kb_responder, "generate_answer", spy_generate)

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {"source_id": "zp", "text": "Zenith Plus credit card annual fee is Rs. 4,999."},
                        {"source_id": "al", "text": "Altura credit card annual fee is Rs. 199."},
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    resp = asyncio.run(
        process_turn(
            _event("Compare Zenith Plus and Altura annual fees."),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert reqs[0]["body"]["arguments"]["limit"] <= 5
    assert captured_comparison == [["Zenith Plus credit card", "Altura credit card"]]


# ---------------------------------------------------------------------------
# Fix 5: Confirmed typo on rate query routes through GET_RATE
# ---------------------------------------------------------------------------


def test_confirmed_typo_on_fd_rate_query_routes_to_get_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def fake_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        calls.append(transcript)
        if "regarding NRO Fixed Deposit" in transcript or "Fixed Deposit" in transcript:
            return _nlu(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
            )
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "rate_percent": 7.25,
                    "tenure_months": 12,
                    "tenure_days": 0,
                    "senior_citizen": False,
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-FIX5",
        pending_clarification_product="Fixed Deposit",
        pending_clarification_query="What is the interest rate for Fixd Deposit for 1 year?",
    )
    resp = asyncio.run(
        process_turn(_event("Yes", turn_id="t2"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value
    assert state.pending_clarification_product is None


# ---------------------------------------------------------------------------
# Fix 6: Entity-aware workflow descriptions across products & languages
# ---------------------------------------------------------------------------


def test_entity_aware_workflow_descriptions() -> None:
    assert _workflow_description(Intent.BLOCK_CARD, "en", {"card_type": CardType.DEBIT}) == "block your debit card"
    assert _workflow_description(Intent.BLOCK_CARD, "en", {"card_type": CardType.CREDIT}) == "block your credit card"
    assert _workflow_description(Intent.BLOCK_CARD, "en", {}) == "block your card"
    assert _resume_action_text(Intent.BLOCK_CARD, "en", {"card_type": "CREDIT"}) == "blocking your credit card"

    assert _workflow_description(Intent.CARD_CONTROL, "en", {"card_type": "CREDIT"}) == "manage your credit card controls"
    assert _workflow_description(Intent.PERSONAL_BANKING_QUERY, "en", {"personal_query_type": PersonalQueryType.LOANS}) == "check your loan details"
    assert _workflow_description(Intent.PERSONAL_BANKING_QUERY, "en", {"personal_query_type": "FDS"}) == "check your fixed deposits"
    assert _workflow_description(Intent.PERSONAL_BANKING_QUERY, "en", {"personal_query_type": "TRANSACTIONS"}) == "check your recent transactions"
    assert _workflow_description(Intent.PERSONAL_BANKING_QUERY, "en", {"personal_query_type": "ACCOUNTS_SUMMARY"}) == "check your account summary"
    assert _workflow_description(Intent.PERSONAL_BANKING_QUERY, "en", {}) == "check your account details"

    # Non-English locales remain localized and entity-aware
    assert "क्रेडिट कार्ड" in _workflow_description(Intent.BLOCK_CARD, "hi", {"card_type": "CREDIT"})
    assert "loan" in _workflow_description(Intent.PERSONAL_BANKING_QUERY, "hinglish", {"personal_query_type": "LOANS"})
    assert "ലോൺ" in _workflow_description(Intent.PERSONAL_BANKING_QUERY, "ml", {"personal_query_type": "LOANS"})


# ---------------------------------------------------------------------------
# Fix 7: Removed unjustified special cases & dead helper
# ---------------------------------------------------------------------------


def test_removed_swadesh_rural_shortcut_zainab_hack_and_dead_helper() -> None:
    opts = extract_mentioned_options(
        "AU Swadesh Savings Account is a savings account option.",
        passages=[],
    )
    assert len(opts) == 1
    assert "rural" not in opts[0].descriptors

    assert detect_likely_product_typo("What are the annual charges for Zainab's Plus card?") is None
    assert not hasattr(context_manager, "_match_position_in_answer")


# ---------------------------------------------------------------------------
# Fix 8: Context consistency during drill-down and side-turn workflow switch
# ---------------------------------------------------------------------------


def test_drilldown_preserves_multi_option_list_even_when_passage_mentions_other_product() -> None:
    state = ConversationState(call_session_id="CS-FIX8-DRILL")
    record_kb_turn_context(
        state,
        resolved_query="What savings accounts do you offer?",
        answer_text="We offer AU Women Savings Account, AU Aarambh Savings Account, and AU Swadesh Savings Account.",
        passages=[],
    )
    assert len(state.dialogue_context.mentioned_options) == 3
    assert len(state.recent_options) == 3

    # Drill into AU Aarambh, but passage briefly mentions a different product.
    record_kb_turn_context(
        state,
        resolved_query="Tell me about AU Aarambh Savings Account",
        answer_text="Please also see AU Digital Savings Account for online onboarding.",
        passages=[{"source_id": "p1", "text": "AU Digital Savings Account overview."}],
        inferred_topic="savings",
        inferred_product="AU Aarambh Savings Account",
    )
    assert state.dialogue_context.active_product == "AU Aarambh Savings Account"
    assert state.active_product == "AU Aarambh Savings Account"
    assert len(state.dialogue_context.mentioned_options) == 3
    assert len(state.dialogue_context.comparison_set) == 3
    assert state.recent_options == [o.name for o in state.dialogue_context.mentioned_options]


def test_side_turn_switch_handles_missing_query_and_pending_clarification() -> None:
    # 1. Missing target_query must not submit empty/yes query to SEARCH_KNOWLEDGE.
    state_empty = ConversationState(
        call_session_id="CS-FIX8-EMPTY",
        current_intent="BLOCK_CARD",
        current_step="awaiting_mobile_number",
        pending_switch=PendingWorkflowSwitch(
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "CREDIT"},
            target_intent=Intent.KB_QUERY,
            target_entities={},
            target_query=None,
        ),
    )
    client, reqs = _mock_control(lambda req, body: httpx.Response(200, json={}))
    decision = RouteDecision(
        target=RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION,
        intent=Intent.CONFIRMATION,
        workflow_intent=Intent.BLOCK_CARD,
        reason="test",
    )
    resp = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            state_empty,
            client,
        )
    )
    assert resp is not None
    assert resp.response_type == ResponseType.CLARIFICATION
    assert reqs == []
    assert state_empty.current_intent == "BLOCK_CARD"
    assert state_empty.current_step == "awaiting_mobile_number"
    assert "credit card" in resp.spoken_response.lower()

    # 2. When KB side-turn opens pending_clarification_product, do NOT restore awaiting_mobile_number.
    state_clar = ConversationState(
        call_session_id="CS-FIX8-CLAR",
        current_intent="BLOCK_CARD",
        current_step="awaiting_mobile_number",
        pending_switch=PendingWorkflowSwitch(
            previous_intent=Intent.BLOCK_CARD,
            previous_step="awaiting_mobile_number",
            previous_entities={"card_type": "DEBIT"},
            target_intent=Intent.KB_QUERY,
            target_entities={},
            target_query="What are the annual charges for Zenit Plus card?",
        ),
    )
    resp2 = asyncio.run(
        handle_step3c_turn(
            decision,
            _event("Yes"),
            _nlu(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
            state_clar,
            client,
        )
    )
    assert resp2 is not None
    assert state_clar.pending_clarification_product == "Zenith Plus credit card"
    assert state_clar.current_step != "awaiting_mobile_number"
    assert state_clar.saved_workflow is not None
