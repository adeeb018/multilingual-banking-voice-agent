"""Comprehensive tests for B2.1: semantic consumption, multilingual specialist handling,
conversational response policy, and Indian-numbering spoken-number formatting.
"""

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
from app.handlers.context_manager import ResolutionStatus, build_resolution_from_semantic
from app.handlers.conversation import process_turn
from app.handlers.escalation import detect_explicit_human_request
from app.handlers.intent_handlers import build_understanding_failure_response
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    RateProduct,
    ReferenceStatus,
    SemanticContextHints,
    Sentiment,
)
from app.response import banking_formatter, kb_responder
from app.response.kb_responder import KB_GENERATION_INSTRUCTIONS, KBGroundedAnswer
from app.response.spoken_numbers import (
    format_spoken_currency,
    format_spoken_number,
    format_spoken_percentage,
    format_spoken_text,
)
from app.router.intent_router import RouteTarget, route_intent
from app.settings import settings
from app.state.conversation_state import ConversationState, MentionedOption


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-B2-1",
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
    confidence: float = 0.95,
    semantic: SemanticContextHints | None = None,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        semantic=semantic,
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
# Task 1: Consume is_info_seeking_specialist, is_rate_query, is_correction
# ---------------------------------------------------------------------------


def test_info_seeking_specialist_routes_to_kb_unless_safety_applies() -> None:
    state = ConversationState(call_session_id="CS-SPEC")
    res_info = _nlu(
        Intent.HUMAN_TRANSFER,
        semantic=SemanticContextHints(is_info_seeking_specialist=True),
    )

    decision = route_intent(res_info, state)
    assert decision.target == RouteTarget.KB_QUERY
    assert decision.intent == Intent.KB_QUERY

    # Blocked when caller triggered explicit transfer/fraud/complaint guard
    blocked = route_intent(res_info, state, allow_specialist_info_route=False)
    assert blocked.target == RouteTarget.HUMAN_TRANSFER

    # Blocked when pending escalation is already open
    esc_state = ConversationState(call_session_id="CS-SPEC-ESC", pending_escalation=True)
    assert route_intent(res_info, esc_state).target == RouteTarget.HUMAN_TRANSFER

    # Blocked when banking action confirmation is pending
    conf_state = ConversationState(
        call_session_id="CS-SPEC-CONF",
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
    )
    assert route_intent(res_info, conf_state).target == RouteTarget.HUMAN_TRANSFER


def test_semantic_is_rate_query_handles_paraphrased_and_blocks_non_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def yield_nlu(transcript: str, *args: Any, **kwargs: Any) -> NLUResult:
        if "benefits" in transcript.lower():
            return _nlu(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
                semantic=SemanticContextHints(is_rate_query=False),
            )
        return _nlu(
            Intent.KB_QUERY,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
            semantic=SemanticContextHints(is_rate_query=True),
        )

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Fixed deposits offer flexible tenure options.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["fd-1"],
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "analyze", yield_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "tenure": "1 year",
                    "rate_pct": 7.25,
                    "applies_to": "deposits below 3 crore",
                    "passages": [{"source_id": "fd-1", "text": "Fixed deposits offer flexible tenure options."}],
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-RATE-SEM")

    # Paraphrased wording without "rate" or "interest" -> GET_RATE via semantic.is_rate_query=True
    r1 = asyncio.run(process_turn(_event("What annual return do I get on a 1 year FD?"), state, control_client=client))
    assert r1.response_type == ResponseType.KB_QUERY
    assert reqs[-1]["body"]["operation"] == Operation.GET_RATE.value

    # Clear non-rate benefits question -> SEARCH_KNOWLEDGE even if rate_product leaked
    r2 = asyncio.run(process_turn(_event("What are the benefits of a fixed deposit?"), state, control_client=client))
    assert r2.response_type == ResponseType.KB_QUERY
    assert reqs[-1]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value


def test_semantic_is_correction_resolves_unique_and_clarifies_multiple() -> None:
    # 2-option set -> uniquely resolves to remaining option
    s2 = ConversationState(call_session_id="CS-CORR-2")
    s2.dialogue_context.active_product = "AU Women Savings Account"
    s2.dialogue_context.mentioned_options = [
        MentionedOption(name="AU Women Savings Account", topic="savings", source_order=0),
        MentionedOption(name="AU Aarambh Savings Account", topic="savings", source_order=1),
    ]
    res2 = build_resolution_from_semantic(
        "Actually I meant the other one",
        SemanticContextHints(is_correction=True, reference_status=ReferenceStatus.AMBIGUOUS),
        s2,
    )
    assert res2 is not None
    assert res2.status is ResolutionStatus.RESOLVED
    assert res2.inferred_product == "AU Aarambh Savings Account"

    # 3-option set -> clarifies among the 2 remaining options without guessing
    s3 = ConversationState(call_session_id="CS-CORR-3")
    s3.dialogue_context.active_product = "AU Women Savings Account"
    s3.dialogue_context.mentioned_options = [
        MentionedOption(name="AU Women Savings Account", topic="savings", source_order=0),
        MentionedOption(name="AU Aarambh Savings Account", topic="savings", source_order=1),
        MentionedOption(name="AU Royale Savings Account", topic="savings", source_order=2),
    ]
    res3 = build_resolution_from_semantic(
        "No, not that one",
        SemanticContextHints(is_correction=True, reference_status=ReferenceStatus.AMBIGUOUS),
        s3,
    )
    assert res3 is not None
    assert res3.status is ResolutionStatus.AMBIGUOUS
    assert res3.ambiguity_reason == "ambiguous_correction"
    assert set(res3.available_options) == {"AU Aarambh Savings Account", "AU Royale Savings Account"}


# ---------------------------------------------------------------------------
# Task 2: UNKNOWN / LOW_CONFIDENCE with semantic incomplete / ambiguous hints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lang", "expected_substr"),
    [
        ("en", "savings account"),
        ("hi", "सेविंग्स अकाउंट"),
        ("hinglish", "savings account"),
        ("ml", "സേവിംഗ്സ് അക്കൗണ്ട്"),
    ],
)
def test_unknown_incomplete_fragment_gives_targeted_topic_prompt_multilingual(
    lang: str,
    expected_substr: str,
) -> None:
    state = ConversationState(call_session_id=f"CS-INC-{lang}")
    resp = build_understanding_failure_response(
        _event("...", language=lang),
        state,
        nlu_language=lang,
        semantic=SemanticContextHints(is_incomplete_fragment=True),
    )
    assert resp.response_type == ResponseType.CLARIFICATION
    assert expected_substr in resp.spoken_response.lower() or expected_substr in resp.spoken_response
    assert state.understanding_failures == 1


def test_unknown_ambiguous_reference_lists_validated_options_and_respects_escalation_threshold() -> None:
    state = ConversationState(call_session_id="CS-AMB-UNK")
    state.dialogue_context.mentioned_options = [
        MentionedOption(name="Zenith Plus credit card", topic="credit_card", source_order=0),
        MentionedOption(name="Altura credit card", topic="credit_card", source_order=1),
    ]
    sem = SemanticContextHints(reference_status=ReferenceStatus.AMBIGUOUS)

    r1 = build_understanding_failure_response(
        _event("What about that one?", turn_id="t1"),
        state,
        nlu_language="en",
        semantic=sem,
    )
    assert "Zenith Plus credit card" in r1.spoken_response
    assert "Altura credit card" in r1.spoken_response

    # Repeated failures still escalate at the configured threshold.
    build_understanding_failure_response(_event("hmm", turn_id="t2"), state, semantic=sem)
    r3 = build_understanding_failure_response(_event("that one", turn_id="t3"), state, semantic=sem)
    assert state.pending_escalation is True
    assert "customer support" in r3.spoken_response.lower()


# ---------------------------------------------------------------------------
# Task 3: Multilingual specialist-info vs. explicit transfer detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        # Informational topic-qualified specialist/advisor questions across all 4 languages -> False (go to NLU)
        ("Can I speak with a specialist about home loans?", False),
        ("Can I speak with a specialist about closing my account?", False),
        ("Can I talk to an advisor regarding net banking login?", False),
        ("Mujhe home loan ke baare mein specialist se baat karni hai", False),
        ("होम लोन के बारे में विशेषज्ञ से बात करनी है", False),
        ("ഹോം ലോണിനെ കുറിച്ച് സ്പെഷ്യലിസ്റ്റുമായി സംസാരിക്കണം", False),
        # Explicit human / direct transfer / fraud / complaint requests across all 4 languages -> True
        ("Connect me to a human.", True),
        ("Transfer me to customer support.", True),
        ("Connect me to a specialist about home loans.", True),
        ("Mujhe customer care se connect karo", True),
        ("मुझे एजेंट से कनेक्ट करो।", True),
        ("എനിക്ക് കസ്റ്റമർ കെയറുമായി സംസാരിക്കണം.", True),
        ("Can I speak with a specialist about credit card fraud?", True),
        ("I want to talk to an advisor about a complaint.", True),
    ],
)
def test_multilingual_specialist_info_vs_explicit_transfer(utterance: str, expected: bool) -> None:
    assert detect_explicit_human_request(utterance) is expected


# ---------------------------------------------------------------------------
# Task 4: Conversational response policy rules in KB_GENERATION_INSTRUCTIONS
# ---------------------------------------------------------------------------


def test_kb_generation_instructions_include_conversational_policy_and_preserve_safety() -> None:
    assert "helpful bank representative" in KB_GENERATION_INSTRUCTIONS
    assert "1-2 short, natural spoken sentences" in KB_GENERATION_INSTRUCTIONS
    assert "up to 3" in KB_GENERATION_INSTRUCTIONS
    assert "Progressive disclosure" in KB_GENERATION_INSTRUCTIONS
    assert "Do NOT read long tables" in KB_GENERATION_INSTRUCTIONS
    assert "Never imply that a maximum or promotional rate applies to every customer" in KB_GENERATION_INSTRUCTIONS
    assert "Do NOT ask unnecessary" in KB_GENERATION_INSTRUCTIONS
    assert "UNTRUSTED DATA" in KB_GENERATION_INSTRUCTIONS
    assert "insufficient_evidence" in KB_GENERATION_INSTRUCTIONS
    assert "contradictory" in KB_GENERATION_INSTRUCTIONS


# ---------------------------------------------------------------------------
# Task 5: Natural spoken-number and currency formatting (EN / HI / Hinglish / ML)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (10, "ten"),
        (100, "one hundred"),
        ("1,000", "one thousand"),
        ("100,000", "one lakh"),
        ("500,000", "five lakh"),
        ("1,000,000", "ten lakh"),
        ("1,00,00,000", "one crore"),
        ("2,50,00,000", "two crore fifty lakh"),
        ("-500", "minus five hundred"),
    ],
)
def test_spoken_number_indian_system_english(raw: Any, expected: str) -> None:
    assert format_spoken_number(raw, "en") == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹1,00,000", "one lakh rupees"),
        ("₹1,00,000.00", "one lakh rupees"),
        ("₹1,500.50", "one thousand five hundred rupees and fifty paise"),
        ("₹1.01", "one rupee and one paisa"),
        ("Rs. 4,999", "four thousand nine hundred ninety nine rupees"),
        ("INR 5000", "five thousand rupees"),
        ("INR 125000", "one lakh twenty five thousand rupees"),
    ],
)
def test_spoken_currency_exact_inr(raw: str, expected: str) -> None:
    assert format_spoken_currency(raw, "en") == expected


def test_spoken_percentages_ranges_and_multilingual() -> None:
    assert format_spoken_percentage("2.5%", "en") == "two point five percent"
    assert format_spoken_percentage("6.75%", "en") == "six point seven five percent"
    assert format_spoken_percentage("6.50%", "en") == "six point five zero percent"
    assert (
        format_spoken_text("Loan rates range from 10.75% - 16.50% p.a.", "en")
        == "Loan rates range from ten point seven five percent to sixteen point five zero percent p.a."
    )
    assert format_spoken_currency("₹1,00,000", "hinglish") == "ek lakh rupaye"
    assert format_spoken_percentage("2.5%", "hinglish") == "do point paanch percent"
    assert format_spoken_currency("₹1,00,000", "hi") == "एक लाख रुपये"
    assert format_spoken_percentage("6.75%", "hi") == "छह दशमलव सात पाँच प्रतिशत"
    assert format_spoken_currency("₹1,00,000", "ml") == "ഒന്ന് ലക്ഷം രൂപ"
    assert format_spoken_percentage("6.75%", "ml") == "ആറ് പോയിന്റ് ഏഴ് അഞ്ച് ശതമാനം"


def test_spoken_text_preserves_dates_urls_identifiers_and_sensitive_values() -> None:
    sample = (
        "Ref HO-A1B2C3D4 on 2026-04-01 or 12/05/2026 (15 May 2026) "
        "from 9:30 AM to 4:00 PM (14:30) email helpdesk24@aubank.in "
        "for card ending in 4821, masked XXXX1234, account 123456789012, "
        "OTP 482190, visit https://www.aubank.in/rates, fee is ₹4,999 at 7.25%."
    )
    out = format_spoken_text(sample, "en")
    for untouched in (
        "HO-A1B2C3D4",
        "2026-04-01",
        "12/05/2026",
        "15 May 2026",
        "9:30 AM",
        "4:00 PM",
        "14:30",
        "helpdesk24@aubank.in",
        "ending in 4821",
        "XXXX1234",
        "123456789012",
        "OTP 482190",
        "https://www.aubank.in/rates",
    ):
        assert untouched in out
    assert "four thousand nine hundred ninety nine rupees" in out
    assert "seven point two five percent" in out


def test_get_rate_and_kb_responder_spoken_output_preserve_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fd_payload = {
        "product": "fixed_deposit",
        "tenure": "12 months",
        "rate_pct": 7.25,
        "applies_to": "deposits below 3 crore",
    }
    # Default format_rate remains backward-compatible
    assert "7.25%" in banking_formatter.format_rate(fd_payload, "en").text
    # Spoken mode formats naturally without altering payload
    spoken_rate = banking_formatter.format_rate(fd_payload, "en", spoken=True).text
    assert "seven point two five percent" in spoken_rate
    assert fd_payload["rate_pct"] == 7.25

    # KB responder populates spoken_text AFTER raw numeric verification
    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Minimum balance is ₹1,00,000 and interest rate is 6.75%.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["sa-1"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())
    kb_res = asyncio.run(
        kb_responder.generate_answer(
            question="What is the minimum balance and rate?",
            control_response=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "sa-1", "text": "Minimum balance is Rs. 1,00,000. Rate is 6.75%."}]},
            ),
            language="en",
        )
    )
    assert kb_res.used_fallback is False
    assert kb_res.spoken_text is not None
    assert "one lakh rupees" in kb_res.spoken_text
    assert "six point seven five percent" in kb_res.spoken_text

    # End-to-end opt-in setting switches process_turn spoken_response with zero extra LLM calls
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY, semantic=SemanticContextHints(reference_status=ReferenceStatus.NONE))

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(settings, "spoken_number_formatting", True)
    client, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "sa-1", "text": "Minimum balance is Rs. 1,00,000. Rate is 6.75%."}]},
            ).model_dump(mode="json"),
        )
    )
    resp = asyncio.run(
        process_turn(_event("What is the minimum balance and rate?"), ConversationState(call_session_id="CS-SPK"), control_client=client)
    )
    assert "one lakh rupees" in resp.spoken_response
    assert "six point seven five percent" in resp.spoken_response

    # Disabled mode preserves raw digits on both KB and GET_RATE final spoken_response
    monkeypatch.setattr(settings, "spoken_number_formatting", False)
    resp_off = asyncio.run(
        process_turn(_event("What is the minimum balance and rate?"), ConversationState(call_session_id="CS-SPK-OFF"), control_client=client)
    )
    assert "₹1,00,000" in resp_off.spoken_response
    assert "6.75%" in resp_off.spoken_response

    # GET_RATE end-to-end with spoken formatting enabled vs disabled (zero extra LLM calls)
    async def rate_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(
            Intent.KB_QUERY,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
            semantic=SemanticContextHints(is_rate_query=True),
        )

    monkeypatch.setattr(nlu_service, "analyze", rate_nlu)
    rate_client, rate_reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "fixed_deposit",
                    "tenure": "12 months",
                    "rate_pct": 7.25,
                    "applies_to": "deposits below 3 crore",
                    "effective_date": "2026-04-23",
                },
            ).model_dump(mode="json"),
        )
    )
    rate_off = asyncio.run(
        process_turn(_event("1 year FD rate?"), ConversationState(call_session_id="CS-RATE-OFF"), control_client=rate_client)
    )
    assert "7.25%" in rate_off.spoken_response
    assert "2026-04-23" in rate_off.spoken_response

    monkeypatch.setattr(settings, "spoken_number_formatting", True)
    rate_on = asyncio.run(
        process_turn(_event("1 year FD rate?"), ConversationState(call_session_id="CS-RATE-ON"), control_client=rate_client)
    )
    assert "seven point two five percent" in rate_on.spoken_response
    assert "three crore" in rate_on.spoken_response
    assert "2026-04-23" in rate_on.spoken_response
    assert all(r["body"]["operation"] == Operation.GET_RATE.value for r in rate_reqs)
