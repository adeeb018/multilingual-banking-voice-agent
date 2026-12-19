"""Tests for Remediation B1 structured semantic understanding in Section B."""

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
from google.genai import _transformers
from google.genai import types as genai_types
from google.genai.client import Client as GenAIClient
from pydantic import ValidationError

from app.control_client import ControlClient
from app.handlers.context_manager import (
    ResolutionStatus,
    build_resolution_from_semantic,
    record_kb_turn_context_from_metadata,
)
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.openrouter_client import _strict_json_schema
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUOptionSummary,
    NLUResult,
    ReferenceStatus,
    SemanticContextHints,
    Sentiment,
)
from app.nlu.service import NLUService
from app.response import kb_responder
from app.response.kb_responder import GroundedOptionMetadata, KBGroundedAnswer
from app.state.conversation_state import ConversationState, MentionedOption


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-REM-B1",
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
# 1 & 2. Schema validation & backward compatibility
# ---------------------------------------------------------------------------


def test_nlu_semantic_schema_validation_and_backward_compatibility() -> None:
    # Legacy constructor without semantic still works identically.
    legacy = NLUResult(
        intent=Intent.KB_QUERY,
        entities=NLUEntities(),
        language="en",
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )
    assert legacy.semantic is None

    rich = NLUResult(
        intent=Intent.KB_QUERY,
        entities=NLUEntities(),
        language="en",
        sentiment=Sentiment.NEUTRAL,
        confidence=0.96,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        semantic=SemanticContextHints(
            resolved_query="Zenith Plus credit card annual fee",
            referenced_options=["Zenith Plus credit card"],
            reference_status=ReferenceStatus.RESOLVED,
            is_comparison=False,
            is_correction=False,
            is_topic_switch=False,
            is_rate_query=False,
            frustration_detected=True,
            is_incomplete_fragment=False,
            requested_descriptor=None,
            is_info_seeking_specialist=False,
        ),
    )
    assert rich.semantic is not None
    assert rich.semantic.reference_status is ReferenceStatus.RESOLVED
    assert rich.semantic.frustration_detected is True

    # Bounds and extra="forbid" are enforced.
    with pytest.raises(ValidationError):
        SemanticContextHints(referenced_options=["a", "b", "c", "d", "e", "f"])
    with pytest.raises(ValidationError):
        SemanticContextHints(unexpected_field=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        NLUOptionSummary(name="AU Royale Savings Account", descriptors=["d"] * 9)


# ---------------------------------------------------------------------------
# 3 & 4. Gemini & OpenRouter strict schema compatibility
# ---------------------------------------------------------------------------


def test_gemini_and_openrouter_strict_schema_compatibility() -> None:
    # NLU schema
    or_nlu_schema = _strict_json_schema(NLUResult)
    assert or_nlu_schema["additionalProperties"] is False
    assert "semantic" in or_nlu_schema["required"]
    sem_def = or_nlu_schema["$defs"]["SemanticContextHints"]
    assert sem_def["additionalProperties"] is False
    assert set(sem_def["required"]) == {
        "resolved_query",
        "english_retrieval_query",
        "referenced_options",
        "reference_status",
        "is_comparison",
        "is_correction",
        "is_topic_switch",
        "is_rate_query",
        "frustration_detected",
        "is_incomplete_fragment",
        "requested_descriptor",
        "is_info_seeking_specialist",
    }

    # KB schema
    or_kb_schema = _strict_json_schema(KBGroundedAnswer)
    assert or_kb_schema["additionalProperties"] is False
    assert "mentioned_options" in or_kb_schema["required"]
    opt_def = or_kb_schema["$defs"]["GroundedOptionMetadata"]
    assert opt_def["additionalProperties"] is False
    assert set(opt_def["required"]) == {"name", "source_ids", "descriptors", "key_attributes"}

    # Ensure no $ref node in either strict schema carries a sibling "default" keyword
    # (rejected by OpenAI/Azure strict JSON Schema via OpenRouter).
    def _assert_no_ref_with_default(node: Any) -> None:
        if isinstance(node, dict):
            assert not ("$ref" in node and "default" in node), f"$ref with default: {node}"
            for v in node.values():
                _assert_no_ref_with_default(v)
        elif isinstance(node, list):
            for item in node:
                _assert_no_ref_with_default(item)

    _assert_no_ref_with_default(or_nlu_schema)
    _assert_no_ref_with_default(or_kb_schema)

    # Gemini schema transformation for both models
    dummy_client = GenAIClient(api_key="dummy-key")
    nlu_t_schema = _transformers.t_schema(dummy_client._api_client, NLUResult)
    assert "semantic" in nlu_t_schema.properties
    assert genai_types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=NLUResult
    ).response_schema is NLUResult

    kb_t_schema = _transformers.t_schema(dummy_client._api_client, KBGroundedAnswer)
    assert {"mentioned_options", "comparison_performed", "comparison_summary"}.issubset(
        kb_t_schema.properties.keys()
    )


# ---------------------------------------------------------------------------
# 5, 6, 7, 8, 11. KB metadata validation (non-destructive)
# ---------------------------------------------------------------------------


def test_kb_metadata_accepts_evidenced_and_rejects_invalid_without_losing_answer() -> None:
    passages = [
        {
            "source_id": "sa-royale",
            "text": "AU Royale Savings Account offers premium lifestyle benefits and dedicated banking. Minimum balance is Rs. 1,00,000.",
        },
        {
            "source_id": "sa-women",
            "text": "AU Women Savings Account is designed for women customers with debit card benefits and minimum balance Rs. 5,000.",
        },
    ]

    class _MockProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="AU Royale Savings Account requires Rs. 1,00,000 minimum balance and AU Women Savings Account requires Rs. 5,000.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["sa-royale", "sa-women"],
                mentioned_options=[
                    # Valid option with evidenced descriptor & attribute + unsupported descriptor & attr
                    GroundedOptionMetadata(
                        name="AU Royale Savings Account",
                        source_ids=["sa-royale"],
                        descriptors=["premium", "zero_balance"],  # zero_balance NOT in passage
                        key_attributes=["minimum_balance", "lounge_access"],  # lounge_access NOT in passage
                    ),
                    # Invalid source_id -> entire entry rejected
                    GroundedOptionMetadata(
                        name="AU Women Savings Account",
                        source_ids=["non-existent-source"],
                        descriptors=["women"],
                        key_attributes=["minimum_balance"],
                    ),
                    # Hallucinated product name not in cited passage -> rejected
                    GroundedOptionMetadata(
                        name="AU Galaxy Platinum Account",
                        source_ids=["sa-royale"],
                        descriptors=["premium"],
                        key_attributes=["minimum_balance"],
                    ),
                    # Valid name, descriptor ONLY in product name ("swadesh") not body -> descriptor dropped
                    GroundedOptionMetadata(
                        name="AU Women Savings Account",
                        source_ids=["sa-women"],
                        descriptors=["women", "rural"],  # "women" IS in body; "rural" is NOT
                        key_attributes=["minimum_balance"],
                    ),
                ],
                comparison_performed=True,
                # Hallucinated numeric value in comparison_summary -> summary dropped, answer kept!
                comparison_summary="Royale costs Rs. 99,999 more than Women.",
            ).model_dump_json()

    orig = kb_responder._provider_client
    kb_responder._provider_client = _MockProvider()
    try:
        res = asyncio.run(
            kb_responder.generate_answer(
                question="Compare AU Royale and AU Women savings accounts",
                control_response=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={"passages": passages},
                ),
                language="en",
            )
        )
    finally:
        kb_responder._provider_client = orig

    assert res.used_fallback is False
    assert "1,00,000" in res.text
    assert "5,000" in res.text
    assert res.comparison_summary is None  # unverified numeric summary dropped safely
    assert len(res.mentioned_options) == 2
    assert res.mentioned_options[0].name == "AU Royale Savings Account"
    assert res.mentioned_options[0].descriptors == ["premium"]
    assert res.mentioned_options[0].key_attributes == ["minimum_balance"]
    assert res.mentioned_options[1].name == "AU Women Savings Account"
    assert res.mentioned_options[1].descriptors == ["women"]
    assert res.comparison_performed is True


def test_descriptor_not_inferred_from_product_name_alone() -> None:
    class _MockProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="AU Swadesh Savings Account has a minimum balance of Rs. 2,500.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["sa-sw"],
                mentioned_options=[
                    GroundedOptionMetadata(
                        name="AU Swadesh Savings Account",
                        source_ids=["sa-sw"],
                        descriptors=["swadesh", "rural"],  # neither appears outside product name
                        key_attributes=["minimum_balance"],
                    )
                ],
            ).model_dump_json()

    orig = kb_responder._provider_client
    kb_responder._provider_client = _MockProvider()
    try:
        res = asyncio.run(
            kb_responder.generate_answer(
                question="Tell me about AU Swadesh Savings Account",
                control_response=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={"passages": [{"source_id": "sa-sw", "text": "AU Swadesh Savings Account: minimum balance Rs. 2,500."}]},
                ),
                language="en",
            )
        )
    finally:
        kb_responder._provider_client = orig

    assert res.used_fallback is False
    assert len(res.mentioned_options) == 1
    assert res.mentioned_options[0].descriptors == []
    assert res.mentioned_options[0].key_attributes == ["minimum_balance"]


# ---------------------------------------------------------------------------
# 9. Ambiguous references never resolve to arbitrary products
# ---------------------------------------------------------------------------


def test_ambiguous_semantic_reference_never_guesses_product() -> None:
    state = ConversationState(call_session_id="CS-B1-AMB")
    state.dialogue_context.mentioned_options = [
        MentionedOption(name="AU Women Savings Account", topic="savings", source_order=0, descriptors=("women",)),
        MentionedOption(name="AU Aarambh Savings Account", topic="savings", source_order=1, descriptors=("basic",)),
    ]
    state.dialogue_context.active_product = None

    sem = SemanticContextHints(
        resolved_query=None,
        referenced_options=[],
        reference_status=ReferenceStatus.AMBIGUOUS,
        requested_descriptor="premium",
    )
    res = build_resolution_from_semantic("Tell me about the premium one.", sem, state)
    assert res is not None
    assert res.status is ResolutionStatus.AMBIGUOUS
    assert res.ambiguity_reason == "descriptor_unverified"
    assert res.requested_descriptor == "premium"
    assert res.inferred_product is None
    assert set(res.available_options) == {"AU Women Savings Account", "AU Aarambh Savings Account"}


def test_hallucinated_nlu_referenced_option_is_rejected_and_falls_back() -> None:
    state = ConversationState(call_session_id="CS-B1-HALLUC")
    state.dialogue_context.mentioned_options = [
        MentionedOption(name="AU Women Savings Account", topic="savings", source_order=0),
    ]
    sem = SemanticContextHints(
        resolved_query="AU Secret VIP Account charges",
        referenced_options=["AU Secret VIP Account"],
        reference_status=ReferenceStatus.RESOLVED,
    )
    assert build_resolution_from_semantic("What are its charges?", sem, state) is None


# ---------------------------------------------------------------------------
# 10. Multilingual contextual understanding (HI, Hinglish, ML)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "resolved", "is_topic_switch", "ref_status", "refs"),
    [
        ("फोरक्लोजर चार्ज क्या हैं?", "फोरक्लोजर चार्ज क्या हैं?", True, ReferenceStatus.NONE, []),
        ("उसकी सालाना फीस कितनी है?", "Zenith Plus credit card annual fee", False, ReferenceStatus.RESOLVED, ["Zenith Plus credit card"]),
        ("doosra wala batao", "Tell me about AU Aarambh Savings Account", False, ReferenceStatus.RESOLVED, ["AU Aarambh Savings Account"]),
        ("അതിന്റെ പലിശ നിരക്ക് എത്രയാണ്?", "AU Aarambh Savings Account interest rate", False, ReferenceStatus.RESOLVED, ["AU Aarambh Savings Account"]),
    ],
)
def test_multilingual_semantic_context_resolution(
    transcript: str,
    resolved: str,
    is_topic_switch: bool,
    ref_status: ReferenceStatus,
    refs: list[str],
) -> None:
    state = ConversationState(call_session_id="CS-B1-ML")
    state.dialogue_context.topic = "savings"
    state.dialogue_context.active_product = "AU Swadesh Savings Account"
    state.dialogue_context.mentioned_options = [
        MentionedOption(name="Zenith Plus credit card", topic="credit_card", source_order=0),
        MentionedOption(name="AU Aarambh Savings Account", topic="savings", source_order=1),
    ]

    sem = SemanticContextHints(
        resolved_query=resolved,
        referenced_options=refs,
        reference_status=ref_status,
        is_topic_switch=is_topic_switch,
    )
    res = build_resolution_from_semantic(transcript, sem, state)
    assert res is not None
    assert res.status is ResolutionStatus.RESOLVED
    if is_topic_switch:
        assert "Swadesh" not in res.resolved_query
        assert res.inferred_product is None
    else:
        assert res.inferred_product == refs[0]


# ---------------------------------------------------------------------------
# 12 & 13. Regex fallback, zero extra LLM calls, & sanitization in NLUService
# ---------------------------------------------------------------------------


def test_nlu_service_populates_option_summaries_and_sanitizes_semantic_output() -> None:
    captured_inputs: list[NLUInput] = []

    class _FakeProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            captured_inputs.append(nlu_input)
            return NLUResult(
                intent=Intent.KB_QUERY,
                entities=NLUEntities(),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                semantic=SemanticContextHints(
                    resolved_query="Zenith Plus fee my OTP 482190 mobile 9876543210",
                    referenced_options=["Zenith Plus credit card"],
                    reference_status=ReferenceStatus.RESOLVED,
                ),
            ).model_dump_json()

    svc = NLUService(provider_client=_FakeProvider())
    state = ConversationState(call_session_id="CS-B1-NLU")
    state.dialogue_context.mentioned_options = [
        MentionedOption(name="Zenith Plus credit card", topic="credit_card", source_order=0, descriptors=("premium", "lounge")),
    ]

    res = asyncio.run(svc.analyze("What is its fee?", "en", state))
    assert len(captured_inputs) == 1
    assert len(captured_inputs[0].workflow_context.option_summaries) == 1
    assert captured_inputs[0].workflow_context.option_summaries[0].descriptors == ["premium", "lounge"]
    assert res.semantic is not None
    assert "9876543210" not in (res.semantic.resolved_query or "")
    assert "482190" not in (res.semantic.resolved_query or "")


def test_end_to_end_kb_turn_uses_exactly_two_llm_calls_and_updates_context_from_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nlu_calls = 0
    kb_calls = 0

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        nonlocal nlu_calls
        nlu_calls += 1
        return NLUResult(
            intent=Intent.KB_QUERY,
            entities=NLUEntities(),
            language="en",
            sentiment=Sentiment.NEGATIVE,
            confidence=0.96,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            semantic=SemanticContextHints(
                resolved_query="Compare annual fees for Zenith Plus credit card and Altura credit card",
                referenced_options=["Zenith Plus credit card", "Altura credit card"],
                reference_status=ReferenceStatus.RESOLVED,
                is_comparison=True,
                frustration_detected=True,  # Must NOT suppress a valid KB_QUERY!
            ),
        )

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            nonlocal kb_calls
            kb_calls += 1
            return KBGroundedAnswer(
                answer="Zenith Plus annual fee is Rs. 4,999 and Altura annual fee is Rs. 199.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["zp", "al"],
                mentioned_options=[
                    GroundedOptionMetadata(
                        name="Zenith Plus credit card",
                        source_ids=["zp"],
                        descriptors=["premium"],
                        key_attributes=["annual_fee"],
                    ),
                    GroundedOptionMetadata(
                        name="Altura credit card",
                        source_ids=["al"],
                        descriptors=["cashback"],
                        key_attributes=["annual_fee"],
                    ),
                ],
                comparison_performed=True,
                comparison_summary="Zenith Plus annual fee is Rs. 4,999 while Altura is Rs. 199.",
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {"source_id": "zp", "text": "Zenith Plus credit card is a premium card. Annual fee is Rs. 4,999."},
                        {"source_id": "al", "text": "Altura credit card offers cashback benefits. Annual fee is Rs. 199."},
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-B1-E2E")
    resp = asyncio.run(
        process_turn(
            _event("I'm frustrated, what are the annual fees for Zenith Plus and Altura?"),
            state,
            control_client=client,
        )
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert nlu_calls == 1
    assert kb_calls == 1
    assert reqs[0]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value
    assert reqs[0]["body"]["arguments"]["limit"] <= 5
    assert [o.name for o in state.dialogue_context.mentioned_options] == [
        "Zenith Plus credit card",
        "Altura credit card",
    ]
    assert state.dialogue_context.mentioned_options[0].descriptors == ("premium",)
    assert state.dialogue_context.mentioned_options[1].descriptors == ("cashback",)
    assert state.dialogue_context.comparison_set == [
        "Zenith Plus credit card",
        "Altura credit card",
    ]


def test_metadata_context_update_preserves_multi_option_list_on_drilldown() -> None:
    state = ConversationState(call_session_id="CS-B1-DRILL")
    record_kb_turn_context_from_metadata(
        state,
        resolved_query="Compare cards",
        mentioned_options=[
            GroundedOptionMetadata(name="Zenith Plus credit card", source_ids=["zp"], descriptors=["premium"]),
            GroundedOptionMetadata(name="Altura credit card", source_ids=["al"], descriptors=["cashback"]),
        ],
        is_comparison=True,
    )
    assert len(state.dialogue_context.mentioned_options) == 2

    applied = record_kb_turn_context_from_metadata(
        state,
        resolved_query="Tell me about Zenith Plus credit card",
        mentioned_options=[
            GroundedOptionMetadata(name="Zenith Plus credit card", source_ids=["zp"], descriptors=["premium"]),
        ],
        inferred_product="Zenith Plus credit card",
        is_comparison=False,
    )
    assert applied is True
    assert state.dialogue_context.active_product == "Zenith Plus credit card"
    assert len(state.dialogue_context.mentioned_options) == 2
    assert state.recent_options == ["Zenith Plus credit card", "Altura credit card"]
