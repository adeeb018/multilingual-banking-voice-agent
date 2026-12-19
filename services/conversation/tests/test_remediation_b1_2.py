"""Regression and generalization tests for Remediation B1.2 (OpenRouter semantic reliability)."""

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
from app.handlers.context_manager import (
    ResolutionStatus,
    build_resolution_from_semantic,
)
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.openrouter_client import OpenRouterClient, _strict_json_schema
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    NLUWorkflowContext,
    ReferenceStatus,
    SemanticContextHints,
    Sentiment,
)
from app.response import kb_responder
from app.response.kb_responder import KBGroundedAnswer
from app.state.conversation_state import ConversationState, MentionedOption


def _make_state(
    *,
    topic: str | None = None,
    active_product: str | None = None,
    options: list[tuple[str, str, tuple[str, ...]]] | None = None,
    comparison_set: list[str] | None = None,
) -> ConversationState:
    state = ConversationState(call_session_id="CS-B1-2")
    state.dialogue_context.topic = topic
    state.dialogue_context.active_product = active_product
    state.current_topic = topic
    state.active_product = active_product
    if options:
        state.dialogue_context.mentioned_options = [
            MentionedOption(name=n, topic=t, source_order=i, descriptors=d)
            for i, (n, t, d) in enumerate(options)
        ]
        state.recent_options = [n for n, _, _ in options][:4]
    if comparison_set:
        state.dialogue_context.comparison_set = list(comparison_set)
    return state


def _event(transcript: str, *, language: str = "en") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="CS-B1-2",
        turn_id="t1",
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.96,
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
# Priority 1: Consistent non-null semantic object in OpenRouter strict schema
# ---------------------------------------------------------------------------


def test_openrouter_strict_schema_requires_non_null_semantic_object() -> None:
    schema = _strict_json_schema(NLUResult, required_non_null_fields=("semantic",))
    assert "semantic" in schema["required"]
    sem_prop = schema["properties"]["semantic"]
    # Unwrapped from anyOf: [$ref, null] -> direct $ref with no null branch or default
    assert sem_prop == {"$ref": "#/$defs/SemanticContextHints"}
    assert "anyOf" not in sem_prop
    assert "default" not in sem_prop

    # Python backward compatibility preserved
    legacy = NLUResult(
        intent=Intent.KB_QUERY,
        entities=NLUEntities(),
        language="en",
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )
    assert legacy.semantic is None


def test_openrouter_client_generate_json_sends_non_null_semantic_schema() -> None:
    captured: dict[str, Any] = {}

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)

            class _Msg:
                content = NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                    semantic=SemanticContextHints(reference_status=ReferenceStatus.NONE),
                ).model_dump_json()

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    class _FakeSDK:
        class chat:
            completions = _FakeCompletions()

    client = OpenRouterClient(api_key="dummy", sdk_client=_FakeSDK())
    nlu_input = NLUInput(
        transcript="What is the minimum balance for a savings account?",
        detected_language="en",
        workflow_context=NLUWorkflowContext(current_step="awaiting_transcript"),
    )
    raw = asyncio.run(client.generate_json(nlu_input))
    parsed = NLUResult.model_validate_json(raw)
    assert parsed.semantic is not None
    assert parsed.semantic.reference_status is ReferenceStatus.NONE
    sent_schema = captured["response_format"]["json_schema"]["schema"]
    assert sent_schema["properties"]["semantic"] == {"$ref": "#/$defs/SemanticContextHints"}
    assert captured["max_tokens"] == 1024


# ---------------------------------------------------------------------------
# Priority 2: General cross-domain topic-switch protection (EN/HI/Hinglish/ML)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("active_topic", "active_product", "transcript", "bad_resolved_query"),
    [
        # Original B1.1 scenarios
        ("savings", "AU Swadesh Savings Account", "What is the foreclosure charge?", "foreclosure charge for AU Swadesh Savings Account"),
        ("savings", "AU Swadesh Savings Account", "फोरक्लोजर चार्ज क्या हैं?", "What are the foreclosure charges for AU Swadesh Savings Account?"),
        # Unseen languages & unseen cross-domain attributes
        ("savings", "AU Royale Savings Account", "prepayment penalty kitna hai?", "prepayment penalty for AU Royale Savings Account"),
        ("savings", "AU Aarambh Savings Account", "വായ്പാ അടച്ചുതീർക്കൽ ചാർജ് എന്താണ്?", "What is the foreclosure charge for AU Aarambh Savings Account?"),
        ("fixed_deposit", "Fixed Deposit", "Is there any airport lounge access?", "airport lounge access for Fixed Deposit"),
        ("credit_card", "Zenith Plus credit card", "What is the minimum balance requirement?", "minimum balance requirement for Zenith Plus credit card"),
        ("loan", "Personal Loan", "Are UPI transfers free?", "Are UPI transfers free for Personal Loan?"),
        ("credit_card", "Vetta credit card", "locker charges kitne hain?", "What are the locker charges for Vetta credit card?"),
        ("savings", "AU Digital Savings Account", "What is the forex markup fee?", "forex markup fee for AU Digital Savings Account"),
    ],
)
def test_general_domain_mismatch_blocks_stale_product_rewrite_multilingual(
    active_topic: str,
    active_product: str,
    transcript: str,
    bad_resolved_query: str,
) -> None:
    state = _make_state(
        topic=active_topic,
        active_product=active_product,
        options=[(active_product, active_topic, ())],
    )
    # Simulate an LLM erroneously attaching the stale anchor product with is_topic_switch=False.
    sem = SemanticContextHints(
        resolved_query=bad_resolved_query,
        referenced_options=[active_product],
        reference_status=ReferenceStatus.RESOLVED,
        is_topic_switch=False,
    )
    res = build_resolution_from_semantic(transcript, sem, state)
    assert res is not None
    assert res.status is ResolutionStatus.RESOLVED
    assert res.was_rewritten is False
    assert res.resolved_query == transcript
    assert res.inferred_product is None


def test_genuine_pronoun_and_same_domain_followups_still_resolve() -> None:
    card_state = _make_state(
        topic="credit_card",
        active_product="Zenith Plus credit card",
        options=[("Zenith Plus credit card", "credit_card", ("premium",))],
    )
    sem_pronoun = SemanticContextHints(
        resolved_query="Zenith Plus credit card annual charges",
        referenced_options=["Zenith Plus credit card"],
        reference_status=ReferenceStatus.RESOLVED,
    )
    res = build_resolution_from_semantic("What about its charges?", sem_pronoun, card_state)
    assert res is not None
    assert res.was_rewritten is True
    assert res.inferred_product == "Zenith Plus credit card"

    # Explicit pronoun even on cross-domain curiosity stays anchored to the pronoun target.
    res_curious = build_resolution_from_semantic(
        "Does it have any foreclosure charges?",
        SemanticContextHints(
            resolved_query="Does Zenith Plus credit card have foreclosure charges?",
            referenced_options=["Zenith Plus credit card"],
            reference_status=ReferenceStatus.RESOLVED,
        ),
        card_state,
    )
    assert res_curious is not None
    assert res_curious.inferred_product == "Zenith Plus credit card"


# ---------------------------------------------------------------------------
# Priority 3: Cue-less multi-product comparison fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "expected_opts"),
    [
        (
            "What are the fees for Zenith Plus and Altura?",
            ("Zenith Plus credit card", "Altura credit card"),
        ),
        (
            "Tell me minimum balance for AU Women Savings Account and AU Aarambh Savings Account",
            ("AU Women Savings Account", "AU Aarambh Savings Account"),
        ),
        (
            "Personal Loan and Gold Loan interest rates please",
            ("Personal Loan", "Gold Loan"),
        ),
    ],
)
def test_comparison_with_empty_referenced_options_extracts_explicit_products(
    transcript: str,
    expected_opts: tuple[str, ...],
) -> None:
    state = _make_state()
    sem = SemanticContextHints(
        resolved_query=transcript,
        referenced_options=[],  # Simulates GPT-4o-mini omitting referenced_options
        reference_status=ReferenceStatus.NONE,
        is_comparison=True,
    )
    res = build_resolution_from_semantic(transcript, sem, state)
    assert res is not None
    assert res.is_comparison is True
    assert res.comparison_options == expected_opts


def test_comparison_with_no_explicit_or_context_products_returns_none_for_fallback() -> None:
    state = _make_state()
    sem = SemanticContextHints(
        resolved_query="Compare savings account and current account",
        referenced_options=[],
        reference_status=ReferenceStatus.NONE,
        is_comparison=True,
    )
    # Generic categories without specific variants -> never invent comparison targets
    assert build_resolution_from_semantic("Compare savings account and current account", sem, state) is None


# ---------------------------------------------------------------------------
# Priority 4: General unsupported/unseen descriptor & NONE-leakage protection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "expected_mod"),
    [
        ("Tell me about the student account.", "student"),
        ("What about the travel card?", "travel"),
        ("Show me the corporate option.", "corporate"),
        ("Tell me about the executive plan.", "executive"),
    ],
)
def test_unseen_unsupported_descriptor_never_resolves_as_none_over_active_options(
    transcript: str,
    expected_mod: str,
) -> None:
    state = _make_state(
        topic="savings",
        active_product=None,
        options=[
            ("AU Women Savings Account", "savings", ("women",)),
            ("AU Aarambh Savings Account", "savings", ("basic",)),
        ],
    )
    # Simulate GPT-4o-mini returning NONE + is_topic_switch=True + leaking prior options.
    sem = SemanticContextHints(
        resolved_query=transcript,
        referenced_options=["AU Women Savings Account", "AU Aarambh Savings Account"],
        reference_status=ReferenceStatus.NONE,
        is_topic_switch=True,
        requested_descriptor=None,
    )
    res = build_resolution_from_semantic(transcript, sem, state)
    assert res is not None
    assert res.status is ResolutionStatus.AMBIGUOUS
    assert res.ambiguity_reason == "descriptor_unverified"
    assert res.requested_descriptor == expected_mod
    assert res.inferred_product is None
    assert set(res.available_options) == {"AU Women Savings Account", "AU Aarambh Savings Account"}


def test_evidenced_descriptor_and_explicit_new_product_still_pass() -> None:
    state = _make_state(
        topic="savings",
        active_product=None,
        options=[
            ("AU Women Savings Account", "savings", ("women",)),
            ("AU Royale Savings Account", "savings", ("premium",)),
        ],
    )
    # Evidenced descriptor resolves cleanly.
    res_ok = build_resolution_from_semantic(
        "Which is the premium one?",
        SemanticContextHints(
            resolved_query="AU Royale Savings Account",
            referenced_options=["AU Royale Savings Account"],
            reference_status=ReferenceStatus.RESOLVED,
        ),
        state,
    )
    assert res_ok is not None
    assert res_ok.status is ResolutionStatus.RESOLVED
    assert res_ok.inferred_product == "AU Royale Savings Account"

    # Explicit new product passes cleanly as standalone topic switch.
    res_new = build_resolution_from_semantic(
        "Tell me about Home Loan.",
        SemanticContextHints(
            resolved_query="Tell me about Home Loan.",
            referenced_options=[],
            reference_status=ReferenceStatus.NONE,
            is_topic_switch=True,
        ),
        state,
    )
    assert res_new is not None
    assert res_new.status is ResolutionStatus.RESOLVED
    assert res_new.inferred_product == "Home Loan"


# ---------------------------------------------------------------------------
# End-to-end: regex fallback on semantic=None + zero extra LLM calls
# ---------------------------------------------------------------------------


def test_regex_fallback_handles_missing_semantic_with_exactly_two_llm_calls(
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
            sentiment=Sentiment.NEUTRAL,
            confidence=0.95,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            semantic=None,  # Legacy/missing semantic falls back cleanly to regex
        )

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            nonlocal kb_calls
            kb_calls += 1
            return KBGroundedAnswer(
                answer="Zenith Plus annual fee is Rs. 4,999 plus taxes.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["zp"],
            ).model_dump_json()

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"source_id": "zp", "text": "Zenith Plus credit card annual fee is Rs. 4,999 plus taxes."}]},
            ).model_dump(mode="json"),
        )
    )
    state = _make_state(
        topic="credit_card",
        active_product="Zenith Plus credit card",
        options=[("Zenith Plus credit card", "credit_card", ("premium",))],
    )
    resp = asyncio.run(process_turn(_event("What about its charges?"), state, control_client=client))
    assert resp.response_type == ResponseType.KB_QUERY
    assert nlu_calls == 1
    assert kb_calls == 1
    assert "Zenith Plus credit card" in reqs[0]["body"]["arguments"]["query"]
