"""Stage 3.1 comprehensive cross-product contextual follow-up resolution tests."""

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
    ResolutionStatus,
    extract_mentioned_options,
    record_kb_turn_context,
    resolve_followup_query,
)
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import ConfirmationSignal, Intent, NLUEntities, NLUResult, RateProduct, Sentiment
from app.response import kb_responder
from app.response.kb_responder import KBGroundedAnswer
from app.state.conversation_state import ConversationState, DialogueContext, MentionedOption


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-31",
    turn_id: str = "t1",
    language: str = "en",
) -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.98,
        detected_language=language,
        barge_in=False,
    )


def _nlu(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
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


def test_reported_failure_no_evidence_does_not_invent_royale_or_escalate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact reported scenario: list AU Women, AU Aarambh, AU Swadesh -> 'Tell me about the premium one.'"""
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    class _ListKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer=(
                    "We offer AU Women Savings Account, AU Aarambh Savings Account, "
                    "and AU Swadesh Savings Account."
                ),
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["p1", "p2", "p3"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _ListKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {"source_id": "p1", "text": "AU Women Savings Account > Key Benefits: Designed for women customers."},
                        {"source_id": "p2", "text": "AU Aarambh Savings Account > Key Benefits: Everyday savings account."},
                        {"source_id": "p3", "text": "AU Swadesh Savings Account > Key Benefits: Rural and semi-urban banking."},
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-REPORTED")

    r1 = asyncio.run(
        process_turn(_event("What savings accounts do you offer?", turn_id="t1"), state, control_client=client)
    )
    assert r1.response_type == ResponseType.KB_QUERY
    names = [o.name for o in state.dialogue_context.mentioned_options]
    assert names == [
        "AU Women Savings Account",
        "AU Aarambh Savings Account",
        "AU Swadesh Savings Account",
    ]
    # Must NOT silently pick the first product when 3 options were presented!
    assert state.dialogue_context.active_product is None
    assert state.dialogue_context.last_answer_was_list is True
    assert all("premium" not in o.descriptors for o in state.dialogue_context.mentioned_options)

    # Turn 2: "Tell me about the premium one." -> NO Royale invention, NO premature escalation!
    r2 = asyncio.run(
        process_turn(_event("Tell me about the premium one.", turn_id="t2"), state, control_client=client)
    )
    assert r2.response_type == ResponseType.CLARIFICATION
    assert "royale" not in r2.spoken_response.lower()
    assert "premium" in r2.spoken_response.lower()
    assert "AU Women Savings Account" in r2.spoken_response
    assert "AU Aarambh Savings Account" in r2.spoken_response
    assert "AU Swadesh Savings Account" in r2.spoken_response
    assert state.pending_escalation is False
    assert state.dialogue_context.ambiguity_reason == "descriptor_unverified"
    assert len(reqs) == 1  # No blind contextless query sent to Section C!


def test_descriptive_reference_resolves_only_when_kb_evidence_supports_it() -> None:
    passages = [
        {"source_id": "d1", "text": "AU Digital Savings Account > Key Benefits: Instant paperless digital account."},
        {"source_id": "d2", "text": "AU Value Savings Account > Key Benefits: Everyday banking with lower balance."},
        {"source_id": "d3", "text": "AU Royale Savings Account > Additional Benefits: Premium debit card benefits and lounge access."},
    ]
    answer = "We offer AU Digital Savings Account, AU Value Savings Account, and AU Royale Savings Account."
    state = ConversationState(call_session_id="CS-DESC-OK")
    record_kb_turn_context(
        state,
        resolved_query="What savings accounts do you offer?",
        answer_text=answer,
        passages=passages,
    )

    prem = resolve_followup_query("Tell me about the premium one.", state)
    assert prem.status is ResolutionStatus.RESOLVED
    assert prem.inferred_product == "AU Royale Savings Account"
    assert "AU Royale Savings Account" in prem.resolved_query

    dig = resolve_followup_query("Tell me about the digital one.", state)
    assert dig.status is ResolutionStatus.RESOLVED
    assert dig.inferred_product == "AU Digital Savings Account"

    # Unverified descriptor ("zero balance") must NOT guess!
    zb = resolve_followup_query("Tell me about the zero balance one.", state)
    assert zb.status is ResolutionStatus.AMBIGUOUS
    assert zb.ambiguity_reason == "descriptor_unverified"
    assert len(zb.available_options) == 3


def test_multiple_matching_descriptors_ask_targeted_clarification() -> None:
    passages = [
        {"source_id": "c1", "text": "Nomad credit card > Benefits: Zero forex markup on international transactions."},
        {"source_id": "c2", "text": "Zenith Plus credit card > Benefits: Complimentary airport lounge access and low international forex fee."},
        {"source_id": "c3", "text": "Altura credit card > Benefits: Cashback on everyday domestic spends."},
    ]
    answer = "Available options are Nomad credit card, Zenith Plus credit card, and Altura credit card."
    state = ConversationState(call_session_id="CS-MULTI-DESC")
    record_kb_turn_context(
        state,
        resolved_query="What credit cards do you offer?",
        answer_text=answer,
        passages=passages,
    )

    res = resolve_followup_query("Tell me about the international one.", state)
    assert res.status is ResolutionStatus.AMBIGUOUS
    assert res.ambiguity_reason == "multiple_matches"
    assert set(res.available_options) == {"Nomad credit card", "Zenith Plus credit card"}
    assert "Altura credit card" not in res.available_options


def test_dynamic_extraction_preserves_unseen_products_and_exact_spoken_order() -> None:
    passages = [
        {"source_id": "u1", "text": "AU Prosperity Recurring Deposit > Overview: Monthly recurring savings plan."},
        {"source_id": "u2", "text": "AU Corporate Current Account > Overview: Business account for enterprises."},
        {"source_id": "u3", "text": "AU Insta Gold Loan > Overview: Secured loan against gold jewellery."},
    ]
    # Deliberately reverse spoken order relative to passage order!
    answer = (
        "We offer AU Insta Gold Loan, AU Corporate Current Account, "
        "and AU Prosperity Recurring Deposit."
    )
    opts = extract_mentioned_options(answer, passages)
    assert [o.name for o in opts] == [
        "AU Insta Gold Loan",
        "AU Corporate Current Account",
        "AU Prosperity Recurring Deposit",
    ]
    assert [o.source_order for o in opts] == [0, 1, 2]
    assert "secured" in opts[0].descriptors
    assert "business" in opts[1].descriptors


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Tell me about the first one", "AU Women Savings Account"),
        ("What about the second account?", "AU Aarambh Savings Account"),
        ("Tell me about the third one", "AU Swadesh Savings Account"),
        ("Tell me about the last one", "AU Swadesh Savings Account"),
        ("पहला वाला बताओ", "AU Women Savings Account"),
        ("doosra account batao", "AU Aarambh Savings Account"),
        ("അവസാനത്തേത് പറയൂ", "AU Swadesh Savings Account"),
    ],
)
def test_ordinals_match_exact_spoken_order_multilingual(query: str, expected: str) -> None:
    state = ConversationState(call_session_id="CS-ORD")
    record_kb_turn_context(
        state,
        resolved_query="What savings accounts do you offer?",
        answer_text="We offer AU Women Savings Account, AU Aarambh Savings Account, and AU Swadesh Savings Account.",
        passages=[],
    )
    res = resolve_followup_query(query, state)
    assert res.status is ResolutionStatus.RESOLVED
    assert res.inferred_product == expected
    assert expected in res.resolved_query


def test_out_of_range_ordinal_and_singular_followup_on_list_clarify_without_guessing() -> None:
    state = ConversationState(call_session_id="CS-LIST-AMB")
    record_kb_turn_context(
        state,
        resolved_query="What current accounts do you offer?",
        answer_text="We offer AU Biz Current Account and AU Growth Current Account.",
        passages=[],
    )
    # Out-of-range ordinal
    r3 = resolve_followup_query("Tell me about the third one", state)
    assert r3.status is ResolutionStatus.AMBIGUOUS
    assert r3.ambiguity_reason == "out_of_range"

    # Singular pronoun right after a 2-option list must NOT silently pick option #1!
    r_it = resolve_followup_query("What are its charges?", state)
    assert r_it.status is ResolutionStatus.AMBIGUOUS
    assert r_it.ambiguity_reason == "multiple_matches"
    assert set(r_it.available_options) == {"AU Biz Current Account", "AU Growth Current Account"}


def test_correction_switches_to_remaining_option_or_clarifies_if_many() -> None:
    # 2-option set with active_product = first -> "No, I meant the other account" picks second
    s2 = ConversationState(call_session_id="CS-CORR-2")
    record_kb_turn_context(
        s2,
        resolved_query="Compare cards",
        answer_text="We offer Zenith credit card and Zenith Plus credit card.",
        passages=[],
    )
    s2.dialogue_context.active_product = "Zenith credit card"
    res2 = resolve_followup_query("No, I meant the other card.", s2)
    assert res2.status is ResolutionStatus.RESOLVED
    assert res2.inferred_product == "Zenith Plus credit card"

    # 3-option set with active_product = first -> "other" leaves 2 -> clarifies only remaining 2!
    s3 = ConversationState(call_session_id="CS-CORR-3")
    record_kb_turn_context(
        s3,
        resolved_query="Savings accounts",
        answer_text="We offer AU Digital Savings Account, AU Value Savings Account, and AU Royale Savings Account.",
        passages=[],
    )
    s3.dialogue_context.active_product = "AU Digital Savings Account"
    res3 = resolve_followup_query("No, I meant the other account.", s3)
    assert res3.status is ResolutionStatus.AMBIGUOUS
    assert set(res3.available_options) == {"AU Value Savings Account", "AU Royale Savings Account"}
    assert "AU Digital Savings Account" not in res3.available_options


def test_comparison_query_includes_all_options_and_respects_section_c_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def kb_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _nlu(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", kb_nlu)

    captured_kb_inputs: list[dict[str, Any]] = []

    class _CompKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            captured_kb_inputs.append(json.loads(kwargs["user_content"]))
            return KBGroundedAnswer(
                answer="AU Digital Savings Account has zero AMB while AU Royale Savings Account requires ₹1,00,000.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["tbl-1"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _CompKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {"source_id": "tbl-1", "text": "AU Digital Savings Account: zero AMB. AU Value Savings Account: Rs 5,000. AU Platinum Savings Account: Rs 25,000. AU Royale Savings Account: Rs 1,00,000."}
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-COMP")
    record_kb_turn_context(
        state,
        resolved_query="What savings accounts do you offer?",
        answer_text=(
            "We offer AU Digital Savings Account, AU Value Savings Account, "
            "AU Platinum Savings Account, and AU Royale Savings Account."
        ),
        passages=[],
    )

    resp = asyncio.run(
        process_turn(_event("Which has the lowest minimum balance?", turn_id="t2"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    sent_args = reqs[0]["body"]["arguments"]
    assert sent_args["limit"] == 4  # > default 3, <= Section C MAX_PASSAGES 5
    for opt in (
        "AU Digital Savings Account",
        "AU Value Savings Account",
        "AU Platinum Savings Account",
        "AU Royale Savings Account",
    ):
        assert opt in sent_args["query"]
    assert captured_kb_inputs[-1]["comparison_options"] == [
        "AU Digital Savings Account",
        "AU Value Savings Account",
        "AU Platinum Savings Account",
        "AU Royale Savings Account",
    ]


def test_plural_pronoun_rewrites_with_all_options_and_similar_names_distinguished() -> None:
    state = ConversationState(call_session_id="CS-PLURAL")
    record_kb_turn_context(
        state,
        resolved_query="Tell me about Zenith cards",
        answer_text="We offer Zenith credit card and Zenith Plus credit card.",
        passages=[],
    )
    names = [o.name for o in state.dialogue_context.mentioned_options]
    assert "Zenith credit card" in names
    assert "Zenith Plus credit card" in names

    pl = resolve_followup_query("Are they lifetime free?", state)
    assert pl.status is ResolutionStatus.RESOLVED
    assert pl.is_comparison is True
    assert "Zenith credit card" in pl.resolved_query
    assert "Zenith Plus credit card" in pl.resolved_query


def test_topic_change_clears_stale_options_and_comparison_set() -> None:
    state = ConversationState(call_session_id="CS-EXP")
    record_kb_turn_context(
        state,
        resolved_query="Savings accounts",
        answer_text="We offer AU Digital Savings Account and AU Royale Savings Account.",
        passages=[],
    )
    assert len(state.dialogue_context.comparison_set) == 2

    # Switch topic to Personal Loan
    record_kb_turn_context(
        state,
        resolved_query="Tell me about Personal Loan",
        answer_text="Personal Loan offers flexible repayment options.",
        passages=[{"source_id": "ln-1", "text": "Personal Loan > Overview: Flexible tenure."}],
        inferred_topic="loan",
        inferred_product="Personal Loan",
    )
    assert state.dialogue_context.topic == "loan"
    assert state.dialogue_context.active_product == "Personal Loan"
    assert state.dialogue_context.comparison_set == []
    assert [o.name for o in state.dialogue_context.mentioned_options] == ["Personal Loan"]

    # Eligibility follow-up now targets Personal Loan, NOT stale savings accounts!
    elig = resolve_followup_query("What is the eligibility?", state)
    assert elig.status is ResolutionStatus.RESOLVED
    assert "Personal Loan" in elig.resolved_query
    assert "Royale" not in elig.resolved_query


def test_dialogue_context_rejects_sensitive_data() -> None:
    with pytest.raises(ValidationError):
        MentionedOption(name="Account 123456789012")
    with pytest.raises(ValidationError):
        DialogueContext(active_product="OTP 654321")
    with pytest.raises(ValidationError):
        DialogueContext(comparison_set=["9876543210"])
    with pytest.raises(ValidationError):
        DialogueContext(last_resolved_question="My T-PIN is 4821")
    with pytest.raises(ValidationError):
        DialogueContext(attributes={"pin": "4821"})
