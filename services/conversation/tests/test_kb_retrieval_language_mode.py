"""Tests for optional English-query KB retrieval (KB_RETRIEVAL_USE_ORIGINAL_LANGUAGE)."""

from __future__ import annotations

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
from app.handlers.conversation import process_turn
from app.handlers.step3c_handlers import _execute_kb_search
from app.nlu import nlu_service
from app.nlu.openrouter_client import _strict_json_schema
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    ReferenceStatus,
    SemanticContextHints,
    Sentiment,
)
from app.nlu.service import NLUService
from app.response import kb_responder
from app.response.kb_responder import KBGroundedAnswer
from app.settings import Settings, settings
from app.state.conversation_state import ConversationState, DialogueContext, MentionedOption


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-KB-LANG",
    turn_id: str = "t1",
    language: str = "ml",
) -> UserTranscriptEvent:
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
    *,
    language: str = "ml",
    semantic: SemanticContextHints | None = None,
) -> NLUResult:
    return NLUResult(
        intent=Intent.KB_QUERY,
        confidence=0.95,
        language=language,
        entities=NLUEntities(),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        semantic=semantic,
    )


def _mock_kb_control() -> tuple[ControlClient, list[dict[str, Any]]]:
    reqs: list[dict[str, Any]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        reqs.append(body)
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "kb-1",
                            "text": "Minimum average monthly balance for Royale Savings Account is INR 10,000.",
                            "source_document": "savings.md",
                            "section": "AMB",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(_dispatch)), reqs


class _CapturingKBProvider:
    def __init__(self, answer: str = "Royale Savings minimum balance is ten thousand rupees.") -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    async def generate_structured(self, **kwargs: Any) -> str:
        self.calls.append(json.loads(kwargs["user_content"]))
        return KBGroundedAnswer(
            answer=self.answer,
            grounded=True,
            insufficient_evidence=False,
            used_source_ids=["kb-1"],
        ).model_dump_json()


def test_1_default_setting_is_true_and_schema_compatible() -> None:
    fresh = Settings(_env_file=None)
    assert fresh.kb_retrieval_use_original_language is True

    schema = _strict_json_schema(NLUResult)
    sem_props = schema["$defs"]["SemanticContextHints"]["properties"]
    assert "english_retrieval_query" in sem_props
    assert "english_retrieval_query" in schema["$defs"]["SemanticContextHints"]["required"]


@pytest.mark.parametrize(
    ("lang", "transcript", "english_query", "localized_answer"),
    [
        (
            "ml",
            "സേവിംഗ്സ് അക്കൗണ്ട് മിനിമം ബാലൻസ് എത്രയാണ്?",
            "What is the minimum balance for savings account?",
            "റോയൽ സേവിംഗ്സ് അക്കൗണ്ടിന്റെ മിനിമം ബാലൻസ് ₹10,000 ആണ്.",
        ),
        (
            "hi",
            "सेविंग्स अकाउंट का न्यूनतम बैलेंस कितना है?",
            "What is the minimum balance for savings account?",
            "रॉयल सेविंग्स अकाउंट का न्यूनतम बैलेंस ₹10,000 है।",
        ),
        (
            "hinglish",
            "Savings account ka minimum balance kitna hai?",
            "What is the minimum balance for savings account?",
            "Royale Savings Account ka minimum balance ₹10,000 hai.",
        ),
    ],
)
def test_2_both_modes_and_response_language_preservation(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
    transcript: str,
    english_query: str,
    localized_answer: str,
) -> None:
    nlu_res = _nlu(
        language=lang,
        semantic=SemanticContextHints(
            reference_status=ReferenceStatus.NONE,
            english_retrieval_query=english_query,
        ),
    )

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return nlu_res

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    # Mode 1: true -> original-language query sent to SEARCH_KNOWLEDGE
    monkeypatch.setattr(settings, "kb_retrieval_use_original_language", True)
    kb_prov_orig = _CapturingKBProvider(answer=localized_answer)
    monkeypatch.setattr(kb_responder, "_provider_client", kb_prov_orig)
    client_orig, reqs_orig = _mock_kb_control()
    resp_orig = asyncio.run(
        process_turn(
            _event(transcript, language=lang),
            ConversationState(call_session_id="CS-ORIG", current_language=lang),
            control_client=client_orig,
        )
    )
    assert reqs_orig[0]["arguments"]["query"] == transcript
    assert resp_orig.response_language == lang
    assert kb_prov_orig.calls[0]["language"] == lang
    assert kb_prov_orig.calls[0]["question"] == transcript

    # Mode 2: false -> English retrieval query sent to SEARCH_KNOWLEDGE, original language preserved
    monkeypatch.setattr(settings, "kb_retrieval_use_original_language", False)
    kb_prov_en = _CapturingKBProvider(answer=localized_answer)
    monkeypatch.setattr(kb_responder, "_provider_client", kb_prov_en)
    client_en, reqs_en = _mock_kb_control()
    resp_en = asyncio.run(
        process_turn(
            _event(transcript, language=lang),
            ConversationState(call_session_id="CS-EN", current_language=lang),
            control_client=client_en,
        )
    )
    assert reqs_en[0]["arguments"]["query"] == english_query
    assert resp_en.response_language == lang
    assert kb_prov_en.calls[0]["language"] == lang
    assert kb_prov_en.calls[0]["question"] == transcript


def test_3_contextual_followup_and_comparison_use_english_retrieval_when_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "kb_retrieval_use_original_language", False)
    kb_prov = _CapturingKBProvider(answer="ജെനിത്ത് പ്ലസ്, അൾട്ടൂറ കാർഡ് ഫീസ് ₹10,000.")
    monkeypatch.setattr(kb_responder, "_provider_client", kb_prov)
    client, reqs = _mock_kb_control()

    state = ConversationState(
        call_session_id="CS-CMP",
        current_language="ml",
        dialogue_context=DialogueContext(
            topic="credit_card",
            active_product="Zenith Plus credit card",
            mentioned_options=(
                MentionedOption(name="Zenith Plus credit card"),
                MentionedOption(name="Altura credit card"),
            ),
            comparison_set=("Zenith Plus credit card", "Altura credit card"),
        ),
    )
    nlu_res = _nlu(
        language="ml",
        semantic=SemanticContextHints(
            resolved_query="Zenith Plus credit card, Altura credit card വാർഷിക ഫീസ് താരതമ്യം",
            english_retrieval_query="Compare annual fees of Zenith Plus credit card and Altura credit card",
            referenced_options=["Zenith Plus credit card", "Altura credit card"],
            reference_status=ReferenceStatus.RESOLVED,
            is_comparison=True,
        ),
    )

    resp = asyncio.run(
        _execute_kb_search(
            _event("രണ്ടിന്റെയും വാർഷിക ഫീസ് താരതമ്യം ചെയ്യാമോ?", language="ml"),
            nlu_res,
            state,
            client,
        )
    )
    assert resp.response_type is ResponseType.KB_QUERY
    assert resp.response_language == "ml"
    assert reqs[0]["arguments"]["query"] == "Compare annual fees of Zenith Plus credit card and Altura credit card"
    assert kb_prov.calls[0]["language"] == "ml"


def test_4_topic_switch_rejects_stale_product_in_english_retrieval_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "kb_retrieval_use_original_language", False)
    kb_prov = _CapturingKBProvider(answer="फोरक्लोज़र शुल्क ₹10,000 है।")
    monkeypatch.setattr(kb_responder, "_provider_client", kb_prov)
    client, reqs = _mock_kb_control()

    state = ConversationState(
        call_session_id="CS-TS",
        current_language="hi",
        dialogue_context=DialogueContext(
            topic="savings_account",
            active_product="AU Swadesh Savings Account",
            mentioned_options=(MentionedOption(name="AU Swadesh Savings Account"),),
        ),
    )
    nlu_res = _nlu(
        language="hi",
        semantic=SemanticContextHints(
            resolved_query="फोरक्लोज़र शुल्क क्या है?",
            english_retrieval_query="What is the foreclosure charge for AU Swadesh Savings Account?",
            reference_status=ReferenceStatus.NONE,
            is_topic_switch=True,
        ),
    )

    asyncio.run(
        _execute_kb_search(
            _event("फोरक्लोज़र शुल्क क्या है?", language="hi"),
            nlu_res,
            state,
            client,
        )
    )
    # Stale product in english_retrieval_query was rejected -> fell back to sanitized_query
    assert reqs[0]["arguments"]["query"] == "फोरक्लोज़र शुल्क क्या है?"


@pytest.mark.parametrize("bad_english", [None, "", "   ", "[REDACTED]"])
def test_5_missing_empty_and_invalid_english_query_falls_back_to_original(
    monkeypatch: pytest.MonkeyPatch,
    bad_english: str | None,
) -> None:
    monkeypatch.setattr(settings, "kb_retrieval_use_original_language", False)
    kb_prov = _CapturingKBProvider(answer="മിനിമം ബാലൻസ് ₹10,000.")
    monkeypatch.setattr(kb_responder, "_provider_client", kb_prov)
    client, reqs = _mock_kb_control()

    nlu_res = _nlu(
        language="ml",
        semantic=SemanticContextHints(
            reference_status=ReferenceStatus.NONE,
            english_retrieval_query=bad_english,
        ),
    )
    asyncio.run(
        _execute_kb_search(
            _event("സേവിംഗ്സ് അക്കൗണ്ട് ബാലൻസ്?", language="ml"),
            nlu_res,
            ConversationState(call_session_id="CS-FB", current_language="ml"),
            client,
        )
    )
    assert reqs[0]["arguments"]["query"] == "സേവിംഗ്സ് അക്കൗണ്ട് ബാലൻസ്?"


def test_6_credential_and_pii_sanitization_on_english_retrieval_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _StubProvider:
        async def generate_json(self, _nlu_input: Any) -> str:
            return NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="hinglish",
                entities=NLUEntities(),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                semantic=SemanticContextHints(
                    reference_status=ReferenceStatus.NONE,
                    english_retrieval_query="Savings fee for mobile 9876543210 OTP 482910 T-PIN 1234",
                ),
            ).model_dump_json()

    svc = NLUService(provider_client=_StubProvider())  # type: ignore[arg-type]
    analyzed = asyncio.run(
        svc.analyze(
            "Savings fee batao",
            "hinglish",
            ConversationState(call_session_id="CS-PII"),
        )
    )
    assert analyzed.semantic is not None
    # Credentials and mobile numbers are redacted by _sanitize_semantic_hints
    cleaned_eq = analyzed.semantic.english_retrieval_query or ""
    for secret in ("9876543210", "482910", "1234", "OTP", "T-PIN"):
        assert secret not in cleaned_eq


def test_7_query_override_and_skip_clarification_fall_back_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "kb_retrieval_use_original_language", False)
    kb_prov = _CapturingKBProvider(answer="Zenith Plus fee is ₹10,000.")
    monkeypatch.setattr(kb_responder, "_provider_client", kb_prov)
    client, reqs = _mock_kb_control()

    resp = asyncio.run(
        _execute_kb_search(
            _event("Yes", language="en"),
            _nlu(language="en"),
            ConversationState(call_session_id="CS-OVR"),
            client,
            query_override="What are the charges? (regarding Zenith Plus credit card)",
            skip_clarification=True,
        )
    )
    assert resp.response_type is ResponseType.KB_QUERY
    assert reqs[0]["arguments"]["query"] == "What are the charges? (regarding Zenith Plus credit card)"
