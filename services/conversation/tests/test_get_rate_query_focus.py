"""Stage 1 tests for query-focused GET_RATE deterministic formatting."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import ControlResponse, ControlStatus, Operation, ResponseType, UserTranscriptEvent

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    RateProduct,
    SemanticContextHints,
    Sentiment,
)
from app.response.banking_formatter import BankingResponseFormatter, RateQueryContext
from app.state.conversation_state import ConversationState


def _event(transcript: str, *, call_session_id: str = "CS-RATE-FOCUS", turn_id: str = "t1", language: str = "en") -> UserTranscriptEvent:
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


def _fd_payload(*, senior_applied: bool) -> dict[str, Any]:
    return {
        "product": "fixed_deposit",
        "tenure": "2 Years",
        "rate_pct": 7.75 if senior_applied else 7.25,
        "senior_citizen_rate_applied": senior_applied,
        "senior_citizen_rate_pct": 7.75,
        "applies_to": "deposits below 3 crore",
        "non_callable_rate_pct": 7.5,
        "non_callable_applies_to": "non-callable deposits from 1 crore to below 3 crore",
        "effective_date": "2026-01-01",
        "source_id": "chunk-fd-2y",
    }


def _savings_payload() -> dict[str, Any]:
    return {
        "product": "savings",
        "slabs": [
            {"from_inr": 0, "to_inr_exclusive": 100000, "slab_type": "incremental", "rate_pct": 3.0},
            {"from_inr": 100000, "to_inr_exclusive": 1000000, "slab_type": "incremental", "rate_pct": 5.0},
        ],
        "same_for_senior_citizens": True,
        "effective_date": "2026-02-01",
        "source_id": "chunk-sav",
    }


def _loan_payload() -> dict[str, Any]:
    return {
        "product": "loan",
        "loan": "personal_loan",
        "name": "Personal Loan",
        "max_rate_pct": 14.5,
        "rate_as_printed": "10.5% to 14.5% p.a.",
        "processing_fee_as_printed": "up to 2% of loan amount",
        "effective_date": "2026-01-15",
        "source_id": "chunk-loan",
    }


def test_1_senior_citizen_fd_rate_no_duplicate_and_no_non_callable() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _fd_payload(senior_applied=True),
        "en",
        rate_context=RateQueryContext(senior_citizen_requested=True),
    )
    assert "7.75%" in resp.text
    assert resp.text.count("7.75%") == 1
    assert "senior citizens" in resp.text.lower()
    assert "deposits below 3 crore" in resp.text
    assert "2026-01-01" in resp.text
    assert "non-callable" not in resp.text.lower()
    assert "7.5%" not in resp.text


def test_2_regular_fd_rate_omits_unrequested_non_callable_and_senior() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _fd_payload(senior_applied=False),
        "en",
        rate_context=RateQueryContext(),
    )
    assert "7.25%" in resp.text
    assert "deposits below 3 crore" in resp.text
    assert "2026-01-01" in resp.text
    assert "non-callable" not in resp.text.lower()
    assert "7.5%" not in resp.text
    assert "7.75%" not in resp.text


def test_3_explicit_non_callable_fd_question_includes_non_callable() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _fd_payload(senior_applied=False),
        "en",
        rate_context=RateQueryContext(non_callable_requested=True),
    )
    assert "7.5%" in resp.text
    assert "non-callable deposits from 1 crore to below 3 crore" in resp.text
    assert "2026-01-01" in resp.text


def test_4_callable_vs_non_callable_comparison_includes_both() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _fd_payload(senior_applied=False),
        "en",
        rate_context=RateQueryContext(non_callable_requested=True, comparison_requested=True),
    )
    assert "7.25%" in resp.text
    assert "7.5%" in resp.text
    assert "7.75%" in resp.text


def test_5_senior_citizen_fd_tenure_clarification_retains_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.nlu.errors import NLUServiceError
    from app.response.rate_responder import rate_responder

    class _FallbackRateProvider:
        async def generate_structured(self, **kwargs: Any) -> Any:
            raise NLUServiceError("force deterministic fallback")

    monkeypatch.setattr(rate_responder, "_provider_client", _FallbackRateProvider())

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["operation"] == Operation.GET_RATE.value
        assert body["arguments"]["senior_citizen"] is True
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data=_fd_payload(senior_applied=True),
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    nlu_turns = iter([
        NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, senior_citizen=True),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(tenure_months=24),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
    ])

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return next(nlu_turns)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    state = ConversationState(call_session_id="CS-RATE-CLARIFY")

    r1 = asyncio.run(process_turn(_event("What is the senior citizen FD interest rate?", call_session_id="CS-RATE-CLARIFY", turn_id="t1"), state, control_client=client))
    assert r1.response_type is ResponseType.MISSING_INFORMATION

    r2 = asyncio.run(process_turn(_event("Two years.", call_session_id="CS-RATE-CLARIFY", turn_id="t2"), state, control_client=client))
    assert r2.response_type is ResponseType.KB_QUERY
    assert "senior citizens" in r2.spoken_response.lower()
    assert "non-callable" not in r2.spoken_response.lower()
    assert "2026-01-01" in r2.spoken_response


def test_6_savings_rate_specific_slab_narrows_when_amount_given() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _savings_payload(),
        "en",
        rate_context=RateQueryContext(amount_inr=200000.0),
    )
    assert "5%" in resp.text
    assert "3%" not in resp.text
    assert "senior citizens" not in resp.text.lower()
    assert "2026-02-01" in resp.text


def test_7_savings_rate_all_slabs_when_requested() -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _savings_payload(),
        "en",
        rate_context=RateQueryContext(all_details_requested=True),
    )
    assert "3%" in resp.text
    assert "5%" in resp.text
    assert "same rates apply for senior citizens" in resp.text


def test_8_loan_rate_omits_processing_fee_unless_requested() -> None:
    formatter = BankingResponseFormatter()
    rate_only = formatter.format_rate(
        _loan_payload(),
        "en",
        rate_context=RateQueryContext(),
    )
    assert "10.5% to 14.5% p.a." in rate_only.text
    assert "2026-01-15" in rate_only.text
    assert "Processing fee" not in rate_only.text

    with_fee = formatter.format_rate(
        _loan_payload(),
        "en",
        rate_context=RateQueryContext(fees_requested=True),
    )
    assert "10.5% to 14.5% p.a." in with_fee.text
    assert "Processing fee: up to 2% of loan amount." in with_fee.text


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_9_multilingual_senior_fd_rate_query_focused(lang: str) -> None:
    formatter = BankingResponseFormatter()
    resp = formatter.format_rate(
        _fd_payload(senior_applied=True),
        lang,
        rate_context=RateQueryContext(senior_citizen_requested=True),
    )
    assert resp.language == lang
    assert "7.75%" in resp.text
    assert resp.text.count("7.75%") == 1
    assert "7.5%" not in resp.text
    assert "2026-01-01" in resp.text


def test_10_end_to_end_process_turn_preserves_rate_context_across_update_topic_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.nlu.errors import NLUServiceError
    from app.response import banking_formatter as global_formatter
    from app.response.rate_responder import rate_responder

    class _FallbackProvider:
        async def generate_structured(self, **kwargs: Any) -> Any:
            raise NLUServiceError("force deterministic fallback in test_10")

    monkeypatch.setattr(rate_responder, "_provider_client", _FallbackProvider())

    captured_contexts: list[RateQueryContext | None] = []
    orig_format = global_formatter.format_control_response

    def spy_format(op: Operation, resp: ControlResponse | None, lang: str, **kwargs: Any) -> Any:
        captured_contexts.append(kwargs.get("rate_context"))
        return orig_format(op, resp, lang, **kwargs)

    monkeypatch.setattr(global_formatter, "format_control_response", spy_format)

    def _mock_client(payload: dict[str, Any]) -> ControlClient:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json=ControlResponse(status=ControlStatus.SUCCESS, data=payload).model_dump(mode="json"),
            )

        return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))

    # 1. FD non-callable query
    async def nlu_non_callable(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", nlu_non_callable)
    st_nc = ConversationState(call_session_id="CS-E2E-NC")
    resp_nc = asyncio.run(
        process_turn(
            _event("What is the non-callable FD rate for 2 years?", call_session_id="CS-E2E-NC"),
            st_nc,
            control_client=_mock_client(_fd_payload(senior_applied=False)),
        )
    )
    assert captured_contexts[-1] == RateQueryContext(
        senior_citizen_requested=False,
        non_callable_requested=True,
        comparison_requested=False,
        all_details_requested=False,
        fees_requested=False,
        amount_inr=None,
    )
    assert "non-callable" in resp_nc.spoken_response.lower()
    assert "_rate_non_callable" not in st_nc.entities

    # 2. Savings rate with specific amount
    async def nlu_sav(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(rate_product=RateProduct.SAVINGS),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service, "analyze", nlu_sav)
    st_sav = ConversationState(call_session_id="CS-E2E-SAV")
    resp_sav = asyncio.run(
        process_turn(
            _event("What is the savings rate for 2 lakh rupees?", call_session_id="CS-E2E-SAV"),
            st_sav,
            control_client=_mock_client(_savings_payload()),
        )
    )
    assert captured_contexts[-1] == RateQueryContext(amount_inr=200000.0)
    assert "five percent" in resp_sav.spoken_response.lower()
    assert "three percent" not in resp_sav.spoken_response.lower()

    # 3. Loan rate with processing fee
    async def nlu_loan(*args: Any, **kwargs: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(rate_product=RateProduct.LOAN, loan_type="personal_loan"),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            semantic=SemanticContextHints(is_rate_query=True),
        )

    monkeypatch.setattr(nlu_service, "analyze", nlu_loan)
    st_loan = ConversationState(call_session_id="CS-E2E-LOAN")
    resp_loan = asyncio.run(
        process_turn(
            _event("What is the personal loan interest rate and processing fee?", call_session_id="CS-E2E-LOAN"),
            st_loan,
            control_client=_mock_client(_loan_payload()),
        )
    )
    assert captured_contexts[-1] == RateQueryContext(fees_requested=True)
    assert "processing fee" in resp_loan.spoken_response.lower()


def test_11_rate_question_retained_across_clarification_and_cleared_on_product_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data=_fd_payload(senior_applied=True)).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    turns = iter([
        NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, senior_citizen=True),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
        NLUResult(
            intent=Intent.KB_QUERY,
            language="en",
            confidence=0.95,
            entities=NLUEntities(rate_product=RateProduct.LOAN),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        ),
    ])

    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return next(turns)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    state = ConversationState(call_session_id="CS-RATE-SWITCH")

    r1 = asyncio.run(process_turn(_event("What is the senior citizen FD interest rate?", call_session_id="CS-RATE-SWITCH", turn_id="t1"), state, control_client=client))
    assert r1.response_type is ResponseType.MISSING_INFORMATION
    assert state.entities["_rate_question"] == "What is the senior citizen FD interest rate?"

    r2 = asyncio.run(process_turn(_event("Actually tell me about loan rates", call_session_id="CS-RATE-SWITCH", turn_id="t2"), state, control_client=client))
    assert r2.response_type is ResponseType.MISSING_INFORMATION
    assert state.entities["rate_product"] == "loan"
    assert "senior_citizen" not in state.entities
    assert state.entities["_rate_question"] == "Actually tell me about loan rates"
