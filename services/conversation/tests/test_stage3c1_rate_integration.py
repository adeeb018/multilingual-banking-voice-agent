"""Stage 3C.1 integration tests for RateResponseGenerator in GET_RATE."""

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
from app.nlu.errors import NLUServiceError
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUResult,
    NLUEntities,
    RateProduct,
    SemanticContextHints,
    Sentiment,
)
from app.response.kb_responder import KBGroundedAnswer, kb_responder
from app.response.rate_responder import RateGroundedAnswer, RateGenerationInput, rate_responder
from app.state.conversation_state import ConversationState


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-STAGE3C1",
    turn_id: str = "t1",
    language: str = "en",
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
            {"from_inr": 100000, "to_inr_exclusive": None, "slab_type": "incremental", "rate_pct": 5.0},
        ],
        "same_for_senior_citizens": True,
        "effective_date": "2026-01-01",
        "source_id": "chunk-sav-1",
    }


def _loan_payload() -> dict[str, Any]:
    return {
        "product": "loan",
        "loan": "home_loan",
        "name": "Home Loan",
        "rate_as_printed": "8.75% - 9.50%",
        "max_rate_pct": 9.5,
        "processing_fee_as_printed": "Up to 0.50%",
        "effective_date": "2026-01-01",
        "source_id": "chunk-loan-1",
    }


class _RecordingRateProvider:
    def __init__(self, output_or_exc: Any, *, delay_seconds: float = 0.0) -> None:
        self.output_or_exc = output_or_exc
        self.delay_seconds = delay_seconds
        self.captured_inputs: list[RateGenerationInput] = []

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        user_content: str,
        response_model: type[Any],
        schema_name: str,
    ) -> Any:
        self.captured_inputs.append(RateGenerationInput.model_validate_json(user_content))
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if isinstance(self.output_or_exc, BaseException):
            raise self.output_or_exc
        if callable(self.output_or_exc):
            return self.output_or_exc(self.captured_inputs[-1])
        return self.output_or_exc


def _make_rate_client(
    payload_by_product: dict[str, dict[str, Any]],
    *,
    recorded_ops: list[dict[str, Any]] | None = None,
) -> ControlClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if recorded_ops is not None:
            recorded_ops.append(body)
        op = body.get("operation")
        if op == Operation.GET_RATE.value:
            product = body.get("arguments", {}).get("product", "fixed_deposit")
            data = payload_by_product.get(product, payload_by_product.get("fixed_deposit", {}))
            return httpx.Response(
                200,
                json=ControlResponse(status=ControlStatus.SUCCESS, data=data).model_dump(mode="json"),
            )
        if op == Operation.SEARCH_KNOWLEDGE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "passages": [
                            {
                                "text": "AU Digital Savings Account has zero minimum balance.",
                                "source_id": "kb-sav-1",
                                "metadata": {"title": "Savings Account"},
                            }
                        ]
                    },
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.FAILED, error_code="unexpected").model_dump(mode="json"),
        )

    transport = httpx.MockTransport(handler)
    return ControlClient(base_url="http://control.test", transport=transport)


def _patch_nlu(monkeypatch: pytest.MonkeyPatch, results: list[NLUResult]) -> None:
    queue = list(results)

    async def _fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return queue.pop(0)

    monkeypatch.setattr(nlu_service, "analyze", _fake_analyze)


def test_1_fd_rate_llm_success_and_single_control_call(monkeypatch: pytest.MonkeyPatch) -> None:
    ops: list[dict[str, Any]] = []
    client = _make_rate_client({"fixed_deposit": _fd_payload(senior_applied=False)}, recorded_ops=ops)
    provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="For a 2 Years regular FD below 3 crore, the interest rate is 7.25% per annum.",
            grounded=True,
            primary_rate_pct="7.25",
            rate_category="regular_callable",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24),
                semantic=SemanticContextHints(),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-1", current_language="en")
    resp = asyncio.run(process_turn(_event("What is the 2 year FD rate?", call_session_id="CS-3C1-1"), state, control_client=client))
    assert resp.response_type == ResponseType.KB_QUERY
    assert "seven point two five percent" in resp.spoken_response
    assert "non-callable" not in resp.spoken_response.lower()
    assert len(ops) == 1
    assert ops[0]["operation"] == Operation.GET_RATE.value
    assert len(provider.captured_inputs) == 1
    assert provider.captured_inputs[0].facts.non_callable_rate_pct is None


def test_2_senior_citizen_fd_attribution(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_rate_client({"fixed_deposit": _fd_payload(senior_applied=True)})
    provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="For senior citizens, the 2 Years FD rate is 7.75% per annum for deposits below 3 crore.",
            grounded=True,
            primary_rate_pct="7.75",
            rate_category="senior_citizen_callable",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24, senior_citizen=True),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-2", current_language="en")
    resp = asyncio.run(
        process_turn(_event("What is the senior citizen FD rate for 2 years?", call_session_id="CS-3C1-2"), state, control_client=client)
    )
    assert "seven point seven five percent" in resp.spoken_response
    assert provider.captured_inputs[0].facts.primary_rate_category == "senior_citizen_callable"


def test_3_non_callable_included_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_rate_client({"fixed_deposit": _fd_payload(senior_applied=False)})
    provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="For a 2 Years non-callable FD from 1 crore to below 3 crore, the rate is 7.5% per annum.",
            grounded=True,
            primary_rate_pct="7.5",
            rate_category="non_callable",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-3", current_language="en")
    resp = asyncio.run(
        process_turn(_event("What is the non-callable 2 year FD rate?", call_session_id="CS-3C1-3"), state, control_client=client)
    )
    assert "seven point five percent" in resp.spoken_response
    assert provider.captured_inputs[0].query_scope.non_callable_requested is True
    assert provider.captured_inputs[0].facts.non_callable_rate_pct == "7.5"


def test_4_savings_amount_selects_correct_slab(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_rate_client({"savings": _savings_payload()})
    provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="For balances of ₹1,00,000 and above, the savings rate is 5% per annum.",
            grounded=True,
            primary_rate_pct="5",
            rate_category="savings_slab",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.SAVINGS),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-4", current_language="en")
    resp = asyncio.run(
        process_turn(_event("What is the savings interest rate for 2 lakh rupees?", call_session_id="CS-3C1-4"), state, control_client=client)
    )
    assert "five percent" in resp.spoken_response
    assert len(provider.captured_inputs[0].facts.slabs) == 1
    assert provider.captured_inputs[0].facts.slabs[0].rate_pct == "5"


def test_5_savings_multi_slab_comparison_and_swapped_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_rate_client({"savings": _savings_payload()})
    good_provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="Balances of ₹1,00,000 and above earn 5%, while balances below ₹1,00,000 earn 3%.",
            grounded=True,
            rate_category="savings_slab",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", good_provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.SAVINGS),
                semantic=SemanticContextHints(),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-5A", current_language="en")
    resp_ok = asyncio.run(
        process_turn(_event("What are all the savings account interest rate slabs?", call_session_id="CS-3C1-5A"), state, control_client=client)
    )
    assert "five percent" in resp_ok.spoken_response and "three percent" in resp_ok.spoken_response

    # Swapped slab mapping -> deterministic fallback
    bad_provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="₹1,00,000 and above receives 3%, while deposits below ₹1,00,000 receive 5%.",
            grounded=True,
            rate_category="savings_slab",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", bad_provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.SAVINGS),
                semantic=SemanticContextHints(),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )
    state2 = ConversationState(call_session_id="CS-3C1-5B", current_language="en")
    resp_fb = asyncio.run(
        process_turn(_event("What are all the savings account interest rate slabs?", call_session_id="CS-3C1-5B"), state2, control_client=client)
    )
    assert "three percent" in resp_fb.spoken_response and "five percent" in resp_fb.spoken_response
    assert "receives" not in resp_fb.spoken_response


def test_6_loan_rate_with_fees_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_rate_client({"loan": _loan_payload()})
    provider_no_fee = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="Home Loan interest rates are 8.75% - 9.50%.",
            grounded=True,
            primary_rate_pct="9.5",
            rate_category="loan_rate",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider_no_fee)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.LOAN, loan_type="home_loan"),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state_no_fee = ConversationState(call_session_id="CS-3C1-6A", current_language="en")
    resp_no_fee = asyncio.run(
        process_turn(
            _event("What is the home loan interest rate?", call_session_id="CS-3C1-6A"),
            state_no_fee,
            control_client=client,
        )
    )
    assert "eight point seven five percent" in resp_no_fee.spoken_response
    assert "processing fee" not in resp_no_fee.spoken_response.lower()
    assert provider_no_fee.captured_inputs[0].facts.processing_fee is None

    provider_with_fee = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="Home Loan interest rates are 8.75% - 9.50%, with a processing fee of Up to 0.50%.",
            grounded=True,
            primary_rate_pct="9.5",
            rate_category="loan_rate",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider_with_fee)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.LOAN, loan_type="home_loan"),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state_with_fee = ConversationState(call_session_id="CS-3C1-6B", current_language="en")
    resp_with_fee = asyncio.run(
        process_turn(
            _event("What is the home loan interest rate and all details?", call_session_id="CS-3C1-6B"),
            state_with_fee,
            control_client=client,
        )
    )
    assert "eight point seven five percent" in resp_with_fee.spoken_response and "zero point five zero percent" in resp_with_fee.spoken_response
    assert provider_with_fee.captured_inputs[0].facts.processing_fee == "Up to 0.50%"


def test_7_clarification_preserves_query_scope_into_rate_responder(monkeypatch: pytest.MonkeyPatch) -> None:
    ops: list[dict[str, Any]] = []
    client = _make_rate_client({"fixed_deposit": _fd_payload(senior_applied=True)}, recorded_ops=ops)
    provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="For senior citizens, the 2 Years FD rate is 7.75% per annum for deposits below 3 crore.",
            grounded=True,
            primary_rate_pct="7.75",
            rate_category="senior_citizen_callable",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, senior_citizen=True),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            ),
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(tenure_months=24),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            ),
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-7", current_language="en")
    clarify = asyncio.run(
        process_turn(
            _event("What is the senior citizen FD rate?", call_session_id="CS-3C1-7", turn_id="t1"),
            state,
            control_client=client,
        )
    )
    assert clarify.response_type == ResponseType.MISSING_INFORMATION
    assert len(ops) == 0

    final = asyncio.run(
        process_turn(
            _event("2 years", call_session_id="CS-3C1-7", turn_id="t2"),
            state,
            control_client=client,
        )
    )
    assert final.response_type == ResponseType.KB_QUERY
    assert "seven point seven five percent" in final.spoken_response
    assert len(ops) == 1
    assert "senior citizen" in provider.captured_inputs[0].question.lower()
    assert provider.captured_inputs[0].query_scope.senior_citizen_requested is True


@pytest.mark.parametrize(
    "mode",
    ["timeout", "provider_exception", "invalid_output"],
)
def test_8_fallbacks_call_control_once_and_use_deterministic_formatter(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    ops: list[dict[str, Any]] = []
    client = _make_rate_client({"fixed_deposit": _fd_payload(senior_applied=False)}, recorded_ops=ops)

    if mode == "timeout":
        monkeypatch.setattr(rate_responder, "_timeout_seconds", 0.01)
        provider = _RecordingRateProvider(
            RateGroundedAnswer(
                answer="7.25%",
                grounded=True,
                primary_rate_pct="7.25",
                rate_category="regular_callable",
            ).model_dump_json(),
            delay_seconds=0.1,
        )
    elif mode == "provider_exception":
        provider = _RecordingRateProvider(NLUServiceError("provider down"))
    else:
        # Fabricated rate 9.99% -> fails validation
        provider = _RecordingRateProvider(
            RateGroundedAnswer(
                answer="The 2 Years FD rate is 9.99% for deposits below 3 crore.",
                grounded=True,
                primary_rate_pct="9.99",
                rate_category="regular_callable",
            ).model_dump_json()
        )

    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id=f"CS-3C1-FB-{mode}", current_language="en")
    resp = asyncio.run(
        process_turn(_event("2 year FD rate?", call_session_id=f"CS-3C1-FB-{mode}"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "seven point two five percent" in resp.spoken_response
    assert "nine point nine nine" not in resp.spoken_response
    assert len(ops) == 1
    assert ops[0]["operation"] == Operation.GET_RATE.value


def test_9_non_get_rate_kb_query_remains_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    ops: list[dict[str, Any]] = []
    client = _make_rate_client({"fixed_deposit": _fd_payload(senior_applied=False)}, recorded_ops=ops)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="AU Digital Savings Account requires zero minimum balance.",
                grounded=True,
                insufficient_evidence=False,
                source_ids=["kb-sav-1"],
            ).model_dump_json()

    rate_provider = _RecordingRateProvider(RuntimeError("rate_responder should not be called for KB_QUERY"))
    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())
    monkeypatch.setattr(rate_responder, "_provider_client", rate_provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-KB", current_language="en")
    resp = asyncio.run(
        process_turn(_event("What is the minimum balance for digital savings account?", call_session_id="CS-3C1-KB"), state, control_client=client)
    )
    assert resp.response_type == ResponseType.KB_QUERY
    assert "zero minimum balance" in resp.spoken_response.lower()
    assert len(ops) == 1
    assert ops[0]["operation"] == Operation.SEARCH_KNOWLEDGE.value
    assert len(rate_provider.captured_inputs) == 0


def test_10_extract_rate_amount_inr_currency_and_slab_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.handlers.step3c_handlers import _extract_rate_amount_inr

    # Currency-prefixed amounts, unit amounts, and invalid/ambiguous inputs
    assert _extract_rate_amount_inr("What is the savings interest rate for ₹1,00,000?") == 100_000.0
    assert _extract_rate_amount_inr("Savings rate for Rs 100000?") == 100_000.0
    assert _extract_rate_amount_inr("Savings rate for Rs. 1,00,000?") == 100_000.0
    assert _extract_rate_amount_inr("Savings rate for INR 1,00,000?") == 100_000.0
    assert _extract_rate_amount_inr("Savings rate for 2 lakh rupees?") == 200_000.0
    assert _extract_rate_amount_inr("Savings rate for 1.5 crore?") == 15_000_000.0
    assert _extract_rate_amount_inr("Savings rate for 50k?") == 50_000.0
    assert _extract_rate_amount_inr("Savings rate for 2.5 lac?") == 250_000.0

    # Invalid / ambiguous non-amount numbers must not match
    assert _extract_rate_amount_inr("What is the 2 years FD rate?") is None
    assert _extract_rate_amount_inr("Bank offers 3% savings rate?") is None
    assert _extract_rate_amount_inr("Rate for 100000?") is None
    assert _extract_rate_amount_inr("") is None

    # End-to-end: ₹1,00,000 reaches RateQueryContext/RateQueryScope and selects 5% slab
    client = _make_rate_client({"savings": _savings_payload()})
    provider = _RecordingRateProvider(
        RateGroundedAnswer(
            answer="For balances of ₹1,00,000 and above, the savings rate is 5% per annum.",
            grounded=True,
            primary_rate_pct="5",
            rate_category="savings_slab",
        ).model_dump_json()
    )
    monkeypatch.setattr(rate_responder, "_provider_client", provider)
    _patch_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.KB_QUERY,
                confidence=0.95,
                language="en",
                entities=NLUEntities(rate_product=RateProduct.SAVINGS),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    state = ConversationState(call_session_id="CS-3C1-AMT", current_language="en")
    resp = asyncio.run(
        process_turn(
            _event("What is the savings interest rate for ₹1,00,000?", call_session_id="CS-3C1-AMT"),
            state,
            control_client=client,
        )
    )
    assert "five percent" in resp.spoken_response
    assert provider.captured_inputs[0].query_scope.amount_inr == 100_000.0
    assert len(provider.captured_inputs[0].facts.slabs) == 1
    assert provider.captured_inputs[0].facts.slabs[0].rate_pct == "5"
