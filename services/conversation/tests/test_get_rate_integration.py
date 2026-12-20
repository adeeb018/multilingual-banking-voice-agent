"""Regression and integration tests for GET_RATE clarification and status handling."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from contracts import (
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlConnectionError
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    RateProduct,
    Sentiment,
)
from app.response import ResponseKey, response_service
from app.state.conversation_state import ConversationState


class _FakeRateControlClient:
    """In-memory Section C double for GET_RATE testing."""

    is_configured = True

    def __init__(
        self,
        *,
        responses: list[ControlResponse | Exception] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.requests: list[ControlRequest] = []
        self.session_status_calls = 0

    async def get_session_status(self, call_session_id: str) -> Any:
        self.session_status_calls += 1
        raise AssertionError("GET_RATE is L0 public and must not call get_session_status()")

    async def submit_control(self, request: ControlRequest) -> ControlResponse:
        self.requests.append(request)
        if self.responses:
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        product = request.arguments.get("product")
        if product in {"fixed_deposit", "nre_fd", "nro_fd"}:
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": product,
                    "tenure": "90 days",
                    "rate_pct": "6.50",
                    "senior_citizen_rate_applied": bool(request.arguments.get("senior_citizen")),
                    "senior_citizen_rate_pct": "7.00" if product == "fixed_deposit" else None,
                    "applies_to": "deposits below 3 crore",
                    "effective_date": "2026-12-01",
                },
            )
        if product == "loan":
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "loan",
                    "loan": request.arguments.get("loan"),
                    "name": "Home Loan",
                    "rate_as_printed": "8.75% - 10.50%",
                    "effective_date": "2026-12-01",
                },
            )
        raise AssertionError(f"Unexpected GET_RATE product: {product!r}")


def _stub_nlu(monkeypatch: pytest.MonkeyPatch, results: list[NLUResult]) -> None:
    queue = list(results)

    async def _fake_analyze(
        transcript: str,
        detected_language: str,
        state: ConversationState,
    ) -> NLUResult:
        if not queue:
            raise AssertionError(f"Unexpected NLU call for {transcript!r}")
        return queue.pop(0)

    monkeypatch.setattr(nlu_service, "analyze", _fake_analyze)


def _transcript(text: str, *, call_id: str, turn_id: str, lang: str = "en") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=text,
        detected_language=lang,
        stt_confidence=0.98,
        barge_in=False,
    )


def test_fd_missing_tenure_and_invalid_arguments_recovery_preserves_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # Part A1: missing tenure -> ASK_FD_TENURE -> "90 days" -> GET_RATE
        st1 = ConversationState(call_session_id="CS-RATE-FD1", current_language="en")
        cl1 = _FakeRateControlClient()
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(rate_product=RateProduct.NRE_FD, senior_citizen=True),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(tenure_days=90),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r1 = await process_turn(
            _transcript("What is the NRE FD rate for senior citizens?", call_id="CS-RATE-FD1", turn_id="t1"),
            st1,
            control_client=cl1,
        )
        assert r1.response_type is ResponseType.MISSING_INFORMATION
        assert st1.current_step == "collecting_rate_parameters"
        assert st1.entities["rate_product"] == "nre_fd"
        assert st1.entities["senior_citizen"] is True
        assert cl1.requests == []

        r2 = await process_turn(
            _transcript("90 days", call_id="CS-RATE-FD1", turn_id="t2"),
            st1,
            control_client=cl1,
        )
        assert r2.response_type is ResponseType.KB_QUERY
        assert len(cl1.requests) == 1
        assert cl1.requests[0].arguments == {
            "product": "nre_fd",
            "tenure_months": 0,
            "tenure_days": 90,
            "senior_citizen": True,
        }
        assert st1.current_step == "completed"
        assert cl1.session_status_calls == 0

        # Part A2: Section C REFUSED(invalid_arguments) for FD -> clears invalid tenure,
        # preserves product & senior_citizen, asks ASK_FD_TENURE, and recovers on next turn.
        st2 = ConversationState(call_session_id="CS-RATE-FD2", current_language="en")
        cl2 = _FakeRateControlClient(
            responses=[
                ControlResponse(
                    status=ControlStatus.REFUSED,
                    error_code="invalid_arguments",
                    message="For how long would you like the deposit?",
                )
            ]
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(
                        rate_product=RateProduct.NRO_FD,
                        tenure_days=1,
                        senior_citizen=True,
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(tenure_days=90),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r_bad = await process_turn(
            _transcript("What is the 1 day NRO FD rate for senior citizens?", call_id="CS-RATE-FD2", turn_id="t1"),
            st2,
            control_client=cl2,
        )
        assert r_bad.response_type is ResponseType.MISSING_INFORMATION
        assert r_bad.spoken_response == response_service.get_response(
            ResponseKey.ASK_FD_TENURE, "en"
        ).text
        assert st2.current_step == "collecting_rate_parameters"
        assert st2.entities["rate_product"] == "nro_fd"
        assert st2.entities["senior_citizen"] is True
        assert "tenure_days" not in st2.entities
        assert "tenure_months" not in st2.entities

        r_rec = await process_turn(
            _transcript("90 days", call_id="CS-RATE-FD2", turn_id="t2"),
            st2,
            control_client=cl2,
        )
        assert r_rec.response_type is ResponseType.KB_QUERY
        assert len(cl2.requests) == 2
        assert cl2.requests[1].arguments == {
            "product": "nro_fd",
            "tenure_months": 0,
            "tenure_days": 90,
            "senior_citizen": True,
        }
        assert st2.current_step == "completed"

    asyncio.run(_run())


def test_loan_missing_type_and_invalid_arguments_recovery_preserves_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # Part B1: missing loan_type -> ASK_LOAN_TYPE -> "home loan" -> GET_RATE
        st1 = ConversationState(call_session_id="CS-RATE-LN1", current_language="en")
        cl1 = _FakeRateControlClient()
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(rate_product=RateProduct.LOAN),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(loan_type="housing_lap"),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r1 = await process_turn(
            _transcript("What is the loan interest rate?", call_id="CS-RATE-LN1", turn_id="t1"),
            st1,
            control_client=cl1,
        )
        assert r1.response_type is ResponseType.MISSING_INFORMATION
        assert r1.spoken_response == response_service.get_response(
            ResponseKey.ASK_LOAN_TYPE, "en"
        ).text
        assert st1.current_step == "collecting_rate_parameters"
        assert st1.entities["rate_product"] == "loan"

        r2 = await process_turn(
            _transcript("home loan", call_id="CS-RATE-LN1", turn_id="t2"),
            st1,
            control_client=cl1,
        )
        assert r2.response_type is ResponseType.KB_QUERY
        assert len(cl1.requests) == 1
        assert cl1.requests[0].arguments == {"product": "loan", "loan": "housing_lap"}
        assert st1.current_step == "completed"

        # Part B2: unsupported loan_type -> REFUSED(invalid_arguments) -> clears loan_type,
        # preserves rate_product="loan", asks ASK_LOAN_TYPE, and recovers on "home loan"
        st2 = ConversationState(call_session_id="CS-RATE-LN2", current_language="en")
        cl2 = _FakeRateControlClient(
            responses=[
                ControlResponse(
                    status=ControlStatus.REFUSED,
                    error_code="invalid_arguments",
                    message="Which loan would you like the rate for?",
                )
            ]
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(rate_product=RateProduct.LOAN, loan_type="business_loan"),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(loan_type="housing_lap"),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r_bad = await process_turn(
            _transcript("What is the business loan interest rate?", call_id="CS-RATE-LN2", turn_id="t1"),
            st2,
            control_client=cl2,
        )
        assert r_bad.response_type is ResponseType.MISSING_INFORMATION
        assert st2.current_step == "collecting_rate_parameters"
        assert st2.entities["rate_product"] == "loan"
        assert "loan_type" not in st2.entities

        r_rec = await process_turn(
            _transcript("home loan", call_id="CS-RATE-LN2", turn_id="t2"),
            st2,
            control_client=cl2,
        )
        assert r_rec.response_type is ResponseType.KB_QUERY
        assert len(cl2.requests) == 2
        assert cl2.requests[1].arguments == {"product": "loan", "loan": "housing_lap"}
        assert st2.current_step == "completed"

    asyncio.run(_run())


def test_get_rate_refused_failed_no_rate_requires_and_control_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        cases: list[tuple[str, ControlResponse | Exception, ResponseKey, int]] = [
            (
                "unrelated_refused",
                ControlResponse(
                    status=ControlStatus.REFUSED,
                    error_code="operation_not_allowed",
                    message="Not allowed",
                ),
                ResponseKey.RATE_UNAVAILABLE,
                0,
            ),
            (
                "failed_knowledge_unavailable",
                ControlResponse(
                    status=ControlStatus.FAILED,
                    error_code="knowledge_unavailable",
                    message="Unavailable",
                ),
                ResponseKey.KB_UNAVAILABLE,
                1,
            ),
            (
                "failed_not_available",
                ControlResponse(
                    status=ControlStatus.FAILED,
                    error_code="not_available",
                    message="Not available",
                ),
                ResponseKey.KB_UNAVAILABLE,
                1,
            ),
            (
                "failed_no_rate",
                ControlResponse(
                    status=ControlStatus.FAILED,
                    error_code="no_rate",
                    message="No rate",
                ),
                ResponseKey.RATE_UNAVAILABLE,
                0,
            ),
            (
                "unexpected_requires",
                ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                ),
                ResponseKey.RATE_UNAVAILABLE,
                0,
            ),
            (
                "control_client_error",
                ControlConnectionError("timeout"),
                ResponseKey.KB_UNAVAILABLE,
                1,
            ),
        ]

        for label, resp_or_exc, expected_key, expected_backend_failures in cases:
            st = ConversationState(call_session_id=f"CS-RATE-{label}", current_language="en")
            cl = _FakeRateControlClient(responses=[resp_or_exc])
            _stub_nlu(
                monkeypatch,
                [
                    NLUResult(
                        intent=Intent.KB_QUERY,
                        entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_days=90),
                        language="en",
                        sentiment=Sentiment.NEUTRAL,
                        confidence=0.95,
                        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                    )
                ],
            )
            reply = await process_turn(
                _transcript("What is the FD rate for 90 days?", call_id=st.call_session_id, turn_id="t1"),
                st,
                control_client=cl,
            )
            assert reply.response_type is ResponseType.KB_QUERY
            assert reply.spoken_response == response_service.get_response(expected_key, "en").text
            assert st.backend_failures == expected_backend_failures
            assert st.current_step == "completed"
            assert st.pending_control_request is None

    asyncio.run(_run())


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_rate_clarification_templates_localized_in_all_languages(lang: str) -> None:
    for key in (ResponseKey.ASK_FD_TENURE, ResponseKey.ASK_LOAN_TYPE):
        rendered = response_service.get_response(key, lang)
        assert rendered.language == lang
        assert rendered.text.strip()
