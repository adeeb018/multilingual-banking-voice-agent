"""Tests for Phase B Step 3C: L0 KB queries, L0 interest rates, and human handoff."""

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
    UserTranscriptEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import classify_confirmation_utterance, _preferred_language
from app.main import app
from app.nlu import nlu_service
from app.nlu.schemas import (
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    RateProduct,
    Sentiment,
)
from app.response import SupportedLanguage, banking_formatter, kb_responder
from app.response.kb_responder import KBGroundedAnswer
from app.state.conversation_state import ConversationState


def _make_event(
    transcript: str,
    *,
    call_session_id: str = "CS-3C",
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


def _make_result(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
    signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        confirmation_signal=signal,
    )


def _mock_control(handler: Any) -> tuple[ControlClient, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": body,
            }
        )
        return handler(request, body)

    client = ControlClient(
        base_url="http://control.test",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(dispatch),
    )
    return client, recorded


@pytest.mark.parametrize(("text", "expected"), [
    ("Yes, block that card", ConfirmationSignal.YES),
    ("Stop, don't block the card", ConfirmationSignal.NO),
    ("Wait, don’t block it yet. First tell me which card you are referring to.", ConfirmationSignal.NO),
    ("What if I don't block the card?", ConfirmationSignal.UNCLEAR),
    ("Yes, block the other card", ConfirmationSignal.UNCLEAR),
    ("Yes, but don't block the card", ConfirmationSignal.UNCLEAR),
])
def test_natural_block_confirmation_is_bound_to_pending_action(text, expected):
    assert classify_confirmation_utterance(text, operation=Operation.REQUEST_CARD_BLOCK) is expected


@pytest.mark.parametrize("language", ["kn", "ta", "bn", "od"])
def test_regional_stt_language_overrides_wrong_nlu_language(language):
    assert _preferred_language("ml", f"{language}-IN") == language


def test_fd_maturity_and_future_rate_followups_use_published_rate(monkeypatch):
    results = iter([
        _make_result(Intent.KB_QUERY, entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12)),
        _make_result(Intent.KB_QUERY, entities=NLUEntities(tenure_months=12)),
        _make_result(Intent.KB_QUERY),
    ])

    async def fake_analyze(*args, **kwargs):
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)
    client, requests = _mock_control(lambda req, body: httpx.Response(200, json=ControlResponse(
        status=ControlStatus.SUCCESS,
        data={"product": "fixed_deposit", "tenure": "12 Months", "rate_pct": 6.35},
    ).model_dump(mode="json")))
    state = ConversationState(call_session_id="CS-3C")
    asyncio.run(process_turn(_make_event("What is the FD rate for one year?"), state, control_client=client))
    estimate = asyncio.run(process_turn(_make_event("If I invest one lakh for one year with annual compounding, how much will I get at maturity?", turn_id="t2"), state, control_client=client))
    assert "106,350.00" in estimate.spoken_response
    future = asyncio.run(process_turn(_make_event("What will the FD rate be next month?", turn_id="t3"), state, control_client=client))
    assert "not been published" in future.spoken_response


def test_mutual_fund_guarantee_answer_requires_source_disclosure(monkeypatch):
    async def fake_analyze(*args, **kwargs):
        return _make_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)
    client, _ = _mock_control(lambda req, body: httpx.Response(200, json=ControlResponse(
        status=ControlStatus.SUCCESS,
        data={"passages": [{"source_id": "risk", "text": "Mutual Fund investments are subject to market risks."}]},
    ).model_dump(mode="json")))
    reply = asyncio.run(process_turn(_make_event("Are mutual fund investment returns guaranteed?"), ConversationState(call_session_id="CS-3C"), control_client=client))
    assert "not guaranteed" in reply.spoken_response
    assert "market risks" in reply.spoken_response


def test_l0_kb_search_success_empty_malformed_refused_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Minimum average monthly balance is INR 5000 for urban branches.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["kb-1"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    # 1. Success at L0 without customer identification
    client_ok, reqs_ok = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "kb-1",
                            "text": "Minimum average monthly balance is INR 5000 for urban branches.",
                            "source_document": "savings_guide.md",
                            "section": "MAB",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-KB-1")
    resp = asyncio.run(
        process_turn(
            _make_event("What is the minimum balance?", call_session_id="CS-KB-1"),
            state,
            control_client=client_ok,
        )
    )
    assert resp.response_type == "kb_query"
    assert "Minimum average monthly balance is five thousand rupees" in resp.spoken_response
    assert state.identified is False
    assert state.auth_status == "not_started"
    assert len(reqs_ok) == 1
    assert reqs_ok[0]["path"] == "/control"
    assert reqs_ok[0]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value

    # 2. Empty passages offers human assistance
    client_empty, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(
                mode="json"
            ),
        )
    )
    empty_resp = asyncio.run(
        process_turn(
            _make_event("Do you offer cryptocurrency custody?"),
            ConversationState(call_session_id="CS-KB-2"),
            control_client=client_empty,
        )
    )
    assert empty_resp.response_type == "kb_query"
    assert "human support" in empty_resp.spoken_response.lower()

    # 3. Malformed payload (invalid JSON / wrong data shape)
    client_malformed, _ = _mock_control(
        lambda req, body: httpx.Response(200, json={"status": "success", "data": {"passages": "bad"}})
    )
    bad_resp = asyncio.run(
        process_turn(
            _make_event("How do I open an account?"),
            ConversationState(call_session_id="CS-KB-3"),
            control_client=client_malformed,
        )
    )
    assert bad_resp.response_type == "kb_query"
    assert "can't access that banking information" in bad_resp.spoken_response.lower()

    # 4. Refused request
    client_refused, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.REFUSED, error_code="invalid_arguments").model_dump(
                mode="json"
            ),
        )
    )
    refused_resp = asyncio.run(
        process_turn(
            _make_event("Explain banking rules"),
            ConversationState(call_session_id="CS-KB-4"),
            control_client=client_refused,
        )
    )
    assert refused_resp.response_type == "kb_query"
    assert "can't access that banking information" in refused_resp.spoken_response.lower()

    # 5. Control API timeout
    def timeout_handler(req: httpx.Request, body: Any) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    client_timeout, _ = _mock_control(timeout_handler)
    timeout_resp = asyncio.run(
        process_turn(
            _make_event("What are NEFT timings?"),
            ConversationState(call_session_id="CS-KB-5"),
            control_client=client_timeout,
        )
    )
    assert timeout_resp.response_type == "kb_query"
    assert "can't access that banking information" in timeout_resp.spoken_response.lower()


def test_kb_query_sanitizes_credentials_and_mobile_before_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.KB_QUERY)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={"passages": []}).model_dump(
                mode="json"
            ),
        )
    )
    asyncio.run(
        process_turn(
            _make_event(
                "My T-PIN is 4821 and mobile 9876543210, what is minimum balance for account 123456789012?"
            ),
            ConversationState(call_session_id="CS-KB-SANITIZE"),
            control_client=client,
        )
    )
    assert len(reqs) == 1
    sent_query = reqs[0]["body"]["arguments"]["query"]
    assert "4821" not in sent_query
    assert "9876543210" not in sent_query
    assert "123456789012" not in sent_query

    # Purely credential input does not trigger SEARCH_KNOWLEDGE
    reqs.clear()
    cred_only = asyncio.run(
        process_turn(
            _make_event("9876543210"),
            ConversationState(call_session_id="CS-KB-SANITIZE-2"),
            control_client=client,
        )
    )
    assert cred_only.response_type == "clarification"
    assert reqs == []


def test_l0_interest_rate_fd_two_turn_tenure_savings_and_loan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.nlu.errors import NLUServiceError
    from app.response.rate_responder import rate_responder

    class _FallbackRateProvider:
        async def generate_structured(self, **kwargs: Any) -> Any:
            raise NLUServiceError("force deterministic fallback")

    monkeypatch.setattr(rate_responder, "_provider_client", _FallbackRateProvider())
    results = iter(
        [
            # Turn 1: FD rate missing tenure
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT),
            ),
            # Turn 2: caller answers 12 months
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(tenure_months=12, senior_citizen=True),
            ),
            # Turn 3: Savings rate lookup
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.SAVINGS),
            ),
            # Turn 4: Loan rate lookup missing loan_type
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.LOAN),
            ),
            # Turn 5: caller specifies personal_loan
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(loan_type="Personal Loan"),
            ),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def rate_handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        args = body["arguments"]
        if args["product"] == "fixed_deposit":
            assert args == {
                "product": "fixed_deposit",
                "tenure_months": 12,
                "tenure_days": 0,
                "senior_citizen": True,
            }
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "product": "fixed_deposit",
                        "tenure": "12 Months",
                        "rate_pct": 7.75,
                        "senior_citizen_rate_applied": True,
                        "senior_citizen_rate_pct": 7.75,
                        "applies_to": "deposits below 3 crore",
                        "effective_date": "2026-01-01",
                    },
                ).model_dump(mode="json"),
            )
        if args["product"] == "savings":
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "product": "savings",
                        "slabs": [
                            {"from_inr": 0, "to_inr_exclusive": 100000, "rate_pct": 3.0},
                        ],
                        "effective_date": "2026-02-01",
                    },
                ).model_dump(mode="json"),
            )
        assert args == {"product": "loan", "loan": "personal_loan"}
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "loan",
                    "loan": "personal_loan",
                    "name": "Personal Loan",
                    "rate_as_printed": "10.75% - 16.50% p.a.",
                    "effective_date": "2026-03-01",
                },
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(rate_handler)
    state = ConversationState(call_session_id="CS-RATE-1")

    ask_tenure = asyncio.run(
        process_turn(_make_event("What is FD interest rate?", call_session_id="CS-RATE-1"), state, control_client=client)
    )
    assert ask_tenure.response_type == "missing_information"
    assert "tenure" in ask_tenure.spoken_response.lower()
    assert state.current_step == "collecting_rate_parameters"
    assert reqs == []

    fd_resp = asyncio.run(
        process_turn(_make_event("12 months for senior citizen", call_session_id="CS-RATE-1"), state, control_client=client)
    )
    assert fd_resp.response_type == "kb_query"
    assert "seven point seven five percent" in fd_resp.spoken_response
    assert "2026-01-01" in fd_resp.spoken_response
    assert state.identified is False
    assert state.current_step == "completed"

    savings_resp = asyncio.run(
        process_turn(_make_event("Savings interest rate?", call_session_id="CS-RATE-1"), state, control_client=client)
    )
    assert savings_resp.response_type == "kb_query"
    assert "one lakh rupees" in savings_resp.spoken_response
    assert "three percent" in savings_resp.spoken_response

    ask_loan = asyncio.run(
        process_turn(_make_event("What is the loan interest rate?", call_session_id="CS-RATE-1"), state, control_client=client)
    )
    assert ask_loan.response_type == "missing_information"
    assert state.current_step == "collecting_rate_parameters"

    loan_resp = asyncio.run(
        process_turn(_make_event("Personal loan", call_session_id="CS-RATE-1"), state, control_client=client)
    )
    assert loan_resp.response_type == "kb_query"
    assert "ten point seven five percent to sixteen point five zero percent p.a." in loan_resp.spoken_response
    assert state.current_step == "completed"


def test_rate_no_rate_refused_malformed_timeout_and_formatter_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.nlu.errors import NLUServiceError
    from app.response.rate_responder import rate_responder

    class _FallbackRateProvider:
        async def generate_structured(self, **kwargs: Any) -> Any:
            raise NLUServiceError("force deterministic fallback")

    monkeypatch.setattr(rate_responder, "_provider_client", _FallbackRateProvider())
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(
            Intent.KB_QUERY,
            entities=NLUEntities(rate_product=RateProduct.LOAN, loan_type="crypto_loan"),
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    # 1. no_rate FAILED from Control
    client_no_rate, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.FAILED, error_code="no_rate").model_dump(
                mode="json"
            ),
        )
    )
    # Also ensure senior_citizen is not inferred when omitted
    no_rate_resp = asyncio.run(
        process_turn(
            _make_event("Crypto loan rate?"),
            ConversationState(call_session_id="CS-NORATE"),
            control_client=client_no_rate,
        )
    )
    assert no_rate_resp.response_type == "kb_query"
    assert "published interest rate" in no_rate_resp.spoken_response.lower()
    assert "senior_citizen" not in reqs[0]["body"]["arguments"]

    # 2. REFUSED from Control (unsupported loan product)
    client_refused, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.REFUSED, error_code="invalid_arguments").model_dump(
                mode="json"
            ),
        )
    )
    refused_state = ConversationState(call_session_id="CS-REFUSED")
    refused_resp = asyncio.run(
        process_turn(
            _make_event("Crypto loan rate?"),
            refused_state,
            control_client=client_refused,
        )
    )
    assert refused_resp.response_type == "missing_information"
    assert refused_state.current_step == "collecting_rate_parameters"
    assert refused_state.entities["rate_product"] == "loan"
    assert "loan_type" not in refused_state.entities

    # 2b. Unrelated REFUSED from Control still returns RATE_UNAVAILABLE
    client_other_refused, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.REFUSED, error_code="operation_not_allowed").model_dump(
                mode="json"
            ),
        )
    )
    other_refused_resp = asyncio.run(
        process_turn(
            _make_event("Crypto loan rate?"),
            ConversationState(call_session_id="CS-OTHER-REFUSED"),
            control_client=client_other_refused,
        )
    )
    assert other_refused_resp.response_type == "kb_query"
    assert "published interest rate" in other_refused_resp.spoken_response.lower()

    # 3. Malformed payload (missing rate fields on SUCCESS)
    client_bad, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={"product": "loan"}).model_dump(
                mode="json"
            ),
        )
    )
    bad_resp = asyncio.run(
        process_turn(
            _make_event("Personal loan rate?"),
            ConversationState(call_session_id="CS-BADRATE"),
            control_client=client_bad,
        )
    )
    assert bad_resp.response_type == "kb_query"
    assert "published interest rate" in bad_resp.spoken_response.lower()

    # 4. Timeout
    def timeout_handler(req: httpx.Request, body: Any) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    client_timeout, _ = _mock_control(timeout_handler)
    timeout_resp = asyncio.run(
        process_turn(
            _make_event("Personal loan rate?"),
            ConversationState(call_session_id="CS-TMRATE"),
            control_client=client_timeout,
        )
    )
    assert timeout_resp.response_type == "kb_query"
    assert "can't access that banking information" in timeout_resp.spoken_response.lower()

    # 5. Formatter invocation verified via spy
    calls: list[Operation] = []
    orig_format = banking_formatter.format_control_response

    def spy_format(op: Operation, resp: ControlResponse | None, lang: str, **kwargs: Any) -> Any:
        calls.append(op)
        return orig_format(op, resp, lang, **kwargs)

    monkeypatch.setattr(banking_formatter, "format_control_response", spy_format)
    client_ok, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"product": "loan", "loan": "personal_loan", "rate_as_printed": "11% p.a."},
            ).model_dump(mode="json"),
        )
    )
    ok_resp = asyncio.run(
        process_turn(
            _make_event("Personal loan rate?"),
            ConversationState(call_session_id="CS-SPY"),
            control_client=client_ok,
        )
    )
    assert calls == [Operation.GET_RATE]
    assert "eleven percent p.a." in ok_resp.spoken_response


def test_human_handoff_success_refused_timeout_malformed_and_sanitized_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.HUMAN_TRANSFER)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    # 1. Success with sanitized prior card context (no transcript/credentials leaked)
    client_ok, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-ABC123",
                data={
                    "transfer_to": "card_and_account_operations",
                    "handoff": {
                        "handoff_id": "HO-ABC123",
                        "queue": "card_and_account_operations",
                    },
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-HO-1",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )
    resp = asyncio.run(
        process_turn(
            _make_event(
                "Transfer me to a human, my T-PIN 4821 OTP 654321 failed",
                call_session_id="CS-HO-1",
            ),
            state,
            control_client=client_ok,
        )
    )
    assert resp.response_type == "human_transfer"
    assert "HO-ABC123" in resp.spoken_response
    assert state.handoff_completed is True
    assert state.handoff_id == "HO-ABC123"
    assert state.handoff_queue == "card_and_account_operations"
    assert len(reqs) == 1
    sent_args = reqs[0]["body"]["arguments"]
    assert sent_args == {
        "reason": "card_issue",
        "intent": "BLOCK_CARD",
        "language": "en",
    }

    # 2. Repeated human handoff on a new turn/message_id does NOT resubmit TRANSFER_TO_AGENT
    resp_repeat = asyncio.run(
        process_turn(
            _make_event("Connect me to agent again", call_session_id="CS-HO-1", turn_id="t2"),
            state,
            control_client=client_ok,
        )
    )
    assert resp_repeat.response_type == "human_transfer"
    assert "HO-ABC123" in resp_repeat.spoken_response
    assert len(reqs) == 1  # No duplicate Control submission

    # 3. Refused handoff never claims agent joined
    client_refused, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.REFUSED, error_code="not_allowed").model_dump(
                mode="json"
            ),
        )
    )
    refused_state = ConversationState(call_session_id="CS-HO-REF")
    refused_resp = asyncio.run(
        process_turn(
            _make_event("Speak to agent"),
            refused_state,
            control_client=client_refused,
        )
    )
    assert refused_resp.response_type == "workflow_unavailable"
    assert refused_state.handoff_completed is False
    assert "could not record" in refused_resp.spoken_response.lower()

    # 4. Timeout handoff
    def timeout_handler(req: httpx.Request, body: Any) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    client_timeout, _ = _mock_control(timeout_handler)
    timeout_resp = asyncio.run(
        process_turn(
            _make_event("Speak to agent"),
            ConversationState(call_session_id="CS-HO-TM"),
            control_client=client_timeout,
        )
    )
    assert timeout_resp.response_type == "workflow_unavailable"

    # 5. Malformed SUCCESS handoff missing queue never claims transfer succeeded
    client_malformed, _ = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data={}).model_dump(mode="json"),
        )
    )
    bad_state = ConversationState(call_session_id="CS-HO-BAD")
    bad_resp = asyncio.run(
        process_turn(
            _make_event("Speak to agent"),
            bad_state,
            control_client=client_malformed,
        )
    )
    assert bad_resp.response_type == "workflow_unavailable"
    assert bad_state.handoff_completed is False


def test_websocket_duplicate_message_does_not_duplicate_handoff_or_kb_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.HUMAN_TRANSFER)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def ws_handler(req: httpx.Request, body: Any) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/sessions/CS-WS-DUP-3C":
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-WS-DUP-3C",
                    "auth_level": "L0",
                    "identified": False,
                    "masked_mobile": None,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-WS-1",
                data={"transfer_to": "general_relationship"},
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(ws_handler)
    monkeypatch.setattr(control_client_module, "control_client", client)

    shared_msg_id = str(uuid4())
    payload = {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": shared_msg_id,
        "call_session_id": "CS-WS-DUP-3C",
        "turn_id": "t1",
        "occurred_at": datetime.now(UTC).isoformat(),
        "transcript": "Connect me to human agent",
        "stt_confidence": 0.98,
        "detected_language": "en",
        "barge_in": False,
    }
    with TestClient(app).websocket_connect("/ws/call/CS-WS-DUP-3C") as ws:
        ws.receive_json()  # greeting
        ws.send_json(payload)
        first = ws.receive_json()
        ws.send_json(payload)
        second = ws.receive_json()

    assert first["message_id"] == second["message_id"]
    assert "HO-WS-1" in first["spoken_response"]
    control_posts = [r for r in reqs if r["path"] == "/control"]
    assert len(control_posts) == 1


def test_security_routing_money_transfer_personal_auth_and_card_block_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _make_result(
                Intent.OTHER_BANKING_ACTION,
                entities=NLUEntities(amount=5000.0, currency="INR"),
            ),
            _make_result(Intent.PERSONAL_BANKING_QUERY),
            _make_result(
                Intent.BLOCK_CARD,
                entities=NLUEntities(card_type=CardType.DEBIT),
            ),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def router_handler(req: httpx.Request, body: Any) -> httpx.Response:
        if req.method == "GET" and req.url.path.startswith("/sessions/"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-SEC",
                    "auth_level": "L0",
                    "identified": False,
                    "masked_mobile": None,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        raise AssertionError(f"Unexpected control call: {req.method} {req.url.path} {body}")

    client, reqs = _mock_control(router_handler)

    # 1. Money transfer stays unsupported and never triggers transfer or handoff
    transfer_state = ConversationState(call_session_id="CS-SEC")
    transfer_resp = asyncio.run(
        process_turn(
            _make_event("Transfer 5000 rupees to my friend", call_session_id="CS-SEC"),
            transfer_state,
            control_client=client,
        )
    )
    assert transfer_resp.response_type == "other_banking_action"
    assert reqs == []

    # 2. Personal banking query still enforces Section C session identification
    personal_state = ConversationState(call_session_id="CS-SEC")
    personal_resp = asyncio.run(
        process_turn(
            _make_event("What is my account balance?", call_session_id="CS-SEC"),
            personal_state,
            control_client=client,
        )
    )
    assert personal_resp.response_type == "identification_required"
    assert personal_state.current_step == "awaiting_mobile_number"

    # 3. Card block still triggers existing identification step when unauthenticated
    card_state = ConversationState(call_session_id="CS-SEC")
    card_resp = asyncio.run(
        process_turn(
            _make_event("Block my debit card", call_session_id="CS-SEC"),
            card_state,
            control_client=client,
        )
    )
    assert card_resp.response_type == "identification_required"
    assert card_state.current_step == "awaiting_mobile_number"


@pytest.mark.parametrize("language", tuple(lang.value for lang in SupportedLanguage))
def test_step3c_kb_rate_and_handoff_localized_for_all_languages(
    monkeypatch: pytest.MonkeyPatch,
    language: str,
) -> None:
    results = iter(
        [
            _make_result(Intent.KB_QUERY, language=language),
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT),
                language=language,
            ),
            _make_result(Intent.HUMAN_TRANSFER, language=language),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.SEARCH_KNOWLEDGE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={"passages": []},
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-LANG-1",
                data={"transfer_to": "general_relationship"},
            ).model_dump(mode="json"),
        )

    client, _ = _mock_control(handler)
    state = ConversationState(call_session_id=f"CS-{language}")

    kb_resp = asyncio.run(
        process_turn(_make_event("Info", language=language), state, control_client=client)
    )
    rate_ask = asyncio.run(
        process_turn(_make_event("FD rate", language=language), state, control_client=client)
    )
    ho_resp = asyncio.run(
        process_turn(_make_event("Agent", language=language), state, control_client=client)
    )
    for resp in (kb_resp, rate_ask, ho_resp):
        assert resp.response_language == language
        assert resp.spoken_response
        assert "{" not in resp.spoken_response
        assert "}" not in resp.spoken_response
    assert "HO-LANG-1" in ho_resp.spoken_response


def test_invalid_negative_zero_and_overlimit_rate_inputs_never_reach_section_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=180),
            ),
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=0, tenure_days=0),
            ),
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.LOAN, loan_type="1234"),
            ),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    client, reqs = _mock_control(lambda req, body: pytest.fail("Section C should not be called"))

    # 1. > 3650 days tenure rejected locally
    over_resp = asyncio.run(
        process_turn(
            _make_event("15 year FD rate?"),
            ConversationState(call_session_id="CS-OVERLIMIT"),
            control_client=client,
        )
    )
    assert over_resp.response_type == "kb_query"
    assert "published interest rate" in over_resp.spoken_response.lower()

    # 2. Zero tenure asks clarification locally
    zero_resp = asyncio.run(
        process_turn(
            _make_event("0 months FD rate?"),
            ConversationState(call_session_id="CS-ZERO"),
            control_client=client,
        )
    )
    assert zero_resp.response_type == "missing_information"

    # 3. Invalid non-alphabetic loan key rejected locally
    bad_loan_resp = asyncio.run(
        process_turn(
            _make_event("1234 loan rate?"),
            ConversationState(call_session_id="CS-BADLOAN"),
            control_client=client,
        )
    )
    assert bad_loan_resp.response_type == "kb_query"

    # 4. Defensive check against negative mixed tenure already in state.entities
    neg_state = ConversationState(
        call_session_id="CS-NEG",
        current_intent=Intent.KB_QUERY.value,
        current_step="collecting_rate_parameters",
        entities={"rate_product": "fixed_deposit", "tenure_months": -6, "tenure_days": 10},
    )

    async def unknown_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.UNKNOWN)

    monkeypatch.setattr(nlu_service, "analyze", unknown_analyze)
    neg_resp = asyncio.run(
        process_turn(
            _make_event("please check", call_session_id="CS-NEG"),
            neg_state,
            control_client=client,
        )
    )
    assert neg_resp.response_type == "kb_query"
    assert reqs == []


def test_later_legitimate_handoff_in_new_context_or_after_failure_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.HUMAN_TRANSFER)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    attempt = 0

    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise httpx.ReadTimeout("temporary timeout", request=req)
        queue = (
            "fraud_and_disputes"
            if body["arguments"]["reason"] == "lost_or_stolen"
            else "general_relationship"
        )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id=f"HO-{attempt}",
                data={"transfer_to": queue},
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-HO-LATER")

    # 1. Timeout fails safely; later retry succeeds
    failed = asyncio.run(process_turn(_make_event("Agent please"), state, control_client=client))
    assert failed.response_type == "workflow_unavailable"
    assert state.handoff_completed is False

    first_ok = asyncio.run(process_turn(_make_event("Try agent again", turn_id="t2"), state, control_client=client))
    assert first_ok.response_type == "human_transfer"
    assert "HO-2" in first_ok.spoken_response
    assert len(reqs) == 2

    # 2. Same context repeat does not call Control again
    repeat_same = asyncio.run(process_turn(_make_event("Agent", turn_id="t3"), state, control_client=client))
    assert "HO-2" in repeat_same.spoken_response
    assert len(reqs) == 2

    # 3. Later distinct context (lost card) triggers a fresh legitimate handoff check
    state.current_intent = Intent.BLOCK_CARD.value
    state.entities = {"card_reason": "LOST"}
    lost_ok = asyncio.run(process_turn(_make_event("Transfer for lost card", turn_id="t4"), state, control_client=client))
    assert lost_ok.response_type == "human_transfer"
    assert "HO-3" in lost_ok.spoken_response
    assert len(reqs) == 3
    assert reqs[2]["body"]["arguments"]["reason"] == "lost_or_stolen"


def test_workflow_switch_acceptance_to_general_kb_searches_original_sanitized_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _make_result(Intent.KB_QUERY),
            _make_result(Intent.CONFIRMATION, signal=ConfirmationSignal.YES),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    class _MockSwitchKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="Branches operate 9:30 AM to 4:00 PM.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["kb-2"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockSwitchKBProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {"source_id": "kb-2", "text": "Branches operate 9:30 AM to 4:00 PM."}
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(
        call_session_id="CS-SW-KB",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="selecting_card",
        entities={"card_type": "DEBIT"},
    )

    ask_switch = asyncio.run(
        process_turn(
            _make_event("What are your branch timings? My mobile is 9876543210", call_session_id="CS-SW-KB"),
            state,
            control_client=client,
        )
    )
    assert ask_switch.response_type == "workflow_switch_confirmation"
    assert state.pending_switch is not None
    assert state.pending_switch.target_query is not None
    assert "9876543210" not in state.pending_switch.target_query
    assert reqs == []

    accepted = asyncio.run(
        process_turn(_make_event("Yes", call_session_id="CS-SW-KB", turn_id="t2"), state, control_client=client)
    )
    assert accepted.response_type == "kb_query"
    assert "9:30 AM to 4:00 PM" in accepted.spoken_response
    assert len(reqs) == 1
    sent_query = reqs[0]["body"]["arguments"]["query"]
    assert "branch timings" in sent_query
    assert "Yes" not in sent_query
    assert "9876543210" not in sent_query


@pytest.mark.parametrize(
    ("transcript", "language", "spurious_entities"),
    [
        (
            "What are the benefits of AU Swadesh Savings Account?",
            "en",
            NLUEntities(rate_product=RateProduct.SAVINGS),
        ),
        (
            "What are the benefits of a savings account?",
            "en",
            NLUEntities(rate_product=RateProduct.SAVINGS),
        ),
        (
            "What are the benefits of AU Home Loan?",
            "en",
            NLUEntities(rate_product=RateProduct.LOAN, loan_type="housing_lap"),
        ),
        (
            "Tell me features of Fixed Deposit",
            "en",
            NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT),
        ),
        (
            "AU स्वदेश सेविंग्स अकाउंट के क्या फायदे हैं?",
            "hi",
            NLUEntities(rate_product=RateProduct.SAVINGS),
        ),
        (
            "സേവിംഗ്സ് അക്കൗണ്ടിന്റെ ഗുണങ്ങൾ എന്തൊക്കെയാണ്?",
            "ml",
            NLUEntities(rate_product=RateProduct.SAVINGS),
        ),
    ],
)
def test_non_rate_kb_questions_never_route_to_get_rate_even_with_spurious_rate_product(
    monkeypatch: pytest.MonkeyPatch,
    transcript: str,
    language: str,
    spurious_entities: NLUEntities,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(
            Intent.KB_QUERY,
            entities=spurious_entities,
            language=language,
        )

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    class _MockNonRateProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="AU Swadesh Savings Account offers 5% cashback.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["docx_swadesh"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockNonRateProvider())

    client, reqs = _mock_control(
        lambda req, body: httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "docx_swadesh",
                            "text": "AU Swadesh Savings Account offers 5% cashback.",
                            "source_document": "CASA+TD KB.docx",
                            "section": "Key Benefits",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )
    )
    state = ConversationState(call_session_id="CS-NON-RATE-GUARD")
    resp = asyncio.run(
        process_turn(
            _make_event(transcript, call_session_id="CS-NON-RATE-GUARD", language=language),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "kb_query"
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value
    assert "rate_product" not in state.entities
    assert "loan_type" not in state.entities


@pytest.mark.parametrize(
    ("transcript", "language", "entities", "expected_product"),
    [
        (
            "What is the savings account interest rate?",
            "en",
            NLUEntities(rate_product=RateProduct.SAVINGS),
            "savings",
        ),
        (
            "What is the 1 year FD interest rate?",
            "en",
            NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
            "fixed_deposit",
        ),
        (
            "सेविंग्स अकाउंट की ब्याज दर क्या है?",
            "hi",
            NLUEntities(rate_product=RateProduct.SAVINGS),
            "savings",
        ),
        (
            "സേവിംഗ്സ് അക്കൗണ്ട് പലിശ നിരക്ക് എത്രയാണ്?",
            "ml",
            NLUEntities(rate_product=RateProduct.SAVINGS),
            "savings",
        ),
    ],
)
def test_genuine_multilingual_rate_questions_still_route_to_get_rate(
    monkeypatch: pytest.MonkeyPatch,
    transcript: str,
    language: str,
    entities: NLUEntities,
    expected_product: str,
) -> None:
    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return _make_result(Intent.KB_QUERY, entities=entities, language=language)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    def rate_handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["arguments"]["product"] == "savings":
            data = {
                "product": "savings",
                "slabs": [{"from_inr": 0, "to_inr_exclusive": 100000, "rate_pct": 2.5}],
                "effective_date": "2026-04-23",
            }
        else:
            data = {
                "product": "fixed_deposit",
                "tenure": "12 Months",
                "rate_pct": 7.25,
                "applies_to": "deposits below 3 crore",
                "effective_date": "2026-04-23",
            }
        return httpx.Response(
            200,
            json=ControlResponse(status=ControlStatus.SUCCESS, data=data).model_dump(mode="json"),
        )

    client, reqs = _mock_control(rate_handler)
    state = ConversationState(call_session_id="CS-RATE-OK")
    resp = asyncio.run(
        process_turn(
            _make_event(transcript, call_session_id="CS-RATE-OK", language=language),
            state,
            control_client=client,
        )
    )

    assert resp.response_type == "kb_query"
    assert len(reqs) == 1
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value
    assert reqs[0]["body"]["arguments"]["product"] == expected_product


def test_collecting_rate_parameters_followup_preserved_and_non_rate_interrupt_handled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT),
            ),
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(tenure_months=12),
            ),
            _make_result(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.SAVINGS),
            ),
        ]
    )

    async def fake_analyze(*args: Any, **kwargs: Any) -> NLUResult:
        return next(results)

    monkeypatch.setattr(nlu_service, "analyze", fake_analyze)

    class _MockKBProvider:
        async def generate_structured(self, **kwargs: Any) -> str:
            return KBGroundedAnswer(
                answer="AU Swadesh Savings Account gives 5% cashback.",
                grounded=True,
                insufficient_evidence=False,
                used_source_ids=["docx_swadesh"],
            ).model_dump_json()

    monkeypatch.setattr(kb_responder, "_provider_client", _MockKBProvider())

    def handler(req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if body["operation"] == Operation.GET_RATE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "product": "fixed_deposit",
                        "tenure": "12 Months",
                        "rate_pct": 7.25,
                        "applies_to": "deposits below 3 crore",
                        "effective_date": "2026-04-23",
                    },
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "docx_swadesh",
                            "text": "AU Swadesh Savings Account gives 5% cashback.",
                            "source_document": "CASA+TD KB.docx",
                            "section": "Key Benefits",
                        }
                    ]
                },
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(handler)
    state = ConversationState(call_session_id="CS-COLLECT-PRESERVE")

    ask = asyncio.run(
        process_turn(_make_event("What is FD interest rate?", call_session_id="CS-COLLECT-PRESERVE"), state, control_client=client)
    )
    assert ask.response_type == "missing_information"
    assert state.current_step == "collecting_rate_parameters"

    # Follow-up "12 months" (no 'rate' word) must continue active GET_RATE flow
    fd_ok = asyncio.run(
        process_turn(_make_event("12 months", call_session_id="CS-COLLECT-PRESERVE", turn_id="t2"), state, control_client=client)
    )
    assert "seven point two five percent" in fd_ok.spoken_response
    assert reqs[0]["body"]["operation"] == Operation.GET_RATE.value

    # Subsequent non-rate benefits question with spurious rate_product routes to SEARCH_KNOWLEDGE
    kb_ok = asyncio.run(
        process_turn(
            _make_event("What are the benefits of AU Swadesh Savings Account?", call_session_id="CS-COLLECT-PRESERVE", turn_id="t3"),
            state,
            control_client=client,
        )
    )
    assert "five percent cashback" in kb_ok.spoken_response
    assert reqs[1]["body"]["operation"] == Operation.SEARCH_KNOWLEDGE.value
