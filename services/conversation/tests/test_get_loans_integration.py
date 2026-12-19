"""Integration and multilingual regression tests for GET_LOANS."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AgentResponseEvent,
    AuthLevel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import (
    ControlClient,
    ControlConnectionError,
    SessionStatus,
)
from app.handlers.conversation import process_turn
from app.main import app
from app.nlu import nlu_service
from app.nlu.prompts import SYSTEM_INSTRUCTIONS
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.response import ResponseKey, response_service
from app.state import state_manager
from app.state.conversation_state import ConversationState


class _FakeLoanControlClient:
    """In-memory Section C double for GET_LOANS and GET_RATE flows."""

    is_configured = True

    def __init__(
        self,
        *,
        loans: list[dict[str, Any]] | None = None,
        identified: bool = True,
        auth_level: AuthLevel = AuthLevel.L2_VERIFIED,
        force_status: ControlStatus | None = None,
        force_error_code: str | None = None,
        raise_error: bool = False,
    ) -> None:
        self.loans = loans if loans is not None else []
        self.identified = identified
        self.auth_level = auth_level
        self.force_status = force_status
        self.force_error_code = force_error_code
        self.raise_error = raise_error
        self.requests: list[ControlRequest] = []

    async def get_session_status(self, call_session_id: str) -> SessionStatus:
        return SessionStatus(
            call_session_id=call_session_id,
            identified=self.identified,
            auth_level=self.auth_level,
            attempts_left=3,
            verification_locked=False,
        )

    async def submit_control(self, request: ControlRequest) -> ControlResponse:
        self.requests.append(request)
        if self.raise_error:
            raise ControlConnectionError("Simulated Section C outage")
        if self.force_status is not None:
            return ControlResponse(
                status=self.force_status,
                error_code=self.force_error_code or "forced_error",
                message="Forced error response.",
            )
        if request.operation is Operation.GET_RATE:
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "product": "loan",
                    "loan_key": request.arguments.get("loan", "personal_loan"),
                    "loan_label": "Personal Loan",
                    "rate_pct": "10.75",
                    "applies_to": "regular",
                },
            )
        if request.operation is Operation.GET_LOANS:
            if self.auth_level is not AuthLevel.L2_VERIFIED:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                )
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"loans": self.loans},
            )
        raise AssertionError(f"Unexpected operation: {request.operation}")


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


def test_websocket_l0_to_l1_to_l2_get_loans_multi_record_and_no_duplicate_exec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-LOAN-E2E-01"
    recorded: list[tuple[str, str, dict[str, Any] | None]] = []
    auth_state = {"identified": False, "auth_level": "L0"}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        recorded.append((request.method, request.url.path, body))
        if request.method == "GET" and request.url.path == f"/sessions/{call_id}":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": auth_state["identified"],
                    "auth_level": auth_state["auth_level"],
                    "masked_mobile": "98XXXXXX10" if auth_state["identified"] else None,
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        if request.method == "POST" and request.url.path == f"/sessions/{call_id}/identify":
            auth_state["identified"] = True
            auth_state["auth_level"] = "L1"
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": True,
                    "auth_level": "L1",
                    "masked_mobile": "98XXXXXX10",
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        if request.method == "POST" and request.url.path == "/control":
            assert body is not None
            assert body["operation"] == "get_loans"
            assert body["arguments"] == {}
            if auth_state["auth_level"] != "L2":
                return httpx.Response(
                    200,
                    json=ControlResponse(
                        status=ControlStatus.REQUIRES,
                        requires=Requirement.AUTH_LEVEL,
                        required_auth_level=AuthLevel.L2_VERIFIED,
                    ).model_dump(mode="json"),
                )
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "loans": [
                            {
                                "loan_ref": "loan_secret_ref_1",
                                "outstanding": "250000.00",
                                "emi_amount": "12500.00",
                                "emis_paid": 12,
                                "emis_left": 24,
                                "next_emi_date": "2027-01-05",
                            },
                            {
                                "loan_ref": "loan_secret_ref_2",
                                "outstanding": "80000.00",
                                "emi_amount": "4500.00",
                                "emis_paid": 6,
                                "emis_left": 18,
                                "next_emi_date": "2027-01-15",
                            },
                        ]
                    },
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected HTTP call: {request.method} {request.url.path}")

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)
    _stub_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()  # greeting

        # Turn 1 (L0): ask for loans -> IDENTIFICATION_REQUIRED (no loan data exposed)
        ws.send_json(
            _transcript("Show me my loans", call_id=call_id, turn_id="t1").model_dump(mode="json")
        )
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "250000" not in r1.spoken_response

        # Turn 2: mobile number -> L1 -> resumes GET_LOANS -> VERIFICATION_REQUIRED
        ws.send_json(
            _transcript("9876543210", call_id=call_id, turn_id="t2").model_dump(mode="json")
        )
        r2 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r2.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "250000" not in r2.spoken_response
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is not None
        assert st.pending_control_request.operation is Operation.GET_LOANS
        assert st.pending_control_request.origin_turn_id == "t2"

        # Turn 3a: failed T-PIN preserves pending request and never exposes loan data
        ws.send_json(
            VerificationResultEvent(
                event="verification_result",
                schema_version=1,
                message_id=uuid4(),
                call_session_id=call_id,
                turn_id="t2",
                occurred_at=datetime.now(UTC),
                verified=False,
                auth_level=AuthLevel.L1_IDENTIFIED,
                attempts_left=2,
                verification_locked=False,
                reason="wrong_pin",
            ).model_dump(mode="json")
        )
        r_fail = AgentResponseEvent.model_validate(ws.receive_json())
        assert r_fail.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "250000" not in r_fail.spoken_response

        # Turn 3b: successful T-PIN -> retries GET_LOANS with origin_turn_id="t2"
        auth_state["auth_level"] = "L2"
        ws.send_json(
            VerificationResultEvent(
                event="verification_result",
                schema_version=1,
                message_id=uuid4(),
                call_session_id=call_id,
                turn_id="t2",
                occurred_at=datetime.now(UTC),
                verified=True,
                auth_level=AuthLevel.L2_VERIFIED,
                attempts_left=3,
                verification_locked=False,
            ).model_dump(mode="json")
        )
        r3 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert r3.turn_id == "t2"
        assert "2027-01-05" in r3.spoken_response
        assert "2027-01-15" in r3.spoken_response
        assert "loan_secret_ref" not in r3.spoken_response

        # Duplicate verification event must not re-execute GET_LOANS
        ws.send_json(
            VerificationResultEvent(
                event="verification_result",
                schema_version=1,
                message_id=uuid4(),
                call_session_id=call_id,
                turn_id="t2",
                occurred_at=datetime.now(UTC),
                verified=True,
                auth_level=AuthLevel.L2_VERIFIED,
                attempts_left=3,
                verification_locked=False,
            ).model_dump(mode="json")
        )
        dup_reply = ws.receive_json()
        assert dup_reply["event"] == "error"

        control_posts = [c for c in recorded if c[0] == "POST" and c[1] == "/control"]
        assert len(control_posts) == 2
        assert control_posts[1][2]["turn_id"] == "t2"
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is None
        assert st.current_step == "completed"


def test_get_loans_zero_one_refused_failed_and_control_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # 1. Zero loans
        st_zero = ConversationState(call_session_id="CS-LOAN-ZERO", current_language="en")
        client_zero = _FakeLoanControlClient(loans=[], auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_zero = await process_turn(
            _transcript("Show me my loans", call_id="CS-LOAN-ZERO", turn_id="t1"),
            st_zero,
            control_client=client_zero,
        )
        assert r_zero.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert r_zero.spoken_response == response_service.get_response(
            ResponseKey.LOANS_EMPTY, "en"
        ).text

        # 2. One loan
        st_one = ConversationState(call_session_id="CS-LOAN-ONE", current_language="en")
        client_one = _FakeLoanControlClient(
            loans=[
                {
                    "loan_ref": "loan_internal_1",
                    "outstanding": "120000.00",
                    "emi_amount": "6000.00",
                    "emis_paid": 10,
                    "emis_left": 14,
                    "next_emi_date": "2027-02-01",
                }
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_one = await process_turn(
            _transcript("What is my outstanding loan amount?", call_id="CS-LOAN-ONE", turn_id="t1"),
            st_one,
            control_client=client_one,
        )
        assert r_one.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "2027-02-01" in r_one.spoken_response
        assert "loan_internal_1" not in r_one.spoken_response

        # 3. Section C REFUSED
        st_ref = ConversationState(call_session_id="CS-LOAN-REF", current_language="en")
        client_ref = _FakeLoanControlClient(
            auth_level=AuthLevel.L2_VERIFIED,
            force_status=ControlStatus.REFUSED,
            force_error_code="operation_not_allowed",
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_ref = await process_turn(
            _transcript("Show my loans", call_id="CS-LOAN-REF", turn_id="t1"),
            st_ref,
            control_client=client_ref,
        )
        assert r_ref.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert st_ref.pending_control_request is None

        # 4. Section C FAILED
        st_fail = ConversationState(call_session_id="CS-LOAN-FAIL", current_language="en")
        client_fail = _FakeLoanControlClient(
            auth_level=AuthLevel.L2_VERIFIED,
            force_status=ControlStatus.FAILED,
            force_error_code="bank_unavailable",
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_fail = await process_turn(
            _transcript("Show my loans", call_id="CS-LOAN-FAIL", turn_id="t1"),
            st_fail,
            control_client=client_fail,
        )
        assert r_fail.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert st_fail.backend_failures == 1

        # 5. ControlClientError
        st_err = ConversationState(call_session_id="CS-LOAN-ERR", current_language="en")
        client_err = _FakeLoanControlClient(auth_level=AuthLevel.L2_VERIFIED, raise_error=True)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_err = await process_turn(
            _transcript("Show my loans", call_id="CS-LOAN-ERR", turn_id="t1"),
            st_err,
            control_client=client_err,
        )
        assert r_err.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert st_err.backend_failures == 1

    asyncio.run(_run())


def test_locked_verification_clears_pending_get_loans_and_offers_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-LOAN-LOCKED"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "call_session_id": call_id,
                    "identified": True,
                    "auth_level": "L1",
                    "masked_mobile": "98XXXXXX10",
                    "attempts_left": 3,
                    "verification_locked": False,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REQUIRES,
                requires=Requirement.AUTH_LEVEL,
                required_auth_level=AuthLevel.L2_VERIFIED,
            ).model_dump(mode="json"),
        )

    client = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(control_client_module, "control_client", client)
    _stub_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Show me my loans", call_id=call_id, turn_id="t1").model_dump(mode="json"))
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.VERIFICATION_REQUIRED

        ws.send_json(
            VerificationResultEvent(
                event="verification_result",
                schema_version=1,
                message_id=uuid4(),
                call_session_id=call_id,
                turn_id="t1",
                occurred_at=datetime.now(UTC),
                verified=False,
                auth_level=AuthLevel.L1_IDENTIFIED,
                attempts_left=0,
                verification_locked=True,
                reason="locked",
            ).model_dump(mode="json")
        )
        r_lock = AgentResponseEvent.model_validate(ws.receive_json())
        assert r_lock.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "locked" in r_lock.spoken_response.lower()
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.verification_locked is True
        assert st.pending_control_request is None
        assert st.pending_escalation is True
        assert st.escalation_reason == "account_issue"


@pytest.mark.parametrize(
    ("lang", "personal_utterance", "public_utterance", "loan_type"),
    [
        ("en", "What is the interest rate on my existing loan?", "What is the personal loan interest rate?", "personal_loan"),
        ("hi", "मेरे मौजूदा लोन की ब्याज दर क्या है?", "पर्सनल लोन की ब्याज दर क्या है?", "personal_loan"),
        ("hinglish", "Mera existing loan ka rate kya hai?", "Personal loan ka current rate kya hai?", "personal_loan"),
        ("ml", "എന്റെ ലോൺ വിവരങ്ങൾ കാണിക്കൂ", "ഹോം ലോൺ പലിശ നിരക്ക് എത്രയാണ്?", "housing_lap"),
    ],
)
def test_multilingual_personal_loan_vs_public_loan_rate_routing(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
    personal_utterance: str,
    public_utterance: str,
    loan_type: str,
) -> None:
    # Verify prompt rules cover all four languages for personal vs public loan disambiguation
    assert "What is the interest rate on my existing loan?" in SYSTEM_INSTRUCTIONS
    assert "मेरे मौजूदा लोन की ब्याज दर क्या है?" in SYSTEM_INSTRUCTIONS
    assert "Mera existing loan ka rate kya hai?" in SYSTEM_INSTRUCTIONS
    assert "എന്റെ ലോൺ വിവരങ്ങൾ കാണിക്കൂ" in SYSTEM_INSTRUCTIONS
    assert "Personal loan ka current rate kya hai?" in SYSTEM_INSTRUCTIONS

    async def _run() -> None:
        call_id = f"CS-LOAN-ML-{lang}"
        state = ConversationState(call_session_id=call_id, current_language=lang)
        client = _FakeLoanControlClient(
            loans=[
                {
                    "loan_ref": "loan_ml_1",
                    "outstanding": "100000.00",
                    "emi_amount": "5000.00",
                    "emis_paid": 5,
                    "emis_left": 15,
                    "next_emi_date": "2027-03-01",
                }
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(rate_product="loan", loan_type=loan_type),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r_personal = await process_turn(
            _transcript(personal_utterance, call_id=call_id, turn_id="t1", lang=lang),
            state,
            control_client=client,
        )
        assert r_personal.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert r_personal.response_language == lang
        assert client.requests[0].operation is Operation.GET_LOANS

        r_public = await process_turn(
            _transcript(public_utterance, call_id=call_id, turn_id="t2", lang=lang),
            state,
            control_client=client,
        )
        assert r_public.response_type is ResponseType.KB_QUERY
        assert r_public.response_language == lang
        assert client.requests[1].operation is Operation.GET_RATE

    asyncio.run(_run())
