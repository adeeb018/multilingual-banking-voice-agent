"""Integration and multilingual regression tests for GET_FDS."""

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
    Decision,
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


class _FakeFDControlClient:
    """In-memory Section C double for GET_FDS and GET_RATE flows."""

    is_configured = True

    def __init__(
        self,
        *,
        fds: list[dict[str, Any]] | None = None,
        identified: bool = True,
        auth_level: AuthLevel = AuthLevel.L2_VERIFIED,
        force_status: ControlStatus | None = None,
        force_error_code: str | None = None,
        raise_error: bool = False,
    ) -> None:
        self.fds = fds if fds is not None else []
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
                    "product": request.arguments.get("product", "fixed_deposit"),
                    "tenure": "90 days",
                    "rate_pct": "6.50",
                    "applies_to": "regular",
                },
            )
        if request.operation is Operation.GET_FDS:
            if self.auth_level is not AuthLevel.L2_VERIFIED:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                )
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"fds": self.fds},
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


def test_websocket_l0_to_l1_to_l2_get_fds_multi_record_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-FD-E2E-01"
    recorded: list[tuple[str, str, dict[str, Any] | None]] = []
    auth_state = {"identified": False, "auth_level": "L0", "locked": False}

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
                    "verification_locked": auth_state["locked"],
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
            assert body["operation"] == "get_fds"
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
                        "fds": [
                            {
                                "fd_ref": "fd_secret_ref_1",
                                "amount": "100000.00",
                                "interest_rate": "7.25",
                                "maturity_date": "2027-06-15",
                            },
                            {
                                "fd_ref": "fd_secret_ref_2",
                                "amount": "50000.00",
                                "interest_rate": "6.80",
                                "maturity_date": "2028-01-10",
                            },
                        ]
                    },
                ).model_dump(mode="json"),
            )
        raise AssertionError(f"Unexpected HTTP call: {request.method} {request.url.path}")

    client = ControlClient(
        base_url="http://control.test",
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(control_client_module, "control_client", client)
    _stub_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()  # greeting

        # Turn 1 (L0): ask for fixed deposits -> IDENTIFICATION_REQUIRED
        ws.send_json(
            _transcript("Show me my fixed deposits", call_id=call_id, turn_id="t1").model_dump(mode="json")
        )
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED

        # Turn 2: mobile number -> L1 -> resumes GET_FDS -> VERIFICATION_REQUIRED
        ws.send_json(
            _transcript("9876543210", call_id=call_id, turn_id="t2").model_dump(mode="json")
        )
        r2 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r2.response_type is ResponseType.VERIFICATION_REQUIRED
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is not None
        assert st.pending_control_request.operation is Operation.GET_FDS
        assert st.pending_control_request.origin_turn_id == "t2"

        # Turn 3a: failed T-PIN attempt preserves pending request and origin_turn_id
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
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is not None
        assert st.pending_control_request.origin_turn_id == "t2"

        # Turn 3b: successful T-PIN -> retries GET_FDS with origin_turn_id="t2" -> multi-FD response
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
        assert "2027-06-15" in r3.spoken_response
        assert "2028-01-10" in r3.spoken_response
        assert "fd_secret_ref" not in r3.spoken_response

        control_posts = [c for c in recorded if c[0] == "POST" and c[1] == "/control"]
        assert len(control_posts) == 2
        assert control_posts[1][2]["turn_id"] == "t2"
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is None
        assert st.current_step == "completed"


def test_get_fds_zero_one_and_locked_verification_and_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # 1. Zero FD records
        st_zero = ConversationState(call_session_id="CS-FD-ZERO", current_language="en")
        client_zero = _FakeFDControlClient(fds=[], auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp_zero = await process_turn(
            _transcript("Show my fixed deposits", call_id="CS-FD-ZERO", turn_id="t1"),
            st_zero,
            control_client=client_zero,
        )
        assert resp_zero.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert resp_zero.spoken_response == response_service.get_response(
            ResponseKey.FDS_EMPTY, "en"
        ).text

        # 2. One FD record
        st_one = ConversationState(call_session_id="CS-FD-ONE", current_language="en")
        client_one = _FakeFDControlClient(
            fds=[
                {
                    "fd_ref": "fd_1",
                    "amount": "200000.00",
                    "interest_rate": "7.50",
                    "maturity_date": "2027-03-20",
                }
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp_one = await process_turn(
            _transcript("Tell me about my FD", call_id="CS-FD-ONE", turn_id="t1"),
            st_one,
            control_client=client_one,
        )
        assert resp_one.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "2027-03-20" in resp_one.spoken_response
        assert "fd_1" not in resp_one.spoken_response

        # 3. Section C REFUSED
        st_ref = ConversationState(call_session_id="CS-FD-REF", current_language="en")
        client_ref = _FakeFDControlClient(
            auth_level=AuthLevel.L2_VERIFIED,
            force_status=ControlStatus.REFUSED,
            force_error_code="operation_not_allowed",
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp_ref = await process_turn(
            _transcript("Show my FDs", call_id="CS-FD-REF", turn_id="t1"),
            st_ref,
            control_client=client_ref,
        )
        assert resp_ref.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert st_ref.pending_control_request is None

        # 4. Section C FAILED
        st_fail = ConversationState(call_session_id="CS-FD-FAIL", current_language="en")
        client_fail = _FakeFDControlClient(
            auth_level=AuthLevel.L2_VERIFIED,
            force_status=ControlStatus.FAILED,
            force_error_code="bank_unavailable",
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp_fail = await process_turn(
            _transcript("Show my FDs", call_id="CS-FD-FAIL", turn_id="t1"),
            st_fail,
            control_client=client_fail,
        )
        assert resp_fail.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert st_fail.backend_failures == 1

        # 5. ControlClientError handling
        st_err = ConversationState(call_session_id="CS-FD-ERR", current_language="en")
        client_err = _FakeFDControlClient(auth_level=AuthLevel.L2_VERIFIED, raise_error=True)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp_err = await process_turn(
            _transcript("Show my FDs", call_id="CS-FD-ERR", turn_id="t1"),
            st_err,
            control_client=client_err,
        )
        assert resp_err.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert st_err.backend_failures == 1

    asyncio.run(_run())


def test_locked_verification_clears_pending_get_fds_and_offers_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-FD-LOCKED"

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
                entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Show my fixed deposits", call_id=call_id, turn_id="t1").model_dump(mode="json"))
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


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_missing_personal_query_type_clarifies_instead_of_defaulting_to_accounts(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
) -> None:
    async def _run() -> None:
        call_id = f"CS-CLARIFY-PQ-{lang}"
        state = ConversationState(call_session_id=call_id, current_language=lang)
        client = _FakeFDControlClient(
            fds=[{"fd_ref": "fd_1", "amount": "100000.00", "interest_rate": "7.25", "maturity_date": "2027-06-15"}],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=None),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.90,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r1 = await process_turn(
            _transcript("Check my personal banking details", call_id=call_id, turn_id="t1", lang=lang),
            state,
            control_client=client,
        )
        assert r1.response_type is ResponseType.MISSING_INFORMATION
        assert r1.spoken_response == response_service.get_response(
            ResponseKey.ASK_PERSONAL_BANKING_QUERY_TYPE, lang
        ).text
        assert state.current_step == "selecting_personal_query_type"
        assert client.requests == []

        r2 = await process_turn(
            _transcript("My fixed deposits", call_id=call_id, turn_id="t2", lang=lang),
            state,
            control_client=client,
        )
        assert r2.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert [r.operation for r in client.requests] == [Operation.GET_FDS]

    asyncio.run(_run())


def test_deterministic_personal_fd_vs_public_fd_rate_routing_and_prompt_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify prompt explicitly distinguishes personal FD vs public FD rate across languages
    assert "Mera FD ka interest rate kya hai?" in SYSTEM_INSTRUCTIONS
    assert "मेरी फिक्स्ड डिपॉजिट कब मेच्योर होगी?" in SYSTEM_INSTRUCTIONS
    assert "എന്റെ ഫിക്സഡ് ഡിപ്പോസിറ്റ് വിവരങ്ങൾ കാണിക്കൂ" in SYSTEM_INSTRUCTIONS
    assert 'personal_query_type="FDS"' in SYSTEM_INSTRUCTIONS

    async def _run() -> None:
        state = ConversationState(call_session_id="CS-FD-DISAMBIG", current_language="hinglish")
        client = _FakeFDControlClient(
            fds=[{"fd_ref": "fd_1", "amount": "100000.00", "interest_rate": "7.25", "maturity_date": "2027-06-15"}],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                # Personal FD query -> GET_FDS
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.FDS),
                    language="hinglish",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                # Public FD rate query -> GET_RATE
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(rate_product="fixed_deposit", tenure_days=90),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )

        r_personal = await process_turn(
            _transcript("Mera FD ka interest rate kya hai?", call_id="CS-FD-DISAMBIG", turn_id="t1", lang="hinglish"),
            state,
            control_client=client,
        )
        assert r_personal.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert client.requests[0].operation is Operation.GET_FDS

        r_public = await process_turn(
            _transcript("What is the FD rate for 90 days?", call_id="CS-FD-DISAMBIG", turn_id="t2", lang="en"),
            state,
            control_client=client,
        )
        assert r_public.response_type is ResponseType.KB_QUERY
        assert client.requests[1].operation is Operation.GET_RATE

    asyncio.run(_run())
