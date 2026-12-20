"""Integration, workflow-switching, security, and multilingual tests for GET_CARDS."""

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
    CardChannel,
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
    CardBlockReason,
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.response import ResponseKey, response_service
from app.sanitization import sanitize_text
from app.state import state_manager
from app.state.conversation_state import ConversationState


class _FakeCardsControlClient:
    """In-memory Section C double for GET_CARDS, card actions, and KB search."""

    is_configured = True

    def __init__(
        self,
        *,
        cards: list[dict[str, Any]] | None = None,
        identified: bool = True,
        auth_level: AuthLevel = AuthLevel.L2_VERIFIED,
        force_status: ControlStatus | None = None,
        force_error_code: str | None = None,
        raise_error: bool = False,
    ) -> None:
        self.cards = cards if cards is not None else []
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
        if request.operation is Operation.SEARCH_KNOWLEDGE:
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "passages": [
                        {
                            "source_id": "kb-card-1",
                            "text": "AU Zenith Credit Card offers airport lounge access and reward points.",
                            "source_document": "cards.md",
                            "section": "Benefits",
                        }
                    ]
                },
            )
        if request.operation is Operation.GET_CARDS:
            if self.auth_level is not AuthLevel.L2_VERIFIED:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.AUTH_LEVEL,
                    required_auth_level=AuthLevel.L2_VERIFIED,
                )
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"cards": self.cards},
            )
        if request.operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}:
            if request.action_id is None:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.CONFIRMATION,
                    action_id="AC-CARD-1",
                    confirmation_token="tok-card-1",
                    data={
                        "read_back": {
                            "operation": request.operation.value,
                            "card_type": "debit",
                            "last4": "4821",
                        },
                        "expires_in_seconds": 60,
                    },
                )
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id=request.action_id,
                result_id=request.action_id,
                reference_id="REF-CARD-101",
                data={"operation": request.operation.value, "state": "executed"},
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


def test_websocket_l0_to_l1_to_l2_get_cards_multi_and_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-CARDS-E2E-01"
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
            assert body["operation"] == "get_cards"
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
                        "cards": [
                            {
                                "card_ref": "card_secret_ref_db1",
                                "card_type": "debit",
                                "variant": "Royale",
                                "last4": "4821",
                                "status": "active",
                            },
                            {
                                "card_ref": "card_secret_ref_cc1",
                                "card_type": "credit",
                                "variant": "Zenith",
                                "last4": "9012",
                                "status": "blocked",
                                "credit_limit": "200000.00",
                                "outstanding": "15000.00",
                                "available_limit": "185000.00",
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
                entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()  # greeting

        # Turn 1 (L0): ask for cards -> IDENTIFICATION_REQUIRED (no card data exposed)
        ws.send_json(
            _transcript("Show me my cards", call_id=call_id, turn_id="t1").model_dump(mode="json")
        )
        r1 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "4821" not in r1.spoken_response
        assert "9012" not in r1.spoken_response

        # Turn 2: mobile -> L1 -> resumes GET_CARDS -> VERIFICATION_REQUIRED
        ws.send_json(
            _transcript("9876543210", call_id=call_id, turn_id="t2").model_dump(mode="json")
        )
        r2 = AgentResponseEvent.model_validate(ws.receive_json())
        assert r2.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "4821" not in r2.spoken_response
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is not None
        assert st.pending_control_request.operation is Operation.GET_CARDS
        assert st.pending_control_request.origin_turn_id == "t2"

        # Turn 3a: failed T-PIN never exposes card data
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
        assert "4821" not in r_fail.spoken_response

        # Turn 3b: successful T-PIN -> retries GET_CARDS with origin_turn_id="t2"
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
        # last4 preserved verbatim (excluded from spoken-number expansion)
        assert "4821" in r3.spoken_response
        assert "9012" in r3.spoken_response
        assert "card_secret_ref" not in r3.spoken_response

        # Duplicate verification event must not execute GET_CARDS twice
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


def test_get_cards_zero_single_debit_single_credit_and_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # 1. Zero cards
        st_zero = ConversationState(call_session_id="CS-CARD-ZERO", current_language="en")
        client_zero = _FakeCardsControlClient(cards=[], auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_zero = await process_turn(
            _transcript("Show me my cards", call_id="CS-CARD-ZERO", turn_id="t1"),
            st_zero,
            control_client=client_zero,
        )
        assert r_zero.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert r_zero.spoken_response == response_service.get_response(
            ResponseKey.CARDS_EMPTY, "en"
        ).text

        # 2. One debit card
        st_db = ConversationState(call_session_id="CS-CARD-DB", current_language="en")
        client_db = _FakeCardsControlClient(
            cards=[{"card_ref": "card_db_1", "card_type": "debit", "variant": "Classic", "last4": "4821", "status": "active"}],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_db = await process_turn(
            _transcript("Show my debit cards", call_id="CS-CARD-DB", turn_id="t1"),
            st_db,
            control_client=client_db,
        )
        assert r_db.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "4821" in r_db.spoken_response
        assert "card_db_1" not in r_db.spoken_response

        # 3. One credit card
        st_cc = ConversationState(call_session_id="CS-CARD-CC", current_language="en")
        client_cc = _FakeCardsControlClient(
            cards=[
                {
                    "card_ref": "card_cc_1",
                    "card_type": "credit",
                    "variant": "Vetta",
                    "last4": "9012",
                    "status": "active",
                    "credit_limit": "150000.00",
                    "outstanding": "10000.00",
                    "available_limit": "140000.00",
                }
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_cc = await process_turn(
            _transcript("Show my credit cards", call_id="CS-CARD-CC", turn_id="t1"),
            st_cc,
            control_client=client_cc,
        )
        assert r_cc.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "9012" in r_cc.spoken_response
        assert "card_cc_1" not in r_cc.spoken_response

        # 4. Section C REFUSED, FAILED, ControlClientError
        for status, err_code, raise_err in (
            (ControlStatus.REFUSED, "operation_not_allowed", False),
            (ControlStatus.FAILED, "bank_unavailable", False),
            (None, None, True),
        ):
            st_err = ConversationState(call_session_id="CS-CARD-ERR", current_language="en")
            client_err = _FakeCardsControlClient(
                auth_level=AuthLevel.L2_VERIFIED,
                force_status=status,
                force_error_code=err_code,
                raise_error=raise_err,
            )
            _stub_nlu(
                monkeypatch,
                [
                    NLUResult(
                        intent=Intent.PERSONAL_BANKING_QUERY,
                        entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                        language="en",
                        sentiment=Sentiment.NEUTRAL,
                        confidence=0.95,
                        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                    )
                ],
            )
            r_err = await process_turn(
                _transcript("Show my cards", call_id="CS-CARD-ERR", turn_id="t1"),
                st_err,
                control_client=client_err,
            )
            assert r_err.response_type is ResponseType.WORKFLOW_UNAVAILABLE
            assert st_err.pending_control_request is None

    asyncio.run(_run())


def test_locked_verification_for_get_cards_clears_pending_and_offers_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CS-CARD-LOCKED"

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
                entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    with TestClient(app).websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript("Show me my cards", call_id=call_id, turn_id="t1").model_dump(mode="json"))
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


def test_card_workflow_switching_scenarios(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        cards = [{"card_ref": "card_db_1", "card_type": "debit", "variant": "Royale", "last4": "4821", "status": "active"}]

        # Scenario A: GET_CARDS -> BLOCK_CARD starts fresh
        st_a = ConversationState(call_session_id="CS-SW-A", current_language="en")
        client_a = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.OTHER, card_last4="4821"),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )
        r_a1 = await process_turn(_transcript("Show my cards", call_id="CS-SW-A", turn_id="t1"), st_a, control_client=client_a)
        assert r_a1.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert st_a.current_step == "completed"
        assert st_a.entities == {}
        r_a2 = await process_turn(_transcript("Block my debit card ending in 4821", call_id="CS-SW-A", turn_id="t2"), st_a, control_client=client_a)
        assert r_a2.response_type is ResponseType.MISSING_INFORMATION
        assert st_a.pending_action is not None
        assert st_a.pending_action.operation is Operation.REQUEST_CARD_BLOCK

        # Scenario B: BLOCK_CARD (selecting_card) -> Show cards -> switch confirmation -> GET_CARDS
        st_b = ConversationState(call_session_id="CS-SW-B", current_language="en")
        client_b = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.CONFIRMATION,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.YES,
                ),
            ],
        )
        r_b1 = await process_turn(_transcript("Block my card", call_id="CS-SW-B", turn_id="t1"), st_b, control_client=client_b)
        assert st_b.current_step == "selecting_card"
        assert r_b1.response_type is ResponseType.CARD_SELECTION_REQUIRED
        r_b2 = await process_turn(_transcript("Show me my cards", call_id="CS-SW-B", turn_id="t2"), st_b, control_client=client_b)
        assert st_b.pending_switch is not None
        assert r_b2.response_type is ResponseType.WORKFLOW_SWITCH_CONFIRMATION
        r_b3 = await process_turn(_transcript("Yes", call_id="CS-SW-B", turn_id="t3"), st_b, control_client=client_b)
        assert r_b3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "4821" in r_b3.spoken_response
        assert [r.operation for r in client_b.requests] == [Operation.GET_CARDS]

        # Scenario C: CARD_CONTROL (selecting_card) -> Show cards -> switch -> GET_CARDS (no stale control)
        st_c = ConversationState(call_session_id="CS-SW-C", current_language="en")
        client_c = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(card_channel=CardChannel.ECOM, channel_enabled=False),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.CONFIRMATION,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.YES,
                ),
            ],
        )
        await process_turn(_transcript("Disable online payments", call_id="CS-SW-C", turn_id="t1"), st_c, control_client=client_c)
        assert st_c.current_step == "selecting_card"
        await process_turn(_transcript("Show me my cards", call_id="CS-SW-C", turn_id="t2"), st_c, control_client=client_c)
        assert st_c.pending_switch is not None
        r_c3 = await process_turn(_transcript("Yes", call_id="CS-SW-C", turn_id="t3"), st_c, control_client=client_c)
        assert r_c3.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert [r.operation for r in client_c.requests] == [Operation.GET_CARDS]
        assert st_c.pending_action is None
        assert st_c.pending_control_request is None

        # Scenario D: CARD_CONTROL -> Unblock card -> CARD_UNBLOCK_UNSUPPORTED
        st_d = ConversationState(call_session_id="CS-SW-D", current_language="en")
        client_d = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(card_channel=CardChannel.ECOM, channel_enabled=False),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
                NLUResult(
                    intent=Intent.OTHER_BANKING_ACTION,
                    entities=NLUEntities(),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                ),
            ],
        )
        await process_turn(_transcript("Disable online payments", call_id="CS-SW-D", turn_id="t1"), st_d, control_client=client_d)
        r_d2 = await process_turn(_transcript("I want to unblock my credit card", call_id="CS-SW-D", turn_id="t2"), st_d, control_client=client_d)
        assert r_d2.response_type is ResponseType.OTHER_BANKING_ACTION
        assert r_d2.spoken_response == response_service.get_response(
            ResponseKey.CARD_UNBLOCK_UNSUPPORTED, "en"
        ).text

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("lang", "cards_text", "block_text", "control_text", "unblock_text", "kb_text"),
    [
        (
            "en",
            "Show me my cards.",
            "Block my debit card ending in 4821.",
            "Turn off online payments on my debit card ending in 4821.",
            "Unblock my card.",
            "What are the benefits of this credit card?",
        ),
        (
            "hi",
            "मेरे कार्ड दिखाओ।",
            "मेरा 4821 वाला डेबिट कार्ड ब्लॉक कर दो।",
            "मेरे 4821 वाले डेबिट कार्ड पर ऑनलाइन पेमेंट बंद कर दो।",
            "मेरा क्रेडिट कार्ड अनब्लॉक कर दो।",
            "इस क्रेडिट कार्ड के क्या फायदे हैं?",
        ),
        (
            "hinglish",
            "Mere cards dikhao.",
            "Mera 4821 wala debit card block kar do.",
            "Mere 4821 wale debit card par online payments band kar do.",
            "Mera credit card unblock kar do.",
            "Is credit card ke kya benefits hain?",
        ),
        (
            "ml",
            "എന്റെ കാർഡുകൾ കാണിക്കൂ.",
            "4821 എന്ന ഡെബിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യൂ.",
            "4821 എന്ന ഡെബിറ്റ് കാർഡിലെ ഓൺലൈൻ ഇടപാടുകൾ നിർത്തൂ.",
            "എന്റെ ക്രെഡിറ്റ് കാർഡ് അൺബ്ലോക്ക് ചെയ്യണം.",
            "ഈ ക്രെഡിറ്റ് കാർഡിന്റെ ആനുകൂല്യങ്ങൾ എന്തൊക്കെയാണ്?",
        ),
    ],
)
def test_multilingual_card_disambiguation_and_prompt_coverage(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
    cards_text: str,
    block_text: str,
    control_text: str,
    unblock_text: str,
    kb_text: str,
) -> None:
    assert "Show me my cards." in SYSTEM_INSTRUCTIONS
    assert "मेरे कार्ड दिखाओ।" in SYSTEM_INSTRUCTIONS
    assert "Mere cards dikhao." in SYSTEM_INSTRUCTIONS
    assert "എന്റെ കാർഡുകൾ കാണിക്കൂ." in SYSTEM_INSTRUCTIONS

    async def _run() -> None:
        cards = [{"card_ref": "card_db_1", "card_type": "debit", "variant": "Royale", "last4": "4821", "status": "active"}]

        # 1. GET_CARDS
        st_cards = ConversationState(call_session_id=f"CS-ML-CARDS-{lang}", current_language=lang)
        cl_cards = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.PERSONAL_BANKING_QUERY,
                    entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_cards = await process_turn(_transcript(cards_text, call_id=st_cards.call_session_id, turn_id="t1", lang=lang), st_cards, control_client=cl_cards)
        assert r_cards.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert r_cards.response_language == lang
        assert "4821" in r_cards.spoken_response

        # 2. BLOCK_CARD
        st_blk = ConversationState(call_session_id=f"CS-ML-BLK-{lang}", current_language=lang)
        cl_blk = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(card_type=CardType.DEBIT, card_reason=CardBlockReason.OTHER, card_last4="4821"),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        await process_turn(_transcript(block_text, call_id=st_blk.call_session_id, turn_id="t1", lang=lang), st_blk, control_client=cl_blk)
        assert any(r.operation is Operation.REQUEST_CARD_BLOCK for r in cl_blk.requests)

        # 3. CARD_CONTROL
        st_ctl = ConversationState(call_session_id=f"CS-ML-CTL-{lang}", current_language=lang)
        cl_ctl = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(card_type=CardType.DEBIT, card_channel=CardChannel.ECOM, channel_enabled=False, card_last4="4821"),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        await process_turn(_transcript(control_text, call_id=st_ctl.call_session_id, turn_id="t1", lang=lang), st_ctl, control_client=cl_ctl)
        assert any(r.operation is Operation.REQUEST_CARD_CONTROL for r in cl_ctl.requests)

        # 4. Unblock unsupported
        st_unb = ConversationState(call_session_id=f"CS-ML-UNB-{lang}", current_language=lang)
        cl_unb = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.OTHER_BANKING_ACTION,
                    entities=NLUEntities(),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_unb = await process_turn(_transcript(unblock_text, call_id=st_unb.call_session_id, turn_id="t1", lang=lang), st_unb, control_client=cl_unb)
        assert r_unb.response_type is ResponseType.OTHER_BANKING_ACTION
        assert r_unb.response_language == lang

        # 5. Public card benefits -> KB_QUERY
        st_kb = ConversationState(call_session_id=f"CS-ML-KB-{lang}", current_language=lang)
        cl_kb = _FakeCardsControlClient(cards=cards, auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.KB_QUERY,
                    entities=NLUEntities(),
                    language=lang,
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        r_kb = await process_turn(_transcript(kb_text, call_id=st_kb.call_session_id, turn_id="t1", lang=lang), st_kb, control_client=cl_kb)
        assert r_kb.response_type is ResponseType.KB_QUERY
        assert any(r.operation is Operation.SEARCH_KNOWLEDGE for r in cl_kb.requests)

    asyncio.run(_run())


def test_full_card_numbers_and_cvv_redacted_from_nlu_and_history() -> None:
    redacted_card = sanitize_text("My card number is 4532 1100 2200 3300 and CVV 842")
    assert "4532" not in redacted_card
    assert "3300" not in redacted_card
    assert "842" not in redacted_card
    assert "[REDACTED]" in redacted_card
