"""Validation tests for PR origin/codex/resume-balance-after-identification."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import (
    AuthLevel,
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.state.conversation_state import ConversationState


def _event(
    transcript: str,
    *,
    call_session_id: str = "CS-PR-VAL",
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


def _personal_nlu(
    query_type: PersonalQueryType,
    *,
    transaction_count: int | None = None,
) -> NLUResult:
    return NLUResult(
        intent=Intent.PERSONAL_BANKING_QUERY,
        confidence=0.95,
        language="en",
        entities=NLUEntities(
            personal_query_type=query_type,
            transaction_count=transaction_count,
        ),
        sentiment=Sentiment.NEUTRAL,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def _mock_control(handler: Any) -> tuple[ControlClient, list[dict[str, Any]]]:
    reqs: list[dict[str, Any]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        reqs.append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": json.loads(body) if body else None,
            }
        )
        return handler(request, reqs[-1]["body"])

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(_dispatch)), reqs


def test_1_verification_locked_during_mobile_id_blocks_resumed_control_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _personal_nlu(PersonalQueryType.ACCOUNTS_SUMMARY)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)

    def _handler(req: httpx.Request, body: dict[str, Any] | None) -> httpx.Response:
        if req.method == "GET" and req.url.path.startswith("/sessions/"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-LOCK",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": True,
                    "attempts_left": 0,
                },
            )
        if req.method == "POST" and req.url.path.endswith("/identify"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-LOCK",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": True,
                    "attempts_left": 0,
                },
            )
        raise AssertionError(f"Unexpected request: {req.method} {req.url.path}")

    calls = 0

    def _seq_handler(req: httpx.Request, body: dict[str, Any] | None) -> httpx.Response:
        nonlocal calls
        calls += 1
        if req.method == "GET" and calls == 1:
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-LOCK",
                    "auth_level": "L0",
                    "identified": False,
                    "masked_mobile": None,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return _handler(req, body)

    client, reqs = _mock_control(_seq_handler)
    state = ConversationState(call_session_id="CS-LOCK")

    r1 = asyncio.run(process_turn(_event("Check my balance", call_session_id="CS-LOCK", turn_id="t1"), state, control_client=client))
    assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED

    r2 = asyncio.run(process_turn(_event("7107420369", call_session_id="CS-LOCK", turn_id="t2"), state, control_client=client))
    assert r2.response_type is ResponseType.WORKFLOW_UNAVAILABLE
    assert "locked" in r2.spoken_response.lower()
    assert state.verification_locked is True
    assert state.pending_escalation is True
    assert state.current_step == "completed"
    # No POST /control submitted when verification is locked
    assert not any(r["path"] == "/control" for r in reqs)


@pytest.mark.parametrize(
    ("query_type", "tx_count", "expected_op", "expected_args"),
    [
        (PersonalQueryType.FDS, None, Operation.GET_FDS, {}),
        (PersonalQueryType.LOANS, None, Operation.GET_LOANS, {}),
        (PersonalQueryType.TRANSACTIONS, 3, Operation.GET_TRANSACTIONS, {"count": 3}),
    ],
)
def test_2_entity_preservation_for_fds_loans_and_transactions_on_resume(
    monkeypatch: pytest.MonkeyPatch,
    query_type: PersonalQueryType,
    tx_count: int | None,
    expected_op: Operation,
    expected_args: dict[str, Any],
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _personal_nlu(query_type, transaction_count=tx_count)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    get_calls = 0

    def _handler(req: httpx.Request, body: dict[str, Any] | None) -> httpx.Response:
        nonlocal get_calls
        if req.method == "GET":
            get_calls += 1
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-ENT",
                    "auth_level": "L0" if get_calls == 1 else "L1",
                    "identified": get_calls > 1,
                    "masked_mobile": None if get_calls == 1 else "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.url.path.endswith("/identify"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-ENT",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.REQUIRES,
                requires="auth_level",
                required_auth_level=AuthLevel.L2_VERIFIED,
            ).model_dump(mode="json"),
        )

    client, reqs = _mock_control(_handler)
    state = ConversationState(call_session_id="CS-ENT")

    r1 = asyncio.run(process_turn(_event("Show details", call_session_id="CS-ENT", turn_id="t1"), state, control_client=client))
    assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED

    r2 = asyncio.run(process_turn(_event("7107420369", call_session_id="CS-ENT", turn_id="t2"), state, control_client=client))
    assert r2.response_type is ResponseType.VERIFICATION_REQUIRED
    control_reqs = [r for r in reqs if r["path"] == "/control"]
    assert len(control_reqs) == 1
    assert control_reqs[0]["body"]["operation"] == expected_op.value
    assert control_reqs[0]["body"]["arguments"] == expected_args


def test_3_l1_permitted_personal_banking_returns_balance_directly_without_tpin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_nlu(*args: Any, **kwargs: Any) -> NLUResult:
        return _personal_nlu(PersonalQueryType.ACCOUNTS_SUMMARY)

    monkeypatch.setattr(nlu_service, "analyze", fake_nlu)
    get_calls = 0

    def _handler(req: httpx.Request, body: dict[str, Any] | None) -> httpx.Response:
        nonlocal get_calls
        if req.method == "GET":
            get_calls += 1
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-L1-OK",
                    "auth_level": "L0" if get_calls == 1 else "L1",
                    "identified": get_calls > 1,
                    "masked_mobile": None if get_calls == 1 else "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        if req.url.path.endswith("/identify"):
            return httpx.Response(
                200,
                json={
                    "call_session_id": "CS-L1-OK",
                    "auth_level": "L1",
                    "identified": True,
                    "masked_mobile": "71XXXXXX69",
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={
                    "accounts": [
                        {
                            "account_type": "savings",
                            "masked_account_no": "XXXXXX4821",
                            "balance": "25000.50",
                        }
                    ],
                    "total_balance": "25000.50",
                },
            ).model_dump(mode="json"),
        )

    client, _ = _mock_control(_handler)
    state = ConversationState(call_session_id="CS-L1-OK")

    r1 = asyncio.run(process_turn(_event("Check my balance", call_session_id="CS-L1-OK", turn_id="t1"), state, control_client=client))
    assert r1.response_type is ResponseType.IDENTIFICATION_REQUIRED

    r2 = asyncio.run(process_turn(_event("7107420369", call_session_id="CS-L1-OK", turn_id="t2"), state, control_client=client))
    assert r2.response_type is ResponseType.PERSONAL_BANKING_QUERY
    assert "twenty five thousand rupees and fifty paise" in r2.spoken_response.lower()
    assert "XXXXXX" not in r2.spoken_response
    assert "account ending in 4821" in r2.spoken_response
    assert "keypad" not in r2.spoken_response.lower()
    assert state.current_step == "completed"
    assert "7107420369" not in state.model_dump_json()
