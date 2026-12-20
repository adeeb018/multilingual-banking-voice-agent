"""Stage 5.2.2 tests for PII-free Section B performance instrumentation."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from contracts import ControlRequest, ControlResponse, ControlStatus, Operation, UserTranscriptEvent

from app.control_client import ControlClient
from app.handlers.conversation import process_turn
from app.nlu import nlu_service
from app.nlu.errors import NLUTimeoutError
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUResult,
    NLUEntities,
    RateProduct,
    Sentiment,
)
from app.response.kb_responder import KBGroundedAnswer, kb_responder
from app.response.rate_responder import RateGroundedAnswer, rate_responder
from app.state.conversation_state import ConversationState


def _event(transcript: str, *, call_session_id: str = "CS-PERF-1", turn_id: str = "t-1") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        transcript=transcript,
        detected_language="en",
        stt_confidence=0.95,
        barge_in=False,
        occurred_at=datetime.now(UTC),
    )


def _mock_client() -> ControlClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        op = body.get("operation")
        if op == Operation.GET_RATE.value:
            return httpx.Response(
                200,
                json=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={
                        "product": "fixed_deposit",
                        "tenure": "2 Years",
                        "rate_pct": 7.25,
                        "applies_to": "deposits below 3 crore",
                        "effective_date": "2026-01-01",
                    },
                ).model_dump(mode="json"),
            )
        return httpx.Response(
            200,
            json=ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"passages": [{"text": "Zero minimum balance digital savings.", "source_id": "s1"}]},
            ).model_dump(mode="json"),
        )

    return ControlClient(base_url="http://control.test", transport=httpx.MockTransport(handler))


def test_section_b_emits_pii_free_timing_records_on_success(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.performance")

    async def fake_gen_json(nlu_input: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.KB_QUERY,
            confidence=0.95,
            language="en",
            entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=24),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    class _RateProv:
        async def generate_structured(self, **kwargs: Any) -> str:
            return RateGroundedAnswer(
                answer="The 2 Years FD rate is 7.25% below 3 crore.",
                grounded=True,
                primary_rate_pct="7.25",
                rate_category="regular_callable",
            ).model_dump_json()

    monkeypatch.setattr(nlu_service._provider_client, "generate_json", fake_gen_json)
    monkeypatch.setattr(rate_responder, "_provider_client", _RateProv())

    state = ConversationState(call_session_id="CS-PERF-1", current_language="en")
    secret_transcript = "What is the 2 year FD rate? TPIN 9876 OTP 654321"
    resp = asyncio.run(process_turn(_event(secret_transcript), state, control_client=_mock_client()))
    assert "seven point two five percent" in resp.spoken_response

    perf_records = [r for r in caplog.records if r.name == "app.performance"]
    stages = {getattr(r, "stage", None): r for r in perf_records}
    assert {"process_turn", "nlu_analyze", "control_request", "rate_generation"}.issubset(stages.keys())
    assert getattr(stages["control_request"], "operation") == "get_rate"
    for r in perf_records:
        assert isinstance(getattr(r, "duration_ms"), float)
        assert getattr(r, "duration_ms") >= 0.0
        assert getattr(r, "call_session_id") == "CS-PERF-1"
        assert getattr(r, "turn_id") == "t-1"
        assert "9876" not in r.message and "654321" not in r.message
        assert "What is the 2 year FD rate?" not in r.message


def test_section_b_timing_on_timeout_cancellation_and_logging_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.performance")

    # 1. Timeout in NLU -> records timeout & preserves NLUTimeoutError
    async def timeout_nlu(nlu_input: Any) -> Any:
        raise NLUTimeoutError("timed out")

    monkeypatch.setattr(nlu_service._provider_client, "generate_json", timeout_nlu)
    state = ConversationState(call_session_id="CS-PERF-TO", current_language="en")
    with pytest.raises(NLUTimeoutError):
        asyncio.run(process_turn(_event("2 year FD rate?", call_session_id="CS-PERF-TO"), state, control_client=_mock_client()))

    nlu_recs = [r for r in caplog.records if r.name == "app.performance" and getattr(r, "stage", None) == "nlu_analyze"]
    assert nlu_recs and getattr(nlu_recs[-1], "outcome") == "timeout"

    # 2. Cancellation in KB -> records cancelled & propagates CancelledError
    caplog.clear()

    async def slow_kb(**kwargs: Any) -> str:
        await asyncio.sleep(1.0)
        return KBGroundedAnswer(answer="x", grounded=True, used_source_ids=["s1"]).model_dump_json()

    monkeypatch.setattr(kb_responder._get_provider() if kb_responder._provider_client else kb_responder, "_provider_client", None) if False else None

    class _SlowKB:
        async def generate_structured(self, **kwargs: Any) -> str:
            await asyncio.sleep(1.0)
            return "{}"

    monkeypatch.setattr(kb_responder, "_provider_client", _SlowKB())

    async def _run_cancel() -> None:
        task = asyncio.create_task(
            kb_responder.generate_answer(
                question="Savings features?",
                control_response=ControlResponse(
                    status=ControlStatus.SUCCESS,
                    data={"passages": [{"text": "Zero balance account.", "source_id": "s1"}]},
                ),
                language="en",
            )
        )
        await asyncio.sleep(0.01)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_run_cancel())
    kb_recs = [r for r in caplog.records if r.name == "app.performance" and getattr(r, "stage", None) == "kb_generation"]
    assert kb_recs and getattr(kb_recs[-1], "outcome") == "cancelled"

    # 3. Logging failure never breaks process_turn
    from app import timing as timing_mod

    monkeypatch.setattr(timing_mod.perf_logger, "info", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("log broke")))

    async def ok_nlu(nlu_input: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.GREETING,
            confidence=0.99,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service._provider_client, "generate_json", ok_nlu)
    resp = asyncio.run(process_turn(_event("Hello", call_session_id="CS-PERF-LOGFAIL"), state, control_client=_mock_client()))
    assert resp.spoken_response


def test_section_b_control_timeout_error_rate_cancel_and_concurrent_sessions(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.control_client import ControlConnectionError, ControlTimeoutError

    caplog.set_level(logging.INFO, logger="app.performance")

    # 1. control_request timeout & error outcomes
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    tc = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(ControlTimeoutError):
        asyncio.run(
            tc.submit_control(
                ControlRequest(
                    call_session_id="CS-CTRL-TO",
                    turn_id="t-to",
                    operation=Operation.GET_RATE,
                    arguments={"product": "savings"},
                )
            )
        )
    ctrl_to = [r for r in caplog.records if getattr(r, "stage", None) == "control_request"]
    assert ctrl_to and getattr(ctrl_to[-1], "outcome") == "timeout"

    caplog.clear()

    def conn_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    ec = ControlClient(base_url="http://control.test", transport=httpx.MockTransport(conn_err_handler))
    with pytest.raises(ControlConnectionError):
        asyncio.run(
            ec.submit_control(
                ControlRequest(
                    call_session_id="CS-CTRL-ERR",
                    turn_id="t-err",
                    operation=Operation.GET_RATE,
                    arguments={"product": "savings"},
                )
            )
        )
    ctrl_err = [r for r in caplog.records if getattr(r, "stage", None) == "control_request"]
    assert ctrl_err and getattr(ctrl_err[-1], "outcome") == "error"

    # 2. rate_generation timeout & cancellation
    caplog.clear()

    class _SlowRateProv:
        async def generate_structured(self, **kwargs: Any) -> str:
            await asyncio.sleep(0.2)
            return "{}"

    monkeypatch.setattr(rate_responder, "_provider_client", _SlowRateProv())
    monkeypatch.setattr(rate_responder, "_timeout_seconds", 0.01)
    rate_ctrl = ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "product": "fixed_deposit",
            "tenure": "2 Years",
            "rate_pct": 7.25,
            "applies_to": "deposits below 3 crore",
            "effective_date": "2026-01-01",
        },
    )
    res_to = asyncio.run(
        rate_responder.generate_rate_answer(
            question="2 year FD rate?",
            control_response=rate_ctrl,
            language="en",
        )
    )
    assert res_to.use_fallback is True
    rate_to_recs = [r for r in caplog.records if getattr(r, "stage", None) == "rate_generation"]
    assert rate_to_recs and getattr(rate_to_recs[-1], "outcome") == "timeout"

    caplog.clear()
    monkeypatch.setattr(rate_responder, "_timeout_seconds", 5.0)

    async def _cancel_rate() -> None:
        task = asyncio.create_task(
            rate_responder.generate_rate_answer(
                question="2 year FD rate?",
                control_response=rate_ctrl,
                language="en",
            )
        )
        await asyncio.sleep(0.01)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_cancel_rate())
    rate_cancel_recs = [r for r in caplog.records if getattr(r, "stage", None) == "rate_generation"]
    assert rate_cancel_recs and getattr(rate_cancel_recs[-1], "outcome") == "cancelled"

    # 3. Concurrent sessions never leak correlation IDs
    caplog.clear()

    async def ok_kb_nlu(nlu_input: Any) -> NLUResult:
        await asyncio.sleep(0.01)
        return NLUResult(
            intent=Intent.KB_QUERY,
            confidence=0.95,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    class _FastKBProv:
        async def generate_structured(self, **kwargs: Any) -> str:
            await asyncio.sleep(0.01)
            return KBGroundedAnswer(
                answer="Digital savings has zero minimum balance.",
                grounded=True,
                used_source_ids=["s1"],
            ).model_dump_json()

    monkeypatch.setattr(nlu_service._provider_client, "generate_json", ok_kb_nlu)
    monkeypatch.setattr(kb_responder, "_provider_client", _FastKBProv())

    async def _run_two() -> None:
        st_a = ConversationState(call_session_id="CS-CONC-A", current_language="en")
        st_b = ConversationState(call_session_id="CS-CONC-B", current_language="en")
        await asyncio.gather(
            process_turn(_event("Digital savings?", call_session_id="CS-CONC-A", turn_id="t-A"), st_a, control_client=_mock_client()),
            process_turn(_event("Digital savings?", call_session_id="CS-CONC-B", turn_id="t-B"), st_b, control_client=_mock_client()),
        )

    asyncio.run(_run_two())
    kb_a = [r for r in caplog.records if getattr(r, "stage", None) == "kb_generation" and getattr(r, "call_session_id", None) == "CS-CONC-A"]
    kb_b = [r for r in caplog.records if getattr(r, "stage", None) == "kb_generation" and getattr(r, "call_session_id", None) == "CS-CONC-B"]
    assert len(kb_a) == 1 and getattr(kb_a[0], "turn_id") == "t-A"
    assert len(kb_b) == 1 and getattr(kb_b[0], "turn_id") == "t-B"


def test_section_b_websocket_turn_timing_via_testclient(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi.testclient import TestClient
    from app.main import app

    caplog.set_level(logging.INFO, logger="app.performance")

    async def ok_nlu(nlu_input: Any) -> NLUResult:
        return NLUResult(
            intent=Intent.GREETING,
            confidence=0.99,
            language="en",
            entities=NLUEntities(),
            sentiment=Sentiment.NEUTRAL,
            confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
        )

    monkeypatch.setattr(nlu_service._provider_client, "generate_json", ok_nlu)

    client = TestClient(app)
    with client.websocket_connect("/ws/call/CS-WS-TIMING") as ws:
        greeting = ws.receive_json()
        assert greeting["event"] == "agent_response"
        ws.send_json(_event("Hello", call_session_id="CS-WS-TIMING", turn_id="ws-1").model_dump(mode="json"))
        reply = ws.receive_json()
        assert reply["event"] == "agent_response"

    ws_recs = [
        r for r in caplog.records
        if r.name == "app.performance"
        and getattr(r, "stage", None) == "websocket_turn"
        and getattr(r, "call_session_id", None) == "CS-WS-TIMING"
    ]
    assert len(ws_recs) == 1
    assert getattr(ws_recs[0], "turn_id") == "ws-1"
    assert getattr(ws_recs[0], "outcome") == "success"
    assert getattr(ws_recs[0], "duration_ms") >= 0.0
