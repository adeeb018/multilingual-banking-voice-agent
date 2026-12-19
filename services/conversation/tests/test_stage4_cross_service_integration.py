"""Stage 4 cross-service integration tests: real Section B + real Section C (+ FakeBank)."""

import asyncio
import importlib
import importlib.util
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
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
    Decision,
    DtmfEvent,
    DtmfPurpose,
    ErrorCode,
    ErrorEvent,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)
from fastapi.testclient import TestClient

from app import control_client as control_client_module
from app.control_client import ControlClient
from app.handlers import conversation as conversation_module
from app.main import app as conversation_app
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUInput,
    NLUResult,
    PersonalQueryType,
    RateProduct,
    Sentiment,
)
from app.state import state_manager
from app.state.conversation_state import PendingAction, PendingControlRequest

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTROL_APP_DIR = REPO_ROOT / "services" / "control" / "app"


def _load_control_package() -> Any:
    """Import services/control/app under an isolated namespace to avoid colliding with Section B's `app`."""
    if "control_app.main" in sys.modules:
        return importlib.import_module("control_app")

    spec = importlib.util.spec_from_file_location(
        "control_app",
        CONTROL_APP_DIR / "__init__.py",
        submodule_search_locations=[str(CONTROL_APP_DIR)],
    )
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["control_app"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


_load_control_package()
control_audit_mod = importlib.import_module("control_app.audit")
control_bank_mod = importlib.import_module("control_app.bank")
control_demo_mod = importlib.import_module("control_app.demo_bank")
control_kb_mod = importlib.import_module("control_app.knowledge")
control_main_mod = importlib.import_module("control_app.main")
control_rates_mod = importlib.import_module("control_app.rates")


class _TestKnowledgeBase:
    """In-memory Section C KnowledgeBase for L0 search_knowledge and get_rate integration."""

    def __init__(self) -> None:
        self._passages = [
            control_kb_mod.Passage(
                source_id="kb-savings-1",
                text="AU Digital Savings Account offers monthly interest payouts and zero minimum balance on digital accounts.",
                source_document="savings_account_terms.pdf",
                section="Benefits",
            )
        ]
        self._rates = [
            control_rates_mod.RateRow(
                chunk_id="rate-fd-1",
                product="domestic_retail_fd",
                topic="term_deposit_rate",
                chunk_type="row",
                payload={
                    "tenure": "12 months to 15 months",
                    "regular_callable_below_3cr": "7.25",
                    "senior_citizen_callable_below_3cr": "7.75",
                },
                effective_date="2026-10-01",
            )
        ]

    def search(self, query: str, limit: int) -> list[Any]:
        return self._passages[:limit]

    def rate_rows(self) -> list[Any]:
        return list(self._rates)


class _ToggleableBank:
    """Wraps Section C's FakeBank so tests can inject real BankUnavailable faults cleanly."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.fail_verify_tpin = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def verify_tpin(self, customer_id: str, pin: str) -> bool:
        if self.fail_verify_tpin:
            raise control_bank_mod.BankUnavailable("Simulated core bank outage")
        return self._inner.verify_tpin(customer_id, pin)


@pytest.fixture()
def integrated_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[dict[str, Any]]:
    """Wire real Section B (FastAPI + ControlClient) directly to real Section C (+ FakeBank)."""
    audit_sink = control_audit_mod.MemoryAuditSink()
    bank = _ToggleableBank(control_demo_mod.demo_bank("4821"))
    knowledge = _TestKnowledgeBase()
    control_app = control_main_mod.create_app(bank=bank, audit=audit_sink, knowledge=knowledge)

    async_http = httpx.AsyncClient(
        base_url="http://control.local",
        transport=httpx.ASGITransport(app=control_app),
        timeout=5.0,
    )
    b_to_c_client = ControlClient(
        base_url="http://control.local",
        timeout_seconds=5.0,
        http_client=async_http,
    )
    monkeypatch.setattr(control_client_module, "control_client", b_to_c_client)

    section_a_control = TestClient(control_app)
    section_b_ws_client = TestClient(conversation_app)

    try:
        yield {
            "control_app": control_app,
            "audit_sink": audit_sink,
            "bank": bank,
            "section_a_control": section_a_control,
            "section_b_ws": section_b_ws_client,
            "b_to_c_client": b_to_c_client,
        }
    finally:
        asyncio.run(async_http.aclose())


def _transcript_event(
    transcript: str,
    *,
    call_session_id: str,
    turn_id: str,
    language: str = "en",
) -> dict[str, Any]:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.97,
        detected_language=language,
        barge_in=False,
    ).model_dump(mode="json")


def _dtmf_payload(
    *,
    call_session_id: str,
    turn_id: str,
    digits: str,
) -> dict[str, Any]:
    return DtmfEvent(
        event="dtmf",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        purpose=DtmfPurpose.TPIN_ENTRY,
        digits=digits,
        complete=True,
    ).model_dump(mode="json")


def _verification_event_from_tpin_result(
    tpin_result: dict[str, Any],
    *,
    turn_id: str,
    message_id: Any | None = None,
) -> dict[str, Any]:
    """Translate Section C TpinResult into Section A -> B VerificationResultEvent without secrets."""
    assert "digits" not in tpin_result
    return VerificationResultEvent(
        event="verification_result",
        schema_version=1,
        message_id=message_id or uuid4(),
        call_session_id=tpin_result["call_session_id"],
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        verified=tpin_result["verified"],
        auth_level=AuthLevel(tpin_result["auth_level"]),
        attempts_left=tpin_result["attempts_left"],
        verification_locked=tpin_result["verification_locked"],
        reason=tpin_result.get("reason"),
    ).model_dump(mode="json")


def _stub_nlu_sequence(
    monkeypatch: pytest.MonkeyPatch,
    results: list[NLUResult],
) -> list[NLUInput]:
    seen_inputs: list[NLUInput] = []
    iterator = iter(results)

    class _SeqProvider:
        async def generate_json(self, nlu_input: NLUInput) -> str:
            seen_inputs.append(nlu_input)
            return next(iterator).model_dump_json()

    monkeypatch.setattr(nlu_service, "_provider_client", _SeqProvider())
    return seen_inputs


def _make_nlu(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    language: str = "en",
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.96,
        confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
    )


def test_1_anonymous_general_kb_and_rate_question_against_real_control(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-KB-RATE"
    section_a = integrated_stack["section_a_control"]
    assert section_a.post("/sessions", json={"call_session_id": call_id, "channel": "phone"}).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [
            _make_nlu(
                Intent.KB_QUERY,
                entities=NLUEntities(rate_product=RateProduct.FIXED_DEPOSIT, tenure_months=12),
            )
        ],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_event("What is your 1 year FD interest rate?", call_session_id=call_id, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

    assert reply.turn_id == "t1"
    assert reply.response_type is ResponseType.KB_QUERY
    assert "seven point two five percent" in reply.spoken_response
    assert "seven point seven five percent" in reply.spoken_response
    assert section_a.delete(f"/sessions/{call_id}").status_code == 204


def test_2_to_5_full_identification_tpin_verification_and_control_retry_flow(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-FULL-L2"
    section_a = integrated_stack["section_a_control"]
    audit_sink = integrated_stack["audit_sink"]
    assert section_a.post("/sessions", json={"call_session_id": call_id, "channel": "phone"}).status_code == 200

    nlu_inputs = _stub_nlu_sequence(
        monkeypatch,
        [
            _make_nlu(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            ),
            _make_nlu(
                Intent.PERSONAL_BANKING_QUERY,
                entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY),
            ),
        ],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()

        # 2. Personal banking request at L0 requires identification
        ws.send_json(_transcript_event("Show my account balance", call_session_id=call_id, turn_id="t1"))
        ask_mobile = AgentResponseEvent.model_validate(ws.receive_json())
        assert ask_mobile.response_type is ResponseType.IDENTIFICATION_REQUIRED
        assert "10-digit registered mobile number" in ask_mobile.spoken_response

        # 3a. Caller speaks mobile number -> Section B identifies with real Section C
        ws.send_json(_transcript_event("7107420369", call_session_id=call_id, turn_id="t2"))
        identified_reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert "71XXXXXX69" in identified_reply.spoken_response
        state_after_id = state_manager.get_state(call_id)
        assert state_after_id is not None
        assert "7107420369" not in state_after_id.model_dump_json()

        # 3b. Caller asks again at L1 -> real Section C responds REQUIRES AUTH_LEVEL -> verification_required
        ws.send_json(_transcript_event("Show my account balance", call_session_id=call_id, turn_id="t3"))
        verify_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert verify_prompt.turn_id == "t3"
        assert verify_prompt.response_type is ResponseType.VERIFICATION_REQUIRED
        assert verify_prompt.decision is Decision.CLARIFY

        # 4. Section A sends T-PIN directly to real Section C POST /dtmf (never through B)
        dtmf_resp = section_a.post(
            "/dtmf",
            json=_dtmf_payload(call_session_id=call_id, turn_id="t3", digits="4821"),
        )
        assert dtmf_resp.status_code == 200
        tpin_result = dtmf_resp.json()
        assert tpin_result["verified"] is True
        assert tpin_result["auth_level"] == "L2"

        # 5. Section A sends non-secret VerificationResultEvent to B -> B retries /control -> real balances
        ws.send_json(_verification_event_from_tpin_result(tpin_result, turn_id="t3"))
        final_reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert final_reply.turn_id == "t3"
        assert final_reply.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "nine lakh forty six thousand" in final_reply.spoken_response.lower()
        assert "four lakh thirty nine thousand" in final_reply.spoken_response.lower()
        assert "thirteen lakh eighty six thousand" in final_reply.spoken_response.lower()

        state_done = state_manager.get_state(call_id)
        assert state_done is not None
        assert state_done.pending_control_request is None
        assert state_done.current_step == "completed"
        assert "4821" not in state_done.model_dump_json()

    # NLU was never called for mobile capture or VerificationResultEvent
    assert len(nlu_inputs) == 2
    assert any(
        rec.operation_requested is Operation.GET_ACCOUNTS_SUMMARY and rec.policy_decision == "allowed"
        for rec in audit_sink.records
    )
    assert section_a.delete(f"/sessions/{call_id}").status_code == 204


def test_6_wrong_pin_followed_by_successful_keypad_attempt(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-WRONG-THEN-OK"
    section_a = integrated_stack["section_a_control"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [_make_nlu(Intent.PERSONAL_BANKING_QUERY, entities=NLUEntities(personal_query_type=PersonalQueryType.FDS))],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_event("Show my fixed deposits", call_session_id=call_id, turn_id="t1"))
        prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert prompt.response_type is ResponseType.VERIFICATION_REQUIRED

        wrong = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="0000")).json()
        assert wrong["verified"] is False and wrong["attempts_left"] == 2 and wrong["reason"] == "wrong_pin"

        ws.send_json(_verification_event_from_tpin_result(wrong, turn_id="t1"))
        retry_prompt = AgentResponseEvent.model_validate(ws.receive_json())
        assert retry_prompt.turn_id == "t1"
        assert retry_prompt.response_type is ResponseType.VERIFICATION_REQUIRED
        assert "2" in retry_prompt.spoken_response

        ok = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="4821")).json()
        assert ok["verified"] is True and ok["auth_level"] == "L2"

        ws.send_json(_verification_event_from_tpin_result(ok, turn_id="t1"))
        fd_reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert fd_reply.turn_id == "t1"
        assert fd_reply.response_type is ResponseType.PERSONAL_BANKING_QUERY
        assert "twenty three lakh thirty seven thousand four hundred thirty three rupees" in fd_reply.spoken_response.lower()


def test_7_locked_pin_locks_session_and_clears_l2_pending_request(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-LOCKED"
    section_a = integrated_stack["section_a_control"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [_make_nlu(Intent.PERSONAL_BANKING_QUERY, entities=NLUEntities(personal_query_type=PersonalQueryType.LOANS))],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_event("Show my loans", call_session_id=call_id, turn_id="t1"))
        assert AgentResponseEvent.model_validate(ws.receive_json()).response_type is ResponseType.VERIFICATION_REQUIRED

        for _ in range(2):
            section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="1111"))
        locked_tpin = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="1111")).json()
        assert locked_tpin["verification_locked"] is True and locked_tpin["reason"] == "locked"

        ws.send_json(_verification_event_from_tpin_result(locked_tpin, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "locked" in reply.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.verification_locked is True
        assert st.pending_control_request is None


def test_8_and_9_duplicate_verification_and_wrong_turn_id_against_real_control(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-DEDUP-TURN"
    section_a = integrated_stack["section_a_control"]
    audit_sink = integrated_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [_make_nlu(Intent.PERSONAL_BANKING_QUERY, entities=NLUEntities(personal_query_type=PersonalQueryType.CARDS))],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_event("Show my cards", call_session_id=call_id, turn_id="t1"))
        assert AgentResponseEvent.model_validate(ws.receive_json()).response_type is ResponseType.VERIFICATION_REQUIRED

        tpin = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="4821")).json()

        # 9. Wrong turn_id rejected cleanly before /control
        ws.send_json(_verification_event_from_tpin_result(tpin, turn_id="wrong-turn"))
        err = ErrorEvent.model_validate(ws.receive_json())
        assert err.code is ErrorCode.INVALID_MESSAGE
        assert err.turn_id == "wrong-turn"

        # 8. Duplicate message_id runs GET_CARDS strictly once on real Section C
        dedup_id = uuid4()
        ev = _verification_event_from_tpin_result(tpin, turn_id="t1", message_id=dedup_id)
        ws.send_json(ev)
        r1 = ws.receive_json()
        ws.send_json(ev)
        r2 = ws.receive_json()
        assert r1 == r2
        assert "3257" in r1["spoken_response"]

    card_reads = [
        rec for rec in audit_sink.records
        if rec.operation_requested is Operation.GET_CARDS and rec.policy_decision == "allowed"
    ]
    assert len(card_reads) == 1


def test_10_section_c_refuses_spoofed_verified_event_while_session_unverified(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-SPOOF"
    section_a = integrated_stack["section_a_control"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [_make_nlu(Intent.PERSONAL_BANKING_QUERY, entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY))],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_event("Show my balance", call_session_id=call_id, turn_id="t1"))
        assert AgentResponseEvent.model_validate(ws.receive_json()).response_type is ResponseType.VERIFICATION_REQUIRED

        # Spoof verified=True WITHOUT actually verifying DTMF on Section C!
        spoofed = VerificationResultEvent(
            event="verification_result",
            schema_version=1,
            message_id=uuid4(),
            call_session_id=call_id,
            turn_id="t1",
            occurred_at=datetime.now(UTC),
            verified=True,
            auth_level=AuthLevel.L2_VERIFIED,
            attempts_left=3,
            verification_locked=False,
            reason=None,
        ).model_dump(mode="json")
        ws.send_json(spoofed)
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        # Real Section C independently rejects retry with REQUIRES AUTH_LEVEL -> B aborts safely
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "no changes were made" in reply.spoken_response.lower()
        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.pending_control_request is None
        assert st.auth_status == "L1"


def test_11_bank_unavailable_during_verification_preserves_attempts_left(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-BANK-OUTAGE"
    section_a = integrated_stack["section_a_control"]
    bank = integrated_stack["bank"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [_make_nlu(Intent.PERSONAL_BANKING_QUERY, entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY))],
    )

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        ws.send_json(_transcript_event("Show my balance", call_session_id=call_id, turn_id="t1"))
        assert AgentResponseEvent.model_validate(ws.receive_json()).response_type is ResponseType.VERIFICATION_REQUIRED

        bank.fail_verify_tpin = True
        dtmf_outage = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="4821")).json()
        assert dtmf_outage["verified"] is False
        assert dtmf_outage["reason"] == "bank_unavailable"
        assert dtmf_outage["attempts_left"] == 3

        ws.send_json(_verification_event_from_tpin_result(dtmf_outage, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())
        assert reply.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert "temporarily unavailable" in reply.spoken_response.lower()
        assert "incorrect" not in reply.spoken_response.lower()

        st = state_manager.get_state(call_id)
        assert st is not None
        assert st.attempts_left == 3
        assert st.pending_control_request is None


def test_12_lost_stolen_card_block_l1_exception_preserved_and_accepted_by_real_control(
    integrated_stack: dict[str, Any],
) -> None:
    call_id = "CALL-STAGE4-L1-LOST-CARD"
    section_a = integrated_stack["section_a_control"]
    b_to_c = integrated_stack["b_to_c_client"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    # Lock L2 verification via 3 wrong T-PIN entries on real Section C
    for _ in range(2):
        section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t0", digits="9999"))
    locked = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t0", digits="9999")).json()
    assert locked["verification_locked"] is True

    # Section B holds an L1 lost-card block request -> locked event must NOT cancel it
    assert state_manager.create_state(call_id, owner_token="owner") is not None
    state = state_manager.get_state(call_id, owner_token="owner")
    assert state is not None
    lost_req = PendingControlRequest(
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_type": "debit", "last4": "3257", "reason": "lost"},
        origin_intent=Intent.BLOCK_CARD,
        required_auth_level=AuthLevel.L1_IDENTIFIED,
        origin_turn_id="t-lost",
    )
    state.current_intent = Intent.BLOCK_CARD.value
    state.current_step = "awaiting_verification"
    state.pending_auth_intent = Intent.BLOCK_CARD.value
    state.pending_control_request = lost_req

    try:
        conversation_module.handle_verification_result(
            VerificationResultEvent.model_validate(_verification_event_from_tpin_result(locked, turn_id="t-lost")),
            state,
        )
        assert state.pending_control_request == lost_req

        # Submitting the lost-card block directly to real Section C succeeds at L1 even while locked
        ctrl_resp = asyncio.run(
            b_to_c.submit_control(
                ControlRequest(
                    call_session_id=call_id,
                    turn_id="t-lost",
                    operation=lost_req.operation,
                    arguments=dict(lost_req.arguments),
                )
            )
        )
        assert ctrl_resp.status is ControlStatus.REQUIRES
        assert ctrl_resp.requires is Requirement.CONFIRMATION
        assert ctrl_resp.action_id is not None and ctrl_resp.confirmation_token is not None
        assert ctrl_resp.data["read_back"]["last4"] == "3257"
        assert ctrl_resp.data["read_back"]["reason"] == "lost"
        assert ctrl_resp.data["transfer_to"] == "fraud_and_disputes"
    finally:
        state_manager.delete_state(call_id, owner_token="owner")


def test_13_confirmation_required_card_control_stages_without_false_completion(
    integrated_stack: dict[str, Any],
) -> None:
    call_id = "CALL-STAGE4-CARD-CTRL"
    section_a = integrated_stack["section_a_control"]
    audit_sink = integrated_stack["audit_sink"]
    b_to_c = integrated_stack["b_to_c_client"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    # Verify T-PIN first, then fetch real card_ref via GET_CARDS, then stage REQUEST_CARD_CONTROL
    tpin = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t0", digits="4821")).json()
    assert tpin["verified"] is True

    cards_resp = asyncio.run(
        b_to_c.submit_control(
            ControlRequest(call_session_id=call_id, turn_id="t0", operation=Operation.GET_CARDS, arguments={})
        )
    )
    debit_card = next(c for c in cards_resp.data["cards"] if c["card_type"] == "debit")

    with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
        ws.receive_json()
        st = state_manager.get_state(call_id)
        assert st is not None
        st.current_intent = Intent.CARD_CONTROL.value
        st.current_step = "awaiting_verification"
        st.pending_auth_intent = Intent.CARD_CONTROL.value
        st.pending_control_request = PendingControlRequest(
            operation=Operation.REQUEST_CARD_CONTROL,
            arguments={
                "card_ref": debit_card["card_ref"],
                "channel": CardChannel.ECOM.value,
                "enabled": True,
            },
            origin_intent=Intent.CARD_CONTROL,
            required_auth_level=AuthLevel.L2_VERIFIED,
            origin_turn_id="t1",
        )
        assert state_manager.update_state(st)

        ws.send_json(_verification_event_from_tpin_result(tpin, turn_id="t1"))
        reply = AgentResponseEvent.model_validate(ws.receive_json())

        assert reply.turn_id == "t1"
        assert reply.response_type is ResponseType.MISSING_INFORMATION
        assert "confirm" in reply.spoken_response.lower()
        assert "3257" in reply.spoken_response
        assert "done." not in reply.spoken_response.lower()

        updated = state_manager.get_state(call_id)
        assert updated is not None
        assert updated.current_step == "awaiting_confirmation"
        assert updated.pending_control_request is None
        assert isinstance(updated.pending_action, PendingAction)
        assert updated.pending_action.operation is Operation.REQUEST_CARD_CONTROL

    assert any(
        rec.operation_requested is Operation.REQUEST_CARD_CONTROL
        and rec.confirmation_status == "pending"
        and rec.bank_result is None
        for rec in audit_sink.records
    )


def test_14_websocket_disconnect_after_control_submission_leaves_no_duplicate_execution(
    integrated_stack: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "CALL-STAGE4-WS-DROP"
    section_a = integrated_stack["section_a_control"]
    audit_sink = integrated_stack["audit_sink"]
    assert section_a.post(
        "/sessions",
        json={"call_session_id": call_id, "channel": "phone", "caller_id": "7107420369"},
    ).status_code == 200

    _stub_nlu_sequence(
        monkeypatch,
        [_make_nlu(Intent.PERSONAL_BANKING_QUERY, entities=NLUEntities(personal_query_type=PersonalQueryType.ACCOUNTS_SUMMARY))],
    )

    from app.api import websocket as websocket_module

    seen_pre_rollback: list[Any] = []
    real_deliver = websocket_module._deliver_and_cache_response

    async def drop_after_submit(*args: Any, **kwargs: Any) -> None:
        if kwargs.get("event_type") == "verification_result":
            seen_pre_rollback.append(kwargs.get("rollback_state"))
            raise RuntimeError("Simulated WebSocket drop after /control retry")
        return await real_deliver(*args, **kwargs)

    monkeypatch.setattr(websocket_module, "_deliver_and_cache_response", drop_after_submit)

    with pytest.raises(RuntimeError, match="Simulated WebSocket drop after /control retry"):
        with integrated_stack["section_b_ws"].websocket_connect(f"/ws/call/{call_id}") as ws:
            ws.receive_json()
            ws.send_json(_transcript_event("Show my balance", call_session_id=call_id, turn_id="t1"))
            assert AgentResponseEvent.model_validate(ws.receive_json()).response_type is ResponseType.VERIFICATION_REQUIRED

            tpin = section_a.post("/dtmf", json=_dtmf_payload(call_session_id=call_id, turn_id="t1", digits="4821")).json()
            ws.send_json(_verification_event_from_tpin_result(tpin, turn_id="t1"))
            ws.receive_json()

    # Rollback was suppressed once /control was invoked, and state was cleaned up on disconnect
    assert seen_pre_rollback == [None]
    assert state_manager.get_state(call_id) is None
    executed_reads = [
        rec for rec in audit_sink.records
        if rec.operation_requested is Operation.GET_ACCOUNTS_SUMMARY and rec.policy_decision == "allowed"
    ]
    assert len(executed_reads) == 1
    assert section_a.delete(f"/sessions/{call_id}").status_code == 204
