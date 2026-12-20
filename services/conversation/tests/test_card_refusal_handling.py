"""Regression tests for card-operation refusals, debit-only controls, and lookup lock escalation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from contracts import (
    AuthLevel,
    CardChannel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    HandoffQueue,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import SessionStatus
from app.handlers.conversation import process_turn
from app.handlers.intent_handlers import apply_non_auth_control_response
from app.nlu import nlu_service
from app.nlu.schemas import (
    CardBlockReason,
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    Sentiment,
)
from app.response import ResponseKey, banking_formatter, response_service
from app.state.conversation_state import ConversationState


class _FakeCardControlClient:
    """In-memory Section C double for card block/control refusal and success flows."""

    is_configured = True

    def __init__(
        self,
        *,
        cards: list[dict[str, Any]],
        auth_level: AuthLevel = AuthLevel.L2_VERIFIED,
        refuse_code: str | None = None,
    ) -> None:
        self.cards = cards
        self.auth_level = auth_level
        self.refuse_code = refuse_code
        self.requests: list[ControlRequest] = []

    async def get_session_status(self, call_session_id: str) -> SessionStatus:
        return SessionStatus(
            call_session_id=call_session_id,
            identified=True,
            auth_level=self.auth_level,
            attempts_left=3,
            verification_locked=False,
        )

    async def submit_control(self, request: ControlRequest) -> ControlResponse:
        self.requests.append(request)
        if request.operation is Operation.GET_CARDS:
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                data={"cards": self.cards},
            )

        if request.operation is Operation.TRANSFER_TO_AGENT:
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                result_id="HO-FRAUD-01",
                data={
                    "transfer_to": HandoffQueue.FRAUD_AND_DISPUTES.value,
                    "handoff": {
                        "handoff_id": "HO-FRAUD-01",
                        "queue": HandoffQueue.FRAUD_AND_DISPUTES.value,
                        "reason": request.arguments.get("reason", "fraud"),
                    },
                },
            )

        if request.operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}:
            if self.refuse_code is not None:
                return ControlResponse(
                    status=ControlStatus.REFUSED,
                    error_code=self.refuse_code,
                    message="Refused by Section C.",
                )
            if request.action_id is None:
                return ControlResponse(
                    status=ControlStatus.REQUIRES,
                    requires=Requirement.CONFIRMATION,
                    action_id="AC-1",
                    confirmation_token="tok-123",
                    data={
                        "read_back": {
                            "operation": request.operation.value,
                            "card_type": "debit",
                            "last4": "4821",
                            **(
                                {
                                    "channel": request.arguments["channel"],
                                    "enabled": request.arguments["enabled"],
                                }
                                if request.operation is Operation.REQUEST_CARD_CONTROL
                                else {}
                            ),
                        },
                        "expires_in_seconds": 60,
                    },
                )
            return ControlResponse(
                status=ControlStatus.SUCCESS,
                action_id=request.action_id,
                result_id=request.action_id,
                reference_id="REF-CARD-999",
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


def _make_state(call_id: str = "CALL-CARD-REFUSAL") -> ConversationState:
    return ConversationState(call_session_id=call_id, current_language="en")


@pytest.mark.parametrize(
    ("error_code", "expected_key"),
    [
        ("card_not_active", ResponseKey.CARD_ALREADY_BLOCKED),
        ("no_change", ResponseKey.CARD_CONTROL_NO_CHANGE),
        ("card_not_found", ResponseKey.CARD_NOT_FOUND),
    ],
)
def test_card_refusal_codes_render_specific_localized_responses(
    error_code: str,
    expected_key: ResponseKey,
) -> None:
    state = _make_state("CALL-REFUSAL-MAP")
    event = _transcript("block my card", call_id="CALL-REFUSAL-MAP", turn_id="t1")
    ctrl_resp = ControlResponse(
        status=ControlStatus.REFUSED,
        error_code=error_code,
        message="Section C refusal",
    )
    resp = apply_non_auth_control_response(
        event,
        state,
        ctrl_resp,
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={},
        origin_intent=Intent.BLOCK_CARD,
        success_response_type=ResponseType.OTHER_BANKING_ACTION,
        language="en",
    )
    expected = response_service.get_response(expected_key, "en").text
    assert resp.response_type is ResponseType.WORKFLOW_UNAVAILABLE
    assert resp.spoken_response == expected
    assert resp.spoken_response != response_service.get_response(ResponseKey.ACTION_REFUSED, "en").text


def test_card_lookup_locked_offers_fraud_escalation_and_transfers_on_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        call_id = "CALL-LOOKUP-LOCKED"
        state = _make_state(call_id)
        client = _FakeCardControlClient(
            cards=[],
            auth_level=AuthLevel.L1_IDENTIFIED,
            refuse_code="card_lookup_locked",
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_reason=CardBlockReason.LOST,
                        card_last4="4821",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp1 = await process_turn(
            _transcript("I lost my debit card ending in 4821", call_id=call_id, turn_id="t1"),
            state,
            control_client=client,
        )
        expected_offer = response_service.get_response(ResponseKey.CARD_LOOKUP_LOCKED, "en").text
        assert resp1.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp1.spoken_response == expected_offer
        assert state.pending_escalation is True
        assert state.escalation_reason == "lost_or_stolen"

        # Customer accepts fraud support offer -> TRANSFER_TO_AGENT runs
        resp2 = await process_turn(
            _transcript("Yes", call_id=call_id, turn_id="t2"),
            state,
            control_client=client,
        )
        assert resp2.response_type is ResponseType.HUMAN_TRANSFER
        transfer_calls = [r for r in client.requests if r.operation is Operation.TRANSFER_TO_AGENT]
        assert len(transfer_calls) == 1
        assert transfer_calls[0].arguments["reason"] == "lost_or_stolen"

    asyncio.run(_run())


def test_card_lookup_locked_does_not_reoffer_when_handoff_already_completed() -> None:
    state = _make_state("CALL-LOCKED-DONE")
    state.handoff_completed = True
    event = _transcript("block my card", call_id="CALL-LOCKED-DONE", turn_id="t1")
    ctrl_resp = ControlResponse(
        status=ControlStatus.REFUSED,
        error_code="card_lookup_locked",
        message="Locked",
    )
    resp = apply_non_auth_control_response(
        event,
        state,
        ctrl_resp,
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={},
        origin_intent=Intent.BLOCK_CARD,
        success_response_type=ResponseType.OTHER_BANKING_ACTION,
        language="en",
    )
    assert resp.spoken_response == response_service.get_response(
        ResponseKey.CARD_LOOKUP_LOCKED_NO_OFFER,
        "en",
    ).text
    assert state.pending_escalation is False


def test_credit_card_control_rejected_before_submit_explicit_and_implicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # Case 1: explicit credit card in NLU entities
        state1 = _make_state("CALL-CC-EXPLICIT")
        client1 = _FakeCardControlClient(
            cards=[{"card_ref": "card-cc-1", "card_type": "credit", "last4": "1234", "status": "active"}]
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(
                        card_type=CardType.CREDIT,
                        card_channel=CardChannel.ECOM,
                        channel_enabled=False,
                        card_last4="1234",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp1 = await process_turn(
            _transcript("Disable online payments on my credit card ending in 1234", call_id="CALL-CC-EXPLICIT", turn_id="t1"),
            state1,
            control_client=client1,
        )
        expected = response_service.get_response(ResponseKey.CARD_CONTROL_DEBIT_ONLY, "en").text
        assert resp1.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp1.spoken_response == expected
        assert client1.requests == []

        # Case 2: card_type omitted, GET_CARDS reveals matched card is credit
        state2 = _make_state("CALL-CC-IMPLICIT")
        client2 = _FakeCardControlClient(
            cards=[{"card_ref": "card-cc-1", "card_type": "credit", "last4": "1234", "status": "active"}]
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(
                        card_channel=CardChannel.POS,
                        channel_enabled=True,
                        card_last4="1234",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        resp2 = await process_turn(
            _transcript("Enable shop payments on card ending in 1234", call_id="CALL-CC-IMPLICIT", turn_id="t1"),
            state2,
            control_client=client2,
        )
        assert resp2.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp2.spoken_response == expected
        assert [r.operation for r in client2.requests] == [Operation.GET_CARDS]

    asyncio.run(_run())


def test_normal_card_block_and_control_success_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # Normal REQUEST_CARD_BLOCK
        state_b = _make_state("CALL-NORM-BLOCK")
        client_b = _FakeCardControlClient(
            cards=[{"card_ref": "card-db-1", "card_type": "debit", "last4": "4821", "status": "active"}]
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_reason=CardBlockReason.OTHER,
                        card_last4="4821",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        stage_b = await process_turn(
            _transcript("Block my debit card ending in 4821", call_id="CALL-NORM-BLOCK", turn_id="t1"),
            state_b,
            control_client=client_b,
        )
        assert stage_b.response_type is ResponseType.MISSING_INFORMATION
        assert state_b.pending_action is not None

        exec_b = await process_turn(
            _transcript("Yes", call_id="CALL-NORM-BLOCK", turn_id="t2"),
            state_b,
            control_client=client_b,
        )
        assert exec_b.response_type is ResponseType.OTHER_BANKING_ACTION
        assert "REF-CARD-999" in exec_b.spoken_response

        # Normal REQUEST_CARD_CONTROL
        state_c = _make_state("CALL-NORM-CTRL")
        client_c = _FakeCardControlClient(
            cards=[{"card_ref": "card-db-1", "card_type": "debit", "last4": "4821", "status": "active"}]
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_channel=CardChannel.ATM,
                        channel_enabled=False,
                        card_last4="4821",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )
        stage_c = await process_turn(
            _transcript("Turn off ATM withdrawals on debit card ending in 4821", call_id="CALL-NORM-CTRL", turn_id="t1"),
            state_c,
            control_client=client_c,
        )
        assert stage_c.response_type is ResponseType.MISSING_INFORMATION
        assert state_c.pending_action is not None

        exec_c = await process_turn(
            _transcript("Yes", call_id="CALL-NORM-CTRL", turn_id="t2"),
            state_c,
            control_client=client_c,
        )
        assert exec_c.response_type is ResponseType.OTHER_BANKING_ACTION
        assert "REF-CARD-999" in exec_c.spoken_response

    asyncio.run(_run())


def test_formatter_debit_only_fallback_for_invalid_arguments() -> None:
    ctrl_resp = ControlResponse(
        status=ControlStatus.REFUSED,
        error_code="invalid_arguments",
        message="Card controls are only for debit cards.",
    )
    localized = banking_formatter.format_control_response(
        Operation.REQUEST_CARD_CONTROL,
        ctrl_resp,
        "en",
    )
    assert localized.text == response_service.get_response(
        ResponseKey.CARD_CONTROL_DEBIT_ONLY,
        "en",
    ).text


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_card_refusal_templates_localized_in_all_languages(lang: str) -> None:
    for key in (
        ResponseKey.CARD_ALREADY_BLOCKED,
        ResponseKey.CARD_CONTROL_NO_CHANGE,
        ResponseKey.CARD_NOT_FOUND,
        ResponseKey.CARD_LOOKUP_LOCKED,
        ResponseKey.CARD_LOOKUP_LOCKED_NO_OFFER,
        ResponseKey.CARD_CONTROL_DEBIT_ONLY,
    ):
        rendered = response_service.get_response(key, lang)
        assert rendered.language == lang
        assert rendered.text.strip()


def test_l2_card_block_zero_cards_returns_cards_empty_without_block_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        state = _make_state("CALL-BLK-ZERO")
        client = _FakeCardControlClient(cards=[], auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_reason=CardBlockReason.OTHER,
                        card_last4="4821",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp = await process_turn(
            _transcript("Block my debit card ending in 4821", call_id="CALL-BLK-ZERO", turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp.spoken_response == response_service.get_response(
            ResponseKey.CARDS_EMPTY, "en"
        ).text
        assert [r.operation for r in client.requests] == [Operation.GET_CARDS]
        assert state.current_step == "completed"

    asyncio.run(_run())


def test_l2_card_block_no_matching_card_returns_card_not_found_without_block_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        state = _make_state("CALL-BLK-NOMATCH")
        client = _FakeCardControlClient(
            cards=[
                {
                    "card_ref": "card-db-1",
                    "card_type": "debit",
                    "last4": "1111",
                    "status": "active",
                }
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.BLOCK_CARD,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_reason=CardBlockReason.OTHER,
                        card_last4="9999",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp = await process_turn(
            _transcript("Block my debit card ending in 9999", call_id="CALL-BLK-NOMATCH", turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp.spoken_response == response_service.get_response(
            ResponseKey.CARD_NOT_FOUND, "en"
        ).text
        assert [r.operation for r in client.requests] == [Operation.GET_CARDS]
        assert state.current_step == "completed"

    asyncio.run(_run())


def test_l2_card_control_zero_cards_returns_cards_empty_without_control_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        state = _make_state("CALL-CTL-ZERO")
        client = _FakeCardControlClient(cards=[], auth_level=AuthLevel.L2_VERIFIED)
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_channel=CardChannel.ATM,
                        channel_enabled=False,
                        card_last4="4821",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp = await process_turn(
            _transcript("Turn off ATM withdrawals on debit card 4821", call_id="CALL-CTL-ZERO", turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp.spoken_response == response_service.get_response(
            ResponseKey.CARDS_EMPTY, "en"
        ).text
        assert [r.operation for r in client.requests] == [Operation.GET_CARDS]
        assert state.current_step == "completed"

    asyncio.run(_run())


def test_l2_card_control_no_matching_card_returns_card_not_found_without_control_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        state = _make_state("CALL-CTL-NOMATCH")
        client = _FakeCardControlClient(
            cards=[
                {
                    "card_ref": "card-db-1",
                    "card_type": "debit",
                    "last4": "1111",
                    "status": "active",
                }
            ],
            auth_level=AuthLevel.L2_VERIFIED,
        )
        _stub_nlu(
            monkeypatch,
            [
                NLUResult(
                    intent=Intent.CARD_CONTROL,
                    entities=NLUEntities(
                        card_type=CardType.DEBIT,
                        card_channel=CardChannel.POS,
                        channel_enabled=True,
                        card_last4="9999",
                    ),
                    language="en",
                    sentiment=Sentiment.NEUTRAL,
                    confidence=0.95,
                    confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
                )
            ],
        )

        resp = await process_turn(
            _transcript("Enable POS payments on debit card 9999", call_id="CALL-CTL-NOMATCH", turn_id="t1"),
            state,
            control_client=client,
        )
        assert resp.response_type is ResponseType.WORKFLOW_UNAVAILABLE
        assert resp.spoken_response == response_service.get_response(
            ResponseKey.CARD_NOT_FOUND, "en"
        ).text
        assert [r.operation for r in client.requests] == [Operation.GET_CARDS]
        assert state.current_step == "completed"

    asyncio.run(_run())


async def _assert_card_control_channel_flow(
    monkeypatch: pytest.MonkeyPatch,
    *,
    call_id: str,
    channel: CardChannel,
    enabled: bool,
    utterance: str,
) -> None:
    state = _make_state(call_id)
    client = _FakeCardControlClient(
        cards=[
            {
                "card_ref": "card-db-4821",
                "card_type": "debit",
                "last4": "4821",
                "status": "active",
            }
        ],
        auth_level=AuthLevel.L2_VERIFIED,
    )
    _stub_nlu(
        monkeypatch,
        [
            NLUResult(
                intent=Intent.CARD_CONTROL,
                entities=NLUEntities(
                    card_type=CardType.DEBIT,
                    card_channel=channel,
                    channel_enabled=enabled,
                    card_last4="4821",
                ),
                language="en",
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
        ],
    )

    stage_resp = await process_turn(
        _transcript(utterance, call_id=call_id, turn_id="t1"),
        state,
        control_client=client,
    )
    assert stage_resp.response_type is ResponseType.MISSING_INFORMATION
    assert "REF-CARD-999" not in stage_resp.spoken_response
    assert "tok-123" not in stage_resp.spoken_response
    assert state.pending_action is not None
    assert state.pending_action.operation is Operation.REQUEST_CARD_CONTROL

    exec_resp = await process_turn(
        _transcript("Yes", call_id=call_id, turn_id="t2"),
        state,
        control_client=client,
    )
    assert exec_resp.response_type is ResponseType.OTHER_BANKING_ACTION
    assert "REF-CARD-999" in exec_resp.spoken_response
    assert "tok-123" not in exec_resp.spoken_response
    control_calls = [
        r for r in client.requests if r.operation is Operation.REQUEST_CARD_CONTROL
    ]
    assert len(control_calls) == 2
    assert control_calls[0].arguments == {
        "card_ref": "card-db-4821",
        "channel": channel.value,
        "enabled": enabled,
    }
    assert control_calls[1].arguments == control_calls[0].arguments
    assert control_calls[1].action_id == "AC-1"
    assert control_calls[1].confirmation_token == "tok-123"


def test_l2_card_control_atm_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(
        _assert_card_control_channel_flow(
            monkeypatch,
            call_id="CALL-ATM-ON",
            channel=CardChannel.ATM,
            enabled=True,
            utterance="Enable ATM withdrawals on debit card ending in 4821",
        )
    )


def test_l2_card_control_atm_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(
        _assert_card_control_channel_flow(
            monkeypatch,
            call_id="CALL-ATM-OFF",
            channel=CardChannel.ATM,
            enabled=False,
            utterance="Disable ATM withdrawals on debit card ending in 4821",
        )
    )


def test_l2_card_control_pos_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(
        _assert_card_control_channel_flow(
            monkeypatch,
            call_id="CALL-POS-ON",
            channel=CardChannel.POS,
            enabled=True,
            utterance="Enable POS payments on debit card ending in 4821",
        )
    )


def test_l2_card_control_pos_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(
        _assert_card_control_channel_flow(
            monkeypatch,
            call_id="CALL-POS-OFF",
            channel=CardChannel.POS,
            enabled=False,
            utterance="Disable POS payments on debit card ending in 4821",
        )
    )
