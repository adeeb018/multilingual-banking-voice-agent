"""Unit tests for Phase B Step 3A: NLU schemas, prompts, routing, typed state, and privacy."""

import asyncio
import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from contracts import (
    AuthLevel,
    CardChannel,
    HandoffQueue,
    Operation,
    UserTranscriptEvent,
)
from google.genai import Client as GenAIClient
from google.genai import _transformers, types
from pydantic import ValidationError

from app.handlers.intent_handlers import handle_route
from app.nlu.openrouter_client import _strict_json_schema
from app.nlu.prompts import SYSTEM_INSTRUCTIONS
from app.nlu.schemas import (
    CardBlockReason,
    CardType,
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    RateProduct,
    Sentiment,
)
from app.nlu.service import NLUService, _sanitize_for_model
from app.router.intent_router import RouteTarget, route_intent
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingControlRequest,
    PendingWorkflowSwitch,
)
from app.state.manager import StateManager


def _make_event(transcript: str, *, turn_id: str = "turn-1") -> UserTranscriptEvent:
    return UserTranscriptEvent(
        event="user_transcript",
        schema_version=1,
        message_id=uuid4(),
        call_session_id="call-step3a",
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        transcript=transcript,
        stt_confidence=0.98,
        detected_language="en",
        barge_in=False,
    )


def _make_result(
    intent: Intent,
    *,
    entities: NLUEntities | None = None,
    confidence: float = 0.92,
    confirmation_signal: ConfirmationSignal = ConfirmationSignal.NOT_APPLICABLE,
    language: str = "en",
) -> NLUResult:
    return NLUResult(
        intent=intent,
        entities=entities or NLUEntities(),
        language=language,
        sentiment=Sentiment.NEUTRAL,
        confidence=confidence,
        confirmation_signal=confirmation_signal,
    )


def test_nlu_schema_supports_all_step3a_entities_and_bounds() -> None:
    card_control = _make_result(
        Intent.CARD_CONTROL,
        entities=NLUEntities(
            card_type=CardType.DEBIT,
            card_last4="4821",
            card_channel=CardChannel.ECOM,
            channel_enabled=False,
        ),
    )
    assert card_control.intent == Intent.CARD_CONTROL
    assert card_control.entities.card_channel == CardChannel.ECOM
    assert card_control.entities.channel_enabled is False

    lost_block = _make_result(
        Intent.BLOCK_CARD,
        entities=NLUEntities(
            card_type=CardType.CREDIT,
            card_reason=CardBlockReason.LOST,
        ),
    )
    normal_block = _make_result(
        Intent.BLOCK_CARD,
        entities=NLUEntities(card_type=CardType.DEBIT),
    )
    assert lost_block.entities.card_reason == CardBlockReason.LOST
    assert normal_block.entities.card_reason is None

    personal_txns = _make_result(
        Intent.PERSONAL_BANKING_QUERY,
        entities=NLUEntities(
            personal_query_type=PersonalQueryType.TRANSACTIONS,
            transaction_count=5,
        ),
    )
    assert personal_txns.entities.personal_query_type == PersonalQueryType.TRANSACTIONS
    assert personal_txns.entities.transaction_count == 5

    rate_query = _make_result(
        Intent.KB_QUERY,
        entities=NLUEntities(
            rate_product=RateProduct.NRE_FD,
            tenure_months=12,
            tenure_days=0,
            senior_citizen=True,
        ),
    )
    loan_rate_query = _make_result(
        Intent.KB_QUERY,
        entities=NLUEntities(
            rate_product=RateProduct.LOAN,
            loan_type="personal_loan",
        ),
    )
    assert rate_query.entities.rate_product == RateProduct.NRE_FD
    assert rate_query.entities.senior_citizen is True
    assert loan_rate_query.entities.loan_type == "personal_loan"

    with pytest.raises(ValidationError):
        NLUEntities(transaction_count=0)
    with pytest.raises(ValidationError):
        NLUEntities(tenure_months=-1)
    with pytest.raises(ValidationError):
        NLUEntities(tenure_days=-1)


def test_openrouter_strict_json_schema_includes_all_flat_nullable_entities() -> None:
    strict_schema = _strict_json_schema()
    assert strict_schema["additionalProperties"] is False
    assert set(strict_schema["required"]) == set(strict_schema["properties"])

    entities_schema = strict_schema["$defs"]["NLUEntities"]
    expected_fields = {
        "card_type",
        "card_last4",
        "card_reason",
        "card_channel",
        "channel_enabled",
        "account_type",
        "personal_query_type",
        "transaction_count",
        "rate_product",
        "tenure_months",
        "tenure_days",
        "senior_citizen",
        "loan_type",
        "amount",
        "currency",
    }
    assert set(entities_schema["properties"]) == expected_fields
    assert set(entities_schema["required"]) == expected_fields
    assert entities_schema["additionalProperties"] is False


def test_gemini_structured_schema_compatibility() -> None:
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=NLUResult,
    )
    assert config.response_schema is NLUResult

    dummy_client = GenAIClient(api_key="dummy-key")
    gemini_schema = _transformers.t_schema(dummy_client._api_client, NLUResult)
    entity_props = gemini_schema.properties["entities"].properties
    assert {
        "card_reason",
        "card_channel",
        "channel_enabled",
        "personal_query_type",
        "transaction_count",
        "rate_product",
        "tenure_months",
        "tenure_days",
        "senior_citizen",
        "loan_type",
    }.issubset(entity_props.keys())


def test_prompts_cover_multilingual_distinctions_and_transfer_policy() -> None:
    assert "CARD_CONTROL" in SYSTEM_INSTRUCTIONS
    assert "fixed_deposit" in SYSTEM_INSTRUCTIONS
    assert "personal_query_type" in SYSTEM_INSTRUCTIONS
    assert "card_reason" in SYSTEM_INSTRUCTIONS
    assert "OTHER_BANKING_ACTION" in SYSTEM_INSTRUCTIONS
    assert "Money transfers are NOT supported" in SYSTEM_INSTRUCTIONS
    assert "NEVER infer `LOST` or `STOLEN`" in SYSTEM_INSTRUCTIONS
    # Multilingual cues across English, Hindi, Hinglish, and Malayalam
    assert "मेरे डेबिट कार्ड" in SYSTEM_INSTRUCTIONS
    assert "debit card par POS" in SYSTEM_INSTRUCTIONS
    assert "ഓൺലൈൻ ഇടപാടുകൾ" in SYSTEM_INSTRUCTIONS


def test_card_control_routing_and_handler_workflow_lifecycle() -> None:
    state = ConversationState(call_session_id="call-step3a")
    start_result = _make_result(
        Intent.CARD_CONTROL,
        entities=NLUEntities(
            card_type=CardType.DEBIT,
            card_channel=CardChannel.ATM,
            channel_enabled=False,
        ),
    )

    decision = route_intent(start_result, state)
    assert decision.target == RouteTarget.CARD_CONTROL

    ask_last4 = handle_route(
        decision,
        _make_event("Turn off ATM on my debit card", turn_id="t1"),
        start_result,
        state,
    )
    assert ask_last4.response_type == "card_selection_required"
    assert state.current_intent == Intent.CARD_CONTROL.value
    assert state.current_step == "selecting_card"
    assert state.entities["card_channel"] == "ATM"
    assert state.entities["channel_enabled"] is False

    # Next turn continues CARD_CONTROL and extracts explicit card suffix safely
    suffix_result = _make_result(Intent.CARD_CONTROL, entities=NLUEntities(card_last4="4821"))
    cont_decision = route_intent(suffix_result, state)
    assert cont_decision.target == RouteTarget.CONTINUE_WORKFLOW
    assert cont_decision.workflow_intent == Intent.CARD_CONTROL

    ready_resp = handle_route(
        cont_decision,
        _make_event("The card ending in 4821", turn_id="t2"),
        suffix_result,
        state,
    )
    assert ready_resp.response_type == "workflow_unavailable"
    assert state.entities["card_last4"] == "4821"
    assert state.entities["channel_enabled"] is False


def test_unsupported_money_transfer_routes_safely_as_other_banking_action() -> None:
    state = ConversationState(call_session_id="call-step3a")
    transfer_result = _make_result(
        Intent.OTHER_BANKING_ACTION,
        entities=NLUEntities(amount=2000.0, currency="INR"),
        language="hinglish",
    )

    decision = route_intent(transfer_result, state)
    assert decision.target == RouteTarget.OTHER_BANKING_ACTION

    response = handle_route(
        decision,
        _make_event("Mere dost ko 2000 rupees transfer karo"),
        transfer_result,
        state,
    )
    assert response.response_type == "other_banking_action"
    assert state.current_intent is None
    assert state.current_step == "completed"


def test_typed_pending_models_serialization_and_privacy_guards() -> None:
    pending_req = PendingControlRequest(
        operation=Operation.GET_TRANSACTIONS,
        arguments={"account_ref": "acct_1", "count": 5},
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        required_auth_level=AuthLevel.L2_VERIFIED,
    )
    pending_action = PendingAction(
        action_id="AC-1",
        confirmation_token="tok-abc",
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_type": "debit", "last4": "4821", "reason": "lost"},
        read_back={"operation": "request_card_block", "card_type": "debit", "last4": "4821"},
        transfer_to=HandoffQueue.FRAUD_AND_DISPUTES,
    )
    state = ConversationState(
        call_session_id="call-step3a",
        current_intent=Intent.BLOCK_CARD.value,
        current_step="awaiting_confirmation",
        pending_control_request=pending_req,
        pending_action=pending_action,
    )

    dumped = state.model_dump_json()
    restored = ConversationState.model_validate_json(dumped)
    assert restored.pending_control_request == pending_req
    assert restored.pending_action == pending_action
    assert restored.pending_action.transfer_to == HandoffQueue.FRAUD_AND_DISPUTES

    # Legitimate amounts, masked refs, dates, queries, and card suffixes are allowed
    valid_action = PendingAction(
        action_id="AC-valid",
        confirmation_token="tok-valid",
        operation=Operation.REQUEST_CARD_BLOCK,
        arguments={"card_type": "debit", "last4": "4821", "reason": "lost"},
        read_back={
            "operation": "request_card_block",
            "last4": "4821",
            "amount": 25000.50,
            "masked_account_no": "XXXXXX4821",
            "due_date": "2026-12-17",
            "nested": {"count": 5},
        },
    )
    assert valid_action.read_back["amount"] == 25000.50
    valid_kb_req = PendingControlRequest(
        operation=Operation.SEARCH_KNOWLEDGE,
        arguments={"query": "FD rate for 365 days", "limit": 3},
        origin_intent=Intent.KB_QUERY,
        required_auth_level=AuthLevel.L0_ANONYMOUS,
    )
    assert valid_kb_req.arguments["limit"] == 3

    for bad_key in ("mobile_no", "pin", "tpin", "t-pin", "otp", "cvv", "card_number", "account_number"):
        with pytest.raises(ValidationError):
            PendingControlRequest(
                operation=Operation.GET_CARDS,
                arguments={bad_key: "1234"},
                origin_intent=Intent.PERSONAL_BANKING_QUERY,
                required_auth_level=AuthLevel.L2_VERIFIED,
            )
        with pytest.raises(ValidationError):
            PendingAction(
                action_id="AC-2",
                confirmation_token="tok-2",
                operation=Operation.REQUEST_CARD_BLOCK,
                arguments={"nested": {bad_key: "1234"}},
            )
        with pytest.raises(ValidationError):
            PendingAction(
                action_id="AC-2b",
                confirmation_token="tok-2b",
                operation=Operation.REQUEST_CARD_BLOCK,
                read_back={"items": [{bad_key: "1234"}]},
            )

    # Innocent keys holding sensitive values (nested and top-level) must be rejected
    sensitive_innocent_payloads = [
        {"note": "9876543210"},
        {"nested": {"contact": "+91 98765 43210"}},
        {"note": 9876543210},
        {"ref": "4111222233334444"},
        {"items": [{"acct": "123456789012"}]},
        {"acct": 123456789012},
        {"note": "My T-PIN is 4821"},
        {"note": "OTP 123456"},
        {"note": "CVV 345"},
        {"note": "4821"},
        {"note": "123456"},
        {"note": "345"},
        {"note": 4821},
        {"nested": {"token": "sk-live-abcdefghij123456"}},
    ]
    for bad_payload in sensitive_innocent_payloads:
        with pytest.raises(ValidationError):
            PendingControlRequest(
                operation=Operation.GET_CARDS,
                arguments=bad_payload,
                origin_intent=Intent.PERSONAL_BANKING_QUERY,
                required_auth_level=AuthLevel.L2_VERIFIED,
            )
        with pytest.raises(ValidationError):
            PendingAction(
                action_id="AC-bad-val",
                confirmation_token="tok-bad-val",
                operation=Operation.REQUEST_CARD_BLOCK,
                read_back=bad_payload,
            )


def test_typed_pending_models_deep_copy_isolation() -> None:
    nested_args = {"meta": {"channel": "ECOM"}, "list": [{"k": "v"}]}
    pending_action = PendingAction(
        action_id="AC-dc",
        confirmation_token="tok-dc",
        operation=Operation.REQUEST_CARD_CONTROL,
        arguments=nested_args,
    )
    copied = pending_action.model_copy(deep=True)
    copied.arguments["meta"]["channel"] = "ATM"
    copied.arguments["list"][0]["k"] = "changed"
    assert pending_action.arguments["meta"]["channel"] == "ECOM"
    assert pending_action.arguments["list"][0]["k"] == "v"


def test_workflow_switch_preserves_and_clears_typed_pending_action_and_request() -> None:
    pending_req = PendingControlRequest(
        operation=Operation.REQUEST_CARD_CONTROL,
        arguments={"card_ref": "card_1", "channel": "ECOM", "enabled": False},
        origin_intent=Intent.CARD_CONTROL,
        required_auth_level=AuthLevel.L2_VERIFIED,
    )
    pending_action = PendingAction(
        action_id="AC-3",
        confirmation_token="tok-3",
        operation=Operation.REQUEST_CARD_CONTROL,
        arguments={"card_ref": "card_1", "channel": "ECOM", "enabled": False},
        read_back={"operation": "request_card_control", "channel": "ECOM", "enabled": False},
    )
    state = ConversationState(
        call_session_id="call-step3a",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="selecting_card",
        entities={"card_type": "DEBIT", "card_channel": "ECOM", "channel_enabled": False},
        pending_control_request=pending_req,
        pending_action=None,
    )

    # Switch requested while selecting_card -> snapshot captures typed pending_control_request
    competing = _make_result(
        Intent.KB_QUERY,
        entities=NLUEntities(rate_product=RateProduct.SAVINGS),
    )
    switch_decision = route_intent(competing, state)
    assert switch_decision.target == RouteTarget.SWITCH_WORKFLOW_CONFIRMATION
    handle_route(switch_decision, _make_event("Savings rate?"), competing, state)
    assert isinstance(state.pending_switch, PendingWorkflowSwitch)
    assert state.pending_switch.previous_pending_control_request == pending_req
    assert state.pending_switch.previous_pending_action is None

    # Rejecting switch restores CARD_CONTROL and typed pending_control_request
    reject_result = _make_result(Intent.CONFIRMATION, confirmation_signal=ConfirmationSignal.NO)
    reject_decision = route_intent(reject_result, state)
    resumed = handle_route(reject_decision, _make_event("No"), reject_result, state)
    assert resumed.response_type == "card_selection_required"
    assert state.pending_switch is None
    assert state.pending_control_request == pending_req

    # Snapshot with staged PendingAction also serializes/restores cleanly on rejection
    state_with_action = ConversationState(
        call_session_id="call-step3a-2",
        current_intent=Intent.CARD_CONTROL.value,
        current_step="awaiting_workflow_switch_confirmation",
        pending_switch=PendingWorkflowSwitch(
            target_intent=Intent.KB_QUERY,
            previous_intent=Intent.CARD_CONTROL,
            previous_step="awaiting_confirmation",
            previous_pending_action=pending_action,
            previous_pending_control_request=pending_req,
        ),
    )
    reject_resp = handle_route(
        route_intent(reject_result, state_with_action),
        _make_event("No"),
        reject_result,
        state_with_action,
    )
    assert reject_resp.response_type == "missing_information"
    assert state_with_action.pending_action == pending_action
    assert state_with_action.pending_control_request == pending_req

    # Cancelling clears local typed pending fields
    cancel_result = _make_result(Intent.CANCELLATION)
    cancel_decision = route_intent(cancel_result, state_with_action)
    cancelled = handle_route(
        cancel_decision,
        _make_event("Cancel"),
        cancel_result,
        state_with_action,
    )
    assert cancelled.response_type == "cancelled"
    assert state_with_action.pending_control_request is None
    assert state_with_action.pending_action is None


def test_card_control_card_suffix_privacy_and_bare_pin_protection() -> None:
    # Bare 4-digit input stays redacted even during CARD_CONTROL card selection
    redacted_bare = _sanitize_for_model(
        "4821",
        current_intent=Intent.CARD_CONTROL,
        current_step="selecting_card",
    )
    assert "4821" not in redacted_bare

    # Explicit card suffix is preserved for CARD_CONTROL selecting_card
    preserved = _sanitize_for_model(
        "The card ending in 4821",
        current_intent=Intent.CARD_CONTROL,
        current_step="selecting_card",
    )
    assert "4821" in preserved

    # Spoken PIN and mobile stay redacted
    pin_redacted = _sanitize_for_model(
        "My T-PIN is 4821 and mobile is 9876543210",
        current_intent=Intent.CARD_CONTROL,
        current_step="selecting_card",
    )
    assert "4821" not in pin_redacted
    assert "9876543210" not in pin_redacted

    # StateManager records card_suffix_turn_ids for CARD_CONTROL and NLUService retains only that turn
    manager = StateManager()
    state = manager.create_state("call-card-control")
    assert state is not None
    state.current_intent = Intent.CARD_CONTROL.value
    state.current_step = "selecting_card"
    assert manager.record_exchange(
        state,
        turn_id="turn-suffix",
        customer_transcript="ending in 4821",
        agent_response="Okay",
        language="en",
    )
    stored = manager.get_state("call-card-control")
    assert stored is not None
    assert stored.card_suffix_turn_ids == ["turn-suffix"]

    captured: list[str] = []

    class FakeProvider:
        async def generate_json(self, nlu_input) -> str:
            captured.append(nlu_input.model_dump_json())
            return json.dumps(
                {
                    "intent": "CARD_CONTROL",
                    "entities": {"card_last4": "4821"},
                    "language": "en",
                    "sentiment": "NEUTRAL",
                    "confidence": 0.95,
                    "confirmation_signal": "NOT_APPLICABLE",
                }
            )

    service = NLUService(FakeProvider())
    result = asyncio.run(service.analyze("Turn off ECOM on 4821", "en", stored))
    assert result.intent == Intent.CARD_CONTROL
    assert "4821" in captured[0]
