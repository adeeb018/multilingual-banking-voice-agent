"""Deterministic conversation logic, independent of the API transport."""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from uuid import uuid4
from typing import Any

from contracts import (
    AgentResponseEvent,
    AuthLevel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Decision,
    EventType,
    Operation,
    Requirement,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
    meets,
)
from pydantic import ValidationError

from app import control_client as control_client_module
from app.control_client import (
    ControlClient,
    ControlClientError,
    ControlConnectionError,
    ControlIdentityConflictError,
    ControlInvalidResponseError,
    ControlSessionNotFoundError,
    ControlTimeoutError,
)
from app.handlers.context_manager import extract_product_from_text, update_topic_context
from app.handlers.escalation import (
    can_offer_proactive_escalation,
    clear_pending_escalation,
    derive_handoff_reason,
    detect_explicit_human_request,
    detect_frustration_signal,
    detect_handoff_reason_from_text,
    offer_escalation,
    tick_escalation_cooldown,
)
from app.handlers.intent_handlers import (
    VERIFICATION_REQUIRED_RESPONSE_TYPE,
    _complete_workflow,
    _preferred_language,
    apply_non_auth_control_response,
    apply_session_status,
    build_localized_event_response,
    build_localized_response,
    build_personal_banking_request,
    build_text_response,
    build_understanding_failure_response,
    classify_confirmation_utterance,
    clear_pending_control_state,
    collect_card_operation_inputs,
    extract_account_ordinal,
    extract_account_type_hint,
    extract_corrected_account_suffix,
    format_account_selection_options,
    selected_account_suffix,
    handle_requires_auth_level,
    handle_route,
    is_card_ref_non_debit,
    is_natural_cancellation_utterance,
    match_account_ref_from_summary,
    match_card_ref_from_cards,
    restore_saved_workflow,
    submit_control_for_operation,
)
from app.handlers.step3c_handlers import (
    _execute_kb_search,
    _handle_kb_or_rate_turn,
    handle_human_handoff,
    handle_step3c_turn,
)
from app.nlu import nlu_service
from app.nlu.schemas import (
    ConfirmationSignal,
    Intent,
    NLUEntities,
    NLUResult,
    PersonalQueryType,
    Sentiment,
)
from app.response import ResponseKey, banking_formatter, response_service
from app.router.intent_router import (
    RouteDecision,
    RouteTarget,
    is_unblock_card_request,
    route_intent,
)
from app.sanitization import (
    _ASCII_TRANSLATION,
    contains_credential_keyword,
    contains_explicit_credential,
    extract_account_suffix,
    extract_mobile_number,
    is_ambiguous_four_digit_input,
)
from app.settings import settings
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingControlRequest,
)
from app.timing import correlation_context, log_stage_timing


logger = logging.getLogger(__name__)


class InvalidVerificationResultError(ValueError):
    """Raised when an inbound VerificationResultEvent is unexpected or contradictory."""


def _card_not_found_response_key(cards_data: Any) -> ResponseKey:
    """Return CARDS_EMPTY when GET_CARDS returned no cards, else CARD_NOT_FOUND."""
    raw_cards = cards_data.get("cards") if isinstance(cards_data, dict) else None
    if isinstance(raw_cards, list) and len(raw_cards) == 0:
        return ResponseKey.CARDS_EMPTY
    return ResponseKey.CARD_NOT_FOUND


def _is_l1_lost_or_stolen_card_block(pending: PendingControlRequest) -> bool:
    if pending.operation is not Operation.REQUEST_CARD_BLOCK:
        return False
    if pending.required_auth_level is AuthLevel.L1_IDENTIFIED:
        return True
    arg_reason = pending.arguments.get("reason")
    if isinstance(arg_reason, str) and arg_reason.strip().lower() in {"lost", "stolen"}:
        return True
    entity_reason = pending.entities.get("card_reason")
    if isinstance(entity_reason, str) and entity_reason.strip().upper() in {"LOST", "STOLEN"}:
        return True
    return False


def handle_verification_result(
    event: VerificationResultEvent,
    state: ConversationState,
) -> AgentResponseEvent:
    """Process a non-secret Section A verification outcome without calling NLU or /control.

    Section C remains authoritative for authentication and operation execution.
    Never promote `state.auth_status` from this event, never pass it to NLU, and
    never record it as a conversation exchange.
    """
    if event.call_session_id != state.call_session_id:
        raise InvalidVerificationResultError(
            "Verification result call_session_id does not match the active call session."
        )
    if state.current_step != "awaiting_verification":
        raise InvalidVerificationResultError(
            "Verification result was received when no verification is pending."
        )
    pending = state.pending_control_request
    if pending is None:
        raise InvalidVerificationResultError(
            "Verification result was received with no pending banking request."
        )
    if pending.origin_turn_id is not None and event.turn_id != pending.origin_turn_id:
        raise InvalidVerificationResultError(
            "Verification result turn_id does not match the pending verification turn."
        )

    reason = (
        event.reason.strip().lower()
        if isinstance(event.reason, str) and event.reason.strip()
        else None
    )

    if event.verified:
        if event.verification_locked:
            raise InvalidVerificationResultError(
                "Verification result cannot be both verified and locked."
            )
        if (
            not meets(event.auth_level, AuthLevel.L2_VERIFIED)
            or not meets(event.auth_level, pending.required_auth_level)
        ):
            raise InvalidVerificationResultError(
                "Verified result does not satisfy the required authentication level."
            )
        if reason is not None and reason != "verified":
            raise InvalidVerificationResultError(
                "Verified result cannot carry a failure reason."
            )

        state.verification_locked = False
        state.attempts_left = event.attempts_left
        state.verification_ready_for_retry = True
        state.current_step = "awaiting_control_retry"
        return build_localized_event_response(
            event,
            state,
            ResponseKey.VERIFICATION_COMPLETED_PENDING_RETRY,
            ResponseType.CLARIFICATION,
        )

    if reason in {"locked", "verification_locked"} and not event.verification_locked:
        raise InvalidVerificationResultError(
            "Verification result reason indicates locked state while verification_locked is false."
        )
    if reason == "verified":
        raise InvalidVerificationResultError(
            "Unverified result cannot carry a verified reason."
        )
    if reason == "wrong_pin" and not event.verification_locked and event.attempts_left == 0:
        raise InvalidVerificationResultError(
            "Zero attempts remaining is inconsistent with an unlocked wrong_pin result."
        )

    if event.verification_locked or reason in {"locked", "verification_locked"}:
        state.verification_locked = True
        state.attempts_left = event.attempts_left
        state.verification_ready_for_retry = False
        if _is_l1_lost_or_stolen_card_block(pending):
            # Preserve L1 lost/stolen card block so Section C's L1 policy remains usable.
            state.current_step = "awaiting_control_retry"
            return build_localized_event_response(
                event,
                state,
                ResponseKey.VERIFICATION_LOCKED_LOST_CARD_PRESERVED,
                ResponseType.CLARIFICATION,
            )
        state.pending_control_request = None
        state.pending_auth_intent = None
        _complete_workflow(state)
        if can_offer_proactive_escalation(state, force=True):
            offer_escalation(
                state,
                reason=(
                    "card_issue"
                    if pending.operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}
                    else "account_issue"
                ),
            )
        return build_localized_event_response(
            event,
            state,
            ResponseKey.VERIFICATION_LOCKED,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if reason in {"bank_unavailable", "audit_unavailable", "service_unavailable", "unavailable"}:
        # Match existing Section B workflow conventions on bank/control unavailability:
        # preserve Section C's unconsumed attempts_left, clear the dangling workflow, and
        # do not treat the outage as a wrong PIN.
        state.attempts_left = event.attempts_left
        state.verification_locked = event.verification_locked
        state.verification_ready_for_retry = False
        state.pending_control_request = None
        state.pending_auth_intent = None
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.CONTROL_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if reason == "not_identified":
        state.identified = False
        state.attempts_left = event.attempts_left
        state.verification_locked = event.verification_locked
        state.verification_ready_for_retry = False
        state.current_step = "awaiting_mobile_number"
        return build_localized_event_response(
            event,
            state,
            ResponseKey.ASK_MOBILE_NUMBER,
            ResponseType.IDENTIFICATION_REQUIRED,
        )

    state.verification_ready_for_retry = False
    state.verification_locked = False
    state.attempts_left = event.attempts_left
    state.current_step = "awaiting_verification"

    if reason == "incomplete":
        return build_localized_event_response(
            event,
            state,
            ResponseKey.ASK_KEYPAD_TPIN,
            VERIFICATION_REQUIRED_RESPONSE_TYPE,
        )

    if event.attempts_left == 1:
        return build_localized_event_response(
            event,
            state,
            ResponseKey.TPIN_RETRY_LAST_ATTEMPT,
            VERIFICATION_REQUIRED_RESPONSE_TYPE,
        )
    if event.attempts_left > 1:
        return build_localized_event_response(
            event,
            state,
            ResponseKey.TPIN_RETRY_WITH_ATTEMPTS,
            VERIFICATION_REQUIRED_RESPONSE_TYPE,
            attempts_left=event.attempts_left,
        )
    return build_localized_event_response(
        event,
        state,
        ResponseKey.ASK_KEYPAD_TPIN,
        VERIFICATION_REQUIRED_RESPONSE_TYPE,
    )


def _success_response_type_for_intent(intent: Intent) -> ResponseType:
    return {
        Intent.PERSONAL_BANKING_QUERY: ResponseType.PERSONAL_BANKING_QUERY,
        Intent.KB_QUERY: ResponseType.KB_QUERY,
        Intent.HUMAN_TRANSFER: ResponseType.HUMAN_TRANSFER,
    }.get(intent, ResponseType.OTHER_BANKING_ACTION)


def _clear_pending_control_state(state: ConversationState) -> None:
    state.pending_control_request = None
    state.pending_auth_intent = None
    state.verification_ready_for_retry = False
    state.control_retry_in_progress = False
    state.control_retry_uncertain = False


async def retry_pending_control_request(
    event: VerificationResultEvent,
    state: ConversationState,
    *,
    control_client: ControlClient | None = None,
    on_before_submit: Callable[[ConversationState], None] | None = None,
) -> AgentResponseEvent:
    """Retry the exact saved PendingControlRequest once after verified VerificationResultEvent.

    Section C remains sole authority for auth/policy/execution. Never invokes NLU,
    never calls GET /sessions/{id}, and never promotes state.auth_status.
    """
    if not isinstance(event, VerificationResultEvent):
        raise InvalidVerificationResultError("Retry requires a validated VerificationResultEvent.")
    if event.call_session_id != state.call_session_id:
        raise InvalidVerificationResultError(
            "Verification result call_session_id does not match the active call session."
        )
    if state.current_step != "awaiting_control_retry" or not state.verification_ready_for_retry:
        raise InvalidVerificationResultError(
            "Conversation state is not ready for pending control retry."
        )
    if state.control_retry_in_progress or state.control_retry_uncertain:
        raise InvalidVerificationResultError(
            "Pending control retry is already in progress or has an uncertain outcome."
        )
    pending = state.pending_control_request
    if pending is None:
        raise InvalidVerificationResultError("No pending banking request exists to retry.")
    if pending.origin_turn_id is not None and event.turn_id != pending.origin_turn_id:
        raise InvalidVerificationResultError(
            "Verification result turn_id does not match the pending banking request."
        )

    active_control_client = (
        control_client
        if control_client is not None
        else control_client_module.control_client
    )
    if not active_control_client.is_configured:
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.CONTROL_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    # Atomic in-progress guard before any async HTTP await.
    state.control_retry_in_progress = True
    state.verification_ready_for_retry = False
    if on_before_submit is not None:
        on_before_submit(state)

    turn_id = pending.origin_turn_id or event.turn_id
    retry_arguments = dict(pending.arguments)
    needs_card_ref = (
        pending.workflow_step == "awaiting_auth_for_card_action"
        and pending.operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}
        and "card_ref" not in retry_arguments
        and not _is_l1_lost_or_stolen_card_block(pending)
    )
    needs_account_ref = (
        pending.operation is Operation.GET_TRANSACTIONS
        and "account_ref" not in retry_arguments
    )

    try:
        if needs_account_ref:
            summary_resp = await active_control_client.submit_control(
                ControlRequest(
                    call_session_id=state.call_session_id,
                    turn_id=turn_id,
                    operation=Operation.GET_ACCOUNTS_SUMMARY,
                    arguments={},
                )
            )
            if summary_resp.status is ControlStatus.REQUIRES and summary_resp.requires is Requirement.AUTH_LEVEL:
                clear_pending_control_state(state)
                _complete_workflow(state)
                return build_localized_event_response(
                    event,
                    state,
                    ResponseKey.VERIFICATION_AUTH_NOT_CONFIRMED,
                    ResponseType.WORKFLOW_UNAVAILABLE,
                )
            if summary_resp.status is not ControlStatus.SUCCESS:
                state.control_retry_in_progress = False
                return apply_non_auth_control_response(
                    event,
                    state,
                    summary_resp,
                    operation=pending.operation,
                    arguments=retry_arguments,
                    origin_intent=pending.origin_intent,
                    success_response_type=_success_response_type_for_intent(pending.origin_intent),
                    language=state.current_language,
                )
            account_ref, match_status, matched_accounts = match_account_ref_from_summary(
                summary_resp.data,
                account_type=pending.entities.get("account_type"),
                last4=pending.entities.get("last4"),
            )
            if match_status != "matched" or account_ref is None:
                clear_pending_control_state(state)
                if matched_accounts:
                    state.current_intent = pending.origin_intent.value
                    state.current_step = "selecting_account"
                    preserved = dict(pending.entities)
                    preserved.setdefault("personal_query_type", PersonalQueryType.TRANSACTIONS.value)
                    if match_status == "not_found":
                        preserved.pop("account_type", None)
                        preserved.pop("last4", None)
                    state.entities = preserved
                    options_text = format_account_selection_options(
                        matched_accounts,
                        language=state.current_language,
                    )
                    if match_status == "not_found" and options_text:
                        return build_localized_event_response(
                            event,
                            state,
                            ResponseKey.ASK_ACCOUNT_SELECTION_UNMATCHED,
                            ResponseType.ACCOUNT_SELECTION_REQUIRED,
                            options=options_text,
                        )
                    if options_text:
                        return build_localized_event_response(
                            event,
                            state,
                            ResponseKey.ASK_ACCOUNT_SELECTION_WITH_OPTIONS,
                            ResponseType.ACCOUNT_SELECTION_REQUIRED,
                            options=options_text,
                        )
                    return build_localized_event_response(
                        event,
                        state,
                        ResponseKey.ASK_ACCOUNT_TYPE_OR_LAST_FOUR,
                        ResponseType.ACCOUNT_SELECTION_REQUIRED,
                    )
                _complete_workflow(state)
                return build_localized_event_response(
                    event,
                    state,
                    ResponseKey.ACCOUNT_SUMMARY_EMPTY,
                    ResponseType.PERSONAL_BANKING_QUERY,
                )
            retry_arguments["account_ref"] = account_ref

        if needs_card_ref:
            cards_resp = await active_control_client.submit_control(
                ControlRequest(
                    call_session_id=state.call_session_id,
                    turn_id=turn_id,
                    operation=Operation.GET_CARDS,
                    arguments={},
                )
            )
            if cards_resp.status is ControlStatus.REQUIRES and cards_resp.requires is Requirement.AUTH_LEVEL:
                clear_pending_control_state(state)
                _complete_workflow(state)
                return build_localized_event_response(
                    event,
                    state,
                    ResponseKey.VERIFICATION_AUTH_NOT_CONFIRMED,
                    ResponseType.WORKFLOW_UNAVAILABLE,
                )
            if cards_resp.status is not ControlStatus.SUCCESS:
                state.control_retry_in_progress = False
                return apply_non_auth_control_response(
                    event,
                    state,
                    cards_resp,
                    operation=pending.operation,
                    arguments=retry_arguments,
                    origin_intent=pending.origin_intent,
                    success_response_type=_success_response_type_for_intent(pending.origin_intent),
                    language=state.current_language,
                )
            card_ref, match_status = match_card_ref_from_cards(
                cards_resp.data,
                card_type=pending.entities.get("card_type"),
                card_last4=pending.entities.get("card_last4"),
            )
            if match_status != "matched" or card_ref is None:
                clear_pending_control_state(state)
                if match_status == "ambiguous":
                    state.current_intent = pending.origin_intent.value
                    state.current_step = "selecting_card"
                    state.entities = dict(pending.entities)
                    return build_localized_event_response(
                        event,
                        state,
                        ResponseKey.ASK_CARD_TYPE_OR_LAST_FOUR,
                        ResponseType.CARD_SELECTION_REQUIRED,
                    )
                _complete_workflow(state)
                return build_localized_event_response(
                    event,
                    state,
                    _card_not_found_response_key(cards_resp.data),
                    ResponseType.WORKFLOW_UNAVAILABLE,
                )
            if (
                pending.operation is Operation.REQUEST_CARD_CONTROL
                and is_card_ref_non_debit(cards_resp.data, card_ref)
            ):
                clear_pending_control_state(state)
                _complete_workflow(state)
                return build_localized_event_response(
                    event,
                    state,
                    ResponseKey.CARD_CONTROL_DEBIT_ONLY,
                    ResponseType.WORKFLOW_UNAVAILABLE,
                )
            retry_arguments["card_ref"] = card_ref

        request = ControlRequest(
            call_session_id=state.call_session_id,
            turn_id=turn_id,
            operation=pending.operation,
            arguments=retry_arguments,
        )
        ctrl_resp: ControlResponse = await active_control_client.submit_control(request)
    except ControlSessionNotFoundError:
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.SESSION_NOT_FOUND,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    except ControlIdentityConflictError:
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.IDENTITY_CONFLICT,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    except (ControlTimeoutError, ControlConnectionError, ControlInvalidResponseError):
        # Network timeout/drop/invalid response after submission leaves Section C's
        # outcome uncertain: never blindly resubmit, preserve pending request context,
        # and move out of awaiting_control_retry so future turns cannot duplicate.
        state.control_retry_in_progress = False
        state.verification_ready_for_retry = False
        state.control_retry_uncertain = True
        state.current_step = "control_retry_uncertain"
        return build_localized_event_response(
            event,
            state,
            ResponseKey.ACTION_UNKNOWN_OUTCOME,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    except ControlClientError:
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.CONTROL_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    state.control_retry_in_progress = False

    if ctrl_resp.status is ControlStatus.REQUIRES and ctrl_resp.requires is Requirement.AUTH_LEVEL:
        # Unexpected repeated auth requirement after verified event: never loop.
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.VERIFICATION_AUTH_NOT_CONFIRMED,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    saved_entities = dict(pending.entities)
    response = apply_non_auth_control_response(
        event,
        state,
        ctrl_resp,
        operation=pending.operation,
        arguments=retry_arguments,
        origin_intent=pending.origin_intent,
        success_response_type=_success_response_type_for_intent(pending.origin_intent),
        language=state.current_language,
    )
    if state.pending_action is not None:
        state.entities = saved_entities
    return response

MIN_STT_CONFIDENCE = 0.70
MIN_CONFIRMATION_STT_CONFIDENCE = 0.85
_INVALID_MOBILE_DIGIT_RUN = re.compile(r"[0-9]{3,}")
_CANCEL_OR_STOP_HINT = re.compile(
    r"(?<!\w)(?:cancel|stop|never\s*mind|abort|quit|nahi|mat|band|ruko"
    r"|रद्द|बंद|रोक|വേണ്ട|റദ്ദാക്ക)(?!\w)",
    flags=re.IGNORECASE,
)
_CANCEL_ACCOUNT_SELECTION = re.compile(
    r"\b(?:cancel|stop|abort|never\s*mind|(?:do\s+not|don['’]t)\s+(?:show|check|continue|retrieve|read|tell))\b",
    re.IGNORECASE,
)
_AUTH_REQUIRED_TARGETS = frozenset(
    {RouteTarget.PERSONAL_BANKING_QUERY, RouteTarget.BLOCK_CARD, RouteTarget.CARD_CONTROL}
)


def create_initial_greeting(
    call_session_id: str,
) -> AgentResponseEvent:
    localized = response_service.get_response(ResponseKey.GREETING, "en")
    return AgentResponseEvent(
        event=EventType.AGENT_RESPONSE,
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id="initial",
        occurred_at=datetime.now(UTC),
        spoken_response=localized.text,
        response_language=localized.language,
        decision=Decision.GREETING,
        response_type=ResponseType.GREETING,
    )


def _clarify_low_stt(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    response_key: ResponseKey,
    response_type: ResponseType,
) -> AgentResponseEvent:
    return build_localized_response(
        event,
        state,
        response_key,
        response_type,
    )


def _control_error_response(
    event: UserTranscriptEvent,
    state: ConversationState,
    exc: ControlClientError,
) -> AgentResponseEvent:
    _complete_workflow(state)
    if isinstance(exc, ControlSessionNotFoundError):
        return build_localized_response(
            event,
            state,
            ResponseKey.SESSION_NOT_FOUND,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    if isinstance(exc, ControlIdentityConflictError):
        return build_localized_response(
            event,
            state,
            ResponseKey.IDENTITY_CONFLICT,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    state.backend_failures += 1
    state.failed_turns += 1
    if (
        state.backend_failures >= settings.escalation_backend_failure_threshold
        and can_offer_proactive_escalation(state)
    ):
        offer_escalation(state, reason=derive_handoff_reason(state))
        return build_localized_response(
            event,
            state,
            ResponseKey.ESCALATION_OFFER_BACKEND,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    return build_localized_response(
        event,
        state,
        ResponseKey.CONTROL_UNAVAILABLE,
        ResponseType.WORKFLOW_UNAVAILABLE,
    )


async def _handle_mobile_identification_step(
    event: UserTranscriptEvent,
    state: ConversationState,
    client: ControlClient,
) -> AgentResponseEvent | None:
    """Deterministically handle spoken mobile capture when awaiting_mobile_number is active."""
    if _CANCEL_OR_STOP_HINT.search(event.transcript) or is_natural_cancellation_utterance(
        event.transcript
    ):
        clear_pending_control_state(state)
        _complete_workflow(state)
        state.current_step = "awaiting_transcript"
        return build_localized_response(event, state, ResponseKey.LOCAL_CANCELLATION_NOTICE, ResponseType.CANCELLED)
    mobile_no = extract_mobile_number(event.transcript)
    if mobile_no is not None:
        if not client.is_configured:
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.CONTROL_UNAVAILABLE,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )
        try:
            status = await client.identify_customer(state.call_session_id, mobile_no)
        except ControlClientError as exc:
            return _control_error_response(event, state, exc)
        except ValueError:
            return build_localized_response(
                event,
                state,
                ResponseKey.INVALID_MOBILE_NUMBER,
                ResponseType.IDENTIFICATION_REQUIRED,
            )

        if not status.identified:
            apply_session_status(state, status)
            state.current_step = "awaiting_mobile_number"
            return build_localized_response(
                event,
                state,
                ResponseKey.MOBILE_NOT_RECOGNIZED,
                ResponseType.IDENTIFICATION_REQUIRED,
            )

        # Validate authoritative status from Section C before promoting state.
        try:
            verified_status = await client.get_session_status(state.call_session_id)
        except ControlClientError as exc:
            return _control_error_response(event, state, exc)

        apply_session_status(state, verified_status)
        if not verified_status.identified:
            state.current_step = "awaiting_mobile_number"
            return build_localized_response(
                event,
                state,
                ResponseKey.MOBILE_NOT_RECOGNIZED,
                ResponseType.IDENTIFICATION_REQUIRED,
            )

        origin_intent = state.pending_auth_intent
        if (
            verified_status.verification_locked
            and origin_intent == Intent.PERSONAL_BANKING_QUERY.value
        ):
            _complete_workflow(state)
            if can_offer_proactive_escalation(state, force=True):
                offer_escalation(state, reason="account_issue")
            return build_localized_response(
                event,
                state,
                ResponseKey.VERIFICATION_LOCKED,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )

        if (
            origin_intent in {
                Intent.BLOCK_CARD.value,
                Intent.CARD_CONTROL.value,
                Intent.PERSONAL_BANKING_QUERY.value,
            }
            and state.pending_control_request is None
        ):
            resumed_intent = Intent(origin_intent)
            state.current_intent = origin_intent
            state.current_step = "resuming_after_identification"
            resumed_language = _preferred_language(
                state.current_language,
                event.detected_language,
                "en",
            )
            resumed_result = NLUResult(
                intent=resumed_intent,
                entities=NLUEntities(),
                language=resumed_language,
                sentiment=Sentiment.NEUTRAL,
                confidence=1.0,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
            if resumed_intent is Intent.PERSONAL_BANKING_QUERY:
                operation, arguments = build_personal_banking_request(
                    resumed_result, state, initial_entities=state.entities
                )
                if operation is None:
                    state.pending_auth_intent = None
                    state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
                    state.current_step = "selecting_personal_query_type"
                    return build_localized_response(
                        event,
                        state,
                        ResponseKey.ASK_PERSONAL_BANKING_QUERY_TYPE,
                        ResponseType.MISSING_INFORMATION,
                        nlu_language=resumed_language,
                    )
                return await submit_control_for_operation(
                    event,
                    resumed_result,
                    state,
                    client,
                    operation=operation,
                    arguments=arguments,
                    origin_intent=resumed_intent,
                    response_type=ResponseType.PERSONAL_BANKING_QUERY,
                    workflow_step="submitting_personal_banking_query",
                )
            return await _handle_card_operation_turn(
                event,
                resumed_result,
                state,
                client,
                origin_intent=resumed_intent,
            )

        _complete_workflow(state)

        return build_localized_response(
            event,
            state,
            ResponseKey.IDENTIFICATION_SUCCESS,
            ResponseType.CLARIFICATION,
            masked_mobile=verified_status.masked_mobile or "",
        )

    if contains_credential_keyword(event.transcript) or is_ambiguous_four_digit_input(
        event.transcript
    ):
        return build_localized_response(
            event,
            state,
            ResponseKey.SECURITY_WARNING,
            ResponseType.IDENTIFICATION_REQUIRED,
        )

    ascii_transcript = event.transcript.translate(_ASCII_TRANSLATION)
    if _INVALID_MOBILE_DIGIT_RUN.search(ascii_transcript):
        return build_localized_response(
            event,
            state,
            ResponseKey.INVALID_MOBILE_NUMBER,
            ResponseType.IDENTIFICATION_REQUIRED,
        )

    return None


def _needs_session_auth_check(
    decision: RouteDecision,
    result: NLUResult,
    state: ConversationState,
) -> Intent | None:
    if decision.target in _AUTH_REQUIRED_TARGETS:
        return decision.intent
    if (
        decision.target == RouteTarget.CONTINUE_WORKFLOW
        and decision.workflow_intent in {Intent.PERSONAL_BANKING_QUERY, Intent.BLOCK_CARD, Intent.CARD_CONTROL}
        and state.current_step not in {"awaiting_confirmation", "awaiting_mobile_number", "awaiting_verification"}
        and state.pending_action is None
    ):
        return decision.workflow_intent
    if (
        decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
        and state.pending_switch is not None
        and result.intent != Intent.CANCELLATION
        and result.confirmation_signal == ConfirmationSignal.YES
        and state.pending_switch.target_intent
        in {Intent.PERSONAL_BANKING_QUERY, Intent.BLOCK_CARD, Intent.CARD_CONTROL}
    ):
        return state.pending_switch.target_intent
    return None


def _active_card_operation_intent(
    decision: RouteDecision,
    result: NLUResult,
    state: ConversationState,
) -> tuple[Intent | None, dict[str, Any] | None]:
    if decision.target in {RouteTarget.BLOCK_CARD, RouteTarget.CARD_CONTROL}:
        return decision.intent, None
    if (
        decision.target == RouteTarget.CONTINUE_WORKFLOW
        and decision.workflow_intent in {Intent.PERSONAL_BANKING_QUERY, Intent.BLOCK_CARD, Intent.CARD_CONTROL}
        and state.current_step not in {"awaiting_confirmation", "awaiting_mobile_number", "awaiting_verification"}
        and state.pending_action is None
    ):
        return decision.workflow_intent, None
    if (
        decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
        and state.pending_switch is not None
        and result.intent != Intent.CANCELLATION
        and result.confirmation_signal == ConfirmationSignal.YES
        and state.pending_switch.target_intent in {Intent.BLOCK_CARD, Intent.CARD_CONTROL}
    ):
        return state.pending_switch.target_intent, dict(state.pending_switch.target_entities)
    return None, None


async def _resolve_account_and_submit_transactions(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    arguments: dict[str, Any],
    language: str,
    ordinal_index: int | None = None,
) -> AgentResponseEvent:
    """Fetch GET_ACCOUNTS_SUMMARY, match account_ref, and submit GET_TRANSACTIONS or clarify."""
    try:
        summary_resp = await client.submit_control(
            ControlRequest(
                call_session_id=state.call_session_id,
                turn_id=event.turn_id,
                operation=Operation.GET_ACCOUNTS_SUMMARY,
                arguments={},
            )
        )
    except ControlClientError as exc:
        _complete_workflow(state)
        return _control_error_response(event, state, exc)

    if (
        summary_resp.status is ControlStatus.REQUIRES
        and summary_resp.requires is Requirement.AUTH_LEVEL
    ):
        return handle_requires_auth_level(
            event,
            state,
            operation=Operation.GET_TRANSACTIONS,
            arguments=arguments,
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            control_response=summary_resp,
            language=language,
            workflow_step="submitting_personal_banking_query",
        )
    if summary_resp.status is not ControlStatus.SUCCESS:
        return apply_non_auth_control_response(
            event,
            state,
            summary_resp,
            operation=Operation.GET_TRANSACTIONS,
            arguments=arguments,
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            success_response_type=ResponseType.PERSONAL_BANKING_QUERY,
            language=language,
        )

    account_ref, match_status, matched_accounts = match_account_ref_from_summary(
        summary_resp.data,
        account_type=state.entities.get("account_type"),
        last4=state.entities.get("last4"),
        transcript=event.transcript,
    )
    ordinal_out_of_range = False
    if (
        match_status == "ambiguous"
        and ordinal_index is not None
        and matched_accounts
    ):
        if 0 <= ordinal_index < len(matched_accounts):
            account_ref = str(matched_accounts[ordinal_index]["account_ref"])
            match_status = "matched"
        else:
            ordinal_out_of_range = True
    if match_status == "matched" and account_ref is not None:
        submit_args = {**arguments, "account_ref": account_ref}
        return await submit_control_for_operation(
            event,
            result,
            state,
            client,
            operation=Operation.GET_TRANSACTIONS,
            arguments=submit_args,
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )

    if not matched_accounts:
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.ACCOUNT_SUMMARY_EMPTY,
            ResponseType.PERSONAL_BANKING_QUERY,
            nlu_language=language,
        )

    state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
    state.current_step = "selecting_account"
    state.entities["personal_query_type"] = PersonalQueryType.TRANSACTIONS.value
    options_text = format_account_selection_options(matched_accounts, language=language)

    if match_status == "not_found" or ordinal_out_of_range:
        state.entities.pop("account_type", None)
        state.entities.pop("last4", None)
        if options_text:
            return build_localized_response(
                event,
                state,
                ResponseKey.ASK_ACCOUNT_SELECTION_UNMATCHED,
                ResponseType.ACCOUNT_SELECTION_REQUIRED,
                nlu_language=language,
                options=options_text,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.ASK_ACCOUNT_TYPE_OR_LAST_FOUR,
            ResponseType.ACCOUNT_SELECTION_REQUIRED,
            nlu_language=language,
        )

    if state.entities.get("account_type"):
        state.entities.pop("last4", None)
        return build_localized_response(
            event,
            state,
            ResponseKey.ASK_ACCOUNT_LAST_FOUR,
            ResponseType.ACCOUNT_SELECTION_REQUIRED,
            nlu_language=language,
        )

    if options_text:
        return build_localized_response(
            event,
            state,
            ResponseKey.ASK_ACCOUNT_SELECTION_WITH_OPTIONS,
            ResponseType.ACCOUNT_SELECTION_REQUIRED,
            nlu_language=language,
            options=options_text,
        )
    return build_localized_response(
        event,
        state,
        ResponseKey.ASK_ACCOUNT_TYPE_OR_LAST_FOUR,
        ResponseType.ACCOUNT_SELECTION_REQUIRED,
        nlu_language=language,
    )


async def _handle_personal_banking_query_turn(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    initial_entities: dict[str, Any] | None = None,
) -> AgentResponseEvent:
    """Handle personal banking queries including multi-turn account selection."""
    language = _preferred_language(
        result.language,
        event.detected_language,
        state.current_language,
    )
    if initial_entities is not None:
        state.pending_switch = None
        state.pending_action = None
        clear_pending_control_state(state)
        state.entities = {}
        state.card_suffix_turn_ids = []

    prior_step = state.current_step
    if prior_step == "selecting_account":
        extracted_suffix = (
            selected_account_suffix(event.transcript, state)
            if state.entities.get("personal_query_type") == PersonalQueryType.ACCOUNTS_SUMMARY.value
            else extract_account_suffix(event.transcript, allow_bare_four_digits=True)
        )
        has_credential_issue = contains_credential_keyword(event.transcript) or (
            contains_explicit_credential(event.transcript) and extracted_suffix is None
        )
        if has_credential_issue:
            state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
            state.current_step = "selecting_account"
            return build_localized_response(
                event,
                state,
                ResponseKey.SECURITY_WARNING,
                ResponseType.ACCOUNT_SELECTION_REQUIRED,
                nlu_language=language,
            )

        operation, arguments = build_personal_banking_request(
            result,
            state,
            initial_entities=initial_entities,
        )
        if extracted_suffix is not None:
            state.entities["last4"] = extracted_suffix
        if operation is Operation.GET_ACCOUNTS_SUMMARY:
            if extracted_suffix is not None:
                state.entities.pop("account_type", None)
            inferred_type = extract_account_type_hint(event.transcript, balance_selection=True)
            if inferred_type is not None:
                state.entities["account_type"] = inferred_type
                if extracted_suffix is None:
                    state.entities.pop("last4", None)
            state.entities["single_balance"] = True
            return await submit_control_for_operation(
                event, result, state, client, operation=operation, arguments=arguments,
                origin_intent=Intent.PERSONAL_BANKING_QUERY,
                response_type=ResponseType.PERSONAL_BANKING_QUERY,
                workflow_step="submitting_personal_banking_query",
            )
        if "account_type" not in state.entities:
            inferred_type = extract_account_type_hint(event.transcript)
            if inferred_type is not None:
                state.entities["account_type"] = inferred_type
        ordinal_index: int | None = None
        if extracted_suffix is None and "last4" not in state.entities and "account_type" not in state.entities:
            ordinal_index = extract_account_ordinal(event.transcript)
        return await _resolve_account_and_submit_transactions(
            event,
            result,
            state,
            client,
            arguments=arguments,
            language=language,
            ordinal_index=ordinal_index,
        )

    operation, arguments = build_personal_banking_request(
        result,
        state,
        initial_entities=initial_entities,
    )
    if operation is None:
        state.current_intent = Intent.PERSONAL_BANKING_QUERY.value
        state.current_step = "selecting_personal_query_type"
        return build_localized_response(
            event,
            state,
            ResponseKey.ASK_PERSONAL_BANKING_QUERY_TYPE,
            ResponseType.MISSING_INFORMATION,
            nlu_language=language,
        )
    inferred_type = extract_account_type_hint(event.transcript, balance_selection=operation is Operation.GET_ACCOUNTS_SUMMARY)
    if inferred_type is not None and (operation is Operation.GET_ACCOUNTS_SUMMARY or "account_type" not in state.entities):
        state.entities["account_type"] = inferred_type
    if "last4" not in state.entities:
        inferred_last4 = extract_account_suffix(event.transcript, allow_bare_four_digits=False)
        if inferred_last4 is not None:
            state.entities["last4"] = inferred_last4

    if operation is Operation.GET_ACCOUNTS_SUMMARY:
        text = event.transcript.casefold()
        corrected_suffix = extract_corrected_account_suffix(event.transcript)
        if corrected_suffix is not None:
            state.entities["last4"] = corrected_suffix
            state.entities.pop("account_type", None)
        other = bool(state.last_balance_last4 and re.search(r"\b(?:the\s+)?other\s+account\b", text))
        single = other or bool(state.entities.get("last4")) or bool(inferred_type and inferred_type not in {"SAVINGS", "CURRENT", "CHECKING"}) or bool(
            re.search(r"\b(?:my\s+balance|my\s+account\s+balance|balance\s+of\s+my\s+account)\b", text)
            and not re.search(r"\b(?:total|all|summary|combined|accounts)\b", text)
        )
        if single:
            state.entities["single_balance"] = True
        if other:
            state.entities["other_balance"] = True
            state.entities.pop("account_type", None)
            state.entities.pop("last4", None)

    response = await submit_control_for_operation(
        event,
        result,
        state,
        client,
        operation=operation,
        arguments=arguments,
        origin_intent=Intent.PERSONAL_BANKING_QUERY,
        response_type=ResponseType.PERSONAL_BANKING_QUERY,
        workflow_step="submitting_personal_banking_query",
    )
    if (
        operation is Operation.GET_TRANSACTIONS
        and state.current_step == "selecting_account"
        and (state.entities.get("account_type") or state.entities.get("last4"))
    ):
        return await _resolve_account_and_submit_transactions(
            event,
            result,
            state,
            client,
            arguments=arguments,
            language=language,
        )
    return response


async def _handle_card_operation_turn(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    origin_intent: Intent,
    initial_entities: dict[str, Any] | None = None,
) -> AgentResponseEvent:
    """Validate inputs, resolve Section C card_ref when needed, and submit card operations."""
    if initial_entities is not None:
        state.pending_switch = None
        state.pending_action = None
        clear_pending_control_state(state)
        state.entities = {}
        state.card_suffix_turn_ids = []

    missing_reply = collect_card_operation_inputs(
        event,
        result,
        state,
        origin_intent=origin_intent,
        initial_entities=initial_entities,
    )
    if missing_reply is not None:
        return missing_reply

    language = _preferred_language(result.language, event.detected_language, state.current_language)

    if origin_intent is Intent.BLOCK_CARD:
        card_reason = state.entities.get("card_reason")
        if card_reason in {"LOST", "STOLEN"}:
            arguments: dict[str, Any] = {
                "card_type": str(state.entities["card_type"]).lower(),
                "reason": str(card_reason).lower(),
            }
            if isinstance(state.entities.get("card_last4"), str):
                arguments["last4"] = state.entities["card_last4"]
            return await submit_control_for_operation(
                event,
                result,
                state,
                client,
                operation=Operation.REQUEST_CARD_BLOCK,
                arguments=arguments,
                origin_intent=Intent.BLOCK_CARD,
                response_type=ResponseType.OTHER_BANKING_ACTION,
                workflow_step="submitting_card_block",
            )
        target_operation = Operation.REQUEST_CARD_BLOCK
        base_arguments: dict[str, Any] = {}
        workflow_step = "submitting_card_block"
    else:
        target_operation = Operation.REQUEST_CARD_CONTROL
        base_arguments = {
            "channel": str(state.entities["card_channel"]),
            "enabled": bool(state.entities["channel_enabled"]),
        }
        workflow_step = "submitting_card_control"

    try:
        cards_resp = await client.submit_control(
            ControlRequest(
                call_session_id=state.call_session_id,
                turn_id=event.turn_id,
                operation=Operation.GET_CARDS,
                arguments={},
            )
        )
    except ControlClientError as exc:
        return _control_error_response(event, state, exc)

    if (
        cards_resp.status is ControlStatus.REQUIRES
        and cards_resp.requires is Requirement.AUTH_LEVEL
    ):
        return handle_requires_auth_level(
            event,
            state,
            operation=target_operation,
            arguments=base_arguments,
            origin_intent=origin_intent,
            control_response=cards_resp,
            language=language,
            workflow_step="awaiting_auth_for_card_action",
        )

    if cards_resp.status is not ControlStatus.SUCCESS:
        return apply_non_auth_control_response(
            event,
            state,
            cards_resp,
            operation=target_operation,
            arguments=base_arguments,
            origin_intent=origin_intent,
            success_response_type=ResponseType.OTHER_BANKING_ACTION,
            language=language,
        )

    card_ref, match_status = match_card_ref_from_cards(
        cards_resp.data,
        card_type=state.entities.get("card_type"),
        card_last4=state.entities.get("card_last4"),
    )
    if match_status != "matched" or card_ref is None:
        if match_status == "ambiguous":
            state.current_intent = origin_intent.value
            state.current_step = "selecting_card"
            return build_localized_response(
                event,
                state,
                ResponseKey.ASK_CARD_TYPE_OR_LAST_FOUR,
                ResponseType.CARD_SELECTION_REQUIRED,
                nlu_language=result.language,
            )
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            _card_not_found_response_key(cards_resp.data),
            ResponseType.WORKFLOW_UNAVAILABLE,
            nlu_language=result.language,
        )

    if (
        target_operation is Operation.REQUEST_CARD_CONTROL
        and is_card_ref_non_debit(cards_resp.data, card_ref)
    ):
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.CARD_CONTROL_DEBIT_ONLY,
            ResponseType.WORKFLOW_UNAVAILABLE,
            nlu_language=result.language,
        )

    submit_args = {**base_arguments, "card_ref": card_ref}
    return await submit_control_for_operation(
        event,
        result,
        state,
        client,
        operation=target_operation,
        arguments=submit_args,
        origin_intent=origin_intent,
        response_type=ResponseType.OTHER_BANKING_ACTION,
        workflow_step=workflow_step,
    )


async def execute_pending_action_confirmation(
    event: UserTranscriptEvent,
    state: ConversationState,
    client: ControlClient,
    *,
    signal: ConfirmationSignal,
    on_before_submit: Callable[[ConversationState], None] | None = None,
) -> AgentResponseEvent:
    """Execute Section C confirmation or cancellation for a staged PendingAction."""
    language = _preferred_language(None, event.detected_language, state.current_language)

    if state.action_confirmation_in_progress or state.action_confirmation_uncertain:
        return build_localized_response(
            event,
            state,
            ResponseKey.ACTION_UNKNOWN_OUTCOME,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    pending = state.pending_action
    if (
        pending is None
        or not pending.action_id.strip()
        or not pending.confirmation_token.strip()
        or pending.operation not in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}
    ):
        state.pending_action = None
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.ACTION_REFUSED,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if signal == ConfirmationSignal.UNCLEAR:
        return build_localized_response(
            event,
            state,
            ResponseKey.CONFIRMATION_CLARIFICATION,
            ResponseType.CONFIRMATION_CLARIFICATION,
        )

    origin_intent = (
        Intent.CARD_CONTROL
        if pending.operation is Operation.REQUEST_CARD_CONTROL
        else Intent.BLOCK_CARD
    )

    state.action_confirmation_in_progress = True
    if on_before_submit is not None:
        on_before_submit(state)

    if signal == ConfirmationSignal.YES:
        request = ControlRequest(
            call_session_id=state.call_session_id,
            turn_id=event.turn_id,
            operation=pending.operation,
            arguments=dict(pending.arguments),
            action_id=pending.action_id,
            confirmation_token=pending.confirmation_token,
        )
        try:
            ctrl_resp = await client.submit_control(request)
        except ControlSessionNotFoundError:
            state.pending_action = None
            clear_pending_control_state(state)
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.SESSION_NOT_FOUND,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )
        except ControlIdentityConflictError:
            state.pending_action = None
            clear_pending_control_state(state)
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.IDENTITY_CONFLICT,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )
        except (ControlTimeoutError, ControlConnectionError, ControlInvalidResponseError):
            state.action_confirmation_in_progress = False
            state.action_confirmation_uncertain = True
            state.current_step = "confirmation_outcome_uncertain"
            return build_localized_response(
                event,
                state,
                ResponseKey.ACTION_UNKNOWN_OUTCOME,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )
        except ControlClientError:
            state.pending_action = None
            clear_pending_control_state(state)
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.CONTROL_UNAVAILABLE,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )

        state.action_confirmation_in_progress = False
        if (
            ctrl_resp.status is ControlStatus.REQUIRES
            and ctrl_resp.requires is Requirement.AUTH_LEVEL
        ):
            state.pending_action = None
            return handle_requires_auth_level(
                event,
                state,
                operation=pending.operation,
                arguments=dict(pending.arguments),
                origin_intent=origin_intent,
                control_response=ctrl_resp,
                language=language,
                workflow_step="awaiting_verification",
            )

        saved_entities = dict(state.entities)
        response = apply_non_auth_control_response(
            event,
            state,
            ctrl_resp,
            operation=pending.operation,
            arguments=dict(pending.arguments),
            origin_intent=origin_intent,
            success_response_type=ResponseType.OTHER_BANKING_ACTION,
            language=language,
            confirmation_expired=True,
            is_action_confirmation=True,
        )
        if state.pending_action is not None and not state.action_confirmation_uncertain:
            state.entities = saved_entities
        return response

    # signal == ConfirmationSignal.NO: cancel staged action via Section C cancel endpoint
    try:
        cancel_resp = await client.cancel_action(
            state.call_session_id,
            pending.action_id,
            turn_id=event.turn_id,
        )
    except ControlSessionNotFoundError:
        state.pending_action = None
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.SESSION_NOT_FOUND,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    except ControlClientError:
        state.action_confirmation_in_progress = False
        state.action_confirmation_uncertain = True
        state.current_step = "confirmation_outcome_uncertain"
        return build_localized_response(
            event,
            state,
            ResponseKey.ACTION_CANCELLATION_UNCERTAIN,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    state.action_confirmation_in_progress = False
    if cancel_resp.status is ControlStatus.SUCCESS:
        state.pending_action = None
        clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.ACTION_CANCELLED_CONFIRMED,
            ResponseType.CANCELLED,
        )

    if cancel_resp.status is ControlStatus.REFUSED:
        state.pending_action = None
        clear_pending_control_state(state)
        _complete_workflow(state)
        if cancel_resp.error_code in {"action_closed", "unknown_action"}:
            return build_localized_response(
                event,
                state,
                ResponseKey.ACTION_ALREADY_CLOSED,
                ResponseType.CANCELLED,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.ACTION_REFUSED,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    state.action_confirmation_uncertain = True
    state.current_step = "confirmation_outcome_uncertain"
    return build_localized_response(
        event,
        state,
        ResponseKey.ACTION_CANCELLATION_UNCERTAIN,
        ResponseType.WORKFLOW_UNAVAILABLE,
    )


def _finalize_frustration_state(
    event: UserTranscriptEvent,
    state: ConversationState,
    response: AgentResponseEvent,
    *,
    turn_frustrated: bool,
) -> AgentResponseEvent:
    """Update multi-turn frustration counter and append an optional offer after repeated frustration."""
    if response.response_type == ResponseType.HUMAN_TRANSFER:
        state.frustration_turns = 0
        state.frustration_offer_made = False
        return response

    if turn_frustrated:
        state.frustration_turns += 1
        if (
            response.response_type == ResponseType.KB_QUERY
            and state.kb_failures == 0
            and state.backend_failures == 0
            and not state.pending_escalation
            and not state.frustration_offer_made
            and state.frustration_turns >= settings.escalation_frustration_threshold
            and can_offer_proactive_escalation(state)
            and not response.spoken_response.rstrip().endswith(("?", "？"))
        ):
            reason = detect_handoff_reason_from_text(event.transcript) or "complaint"
            offer_escalation(state, reason=reason)
            state.frustration_turns = 0
            state.frustration_offer_made = True
            suffix = response_service.get_response(
                ResponseKey.FRUSTRATION_SUPPORT_OFFER_SUFFIX,
                response.response_language,
            ).text
            return response.model_copy(
                update={"spoken_response": f"{response.spoken_response} {suffix}"}
            )
        return response

    if (
        response.response_type
        in {
            ResponseType.KB_QUERY,
            ResponseType.PERSONAL_BANKING_QUERY,
            ResponseType.CONFIRMATION_RECEIVED,
            ResponseType.CANCELLED,
            ResponseType.GREETING,
        }
        and state.kb_failures == 0
        and state.backend_failures == 0
    ):
        state.frustration_turns = 0
        state.frustration_offer_made = False
    return response


async def process_turn(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    control_client: ControlClient | None = None,
    on_before_action_submit: Callable[[ConversationState], None] | None = None,
    on_kb_processing_started: Callable[[str], Awaitable[None]] | None = None,
) -> AgentResponseEvent:
    """Classify a turn, handle deterministic escalation, check Section C auth, and route."""
    started = time.perf_counter()
    outcome = "error"
    try:
        with correlation_context(
            call_session_id=event.call_session_id,
            turn_id=event.turn_id,
        ):
            cooldown_before = state.escalation_declined_cooldown
            response = await _process_turn_inner(
                event,
                state,
                control_client=control_client,
                on_before_action_submit=on_before_action_submit,
                on_kb_processing_started=on_kb_processing_started,
            )
            if cooldown_before > 0 and state.escalation_declined_cooldown == cooldown_before:
                tick_escalation_cooldown(state)
            if response.response_type != ResponseType.HUMAN_TRANSFER:
                state.handoff_flow_active = False
            outcome = "success"
            return response
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except TimeoutError:
        outcome = "timeout"
        raise
    finally:
        log_stage_timing(
            stage="process_turn",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            outcome=outcome,
            call_session_id=event.call_session_id,
            turn_id=event.turn_id,
        )


async def _process_turn_inner(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    control_client: ControlClient | None = None,
    on_before_action_submit: Callable[[ConversationState], None] | None = None,
    on_kb_processing_started: Callable[[str], Awaitable[None]] | None = None,
) -> AgentResponseEvent:
    """Core turn pipeline with deterministic escalation preceding confirmations and NLU."""
    active_control_client = (
        control_client
        if control_client is not None
        else control_client_module.control_client
    )

    confirmation_pending = (
        not state.action_confirmation_uncertain
        and (
            state.pending_switch is not None
            or state.pending_action is not None
            or state.current_step == "awaiting_confirmation"
        )
    )

    # 1. Explicit human-support requests take top priority across all states
    # (including pending confirmations, verification, and NLU outages).
    # In normal conversation, avoid pre-NLU hijack on very low-confidence STT.
    pre_nlu_stt_ok = confirmation_pending or event.stt_confidence >= MIN_STT_CONFIDENCE
    if event.transcript.strip() and pre_nlu_stt_ok and detect_explicit_human_request(event.transcript):
        clear_pending_escalation(state)
        if active_control_client.is_configured:
            return await handle_human_handoff(
                event,
                None,
                state,
                active_control_client,
                explicit_reason=detect_handoff_reason_from_text(event.transcript),
            )
        state.handoff_status = "unavailable"
        return build_localized_response(
            event,
            state,
            ResponseKey.HUMAN_TRANSFER,
            ResponseType.HUMAN_TRANSFER,
        )

    action_confirmation_active = (
        state.pending_action is not None and not state.action_confirmation_uncertain
    )

    # Enforce STT confidence gate BEFORE any affirmative confirmation handler
    # (escalation consent, product typo confirmation, switch/action confirmations).
    if not event.transcript.strip() or event.stt_confidence < MIN_STT_CONFIDENCE:
        if state.pending_switch is not None:
            return _clarify_low_stt(
                event,
                state,
                response_key=ResponseKey.WORKFLOW_SWITCH_CLARIFICATION,
                response_type=ResponseType.CONFIRMATION_CLARIFICATION,
            )
        if (
            confirmation_pending
            or state.pending_clarification_product is not None
            or state.pending_escalation
        ):
            return _clarify_low_stt(
                event,
                state,
                response_key=ResponseKey.CONFIRMATION_CLARIFICATION,
                response_type=ResponseType.CONFIRMATION_CLARIFICATION,
            )
        return build_understanding_failure_response(
            event,
            state,
            initial_key=ResponseKey.CLARIFICATION,
        )

    # 2. Explicit escalation consent (never steals YES/NO from an active banking action confirmation).
    if state.pending_escalation and not action_confirmation_active:
        escalation_signal = classify_confirmation_utterance(event.transcript)
        if escalation_signal == ConfirmationSignal.YES:
            offered_reason = state.escalation_reason
            clear_pending_escalation(state)
            if active_control_client.is_configured:
                return await handle_human_handoff(
                    event,
                    None,
                    state,
                    active_control_client,
                    explicit_reason=offered_reason,
                )
            state.handoff_status = "unavailable"
            return build_localized_response(
                event,
                state,
                ResponseKey.HUMAN_TRANSFER,
                ResponseType.HUMAN_TRANSFER,
            )
        if escalation_signal == ConfirmationSignal.NO:
            clear_pending_escalation(state, declined=True)
            declined_resp = build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_DECLINED_RESUME,
                ResponseType.CLARIFICATION,
            )
            resumed_note = restore_saved_workflow(state, language=declined_resp.response_language)
            if resumed_note:
                return declined_resp.model_copy(
                    update={"spoken_response": f"{declined_resp.spoken_response} {resumed_note}"}
                )
            return declined_resp
        # Caller moved on to another topic or question; never trap them in a yes/no loop.
        clear_pending_escalation(state, declined=False)

    # 2b. Product ASR clarification confirmation (never steals YES/NO from banking action confirmations).
    if state.pending_clarification_product is not None and not action_confirmation_active:
        clarify_signal = classify_confirmation_utterance(event.transcript)
        suggested_product = state.pending_clarification_product
        orig_query = state.pending_clarification_query
        if clarify_signal == ConfirmationSignal.YES and orig_query:
            state.pending_clarification_product = None
            state.pending_clarification_query = None
            topic, _ = extract_product_from_text(suggested_product)
            update_topic_context(state, topic=topic, product=suggested_product)
            corrected_query = f"{orig_query} (regarding {suggested_product})"
            if active_control_client.is_configured:
                nlu_res: NLUResult | None = None
                nlu_failed_on_clarification = False
                try:
                    nlu_res = await nlu_service.analyze(
                        transcript=corrected_query,
                        detected_language=event.detected_language,
                        state=state,
                    )
                except Exception as exc:
                    nlu_failed_on_clarification = True
                    state.nlu_failures += 1
                    logger.warning(
                        "NLU analysis failed during product clarification confirmation (error_class=%s, call_session_id=%s, turn_id=%s).",
                        type(exc).__name__,
                        state.call_session_id,
                        event.turn_id,
                    )
                    nlu_res = None
                if nlu_res is not None and nlu_res.intent == Intent.KB_QUERY:
                    state.nlu_failures = 0
                    kb_resp = await _handle_kb_or_rate_turn(
                        event,
                        nlu_res,
                        state,
                        active_control_client,
                        continuing=False,
                        query_override=corrected_query,
                        skip_clarification=True,
                        on_kb_processing_started=on_kb_processing_started,
                    )
                else:
                    saved_nlu_failures = state.nlu_failures
                    kb_resp = await _execute_kb_search(
                        event,
                        None,
                        state,
                        active_control_client,
                        query_override=corrected_query,
                        skip_clarification=True,
                        on_kb_processing_started=on_kb_processing_started,
                    )
                    # Do not let a successful KB fallback erase the NLU failure telemetry.
                    if nlu_failed_on_clarification:
                        state.nlu_failures = max(state.nlu_failures, saved_nlu_failures)
                resumed_note = restore_saved_workflow(state, language=kb_resp.response_language)
                if resumed_note:
                    return kb_resp.model_copy(
                        update={"spoken_response": f"{kb_resp.spoken_response} {resumed_note}"}
                    )
                return kb_resp
            return build_localized_response(
                event,
                state,
                ResponseKey.KB_UNAVAILABLE,
                ResponseType.KB_QUERY,
            )
        if clarify_signal == ConfirmationSignal.NO:
            state.pending_clarification_product = None
            state.pending_clarification_query = None
            return build_localized_response(
                event,
                state,
                ResponseKey.CLARIFICATION_WHICH_PRODUCT,
                ResponseType.CLARIFICATION,
            )
        # Caller corrected or switched directly -> clear pending clarification and continue.
        state.pending_clarification_product = None
        state.pending_clarification_query = None

    if confirmation_pending and event.stt_confidence < MIN_CONFIRMATION_STT_CONFIDENCE:
        response_key = (
            ResponseKey.WORKFLOW_SWITCH_CLARIFICATION
            if state.pending_switch is not None
            else ResponseKey.CONFIRMATION_CLARIFICATION
        )
        return _clarify_low_stt(
            event,
            state,
            response_key=response_key,
            response_type=ResponseType.CONFIRMATION_CLARIFICATION,
        )

    if state.current_step == "awaiting_mobile_number":
        handled = await _handle_mobile_identification_step(
            event,
            state,
            active_control_client,
        )
        if handled is not None:
            return handled

    if state.current_step == "awaiting_verification" and (
        contains_credential_keyword(event.transcript)
        or is_ambiguous_four_digit_input(event.transcript)
    ):
        return build_localized_response(
            event,
            state,
            ResponseKey.SECURITY_WARNING,
            ResponseType.MISSING_INFORMATION,
        )

    if active_control_client.is_configured:
        if state.action_confirmation_uncertain and state.pending_action is not None:
            if classify_confirmation_utterance(event.transcript) == ConfirmationSignal.YES:
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.ACTION_UNKNOWN_OUTCOME,
                    ResponseType.WORKFLOW_UNAVAILABLE,
                )
        if state.current_step == "awaiting_confirmation" or (
            state.pending_action is not None and not state.action_confirmation_uncertain
        ):
            if contains_credential_keyword(event.transcript) or is_ambiguous_four_digit_input(
                event.transcript
            ):
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.SECURITY_WARNING,
                    ResponseType.MISSING_INFORMATION,
                )
            signal = classify_confirmation_utterance(
                event.transcript, operation=state.pending_action.operation if state.pending_action else None
            )
            return await execute_pending_action_confirmation(
                event,
                state,
                active_control_client,
                signal=signal,
                on_before_submit=on_before_action_submit,
            )

        if state.current_step == "selecting_account" and _CANCEL_ACCOUNT_SELECTION.search(event.transcript):
            clear_pending_control_state(state)
            _complete_workflow(state)
            return build_localized_response(event, state, ResponseKey.LOCAL_CANCELLATION_NOTICE, ResponseType.CANCELLED)

        if (state.current_step == "selecting_account"
                and state.entities.get("personal_query_type") == PersonalQueryType.ACCOUNTS_SUMMARY.value
                and state.account_option_suffixes
                and not _CANCEL_OR_STOP_HINT.search(event.transcript)
                and not contains_credential_keyword(event.transcript)
                and selected_account_suffix(event.transcript, state) in state.account_option_suffixes):
            selection = NLUResult(
                intent=Intent.PERSONAL_BANKING_QUERY,
                confidence=1.0,
                language=_preferred_language(None, event.detected_language, state.current_language),
                entities=NLUEntities(),
                sentiment=Sentiment.NEUTRAL,
                confirmation_signal=ConfirmationSignal.NOT_APPLICABLE,
            )
            return await _handle_personal_banking_query_turn(event, selection, state, active_control_client)

    result = await nlu_service.analyze(
        transcript=event.transcript,
        detected_language=event.detected_language,
        state=state,
    )
    text = event.transcript.casefold()
    detected = event.detected_language.lower().split("-")[0]
    if (detected == "hi" and result.language == "hi" and not re.search(r"[\u0900-\u097f]", text)
            and re.search(r"\b(?:mera|meri|mere|mujhe|batao|bataye|kitna|kitni)\b", text)
            and re.search(r"\b(?:account|balance|card|deposit|loan|fd|emi|transaction)\b", text)):
        result = result.model_copy(update={"language": "hinglish"})
    relationship_terms = (r"\b(?:savings|accounts?)\b", r"\b(?:deposits?|fds?)\b", r"\bloans?\b", r"\b(?:cards?|dues?)\b")
    relationship_requested = (
        bool(re.search(r"\b(?:my|mine|I have)\b", text, re.I))
        and (all(re.search(pattern, text) for pattern in relationship_terms)
             or bool(re.search(r"\b(?:financial summary|relationship summary|all (?:the )?products I have|all my (?:banking )?products)\b", text, re.I)))
    )
    if relationship_requested and not _CANCEL_OR_STOP_HINT.search(text):
        result = result.model_copy(update={"intent": Intent.PERSONAL_BANKING_QUERY, "confidence": 1.0,
            "entities": result.entities.model_copy(update={"personal_query_type": PersonalQueryType.RELATIONSHIP_SUMMARY})})
    elif state.last_balance_last4 and re.fullmatch(r"[\s,.]*(?:and\s+)?(?:the\s+)?other\s+account[\s?.!]*", text):
        result = result.model_copy(update={"intent": Intent.PERSONAL_BANKING_QUERY, "confidence": 1.0,
            "entities": result.entities.model_copy(update={"personal_query_type": PersonalQueryType.ACCOUNTS_SUMMARY})})
    elif re.search(r"\bmutual\s+funds?\b", text) and re.search(r"\b(?:guaranteed?|risk|returns?)\b", text):
        result = result.model_copy(update={"intent": Intent.KB_QUERY, "confidence": 1.0})
    state.nlu_failures = 0
    turn_frustrated = detect_frustration_signal(event.transcript) or bool(
        result.semantic is not None and result.semantic.frustration_detected
    )

    # Proactively offer human support on clear frustration/dissatisfaction ONLY when
    # the turn is not a valid actionable or informational banking request.
    # Valid questions (e.g., "I'm frustrated. Just tell me the annual fee for Vetta.")
    # must still be answered rather than suppressed by an escalation offer.
    if (
        result.intent in {Intent.UNKNOWN, Intent.OTHER_BANKING_ACTION}
        and can_offer_proactive_escalation(state)
    ):
        has_explicit_frustration = turn_frustrated
        has_sentiment_frustration = (
            result.sentiment == Sentiment.NEGATIVE
            and (
                state.understanding_failures >= 1
                or state.kb_failures >= 1
                or state.backend_failures >= 1
                or state.failed_turns >= 1
            )
        )
        if has_explicit_frustration or has_sentiment_frustration:
            reason = detect_handoff_reason_from_text(event.transcript) or "complaint"
            offer_escalation(state, reason=reason)
            state.frustration_turns = 0
            return build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_FRUSTRATION,
                ResponseType.CLARIFICATION,
                nlu_language=result.language,
            )

    if (
        state.current_step == "awaiting_mobile_number"
        and result.intent != Intent.CANCELLATION
        and is_natural_cancellation_utterance(event.transcript)
    ):
        result = result.model_copy(update={"intent": Intent.CANCELLATION})

    allow_specialist_info_route = (
        detect_handoff_reason_from_text(event.transcript) is None
        and not detect_explicit_human_request(event.transcript)
    )
    decision = route_intent(
        result,
        state,
        allow_specialist_info_route=allow_specialist_info_route,
        is_unblock_request=is_unblock_card_request(event.transcript),
    )

    # An explicit new non-KB topic switch or cancellation supersedes any suspended KB side-turn workflow.
    if (
        state.saved_workflow is not None
        and result.intent
        in {
            Intent.BLOCK_CARD,
            Intent.CARD_CONTROL,
            Intent.PERSONAL_BANKING_QUERY,
            Intent.OTHER_BANKING_ACTION,
            Intent.CANCELLATION,
        }
        and decision.target != RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
    ):
        state.saved_workflow = None

    auth_intent = _needs_session_auth_check(decision, result, state)
    if auth_intent is not None and active_control_client.is_configured:
        try:
            status = await active_control_client.get_session_status(
                state.call_session_id
            )
        except ControlClientError as exc:
            return _control_error_response(event, state, exc)

        apply_session_status(state, status)
        if (
            status.verification_locked
            and auth_intent in {Intent.PERSONAL_BANKING_QUERY, Intent.CARD_CONTROL}
        ):
            _complete_workflow(state)
            if can_offer_proactive_escalation(state, force=True):
                offer_escalation(
                    state,
                    reason="card_issue" if auth_intent is Intent.CARD_CONTROL else "account_issue",
                )
            return build_localized_response(
                event,
                state,
                ResponseKey.VERIFICATION_LOCKED,
                ResponseType.WORKFLOW_UNAVAILABLE,
                nlu_language=result.language,
            )
        if not status.identified:
            if (
                decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
                and state.pending_switch is not None
            ):
                merged_entities = dict(state.pending_switch.target_entities)
            elif decision.target == RouteTarget.CONTINUE_WORKFLOW:
                merged_entities = dict(state.entities)
            else:
                merged_entities = {}
            for key, value in result.entities.model_dump(
                mode="json",
                exclude_none=True,
            ).items():
                if value != "UNKNOWN":
                    merged_entities[key] = value
            state.pending_switch = None
            state.pending_auth_intent = auth_intent.value
            state.current_intent = auth_intent.value
            state.current_step = "awaiting_mobile_number"
            state.entities = merged_entities
            return build_localized_response(
                event,
                state,
                ResponseKey.ASK_MOBILE_NUMBER,
                ResponseType.IDENTIFICATION_REQUIRED,
                nlu_language=result.language,
            )

    if auth_intent == Intent.PERSONAL_BANKING_QUERY and active_control_client.is_configured:
        switch_entities: dict[str, object] | None = None
        if (
            decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
            and state.pending_switch is not None
        ):
            switch_entities = dict(state.pending_switch.target_entities)
        response = await _handle_personal_banking_query_turn(
            event,
            result,
            state,
            active_control_client,
            initial_entities=switch_entities,
        )
        return _finalize_frustration_state(
            event,
            state,
            response,
            turn_frustrated=turn_frustrated,
        )

    card_intent, card_switch_entities = _active_card_operation_intent(decision, result, state)
    if card_intent is not None and active_control_client.is_configured:
        response = await _handle_card_operation_turn(
            event,
            result,
            state,
            active_control_client,
            origin_intent=card_intent,
            initial_entities=card_switch_entities,
        )
        return _finalize_frustration_state(
            event,
            state,
            response,
            turn_frustrated=turn_frustrated,
        )

    step3c_response = await handle_step3c_turn(
        decision,
        event,
        result,
        state,
        active_control_client,
        on_kb_processing_started=on_kb_processing_started,
    )
    if step3c_response is not None:
        return _finalize_frustration_state(
            event,
            state,
            step3c_response,
            turn_frustrated=turn_frustrated,
        )

    return _finalize_frustration_state(
        event,
        state,
        handle_route(decision, event, result, state),
        turn_frustrated=turn_frustrated,
    )
