"""Deterministic conversation logic, independent of the API transport."""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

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
from app.handlers.intent_handlers import (
    VERIFICATION_REQUIRED_RESPONSE_TYPE,
    _complete_workflow,
    apply_session_status,
    build_localized_event_response,
    build_localized_response,
    build_personal_banking_request,
    build_text_response,
    handle_route,
    submit_control_for_operation,
)
from app.handlers.step3c_handlers import handle_step3c_turn
from app.nlu import nlu_service
from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult
from app.response import ResponseKey, banking_formatter, response_service
from app.router.intent_router import RouteDecision, RouteTarget, route_intent
from app.sanitization import (
    _ASCII_TRANSLATION,
    contains_credential_keyword,
    extract_mobile_number,
    is_ambiguous_four_digit_input,
)
from app.state.conversation_state import (
    ConversationState,
    PendingAction,
    PendingControlRequest,
)


class InvalidVerificationResultError(ValueError):
    """Raised when an inbound VerificationResultEvent is unexpected or contradictory."""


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
            ResponseType.MISSING_INFORMATION,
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
        _clear_pending_control_state(state)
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

    request = ControlRequest(
        call_session_id=state.call_session_id,
        turn_id=pending.origin_turn_id or event.turn_id,
        operation=pending.operation,
        arguments=dict(pending.arguments),
    )

    try:
        ctrl_resp: ControlResponse = await active_control_client.submit_control(request)
    except ControlSessionNotFoundError:
        _clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.SESSION_NOT_FOUND,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )
    except ControlIdentityConflictError:
        _clear_pending_control_state(state)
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
        _clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.CONTROL_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    state.control_retry_in_progress = False

    if ctrl_resp.status is ControlStatus.REQUIRES:
        if ctrl_resp.requires is Requirement.AUTH_LEVEL:
            # Unexpected repeated auth requirement after verified event: never loop.
            _clear_pending_control_state(state)
            _complete_workflow(state)
            return build_localized_event_response(
                event,
                state,
                ResponseKey.VERIFICATION_AUTH_NOT_CONFIRMED,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )

        if ctrl_resp.requires is Requirement.CONFIRMATION:
            localized = banking_formatter.format_control_response(
                pending.operation,
                ctrl_resp,
                state.current_language,
            )
            data = ctrl_resp.data if isinstance(ctrl_resp.data, dict) else {}
            raw_read_back = (
                dict(data["read_back"])
                if isinstance(data.get("read_back"), dict)
                else {}
            )
            raw_transfer_to = data.get("transfer_to")

            staged_action: PendingAction | None = None
            if ctrl_resp.action_id and ctrl_resp.confirmation_token:
                try:
                    staged_action = PendingAction(
                        action_id=ctrl_resp.action_id,
                        confirmation_token=ctrl_resp.confirmation_token,
                        operation=pending.operation,
                        arguments=dict(pending.arguments),
                        read_back=raw_read_back,
                        transfer_to=raw_transfer_to,
                    )
                except ValidationError:
                    staged_action = None

            _clear_pending_control_state(state)
            if staged_action is not None:
                state.pending_action = staged_action
                state.current_intent = pending.origin_intent.value
                state.current_step = "awaiting_confirmation"
                state.entities = dict(pending.entities)
                return build_text_response(
                    event,
                    state,
                    text=localized.text,
                    language=localized.language,
                    response_type=ResponseType.MISSING_INFORMATION,
                )
            _complete_workflow(state)
            return build_localized_event_response(
                event,
                state,
                ResponseKey.ACTION_REFUSED,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )

        _clear_pending_control_state(state)
        _complete_workflow(state)
        return build_localized_event_response(
            event,
            state,
            ResponseKey.ACTION_REFUSED,
            ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if ctrl_resp.status is ControlStatus.REFUSED:
        _clear_pending_control_state(state)
        _complete_workflow(state)
        if ctrl_resp.error_code == "verification_locked":
            state.verification_locked = True
            return build_localized_event_response(
                event,
                state,
                ResponseKey.VERIFICATION_LOCKED,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )
        localized = banking_formatter.format_control_response(
            pending.operation,
            ctrl_resp,
            state.current_language,
        )
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if ctrl_resp.status is ControlStatus.UNKNOWN:
        state.verification_ready_for_retry = False
        state.control_retry_uncertain = True
        state.current_step = "control_retry_uncertain"
        localized = banking_formatter.format_control_response(
            pending.operation,
            ctrl_resp,
            state.current_language,
        )
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if ctrl_resp.status is ControlStatus.FAILED:
        _clear_pending_control_state(state)
        _complete_workflow(state)
        localized = banking_formatter.format_control_response(
            pending.operation,
            ctrl_resp,
            state.current_language,
        )
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    if (
        pending.operation in {Operation.REQUEST_CARD_BLOCK, Operation.REQUEST_CARD_CONTROL}
        and not ctrl_resp.reference_id
    ):
        state.verification_ready_for_retry = False
        state.control_retry_uncertain = True
        state.current_step = "control_retry_uncertain"
        localized = banking_formatter.format_control_response(
            pending.operation,
            ctrl_resp,
            state.current_language,
        )
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.WORKFLOW_UNAVAILABLE,
        )

    localized = banking_formatter.format_control_response(
        pending.operation,
        ctrl_resp,
        state.current_language,
    )
    response_type = _success_response_type_for_intent(pending.origin_intent)
    _clear_pending_control_state(state)
    _complete_workflow(state)
    return build_text_response(
        event,
        state,
        text=localized.text,
        language=localized.language,
        response_type=response_type,
    )

MIN_STT_CONFIDENCE = 0.70
MIN_CONFIRMATION_STT_CONFIDENCE = 0.85
_INVALID_MOBILE_DIGIT_RUN = re.compile(r"[0-9]{3,}")
_CANCEL_OR_STOP_HINT = re.compile(
    r"(?<!\w)(?:cancel|stop|never\s*mind|abort|quit|nahi|mat|band|ruko"
    r"|रद्द|बंद|रोक|വേണ്ട|റദ്ദാക്ക)(?!\w)",
    flags=re.IGNORECASE,
)
_AUTH_REQUIRED_TARGETS = frozenset(
    {RouteTarget.PERSONAL_BANKING_QUERY, RouteTarget.BLOCK_CARD}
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
    if _CANCEL_OR_STOP_HINT.search(event.transcript):
        return None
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
                ResponseType.MISSING_INFORMATION,
            )

        if not status.identified:
            apply_session_status(state, status)
            state.current_step = "awaiting_mobile_number"
            return build_localized_response(
                event,
                state,
                ResponseKey.MOBILE_NOT_RECOGNIZED,
                ResponseType.MISSING_INFORMATION,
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
                ResponseType.MISSING_INFORMATION,
            )

        origin_intent = state.pending_auth_intent
        _complete_workflow(state)
        if (
            verified_status.verification_locked
            and origin_intent == Intent.PERSONAL_BANKING_QUERY.value
        ):
            return build_localized_response(
                event,
                state,
                ResponseKey.VERIFICATION_LOCKED,
                ResponseType.WORKFLOW_UNAVAILABLE,
            )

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
            ResponseType.MISSING_INFORMATION,
        )

    ascii_transcript = event.transcript.translate(_ASCII_TRANSLATION)
    if _INVALID_MOBILE_DIGIT_RUN.search(ascii_transcript):
        return build_localized_response(
            event,
            state,
            ResponseKey.INVALID_MOBILE_NUMBER,
            ResponseType.MISSING_INFORMATION,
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
        decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
        and state.pending_switch is not None
        and result.intent != Intent.CANCELLATION
        and result.confirmation_signal == ConfirmationSignal.YES
        and state.pending_switch.target_intent
        in {Intent.PERSONAL_BANKING_QUERY, Intent.BLOCK_CARD}
    ):
        return state.pending_switch.target_intent
    return None


async def process_turn(
    event: UserTranscriptEvent,
    state: ConversationState,
    *,
    control_client: ControlClient | None = None,
) -> AgentResponseEvent:
    """Classify a turn, check Section C session/identification when needed, and route."""
    confirmation_pending = (
        state.pending_switch is not None
        or state.pending_action is not None
        or state.current_step == "awaiting_confirmation"
    )
    if not event.transcript.strip() or event.stt_confidence < MIN_STT_CONFIDENCE:
        if state.pending_switch is not None:
            return _clarify_low_stt(
                event,
                state,
                response_key=ResponseKey.WORKFLOW_SWITCH_CLARIFICATION,
                response_type=ResponseType.CONFIRMATION_CLARIFICATION,
            )
        if confirmation_pending:
            return _clarify_low_stt(
                event,
                state,
                response_key=ResponseKey.CONFIRMATION_CLARIFICATION,
                response_type=ResponseType.CONFIRMATION_CLARIFICATION,
            )
        return _clarify_low_stt(
            event,
            state,
            response_key=ResponseKey.CLARIFICATION,
            response_type=ResponseType.CLARIFICATION,
        )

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

    active_control_client = (
        control_client
        if control_client is not None
        else control_client_module.control_client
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

    result = await nlu_service.analyze(
        transcript=event.transcript,
        detected_language=event.detected_language,
        state=state,
    )
    decision = route_intent(result, state)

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
            and auth_intent == Intent.PERSONAL_BANKING_QUERY
        ):
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.VERIFICATION_LOCKED,
                ResponseType.WORKFLOW_UNAVAILABLE,
                nlu_language=result.language,
            )
        if not status.identified:
            state.pending_switch = None
            state.pending_auth_intent = auth_intent.value
            state.current_intent = auth_intent.value
            state.current_step = "awaiting_mobile_number"
            state.entities = {
                key: value
                for key, value in result.entities.model_dump(
                    mode="json",
                    exclude_none=True,
                ).items()
                if value != "UNKNOWN"
            }
            return build_localized_response(
                event,
                state,
                ResponseKey.ASK_MOBILE_NUMBER,
                ResponseType.MISSING_INFORMATION,
                nlu_language=result.language,
            )

    if auth_intent == Intent.PERSONAL_BANKING_QUERY and active_control_client.is_configured:
        switch_entities: dict[str, object] | None = None
        if (
            decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
            and state.pending_switch is not None
        ):
            switch_entities = dict(state.pending_switch.target_entities)
            state.pending_switch = None
            state.pending_action = None
            state.card_suffix_turn_ids = []
        operation, arguments = build_personal_banking_request(
            result,
            state,
            initial_entities=switch_entities,
        )
        return await submit_control_for_operation(
            event,
            result,
            state,
            active_control_client,
            operation=operation,
            arguments=arguments,
            origin_intent=Intent.PERSONAL_BANKING_QUERY,
            response_type=ResponseType.PERSONAL_BANKING_QUERY,
            workflow_step="submitting_personal_banking_query",
        )

    step3c_response = await handle_step3c_turn(
        decision,
        event,
        result,
        state,
        active_control_client,
    )
    if step3c_response is not None:
        return step3c_response

    return handle_route(decision, event, result, state)
