"""Deterministic conversation logic, independent of the API transport."""

import re
from datetime import UTC, datetime
from uuid import uuid4

from contracts import (
    AgentResponseEvent,
    Decision,
    EventType,
    ResponseType,
    UserTranscriptEvent,
)

from app import control_client as control_client_module
from app.control_client import (
    ControlClient,
    ControlClientError,
    ControlIdentityConflictError,
    ControlSessionNotFoundError,
)
from app.handlers.intent_handlers import (
    _complete_workflow,
    apply_session_status,
    build_localized_response,
    handle_route,
)
from app.handlers.step3c_handlers import handle_step3c_turn
from app.nlu import nlu_service
from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult
from app.response import ResponseKey, response_service
from app.router.intent_router import RouteDecision, RouteTarget, route_intent
from app.sanitization import (
    _ASCII_TRANSLATION,
    contains_credential_keyword,
    extract_mobile_number,
    is_ambiguous_four_digit_input,
)
from app.state.conversation_state import ConversationState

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
