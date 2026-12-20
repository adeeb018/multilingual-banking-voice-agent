"""WebSocket transport for Section A call events."""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager, nullcontext
from typing import Any
from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from contracts import (
    AgentResponseEvent,
    ErrorCode,
    ErrorEvent,
    EventType,
    KbProcessingStartedEvent,
    ResponseType,
    UserTranscriptEvent,
    VerificationResultEvent,
)

from app import control_client as control_client_module
from app.control_client import ControlClientError
from app.handlers.conversation import (
    InvalidVerificationResultError,
    create_initial_greeting,
    handle_verification_result,
    process_turn,
    retry_pending_control_request,
)
from app.handlers.escalation import (
    can_offer_proactive_escalation,
    offer_escalation,
)
from app.handlers.intent_handlers import apply_session_status, build_localized_response
from app.nlu import nlu_service
from app.nlu.errors import NLUConfigurationError, NLUServiceError
from app.response import ResponseKey
from app.sanitization import redact_mobile_numbers
from app.settings import settings
from app.state import state_manager
from app.state.conversation_state import ConversationState
from app.timing import log_stage_timing


class _WebSocketTurnTimer:
    def __init__(self, *, operation: str, call_session_id: str, turn_id: str) -> None:
        self.operation = operation
        self.call_session_id = call_session_id
        self.turn_id = turn_id
        self.started = time.perf_counter()
        self.outcome = "error"


@asynccontextmanager
async def _locked_timed_turn(lock: asyncio.Lock | None, timer: _WebSocketTurnTimer) -> Any:
    async with lock if lock is not None else nullcontext():
        timer.started = time.perf_counter()
        try:
            yield timer
        except asyncio.CancelledError:
            timer.outcome = "cancelled"
            raise
        except WebSocketDisconnect:
            timer.outcome = "disconnected"
            raise
        finally:
            if timer.outcome != "cached":
                log_stage_timing(
                    stage="websocket_turn",
                    operation=timer.operation,
                    call_session_id=timer.call_session_id,
                    turn_id=timer.turn_id,
                    duration_ms=(time.perf_counter() - timer.started) * 1000.0,
                    outcome=timer.outcome,
                )

router = APIRouter()
logger = logging.getLogger(__name__)


def _extract_safe_http_status(error: BaseException | None) -> int | None:
    """Extract an HTTP status code from an NLU error or its cause without logging payloads."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for candidate in (
            getattr(current, "http_status", None),
            getattr(current, "status_code", None),
            getattr(getattr(current, "response", None), "status_code", None),
            getattr(current, "code", None),
        ):
            if (
                isinstance(candidate, int)
                and not isinstance(candidate, bool)
                and 100 <= candidate <= 599
            ):
                return candidate
        current = current.__cause__
    return None


def _resolve_nlu_error_log_fields(exc: NLUServiceError) -> tuple[str, str, int | None]:
    """Return safe, non-secret NLU diagnostic metadata for server logging."""
    error_class = type(exc).__name__
    raw_provider = getattr(exc, "provider", None)
    if isinstance(raw_provider, str) and raw_provider.strip():
        provider_name = raw_provider.strip().lower()
    else:
        client_name = type(getattr(nlu_service, "_provider_client", None)).__name__.lower()
        if "openrouter" in client_name:
            provider_name = "openrouter"
        elif "gemini" in client_name:
            provider_name = "gemini"
        else:
            provider_name = settings.nlu_provider
    return error_class, provider_name, _extract_safe_http_status(exc)


async def _send_error(
    websocket: WebSocket,
    *,
    call_session_id: str,
    code: ErrorCode,
    detail: str,
    turn_id: str | None = None,
    retryable: bool = False,
) -> None:
    """Send one normalized public error event without internal diagnostics."""
    error = ErrorEvent(
        event=EventType.ERROR,
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call_session_id,
        turn_id=turn_id,
        occurred_at=datetime.now(UTC),
        code=code,
        detail=detail,
        retryable=retryable,
    )
    await websocket.send_json(error.model_dump(mode="json"))


async def _deliver_and_cache_response(
    websocket: WebSocket,
    *,
    call_session_id: str,
    message_id: UUID,
    event_type: str,
    response: AgentResponseEvent,
    rollback_state: ConversationState | None,
    owner_token: str,
) -> None:
    """Send AgentResponseEvent, optionally roll back if safe, then cache for dedup."""
    try:
        await websocket.send_json(response.model_dump(mode="json"))
    except Exception:
        if rollback_state is not None:
            state_manager.update_state(rollback_state, owner_token=owner_token)
        raise

    state_manager.cache_response(
        call_session_id,
        message_id,
        response,
        event_type=event_type,
        owner_token=owner_token,
    )


@router.websocket("/ws/call/{call_session_id}")
async def call_websocket(websocket: WebSocket, call_session_id: str) -> None:
    """Manage one call's state for the lifetime of its WebSocket connection."""
    owner_token = uuid4().hex
    owns_state = False
    try:
        await websocket.accept()
        # A failed create may have partially inserted state; the owner token
        # makes the finally cleanup safe even when creation returns None.
        owns_state = True
        try:
            state = state_manager.create_state(
                call_session_id,
                owner_token=owner_token,
            )
        except Exception:
            logger.exception("Failed to initialize conversation state.")
            await _send_error(
                websocket,
                call_session_id=call_session_id,
                code=ErrorCode.INTERNAL_ERROR,
                detail="The call session could not be initialized.",
            )
            await websocket.close(code=1011, reason="Call session initialization failed")
            return
        if state is None:
            await _send_error(
                websocket,
                call_session_id=call_session_id,
                code=ErrorCode.SESSION_CONFLICT,
                detail="An active connection already exists for this call session.",
            )
            await websocket.close(code=1008, reason="Duplicate active call session")
            return

        # New call: sync authoritative Section C session status if configured, then greet
        active_control_client = control_client_module.control_client
        if active_control_client.is_configured:
            try:
                session_status = await active_control_client.get_session_status(
                    call_session_id
                )
            except ControlClientError as exc:
                logger.warning(
                    "Initial Section C session status lookup failed (%s).",
                    exc.code,
                )
            else:
                apply_session_status(state, session_status)
                state_manager.update_state(state, owner_token=owner_token)

        try:
            greeting = create_initial_greeting(call_session_id)
        except Exception:
            logger.exception("Failed to create the initial conversation greeting.")
            await _send_error(
                websocket,
                call_session_id=call_session_id,
                code=ErrorCode.INTERNAL_ERROR,
                detail="The initial response could not be created.",
            )
            await websocket.close(code=1011, reason="Initial response failed")
            return

        await websocket.send_json(greeting.model_dump(mode="json"))
        state.greeting_sent = True
        state_manager.update_state(state, owner_token=owner_token)

        while True:
            try:
                payload = await websocket.receive_json()
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError, KeyError):
                await _send_error(
                    websocket,
                    call_session_id=call_session_id,
                    code=ErrorCode.INVALID_MESSAGE,
                    detail="The message must contain valid JSON.",
                )
                continue
            event_name = payload.get("event") if isinstance(payload, dict) else None
            try:
                if event_name == EventType.VERIFICATION_RESULT.value:
                    event: UserTranscriptEvent | VerificationResultEvent = (
                        VerificationResultEvent.model_validate(payload)
                    )
                else:
                    event = UserTranscriptEvent.model_validate(payload)
            except ValidationError:
                detail = (
                    "The message is not a valid verification result event."
                    if event_name == EventType.VERIFICATION_RESULT.value
                    else "The message is not a valid user transcript event."
                )
                await _send_error(
                    websocket,
                    call_session_id=call_session_id,
                    code=ErrorCode.INVALID_MESSAGE,
                    detail=detail,
                )
                continue

            if event.call_session_id != call_session_id:
                await _send_error(
                    websocket,
                    call_session_id=call_session_id,
                    turn_id=event.turn_id,
                    code=ErrorCode.INVALID_MESSAGE,
                    detail="call_session_id does not match the WebSocket path.",
                )
                continue

            lock = state_manager.get_lock(call_session_id, owner_token=owner_token)
            turn_timer = _WebSocketTurnTimer(
                operation=event.event.value,
                call_session_id=call_session_id,
                turn_id=event.turn_id,
            )
            async with _locked_timed_turn(lock, turn_timer):
                cached_response = state_manager.get_cached_response(
                    call_session_id,
                    event.message_id,
                    event_type=event.event.value,
                    owner_token=owner_token,
                )
                if cached_response is not None:
                    turn_timer.outcome = "cached"
                    await websocket.send_json(cached_response.model_dump(mode="json"))
                    continue

                try:
                    state = state_manager.get_state(
                        call_session_id,
                        owner_token=owner_token,
                    )
                except Exception:
                    logger.exception("Failed to retrieve conversation state.")
                    await _send_error(
                        websocket,
                        call_session_id=call_session_id,
                        turn_id=event.turn_id,
                        code=ErrorCode.INTERNAL_ERROR,
                        detail="Conversation state is unavailable for this call.",
                    )
                    continue
                if state is None:
                    await _send_error(
                        websocket,
                        call_session_id=call_session_id,
                        turn_id=event.turn_id,
                        code=ErrorCode.INTERNAL_ERROR,
                        detail="Conversation state is unavailable for this call.",
                    )
                    continue

                pre_turn_state = state.model_copy(deep=True)
                working_state = state.model_copy(deep=True)

                if isinstance(event, VerificationResultEvent):
                    control_retry_attempted = False
                    try:
                        response = handle_verification_result(event, working_state)
                        if (
                            working_state.current_step == "awaiting_control_retry"
                            and working_state.verification_ready_for_retry
                            and working_state.pending_control_request is not None
                            and not working_state.control_retry_in_progress
                            and not working_state.control_retry_uncertain
                        ):
                            def _persist_before_submit(in_progress_state: ConversationState) -> None:
                                nonlocal control_retry_attempted
                                if not state_manager.update_state(
                                    in_progress_state,
                                    owner_token=owner_token,
                                ):
                                    raise RuntimeError(
                                        "Failed to persist control retry guard state."
                                    )
                                control_retry_attempted = True

                            response = await retry_pending_control_request(
                                event,
                                working_state,
                                on_before_submit=_persist_before_submit,
                            )
                    except InvalidVerificationResultError as exc:
                        await _send_error(
                            websocket,
                            call_session_id=call_session_id,
                            turn_id=event.turn_id,
                            code=ErrorCode.INVALID_MESSAGE,
                            detail=str(exc),
                        )
                        continue
                    except Exception:
                        logger.exception(
                            "Unexpected failure while processing a verification result."
                        )
                        if control_retry_attempted:
                            working_state.control_retry_in_progress = False
                            working_state.verification_ready_for_retry = False
                            working_state.control_retry_uncertain = True
                            working_state.current_step = "control_retry_uncertain"
                            state_manager.update_state(
                                working_state,
                                owner_token=owner_token,
                            )
                        await _send_error(
                            websocket,
                            call_session_id=call_session_id,
                            turn_id=event.turn_id,
                            code=ErrorCode.INTERNAL_ERROR,
                            detail=(
                                "An internal error prevented this verification result from being processed."
                            ),
                        )
                        continue

                    try:
                        updated = state_manager.update_state(
                            working_state,
                            owner_token=owner_token,
                        )
                    except Exception:
                        logger.exception("Failed to persist verification state.")
                        updated = False
                    if not updated:
                        await _send_error(
                            websocket,
                            call_session_id=call_session_id,
                            turn_id=event.turn_id,
                            code=ErrorCode.INTERNAL_ERROR,
                            detail="Conversation state could not be updated for this call.",
                            retryable=True,
                        )
                        continue

                    await _deliver_and_cache_response(
                        websocket,
                        call_session_id=call_session_id,
                        message_id=event.message_id,
                        event_type=event.event.value,
                        response=response,
                        rollback_state=None if control_retry_attempted else pre_turn_state,
                        owner_token=owner_token,
                    )
                    continue

                action_api_attempted = False

                def _persist_before_action_submit(in_progress_state: ConversationState) -> None:
                    nonlocal action_api_attempted
                    if not state_manager.update_state(
                        in_progress_state,
                        owner_token=owner_token,
                    ):
                        raise RuntimeError("Failed to persist confirmation guard state.")
                    action_api_attempted = True

                async def _send_kb_processing_started(response_language: str) -> None:
                    try:
                        progress = KbProcessingStartedEvent(
                            event=EventType.KB_PROCESSING_STARTED,
                            schema_version=1,
                            message_id=uuid4(),
                            call_session_id=call_session_id,
                            turn_id=event.turn_id,
                            occurred_at=datetime.now(UTC),
                            response_language=response_language,
                        )
                        await websocket.send_json(progress.model_dump(mode="json"))
                    except WebSocketDisconnect:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "KB progress notification failed (error_class=%s, call_session_id=%s, turn_id=%s).",
                            type(exc).__name__,
                            call_session_id,
                            event.turn_id,
                        )

                try:
                    if active_control_client.is_configured and (
                        working_state.current_step == "awaiting_confirmation"
                        or (
                            working_state.pending_action is not None
                            and not working_state.action_confirmation_uncertain
                        )
                    ):
                        response = await process_turn(
                            event,
                            working_state,
                            on_before_action_submit=_persist_before_action_submit,
                            on_kb_processing_started=_send_kb_processing_started,
                        )
                    else:
                        response = await process_turn(
                            event,
                            working_state,
                            on_kb_processing_started=_send_kb_processing_started,
                        )
                except WebSocketDisconnect:
                    raise
                except NLUServiceError as exc:
                    error_class, provider_name, http_status = _resolve_nlu_error_log_fields(exc)
                    logger.warning(
                        "NLU processing failed (error_class=%s, provider=%s, http_status=%s, call_session_id=%s, turn_id=%s).",
                        error_class,
                        provider_name,
                        http_status if http_status is not None else "none",
                        call_session_id,
                        event.turn_id,
                    )
                    nlu_fail_state = pre_turn_state.model_copy(deep=True)
                    nlu_fail_state.nlu_failures += 1
                    nlu_fail_state.failed_turns += 1
                    if nlu_fail_state.nlu_failures >= settings.escalation_nlu_failure_threshold:
                        if can_offer_proactive_escalation(nlu_fail_state):
                            offer_escalation(nlu_fail_state, reason="not_understood")
                            fallback_key = ResponseKey.ESCALATION_OFFER_TECHNICAL
                        else:
                            fallback_key = ResponseKey.TECHNICAL_UNAVAILABLE
                        fallback_response = build_localized_response(
                            event,
                            nlu_fail_state,
                            fallback_key,
                            ResponseType.WORKFLOW_UNAVAILABLE,
                        )
                        if state_manager.update_state(nlu_fail_state, owner_token=owner_token):
                            await _deliver_and_cache_response(
                                websocket,
                                call_session_id=call_session_id,
                                message_id=event.message_id,
                                event_type=event.event.value,
                                response=fallback_response,
                                rollback_state=pre_turn_state,
                                owner_token=owner_token,
                            )
                            continue
                    state_manager.update_state(nlu_fail_state, owner_token=owner_token)
                    await _send_error(
                        websocket,
                        call_session_id=call_session_id,
                        turn_id=event.turn_id,
                        code=ErrorCode.SERVICE_UNAVAILABLE,
                        detail="Conversation processing is temporarily unavailable.",
                        retryable=not isinstance(exc, NLUConfigurationError),
                    )
                    continue
                except Exception:
                    logger.exception("Unexpected failure while processing a conversation turn.")
                    if action_api_attempted:
                        working_state.action_confirmation_in_progress = False
                        working_state.action_confirmation_uncertain = True
                        working_state.current_step = "confirmation_outcome_uncertain"
                        state_manager.update_state(
                            working_state,
                            owner_token=owner_token,
                        )
                    await _send_error(
                        websocket,
                        call_session_id=call_session_id,
                        turn_id=event.turn_id,
                        code=ErrorCode.INTERNAL_ERROR,
                        detail="An internal error prevented this turn from being processed.",
                    )
                    continue

                history_transcript = redact_mobile_numbers(event.transcript)
                try:
                    recorded = state_manager.record_exchange(
                        working_state,
                        turn_id=event.turn_id,
                        customer_transcript=history_transcript,
                        agent_response=response.spoken_response,
                        language=working_state.current_language,
                        owner_token=owner_token,
                    )
                except Exception:
                    logger.exception("Failed to persist a conversation exchange.")
                    recorded = False
                if not recorded:
                    await _send_error(
                        websocket,
                        call_session_id=call_session_id,
                        turn_id=event.turn_id,
                        code=ErrorCode.INTERNAL_ERROR,
                        detail="Conversation state could not be updated for this call.",
                        retryable=True,
                    )
                    continue

                await _deliver_and_cache_response(
                    websocket,
                    call_session_id=call_session_id,
                    message_id=event.message_id,
                    event_type=event.event.value,
                    response=response,
                    rollback_state=None if action_api_attempted else pre_turn_state,
                    owner_token=owner_token,
                )
                turn_timer.outcome = "success"
    except WebSocketDisconnect:
        pass
    finally:
        if owns_state:
            state_manager.delete_state(
                call_session_id,
                owner_token=owner_token,
            )
