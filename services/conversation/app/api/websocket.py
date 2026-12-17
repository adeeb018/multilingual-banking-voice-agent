"""WebSocket transport for Section A call events."""

import json
import logging
from contextlib import nullcontext
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from contracts import ErrorCode, ErrorEvent, EventType, UserTranscriptEvent

from app import control_client as control_client_module
from app.control_client import ControlClientError
from app.handlers.conversation import create_initial_greeting, process_turn
from app.handlers.intent_handlers import apply_session_status
from app.nlu.errors import NLUConfigurationError, NLUServiceError
from app.sanitization import redact_mobile_numbers
from app.state import state_manager

router = APIRouter()
logger = logging.getLogger(__name__)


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
            try:
                event = UserTranscriptEvent.model_validate(payload)
            except ValidationError:
                await _send_error(
                    websocket,
                    call_session_id=call_session_id,
                    code=ErrorCode.INVALID_MESSAGE,
                    detail="The message is not a valid user transcript event.",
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
            async with lock if lock is not None else nullcontext():
                cached_response = state_manager.get_cached_response(
                    call_session_id,
                    event.message_id,
                    owner_token=owner_token,
                )
                if cached_response is not None:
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

                try:
                    response = await process_turn(event, working_state)
                except NLUServiceError as exc:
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

                try:
                    await websocket.send_json(response.model_dump(mode="json"))
                except Exception:
                    state_manager.update_state(pre_turn_state, owner_token=owner_token)
                    raise

                state_manager.cache_response(
                    call_session_id,
                    event.message_id,
                    response,
                    owner_token=owner_token,
                )
    except WebSocketDisconnect:
        pass
    finally:
        if owns_state:
            state_manager.delete_state(
                call_session_id,
                owner_token=owner_token,
            )
