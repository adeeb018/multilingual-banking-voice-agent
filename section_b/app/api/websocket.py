"""WebSocket transport for Section A call events."""

from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.handlers.conversation import create_initial_greeting, process_turn
from app.nlu.errors import NLUServiceError
from app.schemas import UserTranscriptEvent
from app.state import state_manager

router = APIRouter()


@router.websocket("/ws/call/{call_session_id}")
async def call_websocket(websocket: WebSocket, call_session_id: str) -> None:
    """Manage one call's state for the lifetime of its WebSocket connection."""
    owner_token = uuid4().hex
    owns_state = False
    try:
        await websocket.accept()
        state = state_manager.create_state(
            call_session_id,
            owner_token=owner_token,
        )
        if state is None:
            await websocket.send_json(
                {
                    "event": "error",
                    "detail": "An active connection already exists for this call_session_id.",
                }
            )
            await websocket.close(code=1008, reason="Duplicate active call session")
            return
        owns_state = True

        # New call: send greeting immediately
        greeting = create_initial_greeting(call_session_id)

        await websocket.send_json(greeting.model_dump(mode="json"))

        while True:
            payload = await websocket.receive_json()
            try:
                event = UserTranscriptEvent.model_validate(payload)
            except ValidationError as exc:
                await websocket.send_json(
                    {
                        "event": "error",
                        "detail": "Invalid user transcript event.",
                        "errors": exc.errors(include_url=False),
                    }
                )
                continue

            if event.call_session_id != call_session_id:
                await websocket.send_json(
                    {
                        "event": "error",
                        "detail": "call_session_id does not match the WebSocket path.",
                    }
                )
                continue

            state = state_manager.get_state(
                call_session_id,
                owner_token=owner_token,
            )
            if state is None:
                await websocket.send_json(
                    {
                        "event": "error",
                        "detail": "Conversation state is unavailable for this call.",
                    }
                )
                continue

            try:
                response = await process_turn(event, state)
            except NLUServiceError as exc:
                await websocket.send_json(
                    {
                        "event": "error",
                        "code": exc.code,
                        "detail": str(exc),
                    }
                )
                continue

            if not state_manager.record_exchange(
                state,
                turn_id=event.turn_id,
                customer_transcript=event.transcript,
                agent_response=response.spoken_response,
                language=state.current_language,
                owner_token=owner_token,
            ):
                await websocket.send_json(
                    {
                        "event": "error",
                        "detail": "Conversation state could not be updated for this call.",
                    }
                )
                continue

            await websocket.send_json(response.model_dump(mode="json"))
    except WebSocketDisconnect:
        pass
    finally:
        if owns_state:
            state_manager.delete_state(
                call_session_id,
                owner_token=owner_token,
            )
