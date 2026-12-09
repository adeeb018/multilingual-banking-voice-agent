"""WebSocket transport for Section A call events."""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.handlers.conversation import create_initial_greeting, process_turn
from app.schemas import UserTranscriptEvent
from app.state import state_manager

router = APIRouter()


@router.websocket("/ws/call/{call_session_id}")
async def call_websocket(websocket: WebSocket, call_session_id: str) -> None:
    """Manage one call's state for the lifetime of its WebSocket connection."""
    try:
        await websocket.accept()
        state_manager.create_state(call_session_id)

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

            state = state_manager.get_state(call_session_id)
            if state is None:
                await websocket.send_json(
                    {
                        "event": "error",
                        "detail": "Conversation state is unavailable for this call.",
                    }
                )
                continue

            response = process_turn(event, state)
            if not state_manager.record_exchange(
                state,
                turn_id=event.turn_id,
                customer_transcript=event.transcript,
                agent_response=response.spoken_response,
                language=state.current_language,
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
        state_manager.delete_state(call_session_id)
