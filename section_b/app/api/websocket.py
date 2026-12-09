"""WebSocket transport for Section A call events."""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.handlers.conversation import create_initial_greeting, process_turn
from app.schemas import UserTranscriptEvent

router = APIRouter()


@router.websocket("/ws/call/{call_session_id}")
async def call_websocket(websocket: WebSocket, call_session_id: str) -> None:
    """Accept transcript events and send one conversation response per event."""
    await websocket.accept()

    try:
        # New call: send greeting immediately
        greeting = create_initial_greeting(call_session_id)

        await websocket.send_json(
            greeting.model_dump()
        )
        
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

            response = process_turn(event)
            await websocket.send_json(response.model_dump(mode="json"))
    except WebSocketDisconnect:
        return
