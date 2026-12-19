"""Interactive single-session WebSocket phone-call simulator for Section B + Section C."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import uuid
from datetime import UTC, datetime

import httpx
import websockets

# Host-accessible URLs when running Section B (8000) and Section C (8001) locally or via Docker port forwarding.
SECTION_B_WS_URL = "ws://127.0.0.1:8000"
SECTION_C_API_URL = "http://127.0.0.1:8001"

HTTP_TIMEOUT = 15.0
WS_TIMEOUT = 30.0
DEFAULT_LANGUAGE = "en"
DEFAULT_STT_CONFIDENCE = 0.95


def create_transcript_payload(
    session_id: str,
    transcript: str,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, object]:
    """Build a contract-compliant UserTranscriptEvent with fresh message_id and turn_id."""
    return {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": str(uuid.uuid4()),
        "call_session_id": session_id,
        "turn_id": str(uuid.uuid4()),
        "occurred_at": datetime.now(UTC).isoformat(),
        "transcript": transcript,
        "stt_confidence": DEFAULT_STT_CONFIDENCE,
        "detected_language": language,
        "barge_in": False,
    }


async def register_section_c_session(session_id: str) -> bool:
    """Register one anonymous L0 phone session in Section C (simulating Section A)."""
    url = f"{SECTION_C_API_URL}/sessions"
    payload = {
        "call_session_id": session_id,
        "channel": "phone",
    }

    print(f"[SETUP] Registering anonymous L0 session with Section C: {session_id}")
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            response = await client.post(url, json=payload)
    except httpx.HTTPError as exc:
        print(f"[ERROR] Could not reach Section C at {url}: {type(exc).__name__}: {exc}")
        return False

    if not response.is_success:
        print(
            f"[ERROR] Section C session registration failed "
            f"(HTTP {response.status_code}): {response.text}"
        )
        return False

    try:
        status_data = response.json()
        print(
            f"[SETUP] Session active (auth_level={status_data.get('auth_level')}, "
            f"identified={status_data.get('identified')})"
        )
    except ValueError:
        print(f"[SETUP] Session registered (HTTP {response.status_code}).")
    return True


def display_agent_message(raw: str) -> None:
    """Format and print an incoming Section B event cleanly for terminal reading."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print(f"\nAgent (raw): {raw}\n")
        return

    if not isinstance(data, dict):
        print(f"\nAgent: {data}\n")
        return

    if data.get("event") == "error":
        print(
            f"\n[ERROR] code={data.get('code')} retryable={data.get('retryable')}: "
            f"{data.get('detail')}\n"
        )
        return

    spoken = data.get("spoken_response", "")
    decision = data.get("decision")
    response_type = data.get("response_type")
    language = data.get("response_language")
    print(f"\nAgent: {spoken}")
    print(
        f"       [decision={decision} | response_type={response_type} | "
        f"language={language} | turn_id={data.get('turn_id')}]\n"
    )


async def receive_response(ws: websockets.ClientConnection, label: str = "Agent response") -> bool:
    """Wait for one JSON frame from Section B and display it."""
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout=WS_TIMEOUT)
    except TimeoutError:
        print(f"\n[TIMEOUT] No response received for {label} within {WS_TIMEOUT:.0f}s.\n")
        return True
    except websockets.exceptions.ConnectionClosed as exc:
        print(f"\n[DISCONNECTED] WebSocket closed while waiting for {label}: {exc}")
        return False

    display_agent_message(raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace"))
    return True


async def read_terminal_line(prompt: str = "You: ") -> str | None:
    """Read one line from stdin in a daemon thread so Ctrl+C exits without hanging."""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[str | None] = loop.create_future()

    def _read() -> None:
        try:
            sys.stdout.write(prompt)
            sys.stdout.flush()
            line = sys.stdin.readline()
        except EOFError:
            line = ""
        def _resolve() -> None:
            if not future.done():
                future.set_result(None if line == "" else line.rstrip("\r\n"))

        if not loop.is_closed():
            loop.call_soon_threadsafe(_resolve)

    threading.Thread(target=_read, daemon=True).start()
    return await future


async def run_interactive_call() -> None:
    """Run one continuous interactive simulated call until exit/quit or Ctrl+C."""
    session_id = f"manual-{uuid.uuid4().hex[:8]}"
    ws_uri = f"{SECTION_B_WS_URL}/ws/call/{session_id}"

    print("\n" + "=" * 70)
    print("INTERACTIVE CALL SIMULATOR (Section A -> Section B + Section C)")
    print(f"Call Session ID : {session_id}")
    print(f"Section C URL   : {SECTION_C_API_URL}")
    print(f"Section B WS    : {ws_uri}")
    print("Type 'exit' or 'quit' (or press Ctrl+C) to end the call.")
    print("=" * 70 + "\n")

    if not await register_section_c_session(session_id):
        return

    print("[CONNECT] Connecting to Section B WebSocket...")
    try:
        async with websockets.connect(ws_uri, open_timeout=HTTP_TIMEOUT) as ws:
            print("[CONNECT] Connected.\n")

            if not await receive_response(ws, label="initial greeting"):
                return

            while True:
                user_text = await read_terminal_line("You: ")
                if user_text is None:
                    print("\n[END] Input stream closed. Ending call.")
                    break

                transcript = user_text.strip()
                if not transcript:
                    continue
                if transcript.lower() in {"exit", "quit"}:
                    print("\n[END] Ending simulated call.")
                    break

                payload = create_transcript_payload(session_id, transcript)
                try:
                    await ws.send(json.dumps(payload, ensure_ascii=False))
                except websockets.exceptions.ConnectionClosed as exc:
                    print(f"\n[DISCONNECTED] WebSocket closed while sending transcript: {exc}")
                    break

                if not await receive_response(ws, label="agent response"):
                    break

    except (websockets.exceptions.WebSocketException, OSError, TimeoutError) as exc:
        print(f"\n[ERROR] WebSocket connection failed: {type(exc).__name__}: {exc}")
    finally:
        print(f"[INFO] Section C session '{session_id}' was kept active (not deleted).")


def main() -> None:
    try:
        asyncio.run(run_interactive_call())
    except KeyboardInterrupt:
        print("\n[END] Call interrupted by user (Ctrl+C). Exiting cleanly.")


if __name__ == "__main__":
    main()
