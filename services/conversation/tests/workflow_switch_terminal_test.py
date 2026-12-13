#!/usr/bin/env python3
"""Interactive terminal client for the Section B WebSocket conversation.

Start the FastAPI service, then run:
    pip install websockets
    python workflow_switch_terminal_test.py

The script sends real UserTranscriptEvent messages to the running app.
It does not mock NLU or simulate the workflow logic.
"""
import argparse
import asyncio
import json
import uuid
from datetime import datetime, timezone

try:
    import websockets
except ImportError:
    raise SystemExit("Install the dependency first: pip install websockets")


def make_event(text, session_id, turn_id, language, confidence):
    return {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": str(uuid.uuid4()),
        "call_session_id": session_id,
        "turn_id": turn_id,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "transcript": text,
        "stt_confidence": confidence,
        "detected_language": language,
        "barge_in": False,
    }


def display(raw):
    try:
        print("\nAGENT / SERVER")
        print(json.dumps(json.loads(raw), indent=2, ensure_ascii=False))
    except json.JSONDecodeError:
        print("\nAGENT / SERVER")
        print(raw)


async def main(args):
    session_id = str(uuid.uuid4())
    ws_url = f"{args.url.rstrip('/')}/{session_id}"

    print("SECTION B — INTERACTIVE WORKFLOW SWITCH TEST")
    print(f"Connecting to: {ws_url}")
    print("Suggested conversation:")
    print('  I want to block my debit card')
    print('  What is my account balance?')
    print('  Yes')
    print("Try No or Maybe in a fresh session too. Type /quit to exit.")

    try:
        async with websockets.connect(
            ws_url, open_timeout=10, close_timeout=5
        ) as ws:
            print("\nConnected.")
            try:
                greeting = await asyncio.wait_for(ws.recv(), timeout=2)
                display(greeting)
            except asyncio.TimeoutError:
                print("(No initial greeting received.)")

            turn = 0
            while True:
                try:
                    text = (await asyncio.to_thread(input, "\nCUSTOMER > ")).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting.")
                    break

                if not text:
                    continue
                if text.lower() in {"/quit", "/exit"}:
                    break

                turn += 1
                event = make_event(
                    text, session_id, f"turn-{turn}",
                    args.language, args.confidence
                )
                await ws.send(json.dumps(event, ensure_ascii=False))

                received = False
                while True:
                    try:
                        response = await asyncio.wait_for(
                            ws.recv(), timeout=args.response_timeout
                        )
                        received = True
                        display(response)
                        try:
                            event_type = json.loads(response).get("event")
                            if event_type in {"agent_response", "error"}:
                                break
                        except json.JSONDecodeError:
                            break
                    except asyncio.TimeoutError:
                        if not received:
                            print("No response before timeout; check server logs.")
                        break
    except ConnectionRefusedError:
        print("Connection refused. Start FastAPI and check the --url.")
    except Exception as exc:
        print(f"Client error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://localhost:8000/ws/call")
    parser.add_argument("--language", default="en")
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--response-timeout", type=float, default=20)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    asyncio.run(main(args))
