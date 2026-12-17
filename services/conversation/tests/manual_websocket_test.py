
import asyncio
import json
import uuid
from datetime import UTC, datetime

import websockets


BASE_URL = "ws://127.0.0.1:8000"

def create_transcript_payload(session_id, transcript, language):
    return {
        "event": "user_transcript",
        "schema_version": 1,
        "message_id": str(uuid.uuid4()),
        "call_session_id": session_id,
        "turn_id": str(uuid.uuid4()),
        "occurred_at": datetime.now(UTC).isoformat(),
        "transcript": transcript,
        "stt_confidence": 0.95,
        "detected_language": language,
        "barge_in": False,
    }


async def receive_response(ws, label="Response"):
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout=30)
        try:
            data = json.loads(raw)
            print(f"\n{label}:")
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return data
        except json.JSONDecodeError:
            print(f"\n{label}: {raw}")
            return raw
    except asyncio.TimeoutError:
        print(f"\nTIMEOUT: No response received for {label}")
        return None


async def run_single_turn_test(name, transcript, language):
    print("\n" + "=" * 65)
    print(f"TEST: {name}")
    print(f"Customer: {transcript}")
    print("=" * 65)

    session_id = f"manual-{uuid.uuid4().hex[:8]}"
    uri = f"{BASE_URL}/ws/call/{session_id}"

    try:
        async with websockets.connect(uri) as ws:
            # The server should send its greeting immediately.
            await receive_response(ws, "Initial greeting")

            # Send the customer transcript.
            payload = create_transcript_payload(
                session_id,
                transcript,
                language
            )

            await ws.send(json.dumps(payload, ensure_ascii=False))
            await receive_response(ws, "Agent response")

    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")


async def run_multiturn_test():
    print("\n" + "=" * 65)
    print("TEST: MULTI-TURN CARD BLOCKING CONVERSATION")
    print("=" * 65)

    session_id = f"manual-{uuid.uuid4().hex[:8]}"
    uri = f"{BASE_URL}/ws/call/{session_id}"

    try:
        async with websockets.connect(uri) as ws:
            await receive_response(ws, "Initial greeting")

            turns = [
                ("I want to block my debit card", "en"),
                ("The one ending in 4821", "en"),
                ("No, don't block it", "en"),
            ]

            for index, (transcript, language) in enumerate(turns, 1):
                print(f"\nCustomer turn {index}: {transcript}")

                payload = create_transcript_payload(
                    session_id,
                    transcript,
                    language
                )

                await ws.send(json.dumps(payload, ensure_ascii=False))

                response = await receive_response(
                    ws, f"Agent turn {index}"
                )

                if response is None:
                    break

    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")


# async def main():
#     print("\nSECTION B - LIVE WEBSOCKET TEST")
#     print("Server:", BASE_URL)

#     # Independent sessions test individual intent routing.
#     test_cases = [
#         ("Greeting", "Hello, how are you?", "en"),
#         (
#             "Knowledge-base query",
#             "What is the interest rate on savings accounts?",
#             "en",
#         ),
#         (
#             "Personal banking query",
#             "What is my account balance?",
#             "en",
#         ),
#         (
#             "Card blocking request",
#             "I want to block my debit card",
#             "en",
#         ),
#         (
#             "Human transfer",
#             "I want to speak to a human agent",
#             "en",
#         ),
#         (
#             "Unknown request",
#             "Tell me a joke about cricket",
#             "en",
#         ),
#         (
#             "Malayalam card blocking",
#             "എന്റെ ഡെബിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യണം",
#             "ml",
#         ),
#         (
#             "Hindi personal balance",
#             "मेरे खाते में कितना बैलेंस है?",
#             "hi",
#         ),
#         (
#             "Hinglish transfer",
#             "Mere dost ko 2000 rupees transfer karo",
#             "hinglish",
#         ),
#     ]

#     # for name, transcript, language in test_cases:
#     #     await run_single_turn_test(name, transcript, language)
#     await run_single_turn_test(
#         "Malayalam card blocking",
#         "എന്റെ ഡെബിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യണം",
#         "ml",
#     ),

#     # Same WebSocket connection tests multi-turn state.
#     # await run_multiturn_test()

#     print("\n" + "=" * 65)
#     print("WEBSOCKET TESTS FINISHED")
#     print("=" * 65)


# if __name__ == "__main__":
#     asyncio.run(main())


async def main():
    print("\nSECTION B - LIVE WEBSOCKET TEST")
    print("Server:", BASE_URL)

    await run_single_turn_test(
        "Knowledge-base query",
        "What is the interest rate on savings accounts?",
        "en",
    )

    print("\n" + "=" * 65)
    print("WEBSOCKET TEST FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())