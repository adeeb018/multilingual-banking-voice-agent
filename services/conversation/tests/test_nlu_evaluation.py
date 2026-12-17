"""
Small live NLU evaluation: 10 cases.

Place this file at:
    section_b/tests/test_nlu_evaluation.py

Run from the section_b directory:
    python tests/test_nlu_evaluation.py

It uses the provider configured in section_b/.env and makes real API calls.
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# When executed as `python tests/test_nlu_evaluation.py`, Python otherwise
# puts only the tests/ directory on sys.path. Add the Section B project root.
SECTION_B_ROOT = Path(__file__).resolve().parents[1]
if str(SECTION_B_ROOT) not in sys.path:
    sys.path.insert(0, str(SECTION_B_ROOT))

from contracts import Operation

from app.nlu.schemas import Intent
from app.nlu.service import NLUService
from app.state.conversation_state import ConversationState, PendingAction


@dataclass
class Case:
    name: str
    transcript: str
    language: str
    expected_intent: Intent
    current_intent: str | None = None
    current_step: str = "awaiting_transcript"
    pending_action: PendingAction | None = None
    history: list[dict[str, str]] | None = None
    expected_card_last4: str | None = None


CASES = [
    # Case(
    #     "English greeting",
    #     "Hello, how are you?",
    #     "en",
    #     Intent.GREETING,
    # ),
    # Case(
    #     "English knowledge-base question",
    #     "What is the interest rate on savings accounts?",
    #     "en",
    #     Intent.KB_QUERY,
    # ),
    # Case(
    #     "English personal balance query",
    #     "What is my account balance?",
    #     "en",
    #     Intent.PERSONAL_BANKING_QUERY,
    # ),
    # Case(
    #     "English debit card block",
    #     "I want to block my debit card",
    #     "en",
    #     Intent.BLOCK_CARD,
    # ),
    # Case(
    #     "Malayalam debit card block",
    #     "എന്റെ ഡെബിറ്റ് കാർഡ് ബ്ലോക്ക് ചെയ്യണം",
    #     "ml",
    #     Intent.BLOCK_CARD,
    # ),
    # Case(
    #     "Hindi personal balance query",
    #     "मेरे खाते में कितना बैलेंस है?",
    #     "hi",
    #     Intent.PERSONAL_BANKING_QUERY,
    # ),
    # Case(
    #     "Hinglish money transfer",
    #     "Mere dost ko 2000 rupees transfer karo",
    #     "hinglish",
    #     Intent.OTHER_BANKING_ACTION,
    # ),
    # Case(
    #     "Contextual card selection",
    #     "The one ending in 4821",
    #     "en",
    #     Intent.BLOCK_CARD,
    #     current_intent="BLOCK_CARD",
    #     current_step="selecting_card",
    #     history=[
    #         {
    #             "turn_id": "1",
    #             "language": "en",
    #             "user": "I want to block my debit card",
    #             "assistant": "Which card would you like to block?",
    #         }
    #     ],
    #     expected_card_last4="4821",
    # ),
    Case(
        "Yes while confirmation is pending",
        "Yes, please go ahead",
        "en",
        Intent.CONFIRMATION,
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
        ),
    ),
    Case(
        "Cancel a pending action",
        "No, don't block it",
        "en",
        Intent.CANCELLATION,
        current_intent="BLOCK_CARD",
        current_step="awaiting_confirmation",
        pending_action=PendingAction(
            action_id="AC-1",
            confirmation_token="tok-1",
            operation=Operation.REQUEST_CARD_BLOCK,
        ),
    ),
]


def build_state(case: Case, index: int) -> ConversationState:
    return ConversationState(
        call_session_id=f"nlu-evaluation-{index}",
        current_language=case.language,
        conversation_history=case.history or [],
        current_intent=case.current_intent,
        current_step=case.current_step,
        pending_action=case.pending_action,
    )


async def main() -> None:
    service = NLUService()
    passed = 0
    failed = 0
    latencies: list[float] = []

    print(f"\nRunning {len(CASES)} live NLU test cases...\n")

    for index, case in enumerate(CASES, start=1):
        started = time.perf_counter()

        try:
            result = await service.analyze(
                transcript=case.transcript,
                detected_language=case.language,
                state=build_state(case, index),
            )
            latency = time.perf_counter() - started
            latencies.append(latency)

            intent_ok = result.intent == case.expected_intent
            entity_ok = (
                case.expected_card_last4 is None
                or result.entities.card_last4 == case.expected_card_last4
            )

            if intent_ok and entity_ok:
                passed += 1
                status = "PASS"
            else:
                failed += 1
                status = "FAIL"

            print(
                f"[{status}] {case.name}\n"
                f"       Expected: {case.expected_intent.value}\n"
                f"       Actual:   {result.intent.value}\n"
                f"       Language: {result.language}\n"
                f"       Confidence: {result.confidence:.2f}\n"
                f"       Latency: {latency:.2f}s"
            )

            if case.expected_card_last4 is not None:
                print(
                    f"       Card last4 expected: {case.expected_card_last4}; "
                    f"actual: {result.entities.card_last4}"
                )

            if case.current_step == "awaiting_confirmation":
                print(
                    f"       Confirmation signal: "
                    f"{result.confirmation_signal.value}"
                )

        except Exception as exc:
            failed += 1
            print(
                f"[ERROR] {case.name}: {type(exc).__name__}: {exc}"
            )

        print()

    total = len(CASES)
    print("=" * 55)
    print("NLU EVALUATION SUMMARY")
    print("=" * 55)
    print(f"Total:   {total}")
    print(f"Passed:  {passed}")
    print(f"Failed:  {failed}")
    print(f"Accuracy: {passed / total * 100:.1f}%")

    if latencies:
        print(f"Average latency: {sum(latencies) / len(latencies):.2f}s")

    print("\nReview failed cases before changing the NLU prompt.")


if __name__ == "__main__":
    asyncio.run(main())
