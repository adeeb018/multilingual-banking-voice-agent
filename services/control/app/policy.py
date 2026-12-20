"""Which operations exist, and the minimum verification each one needs.

Slides 12 and 13 of the deck. An operation missing from `RULES` is refused.
"""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from contracts import AuthLevel, HandoffQueue, Operation

FRESHNESS = timedelta(minutes=5)
CONFIRMATION_TTL = timedelta(seconds=60)
MAX_TPIN_ATTEMPTS = 3
MAX_CARD_LOOKUP_MISSES = 3
LOST_OR_STOLEN = frozenset({"lost", "stolen"})


@dataclass(frozen=True)
class Rule:
    min_level: AuthLevel
    is_action: bool = False


RULES: dict[Operation, Rule] = {
    Operation.SEARCH_KNOWLEDGE: Rule(AuthLevel.L0_ANONYMOUS),
    Operation.GET_RATE: Rule(AuthLevel.L0_ANONYMOUS),
    Operation.TRANSFER_TO_AGENT: Rule(AuthLevel.L0_ANONYMOUS),
    Operation.GET_ACCOUNTS_SUMMARY: Rule(AuthLevel.L2_VERIFIED),
    Operation.GET_RELATIONSHIP_SUMMARY: Rule(AuthLevel.L2_VERIFIED),
    Operation.GET_CARDS: Rule(AuthLevel.L2_VERIFIED),
    Operation.GET_FDS: Rule(AuthLevel.L2_VERIFIED),
    Operation.GET_LOANS: Rule(AuthLevel.L2_VERIFIED),
    Operation.GET_TRANSACTIONS: Rule(AuthLevel.L2_VERIFIED),
    Operation.REQUEST_CARD_BLOCK: Rule(AuthLevel.L2_VERIFIED, is_action=True),
    Operation.REQUEST_CARD_CONTROL: Rule(AuthLevel.L2_VERIFIED, is_action=True),
}


def required_level(operation: Operation, arguments: dict[str, Any]) -> AuthLevel | None:
    """The level this request needs, or None if the operation is not allowed."""
    rule = RULES.get(operation)
    if rule is None:
        return None
    # Blocking is protective, so a lost or stolen card can be blocked by an
    # identified caller who cannot complete the PIN. They are then transferred.
    if operation is Operation.REQUEST_CARD_BLOCK and arguments.get("reason") in LOST_OR_STOLEN:
        return AuthLevel.L1_IDENTIFIED
    return rule.min_level


# Why Section B asks for a person, and the team that takes it. Anything else is
# recorded as `other` and goes to general relationship.
TRANSFER_REASONS: dict[str, HandoffQueue] = {
    "fraud": HandoffQueue.FRAUD_AND_DISPUTES,
    "lost_or_stolen": HandoffQueue.FRAUD_AND_DISPUTES,
    "unauthorised_transaction": HandoffQueue.FRAUD_AND_DISPUTES,
    "dispute": HandoffQueue.FRAUD_AND_DISPUTES,
    "card_issue": HandoffQueue.CARD_AND_ACCOUNT_OPERATIONS,
    "account_issue": HandoffQueue.CARD_AND_ACCOUNT_OPERATIONS,
    "loan": HandoffQueue.SPECIALIST,
    "investment": HandoffQueue.SPECIALIST,
    "insurance": HandoffQueue.SPECIALIST,
    "customer_request": HandoffQueue.GENERAL_RELATIONSHIP,
    "complaint": HandoffQueue.GENERAL_RELATIONSHIP,
    "unsupported_request": HandoffQueue.GENERAL_RELATIONSHIP,
    "not_understood": HandoffQueue.GENERAL_RELATIONSHIP,
}


def transfer_queue(
    reason: str | None, *, flagged: HandoffQueue | None, locked: bool, unresolved: bool
) -> HandoffQueue:
    """The team for a transfer.

    Fraud comes first. Then a team an earlier action already named (a lost-card
    block), then card and account operations for a locked PIN or an action whose
    outcome is unknown. Only then does the stated reason decide.
    """
    stated = TRANSFER_REASONS.get(reason or "")
    if stated is HandoffQueue.FRAUD_AND_DISPUTES:
        return stated
    if flagged is not None:
        return flagged
    if locked or unresolved:
        return HandoffQueue.CARD_AND_ACCOUNT_OPERATIONS
    return stated or HandoffQueue.GENERAL_RELATIONSHIP
