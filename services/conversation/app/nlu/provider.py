"""Provider-independent contract implemented by NLU model clients."""

from typing import Protocol

from app.nlu.schemas import NLUInput


class NLUProvider(Protocol):
    """Minimal async interface for an NLU model provider."""

    async def generate_json(self, nlu_input: NLUInput) -> str:
        """Return a JSON string containing an NLUResult-compatible object."""
        ...
