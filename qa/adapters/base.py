from typing import Protocol

from qa.runner.models import BankingFixture, Case, Observation


class Adapter(Protocol):
    """Run one case and return only the evidence available in this mode."""

    @property
    def mode(self) -> str: ...

    def observe(self, case: Case, fixture: BankingFixture) -> Observation: ...
