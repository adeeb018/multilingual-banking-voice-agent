from qa.adapters.base import Adapter
from qa.runner.models import (
    AssertionResult,
    BankingFixture,
    Case,
    CaseResult,
    Observation,
    Status,
)


def evaluate(case: Case, observation: Observation, mode: str) -> CaseResult:
    assertions = []
    for field, expected in case.expected.model_dump(exclude_none=True).items():
        observed = getattr(observation, field)
        if (
            observation.reply is None
            and field in {"cancellation_acknowledged", "block_success_claimed"}
        ):
            observed = None
        if observed is None:
            status: Status = "blocked"
        elif isinstance(expected, list):
            status = "passed" if observed in expected else "failed"
        else:
            status = "passed" if observed == expected else "failed"
        assertions.append(
            AssertionResult(field=field, status=status, expected=expected, observed=observed)
        )

    outcomes = {assertion.status for assertion in assertions}
    overall: Status = "passed"
    if "failed" in outcomes or (observation.replay and observation.replay.status == "failed"):
        overall = "failed"
    elif "blocked" in outcomes or (observation.replay and observation.replay.status == "blocked"):
        overall = "blocked"

    return CaseResult(
        case_id=case.case_id,
        mode=mode,
        status=overall,
        reply=observation.reply,
        assertions=assertions,
        replay=observation.replay,
    )


def run_case(case: Case, fixture: BankingFixture, adapter: Adapter) -> CaseResult:
    if case.fixture_id != fixture.fixture_id:
        raise ValueError(f"{case.case_id} requires fixture {case.fixture_id!r}.")
    return evaluate(case, adapter.observe(case, fixture), adapter.mode)
