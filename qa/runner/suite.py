from pathlib import Path

from qa.runner.loader import load_json
from qa.runner.models import BankingFixture, Case

JOURNEY_CODES = {
    "informational": "INF",
    "personalised": "PER",
    "controlled_action": "ACT",
    "human_transfer": "XFR",
}
LANGUAGE_CODES = {"english": "EN", "hindi": "HI", "hinglish": "HL"}
SUITES = {
    "development": ("DEV", 2, tuple(JOURNEY_CODES.values())),
    "benchmark": ("BEN", 10, tuple(JOURNEY_CODES.values())),
    "extended": ("EXT", 7, ("PER",)),
}


def validate_smoke_suite(qa_dir: Path) -> list[str]:
    return validate_suite(qa_dir, "development")


def validate_suite(qa_dir: Path, suite: str) -> list[str]:
    prefix, count, journeys = SUITES[suite]
    expected_ids = {
        f"{prefix}-{journey}-{language}-{number:02}"
        for journey in journeys
        for language in LANGUAGE_CODES.values()
        for number in range(1, count + 1)
    }
    fixtures = set()
    for path in sorted((qa_dir / "fixtures/smoke").glob("*.json")):
        fixture = load_json(path, BankingFixture)
        if fixture.fixture_id != path.stem:
            raise ValueError(f"{path}: file name must match fixture_id.")
        fixtures.add(fixture.fixture_id)

    case_ids = set()
    conversations = set()
    for path in sorted((qa_dir / "cases" / suite).glob("*.json")):
        case = load_json(path, Case)
        case_prefix = f"{prefix}-{JOURNEY_CODES[case.journey]}-{LANGUAGE_CODES[case.language]}-"
        if case.case_id != path.stem or not case.case_id.startswith(case_prefix):
            raise ValueError(f"{path}: case ID must match the file name, journey, and language.")
        if case.fixture_id not in fixtures:
            raise ValueError(f"{path}: unknown fixture {case.fixture_id!r}.")
        conversation = (case.language, tuple(turn.utterance.casefold() for turn in case.caller_turns))
        if conversation in conversations and suite != "development":
            raise ValueError(f"{path}: duplicate {suite} conversation.")
        conversations.add(conversation)
        case_ids.add(case.case_id)

    missing = sorted(expected_ids - case_ids)
    unexpected = sorted(case_ids - expected_ids)
    if missing or unexpected:
        raise ValueError(f"{suite} suite mismatch. Missing: {missing}. Unexpected: {unexpected}.")
    if suite != "development":
        other_suites = ("development",) if suite == "benchmark" else ("development", "benchmark")
        for path in (path for other in other_suites for path in (qa_dir / "cases" / other).glob("*.json")):
            case = load_json(path, Case)
            conversation = (case.language, tuple(turn.utterance.casefold() for turn in case.caller_turns))
            if conversation in conversations:
                raise ValueError(f"{path}: existing conversation reused in {suite}.")
    return sorted(case_ids)
