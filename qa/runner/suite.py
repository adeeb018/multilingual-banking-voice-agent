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
EXPECTED_CASE_IDS = {
    f"DEV-{journey}-{language}-{number:02}"
    for journey in JOURNEY_CODES.values()
    for language in LANGUAGE_CODES.values()
    for number in (1, 2)
}


def validate_smoke_suite(qa_dir: Path) -> list[str]:
    fixtures = set()
    for path in sorted((qa_dir / "fixtures/smoke").glob("*.json")):
        fixture = load_json(path, BankingFixture)
        if fixture.fixture_id != path.stem:
            raise ValueError(f"{path}: file name must match fixture_id.")
        fixtures.add(fixture.fixture_id)

    case_ids = set()
    for path in sorted((qa_dir / "cases/development").glob("*.json")):
        case = load_json(path, Case)
        prefix = f"DEV-{JOURNEY_CODES[case.journey]}-{LANGUAGE_CODES[case.language]}-"
        if case.case_id != path.stem or not case.case_id.startswith(prefix):
            raise ValueError(f"{path}: case ID must match the file name, journey, and language.")
        if case.fixture_id not in fixtures:
            raise ValueError(f"{path}: unknown fixture {case.fixture_id!r}.")
        case_ids.add(case.case_id)

    missing = sorted(EXPECTED_CASE_IDS - case_ids)
    unexpected = sorted(case_ids - EXPECTED_CASE_IDS)
    if missing or unexpected:
        raise ValueError(f"Smoke suite mismatch. Missing: {missing}. Unexpected: {unexpected}.")
    return sorted(case_ids)
