import argparse
from pathlib import Path

from qa.adapters.mock import MockAdapter
from qa.runner.executor import run_case
from qa.runner.loader import load_yaml
from qa.runner.models import BankingFixture, Case


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a Section D case in mock mode.")
    parser.add_argument("case", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()

    try:
        case = load_yaml(args.case, Case)
        fixture = load_yaml(args.fixture, BankingFixture)
        result = run_case(case, fixture, MockAdapter())
    except ValueError as error:
        parser.error(str(error))

    print(result.model_dump_json(indent=2))
    return {"passed": 0, "failed": 1, "blocked": 2}[result.status]


if __name__ == "__main__":
    raise SystemExit(main())
