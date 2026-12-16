import argparse
import json
from collections import Counter
from pathlib import Path

from qa.adapters.conversation import ConversationAdapter
from qa.adapters.mock import MockAdapter
from qa.runner.executor import run_case
from qa.runner.loader import load_json
from qa.runner.models import BankingFixture, Case
from qa.runner.suite import validate_smoke_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or replay Section D smoke cases.")
    suite_mode = parser.add_mutually_exclusive_group()
    suite_mode.add_argument("--validate-suite", action="store_true")
    suite_mode.add_argument("--run-suite", action="store_true")
    parser.add_argument("--ws-url", help="Section B base URL, for example ws://127.0.0.1:8000.")
    parser.add_argument("--timeout", type=float, default=25.0, help="WebSocket open and reply timeout in seconds.")
    parser.add_argument("case", type=Path, nargs="?")
    parser.add_argument("fixture", type=Path, nargs="?")
    args = parser.parse_args()

    qa_dir = Path(__file__).resolve().parents[1]
    if (args.validate_suite or args.run_suite) and (args.case is not None or args.fixture is not None):
        parser.error("suite commands take no case or fixture arguments")
    try:
        if args.validate_suite:
            case_ids = validate_smoke_suite(qa_dir)
            print(json.dumps({"status": "validated", "count": len(case_ids), "case_ids": case_ids}, indent=2))
            return 0
        if args.run_suite:
            if not args.ws_url:
                parser.error("--run-suite requires --ws-url")
            adapter = ConversationAdapter(args.ws_url, args.timeout)
            results = []
            for case_id in validate_smoke_suite(qa_dir):
                case = load_json(qa_dir / "cases" / "development" / f"{case_id}.json", Case)
                fixture = load_json(qa_dir / "fixtures" / "smoke" / f"{case.fixture_id}.json", BankingFixture)
                results.append(run_case(case, fixture, adapter))
            counts = Counter(result.status for result in results)
            report = {
                "mode": adapter.mode,
                "counts": {status: counts[status] for status in ("passed", "failed", "blocked")},
                "cases": [result.model_dump(mode="json") for result in results],
            }
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 1 if counts["failed"] else 2 if counts["blocked"] else 0
        if args.case is None or args.fixture is None:
            parser.error("provide both a case and fixture, or use a suite command")
        case = load_json(args.case, Case)
        fixture = load_json(args.fixture, BankingFixture)
        result = run_case(
            case, fixture,
            ConversationAdapter(args.ws_url, args.timeout) if args.ws_url else MockAdapter(),
        )
    except ValueError as error:
        parser.error(str(error))

    print(result.model_dump_json(indent=2))
    return {"passed": 0, "failed": 1, "blocked": 2}[result.status]


if __name__ == "__main__":
    raise SystemExit(main())
