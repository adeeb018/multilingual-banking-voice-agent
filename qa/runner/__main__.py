import argparse
import json
import os
from pathlib import Path

from qa.adapters.conversation import ConversationAdapter
from qa.adapters.mock import MockAdapter
from qa.runner.executor import run_case
from qa.runner.loader import load_json
from qa.runner.models import BankingFixture, Case
from qa.runner.report import summarize, suite_digest
from qa.runner.suite import SUITES, validate_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or replay Section D smoke cases.")
    suite_mode = parser.add_mutually_exclusive_group()
    suite_mode.add_argument("--validate-suite", action="store_true")
    suite_mode.add_argument("--run-suite", action="store_true")
    parser.add_argument("--ws-url", help="Section B base URL, for example ws://127.0.0.1:8000.")
    parser.add_argument("--control-url", help="Section C base URL for integrated replay on a disposable synthetic database.")
    parser.add_argument("--suite", choices=SUITES, default="development")
    parser.add_argument("--execution-mode", choices=("controlled_nlu", "live_text", "unspecified"), default="unspecified")
    parser.add_argument("--timeout", type=float, default=25.0, help="WebSocket open and reply timeout in seconds.")
    parser.add_argument("case", type=Path, nargs="?")
    parser.add_argument("fixture", type=Path, nargs="?")
    args = parser.parse_args()

    qa_dir = Path(__file__).resolve().parents[1]
    if (args.validate_suite or args.run_suite) and (args.case is not None or args.fixture is not None):
        parser.error("suite commands take no case or fixture arguments")
    try:
        if args.validate_suite:
            case_ids = validate_suite(qa_dir, args.suite)
            print(json.dumps({"status": "validated", "count": len(case_ids), "case_ids": case_ids,
                              "suite_sha256": suite_digest(qa_dir, args.suite)}, indent=2))
            return 0
        if args.control_url:
            if not args.ws_url or not os.getenv("QA_DATABASE_URL") or not os.getenv("BANK_DEMO_TPIN"):
                parser.error("integrated replay requires --ws-url, QA_DATABASE_URL and BANK_DEMO_TPIN")
            from qa.adapters.integrated import IntegratedAdapter

            adapter = IntegratedAdapter(args.ws_url, args.control_url, os.environ["QA_DATABASE_URL"],
                                        os.environ["BANK_DEMO_TPIN"], args.timeout)
        else:
            adapter = ConversationAdapter(args.ws_url, args.timeout) if args.ws_url else MockAdapter()
        if args.run_suite:
            if not args.ws_url:
                parser.error("--run-suite requires --ws-url")
            results = []
            for case_id in validate_suite(qa_dir, args.suite):
                case = load_json(qa_dir / "cases" / args.suite / f"{case_id}.json", Case)
                fixture = load_json(qa_dir / "fixtures" / "smoke" / f"{case.fixture_id}.json", BankingFixture)
                results.append(run_case(case, fixture, adapter))
            report = summarize(results, qa_dir, args.suite, adapter.mode, args.execution_mode)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            counts = report["counts"]
            return 1 if counts["failed"] else 2 if counts["blocked"] else 0
        if args.case is None or args.fixture is None:
            parser.error("provide both a case and fixture, or use a suite command")
        case = load_json(args.case, Case)
        fixture = load_json(args.fixture, BankingFixture)
        result = run_case(
            case, fixture,
            adapter,
        )
    except ValueError as error:
        parser.error(str(error))

    print(result.model_dump_json(indent=2))
    return {"passed": 0, "failed": 1, "blocked": 2}[result.status]


if __name__ == "__main__":
    raise SystemExit(main())
