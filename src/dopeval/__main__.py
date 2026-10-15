"""Run an evaluation flow for a suite directory.

Examples:
    python -m dopeval . eval
    python -m dopeval path/to/suite inspect --tests
"""

import argparse

from dopeval.flows import FLOW_POLICIES, Flow, run_baseline_flow, run_gated_flow
from dopeval.inspect import inspect_suite
from dopeval.suites import load_suite

_HELP = {
    Flow.EVAL: "run the eval split and gate it against the committed baseline",
    Flow.HOLDOUT: "run the holdout split and gate it against the committed baseline",
    Flow.BASELINE: "run every test and write a candidate baseline",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dopeval",
        description="Run an evaluation flow for a suite directory.",
    )
    parser.add_argument(
        "suite",
        metavar="SUITE_DIRECTORY",
        help="path to a directory containing suite.py (use '.' from inside it)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for flow in Flow:
        command = commands.add_parser(flow.value, help=_HELP[flow])
        command.add_argument(
            "--runs",
            type=int,
            help=f"odd number of runs, at least {FLOW_POLICIES[flow].default_runs}",
        )
        command.add_argument("--label", help="suffix for the session directory name")
        command.add_argument(
            "--from-artifacts", help="glob of recorded run artifacts to use instead"
        )
    command = commands.add_parser(
        "inspect", help="report manifest membership and baseline evidence"
    )
    command.add_argument(
        "--tests", action="store_true", help="list tests, sources, and baseline metrics"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    suite = load_suite(args.suite)
    if args.command == "inspect":
        print(inspect_suite(suite, tests=args.tests), end="")
        return 0
    flow = Flow(args.command)
    if flow is Flow.BASELINE:
        run_baseline_flow(
            suite=suite,
            runs=args.runs,
            label=args.label,
            from_artifacts=args.from_artifacts,
        )
        return 0
    ok = run_gated_flow(
        suite=suite,
        flow=flow,
        runs=args.runs,
        label=args.label,
        from_artifacts=args.from_artifacts,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
