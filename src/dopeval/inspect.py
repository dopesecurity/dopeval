"""Report current suite membership joined with committed baseline evidence."""

import json
from collections import Counter
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, cast

from dopeval.definitions import TestDefinition
from dopeval.suites import LoadedSuite, SuiteDefinition


_BaselineTests = dict[str, dict[str, dict[str, object]]]


class _InventoryBaseline(TypedDict):
    tests: NotRequired[_BaselineTests]


class _QualifiedTest(Protocol):
    __module__: str
    __qualname__: str


def load_baseline(path: Path) -> _InventoryBaseline:
    """Load the baseline used as evidence by an inventory report."""

    return cast(_InventoryBaseline, json.loads(path.read_text()))


def _split_metrics(
    tests: tuple[TestDefinition[None], ...],
    baseline_tests: _BaselineTests,
) -> Counter[str]:
    return Counter(
        metric for test in tests for metric in baseline_tests.get(test.id, {})
    )


def _source(test: TestDefinition[None]) -> str:
    qualified = cast(_QualifiedTest, test)
    return f"{qualified.__module__}:{qualified.__qualname__}"


def render_inventory(
    *,
    suite_name: str,
    suite: SuiteDefinition,
    baseline: _InventoryBaseline | None,
    tests: bool,
) -> str:
    """Render manifest membership and baseline-observed metric topology.

    The report only inspects decorated test metadata and baseline data. It never
    invokes test functions.
    """

    splits = (
        ("eval", suite.splits.eval),
        ("holdout", suite.splits.holdout),
        ("inactive", suite.splits.inactive),
    )
    active = suite.splits.eval + suite.splits.holdout
    active_ids = {test.id for test in active}
    manifest_ids = active_ids | {test.id for test in suite.splits.inactive}
    baseline_exists = baseline is not None
    if baseline is None:
        baseline_tests: _BaselineTests = {}
    else:
        baseline_tests = baseline.get("tests", {})
    baseline_ids = set(baseline_tests)
    missing_evidence = sorted(active_ids - baseline_ids)
    absent_from_manifest = sorted(baseline_ids - manifest_ids)

    lines = [f"Suite inventory: {suite_name}"]
    if not baseline_exists:
        lines.append("Committed baseline: none (no committed baseline exists)")
    lines.extend(
        [
            "",
            "Current manifest",
            f"  active tests: {len(active)}",
            f"  inactive tests: {len(suite.splits.inactive)}",
            f"  eval tests: {len(suite.splits.eval)}",
            f"  holdout tests: {len(suite.splits.holdout)}",
            "",
            "Baseline evidence joined to current active tests",
        ]
    )
    for split_name, split_tests in splits[:2]:
        counts = _split_metrics(split_tests, baseline_tests)
        lines.append(f"  {split_name} test/metric pairs: {sum(counts.values())}")
        lines.extend(
            f"    {metric}: {count}" for metric, count in sorted(counts.items())
        )

    lines.extend(
        [
            "",
            f"Active tests absent from baseline: {len(missing_evidence)}",
            *(f"  {test_id}" for test_id in missing_evidence),
            f"Baseline tests absent from manifest: {len(absent_from_manifest)}",
            *(f"  {test_id}" for test_id in absent_from_manifest),
        ]
    )

    if tests:
        lines.extend(["", "Tests by current split"])
        for split_name, split_tests in splits:
            lines.append(f"  {split_name} ({len(split_tests)})")
            for test in split_tests:
                lines.append(f"    {test.id} [{_source(test)}]")
                if split_name != "inactive":
                    metrics = sorted(baseline_tests.get(test.id, {}))
                    evidence = ", ".join(metrics) if metrics else "none"
                    lines.append(f"      baseline evidence metrics: {evidence}")

    return "\n".join(lines) + "\n"


def inspect_suite(suite: LoadedSuite, *, tests: bool = False) -> str:
    """Load and render a suite's committed baseline inventory."""

    try:
        baseline = load_baseline(suite.baseline_path)
    except FileNotFoundError:
        baseline = None

    return render_inventory(
        suite_name=suite.name,
        suite=suite.definition,
        baseline=baseline,
        tests=tests,
    )
