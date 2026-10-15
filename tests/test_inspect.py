from pathlib import Path

import dopeval
import pytest
from dopeval.inspect import inspect_suite, render_inventory
from dopeval.suites import LoadedSuite, SuiteDefinition


@dopeval.test
def eval_with_evidence() -> None:
    pass


@dopeval.test
def eval_without_evidence() -> None:
    pass


@dopeval.test
def holdout_with_evidence() -> None:
    pass


@dopeval.test
def inactive_test() -> None:
    pass


def _suite() -> SuiteDefinition:
    return SuiteDefinition(
        splits=dopeval.TestSplits(
            eval=(eval_with_evidence, eval_without_evidence),
            holdout=(holdout_with_evidence,),
            inactive=(inactive_test,),
        ),
        fingerprint=lambda: [],
    )


def _baseline():
    return {
        "tests": {
            "eval_with_evidence": {
                "exact_match": {"stable": True, "passed": True},
                "known_answer": {"stable": True, "passed": True},
            },
            "holdout_with_evidence": {
                "exact_match": {"stable": True, "passed": True},
            },
            "inactive_test": {
                "old_metric": {"stable": True, "passed": True},
            },
            "removed_test": {
                "old_metric": {"stable": True, "passed": True},
            },
        }
    }


def test_inventory_summary_joins_baseline_metrics_to_current_splits():
    rendered = render_inventory(
        suite_name="sample", suite=_suite(), baseline=_baseline(), tests=False
    )

    assert "active tests: 3" in rendered
    assert "inactive tests: 1" in rendered
    assert "eval tests: 2" in rendered
    assert "holdout tests: 1" in rendered
    assert "eval test/metric pairs: 2" in rendered
    assert "holdout test/metric pairs: 1" in rendered
    assert "exact_match: 1" in rendered
    assert "known_answer: 1" in rendered
    assert "Active tests absent from baseline: 1\n  eval_without_evidence" in rendered
    assert "Baseline tests absent from manifest: 1\n  removed_test" in rendered


def test_detailed_inventory_labels_baseline_evidence_and_lists_sources():
    rendered = render_inventory(
        suite_name="sample", suite=_suite(), baseline=_baseline(), tests=True
    )

    assert "Tests by current split" in rendered
    assert "eval_with_evidence [tests.test_inspect:eval_with_evidence]" in rendered
    assert "baseline evidence metrics: exact_match, known_answer" in rendered
    assert (
        "eval_without_evidence [tests.test_inspect:eval_without_evidence]" in rendered
    )
    assert "baseline evidence metrics: none" in rendered
    inactive_section = rendered.split("  inactive (1)", 1)[1]
    assert "inactive_test [tests.test_inspect:inactive_test]" in inactive_section
    assert "old_metric" not in inactive_section


def test_inspect_suite_without_baseline_renders_empty_evidence_summary(tmp_path):
    loaded = LoadedSuite(
        name="sample",
        path=tmp_path / "sample",
        definition=_suite(),
        baseline_path=tmp_path / "baseline.json",
        runs_dir=tmp_path / "runs",
    )

    rendered = inspect_suite(loaded)

    assert "Committed baseline: none (no committed baseline exists)" in rendered
    assert "active tests: 3" in rendered
    assert "inactive tests: 1" in rendered
    assert "eval tests: 2" in rendered
    assert "holdout tests: 1" in rendered
    assert "eval test/metric pairs: 0" in rendered
    assert "holdout test/metric pairs: 0" in rendered
    assert (
        "Active tests absent from baseline: 3\n"
        "  eval_with_evidence\n"
        "  eval_without_evidence\n"
        "  holdout_with_evidence"
    ) in rendered
    assert "Baseline tests absent from manifest: 0" in rendered
    assert "exact_match" not in rendered


def test_inspect_suite_still_rejects_malformed_existing_baseline(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("{")
    loaded = LoadedSuite(
        name="sample",
        path=tmp_path / "sample",
        definition=_suite(),
        baseline_path=baseline_path,
        runs_dir=tmp_path / "runs",
    )

    with pytest.raises(ValueError):
        inspect_suite(loaded)


def test_inspect_suite_still_rejects_unreadable_existing_baseline(
    tmp_path, monkeypatch
):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text('{"tests": {}}')
    loaded = LoadedSuite(
        name="sample",
        path=tmp_path / "sample",
        definition=_suite(),
        baseline_path=baseline_path,
        runs_dir=tmp_path / "runs",
    )

    def deny_read(path):
        raise PermissionError(path)

    monkeypatch.setattr(Path, "read_text", deny_read)

    with pytest.raises(PermissionError):
        inspect_suite(loaded)


def test_inspect_suite_only_reads_the_manifest_and_baseline(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text('{"tests": {}}')
    loaded = LoadedSuite(
        name="sample",
        path=tmp_path / "sample",
        definition=_suite(),
        baseline_path=baseline_path,
        runs_dir=tmp_path / "runs",
    )

    rendered = inspect_suite(loaded)

    assert "Suite inventory: sample" in rendered
    assert "Active tests absent from baseline: 3" in rendered
