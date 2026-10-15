import json
import re
import subprocess

import pytest
from dopeval.baseline_diff import load_git_baseline, render_diff


def _baseline(*, test_fingerprints, tests, reasoning_effort="low"):
    return {
        "meta": {
            "prompt_sha256": "prompt",
            "corpus_sha256": "corpus",
            "corpus_count": len(test_fingerprints),
            "runs": 3,
            "judge": "judge",
            "model": "model",
            "reasoning_effort": reasoning_effort,
            "test_fingerprints": test_fingerprints,
        },
        "tests": tests,
    }


def test_render_diff_shows_reasoning_effort_change():
    tests = {"test-a": {"boolean-metric": {"stable": True, "passed": True}}}
    previous = _baseline(test_fingerprints={"test-a": "same"}, tests=tests)
    current = _baseline(
        test_fingerprints={"test-a": "same"}, tests=tests, reasoning_effort="high"
    )

    rendered = render_diff(previous, current)

    assert re.search(r"reasoning effort\s+low\s+high\s+yes", rendered)


def test_render_diff_compares_native_baseline_evidence():
    previous = _baseline(
        test_fingerprints={"test-a": "old", "test-b": "same"},
        tests={
            "test-a": {
                "boolean-metric": {"stable": True, "passed": True},
            },
            "test-b": {
                "score-metric": {"stable": True, "passed": True, "score": 0.8},
            },
        },
    )
    current = _baseline(
        test_fingerprints={"test-a": "new", "test-c": "added"},
        tests={
            "test-a": {
                "boolean-metric": {"stable": True, "passed": False},
            },
            "test-c": {
                "score-metric": {"stable": False, "passed": True, "score": 0.6},
            },
        },
    )

    rendered = render_diff(previous, current)

    assert "Buckets (test/metric pairs)" in rendered
    assert re.search(r"boolean-metric\s+1\.000\s+0\.000\s+-1\.000", rendered)
    assert re.search(r"stable_pass\s+stable_fail\s+1", rendered)
    assert "Added test/metric associations: 1\n  test-c: score-metric" in rendered
    assert "Removed test/metric associations: 1\n  test-b: score-metric" in rendered
    assert "Added tests: 1\n  test-c" in rendered
    assert "Removed tests: 1\n  test-b" in rendered
    assert "Changed test inputs: 1\n  test-a" in rendered


def test_render_diff_lists_association_changes_for_an_existing_test():
    previous = _baseline(
        test_fingerprints={"test-a": "old"},
        tests={
            "test-a": {
                "removed-metric": {"stable": True, "passed": True},
                "unchanged-metric": {"stable": True, "passed": True},
            }
        },
    )
    current = _baseline(
        test_fingerprints={"test-a": "new"},
        tests={
            "test-a": {
                "added-metric": {"stable": True, "passed": True},
                "unchanged-metric": {"stable": True, "passed": False},
            }
        },
    )

    rendered = render_diff(previous, current)

    assert "Added test/metric associations: 1\n  test-a: added-metric" in rendered
    assert "Removed test/metric associations: 1\n  test-a: removed-metric" in rendered
    assert re.search(r"stable_pass\s+stable_fail\s+1", rendered)
    assert "Changed test inputs: 1\n  test-a" in rendered


def test_render_diff_compares_legacy_baseline_with_native_evidence():
    previous = {
        "meta": {
            "corpus_count": 1,
            "corpus_sha256": "corpus",
            "case_fingerprints": {"test-a": "same"},
        },
        "gate": {"test-a": ["boolean-metric"]},
        "backlog": {},
        "flaky": {},
        "aggregate": {
            "per_check": {"boolean-metric": {"accuracy": 0.75}},
        },
    }
    current = _baseline(
        test_fingerprints={"test-a": "same"},
        tests={
            "test-a": {
                "boolean-metric": {"stable": True, "passed": False},
            },
        },
    )

    rendered = render_diff(previous, current)

    assert re.search(r"boolean-metric\s+0\.750\s+0\.000\s+-0\.750", rendered)
    assert re.search(r"stable_pass\s+stable_fail\s+1", rendered)
    assert "Added tests: 0" in rendered
    assert "Changed test inputs: 0" in rendered


def _git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )


def test_load_git_baseline_reads_the_committed_version(tmp_path):
    path = tmp_path / "data" / "baseline.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"version": "committed"}))
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(
        tmp_path,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-q",
        "-m",
        "baseline",
    )
    path.write_text(json.dumps({"version": "working"}))

    assert load_git_baseline(path=path, ref="HEAD") == {"version": "committed"}


def test_load_git_baseline_rejects_missing_ref(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text("{}")
    _git(tmp_path, "init", "-q")

    with pytest.raises(SystemExit):
        load_git_baseline(path=path, ref="missing")
