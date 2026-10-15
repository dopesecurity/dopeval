import json

import pytest
from dopeval.baseline import (
    baseline_aggregation,
    build_baseline,
    validate_environment,
    write_baseline,
)
from dopeval.metrics import (
    MetricDefinition,
    MetricObservation,
    MetricValueType,
    ObservationStatus,
)
from dopeval.run import aggregate_runs

BOOLEAN_METRIC = MetricDefinition(
    name="boolean-metric", value_type=MetricValueType.BOOLEAN
)
SCORE_METRIC = MetricDefinition(name="score-metric", value_type=MetricValueType.SCORE)


def _observation(metric, passed, score=None):
    return MetricObservation(
        metric=metric,
        status=ObservationStatus.MEASURED,
        passed=passed,
        score=score,
    )


def test_build_baseline_preserves_typed_approved_evidence():
    aggregation = aggregate_runs(
        [
            {
                "test-a": [
                    _observation(BOOLEAN_METRIC, True),
                    _observation(SCORE_METRIC, True, score=0.9),
                ]
            },
            {
                "test-a": [
                    _observation(BOOLEAN_METRIC, True),
                    _observation(SCORE_METRIC, False, score=0.3),
                ]
            },
            {
                "test-a": [
                    _observation(BOOLEAN_METRIC, True),
                    _observation(SCORE_METRIC, True, score=0.6),
                ]
            },
        ]
    )

    baseline = build_baseline(aggregation=aggregation, meta={"runs": 3})

    assert baseline == {
        "meta": {"runs": 3},
        "tests": {
            "test-a": {
                "boolean-metric": {"stable": True, "passed": True},
                "score-metric": {
                    "stable": False,
                    "passed": True,
                    "score": 0.6,
                },
            }
        },
    }


def test_build_baseline_rejects_metric_without_majority():
    aggregation = aggregate_runs(
        [
            {"test-a": [_observation(SCORE_METRIC, True, score=0.8)]},
            {"test-a": [_observation(SCORE_METRIC, False, score=0.6)]},
        ]
    )

    with pytest.raises(ValueError, match="score-metric.*no majority"):
        build_baseline(aggregation=aggregation, meta={"runs": 2})


def test_validate_environment_reports_drift():
    baseline = {
        "meta": {
            "source": "deepeval",
            "judge": "judge-model",
            "reasoning_effort": "low",
        }
    }
    meta = dict(baseline["meta"], judge="other-judge", reasoning_effort="high")

    assert validate_environment(baseline, meta) == ["judge", "reasoning_effort"]
    assert validate_environment(baseline, baseline["meta"]) == []


def test_write_baseline_leaves_no_partial_file_behind(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text("previous")

    write_baseline({"meta": {"runs": 3}}, path)

    assert json.loads(path.read_text())["meta"]["runs"] == 3
    assert list(tmp_path.iterdir()) == [path]


def test_baseline_aggregation_selects_tests_and_preserves_approved_evidence():
    baseline = {
        "tests": {
            "stable": {
                "boolean-metric": {"stable": True, "passed": True},
                "score-metric": {"stable": True, "passed": True, "score": 0.9},
            },
            "flaky": {
                "boolean-metric": {"stable": False, "passed": False},
                "score-metric": {"stable": False, "passed": False, "score": 0.6},
            },
            "excluded": {
                "boolean-metric": {"stable": True, "passed": True},
            },
        }
    }

    aggregation = baseline_aggregation(
        baseline=baseline,
        test_ids=["stable", "flaky"],
        metrics=(BOOLEAN_METRIC, SCORE_METRIC),
    )

    assert set(aggregation["tests"]) == {"stable", "flaky"}
    assert aggregation["tests"]["stable"]["metrics"]["boolean-metric"] == {
        "bucket": "stable_pass",
        "pass_rate": 1.0,
    }
    assert aggregation["tests"]["flaky"]["metrics"]["boolean-metric"] == {
        "bucket": "flaky",
        "pass_rate": 0.0,
    }
    assert aggregation["metrics"]["boolean-metric"]["pass_rate"] == 0.5
    assert aggregation["metrics"]["score-metric"]["mean_score"] == 0.75


def test_baseline_aggregation_score_matches_aggregated_runs_with_skips():
    skipped = MetricObservation(
        metric=SCORE_METRIC, status=ObservationStatus.SKIPPED, passed=None
    )
    runs = [
        {
            "test-a": [_observation(SCORE_METRIC, True, score=1.0)],
            "test-b": [_observation(SCORE_METRIC, False, score=0.0)],
        },
        {"test-a": [_observation(SCORE_METRIC, True, score=1.0)], "test-b": [skipped]},
        {"test-a": [_observation(SCORE_METRIC, True, score=1.0)], "test-b": [skipped]},
    ]
    aggregation = aggregate_runs(runs)

    projected = baseline_aggregation(
        baseline=build_baseline(aggregation=aggregation, meta={}),
        test_ids=["test-a", "test-b"],
        metrics=(SCORE_METRIC,),
    )

    assert aggregation["metrics"]["score-metric"]["mean_score"] == 0.5
    assert projected["metrics"]["score-metric"]["mean_score"] == 0.5


def test_baseline_aggregation_rejects_missing_test():
    with pytest.raises(ValueError, match=r"baseline is missing tests: \['missing'\]"):
        baseline_aggregation(
            baseline={"tests": {}},
            test_ids=["missing"],
            metrics=(BOOLEAN_METRIC,),
        )
