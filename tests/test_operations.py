import hashlib
import json
from dataclasses import replace

import pytest
from dopeval.baseline import build_baseline_for_runs, render_baseline_report
from dopeval.flows import gate_runs
from dopeval.gates import BaselineFloor, GateScope, Threshold, render_gate_report
from dopeval.metrics import (
    MetricDefinition,
    MetricObservation,
    MetricValueType,
    ObservationStatus,
)
from dopeval.run import EvaluationRun, execute_repeated_runs, shared_run_environment
from dopeval.suites import RunEnvironment

BOOLEAN_METRIC = MetricDefinition(name="boolean", value_type=MetricValueType.BOOLEAN)
METRICS = (BOOLEAN_METRIC,)


def _evaluation_run(*, test_ids=("test-a",), judge=None, effort="low"):
    observations = {
        test_id: [
            MetricObservation(
                metric=BOOLEAN_METRIC,
                status=ObservationStatus.MEASURED,
                passed=True,
            )
        ]
        for test_id in test_ids
    }
    return EvaluationRun(
        observations=observations,
        environment=RunEnvironment(
            judge=judge, model="model-x", reasoning_effort=effort
        ),
        test_fingerprints={test_id: f"fingerprint-{test_id}" for test_id in test_ids},
    )


def test_shared_run_environment_rejects_different_model_configurations():
    runs = [_evaluation_run(effort="low"), _evaluation_run(effort="high")]

    with pytest.raises(SystemExit, match="disagree"):
        shared_run_environment(runs=runs)


def test_execute_repeated_runs_rejects_non_positive_count():
    with pytest.raises(ValueError, match="run count must be positive"):
        execute_repeated_runs(
            run_once=_evaluation_run,
            run_count=0,
            label_prefix="invalid",
        )


def test_build_baseline_for_runs_uses_run_count_and_shared_environment():
    test_fingerprints = {"test-a": "trace-a", "test-b": "trace-b"}
    prompt = ["system prompt", "schema"]
    passes = (True, False, True)
    runs = [
        EvaluationRun(
            observations={
                "test-a": [
                    MetricObservation(
                        metric=BOOLEAN_METRIC,
                        status=ObservationStatus.MEASURED,
                        passed=passed,
                    )
                ],
                "test-b": [
                    MetricObservation(
                        metric=BOOLEAN_METRIC,
                        status=ObservationStatus.MEASURED,
                        passed=True,
                    )
                ],
            },
            environment=RunEnvironment(
                judge=judge, model="model-z", reasoning_effort="high"
            ),
            test_fingerprints=test_fingerprints,
        )
        for passed, judge in zip(passes, (None, "judge-y", "judge-z"), strict=True)
    ]

    aggregation, baseline = build_baseline_for_runs(
        runs=runs,
        fingerprint=prompt,
        source="test-source",
    )

    meta = baseline["meta"]
    expected_prompt_hash = hashlib.sha256(
        json.dumps(prompt, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert (meta["runs"], meta["judge"], meta["model"], meta["reasoning_effort"]) == (
        3,
        "judge-y",
        "model-z",
        "high",
    )
    assert meta["source"] == "test-source"
    assert meta["prompt_sha256"] == expected_prompt_hash
    assert meta["corpus_count"] == 2
    assert set(meta["test_fingerprints"]) == {"test-a", "test-b"}
    assert aggregation["tests"]["test-a"]["metrics"]["boolean"]["pass_count"] == 2
    assert baseline["tests"]["test-a"]["boolean"] == {
        "stable": False,
        "passed": True,
    }


def test_build_baseline_for_runs_rejects_different_tests_between_runs():
    with pytest.raises(ValueError, match=r"baseline run 2 has different tests"):
        build_baseline_for_runs(
            runs=[
                _evaluation_run(test_ids=("test-a", "test-b")),
                _evaluation_run(test_ids=("test-a",)),
            ],
            fingerprint=["prompt"],
            source="test-source",
        )


def test_build_baseline_for_runs_rejects_changed_test_fingerprint():
    changed = replace(
        _evaluation_run(test_ids=("test-a",)),
        test_fingerprints={"test-a": "changed"},
    )
    with pytest.raises(ValueError, match="produced different test fingerprints"):
        build_baseline_for_runs(
            runs=[_evaluation_run(test_ids=("test-a",)), changed],
            fingerprint=["prompt"],
            source="test-source",
        )


def test_render_baseline_report_lists_backlog_and_flaky_pairs_in_sorted_order():
    aggregation = {"buckets": {"stable_pass": 1, "stable_fail": 3, "flaky": 2}}
    baseline = {
        "tests": {
            "test-z": {
                "metric-z": {"stable": False, "passed": True},
                "metric-a": {"stable": True, "passed": False},
            },
            "test-a": {
                "metric-z": {"stable": True, "passed": False},
                "metric-a": {"stable": True, "passed": True},
                "metric-m": {"stable": True, "passed": False},
                "metric-b": {"stable": False, "passed": False},
            },
        }
    }

    report = render_baseline_report(aggregation=aggregation, baseline=baseline)

    assert report == (
        "test/metric pairs: gate=1 backlog=3 flaky=2\n"
        "  backlog: test-a: metric-m, metric-z\n"
        "  backlog: test-z: metric-a\n"
        "  flaky: test-a: metric-b\n"
        "  flaky: test-z: metric-z"
    )


def test_gate_runs_projects_only_selected_tests():
    meta = {
        "source": "deepeval",
        "prompt_sha256": "prompt",
        "corpus_sha256": "corpus",
        "judge": None,
        "model": "model-x",
        "reasoning_effort": "low",
    }
    baseline = {
        "meta": meta,
        "tests": {
            "included": {"boolean": {"stable": True, "passed": True}},
            "excluded": {"boolean": {"stable": True, "passed": True}},
        },
    }
    metrics = (
        replace(
            BOOLEAN_METRIC,
            gates=(Threshold(minimum=1.0, scope=GateScope.BASELINE_PINS),),
        ),
    )

    result = gate_runs(
        runs=[_evaluation_run(test_ids=("included",))],
        baseline=baseline,
        test_ids=["included"],
        metrics=metrics,
    )

    assert result["ok"] is True
    assert [gate["test"] for gate in result["results"]] == ["included"]


def test_gate_runs_rejects_run_missing_selected_test():
    baseline = {
        "meta": {},
        "tests": {
            "test-a": {"boolean": {"stable": True, "passed": True}},
            "test-b": {"boolean": {"stable": True, "passed": True}},
        },
    }
    metrics = (replace(BOOLEAN_METRIC, gates=(Threshold(minimum=1.0),)),)

    with pytest.raises(
        ValueError,
        match=r"gate run 2 is missing tests: \['test-b'\]",
    ):
        gate_runs(
            runs=[
                _evaluation_run(test_ids=("test-a", "test-b")),
                _evaluation_run(test_ids=("test-a",)),
                _evaluation_run(test_ids=("test-a", "test-b")),
            ],
            baseline=baseline,
            test_ids=["test-a", "test-b"],
            metrics=metrics,
        )


def test_gate_runs_filters_stale_baseline_metrics_per_current_test():
    baseline = {
        "meta": {},
        "tests": {
            "test-a": {"boolean": {"stable": True, "passed": True}},
            "test-b": {"boolean": {"stable": True, "passed": True}},
        },
    }
    metrics = (
        replace(
            BOOLEAN_METRIC,
            gates=(Threshold(minimum=1.0, scope=GateScope.BASELINE_PINS),),
        ),
    )
    run = _evaluation_run(test_ids=("test-a", "test-b"))
    run.observations["test-b"] = []

    result = gate_runs(
        runs=[run],
        baseline=baseline,
        test_ids=["test-a", "test-b"],
        metrics=metrics,
    )

    assert result["ok"] is True
    assert [gate["test"] for gate in result["results"]] == ["test-a"]


def test_gate_runs_ignores_observations_outside_selected_tests():
    baseline = {
        "meta": {},
        "tests": {
            "eval-test": {"boolean": {"stable": True, "passed": True}},
            "holdout-test": {"boolean": {"stable": True, "passed": True}},
        },
    }
    metrics = (replace(BOOLEAN_METRIC, gates=(Threshold(minimum=0.5),)),)
    run = _evaluation_run(test_ids=("eval-test", "holdout-test"))
    run.observations["eval-test"][0] = MetricObservation(
        metric=BOOLEAN_METRIC,
        status=ObservationStatus.MEASURED,
        passed=False,
    )

    result = gate_runs(
        runs=[run],
        baseline=baseline,
        test_ids=["eval-test"],
        metrics=metrics,
    )

    assert result["results"][0]["actual"] == 0.0
    assert result["ok"] is False


def _run_with_outcomes(passed_by_test):
    return EvaluationRun(
        observations={
            test_id: [
                MetricObservation(
                    metric=BOOLEAN_METRIC,
                    status=ObservationStatus.MEASURED,
                    passed=passed,
                )
            ]
            for test_id, passed in passed_by_test.items()
        },
        environment=RunEnvironment(),
    )


@pytest.mark.parametrize(
    ("test_ids", "new_outcomes", "ok", "new_results"),
    [
        (
            ["known", "new"],
            (True, False, True),
            True,
            [("new", 2 / 3, True)],
        ),
        (
            ["known", "new"],
            (False, True, False),
            False,
            [("new", 1 / 3, False)],
        ),
        (["new"], (True, True, False), True, [("new", 2 / 3, True)]),
    ],
    ids=[
        "New test passing by majority passes",
        "New test failing by majority fails",
        "Only new tests skip baseline gates",
    ],
)
def test_gate_runs_requires_tests_missing_from_baseline_to_pass_by_majority(
    test_ids, new_outcomes, ok, new_results
):
    baseline = {
        "meta": {},
        "tests": {"known": {"boolean": {"stable": True, "passed": True}}},
    }
    metrics = (replace(BOOLEAN_METRIC, gates=(Threshold(minimum=1.0),)),)

    result = gate_runs(
        runs=[
            _run_with_outcomes({"known": True, "new": passed})
            for passed in new_outcomes
        ],
        baseline=baseline,
        test_ids=test_ids,
        metrics=metrics,
    )

    assert result["ok"] is ok
    assert result["new_tests"] == ["new"]
    assert [
        (gate["test"], gate["actual"], gate["passed"])
        for gate in result["results"]
        if gate["gate"] == "new_test"
    ] == new_results


@pytest.mark.parametrize(
    "gate",
    [Threshold(minimum=1.0), BaselineFloor(tolerance=0.1)],
    ids=["Aggregate threshold", "Aggregate baseline floor"],
)
def test_gate_runs_does_not_apply_new_only_metric_gates_to_known_tests(gate):
    new_only_metric = replace(BOOLEAN_METRIC, name="new-only", gates=(gate,))
    baseline = {
        "meta": {},
        "tests": {"known": {"boolean": {"stable": True, "passed": True}}},
    }
    runs = []
    for _ in range(3):
        run = _run_with_outcomes({"known": True})
        run.observations["new"] = [
            MetricObservation(
                metric=new_only_metric,
                status=ObservationStatus.MEASURED,
                passed=True,
            )
        ]
        runs.append(run)

    result = gate_runs(
        runs=runs,
        baseline=baseline,
        test_ids=["known", "new"],
        metrics=(BOOLEAN_METRIC, new_only_metric),
    )

    assert result["ok"] is True
    assert result["results"] == [
        {
            "gate": "new_test",
            "metric": "new-only",
            "scope": "new_test",
            "test": "new",
            "actual": 1.0,
            "minimum": 0.5,
            "passed": True,
        }
    ]
    assert result["report_only_metrics"] == ["boolean"]


@pytest.mark.parametrize(
    "test_ids",
    [["new"], ["known", "new"]],
    ids=["Only new tests", "Known and new tests"],
)
def test_gate_runs_reports_ungated_metrics_from_every_selected_test(test_ids):
    baseline = {
        "meta": {},
        "tests": {"known": {"boolean": {"stable": True, "passed": True}}},
    }

    result = gate_runs(
        runs=[_run_with_outcomes({"known": True, "new": True})],
        baseline=baseline,
        test_ids=test_ids,
        metrics=METRICS,
    )

    assert (result["ok"], result["results"], result["report_only_metrics"]) == (
        True,
        [],
        ["boolean"],
    )


def test_render_gate_report_includes_failures_and_report_only_metrics():
    result = {
        "ok": False,
        "results": [
            {
                "gate": "threshold",
                "metric": "boolean",
                "test": None,
                "actual": 0.5,
                "minimum": 2 / 3,
                "passed": False,
            },
            {
                "gate": "baseline_floor",
                "metric": "boolean",
                "test": "test-a",
                "actual": 1 / 3,
                "minimum": 0.75,
                "passed": False,
            },
            {
                "gate": "threshold",
                "metric": "boolean",
                "test": "test-b",
                "actual": 1.0,
                "minimum": 1.0,
                "passed": True,
            },
            {
                "gate": "new_test",
                "metric": "boolean",
                "test": "test-new",
                "actual": 1 / 3,
                "minimum": 0.5,
                "passed": False,
            },
        ],
        "report_only_metrics": ["det:tools", "judge:correctness"],
        "new_tests": ["test-new", "test-other"],
    }

    report = render_gate_report(result=result, title="holdout gate")

    assert report == (
        "=== holdout gate ===\n"
        "  NEW tests must pass by majority: test-new, test-other\n"
        "  FAIL threshold metric=boolean actual=0.500 minimum=0.667\n"
        "  FAIL baseline_floor metric=boolean test=test-a actual=0.333 minimum=0.750\n"
        "  FAIL new_test metric=boolean test=test-new actual=0.333 minimum=0.500\n"
        "  REPORT metric=det:tools\n"
        "  REPORT metric=judge:correctness\n"
        "gate: FAILED"
    )
