from dataclasses import replace

import pytest
from dopeval.gates import (
    BaselineFloor,
    GateScope,
    RegressionLimit,
    Threshold,
    evaluate_gates,
    render_gate_report,
)
from dopeval.metrics import (
    MetricDefinition,
    MetricObservation,
    MetricValueType,
    ObservationStatus,
    Outcome,
    deserialize_observation_run,
    serialize_observation_run,
)
from dopeval.run import aggregate_runs

BOOLEAN_METRIC = MetricDefinition(
    name="boolean-metric", value_type=MetricValueType.BOOLEAN
)
SCORE_METRIC = MetricDefinition(name="score-metric", value_type=MetricValueType.SCORE)


def _observation(metric, passed, score=None, status=ObservationStatus.MEASURED):
    return MetricObservation(
        metric=metric,
        status=status,
        passed=passed,
        score=score,
    )


@pytest.mark.parametrize("name", ["", " "], ids=["Empty", "Whitespace"])
def test_metric_definition_rejects_empty_name(name):
    with pytest.raises(ValueError, match="metric name must not be empty"):
        MetricDefinition(name=name, value_type=MetricValueType.BOOLEAN)


def test_observation_run_serialization_round_trip():
    run = {
        "test-a": [
            MetricObservation(
                metric=SCORE_METRIC,
                status=ObservationStatus.MEASURED,
                passed=True,
                score=0.8,
                threshold=0.7,
                reason="supported",
            )
        ]
    }

    serialized = serialize_observation_run(run=run)

    assert serialized == {
        "test-a": [
            {
                "metric": "score-metric",
                "status": "measured",
                "passed": True,
                "score": 0.8,
                "threshold": 0.7,
                "reason": "supported",
            }
        ]
    }
    assert deserialize_observation_run(serialized, metrics=(SCORE_METRIC,)) == run


def test_observation_run_deserialization_rejects_unknown_metric():
    serialized = {
        "test-a": [
            {
                "metric": "unknown",
                "status": "measured",
                "passed": True,
            }
        ]
    }

    with pytest.raises(ValueError, match=r"unknown serialized metrics: \['unknown'\]"):
        deserialize_observation_run(serialized, metrics=(BOOLEAN_METRIC,))


@pytest.mark.parametrize(
    ("observation", "message"),
    [
        (
            {
                "metric": BOOLEAN_METRIC,
                "status": ObservationStatus.MEASURED,
                "passed": None,
            },
            "measured observation requires passed",
        ),
        (
            {
                "metric": SCORE_METRIC,
                "status": ObservationStatus.MEASURED,
                "passed": True,
            },
            "measured score observation requires score",
        ),
        (
            {
                "metric": BOOLEAN_METRIC,
                "status": ObservationStatus.MEASURED,
                "passed": True,
                "score": 1.0,
            },
            "boolean observation must not include score",
        ),
        (
            {
                "metric": BOOLEAN_METRIC,
                "status": ObservationStatus.SKIPPED,
                "passed": False,
            },
            "unmeasured observation must not include an outcome",
        ),
    ],
    ids=[
        "Measured outcome is required",
        "Measured score is required",
        "Boolean score is rejected",
        "Skipped outcome is rejected",
    ],
)
def test_metric_observation_rejects_invalid_values(observation, message):
    with pytest.raises(ValueError, match=message):
        MetricObservation(**observation)


@pytest.mark.parametrize(
    ("gate_type", "values", "message"),
    [
        (Threshold, {"minimum": 1.1}, "threshold minimum must be between 0 and 1"),
        (
            BaselineFloor,
            {"tolerance": -0.1, "scope": GateScope.BASELINE_PINS},
            "baseline floor tolerance must be between 0 and 1",
        ),
        (
            RegressionLimit,
            {"max_regressions": -1},
            "regression limit max_regressions must not be negative",
        ),
    ],
    ids=["Threshold range", "Baseline floor range", "Negative regression limit"],
)
def test_gate_rejects_invalid_range(gate_type, values, message):
    with pytest.raises(ValueError, match=message):
        gate_type(**values)


@pytest.mark.parametrize(
    ("scores", "passed", "stable", "bucket"),
    [
        ([0.82, 0.76, 0.73], [True, True, True], True, "stable_pass"),
        ([0.82, 0.65, 0.74], [True, False, True], False, "flaky"),
        ([0.62, 0.68, 0.55], [False, False, False], True, "stable_fail"),
    ],
    ids=["Stable pass", "Unstable", "Backlog"],
)
def test_aggregate_score_observations(scores, passed, stable, bucket):
    runs = [
        {"test-a": [_observation(SCORE_METRIC, outcome, score=score)]}
        for score, outcome in zip(scores, passed, strict=True)
    ]

    aggregate = aggregate_runs(runs)["tests"]["test-a"]["metrics"]["score-metric"]

    assert aggregate == {
        "aggregation": "mean_score",
        "pass_count": sum(passed),
        "measured_count": 3,
        "pass_rate": sum(passed) / 3,
        "stable": stable,
        "bucket": bucket,
        "mean_score": sum(scores) / 3,
    }


def test_aggregate_runs_excludes_skipped_observations():
    aggregation = aggregate_runs(
        [
            {
                "mixed": [_observation(BOOLEAN_METRIC, True)],
                "skipped": [
                    _observation(
                        BOOLEAN_METRIC,
                        None,
                        status=ObservationStatus.SKIPPED,
                    )
                ],
            },
            {
                "mixed": [
                    _observation(
                        BOOLEAN_METRIC,
                        None,
                        status=ObservationStatus.SKIPPED,
                    )
                ],
                "skipped": [
                    _observation(
                        BOOLEAN_METRIC,
                        None,
                        status=ObservationStatus.SKIPPED,
                    )
                ],
            },
        ]
    )

    assert aggregation["tests"]["mixed"]["metrics"]["boolean-metric"] == {
        "aggregation": "boolean_summary",
        "pass_count": 1,
        "measured_count": 1,
        "pass_rate": 1.0,
        "stable": True,
        "bucket": "stable_pass",
    }
    assert aggregation["tests"]["skipped"]["metrics"]["boolean-metric"] == {
        "aggregation": "boolean_summary",
        "pass_count": 0,
        "measured_count": 0,
        "pass_rate": None,
        "stable": None,
        "bucket": None,
    }


def test_aggregate_rejects_errored_observation():
    observation = MetricObservation(
        metric=BOOLEAN_METRIC,
        status=ObservationStatus.ERROR,
        passed=None,
        reason="judge timed out",
    )

    with pytest.raises(
        ValueError,
        match="metric 'boolean-metric' observation failed: judge timed out",
    ):
        aggregate_runs([{"test-a": [observation]}])


def test_aggregate_runs_buckets_test_metric_pairs():
    runs = [
        {
            "test-a": [
                _observation(BOOLEAN_METRIC, True),
                _observation(SCORE_METRIC, True, score=0.8),
            ],
            "test-b": [_observation(BOOLEAN_METRIC, False)],
        },
        {
            "test-a": [
                _observation(BOOLEAN_METRIC, True),
                _observation(SCORE_METRIC, False, score=0.6),
            ],
            "test-b": [_observation(BOOLEAN_METRIC, False)],
        },
    ]

    aggregation = aggregate_runs(runs)

    assert aggregation["runs"] == 2
    assert aggregation["buckets"] == {
        "stable_pass": 1,
        "stable_fail": 1,
        "flaky": 1,
    }
    assert aggregation["tests"]["test-a"]["metrics"]["score-metric"][
        "mean_score"
    ] == pytest.approx(0.7)
    assert aggregation["metrics"]["boolean-metric"]["pass_rate"] == 0.5
    assert aggregation["metrics"]["score-metric"]["mean_score"] == pytest.approx(0.7)


def test_boolean_metric_aggregation_uses_each_tests_majority():
    runs = [
        {
            "test-a": [_observation(BOOLEAN_METRIC, True)],
            "test-b": [_observation(BOOLEAN_METRIC, True)],
        },
        {
            "test-a": [_observation(BOOLEAN_METRIC, True)],
            "test-b": [_observation(BOOLEAN_METRIC, True)],
        },
        {
            "test-a": [_observation(BOOLEAN_METRIC, False)],
            "test-b": [_observation(BOOLEAN_METRIC, False)],
        },
    ]

    aggregation = aggregate_runs(runs)

    assert aggregation["metrics"]["boolean-metric"]["pass_rate"] == 1.0


def test_boolean_metric_aggregation_rejects_tied_test_outcome():
    runs = [
        {"test-a": [_observation(BOOLEAN_METRIC, True)]},
        {"test-a": [_observation(BOOLEAN_METRIC, False)]},
    ]

    with pytest.raises(
        ValueError,
        match="test 'test-a' metric 'boolean-metric' has no majority",
    ):
        aggregate_runs(runs)


def test_aggregate_rejects_duplicate_metric_in_one_test_run():
    runs = [
        {
            "test-a": [
                _observation(BOOLEAN_METRIC, True),
                _observation(BOOLEAN_METRIC, False),
            ]
        }
    ]

    with pytest.raises(
        ValueError,
        match="test 'test-a' produced metric 'boolean-metric' more than once",
    ):
        aggregate_runs(runs)


@pytest.mark.parametrize(
    ("metric", "observations", "minimum", "actual", "passed"),
    [
        (
            BOOLEAN_METRIC,
            [_observation(BOOLEAN_METRIC, True), _observation(BOOLEAN_METRIC, False)],
            0.6,
            0.5,
            False,
        ),
        (
            SCORE_METRIC,
            [
                _observation(SCORE_METRIC, True, score=0.9),
                _observation(SCORE_METRIC, False, score=0.6),
            ],
            0.7,
            0.75,
            True,
        ),
    ],
    ids=["Boolean pass rate", "Score mean"],
)
def test_threshold_uses_metric_aggregate(metric, observations, minimum, actual, passed):
    aggregation = aggregate_runs(
        [
            {
                "test-a": [observations[0]],
                "test-b": [observations[1]],
            }
        ]
    )
    metrics = (replace(metric, gates=(Threshold(minimum=minimum),)),)

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
    )

    assert report["results"][0]["actual"] == pytest.approx(actual)
    assert report["results"][0]["passed"] is passed
    assert report["ok"] is passed


@pytest.mark.parametrize(
    ("current_passes", "passed"),
    [(7, True), (6, False)],
    ids=["At floor", "Below floor"],
)
def test_baseline_floor_allows_configured_regression(current_passes, passed):
    baseline = aggregate_runs(
        [
            {
                f"test-{index}": [_observation(BOOLEAN_METRIC, index < 8)]
                for index in range(10)
            }
        ]
    )
    aggregation = aggregate_runs(
        [
            {
                f"test-{index}": [_observation(BOOLEAN_METRIC, index < current_passes)]
                for index in range(10)
            }
        ]
    )
    metrics = (replace(BOOLEAN_METRIC, gates=(BaselineFloor(tolerance=0.1),)),)

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
        baseline=baseline,
    )

    assert report["results"][0]["minimum"] == pytest.approx(0.7)
    assert report["results"][0]["passed"] is passed
    assert report["ok"] is passed


@pytest.mark.parametrize(
    ("current", "regressed_tests", "passed"),
    [
        ({"test-a": True, "test-b": True, "test-c": False}, [], True),
        ({"test-a": False, "test-b": True, "test-c": True}, ["test-a"], True),
        (
            {"test-a": False, "test-b": False, "test-c": True},
            ["test-a", "test-b"],
            False,
        ),
        ({"test-a": True}, ["test-b"], True),
    ],
    ids=[
        "No regressions",
        "Improvement does not offset regression",
        "Too many regressions",
        "Baseline pass not measured now counts as regression",
    ],
)
def test_regression_limit_counts_tests_that_passed_in_baseline_and_now_fail(
    current, regressed_tests, passed
):
    baseline = aggregate_runs(
        [
            {
                "test-a": [_observation(BOOLEAN_METRIC, True)],
                "test-b": [_observation(BOOLEAN_METRIC, True)],
                "test-c": [_observation(BOOLEAN_METRIC, False)],
            }
        ]
    )
    aggregation = aggregate_runs(
        [
            {
                test_id: [_observation(BOOLEAN_METRIC, outcome)]
                for test_id, outcome in current.items()
            }
        ]
    )
    metrics = (replace(BOOLEAN_METRIC, gates=(RegressionLimit(max_regressions=1),)),)

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
        baseline=baseline,
    )

    assert report["results"] == [
        {
            "gate": "regression_limit",
            "metric": "boolean-metric",
            "scope": "metric",
            "test": None,
            "actual": len(regressed_tests),
            "maximum": 1,
            "regressed_tests": regressed_tests,
            "passed": passed,
        }
    ]
    assert report["ok"] is passed


def test_regression_limit_requires_baseline_data():
    aggregation = aggregate_runs([{"test-a": [_observation(BOOLEAN_METRIC, True)]}])
    metrics = (replace(BOOLEAN_METRIC, gates=(RegressionLimit(max_regressions=0),)),)

    with pytest.raises(
        ValueError,
        match="regression limit for metric 'boolean-metric' requires a baseline",
    ):
        evaluate_gates(aggregation=aggregation, metrics=metrics)


def test_render_gate_report_lists_regressed_tests():
    result = {
        "ok": False,
        "results": [
            {
                "gate": "regression_limit",
                "metric": "boolean-metric",
                "scope": "metric",
                "test": None,
                "actual": 2,
                "maximum": 1,
                "regressed_tests": ["test-a", "test-b"],
                "passed": False,
            }
        ],
        "report_only_metrics": [],
    }

    assert render_gate_report(result=result, title="holdout gate") == (
        "=== holdout gate ===\n"
        "  FAIL regression_limit metric=boolean-metric regressions=2 maximum=1 "
        "tests=test-a, test-b\n"
        "gate: FAILED"
    )


def test_render_gate_report_marks_unmeasured_value():
    result = {
        "ok": False,
        "results": [
            {
                "gate": "threshold",
                "metric": "boolean-metric",
                "scope": "baseline_pins",
                "test": "test-a",
                "actual": None,
                "minimum": 0.5,
                "passed": False,
            }
        ],
        "report_only_metrics": [],
    }

    assert render_gate_report(result=result, title="holdout gate") == (
        "=== holdout gate ===\n"
        "  FAIL threshold metric=boolean-metric test=test-a "
        "actual=unmeasured minimum=0.500\n"
        "gate: FAILED"
    )


def test_baseline_pin_scope_gates_only_stable_baseline_passes():
    baseline = aggregate_runs(
        [
            {
                "pinned-test": [_observation(BOOLEAN_METRIC, True)],
                "backlog-test": [_observation(BOOLEAN_METRIC, False)],
            }
        ]
    )
    aggregation = aggregate_runs(
        [
            {
                "pinned-test": [_observation(BOOLEAN_METRIC, False)],
                "backlog-test": [_observation(BOOLEAN_METRIC, False)],
            }
        ]
    )
    metrics = (
        replace(
            BOOLEAN_METRIC,
            gates=(Threshold(minimum=0.5, scope=GateScope.BASELINE_PINS),),
        ),
    )

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
        baseline=baseline,
    )

    assert [result["test"] for result in report["results"]] == ["pinned-test"]
    assert report["results"][0]["passed"] is False
    assert report["ok"] is False


@pytest.mark.parametrize(
    ("gate_type", "values", "current"),
    [
        (
            Threshold,
            {"minimum": 0.5},
            {"other-test": [_observation(BOOLEAN_METRIC, True)]},
        ),
        (
            Threshold,
            {"minimum": 0.5},
            {"pinned-test": [_observation(SCORE_METRIC, True, score=0.8)]},
        ),
        (
            Threshold,
            {"minimum": 0.5},
            {
                "pinned-test": [
                    _observation(BOOLEAN_METRIC, None, status=ObservationStatus.SKIPPED)
                ]
            },
        ),
        (
            BaselineFloor,
            {"tolerance": 0.1},
            {"other-test": [_observation(BOOLEAN_METRIC, True)]},
        ),
    ],
    ids=[
        "Pinned test missing from run",
        "Pinned test no longer reports metric",
        "Pinned test skipped",
        "Baseline floor pinned test missing from run",
    ],
)
def test_baseline_pin_without_current_measurement_fails(gate_type, values, current):
    baseline = aggregate_runs([{"pinned-test": [_observation(BOOLEAN_METRIC, True)]}])
    metrics = (
        replace(
            BOOLEAN_METRIC, gates=(gate_type(scope=GateScope.BASELINE_PINS, **values),)
        ),
    )

    report = evaluate_gates(
        aggregation=aggregate_runs([current]),
        metrics=metrics,
        baseline=baseline,
    )

    assert report["results"][0]["test"] == "pinned-test"
    assert report["results"][0]["actual"] is None
    assert report["results"][0]["passed"] is False
    assert report["ok"] is False


def test_evaluate_gates_reports_metrics_without_gates():
    aggregation = aggregate_runs(
        [
            {
                "test-a": [
                    _observation(BOOLEAN_METRIC, True),
                    _observation(SCORE_METRIC, True, score=0.8),
                ]
            }
        ]
    )
    metrics = (replace(BOOLEAN_METRIC, gates=(Threshold(minimum=1.0),)), SCORE_METRIC)

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
    )

    assert [result["metric"] for result in report["results"]] == ["boolean-metric"]
    assert report["report_only_metrics"] == ["score-metric"]
    assert report["ok"] is True


def test_gate_fails_metric_without_measured_observations():
    aggregation = aggregate_runs(
        [
            {
                "test-a": [
                    _observation(
                        BOOLEAN_METRIC,
                        None,
                        status=ObservationStatus.SKIPPED,
                    )
                ]
            }
        ]
    )
    metrics = (replace(BOOLEAN_METRIC, gates=(Threshold(minimum=0.5),)),)

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
    )

    assert report["results"][0]["actual"] is None
    assert report["results"][0]["passed"] is False
    assert report["ok"] is False


def test_baseline_floor_rejects_baseline_without_measured_observations():
    baseline = aggregate_runs(
        [
            {
                "test-a": [
                    _observation(BOOLEAN_METRIC, None, status=ObservationStatus.SKIPPED)
                ]
            }
        ]
    )
    aggregation = aggregate_runs([{"test-a": [_observation(BOOLEAN_METRIC, True)]}])
    metrics = (replace(BOOLEAN_METRIC, gates=(BaselineFloor(tolerance=0.1),)),)

    with pytest.raises(
        ValueError,
        match="baseline has no measured observations for metric 'boolean-metric'",
    ):
        evaluate_gates(
            aggregation=aggregation,
            metrics=metrics,
            baseline=baseline,
        )


def test_baseline_floor_requires_baseline_data():
    aggregation = aggregate_runs([{"test-a": [_observation(BOOLEAN_METRIC, True)]}])
    metrics = (replace(BOOLEAN_METRIC, gates=(BaselineFloor(tolerance=0.1),)),)

    with pytest.raises(
        ValueError,
        match="baseline floor for metric 'boolean-metric' requires a baseline",
    ):
        evaluate_gates(
            aggregation=aggregation,
            metrics=metrics,
        )


def test_baseline_pin_gate_without_pins_checks_nothing():
    baseline = aggregate_runs([{"test-a": [_observation(BOOLEAN_METRIC, False)]}])
    aggregation = aggregate_runs([{"test-a": [_observation(BOOLEAN_METRIC, False)]}])
    metrics = (
        replace(
            BOOLEAN_METRIC,
            gates=(Threshold(minimum=0.5, scope=GateScope.BASELINE_PINS),),
        ),
    )

    report = evaluate_gates(
        aggregation=aggregation,
        metrics=metrics,
        baseline=baseline,
    )

    assert report["results"] == []
    assert report["ok"] is True


def test_namespaced_metric_calls_directly_without_an_evaluation_context():
    import dopeval

    @dopeval.metric()
    def exact_match(result: str, *, expected: str) -> bool:
        return result == expected

    assert exact_match("Paris", expected="Paris") is True
    assert exact_match.id == "exact_match"
    assert exact_match.definition.value_type is MetricValueType.BOOLEAN


def test_namespaced_metric_records_boolean_score_and_outcome_observations():
    from types import SimpleNamespace

    import dopeval
    from dopeval.context import EvaluationContext, ExecutionRecord, evaluation_context

    @dopeval.metric(id="exact")
    def exact_match(result: str, *, expected: str) -> Outcome[bool]:
        return Outcome(result == expected, "compared")

    @dopeval.metric(threshold=0.8)
    def similarity(result: str, *, expected: str) -> float:
        return 0.9 if result == expected else 0.0

    context = EvaluationContext(test=SimpleNamespace(id="france"))
    context.execution = ExecutionRecord("lookup", {"country": "France"}, "Paris")
    with evaluation_context(context):
        assert exact_match("Paris", expected="Paris") is None
        assert similarity("Paris", expected="Paris") is None

    assert [call.metric for call in context.measurements] == ["exact", "similarity"]
    assert [observation.passed for observation in context.observations] == [True, True]
    assert context.observations[0].reason == "compared"
    assert context.observations[1].score == 0.9
    assert context.observations[1].threshold == 0.8


def test_namespaced_metric_turns_calculation_failure_into_error_observation():
    from types import SimpleNamespace

    import dopeval
    from dopeval.context import EvaluationContext, ExecutionRecord, evaluation_context

    @dopeval.metric()
    def broken(result: str) -> bool:
        raise RuntimeError(result)

    context = EvaluationContext(test=SimpleNamespace(id="france"))
    context.execution = ExecutionRecord("lookup", {}, "Paris")
    with evaluation_context(context):
        broken("Paris")

    assert context.observations == [
        MetricObservation(
            metric=broken.definition,
            status=ObservationStatus.ERROR,
            passed=None,
            reason="RuntimeError: Paris",
        )
    ]


def test_namespaced_metric_enforces_execution_order_and_unique_ids():
    from types import SimpleNamespace

    import dopeval
    from dopeval.context import EvaluationContext, ExecutionRecord, evaluation_context

    @dopeval.metric()
    def known_answer(result: str) -> bool:
        return result != "unknown"

    context = EvaluationContext(test=SimpleNamespace(id="france"))
    with (
        evaluation_context(context),
        pytest.raises(RuntimeError, match="execute before"),
    ):
        known_answer("Paris")

    context.execution = ExecutionRecord("lookup", {}, "Paris")
    with evaluation_context(context):
        known_answer("Paris")
        with pytest.raises(RuntimeError, match="more than once"):
            known_answer("Paris")


def test_namespaced_metric_rejects_invalid_signatures_and_thresholds():
    import dopeval

    def positional_expectation(result: str, expected: str) -> bool:
        return result == expected

    def wrong_first(value: str) -> bool:
        return bool(value)

    def score(result: str) -> float:
        return float(len(result))

    with pytest.raises(TypeError, match="keyword-only"):
        dopeval.metric()(positional_expectation)
    with pytest.raises(TypeError, match="take result first"):
        dopeval.metric()(wrong_first)
    with pytest.raises(ValueError, match="score metrics need a threshold"):
        dopeval.metric()(score)


def test_namespaced_metric_rejects_regression_limit_for_score_metric():
    import dopeval

    with pytest.raises(
        ValueError, match="RegressionLimit is only valid for boolean metrics"
    ):

        @dopeval.metric(gates=(RegressionLimit(max_regressions=0),), threshold=0.8)
        def similarity(result: str) -> float:
            return float(len(result))


def test_namespaced_metric_allows_regression_limit_for_boolean_metric():
    import dopeval

    gate = RegressionLimit(max_regressions=0)

    @dopeval.metric(gates=(gate,))
    def known_answer(result: str) -> bool:
        return result != "unknown"

    assert known_answer("Paris") is True
    assert known_answer.definition.gates == (gate,)


def test_namespaced_batch_metric_builds_requests_directly_and_queues_them():
    from dataclasses import dataclass
    from types import SimpleNamespace

    import dopeval
    from dopeval.context import EvaluationContext, ExecutionRecord, evaluation_context

    @dataclass(frozen=True)
    class Request:
        result: str
        reference: str

    def evaluate(requests: list[Request]) -> list[bool]:
        return [request.result == request.reference for request in requests]

    @dopeval.batch_metric(evaluate=evaluate)
    def correctness(result: str, *, reference: str) -> Request:
        return Request(result, reference)

    assert correctness("Paris", reference="Paris") == Request("Paris", "Paris")

    context = EvaluationContext(test=SimpleNamespace(id="france"))
    context.execution = ExecutionRecord("lookup", {}, "Paris")
    with evaluation_context(context):
        assert correctness("Paris", reference="Paris") is None

    [queued] = context.batch_queues[correctness]
    assert queued.test_id == "france"
    assert queued.request == Request("Paris", "Paris")
    assert context.measurements[0].arguments == {"reference": "Paris"}


def test_namespaced_batch_metric_rejects_regression_limit_for_score_metric():
    import dopeval

    def evaluate(requests: list[str]) -> list[float]:
        return [float(len(request)) for request in requests]

    with pytest.raises(
        ValueError, match="RegressionLimit is only valid for boolean metrics"
    ):

        @dopeval.batch_metric(
            evaluate=evaluate,
            gates=(RegressionLimit(max_regressions=0),),
            threshold=0.8,
        )
        def similarity(result: str) -> str:
            return result


def test_namespaced_batch_metric_allows_regression_limit_for_boolean_metric():
    import dopeval

    gate = RegressionLimit(max_regressions=0)

    def evaluate(requests: list[str]) -> list[bool]:
        return [request != "unknown" for request in requests]

    @dopeval.batch_metric(evaluate=evaluate, gates=(gate,))
    def known_answer(result: str) -> str:
        return result

    assert known_answer("Paris") == "Paris"
    assert known_answer.definition.gates == (gate,)
