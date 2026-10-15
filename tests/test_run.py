from __future__ import annotations

from dataclasses import dataclass

import dopeval
import pytest
from dopeval.context import ExecutionRecord, MeasurementCall, active_context
from dopeval.metrics import ObservationStatus
from dopeval.run import RunTiming, run_tests


@dataclass(frozen=True)
class BatchRequest:
    answer: str
    expected: str


@dopeval.execution
def lookup(*, country: str) -> str:
    return {"France": "Paris", "Japan": "Tokyo"}[country]


@dopeval.metric()
def exact_match(result: str, *, expected: str) -> bool:
    return result == expected


def test_run_records_execution_measurements_observations_and_fingerprint():
    @dopeval.test
    def france() -> None:
        result = lookup(country="France")
        exact_match(result, expected="Paris")

    run = run_tests(tests=(france,))

    assert run.executions == {
        "france": ExecutionRecord("lookup", {"country": "France"}, "Paris")
    }
    assert run.measurements == {
        "france": (MeasurementCall("exact_match", {"expected": "Paris"}),)
    }
    assert run.observations["france"][0].passed is True
    assert len(run.test_fingerprints["france"]) == 64


def test_run_records_framework_phase_and_batch_metric_timings():
    readings = iter((0.0, 1.0, 4.0, 5.0, 8.0, 10.0))

    def evaluate(requests: list[str]) -> list[bool]:
        return [request == "Paris" for request in requests]

    @dopeval.batch_metric(evaluate=evaluate, id="judge:capital")
    def judged(result: str) -> str:
        return result

    @dopeval.test
    def france() -> None:
        result = lookup(country="France")
        exact_match(result, expected="Paris")
        judged(result)

    run = run_tests(tests=(france,), monotonic=lambda: next(readings))

    assert run.timing == RunTiming(
        mode="live",
        total_duration_seconds=10.0,
        test_phase_duration_seconds=3.0,
        batch_metric_durations_seconds={"judge:capital": 3.0},
    )


def test_replay_timing_describes_remeasurement_not_original_execution():
    @dopeval.test
    def france() -> None:
        exact_match(lookup(country="France"), expected="Paris")

    live = run_tests(tests=(france,))
    readings = iter((10.0, 11.0, 13.0, 15.0))

    replay = run_tests(
        tests=(france,),
        replay_artifact=_artifact_for(live),
        monotonic=lambda: next(readings),
    )

    assert replay.timing == RunTiming(
        mode="replay",
        total_duration_seconds=5.0,
        test_phase_duration_seconds=2.0,
        batch_metric_durations_seconds={},
    )


def test_ordinary_metric_defaults_are_canonical_in_measurement_trace():
    state = {"explicit": False}

    @dopeval.metric()
    def matches_default(result: str, *, expected: str = "Paris") -> bool:
        return result == expected

    @dopeval.test
    def france() -> None:
        result = lookup(country="France")
        if state["explicit"]:
            matches_default(result, expected="Paris")
        else:
            matches_default(result)

    omitted = run_tests(tests=(france,))
    state["explicit"] = True
    explicit = run_tests(tests=(france,))

    expected_trace = (MeasurementCall("matches_default", {"expected": "Paris"}),)
    assert omitted.measurements["france"] == expected_trace
    assert explicit.measurements["france"] == expected_trace
    assert omitted.test_fingerprints == explicit.test_fingerprints


def test_batch_metric_defaults_are_canonical_in_measurement_trace():
    state = {"explicit": False}

    def evaluate(requests: list[BatchRequest]) -> list[bool]:
        return [request.answer == request.expected for request in requests]

    @dopeval.batch_metric(evaluate=evaluate)
    def judged_default(result: str, *, expected: str = "Paris") -> BatchRequest:
        return BatchRequest(result, expected)

    @dopeval.test
    def france() -> None:
        result = lookup(country="France")
        if state["explicit"]:
            judged_default(result, expected="Paris")
        else:
            judged_default(result)

    omitted = run_tests(tests=(france,))
    state["explicit"] = True
    explicit = run_tests(tests=(france,))

    expected_trace = (MeasurementCall("judged_default", {"expected": "Paris"}),)
    assert omitted.measurements["france"] == expected_trace
    assert explicit.measurements["france"] == expected_trace
    assert omitted.test_fingerprints == explicit.test_fingerprints


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (lambda: None, "exactly one execution"),
        (lambda: lookup(country="France"), "at least one metric"),
    ],
    ids=["missing execution", "missing metric"],
)
def test_run_rejects_missing_lifecycle_calls(body, message):
    def implementation() -> None:
        body()

    evaluated = dopeval.test(implementation)

    with pytest.raises(RuntimeError, match=message):
        run_tests(tests=(evaluated,))
    assert active_context() is None


def test_run_rejects_metrics_before_execution_and_repeated_execution():
    @dopeval.test
    def before() -> None:
        exact_match("Paris", expected="Paris")

    @dopeval.test
    def repeated() -> None:
        result = lookup(country="France")
        lookup(country="Japan")
        exact_match(result, expected="Paris")

    with pytest.raises(RuntimeError, match="execute before"):
        run_tests(tests=(before,))
    with pytest.raises(RuntimeError, match="exactly one execution"):
        run_tests(tests=(repeated,))


def test_run_rejects_duplicate_metric_ids_and_test_ids():
    @dopeval.metric(id="same")
    def first(result: str) -> bool:
        return bool(result)

    @dopeval.metric(id="same")
    def second(result: str) -> bool:
        return bool(result)

    @dopeval.test
    def duplicate_metric() -> None:
        result = lookup(country="France")
        first(result)
        second(result)

    with pytest.raises(RuntimeError, match="more than once"):
        run_tests(tests=(duplicate_metric,))
    with pytest.raises(ValueError, match="duplicate evaluation test ids"):
        run_tests(tests=(duplicate_metric, duplicate_metric))


def test_run_rejects_non_serializable_measurement_arguments():
    @dopeval.metric()
    def expected_value(result: str, *, expected: object) -> bool:
        return result == expected

    @dopeval.test
    def unsupported_expectation() -> None:
        result = lookup(country="France")
        expected_value(result, expected={"Paris"})

    with pytest.raises(
        TypeError,
        match="test 'unsupported_expectation' metric 'expected_value' argument "
        "'expected' is not JSON-serializable",
    ):
        run_tests(tests=(unsupported_expectation,))


def test_batch_metrics_drain_once_in_metric_and_request_order():
    calls = []

    def evaluate_first(requests: list[BatchRequest]) -> list[bool]:
        calls.append(("first", [request.expected for request in requests]))
        return [request.answer == request.expected for request in requests]

    def evaluate_second(requests: list[BatchRequest]) -> list[bool]:
        calls.append(("second", [request.expected for request in requests]))
        return [True for _ in requests]

    @dopeval.batch_metric(evaluate=evaluate_first)
    def judged(result: str, *, expected: str) -> BatchRequest:
        return BatchRequest(result, expected)

    @dopeval.batch_metric(evaluate=evaluate_second)
    def supported(result: str, *, expected: str) -> BatchRequest:
        return BatchRequest(result, expected)

    @dopeval.test
    def france() -> None:
        result = lookup(country="France")
        judged(result, expected="Paris")
        supported(result, expected="known")

    @dopeval.test
    def japan() -> None:
        result = lookup(country="Japan")
        judged(result, expected="Kyoto")
        supported(result, expected="known")

    run = run_tests(tests=(france, japan))

    assert calls == [
        ("first", ["Paris", "Kyoto"]),
        ("second", ["known", "known"]),
    ]
    assert [item.passed for item in run.observations["france"]] == [True, True]
    assert [item.passed for item in run.observations["japan"]] == [False, True]


@pytest.mark.parametrize("failure", ["builder", "evaluator", "cardinality"])
def test_batch_failures_become_error_observations(failure):
    def evaluate(requests: list[str]) -> list[bool]:
        if failure == "evaluator":
            raise RuntimeError("judge unavailable")
        if failure == "cardinality":
            return []
        return [True for _ in requests]

    @dopeval.batch_metric(evaluate=evaluate)
    def judged(result: str) -> str:
        if failure == "builder":
            raise RuntimeError("bad request")
        return result

    @dopeval.test
    def france() -> None:
        judged(lookup(country="France"))

    [observation] = run_tests(tests=(france,)).observations["france"]

    assert observation.status is ObservationStatus.ERROR
    expected_reasons = {
        "builder": "bad request",
        "evaluator": "judge unavailable",
        "cardinality": "one per request",
    }
    assert expected_reasons[failure] in observation.reason


def test_replay_allows_changed_metrics_and_expectations_without_execution():
    state = {
        "expected": "Paris",
        "exact": True,
        "extra": False,
        "execution_calls": 0,
    }

    @dopeval.execution
    def recorded_lookup(*, country: str) -> str:
        state["execution_calls"] += 1
        return "Paris"

    @dopeval.metric()
    def known(result: str) -> bool:
        return bool(result)

    @dopeval.test
    def france() -> None:
        result = recorded_lookup(country="France")
        if state["exact"]:
            exact_match(result, expected=state["expected"])
        if state["extra"]:
            known(result)

    live = run_tests(tests=(france,))
    state.update(expected="Lyon", extra=True)
    replay = run_tests(
        tests=(france,),
        replay_artifact=_artifact_for(live),
    )

    assert state["execution_calls"] == 1
    assert [call.metric for call in replay.measurements["france"]] == [
        "exact_match",
        "known",
    ]
    assert [observation.passed for observation in replay.observations["france"]] == [
        False,
        True,
    ]
    assert replay.test_fingerprints["france"] != live.test_fingerprints["france"]

    state.update(exact=False, extra=True)
    removed = run_tests(tests=(france,), replay_artifact=_artifact_for(live))
    assert [call.metric for call in removed.measurements["france"]] == ["known"]


def test_fingerprint_excludes_results_and_outcomes():
    state = {"answer": "Paris"}

    @dopeval.execution
    def variable_lookup(*, country: str) -> str:
        return state["answer"]

    @dopeval.test
    def france() -> None:
        result = variable_lookup(country="France")
        exact_match(result, expected="Paris")

    passing = run_tests(tests=(france,))
    state["answer"] = "Lyon"
    failing = run_tests(tests=(france,))

    assert passing.observations["france"][0].passed is True
    assert failing.observations["france"][0].passed is False
    assert passing.test_fingerprints == failing.test_fingerprints


def test_replay_rejects_changed_execution_id_or_arguments_and_missing_tests():
    state = {"country": "France", "other": False}

    @dopeval.execution
    def other_lookup(*, country: str) -> str:
        return "Paris"

    @dopeval.test
    def country() -> None:
        execute = other_lookup if state["other"] else lookup
        result = execute(country=state["country"])
        exact_match(result, expected="Paris")

    artifact = _artifact_for(run_tests(tests=(country,)))

    state["country"] = "Japan"
    with pytest.raises(ValueError, match="incompatible"):
        run_tests(tests=(country,), replay_artifact=artifact)
    state.update(country="France", other=True)
    with pytest.raises(ValueError, match="incompatible"):
        run_tests(tests=(country,), replay_artifact=artifact)
    with pytest.raises(ValueError, match="missing selected tests"):
        run_tests(tests=(country,), replay_artifact={"tests": {}})


def _artifact_for(run):
    return {
        "tests": {
            test_id: {
                "execution": {
                    "name": execution.name,
                    "arguments": execution.arguments,
                    "result": execution.result,
                }
            }
            for test_id, execution in run.executions.items()
        }
    }
