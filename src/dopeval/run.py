import hashlib
import json
import math
import multiprocessing
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from statistics import fmean
from typing import Any, Literal, TypeVar, cast

from dopeval.context import (
    DeferredMetric,
    EvaluationContext,
    ExecutionRecord,
    MeasurementCall,
    evaluation_context,
)
from dopeval.definitions import (
    BatchMetricDefinition,
    TestDefinition,
)
from dopeval.metrics import (
    MetricDefinition,
    MetricObservation,
    MetricValueType,
    ObservationRun,
    ObservationStatus,
    _error,
    _outcome,
    deserialize_observation_run,
    serialize_observation_run,
)
from dopeval.suites import RunEnvironment

RunResult = TypeVar("RunResult")


@dataclass(frozen=True)
class RunTiming:
    """Monotonic durations measured while producing one evaluation run."""

    mode: Literal["live", "replay"]
    total_duration_seconds: float
    test_phase_duration_seconds: float
    batch_metric_durations_seconds: dict[str, float]


@dataclass(frozen=True)
class EvaluationRun:
    """The measured observations from one run and the environment it ran in.

    Attributes:
        observations: Metric observations keyed by test id.
        environment: The run environment recorded with the run.
        prompt_sha256: Hash of the suite fingerprint the run was recorded
            with, or ``None`` for artifacts that predate it.
        corpus_sha256: Hash of the test corpus the run was recorded with, or
            ``None`` for artifacts that predate it.
        timing: Durations for the live run or replay measurement pass, or
            ``None`` for artifacts that predate persisted timing.
    """

    observations: ObservationRun
    environment: RunEnvironment
    prompt_sha256: str | None = None
    corpus_sha256: str | None = None
    executions: dict[str, ExecutionRecord] | None = None
    measurements: dict[str, tuple[MeasurementCall, ...]] | None = None
    test_fingerprints: dict[str, str] | None = None
    timing: RunTiming | None = None


def _test_fingerprint(
    *,
    test_id: str,
    execution: ExecutionRecord,
    measurements: tuple[MeasurementCall, ...],
) -> str:
    trace = {
        "test": test_id,
        "execution": {"name": execution.name, "arguments": execution.arguments},
        "measurements": [
            {"metric": call.metric, "arguments": call.arguments}
            for call in measurements
        ],
    }
    encoded = json.dumps(trace, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _replay_executions(
    *, tests: tuple[TestDefinition[None], ...], artifact: dict[str, Any]
) -> dict[str, ExecutionRecord]:
    records = artifact.get("tests")
    if not isinstance(records, dict):
        raise ValueError("replay artifact must contain a tests object")
    missing = [test.id for test in tests if test.id not in records]
    if missing:
        raise ValueError(f"replay artifact is missing selected tests: {missing}")
    executions = {}
    for test in tests:
        try:
            execution = records[test.id]["execution"]
            executions[test.id] = ExecutionRecord(
                name=execution["name"],
                arguments=execution["arguments"],
                result=execution["result"],
            )
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"replay artifact has an invalid execution for test {test.id!r}"
            ) from error
    return executions


def _drain_batch_queues(
    *,
    queues: dict[BatchMetricDefinition[..., Any, Any], list[DeferredMetric]],
    observations: ObservationRun,
    monotonic: Callable[[], float],
) -> dict[str, float]:
    durations = {}
    for metric, deferred in queues.items():
        requests = [item.request for item in deferred]
        try:
            started = monotonic()
            try:
                outcomes = metric.evaluate(requests)
            finally:
                durations[metric.id] = monotonic() - started
            if not isinstance(outcomes, list) or len(outcomes) != len(deferred):
                raise ValueError(
                    f"batch metric {metric.id!r} must return {len(deferred)} "
                    "outcomes, one per request"
                )
        except Exception as error:
            batch_observations = [_error(metric.definition, error)] * len(deferred)
        else:
            batch_observations = [
                _outcome(metric.definition, metric.threshold, outcome)
                for outcome in outcomes
            ]
        for item, observation in zip(deferred, batch_observations, strict=True):
            observations[item.test_id].append(observation)
    return durations


def run_tests(
    *,
    tests: tuple[TestDefinition[None], ...],
    environment: RunEnvironment = RunEnvironment(),
    prompt_sha256: str | None = None,
    replay_artifact: dict[str, Any] | None = None,
    on_test_start: Callable[[str], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> EvaluationRun:
    """Run imperative tests live or remeasure their recorded executions.

    Replay compares only each current execution call's persisted ID and canonical
    arguments. Current metric calls and expectations are measured afresh.
    """
    run_started = monotonic()
    ids = [test.id for test in tests]
    duplicates = sorted({test_id for test_id in ids if ids.count(test_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate evaluation test ids: {duplicates}")
    replay = (
        _replay_executions(tests=tests, artifact=replay_artifact)
        if replay_artifact is not None
        else {}
    )
    queues: dict[BatchMetricDefinition[..., Any, Any], list[DeferredMetric]] = {}
    observations: ObservationRun = {}
    executions: dict[str, ExecutionRecord] = {}
    measurements: dict[str, tuple[MeasurementCall, ...]] = {}
    definitions: dict[str, object] = {}
    test_phase_started = monotonic()
    for test in tests:
        if on_test_start is not None:
            on_test_start(test.id)
        context = EvaluationContext(
            test=test,
            mode="replay" if replay_artifact is not None else "live",
            replay_execution=replay.get(test.id),
            batch_queues=queues,
        )
        with evaluation_context(context):
            test()
        if context.execution is None:
            raise RuntimeError(f"test {test.id!r} must call exactly one execution")
        if not context.seen_metric_ids:
            raise RuntimeError(f"test {test.id!r} must call at least one metric")
        for metric_id, definition in context.metric_definitions.items():
            if metric_id in definitions and definitions[metric_id] is not definition:
                raise ValueError(f"conflicting definitions for metric {metric_id!r}")
            definitions[metric_id] = definition
        executions[test.id] = context.execution
        measurements[test.id] = tuple(context.measurements)
        observations[test.id] = context.observations
    test_phase_duration = monotonic() - test_phase_started
    batch_metric_durations = _drain_batch_queues(
        queues=queues,
        observations=observations,
        monotonic=monotonic,
    )
    empty = [test_id for test_id, values in observations.items() if not values]
    if empty:
        raise RuntimeError(f"tests produced no metric observations: {empty}")
    fingerprints = {
        test_id: _test_fingerprint(
            test_id=test_id,
            execution=executions[test_id],
            measurements=measurements[test_id],
        )
        for test_id in ids
    }
    return EvaluationRun(
        observations=observations,
        environment=environment,
        prompt_sha256=prompt_sha256,
        executions=executions,
        measurements=measurements,
        test_fingerprints=fingerprints,
        timing=RunTiming(
            mode="replay" if replay_artifact is not None else "live",
            total_duration_seconds=monotonic() - run_started,
            test_phase_duration_seconds=test_phase_duration,
            batch_metric_durations_seconds=batch_metric_durations,
        ),
    )


def _outcome_bucket(outcomes: list[bool]) -> str | None:
    if not outcomes:
        return None
    if all(outcomes):
        return "stable_pass"
    if not any(outcomes):
        return "stable_fail"
    return "flaky"


def _aggregate_metric_observations(
    observations: list[MetricObservation],
) -> dict[str, Any]:
    if not observations:
        raise ValueError("cannot aggregate empty observations")

    metrics = {observation.metric for observation in observations}
    if len(metrics) != 1:
        raise ValueError("observations must reference one metric")
    metric = metrics.pop()

    errors = [
        observation
        for observation in observations
        if observation.status is ObservationStatus.ERROR
    ]
    if errors:
        reason = errors[0].reason or "no reason provided"
        raise ValueError(f"metric {metric.name!r} observation failed: {reason}")

    measured = [
        observation
        for observation in observations
        if observation.status is ObservationStatus.MEASURED
    ]
    outcomes = [cast(bool, observation.passed) for observation in measured]
    pass_count = sum(outcomes)
    measured_count = len(measured)
    stable = len(set(outcomes)) == 1 if outcomes else None
    aggregate = {
        "aggregation": (
            "boolean_summary"
            if metric.value_type is MetricValueType.BOOLEAN
            else "mean_score"
        ),
        "pass_count": pass_count,
        "measured_count": measured_count,
        "pass_rate": pass_count / measured_count if measured_count else None,
        "stable": stable,
        "bucket": _outcome_bucket(outcomes),
    }
    if metric.value_type is MetricValueType.SCORE:
        aggregate["mean_score"] = (
            fmean(cast(float, observation.score) for observation in measured)
            if measured
            else None
        )
    return aggregate


def _aggregate_metric_across_tests(
    metric: MetricDefinition,
    tests: dict[str, Any],
    observations: list[MetricObservation],
) -> dict[str, Any]:
    if metric.value_type is MetricValueType.SCORE:
        aggregate = _aggregate_metric_observations(observations)
        test_scores = [
            test["metrics"][metric.name]["mean_score"]
            for test in tests.values()
            if test["metrics"].get(metric.name, {}).get("mean_score") is not None
        ]
        aggregate["mean_score"] = fmean(test_scores) if test_scores else None
        return aggregate

    test_observations = []
    for test_id, test in tests.items():
        aggregate = test["metrics"].get(metric.name)
        if aggregate is None or not aggregate["measured_count"]:
            continue
        pass_count = aggregate["pass_count"]
        fail_count = aggregate["measured_count"] - pass_count
        if pass_count == fail_count:
            raise ValueError(
                f"test {test_id!r} metric {metric.name!r} has no majority; "
                "use an odd number of runs"
            )
        test_observations.append(
            MetricObservation(
                metric=metric,
                status=ObservationStatus.MEASURED,
                passed=pass_count > fail_count,
            )
        )
    if not test_observations:
        test_observations.append(
            MetricObservation(
                metric=metric,
                status=ObservationStatus.SKIPPED,
                passed=None,
            )
        )
    return _aggregate_metric_observations(test_observations)


def aggregate_runs(runs: list[ObservationRun]) -> dict[str, Any]:
    """Aggregate one or more observation runs per test and per metric.

    Each test/metric pair records pass counts, pass rate, stability bucket and,
    for score metrics, mean score. Per-metric boolean pass rates are computed
    from each test's majority outcome across runs; per-metric mean scores are the
    mean of each test's mean score, so every test counts once, as in the baseline.
    Bucket counts are included for reporting.

    Raises:
        ValueError: If a test reports the same metric twice in one run, an
            observation has errored, or a boolean test has no majority outcome.
    """
    observations_by_test: dict[
        str, dict[MetricDefinition, list[MetricObservation]]
    ] = {}
    observations_by_metric: dict[MetricDefinition, list[MetricObservation]] = {}
    for run in runs:
        for test_id, observations in run.items():
            seen_metrics = set()
            for observation in observations:
                if observation.metric in seen_metrics:
                    raise ValueError(
                        f"test {test_id!r} produced metric "
                        f"{observation.metric.name!r} more than once in one run"
                    )
                seen_metrics.add(observation.metric)
                observations_by_test.setdefault(test_id, {}).setdefault(
                    observation.metric, []
                ).append(observation)
                observations_by_metric.setdefault(observation.metric, []).append(
                    observation
                )

    buckets: Counter[str] = Counter()
    tests = {}
    for test_id, test_observations_by_metric in observations_by_test.items():
        metrics = {}
        for metric, observations in test_observations_by_metric.items():
            aggregate = _aggregate_metric_observations(observations)
            metrics[metric.name] = aggregate
            if aggregate["bucket"]:
                buckets[aggregate["bucket"]] += 1
        tests[test_id] = {"metrics": metrics}

    return {
        "runs": len(runs),
        "tests": tests,
        "metrics": {
            metric.name: _aggregate_metric_across_tests(
                metric=metric,
                tests=tests,
                observations=observations,
            )
            for metric, observations in observations_by_metric.items()
        },
        "buckets": {
            "stable_pass": buckets["stable_pass"],
            "stable_fail": buckets["stable_fail"],
            "flaky": buckets["flaky"],
        },
    }


def _serialize_test_runs(run: EvaluationRun) -> dict[str, dict[str, Any]]:
    if run.executions is None or run.measurements is None:
        raise ValueError("imperative run is missing execution or measurement traces")
    return {
        test_id: {
            "execution": {
                "name": run.executions[test_id].name,
                "arguments": run.executions[test_id].arguments,
                "result": run.executions[test_id].result,
            },
            "measurements": [
                {"metric": call.metric, "arguments": call.arguments}
                for call in run.measurements[test_id]
            ],
            "observations": serialize_observation_run(run={test_id: observations})[
                test_id
            ],
        }
        for test_id, observations in run.observations.items()
    }


def build_run_artifact(
    *,
    label: str,
    started_at: str,
    run: EvaluationRun,
    details: dict[str, Any] | None = None,
    environment: RunEnvironment | None = None,
    prompt_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a test-centred imperative run artifact."""
    details = details or {}
    standard_fields = {
        "label",
        "started_at",
        "judge",
        "model",
        "reasoning_effort",
        "prompt_sha256",
        "corpus_sha256",
        "tests",
        "observations",
        "timing",
    }
    collisions = standard_fields.intersection(details)
    if collisions:
        raise ValueError(
            f"artifact details override framework-owned fields: "
            f"{', '.join(sorted(collisions))}"
        )
    if environment is not None and environment != run.environment:
        raise ValueError("artifact environment disagrees with imperative run")
    if prompt_sha256 is not None and prompt_sha256 != run.prompt_sha256:
        raise ValueError("artifact prompt SHA disagrees with imperative run")
    environment = run.environment
    prompt_sha256 = run.prompt_sha256
    corpus_sha256 = run.corpus_sha256
    artifact = {
        "label": label,
        "started_at": started_at,
        "judge": environment.judge,
        "model": environment.model,
        "reasoning_effort": environment.reasoning_effort,
        "prompt_sha256": prompt_sha256,
        **details,
        "tests": _serialize_test_runs(run),
    }
    if run.timing is not None:
        artifact["timing"] = _serialize_run_timing(run.timing)
    if corpus_sha256 is not None:
        artifact["corpus_sha256"] = corpus_sha256
    return artifact


def _serialize_run_timing(timing: RunTiming) -> dict[str, Any]:
    return {
        "mode": timing.mode,
        "total_duration_seconds": timing.total_duration_seconds,
        "test_phase_duration_seconds": timing.test_phase_duration_seconds,
        "batch_metric_durations_seconds": timing.batch_metric_durations_seconds,
    }


def _valid_duration(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _run_timing_from_artifact(artifact: dict[str, Any]) -> RunTiming | None:
    value = artifact.get("timing")
    if value is None:
        return None
    try:
        mode = value["mode"]
        total = value["total_duration_seconds"]
        test_phase = value["test_phase_duration_seconds"]
        batch_metrics = value["batch_metric_durations_seconds"]
    except (KeyError, TypeError) as error:
        raise ValueError("artifact has invalid run timing") from error
    if (
        mode not in ("live", "replay")
        or not _valid_duration(total)
        or not _valid_duration(test_phase)
        or not isinstance(batch_metrics, dict)
        or any(
            not isinstance(metric_id, str) or not _valid_duration(duration)
            for metric_id, duration in batch_metrics.items()
        )
    ):
        raise ValueError("artifact has invalid run timing")
    return RunTiming(
        mode=mode,
        total_duration_seconds=float(total),
        test_phase_duration_seconds=float(test_phase),
        batch_metric_durations_seconds={
            metric_id: float(duration) for metric_id, duration in batch_metrics.items()
        },
    )


def _validate_serialized_test(
    *, test_id: str, record: Any, observations: list[MetricObservation]
) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"artifact test {test_id!r} must be an object")
    execution = record.get("execution")
    if (
        not isinstance(execution, dict)
        or not isinstance(execution.get("name"), str)
        or not isinstance(execution.get("arguments"), dict)
        or "result" not in execution
    ):
        raise ValueError(f"artifact test {test_id!r} has an invalid execution")
    calls = record.get("measurements")
    if not isinstance(calls, list) or not calls:
        raise ValueError(f"artifact test {test_id!r} must contain measurements")
    if any(
        not isinstance(call, dict)
        or not isinstance(call.get("metric"), str)
        or not isinstance(call.get("arguments"), dict)
        for call in calls
    ):
        raise ValueError(f"artifact test {test_id!r} has an invalid measurement")
    metric_ids = [call["metric"] for call in calls]
    if len(metric_ids) != len(set(metric_ids)):
        raise ValueError(f"artifact test {test_id!r} repeats a measurement metric")
    observation_ids = [observation.metric.name for observation in observations]
    if len(observation_ids) != len(set(observation_ids)):
        raise ValueError(f"artifact test {test_id!r} repeats an observation metric")
    if set(metric_ids) != set(observation_ids):
        raise ValueError(
            f"artifact test {test_id!r} measurements and observations disagree"
        )


def _imperative_run_from_artifact(
    *, artifact: dict[str, Any], metrics: tuple[MetricDefinition, ...]
) -> EvaluationRun:
    serialized_tests = artifact["tests"]
    if not isinstance(serialized_tests, dict):
        raise ValueError("artifact tests must be an object")
    if any(
        not isinstance(test_id, str)
        or not isinstance(record, dict)
        or not isinstance(record.get("observations"), list)
        for test_id, record in serialized_tests.items()
    ):
        raise ValueError("artifact contains an invalid test record")
    serialized_observations = {
        test_id: record["observations"] for test_id, record in serialized_tests.items()
    }
    observations = deserialize_observation_run(serialized_observations, metrics=metrics)
    for test_id, record in serialized_tests.items():
        _validate_serialized_test(
            test_id=test_id, record=record, observations=observations[test_id]
        )
    executions = {
        test_id: ExecutionRecord(
            name=record["execution"]["name"],
            arguments=record["execution"]["arguments"],
            result=record["execution"]["result"],
        )
        for test_id, record in serialized_tests.items()
    }
    measurements = {
        test_id: tuple(
            MeasurementCall(metric=call["metric"], arguments=call["arguments"])
            for call in record["measurements"]
        )
        for test_id, record in serialized_tests.items()
    }
    fingerprints = {
        test_id: _test_fingerprint(
            test_id=test_id,
            execution=executions[test_id],
            measurements=measurements[test_id],
        )
        for test_id in serialized_tests
    }
    return EvaluationRun(
        observations=observations,
        environment=RunEnvironment(
            judge=artifact.get("judge"),
            model=artifact.get("model"),
            reasoning_effort=artifact.get("reasoning_effort"),
        ),
        prompt_sha256=artifact.get("prompt_sha256"),
        corpus_sha256=artifact.get("corpus_sha256"),
        executions=executions,
        measurements=measurements,
        test_fingerprints=fingerprints,
        timing=_run_timing_from_artifact(artifact),
    )


def evaluation_run_from_artifact(
    *,
    artifact: dict[str, Any],
    metrics: tuple[MetricDefinition, ...],
) -> EvaluationRun:
    """Convert a run artifact back into an ``EvaluationRun``."""
    return _imperative_run_from_artifact(artifact=artifact, metrics=metrics)


def shared_run_environment(*, runs: list[EvaluationRun]) -> RunEnvironment:
    """Return the run environment shared by all runs.

    The judge is the first one recorded; runs must agree on model and
    reasoning effort.

    Raises:
        ValueError: If ``runs`` is empty.
        SystemExit: If runs disagree on model or reasoning effort.
    """
    if not runs:
        raise ValueError("cannot determine environment from empty runs")
    configurations = {
        (run.environment.model, run.environment.reasoning_effort) for run in runs
    }
    if len(configurations) > 1:
        raise SystemExit(
            f"runs disagree on (model, reasoning_effort): "
            f"{sorted(map(str, configurations))}; a baseline describes one "
            "model configuration"
        )
    model, reasoning_effort = configurations.pop()
    judge = next((run.environment.judge for run in runs if run.environment.judge), None)
    return RunEnvironment(judge=judge, model=model, reasoning_effort=reasoning_effort)


def execute_repeated_runs(
    *,
    run_once: Callable[[str], RunResult],
    run_count: int,
    label_prefix: str,
    max_parallel_runs: int = 5,
) -> list[RunResult]:
    """Call ``run_once`` ``run_count`` times in parallel worker processes.

    Each call receives the label ``<label_prefix>-<n>``. Workers are spawned, so
    ``run_once``, its bound arguments, and its result must be picklable. A
    typical ``run_once`` records a run artifact and returns its path.

    Returns:
        The results of ``run_once`` in label order.

    Raises:
        ValueError: If ``run_count`` is less than 1.
    """
    if run_count < 1:
        raise ValueError("run count must be positive")
    workers = min(run_count, max_parallel_runs)
    print(f"running {run_count} {label_prefix} runs, up to {workers} in parallel ...")
    context = multiprocessing.get_context("spawn")
    started = time.monotonic()
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {
            pool.submit(run_once, f"{label_prefix}-{index + 1}"): index
            for index in range(run_count)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            print(
                f"{label_prefix} run {len(results)}/{run_count} complete "
                f"({format_elapsed(started=started)} elapsed)"
            )
    return [results[index] for index in range(run_count)]


def format_elapsed(*, started: float) -> str:
    """Format the time since a ``time.monotonic()`` reading as seconds or minutes."""
    seconds = time.monotonic() - started
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.1f} min"
