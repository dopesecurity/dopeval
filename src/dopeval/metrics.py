from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeAlias,
    TypeVar,
    cast,
)

if TYPE_CHECKING:
    from dopeval.gates import Gate

__all__ = ("Outcome",)

_METRIC_PARAMETERS = ("test", "result")
_RETURNS = "bool, float, Outcome[bool] or Outcome[float]"
OutcomeValue = TypeVar("OutcomeValue", bool, float)


class MetricValueType(Enum):
    """How a metric's observations are valued and aggregated.

    ``BOOLEAN`` metrics record pass or fail only. ``SCORE`` metrics also record a
    numeric score, aggregated as a mean.
    """

    BOOLEAN = "boolean"
    SCORE = "score"


class ObservationStatus(Enum):
    """Whether a metric was measured for a test.

    ``MEASURED`` observations carry an outcome. ``SKIPPED`` observations are
    ignored by aggregation. ``ERROR`` observations fail aggregation.
    """

    MEASURED = "measured"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass(frozen=True)
class MetricDefinition:
    """A metric that a suite measures.

    Define each metric once and reuse the same value in test groups and
    observations. Metrics are compared by value, so names must be unique within
    a suite.

    Attributes:
        name: Unique, non-empty metric name used in artifacts and baselines.
        value_type: Whether the metric is boolean or scored.
        gates: Rules that fail the ``eval`` and ``holdout`` flows when this
            metric's quality drops. A metric without gates is reported only.
    """

    name: str
    value_type: MetricValueType
    gates: tuple[Gate, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("metric name must not be empty")


@dataclass(frozen=True)
class MetricObservation:
    """One metric's outcome for one test in one run.

    Attributes:
        metric: The metric observed.
        status: Whether the metric was measured, skipped, or errored.
        passed: The outcome. Required when measured; must be ``None`` otherwise.
        score: The numeric score. Required for measured score metrics; must be
            ``None`` for boolean metrics and unmeasured observations.
        threshold: Optional score threshold used to decide ``passed``, for reports.
        reason: Optional explanation, such as a judge's rationale or error.

    Raises:
        ValueError: If the fields are inconsistent with ``status`` and the
            metric's value type.
    """

    metric: MetricDefinition
    status: ObservationStatus
    passed: bool | None
    score: float | None = None
    threshold: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status is ObservationStatus.MEASURED:
            if self.passed is None:
                raise ValueError("measured observation requires passed")
            if self.metric.value_type is MetricValueType.SCORE and self.score is None:
                raise ValueError("measured score observation requires score")
            if (
                self.metric.value_type is MetricValueType.BOOLEAN
                and self.score is not None
            ):
                raise ValueError("boolean observation must not include score")
        elif self.passed is not None or self.score is not None:
            raise ValueError("unmeasured observation must not include an outcome")


ObservationRun: TypeAlias = dict[str, list[MetricObservation]]


@dataclass(frozen=True)
class Outcome(Generic[OutcomeValue]):
    """A metric's outcome with the reason for it, such as why a check failed.

    Return one instead of a bare ``bool`` or ``float`` to record the reason in
    the observation. Annotate the function as returning ``Outcome[bool]`` or
    ``Outcome[float]``.

    Attributes:
        value: The outcome: a ``bool`` for boolean metrics, a ``float`` for
            score metrics.
        reason: Why the metric reached this outcome.
    """

    value: OutcomeValue
    reason: str | None = None


def _measured(
    definition: MetricDefinition, threshold: float | None, value: Any
) -> MetricObservation:
    reason = value.reason if isinstance(value, Outcome) else None
    value = value.value if isinstance(value, Outcome) else value
    if definition.value_type is MetricValueType.BOOLEAN:
        if not isinstance(value, bool):
            raise TypeError(f"boolean metric returned {type(value).__name__}")
        return MetricObservation(
            metric=definition,
            status=ObservationStatus.MEASURED,
            passed=value,
            reason=reason,
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"score metric returned {type(value).__name__}")
    return MetricObservation(
        metric=definition,
        status=ObservationStatus.MEASURED,
        passed=value >= cast(float, threshold),
        score=float(value),
        threshold=threshold,
        reason=reason,
    )


def _error(definition: MetricDefinition, error: Exception) -> MetricObservation:
    return MetricObservation(
        metric=definition,
        status=ObservationStatus.ERROR,
        passed=None,
        reason=f"{type(error).__name__}: {error}",
    )


def _outcome(
    definition: MetricDefinition, threshold: float | None, value: Any
) -> MetricObservation:
    try:
        return _measured(definition, threshold, value)
    except TypeError as error:
        return _error(definition, error)


def serialize_observation_run(run: ObservationRun) -> dict[str, list[dict[str, Any]]]:
    """Convert an observation run into JSON-serialisable dicts keyed by test id."""
    return {
        test_id: [
            {
                "metric": observation.metric.name,
                "status": observation.status.value,
                "passed": observation.passed,
                "score": observation.score,
                "threshold": observation.threshold,
                "reason": observation.reason,
            }
            for observation in observations
        ]
        for test_id, observations in run.items()
    }


def deserialize_observation_run(
    serialized: dict[str, list[dict[str, Any]]],
    metrics: tuple[MetricDefinition, ...],
) -> ObservationRun:
    """Rebuild an observation run from serialised dicts.

    Metric names are resolved against ``metrics``.

    Raises:
        ValueError: If a serialised observation references an unknown metric.
    """
    metrics_by_name = {metric.name: metric for metric in metrics}
    unknown = sorted(
        {
            observation["metric"]
            for observations in serialized.values()
            for observation in observations
            if observation["metric"] not in metrics_by_name
        }
    )
    if unknown:
        raise ValueError(f"unknown serialized metrics: {unknown}")
    return {
        test_id: [
            MetricObservation(
                metric=metrics_by_name[observation["metric"]],
                status=ObservationStatus(observation["status"]),
                passed=observation["passed"],
                score=observation.get("score"),
                threshold=observation.get("threshold"),
                reason=observation.get("reason"),
            )
            for observation in observations
        ]
        for test_id, observations in serialized.items()
    }
