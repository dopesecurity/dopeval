from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias, cast

from dopeval.metrics import MetricDefinition, MetricValueType

__all__ = ("BaselineFloor", "GateScope", "RegressionLimit", "Threshold")

_GATE_EPSILON = 1e-12


class GateScope(Enum):
    """What a gate checks.

    ``METRIC`` checks the metric's aggregate across the selected tests.
    ``BASELINE_PINS`` checks every test the baseline recorded as a stable pass for
    the metric, so a regression in any one of them, or a missing measurement for
    it, fails the gate. With no pins there is nothing to check.
    """

    METRIC = "metric"
    BASELINE_PINS = "baseline_pins"


@dataclass(frozen=True)
class Threshold:
    """A gate that requires a metric to reach a fixed minimum.

    The value checked is the pass rate for boolean metrics and the mean score for
    score metrics.

    Attributes:
        minimum: Required value, between 0 and 1.
        scope: Whether to check the metric aggregate or each baseline pin.

    Raises:
        ValueError: If ``minimum`` is outside 0–1.
    """

    minimum: float
    scope: GateScope = GateScope.METRIC

    def __post_init__(self) -> None:
        if not 0 <= self.minimum <= 1:
            raise ValueError("threshold minimum must be between 0 and 1")


@dataclass(frozen=True)
class BaselineFloor:
    """A gate that requires a metric to stay close to its baseline value.

    The gate passes when the current value is at least the baseline value minus
    ``tolerance``.

    Attributes:
        tolerance: Allowed drop below the baseline value, between 0 and 1.
        scope: Whether to check the metric aggregate or each baseline pin.

    Raises:
        ValueError: If ``tolerance`` is outside 0–1.
    """

    tolerance: float
    scope: GateScope = GateScope.METRIC

    def __post_init__(self) -> None:
        if not 0 <= self.tolerance <= 1:
            raise ValueError("baseline floor tolerance must be between 0 and 1")


@dataclass(frozen=True)
class RegressionLimit:
    """A gate that allows at most ``max_regressions`` tests to regress.

    A test regresses when it passed the boolean metric by majority in the
    baseline and now fails it by majority or has no measurement for it. Only
    boolean metrics may use this gate.

    Attributes:
        max_regressions: Number of regressed tests allowed.

    Raises:
        ValueError: If ``max_regressions`` is negative.
    """

    max_regressions: int

    def __post_init__(self) -> None:
        if self.max_regressions < 0:
            raise ValueError("regression limit max_regressions must not be negative")


Gate: TypeAlias = Threshold | BaselineFloor | RegressionLimit


def _gate_value(
    aggregation: dict[str, Any],
    metric: MetricDefinition,
    test_id: str | None = None,
) -> float | None:
    metrics = (
        aggregation["metrics"]
        if test_id is None
        else aggregation["tests"].get(test_id, {}).get("metrics", {})
    )
    value_name = (
        "pass_rate" if metric.value_type is MetricValueType.BOOLEAN else "mean_score"
    )
    return cast(float | None, metrics.get(metric.name, {}).get(value_name))


def _gate_minimum(
    gate: Threshold | BaselineFloor,
    metric: MetricDefinition,
    baseline: dict[str, Any] | None,
    test_id: str | None,
) -> float:
    if isinstance(gate, Threshold):
        return gate.minimum
    if baseline is None:
        raise ValueError(
            f"baseline floor for metric {metric.name!r} requires a baseline"
        )
    baseline_value = _gate_value(baseline, metric, test_id)
    if baseline_value is None:
        target = "metric" if test_id is None else f"test {test_id!r} metric"
        raise ValueError(
            f"baseline has no measured observations for {target} {metric.name!r}"
        )
    return max(0.0, baseline_value - gate.tolerance)


def _gate_test_ids(
    gate: Threshold | BaselineFloor,
    metric: MetricDefinition,
    baseline: dict[str, Any] | None,
) -> list[str | None]:
    if gate.scope is GateScope.METRIC:
        return [None]
    if baseline is None:
        raise ValueError(f"gate for metric {metric.name!r} requires a baseline")
    return sorted(
        test_id
        for test_id, test in baseline["tests"].items()
        if test["metrics"].get(metric.name, {}).get("bucket") == "stable_pass"
    )


def _regression_limit_result(
    gate: RegressionLimit,
    metric: MetricDefinition,
    aggregation: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    if baseline is None:
        raise ValueError(
            f"regression limit for metric {metric.name!r} requires a baseline"
        )
    regressed_tests = []
    for test_id in sorted(baseline["tests"]):
        baseline_rate = _gate_value(baseline, metric, test_id)
        if baseline_rate is None or baseline_rate <= 0.5:
            continue
        current_rate = _gate_value(aggregation, metric, test_id)
        if current_rate is None or current_rate < 0.5:
            regressed_tests.append(test_id)
    return {
        "gate": "regression_limit",
        "metric": metric.name,
        "scope": GateScope.METRIC.value,
        "test": None,
        "actual": len(regressed_tests),
        "maximum": gate.max_regressions,
        "regressed_tests": regressed_tests,
        "passed": len(regressed_tests) <= gate.max_regressions,
    }


def _threshold_results(
    gate: Threshold | BaselineFloor,
    metric: MetricDefinition,
    aggregation: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    results = []
    for test_id in _gate_test_ids(gate, metric, baseline):
        actual = _gate_value(aggregation, metric, test_id)
        minimum = _gate_minimum(gate, metric, baseline, test_id)
        results.append(
            {
                "gate": (
                    "threshold" if isinstance(gate, Threshold) else "baseline_floor"
                ),
                "metric": metric.name,
                "scope": gate.scope.value,
                "test": test_id,
                "actual": actual,
                "minimum": minimum,
                "passed": actual is not None and actual + _GATE_EPSILON >= minimum,
            }
        )
    return results


def evaluate_gates(
    *,
    aggregation: dict[str, Any],
    metrics: tuple[MetricDefinition, ...],
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every gate defined on ``metrics`` against an aggregation.

    ``Threshold`` gates compare against a fixed minimum; ``BaselineFloor`` gates
    compare against the baseline value minus a tolerance; ``RegressionLimit``
    gates count tests that passed in the baseline and now fail. ``BASELINE_PINS``
    scope checks every test the baseline recorded as a stable pass. A gated value
    with no measurement fails, with ``actual`` set to ``None``. Measured metrics
    without gates are reported but not gated.

    Returns:
        A dict with ``ok``, per-gate ``results``, and ``report_only_metrics``.

    Raises:
        ValueError: If a gate needs a baseline that was not given, or a
            ``BaselineFloor`` has no measured baseline value.
    """
    results = []
    for metric in metrics:
        for gate in metric.gates:
            if isinstance(gate, RegressionLimit):
                results.append(
                    _regression_limit_result(gate, metric, aggregation, baseline)
                )
            else:
                results.extend(_threshold_results(gate, metric, aggregation, baseline))
    gated_metrics = {metric.name for metric in metrics if metric.gates}
    return {
        "ok": all(result["passed"] for result in results),
        "results": results,
        "report_only_metrics": sorted(set(aggregation["metrics"]) - gated_metrics),
    }


def evaluate_new_tests(
    *, aggregation: dict[str, Any], metrics: tuple[MetricDefinition, ...]
) -> list[dict[str, Any]]:
    """Require every gated metric measured for each aggregated test to pass by
    majority.

    Use for tests the baseline does not record yet: they have nothing to
    regress from, so they must pass outright.

    Returns:
        One ``new_test`` gate result per test and gated metric.
    """
    gated_metrics = {metric.name for metric in metrics if metric.gates}
    return [
        {
            "gate": "new_test",
            "metric": metric_name,
            "scope": "new_test",
            "test": test_id,
            "actual": aggregate["pass_rate"],
            "minimum": 0.5,
            "passed": aggregate["pass_rate"] > 0.5,
        }
        for test_id, test in sorted(aggregation["tests"].items())
        for metric_name, aggregate in sorted(test["metrics"].items())
        if metric_name in gated_metrics
    ]


def render_gate_report(*, result: dict[str, Any], title: str) -> str:
    """Render a text gate report listing new tests, failed gates, and
    report-only metrics."""
    lines = [f"=== {title} ==="]
    if result.get("new_tests"):
        lines.append(
            f"  NEW tests must pass by majority: {', '.join(result['new_tests'])}"
        )
    for gate in result["results"]:
        if gate["passed"]:
            continue
        if gate["gate"] == "regression_limit":
            lines.append(
                f"  FAIL regression_limit metric={gate['metric']} "
                f"regressions={gate['actual']} maximum={gate['maximum']} "
                f"tests={', '.join(gate['regressed_tests'])}"
            )
            continue
        target = f" test={gate['test']}" if gate["test"] is not None else ""
        actual = "unmeasured" if gate["actual"] is None else f"{gate['actual']:.3f}"
        lines.append(
            f"  FAIL {gate['gate']} metric={gate['metric']}{target} "
            f"actual={actual} minimum={gate['minimum']:.3f}"
        )
    for metric in result["report_only_metrics"]:
        lines.append(f"  REPORT metric={metric}")
    lines.append(f"gate: {'OK' if result['ok'] else 'FAILED'}")
    return "\n".join(lines)
