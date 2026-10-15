"""Build, load, and validate approved evaluation baselines."""

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

from dopeval.metrics import MetricDefinition, MetricValueType
from dopeval.run import EvaluationRun, aggregate_runs, shared_run_environment
from dopeval.suites import RunEnvironment


def _json_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        )
    except Exception:
        return "unknown"
    return result.stdout.strip() or "unknown" if result.returncode == 0 else "unknown"


def compute_hashes(
    *, test_fingerprints: dict[str, str], fingerprint: list[str]
) -> dict[str, str]:
    """Hash the system fingerprint and imperative test traces."""

    return {
        "prompt_sha256": _json_sha256(fingerprint),
        "corpus_sha256": _json_sha256(test_fingerprints),
    }


def compute_meta(
    *,
    test_fingerprints: dict[str, str],
    fingerprint: list[str],
    runs: int,
    source: str,
    environment: RunEnvironment,
) -> dict[str, object]:
    """Build the environment metadata recorded with a baseline.

    Fingerprints the suite's fingerprint material (as ``prompt_sha256``) and
    test corpus, and records the run count, source, run environment, and
    current git SHA. Compare two metadata records with ``validate_environment``
    to detect drift.
    """
    return {
        "source": source,
        "runs": runs,
        "judge": environment.judge,
        "model": environment.model,
        "reasoning_effort": environment.reasoning_effort,
        **compute_hashes(test_fingerprints=test_fingerprints, fingerprint=fingerprint),
        "corpus_count": len(test_fingerprints),
        "test_fingerprints": test_fingerprints,
        "eval_git_sha": _git_sha(),
    }


def baseline_bucket(evidence: Mapping[str, object]) -> str:
    """Classify test/metric evidence as stable_pass, stable_fail or flaky."""
    if not evidence["stable"]:
        return "flaky"
    return "stable_pass" if evidence["passed"] else "stable_fail"


def baseline_aggregation(
    *,
    baseline: dict[str, Any],
    test_ids: list[str],
    metrics: tuple[MetricDefinition, ...],
) -> dict[str, Any]:
    """Project a stored baseline onto ``test_ids`` in the shape gates expect.

    Raises:
        ValueError: If the baseline lacks a requested test.
    """
    missing = sorted(set(test_ids) - set(baseline["tests"]))
    if missing:
        raise ValueError(f"baseline is missing tests: {missing}")

    metrics_by_name = {metric.name: metric for metric in metrics}
    values_by_metric: dict[MetricDefinition, list[float]] = {}
    tests: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    for test_id in test_ids:
        test_metrics = {}
        for metric_name, evidence in baseline["tests"][test_id].items():
            metric = metrics_by_name.get(metric_name)
            if metric is None:
                continue
            value = (
                float(evidence["passed"])
                if metric.value_type is MetricValueType.BOOLEAN
                else evidence["score"]
            )
            value_name = (
                "pass_rate"
                if metric.value_type is MetricValueType.BOOLEAN
                else "mean_score"
            )
            test_metrics[metric_name] = {
                "bucket": baseline_bucket(evidence),
                value_name: value,
            }
            values_by_metric.setdefault(metric, []).append(value)
        tests[test_id] = {"metrics": test_metrics}

    metric_aggregates: dict[str, dict[str, float]] = {}
    for metric, values in values_by_metric.items():
        value_name = (
            "pass_rate"
            if metric.value_type is MetricValueType.BOOLEAN
            else "mean_score"
        )
        metric_aggregates[metric.name] = {value_name: fmean(values)}
    return {"tests": tests, "metrics": metric_aggregates}


def build_baseline(
    *, aggregation: dict[str, Any], meta: dict[str, object]
) -> dict[str, Any]:
    """Build baseline evidence from an aggregation of repeated runs.

    For every measured test/metric pair, records whether the outcome was stable
    across runs, its majority outcome, and, for score metrics, its mean score.

    Raises:
        ValueError: If a pair has an equal number of passes and failures.
    """
    tests = {}
    for test_id, test in aggregation["tests"].items():
        evidence_by_metric = {}
        for metric_name, metric in test["metrics"].items():
            measured_count = metric["measured_count"]
            if not measured_count:
                continue
            pass_count = metric["pass_count"]
            if pass_count * 2 == measured_count:
                raise ValueError(
                    f"test {test_id!r} metric {metric_name!r} has no majority; "
                    "use an odd number of measured observations"
                )
            evidence = {
                "stable": metric["stable"],
                "passed": pass_count * 2 > measured_count,
            }
            if "mean_score" in metric:
                evidence["score"] = metric["mean_score"]
            evidence_by_metric[metric_name] = evidence
        tests[test_id] = evidence_by_metric
    return {"meta": meta, "tests": tests}


def write_baseline(baseline: dict[str, Any], path: str | Path) -> None:
    """Write a baseline as JSON, atomically replacing any file at ``path``."""
    path = Path(path)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(baseline, indent=2) + "\n")
    temporary.replace(path)


def validate_environment(
    baseline: dict[str, Any], meta: Mapping[str, object]
) -> list[str]:
    """Return the metadata fields that differ between a baseline and now.

    A non-empty result is drift: the baseline may no longer describe the system
    under test. Compares source, prompt and corpus fingerprints, judge, model, and
    reasoning effort.
    """
    fields = [
        "source",
        "prompt_sha256",
        "corpus_sha256",
        "judge",
        "model",
        "reasoning_effort",
    ]
    return sorted(
        field for field in fields if baseline["meta"].get(field) != meta.get(field)
    )


def render_baseline_report(
    *, aggregation: dict[str, Any], baseline: dict[str, Any]
) -> str:
    """Render a text summary of baseline buckets and backlog and flaky pairs."""
    buckets = aggregation["buckets"]
    lines = [
        f"test/metric pairs: gate={buckets['stable_pass']} "
        f"backlog={buckets['stable_fail']} flaky={buckets['flaky']}"
    ]
    for bucket, label in (("stable_fail", "backlog"), ("flaky", "flaky")):
        for test_id, metrics in sorted(baseline["tests"].items()):
            selected = sorted(
                name
                for name, evidence in metrics.items()
                if baseline_bucket(evidence) == bucket
            )
            if selected:
                lines.append(f"  {label}: {test_id}: {', '.join(selected)}")
    return "\n".join(lines)


def build_baseline_for_runs(
    *,
    runs: list[EvaluationRun],
    fingerprint: list[str],
    source: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate repeated runs and build baseline evidence with its metadata.

    The baseline flow uses this. Every run must cover the same tests and
    reproduce the same imperative execution and measurement fingerprints.

    Returns:
        ``(aggregation, baseline)``.

    Raises:
        ValueError: If test ids are duplicated, a run is missing tests, or a
            pair has no majority outcome.
        SystemExit: If runs disagree on model or reasoning effort.
    """
    environment = shared_run_environment(runs=runs)
    first_fingerprints = runs[0].test_fingerprints
    if first_fingerprints is None:
        raise ValueError("baseline runs must contain imperative test fingerprints")
    expected_test_ids = set(first_fingerprints)
    for run_number, run in enumerate(runs, start=1):
        missing_test_ids = sorted(expected_test_ids - set(run.observations))
        extra_test_ids = sorted(set(run.observations) - expected_test_ids)
        if missing_test_ids or extra_test_ids:
            raise ValueError(
                f"baseline run {run_number} has different tests: "
                f"missing={missing_test_ids}, extra={extra_test_ids}"
            )
        if run.test_fingerprints != first_fingerprints:
            raise ValueError(
                f"baseline run {run_number} produced different test fingerprints"
            )
    aggregation = aggregate_runs([run.observations for run in runs])
    meta = compute_meta(
        test_fingerprints=first_fingerprints,
        fingerprint=fingerprint,
        runs=len(runs),
        source=source,
        environment=environment,
    )
    baseline = build_baseline(aggregation=aggregation, meta=meta)
    return aggregation, baseline
