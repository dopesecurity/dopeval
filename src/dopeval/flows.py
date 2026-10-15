"""The evaluation flows the framework runs for every suite.

``eval`` and ``holdout`` record runs and gate them against the committed
baseline. ``baseline`` records runs over every test and writes a candidate for
manual review and replacement.
"""

import json
import re
import shlex
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, cast

from dopeval.artifacts import load_artifacts, write_artifact
from dopeval.baseline import (
    baseline_aggregation,
    build_baseline_for_runs,
    compute_hashes,
    compute_meta,
    render_baseline_report,
    validate_environment,
    write_baseline,
)
from dopeval.baseline_diff import Baseline, render_diff
from dopeval.definitions import TestDefinition
from dopeval.gates import evaluate_gates, evaluate_new_tests, render_gate_report
from dopeval.metrics import MetricDefinition, ObservationRun, ObservationStatus
from dopeval.run import (
    EvaluationRun,
    aggregate_runs,
    build_run_artifact,
    execute_repeated_runs,
    run_tests,
    shared_run_environment,
)
from dopeval.suites import (
    LoadedSuite,
    RunEnvironment,
    Split,
    active_tests,
    load_suite,
    select_tests,
)

_LABEL = re.compile(r"^[A-Za-z0-9_.-]+$")
GATE_RESULT_FILE = "gate-result.json"
SESSION_RESULT_FILE = "session-result.json"
CANDIDATE_FILE = "baseline.json"


class Flow(str, Enum):
    """A framework-run evaluation flow."""

    EVAL = "eval"
    HOLDOUT = "holdout"
    BASELINE = "baseline"


@dataclass(frozen=True)
class FlowPolicy:
    """Which tests a flow runs, its minimum run count, and whether it gates.

    Attributes:
        split: The split the flow runs, or ``None`` for every test.
        default_runs: The default and minimum number of runs.
        gated: Whether the flow gates its runs against the committed baseline.
    """

    split: Split | None
    default_runs: int
    gated: bool


FLOW_POLICIES = {
    Flow.EVAL: FlowPolicy(split=Split.EVAL, default_runs=1, gated=True),
    Flow.HOLDOUT: FlowPolicy(split=Split.HOLDOUT, default_runs=3, gated=True),
    Flow.BASELINE: FlowPolicy(split=None, default_runs=5, gated=False),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_timing_summary(runs: list[EvaluationRun]) -> list[dict[str, Any]]:
    return [
        {
            "run": number,
            "mode": run.timing.mode,
            "total_duration_seconds": run.timing.total_duration_seconds,
            "test_phase_duration_seconds": run.timing.test_phase_duration_seconds,
            "batch_metric_durations_seconds": (
                run.timing.batch_metric_durations_seconds
            ),
        }
        for number, run in enumerate(runs, start=1)
        if run.timing is not None
    ]


def _duration_text(seconds: float) -> str:
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.1f} min"


def _metric_definitions(runs: list[EvaluationRun]) -> tuple[MetricDefinition, ...]:
    """Return current metric definitions in first-observation order."""

    definitions: dict[str, MetricDefinition] = {}
    for run in runs:
        for observations in run.observations.values():
            for observation in observations:
                previous = definitions.get(observation.metric.name)
                if previous is not None and previous != observation.metric:
                    raise ValueError(
                        f"conflicting definitions for metric {observation.metric.name!r}"
                    )
                definitions.setdefault(observation.metric.name, observation.metric)
    return tuple(definitions.values())


def _selected_tests(
    *, suite: LoadedSuite, flow: Flow
) -> tuple[TestDefinition[None], ...]:
    return select_tests(suite=suite.definition, split=FLOW_POLICIES[flow].split)


def _corpus_hash(test_fingerprints: dict[str, str]) -> str:
    return compute_hashes(test_fingerprints=test_fingerprints, fingerprint=[])[
        "corpus_sha256"
    ]


def _new_session_dir(*, suite: LoadedSuite, flow: Flow, label: str | None) -> Path:
    if label is not None and not _LABEL.match(label):
        raise SystemExit(
            f"label {label!r} may only contain letters, digits, '.', '_', '-'"
        )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}-{flow.value}" + (f"-{label}" if label else "")
    suite.runs_dir.mkdir(parents=True, exist_ok=True)
    session_dir = suite.runs_dir / name
    attempt = 1
    while True:
        try:
            session_dir.mkdir()
            return session_dir
        except FileExistsError:
            attempt += 1
            session_dir = suite.runs_dir / f"{name}-{attempt}"


def _check_run_count(*, flow: Flow, runs: int) -> None:
    minimum = FLOW_POLICIES[flow].default_runs
    if runs % 2 == 0:
        raise SystemExit(f"{runs} runs; use an odd number so every pair has a majority")
    if runs < minimum:
        raise SystemExit(f"{flow.value} needs at least {minimum} runs, got {runs}")


def render_run_summary(observations: ObservationRun) -> str:
    """Render one line per test with the metrics it failed or errored."""
    lines = [f"\n{'test':32} {'result':8} failed metrics"]
    passed_tests = 0
    for test_id, test_observations in observations.items():
        failed = [
            observation.metric.name
            + (" (error)" if observation.status is ObservationStatus.ERROR else "")
            for observation in test_observations
            if observation.status is ObservationStatus.ERROR
            or (
                observation.status is ObservationStatus.MEASURED
                and not observation.passed
            )
        ]
        passed_tests += not failed
        lines.append(
            f"{test_id:32} {'FAIL' if failed else 'PASS':8} {', '.join(failed)}"
        )
    lines.append(
        f"\n{passed_tests}/{len(observations)} tests passed every measured metric"
    )
    return "\n".join(lines)


def _record_run(
    *,
    suite: LoadedSuite,
    flow: Flow,
    label: str,
    session_dir: Path,
) -> tuple[Path, EvaluationRun]:
    """Run the flow's selected imperative tests and write one artifact."""

    definition = suite.definition
    tests = _selected_tests(suite=suite, flow=flow)
    with definition.import_context():
        prompt_sha256 = compute_hashes(
            test_fingerprints={}, fingerprint=definition.fingerprint()
        )["prompt_sha256"]
        with definition.run_fixture():
            environment = definition.environment()
            started_at = datetime.now(timezone.utc).isoformat()
            run = run_tests(
                tests=tests,
                environment=environment,
                prompt_sha256=prompt_sha256,
                on_test_start=lambda test_id: print(f"running {test_id} ..."),
            )
    fingerprints = run.test_fingerprints or {}
    run = replace(run, corpus_sha256=_corpus_hash(fingerprints))
    print(render_run_summary(run.observations))
    artifact = build_run_artifact(
        label=label,
        started_at=started_at,
        run=run,
        details={"suite": suite.name, "flow": flow.value},
    )
    path = write_artifact(
        runs_dir=suite.runs_dir, path=session_dir / f"{label}.json", artifact=artifact
    )
    print(f"\nwrote {path}")
    return path, run


def record_run(
    *,
    suite: LoadedSuite,
    flow: Flow,
    label: str,
    session_dir: Path,
) -> Path:
    """Record one run and return its artifact path."""

    path, _ = _record_run(
        suite=suite,
        flow=flow,
        label=label,
        session_dir=session_dir,
    )
    return path


def _record_run_worker(
    label: str,
    *,
    suite_path: Path,
    runs_dir: Path,
    flow: Flow,
    session_dir: Path,
) -> tuple[Path, EvaluationRun]:
    suite = replace(load_suite(suite_path), runs_dir=runs_dir)
    return _record_run(
        suite=suite,
        flow=flow,
        label=label,
        session_dir=session_dir,
    )


def record_runs(
    *,
    suite: LoadedSuite,
    flow: Flow,
    runs: int,
    session_dir: Path,
) -> tuple[str, list[EvaluationRun]]:
    """Record runs and return their artifact glob and in-memory results.

    A single run executes in-process. Several runs execute in spawned worker
    processes that re-import the suite from its absolute directory path.
    """
    if runs == 1:
        _, run = _record_run(
            suite=suite,
            flow=flow,
            label=f"{flow.value}-1",
            session_dir=session_dir,
        )
        evaluation_runs = [run]
    else:
        recorded = execute_repeated_runs(
            run_once=partial(
                _record_run_worker,
                suite_path=suite.path.resolve(),
                runs_dir=suite.runs_dir,
                flow=flow,
                session_dir=session_dir,
            ),
            run_count=runs,
            label_prefix=flow.value,
        )
        evaluation_runs = [run for _, run in recorded]
    return str(session_dir / f"{flow.value}-*.json"), evaluation_runs


def _load_runs(
    *,
    suite: LoadedSuite,
    flow: Flow,
    pattern: str,
) -> list[EvaluationRun]:
    """Remeasure matching artifacts through the current imperative tests."""

    tests = _selected_tests(suite=suite, flow=flow)
    runs = []
    for path, artifact in load_artifacts(runs_dir=suite.runs_dir, pattern=pattern):
        print(f"loaded {path}")
        with suite.definition.import_context():
            with suite.definition.run_fixture():
                current_environment = suite.definition.environment()
                environment = RunEnvironment(
                    judge=current_environment.judge,
                    model=artifact.get("model"),
                    reasoning_effort=artifact.get("reasoning_effort"),
                )
                run = run_tests(
                    tests=tests,
                    environment=environment,
                    prompt_sha256=artifact.get("prompt_sha256"),
                    replay_artifact=artifact,
                )
        run = replace(
            run,
            corpus_sha256=_corpus_hash(run.test_fingerprints or {}),
        )
        runs.append(run)
    _check_run_count(flow=flow, runs=len(runs))
    return runs


def _verify_run_hashes(
    *, runs: list[EvaluationRun], prompt_sha256: str, test_fingerprints: dict[str, str]
) -> bool:
    """Verify system provenance and current traces for each selected run."""

    verified = True
    for run in runs:
        if run.prompt_sha256 is None:
            verified = False
        elif run.prompt_sha256 != prompt_sha256:
            raise SystemExit(
                "runs were recorded with a different fingerprint or corpus than the "
                "working tree; record them again"
            )
        fingerprints = run.test_fingerprints
        if fingerprints is None:
            verified = False
            continue
        expected = {
            test_id: test_fingerprints[test_id]
            for test_id in fingerprints
            if test_id in test_fingerprints
        }
        if fingerprints != expected:
            raise SystemExit(
                "runs produced different test fingerprints than the working tree; "
                "record them again"
            )
    return verified


def _selected_observations(
    runs: list[EvaluationRun], test_ids: list[str]
) -> list[ObservationRun]:
    selected = set(test_ids)
    observation_runs = []
    for run_number, run in enumerate(runs, start=1):
        missing_test_ids = sorted(selected - set(run.observations))
        if missing_test_ids:
            raise ValueError(
                f"gate run {run_number} is missing tests: {missing_test_ids}"
            )
        observation_runs.append(
            {
                test_id: observations
                for test_id, observations in run.observations.items()
                if test_id in selected
            }
        )
    return observation_runs


def _check_metric_coverage(
    observation_runs: list[ObservationRun],
    baseline: dict[str, Any],
    metric_names: set[str],
) -> None:
    for run_number, run in enumerate(observation_runs, start=1):
        missing_pairs = sorted(
            (test_id, metric_name)
            for test_id, test in baseline["tests"].items()
            for metric_name in test["metrics"].keys() & metric_names
            if metric_name
            not in {observation.metric.name for observation in run[test_id]}
        )
        if missing_pairs:
            raise ValueError(
                f"gate run {run_number} is missing baseline metrics: {missing_pairs}"
            )


def _baseline_with_observed_metric_topology(
    baseline: dict[str, Any], observation_runs: list[ObservationRun]
) -> dict[str, Any]:
    observed_pairs = {
        (test_id, observation.metric.name)
        for run in observation_runs
        for test_id, observations in run.items()
        for observation in observations
    }
    return {
        **baseline,
        "tests": {
            test_id: {
                metric_name: evidence
                for metric_name, evidence in test.items()
                if (test_id, metric_name) in observed_pairs
            }
            for test_id, test in baseline["tests"].items()
        },
    }


def gate_runs(
    *,
    runs: list[EvaluationRun],
    baseline: dict[str, Any],
    test_ids: list[str],
    metrics: tuple[MetricDefinition, ...],
) -> dict[str, Any]:
    """Gate runs for ``test_ids`` against a stored baseline.

    Tests the baseline records are known: their observations are aggregated
    and gated by the gates defined on ``metrics`` against the baseline
    projected onto them. Tests the baseline does not record yet are new: every
    gated metric measured for them must pass by majority. Observations for
    other tests are ignored.

    Returns:
        The ``evaluate_gates`` result for the known tests, with the new tests'
        results added and listed as ``new_tests``.

    Raises:
        ValueError: If a run is missing any of ``test_ids``, or omits a gated
            metric the baseline recorded for a known test.
    """
    observation_runs = _selected_observations(runs, test_ids)
    known_ids = [test_id for test_id in test_ids if test_id in baseline["tests"]]
    new_ids = [test_id for test_id in test_ids if test_id not in baseline["tests"]]
    known_runs = [
        {test_id: run[test_id] for test_id in known_ids} for run in observation_runs
    ]
    new_runs = [
        {test_id: run[test_id] for test_id in new_ids} for run in observation_runs
    ]
    known_metric_names = {
        observation.metric.name
        for run in known_runs
        for observations in run.values()
        for observation in observations
    }
    known_metrics = tuple(
        metric for metric in metrics if metric.name in known_metric_names
    )
    projected_baseline = baseline_aggregation(
        baseline=_baseline_with_observed_metric_topology(baseline, known_runs),
        test_ids=known_ids,
        metrics=known_metrics,
    )
    _check_metric_coverage(
        known_runs,
        projected_baseline,
        {metric.name for metric in known_metrics if metric.gates},
    )
    known: dict[str, Any] = (
        evaluate_gates(
            aggregation=aggregate_runs(known_runs),
            metrics=known_metrics,
            baseline=projected_baseline,
        )
        if known_ids
        else {"ok": True, "results": []}
    )
    new_results = evaluate_new_tests(
        aggregation=aggregate_runs(new_runs), metrics=metrics
    )
    measured = {
        observation.metric.name
        for run in observation_runs
        for observations in run.values()
        for observation in observations
    }
    return {
        "ok": known["ok"] and all(result["passed"] for result in new_results),
        "results": known["results"] + new_results,
        "report_only_metrics": sorted(
            measured - {metric.name for metric in metrics if metric.gates}
        ),
        "new_tests": new_ids,
    }


def _gate_test_ids(*, suite: LoadedSuite, flow: Flow) -> list[str]:
    split = cast(Split, FLOW_POLICIES[flow].split)
    split_ids = [test.id for test in select_tests(suite=suite.definition, split=split)]
    if not split_ids:
        raise SystemExit(f"the {split.value} split has no tests")
    return split_ids


def _check_baseline_measures_gated_metrics(
    *,
    suite: LoadedSuite,
    baseline: dict[str, Any],
    runs: list[EvaluationRun],
    test_ids: list[str],
    metrics: tuple[MetricDefinition, ...],
) -> None:
    evidenced = {
        (test_id, metric_name)
        for test_id, test in baseline["tests"].items()
        for metric_name in test
    }
    measured = {
        (test_id, observation.metric.name)
        for run in runs
        for test_id in test_ids
        if test_id in baseline["tests"]
        for observation in run.observations.get(test_id, [])
    }
    gated_metrics = {metric.name for metric in metrics if metric.gates}
    missing = sorted(
        (test_id, metric_name)
        for test_id, metric_name in measured - evidenced
        if metric_name in gated_metrics
    )
    if missing:
        raise SystemExit(
            f"the committed baseline has no evidence for gated test/metric pairs "
            f"{missing}, so their gates cannot be checked; build one with `python -m "
            f"dopeval {shlex.quote(str(suite.path))} baseline`, then replace the committed "
            "baseline with the reviewed candidate"
        )


def run_gated_flow(
    *,
    suite: LoadedSuite,
    flow: Flow,
    runs: int | None = None,
    label: str | None = None,
    from_artifacts: str | None = None,
) -> bool:
    """Record (or load) runs for ``eval`` or ``holdout`` and gate them.

    Writes ``gate-result.json`` to a new session directory and returns whether
    every gate passed.

    Raises:
        SystemExit: If there is no committed baseline, the flow's split has no
            tests, the run count is invalid, or the runs measured a gated metric
            on a test the baseline records but the baseline has no evidence for
            that metric.
    """
    command_started_at = _utc_now()
    command_started = time.monotonic()
    if not FLOW_POLICIES[flow].gated:
        raise ValueError(f"{flow.value} is not a gated flow")
    run_count = FLOW_POLICIES[flow].default_runs if runs is None else runs
    _check_run_count(flow=flow, runs=run_count)
    if not suite.baseline_path.exists():
        raise SystemExit(
            f"no baseline at {suite.baseline_path}; build one with "
            f"`python -m dopeval {shlex.quote(str(suite.path))} baseline`, then replace the "
            "committed baseline with the reviewed candidate"
        )
    baseline = json.loads(suite.baseline_path.read_text())
    selected_ids = _gate_test_ids(suite=suite, flow=flow)
    session_dir = _new_session_dir(suite=suite, flow=flow, label=label)

    if from_artifacts is None:
        pattern, evaluation_runs = record_runs(
            suite=suite,
            flow=flow,
            runs=run_count,
            session_dir=session_dir,
        )
    else:
        pattern = from_artifacts
        evaluation_runs = _load_runs(suite=suite, flow=flow, pattern=pattern)
    metrics = _metric_definitions(evaluation_runs)
    _check_baseline_measures_gated_metrics(
        suite=suite,
        baseline=baseline,
        runs=evaluation_runs,
        test_ids=selected_ids,
        metrics=metrics,
    )
    selected_fingerprints = evaluation_runs[0].test_fingerprints or {}
    current_fingerprints = {
        test_id: fingerprint
        for test_id, fingerprint in baseline.get("meta", {})
        .get("test_fingerprints", {})
        .items()
        if test_id in {test.id for test in active_tests(suite.definition)}
    }
    current_fingerprints.update(selected_fingerprints)
    with suite.definition.import_context():
        fingerprint = suite.definition.fingerprint()
    meta = compute_meta(
        test_fingerprints=current_fingerprints,
        fingerprint=fingerprint,
        runs=len(evaluation_runs),
        source=suite.name,
        environment=shared_run_environment(runs=evaluation_runs),
    )
    fingerprint_verified = _verify_run_hashes(
        runs=evaluation_runs,
        prompt_sha256=cast(str, meta["prompt_sha256"]),
        test_fingerprints=evaluation_runs[0].test_fingerprints or {},
    )
    if not fingerprint_verified:
        print(
            "WARN some runs do not record their fingerprint, so their provenance "
            "cannot be fully verified"
        )
    drift = validate_environment(baseline, meta)
    result = gate_runs(
        runs=evaluation_runs,
        baseline=baseline,
        test_ids=selected_ids,
        metrics=metrics,
    )
    if drift:
        print(f"WARN baseline environment drift in: {', '.join(drift)}")
        print(
            "     (fingerprint, corpus, or environment changed since the baseline "
            "was accepted — regressions may be expected)"
        )
    print(f"\n{render_gate_report(result=result, title=f'{flow.value} gate')}")
    command_finished_at = _utc_now()
    command_duration = time.monotonic() - command_started
    path = write_artifact(
        runs_dir=suite.runs_dir,
        path=session_dir / GATE_RESULT_FILE,
        artifact={
            "suite": suite.name,
            "flow": flow.value,
            "started_at": command_started_at,
            "finished_at": command_finished_at,
            "duration_seconds": command_duration,
            "run_timings": _run_timing_summary(evaluation_runs),
            "ok": result["ok"],
            "fingerprint_verified": fingerprint_verified,
            "source_artifacts": pattern,
            "meta": meta,
            "drift": drift,
            "result": result,
        },
    )
    print(f"wrote {path}")
    print(f"overall time: {_duration_text(command_duration)}")
    return cast(bool, result["ok"])


def run_baseline_flow(
    *,
    suite: LoadedSuite,
    runs: int | None = None,
    label: str | None = None,
    from_artifacts: str | None = None,
) -> Path:
    """Record (or load) runs over every test and write a candidate baseline.

    The committed baseline is not changed. The printed copy command lets the
    author replace it manually after reviewing the semantic diff.

    Returns:
        The candidate baseline path, ``<session>/baseline.json``.
    """
    flow = Flow.BASELINE
    command_started_at = _utc_now()
    command_started = time.monotonic()
    run_count = FLOW_POLICIES[flow].default_runs if runs is None else runs
    _check_run_count(flow=flow, runs=run_count)
    session_dir = _new_session_dir(suite=suite, flow=flow, label=label)

    if from_artifacts is None:
        pattern, evaluation_runs = record_runs(
            suite=suite,
            flow=flow,
            runs=run_count,
            session_dir=session_dir,
        )
    else:
        pattern = from_artifacts
        evaluation_runs = _load_runs(suite=suite, flow=flow, pattern=pattern)
    if from_artifacts is not None:
        for number, run in enumerate(evaluation_runs, start=1):
            write_artifact(
                runs_dir=suite.runs_dir,
                path=session_dir / f"baseline-{number}.json",
                artifact=build_run_artifact(
                    label=f"baseline-{number}",
                    started_at=datetime.now(timezone.utc).isoformat(),
                    run=run,
                    details={"suite": suite.name, "flow": flow.value},
                ),
            )
    with suite.definition.import_context():
        fingerprint = suite.definition.fingerprint()
    aggregation, candidate = build_baseline_for_runs(
        runs=evaluation_runs,
        fingerprint=fingerprint,
        source=suite.name,
    )
    if not _verify_run_hashes(
        runs=evaluation_runs,
        prompt_sha256=candidate["meta"]["prompt_sha256"],
        test_fingerprints=candidate["meta"]["test_fingerprints"],
    ):
        raise SystemExit(
            "baseline runs must record the fingerprint and corpus they ran with; "
            "record them again"
        )
    path = session_dir / CANDIDATE_FILE
    write_baseline(candidate, path)
    print(f"\n{render_baseline_report(aggregation=aggregation, baseline=candidate)}")
    if suite.baseline_path.exists():
        committed = json.loads(suite.baseline_path.read_text())
        print("\n=== changes from the committed baseline ===")
        print(render_diff(cast(Baseline, committed), cast(Baseline, candidate)), end="")
    print(f"\ncandidate baseline: {path}")
    copy_command = shlex.join(("cp", str(path), str(suite.baseline_path)))
    print(f"replace committed baseline after review: {copy_command}")
    command_finished_at = _utc_now()
    command_duration = time.monotonic() - command_started
    session_result = session_dir / SESSION_RESULT_FILE
    write_artifact(
        runs_dir=suite.runs_dir,
        path=session_result,
        artifact={
            "suite": suite.name,
            "flow": flow.value,
            "started_at": command_started_at,
            "finished_at": command_finished_at,
            "duration_seconds": command_duration,
            "source_artifacts": pattern,
            "candidate": str(path),
            "run_timings": _run_timing_summary(evaluation_runs),
        },
    )
    print(f"wrote {session_result}")
    print(f"overall time: {_duration_text(command_duration)}")
    return path
