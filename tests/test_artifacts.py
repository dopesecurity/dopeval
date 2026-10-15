import json
from dataclasses import dataclass, replace

import dopeval
import pytest
from dopeval.artifacts import load_artifacts, write_artifact
from dopeval.run import (
    RunTiming,
    build_run_artifact,
    evaluation_run_from_artifact,
    run_tests,
)
from dopeval.suites import RunEnvironment


def test_write_artifact_writes_json_under_the_runs_directory(tmp_path):
    runs_dir = tmp_path / "runs" / "suite"
    path = runs_dir / "session" / "run-1.json"

    written = write_artifact(runs_dir=runs_dir, path=path, artifact={"value": "result"})

    assert written == path
    assert json.loads(path.read_text()) == {"value": "result"}


def test_write_artifact_cannot_escape_the_runs_directory(tmp_path):
    runs_dir = tmp_path / "runs" / "suite"

    with pytest.raises(ValueError, match="is outside"):
        write_artifact(
            runs_dir=runs_dir,
            path=tmp_path / "runs" / "other" / "run.json",
            artifact={"value": "result"},
        )


def test_load_artifacts_rejects_paths_outside_the_runs_directory(tmp_path):
    path = tmp_path / "outside.json"
    path.write_text(json.dumps({"value": "result"}))

    with pytest.raises(ValueError, match="is outside"):
        load_artifacts(runs_dir=tmp_path / "runs", pattern=str(path))


def test_load_artifacts_requires_a_match(tmp_path):
    with pytest.raises(SystemExit, match="no run files match"):
        load_artifacts(runs_dir=tmp_path, pattern=str(tmp_path / "*.json"))


def test_load_artifacts_rejects_duplicate_test_records(tmp_path):
    path = tmp_path / "run.json"
    path.write_text('{"tests":{"france":{},"france":{}}}')

    with pytest.raises(ValueError, match="duplicate object key: 'france'"):
        load_artifacts(runs_dir=tmp_path, pattern=str(path))


def test_imperative_artifact_round_trip_uses_test_centred_schema():
    @dopeval.execution
    def lookup(*, country: str) -> str:
        return "Paris"

    @dopeval.metric()
    def exact(result: str, *, expected: str) -> bool:
        return result == expected

    @dopeval.test
    def france() -> None:
        exact(lookup(country="France"), expected="Paris")

    timing = RunTiming(
        mode="live",
        total_duration_seconds=1.5,
        test_phase_duration_seconds=0.5,
        batch_metric_durations_seconds={"judge:exact": 0.75},
    )
    run = replace(
        run_tests(tests=(france,), prompt_sha256="prompt"), timing=timing
    )
    artifact = build_run_artifact(
        label="eval-1",
        started_at="2026-10-11T00:00:00Z",
        run=run,
    )

    assert artifact["timing"] == {
        "mode": "live",
        "total_duration_seconds": 1.5,
        "test_phase_duration_seconds": 0.5,
        "batch_metric_durations_seconds": {"judge:exact": 0.75},
    }
    assert "observations" not in artifact
    assert artifact["tests"]["france"]["execution"] == {
        "name": "lookup",
        "arguments": {"country": "France"},
        "result": "Paris",
    }
    assert artifact["tests"]["france"]["measurements"] == [
        {"metric": "exact", "arguments": {"expected": "Paris"}}
    ]
    serialized = json.loads(json.dumps(artifact))
    restored = evaluation_run_from_artifact(
        artifact=serialized, metrics=(exact.definition,)
    )
    assert restored == run
    assert (
        build_run_artifact(
            label="eval-1",
            started_at="2026-10-11T00:00:00Z",
            run=restored,
        )
        == serialized
    )


def test_imperative_artifact_without_timing_remains_backward_compatible():
    @dopeval.execution
    def execute(*, value: str) -> str:
        return value

    @dopeval.metric()
    def measured(result: str) -> bool:
        return bool(result)

    @dopeval.test
    def example() -> None:
        measured(execute(value="yes"))

    run = run_tests(tests=(example,))
    artifact = build_run_artifact(
        label="eval-1", started_at="2026-10-11T00:00:00Z", run=run
    )
    del artifact["timing"]

    restored = evaluation_run_from_artifact(
        artifact=artifact, metrics=(measured.definition,)
    )

    assert restored == replace(run, timing=None)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("total_duration_seconds", -1.0),
        ("test_phase_duration_seconds", float("inf")),
        ("batch_metric_durations_seconds", {"measured": True}),
    ],
)
def test_imperative_artifact_rejects_invalid_timing(field, value):
    @dopeval.execution
    def execute(*, value: str) -> str:
        return value

    @dopeval.metric()
    def measured(result: str) -> bool:
        return bool(result)

    @dopeval.test
    def example() -> None:
        measured(execute(value="yes"))

    artifact = build_run_artifact(
        label="eval-1",
        started_at="2026-10-11T00:00:00Z",
        run=run_tests(tests=(example,)),
    )
    artifact["timing"][field] = value

    with pytest.raises(ValueError, match="invalid run timing"):
        evaluation_run_from_artifact(artifact=artifact, metrics=(measured.definition,))


@dataclass(frozen=True)
class Opaque:
    value: str


class OpaqueCodec:
    def encode(self, value: Opaque):
        return {"value": value.value}

    def decode(self, value):
        return Opaque(value["value"])


def test_artifact_replay_reconstructs_custom_result_without_execution():
    calls = []

    @dopeval.execution(codec=OpaqueCodec())
    def lookup(*, value: str) -> Opaque:
        calls.append(value)
        return Opaque(value)

    @dopeval.metric()
    def matches(result: Opaque, *, expected: str) -> bool:
        return result.value == expected

    @dopeval.test
    def opaque() -> None:
        matches(lookup(value="stored"), expected="stored")

    live = run_tests(tests=(opaque,))
    artifact = build_run_artifact(
        label="eval-1",
        started_at="2026-10-11T00:00:00Z",
        run=live,
    )
    replay = run_tests(tests=(opaque,), replay_artifact=artifact)

    assert calls == ["stored"]
    assert replay.observations["opaque"][0].passed is True


def test_imperative_artifact_rejects_mismatched_metadata():
    @dopeval.execution
    def execute(*, value: str) -> str:
        return value

    @dopeval.metric()
    def measured(result: str) -> bool:
        return bool(result)

    @dopeval.test
    def example() -> None:
        measured(execute(value="yes"))

    run = run_tests(tests=(example,), prompt_sha256="current")
    arguments = {
        "label": "eval-1",
        "started_at": "2026-10-11T00:00:00Z",
        "run": run,
    }

    with pytest.raises(ValueError, match="environment disagrees"):
        build_run_artifact(**arguments, environment=RunEnvironment(model="other"))
    with pytest.raises(ValueError, match="prompt SHA disagrees"):
        build_run_artifact(**arguments, prompt_sha256="other")


def test_artifact_loader_rejects_measurement_observation_mismatch():
    @dopeval.execution
    def execute(*, value: str) -> str:
        return value

    @dopeval.metric()
    def measured(result: str) -> bool:
        return bool(result)

    @dopeval.test
    def example() -> None:
        measured(execute(value="yes"))

    run = run_tests(tests=(example,))
    artifact = build_run_artifact(
        label="eval-1", started_at="2026-10-11T00:00:00Z", run=run
    )
    artifact["tests"]["example"]["measurements"][0]["metric"] = "different"

    with pytest.raises(ValueError, match="measurements and observations disagree"):
        evaluation_run_from_artifact(artifact=artifact, metrics=(measured.definition,))
