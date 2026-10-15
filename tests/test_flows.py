import json
import shlex
import shutil
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import dopeval
import dopeval.flows as flow_module
import pytest
from dopeval.flows import (
    SESSION_RESULT_FILE,
    Flow,
    _load_runs,
    record_run,
    run_baseline_flow,
    run_gated_flow,
)
from dopeval.suites import RunEnvironment, load_suite
from dopeval.suites import TestSplits as SplitManifest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example"
EXAMPLE = load_suite(EXAMPLE_DIR)
with EXAMPLE.definition.import_context():
    example_suite = sys.modules[EXAMPLE.definition.fingerprint.__module__]


def _suite(root):
    return replace(
        EXAMPLE,
        baseline_path=root / "baseline.json",
        runs_dir=root / "runs" / "example",
    )


@pytest.fixture(scope="module")
def recorded_baseline(tmp_path_factory):
    suite = _suite(tmp_path_factory.mktemp("recorded"))
    candidate = run_baseline_flow(suite=suite)
    return suite, candidate.parent


@pytest.fixture
def suite_and_session(tmp_path, recorded_baseline):
    _, recorded_session = recorded_baseline
    suite = _suite(tmp_path)
    session_dir = suite.runs_dir / recorded_session.name
    shutil.copytree(recorded_session, session_dir)
    return suite, session_dir


@pytest.fixture
def committed_suite(suite_and_session):
    suite, session_dir = suite_and_session
    shutil.copy(session_dir / "baseline.json", suite.baseline_path)
    return suite


def _gate_results(suite):
    return [
        json.loads(path.read_text())
        for path in sorted(suite.runs_dir.glob("*/gate-result.json"))
    ]


@pytest.mark.parametrize("flow", [Flow.EVAL, Flow.HOLDOUT])
def test_gated_flow_persists_command_and_per_run_timings(
    committed_suite, monkeypatch, flow
):
    pattern = str(committed_suite.runs_dir / "*-baseline" / "baseline-*.json")
    timestamps = iter(("2026-10-11T00:00:00+00:00", "2026-10-11T00:00:07+00:00"))
    monotonic = iter((20.0, 27.0))
    monkeypatch.setattr(flow_module, "_utc_now", lambda: next(timestamps))
    monkeypatch.setattr(flow_module.time, "monotonic", lambda: next(monotonic))

    assert run_gated_flow(
        suite=committed_suite,
        flow=flow,
        from_artifacts=pattern,
    )

    result = _gate_results(committed_suite)[0]
    assert (
        result["started_at"],
        result["finished_at"],
        result["duration_seconds"],
    ) == (
        "2026-10-11T00:00:00+00:00",
        "2026-10-11T00:00:07+00:00",
        7.0,
    )
    assert len(result["run_timings"]) == 5
    assert {timing["mode"] for timing in result["run_timings"]} == {"replay"}
    assert all(
        "batch_metric_durations_seconds" in timing for timing in result["run_timings"]
    )


def test_baseline_flow_writes_timed_session_result_without_changing_candidate_schema(
    suite_and_session, monkeypatch
):
    suite, session_dir = suite_and_session
    pattern = str(session_dir / "baseline-*.json")
    timestamps = iter(("2026-10-11T01:00:00+00:00", "2026-10-11T01:00:09+00:00"))
    monotonic = iter((30.0, 39.0))
    monkeypatch.setattr(flow_module, "_utc_now", lambda: next(timestamps))
    monkeypatch.setattr(flow_module.time, "monotonic", lambda: next(monotonic))

    candidate_path = run_baseline_flow(suite=suite, from_artifacts=pattern)

    candidate = json.loads(candidate_path.read_text())
    result = json.loads((candidate_path.parent / SESSION_RESULT_FILE).read_text())
    assert "timing" not in candidate["meta"]
    assert "duration_seconds" not in candidate["meta"]
    assert result["duration_seconds"] == 9.0
    assert result["started_at"].endswith("+00:00")
    assert result["finished_at"].endswith("+00:00")
    assert len(result["run_timings"]) == 5
    assert {timing["mode"] for timing in result["run_timings"]} == {"replay"}


def test_fixture_teardown_runs_when_a_test_fails(tmp_path):
    events = []

    @contextmanager
    def run_fixture():
        events.append("setup")
        try:
            yield
        finally:
            events.append("teardown")

    @dopeval.execution
    def failing_execution(*, country: str) -> str:
        raise RuntimeError(country)

    @dopeval.test
    def failing_test() -> None:
        result = failing_execution(country="France")
        example_suite.answer_is_complete(result)

    suite = _suite(tmp_path)
    suite = replace(
        suite,
        definition=replace(
            suite.definition,
            splits=SplitManifest(eval=(failing_test,), holdout=()),
            run_fixture=run_fixture,
        ),
    )

    with pytest.raises(RuntimeError, match="France"):
        record_run(
            suite=suite,
            flow=Flow.EVAL,
            label="eval-1",
            session_dir=suite.runs_dir / "session",
        )

    assert events == ["setup", "teardown"]


def test_baseline_flow_writes_candidate_and_leaves_committed_baseline(
    recorded_baseline,
):
    suite, session_dir = recorded_baseline

    candidate = json.loads((session_dir / "baseline.json").read_text())

    assert sorted(path.name for path in session_dir.glob("baseline-*.json")) == [
        f"baseline-{number}.json" for number in range(1, 6)
    ]
    assert not suite.baseline_path.exists()
    assert candidate["meta"]["source"] == "example"
    assert candidate["meta"]["runs"] == 5
    assert candidate["tests"]["australia"]["capital_city_matches"] == {
        "stable": True,
        "passed": True,
    }
    assert candidate["tests"]["australia"]["population_accuracy"] == {
        "stable": True,
        "passed": False,
        "score": 0.0,
    }
    assert candidate["tests"]["australia"]["answer_is_complete"] == {
        "stable": True,
        "passed": False,
    }


def test_baseline_flow_prints_candidate_diff_and_shell_safe_copy_command(
    committed_suite, capsys
):
    original = committed_suite.baseline_path.read_bytes()
    pattern = str(committed_suite.runs_dir / "*-baseline" / "baseline-*.json")

    candidate = run_baseline_flow(suite=committed_suite, from_artifacts=pattern)

    output = capsys.readouterr().out
    command = shlex.join(("cp", str(candidate), str(committed_suite.baseline_path)))
    assert "=== changes from the committed baseline ===" in output
    assert f"candidate baseline: {candidate}" in output
    assert f"replace committed baseline after review: {command}" in output
    assert committed_suite.baseline_path.read_bytes() == original


def test_eval_flow_passes_against_baseline_from_same_system(committed_suite):
    assert run_gated_flow(suite=committed_suite, flow=Flow.EVAL) is True
    assert [
        (result["flow"], result["ok"], result["fingerprint_verified"])
        for result in _gate_results(committed_suite)
    ] == [("eval", True, True)]


def test_eval_flow_fails_when_pinned_test_regresses(committed_suite, monkeypatch):
    monkeypatch.setitem(
        example_suite.MOCK_LLM_RESPONSES,
        "france",
        example_suite.CountryFacts(capital="Lyon", population=68_000_000),
    )

    assert run_gated_flow(suite=committed_suite, flow=Flow.EVAL) is False
    assert _gate_results(committed_suite)[0]["ok"] is False


@pytest.mark.parametrize(
    ("new_test", "ok"),
    [("japan", True), ("australia", False)],
    ids=[
        "Passing test missing from baseline passes",
        "Failing test missing from baseline fails",
    ],
)
def test_eval_flow_gates_tests_missing_from_baseline_by_majority(
    committed_suite, new_test, ok
):
    baseline = json.loads(committed_suite.baseline_path.read_text())
    del baseline["tests"][new_test]
    committed_suite.baseline_path.write_text(json.dumps(baseline))

    assert run_gated_flow(suite=committed_suite, flow=Flow.EVAL) is ok
    assert _gate_results(committed_suite)[0]["result"]["new_tests"] == [new_test]


def test_gated_flow_refuses_baseline_without_evidence_for_a_gated_pair(
    committed_suite,
):
    baseline = json.loads(committed_suite.baseline_path.read_text())
    del baseline["tests"]["japan"]["capital_city_matches"]
    committed_suite.baseline_path.write_text(json.dumps(baseline))

    with pytest.raises(
        SystemExit,
        match=(
            r"no evidence for gated test/metric pairs "
            r"\[\('japan', 'capital_city_matches'\)\]"
        ),
    ):
        run_gated_flow(suite=committed_suite, flow=Flow.EVAL)


def test_eval_flow_allows_current_test_to_remove_a_metric(committed_suite):
    @dopeval.test(id="france")
    def france_without_completeness() -> None:
        result = example_suite.ask_mock_llm_for_country_facts(country="France")
        example_suite.capital_city_matches(result, expected="Paris")
        example_suite.population_accuracy(result, expected=68_000_000)

    definition = committed_suite.definition
    suite = replace(
        committed_suite,
        definition=replace(
            definition,
            splits=SplitManifest(
                eval=(france_without_completeness, *definition.splits.eval[1:]),
                holdout=definition.splits.holdout,
            ),
        ),
    )

    assert run_gated_flow(suite=suite, flow=Flow.EVAL) is True

    artifact = json.loads(next(suite.runs_dir.glob("*-eval/eval-1.json")).read_text())
    assert list(artifact["tests"]) == ["france", "japan", "australia"]


def test_holdout_flow_refuses_split_without_tests(committed_suite):
    definition = committed_suite.definition
    suite = replace(
        committed_suite,
        definition=replace(
            definition,
            splits=SplitManifest(eval=definition.splits.eval, holdout=()),
        ),
    )

    with pytest.raises(SystemExit, match="the holdout split has no tests"):
        run_gated_flow(suite=suite, flow=Flow.HOLDOUT)


def test_eval_flow_artifact_contains_complete_eval_split(committed_suite):
    run_gated_flow(suite=committed_suite, flow=Flow.EVAL)

    artifact = json.loads(
        next(committed_suite.runs_dir.glob("*-eval/eval-1.json")).read_text()
    )
    assert list(artifact["tests"]) == ["france", "japan", "australia"]
    assert artifact["tests"]["france"]["execution"]["result"] == {
        "capital": "Paris",
        "population": 68_000_000,
    }
    assert (artifact["suite"], artifact["flow"]) == ("example", "eval")


def test_holdout_flow_reloads_absolute_suite_path_in_spawned_workers(
    committed_suite,
):
    assert committed_suite.path == EXAMPLE_DIR
    assert run_gated_flow(suite=committed_suite, flow=Flow.HOLDOUT) is True
    assert len(list(committed_suite.runs_dir.glob("*-holdout/holdout-*.json"))) == 3


def test_gated_flow_regates_saved_artifacts_without_recording(committed_suite):
    pattern = str(committed_suite.runs_dir / "*-baseline" / "baseline-*.json")

    ok = run_gated_flow(
        suite=committed_suite, flow=Flow.HOLDOUT, label="regate", from_artifacts=pattern
    )

    session_dir = next(committed_suite.runs_dir.glob("*-holdout-regate"))
    assert ok is True
    assert [path.name for path in session_dir.iterdir()] == ["gate-result.json"]
    assert _gate_results(committed_suite)[0]["fingerprint_verified"] is True


def test_artifact_replay_uses_current_judge_and_recorded_execution_environment(
    suite_and_session,
):
    suite, session_dir = suite_and_session
    artifact_path = session_dir / "baseline-1.json"
    artifact = json.loads(artifact_path.read_text())
    artifact.update(judge="judge-a", model="artifact-model", reasoning_effort="high")
    artifact_path.write_text(json.dumps(artifact))
    events = []

    @contextmanager
    def run_fixture():
        events.append("setup")
        try:
            yield
        finally:
            events.append("teardown")

    def environment():
        events.append("environment")
        return RunEnvironment(
            judge="judge-b", model="current-model", reasoning_effort="low"
        )

    suite = replace(
        suite,
        definition=replace(
            suite.definition,
            environment=environment,
            run_fixture=run_fixture,
        ),
    )

    runs = _load_runs(suite=suite, flow=Flow.EVAL, pattern=str(artifact_path))

    assert runs[0].environment == RunEnvironment(
        judge="judge-b", model="artifact-model", reasoning_effort="high"
    )
    assert events == ["setup", "environment", "teardown"]


def test_gated_flow_without_baseline_exits_with_guidance(tmp_path):
    with pytest.raises(SystemExit, match="no baseline at .*example baseline"):
        run_gated_flow(suite=_suite(tmp_path), flow=Flow.HOLDOUT)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"flow": Flow.EVAL, "runs": 0}, "use an odd number"),
        ({"flow": Flow.EVAL, "runs": 2}, "use an odd number"),
        ({"flow": Flow.HOLDOUT, "runs": 1}, "holdout needs at least 3 runs"),
        ({"flow": Flow.EVAL, "label": "bad/label"}, "label 'bad/label' may only"),
    ],
    ids=[
        "Zero run count",
        "Even run count",
        "Run count below flow default",
        "Label with path separator",
    ],
)
def test_gated_flow_rejects_invalid_requests(committed_suite, values, message):
    with pytest.raises(SystemExit, match=message):
        run_gated_flow(suite=committed_suite, **values)


def test_baseline_flow_rejects_zero_runs(committed_suite):
    with pytest.raises(SystemExit, match="use an odd number"):
        run_baseline_flow(suite=committed_suite, runs=0)


def _write_legacy_artifacts(suite, session_dir):
    legacy_dir = suite.runs_dir / "legacy"
    legacy_dir.mkdir()
    for path in session_dir.glob("baseline-*.json"):
        artifact = json.loads(path.read_text())
        del artifact["prompt_sha256"], artifact["corpus_sha256"]
        (legacy_dir / path.name).write_text(json.dumps(artifact))
    return str(legacy_dir / "baseline-*.json")


@pytest.mark.parametrize(
    "run_flow",
    [
        run_baseline_flow,
        partial(run_gated_flow, flow=Flow.HOLDOUT),
    ],
    ids=["Baseline flow", "Holdout flow"],
)
def test_flows_reject_runs_recorded_with_another_fingerprint(
    committed_suite, monkeypatch, run_flow
):
    pattern = str(committed_suite.runs_dir / "*-baseline" / "baseline-*.json")
    monkeypatch.setitem(
        example_suite.MOCK_LLM_RESPONSES,
        "australia",
        example_suite.CountryFacts(capital="Canberra", population=27_000_000),
    )

    with pytest.raises(SystemExit, match="different fingerprint or corpus"):
        run_flow(suite=committed_suite, from_artifacts=pattern)


def test_baseline_flow_rejects_runs_without_recorded_fingerprints(suite_and_session):
    suite, session_dir = suite_and_session

    with pytest.raises(SystemExit, match="must record the fingerprint"):
        run_baseline_flow(
            suite=suite, from_artifacts=_write_legacy_artifacts(suite, session_dir)
        )


def test_gated_flow_accepts_runs_without_recorded_fingerprints_unverified(
    committed_suite,
):
    session_dir = next(committed_suite.runs_dir.glob("*-baseline"))
    pattern = _write_legacy_artifacts(committed_suite, session_dir)

    ok = run_gated_flow(
        suite=committed_suite, flow=Flow.HOLDOUT, from_artifacts=pattern
    )

    assert ok is True
    assert _gate_results(committed_suite)[0]["fingerprint_verified"] is False


def _write_lazy_import_suite(root, name, value):
    suite_dir = root / name
    suite_dir.mkdir()
    events = suite_dir / "events.txt"
    (suite_dir / "helper.py").write_text(
        f"VALUE = {value!r}\n"
        f"EVENTS = {str(events)!r}\n"
        "resource = None\n"
        "def record(event):\n"
        "    with open(EVENTS, 'a') as stream:\n"
        "        stream.write(event + '\\n')\n"
    )
    (suite_dir / "suite.py").write_text(
        "from contextlib import contextmanager\n"
        "import dopeval\n"
        "import helper\n"
        "from dopeval.suites import RunEnvironment\n\n"
        "HELPER_ID = id(helper)\n\n"
        "@dopeval.execution\n"
        "def execute(*, expected: str) -> str:\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "    helper.record('execution')\n"
        "    return helper.VALUE\n\n"
        "@dopeval.metric()\n"
        "def ordinary(result: str, *, expected: str) -> bool:\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "    helper.record('metric')\n"
        "    return result == expected == helper.VALUE\n\n"
        "def evaluate(requests: list[str]) -> list[bool]:\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "    helper.record('batch')\n"
        "    return [request == helper.VALUE for request in requests]\n\n"
        "@dopeval.batch_metric(evaluate=evaluate)\n"
        "def batched(result: str, *, expected: str) -> str:\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "    helper.record('batch-request')\n"
        "    return result if expected == helper.VALUE else ''\n\n"
        "def check_case() -> None:\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "    helper.record('test')\n"
        "    result = execute(expected=helper.VALUE)\n"
        "    ordinary(result, expected=helper.VALUE)\n"
        "    batched(result, expected=helper.VALUE)\n\n"
        "eval_case = dopeval.test(id='eval_case')(check_case)\n"
        "holdout_case = dopeval.test(id='holdout_case')(check_case)\n"
        "SPLITS = dopeval.TestSplits(eval=(eval_case,), holdout=(holdout_case,))\n\n"
        "def fingerprint():\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID\n"
        "    helper.resource = 'fingerprinted'\n"
        "    helper.record('fingerprint')\n"
        "    return [helper.VALUE]\n\n"
        "def environment():\n"
        "    import helper\n"
        "    assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "    helper.record('environment')\n"
        "    return RunEnvironment(model=helper.VALUE)\n\n"
        "@contextmanager\n"
        "def run_fixture():\n"
        "    assert id(helper) == HELPER_ID and helper.resource == 'fingerprinted'\n"
        "    helper.resource = helper.VALUE\n"
        "    helper.record('setup')\n"
        "    try:\n"
        "        yield\n"
        "    finally:\n"
        "        assert id(helper) == HELPER_ID and helper.resource == helper.VALUE\n"
        "        helper.resource = 'fingerprinted'\n"
        "        helper.record('teardown')\n"
    )
    return load_suite(suite_dir), events


def test_suite_import_context_covers_full_live_replay_and_metadata_lifecycle(
    tmp_path, monkeypatch
):
    suite, events_path = _write_lazy_import_suite(tmp_path, "lazy", "lazy-value")
    suite = replace(suite, runs_dir=tmp_path / "runs" / "lazy")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    original_path = sys.path.copy()

    source_dir = suite.runs_dir / "source"
    artifact_path = record_run(
        suite=suite,
        flow=Flow.BASELINE,
        label="baseline-source",
        session_dir=source_dir,
    )
    artifact = json.loads(artifact_path.read_text())
    assert artifact["model"] == "lazy-value"
    assert {
        test_id: record["execution"]["result"]
        for test_id, record in artifact["tests"].items()
    } == {"eval_case": "lazy-value", "holdout_case": "lazy-value"}

    for number in range(1, 6):
        shutil.copy(artifact_path, source_dir / f"replay-{number}.json")
    artifact_path.unlink()
    pattern = str(source_dir / "replay-*.json")
    candidate = run_baseline_flow(suite=suite, from_artifacts=pattern)
    shutil.copy(candidate, suite.baseline_path)
    assert (
        run_gated_flow(
            suite=suite,
            flow=Flow.EVAL,
            from_artifacts=pattern,
        )
        is True
    )
    assert run_gated_flow(suite=suite, flow=Flow.HOLDOUT) is True

    events = events_path.read_text().splitlines()
    assert "fingerprint" in events
    assert "environment" in events
    assert "test" in events
    assert "execution" in events
    assert "metric" in events
    assert "batch-request" in events
    assert "batch" in events
    assert events.index("setup") < events.index("batch") < events.index("teardown")
    assert sys.path == original_path
    assert "helper" not in sys.modules
    package = suite.definition.fingerprint.__module__.partition(".")[0]
    assert not any(
        name == package or name.startswith(f"{package}.") for name in sys.modules
    )


def test_suite_import_context_isolates_same_named_lazy_siblings(tmp_path, monkeypatch):
    original = type(sys)("helper")
    original.VALUE = "original"
    monkeypatch.setitem(sys.modules, "helper", original)
    first, _ = _write_lazy_import_suite(tmp_path, "first", "first")
    second, _ = _write_lazy_import_suite(tmp_path, "second", "second")

    for suite, expected in ((first, "first"), (second, "second"), (first, "first")):
        suite = replace(suite, runs_dir=tmp_path / "runs" / suite.name)
        path = record_run(
            suite=suite,
            flow=Flow.EVAL,
            label="eval-1",
            session_dir=suite.runs_dir / f"session-{expected}",
        )
        artifact = json.loads(path.read_text())
        assert artifact["tests"]["eval_case"]["execution"]["result"] == expected
        assert sys.modules["helper"] is original


def test_batch_metric_measures_the_whole_run_into_the_artifact(tmp_path, monkeypatch):
    monkeypatch.delitem(example_suite.MOCK_LLM_RESPONSES, "france")
    suite = _suite(tmp_path)

    path = record_run(
        suite=suite,
        flow=Flow.EVAL,
        label="eval-1",
        session_dir=suite.runs_dir / "session",
    )

    tests = json.loads(path.read_text())["tests"]
    assert {
        test_id: {
            observation["metric"]: observation["passed"]
            for observation in record["observations"]
        }["answer_is_complete"]
        for test_id, record in tests.items()
    } == {"france": False, "japan": True, "australia": False}
