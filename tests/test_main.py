import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from dopeval import __main__ as cli
from dopeval.flows import run_baseline_flow
from dopeval.suites import TestSplits as SuiteSplits
from dopeval.suites import load_suite

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example"
EXAMPLE = load_suite(EXAMPLE_DIR)
with EXAMPLE.definition.import_context():
    example_suite = sys.modules[EXAMPLE.definition.fingerprint.__module__]


@pytest.fixture(scope="module")
def recorded_session(tmp_path_factory):
    root = tmp_path_factory.mktemp("recorded")
    suite = replace(
        EXAMPLE,
        baseline_path=root / "baseline.json",
        runs_dir=root / "runs",
    )
    return run_baseline_flow(suite=suite).parent


@pytest.fixture
def suite(tmp_path, recorded_session, monkeypatch):
    suite = replace(
        EXAMPLE,
        baseline_path=tmp_path / "baseline.json",
        runs_dir=tmp_path / "runs",
    )
    shutil.copytree(recorded_session, suite.runs_dir / recorded_session.name)
    shutil.copy(
        suite.runs_dir / recorded_session.name / "baseline.json", suite.baseline_path
    )
    monkeypatch.setattr(cli, "load_suite", lambda path: suite)
    return suite


@pytest.mark.parametrize(
    ("command", "responses", "exit_code"),
    [
        (["eval"], {}, 0),
        (["eval", "--label", "round-1"], {}, 0),
        (
            ["eval"],
            {
                "japan": example_suite.CountryFacts(
                    capital="Kyoto", population=124_000_000
                )
            },
            1,
        ),
        (["holdout"], {}, 0),
    ],
    ids=[
        "Eval passes",
        "Eval with label passes",
        "Eval regression exits non-zero",
        "Holdout passes",
    ],
)
def test_gated_commands_exit_with_gate_verdict(
    suite, monkeypatch, command, responses, exit_code
):
    for country, response in responses.items():
        monkeypatch.setitem(example_suite.MOCK_LLM_RESPONSES, country, response)

    assert cli.main([str(EXAMPLE_DIR), *command]) == exit_code


def test_baseline_command_succeeds_without_changing_committed_baseline(suite):
    pattern = str(suite.runs_dir / "*-baseline" / "baseline-*.json")
    committed = suite.baseline_path.read_bytes()

    assert (
        cli.main(
            [
                str(EXAMPLE_DIR),
                "baseline",
                "--label",
                "rebuilt",
                "--from-artifacts",
                pattern,
            ]
        )
        == 0
    )
    assert next(suite.runs_dir.glob("*-baseline-rebuilt/baseline.json")).exists()
    assert suite.baseline_path.read_bytes() == committed


def test_cli_accepts_dot_from_inside_suite(monkeypatch, capsys):
    monkeypatch.chdir(EXAMPLE_DIR)

    assert cli.main([".", "inspect"]) == 0
    assert "Suite inventory: example" in capsys.readouterr().out


def test_cli_rejects_test_id(capsys):
    with pytest.raises(SystemExit, match="2"):
        cli.main([str(EXAMPLE_DIR), "eval", "--test-id", "japan"])

    assert "unrecognized arguments: --test-id japan" in capsys.readouterr().err


def test_cli_rejects_removed_command(capsys):
    with pytest.raises(SystemExit, match="2"):
        cli.main([str(EXAMPLE_DIR), "promote"])

    error = capsys.readouterr().err
    assert "invalid choice" in error
    assert "choose from" in error
    for command in ("eval", "holdout", "baseline", "inspect"):
        assert command in error


def test_inspect_command_without_baseline_renders_detailed_manifest(
    tmp_path, monkeypatch, capsys
):
    original_splits = EXAMPLE.definition.splits
    definition = replace(
        EXAMPLE.definition,
        splits=SuiteSplits(
            eval=original_splits.eval,
            holdout=original_splits.holdout[:-1],
            inactive=original_splits.holdout[-1:],
        ),
    )
    suite = replace(
        EXAMPLE,
        definition=definition,
        baseline_path=tmp_path / "baseline.json",
        runs_dir=tmp_path / "runs",
    )
    monkeypatch.setattr(cli, "load_suite", lambda path: suite)

    assert cli.main([str(EXAMPLE_DIR), "inspect", "--tests"]) == 0

    output = capsys.readouterr().out
    assert "Committed baseline: none (no committed baseline exists)" in output
    assert "eval test/metric pairs: 0" in output
    assert "holdout test/metric pairs: 0" in output
    assert "Active tests absent from baseline: 5" in output
    assert "  eval (3)" in output
    assert "  holdout (2)" in output
    assert "  inactive (1)" in output
    for test in (*definition.splits.eval, *definition.splits.holdout):
        assert f"    {test.id} [" in output
    inactive = definition.splits.inactive[0]
    assert f"    {inactive.id} [" in output
    assert output.count("baseline evidence metrics: none") == 5


def test_inspect_command_does_not_execute_tests(suite, monkeypatch, capsys):
    class FailOnLookup(dict):
        def get(self, key, default=None):
            raise AssertionError("system under test was invoked")

    monkeypatch.setattr(example_suite, "MOCK_LLM_RESPONSES", FailOnLookup())

    assert cli.main([str(EXAMPLE_DIR), "inspect", "--tests"]) == 0

    output = capsys.readouterr().out
    assert "Suite inventory: example" in output
    assert "eval tests: 3" in output
    assert (
        "baseline evidence metrics: answer_is_complete, capital_city_matches, "
        "population_accuracy" in output
    )
