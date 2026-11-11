import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from dopeval import __main__ as cli
from dopeval.flows import run_baseline_flow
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
    shutil.copy(suite.runs_dir / recorded_session.name / "baseline.json", suite.baseline_path)
    monkeypatch.setattr(cli, "load_suite", lambda path: suite)
    return suite


@pytest.mark.parametrize(
    ("command", "responses", "exit_code"),
    [
        (["eval"], {}, 0),
        (
            ["eval"],
            {"japan": example_suite.CountryFacts(capital="Kyoto", population=124_000_000)},
            1,
        ),
    ],
    ids=["Gate passes", "Gate failure exits non-zero"],
)
def test_gated_commands_exit_with_gate_verdict(suite, monkeypatch, command, responses, exit_code):
    for country, response in responses.items():
        monkeypatch.setitem(example_suite.MOCK_LLM_RESPONSES, country, response)

    assert cli.main([str(EXAMPLE_DIR), *command]) == exit_code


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


def test_inspect_command_does_not_execute_tests(suite, monkeypatch, capsys):
    class FailOnLookup(dict):
        def get(self, key, default=None):
            raise AssertionError("system under test was invoked")

    monkeypatch.setattr(example_suite, "MOCK_LLM_RESPONSES", FailOnLookup())

    assert cli.main([str(EXAMPLE_DIR), "inspect", "--tests"]) == 0

    output = capsys.readouterr().out
    assert "Suite inventory: example" in output
    assert "eval tests: 3" in output
    assert "baseline evidence metrics: answer_is_complete, capital_city_matches, population_accuracy" in output
