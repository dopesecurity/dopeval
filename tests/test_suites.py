import ast
import inspect
import sys
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType

import dopeval
import pytest
from dopeval.suites import (
    RunEnvironment,
    Split,
    SuiteDefinition,
    active_tests,
    collect_suite,
    load_suite,
    select_tests,
    validate_suite,
)
from dopeval.suites import (
    TestSplits as SplitManifest,
)

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example"
EXAMPLE = load_suite(EXAMPLE_DIR)
with EXAMPLE.definition.import_context():
    example_suite = sys.modules[EXAMPLE.definition.fingerprint.__module__]


@dopeval.test
def eval_test() -> None:
    pass


@dopeval.test
def holdout_test() -> None:
    pass


@dopeval.test
def inactive_test() -> None:
    pass


def _fingerprint() -> list[str]:
    return []


def _suite(splits: SplitManifest) -> SuiteDefinition:
    return SuiteDefinition(splits=splits, fingerprint=_fingerprint)


def test_load_suite_uses_explicit_manifest_and_conventional_paths():
    suite = load_suite(EXAMPLE_DIR)

    assert suite.name == "example"
    assert suite.path == EXAMPLE_DIR
    assert suite.baseline_path == EXAMPLE_DIR / "baseline.json"
    assert suite.runs_dir == EXAMPLE_DIR.parent / "runs" / "example"
    assert [test.id for test in suite.definition.splits.eval] == [
        "france",
        "japan",
        "australia",
    ]
    assert [test.id for test in suite.definition.splits.holdout] == [
        "italy",
        "spain",
        "canada",
    ]
    assert suite.definition.splits.inactive == ()


def test_example_exposes_an_enterable_run_fixture():
    suite = EXAMPLE

    assert suite.definition.run_fixture is example_suite.run_fixture
    with suite.definition.run_fixture() as value:
        assert value is None


def test_example_structured_execution_and_metrics_are_directly_callable():
    unknown = example_suite.ask_mock_llm_for_country_facts(country="Unknown")

    assert unknown == example_suite.CountryFacts(capital=None, population=None)
    assert example_suite.capital_city_matches(unknown, expected="Paris") is False
    assert example_suite.population_accuracy(unknown, expected=100) == 0.0
    assert example_suite.answer_is_complete(unknown) is False
    assert example_suite.population_accuracy(
        example_suite.CountryFacts(capital="Paris", population=95), expected=100
    ) == pytest.approx(0.95)
    assert (
        example_suite.population_accuracy(
            example_suite.CountryFacts(capital="Paris", population=250), expected=100
        )
        == 0.0
    )
    with pytest.raises(FrozenInstanceError):
        unknown.capital = "Paris"


@pytest.mark.parametrize(
    ("test", "country", "expected_capital", "expected_population"),
    [
        (example_suite.france, "France", "Paris", 68_000_000),
        (example_suite.japan, "Japan", "Tokyo", 124_000_000),
        (example_suite.australia, "Australia", "Canberra", 27_000_000),
        (example_suite.italy, "Italy", "Rome", 59_000_000),
        (example_suite.spain, "Spain", "Madrid", 49_000_000),
        (example_suite.canada, "Canada", "Ottawa", 41_000_000),
    ],
)
def test_example_tests_keep_execution_expectations_and_metrics_local(
    test, country, expected_capital, expected_population
):
    [function] = ast.parse(inspect.getsource(inspect.unwrap(test))).body
    execution, *measurements = function.body

    assert isinstance(execution, ast.Assign)
    assert [target.id for target in execution.targets] == ["result"]
    assert execution.value.func.id == "ask_mock_llm_for_country_facts"
    assert execution.value.keywords[0].arg == "country"
    assert execution.value.keywords[0].value.value == country

    calls = [statement.value for statement in measurements]
    assert [call.func.id for call in calls] == [
        "capital_city_matches",
        "population_accuracy",
        "answer_is_complete",
    ]
    assert all(call.args[0].id == "result" for call in calls)
    assert [call.keywords[0].value.value for call in calls[:2]] == [
        expected_capital,
        expected_population,
    ]
    assert calls[2].keywords == []


@pytest.mark.parametrize(
    ("relative", "message"),
    [
        ("missing", "suite path does not exist"),
        ("file", "suite path is not a directory"),
        ("empty", "suite directory has no suite.py"),
    ],
)
def test_load_suite_rejects_invalid_paths(tmp_path, relative, message):
    path = tmp_path / relative
    if relative == "file":
        path.write_text("")
    elif relative == "empty":
        path.mkdir()

    with pytest.raises(SystemExit, match=message):
        load_suite(path)


def test_manifest_order_selects_flows_and_excludes_inactive():
    suite = _suite(
        SplitManifest(
            eval=(eval_test,), holdout=(holdout_test,), inactive=(inactive_test,)
        )
    )

    assert select_tests(suite=suite, split=Split.EVAL) == (eval_test,)
    assert select_tests(suite=suite, split=Split.HOLDOUT) == (holdout_test,)
    assert select_tests(suite=suite, split=None) == (eval_test, holdout_test)
    assert active_tests(suite) == (eval_test, holdout_test)


@pytest.mark.parametrize(
    ("splits", "message"),
    [
        (SplitManifest(eval=("not a test",), holdout=()), "decorated evaluation tests"),
        (
            SplitManifest(eval=[eval_test], holdout=()),
            "split collections must be tuples",
        ),
        (
            SplitManifest(eval=(eval_test, eval_test), holdout=()),
            "appears more than once",
        ),
        (
            SplitManifest(eval=(eval_test,), holdout=(eval_test,)),
            "appears more than once",
        ),
    ],
)
def test_validate_suite_rejects_invalid_or_repeated_entries(splits, message):
    with pytest.raises(ValueError, match=message):
        validate_suite(_suite(splits))


def test_validate_suite_rejects_duplicate_persisted_ids():
    @dopeval.test(id="same")
    def first() -> None:
        pass

    @dopeval.test(id="same")
    def second() -> None:
        pass

    with pytest.raises(ValueError, match=r"duplicate evaluation test ids: \['same'\]"):
        validate_suite(_suite(SplitManifest(eval=(first,), holdout=(second,))))


def _package(tmp_path, suite_source, **other_files):
    folder = tmp_path / f"pkg_{tmp_path.name}"
    folder.mkdir()
    (folder / "__init__.py").write_text("")
    (folder / "suite.py").write_text(suite_source)
    for name, source in other_files.items():
        (folder / name).write_text(source)
    return folder


VALID_SUITE = """
import dopeval

@dopeval.test
def first() -> None:
    pass

@dopeval.test
def second() -> None:
    pass

SPLITS = dopeval.TestSplits(eval=(second, first), holdout=())

def fingerprint():
    return ['prompt']
"""


def test_collect_suite_imports_only_suite_and_preserves_source_metadata(tmp_path):
    folder = _package(tmp_path, VALID_SUITE)
    (folder / "group_ignored.py").write_text(
        "raise RuntimeError('must not be imported')\n"
    )

    suite = collect_suite(directory=folder)

    assert [test.id for test in suite.splits.eval] == ["second", "first"]
    assert suite.splits.eval[0].__module__.endswith(".suite")
    assert suite.splits.eval[0].__qualname__ == "second"
    assert suite.fingerprint() == ["prompt"]
    assert suite.environment() == RunEnvironment()
    assert suite.run_fixture is nullcontext


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("def fingerprint(): return []\n", "must define SPLITS"),
        (
            "import dopeval\nSPLITS = dopeval.TestSplits(eval=(), holdout=())\n",
            "fingerprint",
        ),
        (
            VALID_SUITE.replace("def fingerprint():", "def fingerprint(value):"),
            "fingerprint must take",
        ),
    ],
)
def test_collect_suite_rejects_invalid_suite_module(tmp_path, source, message):
    folder = _package(tmp_path, source)

    with pytest.raises(ValueError, match=message):
        collect_suite(directory=folder)


def test_load_suite_resolves_dot_from_current_directory(tmp_path, monkeypatch):
    folder = _package(tmp_path, VALID_SUITE)
    monkeypatch.chdir(folder)

    suite = load_suite(".")

    assert suite.path == folder.resolve()
    assert suite.name == folder.name


def test_load_suite_supports_relative_and_sibling_imports(tmp_path):
    folder = _package(
        tmp_path,
        """
import dopeval
from .relative_helper import relative_value
from sibling_helper import sibling_value

@dopeval.test
def first() -> None:
    pass

SPLITS = dopeval.TestSplits(eval=(first,), holdout=())

def fingerprint():
    return [relative_value, sibling_value]
""",
        **{
            "relative_helper.py": "relative_value = 'relative'\n",
            "sibling_helper.py": "sibling_value = 'sibling'\n",
        },
    )

    suite = load_suite(folder)

    assert suite.definition.fingerprint() == ["relative", "sibling"]
    assert "sibling_helper" not in sys.modules


def test_sibling_imports_are_isolated_between_suite_paths(tmp_path, monkeypatch):
    original = ModuleType("helper")
    original.value = "original"
    monkeypatch.setitem(sys.modules, "helper", original)
    source = """
import dopeval
from helper import value

SPLITS = dopeval.TestSplits(eval=(), holdout=())

def fingerprint():
    return [value]
"""
    folders = []
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "suite.py").write_text(source)
        (folder / "helper.py").write_text(f"value = '{name}'\n")
        folders.append(folder)

    first = load_suite(folders[0])
    second = load_suite(folders[1])
    first_reloaded = load_suite(folders[0])

    assert first.definition.fingerprint() == ["first"]
    assert second.definition.fingerprint() == ["second"]
    assert first_reloaded.definition.fingerprint() == ["first"]
    assert sys.modules["helper"] is original


def test_sibling_import_context_preserves_state_and_nested_suite_isolation(
    tmp_path, monkeypatch
):
    original_helper = ModuleType("helper")
    original_support = ModuleType("support")
    original_child = ModuleType("support.child")
    monkeypatch.setitem(sys.modules, "helper", original_helper)
    monkeypatch.setitem(sys.modules, "support", original_support)
    monkeypatch.setitem(sys.modules, "support.child", original_child)

    suites = []
    modules = []
    for name in ("first", "second"):
        folder = tmp_path / name
        support = folder / "support"
        support.mkdir(parents=True)
        (folder / "helper.py").write_text(f"state = {name!r}\n")
        (support / "__init__.py").write_text("")
        (support / "child.py").write_text(f"state = {name!r}\n")
        (folder / "suite.py").write_text(
            "import dopeval\n"
            "import helper\n"
            "import support.child\n\n"
            "SPLITS = dopeval.TestSplits(eval=(), holdout=())\n\n"
            "def fingerprint():\n"
            "    return [helper.state, support.child.state]\n"
        )
        suite = load_suite(folder)
        suites.append(suite)
        globals_ = suite.definition.fingerprint.__globals__
        modules.append((globals_["helper"], globals_["support"].child))

    first, second = suites
    first_modules, second_modules = modules
    first_modules[0].state = "fixture-state"

    with first.definition.import_context():
        assert sys.modules["helper"] is first_modules[0]
        assert sys.modules["support.child"] is first_modules[1]
        with first.definition.import_context():
            assert sys.modules["helper"].state == "fixture-state"
        with second.definition.import_context():
            assert sys.modules["helper"] is second_modules[0]
            assert sys.modules["support.child"] is second_modules[1]
            with first.definition.import_context():
                assert sys.modules["helper"] is first_modules[0]
            assert sys.modules["helper"] is second_modules[0]
        assert sys.modules["helper"] is first_modules[0]

    with pytest.raises(KeyboardInterrupt):
        with first.definition.import_context():
            assert sys.modules["helper"].state == "fixture-state"
            raise KeyboardInterrupt

    assert sys.modules["helper"] is original_helper
    assert sys.modules["support"] is original_support
    assert sys.modules["support.child"] is original_child


def test_failed_import_cleans_up_private_suite_modules_and_path(tmp_path, monkeypatch):
    original = ModuleType("relative_helper")
    monkeypatch.setitem(sys.modules, "relative_helper", original)
    folder = _package(
        tmp_path,
        "import relative_helper\nfrom .relative_helper import value\nraise SystemExit('stop')\n",
        **{"relative_helper.py": "value = 1\n"},
    )
    original_path = sys.path.copy()
    before = {name for name in sys.modules if name.startswith("_dopeval_suite_")}

    with pytest.raises(SystemExit, match="stop"):
        load_suite(folder)

    after = {name for name in sys.modules if name.startswith("_dopeval_suite_")}
    assert after == before
    assert sys.path == original_path
    assert sys.modules["relative_helper"] is original


def test_suite_directly_under_suites_uses_sibling_runs_directory(tmp_path):
    folder = tmp_path / "suites" / "sample"
    folder.mkdir(parents=True)
    (folder / "suite.py").write_text(VALID_SUITE)

    suite = load_suite(folder)

    assert suite.runs_dir == tmp_path / "runs" / "sample"
