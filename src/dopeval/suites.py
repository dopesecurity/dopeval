from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from dopeval.definitions import TestDefinition

__all__ = ("RunEnvironment",)

_SUITE_MODULE = "suite.py"


class Split(str, Enum):
    """A named active selection of a suite's tests."""

    EVAL = "eval"
    HOLDOUT = "holdout"


@dataclass(frozen=True)
class RunEnvironment:
    """The configuration of the system under test that a baseline describes."""

    judge: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class TestSplits:
    """The explicit eval, holdout, and inactive membership of a suite."""

    eval: tuple[TestDefinition[None], ...]
    holdout: tuple[TestDefinition[None], ...]
    inactive: tuple[TestDefinition[None], ...] = ()


@dataclass(frozen=True)
class SuiteDefinition:
    """A suite's manifest and suite-level lifecycle functions."""

    splits: TestSplits
    fingerprint: Callable[[], list[str]]
    environment: Callable[[], RunEnvironment] = RunEnvironment
    run_fixture: Callable[[], AbstractContextManager[Any]] = nullcontext
    import_context: Callable[[], AbstractContextManager[None]] = nullcontext


@dataclass(frozen=True)
class LoadedSuite:
    """A validated suite and its conventional storage locations."""

    name: str
    path: Path
    definition: SuiteDefinition
    baseline_path: Path
    runs_dir: Path


def active_tests(suite: SuiteDefinition) -> tuple[TestDefinition[None], ...]:
    """Return active tests in baseline order: eval followed by holdout."""

    return suite.splits.eval + suite.splits.holdout


def select_tests(
    *, suite: SuiteDefinition, split: Split | None
) -> tuple[TestDefinition[None], ...]:
    """Return the manifest entries selected by a flow."""

    if split is Split.EVAL:
        return suite.splits.eval
    if split is Split.HOLDOUT:
        return suite.splits.holdout
    return active_tests(suite)


def _defined(module: ModuleType, name: str) -> Callable[..., Any] | None:
    value = vars(module).get(name)
    if callable(value) and getattr(value, "__module__", None) == module.__name__:
        return cast(Callable[..., Any], value)
    return None


def _check_parameters(
    module: ModuleType, function: Callable[..., Any], expected: tuple[str, ...]
) -> None:
    parameters = tuple(inspect.signature(function).parameters)
    if parameters != expected:
        raise ValueError(
            f"{module.__name__}.{function.__name__} must take {expected}, "
            f"not {parameters}"
        )


def validate_suite(suite: SuiteDefinition) -> None:
    """Validate explicit manifest entries, identities, and disjoint membership."""

    entries = (
        ("eval", suite.splits.eval),
        ("holdout", suite.splits.holdout),
        ("inactive", suite.splits.inactive),
    )
    non_tuples = [split for split, tests in entries if not isinstance(tests, tuple)]
    if non_tuples:
        raise ValueError(f"test split collections must be tuples: {non_tuples}")
    invalid = [
        (split, value)
        for split, tests in entries
        for value in tests
        if not isinstance(value, TestDefinition)
    ]
    if invalid:
        split, value = invalid[0]
        raise ValueError(
            f"{split} split entries must be decorated evaluation tests, got {value!r}"
        )

    locations: dict[int, list[str]] = {}
    tests = []
    for split, values in entries:
        for value in values:
            locations.setdefault(id(value), []).append(split)
            tests.append(value)
    repeated = [names for names in locations.values() if len(names) > 1]
    if repeated:
        raise ValueError(
            f"evaluation test appears more than once in manifest: {repeated[0]}"
        )

    ids = [test.id for test in tests]
    duplicates = sorted({test_id for test_id in ids if ids.count(test_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate evaluation test ids: {duplicates}")


def _local_module_names(directory: Path) -> set[str]:
    """Return top-level names that absolute sibling imports can resolve."""

    names = {
        path.stem if path.is_file() else path.name
        for path in directory.iterdir()
        if (path.suffix == ".py" or path.is_dir()) and path.name != "__pycache__"
    }
    return {name for name in names if name.isidentifier() and name != "suite"}


class _SuiteImportContext:
    """Install one suite's private and absolute imports for a bounded operation."""

    _active: list[_SuiteImportContext] = []

    def __init__(self, directory: Path, package_name: str) -> None:
        self.directory = directory
        self.package_name = package_name
        self.local_names = _local_module_names(directory)
        self.suite_modules: dict[str, ModuleType] = {}

    def _is_suite_module(self, name: str) -> bool:
        return (
            name.partition(".")[0] in self.local_names
            or name == self.package_name
            or name.startswith(f"{self.package_name}.")
        )

    @contextmanager
    def activate(self) -> Iterator[None]:
        if self._active and self._active[-1] is self:
            yield
            return

        displaced = {
            name: module
            for name, module in tuple(sys.modules.items())
            if self._is_suite_module(name)
        }
        original_path = sys.path.copy()
        self._active.append(self)
        try:
            for name in displaced:
                del sys.modules[name]
            sys.modules.update(self.suite_modules)
            sys.path.insert(0, str(self.directory))
            yield
        finally:
            sys.path[:] = original_path
            self.suite_modules = {
                name: module
                for name, module in tuple(sys.modules.items())
                if self._is_suite_module(name)
            }
            for name in tuple(sys.modules):
                if self._is_suite_module(name):
                    del sys.modules[name]
            sys.modules.update(displaced)
            self._active.pop()


def _import_suite(directory: Path) -> tuple[ModuleType, _SuiteImportContext]:
    """Import ``suite.py`` as a private package module for relative imports."""

    digest = hashlib.sha256(str(directory).encode()).hexdigest()[:16]
    package_name = f"_dopeval_suite_{digest}"
    module_name = f"{package_name}.suite"
    import_context = _SuiteImportContext(directory, package_name)

    package = ModuleType(package_name)
    package.__path__ = [str(directory)]
    package.__package__ = package_name
    package.__file__ = str(directory / "__init__.py")
    package_spec = importlib.util.spec_from_loader(
        package_name, loader=None, is_package=True
    )
    package.__spec__ = package_spec
    import_context.suite_modules[package_name] = package

    spec = importlib.util.spec_from_file_location(
        module_name, directory / _SUITE_MODULE
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not load suite module at {directory / _SUITE_MODULE}")
    module = importlib.util.module_from_spec(spec)
    import_context.suite_modules[module_name] = module
    with import_context.activate():
        spec.loader.exec_module(module)
    return module, import_context


def collect_suite(*, directory: Path) -> SuiteDefinition:
    """Import only ``<directory>/suite.py`` and collect its explicit manifest."""

    module, import_context = _import_suite(directory)
    splits = vars(module).get("SPLITS")
    if not isinstance(splits, TestSplits):
        raise ValueError(f"{module.__name__} must define SPLITS as dopeval.TestSplits")
    fingerprint = _defined(module, "fingerprint")
    if fingerprint is None:
        raise ValueError(f"{module.__name__} must define fingerprint()")
    environment = _defined(module, "environment")
    run_fixture = _defined(module, "run_fixture")
    for function in (fingerprint, environment, run_fixture):
        if function is not None:
            _check_parameters(module, function, ())
    definition = SuiteDefinition(
        splits=splits,
        fingerprint=fingerprint,
        environment=environment or RunEnvironment,
        run_fixture=run_fixture or nullcontext,
        import_context=import_context.activate,
    )
    validate_suite(definition)
    return definition


def _resolve_suite_path(path: str | Path) -> Path:
    supplied = Path(path).expanduser()
    directory = supplied.resolve()
    if not directory.exists():
        raise SystemExit(f"suite path does not exist: {directory}")
    if not directory.is_dir():
        raise SystemExit(f"suite path is not a directory: {directory}")
    suite_file = directory / _SUITE_MODULE
    if not suite_file.is_file():
        raise SystemExit(f"suite directory has no suite.py: {directory}")
    return directory


def _runs_dir(directory: Path) -> Path:
    parent = directory.parent
    if parent.name == "suites":
        return parent.parent / "runs" / directory.name
    return parent / "runs" / directory.name


def load_suite(path: str | Path) -> LoadedSuite:
    """Collect a suite from an absolute or current-working-directory-relative path."""

    directory = _resolve_suite_path(path)
    return LoadedSuite(
        name=directory.name,
        path=directory,
        definition=collect_suite(directory=directory),
        baseline_path=directory / "baseline.json",
        runs_dir=_runs_dir(directory),
    )
