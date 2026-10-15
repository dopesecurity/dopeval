from __future__ import annotations

import subprocess
import sys
import tarfile
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.0"
DIST_INFO = f"dopeval-{VERSION}.dist-info"


@pytest.fixture(scope="session")
def built_distributions(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    output = tmp_path_factory.mktemp("dist")
    subprocess.run(
        ["uv", "build", "--out-dir", str(output), "--clear"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(output.glob("dopeval-*.whl"))
    source = next(output.glob("dopeval-*.tar.gz"))
    return wheel, source


def _repository_files(directory: str) -> set[str]:
    return {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / directory).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def test_wheel_contains_only_runtime_and_distribution_metadata(built_distributions):
    wheel, _ = built_distributions
    expected_runtime = {
        path.relative_to(ROOT / "src").as_posix()
        for path in (ROOT / "src" / "dopeval").iterdir()
        if path.is_file()
    }
    expected_metadata = {
        f"{DIST_INFO}/METADATA",
        f"{DIST_INFO}/WHEEL",
        f"{DIST_INFO}/entry_points.txt",
        f"{DIST_INFO}/licenses/LICENSE",
        f"{DIST_INFO}/RECORD",
    }

    with ZipFile(wheel) as archive:
        assert set(archive.namelist()) == expected_runtime | expected_metadata
        assert "dopeval/py.typed" in archive.namelist()


def test_source_distribution_contains_project_sources_and_current_root_files(
    built_distributions,
):
    _, source = built_distributions
    expected = set().union(
        *(_repository_files(directory) for directory in ("docs", "example", "src", "tests")),
        {
            ".gitignore",
            "CONTRIBUTING.md",
            "LICENSE",
            "README.md",
            "SECURITY.md",
            "pyproject.toml",
            "uv.lock",
            "PKG-INFO",
        },
    )

    with tarfile.open(source) as archive:
        names = {
            member.name.partition("/")[2]
            for member in archive.getmembers()
            if member.isfile()
        }

    assert names == expected


def test_built_metadata_declares_the_public_distribution_contract(
    built_distributions,
):
    wheel, _ = built_distributions
    with ZipFile(wheel) as archive:
        metadata = Parser().parsestr(
            archive.read(f"{DIST_INFO}/METADATA").decode("utf-8")
        )
        entry_points = archive.read(f"{DIST_INFO}/entry_points.txt").decode("utf-8")

    assert metadata["Name"] == "dopeval"
    assert metadata["Version"] == VERSION
    assert metadata["Author"] == "dope.security"
    assert metadata["License-Expression"] == "MIT"
    assert metadata["Requires-Python"] == ">=3.11"
    assert metadata.get_all("Requires-Dist") == ["pydantic>=2"]
    assert set(metadata.get_all("Project-URL")) == {
        "Homepage, https://dope.security",
        "Repository, https://github.com/dopesecurity/dopeval",
        "Changelog, https://github.com/dopesecurity/dopeval/blob/main/CHANGELOG.md",
    }
    classifiers = set(metadata.get_all("Classifier"))
    assert "Development Status :: 3 - Alpha" in classifiers
    assert "Typing :: Typed" in classifiers
    assert {
        f"Programming Language :: Python :: 3.{minor}" for minor in (11, 12, 13)
    } <= classifiers
    assert entry_points == "[console_scripts]\ndopeval = dopeval.__main__:main\n"


def test_console_and_module_commands_are_equivalent_when_installed(
    built_distributions, tmp_path
):
    wheel, _ = built_distributions
    environment = tmp_path / "venv"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(environment)],
        check=True,
        capture_output=True,
        text=True,
    )
    python = environment / "bin" / "python"
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), str(wheel)],
        check=True,
        capture_output=True,
        text=True,
    )
    arguments = [str(ROOT / "example"), "inspect", "--tests"]

    direct = subprocess.run(
        [environment / "bin" / "dopeval", *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    module = subprocess.run(
        [python, "-m", "dopeval", *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert (direct.returncode, direct.stdout, direct.stderr) == (
        module.returncode,
        module.stdout,
        module.stderr,
    )
    assert direct.returncode == 0
    assert "Suite inventory: example" in direct.stdout
