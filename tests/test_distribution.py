from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def built_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("dist")
    subprocess.run(
        ["uv", "build", "--out-dir", str(output), "--clear"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return next(output.glob("dopeval-*.whl"))


def test_console_and_module_commands_are_equivalent_when_installed(built_wheel, tmp_path):
    wheel = built_wheel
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
