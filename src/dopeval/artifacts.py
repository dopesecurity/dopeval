import glob
import json
from pathlib import Path
from typing import Any


def _validate_path(*, runs_dir: Path, path: Path) -> Path:
    root = runs_dir.resolve()
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"artifact path {path} is outside {root}")
    return path


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"artifact contains duplicate object key: {key!r}")
        value[key] = item
    return value


def write_artifact(*, runs_dir: Path, path: Path, artifact: dict[str, Any]) -> Path:
    """Write an artifact as JSON to ``path`` under ``runs_dir`` and return the path.

    Parent directories are created as needed.

    Raises:
        ValueError: If ``path`` falls outside ``runs_dir``.
    """
    _validate_path(runs_dir=runs_dir, path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2))
    return path


def load_artifacts(
    *, runs_dir: Path, pattern: str
) -> list[tuple[Path, dict[str, Any]]]:
    """Load every artifact matching a glob pattern, sorted by path.

    Returns:
        ``(path, artifact)`` pairs.

    Raises:
        SystemExit: If no file matches the pattern.
        ValueError: If a matched file falls outside ``runs_dir``.
    """
    paths = sorted(Path(path) for path in glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no run files match {pattern}")
    return [
        (
            path,
            json.loads(
                _validate_path(runs_dir=runs_dir, path=path).read_text(),
                object_pairs_hook=_object,
            ),
        )
        for path in paths
    ]
