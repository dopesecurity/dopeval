# dopeval

`dopeval` is an imperative evaluation framework for measuring prompt and agent
changes against committed baseline evidence. This directory is a standalone
Python project: it can be installed, tested, or moved to its own repository
without the surrounding analytics service.

## Install and test

```bash
uv sync --group dev
uv run --group dev pytest
```

The package uses a conventional `src/` layout and declares Pydantic as its
runtime dependency.

## Run a suite

Pass the suite directory, not a registered name. The directory must contain
`suite.py`; its optional committed baseline is `baseline.json` in the same
directory.

From inside the included example suite:

```bash
cd example
uv run --project .. python -m dopeval . inspect --tests
uv run --project .. python -m dopeval . eval
```

From this project directory:

```bash
uv run python -m dopeval example eval
```

Run artifacts are written beside the suite collection. A suite at
`.../suites/name` writes to `.../runs/name`; every other suite writes to
`<suite-parent>/runs/name`. Relative and sibling imports from `suite.py` are
supported, and repeated runs reload the same absolute suite path in spawned
workers.

## Documentation

- [Author a suite](docs/suite-authoring.md) — build or materially change a suite.
- [Run a suite](docs/suite-workflow.md) — evaluate a change, run the independent
  check, review a candidate baseline, and replay artifacts.
- [Reference](docs/dopeval-reference.md) — commands, APIs, gates, artifacts, and
  runtime behavior.

The included [`example/`](example/) suite is offline and serves as both a
working demonstration and the source for documentation examples.
