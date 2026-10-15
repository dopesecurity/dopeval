# Contributing to dopeval

Thanks for helping make evidence-based prompt and agent changes easier to ship.
Small, focused pull requests are easiest to review.

## Set up the project

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/dopesecurity/dopeval.git
cd dopeval
uv sync --group dev
uv run pytest -q
```

The offline example is a quick end-to-end check:

```bash
uv run dopeval example inspect --tests
uv run dopeval example eval
```

## Development workflow

Run `make help` for the maintained contributor commands. The interface includes
installation, formatting, non-mutating format checks, linting, strict type
checking, tests, builds, installed-package smoke tests, the complete check, and
cleanup.

Before opening a pull request:

```bash
make format
make check
git diff --check
```

`make format` may modify files; `make check` must not. While working on a change,
prefer a focused test such as `uv run pytest -q tests/test_metrics.py`, then run
the complete check before requesting review.

Follow the current examples in [`PATTERNS.md`](PATTERNS.md). Preserve public API,
artifact, exception, ordering, timing, and CLI compatibility unless the change
explicitly proposes a new contract. Add tests at the narrowest layer that proves
the behavior, and update standalone documentation when user-facing behavior
changes.

## Commits and pull requests

Use [Conventional Commits](https://www.conventionalcommits.org/) with a concise,
imperative summary—for example, `fix(gates): preserve missing observations`.
Keep commits focused and explain non-obvious rationale in the body.

This is a public project. Do not put credentials, customer data, private URLs,
local filesystem paths, inaccessible issue references, generated run artifacts,
or tool attribution in commits, messages, tests, examples, or documentation.

Describe the outcome, compatibility impact, and exact verification commands in
the pull request. Do not include unrelated cleanup.

## Release files

`VERSION` and `CHANGELOG.md` are owned by explicit release tasks. Ordinary
contributions must not create or modify them. Maintainers prepare release notes
and version changes separately after the implementation is ready.

## Security reports

Do not include suspected vulnerabilities in a public issue or pull request.
Follow the private process in [`SECURITY.md`](SECURITY.md).
