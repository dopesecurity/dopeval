# Repository guidance

## Project overview

dopeval is a typed Python 3.11+ framework for evaluating prompt and agent changes against committed baseline evidence. The runtime is provider-independent; consuming projects own suites, evaluators, credentials, application adapters, and corpora.

## Authority

Apply guidance in this order:

1. approved human task direction;
2. [`PATTERNS.md`](PATTERNS.md), the canonical catalog of implementation examples and compatibility cautions;
3. tested documentation and current behavior;
4. repository tooling.

If these conflict materially, stop and ask. Follow `PATTERNS.md` rather than repeating its catalog here.

## Working method

1. Inspect the worktree, relevant owner modules, tests, and documentation before editing.
2. Make the smallest task-scoped change and preserve unrelated work.
3. Run focused tests while iterating.
4. Run `make check` before completion once the repository Make interface is present; until then run the equivalent pytest, strict mypy, and build checks defined in `pyproject.toml`.
5. Review the diff, public content, package contents, and `git diff --check`.

Maintained commands:

```bash
make help
make install
make format
make check
make package-smoke
make clean
```

For focused iteration, run `uv run pytest -q tests/test_<area>.py`; finish with
the complete non-mutating `make check` target.

## Public history and releases

Use Conventional Commits with a concise imperative subject. Public commits and bodies must not contain credentials, customer data, private URLs, local filesystem paths, inaccessible issue references, generated run artifacts, or tool attribution. Keep each commit focused.

`VERSION` and `CHANGELOG.md` belong only to explicit release tasks. Do not create or update them for ordinary features, fixes, tests, or documentation.

## High-value rules

- Preserve tested public imports, signatures, exception classes/messages, JSON shapes, ordering, timing compatibility, and CLI behavior unless the task explicitly changes that contract.
- Keep provider and evaluator dependencies out of the runtime.
- Validate dynamic, JSON, filesystem, codec, and suite-import data at the boundary, then narrow it to precise types.
- Keep command parsing thin and deterministic; keep behavior in its owning domain module.
- Add the narrowest test that proves the contract. Distribution and documentation behavior belongs in their existing outer contract tests.
- Never imitate compatibility-only patterns listed as outdated in `PATTERNS.md`.

## Boundaries

**Safe without asking:** inspect local files and history; make small in-scope edits; add focused tests and docs; run local, deterministic checks; remove only artifacts created by those checks.

**Ask first:** change a supported API or persisted schema; relax compatibility; add a runtime dependency; redesign gates, split semantics, or baseline behavior; accept or replace committed baseline evidence; touch release files outside an explicit release task; delete or rewrite unrelated work.

**Never:** write to external systems, push, publish, create releases, expose secrets or private data, weaken tests/metrics/gates to make a change pass, or silently alter committed baseline evidence.

For prompt optimization, a candidate may change prompts or application behavior only. It must never change tests, metrics, gates, expectations, holdout membership, or the committed baseline. Use eval feedback during iteration, run holdout only after candidate selection, and leave baseline replacement to explicit human review.
