# Codebase Patterns

_Generated 2026-10-15. Stack: Python 3.11+; Pydantic 2; pytest; mypy strict. Confidence varies by entry—see labels._

## How to use this file

- Follow the golden examples for the kind of code being changed.
- Treat large golden modules as owners of behavior, not as a preferred module size.
- Do not imitate entries under **Outdated patterns**. “Avoid” means do not produce new instances; it does **not** mean delete existing compatibility code.
- Preserve tested public names, exception classes, and user-facing messages unless a task explicitly changes the contract.

## Type taxonomy

| Type | What it is | Lives in | Representative paths |
|---|---|---|---|
| Public API and extension contracts | Supported authoring exports and protocols implemented by users | `src/dopeval/` | `src/dopeval/__init__.py`, `src/dopeval/codecs.py`, `tests/test_api.py` |
| Domain records and invariants | Typed, mostly immutable evaluation values with construction-time consistency checks | `src/dopeval/metrics.py`, `src/dopeval/gates.py`, `src/dopeval/suites.py` | `src/dopeval/metrics.py`, `src/dopeval/gates.py`, `src/dopeval/suites.py` |
| Execution and evaluation flows | Lifecycle orchestration from scoped execution through aggregation, gating, and baseline construction | `src/dopeval/context.py`, `src/dopeval/run.py`, `src/dopeval/gates.py`, `src/dopeval/baseline.py`, `src/dopeval/flows.py` | `src/dopeval/context.py`, `src/dopeval/run.py`, `src/dopeval/baseline.py` |
| External boundaries | JSON/filesystem codecs and isolated loading of user-owned Python suites | `src/dopeval/artifacts.py`, `src/dopeval/codecs.py`, `src/dopeval/suites.py` | `src/dopeval/artifacts.py`, `src/dopeval/codecs.py`, `src/dopeval/suites.py` |
| CLI and reporting | Argument dispatch plus deterministic construction and rendering of reports | `src/dopeval/__main__.py`, `src/dopeval/inspect.py`, `src/dopeval/baseline_diff.py` | `src/dopeval/__main__.py`, `src/dopeval/inspect.py`, `src/dopeval/baseline_diff.py` |
| User-authored suites | Imperative tests, executions, metrics, lifecycle hooks, fingerprint, and explicit split manifest | suite directories | `example/suite.py` |
| Tests and contracts | Unit, lifecycle/integration, public API, distribution, and documentation contracts | `tests/` | `tests/test_run.py`, `tests/test_flows.py`, `tests/test_api.py`, `tests/test_distribution.py`, `tests/test_docs.py` |

## Golden examples (follow these)

### Public API and extension contracts

- **References:** `src/dopeval/__init__.py`, `src/dopeval/codecs.py` (`ResultCodec`), `tests/test_api.py`
- **Why canonical:** `src/dopeval/__init__.py` keeps the top-level authoring surface intentionally narrow; `ResultCodec` is the small structural protocol for a supported extension point; `tests/test_api.py` pins both top-level and owning-module exports. The API test was added in the latest package-contract commit (`6aede5e`).
- **Key idioms:** define explicit `__all__`; expose authoring conveniences at the package root; expose specialist contracts from their owning module; use a minimal `Protocol` when callers provide behavior; contract-test both intended exports and intended absences.
- **Caveat:** a type being useful internally does not make it a top-level export.
- **Confidence:** **high** — explicit export assertions and approved public API decisions.

### Domain records and invariants

- **References:** `src/dopeval/metrics.py` (`MetricObservation`), `src/dopeval/gates.py` (`Threshold`, `BaselineFloor`, `RegressionLimit`), `src/dopeval/suites.py` (`RunEnvironment`, `TestSplits`)
- **Why canonical:** these are the current domain vocabulary, represented as frozen dataclasses; their invariants are exercised in `tests/test_metrics.py`, while suite membership and immutability are exercised in `tests/test_suites.py`.
- **Key idioms:** use `@dataclass(frozen=True)` for value records; keep annotations precise; enforce cross-field/content invariants in `__post_init__`; use tuples where order and immutable membership are part of the contract; keep mutable orchestration state separate from immutable records.
- **Caveat:** do not introduce Pydantic models merely to replace these dataclasses. Pydantic in `src/dopeval/codecs.py` supports a result boundary; it is not the default domain-model pattern.
- **Confidence:** **high** — convergent model shape with direct invariant tests.

### Execution and evaluation flows

- **References:** `src/dopeval/context.py` (`evaluation_context`), `src/dopeval/run.py` (`run_tests`), `src/dopeval/gates.py` (`evaluate_gates`), `src/dopeval/baseline.py` (`build_baseline`)
- **Why canonical:** together these functions own the lifecycle boundaries: always-reset scoped state, one-test execution and deferred metrics, pure gate evaluation, and deterministic baseline projection. `tests/test_run.py`, `tests/test_metrics.py`, and `tests/test_flows.py` cover ordering, replay, failure, gate, and end-to-end behavior.
- **Key idioms:** use context managers with `finally` for lifecycle cleanup; validate lifecycle preconditions before producing artifacts; separate execution, aggregation, gate evaluation, and persistence; return typed records internally and JSON-shaped values at artifact/report boundaries; preserve deterministic ordering and explicit replay checks.
- **Caveat:** `src/dopeval/run.py` and `src/dopeval/flows.py` are large behavioral owners, not module-size precedents. Extend the narrow owner of the behavior; do not copy their size or accumulate unrelated orchestration there.
- **Confidence:** **high** for behavior; **medium** for file placement because the repository has very little history.

### External boundaries

- **References:** `src/dopeval/artifacts.py`, `src/dopeval/codecs.py`, `src/dopeval/suites.py` (`_SuiteImportContext`)
- **Why canonical:** artifact path/JSON validation is concentrated in `artifacts.py`; result serialization and round-trip enforcement are concentrated in `codecs.py`; suite import isolation is bounded by `_SuiteImportContext` and stress-tested in `tests/test_suites.py`.
- **Key idioms:** validate before trusting boundary data; reject duplicate JSON keys and paths outside the configured root; round-trip encoded values before accepting them; restore process-global import state in `finally`; translate malformed persisted content into stable boundary errors.
- **Caveat:** `_SuiteImportContext` is quarantined, load-bearing machinery around `sys.path` and `sys.modules`. Copy its bounded cleanup behavior only when working on suite loading; it is not a general context-manager template.
- **Confidence:** **high** — focused boundary modules and explicit isolation/failure tests.

### CLI and reporting

- **References:** `src/dopeval/__main__.py`, `src/dopeval/inspect.py` (`render_inventory`), `src/dopeval/baseline_diff.py` (`build_blocks`, `render_text`, `render_markdown`)
- **Why canonical:** `__main__.py` limits itself to parsing and dispatch; inventory rendering is a deterministic function over validated inputs; baseline diff separates semantic blocks from text/Markdown renderers. CLI/distribution behavior is tested in `tests/test_distribution.py`, and documentation contracts in `tests/test_docs.py`.
- **Key idioms:** keep command parsing thin; route work to domain flows; make renderers return complete strings; separate report data construction from output formats when multiple formats exist; use stable ordering for user-reviewable output; map user-facing command failures to exit status deliberately.
- **Caveat:** do not move flow logic into argparse handlers or mix printing into otherwise pure report builders.
- **Confidence:** **high** — clear separation with command, rendering, and installed-entry-point coverage.

### User-authored suites

- **Reference:** `example/suite.py`
- **Why canonical:** it is the complete documented suite and is structurally compared with the authoring guide by `tests/test_docs.py`; `tests/test_suites.py` verifies its manifest, direct callability, local expectations, and immutable result record.
- **Key idioms:** one keyword-only `@dopeval.execution`; metric functions take `result` first and expectations as keyword-only inputs; each zero-argument `@dopeval.test` keeps its execution input and expected values local; `SPLITS` explicitly orders eval and holdout tests; `fingerprint()` returns stable source material.
- **Caveat:** the example `run_fixture()` is intentionally a no-op teaching scaffold. Add it only when a suite has real shared setup/teardown, and retain the `try`/`finally` cleanup shape when it does.
- **Confidence:** **high** — executable example, documentation equality test, and approved authoring reference.

### Tests and contracts

- **References:** `tests/test_run.py`, `tests/test_metrics.py`; `tests/test_suites.py`, `tests/test_flows.py`; `tests/test_api.py`, `tests/test_distribution.py`, `tests/test_docs.py`
- **Why canonical:** these form deliberate layers: runtime/domain unit contracts; suite-loading and end-to-end flow contracts; and public package/distribution/documentation contracts. The latest commit adds explicit API and built-distribution coverage rather than relying on source-only tests.
- **Key idioms:** assert full records or boundary payloads when schema matters; test success, invalid content, lifecycle cleanup, and replay; use temporary suite modules/files for loader behavior; keep installed-wheel and docs checks at the outer contract layer; pin exception classes/messages where they are user-visible compatibility.
- **Caveat:** choose the narrowest layer that proves the contract; do not make every behavior an expensive distribution or flow test.
- **Confidence:** **high** — broad direct coverage with distinct responsibilities.

## Cross-cutting structural conventions

### Schema and typing

- After validation, use `TypedDict`, dataclasses, protocols, aliases, and precise container types, as demonstrated by `src/dopeval/inspect.py`, `src/dopeval/metrics.py`, and `src/dopeval/baseline_diff.py`.
- Keep raw `dict[str, Any]`, `object`, or `Any` at JSON, compatibility, codec, and dynamic suite-loading boundaries such as `src/dopeval/artifacts.py`, `src/dopeval/codecs.py`, and `src/dopeval/suites.py`.
- Narrow or construct typed values immediately after boundary validation. Do not spread an unvalidated artifact shape through domain code.
- Do not incidentally redesign dataclasses or artifact schemas around Pydantic.

### Exception semantics

- **`TypeError`:** invalid callable signatures, annotations, runtime value types, codecs, or non-serializable values.
- **`ValueError`:** invalid content, domain invariants, malformed persisted data, or inconsistent artifacts/baselines.
- **`RuntimeError`:** invalid evaluation lifecycle or call ordering.
- **`SystemExit`:** user-facing command/path/configuration failures that should terminate a CLI invocation cleanly.
- Preserve tested classes and messages. Do not add an exception hierarchy unless an explicit design requires one.

### Private helpers across modules

- A cross-module private import is acceptable when it serves one internal domain concept, as `_error` and `_outcome` from `src/dopeval/metrics.py` do for metric observation construction in `src/dopeval/definitions.py` and `src/dopeval/run.py`.
- Such helpers remain unsupported publicly: never add them to docs, package-root exports, or `__all__`.
- Keep the helper with its owning concept. Do not create a generic `utils` dumping ground to avoid a private import.

## Outdated patterns (avoid; do not delete)

### Producing legacy baseline schema fields

- **Found in:** compatibility-reading branches in `src/dopeval/baseline_diff.py`; fixture coverage in `tests/test_baseline_diff.py`.
- **Idiom to avoid:** newly writing `case_fingerprints`, top-level `gate`/`backlog`/`flaky` buckets, or `aggregate.per_check[*].accuracy` into baselines.
- **Use instead:** produce native `meta.test_fingerprints` plus per-test metric evidence under `tests`, following `src/dopeval/baseline.py` (`build_baseline`).
- **Evidence:** `src/dopeval/baseline_diff.py` explicitly labels these shapes as legacy and falls back to them only when reading old baselines; the native writer emits the current `meta`/`tests` schema.
- **Compatibility rule:** retain the legacy reader until compatibility removal is an explicit task, and retain/add fixture coverage for every supported legacy shape during that change.
- **Confidence:** **high** — explicit compatibility branches, TODO markers, tests, and approved direction.

## Needs human confirmation

- None. `_SuiteImportContext` and legacy baseline readers are classified as load-bearing compatibility machinery, not outdated code to remove opportunistically.

## Notes and limits

- Repository history is new: the implementation was introduced in `8bbb04c`, strict typing followed in `89ca90e`, and package/API contracts in `6aede5e`, all on 2026-10-15. Recency cannot distinguish long-lived conventions from newly established ones, so confidence relies primarily on approved decisions, convergence in current code, and tests.
- This catalog is structural, not a style guide; formatting and import-order rules remain the responsibility of Ruff and mypy configuration in `pyproject.toml`.
- Revisit the goldens after several independent feature changes reveal whether file ownership and test layering continue to converge.
