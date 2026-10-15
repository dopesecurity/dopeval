# dopeval reference

`dopeval` helps developers measure changes to prompts and agents against a
repeatable test suite. It collects current behaviour as candidate baseline
evidence, runs eval and holdout tests after a change, and reports improvements
or regressions.

This page documents the framework's commands, authoring API, gates, artifacts,
and runtime behaviour. For a guided introduction, see
[Author a dopeval suite](suite-authoring.md). For the day-to-day evaluation
process, see [Run a dopeval suite](suite-workflow.md). For an optional LLM judge,
see [Use DeepEval with dopeval](deepeval.md).

Install dopeval in the project that owns the suite, then run commands from inside
a suite with `.` or pass its directory path from any working directory:

```bash
uv add --dev dopeval
```

## Command reference

```bash
uv run dopeval SUITE_DIRECTORY eval     [--runs N] [--label L] [--from-artifacts GLOB]
uv run dopeval SUITE_DIRECTORY holdout  [--runs N] [--label L] [--from-artifacts GLOB]
uv run dopeval SUITE_DIRECTORY baseline [--runs N] [--label L] [--from-artifacts GLOB]
uv run dopeval SUITE_DIRECTORY inspect  [--tests]
```

`python -m dopeval` accepts the same arguments and returns the same status; the
project-local console command is recommended because the suite can import its
project's application and evaluator dependencies.

| Command | Selection | Default runs | Result |
| --- | --- | ---: | --- |
| `eval` | Eval split | 1 | Gates against the committed baseline |
| `holdout` | Holdout split | 3 | Gates against the committed baseline |
| `baseline` | Eval followed by holdout | 5 | Writes a candidate and semantic diff |
| `inspect` | Suite manifest | — | Reports suite membership and committed baseline evidence |

The runtime uses three related terms:

- A **flow** is the command-level operation: eval, holdout, or baseline.
- A **run** is one complete execution of the tests selected by a flow. Holdout
  and baseline repeat runs by default.
- An **execution** is the one system-under-test interaction recorded by an
  individual test.

Run counts must be odd and at least the flow default. See
[Run a dopeval suite](suite-workflow.md) for the evaluation process.

Each executing flow writes to the suite's conventional runs directory:

```text
<runs-directory>/<suite-name>/<UTC stamp>-<flow>[-<label>]/
```

For a suite directly under a directory named `suites`, the runs directory is
the sibling `<parent-of-suites>/runs/<suite-name>`. Otherwise it is
`<suite-parent>/runs/<suite-name>`. The directory contains one JSON artifact
per run and `gate-result.json` for eval/holdout, or a candidate `baseline.json`
and `session-result.json` for baseline. The committed baseline is
`<suite-directory>/baseline.json`; run artifacts should be git-ignored.

### Timing fields

Every new run artifact has a `timing` object:

```json
{
  "mode": "live",
  "total_duration_seconds": 42.5,
  "test_phase_duration_seconds": 12.0,
  "batch_metric_durations_seconds": {
    "judge:correctness": 30.0
  }
}
```

Durations use a monotonic clock. `test_phase_duration_seconds` covers the
initial loop that executes tests, ordinary metrics, and batch request builders;
it is deliberately not named pure execution time. Each batch duration measures
one invocation of that persisted metric's evaluator over all queued requests.
`total_duration_seconds` covers the complete `run_tests` measurement pass.
Artifacts written before these fields remain readable and expose no run timing.

`gate-result.json` records command-level `started_at` and `finished_at` UTC
timestamps, monotonic `duration_seconds`, and a `run_timings` summary. Baseline
writes the same command and per-run fields to `session-result.json`; timing is
not added to the candidate baseline because that file may be committed as
historical quality evidence. Command duration runs from flow entry until its
result is ready to persist, excluding the result artifact's own write.

## Public authoring API

Suite authors use the stable top-level API to define tests, executions, metrics,
and split membership. The namespace exposes:

- `@dopeval.test`
- `@dopeval.execution`
- `@dopeval.metric`
- `@dopeval.batch_metric`
- `dopeval.TestSplits`

Focused types are imported separately:

```python
from dopeval.gates import BaselineFloor, GateScope, RegressionLimit, Threshold
from dopeval.metrics import Outcome
```

Decorated functions preserve name, module, documentation, signature, and their
`__wrapped__` reference. They are synchronous. Persisted test, execution, and
metric IDs default to function names; `id=` is only a compatibility escape
hatch.

## Suite contract

`<suite-directory>/suite.py` composes a suite. The CLI resolves the supplied
path absolutely before import, derives the suite name from the directory name,
and passes that absolute path to spawned repeated-run workers. It exports `SPLITS`,
`fingerprint()`, and optional `environment()` and `run_fixture()` functions, and
imports whichever test and helper modules the suite needs. dopeval loads this
entry point and executes the decorated tests listed in its manifest.

The suite owns the layout of imported modules. Sibling imports and package-relative
imports are supported. dopeval does not scan filenames or globally discover
decorated functions. The other framework-recognized file is
`<suite-directory>/baseline.json`, which contains committed historical
evidence.

A suite manifest and its required fingerprint can look like this:

```python
SPLITS = dopeval.TestSplits(
    eval=(france, japan, australia),
    holdout=(italy, spain, canada),
    inactive=(),
)


def fingerprint() -> list[str]:
    return [SYSTEM_PROMPT]
```

Manifest order is execution and inspect report order. Eval always selects the
complete `eval` split, holdout selects `holdout`, and baseline selects eval
followed by holdout. Inactive tests remain visible in the inspect report but no
flow runs them and no baseline evidence is required for them. Moving an
unchanged test between eval and holdout does not require baseline regeneration
because split membership is current Python configuration, not baseline data.

Suite functions are zero-argument callables:

| Function | Required | Purpose |
| --- | --- | --- |
| `fingerprint()` | Yes | Returns material identifying the system under test |
| `environment()` | No | Returns `RunEnvironment(judge, model, reasoning_effort)` |
| `run_fixture()` | No | Provides a context manager around one complete run |

`run_fixture()` is the suite's single optional run-level setup/teardown hook,
not a pytest-style fixture system. dopeval does not discover other context
managers or inject values yielded by `run_fixture()` into tests,
`environment()`, or executions. The hook must return a context manager around
one complete selected run. Its setup occurs before `environment()` and all
selected tests, and its teardown occurs after the run. Each repeated holdout or
baseline run enters its own fixture and may execute in a separate spawned
process. Fixture cleanup must use `try`/`finally`; expose resources through
suite-local accessors or `ContextVar` state, or through durable environment
configuration. See [Share setup and teardown](suite-authoring.md#share-setup-and-teardown)
for a complete example.

## Test and execution contracts

A `@dopeval.test` function takes no arguments, is annotated `-> None`, and,
when it runs:

1. calls exactly one decorated execution;
2. calls it before any metric;
3. calls at least one metric;
4. calls each persisted metric ID at most once;
5. returns `None`.

Nested test calls are rejected. Execution exceptions abort the run rather than
producing a partial accepted artifact. Evaluation context is task-local and is
always cleared after success or failure.

A `@dopeval.execution` function accepts keyword-only inputs and has a supported
return annotation. During a live run its call records the execution ID,
canonical arguments, and encoded result. During replay, the same call returns
the recorded result without invoking the function body. Outside a framework
run it is an ordinary callable.

Inputs and results must be canonically JSON-serializable. Built-in result codecs
support JSON-native annotated scalars and containers, reconstructable
dataclasses, and Pydantic models through `model_dump` and `model_validate`.
Use `@dopeval.execution(codec=...)` for another type or for structured data
that the built-in codec cannot reconstruct:

```python
class SearchResultCodec:
    def encode(self, value: SearchResult) -> dict[str, object]:
        return value.to_artifact()

    def decode(self, value: object) -> SearchResult:
        return SearchResult.from_artifact(value)


@dopeval.execution(codec=SearchResultCodec())
def search(*, query: str) -> SearchResult:
    ...
```

Live runs validate a round trip before accepting an artifact; replay validates
decoding again.

## Metric contracts

A metric's first parameter is `result`; all remaining parameters are
keyword-only. The definition owns its value type, threshold, and gates. Every
invocation of a persisted metric ID must therefore have one stable definition.
Expectation arguments recorded in traces must be canonically JSON-serializable.

| Return annotation | Observation |
| --- | --- |
| `bool` | Measured pass or failure |
| `float` | Measured score; requires `threshold=` |
| `Outcome[bool]` | Boolean value and optional artifact reason |
| `Outcome[float]` | Score and optional artifact reason; requires `threshold=` |

Return `bool` or `float` when the value is enough. For example,
`return result == expected` records the boolean result. Return
`Outcome(value=result == expected, reason="capital did not match")` when the
artifact should explain the result.

A boolean metric rejects `threshold=`. A metric exception or return value that
disagrees with its annotation records an `ERROR` observation and fails
aggregation. A metric without gates is reported but cannot fail a flow.
Outside a framework run, an ordinary metric returns its calculated value.

Tests must invoke all applicable metrics regardless of result quality. Metrics
must not invoke the system under test.

## Batch metrics

A batch metric has the same direct call syntax in a test but defers evaluation.
Its decorated function builds one request for one persisted metric:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class CorrectnessRequest:
    answer: str
    reference: str


def evaluate_correctness(requests: list[CorrectnessRequest]) -> list[bool]:
    return [request.answer == request.reference for request in requests]


@dopeval.batch_metric(
    evaluate=evaluate_correctness,
    gates=(RegressionLimit(max_regressions=0),),
)
def correctness(result: str, *, reference: str) -> CorrectnessRequest:
    return CorrectnessRequest(answer=result, reference=reference)
```

A test calls `correctness(result, reference="Paris")`. After all selected tests
finish, dopeval invokes each evaluator once with requests in invocation order.
The evaluator returns exactly one supported outcome per request in the same
order. A request-builder failure records an error for that test. An evaluator
exception or cardinality mismatch records an error for every queued request for
that metric. Outside a run, the request builder returns its request directly.

## Gates

A gate belongs to a reusable metric and applies wherever that metric is called.
Gates are current Python definitions and are not stored in the baseline.

| Requirement | Declaration |
| --- | --- |
| Aggregate at least 0.80 | `Threshold(minimum=0.80)` |
| Aggregate no more than 0.05 below baseline | `BaselineFloor(tolerance=0.05)` |
| Every stable baseline pass still passes | `Threshold(minimum=0.5, scope=GateScope.BASELINE_PINS)` |
| At most one baseline-passing test now fails | `RegressionLimit(max_regressions=1)` |

`Threshold` and `BaselineFloor` check an aggregate by default or each stable
baseline pin with `GateScope.BASELINE_PINS`. `RegressionLimit` is valid only for
boolean metrics. A gated value with no observation fails.

## Replay and fingerprints

Remeasure current metrics without calling the system under test:

```bash
uv run dopeval . baseline \
  --from-artifacts '<runs-directory>/<suite-name>/<session>/baseline-*.json'
```

Replay invokes the current test. Its execution call must match the artifact's
persisted execution ID and canonical arguments; dopeval decodes and returns the
recorded result. Current metric calls then run normally. Metrics and expectation
arguments may be added, removed, or changed because stored metric calls and
observations are not replay inputs.

Persisted source timing continues to describe the original source artifact.
A newly written replay artifact or flow summary records the current
remeasurement cost with `timing.mode` set to `replay`; it does not copy the old
live duration or imply that the system-under-test execution ran again. Parsing
an artifact directly preserves its stored timing unchanged.

A test fingerprint covers test ID, execution ID and arguments, and the ordered
measurement trace. It excludes execution results, metric outcomes, splits,
gates, and metric source. `fingerprint()` separately identifies system material.

## Inspect reports, baselines, and manual replacement

`inspect` reports current eval, holdout, active, and inactive counts; baseline
metric counts joined to current splits; current tests missing from the
baseline; and baseline tests absent from the manifest. This lets you compare
current suite membership with the evidence already committed. `--tests` adds
persisted IDs, Python source locations, and each eval or holdout test's
**baseline evidence metrics**.

The reported metrics are observations from the committed baseline. If a new
suite has no `baseline.json` yet, `inspect` explicitly reports that no committed
baseline exists, shows zero baseline metric pairs, and lists every active test
as absent from the baseline. The `--tests` form still lists all current test
sources and labels active tests' baseline evidence metrics as `none`. `inspect`
does not run tests or the system, and it cannot statically infer metric calls
from arbitrary imperative Python. Inactive tests remain visible in the report
without executing and require no baseline evidence.

Repeated baseline runs classify each observed test/metric pair as stable pass,
stable failure, or flaky and retain aggregate evidence. The baseline is
historical observed evidence; current Python remains authoritative for suite
membership and gate policy.

A new eval or holdout test has no evidence to regress from. A gated flow reports
it as new and requires every gated observation to pass by majority. A later
baseline records its behaviour.

The baseline flow validates complete eval and holdout evidence, consistent test
fingerprints and environments, and a valid majority for every test/metric pair.
It writes the candidate under the conventional runs directory at
`<session>/baseline.json`, prints the semantic diff from the committed baseline,
and prints an exact shell-safe `cp` command. It never changes the committed
baseline.

After reviewing the semantic diff, the author may run that printed command to
replace `<suite-directory>/baseline.json`. The resulting Git diff and normal PR
review determine whether the evidence is accepted. No holdout result, override
reason, or framework authorization is required for the copy.

## Validation failures

dopeval rejects, among other structural errors:

- a suite path that does not exist, is not a directory, or does not contain
  `suite.py`;
- missing or invalid `SPLITS`, non-decorated entries, repeated membership, or
  duplicate persisted test IDs;
- missing `fingerprint()` or unsupported suite-function signatures;
- asynchronous decorators, parameterized tests, nested tests, or non-`None`
  test returns;
- positional execution inputs, missing return annotations, unsupported results,
  repeated executions, or incompatible replay records;
- a metric before execution, no metric after execution, or a repeated metric ID;
- invalid metric signatures or annotations and threshold/gate combinations that
  conflict with the metric value type;
- batch evaluator signature errors, exceptions, or incorrect outcome counts;
- trace arguments or results that cannot be encoded and reconstructed;
- even run counts or counts below a flow minimum;
- gated flows without a committed baseline or required evidence.
