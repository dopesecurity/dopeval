# Run a dopeval suite

Use this guide to evaluate changes with an existing dopeval suite. It covers
inspecting the suite, iterating against the eval corpus, running the holdout
check, reviewing a new baseline, and replaying recorded executions.

To create or restructure a suite, see [Author a dopeval suite](suite-authoring.md).
For detailed API and command documentation, see the
[dopeval reference](dopeval-reference.md). To add an optional DeepEval judge, see
[Use DeepEval with dopeval](deepeval.md).

Install dopeval in the project that owns the suite:

```bash
uv add --dev dopeval
```

Run commands from inside the suite directory and use `.` as its path. You can
instead pass the directory's relative or absolute path from elsewhere.

## Inspect the suite

Start by checking the suite before you run it:

```bash
uv run dopeval . inspect
uv run dopeval . inspect --tests
```

The report shows current eval, holdout, and inactive membership together with
committed baseline evidence. The detailed form also shows source locations.
This lets you confirm which tests belong to each split and what historical
evidence is available before evaluating a change.

`inspect` does not run tests or the system under test. Metrics in the report
come from the committed baseline; `inspect` cannot infer current metric calls
from arbitrary Python test functions.

## Evaluate the change

Run the eval corpus while developing your change:

```bash
uv run dopeval . eval --label iteration-1
```

Eval always runs the complete eval corpus, once by default, and gates its
observations against the committed baseline. Keep this corpus deliberately
small so full-corpus iteration stays practical. Each gate result then represents
the complete optimization objective rather than a subset of it.

When a gate fails, inspect the suite's conventional
`runs/<suite-name>/.../gate-result.json` and associated run artifacts. For a
suite directly under a directory named `suites`, `runs/` is a sibling of that
parent; otherwise it is a sibling of the suite directory. The gate result
includes UTC command timestamps and duration plus each run's total, initial
test phase, and per-batch-metric evaluator durations. The batch timings make
slow semantic judge waves visible without suite-specific instrumentation.
Determine whether the result is a system change, a measurement error, or
expected baseline backlog before making another change.

## Run the independent holdout check

After iteration is complete, run the holdout corpus as the independent final
check:

```bash
uv run dopeval . holdout
```

Holdout repeats the corpus three times by default. Keep it separate from eval
iteration so it remains an independent check of the finished change. Investigate
and fix a failure, or accept it explicitly; do not regenerate the baseline to
hide it.

## Build a candidate baseline

After accepting the change, collect repeated evidence across every eval and
holdout test. The baseline flow runs eval first and then holdout, five times by
default:

```bash
uv run dopeval . baseline --label accepted-change
```

Repeated runs classify evidence as a stable pass, stable failure, or flaky
result. Run counts must be odd and cannot be lower than either flow's default.
The command writes a candidate baseline and semantic diff under the suite's
conventional runs directory; it leaves the committed `baseline.json` in the
suite directory unchanged.

The command also writes `session-result.json` beside the candidate. It contains
UTC command timestamps, the monotonic command duration, and per-run timing
summaries. This ephemeral timing stays out of the candidate `baseline.json`,
which may be committed as accepted quality evidence.

Create a candidate when accepted changes affect the system, tests, metrics, or
recorded evidence. Moving an otherwise unchanged test between eval and holdout
does not require a new baseline because split membership comes from the current
Python configuration rather than persisted evidence.

## Review and replace the baseline

Review the candidate's semantic diff before replacing the baseline. Check
quality transitions, added or removed tests, and added or removed test/metric
associations. The baseline command prints the candidate path and an exact,
shell-safe `cp` command. Run that command explicitly only when the evidence
should become the committed baseline.

Review the resulting Git diff through the normal commit and PR process. Baseline
replacement is a manual review decision: dopeval does not authorize it or
replace the committed file automatically.

## Replay recorded executions

Replay lets you remeasure saved system results without running the system again.
Use it when metrics or expectations change and the recorded results remain
compatible:

```bash
uv run dopeval . baseline \
  --from-artifacts '<runs-directory>/<suite-name>/<session>/baseline-*.json' \
  --label remeasured
```

Replay invokes the current tests and runs their current metrics against each
saved execution result. It substitutes the recorded result instead of calling
the underlying system. Provenance checks still apply: the execution ID and
canonical arguments must match, while current metrics and expectation arguments
may differ. Replay timing measures this current remeasurement pass and is
marked `mode: replay`; the original artifact's `mode: live` timing continues to
describe its original execution and is not presented as newly executed work.

Replay writes another candidate baseline. Review its semantic diff and replace
the committed baseline manually in the same way as a live candidate.

## Offline framework example

From the standalone dopeval project, the checked-in example suite exercises
`inspect` and both gates without external services:

```bash
uv run dopeval example inspect --tests
uv run dopeval example eval
uv run dopeval example holdout
```

Use `uv run pytest -q` for the complete local framework test suite.
